"""User-facing configuration for standalone and host-integrated compaction.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Optional

from .compactor import SUMMARY_KEY_BYTES
from .formal.models import DEFAULT_MAX_RECALL_UNITS
from .protocol import DEFAULT_ACTION_REGEX, DEFAULT_OBSERVATION_REGEX
from .stdio import write_text_atomically

CompactionProfile = Literal["formal-v1", "experimental-v1"]
CompactionDurability = Literal["full", "normal"]


@dataclass(frozen=True)
class CompactionConfig:
    """OneComp-style recipe for Addressable Recall Compaction.

    ``formal-v1`` is the production profile. It uses occurrence-addressed,
    transactional storage and bounded exact recovery. ``experimental-v1`` is
    retained only for behavior compatibility with existing integrations.

    The default archive is in-memory to avoid surprising filesystem writes.
    Set ``archive_path`` for resumable runs, or use :meth:`persistent`.

    Two settings decide what is archived. ``result_max_chars`` compacts
    history: results the model has already read and that grew old. By
    default (``None``) an old result stays verbatim exactly when that is no
    longer than citing it; an integer keeps results at most that long and
    cites the rest. ``inline_max_chars`` applies when a result arrives (host
    hooks and ``onecomp-arc run``), before the model has seen it, so it is larger:
    outputs an agent deliberately bounds (``head -n 100``,
    ``Select-Object -First 100``) measured 3,000-7,000 characters in live
    Claude Code and Codex runs and stay inline, while raw dumps are archived.
    Hook recalls print at most ``inline_max_chars`` characters per call, so
    a recall's own output is never archived again.

    A summary holds only history the model has read, so by default
    (``summary_max_chars=None``) it is at most one page, ``inline_max_chars``
    (``max_recall_units`` when every result is archived): never longer than
    one new result shown whole. Older entries then shrink to a handle and
    command per line. In live OpenHands runs a 24,000-character bound kept
    every summary at that bound, four times what the summarizing condenser
    writes. ``0`` lifts the bound; ``experimental-v1`` keeps its engine's.

    ``recalls_per_step`` bounds the recall actions served for one model
    response. By default (``None``) ``formal-v1`` sets no bound: its recalls
    are tool calls or actions the agent loop already bounds, and its prompt
    names no bound a model could plan for. ``experimental-v1`` keeps its
    engine's bound, which its prompt states.

    A summary is trusted again, when it comes back in a later history, only
    if its manifest verifies under the key that made it. By default
    (``summary_key_path=None``) that key is private to the process, so after
    a restart earlier summaries are read as untrusted text, and only the
    handles in them that the archive holds are cited again.
    ``summary_key_path`` names a file that keeps the key instead (see
    :func:`load_summary_key`); a process that reopens the archive at
    ``archive_path`` with the same file trusts its summaries. Keep the file
    private: anyone who can read it can make a summary this archive trusts.
    ``experimental-v1`` names its store anew in each process, so its
    summaries never outlive one and it takes no key file.
    """

    profile: CompactionProfile = "formal-v1"
    archive_path: Optional[str | Path] = None
    keep_recent: int = 1
    thought_max_chars: int = 300
    result_max_chars: Optional[int] = None
    inline_max_chars: int = 8_000
    citation_head_chars: int = 200
    citation_tail_chars: int = 200
    summary_max_chars: Optional[int] = None
    max_recall_units: int = DEFAULT_MAX_RECALL_UNITS
    recalls_per_step: Optional[int] = None
    max_archive_bytes: int = 0
    max_occurrences: int = 1 << 48
    fingerprint_bits: int = 64
    verify_archive_reads: bool = True
    durability: CompactionDurability = "full"
    body_search_index: bool = True
    action_regex: str = DEFAULT_ACTION_REGEX
    observation_regex: str = DEFAULT_OBSERVATION_REGEX
    context_window: Optional[int] = None
    completion_reserve: int = 0
    serialization_margin: int = 0
    max_telemetry_events: int = 10_000
    summary_key_path: Optional[str | Path] = None

    def __post_init__(self) -> None:
        if self.profile not in ("formal-v1", "experimental-v1"):
            raise ValueError("profile must be 'formal-v1' or 'experimental-v1'")
        for name in ("archive_path", "summary_key_path"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, (str, Path)) or not str(value).strip()
            ):
                raise ValueError(f"{name} must be a non-empty path or None")
        if self.summary_key_path is not None and self.profile != "formal-v1":
            raise ValueError("summary_key_path is supported only by profile='formal-v1'")
        non_negative = {
            "keep_recent": self.keep_recent,
            "thought_max_chars": self.thought_max_chars,
            "inline_max_chars": self.inline_max_chars,
            "citation_head_chars": self.citation_head_chars,
            "citation_tail_chars": self.citation_tail_chars,
            "max_archive_bytes": self.max_archive_bytes,
            "completion_reserve": self.completion_reserve,
            "serialization_margin": self.serialization_margin,
            "max_telemetry_events": self.max_telemetry_events,
        }
        for name, value in non_negative.items():
            _require_integer(name, value, minimum=0)
        for name in ("result_max_chars", "summary_max_chars"):
            if getattr(self, name) is not None:
                _require_integer(name, getattr(self, name), minimum=0)
        if self.recalls_per_step is not None:
            _require_integer("recalls_per_step", self.recalls_per_step, minimum=0)
        _require_integer("max_recall_units", self.max_recall_units, minimum=1)
        _require_integer("max_occurrences", self.max_occurrences, minimum=1)
        _require_integer("fingerprint_bits", self.fingerprint_bits, minimum=16)
        if self.max_occurrences > 1 << 63:
            raise ValueError("max_occurrences must not exceed 2**63")
        if self.fingerprint_bits > 256 or self.fingerprint_bits % 8:
            raise ValueError("fingerprint_bits must be a multiple of 8 between 16 and 256")
        if not isinstance(self.verify_archive_reads, bool):
            raise TypeError("verify_archive_reads must be a boolean")
        if not isinstance(self.body_search_index, bool):
            raise TypeError("body_search_index must be a boolean")
        if self.durability not in ("full", "normal"):
            raise ValueError("durability must be 'full' or 'normal'")
        for name, pattern in (
            ("action_regex", self.action_regex),
            ("observation_regex", self.observation_regex),
        ):
            if not isinstance(pattern, str):
                raise TypeError(f"{name} must be a string")
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"{name} is not a valid regular expression") from exc
            if compiled.groups != 1:
                raise ValueError(f"{name} must contain exactly one capture group")
        if self.context_window is None:
            if self.completion_reserve or self.serialization_margin:
                raise ValueError(
                    "context_window is required when provider budget reserves are set"
                )
        else:
            _require_integer("context_window", self.context_window, minimum=1)
            if self.completion_reserve >= self.context_window:
                raise ValueError("completion_reserve must be smaller than context_window")

    @property
    def recall_limit(self) -> Optional[int]:
        """The recall actions served per model response, ``None`` for any number."""
        if self.recalls_per_step is None and self.profile == "experimental-v1":
            from .engine import ArcEngineConfig  # pylint: disable=import-outside-toplevel

            return ArcEngineConfig.recall_per_step
        return self.recalls_per_step

    @property
    def summary_limit(self) -> int:
        """The summary bound in effect, ``0`` for none (see ``summary_max_chars``)."""
        if self.summary_max_chars is not None:
            return self.summary_max_chars
        if self.profile == "experimental-v1":
            from .engine import ArcEngineConfig  # pylint: disable=import-outside-toplevel

            return ArcEngineConfig.summary_max_chars
        return self.inline_max_chars or self.max_recall_units

    @classmethod
    def persistent(
        cls,
        root: str | Path = ".onecomp/compaction",
        **overrides: Any,
    ) -> "CompactionConfig":
        """Create a formal recipe with a conventional resumable archive path."""
        if "profile" in overrides or "archive_path" in overrides:
            raise TypeError("persistent() owns profile and archive_path")
        return cls(
            profile="formal-v1",
            archive_path=Path(root) / "archive.sqlite3",
            **overrides,
        )

    @classmethod
    def experimental(
        cls,
        wal_path: Optional[str | Path] = None,
        **overrides: Any,
    ) -> "CompactionConfig":
        """Create an explicitly compatibility-only experimental recipe."""
        if "profile" in overrides or "archive_path" in overrides:
            raise TypeError("experimental() owns profile and archive_path")
        return cls(
            profile="experimental-v1",
            archive_path=wal_path,
            **overrides,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly recipe without creating the archive."""
        value = asdict(self)
        for name in ("archive_path", "summary_key_path"):
            if value[name] is not None:
                value[name] = str(value[name])
        return value


def load_summary_key(path: str | Path) -> bytes:
    """Return the summary key kept at ``path``, creating it on first use.

    The file holds the key as hexadecimal text, at least
    :data:`~onecomp.compaction.compactor.SUMMARY_KEY_BYTES` bytes of it. A
    missing file is created with a new random key, readable by its owner only;
    when two processes create it at once, both use the one that was written
    first.
    """
    target = Path(path).expanduser()
    if not target.exists():
        try:
            write_text_atomically(
                target, secrets.token_hex(SUMMARY_KEY_BYTES) + "\n", overwrite=False
            )
        except FileExistsError:
            pass  # another process created it first; use its key
    text = target.read_text(encoding="utf-8").strip()
    try:
        key = bytes.fromhex(text)
    except ValueError:
        key = b""
    if len(key) < SUMMARY_KEY_BYTES:
        raise ValueError(
            f"summary key file {target} must hold at least {SUMMARY_KEY_BYTES} bytes "
            "as hexadecimal text"
        )
    return key


def user_archive_dir(name: str) -> Path:
    """Return ``~/.cache/onecomp/<name>``, the per-user home of one kind of ARC archive."""
    return Path.home() / ".cache" / "onecomp" / name


def _require_integer(name: str, value: object, *, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")

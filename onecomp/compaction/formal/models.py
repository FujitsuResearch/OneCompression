"""Immutable models shared by the formal ARC profile.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

#: Largest integer an archive column, sequence or offset can hold (SQLite INTEGER).
MAX_ARCHIVE_INTEGER = (1 << 63) - 1

#: Longest command signature an archive row stores. Longer commands are kept
#: by :func:`bounded_command` as a prefix plus the digest of the whole text.
MAX_COMMAND_CHARS = 16_384

#: Longest ``source_key``, the host's identifier of the call or event that
#: produced an occurrence.
MAX_SOURCE_KEY_CHARS = 1_024

#: One model-facing recall page. ``_recall_chunk`` indices count pages of this
#: size, so a running session keeps the value it started with.
DEFAULT_MAX_RECALL_UNITS = 4096


def bounded_command(value: str) -> str:
    """Return ``value`` if it fits a command signature, else a digest-tagged prefix.

    Two long commands that share a prefix keep distinct signatures, because
    the suffix names the SHA-256 of the complete command.
    """
    if not isinstance(value, str):
        raise ValueError("command must be a string")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("command must contain valid Unicode") from exc
    if len(value) <= MAX_COMMAND_CHARS:
        return value
    suffix = f"… [sha256={hashlib.sha256(encoded).hexdigest()}]"
    return value[: MAX_COMMAND_CHARS - len(suffix)] + suffix


class _FrozenDict(dict):
    """JSON-compatible mapping that rejects mutation after construction."""

    @staticmethod
    def _immutable(*_args: Any, **_kwargs: Any) -> None:
        raise TypeError("formal ARC metadata is immutable")

    __delitem__ = _immutable
    __ior__ = _immutable
    __setitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _FrozenDict({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


@dataclass(frozen=True)
class ObservationRecord:
    """One exact tool-result occurrence."""

    sequence: int
    obs_id: str
    source_key: Optional[str]
    cmd_signature: str
    full_content: str
    returncode: int
    created_step: int
    extra: Mapping[str, Any]
    created_ns: int
    content_sha256: str
    char_count: int
    line_count: int
    byte_count: int
    tags: Tuple[str, ...] = ()
    head: str = ""
    tail: str = ""
    last_recalled: int = 0
    n_recalls: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra", _freeze_json(self.extra))

    @property
    def command_signature(self) -> str:
        """Framework-neutral spelling used by the standalone service."""
        return self.cmd_signature


@dataclass(frozen=True)
class ObservationMetadata:
    """Catalog row that intentionally excludes the archived body."""

    sequence: int
    obs_id: str
    source_key: Optional[str]
    cmd_signature: str
    returncode: int
    created_step: int
    created_ns: int
    content_sha256: str
    char_count: int
    line_count: int
    byte_count: int
    tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CatalogPage:
    """Stable sequence-cursor page from the complete catalog."""

    items: Tuple[ObservationMetadata, ...]
    next_cursor: Optional[int]
    has_more: bool


@dataclass(frozen=True)
class TextChunk:
    """Exact, adjacent slice of a Unicode observation."""

    obs_id: str
    index: int
    total_chunks: int
    char_start: int
    char_end: int
    text: str
    measured_units: int
    content_sha256: str = ""


@dataclass(frozen=True)
class LineMatch:
    """One ``\\n``-delimited line of an observation that contains a literal.

    ``line_number`` is 1-based. ``char_start``/``char_end`` address the line
    without its terminator, so an exact range recall returns ``text``.
    """

    line_number: int
    char_start: int
    char_end: int
    text: str
    #: ``False`` for a line included only as context around a match.
    is_match: bool = True


@dataclass(frozen=True)
class RecallPage:
    """One exact, bounded slice of an observation and where the next starts.

    ``text`` is ``full_content[char_start:char_end]``. A page that ends on a
    line boundary continues at ``next_line``; one that had to cut a line
    longer than the page continues at character ``next_char``. Both are
    ``None`` when the requested part was returned completely.
    """

    obs_id: str
    text: str
    char_start: int
    char_end: int
    first_line: int
    last_line: int
    total_chars: int
    total_lines: int
    next_line: Optional[int] = None
    next_char: Optional[int] = None
    #: End of the requested part, for a continuation of the same request.
    requested_last_line: int = 0
    requested_char_end: int = 0

    @property
    def complete(self) -> bool:
        return self.next_line is None and self.next_char is None


@dataclass(frozen=True)
class TokenIdChunk:
    """Exact, adjacent slice of an encoded token sequence."""

    obs_id: str
    index: int
    total_chunks: int
    token_start: int
    token_end: int
    token_ids: Tuple[int, ...]
    text: str
    content_sha256: str = ""


@dataclass(frozen=True)
class BudgetSnapshot:
    """Auditable decomposition of one model input envelope."""

    context_window: int
    completion_reserve: int
    baseline: int = 0
    memory: int = 0
    recall: int = 0
    protected_history: int = 0
    query: int = 0
    serialization_margin: int = 0
    labels: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", _freeze_json(self.labels))

    @property
    def input_capacity(self) -> int:
        return self.context_window - self.completion_reserve

    @property
    def input_used(self) -> int:
        return (
            self.baseline
            + self.memory
            + self.recall
            + self.protected_history
            + self.query
            + self.serialization_margin
            + sum(self.labels.values())
        )

    @property
    def remaining(self) -> int:
        return self.input_capacity - self.input_used


@dataclass(frozen=True)
class ArchiveStats:
    """Body-free archive accounting for status and telemetry."""

    observations: int
    body_bytes: int
    recalled_observations: int
    recall_count: int


@dataclass(frozen=True)
class InvocationAudit:
    """Thread-safe counter snapshot from a pre-dispatch budget guard."""

    checked_requests: int
    dispatched_requests: int
    rejected_requests: int
    last_checked_units: Optional[int]
    dispatch_successes: int = 0
    dispatch_failures: int = 0


@dataclass(frozen=True)
class MigrationReport:
    """Deterministic result of importing one experimental JSONL WAL.

    ``loaded`` rows are in the archive after the import; ``already_present``
    of them were there before it, from an earlier run of the same import.
    """

    source: str
    destination: str
    loaded: int
    skipped: int
    aliases_registered: int
    errors: Tuple[str, ...] = ()
    already_present: int = 0


@dataclass(frozen=True)
class ActionResponse:
    """Host-neutral action result with exact body separated from metadata."""

    kind: str
    body: str
    obs_id: Optional[str] = None
    exact: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _freeze_json(self.metadata))

"""MCP tools exposing the ARC compaction engine to agent platforms.

Exposes :class:`onecomp.compaction.ArcEngine` over stdio to MCP-capable
agent hosts.  MCP supplies storage/recall tools, but automatic context
reduction still requires a host integration that owns and replaces the
conversation buffer.  Two usage styles are supported:

*Framework-driven* (a condenser/memory hook owns the message buffer):
    ``compaction_start_session`` once per agent, then
    ``compaction_record_observation`` after every action execution and
    ``compaction_compact_messages`` whenever the history must shrink.
    The returned buffer contains bounded citations instead of dropped
    observations.

*LLM-driven recall* (the platform exposes MCP tools to the LLM itself):
    the LLM calls ``compaction_recall`` directly with an ``obs_id`` it
    sees in a citation — the MCP-native equivalent of emitting the
    ``_recall §<id>`` magic action.  ``compaction_handle_action`` is the
    text-protocol variant for frameworks that intercept raw actions.

Sessions are independent :class:`~onecomp.compaction.engine.ArcEngine`
instances keyed by an opaque id, so one server process can serve many
concurrent agents of a multi-agent system.  Everything here is pure
Python (no torch, no network); tools are safe on CPU-only hosts.

Copyright 2025-2026 Fujitsu Ltd.

Author: Yuma Ichikawa
"""

import functools
import inspect
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..compaction import (
    ArcEngineConfig,
    CompactionConfig,
    CompactionRunner,
    FormalArcError,
    RecallError,
)
from ..compaction.adapters import total_text_chars
from ..compaction.compactor import render_archived
from ..compaction.config import user_archive_dir
from ..compaction.formal.archive import split_logical_lines
from ..compaction.formal.ids import (
    MAX_HANDLE_HEX_CHARS,
    MIN_HANDLE_HEX_CHARS,
    is_observation_handle,
)
from ..compaction.formal.models import MAX_SOURCE_KEY_CHARS
from ..compaction.recovery import RecallSyntax
from .archive_sessions import (
    ManagedArcEngine,
    ManagedCompactionRunner,
    archive_lock_path,
    reserve_archive,
)
from .protocol import ToolDefinition
from .session_registry import MAX_TENANT_CHARS, SessionRegistry
from .session_registry import _non_negative as _non_negative_limit
from .session_registry import validate_tenant

#: Thread-safe registry and compatibility view used by existing diagnostics.
#: Its capacity is unlimited unless the server sets ``--max-sessions``.
_REGISTRY: SessionRegistry[Any] = SessionRegistry()
_SESSIONS: Dict[str, Any] = _REGISTRY.resources

#: What ``compaction_recall`` can do; see :func:`compaction_recall`.
_RECALL_KINDS = ("search", "lines", "full", "meta", "chunk", "range")

#: First bytes of every ARC archive file each profile writes: the SQLite
#: database header (``formal-v1``) and the first key of a JSON-lines WAL
#: record (``experimental-v1``).
_ARCHIVE_SIGNATURES = {
    "formal-v1": b"SQLite format 3\x00",
    "experimental-v1": b'{"obs_id": "',
}


def _lease_engine(
    session_id: str,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
):
    return _REGISTRY.lease(
        session_id,
        session_token=session_token,
        tenant_id=tenant_id,
    )


def _store(session: Any) -> Any:
    if isinstance(session, CompactionRunner):
        assert session.archive is not None
        return session.archive
    return session.store


def _resolve_wal_path(wal_path: Optional[str]) -> Optional[str]:
    """Resolve an MCP-requested WAL beneath the configured safe root.

    MCP tools are callable by the model, so accepting an unrestricted path
    would let a prompt append JSON to arbitrary files writable by the server.
    Relative paths are anchored at ``ONECOMP_MCP_WAL_ROOT`` (default: the
    private per-user directory ``~/.cache/onecomp/arc-mcp``, so archives never
    land among the files of the directory the server was started in, and a
    relative path names the same archive wherever it starts), and absolute
    paths must remain under it.
    """
    if wal_path is None:
        return None
    if not isinstance(wal_path, str) or not wal_path.strip():
        raise ValueError("wal_path must be a non-empty string when provided")
    configured = os.environ.get("ONECOMP_MCP_WAL_ROOT")
    root = (Path(configured) if configured else user_archive_dir("arc-mcp")).expanduser()
    root = root.resolve()
    requested = Path(wal_path).expanduser()
    resolved = (requested if requested.is_absolute() else root / requested).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"wal_path must stay within ONECOMP_MCP_WAL_ROOT ({root})") from exc
    if resolved.exists() and not resolved.is_file():
        raise ValueError(f"wal_path exists but is not a regular file: {resolved}")
    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)
        try:
            root.chmod(0o700)
        except OSError:
            pass
    return str(resolved)


def _require_arc_archive(path: str, profile: str) -> None:
    """Refuse to resume a file this server did not write as an ARC archive.

    The model chooses ``wal_path``; without this check it could point at any
    file under the root (for example an empty ``__init__.py``) and have it
    converted into an archive. The check runs before the archive lease, so a
    refused path never gains a lock file beside it.
    """
    signature = _ARCHIVE_SIGNATURES[profile]
    with open(path, "rb") as handle:
        prefix = handle.read(len(signature))
    if prefix == signature:
        return
    # An experimental WAL stays empty until its first record; one a session
    # of this server started keeps its lock file beside it.
    if profile == "experimental-v1" and not prefix and archive_lock_path(path).is_file():
        return
    raise ValueError(
        f"wal_path is empty or not an ARC {profile} archive; "
        f"choose a new path to start one: {path}"
    )


def set_session_limit(max_sessions: int) -> None:
    """Cap concurrently open compaction sessions; ``0`` means unlimited."""
    _REGISTRY.max_sessions = _non_negative_limit("max_sessions", max_sessions)


def close_all_sessions() -> None:
    """Close every live engine and clear the process-local session registry."""
    _REGISTRY.close_all()


_ENGINE_DEFAULTS = ArcEngineConfig()


def compaction_start_session(
    keep_recent: int = _ENGINE_DEFAULTS.keep_recent,
    result_max_chars: Optional[int] = None,
    summary_max_chars: Optional[int] = None,
    recall_per_step: Optional[int] = None,
    recall_budget_chars: int = _ENGINE_DEFAULTS.recall_budget_chars,
    recall_max_chars: int = _ENGINE_DEFAULTS.recall_max_chars,
    wal_path: Optional[str] = None,
    resume_wal: bool = False,
    tenant_id: str = "default",
    ttl_seconds: int = 0,
    require_session_token: bool = False,
    profile: str = "experimental-v1",
    max_recall_units: int = CompactionConfig.max_recall_units,
    max_archive_bytes: int = CompactionConfig.max_archive_bytes,
    summary_key_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create an ARC compaction session and return its id.

    Args:
        keep_recent: Recent turn pairs kept uncompacted.
        result_max_chars: Observations at most this long stay verbatim
            in the summary; longer ones become citations. ``None`` keeps
            one verbatim exactly when that is no longer than its citation;
            ``experimental-v1`` then keeps its fixed default.
        summary_max_chars: Character cap on the compaction summary
            (0 = unbounded). ``None`` bounds a ``formal-v1`` summary to one
            page, as :class:`CompactionConfig` does, and keeps the engine's
            bound for ``experimental-v1``.
        recall_per_step: Recalls served between step boundaries. ``None``
            sets no bound for ``formal-v1``, whose recalls are tool calls
            the host's agent loop already bounds, and keeps the engine
            default for ``experimental-v1``.
        recall_budget_chars: Total verbatim-recall chars kept in context
            before LRU eviction (0 = no eviction); ``experimental-v1`` only.
        recall_max_chars: Window cap on a single full recall
            (0 = lossless); ``experimental-v1`` only.
        wal_path: Optional server-side archive. ``formal-v1`` uses durable
            SQLite transactions; ``experimental-v1`` provides process-crash
            recovery without per-record power-loss durability.
        resume_wal: Restore observations already present in ``wal_path``
            before accepting new records.
        max_recall_units: Most characters one ``formal-v1`` recall returns.
        max_archive_bytes: Exact UTF-8 body quota for ``formal-v1``; ``0``
            disables the core quota and delegates storage limits to deployment.
        summary_key_path: File keeping the key under which a resumed
            ``formal-v1`` session trusts its earlier summaries (see
            :class:`CompactionConfig`); ``None`` keeps the key in this process.
            The server operator sets it; clients cannot.

    Returns:
        ``session_id`` plus ``system_prompt_snippet`` to append to the
        agent's system prompt.
    """
    if not isinstance(resume_wal, bool):
        raise ValueError("resume_wal must be a boolean")
    validate_tenant(tenant_id)
    if not isinstance(require_session_token, bool):
        raise TypeError("require_session_token must be a boolean")
    if profile not in ("experimental-v1", "formal-v1"):
        raise ValueError("profile must be 'experimental-v1' or 'formal-v1'")
    if profile == "formal-v1" and (
        recall_budget_chars != _ENGINE_DEFAULTS.recall_budget_chars
        or recall_max_chars != _ENGINE_DEFAULTS.recall_max_chars
    ):
        raise ValueError(
            "recall_budget_chars and recall_max_chars are supported only by "
            "profile='experimental-v1'"
        )
    if profile != "formal-v1" and (
        max_recall_units != CompactionConfig.max_recall_units
        or max_archive_bytes != 0
        or summary_key_path is not None
    ):
        raise ValueError(
            "max_recall_units, max_archive_bytes and summary_key_path are supported only "
            "by profile='formal-v1'"
        )
    # A full registry refuses the start before it creates anything; this also
    # closes expired sessions, so an expired session's archive lease is
    # released and its owner can resume without waiting for the reaper.
    _REGISTRY.check_capacity()
    resolved_wal_path = _resolve_wal_path(wal_path)
    if resume_wal and resolved_wal_path is None:
        raise ValueError("resume_wal=true requires wal_path")
    if resume_wal and resolved_wal_path is not None and not Path(resolved_wal_path).is_file():
        raise FileNotFoundError(f"compaction archive does not exist: {resolved_wal_path}")
    if resolved_wal_path is not None and Path(resolved_wal_path).exists():
        if not resume_wal:
            raise ValueError(
                "compaction archive already exists; set resume_wal=true or choose a new path"
            )
        _require_arc_archive(resolved_wal_path, profile)
    if profile == "formal-v1":
        session_config = CompactionConfig(
            profile="formal-v1",
            archive_path=resolved_wal_path,
            keep_recent=keep_recent,
            result_max_chars=result_max_chars,
            summary_max_chars=summary_max_chars,
            max_recall_units=max_recall_units,
            max_archive_bytes=max_archive_bytes,
            recalls_per_step=recall_per_step,
            summary_key_path=summary_key_path,
        )
    else:
        session_config = ArcEngineConfig(
            keep_recent=keep_recent,
            result_max_chars=(
                _ENGINE_DEFAULTS.result_max_chars if result_max_chars is None else result_max_chars
            ),
            summary_max_chars=(
                _ENGINE_DEFAULTS.summary_max_chars
                if summary_max_chars is None
                else summary_max_chars
            ),
            recall_per_step=(
                _ENGINE_DEFAULTS.recall_per_step if recall_per_step is None else recall_per_step
            ),
            recall_budget_chars=recall_budget_chars,
            recall_max_chars=recall_max_chars,
            wal_path=resolved_wal_path,
        )
    archive_lease = reserve_archive(resolved_wal_path)
    engine: Any = None
    try:
        if profile == "formal-v1":
            assert isinstance(session_config, CompactionConfig)
            engine = ManagedCompactionRunner(session_config)
            engine.attach_archive_lease(archive_lease)
            if resolved_wal_path is not None:
                assert engine.archive is not None
                engine.archive.bind_owner(tenant_id)
        else:
            assert isinstance(session_config, ArcEngineConfig)
            engine = (
                ManagedArcEngine.from_wal(resolved_wal_path, session_config)
                if resume_wal and resolved_wal_path is not None
                else ManagedArcEngine(session_config)
            )
            engine.attach_archive_lease(archive_lease)
        handle = _REGISTRY.create(
            engine,
            tenant_id=tenant_id,
            ttl_seconds=ttl_seconds,
            require_token=require_session_token,
        )
    except Exception:
        if engine is not None:
            engine.close()
        elif archive_lease is not None:
            archive_lease.release()
        raise
    return {
        "session_id": handle.session_id,
        "session_token": handle.session_token,
        "tenant_id": handle.tenant_id,
        "expires_in_seconds": handle.expires_in_seconds,
        "auth_required": handle.auth_required,
        "profile": profile,
        "system_prompt_snippet": engine.system_prompt_snippet(),
        "restored_observations": _store(engine).n_records if resume_wal else 0,
    }


def compaction_close_session(
    session_id: str,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
) -> Dict[str, Any]:
    """Close a session, flush its WAL, and free its store."""
    _REGISTRY.close(
        session_id,
        session_token=session_token,
        tenant_id=tenant_id,
    )
    return {"closed": session_id}


def compaction_begin_step(
    session_id: str,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
) -> Dict[str, Any]:
    """Mark a step boundary: advance the step counter and reset the
    per-step recall budget.

    Call once per LLM response when the integration wants precise
    ``recall_per_step`` semantics.  ``compaction_record_observation``
    also marks a boundary (an execution implies a new step), so
    integrations that record every execution can skip this tool.
    """
    with _lease_engine(session_id, session_token, tenant_id) as engine:
        return {"step": engine.begin_step()}


def compaction_record_observation(
    session_id: str,
    command: str,
    content: str,
    returncode: int = 0,
    advance_step: bool = True,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
    source_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Store an executed action's output verbatim in the session store.

    Call after every environment execution.  The returned ``obs_id`` is
    the stable handle citations and recalls use.  Recording also marks a
    step boundary (resetting the per-step recall budget), since an
    execution means the previous LLM response is complete.  Set
    ``advance_step=false`` for sibling results from one parallel tool-call
    response, or when ``compaction_begin_step`` was already called explicitly.

    Args:
        session_id: Session from ``compaction_start_session``.
        command: The action that produced the observation.
        content: Raw observation body (stored losslessly).
        returncode: Exit status, if applicable.
        advance_step: Advance/reset the ARC response-step counter before
            recording.  Defaults to true for backward compatibility.
    """
    if not isinstance(command, str) or not command:
        raise ValueError("command must be a non-empty string")
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    if not isinstance(returncode, int) or isinstance(returncode, bool):
        raise ValueError("returncode must be an integer")
    if not isinstance(advance_step, bool):
        raise ValueError("advance_step must be a boolean")
    with _lease_engine(session_id, session_token, tenant_id) as engine:
        if advance_step:
            engine.begin_step()
        if isinstance(engine, CompactionRunner):
            rec = engine.record_observation(
                command=command,
                content=content,
                source_key=source_key,
                returncode=returncode,
            )
        else:
            rec = engine.record_observation(
                command=command, content=content, returncode=returncode
            )
        rendering, cited = render_archived(
            rec,
            result_max_chars=engine.config.result_max_chars,
            citation_head_chars=engine.config.citation_head_chars,
            citation_tail_chars=engine.config.citation_tail_chars,
        )
        out = {
            "obs_id": rec.obs_id,
            "char_count": rec.char_count,
            "line_count": rec.line_count,
            "will_be_cited": cited,
        }
        if cited:
            out["replacement_content"] = rendering
        return out


def compaction_compact_messages(
    session_id: str,
    messages: List[Dict[str, Any]],
    max_chars: int = 0,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
) -> Dict[str, Any]:
    """Compact a message buffer with the session's citation-rich operator.

    Observation messages must carry the ``_obs_id`` returned by
    ``compaction_record_observation`` for their bodies to be preserved
    as recall-able citations; untagged long observations fall back to
    the legacy drop behaviour.

    Args:
        session_id: Session from ``compaction_start_session``.
        messages: Provider message/item list.  Leading system/developer
            instructions and the first user task are kept intact.
        max_chars: When > 0, shrink until the total content length fits
            this budget (proactive mode).  When 0, apply one reactive
            compaction pass.

    Returns:
        ``messages`` (the compacted buffer) and ``total_chars``.
    """
    # The JSON schema is not enforced by the server; validate the shape
    # here (system boundary) so a malformed client payload gets a clear
    # error instead of an AttributeError from deep inside the compactor.
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("messages must be a list of objects ({role, content, ...})")
    for index, message in enumerate(messages):
        role = message.get("role")
        item_type = message.get("type") or message.get("kind")
        if role is not None and not isinstance(role, str):
            raise ValueError(f"messages[{index}].role must be a string when provided")
        if role is None and not isinstance(item_type, str):
            raise ValueError(
                f"messages[{index}] must have a string role, type, or kind discriminator"
            )
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list, dict)):
            raise ValueError(
                f"messages[{index}].content must be text, content blocks, an object, or null"
            )
        if "_obs_id" in message and not isinstance(message["_obs_id"], str):
            raise ValueError(f"messages[{index}]._obs_id must be a string")
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 0:
        raise ValueError("max_chars must be a non-negative integer")
    with _lease_engine(session_id, session_token, tenant_id) as engine:
        if max_chars > 0:
            out = engine.enforce_char_budget(messages, max_chars)
        else:
            out = engine.compact(messages)
        return {
            "messages": out,
            "total_chars": total_text_chars(out),
            "n_messages": len(out),
        }


def compaction_handle_action(
    session_id: str,
    action: str,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
) -> Dict[str, Any]:
    """Intercept a raw LLM action; serve it if it is a recall.

    Text-protocol variant for frameworks that pass the LLM's action
    string through before executing it.

    The ``recall_per_step`` budget is charged across consecutive recalls
    and resets at the next step boundary (``compaction_begin_step`` or
    ``compaction_record_observation``) — this tool deliberately does NOT
    reset it, otherwise the budget could never trigger over MCP.

    Returns:
        ``handled=False`` when the action is not a recall (execute it
        normally).  ``handled=True`` with ``content`` (inject as a
        user-role observation) on success, or with ``error`` (feed back
        to the LLM) when the recall could not be served.
    """
    if not isinstance(action, str):
        raise ValueError("action must be a string")
    with _lease_engine(session_id, session_token, tenant_id) as engine:
        scratch: List[Dict[str, Any]] = []
        try:
            outcome = engine.handle_action(action, scratch)
        except (RecallError, FormalArcError, ValueError) as exc:
            return {"handled": True, "error": str(exc)}
        if outcome is None:
            return {"handled": False}
        if not isinstance(engine, CompactionRunner):
            return {
                "handled": True,
                "kind": outcome.kind,
                "obs_id": outcome.obs_id,
                "content": outcome.message["content"],
                "evicted_obs_ids": list(outcome.evicted_obs_ids),
            }
        return {
            "handled": True,
            "kind": outcome.kind,
            "obs_id": outcome.obs_id,
            "content": outcome.body,
            "exact": outcome.exact,
            "metadata": dict(outcome.metadata),
            "evicted_obs_ids": [],
        }


def compaction_recall(
    session_id: str,
    obs_id: str,
    recall_kind: str = "full",
    chunk_index: Optional[int] = None,
    range_start: Optional[int] = None,
    range_end: Optional[int] = None,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
    text: Optional[str] = None,
    context: int = 0,
    ignore_case: bool = False,
    first_line: Optional[int] = None,
    last_line: Optional[int] = None,
) -> Dict[str, Any]:
    """Recall a stored observation by id (MCP-native recall).

    The tool-call equivalent of the ``_recall §<id>`` /
    ``_recall_meta §<id>`` text protocol, for platforms whose LLM calls
    MCP tools directly.  Inject the returned ``content`` into the
    conversation as a user-role observation.  Shares the per-step recall
    budget with ``compaction_handle_action`` (see there for the step
    boundary semantics).

    Args:
        session_id: Session from ``compaction_start_session``.
        obs_id: The ``§<obs_id>`` handle shown in a citation, with or
            without the section sign, in either case.
        recall_kind: ``"search"`` lists every line containing ``text``
            (literal) with ``context`` lines around each match, and
            ``"lines"`` reads ``first_line`` to ``last_line`` (default: the
            whole output), and ``"range"`` the half-open character range
            ``range_start`` to ``range_end``; in ``formal-v1`` sessions these
            never refuse a long result but return what fits and end with the
            call that continues. ``"full"`` returns the verbatim body,
            ``"meta"`` bounded metadata, and ``"chunk"`` one deterministic
            chunk.  (Named
            ``recall_kind``, not
            ``kind``: several agent-framework MCP clients — e.g. the
            OpenHands SDK, which reserves ``kind`` as the discriminator
            field on every dynamically generated tool-call model —
            crash if a tool parameter is literally named ``kind``.)
    """
    obs_id = _observation_handle(obs_id)
    if recall_kind not in _RECALL_KINDS:
        raise ValueError(
            f"recall_kind must be one of {', '.join(map(repr, _RECALL_KINDS))}, "
            f"got {recall_kind!r}"
        )
    if recall_kind == "range" and (
        not isinstance(range_start, int)
        or isinstance(range_start, bool)
        or not isinstance(range_end, int)
        or isinstance(range_end, bool)
        or range_start < 0
        or range_end < range_start
    ):
        raise ValueError("range recall requires 0 <= range_start <= range_end")
    if recall_kind in ("search", "lines", "range"):
        served = _serve_recall(
            session_id,
            obs_id,
            recall_kind,
            session_token=session_token,
            tenant_id=tenant_id,
            text=text,
            context=context,
            ignore_case=ignore_case,
            first_line=first_line,
            last_line=last_line,
            chars=(range_start, range_end) if recall_kind == "range" else None,
        )
        # An experimental session serves exact ranges through the text protocol.
        if served is not None:
            return served
    if recall_kind == "chunk":
        if not isinstance(chunk_index, int) or isinstance(chunk_index, bool) or chunk_index < 0:
            raise ValueError("chunk_index must be a non-negative integer for chunk recall")
        action = f"_recall_chunk \u00a7{obs_id} {chunk_index}"
    elif recall_kind == "range":
        action = f"_recall_range \u00a7{obs_id} {range_start}:{range_end}"
    else:
        verb = "_recall" if recall_kind == "full" else "_recall_meta"
        action = f"{verb} \u00a7{obs_id}"
    result = compaction_handle_action(
        session_id,
        action,
        session_token,
        tenant_id,
    )
    if "error" in result:
        return {"found": False, "error": result["error"]}
    return {
        "found": True,
        "obs_id": result["obs_id"],
        "recall_kind": result["kind"],
        "content": result["content"],
        "evicted_obs_ids": result.get("evicted_obs_ids", []),
    }


def _observation_handle(obs_id: object) -> str:
    """Return the handle ``obs_id`` names, as the recall grammar spells it.

    A citation shows ``§<obs_id>``, so the section sign may be copied with
    it. Handles are case-insensitive in the archive; the grammar is not.
    """
    handle = obs_id[1:] if isinstance(obs_id, str) and obs_id.startswith("§") else obs_id
    if not is_observation_handle(handle):
        raise ValueError(
            f"obs_id must be the {MIN_HANDLE_HEX_CHARS}-{MAX_HANDLE_HEX_CHARS} hexadecimal "
            "characters a citation shows after §"
        )
    return handle.lower()


def _serve_recall(
    session_id: str,
    obs_id: str,
    recall_kind: str,
    *,
    session_token: Optional[str],
    tenant_id: str,
    text: Optional[str],
    context: int,
    ignore_case: bool,
    first_line: Optional[int],
    last_line: Optional[int],
    chars: Optional[tuple[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Serve a search or a paged read; ``content`` ends with any continuation.

    Returns ``None`` for a character range in a session without the
    formal-v1 service, which the text protocol serves instead.
    """
    for name, value in (("first_line", first_line), ("last_line", last_line)):
        if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
            raise ValueError(f"{name} must be an integer")
    if recall_kind == "search" and (not isinstance(text, str) or not text):
        raise ValueError("search recall requires a non-empty text")
    lines = None
    if recall_kind == "lines" and (first_line is not None or last_line is not None):
        lines = (1 if first_line is None else first_line, last_line)
    with _lease_engine(session_id, session_token, tenant_id) as engine:
        if not isinstance(engine, CompactionRunner) or engine.service is None:
            if chars is not None:
                return None
            return {"found": False, "error": f"{recall_kind} recall requires a formal-v1 session"}
        try:
            body, note = engine.serve_recall(
                obs_id,
                syntax=_mcp_syntax(obs_id),
                grep=text if recall_kind == "search" else None,
                lines=lines,
                chars=chars,
                context=context,
                ignore_case=ignore_case,
            )
        except (FormalArcError, ValueError) as exc:
            return {"found": False, "error": str(exc)}
    separator = "" if note is None or not body or body.endswith("\n") else "\n"
    return {
        "found": True,
        "obs_id": obs_id,
        "recall_kind": recall_kind,
        "content": body if note is None else f"{body}{separator}{note}",
        "evicted_obs_ids": [],
    }


def _mcp_syntax(obs_id: str) -> RecallSyntax:
    """Spell a continuation as the ``compaction_recall`` call that reads that part."""
    call = f'compaction_recall(obs_id="{obs_id}", recall_kind='
    return RecallSyntax(
        lines=lambda first, last: f'{call}"lines", first_line={first}, last_line={last})',
        chars=lambda start, end: f'{call}"range", range_start={start}, range_end={end})',
    )


def compaction_list_observations(
    session_id: str,
    cursor: int = 0,
    limit: int = 20,
    query: Optional[str] = None,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
) -> Dict[str, Any]:
    """Return a bounded index into the lossless store.

    A strict summary cap cannot keep an unbounded number of citation handles
    visible.  This operation lets MCP/host integrations rediscover handles
    without dumping the entire store back into model context.  ``query``
    case-insensitively filters command signatures, allowing the model to map a
    requested file/command to an old bare handle before recalling its body.
    The formal profile is stable occurrence-sequence order; the compatibility
    profile retains its historical newest-first offset order.
    """
    if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0:
        raise ValueError("cursor must be a non-negative integer")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer between 1 and 100")
    if query is not None and (not isinstance(query, str) or len(query) > 200):
        raise ValueError("query must be a string up to 200 characters or null")
    with _lease_engine(session_id, session_token, tenant_id) as engine:
        store = _store(engine)
        if isinstance(engine, CompactionRunner):
            assert engine.service is not None
            formal_page = engine.service.catalog(
                after_sequence=(None if cursor == 0 else cursor - 1),
                limit=limit,
                query=query or "",
            )
            return {
                "observations": [
                    {
                        "obs_id": record.obs_id,
                        "cmd_signature": record.cmd_signature[:200],
                        "returncode": record.returncode,
                        "line_count": record.line_count,
                        "char_count": record.char_count,
                        "created_step": record.created_step,
                    }
                    for record in formal_page.items
                ],
                "next_cursor": (
                    formal_page.items[-1].sequence + 1
                    if formal_page.has_more and formal_page.items
                    else None
                ),
                "total": store.catalog_count(query=query or ""),
            }
        ids = store.known_ids()
        if query:
            needle = query.casefold()
            ids = [
                obs_id
                for obs_id in ids
                if (record := store.get(obs_id)) is not None
                and needle in record.cmd_signature.casefold()
            ]
        selected_ids = list(reversed(ids))[cursor : cursor + limit]
        page = [store.get(obs_id) for obs_id in selected_ids]
        observations = [
            {
                "obs_id": record.obs_id,
                "cmd_signature": record.cmd_signature[:200],
                "returncode": record.returncode,
                "line_count": record.line_count,
                "char_count": record.char_count,
                "created_step": record.created_step,
            }
            for record in page
            if record is not None
        ]
        next_cursor = cursor + len(page)
        return {
            "observations": observations,
            "next_cursor": next_cursor if next_cursor < len(ids) else None,
            "total": len(ids),
        }


def compaction_verify_value(
    session_id: str,
    value: str,
    prefix: Optional[str] = None,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
    match_mode: str = "substring",
    obs_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Anti-confabulation guard: did ``value`` appear in any observation?

    Before committing an agent's final answer, check that the value
    actually occurred verbatim in the session's lossless store.  When it
    did not, the agent is likely confabulating (e.g. copying a
    similar-looking value from the wrong observation) and should
    ``_recall`` the relevant citation instead.

    Args:
        session_id: Session from ``compaction_start_session``.
        value: The exact value the agent is about to submit.
        prefix: Optional literal prefix that must immediately precede
            the value in the observation (e.g. ``"trace-key: "``),
            eliminating false-passes on coincidental substrings.
        match_mode: ``"substring"`` for backward compatibility or
            ``"exact_line"`` to reject partial-line coincidences.
        obs_id: Optionally restrict verification to one recalled occurrence.

    Returns:
        ``seen`` plus, when False, the most recent ``candidate_obs_ids``
        the agent could recall to find the correct value.
    """
    if not isinstance(value, str) or not value:
        raise ValueError("value must be a non-empty string")
    if prefix is not None and not isinstance(prefix, str):
        raise ValueError("prefix must be a string or null")
    if match_mode not in {"substring", "exact_line"}:
        raise ValueError("match_mode must be 'substring' or 'exact_line'")
    if obs_id is not None:
        obs_id = _observation_handle(obs_id)
    phrase = (prefix or "") + value
    if match_mode == "exact_line" and ("\n" in phrase or "\r" in phrase):
        raise ValueError("exact_line verification requires a single-line prefix and value")
    with _lease_engine(session_id, session_token, tenant_id) as engine:
        store = _store(engine)
        if obs_id is not None:
            if not store.has(obs_id):
                raise ValueError(f"unknown observation id: §{obs_id}")
            record = store.get(obs_id)
            if match_mode == "exact_line":
                seen = phrase in split_logical_lines(record.full_content)
            else:
                seen = phrase in record.full_content
        elif match_mode == "exact_line":
            seen = store.contains_exact_line(phrase)
        elif prefix:
            seen = store.contains_value_with_prefix(prefix, value)
        else:
            seen = store.contains_value(value)
        out: Dict[str, Any] = {
            "seen": seen,
            "match_mode": match_mode,
            "obs_id": obs_id,
        }
        if not seen:
            recent = (
                store.recent_ids(5)
                if isinstance(engine, CompactionRunner)
                else store.known_ids()[-5:]
            )
            out["candidate_obs_ids"] = recent[::-1]
            out["hint"] = (
                "The value does not appear verbatim"
                + (" after the given prefix" if prefix else "")
                + (
                    f" in §{obs_id}"
                    if obs_id
                    else f" in any of the {store.n_records} stored observations"
                )
                + ". Do not guess — recall the observation that contains the "
                "answer and copy it exactly."
            )
        return out


def compaction_session_stats(
    session_id: str,
    session_token: Optional[str] = None,
    tenant_id: str = "default",
) -> Dict[str, Any]:
    """Telemetry for a session: store size, compactions, recalls, evictions."""
    with _lease_engine(session_id, session_token, tenant_id) as engine:
        store = _store(engine)
        if isinstance(engine, CompactionRunner):
            n_compactions = engine.compactions
            n_recalls = store.stats().recall_count
            n_evictions = 0
            in_context = []
            profile = engine.profile
        else:
            n_compactions = len(engine.compaction_log)
            n_recalls = len(engine.recall_log)
            n_evictions = len(engine.eviction_log)
            in_context = list(engine.in_context_obs.keys())
            profile = "experimental-v1"
        return {
            "profile": profile,
            "step": engine.step,
            "n_observations": store.n_records,
            "n_compactions": n_compactions,
            "n_recalls": n_recalls,
            "n_evictions": n_evictions,
            "in_context_obs": in_context,
            "known_obs_ids": (
                store.recent_ids(100)
                if isinstance(engine, CompactionRunner)
                else store.known_ids()[-100:]
            ),
            "known_obs_ids_truncated": max(0, store.n_records - 100),
        }


_MESSAGES_SCHEMA = {
    "type": "array",
    "description": (
        "Provider message/item list. Supports role/content messages, OpenAI Responses "
        "items, Anthropic content blocks, and optional _obs_id tags."
    ),
    "items": {"type": "object"},
}

_SESSION_AUTH_PROPERTIES = {
    "session_token": {
        "type": "string",
        "minLength": 1,
        "maxLength": 128,
        "description": "Opaque secret returned by compaction_start_session.",
    },
    "tenant_id": {
        "type": "string",
        "minLength": 1,
        "maxLength": MAX_TENANT_CHARS,
        "default": "default",
        "description": "Tenant binding selected when the session was created.",
    },
}

_OBS_ID_SCHEMA = {
    "type": "string",
    "minLength": MIN_HANDLE_HEX_CHARS,
    "maxLength": 128,
    "description": "The handle a citation shows as §<obs_id>, with or without the §.",
}

_COMPACTION_OUTPUT_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "compaction_start_session": {
        "type": "object",
        "required": ["session_id", "session_token", "profile", "auth_required"],
        "properties": {
            "session_id": {"type": "string"},
            "session_token": {"type": "string"},
            "tenant_id": {"type": "string"},
            "profile": {"type": "string"},
            "auth_required": {"type": "boolean"},
            "expires_in_seconds": {"type": "integer"},
            "system_prompt_snippet": {"type": "string"},
            "restored_observations": {"type": "integer"},
        },
    },
    "compaction_close_session": {
        "type": "object",
        "required": ["closed"],
        "properties": {"closed": {"type": "string"}},
    },
    "compaction_begin_step": {
        "type": "object",
        "required": ["step"],
        "properties": {"step": {"type": "integer"}},
    },
    "compaction_record_observation": {
        "type": "object",
        "required": ["obs_id", "char_count", "line_count", "will_be_cited"],
        "properties": {
            "obs_id": {"type": "string"},
            "char_count": {"type": "integer"},
            "line_count": {"type": "integer"},
            "will_be_cited": {"type": "boolean"},
            "replacement_content": {"type": "string"},
        },
    },
    "compaction_compact_messages": {
        "type": "object",
        "required": ["messages", "total_chars", "n_messages"],
        "properties": {
            "messages": _MESSAGES_SCHEMA,
            "total_chars": {"type": "integer"},
            "n_messages": {"type": "integer"},
        },
    },
    "compaction_handle_action": {
        "type": "object",
        "required": ["handled"],
        "properties": {
            "handled": {"type": "boolean"},
            "kind": {"type": "string"},
            "obs_id": {"type": ["string", "null"]},
            "content": {"type": "string"},
            "exact": {"type": "boolean"},
            "metadata": {"type": "object"},
            "error": {"type": "string"},
            "evicted_obs_ids": {"type": "array", "items": {"type": "string"}},
        },
    },
    "compaction_recall": {
        "type": "object",
        "required": ["found"],
        "properties": {
            "found": {"type": "boolean"},
            "obs_id": {"type": "string"},
            "recall_kind": {"type": "string"},
            "content": {"type": "string"},
            "error": {"type": "string"},
            "evicted_obs_ids": {"type": "array", "items": {"type": "string"}},
        },
    },
    "compaction_list_observations": {
        "type": "object",
        "required": ["observations", "next_cursor", "total"],
        "properties": {
            "observations": {"type": "array", "items": {"type": "object"}},
            "next_cursor": {"type": ["integer", "null"]},
            "total": {"type": "integer"},
        },
    },
    "compaction_verify_value": {
        "type": "object",
        "required": ["seen"],
        "properties": {
            "seen": {"type": "boolean"},
            "match_mode": {"type": "string"},
            "obs_id": {"type": ["string", "null"]},
            "candidate_obs_ids": {"type": "array", "items": {"type": "string"}},
            "hint": {"type": "string"},
        },
    },
    "compaction_session_stats": {
        "type": "object",
        "required": ["profile", "step", "n_observations"],
        "properties": {
            "profile": {"type": "string"},
            "step": {"type": "integer"},
            "n_observations": {"type": "integer"},
            "n_compactions": {"type": "integer"},
            "n_recalls": {"type": "integer"},
            "n_evictions": {"type": "integer"},
            "in_context_obs": {"type": "array", "items": {"type": "string"}},
            "known_obs_ids": {"type": "array", "items": {"type": "string"}},
            "known_obs_ids_truncated": {"type": "integer"},
        },
    },
}


def _session_required(require_session_token: bool, *names: str) -> list[str]:
    required = ["session_id", *names]
    if require_session_token:
        required.append("session_token")
    return required


def build_compaction_tools(
    *,
    require_session_token: bool = True,
    profile: str = "formal-v1",
    tenant: Optional[str] = None,
    summary_key_path: Optional[str] = None,
) -> List[ToolDefinition]:
    """Return the ARC compaction :class:`ToolDefinition` list.

    ``tenant`` pins every tool to one tenant chosen by the server operator.
    ``tenant_id`` is otherwise a tool argument, which the model may fill in,
    so it separates cooperating agents but is not a boundary on its own.
    ``summary_key_path`` keeps the summary key of every ``formal-v1`` session
    in one server-owned file, so a session resumed after a restart trusts its
    earlier summaries.
    """
    if not isinstance(require_session_token, bool):
        raise TypeError("require_session_token must be a boolean")
    if tenant is not None:
        validate_tenant(tenant, "tenant")
    if profile not in ("experimental-v1", "formal-v1"):
        raise ValueError("profile must be 'experimental-v1' or 'formal-v1'")
    if summary_key_path is not None and profile != "formal-v1":
        raise ValueError("summary_key_path is supported only by profile='formal-v1'")

    # Settings only the other profile reads are neither offered nor accepted.
    other_profile_settings = (
        ("recall_budget_chars", "recall_max_chars")
        if profile == "formal-v1"
        else ("max_recall_units", "max_archive_bytes")
    )

    def start_session(**arguments: Any) -> Dict[str, Any]:
        return compaction_start_session(
            **arguments,
            require_session_token=require_session_token,
            profile=profile,
            summary_key_path=summary_key_path,
        )

    # The operator fixes the profile, the token requirement and the key file. The signature
    # the servers bind arguments to leaves them out, so a call that names one
    # is answered with invalid params instead of being overridden in silence.
    fixed = ("require_session_token", "profile", "summary_key_path", *other_profile_settings)
    signature = inspect.signature(compaction_start_session)
    start_session.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=[value for name, value in signature.parameters.items() if name not in fixed]
    )
    start_properties: Dict[str, Any] = {
        **{
            name: {"type": "integer", "default": getattr(_ENGINE_DEFAULTS, name)}
            for name in ("keep_recent", "recall_budget_chars", "recall_max_chars")
        },
        "result_max_chars": {
            "type": ["integer", "null"],
            "minimum": 0,
            "default": None,
            "description": (
                "Observations at most this long stay verbatim in a summary; "
                "null keeps one verbatim when that is no longer than citing "
                f"it (experimental-v1: {_ENGINE_DEFAULTS.result_max_chars})."
            ),
        },
        "summary_max_chars": {
            "type": ["integer", "null"],
            "minimum": 0,
            "default": None,
            "description": (
                "Character bound on a compaction summary, 0 for none; null bounds a "
                "formal-v1 summary to one page and keeps the engine's bound "
                f"({_ENGINE_DEFAULTS.summary_max_chars}) for experimental-v1."
            ),
        },
        "recall_per_step": {
            "type": ["integer", "null"],
            "minimum": 0,
            "default": None,
            "description": (
                "Recalls served between step boundaries; null sets no "
                "bound for formal-v1 sessions."
            ),
        },
        "wal_path": {"type": "string", "maxLength": 4096},
        "resume_wal": {"type": "boolean", "default": False},
        "max_recall_units": {
            "type": "integer",
            "minimum": 1,
            "default": CompactionConfig.max_recall_units,
        },
        "max_archive_bytes": {
            "type": "integer",
            "minimum": 0,
            "default": CompactionConfig.max_archive_bytes,
            "description": (
                "Exact UTF-8 body quota for the formal archive; "
                "0 leaves quota policy to the deployment."
            ),
        },
        "tenant_id": _SESSION_AUTH_PROPERTIES["tenant_id"],
        "ttl_seconds": {
            "type": "integer",
            "minimum": 0,
            "default": 0,
            "description": "Idle seconds before the session closes; 0 = never.",
        },
    }
    for name in other_profile_settings:
        del start_properties[name]

    tools = [
        ToolDefinition(
            name="compaction_start_session",
            description=(
                f"Start an ARC {profile} context-compaction session for one agent. "
                "Returns a session_id and a system-prompt snippet that "
                "teaches the LLM the _recall protocol. ARC preserves long "
                "observations losslessly and replaces them with bounded "
                "citations on compaction instead of dropping them."
            ),
            input_schema={"type": "object", "properties": start_properties},
            handler=start_session,
        ),
        ToolDefinition(
            name="compaction_close_session",
            description="Close an ARC compaction session and free its store.",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token),
            },
            handler=compaction_close_session,
        ),
        ToolDefinition(
            name="compaction_begin_step",
            description=(
                "Mark a step boundary (one LLM response): advances the step "
                "counter and resets the per-step recall budget. Optional — "
                "compaction_record_observation also marks a boundary."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token),
            },
            handler=compaction_begin_step,
        ),
        ToolDefinition(
            name="compaction_record_observation",
            description=(
                "Store an executed action's output verbatim in the session's "
                "lossless store. Call after every environment execution; the "
                "returned obs_id is the handle used by citations and recalls."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    "command": {"type": "string", "minLength": 1},
                    "content": {"type": "string"},
                    "returncode": {"type": "integer", "default": 0},
                    "advance_step": {"type": "boolean", "default": True},
                    "source_key": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_SOURCE_KEY_CHARS,
                        "description": "Unique host tool-call/event identifier.",
                    },
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token, "command", "content"),
            },
            handler=compaction_record_observation,
        ),
        ToolDefinition(
            name="compaction_compact_messages",
            description=(
                "Compact a message buffer with the ARC citation-rich "
                "operator. Long observations tagged with _obs_id become "
                "bounded recall-able citations instead of being dropped. "
                "Set max_chars > 0 to shrink until the buffer fits."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    "messages": _MESSAGES_SCHEMA,
                    "max_chars": {"type": "integer", "default": 0},
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token, "messages"),
            },
            handler=compaction_compact_messages,
        ),
        ToolDefinition(
            name="compaction_handle_action",
            description=(
                "Intercept a raw LLM action string before execution. A recall "
                "command is served from the lossless store (handled=true, inject "
                "content): `_recall §<id>` and `_recall_meta §<id>`, and in "
                "formal-v1 sessions also `_recall_chunk §<id> N`, "
                "`_recall_range §<id> START:END`, `_catalog [CURSOR [LIMIT]]` and "
                "`_catalog find TEXT`. Anything else returns handled=false and "
                "should be executed normally."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    "action": {"type": "string"},
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token, "action"),
            },
            handler=compaction_handle_action,
        ),
        ToolDefinition(
            name="compaction_recall",
            description=(
                "Read back, exactly, an output a §<obs_id> citation names. To find "
                "something, use recall_kind='search' with text: one call returns every "
                "matching line with its number. To read, use recall_kind='lines' with "
                "first_line and last_line (or 'range' with range_start and range_end for "
                "characters); a long read is paged and ends with the call that continues "
                "it. recall_kind='full' returns the verbatim body when it "
                "fits one recall; 'meta' returns only the bounded metadata preview."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    "obs_id": _OBS_ID_SCHEMA,
                    "recall_kind": {
                        "type": "string",
                        "enum": list(_RECALL_KINDS),
                        "default": "full",
                    },
                    "text": {"type": "string", "minLength": 1},
                    "context": {"type": "integer", "minimum": 0, "default": 0},
                    "ignore_case": {"type": "boolean", "default": False},
                    "first_line": {"type": "integer", "minimum": 1},
                    "last_line": {"type": "integer", "minimum": 1},
                    "chunk_index": {"type": "integer", "minimum": 0},
                    "range_start": {"type": "integer", "minimum": 0},
                    "range_end": {"type": "integer", "minimum": 0},
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token, "obs_id"),
            },
            handler=compaction_recall,
        ),
        ToolDefinition(
            name="compaction_list_observations",
            description=(
                "List a bounded page of stored observation handles and metadata "
                "without bodies. Use this to rediscover handles omitted by a "
                "strict ARC summary cap without re-expanding observation bodies."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    "cursor": {"type": "integer", "minimum": 0, "default": 0},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20,
                    },
                    "query": {
                        "type": "string",
                        "maxLength": 200,
                        "description": (
                            "Optional case-insensitive substring of the original "
                            "command/path used to find a bare or omitted handle; "
                            "formal-v1 sessions also match handles and tags."
                        ),
                    },
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token),
            },
            handler=compaction_list_observations,
        ),
        ToolDefinition(
            name="compaction_verify_value",
            description=(
                "Anti-confabulation guard: check that a value the agent is "
                "about to submit appeared verbatim in some stored "
                "observation. Returns seen=false with candidate obs_ids to "
                "recall when it did not. Optionally require a literal "
                "prefix (e.g. 'trace-key: ') to precede the value, use an "
                "exact-line match, or bind the claim to one observation ID."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    "value": {"type": "string", "minLength": 1},
                    "prefix": {"type": "string"},
                    "match_mode": {
                        "type": "string",
                        "enum": ["substring", "exact_line"],
                        "default": "substring",
                    },
                    "obs_id": _OBS_ID_SCHEMA,
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token, "value"),
            },
            handler=compaction_verify_value,
        ),
        ToolDefinition(
            name="compaction_session_stats",
            description=(
                "Telemetry for an ARC compaction session: observations "
                "stored, compactions, recalls, evictions, live obs_ids."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "minLength": 12, "maxLength": 12},
                    **_SESSION_AUTH_PROPERTIES,
                },
                "required": _session_required(require_session_token),
            },
            handler=compaction_session_stats,
        ),
    ]
    for tool in tools:
        tool.output_schema = _COMPACTION_OUTPUT_SCHEMAS[tool.name]
        properties = tool.input_schema["properties"]
        if tenant is not None and "tenant_id" in properties:
            properties["tenant_id"] = {
                **properties["tenant_id"],
                "enum": [tenant],
                "default": tenant,
            }
            tool.handler = _pinned_to(tenant, tool.handler)
    return tools


def _pinned_to(tenant: str, handler: Callable[..., Any]) -> Callable[..., Any]:
    """Serve ``handler`` for the server's tenant; a call naming another is refused."""

    # ``wraps`` keeps the handler's signature visible, so the servers still
    # answer malformed arguments with invalid-params errors.
    @functools.wraps(handler)
    def pinned(**arguments: Any) -> Any:
        requested = arguments.pop("tenant_id", tenant)
        if requested != tenant:
            raise PermissionError(f"this server serves tenant {tenant!r} only")
        return handler(**arguments, tenant_id=tenant)

    return pinned

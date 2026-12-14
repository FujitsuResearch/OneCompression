"""Optional OpenHands SDK adapter for ARC compaction and recall.

This module is intentionally not imported by :mod:`onecomp.compaction.adapters`:
OneComp's core has no OpenHands dependency.  Import it explicitly in an
OpenHands environment (``pip install openhands-sdk``, 1.36 or newer) and wire
the condenser and its recall tools together::

    condenser = OpenHandsArcCondenser(wal_path="arc.sqlite3")
    agent = Agent(llm=llm, tools=[*my_tools, *condenser.tools()], condenser=condenser)

The condenser emits a native OpenHands :class:`Condensation`; consequently the
forgotten events are genuinely removed from the model view.  The paired recall
tools share the condenser's in-process lossless store, avoiding the common but
incorrect pattern where an MCP tool returns a shorter copy while the host keeps
its original private history unchanged.

OpenHands rebuilds a condenser from persisted state when it resumes or forks a
conversation, then discards that copy for the agent the caller supplies.  A
condenser therefore joins its runtime only when first used (a condensation, a
recall, or :attr:`OpenHandsArcCondenser.engine`).  Condensers with one
``runtime_id`` and one configuration share an engine, which closes with the
last of them, through :meth:`OpenHandsArcCondenser.close` or garbage
collection.  A condenser with a new configuration for a persisted archive
takes the archive over once the previous engine is idle, so one archive file
never has two live engines in a process.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import threading
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, ClassVar, Literal, Optional
from uuid import uuid4

try:
    from openhands.sdk.context.condenser import LLMSummarizingCondenser, RollingCondenser
    from openhands.sdk.context.condenser.base import (
        CondensationRequirement,
        NoCondensationAvailableException,
    )
    from openhands.sdk.context.condenser.utils import (
        get_suffix_length_for_token_reduction,
        get_total_token_count,
    )
    from openhands.sdk.context.view import View
    from openhands.sdk.event import (
        AgentErrorEvent,
        Condensation,
        MessageEvent,
        SystemPromptEvent,
        UserRejectObservation,
    )
    from openhands.sdk.llm import LLM
    from openhands.sdk.tool import (
        Action,
        Observation,
        Tool,
        ToolAnnotations,
        ToolDefinition,
        ToolExecutor,
        register_tool,
    )
    from pydantic import Field, PrivateAttr, model_validator
except ImportError as exc:  # pragma: no cover - exercised only without the optional SDK
    raise ImportError(
        "onecomp.compaction.adapters.openhands requires the optional 'openhands-sdk' package"
    ) from exc

from ..compactor import CMD_MAX_CHARS, OBSERVATION_LIST_OPERATION, SUMMARY_HEADER
from ..config import CompactionConfig
from ..formal import FormalArcError, RecallRequiresChunking, bounded_command
from ..formal.protocol import CITATION_RECOVERY_TEXT
from ..protocol import normalise_cmd_signature
from ..recovery import RecallSyntax
from ..runner import CompactionRunner
from .messages import content_to_text, message_role, message_text, non_text_block_types

# Search first: one call finds a line, where paging through a long output
# brings all of it back into the view the condenser just shrank.
_OPENHANDS_RECOVERY_TEXT = (
    'Find lines with arc_recall recall_kind="search" and text; read lines with '
    'recall_kind="lines" (long reads are paged). arc_list_observations lists other outputs.'
)
#: What ``arc_recall`` can do; see :meth:`OpenHandsArcCondenser.recall`.
RecallKind = Literal["search", "lines", "range", "full", "meta", "chunk"]
#: Names the recall tools are registered under with OpenHands.
_RECALL_TOOL_SPEC = "OpenHandsArcRecallTool"
_LIST_TOOL_SPEC = "OpenHandsArcListTool"
#: Hex digits of the deterministic ``llm_response_id`` of a condensation.
_RESPONSE_ID_HEX_CHARS = 16
#: Exit status archived for an error, a rejection, or an ``is_error`` result.
_ERROR_RETURNCODE = 1
_INSTRUCTION_ROLES = frozenset({"system", "developer"})
#: What a recall tool answers once its condenser has been closed.
_UNAVAILABLE = "The ARC archive of this conversation is closed; earlier outputs cannot be read."


def _summarizer_default(name: str, fallback: Any) -> Any:
    """Return OpenHands' summarizing-condenser default for a window field.

    Both condensers then size their windows alike. ``fallback`` applies only
    to an SDK that lacks the field.
    """
    field = LLMSummarizingCondenser.model_fields.get(name)
    if field is None or field.is_required():
        return fallback
    return field.default


class _Runtime:
    """The engine shared by condensers with one ``runtime_id`` and configuration.

    ``lock`` serializes engine operations. A thread holding ``lock`` may take
    ``_RUNTIMES_LOCK``; no thread waits for ``lock`` while holding it.
    """

    def __init__(
        self, runtime_id: str, config: CompactionConfig, archive_key: Optional[str]
    ) -> None:
        self.runtime_id = runtime_id
        self.config = config
        self.archive_key = archive_key
        self.lock = threading.RLock()
        self.holders: dict[object, weakref.ref] = {}
        self.retired = False
        self.engine: Optional[CompactionRunner] = None
        # The latest summary, by text digest: a view holds only the newest
        # condensation's summary, which the next condensation inherits whole.
        self.summary: Optional[tuple[str, dict[str, Any]]] = None

    def open_engine(self) -> CompactionRunner:
        """Open the engine on first use; the caller holds ``lock``."""
        if self.engine is None:
            self.engine = CompactionRunner(self.config)
        return self.engine

    def close_engine(self) -> None:
        """Close the engine if open; the caller holds ``lock``."""
        engine, self.engine = self.engine, None
        self.summary = None
        if engine is not None:
            engine.close()


# Runtimes by runtime_id and by normalized archive path. A runtime stays in
# both maps until its engine is closed, so a successor for the same archive
# is created only after its predecessor has released the file.
_RUNTIMES: dict[str, _Runtime] = {}
_ARCHIVE_RUNTIMES: dict[str, _Runtime] = {}
# The newest condenser that joined each runtime_id. Its recall tools reach it
# after another condenser took its archive over; using it takes the archive back.
_CONDENSERS: weakref.WeakValueDictionary[str, OpenHandsArcCondenser] = (
    weakref.WeakValueDictionary()
)
_RUNTIMES_LOCK = threading.RLock()


def _archive_key(wal_path: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(os.path.expanduser(wal_path))))


def _forget_locked(runtime: _Runtime) -> None:
    if _RUNTIMES.get(runtime.runtime_id) is runtime:
        del _RUNTIMES[runtime.runtime_id]
    if runtime.archive_key is not None and _ARCHIVE_RUNTIMES.get(runtime.archive_key) is runtime:
        del _ARCHIVE_RUNTIMES[runtime.archive_key]


def _shutdown(runtime: _Runtime) -> None:
    """Close a retired runtime after its in-flight operation, then unregister it."""
    with runtime.lock:
        runtime.retired = True
        runtime.close_engine()
    with _RUNTIMES_LOCK:
        _forget_locked(runtime)


def _release_holder(runtime: _Runtime, token: object) -> None:
    """Finalizer of a collected condenser: the last one closes the engine."""
    with _RUNTIMES_LOCK:
        runtime.holders.pop(token, None)
        if runtime.holders or runtime.retired:
            return
        runtime.retired = True
    # Never block inside garbage collection. If an operation is in flight the
    # runtime stays retired, and the next condenser to claim it shuts it down.
    if runtime.lock.acquire(blocking=False):
        try:
            runtime.close_engine()
        finally:
            runtime.lock.release()
        with _RUNTIMES_LOCK:
            _forget_locked(runtime)


class OpenHandsArcCondenser(RollingCondenser):
    """Deterministic ARC condenser for OpenHands SDK 1.36+.

    Unlike an LLM summarizing condenser, this stores tool observations verbatim
    and emits bounded citations without making a second model call.  Token
    pressure is measured as OpenHands' ``LLMSummarizingCondenser`` measures
    it: against the smaller of ``max_tokens`` and the agent LLM's input limit.
    ``max_size``, ``keep_first`` and ``minimum_progress`` default to that
    condenser's values.  System and developer instructions and the first user
    message, the task, are never forgotten: ARC keeps text verbatim or cites
    it, and does not restate a task the way a summarizing model does.
    """

    runtime_id: str = Field(default_factory=lambda: uuid4().hex)
    max_size: int = Field(default=_summarizer_default("max_size", 240), gt=0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    keep_first: int = Field(default=_summarizer_default("keep_first", 2), ge=0)
    minimum_progress: float = Field(
        default=_summarizer_default("minimum_progress", 0.1), gt=0.0, lt=1.0
    )
    summary_max_chars: Optional[int] = Field(default=CompactionConfig.summary_max_chars, ge=0)
    result_max_chars: Optional[int] = Field(default=CompactionConfig.result_max_chars, ge=0)
    # Recalls are tool calls here, bounded by the agent loop, and a model
    # often makes several at once; None serves every call of a response.
    recall_per_step: Optional[int] = Field(default=None, ge=0)
    recall_max_chars: int = Field(default=0, ge=0)
    wal_path: Optional[str] = None

    _config: CompactionConfig = PrivateAttr()
    _archive_key: Optional[str] = PrivateAttr(default=None)
    # (runtime, holder token, finalizer) once this instance joined a runtime.
    _attachment: Optional[tuple[_Runtime, object, weakref.finalize]] = PrivateAttr(default=None)
    # Thread id -> (runtime, engine) of the operation that thread is running.
    _active: dict[int, tuple[_Runtime, CompactionRunner]] = PrivateAttr(default_factory=dict)
    _closed: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _validate_window(self):
        # OpenHands' own rule: a condensation must keep at least one event.
        if self.max_size // 2 - self.keep_first - 1 <= 0:
            raise ValueError(
                "keep_first must be less than max_size // 2 to leave room for condensation"
            )
        return self

    def model_post_init(self, __context: object) -> None:
        del __context
        # Validate the configuration now, but open nothing: OpenHands builds
        # throwaway copies of persisted condensers while resuming.
        self._config = CompactionConfig(
            profile="formal-v1",
            archive_path=self.wal_path,
            keep_recent=0,
            result_max_chars=self.result_max_chars,
            summary_max_chars=self.summary_max_chars,
            recalls_per_step=self.recall_per_step,
            max_recall_units=self.recall_max_chars or CompactionConfig.max_recall_units,
        )
        self._archive_key = None if self.wal_path is None else _archive_key(self.wal_path)

    @property
    def engine(self) -> CompactionRunner:
        """The shared engine, opened on first use; for telemetry and integration tests."""
        with self._lease() as (_runtime, engine):
            return engine

    def tools(self) -> list[Tool]:
        """Return the OpenHands tool specs that recall from this condenser's archive.

        Pass them with the condenser::

            Agent(llm=llm, tools=[*my_tools, *condenser.tools()], condenser=condenser)

        This condenser joins its runtime here (the archive still opens on
        first use), so the tools reach it even before its first condensation.
        """
        self._attach()
        return [
            Tool(name=spec, params={"runtime_id": self.runtime_id})
            for spec in (_RECALL_TOOL_SPEC, _LIST_TOOL_SPEC)
        ]

    def close(self) -> None:
        """Release this instance; the shared engine closes with its last instance."""
        self._closed = True
        with _RUNTIMES_LOCK:
            attachment = self._own_attachment()
            self._attachment = None
            if attachment is None:
                return
            runtime, token, finalizer = attachment
            finalizer.detach()
            runtime.holders.pop(token, None)
            if runtime.holders:
                return
            runtime.retired = True
        _shutdown(runtime)

    def handles_condensation_requests(self) -> bool:
        return True

    def condense(self, view: View, agent_llm: Optional[LLM] = None):
        # OpenHands calls its condenser once before each model response.  This
        # gives multiple parallel arc_recall calls from that response one shared
        # recall_per_step budget.
        with self._lease() as (_runtime, engine):
            engine.begin_step()
            return super().condense(view, agent_llm=agent_llm)

    async def acondense(self, view: View, agent_llm: Optional[LLM] = None):
        return await asyncio.to_thread(self.condense, view, agent_llm)

    def condensation_requirement(
        self, view: View, agent_llm: Optional[LLM] = None
    ) -> Optional[CondensationRequirement]:
        if view.unhandled_condensation_request:
            return CondensationRequirement.HARD
        max_tokens = self._effective_max_tokens(agent_llm)
        if max_tokens is not None and agent_llm is not None:
            if get_total_token_count(view.events, agent_llm) > max_tokens:
                return CondensationRequirement.HARD
        if len(view) > self.max_size:
            return CondensationRequirement.SOFT
        return None

    def _effective_max_tokens(self, agent_llm: Optional[LLM]) -> Optional[int]:
        """The smaller of ``max_tokens`` and the agent LLM's input limit, if any."""
        limits = [
            limit
            for limit in (
                self.max_tokens,
                getattr(agent_llm, "effective_max_input_tokens", None),
            )
            if limit is not None
        ]
        return min(limits) if limits else None

    def get_condensation(self, view: View, agent_llm: Optional[LLM] = None) -> Condensation:
        try:
            forgotten, offset = self._get_forgotten_events(view, agent_llm)
        except ValueError as exc:
            raise NoCondensationAvailableException(
                "ARC found no manipulation-safe range to forget"
            ) from exc
        if not forgotten:
            raise NoCondensationAvailableException("ARC found no manipulation-safe events")
        if len(forgotten) < len(view) * self.minimum_progress:
            raise NoCondensationAvailableException(
                "ARC condensation would make less than minimum_progress"
            )
        return self._build_condensation(view, forgotten, offset, agent_llm)

    def hard_context_reset(
        self, view: View, agent_llm: Optional[LLM] = None
    ) -> Optional[Condensation]:
        # Keep the system prompt at the head of the view, as OpenHands' own
        # condenser does, and the task after it; summarize everything else. A
        # task too long to keep is summarized as well, as OpenHands does.
        with_task = _protected_prefix(view, 0)
        without_task = _protected_prefix(view, 0, task=False)
        if with_task < len(view.events):
            try:
                return self._build_condensation(
                    view, view.events[with_task:], with_task, agent_llm
                )
            except NoCondensationAvailableException:
                if with_task == without_task:
                    raise
        if without_task >= len(view.events):
            return None
        return self._build_condensation(view, view.events[without_task:], without_task, agent_llm)

    def recall(
        self,
        obs_id: str,
        recall_kind: RecallKind = "full",
        *,
        chunk_index: Optional[int] = None,
        range_start: Optional[int] = None,
        range_end: Optional[int] = None,
        text: Optional[str] = None,
        context: int = 0,
        ignore_case: bool = False,
        first_line: Optional[int] = None,
        last_line: Optional[int] = None,
    ) -> str:
        """Serve one recall of the output ``obs_id`` names (its § may stay).

        ``search`` lists every line containing ``text`` (literal), with
        ``context`` lines around each match; ``lines`` reads ``first_line``
        to ``last_line`` (default: the whole output) and ``range`` the
        characters ``range_start`` to ``range_end``. These three never refuse
        a long result: they return what fits in one recall and end with a
        note naming the call that continues. ``full`` returns the complete
        output only when it fits, ``chunk`` one fixed chunk, ``meta`` its
        metadata.
        """
        # Handles are case-insensitive in the archive; the recall grammar is not.
        obs_id = obs_id.strip().removeprefix("§").lower()
        if recall_kind in ("search", "lines", "range"):
            return self._serve(
                obs_id,
                recall_kind,
                text=text,
                context=context,
                ignore_case=ignore_case,
                first_line=first_line,
                last_line=last_line,
                range_start=range_start,
                range_end=range_end,
            )
        if recall_kind == "full":
            action = f"_recall §{obs_id}"
        elif recall_kind == "meta":
            action = f"_recall_meta §{obs_id}"
        elif recall_kind == "chunk":
            if chunk_index is None:
                raise ValueError("chunk recall requires chunk_index")
            action = f"_recall_chunk §{obs_id} {chunk_index}"
        else:
            raise ValueError("unsupported recall_kind")
        with self._lease() as (_runtime, engine):
            try:
                outcome = engine.handle_action(action, [])
            except RecallRequiresChunking as exc:
                assert engine.service is not None
                raise RecallRequiresChunking(
                    f"§{obs_id} is longer than one recall ({engine.service.max_recall_units:,} "
                    'units). Find lines in it with recall_kind="search", or read it page by '
                    'page with recall_kind="lines".'
                ) from exc
        if outcome is None:  # pragma: no cover - constructed command is always a recall
            raise ValueError("ARC recall was not handled")
        return outcome.body

    def _serve(
        self,
        obs_id: str,
        recall_kind: str,
        *,
        text: Optional[str],
        context: int,
        ignore_case: bool,
        first_line: Optional[int],
        last_line: Optional[int],
        range_start: Optional[int],
        range_end: Optional[int],
    ) -> str:
        """Search or page an observation; the text ends with any continuation note."""
        if recall_kind == "search" and not text:
            raise ValueError("search recall requires text")
        if recall_kind == "range" and (range_start is None or range_end is None):
            raise ValueError("range recall requires range_start and range_end")
        lines = None
        if recall_kind == "lines" and (first_line is not None or last_line is not None):
            lines = (1 if first_line is None else first_line, last_line)
        with self._lease() as (_runtime, engine):
            body, note = engine.serve_recall(
                obs_id,
                syntax=_tool_syntax(obs_id),
                grep=text if recall_kind == "search" else None,
                lines=lines,
                chars=(range_start, range_end) if recall_kind == "range" else None,
                context=context,
                ignore_case=ignore_case,
            )
        if note is None:
            return body
        separator = "" if not body or body.endswith("\n") else "\n"
        return f"{body}{separator}{note}"

    def list_observations(
        self, query: str = "", cursor: int = 0, limit: Optional[int] = None
    ) -> str:
        """List archived outputs newest first, as JSON: id, command, exit status, size.

        ``query`` matches commands and paths, ignoring case. A page holds at
        most what one recall prints, measured the same way, and at most
        ``limit`` rows if given; its ``next_cursor`` continues the list.
        """
        with self._lease() as (_runtime, engine):
            assert engine.archive is not None and engine.service is not None
            store, service = engine.archive, engine.service
            total = store.catalog_count(query=query)

            def page_json(rows: list[dict[str, Any]], next_cursor: Optional[int]) -> str:
                listing = {"observations": rows, "next_cursor": next_cursor, "total": total}
                return json.dumps(listing, ensure_ascii=False)

            # No more rows than the shortest possible ones would fill a page.
            shortest = service.measure(json.dumps(_list_row(None), ensure_ascii=False))
            fits = service.max_recall_units // max(1, shortest)
            page = store.recent_catalog_page(
                before_sequence=cursor or None,
                limit=max(1, min(limit or fits, fits)),
                query=query,
            )
            records = list(page.items)
            rows = [_list_row(record) for record in records]
            next_cursor = page.next_cursor
            while (
                len(rows) > 1
                and service.measure(page_json(rows, next_cursor)) > service.max_recall_units
            ):
                rows.pop()
                records.pop()
                next_cursor = records[-1].sequence
            return page_json(rows, next_cursor)

    def _own_attachment(self) -> Optional[tuple[_Runtime, object, weakref.finalize]]:
        """This instance's attachment; a copied instance does not own its original's."""
        attachment = self._attachment
        if attachment is None:
            return None
        holder = attachment[0].holders.get(attachment[1])
        return attachment if holder is not None and holder() is self else None

    def _attach(self) -> _Runtime:
        """Join this condenser's runtime, taking over a conflicting idle one."""
        while True:
            with _RUNTIMES_LOCK:
                if self._closed:
                    raise RuntimeError("OpenHands ARC condenser is closed")
                attachment = self._own_attachment()
                if attachment is not None and not attachment[0].retired:
                    return attachment[0]
                if attachment is not None:
                    attachment[2].detach()
                self._attachment = None
                conflict = self._conflict_locked()
                if conflict is None:
                    return self._join_locked()
                if (
                    not conflict.retired
                    and conflict.archive_key is None
                    and conflict.engine is not None
                    and conflict.holders
                ):
                    raise ValueError(
                        f"OpenHands ARC runtime_id {self.runtime_id} holds an in-memory "
                        "archive with a different configuration; close that condenser "
                        "first, or set wal_path so a new configuration can take over"
                    )
                conflict.retired = True
            _shutdown(conflict)

    def _conflict_locked(self) -> Optional[_Runtime]:
        """The registered runtime this condenser cannot share: wrong config or same archive."""
        runtime = _RUNTIMES.get(self.runtime_id)
        if runtime is not None and (runtime.retired or runtime.config != self._config):
            return runtime
        if self._archive_key is None:
            return None
        owner = _ARCHIVE_RUNTIMES.get(self._archive_key)
        return owner if owner is not None and owner is not runtime else None

    def _join_locked(self) -> _Runtime:
        """Hold the runtime registered for ``runtime_id``, registering one if absent."""
        runtime = _RUNTIMES.get(self.runtime_id)
        if runtime is None:
            runtime = _Runtime(self.runtime_id, self._config, self._archive_key)
            _RUNTIMES[self.runtime_id] = runtime
            if self._archive_key is not None:
                _ARCHIVE_RUNTIMES[self._archive_key] = runtime
        token = object()
        runtime.holders[token] = weakref.ref(self)
        finalizer = weakref.finalize(self, _release_holder, runtime, token)
        self._attachment = (runtime, token, finalizer)
        _CONDENSERS[self.runtime_id] = self
        return runtime

    @contextmanager
    def _lease(self) -> Iterator[tuple[_Runtime, CompactionRunner]]:
        """Hold the shared engine for one operation; re-entrant within a thread."""
        ident = threading.get_ident()
        active = self._active.get(ident)
        if active is not None:
            yield active
            return
        while True:
            runtime = self._attach()
            with runtime.lock:
                if runtime.retired:
                    continue
                lease = (runtime, runtime.open_engine())
                self._active[ident] = lease
                try:
                    yield lease
                finally:
                    self._active.pop(ident, None)
                return

    def _get_forgotten_events(self, view: View, agent_llm: Optional[LLM]) -> tuple[Sequence, int]:
        suffix_lengths: list[int] = []
        if view.unhandled_condensation_request:
            suffix_lengths.append(len(view) // 2 - self.keep_first - 1)
        if len(view) > self.max_size:
            suffix_lengths.append(self.max_size // 2 - self.keep_first - 1)
        max_tokens = self._effective_max_tokens(agent_llm)
        if max_tokens is not None and agent_llm is not None:
            total = get_total_token_count(view.events, agent_llm)
            if total > max_tokens:
                suffix_lengths.append(
                    get_suffix_length_for_token_reduction(
                        events=view.events[self.keep_first :],
                        llm=agent_llm,
                        token_reduction=total - max_tokens // 2,
                        base_events=view.events[: self.keep_first],
                    )
                )
        if not suffix_lengths:
            raise ValueError("no condensation reason")
        events_from_tail = max(0, min(suffix_lengths))
        naive_end = len(view) - events_from_tail
        start = view.manipulation_indices.find_next(_protected_prefix(view, self.keep_first))
        end = view.manipulation_indices.find_next(naive_end)
        return view[start:end], start

    def _build_condensation(
        self,
        view: View,
        forgotten_events: Sequence,
        summary_offset: int,
        agent_llm: Optional[LLM] = None,
    ) -> Condensation:
        event_ids = [str(getattr(event, "id", "")) for event in forgotten_events]
        if any(not event_id for event_id in event_ids) or len(set(event_ids)) != len(event_ids):
            raise NoCondensationAvailableException(
                "ARC requires unique non-empty IDs for every forgotten event"
            )
        events_by_id = {str(getattr(event, "id", "")): event for event in view.events}
        actions_by_call = {
            str(event.tool_call_id): event
            for event in view.events
            if getattr(event, "tool_call", None) is not None
            and getattr(event, "tool_call_id", None)
        }
        messages: list[dict] = [
            {"role": "system", "content": "OpenHands ARC condenser"},
            {"role": "user", "content": "Preserve the forgotten trajectory"},
        ]
        forgotten_ids: list[str] = []
        with self._lease() as (runtime, engine):
            for event_id, event in zip(event_ids, forgotten_events):
                message = self._convert_event(
                    event, events_by_id, actions_by_call, runtime, engine
                )
                if message is None:
                    raise NoCondensationAvailableException(
                        f"ARC could not safely convert forgotten event {event_id}"
                    )
                if message_role(message) in _INSTRUCTION_ROLES:
                    # A summary is user text; instructions stay in the view verbatim.
                    continue
                messages.append(message)
                forgotten_ids.append(event_id)
            if not forgotten_ids:
                raise NoCondensationAvailableException("ARC found only instructions to forget")

            compacted = engine.compact(messages)
            summary_message = next(
                (
                    message
                    for message in compacted
                    if isinstance(message.get("content"), str)
                    and message["content"].startswith(SUMMARY_HEADER)
                ),
                None,
            )
            if summary_message is None:
                raise NoCondensationAvailableException("ARC did not produce a valid summary")
            summary = _for_openhands(summary_message["content"])
            digest = hashlib.sha1("\x1f".join(forgotten_ids).encode()).hexdigest()
            condensation = Condensation(
                forgotten_event_ids=set(forgotten_ids),
                summary=summary,
                summary_offset=summary_offset,
                llm_response_id=f"arc-{digest[:_RESPONSE_ID_HEX_CHARS]}",
            )
            max_tokens = self._effective_max_tokens(agent_llm)
            if max_tokens is not None and agent_llm is not None:
                final_events = condensation.apply(list(view.events))
                if get_total_token_count(final_events, agent_llm) > max_tokens:
                    raise NoCondensationAvailableException(
                        "ARC condensation still exceeds max_tokens after final SDK counting"
                    )
            # The summary returns as plain text in the next view. Remembering
            # the authenticated original lets that condensation inherit it
            # exactly; otherwise its text is split back into entries.
            runtime.summary = (_text_digest(summary), summary_message)
            return condensation

    def _event_to_arc_message(
        self,
        event,
        events_by_id: dict[str, object],
        actions_by_call: Optional[dict[str, object]] = None,
    ) -> Optional[dict]:
        with self._lease() as (runtime, engine):
            return self._convert_event(event, events_by_id, actions_by_call or {}, runtime, engine)

    def _convert_event(
        self,
        event,
        events_by_id: dict[str, object],
        actions_by_call: dict[str, object],
        runtime: _Runtime,
        engine: CompactionRunner,
    ) -> Optional[dict]:
        try:
            llm_message = event.to_llm_message()
        except (AttributeError, NotImplementedError):
            return None
        payload = llm_message.model_dump(mode="json", exclude_none=True)
        role = message_role(payload)
        # Archival ingestion must not use the bounded summary projection.
        # Store the complete SDK-visible observation before replacing it.
        text = message_text(payload, max_chars=None)
        if not role:
            return None

        if role == "user" and text.startswith(SUMMARY_HEADER):
            if runtime.summary is not None and runtime.summary[0] == _text_digest(text):
                return copy.deepcopy(runtime.summary[1])
            return payload

        if role == "assistant":
            command = _event_command(event)
            if command:
                # ``text`` already renders the tool call; the summary shows the
                # thought once and the call once, in the fenced form it parses.
                thought = content_to_text(payload.get("content"), max_chars=None)
                fence = f"```bash\n{command}\n```"
                payload["content"] = f"{thought}\n\n{fence}" if thought else fence
            return payload

        if role != "tool":
            return payload
        assert engine.archive is not None
        # An observation names its action by event id; an error or rejection
        # may carry only the tool call id.
        parent = events_by_id.get(str(getattr(event, "action_id", ""))) or actions_by_call.get(
            str(getattr(event, "tool_call_id", ""))
        )
        parent_action = getattr(parent, "action", None)
        is_error = isinstance(event, (AgentErrorEvent, UserRejectObservation)) or bool(
            getattr(getattr(event, "observation", None), "is_error", False)
        )
        if (
            not is_error
            and isinstance(parent_action, OpenHandsArcRecallAction)
            and engine.archive.has(parent_action.obs_id)
            and _is_whole_body(text, engine.archive.get_metadata(parent_action.obs_id))
        ):
            # A recall that returned an archived body whole is that observation:
            # citing its original ID keeps condensation from archiving copies.
            # A search result or a page is new text, archived below as its own
            # observation, so a short one stays inline in the next summary
            # instead of collapsing into a citation of the output it came from.
            payload["_obs_id"] = parent_action.obs_id.lower()
            return payload
        omitted = non_text_block_types(payload.get("content"))
        if omitted:
            # ARC stores text only; say so where the citation preview shows it.
            kinds = ", ".join(dict.fromkeys(omitted))
            text = (
                f"[{len(omitted)} {kinds} block(s) in this observation were not archived "
                f"and cannot be recalled]\n{text}"
            )
        command = _event_command(parent) or bounded_command(
            str(getattr(event, "tool_name", "tool"))
        )
        record = engine.record_observation(
            command=command,
            content=text,
            source_key=(
                _openhands_source_key(str(getattr(event, "id", "")))
                if getattr(event, "id", None)
                else None
            ),
            returncode=_ERROR_RETURNCODE if is_error else 0,
            extra={
                "openhands_event_id": str(getattr(event, "id", "")),
                "tool_name": str(getattr(event, "tool_name", "")),
            },
        )
        payload["_obs_id"] = record.obs_id
        return payload


def _protected_prefix(view: View, keep_first: int, *, task: bool = True) -> int:
    """Index of the first forgettable event: after ``keep_first``, the system
    prompt and, with ``task``, the first user message."""

    def after_first(kind: type, source: Optional[str] = None) -> int:
        for index, event in enumerate(view.events):
            if isinstance(event, kind) and (source is None or event.source == source):
                return index + 1
        return 0

    task_end = after_first(MessageEvent, "user") if task else 0
    return max(keep_first, after_first(SystemPromptEvent), task_end)


def _for_openhands(summary: str) -> str:
    """Point the summary's recovery hints at the OpenHands recall and list tools."""
    return summary.replace(CITATION_RECOVERY_TEXT, _OPENHANDS_RECOVERY_TEXT).replace(
        OBSERVATION_LIST_OPERATION, "arc_list_observations"
    )


def _list_row(record: Any) -> dict[str, Any]:
    """One ``arc_list_observations`` row; ``None`` gives the shortest possible row."""
    if record is None:
        return {
            "obs_id": "",
            "cmd_signature": "",
            "returncode": 0,
            "line_count": 0,
            "char_count": 0,
        }
    return {
        "obs_id": record.obs_id,
        "cmd_signature": normalise_cmd_signature(record.cmd_signature, max_chars=CMD_MAX_CHARS),
        "returncode": record.returncode,
        "line_count": record.line_count,
        "char_count": record.char_count,
    }


def _tool_syntax(obs_id: str) -> RecallSyntax:
    """Spell a continuation as the ``arc_recall`` call that reads that part."""
    call = f'arc_recall(obs_id="{obs_id}", recall_kind='
    return RecallSyntax(
        lines=lambda first, last: f'{call}"lines", first_line={first}, last_line={last})',
        chars=lambda start, end: f'{call}"range", range_start={start}, range_end={end})',
    )


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _is_whole_body(text: str, metadata: Any) -> bool:
    """Whether ``text`` is exactly the archived body ``metadata`` describes."""
    if len(text) != metadata.char_count:
        return False
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return hashlib.sha256(encoded).hexdigest() == metadata.content_sha256


def _event_command(event: object) -> str:
    """Name a tool call as ``tool: command key=value ...``, the way it reads.

    The arguments are the action's own non-default fields, so metadata the
    model adds to a call (a summary, a risk rating) is left out. A multi-line
    argument other than the command, such as file contents, shows as ``…``.
    """
    if event is None:
        return ""
    tool_call = getattr(event, "tool_call", None)
    if tool_call is None:
        return bounded_command(str(getattr(event, "tool_name", "")))
    name = str(getattr(tool_call, "name", getattr(event, "tool_name", "tool")))
    action = getattr(event, "action", None)
    if action is not None:
        arguments = action.model_dump(
            mode="json", exclude_defaults=True, include=set(type(action).model_fields)
        )
    else:
        raw = getattr(tool_call, "arguments", "")
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            return bounded_command(f"{name}({raw})")
    words = []
    if isinstance(arguments.get("command"), str):
        words.append(arguments.pop("command"))
    for key, value in arguments.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        words.append(f"{key}=" + ("…" if "\n" in text else text))
    return bounded_command(f"{name}: {' '.join(words)}" if words else name)


def _openhands_source_key(event_id: str) -> str:
    digest = hashlib.sha256(_utf8_bytes("OpenHands event ID", event_id)).hexdigest()
    return f"openhands:{digest}"


def _utf8_bytes(name: str, value: str) -> bytes:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must contain valid Unicode") from exc


def _get_runtime(runtime_id: str) -> Optional[OpenHandsArcCondenser]:
    """Return the newest open condenser for ``runtime_id``.

    That is the newest attached to its runtime, or, once another condenser
    took the archive over, the newest that joined it, whose next operation
    takes the archive back.
    """
    with _RUNTIMES_LOCK:
        runtime = _RUNTIMES.get(runtime_id)
        if runtime is not None and not runtime.retired:
            for ref in reversed(list(runtime.holders.values())):
                holder = ref()
                if holder is not None:
                    return holder
        condenser = _CONDENSERS.get(runtime_id)
        # pylint: disable-next=protected-access
        return None if condenser is None or condenser._closed else condenser


class OpenHandsArcRecallAction(Action):
    obs_id: str = Field(description="the id after § in a citation")
    recall_kind: RecallKind = Field(
        default="full",
        description=(
            "search: the lines containing text, with their numbers, as many as fit; "
            "lines: lines first_line..last_line, paged; range: characters "
            "range_start..range_end, paged; full: the whole output, only if it fits one "
            "call; meta: its size and command; chunk: fixed chunk chunk_index"
        ),
    )
    text: Optional[str] = Field(default=None, description="search: the literal text to find")
    context: int = Field(default=0, ge=0, description="search: lines to show around each match")
    ignore_case: bool = Field(default=False, description="search: match regardless of case")
    first_line: Optional[int] = Field(
        default=None, ge=1, description="lines: first line, 1-based (default 1)"
    )
    last_line: Optional[int] = Field(
        default=None, ge=1, description="lines: last line, inclusive (default: the end)"
    )
    chunk_index: Optional[int] = Field(default=None, ge=0)
    range_start: Optional[int] = Field(default=None, ge=0)
    range_end: Optional[int] = Field(default=None, ge=0)


class OpenHandsArcRecallObservation(Observation):
    pass


class _OpenHandsArcRecallExecutor(
    ToolExecutor[OpenHandsArcRecallAction, OpenHandsArcRecallObservation]
):
    def __init__(self, runtime_id: str):
        self.runtime_id = runtime_id

    def __call__(self, action: OpenHandsArcRecallAction, conversation=None):  # noqa: ARG002
        del conversation
        runtime = _get_runtime(self.runtime_id)
        if runtime is None:
            return OpenHandsArcRecallObservation.from_text(_UNAVAILABLE, is_error=True)
        try:
            content = runtime.recall(
                action.obs_id,
                action.recall_kind,
                chunk_index=action.chunk_index,
                range_start=action.range_start,
                range_end=action.range_end,
                text=action.text,
                context=action.context,
                ignore_case=action.ignore_case,
                first_line=action.first_line,
                last_line=action.last_line,
            )
        except (FormalArcError, ValueError) as exc:
            return OpenHandsArcRecallObservation.from_text(str(exc), is_error=True)
        return OpenHandsArcRecallObservation.from_text(content)


class OpenHandsArcRecallTool(
    ToolDefinition[OpenHandsArcRecallAction, OpenHandsArcRecallObservation]
):
    """OpenHands tool sharing the matching condenser's ARC store."""

    name: ClassVar[str] = "arc_recall"

    @classmethod
    def create(cls, conv_state=None, **params):  # noqa: ARG003
        del conv_state
        runtime_id = params.pop("runtime_id", None)
        if params:
            raise ValueError(f"Unsupported OpenHandsArcRecallTool params: {sorted(params)}")
        if not isinstance(runtime_id, str) or not runtime_id:
            raise ValueError("OpenHandsArcRecallTool requires runtime_id")
        return [
            cls(
                description=(
                    "Read back, exactly, a tool output the ARC condenser archived; its "
                    'obs_id is in the § citation. To find something, use recall_kind="search" '
                    'with text; to read, recall_kind="lines" with first_line and last_line. A '
                    "result longer than one call ends with the call that continues it."
                ),
                action_type=OpenHandsArcRecallAction,
                observation_type=OpenHandsArcRecallObservation,
                executor=_OpenHandsArcRecallExecutor(runtime_id),
                annotations=ToolAnnotations(
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
            )
        ]


class OpenHandsArcListAction(Action):
    query: str = Field(
        default="",
        description="Case-insensitive command/path substring; empty lists newest records.",
    )
    cursor: int = Field(default=0, ge=0, description="next_cursor of the previous page")
    limit: Optional[int] = Field(default=None, ge=1, description="most rows (default: a page)")


class OpenHandsArcListObservation(Observation):
    pass


class _OpenHandsArcListExecutor(ToolExecutor[OpenHandsArcListAction, OpenHandsArcListObservation]):
    def __init__(self, runtime_id: str):
        self.runtime_id = runtime_id

    def __call__(self, action: OpenHandsArcListAction, conversation=None):  # noqa: ARG002
        del conversation
        runtime = _get_runtime(self.runtime_id)
        if runtime is None:
            return OpenHandsArcListObservation.from_text(_UNAVAILABLE, is_error=True)
        try:
            content = runtime.list_observations(action.query, action.cursor, action.limit)
        except ValueError as exc:
            return OpenHandsArcListObservation.from_text(str(exc), is_error=True)
        return OpenHandsArcListObservation.from_text(content)


class OpenHandsArcListTool(ToolDefinition[OpenHandsArcListAction, OpenHandsArcListObservation]):
    """Bounded command/id index sharing the matching condenser's store."""

    name: ClassVar[str] = "arc_list_observations"

    @classmethod
    def create(cls, conv_state=None, **params):  # noqa: ARG003
        del conv_state
        runtime_id = params.pop("runtime_id", None)
        if params:
            raise ValueError(f"Unsupported OpenHandsArcListTool params: {sorted(params)}")
        if not isinstance(runtime_id, str) or not runtime_id:
            raise ValueError("OpenHandsArcListTool requires runtime_id")
        return [
            cls(
                description=(
                    "Find archived tool outputs by command or path, newest first, when the "
                    "summary no longer lists the one you need; read it with arc_recall."
                ),
                action_type=OpenHandsArcListAction,
                observation_type=OpenHandsArcListObservation,
                executor=_OpenHandsArcListExecutor(runtime_id),
                annotations=ToolAnnotations(
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
            )
        ]


register_tool(_RECALL_TOOL_SPEC, OpenHandsArcRecallTool)
register_tool(_LIST_TOOL_SPEC, OpenHandsArcListTool)


__all__ = [
    "OpenHandsArcCondenser",
    "OpenHandsArcListAction",
    "OpenHandsArcListObservation",
    "OpenHandsArcListTool",
    "OpenHandsArcRecallAction",
    "OpenHandsArcRecallObservation",
    "OpenHandsArcRecallTool",
]

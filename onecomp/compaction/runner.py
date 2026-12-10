"""OneComp-style standalone runner for context compaction.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional

from .adapters.messages import protected_prefix_count, recent_turn_start, total_text_chars
from .compactor import RESULT_MAX_CHARS, plan_messages_arc
from .config import CompactionConfig, load_summary_key
from .engine import (
    ArcEngine,
    ArcEngineConfig,
    RecallOutcome,
    build_observation_message,
    sanitize_messages,
)
from .formal import (
    SYSTEM_PROMPT_FORMAL_RECALL,
    ActionResponse,
    ArcCoreService,
    BudgetExceeded,
    CatalogAction,
    InvalidAction,
    InvocationBudgetGuard,
    OccurrenceIdConfig,
    SQLiteObservationArchive,
    looks_like_action_intent,
    parse_action,
)
from .formal.models import bounded_command
from .formal.protocol import RecallMetadataAction
from .protocol import normalise_cmd_signature
from .recovery import RecallSyntax, serve_recall


def _runner_operation(method: Callable[..., Any]) -> Callable[..., Any]:
    """Serialize one public operation against runner shutdown."""

    @wraps(method)
    def locked(self: "CompactionRunner", *args: Any, **kwargs: Any) -> Any:
        # The decorator is the class's common lifecycle boundary.
        with self._lock:  # pylint: disable=protected-access
            self._require_open()  # pylint: disable=protected-access
            return method(self, *args, **kwargs)

    return locked


class CompactionRunner:
    """Run compaction independently or embed it at an agent host boundary.

    The runner owns no model and never dispatches network requests itself.
    Host integrations call ``record_observation`` after a tool completes,
    ``compact`` before a provider request, ``handle_action`` before executing a
    recall-looking action, and a guard from ``create_budget_guard`` around the
    final provider invocation.
    """

    def __init__(
        self,
        config: Optional[CompactionConfig] = None,
        *,
        unit_counter: Callable[[str], int] = len,
    ) -> None:
        self.config = config if config is not None else CompactionConfig()
        if not callable(unit_counter):
            raise TypeError("unit_counter must be callable")
        self.unit_counter = unit_counter
        self._lock = threading.RLock()
        self._step = 0
        self._actions_in_step = 0
        self._closed = False
        self._compactions = 0
        self._summary_key: Optional[bytes] = None
        self._events: deque[dict[str, Any]] = deque(
            maxlen=self.config.max_telemetry_events or None
        )
        self._engine: Optional[ArcEngine] = None
        self.archive: Optional[SQLiteObservationArchive] = None
        self.service: Optional[ArcCoreService] = None

        if self.config.profile == "formal-v1":
            archive_path: str | Path = self.config.archive_path or ":memory:"
            self.archive = SQLiteObservationArchive(
                archive_path,
                id_config=OccurrenceIdConfig(
                    max_occurrences=self.config.max_occurrences,
                    fingerprint_bits=self.config.fingerprint_bits,
                ),
                max_archive_bytes=self.config.max_archive_bytes,
                preview_chars=max(
                    self.config.citation_head_chars,
                    self.config.citation_tail_chars,
                ),
                verify_on_read=self.config.verify_archive_reads,
                durability=self.config.durability,
                body_search_index=self.config.body_search_index,
            )
            self.service = ArcCoreService(
                self.archive,
                max_recall_units=self.config.max_recall_units,
                measure=self.unit_counter,
            )
            self._step = self.archive.max_created_step
        else:
            self._engine = ArcEngine(
                ArcEngineConfig(
                    keep_recent=self.config.keep_recent,
                    thought_max_chars=self.config.thought_max_chars,
                    # The compatibility profile keeps its fixed threshold.
                    result_max_chars=(
                        RESULT_MAX_CHARS
                        if self.config.result_max_chars is None
                        else self.config.result_max_chars
                    ),
                    citation_head_chars=self.config.citation_head_chars,
                    citation_tail_chars=self.config.citation_tail_chars,
                    summary_max_chars=self.config.summary_limit,
                    recall_per_step=self.config.recall_limit,
                    recall_budget_chars=self.config.max_recall_units,
                    recall_max_chars=self.config.max_recall_units,
                    action_regex=self.config.action_regex,
                    observation_regex=self.config.observation_regex,
                    wal_path=(
                        None if self.config.archive_path is None else str(self.config.archive_path)
                    ),
                )
            )

    @property
    def profile(self) -> str:
        return self.config.profile

    @property
    def step(self) -> int:
        return self._engine.step if self._engine is not None else self._step

    @property
    def compactions(self) -> int:
        """Count every compaction, whether or not telemetry still holds its event."""
        return self._compactions

    @property
    def events(self) -> tuple[dict[str, Any], ...]:
        """Return an immutable telemetry snapshot for analyzers."""
        with self._lock:
            return tuple(dict(event) for event in self._events)

    @_runner_operation
    def begin_step(self) -> int:
        """Advance the model-response step and reset the action allowance."""
        if self._engine is not None:
            return self._engine.begin_step()
        self._step += 1
        self._actions_in_step = 0
        return self._step

    @_runner_operation
    def system_prompt_snippet(self) -> str:
        if self._engine is not None:
            return self._engine.system_prompt_snippet()
        return SYSTEM_PROMPT_FORMAL_RECALL

    @_runner_operation
    def record_observation(
        self,
        *,
        command: str,
        content: str,
        source_key: Optional[str] = None,
        returncode: int = 0,
        extra: Optional[dict[str, Any]] = None,
        tags: tuple[str, ...] | list[str] = (),
    ) -> Any:
        """Preserve a tool-result occurrence before replacing host-visible text."""
        if self._engine is not None:
            record = self._engine.record_observation(
                command=command,
                content=content,
                returncode=returncode,
                extra=extra,
            )
        else:
            assert self.service is not None
            record = self.service.record(
                # Keep a long command (for example a heredoc) as a
                # digest-tagged prefix instead of refusing the occurrence.
                bounded_command(normalise_cmd_signature(command, max_chars=None)),
                content,
                source_key=source_key,
                returncode=returncode,
                created_step=self._step,
                extra=extra,
                tags=tags,
            )
        self._event(
            "observation",
            obs_id=record.obs_id,
            chars=record.char_count,
            returncode=record.returncode,
        )
        return record

    @staticmethod
    def make_observation_message(
        record: Any,
        *,
        rendered: Optional[str] = None,
        role: str = "user",
        trusted_rendering: bool = False,
    ) -> dict[str, Any]:
        """Build a validated ARC-tagged message accepted by the compactor."""
        return build_observation_message(
            record,
            rendered=rendered,
            role=role,
            trusted_rendering=trusted_rendering,
        )

    @_runner_operation
    def compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Compact old turns while preserving every tagged body in the archive."""
        if not isinstance(messages, list):
            raise TypeError("messages must be a list")
        if self._engine is not None:
            return self._engine.compact(messages)
        assert self.archive is not None
        compacted = self._compact_formal(messages)
        if compacted is not messages:
            self._event(
                "compaction",
                before_messages=len(messages),
                after_messages=len(compacted),
                before_chars=_message_chars(messages),
                after_chars=_message_chars(compacted),
            )
        return compacted

    @_runner_operation
    def enforce_char_budget(
        self,
        messages: list[dict[str, Any]],
        max_chars: int,
    ) -> list[dict[str, Any]]:
        """Apply compaction and fail closed when protected content cannot fit."""
        if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
            raise ValueError("max_chars must be a positive integer")
        if _message_chars(messages) <= max_chars:
            return messages
        if self._engine is not None:
            engine = self._engine
            return self._enforce_experimental(
                lambda: engine.enforce_char_budget(messages, max_chars),
                _message_chars,
                max_chars,
                "character",
            )
        assert self.archive is not None
        prefix_count = protected_prefix_count(messages)
        body = messages[prefix_count:]
        tail_start = recent_turn_start(body, self.config.keep_recent)
        if tail_start <= 0:
            raise BudgetExceeded(
                "message history has no compactable turns and exceeds the character envelope"
            )
        fixed_chars = _message_chars([*messages[:prefix_count], *body[tail_start:]])
        if fixed_chars > max_chars:
            raise BudgetExceeded(
                "protected and recent message content exceeds the character envelope: "
                f"minimum={fixed_chars}, limit={max_chars}"
            )
        compact_with_cap = self._formal_plan(messages)
        summary_cap = max(1, max_chars - fixed_chars)
        if self.config.summary_limit:
            summary_cap = min(summary_cap, self.config.summary_limit)
        # Mid-history developer/system updates retain their role outside the
        # summary, so the fitting cap is found from actual candidates. Their
        # size never grows as the cap shrinks, but a cap above the summary's
        # natural length changes nothing, so stepping down by the overflow
        # alone may stall. The first overflow names a likely fit; the caps
        # around it are bisected for the largest one that fits, so the summary
        # keeps every entry the envelope has room for.
        low, high, cap = 1, summary_cap, summary_cap
        best: Optional[tuple[list[dict[str, Any]], int]] = None
        after_chars = _message_chars(messages)
        while low <= high:
            candidate = compact_with_cap(cap)
            after_chars = _message_chars(candidate)
            if after_chars <= max_chars:
                best = (candidate, after_chars)
                low = cap + 1
            else:
                high = cap - 1
            overflow_step = cap - (after_chars - max_chars)
            if best is None and cap == summary_cap and low <= overflow_step <= high:
                cap = overflow_step
            else:
                cap = (low + high) // 2
        if best is None:
            raise BudgetExceeded(
                "formal compaction could not satisfy the character envelope: "
                f"after={after_chars}, limit={max_chars}"
            )
        compacted, after_chars = best
        self._event(
            "compaction",
            before_messages=len(messages),
            after_messages=len(compacted),
            before_chars=_message_chars(messages),
            after_chars=after_chars,
            enforced_limit=max_chars,
        )
        return compacted

    @_runner_operation
    def enforce_token_budget(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        count_tokens: Callable[[list[dict[str, Any]]], int],
    ) -> list[dict[str, Any]]:
        """Compact against a host-authoritative token counter and fail closed.

        The counter receives the exact provider-facing message projection with
        OneComp-private fields removed. A binary search retains a detailed
        summary that satisfies the declared token envelope.
        """
        if not isinstance(messages, list):
            raise TypeError("messages must be a list")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if not callable(count_tokens):
            raise TypeError("count_tokens must be callable")

        def measured(candidate: list[dict[str, Any]]) -> int:
            value = count_tokens(sanitize_messages(candidate))
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise TypeError("count_tokens must return a non-negative integer")
            return value

        if self._engine is not None:
            engine = self._engine
            return self._enforce_experimental(
                lambda: engine.enforce_token_budget(messages, max_tokens, count_tokens),
                measured,
                max_tokens,
                "token",
            )
        assert self.archive is not None

        before_tokens = measured(messages)
        if before_tokens <= max_tokens:
            return messages

        compact_with_cap = self._formal_plan(messages)
        minimum = compact_with_cap(1)
        if minimum is messages:
            raise BudgetExceeded(
                "message history has no compactable turns and exceeds the token envelope"
            )
        minimum_tokens = measured(minimum)
        if minimum_tokens > max_tokens:
            raise BudgetExceeded(
                "protected and recent message content exceeds the token envelope: "
                f"minimum={minimum_tokens}, limit={max_tokens}"
            )

        best = minimum
        best_tokens = minimum_tokens
        low = 2
        high = self.config.summary_limit or max(2, _message_chars(messages))
        while low <= high:
            middle = (low + high) // 2
            candidate = compact_with_cap(middle)
            candidate_tokens = measured(candidate)
            if candidate_tokens <= max_tokens:
                best = candidate
                best_tokens = candidate_tokens
                low = middle + 1
            else:
                high = middle - 1

        self._event(
            "compaction",
            before_messages=len(messages),
            after_messages=len(best),
            before_chars=_message_chars(messages),
            after_chars=_message_chars(best),
            before_tokens=before_tokens,
            after_tokens=best_tokens,
            enforced_token_limit=max_tokens,
        )
        return best

    def _enforce_experimental(
        self,
        enforce: Callable[[], list[dict[str, Any]]],
        measure: Callable[[list[dict[str, Any]]], int],
        limit: int,
        unit: str,
    ) -> list[dict[str, Any]]:
        """Hold the best-effort experimental engine to this runner's fail-closed contract.

        The result is measured the same way as the input. A refused or failed
        result leaves the engine as it was: the caller keeps its own history,
        including recalls the engine would have evicted.
        """
        assert self._engine is not None
        checkpoint = self._engine.checkpoint()
        try:
            candidate = enforce()
            after = measure(candidate)
            if after > limit:
                raise BudgetExceeded(
                    f"experimental compaction could not satisfy the {unit} envelope: "
                    f"after={after}, limit={limit}"
                )
        except BaseException:
            self._engine.rollback(checkpoint)
            raise
        return candidate

    def _compact_formal(
        self,
        messages: list[dict[str, Any]],
        *,
        summary_max_chars: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        return self._formal_plan(messages)(
            self.config.summary_limit if summary_max_chars is None else summary_max_chars
        )

    def _formal_plan(
        self, messages: list[dict[str, Any]]
    ) -> Callable[[int], list[dict[str, Any]]]:
        """Cite each archived observation once; the result renders any summary cap."""
        assert self.archive is not None
        if self._summary_key is None and self.config.summary_key_path is not None:
            # Loaded with the first summary: a runner that only records or
            # recalls, perhaps in a read-only sandbox, never needs the key.
            self._summary_key = load_summary_key(self.config.summary_key_path)
        return plan_messages_arc(
            messages,
            obs_store=self.archive,
            keep_recent=self.config.keep_recent,
            action_regex=self.config.action_regex,
            observation_regex=self.config.observation_regex,
            thought_max_chars=self.config.thought_max_chars,
            result_max_chars=self.config.result_max_chars,
            citation_head_chars=self.config.citation_head_chars,
            citation_tail_chars=self.config.citation_tail_chars,
            summary_key=self._summary_key,
        )

    @_runner_operation
    def handle_action(
        self,
        action: str,
        messages: Optional[list[dict[str, Any]]] = None,
    ) -> Optional[ActionResponse | RecallOutcome]:
        """Intercept a recall action before the host executes it as a tool."""
        if messages is not None and not isinstance(messages, list):
            raise TypeError("messages must be a list or None")
        if self._engine is not None:
            return self._engine.handle_action(action, [] if messages is None else messages)
        assert self.service is not None
        if not looks_like_action_intent(action):
            return None
        # Charge every ARC-looking attempt before parsing or archive work.
        # A malformed or unknown-id loop must not consume unbounded host
        # resources within one model response.
        self._charge_action_locked()
        parsed = parse_action(action)
        response = self.service.execute(parsed, recall_step=self._step)
        if messages is not None:
            message = {
                "role": "user",
                "content": response.body,
                "_is_recall": not isinstance(parsed, CatalogAction),
                "_arc_response": {
                    "kind": response.kind,
                    "exact": response.exact,
                    **response.metadata,
                },
            }
            if response.obs_id is not None:
                message["_obs_id"] = response.obs_id
            if isinstance(parsed, RecallMetadataAction):
                message["_is_recall_meta"] = True
            messages.append(message)
        self._event(
            "action",
            action_kind=response.kind,
            obs_id=response.obs_id,
            chars=len(response.body),
            exact=response.exact,
        )
        return response

    @_runner_operation
    def serve_recall(
        self,
        obs_id: str,
        *,
        syntax: RecallSyntax,
        grep: Optional[str] = None,
        lines: Optional[tuple[int, Optional[int]]] = None,
        chars: Optional[tuple[int, int]] = None,
        context: int = 0,
        ignore_case: bool = False,
    ) -> tuple[str, Optional[str]]:
        """Search or page an archived observation for a tool-calling host.

        The recall-command semantics of :func:`~onecomp.compaction.recovery.serve_recall`
        (``formal-v1`` only), charged against ``recalls_per_step`` like
        :meth:`handle_action`. Returns ``(exact text, note or None)``; the note
        spells the call that continues a read in ``syntax``.
        """
        if self.service is None:
            raise InvalidAction("searching and paging recalls require the formal-v1 profile")
        self._charge_action_locked()
        text, note = serve_recall(
            self.service,
            obs_id,
            syntax=syntax,
            grep=grep,
            lines=lines,
            chars=chars,
            context=context,
            ignore_case=ignore_case,
            recall_step=self._step,
        )
        self._event(
            "action",
            action_kind="recall_search" if grep is not None else "recall_page",
            obs_id=obs_id.lower(),
            chars=len(text),
            exact=True,
        )
        return text, note

    def _charge_action_locked(self) -> None:
        """Count one action against this response's allowance; the caller holds ``_lock``."""
        limit = self.config.recall_limit
        if limit is not None and self._actions_in_step >= limit:
            raise InvalidAction("formal ARC action allowance exceeded for this model response")
        self._actions_in_step += 1

    @_runner_operation
    def find_prior_executions(self, command: str) -> list[Any]:
        """Find records with the complete normalized command signature."""
        signature = normalise_cmd_signature(command, max_chars=None)
        if self._engine is not None:
            return self._engine.find_prior_executions(command)
        assert self.archive is not None
        return self.archive.find_by_signature(signature)

    @_runner_operation
    def create_budget_guard(
        self,
        count_request: Callable[[Any], int],
    ) -> InvocationBudgetGuard:
        """Create a guard for the final provider dispatch boundary."""
        if self.config.context_window is None:
            raise ValueError("config.context_window is required for a provider guard")
        return InvocationBudgetGuard(
            context_window=self.config.context_window,
            completion_reserve=self.config.completion_reserve,
            count_request=count_request,
            serialization_margin=self.config.serialization_margin,
        )

    @_runner_operation
    def status(self) -> dict[str, Any]:
        """Return body-free runtime state suitable for CLI and analyzers."""
        if self.archive is not None:
            stats = self.archive.stats()
            archive = {
                "path": self.archive.path,
                "observations": stats.observations,
                "body_bytes": stats.body_bytes,
                "recalled_observations": stats.recalled_observations,
                "recall_count": stats.recall_count,
            }
        else:
            assert self._engine is not None
            archive = {
                "path": self.config.archive_path,
                "observations": self._engine.store.n_records,
            }
        return {
            "profile": self.profile,
            "step": self.step,
            "archive": archive,
            "telemetry_events": len(self._events),
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self.archive is not None:
                self.archive.close()
            if self._engine is not None:
                self._engine.close()
            self._closed = True

    def _event(self, kind: str, **values: Any) -> None:
        with self._lock:
            if kind == "compaction":
                self._compactions += 1
            if self.config.max_telemetry_events == 0:
                return
            self._events.append(
                {
                    "kind": kind,
                    "step": self.step,
                    "timestamp_ns": time.time_ns(),
                    **values,
                }
            )

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("compaction runner is closed")

    def __enter__(self) -> "CompactionRunner":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


def _message_chars(messages: list[dict[str, Any]]) -> int:
    return total_text_chars(messages)


__all__ = ["CompactionRunner", "sanitize_messages"]

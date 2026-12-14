"""Agent context compaction — ARC (Addressable Recall for Compaction).

This package implements *context* compression for LLM agents,
complementing OneComp's weight quantization: when an agent's
conversation history exceeds the model's context window, older turns are
compacted into a summary.  With ARC, long observations are not dropped —
each is preserved verbatim in a lossless, ID-addressable store and
represented in context as a bounded-length *citation* that the LLM can
materialise on demand with a ``_recall §<obs_id>`` action.

The package is layered for reuse across agent frameworks (single-agent
loops, multi-agent systems, custom orchestrators):

======================  ================================================
Layer                   Contents
======================  ================================================
``store``               :class:`ObsStore` / :class:`ObsRecord` —
                        lossless observation store with optional WAL.
``protocol``            Recall grammar (``_recall`` / ``_recall_meta``),
                        citation/metadata formatters, prompt snippet.
``compactor``           Pure message-list operators:
                        :func:`compact_messages` (baseline),
                        :func:`compact_messages_max` (AutoComp),
                        :func:`compact_messages_arc` (citation-rich).
``engine``              :class:`ArcEngine` — framework-agnostic facade
                        binding the layers; three integration
                        touchpoints (prompt, action interception,
                        compaction).
``adapters``            Framework-specific integrations and shared
                        helpers (context-overflow detection, ...).
======================  ================================================

Nothing in this package imports torch, an LLM client, or an agent
framework; it is pure Python and safe to use in any environment.

Based on ARC (Addressable Recall for Compaction), ported from the
ARC_compaction_CMU_PJ reference implementation (Apache-2.0).

Copyright 2025-2026 Fujitsu Ltd.

Author: Yuma Ichikawa
"""

from importlib import import_module
from typing import Any

# Public names by the submodule that defines them. Each loads on first use,
# so a host hook that needs one adapter does not import the whole package.
_EXPORTS: dict[str, tuple[str, ...]] = {
    ".compactor": (
        "DEFAULT_ACTION_REGEX",
        "DEFAULT_OBSERVATION_REGEX",
        "RESULT_MAX_CHARS",
        "SUMMARY_HEADER",
        "THOUGHT_MAX_CHARS",
        "compact_messages",
        "compact_messages_arc",
        "compact_messages_max",
    ),
    ".config": (
        "CompactionConfig",
        "CompactionDurability",
        "CompactionProfile",
    ),
    ".engine": (
        "PRIVATE_MESSAGE_KEYS",
        "ArcEngine",
        "ArcEngineConfig",
        "RecallError",
        "RecallOutcome",
        "sanitize_messages",
    ),
    ".formal": (
        "BudgetExceeded",
        "FormalArcError",
        "InvalidAction",
        "RecallRequiresChunking",
    ),
    ".protocol": (
        "RECALL_META_RE",
        "RECALL_RE",
        "SYSTEM_PROMPT_RECALL_SNIPPET",
        "format_citation",
        "format_meta_response",
        "format_recall_response",
        "looks_like_recall_intent",
        "normalise_cmd_signature",
        "parse_any_recall",
        "parse_recall",
        "parse_recall_meta",
        "suggest_closest_obs_id",
    ),
    ".runner": ("CompactionRunner",),
    ".store": (
        "ObsRecord",
        "ObsStore",
    ),
}
_LAZY_ATTRS = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = [*_LAZY_ATTRS]


def __getattr__(name: str) -> Any:
    """Load a public name on first access and cache it in this module."""
    module = _LAZY_ATTRS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

"""Dependency-free formal profile for Addressable Recall Compaction."""

from importlib import import_module
from typing import Any

# Public names by the submodule that defines them. Each loads on first use,
# so a host hook that needs one adapter does not import the whole package.
_EXPORTS: dict[str, tuple[str, ...]] = {
    ".archive": (
        "SQLiteObservationArchive",
        "read_archive",
    ),
    ".budget": (
        "InvocationBudgetGuard",
        "validate_budget",
    ),
    ".chunks": (
        "TokenCodec",
        "exact_text_chunks",
        "exact_token_id_chunks",
        "reconstruct_token_chunks",
        "verify_text_chunks",
    ),
    ".errors": (
        "AmbiguousObservation",
        "ArchiveBusy",
        "ArchiveCapacityExceeded",
        "ArchiveConfigurationMismatch",
        "ArchiveIntegrityError",
        "BudgetExceeded",
        "ExactRecoveryError",
        "FormalArcError",
        "InvalidAction",
        "LegacyMigrationError",
        "RecallRequiresChunking",
        "SourceOccurrenceConflict",
        "UnknownObservation",
    ),
    ".ids": (
        "OccurrenceIdConfig",
        "OccurrenceIdFactory",
    ),
    ".migration": ("migrate_experimental_wal",),
    ".models": (
        "MAX_COMMAND_CHARS",
        "MAX_SOURCE_KEY_CHARS",
        "ActionResponse",
        "ArchiveStats",
        "BudgetSnapshot",
        "CatalogPage",
        "InvocationAudit",
        "LineMatch",
        "MigrationReport",
        "ObservationMetadata",
        "ObservationRecord",
        "RecallPage",
        "TextChunk",
        "TokenIdChunk",
        "bounded_command",
    ),
    ".protocol": (
        "SYSTEM_PROMPT_FORMAL_RECALL",
        "UNKNOWN_EXIT_TAG",
        "CatalogAction",
        "RecallAction",
        "RecallChunkAction",
        "RecallFullAction",
        "RecallMetadataAction",
        "RecallRangeAction",
        "format_catalog",
        "format_citation",
        "format_metadata",
        "format_text_chunk",
        "looks_like_action_intent",
        "parse_action",
    ),
    ".service": ("ArcCoreService",),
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

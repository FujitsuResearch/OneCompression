"""Explicit migration from the experimental JSONL observation WAL.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Protocol

from .archive import SQLiteObservationArchive
from .errors import LegacyMigrationError, SourceOccurrenceConflict
from .ids import MAX_HANDLE_HEX_CHARS, MIN_HANDLE_HEX_CHARS, is_observation_handle
from .models import MigrationReport


class _Digest(Protocol):
    def update(self, value: bytes) -> object:
        """Consume another byte block."""


def migrate_experimental_wal(
    source: str | Path,
    archive: SQLiteObservationArchive,
    *,
    strict: bool = True,
    dry_run: bool = False,
    migration_id: Optional[str] = None,
) -> MigrationReport:
    """Import every valid JSONL row and preserve old citations as aliases.

    Legacy stores content-addressed observations, so invocation multiplicity
    that was collapsed before WAL creation cannot be reconstructed. Distinct
    WAL rows are nevertheless retained as distinct formal occurrences. A
    deterministic source key makes interrupted imports safely resumable.
    ``migration_id`` supplies a stable source identity when a WAL may move or
    grow; otherwise a digest of its canonical path is used.

    ``loaded`` counts the rows the archive holds after the run and
    ``already_present`` those it held before, so a resumed import reports
    what it added. A legacy id that already names an output with the same
    command and content, imported from another WAL of the same session or
    by an earlier run, stays as it is and is not counted in
    ``aliases_registered``; one that names any other output is a conflict.
    ``dry_run`` makes the import's own checks without writing, including
    conflicts with what the archive already holds, so its report is the
    report the import would return. A strict import that refuses a row
    leaves the archive as it was.
    """
    if not isinstance(archive, SQLiteObservationArchive):
        raise TypeError("archive must be a SQLiteObservationArchive")
    if not isinstance(strict, bool) or not isinstance(dry_run, bool):
        raise TypeError("strict and dry_run must be booleans")
    source_path = Path(source).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"experimental WAL not found: {source_path}")
    if migration_id is not None and (
        not isinstance(migration_id, str)
        or not migration_id
        or len(migration_id) > 128
        or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
            for character in migration_id
        )
    ):
        raise ValueError("migration_id must use 1-128 ASCII letters, digits, '.', '_', or '-'")

    source_digest = _file_sha256(source_path)
    source_identity = (
        migration_id or hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()[:32]
    )

    errors: list[str] = []
    skipped = loaded = already_present = aliases_registered = 0
    # The command and content of each alias this run registered (or, dry,
    # would register), which a dry run cannot read back from the archive.
    registered: dict[str, tuple[str, str]] = {}
    pending_bytes = 0
    imported_digest = hashlib.sha256()
    # One outer transaction keeps strict imports atomic and avoids one durable
    # SQLite commit per line. The source is streamed, so memory stays bounded by
    # one legacy row plus one archived occurrence. A dry run makes the same
    # checks read-only, so it reports the rows and aliases the import would refuse.
    with nullcontext() if dry_run else archive.batch():
        for line_number, row, parse_error in _iter_legacy_rows(
            source_path,
            digest=imported_digest,
        ):
            if parse_error is not None:
                if strict:
                    raise LegacyMigrationError(parse_error)
                errors.append(parse_error)
                skipped += 1
                continue
            assert row is not None
            occurrence = {
                "source_key": f"legacy-jsonl:{source_identity}:{line_number}",
                "returncode": row["returncode"],
                "created_step": row["created_step"],
                "extra": {
                    **row["extra"],
                    "migration": {
                        "format": "experimental-jsonl-v1",
                        "source_identity": source_identity,
                        "line": line_number,
                        "row_sha256": _row_sha256(row),
                    },
                },
            }
            legacy_id = row.get("obs_id")
            alias = str(legacy_id).lower() if legacy_id else None
            output = (
                None
                if alias is None
                else (
                    row["cmd_signature"],
                    hashlib.sha256(row["full_content"].encode("utf-8")).hexdigest(),
                )
            )
            try:
                if dry_run:
                    existing = archive.check_occurrence(
                        row["cmd_signature"],
                        row["full_content"],
                        pending_bytes=pending_bytes,
                        **occurrence,
                    )
                    new_alias = output is not None and _alias_is_new(
                        archive, registered, alias, output
                    )
                else:
                    # A nested savepoint makes lenient recovery truly row-local:
                    # an alias conflict or late SQLite error cannot leave a body,
                    # sequence advance, or derived index from the rejected row.
                    with archive.batch():
                        existing = archive.check_occurrence(
                            row["cmd_signature"], row["full_content"], **occurrence
                        )
                        record = (
                            existing
                            if existing is not None
                            else archive.append(
                                row["cmd_signature"], row["full_content"], **occurrence
                            )
                        )
                        new_alias = output is not None and _alias_is_new(
                            archive, registered, alias, output
                        )
                        if new_alias:
                            archive.register_alias(alias, record.obs_id)
            # Lenient migration is an explicit file-boundary recovery mode: one
            # malformed or conflicting row must not prevent later independent rows.
            except Exception as exc:  # pylint: disable=broad-exception-caught
                message = f"line {line_number}: {type(exc).__name__}: {exc}"
                if strict:
                    raise LegacyMigrationError(message) from exc
                errors.append(message)
                skipped += 1
                continue
            loaded += 1
            if existing is not None:
                already_present += 1
            else:
                pending_bytes += len(row["full_content"].encode("utf-8"))
            if new_alias:
                registered[alias] = output
                aliases_registered += 1
        if imported_digest.hexdigest() != source_digest:
            raise LegacyMigrationError("experimental WAL changed while migration was running")

    return MigrationReport(
        source=str(source_path),
        destination=archive.path,
        loaded=loaded,
        skipped=skipped,
        aliases_registered=aliases_registered,
        errors=tuple(errors),
        already_present=already_present,
    )


def _alias_is_new(
    archive: SQLiteObservationArchive,
    registered: Mapping[str, tuple[str, str]],
    alias: str,
    output: tuple[str, str],
) -> bool:
    """Whether ``alias`` names nothing yet, for a row with ``output``.

    ``output`` is the row's command and content digest. An alias that
    already names an output with both, from this run or an earlier one,
    names the same output; one that names any other output is a conflict.
    """
    named = registered.get(alias)
    if named is None:
        target = archive.alias_target(alias)
        if target is None:
            return True
        metadata = archive.get_metadata(target)
        named = (metadata.cmd_signature, metadata.content_sha256)
    if named != output:
        raise SourceOccurrenceConflict("legacy alias maps to another observation")
    return False


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_legacy_rows(
    path: Path,
    *,
    digest: Optional[_Digest] = None,
) -> Iterator[tuple[int, Optional[dict[str, Any]], Optional[str]]]:
    with path.open("rb") as source:
        for line_number, raw_line in enumerate(source, 1):
            if digest is not None:
                digest.update(raw_line)
            if not raw_line.strip():
                continue
            try:
                value = json.loads(raw_line.decode("utf-8"))
                row = _validate_legacy_row(value)
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                yield line_number, None, f"line {line_number}: {exc}"
            else:
                yield line_number, row, None


def _validate_legacy_row(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("entry must be a JSON object")
    command = value.get("cmd_signature")
    content = value.get("full_content")
    if not isinstance(command, str) or not command:
        raise ValueError("cmd_signature must be a non-empty string")
    if not isinstance(content, str):
        raise TypeError("full_content must be a string")
    returncode = value.get("returncode", 0) or 0
    created_step = value.get("created_step", 0) or 0
    if not isinstance(returncode, int) or isinstance(returncode, bool):
        raise TypeError("returncode must be an integer")
    if not isinstance(created_step, int) or isinstance(created_step, bool) or created_step < 0:
        raise ValueError("created_step must be a non-negative integer")
    extra = value.get("extra") or {}
    if not isinstance(extra, Mapping):
        raise TypeError("extra must be a JSON object")
    try:
        normalized_extra = json.loads(
            json.dumps(
                dict(extra),
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("extra must be JSON-serializable") from exc
    legacy_id = value.get("obs_id")
    if legacy_id is not None and not is_observation_handle(legacy_id):
        raise ValueError(
            f"obs_id must be {MIN_HANDLE_HEX_CHARS}-{MAX_HANDLE_HEX_CHARS} "
            "hexadecimal characters when present"
        )
    return {
        "obs_id": legacy_id,
        "cmd_signature": command,
        "full_content": content,
        "returncode": returncode,
        "created_step": created_step,
        "extra": normalized_extra,
    }


def _row_sha256(row: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        dict(row),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()

"""Provider guard and experimental WAL migration tests."""

import asyncio
import json
from pathlib import Path

import pytest

from onecomp.compaction.formal import (
    BudgetExceeded,
    BudgetSnapshot,
    InvocationBudgetGuard,
    LegacyMigrationError,
    SQLiteObservationArchive,
    migrate_experimental_wal,
    validate_budget,
)


def test_component_budget_rejects_hidden_or_overlapping_components():
    valid = BudgetSnapshot(
        context_window=100,
        completion_reserve=20,
        baseline=10,
        memory=10,
        recall=20,
        protected_history=10,
        query=10,
        serialization_margin=5,
        labels={"tool_schemas": 5},
    )
    assert validate_budget(valid).remaining == 10
    with pytest.raises(BudgetExceeded):
        validate_budget(
            BudgetSnapshot(
                context_window=100,
                completion_reserve=20,
                baseline=81,
            )
        )
    with pytest.raises(ValueError, match="conflicts"):
        validate_budget(
            BudgetSnapshot(
                context_window=100,
                completion_reserve=20,
                labels={"baseline": 0},
            )
        )
    with pytest.raises(TypeError, match="immutable"):
        valid.labels["new"] = 1


def test_guard_rejects_before_sync_dispatch_and_exposes_coverage():
    invoked = []
    guard = InvocationBudgetGuard(
        context_window=20,
        completion_reserve=5,
        serialization_margin=2,
        count_request=lambda request: len(request["serialized"]),
    )
    assert (
        guard.dispatch(
            {"serialized": "x" * 13},
            lambda request: invoked.append(request) or "ok",
        )
        == "ok"
    )
    with pytest.raises(BudgetExceeded):
        guard.dispatch(
            {"serialized": "x" * 14},
            lambda request: invoked.append(request),
        )
    assert len(invoked) == 1
    assert guard.audit().checked_requests == 2
    assert guard.audit().dispatched_requests == 1
    assert guard.audit().rejected_requests == 1
    assert guard.audit().dispatch_successes == 1
    assert guard.audit().dispatch_failures == 0


def test_guard_distinguishes_dispatch_attempts_from_provider_failures():
    guard = InvocationBudgetGuard(
        context_window=20,
        completion_reserve=5,
        count_request=lambda _request: 1,
    )

    def fail(_request):
        raise RuntimeError("provider failed")

    with pytest.raises(RuntimeError, match="provider failed"):
        guard.dispatch({}, fail)

    audit = guard.audit()
    assert audit.dispatched_requests == 1
    assert audit.dispatch_successes == 0
    assert audit.dispatch_failures == 1


def test_guard_rejects_before_async_dispatch():
    invoked = []
    guard = InvocationBudgetGuard(
        context_window=10,
        completion_reserve=2,
        count_request=len,
    )

    async def invoke(request):
        invoked.append(request)
        return "ok"

    async def scenario():
        assert await guard.dispatch_async("12345678", invoke) == "ok"
        with pytest.raises(BudgetExceeded):
            await guard.dispatch_async("123456789", invoke)

    asyncio.run(scenario())
    assert invoked == ["12345678"]


def test_legacy_migration_preserves_old_citations_and_is_resumable(tmp_path, monkeypatch):
    wal = tmp_path / "experimental.jsonl"
    entries = [
        {
            "obs_id": "deadbeef",
            "cmd_signature": "same",
            "full_content": "same",
            "returncode": 0,
            "created_step": 1,
            "extra": {"call": 1},
        },
        {
            "obs_id": "cafebabe",
            "cmd_signature": "same",
            "full_content": "same",
            "returncode": 0,
            "created_step": 2,
            "extra": {"call": 2},
        },
    ]
    wal.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda _self: pytest.fail("migration must stream instead of read_bytes"),
    )
    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        report = migrate_experimental_wal(wal, archive)
        assert report.loaded == 2
        assert report.aliases_registered == 2
        assert archive.count == 2
        assert archive.get("deadbeef").created_step == 1
        assert archive.get("cafebabe").created_step == 2
        assert archive.get("deadbeef").obs_id != archive.get("cafebabe").obs_id

        repeated = migrate_experimental_wal(wal, archive)
        assert repeated.loaded == 2
        assert repeated.aliases_registered == 0
        assert archive.count == 2


def test_a_legacy_id_shared_by_two_sessions_names_the_same_output(tmp_path):
    shared = {"obs_id": "abd30a6e", "cmd_signature": "git status", "full_content": "clean\n"}
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write_rows(
        first, [shared, {"obs_id": "71fdff4a", "cmd_signature": "echo", "full_content": "a"}]
    )
    _write_rows(
        second, [shared, {"obs_id": "0e3b9c1d", "cmd_signature": "echo", "full_content": "b"}]
    )
    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        migrate_experimental_wal(first, archive)
        named = archive.alias_target("abd30a6e")

        dry = migrate_experimental_wal(second, archive, dry_run=True)
        real = migrate_experimental_wal(second, archive)

        assert dry == real
        assert (real.loaded, real.already_present, real.aliases_registered) == (2, 0, 1)
        assert archive.count == 4
        assert archive.alias_target("abd30a6e") == named
        assert archive.get("0e3b9c1d").full_content == "b"


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_legacy_id_naming_other_content_is_a_conflict(tmp_path, dry_run):
    row = {"obs_id": "abd30a6e", "cmd_signature": "git status", "full_content": "clean"}
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write_rows(first, [row])
    _write_rows(second, [{**row, "full_content": "dirty"}])
    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        migrate_experimental_wal(first, archive)
        with pytest.raises(LegacyMigrationError, match="another observation"):
            migrate_experimental_wal(second, archive, dry_run=dry_run)
        assert archive.count == 1
        assert archive.get("abd30a6e").full_content == "clean"


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_a_dry_run_reports_what_the_import_returns(tmp_path):
    rows = [
        {"obs_id": "deadbeef", "cmd_signature": "a", "full_content": "one"},
        {"obs_id": "cafebabe", "cmd_signature": "b", "full_content": "two"},
        {"obs_id": "feedface", "cmd_signature": "c", "full_content": "x" * 40},
        {"obs_id": "abad1dea", "cmd_signature": "d", "full_content": "four"},
    ]
    wal = tmp_path / "old.jsonl"
    _write_rows(wal, rows[:2])
    with SQLiteObservationArchive(tmp_path / "formal.db", max_archive_bytes=30) as archive:
        migrate_experimental_wal(wal, archive, migration_id="run")
        # Line 2 now differs from what this import committed, line 3 is beyond
        # the quota, and an unrelated observation took the alias of line 5.
        _write_rows(wal, [rows[0], {**rows[1], "full_content": "changed"}, *rows[2:]])
        with wal.open("a") as stream:
            stream.write(
                json.dumps({"obs_id": "0badf00d", "cmd_signature": "e", "full_content": "5"})
            )
        archive.register_alias("0badf00d", archive.append("other", "x").obs_id)
        before = archive.count

        dry = migrate_experimental_wal(
            wal, archive, strict=False, dry_run=True, migration_id="run"
        )
        assert archive.count == before
        real = migrate_experimental_wal(wal, archive, strict=False, migration_id="run")

    assert dry == real
    # Line 1's alias was registered by the first run, so only line 4's is new.
    assert (real.loaded, real.already_present, real.skipped, real.aliases_registered) == (
        2,
        1,
        3,
        1,
    )
    assert [error.split(":")[0] for error in real.errors] == ["line 2", "line 3", "line 5"]


def test_a_repeated_import_reports_the_rows_it_found(tmp_path):
    wal = tmp_path / "old.jsonl"
    _write_rows(wal, [{"cmd_signature": "a", "full_content": "one"}])
    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        first = migrate_experimental_wal(wal, archive)
        _write_rows(
            wal,
            [
                {"cmd_signature": "a", "full_content": "one"},
                {"cmd_signature": "b", "full_content": "two"},
            ],
        )
        second = migrate_experimental_wal(wal, archive)

    assert (first.loaded, first.already_present) == (1, 0)
    assert (second.loaded, second.already_present) == (2, 1)


def test_migration_identity_survives_an_appended_source_file(tmp_path):
    wal = tmp_path / "growing.jsonl"
    first = {"cmd_signature": "first", "full_content": "one"}
    second = {"cmd_signature": "second", "full_content": "two"}
    wal.write_text(json.dumps(first) + "\n")

    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        migrate_experimental_wal(wal, archive, migration_id="stable-run")
        with wal.open("a") as stream:
            stream.write(json.dumps(second) + "\n")
        migrate_experimental_wal(wal, archive, migration_id="stable-run")

        assert archive.count == 2
        assert [record.cmd_signature for record in archive.catalog_page().items] == [
            "first",
            "second",
        ]


def test_migration_rejects_non_standard_json_numbers(tmp_path):
    wal = tmp_path / "nan.jsonl"
    wal.write_text('{"cmd_signature":"cmd","full_content":"body","extra":{"value":NaN}}\n')
    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        with pytest.raises(LegacyMigrationError, match="JSON-serializable"):
            migrate_experimental_wal(wal, archive)
        assert archive.count == 0


def test_migration_rolls_back_if_source_changes_between_validation_and_import(
    tmp_path, monkeypatch
):
    from onecomp.compaction.formal import migration  # pylint: disable=import-outside-toplevel

    wal = tmp_path / "changing.jsonl"
    wal.write_text(json.dumps({"cmd_signature": "cmd", "full_content": "body"}) + "\n")
    monkeypatch.setattr(migration, "_file_sha256", lambda _path: "0" * 64)

    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        with pytest.raises(LegacyMigrationError, match="changed while migration"):
            migrate_experimental_wal(wal, archive)
        assert archive.n_records == 0


def test_migration_strict_mode_validates_before_writing(tmp_path):
    wal = tmp_path / "broken.jsonl"
    wal.write_text(
        json.dumps(
            {
                "obs_id": "deadbeef",
                "cmd_signature": "cmd",
                "full_content": "body",
            }
        )
        + "\n{broken\n"
    )
    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        with pytest.raises(LegacyMigrationError, match="line 2"):
            migrate_experimental_wal(wal, archive, strict=True)
        assert archive.count == 0

        report = migrate_experimental_wal(wal, archive, strict=False)
        assert report.loaded == 1
        assert report.skipped == 1
        assert archive.get("deadbeef").full_content == "body"


def test_a_strict_import_that_fails_mid_file_leaves_the_archive_as_it_was(tmp_path):
    wal = tmp_path / "broken.jsonl"
    _write_rows(
        wal,
        [
            {"obs_id": "deadbeef", "cmd_signature": "cmd", "full_content": "body"},
            {"obs_id": "cafebabe", "cmd_signature": "cmd", "full_content": 7},
            {"obs_id": "feedface", "cmd_signature": "late", "full_content": "never read"},
        ],
    )
    path = tmp_path / "formal.db"
    with SQLiteObservationArchive(path) as archive:
        kept = archive.append("kept", "before the import")
        with pytest.raises(LegacyMigrationError, match="line 2"):
            migrate_experimental_wal(wal, archive)
        assert archive.known_ids() == [kept.obs_id]
        assert archive.alias_target("deadbeef") is None
        assert archive.stats().body_bytes == len("before the import")

    with SQLiteObservationArchive(path) as reopened:
        assert reopened.append("after", "next").sequence == kept.sequence + 1


def test_lenient_migration_rolls_back_an_alias_conflict_row(tmp_path):
    wal = tmp_path / "alias-conflict.jsonl"
    wal.write_text(
        json.dumps(
            {
                "obs_id": "deadbeef",
                "cmd_signature": "rejected",
                "full_content": "must not survive",
            }
        )
        + "\n"
    )
    with SQLiteObservationArchive(tmp_path / "formal.db") as archive:
        existing = archive.append("existing", "trusted")
        archive.register_alias("deadbeef", existing.obs_id)

        report = migrate_experimental_wal(wal, archive, strict=False)

        assert report.loaded == 0
        assert report.skipped == 1
        assert archive.known_ids() == [existing.obs_id]
        accepted = archive.append("after", "next")
        assert accepted.sequence == 1

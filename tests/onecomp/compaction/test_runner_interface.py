"""OneComp-style compaction configuration and runner tests."""

import secrets
import sys
import threading
from pathlib import Path

import pytest

from onecomp.compaction import (
    ArcEngineConfig,
    BudgetExceeded,
    CompactionConfig,
    CompactionRunner,
    InvalidAction,
    RecallRequiresChunking,
    compactor,
    sanitize_messages,
)
from onecomp.compaction.adapters.messages import total_text_chars
from onecomp.compaction.config import load_summary_key
from onecomp.compaction.formal import UnknownObservation
from onecomp.compaction.runner import _message_chars


@pytest.mark.parametrize(
    "field,pattern",
    [
        ("action_regex", r"```bash.*```"),
        ("observation_regex", r"(<output>)(.*)</output>"),
    ],
)
def test_config_requires_one_extractor_capture_group(field, pattern):
    with pytest.raises(ValueError, match="exactly one capture group"):
        CompactionConfig(**{field: pattern})


def test_config_is_side_effect_free_serializable_and_has_explicit_profiles(tmp_path):
    root = tmp_path / "run"
    config = CompactionConfig.persistent(root, max_recall_units=64)
    assert not root.exists()
    assert config.profile == "formal-v1"
    assert config.to_dict()["archive_path"] == str(root / "archive.sqlite3")

    experimental = CompactionConfig.experimental(tmp_path / "legacy.jsonl")
    assert experimental.profile == "experimental-v1"
    assert experimental.archive_path == tmp_path / "legacy.jsonl"

    # No per-response recall bound by default, except where a prompt states one.
    assert config.to_dict()["recalls_per_step"] is None
    assert config.recall_limit is None
    assert experimental.recall_limit == ArcEngineConfig.recall_per_step
    assert CompactionConfig.experimental(recalls_per_step=5).recall_limit == 5


def test_a_formal_runner_serves_any_number_of_recalls_per_response_by_default():
    with CompactionRunner(CompactionConfig()) as runner:
        record = runner.record_observation(command="cat a", content="RECALLED")
        runner.begin_step()
        messages: list[dict] = []
        for _ in range(10):
            runner.handle_action(f"_recall §{record.obs_id}", messages)
        assert len(messages) == 10
        assert all("RECALLED" in message["content"] for message in messages)


def test_formal_runner_records_occurrences_compacts_and_recovers_exactly(tmp_path):
    config = CompactionConfig.persistent(
        tmp_path / "run",
        keep_recent=1,
        result_max_chars=10,
        max_recall_units=4096,
    )
    with CompactionRunner(config) as runner:
        runner.begin_step()
        first = runner.record_observation(
            command="cat output.log",
            content="identical long output",
            source_key="tool-call-1",
        )
        second = runner.record_observation(
            command="cat output.log",
            content="identical long output",
            source_key="tool-call-2",
        )
        assert first.obs_id != second.obs_id

        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "```bash\ncat output.log\n```"},
            runner.make_observation_message(first),
            {"role": "assistant", "content": "```bash\necho next\n```"},
            runner.make_observation_message(second),
            {"role": "assistant", "content": "recent thought"},
            {"role": "user", "content": "recent result"},
        ]
        compacted = runner.compact(messages)
        summary = compacted[2]["content"]
        assert f"§{first.obs_id}" in summary
        assert f"§{second.obs_id}" in summary
        assert first.content_sha256 in summary
        assert "Use _catalog" in summary

        action_messages = []
        response = runner.handle_action(f"_recall §{first.obs_id}", action_messages)
        assert response is not None
        assert response.body == first.full_content
        assert action_messages[-1]["content"] == first.full_content
        sanitized = sanitize_messages(action_messages)
        assert sanitized == [{"role": "user", "content": first.full_content}]

        assert runner.handle_action("pytest -q", action_messages) is None
        with pytest.raises(InvalidAction):
            runner.handle_action(f"_recall §{first.obs_id} # unsafe suffix")
        status = runner.status()
        assert status["profile"] == "formal-v1"
        assert status["archive"]["observations"] == 2
        assert status["archive"]["recall_count"] == 1

    archive_path = Path(config.archive_path)
    assert archive_path.is_file()


def test_formal_runner_requires_explicit_trust_for_non_verbatim_rendering(tmp_path):
    with CompactionRunner(CompactionConfig.persistent(tmp_path / "run")) as runner:
        record = runner.record_observation(command="tool", content="canonical")
        with pytest.raises(ValueError, match="complete archived body"):
            runner.make_observation_message(record, rendered="display-only")
        message = runner.make_observation_message(
            record,
            rendered="display-only",
            trusted_rendering=True,
        )

    assert message["_obs_id"] == record.obs_id
    assert message["_arc_rendered_kind"] == "trusted_custom"


def test_runner_close_waits_for_an_active_operation(tmp_path, monkeypatch):
    runner = CompactionRunner(CompactionConfig.persistent(tmp_path / "run"))
    assert runner.service is not None
    entered = threading.Event()
    release = threading.Event()
    original = runner.service.record

    def delayed_record(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner.service, "record", delayed_record)
    recorded = []
    worker = threading.Thread(
        target=lambda: recorded.append(runner.record_observation(command="tool", content="body"))
    )
    closer = threading.Thread(target=runner.close)
    worker.start()
    assert entered.wait(timeout=5)
    closer.start()
    assert closer.is_alive()
    release.set()
    worker.join(timeout=5)
    closer.join(timeout=5)

    assert recorded[0].full_content == "body"
    with pytest.raises(RuntimeError, match="closed"):
        runner.status()


def test_runner_hard_recall_limit_requires_chunking(tmp_path):
    config = CompactionConfig.persistent(tmp_path / "run", max_recall_units=8)
    with CompactionRunner(config) as runner:
        record = runner.record_observation(
            command="cmd",
            content="0123456789abcdef",
            source_key="call",
        )
        with pytest.raises(RecallRequiresChunking):
            runner.handle_action(f"_recall §{record.obs_id}")
        chunk = runner.handle_action(f"_recall_chunk §{record.obs_id} 1")
        assert chunk is not None
        assert chunk.body == "89abcdef"


def test_formal_citation_respects_asymmetric_preview_limits_without_overlap(tmp_path):
    config = CompactionConfig.persistent(
        tmp_path / "run",
        keep_recent=1,
        result_max_chars=4,
        citation_head_chars=0,
        citation_tail_chars=5,
    )
    with CompactionRunner(config) as runner:
        record = runner.record_observation(command="cmd", content="0123456789")
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "run"},
            runner.make_observation_message(record),
            {"role": "assistant", "content": "recent"},
            {"role": "user", "content": "tail"},
        ]
        summary = runner.compact(messages)[2]["content"]

    assert "…\n56789" in summary
    assert "01234" not in summary
    assert summary.count("56789") == 1


def test_runner_provider_guard_uses_configured_final_envelope():
    config = CompactionConfig(
        context_window=20,
        completion_reserve=5,
        serialization_margin=2,
    )
    with CompactionRunner(config) as runner:
        guard = runner.create_budget_guard(lambda request: len(request["serialized_request"]))
        assert (
            guard.dispatch(
                {"serialized_request": "x" * 13},
                lambda request: request["serialized_request"],
            )
            == "x" * 13
        )


def test_experimental_profile_remains_available_without_formal_semantics(tmp_path):
    config = CompactionConfig.experimental(
        tmp_path / "legacy.jsonl",
        max_recall_units=100,
    )
    with CompactionRunner(config) as runner:
        runner.begin_step()
        first = runner.record_observation(command="cmd", content="same")
        second = runner.record_observation(command="cmd", content="same")
        assert first.obs_id == second.obs_id
        assert runner.profile == "experimental-v1"


def test_formal_action_allowance_charges_failed_attempts_and_catalog_has_no_null_tag(tmp_path):
    config = CompactionConfig.persistent(tmp_path / "run", recalls_per_step=2)
    with CompactionRunner(config) as runner:
        runner.begin_step()
        runner.record_observation(command="cmd", content="body")
        with pytest.raises(UnknownObservation):
            runner.handle_action(f"_recall §{'0' * 32}")
        with pytest.raises(InvalidAction):
            runner.handle_action("_recall missing-section-sign")
        with pytest.raises(InvalidAction, match="allowance exceeded"):
            runner.handle_action(f"_recall §{'1' * 32}")

        runner.begin_step()
        messages = []
        runner.handle_action("_catalog", messages)
        assert "_obs_id" not in messages[0]
        assert messages[0]["_is_recall"] is False


def test_runner_budget_uses_the_same_provider_text_projection_for_content_blocks():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "content": "x" * 5000}],
        },
    ]
    assert _message_chars(messages) == total_text_chars(messages) == 5005


def test_formal_token_budget_uses_host_counter_and_fails_closed(tmp_path):
    config = CompactionConfig.persistent(
        tmp_path / "run",
        keep_recent=1,
        result_max_chars=40,
        summary_max_chars=1200,
    )
    with CompactionRunner(config) as runner:
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
        ]
        for index in range(8):
            record = runner.record_observation(
                command=f"tool-{index}",
                content="x" * 1000,
                source_key=f"call-{index}",
            )
            messages.extend(
                [
                    {"role": "assistant", "content": f"tool-{index}"},
                    runner.make_observation_message(record),
                ]
            )

        def count_tokens(candidate):
            return sum((len(str(message.get("content", ""))) + 3) // 4 for message in candidate)

        compacted = runner.enforce_token_budget(messages, 500, count_tokens)
        assert count_tokens(sanitize_messages(compacted)) <= 500
        assert runner.events[-1]["enforced_token_limit"] == 500
        with pytest.raises(BudgetExceeded, match="token envelope"):
            runner.enforce_token_budget(messages, 1, count_tokens)


def test_runner_token_budget_fails_closed_for_experimental_compatibility_profile():
    with CompactionRunner(CompactionConfig(profile="experimental-v1")) as runner:
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "task"},
        ]

        with pytest.raises(BudgetExceeded, match="experimental compaction"):
            runner.enforce_token_budget(messages, 1, lambda _messages: 2)


def test_runner_char_budget_fails_closed_for_experimental_compatibility_profile():
    # The experimental engine's own char budget is best effort: with nothing
    # compactable it returns the history unchanged and over the limit.
    with CompactionRunner(CompactionConfig(profile="experimental-v1")) as runner:
        messages = [
            {"role": "system", "content": "system " * 20},
            {"role": "user", "content": "task " * 20},
        ]

        with pytest.raises(BudgetExceeded, match="experimental compaction"):
            runner.enforce_char_budget(messages, 10)
        assert runner.enforce_char_budget(messages, 10_000) is messages


def test_a_refused_experimental_budget_leaves_the_engine_as_it_was():
    config = CompactionConfig(profile="experimental-v1", keep_recent=1, recalls_per_step=10)
    with CompactionRunner(config) as runner:
        engine = runner._engine  # pylint: disable=protected-access
        messages = [{"role": "system", "content": "S" * 400}, {"role": "user", "content": "task"}]
        recalled = []
        for index in range(3):
            engine.begin_step()
            messages.append({"role": "assistant", "content": f"run\n\n```bash\ncmd{index}\n```"})
            record = engine.record_observation(command=f"cmd{index}", content="D" * 1000)
            messages.append(engine.make_observation_message(record))
            engine.handle_action(f"_recall §{record.obs_id}", messages)
            recalled.append(record.obs_id)
        before = (
            list(engine.in_context_obs),
            len(engine.eviction_log),
            len(engine.compaction_log),
        )
        assert before[0] == recalled

        # The protected system prompt alone exceeds this envelope.
        with pytest.raises(BudgetExceeded, match="experimental compaction"):
            runner.enforce_char_budget(messages, 300)

        # The caller keeps its history, recalls included, and so does the engine.
        after = (list(engine.in_context_obs), len(engine.eviction_log), len(engine.compaction_log))
        assert after == before


def test_char_budget_keeps_the_largest_summary_that_fits():
    with CompactionRunner(CompactionConfig(keep_recent=1, summary_max_chars=6000)) as runner:
        messages = [{"role": "system", "content": "S" * 20}, {"role": "user", "content": "task"}]
        for index in range(12):
            runner.begin_step()
            messages.append({"role": "assistant", "content": f"step {index} " * 30})
            if index == 4:
                messages.append({"role": "system", "content": "mid-update " * 10})
            record = runner.record_observation(command=f"cmd{index}", content=f"{index}" * 900)
            messages.append(runner.make_observation_message(record))
        render = runner._formal_plan(messages)  # pylint: disable=protected-access
        sizes = [total_text_chars(render(cap)) for cap in range(1, 6001)]
        for limit in range(sizes[0], sizes[-1] + 1, (sizes[-1] - sizes[0]) // 40 or 1):
            largest = max(size for size in sizes if size <= limit)
            assert total_text_chars(runner.enforce_char_budget(messages, limit)) == largest


def test_char_budget_accepts_every_envelope_the_smallest_summary_fits():
    # A mid-history system update stays outside the summary, and the configured
    # summary cap exceeds the summary's natural length: stepping the cap down by
    # the overflow alone used to stall above a feasible size.
    with CompactionRunner(CompactionConfig(keep_recent=1, summary_max_chars=5000)) as runner:
        messages = [{"role": "system", "content": "S" * 20}, {"role": "user", "content": "task"}]
        for index in range(6):
            runner.begin_step()
            messages.append({"role": "assistant", "content": "think " * 40 + f"cmd{index}"})
            if index == 2:
                messages.append({"role": "system", "content": "mid-update " * 10})
            record = runner.record_observation(command=f"cmd{index}", content="o" * 1500)
            messages.append(runner.make_observation_message(record))
        floor = total_text_chars(runner._compact_formal(messages, summary_max_chars=1))
        for limit in range(floor, floor + 700, 7):
            assert total_text_chars(runner.enforce_char_budget(messages, limit)) <= limit
        with pytest.raises(BudgetExceeded):
            runner.enforce_char_budget(messages, floor - 1)


def test_budget_passes_cite_long_bodies_without_loading_them(tmp_path, monkeypatch):
    from onecomp.compaction import compactor

    config = CompactionConfig.persistent(tmp_path / "run", keep_recent=1, result_max_chars=40)
    with CompactionRunner(config) as runner:
        messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
        for index, body in enumerate(["short body"] + [f"{n} " + "x" * 50_000 for n in range(4)]):
            record = runner.record_observation(command=f"tool-{index}", content=body)
            messages += [
                {"role": "assistant", "content": f"tool-{index}"},
                runner.make_observation_message(record),
            ]
        messages += [
            {"role": "assistant", "content": "recent"},
            {"role": "user", "content": "end"},
        ]
        floor = total_text_chars(runner._compact_formal(messages, summary_max_chars=1))
        limit = (floor + total_text_chars(runner._compact_formal(messages))) // 2

        def tokens(candidate):
            return total_text_chars(candidate) // 4

        with monkeypatch.context() as whole:
            whole.setattr(
                compactor,
                "_summary_record",
                lambda store, obs_id, _limit: (store.get(obs_id), None),
            )
            expected = (
                runner.enforce_char_budget(messages, limit),
                runner.enforce_token_budget(messages, limit // 4, tokens),
            )
        loaded = []
        get = runner.archive.get
        monkeypatch.setattr(
            runner.archive, "get", lambda obs_id: loaded.append(get(obs_id)) or loaded[-1]
        )

        assert runner.enforce_char_budget(messages, limit) == expected[0]
        assert runner.enforce_token_budget(messages, limit // 4, tokens) == expected[1]
    assert loaded and all(record.char_count <= 40 for record in loaded)


def _tool_history(runner, outputs):
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    records = []
    for index, body in enumerate(outputs):
        command = f"pytest tests/test_{index}.py"
        records.append(runner.record_observation(command=command, content=body))
        messages += [
            {"role": "assistant", "content": f"```bash\n{command}\n```"},
            runner.make_observation_message(records[-1]),
        ]
    messages += [{"role": "assistant", "content": "recent"}, {"role": "user", "content": "end"}]
    return messages, records


def test_summary_cites_an_output_only_when_the_citation_is_shorter():
    with CompactionRunner(CompactionConfig(keep_recent=1)) as runner:
        messages, (short, long) = _tool_history(runner, ["s" * 550, "l" * 5000])
        summary = runner.compact(messages)[2]["content"]

    assert f'<observation_inline id="§{short.obs_id}"' in summary
    assert "s" * 550 in summary
    assert f'<observation_ref id="§{long.obs_id}"' in summary
    assert "l" * 600 not in summary
    # The recall note is stated once, not in every citation.
    assert summary.count("<recovery>") == 1
    assert summary.index("<recovery>") < summary.index("<observation_inline")


def test_an_explicit_result_max_chars_keeps_its_fixed_threshold():
    with CompactionRunner(CompactionConfig(keep_recent=1, result_max_chars=500)) as runner:
        messages, (short,) = _tool_history(runner, ["s" * 550])
        summary = runner.compact(messages)[2]["content"]
    assert f'<observation_ref id="§{short.obs_id}"' in summary


def test_a_summary_is_at_most_one_page_unless_bounded_otherwise():
    assert CompactionConfig().summary_limit == CompactionConfig().inline_max_chars
    assert CompactionConfig(inline_max_chars=0, max_recall_units=64).summary_limit == 64
    assert CompactionConfig(summary_max_chars=0).summary_limit == 0
    assert CompactionConfig.experimental().summary_limit == ArcEngineConfig.summary_max_chars
    with pytest.raises(ValueError, match="summary_max_chars"):
        CompactionConfig(summary_max_chars=-1)

    with CompactionRunner(CompactionConfig(keep_recent=1, inline_max_chars=2500)) as runner:
        messages, _records = _tool_history(runner, [f"{n}" * 3000 for n in range(10)])
        summary = runner.compact(messages)[2]["content"]
    assert len(summary) <= 2500


def test_a_summary_cut_to_its_budget_lists_older_outputs_by_command():
    with CompactionRunner(CompactionConfig(keep_recent=1)) as runner:
        messages, records = _tool_history(runner, [f"{n}" * 3000 for n in range(10)])
        summary = runner._compact_formal(messages, summary_max_chars=2500)[2]["content"]

    assert len(summary) <= 2500
    listed = [record for record in records if f"§{record.obs_id} pytest" in summary]
    assert listed
    for record in listed:
        index = records.index(record)
        assert f"§{record.obs_id} pytest tests/test_{index}.py" in summary.splitlines()
    assert "<recovery>" not in summary


@pytest.mark.parametrize("max_telemetry_events", [0, 1])
def test_compactions_are_counted_past_the_telemetry_it_keeps(max_telemetry_events):
    config = CompactionConfig(keep_recent=1, max_telemetry_events=max_telemetry_events)
    with CompactionRunner(config) as runner:
        for _ in range(3):
            messages, _records = _tool_history(runner, ["l" * 5000, "m" * 5000])
            runner.compact(messages)
        assert runner.compactions == 3
        assert len(runner.events) <= max_telemetry_events


@pytest.mark.parametrize("key_file", [False, True])
def test_a_key_file_lets_a_reopened_archive_trust_its_summaries(tmp_path, monkeypatch, key_file):
    settings = {"summary_key_path": tmp_path / "summary.key"} if key_file else {}
    config = CompactionConfig.persistent(tmp_path / "arc", keep_recent=1, **settings)
    with CompactionRunner(config) as runner:
        messages, _records = _tool_history(runner, ["l" * 5000])
        prior = runner.compact(messages)[2]
    # A restarted process draws a key of its own.
    monkeypatch.setattr(
        compactor, "_SUMMARY_MAC_KEY", secrets.token_bytes(compactor.SUMMARY_KEY_BYTES)
    )
    with CompactionRunner(config) as runner:
        resumed = runner.compact([*messages[:2], prior, *messages[-2:]])[2]

    assert (resumed["content"] == prior["content"]) is key_file
    # Untrusted, the summary is a user message whose archived handles are cited again.
    assert ("user: " + compactor.SUMMARY_HEADER[:20] in resumed["content"]) is not key_file
    assert resumed["_arc_summary"]["observation_ids"] == prior["_arc_summary"]["observation_ids"]


def test_the_summary_key_file_is_made_once_privately_and_checked(tmp_path):
    path = tmp_path / "keys" / "summary.key"
    key = load_summary_key(path)
    assert len(key) == compactor.SUMMARY_KEY_BYTES
    assert load_summary_key(path) == key
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600
    for text in ("not hexadecimal", "00" * (compactor.SUMMARY_KEY_BYTES - 1)):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="summary key file"):
            load_summary_key(path)


def test_a_summary_key_is_long_enough_and_only_formal_archives_keep_one(tmp_path):
    with pytest.raises(ValueError, match="summary_key"):
        compactor.compact_messages_arc(
            [{"role": "user", "content": "task"}],
            summary_key=b"short",
        )
    with pytest.raises(ValueError, match="formal-v1"):
        CompactionConfig.experimental(summary_key_path=tmp_path / "summary.key")
    assert CompactionConfig(summary_key_path=tmp_path / "k").to_dict()["summary_key_path"] == str(
        tmp_path / "k"
    )

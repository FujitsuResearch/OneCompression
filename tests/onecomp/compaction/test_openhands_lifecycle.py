"""Lifecycle and conversion regressions of the OpenHands ARC condenser (real SDK)."""

# pylint: disable=wrong-import-position,protected-access

from __future__ import annotations

import gc
import json
import os
import re
import uuid
from types import SimpleNamespace

import pytest

pytest.importorskip("openhands.sdk", reason="optional OpenHands SDK")

from openhands.sdk import LLM, Agent, LocalConversation  # noqa: E402
from openhands.sdk.context.condenser import LLMSummarizingCondenser  # noqa: E402
from openhands.sdk.context.condenser.base import NoCondensationAvailableException  # noqa: E402
from openhands.sdk.context.view import View  # noqa: E402
from openhands.sdk.event import (  # noqa: E402
    ActionEvent,
    AgentErrorEvent,
    Condensation,
    CondensationRequest,
    MessageEvent,
    ObservationEvent,
    SystemPromptEvent,
    UserRejectObservation,
)
from openhands.sdk.llm import ImageContent, Message, MessageToolCall, TextContent  # noqa: E402
from openhands.sdk.tool import Action, Observation  # noqa: E402

import onecomp.compaction.adapters.openhands as openhands_adapter  # noqa: E402
from onecomp.compaction.adapters.openhands import OpenHandsArcCondenser  # noqa: E402

_HANDLE_RE = re.compile("§([0-9a-f]{4,128})")


class _ShellAction(Action):
    command: str


class _ShellObservation(Observation):
    pass


def _user(text: str) -> MessageEvent:
    return MessageEvent(
        source="user", llm_message=Message(role="user", content=[TextContent(text=text)])
    )


def _action(index: int, tool: str = "terminal") -> ActionEvent:
    call_id = f"call-{index}"
    return ActionEvent(
        source="agent",
        thought=[TextContent(text=f"step {index}")],
        action=_ShellAction(command=f"cat shard-{index}.log"),
        tool_name=tool,
        tool_call_id=call_id,
        tool_call=MessageToolCall(
            id=call_id,
            name=tool,
            arguments=json.dumps({"command": f"cat shard-{index}.log"}),
            origin="completion",
        ),
        llm_response_id=f"response-{index}",
    )


def _pair(index: int, body: str) -> tuple[ActionEvent, ObservationEvent]:
    action = _action(index)
    observation = ObservationEvent(
        source="environment",
        observation=_ShellObservation.from_text(body),
        tool_name="terminal",
        tool_call_id=action.tool_call_id,
        action_id=action.id,
    )
    return action, observation


def _trajectory(start: int, count: int) -> list:
    events: list = []
    for index in range(start, start + count):
        events.extend(_pair(index, f"NEEDLE_{index}\n" + "x" * 600))
    return events


def _handles(text: str) -> set[str]:
    return set(_HANDLE_RE.findall(text or ""))


def _condenser(**overrides) -> OpenHandsArcCondenser:
    settings = dict(max_size=8, keep_first=1, result_max_chars=64, summary_max_chars=20_000)
    settings.update(overrides)
    return OpenHandsArcCondenser(**settings)


def _archive_record(condenser: OpenHandsArcCondenser, needle: str):
    archive = condenser.engine.archive
    return next(
        archive.get(obs_id)
        for obs_id in archive.known_ids()
        if needle in archive.get(obs_id).full_content
    )


def test_window_defaults_follow_the_sdk_summarizing_condenser():
    condenser = OpenHandsArcCondenser()
    fields = LLMSummarizingCondenser.model_fields
    assert condenser.max_size == fields["max_size"].default
    assert condenser.keep_first == fields["keep_first"].default
    assert condenser.minimum_progress == fields["minimum_progress"].default


def test_tools_are_sdk_specs_resolved_through_a_resumed_conversation(tmp_path):
    wal = tmp_path / "arc.sqlite3"
    conversation_id = uuid.uuid4()

    def run(**overrides):
        condenser = _condenser(runtime_id="resumed-runtime", wal_path=str(wal), **overrides)
        specs = condenser.tools()
        assert [spec.name for spec in specs] == [
            openhands_adapter._RECALL_TOOL_SPEC,
            openhands_adapter._LIST_TOOL_SPEC,
        ]
        agent = Agent(
            llm=LLM(model="gpt-4o", api_key="sk-none", usage_id="agent"),
            tools=specs,
            condenser=condenser,
        )
        conversation = LocalConversation(
            agent=agent,
            workspace=str(tmp_path),
            persistence_dir=str(tmp_path / "conversations"),
            conversation_id=conversation_id,
            visualizer=None,
        )
        conversation._ensure_agent_ready()
        return condenser, conversation

    first, conversation = run()
    record = first.engine.record_observation(command="cat a", content="BODY-A" * 50)
    conversation.close()
    first.close()

    # Resuming rebuilds a throwaway condenser from persisted state; it must not
    # hold the archive, and a changed configuration takes the archive over.
    second, conversation = run(result_max_chars=100)
    runtime = openhands_adapter._RUNTIMES["resumed-runtime"]
    assert len(runtime.holders) == 1
    tools = conversation.agent.tools_map
    listed = tools["arc_list_observations"].executor(openhands_adapter.OpenHandsArcListAction())
    assert listed.is_error is False
    assert record.obs_id in listed.text
    assert second.engine.config.result_max_chars == 100
    conversation.close()
    second.close()
    assert "resumed-runtime" not in openhands_adapter._RUNTIMES
    assert runtime.engine is None
    os.remove(wal)  # Windows refuses this while any engine keeps the file open.


def test_one_archive_never_has_two_live_engines(tmp_path):
    wal = str(tmp_path / "arc.sqlite3")
    first = _condenser(runtime_id="archive-a", wal_path=wal)
    second = _condenser(runtime_id="archive-b", wal_path=wal)
    try:
        record = first.engine.record_observation(command="cat a", content="first owner")
        first_runtime = openhands_adapter._RUNTIMES["archive-a"]
        assert second.engine.archive.get(record.obs_id).full_content == "first owner"
        assert first_runtime.engine is None and first_runtime.retired
        assert first.engine.archive.get(record.obs_id).full_content == "first owner"
        live = [runtime for runtime in openhands_adapter._RUNTIMES.values() if runtime.engine]
        assert len([runtime for runtime in live if runtime.archive_key is not None]) == 1
    finally:
        first.close()
        second.close()
    os.remove(wal)


def test_close_and_garbage_collection_close_the_engine(tmp_path):
    wal = str(tmp_path / "arc.sqlite3")
    condenser = _condenser(runtime_id="collected-runtime", wal_path=wal)
    condenser.engine.record_observation(command="cat a", content="body")
    runtime = openhands_adapter._RUNTIMES["collected-runtime"]
    del condenser
    gc.collect()
    assert runtime.engine is None
    assert "collected-runtime" not in openhands_adapter._RUNTIMES
    os.remove(wal)

    closed = _condenser(runtime_id="closed-runtime")
    closed.engine.record_observation(command="cat a", content="body")
    runtime = openhands_adapter._RUNTIMES["closed-runtime"]
    closed.close()
    assert runtime.engine is None
    with pytest.raises(RuntimeError, match="closed"):
        closed.engine


def test_unsafe_window_falls_back_to_a_hard_reset_instead_of_raising():
    condenser = _condenser(max_size=12, keep_first=4)
    try:
        view = View.from_events([_user("task"), _user("more"), CondensationRequest()])
        with pytest.raises(NoCondensationAvailableException):
            condenser.get_condensation(view)
        condensation = condenser.condense(view)
        assert isinstance(condensation, Condensation)
    finally:
        condenser.close()


def test_errors_and_rejections_are_archived_as_failures_with_their_command():
    error_action = _action(1)
    error = AgentErrorEvent(
        tool_name="terminal",
        tool_call_id=error_action.tool_call_id,
        error="ERROR_BODY: terminal crashed",
    )
    reject_action = _action(2)
    reject = UserRejectObservation(
        tool_name="terminal",
        tool_call_id=reject_action.tool_call_id,
        action_id=reject_action.id,
        rejection_reason="REJECT_BODY: not allowed",
    )
    events = [_user("task"), error_action, error, reject_action, reject, *_trajectory(3, 4)]
    condenser = _condenser()
    try:
        assert isinstance(condenser.condense(View.from_events(events)), Condensation)
        for needle, action in (("ERROR_BODY", error_action), ("REJECT_BODY", reject_action)):
            record = _archive_record(condenser, needle)
            assert record.returncode == openhands_adapter._ERROR_RETURNCODE
            assert action.action.command in record.cmd_signature
        assert _archive_record(condenser, "NEEDLE_3").returncode == 0
    finally:
        condenser.close()


@pytest.mark.parametrize("keep_first", [0, 1])
def test_the_system_prompt_and_the_task_are_never_forgotten(keep_first):
    system = SystemPromptEvent(system_prompt=TextContent(text="You are careful."), tools=[])
    task = _user("task")
    events = [system, task, *_trajectory(0, 5)]
    condenser = _condenser(keep_first=keep_first)
    try:
        view = View.from_events(events)
        condensation = condenser.condense(view)
        assert isinstance(condensation, Condensation)
        assert not {system.id, task.id} & set(condensation.forgotten_event_ids)
        reset = condenser.hard_context_reset(view)
        assert not {system.id, task.id} & set(reset.forgotten_event_ids)
        assert reset.summary_offset == 2
    finally:
        condenser.close()


def test_an_image_in_an_observation_is_reported_as_not_archived():
    action = _action(0)
    observation = ObservationEvent(
        source="environment",
        observation=_ShellObservation(
            content=[
                TextContent(text="IMAGE_CAPTION screenshot follows"),
                ImageContent(image_urls=["data:image/png;base64,iVBORw0KGgo="]),
            ]
        ),
        tool_name="terminal",
        tool_call_id=action.tool_call_id,
        action_id=action.id,
    )
    events = [_user("task"), action, observation, *_trajectory(1, 4)]
    condenser = _condenser()
    try:
        condenser.condense(View.from_events(events))
        content = _archive_record(condenser, "IMAGE_CAPTION").full_content
        assert content.startswith("[1 image block(s) in this observation were not archived")
        assert "iVBORw0KGgo" not in content
    finally:
        condenser.close()


def test_later_condensations_keep_every_earlier_citation(tmp_path):
    wal = str(tmp_path / "arc.sqlite3")
    condenser = _condenser(runtime_id="progressive", wal_path=wal)
    events = [_user("task"), *_trajectory(0, 5)]
    first = condenser.condense(View.from_events(events))
    first_handles = _handles(first.summary)
    assert len(first_handles) >= 4
    events += [first, *_trajectory(5, 5)]
    second = condenser.condense(View.from_events(events))
    assert first_handles <= _handles(second.summary)

    # A restarted process no longer remembers the first summary; its archived
    # citations still survive, re-cited from the archive.
    events += [second, *_trajectory(10, 5)]
    condenser.close()
    restarted = _condenser(runtime_id="progressive", wal_path=wal)
    try:
        third = restarted.condense(View.from_events(events))
        assert first_handles | _handles(second.summary) <= _handles(third.summary)
        for obs_id in first_handles:
            assert restarted.engine.archive.has(obs_id)
    finally:
        restarted.close()


def test_recall_accepts_a_handle_as_cited_or_upper_case():
    condenser = _condenser()
    try:
        record = condenser.engine.record_observation(command="cat a", content="CASE_BODY")
        condenser.engine.begin_step()
        assert "CASE_BODY" in condenser.recall(record.obs_id.upper(), "full")
        assert "CASE_BODY" in condenser.recall(f" §{record.obs_id}", "full")
    finally:
        condenser.close()


@pytest.mark.parametrize("max_size, keep_first", [(10, 4), (12, 4), (8, 2), (8, 3)])
def test_the_window_rule_is_the_sdk_summarizing_condensers(max_size, keep_first):
    llm = LLM(model="gpt-4o", api_key="sk-none", usage_id="condenser")

    def accepted(make) -> bool:
        try:
            condenser = make(max_size=max_size, keep_first=keep_first)
        except ValueError:
            return False
        if isinstance(condenser, OpenHandsArcCondenser):
            condenser.close()
        return True

    sdk = accepted(lambda **window: LLMSummarizingCondenser(llm=llm, **window))
    assert accepted(OpenHandsArcCondenser) == sdk


def test_token_pressure_is_measured_against_the_agent_llm_input_limit(monkeypatch):
    monkeypatch.setattr(openhands_adapter, "get_total_token_count", lambda _events, _llm: 100)
    hard = openhands_adapter.CondensationRequirement.HARD
    view = View.from_events([_user("task")])
    below, at = (SimpleNamespace(effective_max_input_tokens=limit) for limit in (99, 100))
    unbounded, bounded = _condenser(), _condenser(max_tokens=99)
    try:
        assert unbounded.condensation_requirement(view, below) == hard
        assert unbounded.condensation_requirement(view, at) is None
        assert bounded.condensation_requirement(view, at) == hard
    finally:
        unbounded.close()
        bounded.close()


def test_a_task_too_long_to_keep_is_summarized_by_a_hard_reset(monkeypatch):
    system = SystemPromptEvent(system_prompt=TextContent(text="You are careful."), tools=[])
    task = _user("TASK_START " + "t" * 5000)
    events = [system, task, *_trajectory(0, 3)]
    # Only a view that still holds the task is over the limit.
    monkeypatch.setattr(
        openhands_adapter,
        "get_total_token_count",
        lambda events, _llm: 1_000 if any(event.id == task.id for event in events) else 1,
    )
    condenser = _condenser(max_tokens=100)
    try:
        reset = condenser.hard_context_reset(View.from_events(events), agent_llm=object())
        assert isinstance(reset, Condensation)
        assert task.id in reset.forgotten_event_ids
        assert system.id not in reset.forgotten_event_ids
        assert reset.summary_offset == 1
        assert "TASK_START" in reset.summary
    finally:
        condenser.close()


def test_recall_tools_reach_a_condenser_whose_archive_was_taken_over(tmp_path):
    wal = str(tmp_path / "arc.sqlite3")
    first = _condenser(runtime_id="taken-a", wal_path=wal)
    second = _condenser(runtime_id="taken-b", wal_path=wal)
    try:
        record = first.engine.record_observation(command="cat a", content="TAKEN_BODY")
        runtime = openhands_adapter._RUNTIMES["taken-a"]
        second.engine.begin_step()
        assert runtime.retired
        recall = openhands_adapter.OpenHandsArcRecallTool.create(runtime_id="taken-a")[0]
        action = openhands_adapter.OpenHandsArcRecallAction(obs_id=record.obs_id)
        observation = recall(action)
        assert observation.is_error is False
        assert "TAKEN_BODY" in observation.text
        first.close()
        closed = recall(action)
        assert closed.is_error is True
        assert closed.text == openhands_adapter._UNAVAILABLE
    finally:
        first.close()
        second.close()
    os.remove(wal)


def test_a_list_page_holds_at_most_what_one_recall_prints():
    condenser = _condenser(recall_max_chars=1_000)
    try:
        ids = {
            condenser.engine.record_observation(
                command=f"cat {'deep/' * 20}shard-{index}.log", content=f"body {index}"
            ).obs_id
            for index in range(40)
        }
        listed: list[str] = []
        cursor = 0
        while True:
            page = condenser.list_observations(cursor=cursor)
            assert len(page) <= 1_000
            listing = json.loads(page)
            assert listing["total"] == 40
            listed += [row["obs_id"] for row in listing["observations"]]
            if listing["next_cursor"] is None:
                break
            cursor = listing["next_cursor"]
        assert sorted(listed) == sorted(ids)
        assert len(json.loads(condenser.list_observations(limit=3))["observations"]) == 3
    finally:
        condenser.close()


def test_reading_from_past_the_end_names_the_lines_there_are():
    condenser = _condenser()
    try:
        record = condenser.engine.record_observation(
            command="cat a", content="\n".join(f"line {number}" for number in range(1, 11))
        )
        (recall,) = openhands_adapter.OpenHandsArcRecallTool.create(
            runtime_id=condenser.runtime_id
        )
        for first_line in (11, 50):
            condenser.engine.begin_step()
            action = openhands_adapter.OpenHandsArcRecallAction(
                obs_id=record.obs_id, recall_kind="lines", first_line=first_line
            )
            observation = recall(action)
            assert observation.is_error is True
            assert f"line {first_line} is outside [1, 10]" in observation.text
    finally:
        condenser.close()

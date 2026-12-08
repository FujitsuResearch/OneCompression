"""Optional contract test against the installed OpenHands SDK."""

# pylint: disable=wrong-import-position

from __future__ import annotations

import json
import re

import pytest

pytest.importorskip("openhands.sdk", reason="optional OpenHands SDK")

from openhands.sdk.context.view import View  # noqa: E402
from openhands.sdk.event.llm_convertible import (  # noqa: E402
    ActionEvent,
    MessageEvent,
    ObservationEvent,
)
from openhands.sdk.llm import Message, MessageToolCall, TextContent  # noqa: E402
from openhands.sdk.tool import Action, Observation  # noqa: E402

from onecomp.compaction.adapters.openhands import (  # noqa: E402
    OpenHandsArcCondenser,
    OpenHandsArcListAction,
    OpenHandsArcListTool,
    OpenHandsArcRecallAction,
    OpenHandsArcRecallObservation,
    OpenHandsArcRecallTool,
    _event_command,
)
from onecomp.compaction.formal import RecallRequiresChunking  # noqa: E402


class _ShellAction(Action):
    command: str


class _ShellObservation(Observation):
    pass


class _EditAction(Action):
    command: str
    path: str
    old_str: str | None = None
    new_str: str | None = None


def _trajectory() -> list:
    events = [
        MessageEvent(
            source="user",
            llm_message=Message(
                role="user",
                content=[TextContent(text="Inspect every shard exactly")],
            ),
        )
    ]
    for index in range(4):
        call_id = f"call-{index}"
        action = ActionEvent(
            source="agent",
            thought=[TextContent(text=f"Inspecting shard {index}")],
            action=_ShellAction(command=f"cat shard-{index}.log"),
            tool_name="terminal",
            tool_call_id=call_id,
            tool_call=MessageToolCall(
                id=call_id,
                name="terminal",
                arguments=json.dumps({"command": f"cat shard-{index}.log"}),
                origin="completion",
            ),
            llm_response_id=f"response-{index}",
        )
        observation = ObservationEvent(
            source="environment",
            observation=_ShellObservation.from_text(
                f"NEEDLE_{index}=value-{index}\n" + chr(65 + index) * 3000
            ),
            tool_name="terminal",
            tool_call_id=call_id,
            action_id=action.id,
        )
        events.extend((action, observation))
    return events


def test_native_condensation_archive_and_tools(tmp_path):
    condenser = OpenHandsArcCondenser(
        runtime_id="onecomp-contract-test",
        max_size=6,
        keep_first=1,
        result_max_chars=128,
        summary_max_chars=4000,
        recall_per_step=8,
        recall_max_chars=1024,
        wal_path=str(tmp_path / "archive.sqlite3"),
    )
    try:
        view = View.from_events(_trajectory())
        input_ids = [event.id for event in view.events]
        condensation = condenser.condense(view)

        assert [event.id for event in view.events] == input_ids
        assert condensation.__class__.__name__ == "Condensation"
        assert len(condensation.apply(view.events)) < len(view.events)
        assert condenser.engine.archive is not None
        obs_id = condenser.engine.archive.known_ids()[0]
        record = condenser.engine.archive.get(obs_id)

        with pytest.raises(RecallRequiresChunking):
            condenser.recall(obs_id, "full")
        condenser.engine.begin_step()
        chunk_count = (record.char_count + 1023) // 1024
        chunks = [
            condenser.recall(obs_id, "chunk", chunk_index=index) for index in range(chunk_count)
        ]
        assert "".join(chunks) == record.full_content

        recall_tool = OpenHandsArcRecallTool.create(runtime_id=condenser.runtime_id)[0]
        recalled = recall_tool.executor(
            OpenHandsArcRecallAction(
                obs_id=obs_id,
                recall_kind="chunk",
                chunk_index=0,
            )
        )
        assert not recalled.is_error
        assert recalled.text == chunks[0]

        list_tool = OpenHandsArcListTool.create(runtime_id=condenser.runtime_id)[0]
        listed = list_tool.executor(OpenHandsArcListAction(query="shard", limit=10))
        assert json.loads(listed.text)["total"] == 4
    finally:
        condenser.close()


def test_native_recall_result_reuses_original_archive_occurrence(tmp_path):
    condenser = OpenHandsArcCondenser(
        runtime_id="onecomp-recall-dedup-test",
        max_size=6,
        keep_first=1,
        wal_path=str(tmp_path / "archive.sqlite3"),
    )
    try:
        record = condenser.engine.record_observation(
            command="cat result.log",
            content="already archived body",
            source_key="original-call",
        )
        call_id = "recall-call"
        action = ActionEvent(
            source="agent",
            thought=[TextContent(text="Recall exact evidence")],
            action=OpenHandsArcRecallAction(obs_id=record.obs_id),
            tool_name="arc_recall",
            tool_call_id=call_id,
            tool_call=MessageToolCall(
                id=call_id,
                name="arc_recall",
                arguments=json.dumps({"obs_id": record.obs_id}),
                origin="completion",
            ),
            llm_response_id="recall-response",
        )
        observation = ObservationEvent(
            source="environment",
            observation=OpenHandsArcRecallObservation.from_text(record.full_content),
            tool_name="arc_recall",
            tool_call_id=call_id,
            action_id=action.id,
        )
        converted = condenser._event_to_arc_message(observation, {action.id: action})

        assert converted is not None
        assert converted["_obs_id"] == record.obs_id
        assert condenser.engine.archive is not None
        assert condenser.engine.archive.n_records == 1
    finally:
        condenser.close()


def _tool_call(index: int, action, arguments: dict, text: str) -> list:
    """One agent tool call and its observation."""
    name = "arc_recall" if isinstance(action, OpenHandsArcRecallAction) else "terminal"
    call_id = f"{name}-{index}"
    event = ActionEvent(
        source="agent",
        thought=[TextContent(text=f"step {index}")],
        action=action,
        tool_name=name,
        tool_call_id=call_id,
        tool_call=MessageToolCall(
            id=call_id, name=name, arguments=json.dumps(arguments), origin="completion"
        ),
        llm_response_id=f"response-{index}",
    )
    kind = OpenHandsArcRecallObservation if name == "arc_recall" else _ShellObservation
    observation = ObservationEvent(
        source="environment",
        observation=kind.from_text(text),
        tool_name=name,
        tool_call_id=call_id,
        action_id=event.id,
    )
    return [event, observation]


def test_recall_tool_searches_and_pages_with_calls_that_continue():
    condenser = OpenHandsArcCondenser(max_size=6, keep_first=1, recall_max_chars=1024)
    try:
        body = "".join(f"{n:04d} commit by author-{n % 7}\n" for n in range(1, 301))
        record = condenser.engine.record_observation(command="git log", content=body)
        tool = OpenHandsArcRecallTool.create(runtime_id=condenser.runtime_id)[0]

        def call(**fields):
            return tool(OpenHandsArcRecallAction(obs_id=record.obs_id, **fields))

        # Every call below belongs to one model response: tool calls are not
        # capped unless recall_per_step is set.
        found = call(recall_kind="search", text="0123 commit")
        assert (found.is_error, found.text) == (False, "123:0123 commit by author-4\n")
        too_long = call(recall_kind="full")
        assert too_long.is_error and 'recall_kind="search"' in too_long.text

        pages, fields = [], {"recall_kind": "lines", "first_line": 10}
        while fields:
            page = call(**fields)
            assert not page.is_error and len(page.text) <= 1024
            text, marker, note = page.text.partition("[onecomp ARC] Printed")
            pages.append(text)
            follow = re.search(r"first_line=(\d+), last_line=(\d+)\)$", note)
            assert bool(marker) == bool(follow)
            if follow:
                assert f'arc_recall(obs_id="{record.obs_id.lower()}"' in note
            fields = follow and {
                "recall_kind": "lines",
                "first_line": int(follow[1]),
                "last_line": int(follow[2]),
            }
        assert len(pages) > 1
        assert "".join(pages) == "".join(body.splitlines(keepends=True)[9:])
    finally:
        condenser.close()


def test_recall_per_step_bounds_one_model_response_only_when_set():
    condenser = OpenHandsArcCondenser(max_size=6, keep_first=1, recall_per_step=1)
    try:
        record = condenser.engine.record_observation(command="cat a.log", content="alpha\nbeta\n")
        tool = OpenHandsArcRecallTool.create(runtime_id=condenser.runtime_id)[0]
        search = OpenHandsArcRecallAction(obs_id=record.obs_id, recall_kind="search", text="beta")
        assert not tool(search).is_error
        refused = tool(search)
        assert refused.is_error and "allowance" in refused.text
        condenser.condense(View(events=[]))  # the next model response
        assert tool(search).text == "2:beta\n"
    finally:
        condenser.close()


def test_a_line_found_by_search_stays_in_the_summary_that_forgets_the_search():
    condenser = OpenHandsArcCondenser(max_size=6, keep_first=1)
    try:
        rows = [f"{n:04d} INFO ok" for n in range(1, 401)]
        rows[199] = "0200 ERROR id=JP-7781-QX"
        record = condenser.engine.record_observation(
            command="cat app.log", content="\n".join(rows) + "\n"
        )
        found = condenser.recall(record.obs_id, "search", text="ERROR")
        assert found == "200:0200 ERROR id=JP-7781-QX\n"
        events = [
            MessageEvent(
                source="user",
                llm_message=Message(role="user", content=[TextContent(text="Find the id")]),
            )
        ]
        search = {"obs_id": record.obs_id, "recall_kind": "search", "text": "ERROR"}
        events += _tool_call(0, OpenHandsArcRecallAction(**search), search, found)
        for index in range(1, 5):
            echo = {"command": f"echo {index}"}
            events += _tool_call(index, _ShellAction(**echo), echo, str(index))
        condensation = condenser.condense(View.from_events(events))
        assert events[1].id in condensation.forgotten_event_ids
        # The found line is new text, not a copy of the log: it is not
        # collapsed into a citation whose preview never showed it.
        assert "200:0200 ERROR id=JP-7781-QX" in condensation.summary
    finally:
        condenser.close()


def test_summary_shows_each_tool_call_once():
    condenser = OpenHandsArcCondenser(max_size=6, keep_first=1, summary_max_chars=8000)
    try:
        summary = condenser.condense(View.from_events(_trajectory())).summary
        counts = [summary.count(f"```bash\nterminal: cat shard-{n}.log\n```") for n in range(4)]
        assert 1 in counts and set(counts) <= {0, 1}
        assert "Inspecting shard 0" in summary
    finally:
        condenser.close()


def test_a_summary_that_leaves_out_handles_names_the_list_tool():
    condenser = OpenHandsArcCondenser(max_size=6, keep_first=1, summary_max_chars=450)
    try:
        summary = condenser.condense(View.from_events(_trajectory())).summary
        assert len(summary) <= 450
        assert "could not fit; use arc_list_observations to rediscover them." in summary
        assert "terminal: cat shard-3.log" in summary
    finally:
        condenser.close()


def test_a_tool_call_is_named_by_its_command_and_short_arguments():
    arguments = {
        "command": "str_replace",
        "path": "src/app.py",
        "old_str": "def run():\n    pass",
        "new_str": "def run():\n    return 1",
        "summary": "fix run",
    }
    event = ActionEvent(
        source="agent",
        thought=[],
        action=_EditAction(**{k: v for k, v in arguments.items() if k != "summary"}),
        tool_name="file_editor",
        tool_call_id="edit-1",
        tool_call=MessageToolCall(
            id="edit-1", name="file_editor", arguments=json.dumps(arguments), origin="completion"
        ),
        llm_response_id="response-edit",
    )
    assert _event_command(event) == "file_editor: str_replace path=src/app.py old_str=… new_str=…"

"""ARC for Claude Agent SDK applications, against a stand-in SDK module."""

import asyncio
import dataclasses
import sys
import types
import warnings
from typing import Any, Optional

import pytest

from onecomp.compaction.config import CompactionConfig
from onecomp.compaction.install import claude_allow_rules


@dataclasses.dataclass
class _HookMatcher:
    matcher: Optional[str] = None
    hooks: list = dataclasses.field(default_factory=list)
    timeout: Optional[float] = None


@dataclasses.dataclass
class _Options:
    hooks: Optional[dict] = None
    allowed_tools: list = dataclasses.field(default_factory=list)
    model: Optional[str] = None


@pytest.fixture(autouse=True)
def _stand_in_sdk(monkeypatch):
    module = types.ModuleType("claude_agent_sdk")
    module.HookMatcher = _HookMatcher
    module.ClaudeAgentOptions = _Options
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", module)


def _payload(session: str, stdout: str) -> dict[str, Any]:
    return {
        "session_id": session,
        "transcript_path": "/tmp/t.jsonl",
        "cwd": "/repo",
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "cat app.log"},
        "tool_response": {"stdout": stdout, "stderr": "", "interrupted": False, "isImage": False},
    }


def test_with_arc_adds_hook_and_recall_permission_without_dropping_existing_ones():
    from onecomp.compaction.adapters.claude_agent_sdk import with_arc

    existing = _HookMatcher(matcher="Edit", hooks=[object()])
    options = _Options(hooks={"PostToolUse": [existing]}, allowed_tools=["Read"], model="m")
    merged = with_arc(options)
    assert merged is not options and options.hooks == {"PostToolUse": [existing]}
    assert merged.model == "m"
    assert merged.hooks["PostToolUse"][0] is existing
    assert merged.hooks["PostToolUse"][1].matcher == "^(Bash|PowerShell|Read|Grep)$"
    assert merged.allowed_tools == ["Read", *claude_allow_rules()]
    assert with_arc(merged).allowed_tools == merged.allowed_tools  # rules added once


def test_callback_archives_long_results_and_fails_open(tmp_path, caplog):
    from onecomp.compaction.adapters.claude_agent_sdk import arc_hooks

    (matcher,) = arc_hooks(hook_root=tmp_path)["PostToolUse"]
    (callback,) = matcher.hooks
    body = "".join(f"line {n}\n" for n in range(CompactionConfig.inline_max_chars))
    # The SDK passes the tool use id as an argument; the hook keys occurrences by it.
    result = asyncio.run(callback(_payload("sdk-session", body), "toolu_sdk", None))
    citation = result["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
    assert citation.startswith("[onecomp ARC] Output archived exactly")
    again = asyncio.run(callback(_payload("sdk-session", body), "toolu_sdk", None))
    assert again == result  # same occurrence, same citation

    short = asyncio.run(callback(_payload("sdk-session", "ok\n"), "toolu_short", None))
    assert short == {}
    broken = asyncio.run(callback({"tool_name": "Bash"}, "toolu_broken", None))
    assert broken == {}
    assert "onecomp ARC hook skipped" in caplog.text


def test_settings_are_checked_when_the_hooks_are_built(tmp_path):
    from onecomp.compaction.adapters.claude_agent_sdk import arc_hooks, with_arc

    with pytest.raises(ValueError, match="inline_max_chars"):
        arc_hooks(inline_max_chars=-1)
    with pytest.raises(TypeError):
        with_arc(_Options(), no_such_setting=1)
    with pytest.raises(TypeError, match="ClaudeAgentOptions"):
        with_arc({"hooks": {}})


def test_an_outdated_bundled_cli_is_reported(monkeypatch):
    from onecomp.compaction.adapters.claude_agent_sdk import with_arc

    bundled = types.ModuleType("claude_agent_sdk._cli_version")
    monkeypatch.setitem(sys.modules, "claude_agent_sdk._cli_version", bundled)
    bundled.__cli_version__ = "2.1.0"
    with pytest.warns(UserWarning, match="ignores hook replacement"):
        with_arc(_Options())
    bundled.__cli_version__ = "2.1.337"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with_arc(_Options())

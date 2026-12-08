"""OpenCode plugin generation follows the official hook signatures."""

import math

import pytest

from onecomp.compaction.adapters.opencode import render_plugin, write_plugin


def test_generated_plugin_uses_occurrence_identity_and_mutable_output(tmp_path):
    source = render_plugin(
        python_executable="/opt/python",
        inline_max_chars=321,
        max_archive_bytes=4096,
    )
    assert '"tool.execute.after"' in source
    assert '"experimental.session.compacting"' in source
    assert "input.sessionID" in source
    assert "input.callID" in source
    assert "output.output = replacement" in source
    assert 'stderr: "inherit"' in source
    assert "Fail open" in source
    assert "catch (error)" in source
    assert "inlineMaxChars = 321" in source
    assert '"--inline-max-chars", String(inlineMaxChars)' in source
    assert "maxArchiveBytes = 4096" in source
    # No time limit unless one is asked for (the hook's own waits are bounded).
    assert "hookTimeoutMs = 0" in source
    assert "hookTimeoutMs = 2500" in render_plugin(hook_timeout_seconds=2.5)
    assert 'typeof output.output !== "string"' in source
    assert "Array.isArray(output.context)" in source
    destination = write_plugin(tmp_path / "plugin" / "onecomp.ts")
    assert destination.is_file()
    assert not list(destination.parent.glob("*.tmp"))


@pytest.mark.parametrize(
    "settings",
    [
        {"inline_max_chars": -1},
        {"inline_max_chars": True},
        {"inline_max_chars": "8000"},
        {"max_archive_bytes": 1.5},
        {"max_archive_bytes": -1},
        {"hook_timeout_seconds": math.inf},
        {"hook_timeout_seconds": math.nan},
    ],
)
def test_settings_the_hook_or_the_plugin_would_refuse_are_rejected(settings):
    with pytest.raises(ValueError):
        render_plugin(**settings)

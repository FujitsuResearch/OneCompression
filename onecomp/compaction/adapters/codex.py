"""Wire helpers for current Codex ``PostToolUse`` hook contracts.

Current Codex replaces a completed tool result with the post-tool ``reason``
when ``decision`` is ``"block"``. OneComp names that behavior ``replace``;
``block`` remains as a wire-compatible alias and ``context`` keeps the original
result while adding archival context.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

CodexResultMode = Literal["replace", "context", "stop", "block"]

# Codex cuts a shell output longer than its ``tool_output_token_limit`` before
# any hook sees it: a warning line goes first and a marker replaces the middle.
_CUT_HEADER = re.compile(r"\AWarning: truncated output \(original token count: (\d+)\)")
_CUT_MARK = re.compile(r"…(\d+) tokens truncated…")


def output_cut_note(output: str) -> Optional[str]:
    """Describe how Codex cut a shell output before the hook received it.

    Returns ``None`` for an output Codex passed on whole. The dropped part
    exists nowhere a hook can reach; raising ``tool_output_token_limit`` in
    Codex's configuration makes Codex pass whole outputs.
    """
    header = _CUT_HEADER.match(output)
    marks = [int(match.group(1)) for match in _CUT_MARK.finditer(output)]
    if header is None and not marks:
        return None
    facts = []
    if header is not None:
        facts.append(f"originally {int(header.group(1)):,} tokens")
    if marks:
        facts.append(f"{sum(marks):,} tokens dropped")
    return (
        f"Codex cut this output before ARC received it ({'; '.join(facts)}): the archive "
        "and its searches cover only what Codex kept. For the dropped part, run a "
        "narrower command."
    )


def post_tool_use_output(
    citation: str,
    *,
    mode: CodexResultMode = "replace",
) -> dict[str, Any]:
    """Encode replacement, archival context, or a stop decision."""
    if not isinstance(citation, str) or not citation:
        raise ValueError("citation must be a non-empty string")
    if mode == "context":
        return {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": citation,
            }
        }
    if mode == "stop":
        return {"continue": False, "stopReason": citation}
    if mode in {"replace", "block"}:
        return {"decision": "block", "reason": citation}
    raise ValueError("mode must be 'replace', 'context', 'stop', or 'block'")


__all__ = ["CodexResultMode", "output_cut_note", "post_tool_use_output"]

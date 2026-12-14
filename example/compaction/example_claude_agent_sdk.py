"""

Example: ARC in a Claude Agent SDK application

A shell result longer than ``inline_max_chars`` is archived exactly and
replaced by its first and last lines plus the commands that search or read
the rest, so long sessions keep a small context without losing anything.
``with_arc`` adds that hook to the options and allows the read-only recall
command; everything else in the options is left as it is.

Requirements::

    pip install onecomp[claude-agent-sdk]
    export ANTHROPIC_API_KEY=...

Usage::

    python example/compaction/example_claude_agent_sdk.py /path/to/a/git/checkout

Copyright 2025-2026 Fujitsu Ltd.

Author: Yuma Ichikawa

"""

import asyncio
import sys

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    TextBlock,
    ToolResultBlock,
    UserMessage,
    query,
)

from onecomp.compaction.adapters.claude_agent_sdk import with_arc

PROMPT = (
    "Run `git log -n 300 --format='%h %an %s'` once, then tell me the hash and author of "
    "the oldest commit in it whose subject mentions 'completion'."
)


def first_line(block: ToolResultBlock) -> str:
    """The first line of a tool result: ARC's header when it was archived."""
    content = block.content
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return (content or "").split("\n", 1)[0]


async def main(repository: str) -> None:
    options = with_arc(ClaudeAgentOptions(cwd=repository, allowed_tools=["Bash(git log:*)"]))
    async for message in query(prompt=PROMPT, options=options):
        if isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    print(f"[tool result] {first_line(block)[:160]}")
        elif isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "."))

"""

Example: ARC condenser for an OpenHands SDK agent

The condenser removes old events from the agent's view without a second
model call and keeps every tool output in an exact archive.
``condenser.tools()`` gives the agent ``arc_recall``, which searches a
forgotten output or reads lines of it, and ``arc_list_observations``, which
finds outputs by command. ``max_size`` is small here so that this short task
condenses; the default follows OpenHands' own summarizing condenser.

Requirements::

    pip install onecomp[openhands] openhands-tools
    export LLM_MODEL=anthropic/claude-sonnet-4-6 LLM_API_KEY=...
    # optionally LLM_BASE_URL for a gateway

Usage::

    python example/compaction/example_openhands_condenser.py /path/to/a/git/checkout

Copyright 2025-2026 Fujitsu Ltd.

Author: Yuma Ichikawa

"""

import os
import sys

from openhands.sdk import LLM, Agent, Conversation, Tool
from openhands.tools.terminal import TerminalTool
from pydantic import SecretStr

from onecomp.compaction.adapters.openhands import OpenHandsArcCondenser

PROMPT = (
    "Run `git log -n 300 --format='%h %an %s'`, then `git status`, `git branch -a` and "
    "`git remote -v`, one per tool call. Then tell me the hash and author of the oldest "
    "commit in the log whose subject mentions 'completion'."
)


def main(workspace: str) -> None:
    llm = LLM(
        model=os.environ["LLM_MODEL"],
        api_key=SecretStr(os.environ["LLM_API_KEY"]),
        base_url=os.environ.get("LLM_BASE_URL"),
        usage_id="agent",
    )
    # Pass wal_path to keep the archive across processes (resume, fork).
    condenser = OpenHandsArcCondenser(max_size=10, keep_first=1)
    agent = Agent(
        llm=llm,
        tools=[Tool(name=TerminalTool.name), *condenser.tools()],
        condenser=condenser,
    )
    conversation = Conversation(agent=agent, workspace=workspace)
    try:
        conversation.send_message(PROMPT)
        conversation.run()
    finally:
        conversation.close()
        condenser.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")

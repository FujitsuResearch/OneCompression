"""ARC for applications built on the Claude Agent SDK.

The SDK runs Claude Code and lets the application answer its hooks in
process. :func:`with_arc` adds the ARC ``PostToolUse`` callback and the
permission rules for the recall command to a ``ClaudeAgentOptions``, so a long
shell, Read or Grep result reaches the model as an exact excerpt plus the
commands that read the rest, exactly as with ``onecomp-arc install --host
claude``::

    from claude_agent_sdk import ClaudeAgentOptions, query
    from onecomp.compaction.adapters.claude_agent_sdk import with_arc

    options = with_arc(ClaudeAgentOptions(cwd="repo"))
    async for message in query(prompt="Why does the test suite fail?", options=options):
        ...

The SDK itself is imported only when :func:`arc_hooks` or :func:`with_arc`
runs; ``pip install claude-agent-sdk`` provides it.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import warnings
from typing import Any, Optional

from ..install import claude_allow_rules, outdated_host_warning, parse_version
from .hooks import CLAUDE_MATCHER, check_hook_settings, process_post_tool_use

_LOGGER = logging.getLogger(__name__)


def arc_hooks(
    *,
    matcher: Optional[str] = CLAUDE_MATCHER,
    timeout: Optional[float] = None,
    **settings: Any,
) -> dict[str, list[Any]]:
    """Return a ``hooks`` mapping with the ARC ``PostToolUse`` callback.

    ``settings`` are the keyword options of
    :func:`~onecomp.compaction.adapters.hooks.process_post_tool_use`, for
    example ``inline_max_chars`` or ``hook_root``; they are checked here.
    ``matcher`` selects tool names (``None``: every tool). ``timeout`` is
    the SDK's per-call limit in seconds (``None``: the SDK default).
    The callback fails open: if archiving fails, the original result stays.
    """
    from claude_agent_sdk import HookMatcher  # pylint: disable=import-outside-toplevel

    check_hook_settings(**settings)

    async def archive_long_result(
        input_data: Any, tool_use_id: Optional[str], _context: Any
    ) -> dict[str, Any]:
        payload = dict(input_data)
        if tool_use_id and not payload.get("tool_use_id"):
            payload["tool_use_id"] = tool_use_id
        try:
            # SQLite commits and fsyncs; keep them off the event loop.
            return await asyncio.to_thread(
                process_post_tool_use, payload, platform="claude", **settings
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            _LOGGER.warning("onecomp ARC hook skipped: %s: %s", type(exc).__name__, exc)
            return {}

    return {
        "PostToolUse": [HookMatcher(matcher=matcher, hooks=[archive_long_result], timeout=timeout)]
    }


def arc_allowed_tools() -> list[str]:
    """Return permission rules that let the agent run the read-only recall command."""
    return claude_allow_rules()


def with_arc(options: Any = None, **settings: Any) -> Any:
    """Return a copy of ``options`` (a ``ClaudeAgentOptions``) with ARC added.

    The ARC callback is appended to any ``PostToolUse`` hooks already set,
    and the recall command's permission rules are added to
    ``allowed_tools``. ``settings`` go to :func:`arc_hooks`. A warning is
    issued when the Claude Code bundled with the SDK is too old to replace
    results (the hook would archive them, but the model would see them whole).
    """
    if options is None:
        from claude_agent_sdk import (  # pylint: disable=import-outside-toplevel
            ClaudeAgentOptions,
        )

        options = ClaudeAgentOptions()
    if not dataclasses.is_dataclass(options) or isinstance(options, type):
        raise TypeError("options must be a ClaudeAgentOptions instance")
    hooks = {event: list(matchers) for event, matchers in (options.hooks or {}).items()}
    for event, matchers in arc_hooks(**settings).items():
        hooks.setdefault(event, []).extend(matchers)
    allowed = list(options.allowed_tools or [])
    allowed += [rule for rule in arc_allowed_tools() if rule not in allowed]
    _warn_if_bundled_cli_is_outdated(options)
    return dataclasses.replace(options, hooks=hooks, allowed_tools=allowed)


def _warn_if_bundled_cli_is_outdated(options: Any) -> None:
    if getattr(options, "cli_path", None):
        return  # the application chose a CLI whose version is not known here
    try:
        from claude_agent_sdk._cli_version import (  # pylint: disable=import-outside-toplevel
            __cli_version__,
        )
    except ImportError:
        return
    version = parse_version(str(__cli_version__))
    message = None if version is None else outdated_host_warning("claude", version)
    if message:
        warnings.warn(
            f"onecomp ARC: the Claude Code bundled with claude-agent-sdk: {message}",
            stacklevel=3,
        )


__all__ = ["arc_allowed_tools", "arc_hooks", "with_arc"]

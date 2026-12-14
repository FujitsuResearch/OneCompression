"""
Generate a dependency-free OpenCode plugin for per-tool ARC ingestion.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..config import CompactionConfig
from ..recovery import GREP_EXAMPLE
from ..stdio import write_text_atomically
from .hooks import parse_hook_options

_INLINE_MAX_CHARS = CompactionConfig.inline_max_chars


def render_plugin(
    *,
    python_executable: str = "python3",
    inline_max_chars: int = _INLINE_MAX_CHARS,
    max_archive_bytes: int = 0,
    hook_timeout_seconds: float = 0,
) -> str:
    """Render a TypeScript plugin using the host's documented mutable output.

    The generated plugin calls OneComp after each tool execution. Long output
    is committed before ``output.output`` is replaced, while short output is
    left untouched. A compaction hook adds the exact-recall protocol to the
    host's compaction prompt. ``hook_timeout_seconds`` bounds one hook call
    (``0``: no limit; the hook's own archive waits are bounded); a call that
    runs out keeps the original output.
    """
    if not isinstance(python_executable, str) or not python_executable:
        raise ValueError("python_executable must be a non-empty string")
    # Rendered into TypeScript as written, so only an integer is a number there.
    for name, value in (
        ("inline_max_chars", inline_max_chars),
        ("max_archive_bytes", max_archive_bytes),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
    if (
        not isinstance(hook_timeout_seconds, (int, float))
        or isinstance(hook_timeout_seconds, bool)
        or not 0 <= hook_timeout_seconds < math.inf
    ):
        raise ValueError("hook_timeout_seconds must be a finite non-negative number")
    # The options the generated plugin passes to the hook, checked as the hook
    # will parse them.
    hook_options = [
        "--platform",
        "opencode",
        "--inline-max-chars",
        str(inline_max_chars),
        "--max-archive-bytes",
        str(max_archive_bytes),
    ]
    try:
        parse_hook_options(hook_options)
    except SystemExit as exc:
        raise ValueError(f"invalid hook options: {' '.join(hook_options)}") from exc
    python_literal = json.dumps(python_executable)
    return f"""import type {{ Plugin }} from "@opencode-ai/plugin"

const pythonExecutable = {python_literal}
const inlineMaxChars = {inline_max_chars}
const maxArchiveBytes = {max_archive_bytes}
const hookTimeoutMs = {round(hook_timeout_seconds * 1000)}

async function compact(payload: unknown): Promise<Record<string, unknown>> {{
  const process = Bun.spawn(
    [pythonExecutable, "-m", "onecomp.compaction.adapters.hooks", "hook",
     "--platform", "opencode", "--inline-max-chars", String(inlineMaxChars),
     "--max-archive-bytes", String(maxArchiveBytes)],
    {{ stdin: "pipe", stdout: "pipe", stderr: "inherit" }},
  )
  process.stdin.write(JSON.stringify(payload))
  process.stdin.end()
  let timedOut = false
  const timeout = hookTimeoutMs > 0 ? setTimeout(() => {{
    timedOut = true
    process.kill()
  }}, hookTimeoutMs) : undefined
  try {{
    const stdout = await new Response(process.stdout).text()
    if (timedOut || (await process.exited) !== 0) return {{}}
    const decoded: unknown = JSON.parse(stdout)
    if (decoded === null || Array.isArray(decoded) || typeof decoded !== "object") return {{}}
    return decoded as Record<string, unknown>
  }} finally {{
    clearTimeout(timeout)
  }}
}}

export const OneCompCompaction: Plugin = async () => ({{
  "tool.execute.after": async (input, output) => {{
    if (typeof output.output !== "string" || output.output.length <= inlineMaxChars) return
    try {{
      const response = await compact({{
        session_id: input.sessionID,
        tool_use_id: input.callID,
        tool_name: input.tool,
        tool_input: input.args,
        tool_response: output.output,
      }})
      const replacement = response.replacement
      if (typeof replacement === "string") output.output = replacement
    }} catch (error) {{
      // Fail open: preserve the original output unless durable persistence is proven.
      console.warn("OneComp compaction skipped", error)
    }}
  }},
  "experimental.session.compacting": async (_input, output) => {{
    if (!Array.isArray(output.context)) return
    output.context.push(
      "Results that start with [onecomp ARC] were archived exactly. To read the part " +
      "they omit, run the onecomp-arc-recall command they name with --lines=FIRST:LAST " +
      "or {GREP_EXAMPLE}; never guess omitted content.",
    )
  }},
}})
"""


def write_plugin(
    path: str | Path,
    *,
    python_executable: str = "python3",
    inline_max_chars: int = _INLINE_MAX_CHARS,
    max_archive_bytes: int = 0,
    hook_timeout_seconds: float = 0,
    overwrite: bool = False,
) -> Path:
    """Atomically write a generated plugin without overwriting by default."""
    destination = Path(path).expanduser()
    payload = render_plugin(
        python_executable=python_executable,
        inline_max_chars=inline_max_chars,
        max_archive_bytes=max_archive_bytes,
        hook_timeout_seconds=hook_timeout_seconds,
    )
    write_text_atomically(destination, payload, overwrite=overwrite)
    return destination.resolve()


__all__ = ["render_plugin", "write_plugin"]

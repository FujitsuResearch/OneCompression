"""
Wire response helpers for a Claude Code ``PostToolUse`` hook.

Claude Code shows the model a built-in tool's result by rendering the tool's
output object, so a replacement keeps that object and changes only the field
that carries the text:

* Bash and PowerShell: ``stdout`` (``stderr`` is emptied, since the
  replacement stands for both).
* Read of a text file: ``file.content``, which Claude Code shows with each
  line numbered from ``file.startLine``, a replacement included.
* Grep: ``content`` in content and count modes, else ``filenames``, which
  Claude Code shows one per line after the number of files found.

Other tools' objects are not guessed at: a ``content`` field, for example,
is what Grep shows but not what Write shows.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

from typing import Any, Optional

# Bash result fields that mean stdout is not the whole model-visible result.
_NON_TEXT_RESULT_KEYS = ("isImage", "persistedOutputPath", "structuredContent")


def tool_text(tool_name: str, response: Any) -> Optional[tuple[str, dict[str, Any]]]:
    """Return the text a Read or Grep result shows and how it was assembled.

    The second item notes, for a Read, the number Claude Code shows on its
    first line (``first_line``) and, for a list of files, how many there are.
    Returns ``None`` for other tools and for results that are not text, such
    as a Read of an image.
    """
    if tool_name == "Read":
        file = _read_text_file(response)
        if file is None:
            return None
        start = file.get("startLine", 1)
        if not isinstance(start, int) or isinstance(start, bool) or start < 1:
            return None
        return file["content"], {"first_line": start}
    if tool_name == "Grep" and isinstance(response, dict):
        if isinstance(response.get("content"), str):
            return response["content"], {}
        names = _file_names(response)
        if names is not None:
            return "\n".join(names), {"filenames": len(names)}
    return None


def replace_tool_output(response: Any, citation: str, tool_name: str = "") -> Optional[Any]:
    """Preserve a built-in tool's output shape while replacing its body.

    Unknown object shapes fail open. Returning an invalid replacement can make
    a host ignore compaction while giving the integration a false success
    signal, so unsupported shapes are never guessed.
    """
    if not isinstance(citation, str) or not citation:
        raise ValueError("citation must be a non-empty string")
    if isinstance(response, str):
        return citation
    if (
        response
        and isinstance(response, list)
        and all(
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            for block in response
        )
    ):
        return [{"type": "text", "text": citation}]
    if not isinstance(response, dict):
        return None
    if isinstance(response.get("stdout"), str):
        if any(response.get(key) for key in _NON_TEXT_RESULT_KEYS):
            # The host renders these from the image, the persisted file or the
            # structured value; a text-only stdout would be ignored or wrong.
            return None
        replacement = dict(response)
        replacement["stdout"] = citation
        if isinstance(replacement.get("stderr"), str):
            replacement["stderr"] = ""
        return replacement
    if tool_text(tool_name, response) is None:
        return None
    lines = citation.split("\n")
    if tool_name == "Read":
        file = {**response["file"], "content": citation, "numLines": len(lines)}
        return {**response, "file": file}
    if isinstance(response.get("content"), str):
        replacement = {**response, "content": citation}
        if "numLines" in response:
            replacement["numLines"] = len(lines)
        return replacement
    # The number of files found stays: it is still what the search found.
    return {**response, "filenames": lines}


def post_tool_use_output(response: Any, citation: str, tool_name: str = "") -> dict[str, Any]:
    """Encode a schema-compatible ``updatedToolOutput`` response."""
    replacement = replace_tool_output(response, citation, tool_name)
    if replacement is None:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "updatedToolOutput": replacement,
        }
    }


def _read_text_file(response: Any) -> Optional[dict[str, Any]]:
    if not isinstance(response, dict) or response.get("type") != "text":
        return None
    file = response.get("file")
    if isinstance(file, dict) and isinstance(file.get("content"), str):
        return file
    return None


def _file_names(response: dict[str, Any]) -> Optional[list[str]]:
    names = response.get("filenames")
    if isinstance(names, list) and names and all(isinstance(name, str) for name in names):
        return names
    return None


__all__ = ["post_tool_use_output", "replace_tool_output", "tool_text"]

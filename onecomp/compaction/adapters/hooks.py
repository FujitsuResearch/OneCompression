"""ARC PostToolUse hook adapters for supported agent host contracts.

The command entry point reads one hook event from stdin, stores a long tool
response in a per-session archive, and lets Claude Code, Codex, or OpenCode
replace the model-visible result with an exact excerpt and the commands that
read the rest. Those commands are quoted for the shell that ran the tool and
name the recall program by absolute path, so host permission rules written by
``onecomp-arc install`` match them. The standalone command wrapper remains
available for hosts and command classes without replacement.

These adapters operate at tool-result ingestion time. They do not pretend
that merely exposing the OneComp MCP server can rewrite a host application's
already-owned conversation history.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from ..config import CompactionConfig, user_archive_dir
from ..formal.errors import FormalArcError
from ..formal.ids import (
    MAX_HANDLE_HEX_CHARS,
    MIN_HANDLE_HEX_CHARS,
    OccurrenceIdConfig,
    is_observation_handle,
)
from ..formal.models import bounded_command
from ..formal.protocol import UNKNOWN_EXIT_TAG
from ..recovery import (
    HOST_CUT_TAG,
    add_search_arguments,
    answer_recall,
    citation_is_shorter,
    current_shell,
    entry_point_argv,
    excerpt_bounds,
    host_citation,
    host_shell,
    is_recall_command,
    portable_path,
    render_command,
    unrecognized_arguments,
)
from ..stdio import read_stdin_utf8, use_utf8_stdio, write_stdout_exact
from .claude_code import post_tool_use_output as claude_post_tool_use_output
from .claude_code import replace_tool_output as replace_claude_tool_output
from .claude_code import tool_text as claude_tool_text
from .codex import CodexResultMode
from .codex import output_cut_note as codex_output_cut_note
from .codex import post_tool_use_output as codex_post_tool_use_output

#: Claude Code tools that run shell commands: Bash, and PowerShell on Windows.
#: Recall commands run in them.
CLAUDE_SHELL_TOOLS = ("Bash", "PowerShell")
#: Claude Code tools whose long results the hook archives: the shell tools,
#: Read and Grep.
CLAUDE_TOOLS = (*CLAUDE_SHELL_TOOLS, "Read", "Grep")
#: Hook matcher (a regular expression over tool names) for those tools.
CLAUDE_MATCHER = f"^({'|'.join(CLAUDE_TOOLS)})$"
_HOOK_ROOT_ENV = "ONECOMP_ARC_HOOK_ROOT"


def recall_page_chars(inline_max_chars: int, max_recall_units: Optional[int] = None) -> int:
    """Return how many characters one hook recall prints.

    By default a recall prints at most what the hook leaves inline, so its
    output, continuation note included, is never archived again. With an
    inline threshold of zero (archive everything) the configured
    ``max_recall_units`` default applies instead.
    """
    if max_recall_units is not None:
        return max_recall_units
    return inline_max_chars or CompactionConfig.max_recall_units


_DEFAULT_PAGE_CHARS = recall_page_chars(CompactionConfig.inline_max_chars)


def recall_program() -> list[str]:
    """Return the words that start this installation's recall command.

    Citations name the recall program with them, and so do the installer's
    permission rules, which must match citations byte for byte. The program
    is named by absolute path, never through ``PATH``: permission rules match
    an exact program.
    """
    return entry_point_argv(
        "onecomp-arc-recall", "onecomp.compaction.adapters.hooks", "recall", use_path=False
    )


def process_post_tool_use(
    payload: dict[str, Any],
    *,
    platform: Literal["claude", "codex", "opencode"],
    inline_max_chars: int = CompactionConfig.inline_max_chars,
    hook_root: Optional[Path | str] = None,
    codex_result_mode: CodexResultMode = "replace",
    max_recall_units: Optional[int] = None,
    max_archive_bytes: int = CompactionConfig.max_archive_bytes,
    citation_head_chars: int = CompactionConfig.citation_head_chars,
    citation_tail_chars: int = CompactionConfig.citation_tail_chars,
) -> dict[str, Any]:
    """Store one PostToolUse response and apply the host's supported contract.

    Returns an empty object when the response is at most ``inline_max_chars``
    characters, unsupported, the output of a recall command, or when the
    citation would not be shorter than the output it replaces. In those
    cases nothing is archived, so hook callers can configure a broad matcher
    while ordinary results pass through unchanged. ``max_recall_units`` is
    the page size of the recall commands the citation names (default: the
    inline threshold).
    """
    if platform not in {"claude", "codex", "opencode"}:
        raise ValueError("platform must be 'claude', 'codex', or 'opencode'")
    check_hook_settings(
        inline_max_chars=inline_max_chars,
        codex_result_mode=codex_result_mode,
        max_recall_units=max_recall_units,
        max_archive_bytes=max_archive_bytes,
        citation_head_chars=citation_head_chars,
        citation_tail_chars=citation_tail_chars,
    )
    if not isinstance(payload, dict):
        raise ValueError("hook payload must be an object")
    page_chars = recall_page_chars(inline_max_chars, max_recall_units)

    session_id = payload.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("hook payload requires a session_id")
    _utf8_bytes("session_id", session_id)
    tool_name = payload.get("tool_name")
    if not isinstance(tool_name, str) or not tool_name:
        raise ValueError("hook payload requires a tool_name")
    response = payload.get("tool_response")
    claude_text = claude_tool_text(tool_name, response) if platform == "claude" else None
    content, streams = claude_text or observation_text(response)
    if claude_text is not None:
        _utf8_bytes("hook tool text", content)
    if len(content) <= inline_max_chars:
        return {}
    # Claude Code numbers every line of a file it read, a replacement included.
    first_line = streams.get("first_line")
    tool_input = payload.get("tool_input", {})
    shell_command = tool_input.get("command") if isinstance(tool_input, dict) else None
    if isinstance(shell_command, str) and is_recall_command(shell_command):
        return {}
    # Claude accepts only replacement values whose original wire shape is
    # known.  Decide that before committing so an unsupported third-party
    # result cannot leave an unreachable archive occurrence behind.
    if platform == "claude" and replace_claude_tool_output(response, "probe", tool_name) is None:
        return {}
    head_end, tail_start = excerpt_bounds(
        content, citation_head_chars, citation_tail_chars, one_run=first_line is not None
    )
    if tail_start <= head_end:
        return {}

    archive_path = _archive_path(session_id, hook_root)
    shell = host_shell(platform, tool_name)
    returncode = _returncode(response, platform, isinstance(shell_command, str))
    status = _status_text(response, platform, returncode, isinstance(shell_command, str))
    cut = codex_output_cut_note(content) if platform == "codex" else None

    def citation_for(obs_id: str) -> str:
        recall = render_command(
            _recall_argv(session_id, obs_id, archive_path, hook_root, page_chars, first_line),
            shell,
        )
        return host_citation(
            content,
            recall=recall,
            head_chars=citation_head_chars,
            tail_chars=citation_tail_chars,
            page_chars=page_chars,
            status=status,
            shell=shell,
            caveat=cut,
            first_line=first_line,
        )

    if not citation_is_shorter(content, citation_for, _ID_CONFIG.id_hex_chars):
        return {}

    # Only an output worth archiving loads the archive.
    from ..runner import CompactionRunner  # pylint: disable=import-outside-toplevel

    runner = CompactionRunner(
        CompactionConfig(
            profile="formal-v1",
            archive_path=archive_path,
            inline_max_chars=inline_max_chars,
            max_recall_units=page_chars,
            max_archive_bytes=max_archive_bytes,
            # Recall reads one occurrence by ID; a body index would only slow
            # down every append of a large output.
            body_search_index=False,
        )
    )
    try:
        record = runner.record_observation(
            command=_command_signature(tool_name, tool_input),
            content=content,
            source_key=_source_key(payload, platform),
            returncode=0 if returncode is None else returncode,
            extra={
                "platform": platform,
                "tool_name": tool_name,
                "tool_use_id": str(payload.get("tool_use_id", "")),
                **streams,
                **({"returncode_known": False} if returncode is None else {}),
                **({"status": status} if status else {}),
            },
            tags=[
                *([HOST_CUT_TAG] if cut else []),
                *([UNKNOWN_EXIT_TAG] if returncode is None else []),
            ],
        )
        assert runner.archive is not None
        # The citation can be consumed by a sandbox that is unable to lock or
        # mutate the hook-owned WAL. Publish the committed row to the main
        # database before returning that citation.
        runner.archive.checkpoint(truncate=True)
    finally:
        runner.close()

    citation = citation_for(record.obs_id)
    if platform == "codex":
        return codex_post_tool_use_output(citation, mode=codex_result_mode)
    if platform == "claude":
        return claude_post_tool_use_output(response, citation, tool_name)
    return {"replacement": citation}


def check_hook_settings(
    *,
    inline_max_chars: int = CompactionConfig.inline_max_chars,
    codex_result_mode: str = "replace",
    max_recall_units: Optional[int] = None,
    max_archive_bytes: int = CompactionConfig.max_archive_bytes,
    citation_head_chars: int = CompactionConfig.citation_head_chars,
    citation_tail_chars: int = CompactionConfig.citation_tail_chars,
    hook_root: Optional[Path | str] = None,
) -> None:
    """Reject hook settings that :func:`process_post_tool_use` would refuse.

    Integrations call this once at setup, so a typo fails there instead of
    silently disabling every later hook call (hooks fail open).
    """
    if codex_result_mode not in {"replace", "context", "stop", "block"}:
        raise ValueError("codex_result_mode must be 'replace', 'context', 'stop', or 'block'")
    for name, value, minimum in (
        ("inline_max_chars", inline_max_chars, 0),
        ("max_archive_bytes", max_archive_bytes, 0),
        ("citation_head_chars", citation_head_chars, 0),
        ("citation_tail_chars", citation_tail_chars, 0),
        ("max_recall_units", 1 if max_recall_units is None else max_recall_units, 1),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            qualifier = "positive" if minimum else "non-negative"
            raise ValueError(f"{name} must be a {qualifier} integer")
    if hook_root is not None and not isinstance(hook_root, (str, Path)):
        raise ValueError("hook_root must be a path")


_ID_CONFIG = OccurrenceIdConfig(
    max_occurrences=CompactionConfig.max_occurrences,
    fingerprint_bits=CompactionConfig.fingerprint_bits,
)


def observation_text(response: Any) -> tuple[str, dict[str, Any]]:
    """Return the text a tool produced and how it was assembled.

    Shell results archive their stdout followed by stderr, so recall,
    ``--grep`` and ``--lines`` operate on real lines. Text-block results are
    joined with newlines. Any other value is archived as canonical JSON.
    """
    if isinstance(response, str):
        _utf8_bytes("hook string value", response)
        return response, {}
    if (
        isinstance(response, list)
        and response
        and all(
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            for block in response
        )
    ):
        text = "\n".join(block["text"] for block in response)
        _utf8_bytes("hook text block", text)
        return text, {"text_blocks": len(response)}
    if isinstance(response, dict):
        for key in ("stdout", "output"):
            body = response.get(key)
            if not isinstance(body, str):
                continue
            stderr = response.get("stderr") if key == "stdout" else None
            stderr = stderr if isinstance(stderr, str) else ""
            separator = "\n" if body and stderr and not body.endswith("\n") else ""
            text = body + separator + stderr
            _utf8_bytes("hook output stream", text)
            return text, {f"{key}_chars": len(body), "stderr_chars": len(stderr)}
    return _lossless_json_text(response), {"serialized": "json"}


def _recall_argv(
    session_id: str,
    obs_id: str,
    archive_path: Path,
    hook_root: Optional[Path | str],
    page_chars: int,
    first_line: Optional[int] = None,
) -> list[str]:
    # Settings that differ from the recall command's own defaults travel with
    # it and precede the observation id, because models append their options
    # at the end. ``--name=value`` keeps a value that starts with "-" from
    # being read as an option.
    return [
        *recall_program(),
        *(
            [f"--hook-root={portable_path(archive_path.parent)}"]
            if hook_root is not None or os.environ.get(_HOOK_ROOT_ENV)
            else []
        ),
        *([f"--max-recall-units={page_chars}"] if page_chars != _DEFAULT_PAGE_CHARS else []),
        *([f"--first-line={first_line}"] if first_line not in (None, 1) else []),
        f"--session-id={session_id}",
        f"--obs-id={obs_id}",
    ]


def _command_signature(tool_name: str, tool_input: Any) -> str:
    if isinstance(tool_input, dict) and isinstance(tool_input.get("command"), str):
        command = tool_input["command"].strip()
        if command:
            return bounded_command(command)
    return bounded_command(f"{tool_name}({_lossless_json_text(tool_input)})")


def _lossless_json_text(value: Any) -> str:
    if isinstance(value, str):
        _utf8_bytes("hook string value", value)
        return value
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("hook values must be JSON-serializable without NaN") from exc
    _utf8_bytes("hook JSON value", text)
    return text


def _returncode(response: Any, platform: str, shell: bool = True) -> Optional[int]:
    """Return the reported exit status, or ``None`` when the host omits it.

    Claude Code sends ``PostToolUse`` only for calls it judged successful
    (other failures go to ``PostToolUseFailure``), so its missing status is
    recorded as zero. Codex fires the event after a failed command too, and
    reports no status. A tool that runs no command, such as a file read,
    has no exit status to be unknown, so it is recorded as zero.
    """
    if isinstance(response, dict):
        for key in ("returncode", "return_code", "exit_code", "exitCode"):
            value = response.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return 0 if platform == "claude" or not shell else None


def _status_text(
    response: Any, platform: str, returncode: Optional[int], shell: bool = True
) -> Optional[str]:
    """Describe the exit status the way the host would have shown it.

    Claude Code shows no status for a successful call, but interprets some
    non-zero exits as success (``grep`` finding nothing, ``diff`` finding
    differences) and says so; that interpretation is kept. Codex normally
    shows the exit code, which its hook payload does not carry, so the
    citation says the status is unknown rather than implying success. A
    tool that runs no command gets no exit status.
    """
    details = []
    if isinstance(response, dict):
        interpretation = response.get("returnCodeInterpretation")
        if isinstance(interpretation, str) and interpretation.strip():
            details.append(f"host note: {interpretation.strip()}")
        if response.get("interrupted") is True:
            details.append("interrupted")
    if platform != "claude" and shell:
        details.insert(0, "exit status unknown" if returncode is None else f"exit {returncode}")
    return "; ".join(details) or None


def _source_key(payload: dict[str, Any], platform: str) -> Optional[str]:
    """Use a host occurrence identity only when the host supplied one.

    Content-derived keys incorrectly merge two distinct executions that happen
    to have equal inputs and outputs. Without a stable host event identifier,
    preserving each occurrence is safer than pretending retries are detectable.
    """
    for key in ("tool_use_id", "call_id", "tool_call_id"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            identity = f"{platform}\x1f{payload['session_id']}\x1f{value}"
            digest = hashlib.sha256(_utf8_bytes("hook occurrence identity", identity)).hexdigest()
            return f"hook:{platform}:{digest}"
    return None


def default_hook_root() -> Path:
    """Return the archive root used when no explicit root is configured."""
    configured = os.environ.get(_HOOK_ROOT_ENV)
    if configured:
        return Path(configured).expanduser()
    return user_archive_dir("arc-hooks")


def _hook_root(root: Optional[Path | str] = None, *, create: bool = True) -> Path:
    resolved = Path(root).expanduser() if root is not None else default_hook_root()
    if not create:
        # Recall only reads; it must not create directories as a side effect.
        return resolved.resolve()
    root_existed = resolved.exists()
    resolved.mkdir(parents=True, exist_ok=True)
    if not root_existed:
        try:
            resolved.chmod(0o700)
        except OSError:
            pass
    return resolved.resolve()


def _archive_path(
    session_id: str, root: Optional[Path | str] = None, *, create: bool = True
) -> Path:
    digest = hashlib.sha256(_utf8_bytes("session_id", session_id)).hexdigest()[:32]
    return _hook_root(root, create=create) / f"{digest}.sqlite3"


def session_archives(root: Optional[Path | str] = None) -> dict[str, Any]:
    """Report each session archive under ``root``, most recently written first.

    Only the catalog is read: how many outputs each session archived and how
    many characters they held, which the model saw as citations instead. A
    file that cannot be read as an archive is listed with its error.
    """
    # pylint: disable=import-outside-toplevel
    import sqlite3
    from datetime import datetime, timezone

    from ..formal.archive import read_archive

    def totals(archive: Any) -> tuple[int, int]:
        outputs = chars = 0
        cursor = None
        while True:
            page = archive.catalog_page(after_sequence=cursor, limit=500)
            outputs += len(page.items)
            chars += sum(item.char_count for item in page.items)
            if not page.has_more:
                return outputs, chars
            cursor = page.next_cursor

    directory = _hook_root(root, create=False)
    written = {path: path.stat().st_mtime for path in directory.glob("*.sqlite3")}
    sessions = []
    for path in sorted(written, key=written.__getitem__, reverse=True):
        session: dict[str, Any] = {
            "archive": str(path),
            "modified": datetime.fromtimestamp(written[path], timezone.utc).isoformat(
                timespec="seconds"
            ),
        }
        try:
            session["outputs"], session["archived_chars"] = read_archive(path, totals)
        except (FormalArcError, OSError, ValueError, sqlite3.Error) as exc:
            # For example a foreign file, or an empty one left by a killed hook.
            session["error"] = f"{type(exc).__name__}: {exc}"
        sessions.append(session)
    return {"hook_root": str(directory), "sessions": sessions}


def _utf8_bytes(name: str, value: str) -> bytes:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must contain valid Unicode") from exc


def hook_parser() -> argparse.ArgumentParser:
    """Return the ``onecomp-arc-hook`` option parser."""
    parser = argparse.ArgumentParser(prog="onecomp-arc-hook", description="ARC PostToolUse hook")
    parser.add_argument("--platform", choices=("claude", "codex", "opencode"), required=True)
    add_hook_options(parser)
    return parser


def add_hook_options(parser: Any, *, defaults: bool = True) -> list[str]:
    """Add the hook's settings, every option but ``--platform``, to ``parser``.

    ``parser`` is a parser or an argument group. Returns the settings' names;
    each is the ``dest`` of the option ``--name`` (with dashes). The installer
    adds them with ``defaults=False``: an option that is not given then stays
    out of the parsed namespace, so the hook command names only those given.
    """

    def default(value: Any) -> Any:
        return value if defaults else argparse.SUPPRESS

    options = [
        add_hook_root_argument(parser, default=default(None)),
        parser.add_argument(
            "--inline-max-chars",
            type=int,
            default=default(CompactionConfig.inline_max_chars),
            help="archive outputs longer than this many characters "
            f"(default: {CompactionConfig.inline_max_chars})",
        ),
        parser.add_argument(
            "--max-recall-units",
            type=int,
            default=default(None),
            help="characters one recall call prints (default: the --inline-max-chars value)",
        ),
        *(
            parser.add_argument(
                "--" + option.replace("_", "-"),
                type=int,
                default=default(getattr(CompactionConfig, option)),
                help=f"{help_text} (default: {getattr(CompactionConfig, option)})",
            )
            for option, help_text in (
                ("max_archive_bytes", "UTF-8 body quota for each session archive (0 = unlimited)"),
                ("citation_head_chars", "characters of output shown before the omitted part"),
                ("citation_tail_chars", "characters of output shown after the omitted part"),
            )
        ),
        parser.add_argument(
            "--codex-result-mode",
            choices=("replace", "context", "stop", "block"),
            default=default("replace"),
            help="Codex result handling mode (default: replace verbose output)",
        ),
    ]
    # 1.5.0 named the threshold so, and hook commands it installed still do.
    parser.add_argument(
        "--result-max-chars",
        dest="inline_max_chars",
        type=int,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    return [option.dest for option in options]


def add_hook_root_argument(parser: Any, default: Any = None) -> argparse.Action:
    """Add ``--hook-root``, the session archive directory, to ``parser``."""
    return parser.add_argument(
        "--hook-root",
        default=default,
        help=(
            f"session archive directory (default: ${_HOOK_ROOT_ENV}, "
            "else ~/.cache/onecomp/arc-hooks)"
        ),
    )


def parse_hook_options(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse ``onecomp-arc-hook`` options, rejecting settings the hook would refuse.

    Each option other than ``--platform`` is a keyword setting of
    :func:`process_post_tool_use` of the same name. A value out of range is a
    usage error like any other: argparse prints why and exits with status 2.
    """
    parser = hook_parser()
    args = parser.parse_args(argv)
    try:
        check_hook_settings(
            **{key: value for key, value in vars(args).items() if key != "platform"}
        )
    except ValueError as exc:
        parser.error(str(exc))
    return args


def hook_main(argv: Optional[list[str]] = None) -> None:
    use_utf8_stdio()
    try:
        args = parse_hook_options(argv)
        payload = json.loads(read_stdin_utf8())
        result = process_post_tool_use(payload, **vars(args))
    except SystemExit as exc:
        if not exc.code:
            raise  # --help
        # argparse has said why on stderr. Claude Code would show the stderr
        # of a hook that exits with status 2 to the model after every call.
        result = {}
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # Hook failure is intentionally fail-open: never hide a tool result if
        # persistence, serialization, or payload parsing failed.  This broad
        # catch belongs only at the host process boundary; the library APIs
        # retain their precise exceptions.
        print(f"onecomp ARC hook skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
        result = {}
    # ASCII JSON is valid whatever codec the host assumes for hook output.
    write_stdout_exact(json.dumps(result, ensure_ascii=True) + "\n")


def recall_parser() -> argparse.ArgumentParser:
    """Return the ``onecomp-arc-recall`` option parser."""
    parser = argparse.ArgumentParser(
        prog="onecomp-arc-recall",
        description=(
            "Print an output archived by the ARC hook: from the top, a part "
            "(--lines, --range) or the lines containing a text (--grep)."
        ),
    )
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--obs-id", required=True)
    mode = parser.add_mutually_exclusive_group()
    # Fixed-size chunks predate paging; kept so older citations still work.
    mode.add_argument("--chunk-index", type=int, help=argparse.SUPPRESS)
    mode.add_argument(
        "--range",
        dest="char_range",
        metavar="START:END",
        help="print characters START..END (0-based, END excluded; END may pass the end)",
    )
    add_search_arguments(parser)
    parser.add_argument(
        "--first-line",
        metavar="N",
        type=int,
        default=1,
        help="number the output's lines from N, as the host did when it showed them, "
        "for --lines, --grep and notes (default: 1)",
    )
    parser.add_argument(
        "--max-recall-units",
        type=int,
        default=_DEFAULT_PAGE_CHARS,
        help="most characters one call prints (default: %(default)s)",
    )
    add_hook_root_argument(parser)
    return parser


def recall_main(argv: Optional[list[str]] = None) -> None:
    use_utf8_stdio()
    parser = recall_parser()
    args, extra = parser.parse_known_args(argv)
    if extra:
        parser.error(unrecognized_arguments(extra, args.grep))
    if not is_observation_handle(args.obs_id):
        parser.error(
            f"--obs-id must be {MIN_HANDLE_HEX_CHARS}-{MAX_HANDLE_HEX_CHARS} hexadecimal characters"
        )
    if args.max_recall_units < 1:
        parser.error("--max-recall-units must be a positive integer")
    if args.first_line < 1:
        parser.error("--first-line must be a positive integer")
    if args.chunk_index is not None and (args.grep is not None or args.lines is not None):
        parser.error("--chunk-index cannot be combined with --grep or --lines")
    archive_path = _archive_path(args.session_id, args.hook_root, create=False)
    if not archive_path.is_file():
        parser.error(f"session archive does not exist: {archive_path}")
    recall = render_command(
        _recall_argv(
            args.session_id,
            args.obs_id,
            archive_path,
            args.hook_root,
            args.max_recall_units,
            args.first_line,
        ),
        current_shell(),
    )

    # pylint: disable=import-outside-toplevel
    import sqlite3

    from ..formal.archive import read_archive
    from ..formal.service import ArcCoreService

    def operation(archive: Any) -> tuple[Optional[str], Optional[str]]:
        service = ArcCoreService(archive, max_recall_units=args.max_recall_units)
        if args.chunk_index is not None:
            return service.recall_text_chunk(args.obs_id, args.chunk_index).text, None
        return answer_recall(
            service, args.obs_id, args, recall=recall, whole=True, first_line=args.first_line
        )

    # Agent sandboxes commonly allow the hook process to write its cache
    # while tool commands can only read it. Exact recovery needs no schema
    # mutation or telemetry fsync, so the archive is opened read-only.
    try:
        body, note = read_archive(archive_path, operation)
    except (FormalArcError, OSError, ValueError, sqlite3.DatabaseError) as exc:
        parser.exit(2, f"onecomp-arc-recall: {exc}\n")
    write_stdout_exact(body or "")
    if note:
        sys.stdout.flush()
        print(note, file=sys.stderr)


def main(argv: Optional[list[str]] = None) -> None:
    """Module entry point used by generated host plugins."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] not in {"hook", "recall"}:
        raise SystemExit("usage: python -m onecomp.compaction.adapters.hooks {hook|recall} ...")
    command, remainder = arguments[0], arguments[1:]
    if command == "hook":
        hook_main(remainder)
    else:
        recall_main(remainder)


if __name__ == "__main__":
    main()


__all__ = [
    "CLAUDE_MATCHER",
    "CLAUDE_SHELL_TOOLS",
    "CLAUDE_TOOLS",
    "add_hook_options",
    "add_hook_root_argument",
    "check_hook_settings",
    "default_hook_root",
    "hook_main",
    "hook_parser",
    "main",
    "observation_text",
    "parse_hook_options",
    "process_post_tool_use",
    "recall_main",
    "recall_page_chars",
    "recall_parser",
    "recall_program",
    "session_archives",
]

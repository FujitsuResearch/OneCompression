"""
Operational CLI for formal, standalone context compaction.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, TextIO

from .adapters.hooks import add_hook_options, add_hook_root_argument, recall_page_chars
from .adapters.opencode import write_plugin
from .config import CompactionConfig
from .formal import (
    ArcCoreService,
    FormalArcError,
    OccurrenceIdConfig,
    format_metadata,
    migrate_experimental_wal,
)
from .install import apply_hook
from .recovery import (
    GREP_EXAMPLE,
    Shell,
    add_search_arguments,
    answer_recall,
    citation_is_shorter,
    current_shell,
    entry_point_argv,
    excerpt_bounds,
    host_citation,
    portable_path,
    render_command,
    unrecognized_arguments,
)
from .runner import CompactionRunner
from .stdio import (
    read_stdin_bytes,
    use_utf8_stdio,
    write_stdout_exact,
    write_text_atomically,
)

DEFAULT_CONFIG = Path(".onecomp/compaction/config.json")


def main(argv: Optional[list[str]] = None) -> None:
    """Run the ``onecomp-arc`` command."""
    use_utf8_stdio()
    parser = _parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    args, extra = parser.parse_known_args(_normalize_config_option(arguments))
    if extra:
        parser.error(unrecognized_arguments(extra, getattr(args, "grep", None)))
    try:
        result = args.handler(args)
    except (FormalArcError, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"onecomp-arc: {type(exc).__name__}: {exc}\n")
    if result is not None:
        _print_json(result)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onecomp-arc",
        description="Formal addressable-recall context compaction",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="configuration path (default: .onecomp/compaction/config.json)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init", help="create a private persistent archive")
    for option in (
        "max_archive_bytes",
        "max_recall_units",
        "inline_max_chars",
        "citation_head_chars",
        "citation_tail_chars",
    ):
        init.add_argument(
            "--" + option.replace("_", "-"),
            type=int,
            default=getattr(CompactionConfig, option),
            help=f"CompactionConfig.{option} (default: %(default)s)",
        )
    init.add_argument(
        "--result-max-chars",
        type=int,
        help="keep old results at most this long verbatim in a summary "
        "(default: each one whose citation would not be shorter)",
    )
    init.add_argument(
        "--summary-max-chars",
        type=int,
        help="bound a summary to this many characters, 0 for no bound "
        "(default: one page, --inline-max-chars)",
    )
    init.add_argument(
        "--durability",
        choices=("full", "normal"),
        default=CompactionConfig.durability,
        help="SQLite durability policy (default: %(default)s)",
    )
    init.set_defaults(handler=_init)

    run = subparsers.add_parser(
        "run",
        help="run a command and replace verbose output with an exact-recall citation",
    )
    run.add_argument(
        "--threshold",
        type=int,
        help="archive output above this character count (default: configured inline_max_chars)",
    )
    run.add_argument("--timeout", type=float, help="kill the command after this many seconds")
    run.add_argument(
        "--max-output-bytes",
        type=int,
        default=0,
        help="stream output unarchived once it exceeds this many bytes (default: 0, unlimited)",
    )
    run.add_argument(
        "--tee",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="stream command progress to stderr (default: enabled on an interactive stderr)",
    )
    run.add_argument("--tag", action="append", default=[])
    run.add_argument(
        "--recall-shell",
        choices=("posix", "powershell"),
        default=None,
        help=(
            "quote the recall commands in the citation for this shell "
            "(default: PowerShell on Windows unless run from Git Bash, else posix)"
        ),
    )
    run.add_argument("argv", nargs=argparse.REMAINDER, metavar="-- COMMAND [ARG ...]")
    run.set_defaults(handler=_run)

    guide = subparsers.add_parser(
        "guide",
        help="print a concise integration guide for a coding agent",
    )
    guide.add_argument("--host", choices=("claude", "codex", "generic"), default="generic")
    guide.set_defaults(handler=_guide)

    doctor = subparsers.add_parser("doctor", help="verify config, permissions, and checksums")
    doctor.set_defaults(handler=_doctor)

    status = subparsers.add_parser("status", help="show body-free archive accounting")
    status.add_argument(
        "--hooks",
        action="store_true",
        help="report the hook's session archives instead, most recent first",
    )
    add_hook_root_argument(status)
    status.set_defaults(handler=_status)

    record = subparsers.add_parser("record", help="commit one exact observation occurrence")
    record.add_argument("--command", required=True)
    content = record.add_mutually_exclusive_group(required=True)
    content.add_argument("--content")
    content.add_argument("--content-file", type=Path)
    record.add_argument("--source-key")
    record.add_argument("--returncode", type=int, default=0)
    record.add_argument("--tag", action="append", default=[])
    record.set_defaults(handler=_record)

    catalog = subparsers.add_parser("catalog", help="page through body-free metadata")
    catalog.add_argument("--cursor", type=int)
    catalog.add_argument("--limit", type=int, default=20)
    catalog.add_argument("--query", default="")
    catalog.add_argument("--tag")
    catalog.set_defaults(handler=_catalog)

    recall = subparsers.add_parser(
        "recall",
        help="print an archived output: metadata, from the top, a part, or matching lines",
    )
    recall.add_argument("obs_id")
    recall.add_argument(
        "--kind",
        choices=("full", "meta", "chunk", "range"),
        default="meta",
        help="meta (default) prints metadata; full prints from the top, paged",
    )
    recall.add_argument("--chunk-index", type=int)
    recall.add_argument(
        "--range",
        dest="char_range",
        metavar="START:END",
        help="print characters START..END (0-based, END excluded; END may pass the end)",
    )
    add_search_arguments(recall)
    recall.set_defaults(handler=_recall)

    export = subparsers.add_parser("export", help="export JSON; bodies are redacted by default")
    export.add_argument("--output", type=Path)
    export.add_argument("--include-bodies", action="store_true")
    export.add_argument("--force", action="store_true", help="replace an existing output file")
    export.set_defaults(handler=_export)

    migrate = subparsers.add_parser("migrate", help="import an experimental JSONL WAL")
    migrate.add_argument("source", type=Path)
    migrate.add_argument(
        "--migration-id",
        help="stable identity for a WAL that may move or grow",
    )
    migrate.add_argument("--dry-run", action="store_true")
    migrate.add_argument("--lenient", action="store_true")
    migrate.set_defaults(handler=_migrate)

    plugin = subparsers.add_parser("plugin", help="generate an agent-host integration file")
    plugin.add_argument("--host", choices=("opencode",), required=True)
    plugin.add_argument("--output", type=Path, required=True)
    plugin.add_argument("--python", default=sys.executable)
    plugin.add_argument(
        "--inline-max-chars",
        type=int,
        default=CompactionConfig.inline_max_chars,
        help="archive tool outputs longer than this (default: %(default)s)",
    )
    # 1.5.0's name for the threshold, which scripts that generate plugins may use.
    plugin.add_argument(
        "--result-max-chars",
        dest="inline_max_chars",
        type=int,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    plugin.add_argument(
        "--hook-timeout",
        type=float,
        default=0,
        help="seconds before the plugin gives up on the hook and keeps the output "
        "(default: 0, no limit)",
    )
    plugin.add_argument(
        "--max-archive-bytes", type=int, default=CompactionConfig.max_archive_bytes
    )
    plugin.add_argument("--force", action="store_true", help="replace an existing output file")
    plugin.set_defaults(handler=_plugin)

    for name, summary in (
        ("install", "add the ARC PostToolUse hook to Claude Code or Codex"),
        ("uninstall", "remove the ARC PostToolUse hook from Claude Code or Codex"),
    ):
        host = subparsers.add_parser(name, help=summary, description=summary)
        host.add_argument("--host", choices=("claude", "codex"), required=True)
        host.add_argument(
            "--scope",
            choices=("user", "project"),
            default="user",
            help="user settings (default) or this project's local settings",
        )
        host.add_argument("--project-dir", type=Path, help="project for --scope project")
        host.add_argument(
            "--dry-run", action="store_true", help="print the resulting settings only"
        )
        if name == "install":
            host.add_argument(
                "--host-executable", help="host CLI used for the version check (default: PATH)"
            )
            host.add_argument(
                "--codex-output-limit",
                type=int,
                metavar="TOKENS",
                help="set Codex's tool_output_token_limit, so the hook receives whole outputs",
            )
            hook_options = host.add_argument_group(
                "hook options", "written into the hook command; also accepted after --"
            )
            host.set_defaults(hook_settings=add_hook_options(hook_options, defaults=False))
            host.add_argument(
                "hook_args",
                nargs=argparse.REMAINDER,
                help="onecomp-arc-hook options after --, e.g. -- --inline-max-chars 12000",
            )
        host.set_defaults(handler=_install, remove=name == "uninstall")
    return parser


def _init(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.config.expanduser().resolve()
    if config_path.exists():
        raise ValueError(f"configuration already exists: {config_path}")
    root = config_path.parent
    root_existed = root.exists()
    root.mkdir(parents=True, exist_ok=True)
    if not root_existed:
        _chmod(root, 0o700)
    archive_path = root / "archive.sqlite3"
    if archive_path.exists():
        raise ValueError(f"archive already exists without configuration: {archive_path}")
    config = CompactionConfig(
        profile="formal-v1",
        archive_path=archive_path,
        max_archive_bytes=args.max_archive_bytes,
        max_recall_units=args.max_recall_units,
        summary_max_chars=args.summary_max_chars,
        result_max_chars=args.result_max_chars,
        inline_max_chars=args.inline_max_chars,
        citation_head_chars=args.citation_head_chars,
        citation_tail_chars=args.citation_tail_chars,
        durability=args.durability,
    )
    with CompactionRunner(config):
        pass
    write_text_atomically(
        config_path,
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        overwrite=False,
        private=True,
    )
    return {
        "created": True,
        "config": str(config_path),
        "archive": str(archive_path),
        "next": _arc_command(config_path, "run", "--") + " COMMAND [ARG ...]",
    }


def _run(args: argparse.Namespace) -> None:
    """Execute an argv-safe command and fail open unless archival commits."""
    config = _load_config(args.config)
    command = list(args.argv)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise ValueError("run requires COMMAND [ARG ...] after --")
    if args.threshold is not None and (not isinstance(args.threshold, int) or args.threshold < 0):
        raise ValueError("--threshold must be a non-negative integer")
    if args.timeout is not None and args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    if args.max_output_bytes < 0:
        raise ValueError("--max-output-bytes must be a non-negative integer (0 = unlimited)")

    with tempfile.TemporaryFile(mode="w+b") as capture:
        returncode, timed_out, oversized = _capture_command(
            _resolve_program(command),
            capture,
            timeout=args.timeout,
            tee=sys.stderr.isatty() if args.tee is None else args.tee,
            max_output_bytes=args.max_output_bytes,
        )
        capture.flush()
        if timed_out:
            print(f"onecomp-arc: command timed out after {args.timeout:g}s", file=sys.stderr)
        if oversized:
            _finish_command(returncode)
            return
        try:
            capture.seek(0)
            raw = capture.read()
            content = raw.decode("utf-8", errors="strict")
        except (UnicodeDecodeError, MemoryError) as exc:
            reason = "is not UTF-8" if isinstance(exc, UnicodeDecodeError) else "does not fit"
            print(
                f"onecomp-arc: output {reason}; preserving original bytes without archival",
                file=sys.stderr,
            )
            raw = content = None
            capture.seek(0)
            _copy_raw(capture)
            _finish_command(returncode)
            return
        threshold = config.inline_max_chars if args.threshold is None else args.threshold
        head_end, tail_start = excerpt_bounds(
            content, config.citation_head_chars, config.citation_tail_chars
        )
        shell = args.recall_shell or current_shell()

        def citation_for(obs_id: str) -> str:
            return host_citation(
                content,
                recall=_arc_command(args.config, "recall", obs_id, shell=shell),
                head_chars=config.citation_head_chars,
                tail_chars=config.citation_tail_chars,
                page_chars=recall_page_chars(config.inline_max_chars),
                status=f"exit {returncode}" + (", timed out" if timed_out else ""),
                shell=shell,
            )

        id_chars = OccurrenceIdConfig(
            max_occurrences=config.max_occurrences, fingerprint_bits=config.fingerprint_bits
        ).id_hex_chars
        if (
            len(content) <= threshold
            or tail_start <= head_end
            or not citation_is_shorter(content, citation_for, id_chars)
        ):
            _write_raw(raw)
            _finish_command(returncode)
            return

        try:
            with CompactionRunner(config) as runner:
                record = runner.record_observation(
                    command=shlex.join(command),
                    content=content,
                    returncode=returncode,
                    tags=["standalone-run", *args.tag],
                    extra={"argv": command, "timed_out": timed_out},
                )
        except (
            FormalArcError,
            MemoryError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            print(
                "onecomp-arc: archival failed, preserving full output: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            _write_raw(raw)
            _finish_command(returncode)
            return

    print(citation_for(record.obs_id))
    _finish_command(returncode)


def _guide(args: argparse.Namespace) -> None:
    """Print agent-facing rules, for example for AGENTS.md or CLAUDE.md."""
    citation_rules = (
        "- A result with an `[onecomp ARC] Output archived exactly` note stands in for a "
        "long output. The lines it shows are exact; the omitted part is not lost.\n"
        "- To read the omitted part or search all of it, run the commands the result names, "
        f"as written, adding `--lines=FIRST:LAST` or `{GREP_EXAMPLE}` at the end. A long read "
        "comes in pages; each page ends with the command for the next one.\n"
        f"- Prefer `{GREP_EXAMPLE}` (with `--context=N`) over reading everything.\n"
    )
    if args.host == "codex":
        citation_rules += (
            "- In PowerShell, do not add `&` or quotes to these commands: Codex's command "
            "policy allows them only as written.\n"
        )
    intro = "Use this wrapper at the command-execution boundary."
    if args.host in ("claude", "codex"):
        intro = (
            f"A PostToolUse hook (`onecomp-arc install --host {args.host}`) archives long "
            + ("shell, Read and Grep results" if args.host == "claude" else "shell results")
            + " verbatim and replaces them with an exact excerpt. The wrapper "
            "does the same where the hook does not apply"
            + (
                ", such as failing commands: Claude Code shows only the start of a failed "
                "command's output"
                if args.host == "claude"
                else ""
            )
            + "."
        )
    run = _arc_command(args.config, "run", "--", shell=current_shell())
    sys.stdout.write(
        f"# OneComp context compaction\n\n{intro}\n\n"
        f"- Run commands expected to produce large output with `{run} COMMAND [ARG ...]`.\n"
        "- Run interactive commands and commands requiring a TTY directly.\n" + citation_rules
    )


def _doctor(args: argparse.Namespace) -> dict[str, Any]:
    config = _load_config(args.config)
    with CompactionRunner(config) as runner:
        assert runner.archive is not None
        verified = runner.archive.verify_all()
        private_config = _is_private(args.config)
        private_archive = _is_private(Path(runner.archive.path))
        report = {
            "ok": private_config is not False and private_archive is not False,
            "profile": runner.profile,
            "verified_observations": verified,
            "config_private": private_config,
            "archive_private": private_archive,
            "status": runner.status(),
        }
        if os.name != "posix":
            # NTFS access is governed by ACLs, which mode bits do not describe.
            report["permissions_note"] = (
                "file modes are not checked on this platform; restrict the archive "
                "directory with filesystem ACLs"
            )
        return report


def _status(args: argparse.Namespace) -> dict[str, Any]:
    if args.hooks or args.hook_root:
        from .adapters.hooks import session_archives  # pylint: disable=import-outside-toplevel

        return session_archives(args.hook_root)
    with CompactionRunner(_load_config(args.config)) as runner:
        return runner.status()


def _record(args: argparse.Namespace) -> dict[str, Any]:
    # Decode bytes directly: text-mode reads would apply the locale codec and
    # normalize CRLF, so the archived checksum would differ from the file's.
    if args.content_file is None:
        body = args.content
    elif str(args.content_file) == "-":
        body = read_stdin_bytes().decode("utf-8")
    else:
        body = args.content_file.expanduser().read_bytes().decode("utf-8")
    with CompactionRunner(_load_config(args.config)) as runner:
        record = runner.record_observation(
            command=args.command,
            content=body,
            source_key=args.source_key,
            returncode=args.returncode,
            tags=args.tag,
        )
        return {
            "obs_id": record.obs_id,
            "sequence": record.sequence,
            "char_count": record.char_count,
            "byte_count": record.byte_count,
            "content_sha256": record.content_sha256,
        }


def _catalog(args: argparse.Namespace) -> dict[str, Any]:
    with CompactionRunner(_load_config(args.config)) as runner:
        assert runner.service is not None
        page = runner.service.catalog(
            after_sequence=args.cursor,
            limit=args.limit,
            query=args.query,
            tag=args.tag,
        )
        return {
            "observations": [asdict(item) for item in page.items],
            "next_cursor": page.next_cursor,
            "has_more": page.has_more,
        }


def _recall(args: argparse.Namespace) -> Optional[dict[str, Any]]:
    if args.kind == "meta" and args.char_range is not None:
        args.kind = "range"
    if args.kind == "meta" and args.chunk_index is not None:
        args.kind = "chunk"
    config = _load_config(args.config)
    with CompactionRunner(config) as runner:
        assert runner.archive is not None
        # Shell recalls page at the size the wrapper leaves inline, like hook
        # recalls; the configured max_recall_units bounds in-context recalls.
        service = ArcCoreService(
            runner.archive,
            max_recall_units=recall_page_chars(config.inline_max_chars),
        )
        if args.kind == "chunk":
            if args.chunk_index is None:
                raise ValueError("--kind chunk requires --chunk-index")
            body: Optional[str] = service.recall_text_chunk(args.obs_id, args.chunk_index).text
            note = None
        else:
            if args.kind == "range" and args.char_range is None:
                raise ValueError("--kind range requires --range START:END")
            recall = _arc_command(args.config, "recall", args.obs_id, shell=current_shell())
            body, note = answer_recall(
                service, args.obs_id, args, recall=recall, whole=args.kind == "full"
            )
            if body is None:
                return {"kind": "meta", "content": format_metadata(service.metadata(args.obs_id))}
    # Exact bodies go to stdout as UTF-8 bytes without JSON escaping or newline
    # translation, so shell redirection is lossless on every platform.
    write_stdout_exact(body)
    if note:
        sys.stdout.flush()
        print(note, file=sys.stderr)
    return None


def _export(args: argparse.Namespace) -> dict[str, Any]:
    with CompactionRunner(_load_config(args.config)) as runner:
        assert runner.archive is not None
        if args.output is None:
            rows = runner.archive.to_serializable(include_bodies=args.include_bodies)
            return {
                "schema": "onecomp-compaction-export-v1",
                "bodies_included": args.include_bodies,
                "observations": rows,
            }
        destination = args.output.expanduser().resolve()
        config_path = args.config.expanduser().resolve()
        archive_path = Path(runner.archive.path).resolve()
        archive_artifacts = {
            Path(str(archive_path) + suffix) for suffix in ("", "-wal", "-shm", "-journal")
        }
        if destination == config_path or destination in archive_artifacts:
            raise ValueError("export output must not overwrite the config or archive")
        count = _atomic_write_export(
            destination,
            runner.archive.iter_serializable(include_bodies=args.include_bodies),
            include_bodies=args.include_bodies,
            overwrite=args.force,
        )
        return {"output": str(destination), "observations": count}


def _migrate(args: argparse.Namespace) -> dict[str, Any]:
    with CompactionRunner(_load_config(args.config)) as runner:
        assert runner.archive is not None
        report = migrate_experimental_wal(
            args.source,
            runner.archive,
            strict=not args.lenient,
            dry_run=args.dry_run,
            migration_id=args.migration_id,
        )
        return asdict(report)


def _install(args: argparse.Namespace) -> dict[str, Any]:
    hook_args = [
        f"--{name.replace('_', '-')}={getattr(args, name)}"
        for name in getattr(args, "hook_settings", ())
        if hasattr(args, name)
    ]
    after_dashes = list(getattr(args, "hook_args", None) or [])
    hook_args += after_dashes[1:] if after_dashes[:1] == ["--"] else after_dashes
    return apply_hook(
        args.host,
        scope=args.scope,
        project_dir=args.project_dir,
        hook_args=hook_args,
        remove=args.remove,
        dry_run=args.dry_run,
        host_executable=getattr(args, "host_executable", None),
        codex_output_limit=getattr(args, "codex_output_limit", None),
    )


def _plugin(args: argparse.Namespace) -> dict[str, Any]:
    path = write_plugin(
        args.output,
        python_executable=args.python,
        inline_max_chars=args.inline_max_chars,
        max_archive_bytes=args.max_archive_bytes,
        hook_timeout_seconds=args.hook_timeout,
        overwrite=args.force,
    )
    return {"host": args.host, "output": str(path)}


def _arc_command(config: Path, *words: str, shell: Shell = "posix") -> str:
    """Render an ``onecomp-arc`` command for this installation and configuration."""
    argv = entry_point_argv("onecomp-arc", "onecomp.compaction.cli")
    config_path = portable_path(config.expanduser().resolve())
    return render_command([*argv, f"--config={config_path}", *words], shell)


def _load_config(path: Path) -> CompactionConfig:
    config_path = path.expanduser().resolve()
    if not config_path.is_file():
        init = _arc_command(config_path, "init")
        raise ValueError(f"configuration does not exist: {config_path}; run `{init}` first")
    value = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("compaction config must be a JSON object")
    if value.get("profile") != "formal-v1":
        raise ValueError("operational CLI requires profile='formal-v1'")
    for name in ("archive_path", "summary_key_path"):
        relative = value.get(name)
        if isinstance(relative, str) and not Path(relative).is_absolute():
            value[name] = config_path.parent / relative
    return CompactionConfig(**value)


def _is_private(path: Path) -> Optional[bool]:
    """Owner-only mode on POSIX; ``None`` where mode bits are not meaningful."""
    if os.name != "posix":
        return None
    try:
        return path.expanduser().stat().st_mode & 0o777 == 0o600
    except OSError:
        return None


def _resolve_program(command: list[str]) -> list[str] | str:
    """Resolve a bare program name the way a shell would.

    On Windows ``CreateProcess`` finds only ``.exe`` files, so ``npm``, ``npx``
    and other ``.cmd``/``.bat`` shims would otherwise fail to start. A batch
    file runs in ``cmd.exe``, which reads its command line as shell syntax,
    so it gets the command line of :func:`_batch_command_line`.
    """
    if os.name != "nt":
        return command
    program = command[0] if os.path.dirname(command[0]) else shutil.which(command[0])
    if not program:
        return command
    if Path(program).suffix.lower() in (".bat", ".cmd"):
        return _batch_command_line([program, *command[1:]])
    return [program, *command[1:]]


# Characters cmd.exe expands or re-reads even inside double quotes, here or
# when the batch file passes its arguments on.
_BATCH_UNSAFE = {'"': "a double quote", "%": "a percent sign", "!": "an exclamation mark"}


def _batch_command_line(command: list[str]) -> str:
    """Quote ``command`` so ``cmd.exe`` passes each argument on literally.

    Every word is double-quoted, which keeps ``& | < > ^ ( )`` and spaces
    literal, and a trailing backslash is doubled so the quote still ends the
    word for the program the batch file runs. ``"``, ``%``, ``!`` and line
    breaks cannot be passed safely, so such an argument is refused instead of
    being run as something else.
    """
    words = []
    for word in command:
        unsafe = next((name for char, name in _BATCH_UNSAFE.items() if char in word), None)
        if unsafe is None and ("\n" in word or "\r" in word or "\0" in word):
            unsafe = "a line break"
        if unsafe is not None:
            raise ValueError(
                f"{Path(command[0]).name} is a batch file, and cmd.exe would reinterpret "
                f"{unsafe} in {word!r}; run the program it starts directly"
            )
        trailing = len(word) - len(word.rstrip("\\"))
        words.append('"' + word + "\\" * trailing + '"')
    shell = os.environ.get("COMSPEC") or "cmd.exe"
    return f'"{shell}" /d /v:off /s /c "{" ".join(words)}"'


def _chmod(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _atomic_write_export(
    destination: Path,
    rows: Any,
    *,
    include_bodies: bool,
    overwrite: bool = False,
) -> int:
    """Stream a private JSON export and atomically publish it."""

    def write(stream: TextIO) -> int:
        count = 0
        stream.write("{\n")
        stream.write(
            f'  "bodies_included": {str(include_bodies).lower()},\n' '  "observations": [\n'
        )
        for row in rows:
            if count:
                stream.write(",\n")
            rendered = json.dumps(row, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n".join("    " + line for line in rendered.splitlines()))
            count += 1
        stream.write('\n  ],\n  "schema": "onecomp-compaction-export-v1"\n}\n')
        return count

    try:
        return write_text_atomically(destination, write, overwrite=overwrite, private=True)
    except FileExistsError as exc:
        raise ValueError(
            f"export output already exists: {destination}; use --force to replace it"
        ) from exc


def _normalize_config_option(arguments: list[str]) -> list[str]:
    """Accept ``--config`` before or after a subcommand without ambiguity."""
    normalized = list(arguments)
    for index, value in enumerate(normalized):
        if value == "--":
            break
        if value == "--config":
            if index + 1 >= len(normalized):
                return normalized
            pair = normalized[index : index + 2]
            return pair + normalized[:index] + normalized[index + 2 :]
        if value.startswith("--config="):
            return [value] + normalized[:index] + normalized[index + 1 :]
    return normalized


def _write_raw(value: bytes) -> None:
    stream = getattr(sys.stdout, "buffer", None)
    if stream is None:
        sys.stdout.write(value.decode("utf-8", errors="replace"))
    else:
        stream.write(value)
        stream.flush()


def _copy_raw(source: Any) -> None:
    stream = getattr(sys.stdout, "buffer", None)
    while True:
        chunk = source.read(1024 * 1024)
        if not chunk:
            break
        if stream is None:
            sys.stdout.write(chunk.decode("utf-8", errors="replace"))
        else:
            stream.write(chunk)
    if stream is not None:
        stream.flush()


def _capture_command(
    command: list[str] | str,
    capture: Any,
    *,
    timeout: Optional[float],
    tee: bool,
    max_output_bytes: int,
) -> tuple[int, bool, bool]:
    """Capture a merged child stream, optionally teeing, with a hard timeout.

    Once the capture limit is crossed, the complete prefix is forwarded to
    stdout and subsequent bytes stream there directly. This preserves exact
    fail-open output without growing either memory or the temporary file.
    """
    process = subprocess.Popen(  # noqa: S603
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        start_new_session=os.name == "posix",
    )
    assert process.stdout is not None
    blocks: queue.Queue[bytes | None] = queue.Queue(maxsize=8)
    read_errors: list[BaseException] = []

    def read_output() -> None:
        try:
            while True:
                block = process.stdout.read(64 * 1024)
                if not block:
                    break
                blocks.put(block)
        # The reader must always publish its sentinel, including interruption
        # during interpreter shutdown; the main thread re-raises the failure.
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            read_errors.append(exc)
        finally:
            blocks.put(None)

    reader = threading.Thread(target=read_output, name="onecomp-arc-output", daemon=True)
    reader.start()
    deadline = None if timeout is None else time.monotonic() + timeout
    timed_out = False
    oversized = False
    output_closed = False
    captured_bytes = 0
    try:
        while True:
            if output_closed and process.poll() is not None:
                break
            wait = 0.1
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _terminate_command(process, graceful=True)
                    timed_out = True
                    deadline = None
                else:
                    wait = min(wait, remaining)
            try:
                block = blocks.get(timeout=wait)
            except queue.Empty:
                continue
            if block is None:
                output_closed = True
                continue
            if tee:
                _write_stderr_raw(block)
            captured_bytes += len(block)
            if oversized:
                _write_raw(block)
                continue
            capture.write(block)
            if max_output_bytes and captured_bytes > max_output_bytes:
                print(
                    "onecomp-arc: output exceeded --max-output-bytes; preserving full output",
                    file=sys.stderr,
                )
                capture.flush()
                capture.seek(0)
                _copy_raw(capture)
                oversized = True
    except BaseException:
        _terminate_command(process, graceful=False)
        raise
    finally:
        process.wait()
        reader.join(timeout=1)
        process.stdout.close()
    if read_errors:
        raise OSError(f"failed to read command output: {read_errors[0]}") from read_errors[0]
    return (124 if timed_out else int(process.returncode), timed_out, oversized)


def _terminate_command(process: subprocess.Popen, *, graceful: bool) -> None:
    """Terminate the isolated command process group without touching the host."""
    if os.name != "posix":
        if process.poll() is None:
            # Kill the whole tree: a grandchild that inherited the output pipe
            # would otherwise keep the capture open after the child is gone.
            subprocess.run(  # noqa: S603, S607
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if process.poll() is None:
                process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGTERM if graceful else signal.SIGKILL)
    except ProcessLookupError:
        return
    if not graceful:
        return
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass
    # The direct child may have exited while a descendant still owns the
    # capture pipe. Give the whole group a short grace period, then ensure no
    # descendant can keep the reader alive indefinitely.
    time.sleep(0.05)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _write_stderr_raw(value: bytes) -> None:
    stream = getattr(sys.stderr, "buffer", None)
    if stream is None:
        sys.stderr.write(value.decode("utf-8", errors="replace"))
        sys.stderr.flush()
    else:
        stream.write(value)
        stream.flush()


def _finish_command(returncode: int) -> None:
    if returncode == 0:
        return
    status = 128 + abs(returncode) if returncode < 0 else returncode
    raise SystemExit(min(status, 255))


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


__all__ = ["DEFAULT_CONFIG", "main"]

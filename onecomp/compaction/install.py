"""Add or remove the ARC ``PostToolUse`` hook in Claude Code or Codex settings.

The installer merges one hook entry into the host's JSON settings and leaves
every other setting and hook untouched. It also lets the host run the
read-only recall command without asking: a ``permissions.allow`` rule for
Claude Code, an execpolicy rule file for Codex. Entries are recognized by the
command they name, so installing again updates them in place and
uninstalling removes only what an installer wrote.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from .adapters.hooks import (
    CLAUDE_MATCHER,
    CLAUDE_SHELL_TOOLS,
    parse_hook_options,
    recall_program,
)
from .recovery import entry_point_argv, expand_short_path, host_shell, render_command
from .stdio import write_text_atomically

Host = Literal["claude", "codex"]
Scope = Literal["user", "project"]

_HOOK_SCRIPT = "onecomp-arc-hook"
_HOOK_MODULE = "onecomp.compaction.adapters.hooks"
_OWNED_COMMAND_RE = re.compile(r"onecomp-arc-hook|onecomp\.compaction\.adapters\.hooks")
_OWNED_RULE_RE = re.compile(r"onecomp-arc-recall|onecomp\.compaction\.adapters\.hooks")
_EVENT = "PostToolUse"
# Both are regular expressions over tool names. Claude Code runs shell
# commands with Bash, or on Windows with PowerShell when that tool is enabled,
# and reads and searches files with Read and Grep; Codex reports every shell
# call as Bash.
_MATCHER = {"claude": CLAUDE_MATCHER, "codex": "^Bash$"}
_HOST_NAME = {"claude": "Claude Code", "codex": "Codex"}
# First releases whose PostToolUse hook replaces a shell result: Claude Code
# 2.1.121 ("PostToolUse hooks can now replace tool output for all tools") and
# Codex 0.124.0 (hooks stable and on by default).
_MINIMUM_VERSION = {"claude": (2, 1, 121), "codex": (0, 124, 0)}
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
# Codex asks before, or in read-only exec mode rejects, commands it does not
# know to be safe. The recall command only reads the archive, so the installer
# allows it with an execpolicy rule beside hooks.json.
_RULES_NAME = "onecomp-arc.rules"
# Codex cuts a shell output longer than this setting before hooks run, so ARC
# can archive only the part Codex keeps.
_CODEX_OUTPUT_LIMIT = "tool_output_token_limit"
_RULES_MARKER = "# Written by onecomp-arc install"
_OWNED_LIMIT_RE = re.compile(
    rf"^{_CODEX_OUTPUT_LIMIT}[ \t]*=[ \t]*\d+[ \t]*{re.escape(_RULES_MARKER)}[ \t]*\r?\n?",
    re.MULTILINE,
)


def settings_path(host: Host, scope: Scope, project_dir: Optional[Path] = None) -> Path:
    """Return the settings file the host reads hooks from.

    User scope honors ``CLAUDE_CONFIG_DIR`` and ``CODEX_HOME``. Project scope
    uses Claude's uncommitted ``settings.local.json``, because the hook
    command names this machine's installation.
    """
    project = (project_dir or Path.cwd()).expanduser().resolve()
    if host == "claude":
        if scope == "project":
            return project / ".claude" / "settings.local.json"
        root = os.environ.get("CLAUDE_CONFIG_DIR")
        return (Path(root).expanduser() if root else Path.home() / ".claude") / "settings.json"
    if host == "codex":
        if scope == "project":
            return project / ".codex" / "hooks.json"
        root = os.environ.get("CODEX_HOME")
        return (Path(root).expanduser() if root else Path.home() / ".codex") / "hooks.json"
    raise ValueError("host must be 'claude' or 'codex'")


def hook_entry(host: Host, hook_args: Sequence[str] = ()) -> dict[str, Any]:
    """Build the matcher group that runs this installation's hook.

    The command names the hook by absolute path, since the host's ``PATH``
    is unknown here. Claude Code runs hooks in a POSIX shell (Git Bash on
    Windows); Codex runs ``commandWindows`` with PowerShell on Windows.
    """
    args = list(hook_args)
    # Reject unknown or invalid options now rather than in every hook call.
    try:
        parse_hook_options(["--platform", host, *args])
    except SystemExit as exc:
        raise ValueError(f"invalid hook options: {' '.join(args)}") from exc
    argv = [*entry_point_argv(_HOOK_SCRIPT, _HOOK_MODULE, "hook", use_path=False)]
    argv += ["--platform", host, *args]
    handler: dict[str, Any] = {"type": "command", "command": render_command(argv, "posix")}
    if host == "codex" and os.name == "nt":
        handler["commandWindows"] = render_command(argv, "powershell")
    return {"matcher": _MATCHER[host], "hooks": [handler]}


def apply_hook(
    host: Host,
    *,
    scope: Scope = "user",
    project_dir: Optional[Path] = None,
    hook_args: Sequence[str] = (),
    remove: bool = False,
    dry_run: bool = False,
    host_executable: Optional[str] = None,
    codex_output_limit: Optional[int] = None,
) -> dict[str, Any]:
    """Install (or with ``remove``, uninstall) the hook and report the result.

    ``codex_output_limit`` sets Codex's ``tool_output_token_limit`` in the
    ``config.toml`` beside ``hooks.json``, so Codex hands the hook whole
    outputs. The line is marked as the installer's: installing without the
    option or uninstalling removes it, and a value the user set is kept.
    """
    if host not in _MATCHER:
        raise ValueError("host must be 'claude' or 'codex'")
    if scope not in ("user", "project"):
        raise ValueError("scope must be 'user' or 'project'")
    if codex_output_limit is not None and (
        host != "codex"
        or not isinstance(codex_output_limit, int)
        or isinstance(codex_output_limit, bool)
        or codex_output_limit < 1
    ):
        raise ValueError("codex_output_limit must be a positive token count, for Codex only")
    path = settings_path(host, scope, project_dir)
    before = _read_settings(path)
    entry = None if remove else hook_entry(host, hook_args)
    after = _merged(before, entry)
    if host == "claude":
        after = _merged_permissions(after, None if remove else claude_allow_rules())
    rules = config = kept_limit = None
    config_text = config_after = ""
    if host == "codex":
        rules = path.parent / "rules" / _RULES_NAME
        config = path.parent / "config.toml"
        # Read and check config.toml before anything is written.
        config_text, config_after, kept_limit = _output_limit(
            config, None if remove else codex_output_limit
        )
    had_rules = rules is not None and rules.is_file()
    rules_changed = rules is not None and _sync_rules(rules, entry is not None, dry_run)
    limit_changed = config_after != config_text
    if limit_changed and not dry_run:
        if config_after:
            write_text_atomically(config, config_after)
        else:
            config.unlink()
    changed = after != before
    if changed and not dry_run:
        if after or path.is_symlink():
            write_text_atomically(path, json.dumps(after, ensure_ascii=False, indent=2) + "\n")
        else:
            # Only the installer's entries were there; leave no empty file.
            path.unlink()
    report: dict[str, Any] = {
        "host": host,
        "scope": scope,
        "settings": str(path),
        "action": _action(before, entry, changed or rules_changed or limit_changed, had_rules),
        "dry_run": dry_run,
    }
    if rules is not None:
        report["rules"] = str(rules)
    if limit_changed:
        report["codex_config"] = str(config)
    if dry_run:
        report["settings_after"] = after
    if entry is None:
        return report
    report["command"] = entry["hooks"][0]["command"]
    version = host_version(host, host_executable)
    report["host_version"] = None if version is None else ".".join(map(str, version))
    report["warnings"] = _warnings(host, version, entry, path, codex_output_limit)
    if kept_limit not in (None, codex_output_limit):
        report["warnings"].append(
            f"{config} already sets {_CODEX_OUTPUT_LIMIT} = {kept_limit}; that value was kept, "
            f"not replaced with {codex_output_limit}"
        )
    report["next"] = _next_steps(host, scope)
    return report


def host_version(host: Host, executable: Optional[str] = None) -> Optional[tuple[int, ...]]:
    """Return the host CLI's ``--version``, or ``None`` if it cannot be run.

    The CLI gets no input, so a first-run or update prompt ends at once
    instead of waiting for an answer.
    """
    program = executable or shutil.which(host)
    if not program:
        return None
    try:
        completed = subprocess.run(
            [program, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    return parse_version(completed.stdout)


def parse_version(text: str) -> Optional[tuple[int, ...]]:
    """Return the first ``MAJOR.MINOR.PATCH`` in ``text``, or ``None``."""
    match = _VERSION_RE.search(text)
    return tuple(int(part) for part in match.groups()) if match else None


def outdated_host_warning(host: Host, version: tuple[int, ...]) -> Optional[str]:
    """Explain why ``version`` of ``host`` cannot replace results, or ``None``."""
    if version >= _MINIMUM_VERSION[host]:
        return None
    return (
        f"{_HOST_NAME[host]} {'.'.join(map(str, version))} ignores hook replacement; "
        f"update to {'.'.join(map(str, _MINIMUM_VERSION[host]))} or later or the model "
        "keeps seeing full outputs"
    )


def claude_allow_rules() -> list[str]:
    """Return Claude Code permission rules that allow the recall command.

    The rules name the program exactly as citations do (absolute path, no
    ``PATH`` lookup), followed by any arguments; each tool's rule is quoted
    for the shell that tool runs, as its citations are.
    """
    argv = recall_program()
    return [
        f"{tool}({render_command(argv, host_shell('claude', tool))}:*)"
        for tool in CLAUDE_SHELL_TOOLS
    ]


def recall_rule() -> str:
    """Return the Codex execpolicy rule that allows the recall command."""
    argv = recall_program()
    spellings = list(dict.fromkeys([argv[0], str(Path(argv[0]))]))
    head: Any = spellings if len(spellings) > 1 else spellings[0]
    pattern = json.dumps([head, *argv[1:]])
    return (
        f"{_RULES_MARKER}: Codex may run the read-only ARC recall command.\n"
        f'prefix_rule(pattern = {pattern}, decision = "allow")\n'
    )


def _sync_rules(path: Path, present: bool, dry_run: bool) -> bool:
    """Write or remove the installer's rule file; return whether it changes."""
    current = path.read_text(encoding="utf-8") if path.is_file() else None
    if current is not None and not current.startswith(_RULES_MARKER):
        raise ValueError(f"{path} was not written by onecomp-arc install; leaving it unchanged")
    wanted = recall_rule() if present else None
    if current == wanted:
        return False
    if not dry_run:
        if wanted is None:
            path.unlink()
            try:
                path.parent.rmdir()  # only succeeds when nothing else is there
            except OSError:
                pass
        else:
            write_text_atomically(path, wanted)
    return True


def _output_limit(config: Path, tokens: Optional[int]) -> tuple[str, str, Any]:
    """Return ``config``'s text, the text it should have, and a limit the user set there.

    The installer's output limit line is removed and, with ``tokens``, written
    again first in the file, where a key belongs to no table. A limit the user
    set is kept instead and returned last; otherwise that is ``None``.
    """
    text = config.read_text(encoding="utf-8") if config.is_file() else ""
    kept = _OWNED_LIMIT_RE.sub("", text)
    if tokens is None:
        return text, kept, None
    try:
        user_limit = tomllib.loads(kept).get(_CODEX_OUTPUT_LIMIT)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{config} is not valid TOML ({exc}); fix it first") from exc
    if user_limit is None:
        kept = f"{_CODEX_OUTPUT_LIMIT} = {tokens}  {_RULES_MARKER}\n" + kept
    return text, kept, user_limit


def _read_settings(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON ({exc}); fix it first") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _merged(settings: dict[str, Any], entry: Optional[dict[str, Any]]) -> dict[str, Any]:
    if entry is None and not _has_owned_hooks(settings):
        return settings  # nothing of ours: leave unrelated structure as it is
    result = copy.deepcopy(settings)
    hooks = result.get("hooks", {})
    if not isinstance(hooks, dict):
        raise ValueError("settings field hooks must be an object")
    groups = hooks.get(_EVENT, [])
    if not isinstance(groups, list):
        raise ValueError(f"settings field hooks.{_EVENT} must be a list")
    kept = []
    for group in groups:
        handlers = group.get("hooks") if isinstance(group, dict) else None
        if isinstance(handlers, list):
            mine = [handler for handler in handlers if _owned(handler)]
            if mine:
                group = {**group, "hooks": [h for h in handlers if not _owned(h)]}
                if not group["hooks"]:
                    continue
        kept.append(group)
    if entry is not None:
        kept.append(entry)
    if kept:
        result.setdefault("hooks", {})[_EVENT] = kept
    elif _EVENT in hooks:
        del result["hooks"][_EVENT]
        if not result["hooks"]:
            del result["hooks"]
    return result


def _merged_permissions(settings: dict[str, Any], rules: Optional[list[str]]) -> dict[str, Any]:
    """Replace the installer's ``permissions.allow`` rules, keeping all others."""
    permissions = settings.get("permissions", {})
    if not isinstance(permissions, dict):
        raise ValueError("settings field permissions must be an object")
    allow = permissions.get("allow", [])
    if not isinstance(allow, list):
        raise ValueError("settings field permissions.allow must be a list")
    kept = [rule for rule in allow if not (isinstance(rule, str) and _owned_rule(rule))]
    wanted = kept + list(rules or [])
    if wanted == allow:
        return settings
    result = copy.deepcopy(settings)
    if wanted:
        result.setdefault("permissions", {})["allow"] = wanted
    else:
        del result["permissions"]["allow"]
        if not result["permissions"]:
            del result["permissions"]
    return result


def _owned_rule(rule: str) -> bool:
    tool, _, rest = rule.partition("(")
    return tool in CLAUDE_SHELL_TOOLS and _runs_ours(rest.removesuffix(":*)"), _OWNED_RULE_RE)


def _owned(handler: object) -> bool:
    return isinstance(handler, dict) and any(
        isinstance(handler.get(key), str) and _runs_ours(handler[key], _OWNED_COMMAND_RE)
        for key in ("command", "commandWindows")
    )


def _runs_ours(command: str, owned: re.Pattern[str]) -> bool:
    """Whether a stored command runs an installer program, even by its 8.3 path."""
    if owned.search(command):
        return True
    words = command.split(maxsplit=1)
    return bool(words) and bool(owned.search(expand_short_path(words[0])))


def _action(
    before: dict[str, Any], entry: Optional[dict[str, Any]], changed: bool, had_rules: bool
) -> str:
    had = had_rules or _has_owned_entries(before)
    if entry is None:
        return "removed" if changed and had else "absent"
    if not changed:
        return "unchanged"
    return "updated" if had else "installed"


def _has_owned_hooks(settings: dict[str, Any]) -> bool:
    hooks = settings.get("hooks")
    groups = hooks.get(_EVENT) if isinstance(hooks, dict) else None
    for group in groups if isinstance(groups, list) else []:
        handlers = group.get("hooks") if isinstance(group, dict) else None
        if isinstance(handlers, list) and any(_owned(handler) for handler in handlers):
            return True
    return False


def _has_owned_entries(settings: dict[str, Any]) -> bool:
    if _has_owned_hooks(settings):
        return True
    permissions = settings.get("permissions")
    allow = permissions.get("allow") if isinstance(permissions, dict) else None
    return isinstance(allow, list) and any(
        isinstance(rule, str) and _owned_rule(rule) for rule in allow
    )


def _warnings(
    host: Host,
    version: Optional[tuple[int, ...]],
    entry: dict[str, Any],
    path: Path,
    codex_output_limit: Optional[int],
) -> list[str]:
    name, minimum = _HOST_NAME[host], ".".join(map(str, _MINIMUM_VERSION[host]))
    warnings = []
    outdated = None if version is None else outdated_host_warning(host, version)
    if version is None:
        warnings.append(f"{name} was not found; replacement needs {minimum} or later")
    elif outdated:
        warnings.append(outdated)
    command = entry["hooks"][0]["command"]
    if host == "claude" and os.name == "nt" and command.startswith("'"):
        warnings.append(
            "the hook path contains characters that need quoting; Claude Code runs it "
            "in Git Bash, so keep Git for Windows installed"
        )
    # A limit this install sets, or one the user set beside it, needs no warning.
    if host == "codex" and codex_output_limit is None:
        limit = _codex_output_limit_warning(path)
        if limit:
            warnings.append(limit)
    return warnings


def _codex_output_limit_warning(hooks_path: Path) -> Optional[str]:
    """Warn unless a Codex configuration the hook runs under sets the output limit."""
    user_config = settings_path("codex", "user").parent / "config.toml"
    for config in dict.fromkeys((hooks_path.parent / "config.toml", user_config)):
        try:
            with config.open("rb") as stream:
                if _CODEX_OUTPUT_LIMIT in tomllib.load(stream):
                    return None
        except (OSError, tomllib.TOMLDecodeError):
            continue
    return (
        f"Codex cuts shell outputs longer than its {_CODEX_OUTPUT_LIMIT} before hooks run, "
        "so ARC can archive only the part Codex keeps (citations then say so). To archive "
        "whole outputs, install again with --codex-output-limit TOKENS (or set "
        f"{_CODEX_OUTPUT_LIMIT} in {user_config}) above the largest outputs you expect; "
        "the model still sees only ARC's excerpt"
    )


def _next_steps(host: Host, scope: Scope) -> list[str]:
    if host == "claude":
        return ["Start a new Claude Code session (or review it in /hooks) to load the hook."]
    steps = ["Start codex and trust the hook in /hooks; Codex skips hooks it has not trusted."]
    if scope == "project":
        steps.append("Codex reads .codex/hooks.json only in projects you have trusted.")
    return steps


__all__ = [
    "Host",
    "Scope",
    "apply_hook",
    "claude_allow_rules",
    "hook_entry",
    "host_version",
    "outdated_host_warning",
    "parse_version",
    "recall_rule",
    "settings_path",
]

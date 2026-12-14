"""Host-facing citations and the shell commands that read them back.

A citation that replaces a tool result shows the model the start and end of
the output, exactly, and how to read the rest. The recall command must run in
the shell the host uses for its tool calls (POSIX shells, including Git Bash
on Windows, or PowerShell) and must not depend on ``PATH``, because hosts
match permission rules against the exact program they will run.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import argparse
import functools
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterator, Literal, Optional, Sequence

from .formal.errors import InvalidAction
from .formal.models import RecallPage

Shell = Literal["posix", "powershell"]

#: Prefix of every line ARC adds to a host-visible result.
MARK = "[onecomp ARC]"

# Words either shell passes through unquoted. A tilde is safe inside a word
# (Windows short paths such as ICHIKA~1) but expands at the start of one.
_POSIX_PLAIN = re.compile(r"^[A-Za-z0-9_@%+=:,./-][A-Za-z0-9_@%+=:,./~-]*$")
# PowerShell treats a leading @ as splatting, , as the array operator, and
# $ ` ( ) { } ; | & < > and every kind of quote specially.
_POWERSHELL_PLAIN = re.compile(r"^[A-Za-z0-9_./:=+-][A-Za-z0-9_./:=+~-]*$")
# PowerShell closes a single-quoted string at any of these apostrophes.
_POWERSHELL_QUOTES = "'‘’‚‛"
_OPERATOR = re.compile(r"&&|\|\||[|;&()\n]")
_WORD = re.compile(r"""'(?:[^']|'')*'|"(?:[^"\\]|\\.)*"|[^\s'"|;&()]+""")
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PROGRAM_SUFFIXES = (".exe", ".cmd", ".bat", ".ps1", ".py")
_PYTHON = re.compile(r"^(?:python[0-9.]*|py)$")
# Tag of an archived output that its host had already cut before archiving.
HOST_CUT_TAG = "host-cut"
# How agent-facing text spells a search. Single quotes keep the text one
# literal argument in both POSIX shells and PowerShell; agents copy the form
# they are shown, and an unquoted "--grep=def invoke" splits in two.
GREP_EXAMPLE = "--grep='TEXT'"


def entry_point_argv(
    script: str, module: str, *module_args: str, use_path: bool = True
) -> list[str]:
    """Address a console script of the running installation.

    With ``use_path``, the bare script name is used only when ``PATH``
    resolves it to this same installation. Otherwise the absolute script path,
    or ``python -m`` when the environment has no script wrapper, keeps the
    command independent of ``PATH``. Text written for another process, whose
    ``PATH`` is unknown or whose permission rules name an exact program,
    passes ``use_path=False``.
    """
    directory = Path(sys.executable).parent
    for candidate in (directory / script, directory / f"{script}.exe"):
        if candidate.is_file():
            found = shutil.which(script) if use_path else None
            if found and _same_file(found, candidate):
                return [script]
            return [portable_path(candidate)]
    return [portable_path(Path(sys.executable)), "-m", module, *module_args]


def render_command(argv: Sequence[str], shell: Shell = "posix") -> str:
    """Quote ``argv`` for a POSIX shell or PowerShell."""
    if shell not in ("posix", "powershell"):
        raise ValueError("shell must be 'posix' or 'powershell'")
    if not argv:
        raise ValueError("argv must not be empty")
    if shell == "posix":
        return " ".join(_posix_word(word) for word in argv)
    words = [_powershell_word(word) for word in argv]
    # PowerShell runs a quoted program path only through the call operator.
    return ("& " if words[0] != argv[0] else "") + " ".join(words)


def host_shell(platform: str, tool_name: str = "") -> Shell:
    """Infer the shell a host uses for the tool call that produced a result."""
    if tool_name.lower() == "powershell":
        return "powershell"
    if platform == "codex" and os.name == "nt":
        return "powershell"
    return "posix"


def current_shell() -> Shell:
    """Guess the shell that runs this process's own commands.

    Git Bash and other MSYS shells set ``MSYSTEM``; any other Windows caller
    is assumed to be PowerShell. Paths are rendered without quotes wherever
    possible, so a wrong guess matters only for unusual paths.
    """
    if os.name == "nt" and not os.environ.get("MSYSTEM"):
        return "powershell"
    return "posix"


def portable_path(path: Path) -> str:
    """Render a path that every supported shell accepts, unquoted if possible.

    Forward slashes work in PowerShell, cmd and Git Bash, where backslashes
    are escapes. On Windows a path with spaces gets the 8.3 short form of its
    directories when the volume has one, so commands need neither quotes nor
    the PowerShell call operator, and permission rules can match them. The
    file keeps its own name when that needs no quotes: the installer and
    :func:`is_recall_command` recognize a program by its name.
    """
    if os.name != "nt":
        return str(path)
    text = path.as_posix()
    if _plain_path(text):
        return text
    keep_name = _plain_path(path.name)
    short = _windows_path(str(path.parent if keep_name else path), "GetShortPathNameW")
    if short is not None:
        candidate = Path(short).as_posix()
        if keep_name:
            candidate = f"{candidate.rstrip('/')}/{path.name}"
        if _plain_path(candidate):
            return candidate
    return text


def expand_short_path(path: str) -> str:
    """Return the long form of a Windows 8.3 path such as ``C:/ARC~1/ONECOM~1.EXE``.

    A program can still be named by its 8.3 form, for example in settings
    that an earlier version of :func:`portable_path` wrote. The installer and
    :func:`is_recall_command` expand it to recognize the program. Any other
    path, and one that no longer exists, is returned unchanged.
    """
    if os.name != "nt" or "~" not in path:
        return path
    expanded = _windows_path(path, "GetLongPathNameW")
    return path if expanded is None else expanded


def is_recall_command(command: str) -> bool:
    """Return whether a shell command line runs an ARC recall.

    The output of a recall must reach the model as it is; archiving it again
    would answer a recall with another citation. Only the program of each
    simple command counts, so a command that merely mentions a recall (for
    example ``grep onecomp-arc-recall notes.md``) is still archived.
    """
    for words in _simple_commands(command):
        program = _program_name(words[0])
        rest = words[1:]
        if program == "onecomp-arc-recall":
            return True
        if program == "onecomp-arc" and _subcommand(rest, ("--config",)) == "recall":
            return True
        if _PYTHON.fullmatch(program) and "-m" in rest:
            module_index = rest.index("-m") + 1
            if module_index < len(rest):
                module = _unquote(rest[module_index])
                tail = rest[module_index + 1 :]
                if module == "onecomp.compaction.adapters.hooks" and _subcommand(tail, ()) == (
                    "recall"
                ):
                    return True
                if module == "onecomp.compaction.cli" and _subcommand(tail, ("--config",)) == (
                    "recall"
                ):
                    return True
    return False


def host_citation(
    content: str,
    *,
    recall: str,
    head_chars: int,
    tail_chars: int,
    page_chars: int,
    status: Optional[str] = None,
    shell: Shell = "posix",
    caveat: Optional[str] = None,
    first_line: Optional[int] = None,
) -> str:
    """Render the text that stands in for an archived tool result.

    The head and tail are exact copies of the output, cut at whole lines when
    at least one line fits, and nothing in between is shown. ``recall`` must
    already select the observation; the citation appends ``--lines=``,
    ``--range=`` or ``--grep=`` to it. ``status`` describes the exit status
    when the host reported one. ``shell`` is the shell ``recall`` was
    rendered for. ``caveat`` is a sentence the agent must read before it
    trusts the archive, such as a host having cut the output beforehand.

    ``first_line`` is set when the host shows every line of the result with a
    number counted from it, as Claude Code shows a file it read. The excerpt
    is then the output's first whole lines within ``head_chars + tail_chars``,
    and the notes follow on one line, so every line shown keeps its number
    and the notes take the number of the first line left out. Notes count
    lines from ``first_line``, so ``recall`` must number them so too (see
    :func:`serve_recall`). Raises ``ValueError`` when the excerpt would already
    show everything; check :func:`excerpt_bounds` first.
    """
    for name, value in (("head_chars", head_chars), ("tail_chars", tail_chars)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    numbered = first_line is not None
    head_end, tail_start = excerpt_bounds(content, head_chars, tail_chars, one_run=numbered)
    if tail_start <= head_end:
        raise ValueError("the excerpt shows the whole output; nothing would be omitted")
    total_lines = _line_count(content)
    facts = [f"{total_lines:,} lines", f"{len(content):,} characters"]
    if status:
        facts.append(status)
    if _at_line_start(content, head_end) and _at_line_start(content, tail_start):
        offset = (first_line or 1) - 1
        omitted_first = offset + _line_of(content, head_end)
        omitted_last = offset + _line_of(content, tail_start - 1)
        shown = _shown_lines(content, head_end, tail_start, total_lines, offset)
        if omitted_last > omitted_first:
            omitted = f"lines {omitted_first}-{omitted_last}"
        else:
            omitted = f"line {omitted_first}"
        read_more = f"{recall} --lines={omitted_first}:{omitted_last}"
    else:
        shown = f"the first {head_end:,} and last {len(content) - tail_start:,} characters"
        omitted = f"characters {head_end}-{tail_start}"
        read_more = f"{recall} --range={head_end}:{tail_start}"
    before = [
        f"Output archived exactly: {', '.join(facts)}. Shown: {shown}.",
        *([caveat] if caveat else []),
    ]
    gap = f"… {omitted} omitted …"
    # Search first: it answers most questions in one short call, where reading
    # the omitted part page by page brings the whole output back into context.
    after = [
        f"Search every line: {recall} {GREP_EXAMPLE} "
        "(add --context=N for N lines around each match, --ignore-case to ignore case)",
        f"Read the omitted part{_read_cost(tail_start - head_end, page_chars)}: {read_more}",
        f"Run these commands as written{_as_written_note(recall, shell)}. "
        f"Each call prints at most {page_chars:,} characters and says how to continue.",
    ]
    if numbered:
        return content[:head_end] + " ".join(f"{MARK} {note}" for note in [*before, gap, *after])
    parts = [f"{MARK} {note}\n" for note in before]
    head = content[:head_end]
    if head:
        parts.append(head if head.endswith("\n") else head + "\n")
    parts.append(f"{MARK} {gap}\n")
    tail = content[tail_start:]
    if tail:
        parts.append(tail if tail.endswith("\n") else tail + "\n")
    parts.append("\n".join(f"{MARK} {note}" for note in after))
    return "".join(parts)


def citation_is_shorter(content: str, citation_for: Callable[[str], str], id_chars: int) -> bool:
    """Return whether the citation of ``content`` is shorter than ``content``.

    ``citation_for`` renders the citation for an observation ID. It is
    measured before archiving, with a placeholder ID of the archive's fixed
    width ``id_chars``, so an output the citation would not shorten is never
    archived.
    """
    return len(citation_for("0" * id_chars)) < len(content)


def _read_cost(omitted_chars: int, page_chars: int) -> str:
    """State what reading an omitted part takes when one call cannot print it.

    Agents can weigh a read against a search only when they see its cost;
    some live agents that read such parts page by page instead of searching
    them miscounted line numbers or misread the rows they needed. Each call
    prints at most ``page_chars`` of the output, so the count is a bound.
    """
    if omitted_chars <= page_chars or page_chars <= 0:
        return ""
    calls = -(-omitted_chars // page_chars)
    return f" ({omitted_chars:,} characters, at least {calls} calls)"


def _as_written_note(recall: str, shell: Shell) -> str:
    """Name the rewrite agents make to a plain PowerShell command, if any.

    Agents habitually add the call operator and quotes to a program path in
    PowerShell. Neither is needed for a path rendered without them, and
    command policies that allow the plain form (Codex execpolicy, Claude
    permission rules) do not match the rewritten one.
    """
    if shell == "powershell" and not recall.startswith("& "):
        return ", without adding & or quotes"
    return ""


def excerpt_bounds(
    content: str, head_chars: int, tail_chars: int, *, one_run: bool = False
) -> tuple[int, int]:
    """Return ``(head_end, tail_start)`` of the exact excerpt a citation shows.

    Each side takes as many whole lines as fit in its budget; a side whose
    first line alone is longer takes that many characters of it instead. The
    two sides never overlap. With ``one_run`` the excerpt is the whole lines
    from the top that fit in both budgets together, and no part of a line, as
    a host that numbers the lines it shows needs (see :func:`host_citation`).
    """
    if one_run:
        return _whole_lines_forward(content, head_chars + tail_chars), len(content)
    head_end = _whole_lines_forward(content, head_chars)
    if head_end == 0:
        head_end = min(head_chars, len(content))
    tail_start = _whole_lines_backward(content, tail_chars, floor=head_end)
    if tail_start == len(content) and tail_chars:
        tail_start = max(head_end, len(content) - tail_chars)
    return head_end, max(head_end, tail_start)


def add_search_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the line-oriented recall options shared by every recall command."""
    parser.add_argument(
        "--grep",
        metavar="TEXT",
        type=_search_text,
        help="print the 1-based numbers and text of lines containing TEXT (literal)",
    )
    parser.add_argument(
        "--ignore-case", action="store_true", help="match --grep without regard to case"
    )
    parser.add_argument(
        "--context",
        metavar="N",
        type=int,
        default=0,
        help="with --grep, also print N lines before and after each match",
    )
    parser.add_argument(
        "--lines",
        metavar="FIRST:LAST",
        help="print lines FIRST..LAST exactly (1-based, inclusive; LAST may pass the end)",
    )


def _search_text(text: str) -> str:
    """Undo Git Bash's rewriting of a search text that starts with ``/``.

    MSYS shells (Git Bash, where Claude Code runs its Bash tool on Windows)
    hand a word that looks like an absolute POSIX path to a native program as
    a Windows path under the MSYS root, so ``--grep=/api/v1/users`` arrives
    as ``--grep=C:/Program Files/Git/api/v1/users``. Removing the root again
    is safe even for a text typed that way: every line that contains it also
    contains the rest, so the search can only gain matches. Other MSYS mounts
    (``/c/...``, ``/tmp``) are left alone; undoing them could lose matches.
    """
    # Only a text that starts with a drive or share can start with the root;
    # an ordinary search is spared the cygpath call.
    if not os.environ.get("MSYSTEM") or not PureWindowsPath(text).drive:
        return text
    root = _msys_root()
    if root is not None and text.startswith(root + "/"):
        return text[len(root) :]
    return text


@functools.cache
def _msys_root() -> Optional[str]:
    """Return the Windows path of the MSYS root (``C:/Program Files/Git``), or ``None``."""
    cygpath = shutil.which("cygpath")
    if cygpath is None:
        return None
    try:
        completed = subprocess.run(
            [cygpath, "-m", "/"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    return completed.stdout.strip().rstrip("/") or None


def unrecognized_arguments(extra: Sequence[str], grep: Optional[str]) -> str:
    """Explain the words a recall command did not recognise.

    An unquoted search text with spaces arrives as ``--grep=FIRST`` followed
    by the remaining words; the message then shows the text quoted as one
    argument for the shell running this process.
    """
    message = f"unrecognized arguments: {' '.join(extra)}"
    if grep is not None and extra and not any(word.startswith("-") for word in extra):
        text = " ".join([grep, *extra])
        quoted = _powershell_word(text) if current_shell() == "powershell" else _posix_word(text)
        message += f"; quote a search text that contains spaces: --grep={quoted}"
    return message


@dataclass(frozen=True)
class RecallSyntax:
    """How notes spell the call that reads a part of an archived output.

    ``lines(first, last)`` names lines ``first..last`` (1-based, inclusive)
    and ``chars(start, end)`` a half-open character range. Arguments are
    numbers, or placeholders such as ``"FIRST"`` where the agent chooses.
    """

    lines: Callable[[Any, Any], str]
    chars: Callable[[Any, Any], str]


def command_syntax(recall: str) -> RecallSyntax:
    """Spell parts as options of the recall command line ``recall``."""
    return RecallSyntax(
        lines=lambda first, last: f"{recall} --lines={first}:{last}",
        chars=lambda start, end: f"{recall} --range={start}:{end}",
    )


def answer_recall(
    service: Any,
    obs_id: str,
    args: argparse.Namespace,
    *,
    recall: str,
    whole: bool,
    first_line: int = 1,
) -> tuple[Optional[str], Optional[str]]:
    """Answer a recall command: ``(exact stdout, note for stderr or None)``.

    ``--grep`` lists matching lines; ``--lines`` and ``--range`` print that
    part; with ``whole`` and no selector the output is printed from the top.
    Lines are numbered from ``first_line`` (see :func:`serve_recall`).
    ``recall`` is the command that selects this observation, which notes
    extend to continue a read (see :func:`serve_recall`). Returns ``None``
    as the body when no selector applies.
    """
    if args.context and args.grep is None:
        raise ValueError("--context requires --grep")
    if args.ignore_case and args.grep is None:
        raise ValueError("--ignore-case requires --grep")
    selectors = [
        name
        for name, value in (
            ("--grep", args.grep),
            ("--lines", args.lines),
            ("--range", getattr(args, "char_range", None)),
        )
        if value is not None
    ]
    if len(selectors) > 1:
        raise ValueError(f"{' and '.join(selectors)} cannot be combined")
    if not selectors and not whole:
        return None, None
    char_range = getattr(args, "char_range", None)
    return serve_recall(
        service,
        obs_id,
        syntax=command_syntax(recall),
        grep=args.grep,
        lines=None if args.lines is None else parse_line_range(args.lines),
        chars=None if char_range is None else parse_char_range(char_range),
        context=args.context,
        ignore_case=args.ignore_case,
        first_line=first_line,
    )


def serve_recall(
    service: Any,
    obs_id: str,
    *,
    syntax: RecallSyntax,
    grep: Optional[str] = None,
    lines: Optional[tuple[int, Optional[int]]] = None,
    chars: Optional[tuple[int, int]] = None,
    context: int = 0,
    ignore_case: bool = False,
    recall_step: Optional[int] = None,
    first_line: int = 1,
) -> tuple[str, Optional[str]]:
    """Search or read one archived output: ``(exact text, note or None)``.

    ``grep`` lists every line containing that literal text, with ``context``
    lines around each match; ``lines`` (first, last) or ``chars`` (start,
    end) select a part, and a last line of ``None`` means the end of the
    output; with none of them the output is read from the top.
    Text and note together stay within the service's recall limit, so even a
    host that does not recognise the call as a recall never sees more than
    one page. A part that fits one page is printed whole, with no note. A
    read that does not fit stops at a line boundary and the note names, in
    ``syntax``, the call that continues it, so a long read is never refused.
    Lines are numbered from ``first_line``, in what is asked for and in what
    is printed: an output that starts at line ``first_line`` of a file keeps
    the file's numbers.
    """
    if sum(value is not None for value in (grep, lines, chars)) > 1:
        raise ValueError("search, lines and characters cannot be combined")
    if grep is None and (context or ignore_case):
        raise ValueError("context and ignore_case apply only to a search")
    if not isinstance(first_line, int) or isinstance(first_line, bool) or first_line < 1:
        raise ValueError("first_line must be a positive integer")
    offset = first_line - 1
    page_chars = service.max_recall_units
    metadata = service.metadata(obs_id)
    last_line = offset + metadata.line_count
    if lines is not None:
        first, last = lines
        if not first_line <= first <= last_line:
            # A read from past the end, or from before the start, gets the range.
            raise InvalidAction(f"line {first} is outside [{first_line}, {last_line}]")
        # A last line of None reads to the end.
        lines = (first - offset, (last_line if last is None else last) - offset)
    room = _note_room(metadata.line_count, metadata.char_count, syntax, page_chars, first_line)
    if grep is not None:
        return _search(
            service,
            obs_id,
            grep,
            context,
            ignore_case,
            syntax,
            page_chars,
            room,
            recall_step,
            offset,
        )
    page = service.recall_page(
        obs_id,
        lines=lines,
        chars=chars,
        max_units=page_chars,
        continuation_room=room,
        recall_step=recall_step,
    )
    return page.text, continuation(page, syntax, page_chars, first_line)


def continuation(
    page: RecallPage, syntax: RecallSyntax, page_chars: int, first_line: int = 1
) -> Optional[str]:
    """Describe where a paged read stopped and the call that continues it.

    Lines are numbered from ``first_line`` (see :func:`serve_recall`).
    """
    if page.complete:
        return None
    offset = first_line - 1
    if page.next_line is not None:
        printed = f"lines {page.first_line + offset}-{page.last_line + offset}"
        follow = syntax.lines(page.next_line + offset, page.requested_last_line + offset)
    else:
        printed = f"characters {page.char_start}-{page.char_end}"
        follow = syntax.chars(page.next_char, page.requested_char_end)
    whole = (
        f"{page.total_lines:,} lines"
        if first_line == 1
        else f"lines {first_line}-{page.total_lines + offset}"
    )
    return (
        f"{MARK} Printed {printed} of {whole} ({page.total_chars:,} characters); "
        f"a call prints at most {page_chars:,}. Continue with: {follow}"
    )


def parse_line_range(value: str) -> tuple[int, int]:
    """Parse ``FIRST:LAST`` (1-based, inclusive); a lone number selects one line."""
    first_text, separator, last_text = value.partition(":")
    try:
        first = int(first_text)
        last = int(last_text) if separator else first
    except ValueError as exc:
        raise ValueError("--lines must be FIRST:LAST, for example 120:160") from exc
    if first < 1 or last < first:
        raise ValueError("--lines must satisfy 1 <= FIRST <= LAST")
    return first, last


def parse_char_range(value: str) -> tuple[int, int]:
    """Parse ``START:END``, a half-open range of 0-based character offsets."""
    start_text, separator, end_text = value.partition(":")
    try:
        start, end = int(start_text), int(end_text)
    except ValueError as exc:
        raise ValueError("--range must be START:END, for example 0:4000") from exc
    if not separator or start < 0 or end < start:
        raise ValueError("--range must satisfy 0 <= START <= END")
    return start, end


def _search(
    service: Any,
    obs_id: str,
    grep: str,
    context: int,
    ignore_case: bool,
    syntax: RecallSyntax,
    page_chars: int,
    room: int,
    recall_step: Optional[int],
    offset: int,
) -> tuple[str, Optional[str]]:
    # Imported here: the service module loads the archive, which a hook call
    # that only measures an output must not pay for.
    from .formal.service import format_line_matches  # pylint: disable=import-outside-toplevel

    if not isinstance(context, int) or isinstance(context, bool) or context < 0:
        raise ValueError("--context must be a non-negative integer")
    matches = tuple(
        replace(match, line_number=match.line_number + offset) if offset else match
        for match in service.search_lines(
            obs_id, grep, ignore_case=ignore_case, context=context, recall_step=recall_step
        )
    )
    text, omitted = format_line_matches(matches, max_units=page_chars, measure=service.measure)
    if omitted and room < page_chars:
        # Only a search that leaves matches out carries a note, so only then
        # does it give up room for one.
        text, omitted = format_line_matches(
            matches, max_units=page_chars - room, measure=service.measure
        )
    if not any(match.is_match for match in matches):
        if HOST_CUT_TAG in service.metadata(obs_id).tags:
            return text, (
                f"{MARK} No line contains {grep!r} in the part of the output the host "
                "kept; the host cut the rest before it was archived, so it may be there."
            )
        return text, f"{MARK} No line contains {grep!r}."
    if omitted:
        return text, _omitted_note(omitted, syntax)
    return text, None


def _omitted_note(omitted: int, syntax: RecallSyntax) -> str:
    return (
        f"{MARK} {omitted:,} more matching line(s) not printed; search for a longer text, "
        f"or read a part with: {syntax.lines('FIRST', 'LAST')}"
    )


def _note_room(
    total_lines: int,
    total_chars: int,
    syntax: RecallSyntax,
    page_chars: int,
    first_line: int = 1,
) -> int:
    """Return the most characters a recall note can take, newline included.

    Lines are numbered from ``first_line`` (see :func:`serve_recall`).
    """
    lines, chars = max(total_lines, 1), max(total_chars, 1)

    def last_page(**resume: int) -> RecallPage:
        """A page whose numbers are all as long as this output allows."""
        return RecallPage("", "", chars, chars, lines, lines, chars, lines, **resume)

    worst = [
        last_page(next_line=lines, requested_last_line=lines),
        last_page(next_char=chars, requested_char_end=chars),
    ]
    notes = [continuation(page, syntax, page_chars, first_line) or "" for page in worst]
    notes.append(_omitted_note(lines, syntax))
    return max(len(note) for note in notes) + 1


def _simple_commands(command: str) -> Iterator[list[str]]:
    for segment in _OPERATOR.split(command):
        words = _WORD.findall(segment)
        while words and (_ASSIGNMENT.match(words[0]) or words[0] in ("exec", "command")):
            words.pop(0)
        if words:
            yield words


def _program_name(word: str) -> str:
    name = expand_short_path(_unquote(word)).replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in _PROGRAM_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _subcommand(words: Sequence[str], options_with_values: Sequence[str]) -> Optional[str]:
    index = 0
    while index < len(words):
        word = _unquote(words[index])
        if word in options_with_values:
            index += 2
            continue
        if word.startswith("-"):
            index += 1
            continue
        return word
    return None


def _unquote(word: str) -> str:
    if len(word) >= 2 and word[0] == word[-1] and word[0] in "'\"":
        return word[1:-1]
    return word


def _posix_word(word: str) -> str:
    if word and _POSIX_PLAIN.fullmatch(word):
        return word
    return "'" + word.replace("'", "'\"'\"'") + "'"


def _powershell_word(word: str) -> str:
    if word and _POWERSHELL_PLAIN.fullmatch(word):
        return word
    for quote in _POWERSHELL_QUOTES:
        word = word.replace(quote, quote * 2)
    return "'" + word + "'"


def _plain_path(text: str) -> bool:
    return bool(_POSIX_PLAIN.fullmatch(text) and _POWERSHELL_PLAIN.fullmatch(text))


def _windows_path(path: str, function_name: str) -> Optional[str]:
    """Convert an existing path with GetShortPathNameW or GetLongPathNameW.

    Returns ``None`` off Windows, for a missing path, or when the volume has
    no 8.3 names to convert between.
    """
    try:
        # pylint: disable=import-outside-toplevel
        import ctypes
        from ctypes import wintypes

        function = getattr(ctypes.windll.kernel32, function_name)  # type: ignore[attr-defined]
    except (ImportError, AttributeError, OSError):
        return None
    function.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    function.restype = wintypes.DWORD
    size = function(path, None, 0)
    while size:
        buffer = ctypes.create_unicode_buffer(size)
        length = function(path, buffer, size)
        if 0 < length < size:
            return buffer.value
        size = length  # the path changed between the calls and needs a bigger buffer
    return None


def _same_file(found: str, candidate: Path) -> bool:
    try:
        return os.path.samefile(found, candidate)
    except OSError:
        return False


def _line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _at_line_start(text: str, offset: int) -> bool:
    return offset == 0 or offset == len(text) or text[offset - 1] == "\n"


def _whole_lines_forward(text: str, budget: int) -> int:
    end = 0
    while True:
        newline = text.find("\n", end)
        if newline < 0 or newline + 1 > budget:
            return end
        end = newline + 1


def _whole_lines_backward(text: str, budget: int, *, floor: int) -> int:
    start = len(text)
    # The last line counts from just after the newline that precedes it.
    search_end = len(text) - 1 if text.endswith("\n") else len(text)
    while start > floor:
        newline = text.rfind("\n", floor, search_end)
        candidate = floor if newline < 0 else newline + 1
        if len(text) - candidate > budget:
            return start
        start = candidate
        search_end = newline
        if newline < 0:
            break
    return start


def _shown_lines(text: str, head_end: int, tail_start: int, total: int, offset: int = 0) -> str:
    """Name the lines an excerpt shows, numbered from ``offset + 1``."""
    ranges = []
    if head_end:
        ranges.append((offset + 1, offset + _line_of(text, head_end - 1)))
    if tail_start < len(text):
        ranges.append((offset + _line_of(text, tail_start), offset + total))
    if not ranges:
        return "nothing"
    rendered = [f"{a}-{b}" if b > a else f"{a}" for a, b in ranges]
    noun = "lines" if len(ranges) > 1 or ranges[0][1] > ranges[0][0] else "line"
    return f"{noun} {' and '.join(rendered)}"


__all__ = [
    "GREP_EXAMPLE",
    "HOST_CUT_TAG",
    "MARK",
    "RecallSyntax",
    "Shell",
    "add_search_arguments",
    "answer_recall",
    "citation_is_shorter",
    "command_syntax",
    "continuation",
    "current_shell",
    "entry_point_argv",
    "excerpt_bounds",
    "expand_short_path",
    "host_citation",
    "host_shell",
    "is_recall_command",
    "parse_char_range",
    "parse_line_range",
    "portable_path",
    "render_command",
    "serve_recall",
    "unrecognized_arguments",
]

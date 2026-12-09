"""PostToolUse replacement contracts for Claude Code and Codex."""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from onecomp.compaction import recovery
from onecomp.compaction.adapters.hooks import (
    hook_main,
    parse_hook_options,
    process_post_tool_use,
    recall_main,
    recall_page_chars,
)
from onecomp.compaction.cli import main as cli_main
from onecomp.compaction.config import CompactionConfig
from onecomp.compaction.formal import SQLiteObservationArchive, format_citation, format_metadata
from onecomp.compaction.formal.ids import MAX_HANDLE_HEX_CHARS
from onecomp.compaction.recovery import (
    GREP_EXAMPLE,
    MARK,
    entry_point_argv,
    excerpt_bounds,
    host_shell,
    is_recall_command,
    portable_path,
    render_command,
)
from tests.onecomp.fixtures.file_modes import requires_posix_modes

INLINE = CompactionConfig.inline_max_chars


def _log(lines: int, marker_line: int = 0, marker: str = "") -> str:
    rows = [
        f"2026-12-06 10:{n // 60:02d}:{n % 60:02d} INFO order {n} ok" for n in range(1, lines + 1)
    ]
    if marker_line:
        rows[marker_line - 1] = marker
    return "\n".join(rows) + "\n"


def _recall_argv(citation: str) -> list[str]:
    """Return the recall command a citation names, without its appended option."""
    line = next(line for line in citation.splitlines() if "Search every line:" in line)
    command = line.split(": ", 1)[1].split(f" {GREP_EXAMPLE}", 1)[0]
    return shlex.split(command)


def _claude_payload(session: str, stdout: str, **response) -> dict:
    return {
        "session_id": session,
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "cat app.log"},
        "tool_response": {
            "stdout": stdout,
            "stderr": "",
            "interrupted": False,
            "isImage": False,
            **response,
        },
        "tool_use_id": f"toolu_{session}",
    }


def test_claude_hook_replaces_long_output_with_an_exact_excerpt(tmp_path):
    body = _log(400, 157, "2026-12-06 10:02:37 ERROR payment gateway timed out id=JP-7781-QX")
    payload = _claude_payload("claude-session", body)
    out = process_post_tool_use(payload, platform="claude", hook_root=tmp_path)
    replacement = out["hookSpecificOutput"]["updatedToolOutput"]
    assert set(replacement) == set(payload["tool_response"])
    citation = replacement["stdout"]
    assert len(citation) < len(body) // 5
    lines = body.splitlines(keepends=True)
    # The excerpt is copied, not escaped or reflowed: whole first and last lines.
    assert citation.splitlines(keepends=True)[1] == lines[0]
    assert lines[-1] in citation
    assert "&quot;" not in citation
    assert "<observation_ref" not in citation
    first_omitted = re.search(r"lines (\d+)-400 omitted|lines (\d+)-(\d+) omitted", citation)
    assert first_omitted
    # Claude Code shows no status for a successful call; neither does ARC.
    assert "exit" not in citation.splitlines()[0]
    # Searching comes first: reading page by page brings the output back, so a
    # read longer than one page says what it takes.
    offers = [line.split(":", 1)[0] for line in citation.splitlines()[-3:-1]]
    head_end, tail_start = excerpt_bounds(
        body, CompactionConfig.citation_head_chars, CompactionConfig.citation_tail_chars
    )
    omitted = tail_start - head_end
    assert offers == [
        "[onecomp ARC] Search every line",
        f"[onecomp ARC] Read the omitted part ({omitted:,} characters, "
        f"at least {-(-omitted // INLINE)} calls)",
    ]
    assert omitted > INLINE
    archive_path = next(tmp_path.glob("*.sqlite3"))
    with SQLiteObservationArchive(archive_path) as restored:
        assert restored.get(restored.known_ids()[0]).full_content == body


def test_outputs_up_to_the_inline_threshold_pass_through_unarchived(tmp_path):
    bounded = _log(10_000)[: INLINE - 1]  # e.g. `head -n 120` of a log
    payload = _claude_payload("bounded", bounded)
    assert process_post_tool_use(payload, platform="claude", hook_root=tmp_path) == {}
    assert not list(tmp_path.glob("*.sqlite3"))


def test_codex_hook_uses_documented_result_replacement_and_is_idempotent(tmp_path):
    payload = {
        "session_id": "codex-session",
        "turn_id": "turn-1",
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "rg needle ."},
        "tool_response": "CODEX-NEEDLE\n" + _log(500),
        "tool_use_id": "call_1",
    }
    first = process_post_tool_use(payload, platform="codex", hook_root=tmp_path)
    second = process_post_tool_use(payload, platform="codex", hook_root=tmp_path)
    assert first["decision"] == "block"
    assert first["reason"].startswith(f"{MARK} Output archived exactly")
    assert "CODEX-NEEDLE" in first["reason"]
    # Recovery names this installation's program by absolute path, as the
    # installer's permission rules do, never through PATH.
    launcher = entry_point_argv(
        "onecomp-arc-recall", "onecomp.compaction.adapters.hooks", "recall", use_path=False
    )
    assert render_command(launcher, host_shell("codex")) in first["reason"]
    assert GREP_EXAMPLE in first["reason"]
    # Codex runs commands with PowerShell on Windows and a POSIX shell elsewhere.
    powershell = host_shell("codex") == "powershell"
    assert ("without adding & or quotes" in first["reason"]) is powershell
    assert second == first
    with SQLiteObservationArchive(next(tmp_path.glob("*.sqlite3"))) as archive:
        assert archive.n_records == 1


@pytest.mark.parametrize(
    ("recall", "shell", "warned"),
    [
        ("C:/venv/Scripts/onecomp-arc-recall.exe --obs-id=x", "powershell", True),
        ("& 'C:/my venv/Scripts/onecomp-arc-recall.exe' --obs-id=x", "powershell", False),
        ("/venv/bin/onecomp-arc-recall --obs-id=x", "posix", False),
    ],
)
def test_only_a_plain_powershell_recall_warns_against_adding_the_call_operator(
    recall, shell, warned
):
    # Agents tend to rewrite a plain PowerShell command as "& '...'", which the
    # host's command policy no longer matches.
    citation = recovery.host_citation(
        _log(500),
        recall=recall,
        head_chars=CompactionConfig.citation_head_chars,
        tail_chars=CompactionConfig.citation_tail_chars,
        page_chars=INLINE,
        shell=shell,
    )
    assert ("without adding & or quotes" in citation) is warned


def test_codex_citation_says_the_exit_status_is_unknown(tmp_path):
    payload = {
        "session_id": "codex-status",
        "tool_name": "Bash",
        "tool_input": {"command": "pytest"},
        "tool_response": "F" * (INLINE + 1000),
        "tool_use_id": "call_status",
    }
    reason = process_post_tool_use(payload, platform="codex", hook_root=tmp_path)["reason"]
    assert "exit status unknown" in reason.splitlines()[0]
    # The archive says the same wherever the output is cited or listed.
    with SQLiteObservationArchive(next(tmp_path.glob("*.sqlite3")), read_only=True) as archive:
        record = archive.get(archive.catalog_page().items[0].obs_id)
        metadata = archive.catalog_page().items[0]
    assert 'returncode="unknown"' in format_citation(record)
    assert 'returncode="unknown"' in format_metadata(metadata)


def test_a_tool_that_runs_no_command_gets_no_exit_status(tmp_path):
    payload = {
        "session_id": "opencode-read",
        "tool_name": "read",
        "tool_input": {"filePath": "app.log"},
        "tool_response": _log(400),
        "tool_use_id": "call_read",
    }
    reason = process_post_tool_use(payload, platform="opencode", hook_root=tmp_path)["replacement"]
    assert "exit" not in reason.splitlines()[0]
    with SQLiteObservationArchive(next(tmp_path.glob("*.sqlite3")), read_only=True) as archive:
        assert 'returncode="0"' in format_metadata(archive.catalog_page().items[0])


def test_an_output_codex_cut_is_never_presented_as_complete(tmp_path, capsys):
    # Codex cuts outputs above its tool_output_token_limit before hooks run,
    # in this format (codex-cli 0.142). The dropped middle is unrecoverable,
    # so a search that misses must not read as "the output has no such line".
    kept = _log(300)
    cut = (
        "Warning: truncated output (original token count: 39076)\n"
        "Total output lines: 4018\n\n" + kept + "…29076 tokens truncated…\n" + kept
    )
    payload = {
        "session_id": "codex-cut",
        "tool_name": "Bash",
        "tool_input": {"command": "git show HEAD:src/click/core.py"},
        "tool_response": cut,
        "tool_use_id": "call_cut",
    }
    reason = process_post_tool_use(payload, platform="codex", hook_root=tmp_path)["reason"]
    assert reason.splitlines()[1] == (
        f"{MARK} Codex cut this output before ARC received it (originally 39,076 tokens; "
        "29,076 tokens dropped): the archive and its searches cover only what Codex kept. "
        "For the dropped part, run a narrower command."
    )
    arguments = _recall_argv(reason)[len(_launcher()) :]
    recall_main([*arguments, "--grep=def invoke"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "in the part of the output the host kept" in captured.err

    whole = process_post_tool_use(
        {**payload, "tool_use_id": "call_whole", "tool_response": kept + kept},
        platform="codex",
        hook_root=tmp_path,
    )["reason"]
    assert "Codex cut" not in whole
    arguments = _recall_argv(whole)[len(_launcher()) :]
    recall_main([*arguments, "--grep=def invoke"])
    assert capsys.readouterr().err.strip() == f"{MARK} No line contains 'def invoke'."


def test_claude_citation_keeps_the_hosts_exit_interpretation(tmp_path):
    payload = _claude_payload(
        "interpreted", _log(400), returnCodeInterpretation="No matches found"
    )
    out = process_post_tool_use(payload, platform="claude", hook_root=tmp_path)
    header = out["hookSpecificOutput"]["updatedToolOutput"]["stdout"].splitlines()[0]
    assert "host note: No matches found" in header


def test_hook_passes_through_short_and_recall_outputs(tmp_path):
    short = {
        "session_id": "s",
        "tool_name": "Bash",
        "tool_input": {"command": "echo ok"},
        "tool_response": "ok",
    }
    assert process_post_tool_use(short, platform="codex", hook_root=tmp_path) == {}
    for command in (
        "onecomp-arc-recall --session-id=s --obs-id=deadbeef",
        "& 'C:/a b/onecomp-arc-recall.exe' --session-id=s --obs-id=deadbeef --grep=x",
        "python -m onecomp.compaction.adapters.hooks recall --obs-id deadbeef",
    ):
        recall = {**short, "tool_input": {"command": command}, "tool_response": "z" * 50_000}
        assert process_post_tool_use(recall, platform="codex", hook_root=tmp_path) == {}
    assert not list(tmp_path.glob("*.sqlite3"))


@pytest.mark.parametrize(
    "command,expected",
    [
        ("onecomp-arc-recall --obs-id=1", True),
        ("cd repo && onecomp-arc-recall --obs-id=1 | head", True),
        ("FOO=1 /opt/venv/bin/onecomp-arc-recall --obs-id=1", True),
        ("onecomp-arc --config=c.json recall abcd --lines=1:9", True),
        ("C:/py/python.exe -m onecomp.compaction.cli --config x recall ab", True),
        # Mentioning a recall is not running one: such outputs are archived.
        ("grep -n onecomp-arc-recall notes.md", False),
        ("onecomp-arc run -- grep recall big.log", False),
        ("pytest -m onecomp.compaction.adapters.hooks recall", False),
        ("python -m onecomp.compaction.adapters.hooks hook --platform claude", False),
    ],
)
def test_recall_detection_reads_programs_not_substrings(command, expected):
    assert is_recall_command(command) is expected


def test_hook_archives_long_output_when_host_command_is_empty(tmp_path):
    payload = {
        "session_id": "empty-command",
        "tool_name": "Bash",
        "tool_input": {"command": "   "},
        "tool_response": "x\n" * INLINE,
    }
    result = process_post_tool_use(payload, platform="claude", hook_root=tmp_path)
    assert "updatedToolOutput" in result["hookSpecificOutput"]
    with SQLiteObservationArchive(next(tmp_path.glob("*.sqlite3"))) as archive:
        assert archive.n_records == 1
        assert archive.get(archive.known_ids()[0]).cmd_signature.startswith("Bash(")


def test_output_the_citation_would_not_shorten_is_never_archived(tmp_path):
    payload = _claude_payload("not-shorter", "a\n" * 600)
    result = process_post_tool_use(
        payload,
        platform="claude",
        hook_root=tmp_path,
        inline_max_chars=0,
        citation_head_chars=500,
        citation_tail_chars=500,
    )
    assert result == {}
    assert not list(tmp_path.glob("*.sqlite3"))


def test_hook_command_rejects_invalid_options_and_still_fails_open(tmp_path, capsys):
    for options, reason in (
        (["--inline-max-chars", "-5"], "inline_max_chars must be a non-negative integer"),
        (["--no-such-option"], "unrecognized arguments: --no-such-option"),
    ):
        # Claude Code shows the stderr of a hook that exits with status 2 to
        # the model, so an invalid option still ends in an empty result.
        hook_main(["--platform", "claude", f"--hook-root={tmp_path}", *options])
        captured = capsys.readouterr()
        assert captured.out == "{}\n"
        assert reason in captured.err
    assert not list(tmp_path.glob("*.sqlite3"))

    with pytest.raises(SystemExit) as exited:
        hook_main(["--help"])
    assert exited.value.code == 0
    # 1.5.0's name for the threshold is accepted but no longer offered.
    assert "--result-max-chars" not in capsys.readouterr().out
    options = parse_hook_options(["--platform", "codex", "--result-max-chars", "500"])
    assert options.inline_max_chars == 500


def test_hook_rejects_non_json_values_before_replacing_output(tmp_path):
    payload = {
        "session_id": "non-json",
        "tool_name": "ThirdParty",
        "tool_input": {},
        "tool_response": {"value": float("nan"), "padding": "x" * (INLINE + 1)},
    }

    with pytest.raises(ValueError, match="JSON-serializable"):
        process_post_tool_use(payload, platform="codex", hook_root=tmp_path)

    assert not list(tmp_path.glob("*.sqlite3"))


def test_hook_rejects_malformed_unicode_in_identity_and_body(tmp_path):
    with pytest.raises(ValueError, match="valid Unicode"):
        process_post_tool_use(
            {
                "session_id": "bad\ud800",
                "tool_name": "Read",
                "tool_response": "x" * (INLINE + 1),
            },
            platform="codex",
            hook_root=tmp_path,
        )

    with pytest.raises(ValueError, match="valid Unicode"):
        process_post_tool_use(
            {
                "session_id": "session",
                "tool_name": "Read",
                "tool_response": "bad\ud800" + "x" * INLINE,
            },
            platform="codex",
            hook_root=tmp_path,
        )

    assert not list(tmp_path.glob("*.sqlite3"))


def test_identity_too_long_for_the_archive_is_refused_with_nothing_recorded(tmp_path, capsys):
    payload = {**_claude_payload("long-id", _log(300)), "tool_use_id": "t" * 70_000}

    with pytest.raises(ValueError, match="extra and tags must fit"):
        process_post_tool_use(payload, platform="claude", hook_root=tmp_path)

    cli_main(["status", "--hook-root", str(tmp_path)])
    sessions = json.loads(capsys.readouterr().out)["sessions"]
    assert all(session.get("outputs", 0) == 0 for session in sessions)


@requires_posix_modes
def test_hook_does_not_change_existing_root_permissions(tmp_path):
    root = tmp_path / "shared"
    root.mkdir()
    root.chmod(0o755)
    payload = {
        "session_id": "permission-session",
        "tool_name": "Bash",
        "tool_input": {"command": "cat large.log"},
        "tool_response": _log(500),
        "tool_use_id": "permission-call",
    }

    process_post_tool_use(payload, platform="codex", hook_root=root)

    assert root.stat().st_mode & 0o777 == 0o755


def test_recall_cli_does_not_create_an_archive_for_an_unknown_session(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("ONECOMP_ARC_HOOK_ROOT", str(tmp_path))
    with pytest.raises(SystemExit) as raised:
        recall_main(["--session-id", "missing", "--obs-id", "deadbeef"])
    assert raised.value.code == 2
    assert "does not exist" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.sqlite3"))


def test_recall_cli_takes_every_handle_an_archive_can_mint_and_no_longer(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("ONECOMP_ARC_HOOK_ROOT", str(tmp_path))
    for obs_id, refusal in (
        ("a" * MAX_HANDLE_HEX_CHARS, "does not exist"),
        ("a" * (MAX_HANDLE_HEX_CHARS + 1), f"4-{MAX_HANDLE_HEX_CHARS} hexadecimal"),
    ):
        with pytest.raises(SystemExit):
            recall_main(["--session-id", "missing", "--obs-id", obs_id])
        assert refusal in capsys.readouterr().err


def test_status_reports_what_each_session_archived_newest_first(tmp_path, capsys):
    older = _log(300)
    process_post_tool_use(_claude_payload("older", older), platform="claude", hook_root=tmp_path)
    (older_archive,) = tmp_path.glob("*.sqlite3")
    newer = _log(500)
    for index, body in enumerate((newer, newer[:-1])):
        payload = {**_claude_payload("newer", body), "tool_use_id": f"toolu_{index}"}
        process_post_tool_use(payload, platform="claude", hook_root=tmp_path)
    os.utime(older_archive, (0, 0))

    cli_main(["status", "--hook-root", str(tmp_path)])
    sessions = json.loads(capsys.readouterr().out)["sessions"]
    assert [(s["outputs"], s["archived_chars"]) for s in sessions] == [
        (2, 2 * len(newer) - 1),
        (1, len(older)),
    ]
    assert sessions[1]["archive"] == str(older_archive.resolve())


def test_status_lists_an_unreadable_archive_with_its_error(tmp_path, capsys):
    process_post_tool_use(
        _claude_payload("kept", _log(300)), platform="claude", hook_root=tmp_path
    )
    (tmp_path / "foreign.sqlite3").write_text("not a database\n" * 100, encoding="utf-8")
    (tmp_path / "killed.sqlite3").write_bytes(b"")  # left by a hook killed while creating it

    cli_main(["status", "--hooks", "--hook-root", str(tmp_path)])
    sessions = {
        session["archive"].rsplit(os.sep, 1)[-1]: session
        for session in json.loads(capsys.readouterr().out)["sessions"]
    }
    assert sorted(sessions["foreign.sqlite3"]) == ["archive", "error", "modified"]
    assert "DatabaseError" in sessions["foreign.sqlite3"]["error"]
    assert "error" in sessions["killed.sqlite3"]
    (readable,) = [
        s for name, s in sessions.items() if name not in ("foreign.sqlite3", "killed.sqlite3")
    ]
    assert readable["outputs"] == 1


def test_recall_cli_uses_read_only_archive_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ONECOMP_ARC_HOOK_ROOT", str(tmp_path))
    payload = {
        "session_id": "sandboxed-recall",
        "tool_name": "Bash",
        "tool_input": {"command": "cat large.log"},
        "tool_response": "READ-ONLY-NEEDLE\n" + _log(300),
        "tool_use_id": "call-1",
    }
    reason = process_post_tool_use(payload, platform="codex", hook_root=tmp_path)["reason"]
    arguments = _recall_argv(reason)[len(_launcher()) :]

    def reject_chmod(*_args, **_kwargs):
        raise OSError(30, "read-only file system")

    monkeypatch.setattr("onecomp.compaction.formal.archive.os.chmod", reject_chmod)
    recall_main([*arguments, "--lines=1:2"])
    assert capsys.readouterr().out == payload["tool_response"].split("\n", 2)[0] + "\n" + (
        payload["tool_response"].split("\n", 2)[1] + "\n"
    )


def _launcher() -> list[str]:
    return entry_point_argv(
        "onecomp-arc-recall", "onecomp.compaction.adapters.hooks", "recall", use_path=False
    )


def test_citation_commands_read_back_exactly_and_page_long_reads(tmp_path, capsys):
    body = "".join(f"row {number} " + "·" * 40 + "\n" for number in range(1, 600))
    body += "NEEDLE at the end\r\nlast line ends with a lone CR\r"
    payload = _claude_payload("round-trip", body)
    page = 2_000
    out = process_post_tool_use(
        payload, platform="claude", hook_root=tmp_path, max_recall_units=page
    )
    citation = out["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
    arguments = _recall_argv(citation)[len(_launcher()) :]
    # Settings that differ from the recall defaults travel with the command,
    # and the id comes last, where models append --grep or --lines.
    assert any(word.startswith("--hook-root=") for word in arguments)
    assert f"--max-recall-units={page}" in arguments
    assert arguments[-1].startswith("--obs-id=")
    assert arguments[-2] == "--session-id=round-trip"

    recall_main([*arguments, "--grep=NEEDLE", "--context=1"])
    captured = capsys.readouterr()
    assert captured.out == (
        f"599-row 599 {'·' * 40}\n600:NEEDLE at the end\n601-last line ends with a lone CR\r\n"
    )
    recall_main([*arguments, "--lines=601:9999"])
    assert capsys.readouterr().out == "last line ends with a lone CR\r"

    # Follow the continuation notes from the top: the pages concatenate to
    # the archived output, and no call prints more than one page.
    pieces, extra = [], []
    while True:
        recall_main([*arguments, *extra])
        captured = capsys.readouterr()
        assert len(captured.out) + len(captured.err) <= page
        pieces.append(captured.out)
        if not captured.err:
            break
        follow = captured.err.strip().rsplit("Continue with: ", 1)[1]
        extra = [shlex.split(follow)[-1]]
    assert "".join(pieces) == body
    assert len(pieces) > 2

    recall_main([*arguments, "--range=10:999999999"])
    captured = capsys.readouterr()
    assert body[10:].startswith(captured.out)


def _offer(citation: str, label: str) -> list[str]:
    """Return the arguments of the recall a citation offers under ``label``."""
    line = next(line for line in citation.splitlines() if f"{label}:" in line)
    return shlex.split(line.split(f"{label}: ", 1)[1])[len(_launcher()) :]


def test_an_omitted_part_that_fits_one_page_reads_in_one_call(tmp_path, capsys):
    # Live Codex runs bounded their reads of a source file to 220 lines and
    # landed just over the threshold; the part a citation omits then fits one
    # page whole, and holding back room for a continuation note it does not
    # need would split it into a second call for its last few lines.
    body = "".join(f"{n:04d} " + "x" * 34 + "\n" for n in range(1, 210))
    assert INLINE < len(body) < INLINE + 400
    out = process_post_tool_use(
        _claude_payload("edge", body), platform="claude", hook_root=tmp_path
    )
    citation = out["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
    recall_main(_offer(citation, "Read the omitted part"))
    captured = capsys.readouterr()
    assert captured.err == ""
    omitted = re.search(r"lines (\d+)-(\d+) omitted", citation)
    first, last = int(omitted.group(1)), int(omitted.group(2))
    assert captured.out == "".join(body.splitlines(keepends=True)[first - 1 : last])
    assert INLINE - 100 < len(captured.out) <= INLINE


def test_a_search_whose_matches_fit_one_call_prints_them_all(tmp_path, capsys):
    page = 1_000
    body = "".join(
        f"{n:04d} {'MATCH' if 10 <= n < 33 else 'other'} " + "x" * 28 + "\n" for n in range(1, 101)
    )
    out = process_post_tool_use(
        _claude_payload("search-edge", body),
        platform="claude",
        hook_root=tmp_path,
        inline_max_chars=page,
        max_recall_units=page,
    )
    citation = out["hookSpecificOutput"]["updatedToolOutput"]["stdout"]
    recall_main([*_recall_argv(citation)[len(_launcher()) :], "--grep=MATCH"])
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.count(":") == 23
    assert page - 100 < len(captured.out) <= page

    # Matches that do not fit still leave room for the note naming the rest.
    recall_main([*_recall_argv(citation)[len(_launcher()) :], "--grep=x"])
    captured = capsys.readouterr()
    assert "more matching line(s) not printed" in captured.err
    assert len(captured.out) + len(captured.err) <= page


def test_recall_reports_no_match_and_accepts_text_starting_with_a_dash(tmp_path, capsys):
    body = _log(400, 200, "-- separator line --")
    out = process_post_tool_use(
        _claude_payload("dash", body), platform="claude", hook_root=tmp_path
    )
    arguments = _recall_argv(out["hookSpecificOutput"]["updatedToolOutput"]["stdout"])
    arguments = arguments[len(_launcher()) :]
    recall_main([*arguments, "--grep=-- separator"])
    assert capsys.readouterr().out == "200:-- separator line --\n"
    recall_main([*arguments, "--grep=absent", "--ignore-case"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "No line contains 'absent'" in captured.err

    # The search example is one argument; an unquoted text with spaces splits,
    # and the error shows the quoted form instead of a bare usage message.
    assert shlex.split(GREP_EXAMPLE) == ["--grep=TEXT"]
    with pytest.raises(SystemExit) as exited:
        recall_main([*arguments, "--grep=separator", "line"])
    assert exited.value.code == 2
    assert "--grep='separator line'" in capsys.readouterr().err


def test_recall_finds_a_path_that_git_bash_rewrote(tmp_path, monkeypatch, capsys):
    body = _log(400, 200, "GET /api/v1/users 200")
    out = process_post_tool_use(
        _claude_payload("msys", body), platform="claude", hook_root=tmp_path
    )
    arguments = _recall_argv(out["hookSpecificOutput"]["updatedToolOutput"]["stdout"])
    arguments = arguments[len(_launcher()) :]
    # Git Bash hands "--grep=/api/v1/users" to a native program like this.
    rewritten = "C:/Program Files/Git/api/v1/users"
    monkeypatch.setenv("MSYSTEM", "MINGW64")
    monkeypatch.setattr(recovery, "_msys_root", lambda: "C:/Program Files/Git")
    for search in ([f"--grep={rewritten}"], ["--grep", rewritten]):
        recall_main([*arguments, *search])
        assert capsys.readouterr().out == "200:GET /api/v1/users 200\n"
    # Outside an MSYS shell nothing rewrote the text, so it is searched as given.
    monkeypatch.delenv("MSYSTEM")
    recall_main([*arguments, f"--grep={rewritten}"])
    assert "No line contains" in capsys.readouterr().err


def test_recall_notes_reach_the_host_as_utf8_lines(tmp_path):
    out = process_post_tool_use(
        _claude_payload("notes", _log(400)), platform="claude", hook_root=tmp_path
    )
    arguments = _recall_argv(out["hookSpecificOutput"]["updatedToolOutput"]["stdout"])
    # Without these, Python writes stderr in the locale code page (cp932 on
    # Japanese Windows) with CRLF line ends.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    missing_text = "\u5b58\u5728\u3057\u306a\u3044"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "onecomp.compaction.adapters.hooks",
            "recall",
            *arguments[len(_launcher()) :],
            f"--grep={missing_text}",
        ],
        capture_output=True,
        env=env,
        check=True,
    )
    assert completed.stderr == f"{MARK} No line contains '{missing_text}'.\n".encode("utf-8")


def test_recall_output_is_never_archived_again_even_when_not_recognised(tmp_path, capsys):
    body = _log(2_000)
    out = process_post_tool_use(
        _claude_payload("again", body), platform="claude", hook_root=tmp_path
    )
    arguments = _recall_argv(out["hookSpecificOutput"]["updatedToolOutput"]["stdout"])
    recall_main(arguments[len(_launcher()) :])
    captured = capsys.readouterr()
    # Wrapped in another shell, the command is not recognised as a recall,
    # but one page and its note still fit under the inline threshold.
    wrapped = _claude_payload("again", captured.out + captured.err)
    wrapped["tool_input"] = {"command": "bash -lc 'recall wrapped'"}
    wrapped["tool_use_id"] = "toolu_wrapped"
    assert recall_page_chars(INLINE) == INLINE
    assert process_post_tool_use(wrapped, platform="claude", hook_root=tmp_path) == {}


@pytest.mark.parametrize(
    "field",
    [{"isImage": True}, {"persistedOutputPath": "/tmp/out.txt"}, {"structuredContent": [1]}],
)
def test_claude_results_rendered_from_other_fields_pass_through(tmp_path, field):
    payload = {
        "session_id": "claude-non-text",
        "tool_name": "Bash",
        "tool_input": {"command": "render"},
        "tool_response": {"stdout": "z" * (INLINE + 1), "stderr": "", **field},
        "tool_use_id": "toolu_non_text",
    }
    assert process_post_tool_use(payload, platform="claude", hook_root=tmp_path) == {}
    assert not list(tmp_path.glob("*.sqlite3"))


def test_powershell_quoting_neutralises_every_special_character():
    words = ["C:/a b/x.exe", "--session-id=-abc", "it's", "\u2018q\u2019", "@x", "a,b", "$HOME"]
    rendered = render_command(words, "powershell")
    assert rendered == (
        "& 'C:/a b/x.exe' --session-id=-abc 'it''s' '\u2018\u2018q\u2019\u2019' '@x' 'a,b' '$HOME'"
    )
    assert host_shell("claude", "PowerShell") == "powershell"
    assert host_shell("claude", "Bash") == "posix"


def test_a_recall_named_by_its_8_3_path_is_still_a_recall(monkeypatch):
    long_paths = {
        "C:/ARCENV~1/Scripts/ONECOM~2.EXE": "C:/arc env/Scripts/onecomp-arc-recall.exe",
        "C:/ARCENV~1/Scripts/ONECOM~1.EXE": "C:/arc env/Scripts/onecomp-arc-hook.exe",
    }
    monkeypatch.setattr(recovery, "expand_short_path", lambda path: long_paths.get(path, path))
    assert is_recall_command("C:/ARCENV~1/Scripts/ONECOM~2.EXE --obs-id=0123abcd --grep='x'")
    assert not is_recall_command("C:/ARCENV~1/Scripts/ONECOM~1.EXE --platform claude")


@pytest.mark.skipif(os.name != "nt", reason="8.3 paths exist only on Windows")
def test_a_program_under_a_path_with_spaces_keeps_its_own_name(tmp_path):
    program = tmp_path / "arc env" / "Scripts" / "onecomp-arc-recall.exe"
    program.parent.mkdir(parents=True)
    program.write_bytes(b"")
    rendered = portable_path(program)
    if " " in rendered:
        pytest.skip("this volume keeps no 8.3 names")
    assert rendered.endswith("/Scripts/onecomp-arc-recall.exe")
    assert is_recall_command(f"{rendered} --obs-id=0123abcd --grep='x'")
    # An 8.3 path to the program, as an earlier version wrote, expands back.
    whole = recovery._windows_path(  # pylint: disable=protected-access
        str(program), "GetShortPathNameW"
    )
    assert "~" in whole
    assert os.path.samefile(recovery.expand_short_path(whole), program)
    assert is_recall_command(f"{Path(whole).as_posix()} --obs-id=0123abcd --grep='x'")


def test_a_short_result_passes_through_without_loading_the_archive():
    code = """
import sys
from onecomp.compaction.adapters.hooks import process_post_tool_use
payload = {
    "session_id": "s",
    "tool_name": "Bash",
    "tool_input": {"command": "ls"},
    "tool_response": {"stdout": "a", "stderr": ""},
}
result = process_post_tool_use(payload, platform="claude")
heavy = ("onecomp.compaction.runner", "onecomp.compaction.formal.archive")
print(result, [name for name in heavy if name in sys.modules])
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "{} []"


def _read_payload(session: str, file_lines: list[str], start: int, count: int) -> dict:
    content = "\n".join(file_lines[start - 1 : start - 1 + count])
    return {
        "session_id": session,
        "tool_name": "Read",
        "tool_input": {"file_path": "/repo/app.py", "offset": start, "limit": count},
        "tool_response": {
            "type": "text",
            "file": {
                "filePath": "/repo/app.py",
                "content": content,
                "numLines": count,
                "startLine": start,
                "totalLines": len(file_lines),
            },
        },
        "tool_use_id": f"toolu_{session}",
    }


def _note_command(citation: str, label: str) -> list[str]:
    """Return the arguments of the recall a citation's note ``label`` offers.

    A Read citation puts its notes on one line, each after the ARC mark.
    """
    notes = [note for line in citation.splitlines() for note in line.split(f" {MARK} ")]
    text = next(note for note in notes if label in note).split(": ", 1)[1]
    return shlex.split(text.split(f" {GREP_EXAMPLE}", 1)[0])[len(_launcher()) :]


def _numbered(content: str, start: int) -> list[str]:
    """Render a Read result's content as Claude Code shows it to the model."""
    return [f"{start + index}\t{line}" for index, line in enumerate(content.split("\n"))]


def test_a_read_keeps_the_line_numbers_claude_code_shows(tmp_path, capsys):
    file_lines = [f"def handler_{n}(request):  # " + "x" * 30 for n in range(1, 901)]
    file_lines[611] = "    raise PaymentTimeout('gateway JP-7781-QX')"
    start, count = 401, 400
    payload = _read_payload("read", file_lines, start, count)
    out = process_post_tool_use(payload, platform="claude", hook_root=tmp_path)
    replacement = out["hookSpecificOutput"]["updatedToolOutput"]
    original = payload["tool_response"]
    assert replacement["type"] == "text"
    assert set(replacement["file"]) == set(original["file"])
    shown = replacement["file"]["content"]
    assert replacement["file"]["numLines"] == len(shown.split("\n"))
    rendered = _numbered(shown, start)
    expected = _numbered(original["file"]["content"], start)
    # Every line shown is the file's line under its own number; the notes are
    # one line, numbered as the first line left out.
    *excerpt, notes = rendered
    assert excerpt and excerpt == expected[: len(excerpt)]
    first_omitted = start + len(excerpt)
    assert notes.startswith(f"{first_omitted}\t{MARK} Output archived exactly: {count} lines")
    assert f"… lines {first_omitted}-{start + count - 1} omitted …" in notes
    assert len(shown) < len(original["file"]["content"]) // 5
    with SQLiteObservationArchive(next(tmp_path.glob("*.sqlite3"))) as archive:
        assert archive.get(archive.known_ids()[0]).full_content == original["file"]["content"]

    # Recalls use the same numbers: a search prints the file's line numbers,
    # and the offered read, followed page by page, prints the lines left out.
    search = _note_command(shown, "Search every line")
    assert f"--first-line={start}" in search
    recall_main([*search, "--grep=PaymentTimeout"])
    assert capsys.readouterr().out == f"612:{file_lines[611]}\n"
    pieces, arguments = [], _note_command(shown, "Read the omitted part")
    while True:
        recall_main(arguments)
        captured = capsys.readouterr()
        pieces.append(captured.out)
        if not captured.err:
            break
        assert f"of lines {start}-{start + count - 1} " in captured.err
        arguments = shlex.split(captured.err.strip().rsplit("Continue with: ", 1)[1])
        arguments = arguments[len(_launcher()) :]
    assert "".join(pieces) == "\n".join(file_lines[first_omitted - 1 : start + count - 1])
    with pytest.raises(SystemExit):
        recall_main([*search, f"--lines={start - 1}:{start}"])
    assert f"line {start - 1} is outside [{start}, {start + count - 1}]" in capsys.readouterr().err


def test_a_read_from_the_first_line_needs_no_numbering_option(tmp_path):
    file_lines = [f"line {n} " + "y" * 40 for n in range(1, 400)]
    payload = _read_payload("read-top", file_lines, 1, len(file_lines))
    out = process_post_tool_use(payload, platform="claude", hook_root=tmp_path)
    shown = out["hookSpecificOutput"]["updatedToolOutput"]["file"]["content"]
    assert not any(
        word.startswith("--first-line") for word in _note_command(shown, "Search every line")
    )
    assert shown.startswith(file_lines[0] + "\n")


@pytest.mark.parametrize("mode", ["content", "files_with_matches"])
def test_a_grep_result_is_replaced_in_the_field_claude_code_shows(tmp_path, mode):
    rows = [f"src/module_{n:04d}/handlers.py" for n in range(1, 400)]
    if mode == "content":
        response = {
            "mode": "content",
            "numFiles": 0,
            "filenames": [],
            "content": "\n".join(f"{row}:{n}:    return None" for n, row in enumerate(rows, 1)),
            "numLines": len(rows),
        }
        text = response["content"]
    else:
        response = {"mode": mode, "filenames": rows, "numFiles": len(rows)}
        text = "\n".join(rows)
    payload = {
        "session_id": f"grep-{mode}",
        "tool_name": "Grep",
        "tool_input": {"pattern": "return None", "output_mode": mode},
        "tool_response": response,
        "tool_use_id": f"toolu_grep_{mode}",
    }
    out = process_post_tool_use(payload, platform="claude", hook_root=tmp_path)
    replacement = out["hookSpecificOutput"]["updatedToolOutput"]
    assert set(replacement) == set(response)
    if mode == "content":
        citation = replacement["content"]
        assert replacement["numLines"] == len(citation.split("\n"))
    else:
        # Claude Code shows the names one per line after the number found,
        # which is still the number the search found.
        citation = "\n".join(replacement["filenames"])
        assert replacement["numFiles"] == len(rows)
    assert citation.startswith(f"{MARK} Output archived exactly: {len(rows)} lines")
    assert len(citation) < len(text) // 3
    with SQLiteObservationArchive(next(tmp_path.glob("*.sqlite3"))) as archive:
        assert archive.get(archive.known_ids()[0]).full_content == text


@pytest.mark.parametrize(
    ("tool_name", "response"),
    [
        # Write's content is the file written, which Claude Code does not show.
        ("Write", {"type": "create", "filePath": "/repo/a.txt", "content": "w" * (INLINE + 1)}),
        ("Read", {"type": "image", "file": {"base64": "i" * (INLINE + 1), "type": "image/png"}}),
        ("Glob", {"filenames": ["f" * 99] * 100, "numFiles": 100, "truncated": True}),
    ],
)
def test_other_claude_results_are_not_guessed_at(tmp_path, tool_name, response):
    payload = {
        "session_id": "other-tools",
        "tool_name": tool_name,
        "tool_input": {},
        "tool_response": response,
        "tool_use_id": "toolu_other",
    }
    assert process_post_tool_use(payload, platform="claude", hook_root=tmp_path) == {}
    assert not list(tmp_path.glob("*.sqlite3"))


def test_a_claude_read_with_malformed_unicode_is_refused_before_archiving(tmp_path):
    payload = _read_payload("bad-read", ["bad\ud800" + "x" * INLINE], 1, 1)
    with pytest.raises(ValueError, match="valid Unicode"):
        process_post_tool_use(payload, platform="claude", hook_root=tmp_path)
    assert not list(tmp_path.glob("*.sqlite3"))

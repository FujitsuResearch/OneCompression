"""Hook installation into Claude Code and Codex settings files."""

import json
import os
import tomllib

import pytest

from onecomp.compaction import install
from onecomp.compaction.cli import main


@pytest.fixture(autouse=True)
def _isolated_hosts(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr(install, "host_version", lambda host, executable=None: (9, 9, 9))


def _post_tool_use(path):
    return json.loads(path.read_text(encoding="utf-8"))["hooks"]["PostToolUse"]


def test_install_merges_one_entry_and_uninstall_removes_only_it(tmp_path):
    settings = tmp_path / "claude" / "settings.json"
    settings.parent.mkdir()
    foreign = {"matcher": "Edit", "hooks": [{"type": "command", "command": "lint.sh"}]}
    settings.write_text(
        json.dumps({"model": "keep-me", "hooks": {"PostToolUse": [foreign]}}), encoding="utf-8"
    )

    first = install.apply_hook("claude")
    assert first["action"] == "installed"
    groups = _post_tool_use(settings)
    assert groups[0] == foreign
    # Bash, and on Windows the PowerShell tool, run shell commands.
    assert groups[1]["matcher"] == "^(Bash|PowerShell|Read|Grep)$"
    assert "--platform claude" in groups[1]["hooks"][0]["command"]
    # The read-only recall command may run without a permission prompt.
    allow = json.loads(settings.read_text(encoding="utf-8"))["permissions"]["allow"]
    assert allow == install.claude_allow_rules()
    assert {rule.split("(", 1)[0] for rule in allow} == {"Bash", "PowerShell"}
    assert install.apply_hook("claude")["action"] == "unchanged"
    updated = install.apply_hook("claude", hook_args=["--inline-max-chars", "12000"])
    assert updated["action"] == "updated"
    assert len(_post_tool_use(settings)) == 2

    assert install.apply_hook("claude", remove=True)["action"] == "removed"
    after = json.loads(settings.read_text(encoding="utf-8"))
    assert after == {"model": "keep-me", "hooks": {"PostToolUse": [foreign]}}
    assert install.apply_hook("claude", remove=True)["action"] == "absent"


def test_each_allow_rule_is_quoted_like_the_citations_of_its_tool(monkeypatch):
    from onecomp.compaction.recovery import (  # pylint: disable=import-outside-toplevel
        render_command,
    )

    program = "C:/Program Files/arc/onecomp-arc-recall.exe"
    monkeypatch.setattr(install, "recall_program", lambda: [program])
    rules = dict(rule[:-1].split("(", 1) for rule in install.claude_allow_rules())

    citation_argv = [program, "--session-id=s", "--obs-id=0123abcd", "--grep='x'"]
    for tool, shell in (("Bash", "posix"), ("PowerShell", "powershell")):
        prefix = rules[tool].removesuffix(":*")
        assert render_command(citation_argv, shell).startswith(prefix + " ")
    assert rules["PowerShell"].startswith("& '")


def test_uninstall_keeps_other_permission_rules_and_leaves_no_empty_files(tmp_path):
    settings = tmp_path / "claude" / "settings.json"
    install.apply_hook("claude")
    data = json.loads(settings.read_text(encoding="utf-8"))
    data["permissions"]["allow"].insert(0, "Bash(git status:*)")
    settings.write_text(json.dumps(data), encoding="utf-8")
    install.apply_hook("claude", remove=True)
    assert json.loads(settings.read_text(encoding="utf-8")) == {
        "permissions": {"allow": ["Bash(git status:*)"]}
    }

    install.apply_hook("codex")
    assert install.apply_hook("codex", remove=True)["action"] == "removed"
    # Only the installer's entries were there: no "{}" file, no empty rules folder.
    assert not (tmp_path / "codex" / "hooks.json").exists()
    assert not (tmp_path / "codex" / "rules").exists()


def test_entries_naming_the_programs_by_8_3_paths_are_replaced_and_removed(tmp_path, monkeypatch):
    # Settings an earlier version wrote on Windows can name the programs by
    # their 8.3 paths; those must not be duplicated or left behind.
    long_paths = {
        "C:/ARCENV~1/Scripts/ONECOM~1.EXE": "C:/arc env/Scripts/onecomp-arc-hook.exe",
        "C:/ARCENV~1/Scripts/ONECOM~2.EXE": "C:/arc env/Scripts/onecomp-arc-recall.exe",
        "C:/TOOLS~1/LINTER~1.EXE": "C:/my tools/linter-hook.exe",
    }
    monkeypatch.setattr(install, "expand_short_path", lambda path: long_paths.get(path, path))
    settings = tmp_path / "claude" / "settings.json"
    settings.parent.mkdir()
    foreign = {
        "matcher": "Edit",
        "hooks": [{"type": "command", "command": "C:/TOOLS~1/LINTER~1.EXE"}],
    }
    stale = {
        "matcher": "^(Bash|PowerShell)$",
        "hooks": [
            {"type": "command", "command": "C:/ARCENV~1/Scripts/ONECOM~1.EXE --platform claude"}
        ],
    }
    allow = ["Bash(git status:*)", "Bash(C:/ARCENV~1/Scripts/ONECOM~2.EXE:*)"]
    settings.write_text(
        json.dumps({"hooks": {"PostToolUse": [foreign, stale]}, "permissions": {"allow": allow}}),
        encoding="utf-8",
    )

    assert install.apply_hook("claude")["action"] == "updated"
    data = json.loads(settings.read_text(encoding="utf-8"))
    groups = data["hooks"]["PostToolUse"]
    assert len(groups) == 2
    assert groups[0] == foreign
    assert data["permissions"]["allow"] == ["Bash(git status:*)", *install.claude_allow_rules()]

    assert install.apply_hook("claude", remove=True)["action"] == "removed"
    assert json.loads(settings.read_text(encoding="utf-8")) == {
        "hooks": {"PostToolUse": [foreign]},
        "permissions": {"allow": ["Bash(git status:*)"]},
    }


def test_uninstall_reports_absent_and_changes_nothing_when_nothing_was_installed(tmp_path):
    settings = tmp_path / "claude" / "settings.json"
    settings.parent.mkdir()
    original = '{"hooks": {"PostToolUse": []}, "permissions": {"allow": []}}'
    settings.write_text(original, encoding="utf-8")
    assert install.apply_hook("claude", remove=True)["action"] == "absent"
    assert settings.read_text(encoding="utf-8") == original


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_install_writes_through_a_linked_settings_file(tmp_path):
    target = tmp_path / "dotfiles" / "claude-settings.json"
    target.parent.mkdir()
    target.write_text('{"model": "keep-me"}', encoding="utf-8")
    link = tmp_path / "claude" / "settings.json"
    link.parent.mkdir()
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this account may not create symbolic links")
    install.apply_hook("claude")
    assert link.is_symlink()
    assert "hooks" in json.loads(target.read_text(encoding="utf-8"))


def test_codex_entry_uses_a_regex_matcher_and_a_windows_command(tmp_path):
    report = install.apply_hook("codex")
    (group,) = _post_tool_use(tmp_path / "codex" / "hooks.json")
    assert group["matcher"] == "^Bash$"
    assert ("commandWindows" in group["hooks"][0]) == (os.name == "nt")
    assert any("/hooks" in step for step in report["next"])


def test_project_scope_uses_local_settings(tmp_path):
    install.apply_hook("claude", scope="project", project_dir=tmp_path)
    assert (tmp_path / ".claude" / "settings.local.json").is_file()
    assert not (tmp_path / "claude" / "settings.json").exists()


def test_dry_run_writes_nothing_and_old_hosts_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(install, "host_version", lambda host, executable=None: (2, 1, 114))
    report = install.apply_hook("claude", dry_run=True)
    assert report["settings_after"]["hooks"]["PostToolUse"][0]["matcher"] == (
        "^(Bash|PowerShell|Read|Grep)$"
    )
    assert not (tmp_path / "claude" / "settings.json").exists()
    assert "2.1.121" in report["warnings"][0]


def test_invalid_settings_and_hook_options_are_rejected_without_writing(tmp_path):
    settings = tmp_path / "claude" / "settings.json"
    settings.parent.mkdir()
    settings.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        install.apply_hook("claude")
    assert settings.read_text(encoding="utf-8") == "{not json"
    with pytest.raises(ValueError, match="invalid hook options"):
        install.apply_hook("codex", hook_args=["--no-such-option"])
    # A value the hook would refuse in every call is refused here instead.
    with pytest.raises(ValueError, match="invalid hook options"):
        install.apply_hook("codex", hook_args=["--inline-max-chars", "-5"])
    assert not (tmp_path / "codex").exists()


def test_cli_passes_hook_options_after_double_dash(tmp_path, capsys):
    main(["install", "--host", "codex", "--dry-run", "--", "--inline-max-chars", "12000"])
    report = json.loads(capsys.readouterr().out)
    handler = report["settings_after"]["hooks"]["PostToolUse"][0]["hooks"][0]
    assert handler["command"].endswith("--platform codex --inline-max-chars 12000")
    if os.name == "nt":
        # Codex runs hook commands with PowerShell on Windows.
        assert handler["commandWindows"].endswith("--platform codex --inline-max-chars 12000")


def test_cli_takes_hook_options_without_double_dash(tmp_path, capsys):
    main(["install", "--host", "claude", "--dry-run", "--inline-max-chars", "12000"])
    report = json.loads(capsys.readouterr().out)
    handler = report["settings_after"]["hooks"]["PostToolUse"][0]["hooks"][0]
    # Only the options given are written; the hook supplies its own defaults.
    assert handler["command"].endswith("--platform claude --inline-max-chars=12000")

    with pytest.raises(SystemExit) as exited:
        main(["install", "--help"])
    assert exited.value.code == 0
    usage = capsys.readouterr().out
    assert "--citation-head-chars" in usage and "--platform" not in usage


def test_uninstall_names_a_broken_settings_file_without_talking_of_installing(tmp_path):
    settings = tmp_path / "claude" / "settings.json"
    settings.parent.mkdir()
    settings.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON") as raised:
        install.apply_hook("claude", remove=True)
    assert "install" not in str(raised.value).replace(str(tmp_path), "")


def test_codex_install_reports_the_output_limit_that_cuts_outputs_before_hooks(tmp_path):
    def limit_warnings() -> list[str]:
        report = install.apply_hook("codex")
        return [text for text in report["warnings"] if "tool_output_token_limit" in text]

    (warning,) = limit_warnings()
    assert str(tmp_path / "codex" / "config.toml") in warning
    config = tmp_path / "codex" / "config.toml"
    config.write_text('model = "m"\n[profiles.x]\nmodel = "n"\n', encoding="utf-8")
    assert limit_warnings()  # a profile table does not set the top-level key
    config.write_text("tool_output_token_limit = 400000\n", encoding="utf-8")
    assert not limit_warnings()


def test_codex_install_sets_the_output_limit_it_was_given_and_uninstall_removes_it(tmp_path):
    config = tmp_path / "codex" / "config.toml"
    config.parent.mkdir(parents=True)
    original = 'model = "m"\n[profiles.x]\nmodel = "n"\n'
    config.write_text(original, encoding="utf-8")

    report = install.apply_hook("codex", codex_output_limit=400_000)
    assert report["codex_config"] == str(config)
    assert not [text for text in report["warnings"] if "tool_output_token_limit" in text]
    settings = tomllib.loads(config.read_text(encoding="utf-8"))
    assert settings["tool_output_token_limit"] == 400_000
    assert settings["profiles"]["x"]["model"] == "n"

    install.apply_hook("codex", codex_output_limit=800_000)
    assert tomllib.loads(config.read_text(encoding="utf-8"))["tool_output_token_limit"] == 800_000
    install.apply_hook("codex", remove=True)
    assert config.read_text(encoding="utf-8") == original

    config.write_text("tool_output_token_limit = 5000\n", encoding="utf-8")
    report = install.apply_hook("codex", codex_output_limit=400_000)
    assert config.read_text(encoding="utf-8") == "tool_output_token_limit = 5000\n"
    # The report says the user's value was kept rather than staying silent.
    (kept,) = [text for text in report["warnings"] if "tool_output_token_limit" in text]
    assert "5000" in kept and "kept" in kept and "400000" in kept
    report = install.apply_hook("codex", codex_output_limit=5000)
    assert not [text for text in report["warnings"] if "tool_output_token_limit" in text]
    with pytest.raises(ValueError, match="for Codex only"):
        install.apply_hook("claude", codex_output_limit=400_000)


def test_codex_output_limit_is_checked_before_anything_is_written(tmp_path):
    config = tmp_path / "codex" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text("model = \n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid TOML"):
        install.apply_hook("codex", codex_output_limit=400_000)
    assert sorted(path.name for path in config.parent.iterdir()) == ["config.toml"]

    # A dry run reports what the install would do: it sets the limit, so
    # there is nothing to warn about.
    config.unlink()
    report = install.apply_hook("codex", codex_output_limit=400_000, dry_run=True)
    assert not [text for text in report["warnings"] if "tool_output_token_limit" in text]
    assert report["codex_config"] == str(config)
    assert not config.exists()


def test_codex_install_allows_only_the_recall_command_and_uninstall_removes_it(tmp_path):
    rules = tmp_path / "codex" / "rules" / "onecomp-arc.rules"
    report = install.apply_hook("codex")
    assert report["rules"] == str(rules)
    text = rules.read_text(encoding="utf-8")
    assert "prefix_rule(" in text and "onecomp" in text and 'decision = "allow"' in text
    assert install.apply_hook("codex")["action"] == "unchanged"
    install.apply_hook("codex", remove=True)
    assert not rules.exists()

    rules.parent.mkdir(parents=True, exist_ok=True)
    rules.write_text('prefix_rule(pattern = ["rm"], decision = "allow")\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not written by onecomp-arc"):
        install.apply_hook("codex")

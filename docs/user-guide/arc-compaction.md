# Addressable context compaction

`onecomp.compaction` reduces an agent's model-visible history while preserving
large tool results in an exact, addressable archive. The production
`formal-v1` profile is dependency-free and can run independently of model
quantization, distillation, or a GPU.

For the method, see Dang et al. (2026), [Addressable Recall Compaction for Long Context-Window Control in AI Agents](https://arxiv.org/abs/2607.25066).

## Install

ARC uses only the Python standard library. `pip install onecomp` also installs the
quantization stack (PyTorch, Transformers and their dependencies); for ARC alone, give it
an environment of its own and install the package without them:

```bash
python -m venv ~/.onecomp-arc
~/.onecomp-arc/bin/pip install --no-deps onecomp      # Windows: ~/.onecomp-arc/Scripts/pip
~/.onecomp-arc/bin/onecomp-arc install --host claude  # or --host codex
```

The installed hook and every citation name the recall program by its absolute path, so
this environment does not need to be on `PATH`. Install `claude-agent-sdk` or
`openhands-sdk` into it for those adapters, and run `onecomp-mcp --compaction-only` from
it for the MCP tools.

## Quick start

```python
from onecomp import CompactionConfig, CompactionRunner

config = CompactionConfig.persistent(
    ".onecomp/compaction",
    keep_recent=2,
    max_recall_units=2_048,
)

with CompactionRunner(config) as compactor:
    record = compactor.record_observation(
        command="pytest -q",
        content=large_test_output,
        source_key="tool-call-0182",
        returncode=1,
        tags=["test"],
    )
    messages.append(compactor.make_observation_message(record))
    messages[:] = compactor.enforce_char_budget(messages, 24_000)

    # Use the host tokenizer when a character envelope is not authoritative.
    messages[:] = compactor.enforce_token_budget(messages, 6_000, count_message_tokens)
```

`make_observation_message(record, rendered=...)` accepts a templated wrapper
only when it contains the complete archived body. If a framework intentionally
shows a different representation, pass `trusted_rendering=True`; recall still
returns the exact archived body. OneComp records this distinction in private
message metadata and removes it before provider dispatch.

`source_key` is the host's tool-call or event identifier. A retry with the same
key and identical data returns the same observation ID. Reusing the key with
different data fails. Two different calls receive different IDs even when
their command and output are byte-for-byte identical. If the host does not
provide a stable occurrence identifier, omit `source_key`: OneComp preserves
each call as a distinct occurrence instead of guessing that equal content is a
retry.

## Exact recovery

The model-facing grammar is deliberately strict:

```text
_catalog [start|cursor] [limit]
_catalog find <command-or-tag>
_recall_meta §<id>
_recall §<id>
_recall_chunk §<id> <index>
_recall_range §<id> <start>:<end>
```

A full recall that cannot fit `max_recall_units` is rejected. The caller must
use deterministic chunks or a half-open character range. Adjacent chunks
reconstruct the original Unicode string exactly; each catalog row carries the
body SHA-256 without exposing the body.

```python
response = compactor.handle_action(f"_recall_chunk §{record.obs_id} 0")
assert response is not None and response.exact
print(response.body)
```

The model action above uses persistent character ranges. The separate host API
for token-ID chunks is scoped to the exact codec version, special-token policy,
and `max_tokens` used for that call; its numeric chunk indices are not durable
across a codec-profile change. Exact token reconstruction concatenates all
`token_ids` in span order and decodes once. Do not concatenate independently
decoded per-chunk preview text.

Previews inside citations are explicitly non-authoritative. Copy exact values
only from a successful recall. `citation_head_chars` and
`citation_tail_chars` independently bound the two previews; short bodies are
shown once rather than duplicated where those windows overlap. A citation reads
only these windows from the archive, so citing a large body does not load it.

A compaction summary keeps an old result verbatim when that is no longer than
citing it, and cites it otherwise; set `result_max_chars` to keep results up to
a fixed length instead. How to recover cited outputs is stated once, after the
summary's header, not in every citation. A summary holds only history the model
has read, so it is at most one page, `inline_max_chars`, unless
`summary_max_chars` sets another bound (`0` for none). A summary cut to fit
lists its older outputs one per line by handle and command (`§<id> pytest -q`),
keeping the newest; it counts the handles that still do not fit, and `_catalog`
finds them.

Formal archives maintain an exact-filtered SQLite trigram index when the local
SQLite build provides FTS5. Progress checks and body-substring lookups use the
index for literals of at least three characters and retain a literal scan
fallback, so acceleration does not change exact match semantics.

Exact range and default character-chunk recalls use a sparse block index of
UTF-8 byte offsets and per-block hashes. The canonical body remains stored once;
only overlapping blocks are read and verified. Archives created before this
index are verified and backfilled transparently on first partial recall.
Persistent MCP sessions also hold a non-blocking OS lease beside the archive,
preventing two local server processes from sharing one session's recall state.
`max_archive_bytes` limits canonical UTF-8 body bytes, not SQLite pages, indexes,
WAL sidecars, or filesystem allocation. Deployments that require a hard disk
ceiling must additionally enforce a filesystem/volume quota and retention policy.
An archive waits for another process's lock, or for readers that keep a
checkpoint busy, for as long as they hold on; `timeout_seconds` on
`SQLiteObservationArchive` and `read_archive` sets a deadline instead, after which
the operation raises `ArchiveBusy`.

## Guard the final provider request

Compacting an intermediate list is not enough to prove a context bound. Tool
schemas, role wrappers, images, and provider serialization can add tokens. Put
the authoritative counter at the final dispatch boundary:

```python
from onecomp.compaction.adapters import GuardedProviderAdapter

adapter = GuardedProviderAdapter(
    compactor,
    count_request=provider_token_counter,
)
result = adapter.dispatch(
    {"model": model_name, "messages": messages, "tools": tools},
    provider_client,
    compact_to_chars=24_000,
)

audit = adapter.audit()
assert audit.checked_requests == audit.dispatched_requests
assert audit.dispatch_failures == 0
```

Configure `context_window`, `completion_reserve`, and a conservative
`serialization_margin` in `CompactionConfig`. An oversized final request is
rejected before the provider function is called. The adapter also replaces the
host-owned transcript only after that final request passes the guard. A rejected
candidate leaves the source transcript unchanged. Retaining only a compacted
copy while leaving a successfully dispatched private history untouched is not
supported.

## Standalone CLI

```bash
onecomp-arc --config .onecomp/compaction/config.json init

# Agent-safe command boundary: short output passes through, verbose output is archived.
onecomp-arc --config .onecomp/compaction/config.json run -- pytest -q

onecomp-arc --config .onecomp/compaction/config.json record \
  --command "pytest -q" --content-file test-output.txt \
  --source-key tool-call-0182 --tag test

onecomp-arc --config .onecomp/compaction/config.json catalog --query pytest
onecomp-arc --config .onecomp/compaction/config.json recall OBS_ID
onecomp-arc --config .onecomp/compaction/config.json recall OBS_ID --grep FAILED
onecomp-arc --config .onecomp/compaction/config.json recall OBS_ID --lines 120:160
onecomp-arc --config .onecomp/compaction/config.json recall OBS_ID --kind chunk --chunk-index 0
onecomp-arc --config .onecomp/compaction/config.json doctor
```

Exact full/chunk/range bodies are written directly to stdout for lossless shell
redirection. `export` omits bodies and free-form host extras unless
`--include-bodies` is explicitly supplied. File exports and legacy migrations
stream bounded batches instead of materializing every archived body at once.
Body-free is not secret-free: command signatures, source identifiers, tags,
paths, and hashes remain metadata and may still be sensitive. Apply a
deployment-specific command/metadata redaction policy before sharing exports.

`run` executes an argv list without a shell. It preserves the child exit status
and combines stdout/stderr in execution order. Long UTF-8 output becomes a
bounded citation only after its archive transaction commits. Archive failure,
non-UTF-8 output, or output above `--max-output-bytes` fails open and returns the
original bytes. Interactive terminals stream command progress to stderr while
keeping stdout reserved for the final citation. Use `--tee` to enable this in
CI, or `--no-tee` to keep stderr quiet. After `--max-output-bytes` is crossed,
the original stream is forwarded immediately without growing the temporary
capture. Use `onecomp-arc guide --host codex` to print concise project
instructions for a coding agent. `--config` is accepted before or after the
subcommand. Configuration and redacted export files use private, atomic writes;
an existing destination is not overwritten unless the corresponding force
option is explicit.

Use `export --output export.json --force` to replace an existing export file.
Without `--force`, existing output is preserved even if another writer creates
the destination during export. Config and archive files, including SQLite
sidecars, cannot be export destinations even with `--force`.

`init --durability full` is the default and fsyncs body transactions. Select
`--durability normal` only when higher ingestion throughput is worth relaxing
power-loss durability; SQLite transaction and process-crash recovery remain.
Recall counters are telemetry rather than recovery data. They are stored apart
from the bodies, so recording a recall never rewrites one, and are flushed in a
batch at status, report, export, and clean close boundaries.

To migrate the earlier JSONL format without changing old citations:

```bash
onecomp-arc --config .onecomp/compaction/config.json migrate old.wal --dry-run
onecomp-arc --config .onecomp/compaction/config.json migrate old.wal
```

For a WAL that may move or grow, supply a stable identity:

```bash
onecomp-arc --config .onecomp/compaction/config.json migrate old.wal \
  --migration-id my-agent-session
```

The migration API exposes the same value as `migration_id`. Re-running an
import with the same identity imports only newly appended line occurrences;
its report counts the rows it found from the earlier run as `already_present`.
Several WALs of one session can go into one archive: a legacy id that already
names an output with the same command and content keeps naming it, and
`aliases_registered` counts only the ids the import added. A legacy id that
names an output with other content is refused. A strict import that refuses a
line leaves the archive as it was. A dry run makes the import's own checks
without writing, including a line that changed since an earlier run, a legacy
id another observation already holds, and the body quota, so it returns the
report the import would return.
Formal archives also verify immutable record metadata, body hashes, occurrence
IDs, sequence counters, and byte counters when reopened.

## Agent-host integration

### One-command setup for Claude Code and Codex

```bash
onecomp-arc install --host claude            # ~/.claude/settings.json
onecomp-arc install --host codex             # ~/.codex/hooks.json and rules/
onecomp-arc install --host claude --scope project --dry-run
onecomp-arc install --host codex --inline-max-chars 12000
onecomp-arc uninstall --host claude
```

`install` merges one `PostToolUse` entry into the host's settings and leaves
every other setting and hook unchanged. Running it again updates that entry in
place, and `uninstall` removes only what `install` added. The hook is addressed
by the absolute path of this environment's `onecomp-arc-hook`, so it does not
depend on the host's `PATH`. The hook's own options (`install --help` lists
them; they may also follow `--`) are written into its command and validated
before anything is written. `--scope project` writes Claude Code's
uncommitted `.claude/settings.local.json` or the project's `.codex/hooks.json`.
`CLAUDE_CONFIG_DIR` and `CODEX_HOME` are honored. The report names the host
version it found and warns about anything that would stop replacement from
working.

The recall command only reads an archive, so `install` also allows it: Claude
Code permission rules for the Bash and PowerShell tools, and a Codex execpolicy
rule. The agent can then recover output in a session whose other commands need
approval.

### What the model sees

A shell result of at most `inline_max_chars` characters (default 8,000) passes
through unchanged. Agents usually bound the output they ask for (`tail`,
`head -n`, a test runner's summary), and such outputs measured 3,000 to 7,000
characters in practice, while unbounded dumps ran from 12,000 to 143,000. A
longer result is committed to a per-session SQLite archive and then replaced by
an exact excerpt:

```text
[onecomp ARC] Output archived exactly: 250 lines, 22,817 characters. Shown: lines 1-2 and 250.
08b803cf32ceb2ae6a772c62d5da42757a897d44 Python 3.11 cleanups (#3921)
34e513b402804d0ab489b586ab3d7eb90a261bda Drop `Sentinel.__copy__` and `__deepcopy__`, test its `object()` values
[onecomp ARC] … lines 3-249 omitted …
0baa8db07736fc7ad3d3eed97d4c73b0059c63e1 Document ctx.params bypass with test and doc
[onecomp ARC] Search every line: /venv/bin/onecomp-arc-recall --session-id=6f1c --obs-id=0000000000007cf80143123374b1 --grep='TEXT' (add --context=N for N lines around each match, --ignore-case to ignore case)
[onecomp ARC] Read the omitted part (22,548 characters, at least 3 calls): /venv/bin/onecomp-arc-recall --session-id=6f1c --obs-id=0000000000007cf80143123374b1 --lines=3:249
[onecomp ARC] Run these commands as written. Each call prints at most 8,000 characters and says how to continue.
```

The lines shown are copied from the output, so the model can use them as they
are. `--grep` prints `LINE:TEXT` rows for a literal match (with `--context=N`,
neighbouring rows use `LINE-TEXT`). It is offered first because it usually
answers in one short call, while reading the omitted part page by page brings
the whole output back into context, so a read longer than one page states its
size and the fewest calls it takes. A part that fits one page is printed whole
in one call. A longer read stops at a line boundary and names the command for
the next page on stderr; only such a page leaves room for that note, so a
recall's own output is never long enough to be archived again. A replacement
that would not be shorter than the original is skipped. Commands are rendered
for the shell that ran the tool (POSIX shells, including Git Bash on Windows,
or PowerShell); on Windows the folders of a path with spaces are given in their
8.3 short form so that it needs no quotes, while the program keeps its own name.

`inline_max_chars` is distinct from `result_max_chars`, which decides how old
tool results appear when `CompactionRunner` compacts a history (see
[Exact recovery](#exact-recovery)) and which `init --result-max-chars` sets. In
1.5.0 `--result-max-chars` was the arrival threshold; hook commands and plugins
written then still pass it, so the hook and `plugin` accept it as another name
for `--inline-max-chars`.

Archives live in `--hook-root`, else `ONECOMP_ARC_HOOK_ROOT`, else
`~/.cache/onecomp/arc-hooks`. A hook root or page size that differs from the
recall command's default is written into the citation's commands. Recall opens
the committed archive read-only, so it works in a sandbox that can read the
hook cache but not change it. Use `--max-archive-bytes BYTES` when the hook
itself must enforce a per-session UTF-8 body quota.

`onecomp-arc status --hooks` lists the session archives, most recently written
first, with how many outputs each one archived and how many characters those
outputs held; `--hook-root DIR` reads another root. Only the catalog is read.

### Why does ARC recall fail with `SIGBUS` on a cluster login node?

`onecomp-arc-recall` can exit with `Bus error` (status 135). This was observed
when ARC stored its SQLite archive on Lustre, a parallel file system commonly
used on HPC clusters. Put the archive on node-local storage, such as `/tmp`
when it is local to the login node.

For Claude Code, set the archive directory before starting the session:

```bash
ONECOMP_ARC_HOOK_ROOT=$(mktemp -d /tmp/onecomp-arc-hooks.XXXXXXXX)
export ONECOMP_ARC_HOOK_ROOT
```

If the hook already specifies `--hook-root`, set that option to the local
directory. For the Claude Agent SDK, pass the directory as `hook_root` to
`with_arc(...)` and keep it available until the query finishes.

Run the original `Read` again and use the new `--grep` or `--lines` command on
the same node. Commands from the earlier `Read` still point to its archive.

### Claude Code

Replacing a built-in tool's output requires Claude Code 2.1.121 or later.
Earlier versions run the hook, which archives the output, but the model still
sees the full result. The hook matches `Bash`, `PowerShell` where it is
enabled on Windows, `Read` and `Grep`. A successful call shows no exit status,
as in Claude Code itself; when Claude Code interprets a non-zero exit as
success (`grep` finding nothing), the citation keeps that note.

Claude Code numbers the lines of a `Read` result itself, so a long read is
cited as its first whole lines followed by one line of notes. The lines keep
the numbers Claude Code shows, also for a read that starts at an `offset`, and
the recall commands use the same numbers (`--first-line`): `--lines`, `--grep`
rows and page notes all name lines of the file. A `Grep` result is cited like a
shell result, whether it lists matching lines or file names. A `Read` of an
image, PDF or notebook is left as it is, as are the results of other tools.

Claude Code sends failing commands to `PostToolUseFailure`, which cannot
replace output, and it keeps only about the first 10,000 characters of a
failure. Run commands that are expected to fail with long output, such as a
test suite, through `onecomp-arc run` (below). Results longer than Claude Code's
own limit are already saved to a file by Claude Code and are left as they are,
as are results rendered from an image or structured content.

### Claude Agent SDK

An application built on the Claude Agent SDK adds the same hook in process:

```python
from claude_agent_sdk import ClaudeAgentOptions, query
from onecomp.compaction.adapters.claude_agent_sdk import with_arc

options = with_arc(ClaudeAgentOptions(cwd="repo", allowed_tools=["Read", "Grep"]))
async for message in query(prompt="Why does the test suite fail?", options=options):
    ...
```

`with_arc` returns a copy of the options with the ARC callback appended to any
`PostToolUse` hooks and the recall command added to `allowed_tools`. Keyword
arguments are the hook's settings, for example `inline_max_chars=12_000` or
`hook_root=...`; they are checked when the options are built. Archiving runs off
the event loop and fails open: if it fails, the model sees the original result
and a warning is logged. `with_arc` warns when the Claude Code bundled with the
SDK is too old to replace results. `arc_hooks()` and `arc_allowed_tools()`
return the two parts separately. Install the SDK into the ARC environment with
`pip install claude-agent-sdk`.

### Codex

The current Codex `PostToolUse` contract replaces a completed tool result with
the hook `reason` when `decision` is `block`. OneComp exposes this behavior as
`--codex-result-mode replace`, the default. Codex runs only trusted hooks: after
`install --host codex`, start `codex`, then review and trust the hook in
`/hooks`. Codex reads a project's `.codex/hooks.json` only in a trusted project.
On Windows Codex runs hooks with PowerShell, and the entry's `commandWindows`
is written for it.

Codex cuts a shell output longer than its `tool_output_token_limit` before any
hook sees it, so by default ARC can archive only the part Codex keeps. Such a
citation says so, and a search that finds nothing says the line may be in the
dropped part. To archive whole outputs, set the limit above the largest outputs
you expect:

```bash
onecomp-arc install --host codex --codex-output-limit 400000
```

This writes `tool_output_token_limit = 400000`, marked as the installer's, at
the top of the `config.toml` beside `hooks.json`. Installing without the option
or uninstalling removes that line, and a limit you set yourself is kept (the
report says so). The model still sees only ARC's excerpt; `install` warns while
no limit is set.

Codex declines commands its policy does not know to be safe, and in
`codex exec` that ends the call. `install` therefore writes
`rules/onecomp-arc.rules`, an execpolicy `prefix_rule` that allows only this
environment's `onecomp-arc-recall`, and `uninstall` removes it. The rule matches
the command as the citation writes it; Codex declines the PowerShell call
operator (`& 'path'`) whatever the rules say, so PowerShell citations ask the
model not to add it. Codex does not report the exit status to the hook, so
citations say `exit status unknown` rather than claiming success.

The standalone boundary remains useful for older host versions and commands
outside the hook contract:

```bash
onecomp-arc --config .onecomp/compaction/config.json run -- pytest -q
onecomp-arc --config .onecomp/compaction/config.json run -- rg pattern src tests
```

`run` isolates the command in its own process group on POSIX. On Windows it
ends the whole process tree with `taskkill /T`. A configured timeout therefore
stops descendants as well as the direct child, including a grandchild that
still owns the captured output pipe. Output size is unlimited by default.
`--max-output-bytes` switches to exact fail-open streaming above a chosen size.
On Windows, `.cmd` and `.bat` programs such as `npm` are resolved through
`PATH`.

`context` is an explicit archival-only compatibility mode that retains native
output. `block` aliases `replace` at the current wire layer, while `stop` uses
the universal continuation contract. Validate host upgrades against the
checked-in contract test before relying on replacement.

### OpenCode

Generate a typed plugin and place it in the host's plugin directory:

```bash
onecomp-arc --config .onecomp/compaction/config.json plugin \
  --host opencode --output .opencode/plugins/onecomp-compaction.ts
```

The plugin keys persistence by `sessionID` and `callID`, replaces
`output.output` in `tool.execute.after` with the same citation, and adds recall
guidance during `experimental.session.compacting`. `--inline-max-chars` and
`--hook-timeout` (seconds; default: no limit) are written into the plugin.

### OpenHands SDK

The optional adapter emits a native `Condensation`, so forgotten events are
actually removed from the model view, and gives the agent recall and list tools
backed by the same formal archive:

```python
from openhands.sdk import Agent, Tool
from openhands.tools.terminal import TerminalTool
from onecomp.compaction.adapters.openhands import OpenHandsArcCondenser

condenser = OpenHandsArcCondenser(wal_path="/secure/onecomp-archive/agent.sqlite3")
agent = Agent(
    llm=llm,
    tools=[Tool(name=TerminalTool.name), *condenser.tools()],
    condenser=condenser,
)
```

`arc_recall` reads the archive the way the recall command does.
`recall_kind="search"` with `text` returns the matching lines with their
numbers, as many as fit one recall, and says how many it left out.
`recall_kind="lines"` reads `first_line` to `last_line` a page at a time; a
long read ends with the exact `arc_recall(...)` call that continues it, so it
is never refused. `full` returns a whole output only when it fits one recall
(`recall_max_chars`, 4,096 by default), and otherwise points to search and
lines. `obs_id` may be given as cited, with its `§`. `arc_list_observations`
finds outputs by command, newest first; a page holds what one recall would,
and its `next_cursor` continues the list. A model often makes several recalls
in one response, so `recall_per_step` is unset (no per-response limit) unless
you set it.

Install it with `pip install onecomp[openhands]`; the SDK is intentionally not a
OneComp core dependency. `max_size`, `keep_first` and `minimum_progress` default
to the values of OpenHands' own `LLMSummarizingCondenser` and follow its rules:
`keep_first` must leave room for a condensation (`max_size // 2 - keep_first - 1`
is at least 1), and token pressure is measured against the smaller of
`max_tokens` and the agent LLM's input limit. The archive opens on first use.
OpenHands rebuilds the condenser when it resumes or forks a conversation; every
instance with the same `runtime_id` and configuration shares one archive, which
closes with the last instance. Pass `wal_path` to keep observations across
processes, and call `close()` at the end of a run. Failed commands are archived
as failures. System and developer instructions and the task, the first user
message, are never forgotten; a hard reset summarizes the task only when the
task alone is over the token limit. When a condensation forgets a recall, a
recall that returned an output whole is cited under that output's original
identity. A search result or a page is kept as its own observation, so a line
the model found stays visible in the summary. Summaries name each tool call by
its tool and arguments, for example
`file_editor: str_replace path=src/app.py old_str=… new_str=…`, with a
multi-line value shown as `…`.

### MCP

`onecomp-mcp` starts in automatic protocol mode and exposes authenticated
formal sessions by default. MCP provides storage and recall, but a stock MCP
tool cannot mutate its host's private transcript. Automatic reduction still
requires a condenser, hook, or custom host that applies the returned message
list. See the [MCP guide](mcp-server.md).

`compaction_verify_value` supports the backward-compatible substring check,
an `exact_line` mode, an optional literal prefix, and optional binding to one
`obs_id`. Prefer the strongest available combination before an agent copies a
credential-like or task-critical value. Persistent sessions hold both an
in-process lease and a non-blocking OS lock, so separate local MCP processes
cannot share one archive's per-step recall state.

## Single-run evidence

```python
from onecomp.analyzer.compaction import (
    build_run_report,
    save_run_report,
    visualize_run,
)

report = build_run_report(compactor, run_name="repository agent")
save_run_report(report, "results/run-report.json")
visualize_run(report, "results/run-dashboard")
```

Reports and plots include operation timing, compaction trajectory, archive
sizes, recall mix, and checksum coverage. Observation bodies and free-form
extras are excluded, but command/path/tag metadata can still be sensitive. The
dashboard uses a white, print-friendly run view with
bounded labels and high-cardinality aggregation. Use the public deterministic
benchmark for comparable measurements:

```bash
python benchmark/compaction/run_benchmark.py \
  --output-dir results/compaction/formal-v1
```

## Guarantees and qualification boundary

`formal-v1` provides the following when its integration contract is followed:

- append-only occurrence identity with fixed-width IDs,
- idempotent host-event retries and conflict detection,
- transactional body/ID commit and crash-safe SQLite WAL persistence,
- indexed literal progress checks with exact post-filtering and a portable fallback,
- exact full, range, text-chunk, and token-ID reconstruction,
- complete body-free catalog pagination,
- bounded model-facing recall responses,
- an auditable final provider-request guard,
- body-free status, report, and visualization telemetry.

Compaction summaries carry private, hash-checked structured entries while they
remain in the host-owned buffer. Re-compaction therefore adjusts individual
trajectory entries and observation handles instead of reparsing a free-form
summary string. Private provenance fields are removed before provider dispatch.

Those entries are trusted only under the key that made them, by default a key
private to the process: after a restart an earlier summary is read as text, and
only the handles in it that the archive holds are cited again. A `formal-v1`
configuration can keep the key in a file instead, with `summary_key_path`
(`onecomp-mcp --summary-key-path` for every MCP session). The file is created
on first use, readable by its owner only, and a process that reopens the same
archive with it trusts the summaries made before. Keep it private: whoever can
read it can make a summary the archive trusts. The OpenHands condenser keeps no
such entries across a restart, since OpenHands stores a summary's text only.

The following remain deployment responsibilities:

- choose an authoritative tokenizer and accurate serialization margin,
- secure the archive directory, backups, and process account,
- encrypt storage at the filesystem or volume layer when required,
- define retention/deletion policy outside the append-only archive,
- redact sensitive command and metadata fields before external sharing,
- validate each host version's hook/condenser contract,
- account for multimodal payloads in the final provider counter.

The compatibility-only `experimental-v1` profile preserves earlier behavior
but does not carry the formal guarantees above.

"""Pure message-list compaction operators.

All functions here are pure: they take a message buffer (a
``list[dict]`` of OpenAI-style ``{"role": ..., "content": ...}``
messages) and return a new, shorter buffer.  No I/O, no store mutation,
no framework dependency — the caller decides *when* to compact (e.g. on
a context-window error or proactively before a request).

Three operators are provided, from lossiest to most recoverable:

:func:`compact_messages`
    Baseline: truncate assistant thoughts, keep short observations,
    drop long ones, inherit prior summaries.
:func:`compact_messages_max`
    Same, but prior summaries are *discarded* on re-compaction (the
    "AutoComp" baseline in the ARC paper; loss points L3 + L4).
:func:`compact_messages_arc`
    Citation-rich: long observations become bounded-length *citations*
    pointing into a lossless :class:`~onecomp.compaction.store.ObsStore`
    and verified entries from prior summaries are carried forward, so any
    observation cited once stays recall-able for the remainder of the
    trajectory.

Prior summaries
---------------

A summary carries a JSON-safe ``_arc_summary`` manifest authenticated with a
secret key, so it survives a JSON round trip (for example through MCP) without
letting a client forge trusted summary text.  The key is private to this
process unless the caller passes ``summary_key`` (see
:attr:`~onecomp.compaction.config.CompactionConfig.summary_key_path`), which
lets a later process trust the summaries of an archive it reopens.  A summary
that arrives as plain text, or under another key, is not trusted: its handles
that exist in the archive are cited again from the archive itself and its
remaining text is kept only as a bounded user excerpt.

Message-buffer convention
-------------------------

Leading system/developer messages and the first user task are kept intact.
This covers OpenAI Chat and Responses items, Anthropic content blocks, and
OpenHands-style serialised messages rather than assuming fixed list indices.
Observation messages produced through the ARC flow carry an ``"_obs_id"``
key (see
:meth:`onecomp.compaction.engine.ArcEngine.make_observation_message`);
messages without it fall back to the string-only path.  Use
:func:`onecomp.compaction.engine.sanitize_messages` to strip private
keys before handing the buffer to an LLM API that rejects extra fields.

Ported from ARC (Addressable Recall for Compaction), Apache-2.0.

Copyright 2025-2026 Fujitsu Ltd.

Author: Yuma Ichikawa
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import re
import secrets
import weakref
from functools import partial
from typing import Any, Callable, Mapping, Optional

from .adapters.messages import (
    message_fragments,
    message_role,
    message_text,
    protected_prefix_count,
    recent_turn_start,
)
from .formal.ids import MAX_HANDLE_HEX_CHARS, MIN_HANDLE_HEX_CHARS, is_observation_handle
from .formal.protocol import CITATION_RECOVERY_TEXT
from .formal.protocol import format_citation as format_formal_citation
from .protocol import (
    DEFAULT_ACTION_REGEX,
    DEFAULT_OBSERVATION_REGEX,
    format_citation,
    normalise_cmd_signature,
)
from .store import ObsStore

THOUGHT_MAX_CHARS = 300
CMD_MAX_CHARS = 150
RESULT_MAX_CHARS = 500
USER_MAX_CHARS = 1000

SUMMARY_HEADER = "The following is a summary of your previous actions (long observations omitted):"

# Separator placed between summary parts; counted against the budget so
# the cap reflects the real assembled size.
_SUMMARY_SEP = "\n\n---\n\n"

# Appended to the summary header when older entries were reduced to their
# handle and command, so the model knows such a line is recall-able.
_ELISION_NOTE = (
    "Older observations are elided to keep this summary within the context "
    "budget and reduced to their `\u00a7<id>` handle and command. Listed handles "
    "remain recall-able; bodies remain lossless in the ARC store."
)
#: How the elision note names the host's listing of archived outputs; an
#: adapter whose host names it differently replaces this text.
OBSERVATION_LIST_OPERATION = "the host's bounded observation-list operation"

#: Placed once after the header of a whole summary that cites a formal
#: archive, in place of a ``<recovery>`` element in each of its citations. A
#: summary cut to its budget leaves it out: the host's recall tools describe
#: recall as well, and the room goes to the outputs themselves.
SUMMARY_RECOVERY = f"<recovery>{CITATION_RECOVERY_TEXT}</recovery>"

_ARC_SUMMARY_KEY = "_arc_summary"
_ARC_SUMMARY_VERSION = 2
_OBSERVATION_HANDLE_RE = re.compile(
    rf"\u00a7([0-9a-fA-F]{{{MIN_HANDLE_HEX_CHARS},{MAX_HANDLE_HEX_CHARS}}})"
)
#: Bytes in a summary key: the HMAC-SHA256 output size, the shortest key
#: RFC 2104 recommends.
SUMMARY_KEY_BYTES = hashlib.sha256().digest_size
# Authenticates summary manifests produced by this process unless the caller
# passes its own key. The key never leaves the process, so a manifest returned
# to a client can be sent back and trusted, while a client-made or edited
# manifest cannot.
_SUMMARY_MAC_KEY = secrets.token_bytes(SUMMARY_KEY_BYTES)
# Names of in-memory archives; a name is never reused, unlike an object's id.
_MEMORY_SCOPES: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()


def _summary_mac(content_sha256: str, state_sha256: str, scope: str, key: bytes) -> str:
    material = f"{_ARC_SUMMARY_VERSION}\x1f{content_sha256}\x1f{state_sha256}\x1f{scope}"
    return hmac.new(key, material.encode("utf-8"), hashlib.sha256).hexdigest()


def _summary_key(key: Optional[bytes]) -> bytes:
    """Return ``key``, or this process's own key for ``None``."""
    if key is None:
        return _SUMMARY_MAC_KEY
    if not isinstance(key, bytes) or len(key) < SUMMARY_KEY_BYTES:
        raise ValueError(f"summary_key must be at least {SUMMARY_KEY_BYTES} bytes")
    return key


def _state_sha256(entries: list[dict[str, Any]], omitted: int) -> str:
    state = json.dumps(
        {"entries": entries, "omitted": omitted},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(state.encode("utf-8")).hexdigest()


def _store_scope(obs_store: Any) -> str:
    """Name the archive whose handles a summary cites.

    A summary is trusted only by the archive it was made from, so one
    session's summary sent to another session is read as untrusted text
    rather than as state citing handles that archive does not hold. A file
    archive is named by its path, so reopening it keeps its summaries.
    """
    if obs_store is None:
        return ""
    path = getattr(obs_store, "path", None)
    if isinstance(path, str) and path and path != ":memory:":
        return f"path:{path}"
    return "memory:" + _MEMORY_SCOPES.setdefault(obs_store, secrets.token_hex(16))


def _compact_assistant(
    content: str,
    action_regex: str | re.Pattern[str],
    thought_max_chars: int = THOUGHT_MAX_CHARS,
) -> str:
    """Compact an assistant message: truncate thought, keep the command signature."""
    action_pattern = (
        action_regex
        if isinstance(action_regex, re.Pattern)
        else _compile_extractor("action_regex", action_regex)
    )
    actions = action_pattern.findall(content)
    thought_match = re.match(r"(?s)(.*?)```bash", content)
    thought = thought_match.group(1).strip() if thought_match else content.split("```")[0].strip()
    if thought_max_chars == 0:
        thought = ""
    elif len(thought) > thought_max_chars:
        if thought_max_chars <= 3:
            thought = thought[:thought_max_chars]
        else:
            thought = thought[: thought_max_chars - 3] + "..."
    if actions:
        # Split on && / ||, truncate each sub-command individually.
        parts = re.split(r"(\s*(?:&&|\|\|)\s*)", actions[0].strip())
        cmd = "".join(p[:CMD_MAX_CHARS] if i % 2 == 0 else p for i, p in enumerate(parts))
        if len(cmd) > CMD_MAX_CHARS:
            cmd = cmd[: CMD_MAX_CHARS - 1] + "…"
        if thought:
            return f"{thought}\n\n```bash\n{cmd}\n```"
        return f"```bash\n{cmd}\n```"
    return thought


def _compact_user(content: str, max_chars: int = USER_MAX_CHARS) -> str:
    """Bound an old human follow-up while preserving both ends."""
    if max_chars <= 0:
        return ""
    if len(content) <= max_chars:
        return content
    marker = "\n... [older user message truncated by ARC] ...\n"
    if max_chars <= len(marker):
        return content[:max_chars]
    payload = max(0, max_chars - len(marker))
    head_n = (payload * 2) // 3
    tail_n = payload - head_n
    tail = content[-tail_n:] if tail_n else ""
    return content[:head_n] + marker + tail


def _compile_extractor(name: str, pattern: str) -> re.Pattern[str]:
    if not isinstance(pattern, str):
        raise TypeError(f"{name} must be a string")
    try:
        compiled = re.compile(pattern, re.DOTALL)
    except re.error as exc:
        raise ValueError(f"{name} is not a valid regular expression") from exc
    if compiled.groups != 1:
        raise ValueError(f"{name} must contain exactly one capture group")
    return compiled


def _summary_manifest(
    content: str,
    entries: list[dict[str, Any]],
    scope: str = "",
    omitted: int = 0,
    key: Optional[bytes] = None,
) -> dict[str, Any]:
    """Describe a summary for :func:`_trusted_summary`.

    ``omitted`` counts the handles the summary no longer lists, so a later
    summary keeps counting them. ``key`` authenticates the manifest
    (``None``: this process's key).
    """
    state_entries = [
        {
            "full": str(entry["full"]),
            "obs_ids": [str(obs_id).lower() for obs_id in entry.get("obs_ids", [])],
            "collapsed": str(entry.get("collapsed", "")),
        }
        for entry in entries
        if entry.get("full")
    ]
    observation_ids = list(
        dict.fromkeys(obs_id for entry in state_entries for obs_id in entry["obs_ids"])
    )
    content_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
    state_sha256 = _state_sha256(state_entries, omitted)
    return {
        "version": _ARC_SUMMARY_VERSION,
        "content_sha256": content_sha256,
        "state_sha256": state_sha256,
        "mac": _summary_mac(content_sha256, state_sha256, scope, _summary_key(key)),
        "observation_ids": observation_ids,
        "entries": state_entries,
        "omitted": omitted,
    }


def _trusted_summary(
    message: Mapping[str, Any], scope: str = "", key: Optional[bytes] = None
) -> tuple[list[dict[str, Any]], list[str], int] | None:
    """Return verified structured entries, represented handles and omitted count.

    ``scope`` is :func:`_store_scope` of the archive compacting now; a
    summary another archive made is not trusted, nor one made under another
    ``key`` (``None``: this process's key).
    """
    content = message.get("content")
    manifest = message.get(_ARC_SUMMARY_KEY)
    if not isinstance(content, str) or not content.startswith(SUMMARY_HEADER):
        return None
    if not isinstance(manifest, Mapping) or manifest.get("version") != _ARC_SUMMARY_VERSION:
        return None
    digest = manifest.get("content_sha256")
    claimed_state = manifest.get("state_sha256")
    mac = manifest.get("mac")
    if (
        not isinstance(digest, str)
        or not isinstance(claimed_state, str)
        or not isinstance(mac, str)
        or not hmac.compare_digest(
            mac, _summary_mac(digest, claimed_state, scope, _summary_key(key))
        )
    ):
        return None
    if not hmac.compare_digest(
        digest,
        hashlib.sha256(content.encode("utf-8")).hexdigest(),
    ):
        return None
    ids = manifest.get("observation_ids")
    if not isinstance(ids, list):
        return None
    visible = {match.group(1).lower() for match in _OBSERVATION_HANDLE_RE.finditer(content)}
    normalized: list[str] = []
    seen: set[str] = set()
    for obs_id in ids:
        if not is_observation_handle(obs_id):
            return None
        canonical = obs_id.lower()
        if canonical not in visible:
            return None
        if canonical not in seen:
            seen.add(canonical)
            normalized.append(canonical)
    raw_entries = manifest.get("entries")
    omitted = manifest.get("omitted")
    if (
        not isinstance(raw_entries, list)
        or not isinstance(omitted, int)
        or isinstance(omitted, bool)
        or omitted < 0
    ):
        return None
    entries: list[dict[str, Any]] = []
    entry_ids: list[str] = []
    cursor = len(SUMMARY_HEADER)
    for entry in raw_entries:
        if not isinstance(entry, Mapping):
            return None
        full = entry.get("full")
        obs_ids = entry.get("obs_ids")
        collapsed = entry.get("collapsed", "")
        if (
            not isinstance(full, str)
            or not full
            or not isinstance(obs_ids, list)
            or not isinstance(collapsed, str)
        ):
            return None
        position = content.find(full, cursor)
        if position < 0:
            return None
        cursor = position + len(full)
        normalized_entry_ids: list[str] = []
        for obs_id in obs_ids:
            if not isinstance(obs_id, str):
                return None
            canonical = obs_id.lower()
            if canonical not in seen or f"§{canonical}" not in full.lower():
                return None
            normalized_entry_ids.append(canonical)
            entry_ids.append(canonical)
        entries.append({"full": full, "obs_ids": normalized_entry_ids, "collapsed": collapsed})
    if list(dict.fromkeys(entry_ids)) != normalized:
        return None
    if not hmac.compare_digest(claimed_state, _state_sha256(entries, omitted)):
        return None
    return entries, normalized, omitted


def _archived_handles(content: str, obs_store: Any) -> list[str]:
    """Return the handles in untrusted text that exist in ``obs_store``, first seen first."""
    seen: set[str] = set()
    handles: list[str] = []
    for match in _OBSERVATION_HANDLE_RE.finditer(content):
        candidate = match.group(1).lower()
        if candidate in seen:
            continue
        seen.add(candidate)
        if obs_store.has(candidate):
            handles.append(candidate)
    return handles


def _summary_record(
    obs_store: Any, obs_id: str, result_max_chars: Optional[int]
) -> tuple[Any, Any]:
    """Load what one summary entry shows, and the body only when it is inlined.

    A formal archive reads a long body's preview windows through
    ``read_ranges`` instead, so citing it costs what the citation shows
    rather than the size of the body. Without ``result_max_chars`` the body
    is read by :func:`render_archived` only if inlining it may be shorter.
    """
    get_metadata = getattr(obs_store, "get_metadata", None)
    read_ranges = getattr(obs_store, "read_ranges", None)
    if get_metadata is None or read_ranges is None:
        return obs_store.get(obs_id), None
    metadata = get_metadata(obs_id)
    if result_max_chars is not None and metadata.char_count <= result_max_chars:
        return obs_store.get(obs_id), None
    return metadata, partial(read_ranges, metadata.obs_id)


def render_archived(
    record: Any,
    *,
    result_max_chars: Optional[int],
    citation_head_chars: int,
    citation_tail_chars: int,
    read_ranges: Any = None,
    load_body: Optional[Callable[[], str]] = None,
    recovery: Optional[str] = None,
) -> tuple[str, bool]:
    """Render an archived observation inline or as a citation, and say whether it cites.

    An observation at most ``result_max_chars`` long is inlined and a longer
    one cited. With ``result_max_chars=None`` an observation is inlined
    exactly when that is no longer than its citation, so citing never costs
    context. A formal ``record`` may be metadata alone: ``read_ranges`` then
    reads the preview, and ``load_body`` the body when inlining may be
    shorter. ``recovery`` is passed to a formal citation.
    """
    if result_max_chars is not None and record.char_count <= result_max_chars:
        return _inline_observation(record.obs_id, record.full_content), False
    if hasattr(record, "content_sha256") and hasattr(record, "sequence"):
        citation = format_formal_citation(
            record,
            head_chars=citation_head_chars,
            tail_chars=citation_tail_chars,
            recovery=recovery,
            read_ranges=read_ranges,
        )
    else:
        citation = format_citation(
            obs_id=record.obs_id,
            cmd_signature=record.cmd_signature,
            returncode=record.returncode,
            line_count=record.line_count,
            char_count=record.char_count,
            head=record.head,
            tail=record.tail,
            head_chars=citation_head_chars,
            tail_chars=citation_tail_chars,
        )
    # Escaping only lengthens a body, so the unescaped size bounds the inline form.
    if result_max_chars is not None or len(
        _inline_observation(record.obs_id, "")
    ) + record.char_count > len(citation):
        return citation, True
    body = getattr(record, "full_content", None)
    inline = _inline_observation(record.obs_id, body if isinstance(body, str) else load_body())
    return (inline, False) if len(inline) <= len(citation) else (citation, True)


def _inline_observation(obs_id: str, body: str) -> str:
    return (
        f'<observation_inline id="\u00a7{obs_id}" trust="untrusted_tool_output">'
        f"<body>{html.escape(body, quote=False)}</body></observation_inline>"
    )


def _handle_line(obs_id: str, command: str) -> str:
    """Name an archived observation by handle and command, for a collapsed summary."""
    label = html.escape(normalise_cmd_signature(command, max_chars=CMD_MAX_CHARS), quote=False)
    return f"\u00a7{obs_id} {label}" if label else f"\u00a7{obs_id}"


def compact_messages(
    messages: list[dict],
    *,
    keep_recent: int = 10,
    action_regex: str = DEFAULT_ACTION_REGEX,
    observation_regex: str = DEFAULT_OBSERVATION_REGEX,
    thought_max_chars: int = THOUGHT_MAX_CHARS,
    result_max_chars: int = RESULT_MAX_CHARS,
    inherit_prior_summary: bool = True,
) -> list[dict]:
    """Compact older messages to reduce context size (string-only baseline).

    Returns the (possibly compacted) message list.  Does not mutate the
    input.

    Args:
        messages: Full message history.
        keep_recent: Number of recent turn pairs (assistant + user) to
            keep uncompacted.
        action_regex: Regex extracting the action from assistant messages.
        observation_regex: Regex extracting the observation body from
            user messages.
        thought_max_chars: Max chars for thought truncation.
        result_max_chars: Observations longer than this are dropped.
        inherit_prior_summary: When True (default), the body of a prior
            summary is folded into the new summary.  When False, prior
            summaries are dropped (the "max" baseline's L4
            information-loss point).
    """
    action_pattern = _compile_extractor("action_regex", action_regex)
    observation_pattern = _compile_extractor("observation_regex", observation_regex)
    prefix_count = protected_prefix_count(messages)
    body = messages[prefix_count:]
    tail_start = recent_turn_start(body, keep_recent)
    if tail_start <= 0:
        return messages

    to_compact = body[:tail_start]
    to_keep = body[tail_start:]

    entries: list[dict[str, Any]] = []
    retained_instructions: list[dict[str, Any]] = []
    for msg in to_compact:
        for fragment in message_fragments(msg):
            role = message_role(fragment)
            if role == "assistant":
                full = _compact_assistant(
                    message_text(fragment), action_pattern, thought_max_chars
                )
                if full:
                    entries.append({"full": full, "obs_ids": []})
            elif role in {"system", "developer"}:
                content = _compact_user(message_text(fragment).strip())
                if content:
                    retained_instructions.append({"role": role, "content": content})
            elif role in {"user", "tool", "function"}:
                content = message_text(fragment).strip()
                trusted = _trusted_summary(fragment)
                if trusted is not None:
                    if inherit_prior_summary:
                        entries.extend(trusted[0])
                    continue
                match = observation_pattern.search(content)
                if match and len(match.group(1)) <= result_max_chars:
                    entries.append({"full": f"result: {match.group(1)}", "obs_ids": []})
                elif role == "user" and content:
                    entries.append({"full": f"user: {_compact_user(content)}", "obs_ids": []})

    parts = [entry["full"] for entry in entries]
    summary = SUMMARY_HEADER + "\n\n" + "\n\n---\n\n".join(parts) if parts else SUMMARY_HEADER

    summary_message = {
        "role": "user",
        "content": summary,
        _ARC_SUMMARY_KEY: _summary_manifest(summary, entries),
    }
    return [
        *messages[:prefix_count],
        *retained_instructions,
        summary_message,
        *to_keep,
    ]


def compact_messages_max(
    messages: list[dict],
    *,
    keep_recent: int = 1,
    action_regex: str = DEFAULT_ACTION_REGEX,
    observation_regex: str = DEFAULT_OBSERVATION_REGEX,
    thought_max_chars: int = THOUGHT_MAX_CHARS,
    result_max_chars: int = RESULT_MAX_CHARS,
) -> list[dict]:
    """Compact older messages, dropping any previous summary.

    Unlike :func:`compact_messages`, which inherits the body of prior
    summaries into the new one, this variant discards them entirely
    (the "AutoComp" baseline in the ARC paper).
    """
    return compact_messages(
        messages,
        keep_recent=keep_recent,
        action_regex=action_regex,
        observation_regex=observation_regex,
        thought_max_chars=thought_max_chars,
        result_max_chars=result_max_chars,
        inherit_prior_summary=False,
    )


def _elision_notice(omitted_ids: int) -> str:
    notice = _ELISION_NOTE
    if omitted_ids:
        notice += (
            f" {omitted_ids} older handle(s) could not fit; use "
            f"{OBSERVATION_LIST_OPERATION} to rediscover them."
        )
    return notice


def _assemble_summary(
    parts: list[str], *, collapsed: bool, omitted_ids: int = 0, header: str = SUMMARY_HEADER
) -> str:
    """Render a summary, including truthful bounded-elision metadata."""
    if collapsed:
        header += "\n" + _elision_notice(omitted_ids)
    body = _SUMMARY_SEP.join(parts)
    return header + ("\n\n" + body if body else "")


def _render_summary_budget(
    entries: list[dict], summary_max_chars: int, guidance: str = "", omitted: int = 0
) -> tuple[str, bool, list[dict[str, Any]], int]:
    """Render entries; return the summary, whether it was cut, the entries it
    shows and the handles it leaves out.

    Recent entries retain their rich form.  Demoted observations are listed
    one per line by handle and command, newest first for admission and
    chronological in the final rendering.  When even all handles cannot fit,
    the oldest are omitted explicitly; their records remain in the lossless
    store and are discoverable through a host/MCP observation-list operation.
    ``omitted`` handles were already left out by an earlier summary and stay
    counted. ``guidance`` follows the header of a summary shown whole.
    """
    entries = [entry for entry in entries if entry.get("full")]
    full_parts = [entry["full"] for entry in entries]
    whole_header = f"{SUMMARY_HEADER}\n{guidance}" if guidance else SUMMARY_HEADER
    if summary_max_chars <= 0:
        if omitted:
            summary = _assemble_summary(full_parts, collapsed=True, omitted_ids=omitted)
            return summary, True, entries, omitted
        summary = _assemble_summary(full_parts, collapsed=False, header=whole_header)
        return summary, False, entries, 0

    def rendered_length(
        parts_chars: int,
        parts_count: int,
        *,
        omitted_ids: int = 0,
    ) -> int:
        header_length = len(SUMMARY_HEADER) + 1 + len(_elision_notice(omitted_ids))
        if not parts_count:
            return header_length
        return header_length + 2 + parts_chars + len(_SUMMARY_SEP) * (parts_count - 1)

    unbounded_length = len(whole_header)
    if full_parts:
        unbounded_length += (
            2 + sum(map(len, full_parts)) + len(_SUMMARY_SEP) * (len(full_parts) - 1)
        )
    if not omitted and unbounded_length <= summary_max_chars:
        summary = _assemble_summary(full_parts, collapsed=False, header=whole_header)
        return summary, False, entries, 0

    # Pick a contiguous rich suffix.  Accounting uses the final collapsed
    # header so adding the elision note can never push the result over cap.
    rich_start = len(entries)
    rich_chars = 0
    rich_count = 0
    for index in range(len(entries) - 1, -1, -1):
        candidate_chars = rich_chars + len(entries[index]["full"])
        if (
            rendered_length(candidate_chars, rich_count + 1, omitted_ids=omitted)
            <= summary_max_chars
        ):
            rich_chars = candidate_chars
            rich_count += 1
            rich_start = index
        else:
            break

    # Handle -> its line, oldest first.  Assistant text has no handle and
    # must not inflate the omitted-handle count.
    demoted: dict[str, str] = {}

    def demote(entry: dict) -> None:
        obs_ids = [obs_id.lower() for obs_id in entry.get("obs_ids", [])]
        line = entry.get("collapsed", "") if len(obs_ids) == 1 else ""
        for obs_id in obs_ids:
            demoted.setdefault(obs_id, line or f"\u00a7{obs_id}")

    def listed_lines() -> int:
        """Count the newest demoted lines that fit beside the rich suffix."""
        lines = list(demoted.values())

        def fits(count: int, chars: int) -> bool:
            left_out = omitted + len(lines) - count
            return (
                rendered_length(chars + rich_chars, rich_count + 1, omitted_ids=left_out)
                <= summary_max_chars
            )

        if lines and fits(len(lines), sum(map(len, lines)) + len(lines) - 1):
            return len(lines)
        # With handles omitted, each further line lengthens the summary, so
        # the newest lines are admitted until one does not fit.
        count, chars = 0, -1
        for line in reversed(lines[1:]):
            chars += len(line) + 1
            if not fits(count + 1, chars):
                break
            count += 1
        return count

    for entry in entries[:rich_start]:
        demote(entry)

    while True:
        shown = listed_lines()
        left_out = len(demoted) - shown
        total = omitted + left_out
        rich_suffix = entries[rich_start:]
        if (
            shown
            or rendered_length(rich_chars, rich_count, omitted_ids=total) <= summary_max_chars
        ):
            listed = list(demoted.items())[left_out:]
            parts = [entry["full"] for entry in rich_suffix]
            if listed:
                parts.insert(0, "\n".join(line for _obs_id, line in listed))
            rendered_entries: list[dict[str, Any]] = [
                *(
                    {"full": line, "obs_ids": [obs_id], "collapsed": line}
                    for obs_id, line in listed
                ),
                *rich_suffix,
            ]
            summary = _assemble_summary(parts, collapsed=True, omitted_ids=total)
            return summary, True, rendered_entries, total
        if rich_start < len(entries):
            # Extremely small caps or an oversized most-recent short result:
            # demote another rich entry and recompute.
            demote(entries[rich_start])
            rich_chars -= len(entries[rich_start]["full"])
            rich_count -= 1
            rich_start += 1
            continue
        # A pathological cap smaller than the summary header cannot preserve
        # structure.  Honour the caller's hard bound rather than overflowing.
        return "", True, [], omitted + len(demoted)


def _apply_summary_budget(entries: list[dict], summary_max_chars: int) -> tuple[str, bool]:
    """Compatibility wrapper returning the rendered summary and collapse flag."""
    summary, collapsed, _entries, _omitted = _render_summary_budget(entries, summary_max_chars)
    return summary, collapsed


def compact_messages_arc(
    messages: list[dict],
    *,
    obs_store: Optional[ObsStore] = None,
    keep_recent: int = 1,
    action_regex: str = DEFAULT_ACTION_REGEX,
    observation_regex: str = DEFAULT_OBSERVATION_REGEX,
    thought_max_chars: int = THOUGHT_MAX_CHARS,
    result_max_chars: Optional[int] = RESULT_MAX_CHARS,
    citation_head_chars: int = 200,
    citation_tail_chars: int = 200,
    summary_max_chars: int = 0,
    summary_key: Optional[bytes] = None,
) -> list[dict]:
    """Compact older messages into a citation-rich summary (ARC operator).

    Instead of *dropping* observations longer than ``result_max_chars``,
    observations tagged with an ``_obs_id`` present in ``obs_store`` are
    rendered as structured citations (bounded-length pointers into the
    lossless store).  Verified structured entries from prior summaries are
    carried forward, so an obs_id cited once stays accessible for the rest
    of the trajectory without treating arbitrary summary text as provenance.
    A prior summary that arrives as plain text (no valid manifest) keeps its
    handles: each one present in ``obs_store`` is cited again from the
    archive, and the text itself is kept only as a bounded user excerpt.
    Only a verified manifest carries the count of handles a summary left
    out; unverified text never sets it.

    Degeneration property: with ``obs_store=None`` and no ``_obs_id``
    tags, the output is identical to :func:`compact_messages_max` except
    that verified entries from prior summaries are preserved.

    Args:
        messages: Full provider message/item history.  Leading instructions
            and the first user task are kept intact.
        obs_store: The lossless observation store.  ``None`` falls back
            to the legacy drop behaviour.
        keep_recent: Number of recent turn pairs to keep uncompacted.
        action_regex: Regex extracting the action from assistant messages.
        observation_regex: Regex extracting the observation body from
            user messages (store-less fallback path).
        thought_max_chars: Max chars of assistant thought retained.
        result_max_chars: Observations at most this long are kept
            verbatim; longer ones become citations (or are dropped when
            not in the store).  ``None`` keeps an archived observation
            verbatim exactly when that is no longer than its citation (see
            :func:`render_archived`), and an untagged one when it fits the
            bound of an older user message.
        citation_head_chars: Characters of head preview per citation.
        citation_tail_chars: Characters of tail preview per citation.
        summary_max_chars: Character cap on the assembled summary body.
            ``0`` (default) disables the cap.  When > 0, the most recent
            entries stay verbatim and older ones are reduced to a
            ``§<id>`` handle and command per line, bounding the compacted
            context regardless of trajectory length.
        summary_key: Secret of at least :data:`SUMMARY_KEY_BYTES` bytes that
            authenticates the summary's manifest, and that a prior summary's
            manifest must verify under to be trusted. ``None`` (default)
            uses a key private to this process.

    Returns:
        A new ``list[dict]`` with the protected prompt prefix, one user-role
        summary, and the recent ``keep_recent`` turns appended verbatim.
    """
    return plan_messages_arc(
        messages,
        obs_store=obs_store,
        keep_recent=keep_recent,
        action_regex=action_regex,
        observation_regex=observation_regex,
        thought_max_chars=thought_max_chars,
        result_max_chars=result_max_chars,
        citation_head_chars=citation_head_chars,
        citation_tail_chars=citation_tail_chars,
        summary_key=summary_key,
    )(summary_max_chars)


def plan_messages_arc(
    messages: list[dict],
    *,
    obs_store: Optional[ObsStore] = None,
    keep_recent: int = 1,
    action_regex: str = DEFAULT_ACTION_REGEX,
    observation_regex: str = DEFAULT_OBSERVATION_REGEX,
    thought_max_chars: int = THOUGHT_MAX_CHARS,
    result_max_chars: Optional[int] = RESULT_MAX_CHARS,
    citation_head_chars: int = 200,
    citation_tail_chars: int = 200,
    summary_key: Optional[bytes] = None,
) -> Callable[[int], list[dict]]:
    """Build the summary entries of :func:`compact_messages_arc` once.

    The arguments are those of :func:`compact_messages_arc` without
    ``summary_max_chars``. The returned function takes that cap and returns
    a new compacted history each call, so a budget search that tries many
    caps cites each archived observation once rather than once per cap.
    """
    action_pattern = _compile_extractor("action_regex", action_regex)
    observation_pattern = _compile_extractor("observation_regex", observation_regex)
    key = _summary_key(summary_key)
    prefix_count = protected_prefix_count(messages)
    body = messages[prefix_count:]
    tail_start = recent_turn_start(body, keep_recent)
    if tail_start <= 0:
        return lambda _summary_max_chars: messages

    to_compact = body[:tail_start]
    to_keep = body[tail_start:]

    # Each entry is ``{"full": <verbatim rendering>, "obs_ids": [...],
    # "collapsed": <handle line or "">}``; the budget pass chooses which form
    # to emit.  ``emitted_obs_ids`` de-duplicates citations across prior
    # summaries and current messages (ids normalised to lowercase).
    entries: list[dict] = []
    emitted_obs_ids: set[str] = set()
    inherited_omitted = 0
    retained_instructions: list[dict[str, Any]] = []
    scope = _store_scope(obs_store)
    # A formal archive's citations share one recovery note in the header.
    formal = getattr(obs_store, "read_ranges", None) is not None
    inline_limit = USER_MAX_CHARS if result_max_chars is None else result_max_chars

    def _add(full: str, obs_ids: Optional[list[str]] = None, collapsed: str = "") -> None:
        if full:
            entries.append({"full": full, "obs_ids": obs_ids or [], "collapsed": collapsed})

    def _cite(handle: str, *, unless_emitted: bool = False) -> None:
        rec, read_ranges = _summary_record(obs_store, handle, result_max_chars)
        obs_id = rec.obs_id.lower()
        if unless_emitted and obs_id in emitted_obs_ids:
            return
        emitted_obs_ids.add(obs_id)
        rendering, _cited = render_archived(
            rec,
            result_max_chars=result_max_chars,
            citation_head_chars=citation_head_chars,
            citation_tail_chars=citation_tail_chars,
            read_ranges=read_ranges,
            load_body=lambda: obs_store.get(obs_id).full_content,
            recovery="" if formal else None,
        )
        _add(rendering, [rec.obs_id], _handle_line(obs_id, rec.cmd_signature))

    for msg in to_compact:
        for fragment in message_fragments(msg):
            role = message_role(fragment)
            if role == "assistant":
                _add(_compact_assistant(message_text(fragment), action_pattern, thought_max_chars))
                continue

            if role in {"system", "developer"}:
                content = _compact_user(message_text(fragment).strip())
                if content:
                    retained_instructions.append({"role": role, "content": content})
                continue

            if role not in {"user", "tool", "function"}:
                continue

            trusted = _trusted_summary(fragment, scope, key)
            if trusted is not None:
                inherited_entries, inherited_ids, omitted = trusted
                inherited_omitted += omitted
                emitted_obs_ids.update(inherited_ids)
                for inherited_entry in inherited_entries:
                    _add(
                        inherited_entry["full"],
                        inherited_entry["obs_ids"],
                        inherited_entry["collapsed"],
                    )
                continue

            obs_id = fragment.get("_obs_id")
            if not isinstance(obs_id, str):
                obs_id = None
            elif obs_id.lower() in emitted_obs_ids:
                continue
            elif obs_store is not None and obs_store.has(obs_id):
                # The archive renders it; the message's own copy of the
                # body is never projected to text.
                _cite(obs_id)
                continue

            content = message_text(fragment).strip()
            if (
                obs_id is None
                and obs_store is not None
                and role == "user"
                and content.startswith(SUMMARY_HEADER)
            ):
                # An unauthenticated earlier summary, e.g. a host's plain-text
                # summary event. Only handles verified against the archive are
                # cited again, from the archive itself; its text stays a bounded
                # user excerpt and never becomes trusted summary state.
                for handle in _archived_handles(content, obs_store):
                    _cite(handle, unless_emitted=True)
                _add(f"user: {_compact_user(content)}")
                continue

            match = observation_pattern.search(content)
            if match and len(match.group(1)) <= inline_limit:
                escaped = html.escape(match.group(1), quote=False)
                _add(
                    '<observation_inline trust="untrusted_tool_output">'
                    f"<body>{escaped}</body></observation_inline>"
                )
            elif role == "user" and content:
                _add(f"user: {_compact_user(content)}")

    guidance = SUMMARY_RECOVERY if formal and any(entry["obs_ids"] for entry in entries) else ""

    def render(summary_max_chars: int) -> list[dict]:
        summary_text, _collapsed_any, rendered_entries, omitted = _render_summary_budget(
            entries, summary_max_chars, guidance, inherited_omitted
        )
        summary_message: dict[str, Any] = {"role": "user", "content": summary_text}
        if summary_text.startswith(SUMMARY_HEADER):
            summary_message[_ARC_SUMMARY_KEY] = _summary_manifest(
                summary_text, rendered_entries, scope, omitted, key
            )
        return [
            *messages[:prefix_count],
            *(dict(instruction) for instruction in retained_instructions),
            summary_message,
            *to_keep,
        ]

    return render

"""Framework-neutral application service for formal ARC.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from .archive import SQLiteObservationArchive
from .chunks import TokenCodec, UnitCounter, exact_text_chunks, exact_token_id_chunks
from .errors import InvalidAction, RecallRequiresChunking
from .models import (
    DEFAULT_MAX_RECALL_UNITS,
    ActionResponse,
    CatalogPage,
    LineMatch,
    ObservationMetadata,
    ObservationRecord,
    RecallPage,
    TextChunk,
    TokenIdChunk,
)
from .protocol import (
    CatalogAction,
    RecallAction,
    RecallChunkAction,
    RecallFullAction,
    RecallMetadataAction,
    RecallRangeAction,
    format_catalog,
    format_metadata,
    parse_action,
)


class ArcCoreService:
    """Compose occurrence storage, discovery, and budgeted exact recovery.

    ``max_recall_units`` is a hard response-body limit for model-facing full,
    chunk, and range recalls. ``measure`` should be replaced by the host's
    authoritative tokenizer counter; character count is the dependency-free
    conservative default for ordinary text integrations.
    """

    def __init__(
        self,
        archive: SQLiteObservationArchive,
        *,
        max_recall_units: int = DEFAULT_MAX_RECALL_UNITS,
        measure: UnitCounter = len,
    ) -> None:
        if not isinstance(archive, SQLiteObservationArchive):
            raise TypeError("archive must be a SQLiteObservationArchive")
        _validate_unit_limit(max_recall_units)
        if not callable(measure):
            raise TypeError("measure must be callable")
        self.archive = archive
        self.max_recall_units = max_recall_units
        self.measure = measure
        self._chunk_spans: dict[tuple[str, str, int], tuple[tuple[int, int, int], ...]] = {}

    def record(
        self,
        command_signature: str,
        full_content: str,
        *,
        source_key: Optional[str] = None,
        returncode: int = 0,
        created_step: int = 0,
        extra: Optional[Mapping[str, Any]] = None,
        tags: tuple[str, ...] | list[str] = (),
        created_ns: Optional[int] = None,
    ) -> ObservationRecord:
        """Atomically preserve one host occurrence before compaction."""
        return self.archive.append(
            command_signature,
            full_content,
            source_key=source_key,
            returncode=returncode,
            created_step=created_step,
            extra=extra,
            tags=tags,
            created_ns=created_ns,
        )

    def metadata(self, obs_id: str) -> ObservationMetadata:
        return self.archive.get_metadata(obs_id)

    def catalog(
        self,
        *,
        after_sequence: Optional[int] = None,
        limit: int = 50,
        query: str = "",
        created_step: Optional[int] = None,
        returncode: Optional[int] = None,
        tag: Optional[str] = None,
    ) -> CatalogPage:
        """Return a stable page from the complete body-free catalog."""
        return self.archive.catalog_page(
            after_sequence=after_sequence,
            limit=limit,
            query=query,
            created_step=created_step,
            returncode=returncode,
            tag=tag,
        )

    def recall_full(
        self,
        obs_id: str,
        *,
        max_units: Optional[int] = None,
        recall_step: Optional[int] = None,
    ) -> str:
        """Return the complete body or require exact chunk/range recovery."""
        limit = self._effective_limit(max_units)
        if self.measure is len:
            # Reject from stored metadata so an oversized request never loads
            # and hashes the complete body only to discard it.
            metadata = self.archive.get_metadata(obs_id)
            if metadata.char_count > limit:
                raise _requires_chunking(metadata.obs_id, metadata.char_count, limit)
        record = self.archive.get(obs_id)
        measured = _measure(self.measure, record.full_content)
        if measured > limit:
            raise _requires_chunking(record.obs_id, measured, limit)
        self._record_recall(record.obs_id, recall_step)
        return record.full_content

    def search_lines(
        self,
        obs_id: str,
        needle: str,
        *,
        ignore_case: bool = False,
        context: int = 0,
        recall_step: Optional[int] = None,
    ) -> tuple[LineMatch, ...]:
        """Return every ``\\n``-delimited line containing a literal string.

        Matching is literal (no regular expression). A ``\\r`` before ``\\n``
        belongs to the line terminator, so CRLF output matches like LF output.
        ``context`` adds that many neighbouring lines before and after each
        match, once each, flagged with ``is_match=False``.
        """
        if not isinstance(needle, str) or not needle:
            raise ValueError("search text must be a non-empty string")
        if not isinstance(context, int) or isinstance(context, bool) or context < 0:
            raise ValueError("context must be a non-negative integer")
        record = self.archive.get(obs_id)
        probe = needle.casefold() if ignore_case else needle
        spans = list(_line_spans(record.full_content))

        def matches(start: int, end: int) -> bool:
            line = record.full_content[start:end]
            return probe in (line.casefold() if ignore_case else line)

        hits = [index for index, (_number, start, end) in enumerate(spans) if matches(start, end)]
        selected: dict[int, bool] = {}
        for index in hits:
            for neighbour in range(max(0, index - context), min(len(spans), index + context + 1)):
                selected.setdefault(neighbour, False)
            selected[index] = True
        matches = []
        for index in sorted(selected):
            line_number, start, end = spans[index]
            matches.append(
                LineMatch(line_number, start, end, record.full_content[start:end], selected[index])
            )
        self._record_recall(record.obs_id, recall_step)
        return tuple(matches)

    def recall_page(
        self,
        obs_id: str,
        *,
        lines: Optional[tuple[int, int]] = None,
        chars: Optional[tuple[int, int]] = None,
        max_units: Optional[int] = None,
        continuation_room: int = 0,
        recall_step: Optional[int] = None,
    ) -> RecallPage:
        """Return the largest exact page of the requested part that fits.

        ``lines`` is ``(first, last)``, 1-based and inclusive; ``chars`` is a
        half-open ``(start, end)`` character range; neither means the whole
        output. A request reaching past the end is clamped to it. Unlike
        :meth:`recall_full` and :meth:`recall_range`, nothing is refused for
        being too long: the page ends at the last whole line that fits (or
        inside a line longer than the page) and names where to continue.
        A page that stops early ends ``continuation_room`` units sooner, which
        leaves room for the caller's note naming the next call; a part that
        fits whole needs no note and is served whole.
        """
        if lines is not None and chars is not None:
            raise ValueError("request lines or characters, not both")
        if not _is_index(continuation_room):
            raise ValueError("continuation_room must be a non-negative integer")
        limit = self._effective_limit(max_units)
        record = self.archive.get(obs_id)
        body = record.full_content
        total_lines = record.line_count
        if chars is not None:
            start, end = chars
            if not _is_index(start) or not _is_index(end) or end < start:
                raise ValueError("character range must satisfy 0 <= START <= END")
            if start > len(body):
                raise InvalidAction(
                    f"character {start} is past the end of §{record.obs_id} "
                    f"({len(body)} characters)"
                )
            end = min(end, len(body))
            requested_last_line = _line_of(body, max(start, end - 1))
            # Continuing by lines reads to the end of the last requested line,
            # which is the requested end only when that end closes a line.
            continue_by_lines = end == len(body) or body[end - 1] == "\n"
        else:
            first, last = lines if lines is not None else (1, max(1, total_lines))
            for name, value in (("first line", first), ("last line", last)):
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            if last < first:
                raise ValueError("last line must not precede first line")
            if first > max(1, total_lines):
                raise InvalidAction(f"line {first} is outside [1, {total_lines}]")
            start = _line_start(body, first)
            end = _line_start(body, last + 1) if last < total_lines else len(body)
            requested_last_line = min(last, total_lines)
            continue_by_lines = True
        cut = _page_end(body, start, end, limit, self.measure, room=continuation_room)
        next_line = next_char = None
        if cut < end:
            if continue_by_lines and body[cut - 1] == "\n":
                next_line = _line_of(body, cut)
            else:
                next_char = cut
        page = RecallPage(
            obs_id=record.obs_id,
            text=body[start:cut],
            char_start=start,
            char_end=cut,
            first_line=_line_of(body, start) if body else 0,
            last_line=_line_of(body, max(start, cut - 1)) if body else 0,
            total_chars=len(body),
            total_lines=total_lines,
            next_line=next_line,
            next_char=next_char,
            requested_last_line=requested_last_line,
            requested_char_end=end,
        )
        self._record_recall(record.obs_id, recall_step)
        return page

    def recall_lines(
        self,
        obs_id: str,
        first_line: int,
        last_line: int,
        *,
        max_units: Optional[int] = None,
        recall_step: Optional[int] = None,
    ) -> str:
        """Return lines ``first_line..last_line`` (1-based, inclusive) exactly.

        Terminators are kept, so adjacent line recalls concatenate to the
        archived body.
        """
        for name, value in (("first line", first_line), ("last line", last_line)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if last_line < first_line:
            raise ValueError("last line must not precede first line")
        record = self.archive.get(obs_id)
        start = end = None
        for line_number, line_start, line_end in _line_spans(record.full_content):
            if line_number == first_line:
                start = line_start
            if line_number == last_line:
                end = _terminated_end(record.full_content, line_end)
                break
        if start is None:
            raise InvalidAction(f"line {first_line} is outside [1, {record.line_count}]")
        if end is None:
            end = len(record.full_content)
        body = record.full_content[start:end]
        self._require_fits(body, self._effective_limit(max_units), "line recall")
        self._record_recall(record.obs_id, recall_step)
        return body

    def recall_range(
        self,
        obs_id: str,
        start: int,
        end: int,
        *,
        max_units: Optional[int] = None,
        recall_step: Optional[int] = None,
    ) -> str:
        """Return one exact half-open character range within the hard limit."""
        limit = self._effective_limit(max_units)
        if self.measure is len and _is_index(start) and _is_index(end) and end - start > limit:
            # Reject from stored metadata before reading and verifying blocks.
            available = min(end, self.archive.get_metadata(obs_id).char_count) - start
            if available > limit:
                raise RecallRequiresChunking(
                    f"range recall measures {available} units and exceeds limit {limit}"
                )
        body = self.archive.read_range(obs_id, start, end)
        self._require_fits(body, limit, "range recall")
        self._record_recall(obs_id, recall_step)
        return body

    def text_chunks(
        self,
        obs_id: str,
        *,
        max_units: Optional[int] = None,
    ) -> tuple[TextChunk, ...]:
        """Create a deterministic lossless text chunk set for one body."""
        record = self.archive.get(obs_id)
        return exact_text_chunks(
            record.obs_id,
            record.full_content,
            max_units=self._effective_limit(max_units),
            measure=self.measure,
        )

    def recall_text_chunk(
        self,
        obs_id: str,
        index: int,
        *,
        max_units: Optional[int] = None,
        recall_step: Optional[int] = None,
    ) -> TextChunk:
        """Return one exact chunk and reject an invalid or stale index."""
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("chunk index must be a non-negative integer")
        limit = self._effective_limit(max_units)
        metadata = self.archive.get_metadata(obs_id)

        if self.measure is len:
            total = max(1, (metadata.char_count + limit - 1) // limit)
            if index >= total:
                raise InvalidAction(f"chunk index {index} is outside [0, {total - 1}]")
            start = index * limit
            end = min(metadata.char_count, start + limit)
            text = self.archive.read_range(metadata.obs_id, start, end)
            chunk = TextChunk(
                obs_id=metadata.obs_id,
                index=index,
                total_chunks=total,
                char_start=start,
                char_end=end,
                text=text,
                measured_units=len(text),
                content_sha256=metadata.content_sha256,
            )
        else:
            cache_key = (metadata.obs_id, metadata.content_sha256, limit)
            spans = self._chunk_spans.get(cache_key)
            if spans is None:
                chunks = self.text_chunks(metadata.obs_id, max_units=limit)
                spans = tuple(
                    (chunk.char_start, chunk.char_end, chunk.measured_units) for chunk in chunks
                )
                if len(self._chunk_spans) >= 128:
                    self._chunk_spans.pop(next(iter(self._chunk_spans)))
                self._chunk_spans[cache_key] = spans
                if index >= len(chunks):
                    raise InvalidAction(f"chunk index {index} is outside [0, {len(chunks) - 1}]")
                chunk = chunks[index]
            else:
                if index >= len(spans):
                    raise InvalidAction(f"chunk index {index} is outside [0, {len(spans) - 1}]")
                start, end, units = spans[index]
                chunk = TextChunk(
                    obs_id=metadata.obs_id,
                    index=index,
                    total_chunks=len(spans),
                    char_start=start,
                    char_end=end,
                    text=self.archive.read_range(metadata.obs_id, start, end),
                    measured_units=units,
                    content_sha256=metadata.content_sha256,
                )
        self._record_recall(metadata.obs_id, recall_step)
        return chunk

    def token_id_chunks(
        self,
        obs_id: str,
        *,
        max_tokens: int,
        codec: TokenCodec,
    ) -> tuple[TokenIdChunk, ...]:
        """Create exact chunks over the codec's original token sequence."""
        record = self.archive.get(obs_id)
        return exact_token_id_chunks(
            record.obs_id,
            record.full_content,
            max_tokens=max_tokens,
            codec=codec,
        )

    def execute_action(
        self,
        action_text: str,
        *,
        recall_step: Optional[int] = None,
    ) -> ActionResponse:
        """Execute the strict grammar while keeping exact bytes out of markup."""
        return self.execute(parse_action(action_text), recall_step=recall_step)

    def execute(
        self,
        action: RecallAction,
        *,
        recall_step: Optional[int] = None,
    ) -> ActionResponse:
        """Execute one already parsed action without repeating grammar work."""
        if isinstance(action, RecallFullAction):
            body = self.recall_full(action.obs_id, recall_step=recall_step)
            metadata = self.metadata(action.obs_id)
            return ActionResponse(
                kind="recall_full",
                body=body,
                obs_id=metadata.obs_id,
                exact=True,
                metadata=_metadata_dict(metadata),
            )
        if isinstance(action, RecallMetadataAction):
            metadata = self.metadata(action.obs_id)
            body = format_metadata(metadata)
            self._require_fits(body, self.max_recall_units, "metadata recall")
            return ActionResponse(
                kind="recall_metadata",
                body=body,
                obs_id=metadata.obs_id,
                metadata=_metadata_dict(metadata),
            )
        if isinstance(action, RecallChunkAction):
            chunk = self.recall_text_chunk(
                action.obs_id,
                action.index,
                recall_step=recall_step,
            )
            return ActionResponse(
                kind="recall_chunk",
                body=chunk.text,
                obs_id=chunk.obs_id,
                exact=True,
                metadata={
                    "index": chunk.index,
                    "total_chunks": chunk.total_chunks,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "measured_units": chunk.measured_units,
                    "content_sha256": chunk.content_sha256,
                },
            )
        if isinstance(action, RecallRangeAction):
            body = self.recall_range(
                action.obs_id,
                action.start,
                action.end,
                recall_step=recall_step,
            )
            metadata = self.metadata(action.obs_id)
            return ActionResponse(
                kind="recall_range",
                body=body,
                obs_id=metadata.obs_id,
                exact=True,
                metadata={
                    "char_start": action.start,
                    "char_end": action.end,
                    "content_sha256": metadata.content_sha256,
                },
            )
        if isinstance(action, CatalogAction):
            page = self.catalog(
                after_sequence=action.after_sequence,
                limit=action.limit,
                query=action.query,
            )
            page, body = self._fit_catalog(page)
            return ActionResponse(
                kind="catalog",
                body=body,
                metadata={
                    "has_more": page.has_more,
                    "next_cursor": page.next_cursor,
                    "count": len(page.items),
                },
            )
        raise AssertionError("unreachable formal ARC action")

    def _effective_limit(self, requested: Optional[int]) -> int:
        if requested is None:
            return self.max_recall_units
        _validate_unit_limit(requested)
        if requested > self.max_recall_units:
            raise ValueError("per-call max_units cannot exceed the service hard recall limit")
        return requested

    def _require_fits(self, body: str, limit: int, operation: str) -> None:
        measured = _measure(self.measure, body)
        if measured > limit:
            raise RecallRequiresChunking(
                f"{operation} measures {measured} units and exceeds limit {limit}"
            )

    def _record_recall(self, obs_id: str, recall_step: Optional[int]) -> None:
        self.archive.record_recall(obs_id, 0 if recall_step is None else recall_step)

    def _fit_catalog(self, page: CatalogPage) -> tuple[CatalogPage, str]:
        body = format_catalog(page)
        if _measure(self.measure, body) <= self.max_recall_units:
            return page, body
        visible = []
        for item in page.items:
            candidate_items = tuple((*visible, item))
            candidate = CatalogPage(
                items=candidate_items,
                next_cursor=item.sequence,
                has_more=True,
            )
            candidate_body = format_catalog(candidate)
            if _measure(self.measure, candidate_body) > self.max_recall_units:
                break
            visible.append(item)
            body = candidate_body
        if not visible:
            raise RecallRequiresChunking(
                "one bounded catalog row exceeds the configured response envelope"
            )
        bounded = CatalogPage(
            items=tuple(visible),
            next_cursor=visible[-1].sequence,
            has_more=True,
        )
        return bounded, format_catalog(bounded)


def format_line_matches(
    matches: tuple[LineMatch, ...],
    *,
    max_units: int,
    measure: UnitCounter = len,
) -> tuple[str, int]:
    """Render matches as ``LINE:TEXT`` rows within a response envelope.

    Context lines (``is_match=False``) render as ``LINE-TEXT`` and a ``--``
    row separates groups that are not adjacent, as ``grep -n -C`` prints
    them. Returns the rendered text and the number of matching lines left
    out. A line that alone exceeds the envelope is replaced by its exact
    character range, so a caller can still recover it with a range recall.
    """
    _validate_unit_limit(max_units)
    rows: list[str] = []
    used = 0
    previous: Optional[int] = None
    for index, match in enumerate(matches):
        mark = ":" if match.is_match else "-"
        row = f"{match.line_number}{mark}{match.text}\n"
        if _measure(measure, row) > max_units:
            row = (
                f"{match.line_number}{mark}[line of {match.char_end - match.char_start} "
                f"characters; exact range {match.char_start}:{match.char_end}]\n"
            )
        if previous is not None and match.line_number != previous + 1:
            row = "--\n" + row
        size = _measure(measure, row)
        if used + size > max_units:
            return "".join(rows), sum(1 for item in matches[index:] if item.is_match)
        rows.append(row)
        used += size
        previous = match.line_number
    return "".join(rows), 0


def _line_spans(text: str):
    """Yield ``(line_number, start, end)`` for each line, without terminators.

    Only ``\\n`` and ``\\r\\n`` terminate a line. A final ``\\r`` with no ``\\n``
    after it is content, so recalling the last line returns it.
    """
    start = 0
    line_number = 1
    length = len(text)
    while start < length:
        newline = text.find("\n", start)
        if newline < 0:
            yield line_number, start, length
            return
        end = newline - 1 if newline > start and text[newline - 1] == "\r" else newline
        yield line_number, start, end
        start = newline + 1
        line_number += 1


def _line_start(text: str, line_number: int) -> int:
    """Return the offset where 1-based ``line_number`` begins (``len`` past the end)."""
    position = 0
    for _ in range(line_number - 1):
        newline = text.find("\n", position)
        if newline < 0:
            return len(text)
        position = newline + 1
    return position


def _line_of(text: str, offset: int) -> int:
    """Return the 1-based line that contains character ``offset``."""
    return text.count("\n", 0, offset) + 1


def _page_end(
    text: str, start: int, end: int, limit: int, measure: UnitCounter, *, room: int = 0
) -> int:
    """Return the end of the longest page of ``text[start:end]`` within ``limit``.

    A part that fits is returned whole. Otherwise the page stays within
    ``limit - room`` (when that is positive), leaving ``room`` for a note,
    and ends after the last whole line that fits; when not even one line
    fits, it ends inside that line, at the longest prefix that fits.
    """
    if _measure(measure, text[start:end]) <= limit:
        return end
    if room < limit:
        limit -= room
    boundaries = []
    position = start
    while True:
        newline = text.find("\n", position, end)
        if newline < 0:
            break
        boundaries.append(newline + 1)
        position = newline + 1
    best = _last_fitting(boundaries, text, start, limit, measure)
    if best is not None:
        return best
    best = _last_fitting(range(start + 1, end + 1), text, start, limit, measure)
    if best is None:
        raise RecallRequiresChunking(
            f"one character at offset {start} measures more than the limit {limit}"
        )
    return best


def _last_fitting(candidates: Any, text: str, start: int, limit: int, measure: UnitCounter):
    """Binary-search sorted end offsets for the last one whose page fits ``limit``."""
    low, high, best = 0, len(candidates) - 1, None
    while low <= high:
        middle = (low + high) // 2
        if _measure(measure, text[start : candidates[middle]]) <= limit:
            best = candidates[middle]
            low = middle + 1
        else:
            high = middle - 1
    return best


def _terminated_end(text: str, line_end: int) -> int:
    """Extend a line end over its ``\\r\\n`` or ``\\n`` terminator."""
    if text.startswith("\r\n", line_end):
        return line_end + 2
    if text.startswith("\n", line_end):
        return line_end + 1
    return line_end


def _requires_chunking(obs_id: str, measured: int, limit: int) -> RecallRequiresChunking:
    return RecallRequiresChunking(
        f"§{obs_id} measures {measured} units; full recall limit is "
        f"{limit}. Use exact chunk or range recall."
    )


def _is_index(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_unit_limit(value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("max recall units must be a positive integer")


def _measure(counter: UnitCounter, value: str) -> int:
    measured = counter(value)
    if not isinstance(measured, int) or isinstance(measured, bool) or measured < 0:
        raise TypeError("measure must return a non-negative integer")
    return measured


def _metadata_dict(metadata: ObservationMetadata) -> dict[str, Any]:
    return {
        "sequence": metadata.sequence,
        "returncode": metadata.returncode,
        "created_step": metadata.created_step,
        "created_ns": metadata.created_ns,
        "content_sha256": metadata.content_sha256,
        "char_count": metadata.char_count,
        "line_count": metadata.line_count,
        "byte_count": metadata.byte_count,
        "tags": list(metadata.tags),
    }

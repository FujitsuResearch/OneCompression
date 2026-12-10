"""Byte-exact UTF-8 standard streams and files for compaction entry points.

Agent hosts exchange hook payloads, citations, and recalled bodies with these
commands through pipes as UTF-8. Python otherwise encodes pipe text with the
locale code page (for example cp932 on Japanese Windows) and translates
``"\\n"`` to ``"\\r\\n"`` on Windows, which corrupts the section sign in
observation IDs and makes recall output differ from the archived bytes. The
files these commands write (configuration, exports, host settings, plugins)
are UTF-8 with LF line ends on every platform too.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, TextIO


def use_utf8_stdio() -> None:
    """Make stdout and stderr exact UTF-8.

    Hosts read both as UTF-8: stdout carries results and recalled bodies,
    stderr the notes that name the next recall command. stderr escapes a
    character UTF-8 cannot encode (a lone surrogate) instead of failing.
    stdin is read through its byte buffer (:func:`read_stdin_bytes`), so its
    codec does not matter. Streams replaced by a test harness or an
    embedding host may lack ``reconfigure``; they are left untouched.
    """
    for stream, errors in ((sys.stdout, "strict"), (sys.stderr, "backslashreplace")):
        reconfigure: Any = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", newline="\n", errors=errors)


def read_stdin_bytes() -> bytes:
    """Read all of stdin as bytes, independent of the text layer's codec."""
    buffer = getattr(sys.stdin, "buffer", None)
    if buffer is not None:
        return buffer.read()
    return sys.stdin.read().encode("utf-8")


def read_stdin_utf8() -> str:
    """Read stdin as strict UTF-8, accepting an optional byte-order mark."""
    return read_stdin_bytes().decode("utf-8-sig")


def write_stdout_exact(text: str) -> None:
    """Write text as UTF-8 bytes without newline translation."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    sys.stdout.flush()
    buffer.write(text.encode("utf-8"))
    buffer.flush()


def write_text_atomically(
    path: Path,
    content: str | Callable[[TextIO], Any],
    *,
    overwrite: bool = True,
    private: bool = False,
) -> Any:
    """Write ``path`` whole or not at all, and durably.

    The text, or what the function ``content`` writes to the stream it is
    given (its result is returned), goes to a temporary file beside ``path``
    that is flushed to disk before it takes ``path``'s place. Without
    ``overwrite`` it takes the place only if ``path`` does not exist, even
    when another writer creates it meanwhile; otherwise ``FileExistsError``
    is raised. A new file is its owner's alone; a replaced one keeps its
    mode unless ``private``. A link at ``path`` is followed, so it stays a
    link. Missing directories are created.
    """
    path = path.resolve() if path.is_symlink() else path
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            result = content(stream) if callable(content) else stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if not overwrite:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise FileExistsError(f"{path} already exists") from exc
        else:
            # mkstemp made the file private; a replaced file may have been shared.
            if not private and path.exists():
                os.chmod(temporary, path.stat().st_mode & 0o777)
            os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def _fsync_directory(path: Path) -> None:
    """Flush a directory entry to disk where the platform allows it (not Windows)."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "read_stdin_bytes",
    "read_stdin_utf8",
    "use_utf8_stdio",
    "write_stdout_exact",
    "write_text_atomically",
]

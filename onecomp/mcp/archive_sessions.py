"""Process- and host-local leases for persistent MCP compaction archives.

SQLite serializes writes, but two live agent sessions must not share one
archive because their recall budgets and message histories are independent.
This module combines an in-process registry with a non-blocking OS file lock
and releases both when the corresponding compaction resource closes.

Copyright 2025-2026 Fujitsu Ltd.

Author: Yuma Ichikawa
"""

import errno
import os
import threading
from pathlib import Path
from typing import Dict, Optional

from ..compaction import ArcEngine, CompactionRunner

if os.name == "nt":
    import msvcrt

    def _try_lock(descriptor: int) -> None:
        # Byte 0 is locked even when the file is empty; the region may lie
        # beyond end of file on Windows.
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)

    def _unlock(descriptor: int) -> None:
        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(descriptor: int) -> None:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(descriptor: int) -> None:
        fcntl.flock(descriptor, fcntl.LOCK_UN)


_LOCK_HELD_ERRNOS = {errno.EACCES, errno.EAGAIN, getattr(errno, "EDEADLOCK", errno.EDEADLK)}
_ACTIVE_ARCHIVE_LOCK = threading.RLock()
_ACTIVE_ARCHIVES: Dict[str, "ArchiveLease"] = {}


class ArchiveLease:
    """One idempotently releasable archive lease."""

    def __init__(self, path: str, descriptor: int) -> None:
        self.path = path
        self._descriptor = descriptor
        self._released = False

    def release(self) -> None:
        """Release this lease once, even when close paths race."""
        with _ACTIVE_ARCHIVE_LOCK:
            if self._released:
                return
            if _ACTIVE_ARCHIVES.get(self.path) is self:
                del _ACTIVE_ARCHIVES[self.path]
            try:
                _unlock(self._descriptor)
            finally:
                os.close(self._descriptor)
            self._released = True


class _LeasedArchiveMixin:
    _archive_lease: Optional[ArchiveLease] = None

    def attach_archive_lease(self, lease: Optional[ArchiveLease]) -> None:
        """Attach the lease acquired before this resource was constructed."""
        self._archive_lease = lease

    def close(self) -> None:
        """Close the resource and always release its process-local lease."""
        try:
            super().close()
        finally:
            if self._archive_lease is not None:
                self._archive_lease.release()


class ManagedCompactionRunner(_LeasedArchiveMixin, CompactionRunner):
    """Formal session runner that releases its archive lease on close."""


class ManagedArcEngine(_LeasedArchiveMixin, ArcEngine):
    """Compatibility engine that releases its archive lease on close."""


def _archive_key(path: str) -> str:
    # Spellings of one file (relative, trailing dot on Windows, case) share
    # one registry entry and one lock file.
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def archive_lock_path(path: str) -> Path:
    """Return the lock file kept beside an archive a session has reserved."""
    return Path(_archive_key(path) + ".onecomp.lock")


def reserve_archive(path: Optional[str]) -> Optional[ArchiveLease]:
    """Reserve ``path`` for one active MCP session across local processes."""
    if path is None:
        return None
    path = _archive_key(path)
    with _ACTIVE_ARCHIVE_LOCK:
        if path in _ACTIVE_ARCHIVES:
            raise ValueError(
                "wal_path is already active in another compaction session; "
                "close that session before resuming it"
            )
        lock_path = archive_lock_path(path)
        lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(lock_path, flags, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(descriptor, 0o600)
            _try_lock(descriptor)
        except OSError as exc:
            os.close(descriptor)
            if exc.errno in _LOCK_HELD_ERRNOS:
                raise ValueError(
                    "wal_path is already active in another compaction process; "
                    "close that session before resuming it"
                ) from exc
            raise
        lease = ArchiveLease(path, descriptor)
        _ACTIVE_ARCHIVES[path] = lease
        return lease

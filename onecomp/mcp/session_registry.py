"""Thread-safe, tenant-bound, expiring registry for state-referenced MCP tools.

Copyright 2025-2026 Fujitsu Ltd.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from logging import getLogger
from typing import Dict, Generic, Iterator, Optional, TypeVar
from uuid import uuid4

ResourceT = TypeVar("ResourceT")

#: Longest tenant name, so a binding stays a short, comparable label.
MAX_TENANT_CHARS = 256

logger = getLogger(__name__)


@dataclass
class _SessionMetadata:
    tenant_id: str
    token_hash: str
    auth_required: bool
    created_monotonic: float
    expires_monotonic: float
    ttl_seconds: int
    last_access_monotonic: float
    lock: threading.RLock = field(default_factory=threading.RLock)


@dataclass(frozen=True)
class SessionHandle:
    session_id: str
    session_token: str
    tenant_id: str
    expires_in_seconds: int
    auth_required: bool


class SessionRegistry(Generic[ResourceT]):
    """Own resources with capacity, TTL, tenant, token, and close serialization.

    A capacity or idle TTL of ``0`` means unlimited; the operator chooses any
    finite value. An expired session is closed when its deadline passes, even
    if no further request arrives, so the resources it holds (for example an
    archive lease another process waits for) are released on time.
    """

    def __init__(self, *, max_sessions: int = 0) -> None:
        self.max_sessions = _non_negative("max_sessions", max_sessions)
        self.resources: Dict[str, ResourceT] = {}
        self._metadata: Dict[str, _SessionMetadata] = {}
        self._lock = threading.RLock()
        self._reaper: Optional[threading.Timer] = None
        self._reaper_deadline = math.inf

    def create(
        self,
        resource: ResourceT,
        *,
        tenant_id: str = "default",
        ttl_seconds: int = 0,
        require_token: bool = True,
    ) -> SessionHandle:
        validate_tenant(tenant_id)
        _non_negative("ttl_seconds", ttl_seconds)
        if not isinstance(require_token, bool):
            raise TypeError("require_token must be a boolean")
        raw_token = secrets.token_urlsafe(32)
        self.cleanup_expired()
        now = time.monotonic()
        with self._lock:
            self._require_capacity_locked()
            session_id = uuid4().hex[:12]
            while session_id in self.resources:
                session_id = uuid4().hex[:12]
            self.resources[session_id] = resource
            self._metadata[session_id] = _SessionMetadata(
                tenant_id=tenant_id,
                token_hash=_hash_token(raw_token),
                auth_required=require_token,
                created_monotonic=now,
                expires_monotonic=_expiry(now, ttl_seconds),
                ttl_seconds=ttl_seconds,
                last_access_monotonic=now,
            )
            self._schedule_reaper_locked()
        return SessionHandle(
            session_id=session_id,
            session_token=raw_token,
            tenant_id=tenant_id,
            expires_in_seconds=ttl_seconds,
            auth_required=require_token,
        )

    def check_capacity(self) -> None:
        """Close expired sessions, then refuse if no new session fits.

        A caller that builds a resource with side effects, such as an archive
        file, checks first so that a refused start creates nothing.
        """
        self.cleanup_expired()
        with self._lock:
            self._require_capacity_locked()

    def _require_capacity_locked(self) -> None:
        if self.max_sessions and len(self.resources) >= self.max_sessions:
            raise ValueError(
                f"Session limit reached ({self.max_sessions}). Close an unused session."
            )

    @contextmanager
    def lease(
        self,
        session_id: str,
        *,
        session_token: Optional[str] = None,
        tenant_id: str = "default",
    ) -> Iterator[ResourceT]:
        """Serialize one operation against close and refresh idle expiry."""
        metadata, resource = self._acquire(
            session_id,
            session_token=session_token,
            tenant_id=tenant_id,
        )
        try:
            yield resource
        finally:
            metadata.lock.release()

    def get(
        self,
        session_id: str,
        *,
        session_token: Optional[str] = None,
        tenant_id: str = "default",
    ) -> ResourceT:
        """Compatibility lookup. Prefer ``lease`` for multi-step operations."""
        metadata, resource = self._acquire(
            session_id,
            session_token=session_token,
            tenant_id=tenant_id,
        )
        metadata.lock.release()
        return resource

    def close(
        self,
        session_id: str,
        *,
        session_token: Optional[str] = None,
        tenant_id: str = "default",
    ) -> ResourceT:
        """Remove a resource atomically and wait for an active lease."""
        _validate_session_id(session_id)
        validate_tenant(tenant_id)
        with self._lock:
            metadata = self._metadata.get(session_id)
            resource = self.resources.get(session_id)
            self._authorize(metadata, session_token, tenant_id)
            assert metadata is not None and resource is not None
            del self._metadata[session_id]
            del self.resources[session_id]
        metadata.lock.acquire()
        try:
            _close_resource(resource)
        finally:
            metadata.lock.release()
        return resource

    def close_all(self) -> None:
        with self._lock:
            detached = self._detach_all_locked()
            self._schedule_reaper_locked()
        self._close_detached(detached)

    def cleanup_expired(self) -> int:
        with self._lock:
            detached = self._detach_expired_locked(time.monotonic())
        self._close_detached(detached)
        return len(detached)

    def _schedule_reaper_locked(self) -> None:
        """Arm one timer for the earliest idle deadline; refreshed leases only move it later."""
        deadline = min(
            (metadata.expires_monotonic for metadata in self._metadata.values()),
            default=math.inf,
        )
        if (
            self._reaper is not None
            and self._reaper_deadline <= deadline
            and not math.isinf(deadline)
        ):
            return
        if self._reaper is not None:
            self._reaper.cancel()
            self._reaper = None
        self._reaper_deadline = deadline
        if math.isinf(deadline):
            return
        # A wait longer than the platform's maximum raises in the timer
        # thread; an early wake finds nothing expired and arms the next timer.
        interval = min(max(0.0, deadline - time.monotonic()), threading.TIMEOUT_MAX)
        timer = threading.Timer(interval, self._reap)
        timer.daemon = True
        self._reaper = timer
        timer.start()

    def _reap(self) -> None:
        with self._lock:
            if self._reaper is not threading.current_thread():
                return
            self._reaper = None
            self._reaper_deadline = math.inf
        try:
            self.cleanup_expired()
        # A background timer is a process boundary: a resource that fails to
        # close must not stop later sessions from being reaped.
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Closing an expired MCP session failed")
        with self._lock:
            self._schedule_reaper_locked()

    def _acquire(
        self,
        session_id: str,
        *,
        session_token: Optional[str],
        tenant_id: str,
    ) -> tuple[_SessionMetadata, ResourceT]:
        _validate_session_id(session_id)
        validate_tenant(tenant_id)
        self.cleanup_expired()
        with self._lock:
            metadata = self._metadata.get(session_id)
            resource = self.resources.get(session_id)
            self._authorize(metadata, session_token, tenant_id)
            assert metadata is not None and resource is not None
        metadata.lock.acquire()
        with self._lock:
            if (
                self._metadata.get(session_id) is not metadata
                or self.resources.get(session_id) is not resource
            ):
                metadata.lock.release()
                raise ValueError("Unknown session_id or invalid session credentials")
            now = time.monotonic()
            metadata.last_access_monotonic = now
            metadata.expires_monotonic = _expiry(now, metadata.ttl_seconds)
            return metadata, resource

    @staticmethod
    def _authorize(
        metadata: Optional[_SessionMetadata],
        session_token: Optional[str],
        tenant_id: str,
    ) -> None:
        valid = metadata is not None and metadata.tenant_id == tenant_id
        if valid and metadata.auth_required:
            supplied_hash = _hash_token(session_token or "")
            valid = hmac.compare_digest(metadata.token_hash, supplied_hash)
        if not valid:
            raise ValueError("Unknown session_id or invalid session credentials")

    def _detach_expired_locked(
        self,
        now: float,
    ) -> list[tuple[_SessionMetadata, ResourceT]]:
        expired_ids = [
            session_id
            for session_id, metadata in self._metadata.items()
            if now >= metadata.expires_monotonic
        ]
        return self._detach_locked(expired_ids)

    def _detach_all_locked(self) -> list[tuple[_SessionMetadata, ResourceT]]:
        return self._detach_locked(list(self._metadata))

    def _detach_locked(
        self,
        session_ids: list[str],
    ) -> list[tuple[_SessionMetadata, ResourceT]]:
        detached: list[tuple[_SessionMetadata, ResourceT]] = []
        for session_id in session_ids:
            metadata = self._metadata.pop(session_id, None)
            resource = self.resources.pop(session_id, None)
            if metadata is not None and resource is not None:
                detached.append((metadata, resource))
        return detached

    @staticmethod
    def _close_detached(detached: list[tuple[_SessionMetadata, ResourceT]]) -> None:
        first_error: BaseException | None = None
        for metadata, resource in detached:
            metadata.lock.acquire()
            try:
                _close_resource(resource)
            # Deliberately include cancellation and interrupts: every detached
            # resource must receive close before the first failure is re-raised.
            except BaseException as exc:  # pylint: disable=broad-exception-caught
                if first_error is None:
                    first_error = exc
            finally:
                metadata.lock.release()
        if first_error is not None:
            raise first_error


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validate_session_id(value: object) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 12
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("Unknown session_id or invalid session credentials")


def validate_tenant(value: object, name: str = "tenant_id") -> None:
    """Refuse ``value`` unless it is a tenant name a session can be bound to."""
    if not isinstance(value, str) or not value or len(value) > MAX_TENANT_CHARS:
        raise ValueError(f"{name} must be a non-empty string up to {MAX_TENANT_CHARS} characters")


def _close_resource(resource: object) -> None:
    close = getattr(resource, "close", None)
    if callable(close):
        close()


__all__ = ["MAX_TENANT_CHARS", "SessionHandle", "SessionRegistry", "validate_tenant"]


def _non_negative(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (0 = unlimited)")
    return value


def _expiry(now: float, ttl_seconds: int) -> float:
    return now + ttl_seconds if ttl_seconds else math.inf

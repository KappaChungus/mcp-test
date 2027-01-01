"""In-memory TTL cache with bounded capacity using only the Python standard library."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")
T = TypeVar("T")


class TTLCache(Generic[K, V]):
    """A bounded in-memory cache where entries expire after a per-key TTL.

    Entries are stored in insertion/update order (FIFO eviction). When the cache
    reaches ``max_size`` on insertion of a new key, expired entries are purged
    first; if the cache is still full, the oldest remaining entry is evicted.

    Expiration checks use the inclusive boundary ``now >= expires_at`` so an
    entry is treated as expired at the exact expiration timestamp.
    """

    def __init__(
        self,
        max_size: int = 100,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize the cache.

        Args:
            max_size: Maximum number of entries allowed in the cache. Must be > 0.
            clock: Zero-argument callable returning current monotonic time in seconds.

        Raises:
            ValueError: If ``max_size`` is less than or equal to 0.
        """
        if max_size <= 0:
            raise ValueError("max_size must be greater than 0")
        self._max_size = max_size
        self._clock = clock
        self._entries: OrderedDict[K, tuple[V, float]] = OrderedDict()

    def set(self, key: K, value: V, ttl_seconds: float) -> None:
        """Store ``value`` under ``key`` with a time-to-live in seconds.

        Overwriting an existing key updates its value and expiration timestamp
        and moves it to the newest position without triggering eviction.

        Args:
            key: Cache key.
            value: Value to store.
            ttl_seconds: Lifetime in seconds from the current clock reading. Must be > 0.

        Raises:
            ValueError: If ``ttl_seconds`` is less than or equal to 0.
        """
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than 0")

        if key in self._entries:
            expires_at = self._clock() + ttl_seconds
            self._entries[key] = (value, expires_at)
            self._entries.move_to_end(key)
            return

        if len(self._entries) >= self._max_size:
            self.purge_expired()
            if len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)

        expires_at = self._clock() + ttl_seconds
        self._entries[key] = (value, expires_at)

    def get(self, key: K, default: T | None = None) -> V | T | None:
        """Retrieve the value for ``key`` if present and unexpired.

        If the key has expired (``now >= expires_at``), it is removed from the
        cache and ``default`` is returned.

        Args:
            key: Cache key to look up.
            default: Value to return if the key is missing or expired.

        Returns:
            The cached value if present and unexpired, otherwise ``default``.
        """
        entry = self._entries.get(key)
        if entry is None:
            return default

        value, expires_at = entry
        if self._clock() >= expires_at:
            del self._entries[key]
            return default

        return value

    def delete(self, key: K) -> bool:
        """Remove ``key`` from the cache if present.

        This removes the underlying entry even if it has already expired and
        returns ``True`` whenever a stored entry was removed.

        Args:
            key: Cache key to remove.

        Returns:
            ``True`` if the key was present and removed, ``False`` otherwise.
        """
        if key in self._entries:
            del self._entries[key]
            return True
        return False

    def purge_expired(self) -> int:
        """Remove all expired entries (``now >= expires_at``) from the cache.

        Returns:
            The number of expired entries removed.
        """
        now = self._clock()
        expired_keys = [
            key for key, (_, expires_at) in self._entries.items() if now >= expires_at
        ]
        for key in expired_keys:
            del self._entries[key]
        return len(expired_keys)

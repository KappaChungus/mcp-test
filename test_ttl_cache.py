"""Unit tests for TTLCache using a deterministic fake clock."""

from __future__ import annotations

import pytest

from ttl_cache import TTLCache


class FakeClock:
    """Deterministic monotonic clock helper for tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds

    def set_time(self, timestamp: float) -> None:
        self._now = timestamp


def test_set_get_and_missing_defaults() -> None:
    clock = FakeClock(start=100.0)
    cache: TTLCache[str, object] = TTLCache(max_size=10, clock=clock)

    assert cache.get("missing") is None
    assert cache.get("missing", "fallback") == "fallback"

    cache.set("a", 42, ttl_seconds=10.0)
    assert cache.get("a") == 42
    assert cache.get("a", "fallback") == 42


def test_expiry_boundary_exact_and_after() -> None:
    clock = FakeClock(start=10.0)
    cache: TTLCache[str, str] = TTLCache(max_size=5, clock=clock)

    cache.set("k1", "v1", ttl_seconds=5.0)  # expires_at == 15.0
    clock.set_time(14.999)
    assert cache.get("k1") == "v1"

    # Exact boundary: now == expires_at -> expired and removed
    clock.set_time(15.0)
    assert clock() == 15.0
    assert cache.get("k1", "gone") == "gone"
    assert cache.delete("k1") is False

    # Past boundary: now > expires_at -> expired and removed
    cache.set("k2", "v2", ttl_seconds=5.0)  # expires_at == 20.0
    clock.set_time(22.0)
    assert cache.get("k2") is None
    assert cache.get("k2", "expired") == "expired"
    assert cache.delete("k2") is False


def test_overwrite_updates_value_ttl_and_order_without_evicting() -> None:
    clock = FakeClock(start=0.0)
    cache: TTLCache[str, str] = TTLCache(max_size=2, clock=clock)

    cache.set("a", "v1", ttl_seconds=5.0)
    cache.set("b", "v2", ttl_seconds=20.0)

    # Cache is full; overwriting "a" must not evict "b" and must refresh "a"
    # and move it to the newest position (newer than "b").
    clock.advance(3.0)
    cache.set("a", "v1-updated", ttl_seconds=10.0)  # expires_at == 13.0

    assert cache.get("a") == "v1-updated"
    assert cache.get("b") == "v2"

    # Old TTL for "a" (5.0) has passed, new TTL (13.0) has not.
    clock.advance(3.0)  # now == 6.0
    assert cache.get("a") == "v1-updated"

    # Inserting "c" when both "a" and "b" are live must evict the oldest ("b").
    cache.set("c", "v3", ttl_seconds=10.0)
    assert cache.get("b") is None
    assert cache.get("a") == "v1-updated"
    assert cache.get("c") == "v3"


def test_eviction_purges_expired_before_evicting_live() -> None:
    clock = FakeClock(start=0.0)
    cache: TTLCache[str, str] = TTLCache(max_size=2, clock=clock)

    cache.set("old", "expired-soon", ttl_seconds=5.0)
    cache.set("keep", "stays-alive", ttl_seconds=20.0)

    clock.advance(5.0)  # "old" is now at exact expiry boundary
    cache.set("new", "fresh", ttl_seconds=20.0)

    assert cache.get("old") is None
    assert cache.get("keep") == "stays-alive"
    assert cache.get("new") == "fresh"

    # Now both "keep" and "new" are live; inserting "third" evicts oldest ("keep").
    cache.set("third", "value", ttl_seconds=20.0)
    assert cache.get("keep") is None
    assert cache.get("new") == "fresh"
    assert cache.get("third") == "value"


def test_eviction_purges_newer_expired_entry_saving_older_live_entry() -> None:
    clock = FakeClock(start=0.0)
    cache: TTLCache[str, str] = TTLCache(max_size=2, clock=clock)

    cache.set("older_live", "alive", ttl_seconds=100.0)
    cache.set("newer_exp", "short", ttl_seconds=5.0)

    clock.advance(5.0)
    cache.set("fresh", "new", ttl_seconds=50.0)

    # Purging "newer_exp" frees a slot, so "older_live" is preserved.
    assert cache.get("newer_exp") is None
    assert cache.get("older_live") == "alive"
    assert cache.get("fresh") == "new"


def test_delete_behavior() -> None:
    clock = FakeClock(start=0.0)
    cache: TTLCache[str, str] = TTLCache(max_size=5, clock=clock)

    assert cache.delete("missing") is False

    cache.set("a", "v1", ttl_seconds=10.0)
    assert cache.delete("a") is True
    assert cache.get("a") is None
    assert cache.delete("a") is False

    # Calling delete on a stored but already-expired entry removes it and returns True.
    cache.set("exp", "v2", ttl_seconds=2.0)
    clock.advance(5.0)
    assert cache.delete("exp") is True
    assert cache.delete("exp") is False
    assert cache.purge_expired() == 0


def test_purge_expired() -> None:
    clock = FakeClock(start=0.0)
    cache: TTLCache[str, str] = TTLCache(max_size=5, clock=clock)

    assert cache.purge_expired() == 0

    cache.set("a", "1", ttl_seconds=5.0)
    cache.set("b", "2", ttl_seconds=10.0)
    cache.set("c", "3", ttl_seconds=15.0)

    clock.advance(4.0)  # none expired yet
    assert cache.purge_expired() == 0

    clock.advance(6.0)  # now == 10.0: "a" expired, "b" at exact boundary, "c" live
    assert cache.purge_expired() == 2
    assert cache.purge_expired() == 0

    assert cache.get("a") is None
    assert cache.get("b") is None
    assert cache.get("c") == "3"


@pytest.mark.parametrize("bad_max_size", [0, -1, -100])
def test_invalid_max_size_raises(bad_max_size: int) -> None:
    with pytest.raises(ValueError, match="max_size"):
        TTLCache(max_size=bad_max_size)


@pytest.mark.parametrize("bad_ttl", [0, 0.0, -0.001, -5.0])
def test_invalid_ttl_raises(bad_ttl: float) -> None:
    cache: TTLCache[str, str] = TTLCache(max_size=5, clock=FakeClock())
    with pytest.raises(ValueError, match="ttl_seconds"):
        cache.set("k", "v", ttl_seconds=bad_ttl)

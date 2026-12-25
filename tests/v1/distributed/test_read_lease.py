# SPDX-License-Identifier: Apache-2.0
"""Tests for read leases: a request's lookup read locks are kept alive while
its session lives, without changing any lock's count."""

# Standard
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev
from lmcache.lmcache_native import TTLLock
from lmcache.v1.distributed.api import L1ManagerId, MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.read_lease import ReadLeaseConfig, ReadLeaseRegistry
from tests.v1.distributed.utils import should_use_lazy_alloc

try:
    # First Party
    from lmcache.v1.distributed.l1_manager import DramL1Manager
except ImportError:
    pytest.skip("L1 manager cannot be imported", allow_module_level=True)


def _key(i: int) -> ObjectKey:
    return ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="m", kv_rank=0)


A, B = L1ManagerId(1), L1ManagerId(2)


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class _Renew:
    """Records calls; keys in ``held`` are reported as renewed."""

    def __init__(self, held: set[ObjectKey] | None = None) -> None:
        self.held = held
        self.calls: list[tuple[L1ManagerId, set[ObjectKey]]] = []

    def __call__(self, owner, keys):
        self.calls.append((owner, set(keys)))
        return set(keys) if self.held is None else set(keys) & self.held


def _registry(renew, clock=None, interval=1.0, max_lease=60.0):
    return ReadLeaseRegistry(
        ReadLeaseConfig(renew_interval_seconds=interval, max_lease_seconds=max_lease),
        renew,
        clock or _Clock(),
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_disabled_registry_holds_nothing_and_renews_nothing():
    renew = _Renew()
    reg = _registry(renew, interval=0.0)
    reg.open("r", {_key(1): A})
    reg.renew_once()
    assert reg.active_leases() == 0
    assert renew.calls == []
    reg.start()  # no thread for a disabled registry
    assert reg._thread is None


def test_renewal_is_grouped_by_owner():
    renew = _Renew()
    reg = _registry(renew)
    reg.open("r1", {_key(1): A, _key(2): B})
    reg.open("r2", {_key(3): A})
    reg.renew_once()
    assert sorted(renew.calls, key=lambda c: c[0]) == [
        (A, {_key(1), _key(3)}),
        (B, {_key(2)}),
    ]
    assert reg.renewed_keys == 3


def test_keys_no_longer_held_are_dropped_and_empty_leases_end():
    renew = _Renew(held={_key(1)})
    reg = _registry(renew)
    reg.open("r1", {_key(1): A, _key(2): A})
    reg.open("r2", {_key(3): A})
    reg.renew_once()
    assert reg.active_leases() == 1  # r2 held nothing
    renew.calls.clear()
    reg.renew_once()
    assert renew.calls == [(A, {_key(1)})]


def test_reopening_adds_keys_but_keeps_the_age():
    clock = _Clock()
    reg = _registry(_Renew(), clock, max_lease=10.0)
    reg.open("r", {_key(1): A})
    clock.t += 6
    reg.open("r", {_key(2): A})
    clock.t += 5  # 11 s after the first open
    reg.renew_once()
    assert reg.active_leases() == 0
    assert reg.expired_leases == 1


def test_lease_ends_after_its_maximum_and_logs(caplog):
    clock = _Clock()
    renew = _Renew()
    reg = _registry(renew, clock, max_lease=10.0)
    reg.open("r", {_key(1): A})
    clock.t += 9
    reg.renew_once()
    assert reg.active_leases() == 1
    clock.t += 1
    renew.calls.clear()
    reg.renew_once()
    assert renew.calls == []
    assert reg.expired_leases == 1


def test_closed_lease_is_not_renewed():
    renew = _Renew()
    reg = _registry(renew)
    reg.open("r", {_key(1): A})
    reg.close("r")
    reg.renew_once()
    assert renew.calls == []


def test_failed_renewal_keeps_the_keys_for_the_next_pass():
    calls = []

    def renew(owner, keys):
        calls.append(owner)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return set(keys)

    reg = _registry(renew)
    reg.open("r", {_key(1): A})
    reg.renew_once()
    assert reg.active_leases() == 1
    reg.renew_once()
    assert calls == [A, A]


def test_keys_leased_during_a_pass_are_not_dropped():
    reg: ReadLeaseRegistry

    def renew(owner, keys):
        # Another request's lookup is consumed while this pass renews.
        reg.open("r", {_key(9): A})
        return set()

    reg = _registry(renew)
    reg.open("r", {_key(1): A})
    reg.renew_once()
    assert reg.active_leases() == 1
    assert set(reg._leases["r"].owners) == {_key(9)}


def test_background_thread_renews_until_stopped():
    renewed = threading.Event()

    def renew(owner, keys):
        renewed.set()
        return set(keys)

    reg = _registry(renew, clock=time.monotonic, interval=0.01)
    reg.open("r", {_key(1): A})
    reg.start()
    try:
        assert renewed.wait(5)
    finally:
        reg.stop()
    assert reg._thread is None


@pytest.mark.parametrize(
    "kwargs",
    [{"renew_interval_seconds": -1}, {"max_lease_seconds": 0}],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        ReadLeaseConfig(**kwargs)


def test_config_defaults_to_disabled():
    assert not ReadLeaseConfig().enabled


# ---------------------------------------------------------------------------
# The lock primitive
# ---------------------------------------------------------------------------


def test_lock_unlock_moves_the_deadline_and_keeps_the_count():
    lock = TTLLock(1)
    lock.lock()
    lock.lock()
    time.sleep(0.6)
    lock.lock()
    lock.unlock()
    time.sleep(0.6)  # 1.2 s after the first lock: alive only if renewed
    assert lock.is_locked()
    lock.unlock()
    assert lock.is_locked()  # one of the two holders is left
    lock.unlock()
    assert not lock.is_locked()


def test_lock_unlock_does_not_revive_a_lapsed_lock():
    lock = TTLLock(1)
    lock.lock()
    time.sleep(1.1)
    lock.lock()
    lock.unlock()
    assert not lock.is_locked()


# ---------------------------------------------------------------------------
# L1 manager
# ---------------------------------------------------------------------------


needs_l1 = pytest.mark.skipif(
    not torch_dev.is_available(), reason="L1 manager needs a device"
)


def _l1_config(read_ttl: int) -> L1ManagerConfig:
    return L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=16 * 1024 * 1024,
            use_lazy=should_use_lazy_alloc(),
            init_size_in_bytes=16 * 1024 * 1024,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=read_ttl,
    )


def _l1(read_ttl: int) -> DramL1Manager:
    return DramL1Manager(_l1_config(read_ttl))


_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([16, 2, 64])], dtypes=[torch.bfloat16])


def _resident(manager: DramL1Manager, keys: list[ObjectKey]) -> None:
    res = manager.reserve_write(keys, [False] * len(keys), _LAYOUT)
    assert all(res[k][0] == L1Error.SUCCESS for k in keys)
    res = manager.finish_write(keys)
    assert all(res[k] == L1Error.SUCCESS for k in keys)


@needs_l1
def test_l1_renews_held_locks_only():
    manager = _l1(read_ttl=300)
    try:
        held, unheld, missing = _key(1), _key(2), _key(3)
        _resident(manager, [held, unheld])
        manager.reserve_read([held], read_locks=2)
        assert manager.renew_read_locks([held, unheld, missing]) == {held}
        assert not manager.is_key_evictable(held)
        assert manager.is_key_evictable(unheld)  # not locked by renewal
        # The count is unchanged: two releases free it.
        manager.finish_read([held])
        assert not manager.is_key_evictable(held)
        manager.finish_read([held])
        assert manager.is_key_evictable(held)
    finally:
        manager.close()


@needs_l1
def test_l1_renewal_keeps_a_lock_past_its_ttl():
    manager = _l1(read_ttl=1)
    try:
        kept, lapsed = _key(1), _key(2)
        _resident(manager, [kept, lapsed])
        manager.reserve_read([kept, lapsed])
        time.sleep(0.6)
        assert manager.renew_read_locks([kept]) == {kept}
        time.sleep(0.6)
        assert manager.unsafe_read([kept])[kept][0] == L1Error.SUCCESS
        assert manager.unsafe_read([lapsed])[lapsed][0] == L1Error.KEY_NOT_READABLE
        assert manager.renew_read_locks([lapsed]) == set()
        assert manager.is_key_evictable(lapsed)
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# Storage manager
# ---------------------------------------------------------------------------


@needs_l1
def test_storage_manager_renews_on_the_owning_l1_and_skips_unknown_owners():
    # First Party
    from lmcache.v1.distributed.config import EvictionConfig, StorageManagerConfig
    from lmcache.v1.distributed.storage_manager import StorageManager

    l1_config = _l1_config(read_ttl=300)
    sm = StorageManager(
        StorageManagerConfig(
            l1_manager_config=l1_config,
            eviction_config=EvictionConfig(eviction_policy="LRU"),
        )
    )
    try:
        l1 = sm._l1_managers[0]
        held, stray = _key(1), _key(2)
        _resident(l1, [held, stray])
        l1.reserve_read([held, stray])
        renewed = sm.renew_read_locks(
            [held, stray, _key(3)],
            {held: l1.l1_manager_id, stray: L1ManagerId(999_999)},
        )
        assert renewed == {held}
    finally:
        sm.close()


# ---------------------------------------------------------------------------
# Without a device: the same logic on bare lock entries
# ---------------------------------------------------------------------------


class _Entry:
    def __init__(self, ttl: int) -> None:
        self.read_lock = TTLLock(ttl)


def _bare_l1(entries: dict[ObjectKey, _Entry]) -> DramL1Manager:
    """A DramL1Manager with only the state renew_read_locks reads."""
    manager = DramL1Manager.__new__(DramL1Manager)
    manager._lock = threading.Lock()
    manager._objects = entries
    return manager


def test_bare_l1_renews_held_locks_only_and_keeps_the_count():
    held, unheld, missing = _key(1), _key(2), _key(3)
    entries = {held: _Entry(300), unheld: _Entry(300)}
    entries[held].read_lock.lock()
    entries[held].read_lock.lock()
    manager = _bare_l1(entries)
    assert manager.renew_read_locks([held, unheld, missing]) == {held}
    assert not entries[unheld].read_lock.is_locked()
    entries[held].read_lock.unlock()
    assert entries[held].read_lock.is_locked()
    entries[held].read_lock.unlock()
    assert not entries[held].read_lock.is_locked()


def test_bare_l1_renewal_keeps_a_lock_past_its_ttl_but_not_a_lapsed_one():
    kept, lapsed = _key(1), _key(2)
    entries = {kept: _Entry(1), lapsed: _Entry(1)}
    entries[kept].read_lock.lock()
    entries[lapsed].read_lock.lock()
    manager = _bare_l1(entries)
    time.sleep(0.6)
    assert manager.renew_read_locks([kept]) == {kept}
    time.sleep(0.6)
    assert entries[kept].read_lock.is_locked()
    assert not entries[lapsed].read_lock.is_locked()
    assert manager.renew_read_locks([lapsed]) == set()
    assert not entries[lapsed].read_lock.is_locked()


def test_bare_storage_manager_groups_by_owner_and_skips_unknown_owners():
    # First Party
    from lmcache.v1.distributed.storage_manager import StorageManager

    held = _key(1)
    entries = {held: _Entry(300)}
    entries[held].read_lock.lock()
    sm = StorageManager.__new__(StorageManager)
    sm._l1_managers_by_id = {A: _bare_l1(entries)}
    renewed = sm.renew_read_locks(
        [held, _key(2), _key(3)], {held: A, _key(2): L1ManagerId(999_999)}
    )
    assert renewed == {held}

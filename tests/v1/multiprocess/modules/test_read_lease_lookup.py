# SPDX-License-Identifier: Apache-2.0
"""Tests for the read lease the lookup module opens for a consumed lookup and
ends with the request's session."""

# Standard
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
    PrefetchResult,
)
from lmcache.v1.distributed.read_lease import ReadLeaseConfig
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager

REQUEST_ID = "req-leased"
CHUNK_SIZE = 256
NUM_CHUNKS = 3
OWNER = L1ManagerId(11)
OWNERS = {
    ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="m", kv_rank=0): OWNER
    for i in range(2)
}
LEASE = ReadLeaseConfig(renew_interval_seconds=30.0, max_lease_seconds=600.0)


def _module(lease: ReadLeaseConfig | None = LEASE):
    token_hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    ctx = MagicMock()
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry = LayoutDescRegistry()
    ctx.layout_desc_registry.register(
        "m", 1, MemoryLayoutDesc([], []), CHUNK_SIZE, "blake3"
    )
    ctx.session_manager = SessionManager(token_hasher, cleanup_interval=None)
    ctx.storage_manager.renew_read_locks.side_effect = lambda keys, owners: set(keys)
    ctx.storage_manager.submit_prefetch_task.return_value = PrefetchHandle(
        prefetch_request_id=7,
        external_request_id=REQUEST_ID,
        total_requested_keys=NUM_CHUNKS,
        submit_time=0.0,
    )
    module = LookupModule(ctx, read_lease=lease)
    num_tokens = NUM_CHUNKS * CHUNK_SIZE
    key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(num_tokens)),
        start=0,
        end=num_tokens,
        request_id=REQUEST_ID,
    )
    module.lookup(key, 1)
    return module, ctx


def _consume(module, ctx) -> None:
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(NUM_CHUNKS, 2)],
        l1_hit_cells=[Bitmap(NUM_CHUNKS, 2)],
        l2_hit_cells=[Bitmap(NUM_CHUNKS)],
        l1_owners=OWNERS,
    )
    assert module.query_prefetch_status(REQUEST_ID).restorable_hit_tokens == (
        2 * CHUNK_SIZE
    )


def test_consumed_lookup_is_leased_until_its_session_ends():
    module, ctx = _module()
    try:
        _consume(module, ctx)
        assert module.report_status()["active_read_leases"] == 1

        module._read_leases.renew_once()
        ctx.storage_manager.renew_read_locks.assert_called_once()
        keys, owners = ctx.storage_manager.renew_read_locks.call_args.args
        assert set(keys) == set(OWNERS)
        assert owners == {k: OWNER for k in keys}
        # Renewal never takes or releases a lock.
        ctx.storage_manager.finish_read.assert_not_called()

        module.end_session(REQUEST_ID)
        assert module.report_status()["active_read_leases"] == 0
        ctx.storage_manager.renew_read_locks.reset_mock()
        module._read_leases.renew_once()
        ctx.storage_manager.renew_read_locks.assert_not_called()
    finally:
        module.close()


def test_unconsumed_lookup_is_not_leased_and_is_still_abandoned():
    module, ctx = _module()
    try:
        assert module.report_status()["active_read_leases"] == 0
        module.end_session(REQUEST_ID)
        ctx.storage_manager.abandon_prefetch_task.assert_called_once()
        module._read_leases.renew_once()
        ctx.storage_manager.renew_read_locks.assert_not_called()
    finally:
        module.close()


def test_leases_are_off_by_default():
    module, ctx = _module(lease=None)
    try:
        _consume(module, ctx)
        assert "active_read_leases" not in module.report_status()
        assert module._read_leases is None
        assert module._end_read_lease not in ctx.session_manager.destroy_listeners
        ctx.storage_manager.renew_read_locks.assert_not_called()
    finally:
        module.close()


def test_renew_interval_must_be_below_every_read_ttl():
    lease = ReadLeaseConfig(renew_interval_seconds=60.0)
    lease.check_read_ttls([300, 600])
    with pytest.raises(ValueError, match="read TTL"):
        lease.check_read_ttls([300, 60])
    ReadLeaseConfig().check_read_ttls([1])  # disabled: nothing to check


def test_server_config_parses_the_lease_flags():
    # Standard
    import argparse

    # First Party
    from lmcache.v1.multiprocess.config import (
        add_mp_server_args,
        parse_args_to_mp_server_config,
    )

    def parse(argv):
        parser = argparse.ArgumentParser()
        add_mp_server_args(parser)
        return parse_args_to_mp_server_config(parser.parse_args(argv))

    default = parse([])
    assert default.read_lease_renew_interval_seconds == 0.0
    assert default.max_read_lease_seconds == 1800.0
    cfg = parse(
        ["--read-lease-renew-interval-seconds", "30", "--max-read-lease-seconds", "900"]
    )
    assert cfg.read_lease_renew_interval_seconds == 30.0
    assert cfg.max_read_lease_seconds == 900.0


def test_close_stops_renewing_and_unhooks_the_session_listener():
    module, ctx = _module()
    module.close()
    assert module._end_read_lease not in ctx.session_manager.destroy_listeners

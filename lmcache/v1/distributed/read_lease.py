# SPDX-License-Identifier: Apache-2.0
"""Read leases: keep a request's lookup read locks alive until it reads them.

A lookup read-locks the objects it hit, and each lock lapses after the L1's
read TTL. A request that waits longer than that between its lookup and its
retrieve (a long queue, a preempted request) finds its objects evictable or
gone, and recomputes what it had already found.

A lease ties those locks to the request instead of to a fixed time: while the
lease is open, a background thread renews the deadline of every leased lock
that is still held. Renewal never changes a lock's count, so the retrieve and
``free_lookup_locks`` release exactly what they release today, and a lock
that has already lapsed or been released stays lapsed or released. A lease
ends when its request's session ends, and in any case after
``max_lease_seconds``, so a client that disappears cannot pin memory beyond
that bound.
"""

# Standard
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import L1ManagerId, ObjectKey

logger = init_logger(__name__)

#: Renews the deadline of the given keys' read locks on one L1 and returns
#: the keys whose lock was still held (and so was renewed).
RenewFn = Callable[[L1ManagerId, list[ObjectKey]], set[ObjectKey]]


@dataclass
class ReadLeaseConfig:
    """When and for how long leased read locks are renewed."""

    renew_interval_seconds: float = 0.0
    """How often leased locks are renewed. 0 disables leases."""

    max_lease_seconds: float = 1800.0
    """A lease ends this long after it was opened, even if its request is
    still alive."""

    def __post_init__(self) -> None:
        if self.renew_interval_seconds < 0:
            raise ValueError(
                "read lease renew interval must be >= 0, got "
                f"{self.renew_interval_seconds}"
            )
        if self.max_lease_seconds <= 0:
            raise ValueError(
                f"max read lease must be > 0, got {self.max_lease_seconds}"
            )

    @property
    def enabled(self) -> bool:
        return self.renew_interval_seconds > 0

    def check_read_ttls(self, read_ttls_seconds: list[float]) -> None:
        """Reject a renew interval that is not below every L1's read TTL.

        Raises:
            ValueError: Leases are enabled and a lock could lapse between two
                renewals.
        """
        if not self.enabled or not read_ttls_seconds:
            return
        shortest = min(read_ttls_seconds)
        if self.renew_interval_seconds >= shortest:
            raise ValueError(
                f"read lease renew interval {self.renew_interval_seconds}s "
                f"must be below the L1 read TTL ({shortest}s)"
            )


@dataclass
class _Lease:
    opened_at: float
    owners: dict[ObjectKey, L1ManagerId] = field(default_factory=dict)


class ReadLeaseRegistry:
    """The open leases, and the thread that renews them.

    Thread-safe. ``open`` and ``close`` are cheap (a dict update); the
    renewal runs on its own thread and calls ``renew`` once per L1 per pass.
    """

    def __init__(
        self,
        config: ReadLeaseConfig,
        renew: RenewFn,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._renew = renew
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: dict[str, _Lease] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.renewed_keys = 0
        self.expired_leases = 0

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="lmcache-read-lease", daemon=True
        )
        self._thread.start()
        logger.info(
            "Read leases enabled: renew every %.1fs, at most %.0fs per lease",
            self._config.renew_interval_seconds,
            self._config.max_lease_seconds,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def open(self, lease_id: str, owners: Mapping[ObjectKey, L1ManagerId]) -> None:
        """Lease the read locks ``owners`` maps to their L1s, for ``lease_id``.

        Opening an open lease adds the keys; its age is kept, so repeated
        lookups of one request cannot extend it past ``max_lease_seconds``.
        """
        if not self.enabled or not owners:
            return
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                lease = self._leases[lease_id] = _Lease(opened_at=self._clock())
            lease.owners.update(owners)

    def close(self, lease_id: str) -> None:
        """End ``lease_id``'s lease. Its locks keep their current deadline."""
        if not self.enabled:
            return
        with self._lock:
            self._leases.pop(lease_id, None)

    def active_leases(self) -> int:
        with self._lock:
            return len(self._leases)

    def renew_once(self) -> None:
        """Renew every open lease's held locks; drop lapsed keys and leases."""
        now = self._clock()
        by_owner: dict[L1ManagerId, set[ObjectKey]] = defaultdict(set)
        attempted: dict[str, set[ObjectKey]] = {}
        with self._lock:
            for lease_id in list(self._leases):
                lease = self._leases[lease_id]
                if now - lease.opened_at >= self._config.max_lease_seconds:
                    del self._leases[lease_id]
                    self.expired_leases += 1
                    logger.warning(
                        "Read lease of %s ended after %.0fs without its request "
                        "ending; %d locks keep their current deadline",
                        lease_id,
                        now - lease.opened_at,
                        len(lease.owners),
                    )
                    continue
                attempted[lease_id] = set(lease.owners)
                for key, owner in lease.owners.items():
                    by_owner[owner].add(key)
        held: set[ObjectKey] = set()
        for owner, keys in by_owner.items():
            try:
                held |= self._renew(owner, list(keys))
            except Exception:
                logger.exception("Read lease renewal failed on L1 %s", owner)
                # Keep the keys: the next pass retries them.
                held |= keys
        self.renewed_keys += len(held)
        with self._lock:
            for lease_id, tried in attempted.items():
                lease = self._leases.get(lease_id)
                if lease is None:
                    continue
                # A key released or lapsed since it was leased cannot be
                # renewed back; stop carrying it. Keys leased during this
                # pass were not tried and are kept.
                lease.owners = {
                    k: o
                    for k, o in lease.owners.items()
                    if k in held or k not in tried
                }
                if not lease.owners:
                    del self._leases[lease_id]

    def _run(self) -> None:
        while not self._stop.wait(self._config.renew_interval_seconds):
            try:
                self.renew_once()
            except Exception:
                logger.exception("Read lease renewal pass failed")

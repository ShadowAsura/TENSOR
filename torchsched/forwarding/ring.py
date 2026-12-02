"""
Forward jobs to the next scheduler around a ring.
"""

from __future__ import annotations

from collections.abc import Sequence
from random import Random

from torchsched.topology import ring_order
from torchsched.types.models import Job, NodeId


class RingForwarding:
    """
    Send a job to the next live node on the ring, wrapping around.

    By default the ring is `topology.ring_order` over the live members, so
    the ring closes around dead and departed nodes and takes in new ones.
    Built with `StableRing` and the same seed, the next node is always a
    neighbor.

    With an explicit `order` (the legacy layout, with static membership),
    the ring is that fixed order instead.

    A lap ends when the next node has already tried the job on this lap, so
    a job visits each scheduler at most once per lap. The next node must be
    a neighbor.

    With `hold > 0`, a node keeps a job that fits nowhere for about `hold`
    seconds before passing it on, instead of passing it on at once. Held
    jobs can still be placed when capacity appears, and a hop is not wasted
    on a view that is about to change. Without it, a job in a saturated
    cluster circulates continuously and most traffic is forwarding.
    `jitter` spreads the hold uniformly over `hold * (1 +- jitter)`.
    """

    name = "ring"

    def __init__(
        self,
        order: Sequence[NodeId] | None = None,
        *,
        seed: int = 0,
        hold: float = 0.0,
        jitter: float = 0.0,
    ):
        if hold < 0:
            raise ValueError("hold must be nonnegative")
        if not 0 <= jitter <= 1:
            raise ValueError("jitter must be between 0 and 1")
        self.seed = seed
        self._hold = hold
        self._jitter = jitter
        self._rng = Random(f"ring-hold-{seed}")
        self._successor: dict[NodeId, NodeId] | None = None
        if order is not None:
            if len(set(order)) != len(order):
                raise ValueError("ring order must not repeat nodes")
            self._successor = {
                node: order[(index + 1) % len(order)] for index, node in enumerate(order)
            }

    def hold(self, job: Job) -> float:
        """
        How long a node keeps a job it cannot place before forwarding it.
        """
        if self._jitter == 0:
            return self._hold
        return self._hold * (1 + self._jitter * (2 * self._rng.random() - 1))

    def next_hop(
        self,
        job: Job,
        visited: Sequence[NodeId],
        neighbors: frozenset[NodeId],
        live: frozenset[NodeId],
        links: frozenset[NodeId] = frozenset(),
    ) -> NodeId | None:
        here = visited[-1]
        if self._successor is not None:
            successor = self._successor.get(here)
        else:
            order = ring_order(live | {here}, self.seed)
            successor = order[(order.index(here) + 1) % len(order)]
        if successor is None or successor in visited or successor not in neighbors:
            return None
        return successor

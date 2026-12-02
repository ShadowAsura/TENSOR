"""
Forward jobs from cell to cell.
"""

from __future__ import annotations

from collections.abc import Sequence
from random import Random

from torchsched.forwarding.ring import RingForwarding
from torchsched.interfaces.policies import ForwardingPolicy
from torchsched.topology import cell_of
from torchsched.types.models import Job, NodeId

# How many nodes of its own cell a design tries a job on before sending it
# to another cell. Designs with a standing view of their cell (gossip,
# periodic) already know whether the cell has room, so a second node adds
# nothing and they leave at once. Designs without one (sampling, Beehive)
# only saw a sample, so they pass the job to a couple of neighbors first.
DEFAULT_CELL_HOPS = {"gossip": 0, "periodic": 0, "sampling": 2, "beehive": 2}


class CellCrossing:
    """
    Choose a contact in a cell the job has not been to on this lap.

    A job's `visited` list says which nodes tried it, so the cells it has
    been to are their cells. A node's `links` are its contacts in the cells
    its own cell links to. A lap ends when every linked cell was visited.
    """

    def __init__(self, *, cells: int, seed: int, rng: Random):
        self.cells, self.seed, self.rng = cells, seed, rng
        self._cell: dict[NodeId, int] = {}

    def cell(self, node_id: NodeId) -> int:
        if node_id not in self._cell:
            self._cell[node_id] = cell_of(node_id, cells=self.cells, seed=self.seed)
        return self._cell[node_id]

    def hops_in_cell(self, visited: Sequence[NodeId]) -> int:
        """
        How many times the job has moved within the current cell: the nodes
        at the end of `visited` that share the last node's cell, minus the
        one it entered the cell at.
        """
        here = self.cell(visited[-1])
        count = 0
        for node_id in reversed(visited):
            if self.cell(node_id) != here:
                break
            count += 1
        return count - 1

    def next_hop(self, visited: Sequence[NodeId], links: frozenset[NodeId]) -> NodeId | None:
        seen = {self.cell(node_id) for node_id in visited}
        choices = sorted(node_id for node_id in links if self.cell(node_id) not in seen)
        return self.rng.choice(choices) if choices else None


class CellForwarding:
    """
    Try a job on a few nodes of its cell, then pass it to another cell.

    Inside the cell the job is passed on by `within`, any forwarding policy
    (for example `RingForwarding`, which walks the cell's ring), for at most
    `within_hops` hops (`None`: for as long as `within` has a node to offer).
    With no `within` policy, or `within_hops=0`, the node that cannot place
    the job sends it straight to another cell. That suits designs that
    already have a view of the whole cell.

    Leaving the cell means going to a random contact in a linked cell the
    job has not visited. Where it lands, the same happens. A lap ends when
    no unvisited cell is linked.

    A contact that is down never answers, so the scheduler gives up on the
    handoff and starts a new lap, which may pick another contact. `hold`
    and `jitter` are as for `RingForwarding`: how long a node keeps a job it
    cannot place before passing it on.
    """

    name = "cells"

    def __init__(
        self,
        *,
        cells: int,
        seed: int = 0,
        within: ForwardingPolicy | None = None,
        within_hops: int | None = None,
        hold: float = 0.0,
        jitter: float = 0.0,
    ):
        if within_hops is not None and within_hops < 0:
            raise ValueError("within_hops must be nonnegative")
        self.within = within
        self.within_hops = within_hops
        self._holder = RingForwarding(None, seed=seed, hold=hold, jitter=jitter)
        self._crossing = CellCrossing(
            cells=cells, seed=seed, rng=Random(f"cell-hop-{seed}")
        )

    def hold(self, job: Job) -> float:
        return self._holder.hold(job)

    def next_hop(
        self,
        job: Job,
        visited: Sequence[NodeId],
        neighbors: frozenset[NodeId],
        live: frozenset[NodeId],
        links: frozenset[NodeId] = frozenset(),
    ) -> NodeId | None:
        if self.within is not None and (
            self.within_hops is None
            or self._crossing.hops_in_cell(visited) < self.within_hops
        ):
            hop = self.within.next_hop(job, visited, neighbors, live)
            if hop is not None:
                return hop
        return self._crossing.next_hop(visited, links)


def ring_in_cells(
    *,
    cells: int,
    seed: int,
    hops: int | None,
    hold: float = 0.0,
    jitter: float = 0.0,
) -> CellForwarding:
    """
    Pass the job around the cell's ring for `hops` hops (`None`: the whole
    ring; 0: not at all), then on to another cell.
    """
    within = None if hops == 0 else RingForwarding(seed=seed)
    return CellForwarding(
        cells=cells, seed=seed, within=within, within_hops=hops, hold=hold, jitter=jitter
    )

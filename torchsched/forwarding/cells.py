"""
Forward jobs from cell to cell.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from random import Random

from torchsched.forwarding.ring import RingForwarding
from torchsched.topology import cell_of
from torchsched.types.models import Job, NodeId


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

    def next_hop(self, visited: Iterable[NodeId], links: frozenset[NodeId]) -> NodeId | None:
        seen = {self.cell(node_id) for node_id in visited}
        choices = sorted(node_id for node_id in links if self.cell(node_id) not in seen)
        return self.rng.choice(choices) if choices else None


class CellForwarding(RingForwarding):
    """
    Pass a job around the ring of its cell, then on to another cell.

    Inside a cell this is `RingForwarding` over the cell's live members, so
    the job tries each member once. When the next node on that ring has
    already tried the job, the cell is done: the job goes to a random
    contact in a linked cell it has not visited. It then does the same
    there. A lap ends when no unvisited cell is linked.

    A contact that is down never answers, so the scheduler gives up on the
    handoff and starts a new lap, which may pick another contact. `hold` and
    `jitter` are as for `RingForwarding`.
    """

    name = "cells"

    def __init__(
        self, *, cells: int, seed: int = 0, hold: float = 0.0, jitter: float = 0.0
    ):
        super().__init__(None, seed=seed, hold=hold, jitter=jitter)
        self._crossing = CellCrossing(
            cells=cells, seed=seed, rng=Random(f"cell-hop-{seed}")
        )

    def next_hop(
        self,
        job: Job,
        visited: Sequence[NodeId],
        neighbors: frozenset[NodeId],
        live: frozenset[NodeId],
        links: frozenset[NodeId] = frozenset(),
    ) -> NodeId | None:
        hop = super().next_hop(job, visited, neighbors, live)
        if hop is not None:
            return hop
        return self._crossing.next_hop(visited, links)

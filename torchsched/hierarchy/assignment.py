"""Pure assignment policy for bounded local clusters.

The caller serializes changes and persists the returned state before replying
to a joining node. A dead node retains its slot until explicitly released:
reusing it based on a failure suspicion could overfill a healed cluster.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True, slots=True)
class Assignment:
    node_id: str
    cluster_id: str
    address: str | None = None


class ClusterAssignments:
    """Stable, first-available assignments; existing members never move."""

    def __init__(self, target_size: int, assignments: Mapping[str, Assignment] | None = None,
                 *, next_cluster: int = 0):
        if isinstance(target_size, bool) or not isinstance(target_size, int) or target_size < 1:
            raise ValueError("target_size must be a positive integer")
        if isinstance(next_cluster, bool) or not isinstance(next_cluster, int) or next_cluster < 0:
            raise ValueError("next_cluster must be a nonnegative integer")
        self.target_size = target_size
        self._assignments = dict(assignments or {})
        self.next_cluster = next_cluster
        counts: dict[str, int] = {}
        for node_id, assignment in self._assignments.items():
            if node_id != assignment.node_id or not node_id:
                raise ValueError("assignment keys must match nonempty node ids")
            cluster = assignment.cluster_id
            if not cluster.startswith("cluster-") or not cluster[8:].isdigit():
                raise ValueError("invalid cluster id")
            if int(cluster[8:]) >= next_cluster:
                raise ValueError("next_cluster must exceed existing cluster ids")
            counts[cluster] = counts.get(cluster, 0) + 1
        if any(count > target_size for count in counts.values()):
            raise ValueError("cluster exceeds target size")

    def assign(self, node_id: str, address: str | None = None) -> Assignment:
        if not isinstance(node_id, str) or not node_id:
            raise ValueError("node_id must be a nonempty string")
        if address is not None and (not isinstance(address, str) or not address):
            raise ValueError("address must be a nonempty string or None")
        previous = self._assignments.get(node_id)
        if previous is not None:
            # A retry without an address must not erase the last known address.
            assignment = Assignment(node_id, previous.cluster_id,
                                    address if address is not None else previous.address)
        else:
            counts: dict[str, int] = {}
            for item in self._assignments.values():
                counts[item.cluster_id] = counts.get(item.cluster_id, 0) + 1
            cluster_id = next((f"cluster-{i}" for i in range(self.next_cluster)
                               if counts.get(f"cluster-{i}", 0) < self.target_size), None)
            if cluster_id is None:
                cluster_id = f"cluster-{self.next_cluster}"
                self.next_cluster += 1
            assignment = Assignment(node_id, cluster_id, address)
        self._assignments[node_id] = assignment
        return assignment

    def release(self, node_id: str) -> bool:
        """Release a slot after an explicit graceful departure."""
        return self._assignments.pop(node_id, None) is not None

    def members(self, cluster_id: str) -> tuple[Assignment, ...]:
        return tuple(sorted((item for item in self._assignments.values()
                             if item.cluster_id == cluster_id), key=lambda item: item.node_id))

    def snapshot(self) -> dict[str, Assignment]:
        return dict(self._assignments)


class MemoryAssignments:
    """In-memory assignment service for deterministic simulations."""

    def __init__(self, target_size: int):
        self.policy = ClusterAssignments(target_size)

    def assign(self, node_id: str, address: str | None = None) -> tuple[Assignment, tuple[Assignment, ...]]:
        assignment = self.policy.assign(node_id, address)
        return assignment, self.policy.members(assignment.cluster_id)

    def release(self, node_id: str) -> bool:
        return self.policy.release(node_id)

    def members(self, cluster_id: str) -> tuple[Assignment, ...]:
        return self.policy.members(cluster_id)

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

    def get(self, node_id: str) -> Assignment | None:
        return self._assignments.get(node_id)


class MemoryAssignments:
    """In-memory assignment service for deterministic simulations."""

    def __init__(self, target_size: int):
        self.policy = ClusterAssignments(target_size)
        self._incarnations: dict[str, tuple[int, bool]] = {}

    def assign(self, node_id: str, address: str | None = None, *, incarnation: int | None = None) -> tuple[Assignment, tuple[Assignment, ...]]:
        _validate_incarnation(incarnation)
        previous = self._incarnations.get(node_id)
        if previous and incarnation is None:
            raise ValueError("incarnation is required for this node")
        if incarnation is not None and previous and (
            incarnation < previous[0] or (incarnation == previous[0] and not previous[1])
        ):
            raise ValueError("stale node incarnation")
        current = self.policy.get(node_id)
        if (incarnation is not None and previous and previous[0] == incarnation and current
                and current.address is not None and address is not None and address != current.address):
            raise ValueError("address changed within the same incarnation")
        assignment = self.policy.assign(node_id, address)
        if incarnation is not None:
            self._incarnations[node_id] = (incarnation, True)
        return assignment, self.policy.members(assignment.cluster_id)

    def release(self, node_id: str, *, incarnation: int | None = None) -> bool:
        _validate_incarnation(incarnation)
        if node_id in self._incarnations and incarnation is None:
            raise ValueError("incarnation is required for this node")
        if incarnation is not None:
            previous = self._incarnations.get(node_id)
            if previous is None or previous[0] != incarnation:
                return False
            if not previous[1]:
                return True
            self._incarnations[node_id] = (incarnation, False)
        return self.policy.release(node_id)

    def members(self, cluster_id: str) -> tuple[Assignment, ...]:
        return self.policy.members(cluster_id)


def _validate_incarnation(incarnation: int | None) -> None:
    if incarnation is not None and (isinstance(incarnation, bool) or
                                    not isinstance(incarnation, int) or incarnation < 0 or
                                    incarnation > 2**63 - 1):
        raise ValueError("incarnation must be a nonnegative 64-bit integer")

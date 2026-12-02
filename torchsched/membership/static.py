"""
Membership from a fixed list.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import ClassVar

from torchsched.types.actions import Action
from torchsched.types.events import Event
from torchsched.types.models import Member, NodeId


class StaticMembership:
    """
    A fixed neighborhood that never changes.

    `members` lists every node of the cluster (default: the neighbors).
    They all count as alive forever, at boot 0, since nothing is learned
    about them. `links` are fixed contacts in other neighborhoods.
    """

    name: ClassVar[str] = "membership"
    accepts: ClassVar[frozenset[type]] = frozenset()

    def __init__(
        self,
        neighbors: Iterable[NodeId] = (),
        *,
        members: Iterable[NodeId] | None = None,
        links: Iterable[NodeId] = (),
    ):
        self._links = frozenset(links)
        self._neighbors = frozenset(neighbors)
        self._members = frozenset(members) if members is not None else self._neighbors
        self._view = MappingProxyType(
            {node_id: Member(node_id, boot=0) for node_id in sorted(self._members)}
        )

    def handle(self, event: Event, now: float) -> list[Action]:
        return []

    def view(self) -> Mapping[NodeId, Member]:
        return self._view

    def view_version(self) -> int:
        return 0

    def live(self) -> frozenset[NodeId]:
        return self._members

    def neighbors(self) -> frozenset[NodeId]:
        return self._neighbors

    def links(self) -> frozenset[NodeId]:
        return self._links

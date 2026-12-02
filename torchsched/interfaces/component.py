"""
The component interface and the four roles a node is built from.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Protocol

from torchsched.types.actions import Action
from torchsched.types.events import Event
from torchsched.types.models import JobId, Member, NodeId, Status


class Component(Protocol):
    """
    A sans-I/O state machine.

    `name` namespaces the component's timers. `accepts` lists the
    message types and the event types (JobSubmitted, ExecutionFinished) that
    Node routes to it. Every component receives Boot. A component receives
    TimerFired only for timers it armed, with its own key (no prefix).
    """

    name: ClassVar[str]
    accepts: ClassVar[frozenset[type]]

    def handle(self, event: Event, now: float) -> list[Action]: ...


class WorkerRole(Component, Protocol):
    """
    Owns this node's GPU groups: reservations, leases, executions.
    """

    def status(self, now: float) -> Status: ...


class MembershipRole(Component, Protocol):
    """
    Tracks which nodes are members and this node's neighborhood.

    Implementations differ in how they agree on members: a fixed list
    (`StaticMembership`), failure detection and gossip (`SwimMembership`),
    a registry at a coordinator (`CoordinatorMembership`), or, later, a
    consensus protocol. Everything else reads only this interface.

    Neighborhoods come from a `TopologyPolicy` applied to `live()`, so they
    follow churn. When records change, membership sends
    `MembershipChanged` to its own node, which reaches the scheduler.
    """

    def view(self) -> Mapping[NodeId, Member]:
        """
        Every record this node holds, including dead and departed nodes.
        """
        ...

    def view_version(self) -> int:
        """
        Increases whenever `view()` changes. A consensus implementation
        would return its configuration epoch.
        """
        ...

    def live(self) -> frozenset[NodeId]:
        """
        Members that are alive or suspected, this node included.
        """
        ...

    def neighbors(self) -> frozenset[NodeId]:
        """
        The nodes this one shares state with: its neighborhood. Failure
        detection, status dissemination and sampling work over these.
        """
        ...

    def links(self) -> frozenset[NodeId]:
        """
        Contacts outside the neighborhood, for forwarding jobs to other
        neighborhoods. Dissemination never uses them. They are not members:
        membership does not track their state. Empty when the cluster is a
        single neighborhood.
        """
        ...


class DisseminationRole(Component, Protocol):
    """
    Keeps a view of peers' state and answers LookupRequest.

    Implementations: push-on-change to a coordinator (centralized baseline),
    gossip, periodic bounded-staleness, and sampling (no standing view).
    """


class SchedulerRole(Component, Protocol):
    """
    Owns submitted jobs: queues, places, forwards, retries, and reports.
    """

    def owned_jobs(self) -> list[JobId]:
        """
        Jobs this scheduler is responsible for and has not finished.
        """
        ...

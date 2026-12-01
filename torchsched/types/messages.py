"""
Messages exchanged between nodes, and between components of one node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from torchsched.types.models import (
    GroupIndex,
    GatewayRecord,
    Job,
    JobId,
    Member,
    NodeId,
    ReservationId,
    Status,
)


class Message:
    """
    Base class. Subclasses are registered by name for the wire codec.
    """

    __slots__ = ()
    registry: ClassVar[dict[str, type[Message]]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # @dataclass(slots=True) re-creates the class, so the same class is
        # registered twice; only a same-named class elsewhere is a real clash.
        previous = Message.registry.get(cls.__name__)
        if previous is not None and previous.__qualname__ + previous.__module__ != (
            cls.__qualname__ + cls.__module__
        ):
            raise TypeError(f"duplicate message type {cls.__name__}")
        Message.registry[cls.__name__] = cls


@dataclass(frozen=True, slots=True)
class GatewayEnvelope(Message):
    """Namespace a gateway SWIM message separately from local SWIM."""

    cluster_id: str
    address: str
    payload: str


@dataclass(frozen=True, slots=True)
class GatewayHint(Message):
    """A few remote bootstrap gateways shared with local members."""

    records: tuple[GatewayRecord, ...]


@dataclass(frozen=True, slots=True)
class ClusterOffer(Message):
    """Ask the local gateway to transfer a job to another cluster."""

    job: Job
    handoff_id: str
    visited_clusters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ClusterOfferAck(Message):
    job_id: JobId
    handoff_id: str
    accepted: bool


@dataclass(frozen=True, slots=True)
class ClusterTransfer(Message):
    """Transfer ownership from a gateway to a remote gateway's scheduler."""

    job: Job
    handoff_id: str
    visited_clusters: tuple[str, ...]
    source_address: str


@dataclass(frozen=True, slots=True)
class ClusterTransferAck(Message):
    job_id: JobId
    handoff_id: str
    accepted: bool


# ==================================================
# Worker protocol: scheduler <-> worker
# ==================================================
# Placement takes two phases. A reservation holds GPUs under a lease that the
# worker enforces, and a start turns the reservation into running work. If
# a scheduler disappears between the two, its reservation expires instead of
# holding GPUs forever. The split also leaves room for multi-node jobs later.
# `request_id` makes retries idempotent on unreliable networks.


@dataclass(frozen=True, slots=True)
class ReserveRequest(Message):
    request_id: str
    job: Job
    # The GPU group the placement policy chose. None lets the worker pick any
    # group that fits
    group: GroupIndex | None = None


@dataclass(frozen=True, slots=True)
class ReserveReply(Message):
    request_id: str
    job_id: JobId
    granted: bool
    reservation_id: ReservationId | None = None
    group: GroupIndex | None = None  # the group actually reserved, when granted
    reason: str | None = None  # set when not granted
    # The worker's `Status.order_key()` right after the grant. A scheduler
    # uses it to tell whether a status record already includes this grant.
    order_key: tuple[int, int] | None = None
    # Set when not granted, or when a granted request leaves the group unspecified:
    # the worker's current state, so the scheduler can
    # correct a stale view or identify the group selected by the worker.
    # Grants also include `order_key` for scheduler assumptions.
    status: Status | None = None


@dataclass(frozen=True, slots=True)
class ReleaseRequest(Message):
    """Release an unstarted reservation owned by the sender."""
    reservation_id: ReservationId


@dataclass(frozen=True, slots=True)
class ReleaseReply(Message):
    reservation_id: ReservationId


@dataclass(frozen=True, slots=True)
class StartRequest(Message):
    reservation_id: ReservationId


@dataclass(frozen=True, slots=True)
class StartReply(Message):
    reservation_id: ReservationId
    started: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class JobFinished(Message):
    """
    Worker -> the scheduler that started the job.
    """

    job_id: JobId
    reservation_id: ReservationId
    succeeded: bool
    # The worker's `Status.order_key()` right after releasing the GPUs.
    order_key: tuple[int, int]
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class Heartbeat(Message):
    """
    Worker -> a scheduler with jobs running here: these are still running.

    Sent periodically while any of the scheduler's jobs run. A scheduler
    that stops hearing about a job assumes the worker is gone.
    """

    reservation_ids: tuple[ReservationId, ...]


@dataclass(frozen=True, slots=True)
class FinishedAck(Message):
    """
    Scheduler -> worker: `JobFinished` arrived, so stop resending it.
    """

    reservation_id: ReservationId


@dataclass(frozen=True, slots=True)
class ProbeRequest(Message):
    """
    Sampling-time state query (Sparrow-style).
    """

    request_id: str


@dataclass(frozen=True, slots=True)
class ProbeReply(Message):
    request_id: str
    status: Status


# ==================================================
# State dissemination: node <-> node
# ==================================================


@dataclass(frozen=True, slots=True)
class StatusPush(Message):
    """
    Status records pushed to a peer.

    Gossip sends the sender's own record plus records it has learned from
    others. Bounded-staleness periodic updates send only the sender's own
    record. Receivers keep the record with the highest
    `(incarnation, version)` and drop records older than their staleness
    limit.
    """

    statuses: tuple[Status, ...]


# ==================================================
# Local notifications: between components of one node
# ==================================================


@dataclass(frozen=True, slots=True)
class StatusChanged(Message):
    """
    Worker -> dissemination: this node's free GPUs changed.
    """

    status: Status


@dataclass(frozen=True, slots=True)
class CapacityAvailable(Message):
    """
    Dissemination -> scheduler: the view gained free capacity (a new node,
    a restarted node, or more free GPUs), so another placement round may
    succeed.
    """


# ==================================================
# Discovery: scheduler <-> dissemination on the same node
# ==================================================
# Discovery may need network round trips (sampling), so it is a request and
# reply exchanged with the local dissemination component, not a direct call.
# A view-based policy replies immediately; sampling replies after its probes
# return or time out.


@dataclass(frozen=True, slots=True)
class LookupRequest(Message):
    lookup_id: str


@dataclass(frozen=True, slots=True)
class LookupReply(Message):
    lookup_id: str
    candidates: tuple[Status, ...]


# ==================================================
# Scheduling: scheduler <-> scheduler
# ==================================================


@dataclass(frozen=True, slots=True)
class ForwardJob(Message):
    """
    Hand ownership of a job to another scheduler (ring/small-world routing).
    """

    job: Job
    visited: tuple[NodeId, ...]  # schedulers that already tried this job, in order
    # Unique per handoff and repeated when the same handoff is resent, so the
    # receiver can tell a resend (ignore) from the job coming around again.
    handoff_id: str


@dataclass(frozen=True, slots=True)
class ClusterForwardJob(Message):
    """A local scheduler handoff that preserves the cluster visit history."""

    job: Job
    visited: tuple[NodeId, ...]
    handoff_id: str
    visited_clusters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ForwardAck(Message):
    """
    The receiving scheduler now owns the job, so the sender can forget it.
    """

    job_id: JobId
    handoff_id: str


# ==================================================
# Membership: node <-> node, and membership -> scheduler
# ==================================================
# SWIM failure detection. Every message piggybacks recent membership
# updates (`updates`), which is how joins, suspicions, deaths, refutations
# and leaves spread.


@dataclass(frozen=True, slots=True)
class Ping(Message):
    seq: str
    updates: tuple[Member, ...] = ()


@dataclass(frozen=True, slots=True)
class PingReq(Message):
    """
    Ask the receiver to ping `target` on the sender's behalf (an indirect
    probe), and to relay the ack back with the sender's `seq`.
    """

    seq: str
    target: NodeId
    updates: tuple[Member, ...] = ()


@dataclass(frozen=True, slots=True)
class Ack(Message):
    """
    `target` answered the ping `seq`: directly, or relayed by the sender.
    """

    seq: str
    target: NodeId
    updates: tuple[Member, ...] = ()


@dataclass(frozen=True, slots=True)
class Join(Message):
    """
    A node announces itself to an introducer (SWIM) or to the coordinator
    (centralized registry). Resent until a JoinReply arrives.
    """

    member: Member


@dataclass(frozen=True, slots=True)
class JoinReply(Message):
    """
    The receiver's whole member list, so a joining node starts with a full view.
    """

    members: tuple[Member, ...]


@dataclass(frozen=True, slots=True)
class Alive(Message):
    """
    Worker -> coordinator: renew this node's membership lease.
    """

    member: Member


@dataclass(frozen=True, slots=True)
class MembershipChanged(Message):
    """
    Membership -> scheduler on the same node: these records changed.

    The scheduler interrupts work on members that died, left, or restarted
    (a higher `boot`), instead of waiting for heartbeats or resends to time out.
    """

    changes: tuple[Member, ...]


@dataclass(frozen=True, slots=True)
class ReportStatus(Message):
    """
    Membership -> dissemination on the same node: report this node's status
    again, because the receiver (the coordinator) may have missed it.
    """

"""
Inputs a runtime delivers to a node. A node handles one event at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

from torchsched.types.actions import TimerKey
from torchsched.types.messages import Message
from torchsched.types.models import GatewayRecord, Job, NodeId, ReservationId


@dataclass(frozen=True, slots=True)
class Boot:
    """
    The node has started (or restarted, with fresh state).

    Components arm their initial timers here, for example the first gossip
    round or the SWIM protocol period.
    """


@dataclass(frozen=True, slots=True)
class Leave:
    """
    The node has been asked to leave the cluster gracefully.

    Like Boot, every component receives it. Membership announces the
    departure, the scheduler hands off the jobs it owns, and the worker
    stops granting reservations. The runtime takes the node down after a
    grace period.
    """


@dataclass(frozen=True, slots=True)
class Received:
    sender: NodeId
    msg: Message


@dataclass(frozen=True, slots=True)
class TimerFired:
    key: TimerKey


@dataclass(frozen=True, slots=True)
class JobSubmitted:
    """
    A client submitted a job at this node.
    """

    job: Job


@dataclass(frozen=True, slots=True)
class ExecutionFinished:
    """
    The runtime finished (or failed) work it was asked to `Execute`.
    """

    reservation_id: ReservationId
    succeeded: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class GatewayDirectory:
    """A runtime-delivered snapshot of gateway bootstrap endpoints."""

    records: tuple[GatewayRecord, ...]


Event = Boot | Leave | Received | TimerFired | JobSubmitted | ExecutionFinished | GatewayDirectory

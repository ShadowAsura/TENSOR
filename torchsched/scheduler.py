"""
The scheduler component: owns submitted jobs and places them on workers.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from enum import Enum
from typing import ClassVar

from torchsched.interfaces.policies import ForwardingPolicy, PlacementPolicy
from torchsched.node import NodeContext
from torchsched.retransmit import Key, Retransmitter, _Outstanding
from torchsched.types.actions import Action, Observe, Send, SetTimer
from torchsched.types.events import Event, JobSubmitted, Leave, Received, TimerFired
from torchsched.types.messages import (
    CapacityAvailable,
    ClusterForwardJob,
    ClusterOffer,
    ClusterOfferAck,
    ClusterTransfer,
    ClusterTransferAck,
    FinishedAck,
    ForwardAck,
    ForwardJob,
    Heartbeat,
    JobFinished,
    LookupReply,
    LookupRequest,
    MembershipChanged,
    ReserveReply,
    ReserveRequest,
    StartReply,
    StartRequest,
    StatusPush,
)
from torchsched.types.metrics import (
    JobAccepted,
    JobCompleted,
    JobFailed,
    JobForwarded,
    JobInterrupted,
    JobStarted,
    PlacementRetried,
    RequestAbandoned,
    ReservationRejected,
)
from torchsched.types.models import (
    Assignment,
    GpuType,
    GroupIndex,
    Job,
    JobId,
    Member,
    NodeId,
    ReservationId,
    Status,
)


class _Phase(Enum):
    PENDING = "pending"  # waiting to be placed
    RESERVING = "reserving"  # ReserveRequest in flight
    STARTING = "starting"  # reserved; StartRequest in flight
    RUNNING = "running"
    FORWARDING = "forwarding"  # ForwardJob sent; waiting for its ForwardAck


@dataclass
class _Job:
    job: Job
    seq: int  # submission order, for FIFO policies
    phase: _Phase = _Phase.PENDING
    worker: NodeId | None = None
    group: GroupIndex | None = None
    gpu_type: GpuType | None = None
    reservation_id: ReservationId | None = None
    request_id: str | None = None  # the ReserveRequest in flight, if RESERVING
    handoff_id: str | None = None  # the ForwardJob in flight, if FORWARDING
    handoff_kind: str = "forward"
    handoff_to: NodeId | None = None
    last_heard: float = 0.0  # when the worker last confirmed it, if RUNNING
    # Schedulers that tried this job on its current lap, ending with this one.
    visited: tuple[NodeId, ...] = ()
    visited_clusters: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Held:
    """
    A reservation a worker granted this scheduler.

    Kept until its `JobFinished` arrives, even if the scheduler gave up on
    it (for example, no `StartReply` came back), because the job may be
    running there anyway.
    """

    job_id: JobId
    worker: NodeId
    group: GroupIndex
    gpu_count: int
    incarnation: int  # the worker's incarnation when it granted the reservation


@dataclass(frozen=True)
class _Assumed:
    """
    A change this scheduler caused that a status record may not show yet.

    It applies to records of `node_id` older than `order_key`, and is
    dropped once a record at or past `order_key` arrives.

    It's safe to use these assumptions because `order_key` is the version the worker
    reported right AFTER making the change (in the grant reply or `JobFinished`),
    not a version the scheduler saw BEFORE asking. Thus, we can safely say that:
    * if a view has order_key < our order_key, this assumption applies
    * if a view has order_key >= our order key, the view already reflects
        the assumption and thus we can forget our assumption
    """

    node_id: NodeId
    group: GroupIndex
    delta: int  # negative for a reservation, positive for a release
    order_key: tuple[int, int]  # (incarnation, version)


class Scheduler:
    """
    Places queued jobs in rounds: look up candidates, plan, reserve, start.

    One round runs at a time. A new round starts when something may have
    changed: a job arrives or finishes, the view gains capacity, a start
    fails, or (if `retry_interval` is set) a retry timer fires while jobs
    are still waiting.

    With a `forwarding` policy, a job that nothing in this node's view has
    room for is handed to another scheduler, which then owns it. When the
    policy has no next hop (the lap is over), the job waits here and starts
    a new lap when the retry timer fires.

    Views can lag behind the scheduler's own actions. So, we store
    the reservations and releases we initiated, and apply those as assumptions
    on top of views that predate them

    Messages to other nodes can be lost. Reserve requests, start requests
    and forwarded jobs are resent every `request_timeout` seconds until
    answered, at most `max_sends` times in all; then the scheduler gives up
    (`RequestAbandoned`) and queues the job again. Giving up can be wrong
    when only the replies were lost, so a job may run more than once. The
    first run to finish counts, and later ones are ignored.

    Workers can crash. A running job whose worker sends no `Heartbeat` for
    `heartbeat_timeout` seconds, or whose worker shows up in a lookup with
    a higher incarnation (it restarted), is presumed lost
    (`JobInterrupted`) and queued again. Like giving up on a request, this
    can be wrong for a slow worker, so a job may run more than once.
    With `heartbeat_timeout=None` there is no heartbeat check, and
    membership is the only judge.

    Membership changes (`MembershipChanged`) act at once. When a node dies
    or leaves, jobs running there are interrupted and requests to it are
    abandoned, without waiting for timeouts. A node that restarted (a
    higher `boot`) interrupts the jobs it held.

    On `Leave`, the scheduler hands every job it owns to the next node
    chosen by `forwarding`, and so does every job that reaches it later.
    Jobs already running elsewhere are handed off too, so they may run
    twice. Without a forwarding policy, its jobs are lost when the node
    goes down.
    """

    name: ClassVar[str] = "scheduler"
    accepts: ClassVar[frozenset[type]] = frozenset(
        {
            JobSubmitted,
            ForwardJob,
            ClusterForwardJob,
            CapacityAvailable,
            LookupReply,
            ReserveReply,
            StartReply,
            JobFinished,
            ForwardAck,
            Heartbeat,
            MembershipChanged,
            ClusterOfferAck,
            ClusterTransfer,
        }
    )

    def __init__(
        self,
        ctx: NodeContext,
        *,
        placement: PlacementPolicy,
        forwarding: ForwardingPolicy | None = None,
        retry_interval: float | None = None,
        request_timeout: float = 1.0,
        max_sends: int = 5,
        heartbeat_timeout: float | None = 3.0,
    ):
        if retry_interval is not None and retry_interval <= 0:
            raise ValueError("retry_interval must be positive")
        if heartbeat_timeout is not None and heartbeat_timeout <= 0:
            raise ValueError("heartbeat_timeout must be positive")
        self.ctx = ctx
        self.placement = placement
        self.forwarding = forwarding
        self.retry_interval = retry_interval
        self.heartbeat_timeout = heartbeat_timeout
        self._liveness_armed = False
        self._jobs: dict[JobId, _Job] = {}
        # Jobs completed or failed here, and handoffs received, so that
        # resent messages are not mistaken for new work.
        # TODO: bound these sets' memory, for example by age.
        self._done: set[JobId] = set()
        self._handoffs_seen: set[str] = set()
        self._by_reservation: dict[ReservationId, _Held] = {}
        self._reserving: dict[str, JobId] = {}  # request_id -> job
        self._outbox = Retransmitter(timeout=request_timeout, max_sends=max_sends)
        self._assumed: list[_Assumed] = []
        self._lookup_id: str | None = None
        self._dirty = False  # something changed since the current round began
        self._retry_armed = False
        self._leaving = False
        self._next_seq = 0
        self._next_id = 0

    def handle(self, event: Event, now: float) -> list[Action]:
        match event:
            case JobSubmitted(job):
                return self._submitted(job)
            case Received(sender, ForwardJob() as forward):
                return self._received_forward(sender, forward)
            case Received(sender, ClusterForwardJob() as forward):
                return self._received_forward(sender, forward)
            case Received(_, ForwardAck(job_id, handoff_id)):
                return self._forward_acked(job_id, handoff_id)
            case Received(sender, ClusterOfferAck() as ack):
                return self._cluster_offer_acked(sender, ack)
            case Received(sender, ClusterTransfer() as transfer):
                return self._received_cluster_transfer(sender, transfer)
            case Received(_, CapacityAvailable()):
                return self._request_round()
            case Received(_, LookupReply() as reply):
                return self._plan(reply, now)
            case Received(sender, ReserveReply() as reply):
                return self._reserved(sender, reply)
            case Received(_, StartReply() as reply):
                return self._started(reply, now)
            case Received(_, Heartbeat(reservation_ids)):
                return self._heard(reservation_ids, now)
            case TimerFired(("liveness",)):
                return self._check_liveness(now)
            case Received(sender, JobFinished() as notice):
                return self._finished(sender, notice)
            case TimerFired(("retry",)):
                return self._retry()
            case TimerFired(("resend", *key)):
                return self._resend(tuple(key))
            case Received(_, MembershipChanged(changes)):
                return self._membership_changed(changes)
            case Leave():
                return self._leave()
        return []

    # ==================================================
    # Rounds
    # ==================================================

    def _round_active(self) -> bool:
        # The lookup goes to this node's own dissemination, so its reply is
        # never lost. Reserve requests are resent and eventually abandoned,
        # so a round always ends.
        return self._lookup_id is not None or bool(self._reserving)

    def _pending(self) -> list[_Job]:
        waiting = (j for j in self._jobs.values() if j.phase is _Phase.PENDING)
        return sorted(waiting, key=lambda j: j.seq)

    def _request_round(self) -> list[Action]:
        self._dirty = True
        return self._maybe_start_round()

    def _maybe_start_round(self) -> list[Action]:
        if self._leaving:
            return self._hand_off_pending()
        if self._round_active() or not self._dirty or not self._pending():
            return []
        self._dirty = False
        self._lookup_id = self._new_id("lookup")
        return [Send(self.ctx.node_id, LookupRequest(self._lookup_id))]

    def _round_step_done(self) -> list[Action]:
        if self._round_active():
            return []
        actions = self._maybe_start_round()
        if (
            not actions
            and self.retry_interval is not None
            and not self._retry_armed
            and self._pending()
        ):
            self._retry_armed = True
            actions.append(SetTimer(("retry",), self.retry_interval))
        return actions

    def _retry(self) -> list[Action]:
        self._retry_armed = False
        actions: list[Action] = []
        for tracked in self._pending():
            # Waiting ends the lap; if still unplaceable, start a new one.
            tracked.visited = (self.ctx.node_id,)
            if self.ctx.cluster_id is not None:
                tracked.visited_clusters = (self.ctx.cluster_id,)
            actions.append(
                Observe(PlacementRetried(tracked.job.job_id, "no capacity found"))
            )
        return actions + self._request_round()

    # ==================================================
    # Placement
    # ==================================================

    def _submitted(self, job: Job) -> list[Action]:
        if job.job_id in self._jobs or job.job_id in self._done:
            return []
        self._track(job, (self.ctx.node_id,))
        return [Observe(JobAccepted(job.job_id)), *self._request_round()]

    def _received_forward(self, sender: NodeId, forward: ForwardJob | ClusterForwardJob) -> list[Action]:
        job = forward.job
        # Acknowledge even duplicates: the sender's earlier ack may be lost.
        actions: list[Action] = [Send(sender, ForwardAck(job.job_id, forward.handoff_id))]
        if forward.handoff_id in self._handoffs_seen or job.job_id in self._done:
            return actions  # a resend
        self._handoffs_seen.add(forward.handoff_id)
        visited = (*forward.visited, self.ctx.node_id)
        tracked = self._jobs.get(job.job_id)
        if tracked is None:
            # Not counted as accepted again: it entered the system elsewhere.
            self._track(job, visited)
            self._jobs[job.job_id].visited_clusters = getattr(forward, "visited_clusters", ()) or self._initial_clusters()
            return actions + self._request_round()
        if tracked.phase is _Phase.FORWARDING:
            # Our handoff got through (only its ack is missing), and the job
            # has come back around the ring. It is ours again.
            assert tracked.handoff_id is not None
            actions += self._outbox.acknowledged((tracked.handoff_kind, tracked.handoff_id))
            tracked.phase = _Phase.PENDING
            tracked.handoff_id = None
            tracked.visited = visited
            tracked.visited_clusters = getattr(forward, "visited_clusters", ()) or self._initial_clusters()
            return actions + self._request_round()
        # TODO: a second copy of a job this scheduler is placing, which only
        # happens after an abandoned handoff that had in fact arrived.
        return actions

    def _forward_acked(self, job_id: JobId, handoff_id: str) -> list[Action]:
        actions = self._outbox.acknowledged(("forward", handoff_id))
        tracked = self._jobs.get(job_id)
        if (
            tracked is not None
            and tracked.phase is _Phase.FORWARDING
            and tracked.handoff_id == handoff_id
        ):
            del self._jobs[job_id]
        return actions

    def _track(self, job: Job, visited: tuple[NodeId, ...]) -> None:
        self._jobs[job.job_id] = _Job(job, self._next_seq, visited=visited,
                                      visited_clusters=self._initial_clusters())
        self._next_seq += 1

    def _initial_clusters(self) -> tuple[str, ...]:
        return (self.ctx.cluster_id,) if self.ctx.cluster_id is not None else ()

    def _local_forward(self, tracked: _Job, visited: tuple[NodeId, ...]) -> ForwardJob | ClusterForwardJob:
        assert tracked.handoff_id is not None
        if self.ctx.cluster_id is not None:
            return ClusterForwardJob(tracked.job, visited, tracked.handoff_id, tracked.visited_clusters)
        return ForwardJob(tracked.job, visited, tracked.handoff_id)

    def _offer_cluster(self, tracked: _Job) -> list[Action]:
        cluster = self.ctx.cluster_id
        if cluster is None or len(tracked.visited_clusters) >= self.ctx.max_cluster_visits:
            return []
        gateway = min(self.ctx.live() | {self.ctx.node_id})
        tracked.phase = _Phase.FORWARDING
        tracked.handoff_id = self._new_id("cluster")
        tracked.handoff_kind = "cluster"
        tracked.handoff_to = gateway
        offer = ClusterOffer(tracked.job, tracked.handoff_id, tracked.visited_clusters)
        return [*self._outbox.send(("cluster", tracked.handoff_id), gateway, offer),
                Observe(JobForwarded(tracked.job.job_id, gateway))]

    def _cluster_offer_acked(self, sender: NodeId, ack: ClusterOfferAck) -> list[Action]:
        tracked = self._jobs.get(ack.job_id)
        if (tracked is None or tracked.phase is not _Phase.FORWARDING or
                tracked.handoff_kind != "cluster" or tracked.handoff_id != ack.handoff_id or
                tracked.handoff_to != sender):
            return []
        actions = self._outbox.acknowledged(("cluster", ack.handoff_id))
        if ack.accepted:
            del self._jobs[ack.job_id]
            return actions + self._round_step_done()
        tracked.phase = _Phase.PENDING
        tracked.handoff_id = None
        tracked.handoff_to = None
        # No destination is currently available; wait for the retry interval.
        self._dirty = False
        return actions + self._round_step_done()

    def _received_cluster_transfer(self, sender: NodeId, transfer: ClusterTransfer) -> list[Action]:
        cluster = self.ctx.cluster_id
        valid = (not self._leaving and cluster is not None and cluster not in transfer.visited_clusters and
                 len(set(transfer.visited_clusters)) == len(transfer.visited_clusters) and
                 0 < len(transfer.visited_clusters) < self.ctx.max_cluster_visits)
        ack = Send(sender, ClusterTransferAck(transfer.job.job_id, transfer.handoff_id, valid))
        if not valid or transfer.handoff_id in self._handoffs_seen or transfer.job.job_id in self._done:
            return [ack]
        self._handoffs_seen.add(transfer.handoff_id)
        tracked = self._jobs.get(transfer.job.job_id)
        if tracked is None:
            self._track(transfer.job, (self.ctx.node_id,))
            self._jobs[transfer.job.job_id].visited_clusters = (*transfer.visited_clusters, cluster)
            return [ack, *self._request_round()]
        if tracked.phase is _Phase.FORWARDING and tracked.handoff_id is not None:
            actions = self._outbox.acknowledged((tracked.handoff_kind, tracked.handoff_id))
            tracked.phase = _Phase.PENDING
            tracked.handoff_id = None
            tracked.visited = (self.ctx.node_id,)
            tracked.visited_clusters = (*transfer.visited_clusters, cluster)
            return [ack, *actions, *self._request_round()]
        return [ack]

    def _plan(self, reply: LookupReply, now: float) -> list[Action]:
        if reply.lookup_id != self._lookup_id:
            return []
        self._lookup_id = None
        # Before planning, so jobs lost to a restart can be placed this round.
        actions = self._check_restarts(reply.candidates)
        candidates = self._apply_assumed(reply.candidates)
        specs = {status.node_id: status.spec for status in candidates}
        pending = self._pending()
        plan = self.placement.plan([j.job for j in pending], candidates, now)

        for assignment in plan:
            tracked = self._jobs[assignment.job_id]
            request_id = self._new_id("reserve")
            tracked.phase = _Phase.RESERVING
            tracked.worker = assignment.node_id
            tracked.group = assignment.group
            tracked.gpu_type = specs[assignment.node_id].gpus[assignment.group].gpu_type
            tracked.request_id = request_id
            self._reserving[request_id] = assignment.job_id
            request = ReserveRequest(request_id, tracked.job, assignment.group)
            actions += self._outbox.send(("reserve", request_id), assignment.node_id, request)
        if self.forwarding is not None or self.ctx.cluster_id is not None:
            actions += self._forward_unplaceable(pending, plan, candidates)
        return actions + self._round_step_done()

    def _forward_unplaceable(
        self,
        pending: list[_Job],
        plan: list[Assignment],
        candidates: list[Status],
    ) -> list[Action]:
        """
        Hand off pending jobs that no candidate has room for after `plan`.

        A job that fits but was left out (for example, behind a blocked
        head under strict FIFO) stays: a later round here can place it.
        """
        free = {status.node_id: list(status.free_gpus) for status in candidates}
        for assignment in plan:
            job = self._jobs[assignment.job_id].job
            free[assignment.node_id][assignment.group] -= job.gpu_count
        assigned = {assignment.job_id for assignment in plan}
        neighbors = self.ctx.neighbors()
        live = self.ctx.live()

        actions: list[Action] = []
        for tracked in pending:
            job = tracked.job
            if job.job_id in assigned or _has_room(job, candidates, free):
                continue
            hop = (self.forwarding.next_hop(job, tracked.visited, neighbors, live)
                   if self.forwarding is not None else None)
            if hop is None:
                actions += self._offer_cluster(tracked)
                continue  # lap over; wait for the retry timer
            # Keep the job until the hop acknowledges it, in case this is lost.
            tracked.phase = _Phase.FORWARDING
            tracked.handoff_id = self._new_id("handoff")
            tracked.handoff_kind = "forward"
            tracked.handoff_to = hop
            forward = self._local_forward(tracked, tracked.visited)
            actions += self._outbox.send(("forward", tracked.handoff_id), hop, forward)
            actions.append(Observe(JobForwarded(job.job_id, hop)))
        if actions:
            # Forwarding a blocked head can unblock the jobs behind it.
            self._dirty = True
        return actions

    def _apply_assumed(self, candidates: tuple[Status, ...]) -> list[Status]:
        latest = {status.node_id: status.order_key() for status in candidates}
        self._assumed = [
            a
            for a in self._assumed
            if a.node_id not in latest or latest[a.node_id] < a.order_key
        ]
        deltas: dict[NodeId, dict[GroupIndex, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        for assumed in self._assumed:
            deltas[assumed.node_id][assumed.group] += assumed.delta

        adjusted = []
        for status in candidates:
            changes = deltas.get(status.node_id)
            if changes:
                free = tuple(
                    min(group.count, max(0, free + changes.get(index, 0)))
                    for index, (group, free) in enumerate(
                        zip(status.spec.gpus, status.free_gpus)
                    )
                )
                status = replace(status, free_gpus=free)
            adjusted.append(status)
        return adjusted

    # ==================================================
    # Reservation, start, completion
    # ==================================================

    def _reserved(self, sender: NodeId, reply: ReserveReply) -> list[Action]:
        actions = self._outbox.acknowledged(("reserve", reply.request_id))
        job_id = self._reserving.pop(reply.request_id, None)
        if job_id is None:
            # Abandoned or answered already. A late grant expires with its lease.
            return actions
        tracked = self._jobs[job_id]
        tracked.request_id = None
        if reply.granted and reply.reservation_id is not None:
            group = reply.group if reply.group is not None else tracked.group
            assert group is not None and reply.order_key is not None
            tracked.group = group
            tracked.phase = _Phase.STARTING
            tracked.reservation_id = reply.reservation_id
            self._by_reservation[reply.reservation_id] = _Held(
                job_id, sender, group, tracked.job.gpu_count, reply.order_key[0]
            )
            # Assume the reservation only now, keyed to the grant's version
            # (see `_Assumed`). Until the reply arrived, the open round kept
            # anything from being planned against these GPUs.
            self._assumed.append(
                _Assumed(sender, group, -tracked.job.gpu_count, reply.order_key)
            )
            start = StartRequest(reply.reservation_id)
            actions += self._outbox.send(("start", reply.reservation_id), sender, start)
        else:
            tracked.phase = _Phase.PENDING
            reason = reply.reason or "reservation rejected"
            actions.append(Observe(ReservationRejected(job_id, sender, reason)))
            if reply.status is not None:
                # Correct our view with the worker's current state. Without
                # this, later rounds tend to plan against the same stale
                # record and get rejected by the same worker again. Sent
                # before any new round's lookup, so that lookup sees it.
                actions.append(Send(self.ctx.node_id, StatusPush((reply.status,))))
        return actions + self._round_step_done()

    def _started(self, reply: StartReply, now: float) -> list[Action]:
        actions = self._outbox.acknowledged(("start", reply.reservation_id))
        held = self._by_reservation.get(reply.reservation_id)
        tracked = self._jobs.get(held.job_id) if held is not None else None
        if (
            tracked is None
            or tracked.phase is not _Phase.STARTING
            or tracked.reservation_id != reply.reservation_id
        ):
            return actions
        if not reply.started:
            # The reservation expired before the start arrived; try again.
            del self._by_reservation[reply.reservation_id]
            tracked.phase = _Phase.PENDING
            tracked.reservation_id = None
            return actions + self._request_round()
        tracked.phase = _Phase.RUNNING
        tracked.last_heard = now
        assert tracked.worker and tracked.group is not None and tracked.gpu_type
        started = JobStarted(
            tracked.job.job_id,
            tracked.worker,
            tracked.group,
            tracked.gpu_type,
            tracked.job.gpu_count,
        )
        actions.append(Observe(started))
        if self.heartbeat_timeout is not None and not self._liveness_armed:
            self._liveness_armed = True
            actions.append(SetTimer(("liveness",), self.heartbeat_timeout))
        return actions

    def _finished(self, sender: NodeId, notice: JobFinished) -> list[Action]:
        # Acknowledge even duplicates: the worker's earlier ack may be lost.
        actions: list[Action] = [Send(sender, FinishedAck(notice.reservation_id))]
        held = self._by_reservation.pop(notice.reservation_id, None)
        if held is None:
            return actions
        self._assumed.append(
            _Assumed(held.worker, held.group, held.gpu_count, notice.order_key)
        )
        tracked = self._jobs.pop(held.job_id, None)
        if tracked is None:
            return actions  # a duplicate run of a job that already finished
        # The first run to finish counts; stop whatever else the job was doing.
        # TODO: cancel a duplicate run that is still going on another worker.
        actions += self._stop_in_flight(tracked)
        self._done.add(held.job_id)
        if notice.succeeded:
            outcome: Action = Observe(JobCompleted(held.job_id, sender))
        else:
            outcome = Observe(JobFailed(held.job_id, notice.reason or "execution failed"))
        return [*actions, outcome, *self._request_round()]

    def _stop_in_flight(self, tracked: _Job) -> list[Action]:
        """
        Stop resending this job's outstanding request, if it has one.
        """
        if tracked.phase is _Phase.RESERVING and tracked.request_id is not None:
            self._reserving.pop(tracked.request_id, None)
            return self._outbox.acknowledged(("reserve", tracked.request_id))
        if tracked.phase is _Phase.STARTING and tracked.reservation_id is not None:
            return self._outbox.acknowledged(("start", tracked.reservation_id))
        if tracked.phase is _Phase.FORWARDING and tracked.handoff_id is not None:
            return self._outbox.acknowledged((tracked.handoff_kind, tracked.handoff_id))
        return []

    # ==================================================
    # Lost messages
    # ==================================================

    def _resend(self, key: Key) -> list[Action]:
        actions, abandoned = self._outbox.timed_out(key)
        if abandoned is None:
            return actions
        return self._abandon(key, abandoned)

    def _abandon(self, key: Key, abandoned: _Outstanding) -> list[Action]:
        """
        Stop waiting for an answer to a request and queue its job again.
        """
        kind, ident = key
        tracked: _Job | None = None
        if kind == "reserve":
            job_id = self._reserving.pop(ident, None)
            tracked = self._jobs.get(job_id) if job_id is not None else None
            if tracked is not None:
                tracked.request_id = None
        elif kind == "start":
            held = self._by_reservation.get(ident)
            tracked = self._jobs.get(held.job_id) if held is not None else None
            if tracked is not None and tracked.reservation_id != ident:
                tracked = None
            # `held` stays: the job may be running, and its finish still counts.
        elif kind in ("forward", "cluster"):
            # With dynamic membership, the ring closes around a dead
            # successor once membership notices; with static membership,
            # the next lap tries the same node again.
            assert isinstance(abandoned.msg, (ForwardJob, ClusterForwardJob, ClusterOffer))
            tracked = self._jobs.get(abandoned.msg.job.job_id)
            if tracked is not None and tracked.handoff_id != ident:
                tracked = None
            if tracked is not None:
                tracked.handoff_id = None
        if tracked is None:
            return self._round_step_done()
        # The receiver may have acted on the request anyway, so the job may
        # run twice; the first run to finish counts.
        tracked.phase = _Phase.PENDING
        tracked.reservation_id = None
        tracked.visited = (self.ctx.node_id,)
        request = type(abandoned.msg).__name__
        return [
            Observe(RequestAbandoned(tracked.job.job_id, abandoned.to, request)),
            *self._request_round(),
        ]

    # ==================================================
    # Crashed workers
    # ==================================================

    def owned_jobs(self) -> list[JobId]:
        return list(self._jobs)

    def _running(self) -> list[tuple[_Job, _Held]]:
        running = []
        for tracked in self._jobs.values():
            if tracked.phase is _Phase.RUNNING and tracked.reservation_id is not None:
                running.append((tracked, self._by_reservation[tracked.reservation_id]))
        return running

    def _heard(self, reservation_ids: tuple[ReservationId, ...], now: float) -> list[Action]:
        for reservation_id in reservation_ids:
            held = self._by_reservation.get(reservation_id)
            tracked = self._jobs.get(held.job_id) if held is not None else None
            if tracked is not None and tracked.reservation_id == reservation_id:
                tracked.last_heard = now
        return []

    def _check_liveness(self, now: float) -> list[Action]:
        actions: list[Action] = []
        next_check = None
        assert self.heartbeat_timeout is not None
        for tracked, held in self._running():
            deadline = tracked.last_heard + self.heartbeat_timeout
            if deadline <= now:
                actions += self._interrupt(tracked, held, "no heartbeat")
            elif next_check is None or deadline < next_check:
                next_check = deadline
        self._liveness_armed = next_check is not None
        if next_check is not None:
            actions.append(SetTimer(("liveness",), next_check - now))
        if any(isinstance(a, Observe) for a in actions):
            actions += self._request_round()
        return actions

    def _check_restarts(self, candidates: tuple[Status, ...]) -> list[Action]:
        """
        Interrupt running jobs whose worker restarted since granting them.
        """
        incarnations = {status.node_id: status.incarnation for status in candidates}
        actions: list[Action] = []
        for tracked, held in self._running():
            if incarnations.get(held.worker, 0) > held.incarnation:
                actions += self._interrupt(tracked, held, "worker restarted")
        return actions

    # ==================================================
    # Membership
    # ==================================================

    def _membership_changed(self, changes: tuple[Member, ...]) -> list[Action]:
        gone = {member.node_id: member.state.value for member in changes if not member.live}
        boots = {member.node_id: member.boot for member in changes}
        actions: list[Action] = []
        for tracked, held in self._running():
            if held.worker in gone:
                actions += self._interrupt(tracked, held, f"member {gone[held.worker]}")
            elif boots.get(held.worker, 0) > held.incarnation:
                actions += self._interrupt(tracked, held, "worker restarted")
        cancels, dropped = self._outbox.drop_to(set(gone))
        actions += cancels
        for key, entry in dropped:
            actions += self._abandon(key, entry)
        if any(isinstance(a, Observe) for a in actions):
            actions += self._request_round()
        return actions

    def _leave(self) -> list[Action]:
        """
        Stop placing jobs, and hand every owned job to another scheduler.
        """
        self._leaving = True
        actions: list[Action] = []
        for tracked in self._jobs.values():
            if tracked.phase is _Phase.FORWARDING:
                continue  # already on its way to another scheduler
            actions += self._stop_in_flight(tracked)
            if tracked.phase is _Phase.RESERVING:
                tracked.request_id = None
            tracked.phase = _Phase.PENDING
            tracked.reservation_id = None
        return actions + self._hand_off_pending()

    def _hand_off_pending(self) -> list[Action]:
        actions: list[Action] = []
        if self.forwarding is None:
            return actions
        neighbors, live = self.ctx.neighbors(), self.ctx.live()
        for tracked in self._pending():
            visited = (self.ctx.node_id,)
            hop = self.forwarding.next_hop(tracked.job, visited, neighbors, live)
            if hop is None or hop == self.ctx.node_id:
                continue
            tracked.phase = _Phase.FORWARDING
            tracked.visited = visited
            tracked.handoff_id = self._new_id("handoff")
            tracked.handoff_kind = "forward"
            tracked.handoff_to = hop
            forward = self._local_forward(tracked, visited)
            actions += self._outbox.send(("forward", tracked.handoff_id), hop, forward)
            actions.append(Observe(JobForwarded(tracked.job.job_id, hop)))
        return actions

    def _interrupt(self, tracked: _Job, held: _Held, reason: str) -> list[Action]:
        # `held` stays: if the worker is only slow, its finish still counts.
        tracked.phase = _Phase.PENDING
        tracked.reservation_id = None
        tracked.visited = (self.ctx.node_id,)
        self._dirty = True
        return [Observe(JobInterrupted(tracked.job.job_id, held.worker, reason))]

    def _new_id(self, kind: str) -> str:
        self._next_id += 1
        return f"{self.ctx.node_id}:{self.ctx.incarnation}:{kind}-{self._next_id}"


def _has_room(job: Job, candidates: list[Status], free: dict[NodeId, list[int]]) -> bool:
    return any(
        job.can_use(group) and free[status.node_id][index] >= job.gpu_count
        for status in candidates
        for index, group in enumerate(status.spec.gpus)
    )

"""Beehive's local-first, reservation-probing scheduling strategy."""
from dataclasses import dataclass, field
from typing import ClassVar

from torchsched.forwarding.cells import CellCrossing
from torchsched.placement.first_fit import FirstFit
from torchsched.scheduler import Scheduler, _Phase
from torchsched.types.actions import CancelTimer, Observe, Send, SetTimer
from torchsched.types.events import Leave, Received, TimerFired
from torchsched.types.messages import ForwardJob, ReleaseReply, ReleaseRequest, ReserveReply, ReserveRequest
from torchsched.types.metrics import JobForwarded, PlacementRetried, ReservationRejected


@dataclass
class _Attempt:
    job_id: str
    requests: dict = field(default_factory=dict)
    grants: dict = field(default_factory=dict)
    peers: tuple = ()
    local: bool = True


class BeeForwarding:
    name = "beehive"

    def __init__(self, rng, max_hops):
        self.rng, self.max_hops = rng, max_hops

    def next_hop(self, job, visited, neighbors, live, links=frozenset()):
        if len(visited) - 1 >= self.max_hops:
            return None
        choices = sorted((neighbors & live) - set(visited))
        return self.rng.choice(choices) if choices else None


class BeeCellForwarding(BeeForwarding):
    """
    `BeeForwarding` within a cell, for at most `within_hops` hops in each
    cell (`None`: until the job has tried everyone there). Then the job goes
    to a random contact in a linked cell it has not visited, until
    `max_hops` in all.
    """

    name = "beehive-cells"

    def __init__(self, rng, max_hops, *, cells, seed, within_hops=None):
        super().__init__(rng, max_hops)
        self.within_hops = within_hops
        self._crossing = CellCrossing(cells=cells, seed=seed, rng=rng)

    def next_hop(self, job, visited, neighbors, live, links=frozenset()):
        if len(visited) - 1 >= self.max_hops:
            return None
        if self.within_hops is None or self._crossing.hops_in_cell(visited) < self.within_hops:
            hop = super().next_hop(job, visited, neighbors, live)
            if hop is not None:
                return hop
        return self._crossing.next_hop(visited, links)


class BeehiveScheduler(Scheduler):
    """One placement attempt at a time, with temporary neighbor grants."""
    accepts: ClassVar[frozenset[type]] = Scheduler.accepts | {ReleaseReply}

    def __init__(self, ctx, *, probe_count=2, probe_timeout=1.0, route_wait=0.005,
                 max_hops=20, retry_interval=0.25, heartbeat_timeout=3.0,
                 cells=None, cell_seed=0, cell_hops=None):
        if probe_count < 1 or probe_timeout <= 0 or route_wait < 0 or max_hops < 1:
            raise ValueError("invalid Beehive probe or routing settings")
        rng = ctx.rng("beehive-route")
        forwarding = (BeeForwarding(rng, max_hops) if cells is None
                      else BeeCellForwarding(rng, max_hops, cells=cells, seed=cell_seed,
                                         within_hops=cell_hops))
        super().__init__(ctx, placement=FirstFit(), forwarding=forwarding,
                         retry_interval=retry_interval, heartbeat_timeout=heartbeat_timeout)
        self.probe_count, self.probe_timeout, self.route_wait = probe_count, probe_timeout, route_wait
        self._rng = ctx.rng("beehive-probe")
        self._attempt = None
        self._request_jobs = {}
        self._blocked = set()
        self._route_pending = set()
        self._arrived = {}
        self._now = 0.0

    def handle(self, event, now):
        self._now = now
        match event:
            case Received(sender, ReserveReply() as reply):
                return self._bee_reply(sender, reply)
            case Received(_, ReleaseReply(reservation_id)):
                return self._outbox.acknowledged(("release", reservation_id))
            case TimerFired(("bee-probe", attempt_id)):
                if self._attempt and self._attempt.job_id == attempt_id and not self._attempt.local:
                    return self._finish_probe()
                return []
            case TimerFired(("bee-route", job_id)):
                return self._route(job_id)
            case Leave():
                return self._cancel_attempt() + super().handle(event, now)
        return super().handle(event, now)

    def _track(self, job, visited):
        super()._track(job, visited)
        self._arrived[job.job_id] = self._now
        self._blocked.discard(job.job_id)

    def _round_active(self):
        return self._attempt is not None

    def _maybe_start_round(self):
        if self._leaving:
            return self._hand_off_pending()
        if self._round_active() or not self._dirty:
            return []
        pending = [j for j in self._pending() if j.job.job_id not in self._blocked]
        if not pending:
            self._dirty = False
            return []
        self._dirty = False
        tracked = pending[0]
        self._attempt = _Attempt(tracked.job.job_id)
        tracked.phase = _Phase.RESERVING
        request_id = self._new_id("bee-local")
        self._attempt.requests[request_id] = self.ctx.node_id
        self._request_jobs[request_id] = tracked.job.job_id
        return [Send(self.ctx.node_id, ReserveRequest(request_id, tracked.job))]

    def _bee_reply(self, sender, reply):
        prefix = f"{self.ctx.node_id}:{self.ctx.incarnation}:bee-"
        if not reply.request_id.startswith(prefix):
            return []
        attempt = self._attempt
        if attempt and reply.request_id in attempt.grants:
            return []
        if not attempt or reply.request_id not in attempt.requests or attempt.requests[reply.request_id] != sender:
            if reply.granted and reply.reservation_id and reply.reservation_id not in self._by_reservation:
                return self._release_grant(sender, reply.reservation_id)
            return []
        del attempt.requests[reply.request_id]
        if attempt.local:
            if reply.granted and reply.reservation_id:
                self._attempt = None
                return self._select(sender, reply)
            rejected = Observe(ReservationRejected(attempt.job_id, sender, reply.reason or "reservation rejected"))
            return [rejected, *self._probe_neighbors()]
        actions = []
        if not reply.granted:
            actions.append(Observe(ReservationRejected(attempt.job_id, sender, reply.reason or "reservation rejected")))
        if reply.granted and reply.reservation_id:
            attempt.grants[reply.request_id] = (sender, reply)
        if not attempt.requests:
            return [*actions, CancelTimer(("bee-probe", attempt.job_id)), *self._finish_probe()]
        return actions

    def _probe_neighbors(self):
        attempt = self._attempt
        assert attempt is not None
        attempt.local = False
        candidates = sorted(self.ctx.neighbors() & self.ctx.live())
        attempt.peers = tuple(self._rng.sample(candidates, min(self.probe_count, len(candidates))))
        if not attempt.peers:
            return self._finish_probe()
        job = self._jobs[attempt.job_id].job
        actions = [SetTimer(("bee-probe", attempt.job_id), self.probe_timeout)]
        for peer in attempt.peers:
            request_id = self._new_id("bee-probe")
            attempt.requests[request_id] = peer
            self._request_jobs[request_id] = job.job_id
            actions.append(Send(peer, ReserveRequest(request_id, job)))
        return actions

    def _finish_probe(self):
        attempt = self._attempt
        if attempt is None:
            return []
        self._attempt = None
        grants = sorted(attempt.grants.items(), key=lambda item: attempt.peers.index(item[1][0]))
        actions = []
        if grants:
            _, (sender, chosen) = grants[0]
            for _, (peer, reply) in grants[1:]:
                actions += self._release_grant(peer, reply.reservation_id)
            return actions + self._select(sender, chosen)
        self._request_jobs.clear()
        tracked = self._jobs.get(attempt.job_id)
        if tracked is not None and tracked.phase is _Phase.RESERVING:
            tracked.phase = _Phase.PENDING
            self._blocked.add(attempt.job_id)
            delay = max(0.0, self._arrived.get(attempt.job_id, self._now) + self.route_wait - self._now)
            self._route_pending.add(attempt.job_id)
            actions.append(SetTimer(("bee-route", attempt.job_id), delay))
        self._dirty = True
        return actions + self._round_step_done()

    def _select(self, sender, reply):
        job_id = self._request_jobs[reply.request_id]
        tracked = self._jobs.get(job_id)
        if tracked is None or reply.status is None or reply.group is None:
            return self._release_grant(sender, reply.reservation_id)
        self._request_jobs.clear()
        tracked.worker, tracked.group = sender, reply.group
        tracked.gpu_type = reply.status.spec.gpus[reply.group].gpu_type
        self._reserving[reply.request_id] = job_id
        self._dirty = True
        return super()._reserved(sender, reply)

    def _release_grant(self, sender, reservation_id):
        key = ("release", reservation_id)
        if key in self._outbox:
            return []
        return self._outbox.send(key, sender, ReleaseRequest(reservation_id))

    def _route(self, job_id):
        self._route_pending.discard(job_id)
        tracked = self._jobs.get(job_id)
        if job_id not in self._blocked or tracked is None or tracked.phase is not _Phase.PENDING:
            return []
        hop = self.forwarding.next_hop(
            tracked.job, tracked.visited, self.ctx.neighbors(), self.ctx.live(), self.ctx.links()
        )
        if hop is None:
            return []
        self._blocked.discard(job_id)
        tracked.phase = _Phase.FORWARDING
        tracked.handoff_id = self._new_id("handoff")
        msg = ForwardJob(tracked.job, tracked.visited, tracked.handoff_id)
        actions = self._outbox.send(("forward", tracked.handoff_id), hop, msg)
        return [*actions, Observe(JobForwarded(job_id, hop))]

    def _retry(self):
        self._retry_armed = False
        actions = []
        for tracked in self._pending():
            job_id = tracked.job.job_id
            if job_id in self._route_pending:
                continue
            self._blocked.discard(job_id)
            self._arrived[job_id] = self._now
            tracked.visited = (self.ctx.node_id,)
            actions.append(Observe(PlacementRetried(job_id, "no capacity found")))
        actions += self._request_round()
        return actions + self._round_step_done()

    def _finished(self, sender, notice):
        actions = super()._finished(sender, notice)
        if notice.job_id not in self._jobs:
            self._arrived.pop(notice.job_id, None)
            self._blocked.discard(notice.job_id)
            self._route_pending.discard(notice.job_id)
            actions.append(CancelTimer(("bee-route", notice.job_id)))
        return actions

    def _forward_acked(self, job_id, handoff_id):
        actions = super()._forward_acked(job_id, handoff_id)
        if job_id not in self._jobs:
            self._arrived.pop(job_id, None)
            self._blocked.discard(job_id)
            self._route_pending.discard(job_id)
        return actions

    def _stop_in_flight(self, tracked):
        actions = []
        if self._attempt and self._attempt.job_id == tracked.job.job_id:
            actions += self._cancel_attempt()
        return actions + super()._stop_in_flight(tracked)

    def _cancel_attempt(self):
        attempt, self._attempt = self._attempt, None
        if attempt is None:
            return []
        self._request_jobs.clear()
        actions = [CancelTimer(("bee-probe", attempt.job_id))]
        for sender, reply in attempt.grants.values():
            actions += self._release_grant(sender, reply.reservation_id)
        return actions

"""
Tests for the centralized design's registry membership.
"""

import pytest

from torchsched import clusters
from torchsched.membership.coordinator import CoordinatorMembership
from torchsched.node import NodeContext
from torchsched.placement.first_fit import FirstFit
from torchsched.runtime.sim import Simulator
from torchsched.scenarios import MessageLoss
from torchsched.types.actions import Send, SetTimer
from torchsched.types.events import Boot, Leave, Received, TimerFired
from torchsched.types.messages import (
    Alive,
    Join,
    JoinReply,
    MembershipChanged,
    ReportStatus,
)
from torchsched.types.metrics import JobCompleted, JobInterrupted, JobStarted
from torchsched.types.models import GpuGroup, Job, Member, MemberState, NodeSpec


def registry(node_id, incarnation=1):
    ctx = NodeContext(NodeSpec(node_id), incarnation=incarnation, seed=0)
    return CoordinatorMembership(ctx, coordinator="coord", lease=3.0, renew_every=1.0)


def sent(actions, kind):
    return [a for a in actions if isinstance(a, Send) and isinstance(a.msg, kind)]


def test_worker_joins_until_answered_then_renews_and_reports():
    worker = registry("w")
    [join] = sent(worker.handle(Boot(), 0.0), Join)
    assert join.to == "coord" and join.msg.member == Member("w", 1)
    assert sent(worker.handle(TimerFired(("join",)), 1.0), Join)
    actions = worker.handle(Received("coord", JoinReply((Member("coord", 1),))), 1.1)
    assert sent(actions, ReportStatus) and SetTimer(("renew",), 1.0) in actions
    assert worker.handle(TimerFired(("join",)), 2.0) == []
    actions = worker.handle(TimerFired(("renew",)), 2.1)
    [alive] = sent(actions, Alive)
    assert alive.msg.member == Member("w", 1)
    assert sent(actions, ReportStatus)
    [bye] = sent(worker.handle(Leave(), 3.0), Alive)
    assert bye.msg.member.state is MemberState.LEFT
    assert worker.handle(TimerFired(("renew",)), 3.1) == []


def test_coordinator_registers_expires_and_takes_back():
    coord = registry("coord")
    coord.handle(Boot(), 0.0)
    actions = coord.handle(Received("w", Join(Member("w", 1))), 0.1)
    assert sent(actions, JoinReply) and SetTimer(("lease", "w"), 3.0) in actions
    assert coord.live() == {"coord", "w"}
    # Renewals restart the lease without a reply.
    assert not sent(coord.handle(Received("w", Alive(Member("w", 1))), 1.0), JoinReply)
    [changed] = sent(coord.handle(TimerFired(("lease", "w")), 4.0), MembershipChanged)
    assert changed.msg.changes[0].state is MemberState.DEAD
    assert coord.live() == {"coord"}
    # A late renewal brings it back, and it is asked to report again.
    actions = coord.handle(Received("w", Alive(Member("w", 1))), 4.5)
    assert sent(actions, JoinReply)
    assert coord.view()["w"] == Member("w", 1, refute=1)
    # A restart, then a delayed message from the earlier life.
    coord.handle(Received("w", Alive(Member("w", 2))), 5.0)
    coord.handle(Received("w", Alive(Member("w", 1, state=MemberState.LEFT))), 5.1)
    assert coord.view()["w"].boot == 2 and coord.view()["w"].live
    coord.handle(Received("w", Alive(Member("w", 2, state=MemberState.LEFT))), 6.0)
    assert coord.live() == {"coord"}
    # Records about other nodes are ignored.
    assert coord.handle(Received("x", Join(Member("w", 9))), 7.0) == []


def specs(count=3):
    return [NodeSpec(f"w{i}", [GpuGroup("A100", 1, 80)]) for i in range(count)]


def simulate(count=3, **options):
    nodes = clusters.centralized(
        specs(count), placement=FirstFit(backfill=True), membership="registry", **options
    )
    return Simulator(nodes, latency=0.02)


def metrics(result, kind):
    return [o for o in result.observations if isinstance(o.metric, kind)]


def test_dead_busy_worker_is_noticed_by_its_lease():
    sim = simulate()
    for index in range(3):
        sim.submit(Job(f"j{index}", 1, 40, {"A100": 10.0}), at=1.0, node_id="coordinator")
    sim.crash("w1", at=2.0)
    result = sim.run(until=200, until_jobs_done=True)
    [interrupted] = metrics(result, JobInterrupted)
    assert interrupted.metric.worker == "w1" and interrupted.metric.reason == "member dead"
    assert result.messages["Heartbeat"] == 0
    assert len(metrics(result, JobCompleted)) == 3


def test_dead_idle_worker_receives_no_placements():
    sim = simulate()
    sim.crash("w0", at=0.5)
    sim.submit(Job("j", 1, 40, {"A100": 1.0}), at=5.0, node_id="coordinator")
    result = sim.run(until=200, until_jobs_done=True)
    assert [o.metric.worker for o in metrics(result, JobStarted)] != ["w0"]
    assert result.messages["ReserveRequest"] == 1


def test_lost_boot_report_is_repaired_and_a_joiner_gets_work():
    sim = simulate(count=1)
    # Both the boot report and the one after registering are lost.
    sim.losses += (MessageLoss(end=0.5, kinds=frozenset({"StatusPush"})),)
    build = clusters.centralized_worker(
        coordinator="coordinator",
        seed=0,
        lease_seconds=30.0,
        membership=clusters.registry(),
        heartbeats=False,
    )
    sim.add_node(build(NodeSpec("late", [GpuGroup("L40", 1, 48)])), at=2.0)
    sim.submit(Job("a", 1, 40, {"A100": 1.0}), at=1.0, node_id="coordinator")
    sim.submit(Job("l", 1, 40, {"L40": 1.0}), at=3.0, node_id="coordinator")
    result = sim.run(until=100, until_jobs_done=True)
    workers = {o.metric.job_id: o.metric.worker for o in metrics(result, JobStarted)}
    assert workers == {"a": "w0", "l": "late"}
    assert result.dropped["StatusPush"] == 2


def test_config_selects_the_registry():
    config = {
        "design": "centralized",
        "centralized": {"membership": "registry", "lease": 2.0},
        "workers": [{"id": "w", "gpus": [{"gpu_type": "A100", "count": 1, "vram_gb": 80}]}],
        "joiners": [{"id": "j", "gpus": [{"gpu_type": "A100", "count": 1, "vram_gb": 80}]}],
    }
    nodes = clusters.from_config(config, include_joiners=True)
    assert [n.node_id for n in nodes] == ["w", "j", "coordinator"]
    assert all(isinstance(n.membership, CoordinatorMembership) for n in nodes)
    with pytest.raises(ValueError, match="joiners"):
        clusters.from_config({**config, "centralized": {}}, include_joiners=True)


def test_coordinator_forgets_departed_workers_at_once_and_dead_ones_later():
    ctx = NodeContext(NodeSpec("coord"), incarnation=1, seed=0)
    coord = CoordinatorMembership(ctx, coordinator="coord", dead_ttl=60.0)
    coord.handle(Boot(), 0.0)
    for worker in ("a", "b"):
        coord.handle(Received(worker, Join(Member(worker, 1))), 0.1)
    # A departure still reaches the scheduler, but leaves no record.
    actions = coord.handle(Received("a", Alive(Member("a", 1, state=MemberState.LEFT))), 1.0)
    [changed] = sent(actions, MembershipChanged)
    assert changed.msg.changes[0].state is MemberState.LEFT
    assert "a" not in coord.view()
    # A death is kept for dead_ttl, then forgotten.
    actions = coord.handle(TimerFired(("lease", "b")), 3.1)
    assert SetTimer(("forget", "b"), 60.0) in actions
    coord.handle(TimerFired(("forget", "b")), 63.1)
    assert set(coord.view()) == {"coord"}
    # A forgotten worker that returns registers again.
    actions = coord.handle(Received("b", Alive(Member("b", 1))), 70.0)
    assert sent(actions, JoinReply) and coord.live() == {"coord", "b"}
    # A forget timer for a record that came back is ignored.
    coord.handle(TimerFired(("forget", "b")), 71.0)
    assert "b" in coord.view()

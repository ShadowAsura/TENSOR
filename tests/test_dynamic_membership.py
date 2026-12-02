"""
End-to-end tests of peer-to-peer designs on SWIM membership: crashes,
joins and leaves while jobs run.
"""

import pytest

from torchsched import clusters
from torchsched.dissemination.gossip import GossipDissemination
from torchsched.forwarding.ring import RingForwarding
from torchsched.placement.first_fit import FirstFit
from torchsched.runtime.sim import Simulator
from torchsched.scenarios import NodeJoin, NodeLeave, Scenario
from torchsched.topology import StableRing, ring_order
from torchsched.types.metrics import JobCompleted, JobInterrupted, JobStarted
from torchsched.types.models import GpuGroup, Job, NodeSpec
from torchsched.workloads import poisson_workload

IDS = [f"n{i}" for i in range(8)]
SEED = 0


def specs(ids=IDS):
    return [NodeSpec(node_id, [GpuGroup("A100", 1, 80)]) for node_id in ids]


def options():
    return dict(
        placement=FirstFit(backfill=True),
        forwarding=RingForwarding(seed=SEED),
        retry_interval=0.25,
        seed=SEED,
    )


def membership():
    return clusters.swim(
        topology=StableRing(radius=1, seed=SEED), introducers=IDS[:2], seeds=IDS
    )


def build():
    return clusters.peer_node(
        membership=membership(),
        dissemination=lambda ctx: GossipDissemination(ctx, interval=0.5, max_staleness=3.0),
        lease_seconds=30.0,
        heartbeats=False,
        **options(),
    )


def simulate():
    nodes = clusters.gossip(
        specs(), membership=membership(), interval=0.5, max_staleness=3.0, **options()
    )
    return Simulator(nodes, latency=0.02)


def metrics(result, kind):
    return [o for o in result.observations if isinstance(o.metric, kind)]


def completed(result):
    return {o.metric.job_id for o in metrics(result, JobCompleted)}


def test_a_permanently_crashed_node_no_longer_blocks_the_ring():
    sim = simulate()
    # A job only n-last can run, submitted where it must pass the crashed
    # node: on the ring, the crashed node sits right after the submitter.
    order = ring_order(IDS, SEED)
    crashed, submitter = order[3], order[2]
    for index in range(12):
        sim.submit(Job(f"j{index}", 1, 40, {"A100": 5.0}), at=2.0 + index * 0.1, node_id=submitter)
    sim.crash(crashed, at=1.0)
    result = sim.run(until=200, until_jobs_done=True)
    assert completed(result) == {f"j{index}" for index in range(12)}
    assert result.lost_jobs == set()
    assert all(o.metric.worker != crashed for o in metrics(result, JobStarted))


def test_membership_interrupts_jobs_on_a_dead_worker_without_heartbeats():
    sim = simulate()
    for index in range(8):
        sim.submit(Job(f"j{index}", 1, 40, {"A100": 20.0}), at=1.0, node_id="n0")
    sim.run(until=1.5)
    # A job running on another node than its scheduler, so the crash loses
    # only the run and not the job's owner.
    worker = next(
        o.metric.worker
        for o in metrics(sim.result, JobStarted)
        if o.metric.worker != o.node_id
        and not any(p.node_id == o.metric.worker for p in metrics(sim.result, JobStarted))
    )
    sim.crash(worker, at=2.0)
    result = sim.run(until=200, until_jobs_done=True)
    [interrupted] = metrics(result, JobInterrupted)
    assert interrupted.metric.worker == worker
    assert interrupted.metric.reason == "member dead"
    assert result.messages["Heartbeat"] == 0
    assert completed(result) == {f"j{index}" for index in range(8)}


@pytest.mark.parametrize("seed", range(3))
def test_random_workload_with_a_join_and_a_leave_loses_nothing(seed):
    sim = simulate()
    for index, submission in enumerate(poisson_workload(seed, 60, 4.0)):
        sim.submit(submission.job, at=submission.at, node_id=IDS[index % 4])
    scenario = Scenario(
        joins=(NodeJoin(NodeSpec("late", [GpuGroup("A100", 2, 80), GpuGroup("L40", 2, 48)]), 3.0),),
        leaves=(NodeLeave("n6", 5.0),),
    )
    sim.apply(scenario, build=build())
    result = sim.run(until=1000, until_jobs_done=True)
    assert result.lost_jobs == set()
    assert len(completed(result)) == 60
    assert any(o.metric.worker == "late" for o in metrics(result, JobStarted))
    assert not any(o.metric.worker == "n6" and o.time > 5.0 for o in metrics(result, JobStarted))


def test_a_leaving_scheduler_hands_off_its_queue():
    sim = simulate()
    for index in range(10):
        sim.submit(Job(f"j{index}", 1, 40, {"A100": 8.0}), at=1.0, node_id="n5")
    sim.leave("n5", at=1.5)
    result = sim.run(until=500, until_jobs_done=True)
    assert result.lost_jobs == set()
    assert completed(result) == {f"j{index}" for index in range(10)}
    assert all(o.node_id != "n5" for o in metrics(result, JobCompleted))


# ==================================================
# Config
# ==================================================

CONFIG = {
    "design": "gossip",
    "workers": [{"id": n, "gpus": [{"gpu_type": "A100", "count": 1, "vram_gb": 80}]} for n in IDS],
    "joiners": [{"id": "late", "gpus": [{"gpu_type": "L40", "count": 1, "vram_gb": 48}]}],
    "addresses": {"n0": "http://n0:8000"},
    "gossip": {
        "interval": 0.5,
        "max_staleness": 3.0,
        "retry_interval": 0.25,
        "membership": {"kind": "swim", "introducers": ["n0"], "period": 0.4},
    },
}


def test_config_builds_swim_nodes_with_joiners_and_addresses():
    from torchsched.membership.swim import SwimMembership

    nodes = clusters.from_config(CONFIG)
    assert [n.node_id for n in nodes] == IDS
    nodes = clusters.from_config(CONFIG, include_joiners=True)
    assert [n.node_id for n in nodes][-1] == "late"
    membership = nodes[0].membership
    assert isinstance(membership, SwimMembership)
    assert membership.period == 0.4 and membership.introducers == ()
    assert nodes[1].membership.introducers == ("n0",)
    assert isinstance(membership.topology, StableRing)
    assert nodes[0].ctx.address == "http://n0:8000" and nodes[1].ctx.address is None
    assert nodes[0].scheduler.heartbeat_timeout is None
    # Workers start knowing each other, but not the joiners.
    assert membership.live() == set(IDS)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"membership": "static"}, "joiners need dynamic membership"),
        ({"topology": "ring"}, "unknown topology"),
        ({"membership": {"kind": "swim", "bogus": 1}}, "unknown swim options"),
        ({"membership": {"kind": "raft"}}, "unknown membership"),
    ],
)
def test_config_rejects_bad_membership(change, message):
    config = {**CONFIG, "gossip": {**CONFIG["gossip"], **change}}
    with pytest.raises(ValueError, match=message):
        clusters.from_config(config, include_joiners=True)


def test_single_neighborhood_memberships_have_no_links():
    from torchsched.membership.static import StaticMembership

    assert StaticMembership({"a", "b"}).links() == frozenset()

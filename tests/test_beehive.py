"""Beehive placement, routing and reservation cleanup."""
from collections import defaultdict

from torchsched import clusters, topology
from torchsched.beehive import BeehiveScheduler
from torchsched.runtime.sim import Simulator
from torchsched.types.actions import Send, SetTimer
from torchsched.types.events import Boot, JobSubmitted, Received, TimerFired
from torchsched.types.messages import ForwardJob, ReleaseRequest, ReserveReply, ReserveRequest
from torchsched.types.metrics import JobCompleted
from torchsched.types.models import GpuGroup, Job, NodeSpec
from torchsched.workloads import poisson_workload


def spec(node, kind="A100"):
    return NodeSpec(node, [GpuGroup(kind, 2, 80 if kind == "A100" else 48)])


def cluster():
    specs = [spec("a", "L40"), spec("b"), spec("c")]
    return clusters.beehive(specs, neighborhoods=topology.full_mesh([s.node_id for s in specs]))


def sends(actions, typ):
    return [a for a in actions if isinstance(a, Send) and isinstance(a.msg, typ)]


def test_local_first_and_unused_reservations_are_released():
    a, b, c = cluster()
    for node in (a, b, c):
        node.handle(Boot(), 0)
    job = Job("j", 1, 80, {"A100": 1})
    [local] = sends(a.handle(JobSubmitted(job), 0), ReserveRequest)
    assert local.to == "a"
    [rejection] = sends(a.handle(Received("a", local.msg), 0), ReserveReply)
    probes = sends(a.handle(Received("a", rejection.msg), 0), ReserveRequest)
    assert {p.to for p in probes} == {"b", "c"}
    grants = []
    for probe in probes:
        worker = b if probe.to == "b" else c
        [grant] = sends(worker.handle(Received("a", probe.msg), 0.01), ReserveReply)
        grants.append((worker, grant))
    # A duplicate reply while the probe is open must not release its grant.
    assert not sends(a.handle(Received(grants[0][0].node_id, grants[0][1].msg), 0.02), ReleaseRequest)
    assert not sends(a.handle(Received(grants[0][0].node_id, grants[0][1].msg), 0.02), ReleaseRequest)
    actions = a.handle(Received(grants[1][0].node_id, grants[1][1].msg), 0.02)
    [release] = sends(actions, ReleaseRequest)
    losing = b if release.to == "b" else c
    losing.handle(Received("a", release.msg), 0.02)
    assert losing.worker.status(0.02).free_gpus == (2,)


def test_late_grant_after_timeout_is_released():
    a, b, c = cluster()
    for node in (a, b, c):
        node.handle(Boot(), 0)
    [local] = sends(a.handle(JobSubmitted(Job("j", 1, 80, {"A100": 1})), 0), ReserveRequest)
    [rejection] = sends(a.handle(Received("a", local.msg), 0), ReserveReply)
    probes = sends(a.handle(Received("a", rejection.msg), 0), ReserveRequest)
    [probe] = [p for p in probes if p.to == "b"]
    [grant] = sends(b.handle(Received("a", probe.msg), 0.01), ReserveReply)
    a.handle(TimerFired(("scheduler", "bee-probe", "j")), 1)
    [release] = sends(a.handle(Received("b", grant.msg), 1.01), ReleaseRequest)
    b.handle(Received("a", release.msg), 1.02)
    assert b.worker.status(1.02).free_gpus == (2,)


def test_simulation_completes_heterogeneous_workload_without_overbooking():
    specs = [spec("a", "L40"), spec("b"), spec("c")]
    def run():
        nodes = clusters.beehive(specs, neighborhoods=topology.full_mesh([s.node_id for s in specs]))
        sim = Simulator(nodes, latency=0.02)
        workload = poisson_workload(seed=7, count=30, arrival_rate=2)
        for i, submission in enumerate(workload):
            sim.submit(submission.job, at=submission.at, node_id=specs[i % 3].node_id)
        return workload, sim.run(until=2000, until_jobs_done=True)
    workload, result = run()
    assert {o.metric.job_id for o in result.observations if isinstance(o.metric, JobCompleted)} == {s.job.job_id for s in workload}
    usage = defaultdict(list)
    for e in result.executions:
        usage[e.node_id].extend([(e.start, e.gpu_count), (e.end, -e.gpu_count)])
    for deltas in usage.values():
        used = 0
        for _, delta in sorted(deltas):
            used += delta
            assert 0 <= used <= 2
    assert run()[1].observations == result.observations


def test_config_constructs_beehive():
    nodes = clusters.from_config({"design": "beehive", "workers": [
        {"id": n, "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]} for n in "abc"
    ], "beehive": {"topology": "full", "max_hops": 3}})
    assert all(isinstance(n.scheduler, BeehiveScheduler) for n in nodes)
    assert nodes[0].scheduler.forwarding.max_hops == 3

def test_routing_wait_survives_retry_and_hop_limit():
    a, b, c = clusters.beehive(
        [spec("a", "L40"), spec("b", "L40"), spec("c")],
        neighborhoods={"a": frozenset({"b"}), "b": frozenset({"a", "c"}), "c": frozenset({"b"})},
        route_wait=2.0, retry_interval=0.25, max_hops=1,
    )
    for node in (a, b, c):
        node.handle(Boot(), 0)
    [local] = sends(a.handle(JobSubmitted(Job("j", 1, 80, {"A100": 1})), 0), ReserveRequest)
    [rejection] = sends(a.handle(Received("a", local.msg), 0), ReserveReply)
    [probe] = sends(a.handle(Received("a", rejection.msg), 0), ReserveRequest)
    [denied] = sends(b.handle(Received("a", probe.msg), 0), ReserveReply)
    actions = a.handle(Received("b", denied.msg), 0)
    assert SetTimer(("scheduler", "bee-route", "j"), 2.0) in actions
    a.handle(TimerFired(("scheduler", "retry")), 0.25)
    [forward] = sends(a.handle(TimerFired(("scheduler", "bee-route", "j")), 2.0), ForwardJob)
    assert forward.to == "b"
    assert a.scheduler.forwarding.next_hop(None, ("a", "b"), frozenset({"c"}), frozenset({"a", "b", "c"})) is None

def test_lost_release_expires_and_returns_capacity():
    from torchsched.scenarios import MessageLoss

    nodes = cluster()
    sim = Simulator(nodes, latency=0.02, losses=[MessageLoss(kinds={"ReleaseRequest"})])
    sim.submit(Job("j", 1, 80, {"A100": 0.5}), at=0, node_id="a")
    result = sim.run(until=35)
    assert any(isinstance(o.metric, JobCompleted) for o in result.observations)
    assert result.messages["ReleaseRequest"] > 0
    assert all(node.worker.status(35).free_gpus == (2,) for node in nodes)


def test_crashed_worker_job_is_retried():
    specs = [spec("a", "L40"), spec("b"), spec("c")]
    nodes = clusters.beehive(specs, neighborhoods=topology.full_mesh(["a", "b", "c"]))
    sim = Simulator(nodes, latency=0.02)
    sim.submit(Job("j", 1, 80, {"A100": 10}), at=0, node_id="a")
    sim.run(until=0.15)
    worker = nodes[0].scheduler._jobs["j"].worker
    assert worker in {"b", "c"}
    sim.crash(worker, at=0.2)
    result = sim.run(until=100, until_jobs_done=True)
    assert any(isinstance(o.metric, JobCompleted) and o.metric.job_id == "j" for o in result.observations)
    assert len(result.executions) >= 2

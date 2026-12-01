"""Sia-style optimization, solver failures, and scheduler integration."""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.optimize

from experiments.runner import Setup, expand_cases, simulate
from torchsched import clusters, topology
from torchsched.clusters import from_config
from torchsched.forwarding.ring import RingForwarding
from torchsched.placement.first_fit import FirstFit
from torchsched.placement.sia import SiaPlacement
from torchsched.runtime.sim import Simulator
from torchsched.types.metrics import JobCompleted, ReservationRejected
from torchsched.types.models import Assignment, GpuGroup, Job, NodeSpec, Status
from torchsched.workloads import heterogeneous_workload, poisson_workload


def status(node, *groups, free=None):
    return Status(NodeSpec(node, groups), free or tuple(g.count for g in groups), 1, 0, 0)


def test_joint_matching_uses_job_specific_speedups():
    candidates = [status("a", GpuGroup("A", 1, 40)), status("b", GpuGroup("B", 1, 40))]
    jobs = [Job("weak", 1, 0, {"A": 10, "B": 9}), Job("strong", 1, 0, {"A": 10, "B": 2})]
    # Candidate order makes first fit waste B on the weak job.
    candidates.reverse()
    plan = SiaPlacement().plan(jobs, candidates, 0)
    assert plan == [Assignment("weak", "a", 0), Assignment("strong", "b", 0)]
    assert FirstFit().plan(jobs, candidates, 0) != plan
    assert SiaPlacement().plan(jobs, candidates, 0) == plan


def test_capacity_compatibility_mixed_groups_and_empty_inputs():
    candidates = [status("n", GpuGroup("A", 2, 24), GpuGroup("B", 2, 80), free=(1, 2))]
    jobs = [Job("large", 2, 60, {"B": 5}), Job("small", 1, 20, {"A": 5}),
            Job("incompatible", 1, 90, {"B": 1})]
    assert SiaPlacement().plan(jobs, candidates, 0) == [Assignment("large", "n", 1), Assignment("small", "n", 0)]
    assert SiaPlacement().plan([], candidates, 0) == []
    assert SiaPlacement().plan(jobs, [], 0) == []
    assert SiaPlacement().plan(jobs, [status("n", GpuGroup("A", 2, 24), free=(0,))], 0) == []


@pytest.mark.parametrize("result", [
    SimpleNamespace(status=1, x=None),
    SimpleNamespace(status=2, x=[1, 0]),
    SimpleNamespace(status=1, x=[1, 1]),
    SimpleNamespace(status=1, x=[0.5, 0.5]),
    SimpleNamespace(status=1, x=[np.nan, 0]),
])
def test_solver_failure_and_invalid_incumbent_fall_back(monkeypatch, result):
    monkeypatch.setattr(scipy.optimize, "milp", lambda **kwargs: result)
    candidates = [status("n", GpuGroup("A", 1, 40))]
    jobs = [Job("one", 1, 0, {"A": 1}), Job("two", 1, 0, {"A": 1})]
    assert SiaPlacement().plan(jobs, candidates, 0) == [Assignment("one", "n", 0)]


def test_solver_limit_uses_feasible_incumbent(monkeypatch):
    monkeypatch.setattr(scipy.optimize, "milp", lambda **kwargs: SimpleNamespace(status=1, x=[0, 1]))
    candidates = [status("n", GpuGroup("A", 1, 40))]
    jobs = [Job("one", 1, 0, {"A": 1}), Job("two", 1, 0, {"A": 1})]
    assert SiaPlacement().plan(jobs, candidates, 0) == [Assignment("two", "n", 0)]


def test_solver_exception_falls_back(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("solver failure")
    monkeypatch.setattr(scipy.optimize, "milp", fail)
    assert SiaPlacement().plan([Job("j", 1, 0, {"A": 1})], [status("n", GpuGroup("A", 1, 40))], 0) == [Assignment("j", "n", 0)]


def test_configuration_and_legacy_default():
    config = {"design": "centralized", "workers": [{"id": "w", "gpus": [{"gpu_type": "A", "count": 1, "vram_gb": 40}]}]}
    nodes = from_config(config)
    assert isinstance(next(n for n in nodes if n.node_id == "coordinator").scheduler.placement, FirstFit)
    config["placement"] = {"kind": "sia"}
    assert isinstance(next(n for n in from_config(config) if n.node_id == "coordinator").scheduler.placement, SiaPlacement)
    config["placement"] = {"kind": "invalid"}
    with pytest.raises(ValueError, match="unknown placement"):
        from_config(config)


def test_heterogeneous_workload_keeps_arrivals_and_legacy_unchanged():
    legacy = poisson_workload(2, 30, 5)
    varied = heterogeneous_workload(2, 30, 5)
    assert varied == heterogeneous_workload(2, 30, 5)
    assert [s.at for s in varied] == [s.at for s in legacy]
    assert len({s.job.runtime_by_gpu["A100"] / s.job.runtime_by_gpu["L40"] for s in varied}) >= 3
    assert poisson_workload(2, 30, 5) == legacy


@pytest.mark.parametrize("design", ["centralized", "gossip", "periodic", "sampling"])
def test_end_to_end_sia_sweep_completes(design):
    setup = Setup(jobs=12, l40_nodes=1, a100_nodes=1, workload="heterogeneous")
    [case] = expand_cases(setup, designs=[design], placements=["sia"])
    first = simulate(case, 7)
    assert first["completed"] == setup.jobs
    assert first == simulate(case, 7)
    assert 0 < first["utilization"] <= 1


def test_peer_stale_view_rejection_and_no_overbooking():
    specs = [NodeSpec("a", [GpuGroup("A", 1, 40)]), NodeSpec("b", [GpuGroup("B", 1, 40)])]
    ids = [s.node_id for s in specs]
    nodes = clusters.periodic(
        specs, neighborhoods=topology.full_mesh(ids), placement=SiaPlacement(),
        forwarding=RingForwarding(ids), interval=1, max_staleness=5, retry_interval=0.25,
    )
    sim = Simulator(nodes, latency=0.05)
    sim.submit(Job("first", 1, 0, {"A": 1}), at=1.2, node_id="a")
    sim.submit(Job("second", 1, 0, {"A": 1}), at=1.2, node_id="b")
    result = sim.run(until=30, until_jobs_done=True)
    assert len([o for o in result.observations if isinstance(o.metric, JobCompleted)]) == 2
    assert any(isinstance(o.metric, ReservationRejected) for o in result.observations)
    executions = sorted(result.executions, key=lambda e: e.start)
    assert len(executions) == 2
    assert executions[0].end <= executions[1].start

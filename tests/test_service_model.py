"""
Tests for the simulator's node service-time model.
"""

import pytest

from torchsched.clusters import centralized
from torchsched.placement.first_fit import FirstFit
from torchsched.runtime.sim import ServiceModel, Simulator
from torchsched.types.events import JobSubmitted, Received
from torchsched.types.messages import LookupReply, StatusChanged, StatusPush
from torchsched.types.metrics import JobCompleted
from torchsched.types.models import GpuGroup, Job, NodeSpec, Status


def status(node_id):
    return Status(NodeSpec(node_id, [GpuGroup("A100", 2, 80)]), (2,), 1, 0, 0.0)


def test_cost_is_per_event_plus_per_status_carried():
    model = ServiceModel(per_event=0.001, per_status=0.0001)
    one, two = status("a"), status("b")
    assert model.cost(JobSubmitted(Job("j", 1, 1, {"A100": 1.0}))) == 0.001
    assert model.cost(Received("x", StatusChanged(one))) == pytest.approx(0.0011)
    assert model.cost(Received("x", StatusPush((one, two)))) == pytest.approx(0.0012)
    lookup = Received("x", LookupReply("l", (one,) * 10))
    assert model.cost(lookup) == pytest.approx(0.002)


def test_negative_service_times_are_rejected():
    with pytest.raises(ValueError):
        ServiceModel(per_event=-1)
    with pytest.raises(ValueError):
        ServiceModel(per_status=-1)


def run(workers, jobs, service):
    specs = [NodeSpec(f"w{i}", [GpuGroup("A100", 2, 80)]) for i in range(workers)]
    sim = Simulator(
        centralized(specs, placement=FirstFit(backfill=True)),
        latency=0.01,
        service=service,
    )
    for index in range(jobs):
        sim.submit(
            Job(f"j{index}", 1, 40, {"A100": 1.0}), at=0.01 * index, node_id="coordinator"
        )
    result = sim.run(until=1000, until_jobs_done=True)
    done = {o.metric.job_id for o in result.observations if isinstance(o.metric, JobCompleted)}
    assert len(done) == jobs
    return result


def test_no_service_model_means_instant_handling():
    result = run(4, 8, None)
    assert not result.busy_seconds


def test_busy_node_queues_work_and_finishes_later_than_instant_handling():
    instant = run(4, 8, None)
    slow = run(4, 8, ServiceModel(per_event=0.02, per_status=0.001))
    assert slow.end_time > instant.end_time
    assert slow.busy_seconds["coordinator"] > 0
    # One server per node: a node cannot be busy longer than the run.
    assert all(seconds <= slow.end_time for seconds in slow.busy_seconds.values())


def test_coordinator_scan_work_grows_with_the_cluster():
    # Only status records cost anything, so this isolates the work of
    # ingesting status updates and scanning every worker when planning.
    service = ServiceModel(per_event=0.0, per_status=0.0001)
    small = run(4, 16, service)
    large = run(32, 16, service)
    # Same jobs, 8x the workers: the coordinator ingests and scans more.
    assert large.busy_seconds["coordinator"] > 2 * small.busy_seconds["coordinator"]


def test_service_model_runs_are_deterministic():
    service = ServiceModel(per_event=0.001, per_status=0.0001)
    a, b = run(6, 12, service), run(6, 12, service)
    assert a.end_time == b.end_time
    assert dict(a.busy_seconds) == dict(b.busy_seconds)

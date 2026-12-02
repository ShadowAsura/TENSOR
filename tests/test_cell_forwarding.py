"""
Jobs crossing from cell to cell.
"""

from random import Random

import pytest

from torchsched import clusters
from torchsched.beehive import BeeCellForwarding
from torchsched.forwarding.cells import CellForwarding
from torchsched.forwarding.ring import RingForwarding
from torchsched.runtime.sim import Simulator
from torchsched.scenarios import Crash, Scenario
from torchsched.topology import cell_of
from torchsched.types.metrics import JobCompleted, JobStarted, RequestAbandoned
from torchsched.types.models import Job

CELLS, SEED = 3, 0
IDS = [f"n{i}" for i in range(12)]
JOB = Job("j", 1, 40, {"H100": 2.0})


def cell(node_id):
    return cell_of(node_id, cells=CELLS, seed=SEED)


def in_cell(index):
    return [n for n in IDS if cell(n) == index]


# ==================================================
# The policies
# ==================================================


def test_cell_forwarding_walks_the_cell_ring_before_leaving_the_cell():
    mates = in_cell(0)
    here, rest = mates[0], frozenset(mates[1:])
    live = frozenset(mates)
    outside = frozenset(in_cell(1) + in_cell(2))
    policy = CellForwarding(cells=CELLS, seed=SEED)
    ring = RingForwarding(seed=SEED)
    hop = policy.next_hop(JOB, [here], rest, live, outside)
    assert hop == ring.next_hop(JOB, [here], rest, live) and hop in rest


def test_cell_forwarding_leaves_for_an_unvisited_cell_once_the_cell_is_done():
    mates = in_cell(0)
    live = frozenset(mates)
    policy = CellForwarding(cells=CELLS, seed=SEED)
    # Everyone here has tried the job, so the ring's next node was visited.
    visited = list(mates)
    links = frozenset(in_cell(1)[:2] + in_cell(2)[:2])
    for _ in range(20):
        hop = policy.next_hop(JOB, visited, live - {visited[-1]}, live, links)
        assert hop in links
    # A cell the job has been to is not entered again.
    seen = [*mates, in_cell(1)[0]]
    for _ in range(20):
        assert policy.next_hop(JOB, seen, frozenset(), live, links) in in_cell(2)
    # Nowhere left to go: the lap ends.
    everywhere = [*mates, in_cell(1)[0], in_cell(2)[0]]
    assert policy.next_hop(JOB, everywhere, frozenset(), live, links) is None
    assert policy.next_hop(JOB, visited, frozenset(), live) is None  # no links


def test_cell_forwarding_keeps_ring_forwardings_hold():
    policy = CellForwarding(cells=CELLS, seed=SEED, hold=2.0)
    assert policy.hold(JOB) == 2.0


def test_bee_cell_forwarding_stays_in_the_cell_while_it_can_then_crosses():
    mates = in_cell(0)
    live = frozenset(mates)
    links = frozenset(in_cell(1)[:2])
    policy = BeeCellForwarding(Random(0), 20, cells=CELLS, seed=SEED)
    for _ in range(10):
        assert policy.next_hop(JOB, mates[:1], live - {mates[0]}, live, links) in mates[1:]
    assert policy.next_hop(JOB, mates, live, live, links) in links
    assert policy.next_hop(JOB, mates, live, live) is None  # no links
    # the hop limit counts every hop, across cells too
    capped = BeeCellForwarding(Random(0), len(mates) - 1, cells=CELLS, seed=SEED)
    assert capped.next_hop(JOB, mates, live, live, links) is None


# ==================================================
# End to end
# ==================================================


def workers():
    out = []
    for node_id in IDS:
        gpu = "H100" if node_id == TARGET else "A100"
        out.append({"id": node_id, "gpus": [{"gpu_type": gpu, "count": 1, "vram_gb": 80}]})
    return out


# Only this node can run JOB, and the job is submitted in another cell.
TARGET = in_cell(1)[0]
SUBMITTER = in_cell(0)[0]


def config(design, membership, **extra):
    section = {
        "topology": "cells",
        "cells": CELLS,
        "retry_interval": 0.25,
        "membership": {"kind": "swim", "period": 0.4} if membership == "swim" else "static",
    }
    if design in ("gossip", "periodic"):
        section |= {"interval": 0.5, "max_staleness": 3.0}
    if design == "sampling":
        section |= {"sample_size": 3}
    section |= extra
    return {"design": design, "seed": SEED, "workers": workers(), design: section}


def run(config, crashes=()):
    sim = Simulator(clusters.from_config(config), latency=0.02)
    if crashes:
        sim.apply(Scenario(crashes=tuple(crashes)))
    sim.submit(JOB, at=2.0, node_id=SUBMITTER)
    return sim.run(until=300, until_jobs_done=True)


def started_on(result):
    return [o.metric.worker for o in result.observations if isinstance(o.metric, JobStarted)]


@pytest.mark.parametrize("membership", ["static", "swim"])
@pytest.mark.parametrize("design", ["gossip", "periodic", "sampling", "beehive"])
def test_a_job_that_fits_only_in_another_cell_gets_there(design, membership):
    result = run(config(design, membership))
    done = {o.metric.job_id for o in result.observations if isinstance(o.metric, JobCompleted)}
    assert done == {"j"}
    assert TARGET in started_on(result)
    assert cell(SUBMITTER) != cell(TARGET)


@pytest.mark.parametrize("membership", ["static", "swim"])
def test_a_job_gets_past_dead_contacts(membership):
    # Almost every contact is down, so most handoffs go unanswered. The
    # scheduler gives up on each and the next lap tries another contact.
    down = in_cell(2) + in_cell(1)[1:]
    assert TARGET not in down and len(down) > 4
    cfg = config("gossip", membership, contacts=6)  # everyone links to TARGET
    result = run(cfg, crashes=[Crash(n, at=0.5) for n in down])
    done = {o.metric.job_id for o in result.observations if isinstance(o.metric, JobCompleted)}
    assert done == {"j"} and TARGET in started_on(result)
    assert not result.lost_jobs
    abandoned = [o.metric for o in result.observations if isinstance(o.metric, RequestAbandoned)]
    assert any(m.to in down for m in abandoned)  # the failure path really ran

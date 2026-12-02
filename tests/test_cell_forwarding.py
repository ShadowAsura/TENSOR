"""
Jobs crossing from cell to cell.
"""

from random import Random

import pytest

from torchsched import clusters
from torchsched.beehive import BeeCellForwarding
from torchsched.forwarding.cells import DEFAULT_CELL_HOPS, CellForwarding, ring_in_cells
from torchsched.forwarding.ring import RingForwarding
from torchsched.runtime.sim import Simulator
from torchsched.scenarios import Crash, Scenario
from torchsched.topology import cell_of
from torchsched.types.metrics import JobCompleted, JobForwarded, JobStarted, RequestAbandoned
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


def cell_state():
    mates = in_cell(0)
    return mates, frozenset(mates), frozenset(in_cell(1)[:2] + in_cell(2)[:2])


def test_hops_in_cell_counts_moves_since_entering_the_cell():
    crossing = CellForwarding(cells=CELLS, seed=SEED)._crossing
    a, b = in_cell(0)[:2]
    x, y = in_cell(1)[:2]
    assert crossing.hops_in_cell([a]) == 0
    assert crossing.hops_in_cell([a, b]) == 1
    assert crossing.hops_in_cell([a, b, x]) == 0  # entered a new cell
    assert crossing.hops_in_cell([a, b, x, y]) == 1


def test_without_a_within_policy_a_job_leaves_the_cell_at_once():
    mates, live, links = cell_state()
    policy = CellForwarding(cells=CELLS, seed=SEED)
    for _ in range(20):
        hop = policy.next_hop(JOB, [mates[0]], live - {mates[0]}, live, links)
        assert hop in links  # never a cell-mate, though some were free to try
    assert policy.next_hop(JOB, [mates[0]], live - {mates[0]}, live) is None  # no links


def test_a_within_policy_passes_the_job_on_for_at_most_within_hops():
    mates, live, links = cell_state()
    ring = RingForwarding(seed=SEED)
    policy = CellForwarding(cells=CELLS, seed=SEED, within=ring, within_hops=2)
    path = [mates[0]]
    for taken in range(2):
        hop = policy.next_hop(JOB, path, live - {path[-1]}, live, links)
        assert hop == ring.next_hop(JOB, path, live - {path[-1]}, live) and hop in live
        path.append(hop)
    # two hops taken: now it leaves, though the ring has more nodes to offer
    assert ring.next_hop(JOB, path, live - {path[-1]}, live) is not None
    assert policy.next_hop(JOB, path, live - {path[-1]}, live, links) in links


def test_within_hops_none_walks_the_whole_cell_before_leaving():
    mates, live, links = cell_state()
    policy = CellForwarding(cells=CELLS, seed=SEED, within=RingForwarding(seed=SEED))
    path = [mates[0]]
    while (hop := policy.next_hop(JOB, path, live - {path[-1]}, live, links)) in live:
        path.append(hop)
    assert sorted(path) == sorted(mates) and hop in links


def test_any_forwarding_policy_can_be_plugged_in_within_the_cell():
    class Fixed:
        name = "fixed"

        def __init__(self, to):
            self.to, self.calls = to, 0

        def next_hop(self, job, visited, neighbors, live, links=frozenset()):
            self.calls += 1
            return self.to

    mates, live, links = cell_state()
    within = Fixed(mates[2])
    policy = CellForwarding(cells=CELLS, seed=SEED, within=within, within_hops=1)
    assert policy.next_hop(JOB, [mates[0]], live, live, links) == mates[2]
    assert policy.next_hop(JOB, [mates[0], mates[2]], live, live, links) in links
    assert within.calls == 1  # not consulted once the limit is reached
    with pytest.raises(ValueError, match="within_hops"):
        CellForwarding(cells=CELLS, within_hops=-1)


def test_cell_forwarding_leaves_for_an_unvisited_cell_and_ends_the_lap_when_none_is_left():
    mates, live, links = cell_state()
    policy = CellForwarding(cells=CELLS, seed=SEED)
    seen = [*mates, in_cell(1)[0]]
    for _ in range(20):
        assert policy.next_hop(JOB, seen, frozenset(), live, links) in in_cell(2)
    everywhere = [*mates, in_cell(1)[0], in_cell(2)[0]]
    assert policy.next_hop(JOB, everywhere, frozenset(), live, links) is None


def test_cell_forwarding_keeps_the_hold():
    assert CellForwarding(cells=CELLS, seed=SEED, hold=2.0).hold(JOB) == 2.0
    assert ring_in_cells(cells=CELLS, seed=SEED, hops=0, hold=1.5).hold(JOB) == 1.5


def test_ring_in_cells_builds_the_standard_policies():
    assert ring_in_cells(cells=CELLS, seed=SEED, hops=0).within is None
    walk = ring_in_cells(cells=CELLS, seed=SEED, hops=2)
    assert isinstance(walk.within, RingForwarding) and walk.within_hops == 2
    assert ring_in_cells(cells=CELLS, seed=SEED, hops=None).within_hops is None
    assert DEFAULT_CELL_HOPS == {"gossip": 0, "periodic": 0, "sampling": 2, "beehive": 2}


def test_bee_cell_forwarding_walks_the_cell_for_within_hops_then_crosses():
    mates, live, links = cell_state()
    policy = BeeCellForwarding(Random(0), 20, cells=CELLS, seed=SEED, within_hops=2)
    path = [mates[0]]
    for _ in range(2):
        hop = policy.next_hop(JOB, path, live - {path[-1]}, live, links)
        assert hop in live and hop not in path
        path.append(hop)
    assert policy.next_hop(JOB, path, live, live, links) in links  # limit reached
    # unlimited: crosses only once the cell is used up
    whole = BeeCellForwarding(Random(0), 20, cells=CELLS, seed=SEED)
    assert whole.next_hop(JOB, mates[:1], live, live, links) in mates[1:]
    assert whole.next_hop(JOB, mates, live, live, links) in links
    assert whole.next_hop(JOB, mates, live, live) is None  # no links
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


# ==================================================
# How jobs move: config defaults and the hop limit
# ==================================================


def forwarding_of(design, **extra):
    node = clusters.from_config(config(design, "static", **extra))[0]
    return node.scheduler.forwarding


def test_gossip_and_periodic_leave_the_cell_at_once_by_default():
    for design in ("gossip", "periodic"):
        policy = forwarding_of(design)
        assert policy.within is None and policy.within_hops == 0


def test_sampling_and_beehive_pass_a_job_to_a_couple_of_neighbors_first():
    ring = forwarding_of("sampling")
    assert isinstance(ring.within, RingForwarding) and ring.within_hops == 2
    assert forwarding_of("beehive").within_hops == 2


def test_cell_hops_overrides_the_default_and_null_means_the_whole_cell():
    assert forwarding_of("gossip", cell_hops=1).within_hops == 1
    assert isinstance(forwarding_of("gossip", cell_hops=1).within, RingForwarding)
    assert forwarding_of("sampling", cell_hops=None).within_hops is None
    assert forwarding_of("sampling", cell_hops=0).within is None
    assert forwarding_of("beehive", cell_hops=0).within_hops == 0
    assert forwarding_of("beehive", cell_hops=None).within_hops is None


@pytest.mark.parametrize("bad", [-1, 1.5, "two", True])
def test_cell_hops_must_be_a_nonnegative_integer_or_null(bad):
    with pytest.raises(ValueError, match="cell_hops"):
        clusters.from_config(config("gossip", "static", cell_hops=bad))


def forwards(result):
    return [(cell(o.node_id), cell(o.metric.to)) for o in result.observations
            if isinstance(o.metric, JobForwarded)]


def within_and_across(result):
    moves = forwards(result)
    return sum(a == b for a, b in moves), sum(a != b for a, b in moves)


@pytest.mark.parametrize("design", ["gossip", "periodic"])
def test_gossip_and_periodic_only_ever_forward_across_cells(design):
    result = run(config(design, "static"))
    within, across = within_and_across(result)
    assert within == 0 and across > 0
    assert {o.metric.job_id for o in result.observations if isinstance(o.metric, JobCompleted)} == {"j"}


def test_sampling_tries_a_few_cell_mates_and_cell_hops_changes_how_many():
    few = within_and_across(run(config("sampling", "static")))[0]
    whole = within_and_across(run(config("sampling", "static", cell_hops=None)))[0]
    none = within_and_across(run(config("sampling", "static", cell_hops=0)))[0]
    assert none == 0 < few <= whole


def test_beehive_with_no_cell_hops_forwards_only_across_cells_and_still_arrives():
    result = run(config("beehive", "static", cell_hops=0))
    within, across = within_and_across(result)
    assert within == 0 and across > 0
    assert TARGET in started_on(result)

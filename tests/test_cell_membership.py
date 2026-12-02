"""
SWIM scoped to cells: each node tracks only its own cell.
"""

from collections import Counter

import pytest

from torchsched import clusters
from torchsched.membership.swim import SwimMembership
from torchsched.node import NodeContext
from torchsched.runtime.sim import Simulator
from torchsched.scenarios import Crash, Scenario
from torchsched.topology import FullMesh, StableRing, cell_links, cell_of
from torchsched.types.events import Received
from torchsched.types.messages import Ping
from torchsched.types.metrics import JobCompleted, JobStarted
from torchsched.types.models import Job, Member, NodeSpec

CELLS, SEED = 3, 0
IDS = [f"n{i}" for i in range(12)]
CONFIG = {
    "design": "gossip",
    "seed": SEED,
    "workers": [{"id": n, "gpus": [{"gpu_type": "A100", "count": 1, "vram_gb": 80}]} for n in IDS],
    "gossip": {
        "interval": 0.5,
        "max_staleness": 3.0,
        "retry_interval": 0.25,
        "topology": "cells",
        "cells": CELLS,
        "membership": {"kind": "swim", "period": 0.4},
    },
}


def cell(node_id):
    return cell_of(node_id, cells=CELLS, seed=SEED)


def members_of(node_id):
    return {n for n in IDS if cell(n) == cell(node_id)}


def test_swim_scope_ignores_seeds_and_records_outside_it():
    ctx = NodeContext(NodeSpec("a"), incarnation=1, seed=0)
    inside = lambda n: n in {"a", "b"}  # noqa: E731
    member = SwimMembership(
        ctx, topology=FullMesh(), seeds=["b", "x"], scope=inside
    )
    assert member.live() == {"a", "b"}
    member.handle(Received("b", Ping("1", (Member("y", boot=1), Member("c", boot=1)))), 0.0)
    assert member.live() == {"a", "b"}
    assert set(member.view()) == {"a", "b"}


def test_without_scope_swim_is_unchanged():
    ctx = NodeContext(NodeSpec("a"), incarnation=1, seed=0)
    member = SwimMembership(ctx, topology=StableRing(radius=1, seed=0), seeds=["b", "x"])
    assert member.live() == {"a", "b", "x"} | {"b"}


def test_cells_are_not_trivial_in_the_test_cluster():
    assert len({cell(n) for n in IDS}) == CELLS


def test_each_node_starts_knowing_only_its_cell():
    for node in clusters.from_config(CONFIG):
        assert node.membership.live() == members_of(node.node_id)
        assert node.membership.neighbors() == members_of(node.node_id) - {node.node_id}
        assert not node.membership.links() & members_of(node.node_id)
        # introducers are the first three of its own cell
        local = [n for n in IDS if cell(n) == cell(node.node_id)][:3]
        assert node.membership.introducers == tuple(n for n in local if n != node.node_id)


def test_listed_introducers_apply_only_to_their_own_cell():
    config = {**CONFIG, "gossip": {**CONFIG["gossip"], "membership": {"kind": "swim", "introducers": ["n0", "n1"]}}}
    for node in clusters.from_config(config):
        assert set(node.membership.introducers) <= {n for n in ("n0", "n1") if cell(n) == cell(node.node_id)}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"cells": 0}, "positive number of cells"),
    ],
)
def test_config_rejects_bad_cells(change, message):
    config = {**CONFIG, "gossip": {**CONFIG["gossip"], **change}}
    with pytest.raises(ValueError, match=message):
        clusters.from_config(config)


def test_views_stay_inside_cells_and_a_crash_is_detected_by_its_cell_only():
    victim = IDS[0]
    sim = Simulator(clusters.from_config(CONFIG), latency=0.02)
    sim.apply(Scenario(crashes=(Crash(victim, at=2.0),)))
    sim.run(until=15.0)
    for node_id, node in sim.nodes.items():
        if node_id == victim:
            continue
        expected = members_of(node_id) - ({victim} if cell(victim) == cell(node_id) else set())
        assert node.membership.live() == expected
        assert set(node.membership.view()) <= members_of(node_id)


# ==================================================
# Static membership
# ==================================================

STATIC = {**CONFIG, "gossip": {**CONFIG["gossip"], "membership": "static"}}


def test_static_cells_are_fixed_groups_that_know_only_their_cell():
    nodes = clusters.from_config(STATIC)
    for node in nodes:
        assert node.membership.live() == members_of(node.node_id)
        assert node.membership.neighbors() == members_of(node.node_id) - {node.node_id}
        assert set(node.membership.view()) == members_of(node.node_id)
        # contacts are not members: they are not live and not in the view
        assert not node.membership.links() & members_of(node.node_id)
        assert not node.membership.links() & set(node.membership.view())
        # static membership learns no failures, so job heartbeats do
        assert node.scheduler.heartbeat_timeout is not None


def test_static_cells_reject_joiners_and_bad_counts():
    joiner = {"id": "late", "gpus": [{"gpu_type": "A100", "count": 1, "vram_gb": 80}]}
    with pytest.raises(ValueError, match="joiners need dynamic membership"):
        clusters.from_config({**STATIC, "joiners": [joiner]}, include_joiners=True)
    bad = {**STATIC, "gossip": {**STATIC["gossip"], "cells": 0}}
    with pytest.raises(ValueError, match="positive number of cells"):
        clusters.from_config(bad)


def test_cell_members_covers_every_node_once():
    from torchsched.topology import cell_members

    groups = cell_members(IDS, cells=CELLS, seed=SEED)
    assert set(groups) == set(IDS)
    for node, group in groups.items():
        assert node in group and all(groups[peer] == group for peer in group)
    assert len({group for group in groups.values()}) == len({cell(n) for n in IDS})


@pytest.mark.parametrize("config", [CONFIG, STATIC], ids=["swim", "static"])
def test_jobs_run_within_their_cell(config):
    sim = Simulator(clusters.from_config(config), latency=0.02)
    for index, node_id in enumerate(IDS):
        sim.submit(Job(f"j{index}", 1, 40, {"A100": 2.0}), at=1.0 + 0.1 * index, node_id=node_id)
    result = sim.run(until=100, until_jobs_done=True)
    started = [o.metric for o in result.observations if isinstance(o.metric, JobStarted)]
    done = {o.metric.job_id for o in result.observations if isinstance(o.metric, JobCompleted)}
    assert done == {f"j{index}" for index in range(len(IDS))}
    # no job left the cell it was submitted to
    submitted = {f"j{index}": node_id for index, node_id in enumerate(IDS)}
    assert all(cell(m.worker) == cell(submitted[m.job_id]) for m in started)


def test_static_cells_link_to_the_cells_the_graph_names():
    linked = {c: cell_links(c, cells=CELLS, radius=1, seed=SEED) for c in range(CELLS)}
    for node in clusters.from_config(STATIC):
        mine = cell(node.node_id)
        reached = {cell(n) for n in node.membership.links()}
        assert reached == {c for c in linked[mine] if any(cell(n) == c for n in IDS)}
        for other in reached:
            have = sum(cell(n) == other for n in node.membership.links())
            assert have == min(5, sum(cell(n) == other for n in IDS))


def test_contacts_option_sets_links_per_cell_and_is_checked():
    config = {**STATIC, "gossip": {**STATIC["gossip"], "contacts": 1}}
    for node in clusters.from_config(config):
        per_cell = Counter(cell(n) for n in node.membership.links())
        assert all(count == 1 for count in per_cell.values())
    bad = {**STATIC, "gossip": {**STATIC["gossip"], "contacts": 0}}
    with pytest.raises(ValueError, match="contacts must be positive"):
        clusters.from_config(bad)


def test_swim_cells_get_the_same_links_as_static_cells():
    swim = {n.node_id: n.membership.links() for n in clusters.from_config(CONFIG)}
    static = {n.node_id: n.membership.links() for n in clusters.from_config(STATIC)}
    assert swim == static
    assert all(swim.values())


def test_swim_never_tracks_its_contacts():
    for node in clusters.from_config(CONFIG):
        links = node.membership.links()
        assert not links & node.membership.live()
        assert not links & set(node.membership.view())


def test_joiners_get_contacts_from_the_initial_workers():
    config = {**CONFIG, "joiners": [{"id": "late", "gpus": [
        {"gpu_type": "A100", "count": 1, "vram_gb": 80}]}]}
    late = next(n for n in clusters.from_config(config, include_joiners=True) if n.node_id == "late")
    links = late.membership.links()
    assert links and "late" not in links and links <= set(IDS)
    assert {cell(n) for n in links} <= set(range(CELLS)) - {cell("late")}


def test_swim_cells_check_the_contacts_option():
    bad = {**CONFIG, "gossip": {**CONFIG["gossip"], "contacts": 0}}
    with pytest.raises(ValueError, match="contacts must be positive"):
        clusters.from_config(bad)

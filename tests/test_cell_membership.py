"""
SWIM scoped to cells: each node tracks only its own cell.
"""

import pytest

from torchsched import clusters
from torchsched.membership.swim import SwimMembership
from torchsched.node import NodeContext
from torchsched.runtime.sim import Simulator
from torchsched.scenarios import Crash, Scenario
from torchsched.topology import FullMesh, StableRing, cell_of
from torchsched.types.events import Received
from torchsched.types.messages import Ping
from torchsched.types.models import Member, NodeSpec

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
        assert node.membership.links() == frozenset()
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
        ({"membership": "static"}, "needs swim membership"),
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

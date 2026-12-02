"""
Joining a cell through introducers that may be in other cells.
"""

import pytest

from torchsched import clusters
from torchsched.dissemination.gossip import GossipDissemination
from torchsched.forwarding.cells import ring_in_cells
from torchsched.membership.swim import SwimMembership
from torchsched.node import NodeContext
from torchsched.placement.first_fit import FirstFit
from torchsched.runtime.sim import Simulator
from torchsched.topology import FullMesh, cell_of
from torchsched.types.actions import CancelTimer, Send
from torchsched.types.events import Boot, Received
from torchsched.types.messages import Join, JoinRedirect, JoinReply
from torchsched.types.models import GpuGroup, Member, NodeSpec

# ==================================================
# One component: three cells named by the first letter
# ==================================================

CELL = {"a": 0, "b": 1, "c": 2}


def swim(node_id, **options):
    ctx = NodeContext(NodeSpec(node_id), incarnation=1, seed=0)
    mine = CELL[node_id[0]]
    options.setdefault("scope", lambda n: CELL[n[0]] == mine)
    options.setdefault("cell_of", lambda n: CELL[n[0]])
    return SwimMembership(ctx, topology=FullMesh(), **options)


def reply(actions, kind):
    return next(a.msg for a in actions if isinstance(a, Send) and isinstance(a.msg, kind))


def join(member, from_node, node):
    return node.handle(Received(from_node, Join(Member(member, boot=1))), 0.0)


def test_a_join_from_another_cell_is_redirected_to_that_cells_directory_entries():
    intro = swim("a1", directory=["b1", "b2", "c1"])
    out = join("b3", "b3", intro)
    redirect = reply(out, JoinRedirect)
    assert redirect.cell == 1
    assert {m.node_id for m in redirect.members} == {"b1", "b2"}  # not c1, not b3 itself
    assert intro.live() == {"a1"}  # the foreigner is not a member here


def test_a_join_from_the_same_cell_is_answered_with_the_member_list_as_before():
    intro = swim("a1", seeds=["a2"])
    out = join("a3", "a3", intro)
    assert {m.node_id for m in reply(out, JoinReply).members} == {"a1", "a2", "a3"}
    assert intro.live() == {"a1", "a2", "a3"}


def test_the_directory_remembers_the_joiner_and_keeps_only_the_newest():
    intro = swim("a1", directory_size=3, redirect_size=10)
    for index in range(6):
        join(f"b{index}", f"b{index}", intro)
    out = join("b9", "b9", intro)
    assert {m.node_id for m in reply(out, JoinRedirect).members} == {"b3", "b4", "b5"}


def test_redirects_offer_a_different_few_each_time():
    intro = swim("a1", directory=[f"b{i}" for i in range(8)], redirect_size=2)
    seen = set()
    for _ in range(30):
        seen |= {m.node_id for m in reply(join("b9", "b9", intro), JoinRedirect).members}
    assert len(seen) > 4


def test_links_into_the_joiners_cell_are_offered_too():
    intro = swim("a1", links=["b7", "c7"])
    assert {m.node_id for m in reply(join("b3", "b3", intro), JoinRedirect).members} == {"b7"}


def test_an_introducer_that_knows_nobody_in_the_cell_says_so():
    intro = swim("a1")
    assert reply(join("b3", "b3", intro), JoinRedirect) == JoinRedirect(1, ())


def test_without_cells_a_foreign_join_is_just_a_join():
    ctx = NodeContext(NodeSpec("a1"), incarnation=1, seed=0)
    flat = SwimMembership(ctx, topology=FullMesh())
    out = join("b3", "b3", flat)
    assert {m.node_id for m in reply(out, JoinReply).members} == {"a1", "b3"}


def test_a_joiner_follows_a_redirect_and_a_redirect_with_nobody_makes_it_the_first():
    joiner = swim("b3", introducers=["a1"])
    joiner.handle(Boot(), 0.0)
    out = joiner.handle(
        Received("a1", JoinRedirect(1, (Member("b1", boot=0), Member("b2", boot=0)))), 0.1
    )
    assert {a.to for a in out if isinstance(a, Send) and isinstance(a.msg, Join)} == {"b1", "b2"}
    assert joiner.live() == {"b1", "b2", "b3"}  # so SWIM will probe them
    assert not joiner._joined
    alone = swim("b3", introducers=["a1"])
    alone.handle(Boot(), 0.0)
    out = alone.handle(Received("a1", JoinRedirect(1, ())), 0.1)
    assert alone._joined and CancelTimer(("join",)) in out


def test_a_late_redirect_still_lets_two_first_nodes_meet():
    node = swim("b3", introducers=["a1"])
    node.handle(Boot(), 0.0)
    node.handle(Received("a1", JoinRedirect(1, ())), 0.1)  # first in the cell
    out = node.handle(Received("a2", JoinRedirect(1, (Member("b4", boot=0),))), 0.2)
    assert [a.to for a in out if isinstance(a, Send) and isinstance(a.msg, Join)] == ["b4"]
    # one it already knows is not joined again, and another cell's redirect is ignored
    assert node.handle(Received("a2", JoinRedirect(1, (Member("b4", boot=0),))), 0.3) == []
    assert node.handle(Received("a2", JoinRedirect(2, (Member("c1", boot=0),))), 0.3) == []


# ==================================================
# A cluster whose joiners land in cells with no initial worker
# ==================================================

CELLS, SEED = 8, 0
INITIAL = [f"n{i}" for i in range(6)]
INTRODUCERS = ["n0", "n1"]


def cell(node_id):
    return cell_of(node_id, cells=CELLS, seed=SEED)


def empty_cell_joiners():
    """Two joiner ids that hash to the same cell, which no initial worker is in."""
    taken = {cell(n) for n in INITIAL}
    by_cell: dict[int, list[str]] = {}
    for index in range(400):
        name = f"j{index}"
        if cell(name) not in taken:
            by_cell.setdefault(cell(name), []).append(name)
    pair = next(names for names in by_cell.values() if len(names) >= 2)
    return pair[0], pair[1]


def membership():
    return clusters.swim(
        topology=FullMesh(), introducers=INTRODUCERS, seeds=INITIAL, cells=CELLS,
        cell_seed=SEED, cell_radius=1, contacts=2,
    )


def spec(node_id):
    return NodeSpec(node_id, [GpuGroup("A100", 1, 80)])


def options():
    return dict(
        placement=FirstFit(backfill=True),
        forwarding=ring_in_cells(cells=CELLS, seed=SEED, hops=0),
        retry_interval=0.25,
        seed=SEED,
    )


def joining_cluster():
    nodes = clusters.gossip(
        [spec(n) for n in INITIAL], membership=membership(),
        interval=0.5, max_staleness=3.0, **options()
    )
    build = clusters.peer_node(
        membership=membership(),
        dissemination=lambda ctx: GossipDissemination(ctx, interval=0.5, max_staleness=3.0),
        lease_seconds=30.0, heartbeats=False, **options(),
    )
    return Simulator(nodes, latency=0.02), build


def test_the_first_joiner_in_an_empty_cell_forms_it_and_a_later_one_finds_it():
    first, second = empty_cell_joiners()
    sim, build = joining_cluster()
    sim.add_node(build(spec(first)), at=2.0)
    sim.add_node(build(spec(second)), at=6.0)
    sim.run(until=14.0)
    assert sim.nodes[first].membership.live() == {first, second}
    assert sim.nodes[second].membership.live() == {first, second}
    # the initial workers are other cells' business
    for node_id in INITIAL:
        assert not {first, second} & sim.nodes[node_id].membership.live()
    assert sim.nodes[first].membership._joined and sim.nodes[second].membership._joined


def test_two_joiners_that_start_together_in_an_empty_cell_still_meet():
    first, second = empty_cell_joiners()
    sim, build = joining_cluster()
    sim.add_node(build(spec(first)), at=2.0)
    sim.add_node(build(spec(second)), at=2.0)
    sim.run(until=14.0)
    assert sim.nodes[first].membership.live() == {first, second}
    assert sim.nodes[second].membership.live() == {first, second}


def test_introducers_know_a_few_initial_workers_of_every_other_cell_from_the_start():
    nodes = {n.node_id: n for n in clusters.from_config(CONFIG)}
    directory = nodes["n0"].membership._directory
    others = {cell(n) for n in INITIAL} - {cell("n0")}
    assert set(directory) == others
    assert all(1 <= len(bucket) <= 3 for bucket in directory.values())
    assert not nodes["n5"].membership._directory or "n5" not in INTRODUCERS  # not an entry point


CONFIG = {
    "design": "gossip",
    "seed": SEED,
    "workers": [{"id": n, "gpus": [{"gpu_type": "A100", "count": 1, "vram_gb": 80}]} for n in INITIAL],
    "gossip": {
        "interval": 0.5, "max_staleness": 3.0, "retry_interval": 0.25,
        "topology": "cells", "cells": CELLS,
        "membership": {"kind": "swim", "introducers": INTRODUCERS},
    },
}


def test_only_joiners_join_through_the_entry_points_and_initial_workers_do_not():
    late = {"id": "late", "gpus": [{"gpu_type": "A100", "count": 1, "vram_gb": 80}]}
    nodes = {n.node_id: n for n in clusters.from_config({**CONFIG, "joiners": [late]}, include_joiners=True)}
    assert set(nodes["late"].membership.introducers) >= {"n0", "n1"}
    for node_id in INITIAL:
        assert not set(nodes[node_id].membership.introducers) - {
            n for n in INITIAL if cell(n) == cell(node_id)
        }


@pytest.mark.parametrize("option", ["directory_size", "redirect_size"])
def test_directory_options_are_checked(option):
    with pytest.raises(ValueError, match="directory_size and redirect_size"):
        config = {**CONFIG, "gossip": {**CONFIG["gossip"], "membership": {"kind": "swim", option: 0}}}
        clusters.from_config(config)

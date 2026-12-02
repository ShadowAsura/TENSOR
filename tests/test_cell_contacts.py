"""
Keeping contacts in other cells alive, and finding new ones.
"""

import pytest

from torchsched import clusters
from torchsched.dissemination.gossip import GossipDissemination
from torchsched.forwarding.cells import ring_in_cells
from torchsched.membership.swim import SwimMembership
from torchsched.node import NodeContext
from torchsched.placement.first_fit import FirstFit
from torchsched.runtime.sim import Simulator
from torchsched.topology import FullMesh, cell_links, cell_of
from torchsched.types.actions import Send
from torchsched.types.events import Boot, Received, TimerFired
from torchsched.types.messages import Ack, ContactReply, ContactRequest, Ping
from torchsched.types.models import GpuGroup, Member, NodeSpec

# ==================================================
# One component: cells named by the first letter
# ==================================================

CELL = {"a": 0, "b": 1, "c": 2}


def swim(node_id, **options):
    ctx = NodeContext(NodeSpec(node_id), incarnation=1, seed=0)
    mine = CELL[node_id[0]]
    options.setdefault("scope", lambda n: CELL[n[0]] == mine)
    options.setdefault("cell_of", lambda n: CELL[n[0]])
    return SwimMembership(ctx, topology=FullMesh(), **options)


def sent(actions, kind):
    return [a for a in actions if isinstance(a, Send) and isinstance(a.msg, kind)]


def maintained(**extra):
    options = dict(
        linked_cells=[1, 2], links=["b1", "b2", "c1"], contacts_per_cell=2,
        entry_points=["c9"], link_probe_every=1, link_misses=2,
        contact_retry=1, contact_retry_max=4,
    )
    return swim("a1", **{**options, **extra})


def run_ticks(node, count, silent=(), start=1):
    """
    Tick `count` times, answering every contact probe except those to `silent`.
    """
    out = []
    for tick in range(start, start + count):
        actions = node.handle(TimerFired(("tick",)), float(tick))
        out += actions
        for ping in sent(actions, Ping):
            if ping.to not in silent:
                node.handle(Received(ping.to, Ack(ping.msg.seq, ping.to)), float(tick))
    return out


def test_every_tick_probes_the_next_contact_and_answered_probes_keep_it_a_link():
    node = maintained()
    pinged = [a.to for a in run_ticks(node, 6) if isinstance(a, Send) and isinstance(a.msg, Ping)]
    assert pinged == ["b1", "b2", "c1", "b1", "b2", "c1"]
    assert node.links() == {"b1", "b2", "c1"}


def test_probes_are_sent_only_every_link_probe_every_ticks():
    node = maintained(link_probe_every=3)
    pinged = [a for a in run_ticks(node, 6) if isinstance(a, Send) and isinstance(a.msg, Ping)]
    assert len(pinged) == 2


def test_a_contact_that_stops_answering_is_hidden_then_dropped_and_replaced():
    node = maintained()
    out = run_ticks(node, 2, silent={"b1"})
    assert "b1" not in node.links()  # missed once: not used for forwarding
    out += run_ticks(node, 6, silent={"b1"}, start=3)
    assert "b1" not in node.links() and node.link_address("b1") is None
    requests = sent(out, ContactRequest)
    assert any(r.msg.cell == 1 and r.msg.dead == ("b1",) for r in requests)
    # the reply names a new node; it is probed, and used once it answers
    reply = node.handle(Received("b2", ContactReply(1, (Member("b3", boot=0, address="http://b3"),))), 9.0)
    probes = sent(reply, Ping)
    assert [p.to for p in probes] == ["b3"]
    assert "b3" not in node.links()
    node.handle(Received("b3", Ack(probes[0].msg.seq, "b3")), 9.1)
    assert "b3" in node.links() and node.link_address("b3") == "http://b3"


def test_a_reply_that_names_nobody_new_changes_nothing():
    node = maintained()
    assert node.handle(Received("b2", ContactReply(1, (Member("b1", boot=0),))), 1.0) == []
    assert node.links() == {"b1", "b2", "c1"}
    assert node.handle(Received("b2", ContactReply(0, (Member("a2", boot=0),))), 1.0) == []


def test_a_short_cell_is_asked_about_from_a_different_source_each_time():
    node = maintained(links=["b1", "b2"], seeds=["a2"])  # nothing in cell 2
    out = run_ticks(node, 12)
    asks = [(a.to, a.msg.cell) for a in out if isinstance(a, Send) and isinstance(a.msg, ContactRequest)]
    cell2 = [to for to, cell in asks if cell == 2]
    assert cell2[:4] == ["c9", "a2", "c9", "a2"]  # entry point first, then a cell-mate
    assert all(cell == 2 for _, cell in asks)  # cell 1 is full


def test_a_cell_mate_can_be_asked_when_there_is_no_entry_point_or_contact():
    node = maintained(links=["b1", "b2"], entry_points=[], seeds=["a2"])
    out = run_ticks(node, 4)
    asks = [a.to for a in out if isinstance(a, Send) and isinstance(a.msg, ContactRequest)]
    assert asks and set(asks) == {"a2"}
    assert maintained(links=["b1", "b2"], entry_points=[]).handle(TimerFired(("tick",)), 1.0)  # no one: no crash


def test_requests_back_off_while_nothing_new_is_found():
    node = maintained(links=["b1", "b2"], contact_retry=1, contact_retry_max=4)
    ticks_with_requests = [
        tick for tick in range(1, 21)
        if sent(run_ticks(node, 1, start=tick), ContactRequest)
    ]
    gaps = [b - a for a, b in zip(ticks_with_requests, ticks_with_requests[1:])]
    assert gaps[:3] == [1, 2, 4] and max(gaps) == 4


def test_serving_a_request_for_the_own_cell_names_live_members_but_not_the_asker():
    node = swim("b1", seeds=["b2", "b3"])
    out = node.handle(Received("a1", ContactRequest(1)), 0.0)
    reply = sent(out, ContactReply)[0].msg
    assert reply.cell == 1 and {m.node_id for m in reply.members} == {"b1", "b2", "b3"}
    out = node.handle(Received("b2", ContactRequest(1)), 0.0)
    assert "b2" not in {m.node_id for m in sent(out, ContactReply)[0].msg.members}


def test_serving_a_request_for_another_cell_uses_the_directory_and_live_contacts():
    node = swim("a1", directory=["c5", "c6"], linked_cells=[1, 2], links=["c1"], contacts_per_cell=3, redirect_size=10)
    out = node.handle(Received("b1", ContactRequest(2)), 0.0)
    assert {m.node_id for m in sent(out, ContactReply)[0].msg.members} == {"c5", "c6", "c1"}


def test_a_request_reporting_dead_nodes_makes_the_directory_forget_them():
    node = swim("a1", directory=["c5", "c6"], redirect_size=10)
    out = node.handle(Received("b1", ContactRequest(2, dead=("c5",))), 0.0)
    assert {m.node_id for m in sent(out, ContactReply)[0].msg.members} == {"c6"}


def test_a_ping_from_another_cell_gets_a_bare_ack_and_costs_no_retransmissions():
    node = swim("b1", seeds=["b2"])
    node.handle(Boot(), 0.0)
    before = dict(node._broadcasts)
    assert before
    out = node.handle(Received("a1", Ping("x")), 0.1)
    ack = sent(out, Ack)[0].msg
    assert ack.updates == () and node._broadcasts == before
    own = node.handle(Received("b2", Ping("y")), 0.2)  # a cell-mate still gets updates
    assert sent(own, Ack)[0].msg.updates


def test_without_cells_links_are_fixed_and_there_is_no_maintenance():
    node = swim("a1", links=["x"], cell_of=None, scope=None)
    assert node.links() == {"x"} and node._contacts is None
    assert not [a for a in run_ticks(node, 5) if isinstance(a, Send) and isinstance(a.msg, (Ping, ContactRequest))]


def test_link_probe_settings_are_checked():
    with pytest.raises(ValueError, match="link_probe_every"):
        maintained(link_probe_every=0)
    with pytest.raises(ValueError, match="invalid contact settings"):
        maintained(contacts_per_cell=0)


# ==================================================
# A cluster
# ==================================================

SEED = 0


def spec(node_id):
    return NodeSpec(node_id, [GpuGroup("A100", 1, 80)])


def options(cells):
    return dict(
        placement=FirstFit(backfill=True),
        forwarding=ring_in_cells(cells=cells, seed=SEED, hops=0),
        retry_interval=0.25,
        seed=SEED,
    )


def membership(ids, cells, contacts, introducers=None, **swim_options):
    return clusters.swim(
        topology=FullMesh(), introducers=introducers, seeds=ids, cells=cells,
        cell_seed=SEED, cell_radius=1, contacts=contacts,
        contact_retry=1, contact_retry_max=8, **swim_options,
    )


def cluster(ids, cells, contacts, **kwargs):
    nodes = clusters.gossip(
        [spec(n) for n in ids], membership=membership(ids, cells, contacts, **kwargs),
        interval=0.5, max_staleness=3.0, **options(cells),
    )
    build = clusters.peer_node(
        membership=membership(ids, cells, contacts, **kwargs),
        dissemination=lambda ctx: GossipDissemination(ctx, interval=0.5, max_staleness=3.0),
        lease_seconds=30.0, heartbeats=False, **options(cells),
    )
    return Simulator(nodes, latency=0.02), build


def test_contacts_that_crash_for_good_are_replaced_by_live_nodes_of_that_cell():
    cells, ids = 3, [f"n{i}" for i in range(18)]
    cell = lambda n: cell_of(n, cells=cells, seed=SEED)  # noqa: E731
    sim, _ = cluster(ids, cells, contacts=3)
    victim = "n0"
    mine = cell(victim)
    target = sorted(cell_links(mine, cells=cells, radius=1, seed=SEED))[0]
    original = {n for n in sim.nodes[victim].membership.links() if cell(n) == target}
    assert len(original) == 3
    other = {n for n in sim.nodes[victim].membership.links() if cell(n) != target}
    for node in original:
        sim.crash(node, at=1.0)  # and never restart
    sim.run(until=40.0)
    now = {n for n in sim.nodes[victim].membership.links() if cell(n) == target}
    assert len(now) == 3 and not now & original  # refilled, with nodes that are alive
    assert {n for n in sim.nodes[victim].membership.links() if cell(n) != target} == other


def test_a_cell_formed_by_joiners_becomes_reachable_from_the_cells_that_link_to_it():
    cells, ids = 8, [f"n{i}" for i in range(6)]
    cell = lambda n: cell_of(n, cells=cells, seed=SEED)  # noqa: E731
    populated = {cell(n) for n in ids}

    def linked(x):
        return cell_links(x, cells=cells, radius=1, seed=SEED)

    joiner = next(
        f"j{i}" for i in range(500)
        if cell(f"j{i}") not in populated and linked(cell(f"j{i}")) & populated
    )
    new_cell = cell(joiner)
    sim, build = cluster(ids, cells, contacts=2, introducers=["n0", "n1"])
    sim.add_node(build(spec(joiner)), at=2.0)
    sim.run(until=60.0)
    neighbors = [n for n in ids if cell(n) in linked(new_cell)]
    assert neighbors
    for node_id in neighbors:  # they asked an entry point, which had the joiner
        assert joiner in sim.nodes[node_id].membership.links(), node_id
    # and it has contacts into the populated cells it links to
    reached = {cell(n) for n in sim.nodes[joiner].membership.links()}
    assert reached == linked(new_cell) & populated

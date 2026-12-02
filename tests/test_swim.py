"""
Tests for SWIM membership, alone and in a simulated cluster.
"""

import pytest

from torchsched import clusters
from torchsched.membership.swim import SwimMembership
from torchsched.node import Node, NodeContext
from torchsched.placement.first_fit import FirstFit
from torchsched.runtime.sim import Simulator
from torchsched.scenarios import MessageLoss, Partition
from torchsched.topology import StableRing
from torchsched.types.actions import CancelTimer, Send, SetTimer
from torchsched.types.events import Boot, Leave, Received, TimerFired
from torchsched.types.messages import (
    Ack,
    Join,
    JoinReply,
    MembershipChanged,
    Ping,
    PingReq,
)
from torchsched.types.models import GpuGroup, Member, MemberState, NodeSpec

IDS = [f"n{i}" for i in range(6)]
SPECS = [NodeSpec(node_id, [GpuGroup("A100", 2, 80)]) for node_id in IDS]
ALIVE, SUSPECT, DEAD, LEFT = (
    MemberState.ALIVE,
    MemberState.SUSPECT,
    MemberState.DEAD,
    MemberState.LEFT,
)


# ==================================================
# One component
# ==================================================


def swim(node_id="a", *, incarnation=1, **options):
    ctx = NodeContext(NodeSpec(node_id), incarnation=incarnation, seed=0)
    options.setdefault("topology", StableRing(radius=1, seed=0))
    return SwimMembership(ctx, **options)


def sends(actions, kind=None):
    return [a for a in actions if isinstance(a, Send) and (kind is None or isinstance(a.msg, kind))]


def changes(actions):
    return [m for a in sends(actions, MembershipChanged) for m in a.msg.changes]


def test_boot_with_introducers_joins_until_answered():
    member = swim(introducers=["b", "a"])
    actions = member.handle(Boot(), 0.0)
    assert [(a.to, type(a.msg)) for a in sends(actions)] == [("b", Join)]
    assert SetTimer(("join",), 1.0) in actions
    assert sends(member.handle(TimerFired(("join",)), 1.0), Join)
    reply = JoinReply((Member("b", 1), Member("c", 1, state=DEAD)))
    actions = member.handle(Received("b", reply), 1.1)
    assert member.live() == {"a", "b"}
    assert {m.node_id for m in changes(actions)} == {"b", "c"}
    assert member.handle(TimerFired(("join",)), 2.0) == []


def test_introducer_answers_with_everything_it_knows():
    member = swim(seeds=["b"])
    member.handle(Boot(), 0.0)
    actions = member.handle(Received("z", Join(Member("z", 1, address="http://z"))), 0.5)
    (reply,) = sends(actions, JoinReply)
    assert {m.node_id for m in reply.msg.members} == {"a", "b", "z"}
    assert member.view()["z"].address == "http://z"
    assert "z" in member.live()


def test_ping_is_acked_with_piggybacked_updates():
    member = swim(seeds=["b"])
    member.handle(Boot(), 0.0)
    (ack,) = sends(member.handle(Received("b", Ping("b:1:1")), 0.1))
    assert ack.to == "b" and ack.msg.seq == "b:1:1" and ack.msg.target == "a"
    assert any(m.node_id == "a" for m in ack.msg.updates)


def test_missed_probe_leads_to_indirect_probes_then_suspicion_then_death():
    member = swim(seeds=["b", "c", "d"], indirect_probes=2, suspicion_timeout=1.5)
    member.handle(Boot(), 0.0)
    actions = member.handle(TimerFired(("tick",)), 0.5)
    (ping,) = sends(actions, Ping)
    target, seq = ping.to, ping.msg.seq
    helpers = sends(member.handle(TimerFired(("ping-timeout", seq)), 0.7), PingReq)
    assert len(helpers) == 2 and all(h.msg.target == target and h.to != target for h in helpers)
    actions = member.handle(TimerFired(("tick",)), 1.0)
    assert member.view()[target].state is SUSPECT
    assert target in member.live()
    assert SetTimer(("suspect", target), 1.5) in actions
    actions = member.handle(TimerFired(("suspect", target)), 2.5)
    assert member.view()[target].state is DEAD
    assert target not in member.live() and target not in member.neighbors()
    assert [m.state for m in changes(actions)] == [DEAD]


def test_an_acked_probe_raises_no_suspicion():
    member = swim(seeds=["b"])
    member.handle(Boot(), 0.0)
    (ping,) = sends(member.handle(TimerFired(("tick",)), 0.5), Ping)
    member.handle(Received("b", Ack(ping.msg.seq, "b")), 0.55)
    member.handle(TimerFired(("tick",)), 1.0)
    assert member.view()["b"].state is ALIVE


def test_relays_ping_requests_and_their_acks():
    member = swim(seeds=["b", "c"])
    member.handle(Boot(), 0.0)
    (ping,) = sends(member.handle(Received("b", PingReq("b:1:7", "c")), 0.1))
    assert ping.to == "c"
    (ack,) = sends(member.handle(Received("c", Ack(ping.msg.seq, "c")), 0.2))
    assert ack.to == "b" and ack.msg.seq == "b:1:7" and ack.msg.target == "c"


def test_suspected_node_refutes_and_the_refutation_wins():
    member = swim(seeds=["b"])
    member.handle(Boot(), 0.0)
    rumor = Member("a", boot=1, refute=0, state=SUSPECT)
    (ack,) = sends(member.handle(Received("b", Ping("b:1:1", (rumor,))), 0.1), Ack)
    me = member.view()["a"]
    assert me.state is ALIVE and me.refute == 1
    assert me in ack.msg.updates
    # Elsewhere, the refutation overrides the suspicion.
    other = swim("b", seeds=["a"])
    other.handle(Boot(), 0.0)
    other.handle(Received("c", Ping("c:1:1", (rumor,))), 0.1)
    assert other.view()["a"].state is SUSPECT
    actions = other.handle(Received("a", Ping("a:1:1", (me,))), 0.2)
    assert other.view()["a"] == me
    assert ("suspect", "a") in [getattr(a, "key", None) for a in actions]


def test_messages_to_a_suspect_carry_its_record_so_it_can_refute():
    member = swim(seeds=["b"])
    member.handle(Boot(), 0.0)
    member.handle(Received("c", Ping("c:1:1", (Member("b", 0, state=SUSPECT),))), 0.1)
    (ack,) = sends(member.handle(Received("b", Ping("b:1:1")), 0.2))
    assert Member("b", 0, state=SUSPECT) in ack.msg.updates


def test_records_from_an_earlier_life_are_ignored():
    member = swim(incarnation=2, seeds=["b"])
    member.handle(Boot(), 0.0)
    member.handle(Received("b", Ping("b:1:1", (Member("a", 1, 5, DEAD),))), 0.1)
    assert member.view()["a"] == Member("a", 2)
    # A restart (higher boot) overrides a death.
    member.handle(Received("b", Ping("b:1:2", (Member("c", 1, 0, DEAD),))), 0.2)
    member.handle(Received("b", Ping("b:1:3", (Member("c", 2),))), 0.3)
    assert member.view()["c"] == Member("c", 2)


def test_leave_marks_itself_left_and_tells_others():
    member = swim(seeds=["b", "c"])
    member.handle(Boot(), 0.0)
    actions = member.handle(Leave(), 1.0)
    assert member.view()["a"].state is LEFT
    pings = sends(actions, Ping)
    assert pings and all(Member("a", 1, state=LEFT) in p.msg.updates for p in pings)
    # Rumors about a departed node do not bring it back.
    member.handle(Received("b", Ping("b:1:1", (Member("a", 1, state=SUSPECT),))), 1.1)
    assert member.view()["a"].state is LEFT


def test_dead_records_last_dead_ttl_and_departed_ones_only_the_rumor_lifetime():
    member = swim(seeds=["b", "c", "d", "e"], dead_ttl=20.0)
    member.handle(Boot(), 0.0)
    actions = member.handle(Received("b", Ping("b:1:1", (Member("c", 0, state=DEAD),))), 1.0)
    assert SetTimer(("forget", "c"), 20.0) in actions
    actions = member.handle(Received("b", Ping("b:1:2", (Member("d", 0, state=LEFT),))), 1.1)
    lifetime = member.rumor_lifetime()
    assert lifetime < 20.0 and SetTimer(("forget", "d"), lifetime) in actions
    live, version = member.live(), member.view_version()
    for node in ("c", "d"):
        actions = member.handle(TimerFired(("forget", node)), 30.0)
        assert not changes(actions)
    assert set(member.view()) == {"a", "b", "e"}
    assert member.live() == live and member.view_version() > version
    # Forgotten records are no longer gossiped or probed.
    for tick in range(1, 20):
        tick_actions = member.handle(TimerFired(("tick",)), 30.0 + tick * 0.5)
        for ping in sends(tick_actions, (Ping, PingReq)):
            assert ping.to in {"b", "e"}
            assert not {m.node_id for m in ping.msg.updates} & {"c", "d"}


def test_a_refuted_death_is_not_forgotten():
    member = swim(seeds=["b", "c"], dead_ttl=20.0)
    member.handle(Boot(), 0.0)
    member.handle(Received("b", Ping("b:1:1", (Member("c", 0, state=DEAD),))), 1.0)
    actions = member.handle(Received("c", Ping("c:1:1", (Member("c", 0, refute=1),))), 2.0)
    assert CancelTimer(("forget", "c")) in actions
    member.handle(TimerFired(("forget", "c")), 21.0)  # a stale timer
    assert member.view()["c"] == Member("c", 0, refute=1)


def test_rejects_bad_parameters():
    with pytest.raises(ValueError):
        swim(period=0.5, ping_timeout=0.5)
    with pytest.raises(ValueError):
        swim(dead_probe_every=0)
    # A record must outlive the rumors about it: 2 * 3 * ceil(log2(7)) * 0.5 s.
    with pytest.raises(ValueError, match="dead_ttl"):
        swim(seeds=IDS, dead_ttl=8.9)
    assert swim(seeds=IDS, dead_ttl=9.0).rumor_lifetime() == 9.0


# ==================================================
# A cluster in the simulator
# ==================================================


def cluster(*, seeds=True, **options):
    membership = clusters.swim(
        topology=StableRing(radius=1, seed=0),
        introducers=IDS[:2],
        seeds=IDS if seeds else (),
        **options,
    )
    return clusters.gossip(
        SPECS,
        membership=membership,
        placement=FirstFit(backfill=True),
        forwarding=None,
        interval=0.5,
        max_staleness=3.0,
        retry_interval=0.25,
    )


def views(sim):
    return {
        node_id: {m.node_id: m.state for m in node.membership.view().values()}
        for node_id, node in sim.nodes.items()
        if node_id not in sim._down
    }


def everyone_sees(sim, node_id, state):
    return all(view.get(node_id) is state for view in views(sim).values() if view is not None)


def test_nodes_find_each_other_through_introducers():
    sim = Simulator(cluster(seeds=False), latency=0.02)
    sim.run(until=3.0)
    for node in sim.nodes.values():
        assert node.ctx.live() == set(IDS)
    # Neighborhoods match the StableRing layout of the whole cluster.
    policy = StableRing(radius=1, seed=0)
    for node_id, node in sim.nodes.items():
        assert node.ctx.neighbors() == policy.neighbors(node_id, frozenset(IDS))


def test_a_crashed_node_is_declared_dead_everywhere_and_a_restart_brings_it_back():
    sim = Simulator(cluster(), latency=0.02)
    sim.crash("n3", at=1.0, restart_at=12.0)
    sim.run(until=9.0)
    assert everyone_sees(sim, "n3", DEAD)
    for node_id, node in sim.nodes.items():
        if node_id != "n3":
            assert "n3" not in node.ctx.live() and "n3" not in node.ctx.neighbors()
    sim.run(until=16.0)
    assert everyone_sees(sim, "n3", ALIVE)
    assert all(node.membership.view()["n3"].boot == 2 for node in sim.nodes.values())


def test_a_healed_partition_merges_again():
    sim = Simulator(
        cluster(),
        latency=0.02,
        partitions=[Partition(frozenset({"n0", "n1"}), at=1.0, heal_at=10.0)],
    )
    sim.run(until=9.0)
    assert views(sim)["n2"]["n0"] is DEAD and views(sim)["n0"]["n2"] is DEAD
    sim.run(until=30.0)
    for node in sim.nodes.values():
        assert node.ctx.live() == set(IDS)


def test_lost_messages_cause_no_false_deaths():
    sim = Simulator(cluster(), latency=0.02, losses=[MessageLoss(probability=0.05)], seed=1)
    sim.run(until=60.0)
    for node in sim.nodes.values():
        assert node.ctx.live() == set(IDS)


def test_a_node_added_later_joins_and_a_leaving_node_is_marked_left():
    sim = Simulator(cluster(), latency=0.02)
    joiner = NodeSpec("late", [GpuGroup("L40", 1, 48)])
    build = clusters.peer_node(
        membership=clusters.swim(topology=StableRing(radius=1, seed=0), introducers=IDS[:2]),
        dissemination=lambda ctx: clusters.GossipDissemination(
            ctx, interval=0.5, max_staleness=3.0
        ),
        placement=FirstFit(backfill=True),
        forwarding=None,
        retry_interval=0.25,
        seed=0,
        lease_seconds=30.0,
        heartbeats=False,
    )
    sim.add_node(build(joiner), at=2.0)
    sim.leave("n4", at=4.0)
    sim.run(until=10.0)
    for node_id, node in sim.nodes.items():
        if node_id in sim._down:
            continue
        assert node.ctx.live() == set(IDS) - {"n4"} | {"late"}
        assert node.membership.view()["n4"].state is LEFT
    assert "n4" in sim._down


def test_a_forgotten_node_that_restarts_joins_again():
    sim = Simulator(cluster(dead_ttl=10.0), latency=0.02)
    sim.crash("n3", at=1.0, restart_at=30.0)
    sim.run(until=25.0)
    for node_id, view in views(sim).items():
        assert "n3" not in view, node_id
    sim.run(until=36.0)
    assert everyone_sees(sim, "n3", ALIVE)
    for node in sim.nodes.values():
        assert node.ctx.live() == set(IDS)


def test_a_partition_longer_than_dead_ttl_leaves_two_clusters():
    # The documented hazard: both sides forget each other before the
    # network heals, so nothing brings them back together.
    sim = Simulator(
        cluster(dead_ttl=10.0),
        latency=0.02,
        partitions=[Partition(frozenset({"n0", "n1"}), at=1.0, heal_at=30.0)],
    )
    sim.run(until=60.0)
    for node_id, node in sim.nodes.items():
        side = {"n0", "n1"} if node_id in ("n0", "n1") else set(IDS) - {"n0", "n1"}
        assert node.ctx.live() == side
        assert set(node.membership.view()) == side


def test_links_are_fixed_contacts_that_swim_ignores():
    member = swim(seeds=["b"], links=["x", "y"])
    assert member.links() == {"x", "y"}
    member.handle(Boot(), 0.0)
    assert member.links() == {"x", "y"}
    assert member.live() == {"a", "b"}
    assert swim().links() == frozenset()

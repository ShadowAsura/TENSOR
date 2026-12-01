import pytest

from torchsched.hierarchy.gateway import GatewayMembership
from torchsched.node import NodeContext
from torchsched.codec import encode
from torchsched.runtime.assignment import SQLiteAssignments
from torchsched.types.actions import Send
from torchsched.types.events import Boot, GatewayDirectory, Received, TimerFired
from torchsched.types.messages import (ClusterOffer, ClusterOfferAck, ClusterTransfer,
                                       ClusterTransferAck, GatewayEnvelope, JoinReply)
from torchsched.types.models import GatewayRecord, Job, Member, NodeSpec


def test_gateway_election_reelects_with_new_overlay_incarnation():
    ctx = NodeContext(NodeSpec("b"), 4, 0, "http://b")
    live = {"a", "b"}
    ctx._live = lambda: frozenset(live)
    gateway = GatewayMembership(ctx, "cluster-0")
    gateway.handle(Boot(), 0)
    assert not gateway.active
    live.remove("a")
    gateway.handle(TimerFired(("election",)), 1)
    assert gateway.active and gateway.generation == 1
    first_boot = gateway.view()["cluster-0"][0].boot
    live.add("a")
    gateway.handle(TimerFired(("election",)), 2)
    assert not gateway.active and gateway.view() == {}
    live.remove("a")
    gateway.handle(TimerFired(("election",)), 3)
    assert gateway.active and gateway.generation == 2
    assert gateway.view()["cluster-0"][0].boot > first_boot


def test_gateway_registrations_expire_and_fence_stale_promotions(tmp_path):
    db = tmp_path / "assignments.sqlite"
    store = SQLiteAssignments(db, 1)
    store.assign("a", "http://a", incarnation=10)
    first = GatewayRecord("cluster-0", "a", "http://a", 10, 1)
    assert store.register_gateway(first, now=1, ttl=5) == ()
    assert SQLiteAssignments(db, 1).gateways(now=5) == (first,)
    assert store.gateways(now=6) == ()
    assert store.withdraw_gateway(first)
    with pytest.raises(ValueError, match="stale"):
        store.register_gateway(first, now=7, ttl=5)
    second = GatewayRecord("cluster-0", "a", "http://a", 10, 2)
    assert store.register_gateway(second, now=8, ttl=5) == ()
    assert not store.withdraw_gateway(first)
    assert store.gateways(now=9) == (second,)
    assert store.release("a", incarnation=10)
    assert store.gateways(now=9) == ()
    with pytest.raises(ValueError, match="active assignment"):
        store.register_gateway(second, now=9, ttl=5)


def test_gateway_bootstrap_response_is_bounded_and_excludes_local_cluster(tmp_path):
    store = SQLiteAssignments(tmp_path / "many.sqlite", 1)
    for i in range(8):
        node_id = f"n{i}"
        assignment, _ = store.assign(node_id, f"http://{node_id}", incarnation=1)
        peers = store.register_gateway(GatewayRecord(assignment.cluster_id, node_id,
                                                    f"http://{node_id}", 1, 1), now=1, ttl=10)
        assert len(peers) <= 3
        assert all(peer.cluster_id != assignment.cluster_id for peer in peers)
    assert len(peers) == 3
    assert len(store.gateways(now=2)) == 8


def test_gateway_acknowledges_retried_offer_without_forwarding_it_again():
    ctx = NodeContext(NodeSpec("a"), 1, 0, "http://a")
    ctx.cluster_id = "cluster-0"
    ctx._live = lambda: frozenset({"a", "b"})
    gateway = GatewayMembership(ctx, "cluster-0")
    gateway.handle(Boot(), 0)
    peer = GatewayRecord("cluster-1", "c", "http://c", 1, 1)
    gateway.handle(GatewayDirectory((peer,)), 0)
    join_reply = JoinReply((Member("c", boot=1, address="http://c"),))
    gateway.handle(Received("c", GatewayEnvelope("cluster-1", "http://c", encode(join_reply).decode())), 0)
    job = Job("j", 1, 0, {"A100": 1})
    offer = ClusterOffer(job, "b:1:cluster-1", ("cluster-0",))
    actions = gateway.handle(Received("b", offer), 0)
    assert any(isinstance(a, Send) and isinstance(a.msg, ClusterTransfer) and a.to == "c" for a in actions)
    assert gateway.handle(Received("wrong", ClusterTransferAck("j", offer.handoff_id, True)), 0) == []
    ack = gateway.handle(Received("c", ClusterTransferAck("j", offer.handoff_id, True)), 0)
    assert any(isinstance(a, Send) and a.msg == ClusterOfferAck("j", offer.handoff_id, True) for a in ack)
    retry = gateway.handle(Received("b", offer), 1)
    assert retry == [Send("b", ClusterOfferAck("j", offer.handoff_id, True))]


def test_gateway_rejects_exhausted_cluster_budget():
    ctx = NodeContext(NodeSpec("a"), 1, 0, "http://a")
    ctx.cluster_id = "cluster-0"
    ctx.max_cluster_visits = 1
    ctx._live = lambda: frozenset({"a"})
    gateway = GatewayMembership(ctx, "cluster-0")
    gateway.handle(Boot(), 0)
    offer = ClusterOffer(Job("j", 1, 0, {"A100": 1}), "h", ("cluster-0",))
    assert gateway.handle(Received("a", offer), 0) == [Send("a", ClusterOfferAck("j", "h", False))]


def test_gateway_rotates_across_unvisited_clusters():
    ctx = NodeContext(NodeSpec("a"), 1, 0, "http://a")
    ctx.cluster_id = "cluster-0"
    ctx._live = lambda: frozenset({"a"})
    gateway = GatewayMembership(ctx, "cluster-0")
    gateway.handle(Boot(), 0)
    peers = (GatewayRecord("cluster-1", "b", "http://b", 1, 1),
             GatewayRecord("cluster-2", "c", "http://c", 1, 1))
    gateway.handle(GatewayDirectory(peers), 0)
    members = (Member("b", boot=1, address="http://b"), Member("c", boot=1, address="http://c"))
    for peer in peers:
        reply = GatewayEnvelope(peer.cluster_id, peer.address, encode(JoinReply(members)).decode())
        gateway.handle(Received(peer.node_id, reply), 0)
    job = Job("j", 1, 0, {"A100": 1})
    targets = []
    for handoff_id in ("h1", "h2"):
        actions = gateway.handle(Received("a", ClusterOffer(job, handoff_id, ("cluster-0",))), 0)
        targets.extend(action.to for action in actions if isinstance(action, Send)
                       and isinstance(action.msg, ClusterTransfer))
    assert targets == ["b", "c"]

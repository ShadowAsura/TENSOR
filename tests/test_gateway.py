import pytest

from torchsched.hierarchy.gateway import GatewayMembership
from torchsched.node import NodeContext
from torchsched.runtime.assignment import SQLiteAssignments
from torchsched.types.events import Boot, TimerFired
from torchsched.types.models import GatewayRecord, NodeSpec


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

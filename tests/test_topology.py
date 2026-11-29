"""
Tests for topology policies that follow the live member set.
"""

import pytest

from torchsched.forwarding.ring import RingForwarding
from torchsched.topology import FullMesh, StableRing, ring_order, stable_hash
from torchsched.types.models import Job

IDS = [f"n{i}" for i in range(12)]
JOB = Job("j", 1, 1, {"A100": 1.0})


def layout(policy, live):
    live = frozenset(live)
    return {node: policy.neighbors(node, live) for node in live}


def test_stable_hash_and_ring_order_do_not_depend_on_input_order():
    assert stable_hash(0, "a") == stable_hash(0, "a") != stable_hash(1, "a")
    assert ring_order(IDS, 3) == ring_order(reversed(IDS), 3)
    assert ring_order(IDS, 3) != ring_order(IDS, 4)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("radius", [1, 2])
def test_stable_ring_is_symmetric_and_includes_the_ring(seed, radius):
    policy = StableRing(radius=radius, seed=seed)
    links = layout(policy, IDS)
    order = ring_order(IDS, seed)
    for node, peers in links.items():
        assert node not in peers
        for peer in peers:
            assert node in links[peer]
        at = order.index(node)
        for offset in range(1, radius + 1):
            assert order[(at + offset) % len(order)] in peers
            assert order[(at - offset) % len(order)] in peers


def test_stable_ring_on_tiny_clusters():
    policy = StableRing(radius=1, seed=0)
    assert policy.neighbors("a", frozenset({"a"})) == frozenset()
    assert policy.neighbors("a", frozenset({"a", "b"})) == {"b"}
    assert layout(policy, "abc") == {n: frozenset("abc") - {n} for n in "abc"}
    with pytest.raises(ValueError):
        StableRing(radius=0, seed=0)


@pytest.mark.parametrize("seed", range(5))
def test_churn_only_moves_links_near_the_changed_node(seed):
    policy = StableRing(radius=1, seed=seed)
    before = layout(policy, IDS)
    gone = IDS[seed]
    after = layout(policy, set(IDS) - {gone})
    order = ring_order(IDS, seed)
    at = order.index(gone)
    ring_neighbors = {order[at - 1], order[(at + 1) % len(order)]}
    changed = {node for node in after if after[node] != before[node] - {gone}}
    # Links lost to the departure are re-made only around it: its ring
    # neighbors close the ring, and nodes that had it as a shortcut repick
    # (as do the nodes those picks land on).
    touched = ring_neighbors | {node for node in after if gone in before[node]}
    assert changed <= touched | {p for node in touched for p in after[node]}
    # Most of the cluster keeps exactly its links.
    assert len(changed) <= len(IDS) // 2


def test_full_mesh_policy():
    assert FullMesh().neighbors("a", frozenset("abc")) == {"b", "c"}


@pytest.mark.parametrize("seed", range(5))
def test_dynamic_ring_forwarding_follows_live_members_and_matches_stable_ring(seed):
    forwarding = RingForwarding(seed=seed)
    policy = StableRing(radius=1, seed=seed)
    for live in (frozenset(IDS), frozenset(IDS[:5]), frozenset(IDS) - {IDS[seed]}):
        order = ring_order(live, seed)
        for at, node in enumerate(order):
            successor = order[(at + 1) % len(order)]
            neighbors = policy.neighbors(node, live)
            assert forwarding.next_hop(JOB, [node], neighbors, live) == successor
    # A lap ends once the successor has seen the job.
    order = ring_order(IDS, seed)
    neighbors = policy.neighbors(order[1], frozenset(IDS))
    assert forwarding.next_hop(JOB, [order[2], order[1]], neighbors, frozenset(IDS)) is None


def test_dynamic_ring_forwarding_skips_a_dead_successor():
    forwarding = RingForwarding(seed=0)
    order = ring_order(IDS, 0)
    live = frozenset(IDS) - {order[1]}
    everyone = frozenset(IDS)
    assert forwarding.next_hop(JOB, [order[0]], everyone, live) == order[2]
    assert forwarding.next_hop(JOB, [order[0]], everyone, everyone) == order[1]
    # Alone on the ring: no hop.
    assert forwarding.next_hop(JOB, ["x"], frozenset(), frozenset({"x"})) is None

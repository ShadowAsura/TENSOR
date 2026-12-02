"""
Neighborhood layouts.

`StableRing` and `FullMesh` are `TopologyPolicy`s that each node applies to
its own live member set, so they follow churn. `ring_with_shortcuts` and
`full_mesh` lay out a fixed list once, for static membership and for
matching the legacy code.

`cell_of` and `cell_links` split a cluster into a fixed number of cells and
link the cells in a small world. Both are pure functions of the node id and
the cell count, so no node needs a list of the others to compute them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import lru_cache
from hashlib import blake2b
from random import Random

from torchsched.types.models import NodeId


def ring_with_shortcuts(
    node_ids: Sequence[NodeId], *, radius: int, seed: int
) -> dict[NodeId, frozenset[NodeId]]:
    """
    A small-world layout: a ring plus seeded random shortcuts.

    Each node is linked to the `radius` nodes on either side of it in
    `node_ids` order. Then nodes are shuffled with `seed` and paired off,
    and each pair is linked, so most nodes also get one long-range link.
    Links are symmetric.
    """
    if radius < 1:
        raise ValueError("radius must be positive")
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("node ids must be unique")
    count = len(node_ids)
    offsets = range(1, min(radius, count - 1) + 1)
    links = [
        {(index + sign * offset) % count for offset in offsets for sign in (-1, 1)}
        for index in range(count)
    ]
    shuffled = list(range(count))
    Random(seed).shuffle(shuffled)
    for left, right in zip(shuffled[::2], shuffled[1::2]):
        links[left].add(right)
        links[right].add(left)
    return {
        node_ids[index]: frozenset(node_ids[peer] for peer in peers)
        for index, peers in enumerate(links)
    }


def full_mesh(node_ids: Sequence[NodeId]) -> dict[NodeId, frozenset[NodeId]]:
    """
    Every node is a neighbor of every other node.
    """
    everyone = frozenset(node_ids)
    return {node_id: everyone - {node_id} for node_id in node_ids}


def stable_hash(*parts: object) -> int:
    """
    A 64-bit hash that is the same in every process.

    Python's built-in `hash` of a string is salted per process, so nodes
    running in separate processes would disagree on it.
    """
    text = "\x1f".join(str(part) for part in parts)
    return int.from_bytes(blake2b(text.encode(), digest_size=8).digest(), "big")


def ring_order(node_ids: Iterable[NodeId], seed: int) -> list[NodeId]:
    """
    Every node's position on the ring, from a hash of its id.

    Any node can compute it from the member set alone, and a join or a
    departure moves no other node.
    """
    return sorted(set(node_ids), key=lambda node_id: (stable_hash(seed, node_id), node_id))


class StableRing:
    """
    A ring in `ring_order` plus one rendezvous-hashed shortcut per node.

    Ring links: the `radius` nearest members on either side. Shortcut: each
    node picks the member outside its ring links with the highest
    `stable_hash(seed, a, b)` for the unordered pair. A node's neighbors are
    its ring links, its pick, and every node whose pick it is. Since every
    node knows the whole member set, it can compute anyone's pick, so links
    are symmetric when views agree.

    When a node joins or leaves, only links touching it, its ring
    neighbors, and the picks that pointed at it change.
    """

    name = "stable-ring"

    def __init__(self, *, radius: int, seed: int):
        if radius < 1:
            raise ValueError("radius must be positive")
        self.radius = radius
        self.seed = seed

    def neighbors(self, node_id: NodeId, live: frozenset[NodeId]) -> frozenset[NodeId]:
        order = ring_order(live | {node_id}, self.seed)
        count = len(order)
        if count < 2:
            return frozenset()
        index = {member: position for position, member in enumerate(order)}
        offsets = range(1, min(self.radius, count - 1) + 1)

        def ring(member: NodeId) -> set[NodeId]:
            at = index[member]
            return {order[(at + sign * offset) % count] for offset in offsets for sign in (-1, 1)}

        def pick(member: NodeId) -> NodeId | None:
            excluded = ring(member) | {member}
            choices = [other for other in order if other not in excluded]
            if not choices:
                return None
            return max(
                choices,
                key=lambda other: (stable_hash(self.seed, *sorted((member, other))), other),
            )

        links = ring(node_id)
        own = pick(node_id)
        if own is not None:
            links.add(own)
        links |= {other for other in order if other != node_id and pick(other) == node_id}
        return frozenset(links)


class FullMesh:
    """
    Every live member is a neighbor.
    """

    name = "full"

    def neighbors(self, node_id: NodeId, live: frozenset[NodeId]) -> frozenset[NodeId]:
        return live - {node_id}


def cell_of(node_id: NodeId, *, cells: int, seed: int) -> int:
    """
    The cell a node belongs to, from a hash of its id.

    Any node can compute any other node's cell without knowing who else
    exists, and a join or departure moves no one.
    """
    if cells < 1:
        raise ValueError("cells must be positive")
    return stable_hash(seed, "cell", node_id) % cells


def cell_members(
    node_ids: Sequence[NodeId], *, cells: int, seed: int
) -> dict[NodeId, frozenset[NodeId]]:
    """
    Each node's whole cell, itself included, for static membership. Built
    once from a fixed list, as `ring_with_shortcuts` is.
    """
    groups: dict[int, set[NodeId]] = {}
    for node_id in node_ids:
        groups.setdefault(cell_of(node_id, cells=cells, seed=seed), set()).add(node_id)
    return {
        node_id: frozenset(groups[cell_of(node_id, cells=cells, seed=seed)])
        for node_id in node_ids
    }


def cell_groups(
    node_ids: Iterable[NodeId], *, cells: int, seed: int
) -> dict[int, list[NodeId]]:
    """
    The given nodes grouped by cell, each group in the order given.
    """
    groups: dict[int, list[NodeId]] = {}
    for node_id in node_ids:
        groups.setdefault(cell_of(node_id, cells=cells, seed=seed), []).append(node_id)
    return groups


def node_contacts(
    node_id: NodeId,
    groups: dict[int, list[NodeId]],
    *,
    cells: int,
    radius: int,
    contacts: int,
    seed: int,
) -> frozenset[NodeId]:
    """
    One node's contacts in the cells its own cell links to: up to
    `contacts` per linked cell, chosen from `groups` (`cell_groups` of the
    nodes it may pick from, which need not include `node_id`). The node
    ranks a linked cell's members by `stable_hash(seed, node, member)`, so
    different nodes of one cell reach different members and no member is
    everyone's contact. A linked cell with no nodes yields none.
    """
    if contacts < 1:
        raise ValueError("contacts must be positive")
    mine = cell_of(node_id, cells=cells, seed=seed)
    chosen: set[NodeId] = set()
    for other in cell_links(mine, cells=cells, radius=radius, seed=seed):
        ranked = sorted(
            groups.get(other, ()),
            key=lambda member: (stable_hash(seed, "contact", node_id, member), member),
        )
        chosen.update(ranked[:contacts])
    return frozenset(chosen)


def cell_contacts(
    node_ids: Sequence[NodeId], *, cells: int, radius: int, contacts: int, seed: int
) -> dict[NodeId, frozenset[NodeId]]:
    """
    Every node's `node_contacts`, picked from among the nodes themselves.
    """
    groups = cell_groups(node_ids, cells=cells, seed=seed)
    return {
        node_id: node_contacts(
            node_id, groups, cells=cells, radius=radius, contacts=contacts, seed=seed
        )
        for node_id in node_ids
    }


@lru_cache(maxsize=None)
def cell_links(cell: int, *, cells: int, radius: int, seed: int) -> frozenset[int]:
    """
    The cells that `cell` links to: a small world over cell numbers.

    Ring links: the `radius` nearest cells on either side, wrapping around.
    Shortcut: each cell picks the cell outside its ring links with the
    highest `stable_hash(seed, a, b)` for the unordered pair. A cell links
    to its own pick and to every cell whose pick it is, so links are
    symmetric. The result depends only on the arguments, so every node
    computes the same graph and none stores it.
    """
    if radius < 1:
        raise ValueError("radius must be positive")
    if not 0 <= cell < cells:
        raise ValueError(f"cell {cell} is not in range({cells})")
    offsets = range(1, min(radius, cells - 1) + 1)

    def ring(at: int) -> set[int]:
        return {(at + sign * offset) % cells for offset in offsets for sign in (-1, 1)}

    def pick(at: int) -> int | None:
        excluded = ring(at) | {at}
        choices = [other for other in range(cells) if other not in excluded]
        if not choices:
            return None
        return max(
            choices,
            key=lambda other: (stable_hash(seed, "cell-link", *sorted((at, other))), other),
        )

    links = ring(cell)
    own = pick(cell)
    if own is not None:
        links.add(own)
    links |= {other for other in range(cells) if other != cell and pick(other) == cell}
    return frozenset(links)

"""
Tests for the stateless cell graph.
"""

from collections import Counter

import pytest

from torchsched.topology import cell_contacts, cell_groups, cell_links, cell_of, node_contacts


def graph(cells, radius=1, seed=0):
    return {c: cell_links(c, cells=cells, radius=radius, seed=seed) for c in range(cells)}


def test_cell_of_is_stable_and_in_range():
    ids = [f"n{i}" for i in range(50)]
    first = [cell_of(i, cells=7, seed=3) for i in ids]
    assert first == [cell_of(i, cells=7, seed=3) for i in ids]
    assert all(0 <= c < 7 for c in first)
    assert first != [cell_of(i, cells=7, seed=4) for i in ids]
    with pytest.raises(ValueError):
        cell_of("n0", cells=0, seed=0)


def test_cell_of_spreads_nodes_roughly_evenly():
    counts = Counter(cell_of(f"n{i}", cells=8, seed=0) for i in range(800))
    assert len(counts) == 8
    assert min(counts.values()) > 60 and max(counts.values()) < 140


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("radius", [1, 2])
def test_links_are_symmetric_and_include_the_ring(seed, radius):
    cells = 12
    links = graph(cells, radius, seed)
    for cell, peers in links.items():
        assert cell not in peers
        for peer in peers:
            assert cell in links[peer]
        for offset in range(1, radius + 1):
            assert (cell + offset) % cells in peers
            assert (cell - offset) % cells in peers


@pytest.mark.parametrize("cells", [1, 2, 3, 5, 16, 64])
def test_graph_is_connected_with_small_degree_and_diameter(cells):
    links = graph(cells)
    seen, frontier, hops = {0}, {0}, 0
    while frontier:
        frontier = {p for c in frontier for p in links[c]} - seen
        seen |= frontier
        hops += bool(frontier)
    assert seen == set(range(cells))
    if cells >= 16:
        assert max(len(p) for p in links.values()) <= 6
        assert hops < cells // 2  # shortcuts beat walking the ring


def test_tiny_graphs():
    assert cell_links(0, cells=1, radius=1, seed=0) == frozenset()
    assert graph(2) == {0: {1}, 1: {0}}
    assert graph(3) == {0: {1, 2}, 1: {0, 2}, 2: {0, 1}}


def test_invalid_arguments():
    with pytest.raises(ValueError):
        cell_links(0, cells=4, radius=0, seed=0)
    with pytest.raises(ValueError):
        cell_links(4, cells=4, radius=1, seed=0)


IDS = [f"n{i}" for i in range(60)]


def contacts(contacts=2, cells=8, radius=1, seed=0):
    return cell_contacts(IDS, cells=cells, radius=radius, contacts=contacts, seed=seed)


def test_contacts_lie_only_in_linked_cells_and_never_in_the_own_cell():
    out = contacts()
    for node, links in out.items():
        mine = cell_of(node, cells=8, seed=0)
        linked = cell_links(mine, cells=8, radius=1, seed=0)
        assert {cell_of(n, cells=8, seed=0) for n in links} == linked
        assert node not in links
        for other in linked:
            count = sum(cell_of(n, cells=8, seed=0) == other for n in links)
            assert 1 <= count <= 2


def test_contacts_are_deterministic_and_spread_over_a_cell():
    assert contacts() == contacts()
    assert contacts() != contacts(seed=1)
    chosen = {n for links in contacts().values() for n in links}
    assert len(chosen) > len(IDS) // 2  # not everyone picks the same few nodes


def test_contacts_skip_empty_cells_and_check_arguments():
    few = cell_contacts(["a", "b"], cells=16, radius=1, contacts=2, seed=0)
    assert set().union(*few.values()) <= {"a", "b"}
    with pytest.raises(ValueError, match="contacts must be positive"):
        contacts(contacts=0)


def test_node_contacts_match_cell_contacts_and_work_for_outsiders():
    groups = cell_groups(IDS, cells=8, seed=0)
    assert [n for g in groups.values() for n in g] != []
    assert all(cell_of(n, cells=8, seed=0) == c for c, g in groups.items() for n in g)
    whole = contacts()
    for node in IDS[:10]:
        assert node_contacts(node, groups, cells=8, radius=1, contacts=2, seed=0) == whole[node]
    outsider = node_contacts("newcomer", groups, cells=8, radius=1, contacts=2, seed=0)
    mine = cell_of("newcomer", cells=8, seed=0)
    assert outsider and {cell_of(n, cells=8, seed=0) for n in outsider} == cell_links(
        mine, cells=8, radius=1, seed=0
    )

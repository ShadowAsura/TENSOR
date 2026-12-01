from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest

from torchsched.hierarchy.assignment import ClusterAssignments, MemoryAssignments
from torchsched.runtime.assignment import SQLiteAssignments


def test_assignments_are_stable_and_reuse_explicitly_released_slots():
    assignments = ClusterAssignments(2)
    assert assignments.assign("a", "http://a").cluster_id == "cluster-0"
    assert assignments.assign("b").cluster_id == "cluster-0"
    assert assignments.assign("c").cluster_id == "cluster-1"
    assert assignments.assign("a").address == "http://a"
    assert assignments.assign("a", "http://new-a").cluster_id == "cluster-0"
    assert assignments.release("b")
    assert not assignments.release("b")
    assert assignments.assign("d").cluster_id == "cluster-0"
    assert [member.node_id for member in assignments.members("cluster-0")] == ["a", "d"]


def test_assignments_survive_restart_and_reject_size_changes(tmp_path):
    db = tmp_path / "assignments.sqlite"
    store = SQLiteAssignments(db, 1)
    first, _ = store.assign("a", "http://a")
    assert first.cluster_id == "cluster-0"
    restarted = SQLiteAssignments(db, 1)
    assert restarted.assign("a")[0] == first
    assert restarted.assign("b")[0].cluster_id == "cluster-1"
    assert restarted.release("a")
    assert SQLiteAssignments(db, 1).assign("c")[0].cluster_id == "cluster-0"
    with pytest.raises(ValueError, match="target_size"):
        SQLiteAssignments(db, 2)


def test_memory_and_sqlite_services_make_the_same_decisions(tmp_path):
    memory = MemoryAssignments(2)
    durable = SQLiteAssignments(tmp_path / "assignments.sqlite", 2)
    for node in ("b", "a", "c", "a"):
        assert memory.assign(node, f"http://{node}") == durable.assign(node, f"http://{node}")
    assert memory.release("a") == durable.release("a")
    assert memory.assign("d") == durable.assign("d")


def test_concurrent_joins_do_not_overfill_clusters(tmp_path):
    store = SQLiteAssignments(tmp_path / "assignments.sqlite", 4)
    with ThreadPoolExecutor(max_workers=8) as pool:
        assignments = list(pool.map(lambda i: store.assign(f"node-{i}")[0], range(40)))
    assert len({item.node_id for item in assignments}) == 40
    for cluster_id in {item.cluster_id for item in assignments}:
        assert len(store.members(cluster_id)) == 4


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_incarnations_fence_delayed_joins_and_departures(tmp_path, backend):
    store = (MemoryAssignments(1) if backend == "memory" else
             SQLiteAssignments(tmp_path / "assignment.sqlite", 1))
    assert store.assign("a", "http://a", incarnation=11)[0].cluster_id == "cluster-0"
    assert store.assign("a", "http://a", incarnation=11)[0].cluster_id == "cluster-0"
    with pytest.raises(ValueError, match="address changed"):
        store.assign("a", "http://late", incarnation=11)
    assert store.assign("a", "http://new-a", incarnation=12)[0].cluster_id == "cluster-0"
    with pytest.raises(ValueError, match="incarnation is required"):
        store.release("a")
    assert not store.release("a", incarnation=11)
    with pytest.raises(ValueError, match="stale"):
        store.assign("a", "http://old-a", incarnation=11)
    assert store.release("a", incarnation=12)
    assert store.release("a", incarnation=12)  # lost acknowledgement
    if backend == "sqlite":
        store = SQLiteAssignments(tmp_path / "assignment.sqlite", 1)
    with pytest.raises(ValueError, match="stale"):
        store.assign("a", "http://old-a", incarnation=12)
    assert store.assign("b", incarnation=1)[0].cluster_id == "cluster-0"
    assert store.assign("a", incarnation=13)[0].cluster_id == "cluster-1"
    assert not store.release("a", incarnation=12)
    assert store.members("cluster-1")[0].node_id == "a"


def test_sqlite_migrates_existing_assignments_without_reassigning(tmp_path):
    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE settings (id INTEGER PRIMARY KEY, target_size INTEGER NOT NULL, next_cluster INTEGER NOT NULL)")
        db.execute("CREATE TABLE assignments (node_id TEXT PRIMARY KEY, cluster_id TEXT NOT NULL, address TEXT)")
        db.execute("INSERT INTO settings VALUES (1, 1, 2)")
        db.execute("INSERT INTO assignments VALUES ('a', 'cluster-1', 'http://a')")
    store = SQLiteAssignments(path, 1)
    assert store.assign("a", incarnation=1)[0].cluster_id == "cluster-1"
    assert store.assign("b", incarnation=1)[0].cluster_id == "cluster-0"
    assert store.assign("c", incarnation=1)[0].cluster_id == "cluster-2"


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_target_size(value):
    with pytest.raises(ValueError):
        ClusterAssignments(value)

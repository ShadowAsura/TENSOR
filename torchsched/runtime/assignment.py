"""Durable, single-authority storage for cluster assignments."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from torchsched.hierarchy.assignment import Assignment, ClusterAssignments


class SQLiteAssignments:
    """Serialize assignment transactions across processes using SQLite.

    Each operation opens its own connection; a committed assignment survives
    process restart and a retry returns its original cluster. The database is
    owned by one logical introducer, not a distributed consensus service.
    """

    def __init__(self, path: str | Path, target_size: int):
        ClusterAssignments(target_size)  # validate even for an existing database
        self.path = str(path)
        self.target_size = target_size
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK (id = 1), target_size INTEGER NOT NULL, next_cluster INTEGER NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS assignments (node_id TEXT PRIMARY KEY, cluster_id TEXT NOT NULL, address TEXT)")
            db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?, 0)", (target_size,))
            stored = db.execute("SELECT target_size FROM settings WHERE id = 1").fetchone()[0]
            if stored != target_size:
                raise ValueError("target_size differs from the existing assignment database")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def _load(self, db: sqlite3.Connection) -> ClusterAssignments:
        next_cluster = db.execute("SELECT next_cluster FROM settings WHERE id = 1").fetchone()[0]
        entries = {node: Assignment(node, cluster, address) for node, cluster, address in
                   db.execute("SELECT node_id, cluster_id, address FROM assignments")}
        return ClusterAssignments(self.target_size, entries, next_cluster=next_cluster)

    def assign(self, node_id: str, address: str | None = None) -> tuple[Assignment, tuple[Assignment, ...]]:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            policy = self._load(db)
            assignment = policy.assign(node_id, address)
            db.execute("INSERT INTO assignments VALUES (?, ?, ?) ON CONFLICT(node_id) DO UPDATE SET address = excluded.address",
                       (assignment.node_id, assignment.cluster_id, assignment.address))
            db.execute("UPDATE settings SET next_cluster = ? WHERE id = 1", (policy.next_cluster,))
            return assignment, policy.members(assignment.cluster_id)

    def release(self, node_id: str) -> bool:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return db.execute("DELETE FROM assignments WHERE node_id = ?", (node_id,)).rowcount == 1

    def members(self, cluster_id: str) -> tuple[Assignment, ...]:
        with closing(self._connect()) as db, db:
            return self._load(db).members(cluster_id)

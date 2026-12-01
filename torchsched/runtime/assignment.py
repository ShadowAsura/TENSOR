"""Durable, single-authority storage for cluster assignments."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from torchsched.hierarchy.assignment import Assignment, ClusterAssignments


class SQLiteAssignments:
    """Serialize assignments and fence stale incarnations in SQLite.

    Released incarnations remain as tombstones, so a delayed join cannot
    reclaim a slot and a delayed leave cannot remove a newer incarnation.
    """

    def __init__(self, path: str | Path, target_size: int):
        ClusterAssignments(target_size)
        self.path = str(path)
        self.target_size = target_size
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK (id = 1), target_size INTEGER NOT NULL, next_cluster INTEGER NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS assignments (node_id TEXT PRIMARY KEY, cluster_id TEXT NOT NULL, address TEXT)")
            db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?, 0)", (target_size,))
            stored, next_cluster = db.execute("SELECT target_size, next_cluster FROM settings WHERE id = 1").fetchone()
            if stored != target_size:
                raise ValueError("target_size differs from the existing assignment database")
            # Migrate the original database on first open, including empty groups.
            exists = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'assignment_groups'").fetchone()
            db.execute("CREATE TABLE IF NOT EXISTS assignment_groups (ordinal INTEGER PRIMARY KEY, occupancy INTEGER NOT NULL)")
            if not exists:
                counts = dict(db.execute("SELECT cluster_id, COUNT(*) FROM assignments GROUP BY cluster_id"))
                db.executemany("INSERT INTO assignment_groups VALUES (?, ?)",
                               ((i, counts.get(f"cluster-{i}", 0)) for i in range(next_cluster)))
            db.execute("CREATE INDEX IF NOT EXISTS assignments_cluster ON assignments(cluster_id, node_id)")
            db.execute("CREATE TABLE IF NOT EXISTS assignment_incarnations (node_id TEXT PRIMARY KEY, incarnation INTEGER NOT NULL, active INTEGER NOT NULL)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    @staticmethod
    def _validate(node_id: str, address: str | None, incarnation: int | None) -> None:
        ClusterAssignments(1).assign(node_id, address)
        if incarnation is not None and (isinstance(incarnation, bool) or
                                        not isinstance(incarnation, int) or incarnation < 0 or
                                        incarnation > 2**63 - 1):
            raise ValueError("incarnation must be a nonnegative 64-bit integer")

    @staticmethod
    def _members(db: sqlite3.Connection, cluster_id: str) -> tuple[Assignment, ...]:
        return tuple(Assignment(node, cluster_id, address) for node, address in db.execute(
            "SELECT node_id, address FROM assignments WHERE cluster_id = ? ORDER BY node_id", (cluster_id,)))

    def assign(self, node_id: str, address: str | None = None, *, incarnation: int | None = None) -> tuple[Assignment, tuple[Assignment, ...]]:
        self._validate(node_id, address, incarnation)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT incarnation, active FROM assignment_incarnations WHERE node_id = ?", (node_id,)).fetchone()
            if previous and incarnation is None:
                raise ValueError("incarnation is required for this node")
            if incarnation is not None:
                if previous and (incarnation < previous[0] or (incarnation == previous[0] and not previous[1])):
                    raise ValueError("stale node incarnation")
            row = db.execute("SELECT cluster_id, address FROM assignments WHERE node_id = ?", (node_id,)).fetchone()
            if row:
                cluster_id, old_address = row
                if (incarnation is not None and previous and previous[0] == incarnation
                        and address is not None and old_address is not None and address != old_address):
                    raise ValueError("address changed within the same incarnation")
                address = address if address is not None else old_address
                db.execute("UPDATE assignments SET address = ? WHERE node_id = ?", (address, node_id))
            else:
                available = db.execute("SELECT ordinal FROM assignment_groups WHERE occupancy < ? ORDER BY ordinal LIMIT 1", (self.target_size,)).fetchone()
                if available:
                    ordinal = available[0]
                    db.execute("UPDATE assignment_groups SET occupancy = occupancy + 1 WHERE ordinal = ?", (ordinal,))
                else:
                    ordinal = db.execute("SELECT next_cluster FROM settings WHERE id = 1").fetchone()[0]
                    db.execute("INSERT INTO assignment_groups VALUES (?, 1)", (ordinal,))
                    db.execute("UPDATE settings SET next_cluster = ? WHERE id = 1", (ordinal + 1,))
                cluster_id = f"cluster-{ordinal}"
                db.execute("INSERT INTO assignments VALUES (?, ?, ?)", (node_id, cluster_id, address))
            if incarnation is not None:
                db.execute("INSERT INTO assignment_incarnations VALUES (?, ?, 1) ON CONFLICT(node_id) DO UPDATE SET incarnation = excluded.incarnation, active = 1", (node_id, incarnation))
            return Assignment(node_id, cluster_id, address), self._members(db, cluster_id)

    def release(self, node_id: str, *, incarnation: int | None = None) -> bool:
        self._validate(node_id, None, incarnation)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT incarnation, active FROM assignment_incarnations WHERE node_id = ?", (node_id,)).fetchone()
            if previous and incarnation is None:
                raise ValueError("incarnation is required for this node")
            if incarnation is not None:
                if previous is None or previous[0] != incarnation:
                    return False
                if not previous[1]:
                    return True  # release acknowledgement was lost
                db.execute("UPDATE assignment_incarnations SET active = 0 WHERE node_id = ?", (node_id,))
            row = db.execute("SELECT cluster_id FROM assignments WHERE node_id = ?", (node_id,)).fetchone()
            if row is None:
                return False
            db.execute("DELETE FROM assignments WHERE node_id = ?", (node_id,))
            db.execute("UPDATE assignment_groups SET occupancy = occupancy - 1 WHERE ordinal = ?", (int(row[0][8:]),))
            return True

    def members(self, cluster_id: str) -> tuple[Assignment, ...]:
        with closing(self._connect()) as db:
            return self._members(db, cluster_id)

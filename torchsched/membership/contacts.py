"""
A node's contacts in other cells: which are alive, and when to ask for more.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from torchsched.types.models import Member, NodeId


@dataclass
class _Contact:
    member: Member
    verified: bool  # has answered a probe (or was given by configuration)
    misses: int = 0  # unanswered probes in a row


class ContactTable:
    """
    Up to `target` contacts in each of the `linked` cells.

    Pure bookkeeping, with no messages or clocks: the owner probes contacts
    one at a time (`probe_next`), reports what came back (`acked`,
    `missed`), and asks for more when `due` names a cell that has fewer than
    `target` (then `adopt`s what it is told).

    A contact counts as a link (`links`) only once it has answered a probe
    and has not missed one since. Contacts from `initial` are trusted until
    a probe says otherwise. One that misses `drop_after` probes in a row is
    dropped, and remembered as dead for the next request (`take_dead`) so
    the node it asks can forget it too.

    Asking for more backs off: the wait between requests for one cell
    doubles each time, from `retry` up to `retry_max` (in ticks), and starts
    over after a request brings someone new. A cell with fewer than `target`
    nodes is always short, and costs one request per `retry_max` ticks.
    """

    def __init__(
        self,
        *,
        me: NodeId,
        linked: Iterable[int],
        cell_of: Callable[[NodeId], int],
        target: int,
        initial: Iterable[NodeId] = (),
        drop_after: int = 2,
        retry: int = 2,
        retry_max: int = 120,
    ):
        if target < 1 or drop_after < 1 or retry < 1 or retry_max < retry:
            raise ValueError("invalid contact settings")
        self.me, self.cell_of, self.target = me, cell_of, target
        self.linked = frozenset(linked)
        self.drop_after, self.retry, self.retry_max = drop_after, retry, retry_max
        self._buckets: dict[int, dict[NodeId, _Contact]] = {c: {} for c in sorted(self.linked)}
        self._order: list[NodeId] = []
        self._next = 0
        self._dead: dict[int, list[NodeId]] = {}
        self._wait: dict[int, int] = {}  # cell -> ticks to wait after the next request
        self._due: dict[int, int] = {}  # cell -> earliest tick of the next request
        self._attempts: dict[int, int] = {}
        for node_id in initial:
            cell = cell_of(node_id)
            if cell in self._buckets and node_id != me:
                self._buckets[cell][node_id] = _Contact(Member(node_id, boot=0), True)

    # ==================================================
    # What is held
    # ==================================================

    def links(self) -> frozenset[NodeId]:
        """
        Contacts to forward jobs to: verified and not currently missing probes.
        """
        return frozenset(
            node_id
            for bucket in self._buckets.values()
            for node_id, contact in bucket.items()
            if contact.verified and contact.misses == 0
        )

    def known(self, cell: int) -> list[Member]:
        """
        The live links into `cell`, as members (with addresses, if known).
        """
        return [
            contact.member
            for contact in self._buckets.get(cell, {}).values()
            if contact.verified and contact.misses == 0
        ]

    def count(self, cell: int) -> int:
        """
        Contacts held for `cell`, whether or not they have been verified.
        """
        return len(self._buckets.get(cell, {}))

    def address_of(self, node_id: NodeId) -> str | None:
        for bucket in self._buckets.values():
            if node_id in bucket:
                return bucket[node_id].member.address
        return None

    # ==================================================
    # Keeping them alive
    # ==================================================

    def probe_next(self) -> NodeId | None:
        """
        The next contact to probe, in a round-robin over all of them.
        """
        for _ in range(2):
            while self._next < len(self._order):
                node_id = self._order[self._next]
                self._next += 1
                if self._contact(node_id) is not None:
                    return node_id
            self._order = sorted(n for bucket in self._buckets.values() for n in bucket)
            self._next = 0
            if not self._order:
                return None
        return None

    def acked(self, node_id: NodeId) -> None:
        contact = self._contact(node_id)
        if contact is not None:
            contact.verified, contact.misses = True, 0

    def missed(self, node_id: NodeId) -> bool:
        """
        A probe of `node_id` went unanswered. True if that dropped it.
        """
        cell = self.cell_of(node_id)
        contact = self._contact(node_id)
        if contact is None:
            return False
        contact.misses += 1
        if contact.misses < self.drop_after:
            return False
        del self._buckets[cell][node_id]
        self._dead.setdefault(cell, []).append(node_id)
        return True

    # ==================================================
    # Asking for more
    # ==================================================

    def due(self, tick: int) -> list[int]:
        """
        Linked cells with fewer than `target` contacts, that may be asked
        about now.
        """
        return [
            cell
            for cell, bucket in self._buckets.items()
            if len(bucket) < self.target and tick >= self._due.get(cell, 0)
        ]

    def asked(self, cell: int, tick: int) -> int:
        """
        Note a request for `cell` at `tick`. Returns how many have been made
        for it, so the owner can try a different source each time.
        """
        wait = min(self._wait.get(cell, self.retry), self.retry_max)
        self._due[cell] = tick + wait
        self._wait[cell] = min(wait * 2, self.retry_max)
        self._attempts[cell] = self._attempts.get(cell, 0) + 1
        return self._attempts[cell]

    def take_dead(self, cell: int) -> tuple[NodeId, ...]:
        return tuple(self._dead.pop(cell, ()))

    def adopt(self, cell: int, members: Iterable[Member]) -> list[NodeId]:
        """
        Take new, unverified contacts in `cell` while there is room. They
        count as links once a probe is answered. Returns who was added.
        """
        bucket = self._buckets.get(cell)
        if bucket is None:
            return []
        added: list[NodeId] = []
        for member in members:
            if len(bucket) >= self.target:
                break
            node_id = member.node_id
            if node_id == self.me or node_id in bucket or self.cell_of(node_id) != cell:
                continue
            bucket[node_id] = _Contact(member, False)
            added.append(node_id)
        if added:
            self._wait.pop(cell, None)  # someone new: ask again soon if still short
            self._due[cell] = 0
        return added

    # ==================================================

    def _contact(self, node_id: NodeId) -> _Contact | None:
        bucket = self._buckets.get(self.cell_of(node_id))
        return None if bucket is None else bucket.get(node_id)

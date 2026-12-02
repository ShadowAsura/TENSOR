"""
SWIM membership with the optimizations listed in section 4 of
https://www.cs.cornell.edu/projects/Quicksilver/public_pdfs/SWIM.pdf
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import ClassVar

from torchsched.interfaces.policies import TopologyPolicy
from torchsched.membership.contacts import ContactTable
from torchsched.node import NodeContext
from torchsched.types.actions import Action, CancelTimer, Send, SetTimer
from torchsched.types.events import Boot, Event, Leave, Received, TimerFired
from torchsched.types.messages import (
    Ack,
    ContactReply,
    ContactRequest,
    Join,
    JoinReply,
    JoinRedirect,
    MembershipChanged,
    Ping,
    PingReq,
)
from torchsched.types.models import Member, MemberState, NodeId


@dataclass
class _Probe:
    target: NodeId
    seq: str
    acked: bool = False


@dataclass
class _Relay:
    requester: NodeId
    seq: str  # the requester's sequence number
    target: NodeId
    tick: int  # when it was created, to forget unanswered relays


class SwimMembership:
    """
    Every `period` seconds, ping one member, chosen round-robin from a
    list shuffled each time it is used up (4.3: round-robin probe target selection)

    * No ack within `ping_timeout`: ask `indirect_probes` other members to
      ping the target for us (`PingReq`).
    * Still no ack when the period ends: the target is `suspect` (4.2: Suspicion Mechanism).
      A suspect that does not refute within `suspicion_timeout` is `dead`.
    * A node that hears itself suspected or declared dead increments its
      `refute` number and spreads `alive`, which overrides the rumor.
    * A restarted node has a higher `boot`, which overrides anything said
      about its earlier life.

    Updates ride on pings, ping requests and acks (4.1: Infection-Style Dissemination Component).
    Up to `piggyback_limit` of these ride per message, each sent
    `retransmit_mult * ceil(log2(n + 1))` times, freshest first. A message to a node we hold
    as suspect or dead also carries our record of it, so it can refute at once.

    Joining: on Boot, the node sends `Join` to its `introducers` every
    `join_retry` seconds until one replies with its member list. `seeds`
    are assumed alive from the start (at boot 0, so their real records
    override them), which gives every node a full view before the first
    message arrives.

    Healing: every `dead_probe_every` periods, the node also pings one
    random dead member. If it answers, it refutes, so the two sides of a
    healed partition find each other again.

    Leaving (the `Leave` event): the node marks itself `left` and spreads
    it, at once to `indirect_probes` members and then on every message
    until the runtime stops it.

    Forgetting: a dead or departed record is kept only to override stale
    rumors that the node is alive. Every node rebroadcasts a record for
    `retransmit_mult * ceil(log2(n + 1))` periods after it learns it, and
    the last node learns it about that long after the first, so a rumor
    dies out within twice that (`rumor_lifetime`). A departed node is gone
    for good, so its record is forgotten after `rumor_lifetime`. A dead one
    may only be cut off, so its record, and the pings that heal a
    partition, last `dead_ttl` seconds (at least `rumor_lifetime`).

    Scope: with `scope`, the node tracks only the nodes it accepts (its own
    cell, say). Seeds and records about anyone else are ignored, so the view
    holds one cell, not the cluster. `links` are fixed contacts in other
    cells: they are not members, so SWIM never probes them or tracks them.

    Set `dead_ttl` longer than any partition the cluster should recover
    from. Once both sides of a partition have forgotten each other, nothing
    brings them back together: the cluster stays split into two (or more)
    independent clusters after the network heals.
    """

    name: ClassVar[str] = "membership"
    accepts: ClassVar[frozenset[type]] = frozenset(
        {Ping, PingReq, Ack, Join, JoinReply, JoinRedirect, ContactRequest, ContactReply}
    )

    def __init__(
        self,
        ctx: NodeContext,
        *,
        topology: TopologyPolicy,
        introducers: Iterable[NodeId] = (),
        seeds: Iterable[NodeId] = (),
        scope: Callable[[NodeId], bool] | None = None,
        links: Iterable[NodeId] = (),
        cell_of: Callable[[NodeId], int] | None = None,
        directory: Iterable[NodeId] = (),
        directory_size: int = 8,
        redirect_size: int = 3,
        linked_cells: Iterable[int] = (),
        contacts_per_cell: int = 5,
        entry_points: Iterable[NodeId] = (),
        link_probe_every: int = 2,
        link_misses: int = 2,
        contact_retry: int = 2,
        contact_retry_max: int = 120,
        period: float = 0.5,
        ping_timeout: float = 0.2,
        indirect_probes: int = 3,
        suspicion_timeout: float = 1.5,
        piggyback_limit: int = 8,
        retransmit_mult: int = 3,
        join_retry: float = 1.0,
        dead_probe_every: int = 5,
        dead_ttl: float = 300.0,
    ):
        if not 0 < ping_timeout < period:
            raise ValueError("ping_timeout must be positive and shorter than period")
        if suspicion_timeout <= 0 or join_retry <= 0:
            raise ValueError("timeouts must be positive")
        if indirect_probes < 0 or piggyback_limit < 1 or retransmit_mult < 1:
            raise ValueError("invalid SWIM parameters")
        if dead_probe_every < 1:
            raise ValueError("dead_probe_every must be at least 1")
        if directory_size < 1 or redirect_size < 1:
            raise ValueError("directory_size and redirect_size must be at least 1")
        self.ctx = ctx
        self.topology = topology
        self.scope = scope
        self._links = frozenset(links)
        self.cell_of = cell_of
        self.entry_points = tuple(e for e in entry_points if e != ctx.node_id)
        self.link_probe_every = link_probe_every
        # With cells, contacts are probed and replaced (`ContactTable`);
        # otherwise `links` are fixed.
        self._contacts: ContactTable | None = None
        if cell_of is not None:
            if link_probe_every < 1:
                raise ValueError("link_probe_every must be at least 1")
            self._contacts = ContactTable(
                me=ctx.node_id, linked=linked_cells, cell_of=cell_of,
                target=contacts_per_cell, initial=links, drop_after=link_misses,
                retry=contact_retry, retry_max=contact_retry_max,
            )
        self._link_probes: dict[str, tuple[NodeId, int]] = {}  # seq -> (contact, tick)
        self.directory_size = directory_size
        self.redirect_size = redirect_size
        # cell -> members of other cells it knows of, oldest first
        self._directory: dict[int, dict[NodeId, Member]] = {}
        for node_id in directory:
            if cell_of is not None and node_id != ctx.node_id:
                self._remember(cell_of(node_id), Member(node_id, boot=0))
        self.introducers = tuple(i for i in introducers if i != ctx.node_id)
        self.period = period
        self.ping_timeout = ping_timeout
        self.indirect_probes = indirect_probes
        self.suspicion_timeout = suspicion_timeout
        self.piggyback_limit = piggyback_limit
        self.retransmit_mult = retransmit_mult
        self.join_retry = join_retry
        self.dead_probe_every = dead_probe_every
        self.dead_ttl = dead_ttl

        me = Member(ctx.node_id, boot=ctx.incarnation, address=ctx.address)
        self._members: dict[NodeId, Member] = {ctx.node_id: me}
        for seed in seeds:
            if seed != ctx.node_id and self._in_scope(seed):
                self._members[seed] = Member(seed, boot=0)
        self._version = 0
        self._neighbors_cache: tuple[int, frozenset[NodeId]] | None = None
        self._broadcasts: dict[NodeId, int] = {}  # node -> sends left for its record
        self._changed: list[Member] = []  # records changed by the current event
        self._timers: list[Action] = []  # suspicion timers armed or cancelled by it
        self._joined = not self.introducers
        self._tick = 0
        self._order: list[NodeId] = []
        self._next = 0
        self._probe: _Probe | None = None
        self._relays: dict[str, _Relay] = {}
        self._suspected: dict[NodeId, tuple[int, int, int]] = (
            {}
        )  # node -> key when suspected
        self._rng = ctx.rng("swim")
        self._next_seq = 0
        # node -> key of the dead or departed record due to be forgotten
        self._forget: dict[NodeId, tuple[int, int, int]] = {}
        if dead_ttl < self.rumor_lifetime():
            raise ValueError(
                f"dead_ttl ({dead_ttl}s) must be at least the time a rumor"
                f" lives ({self.rumor_lifetime()}s)"
            )

    # ==================================================
    # MembershipRole
    # ==================================================

    def view(self) -> Mapping[NodeId, Member]:
        return MappingProxyType(self._members)

    def view_version(self) -> int:
        return self._version

    def live(self) -> frozenset[NodeId]:
        return frozenset(node for node, member in self._members.items() if member.live)

    def neighbors(self) -> frozenset[NodeId]:
        if self._neighbors_cache is None or self._neighbors_cache[0] != self._version:
            live = self.live() | {self.ctx.node_id}
            self._neighbors_cache = (
                self._version,
                self.topology.neighbors(self.ctx.node_id, live),
            )
        return self._neighbors_cache[1]

    def links(self) -> frozenset[NodeId]:
        return self._links if self._contacts is None else self._contacts.links()

    def directory_count(self) -> int:
        """
        Nodes of other cells held in the join directory.
        """
        return sum(len(bucket) for bucket in self._directory.values())

    def link_address(self, node_id: NodeId) -> str | None:
        """
        The address advertised by a contact, if it is one and told us.
        """
        return None if self._contacts is None else self._contacts.address_of(node_id)

    def rumor_lifetime(self) -> float:
        """
        How long, at most, a record keeps spreading at the current size:
        each node rebroadcasts it for `retransmit_mult * ceil(log2(n + 1))`
        periods, and the last node learns it about that long after the first.
        """
        return 2 * self._retransmits() * self.period

    # ==================================================
    # Events
    # ==================================================

    def handle(self, event: Event, now: float) -> list[Action]:
        actions = self._dispatch(event)
        actions += self._timers
        self._timers = []
        if self._changed:
            actions.append(
                Send(self.ctx.node_id, MembershipChanged(tuple(self._changed)))
            )
            self._changed = []
        return actions

    def _dispatch(self, event: Event) -> list[Action]:
        match event:
            case Boot():
                self._enqueue(self.ctx.node_id)
                actions: list[Action] = [SetTimer(("tick",), self.period)]
                return actions + (self._join() if not self._joined else [])
            case Leave():
                return self._leave()
            case TimerFired(("tick",)):
                return self._on_tick()
            case TimerFired(("ping-timeout", seq)):
                return self._ping_timed_out(seq)
            case TimerFired(("suspect", node_id)):
                return self._suspicion_expired(node_id)
            case TimerFired(("join",)):
                return self._join() if not self._joined else []
            case TimerFired(("forget", node_id)):
                self._forget_record(node_id)
                return []
            case Received(sender, Ping(seq, updates)):
                self._merge(updates)
                if not self._in_scope(sender):
                    # A contact in another cell probing us: nothing we
                    # piggyback would mean anything to it, and sending it
                    # would use up the retransmissions our own cell needs.
                    return [Send(sender, Ack(seq, self.ctx.node_id))]
                return [self._send(sender, Ack(seq, self.ctx.node_id))]
            case Received(sender, PingReq(seq, target, updates)):
                self._merge(updates)
                relay_seq = self._new_seq()
                self._relays[relay_seq] = _Relay(sender, seq, target, self._tick)
                return [self._send(target, Ping(relay_seq))]
            case Received(_, Ack(seq, target, updates)):
                link = self._link_probes.pop(seq, None)
                if link is not None and self._contacts is not None:
                    if link[0] == target:
                        self._contacts.acked(target)
                    return []
                self._merge(updates)
                return self._acked(seq, target)
            case Received(sender, ContactRequest(cell, dead)):
                return self._serve_contacts(sender, cell, dead)
            case Received(_, ContactReply(cell, members)):
                return self._adopt_contacts(cell, members)
            case Received(sender, Join(member)):
                if not self._in_scope(member.node_id):
                    return self._redirect(sender, member)
                self._merge((member,))
                return [Send(sender, JoinReply(tuple(self._members.values())))]
            case Received(_, JoinRedirect(cell, members)):
                return self._redirected(cell, members)
            case Received(_, JoinReply(members)):
                self._merge(members)
                if self._joined:
                    return []
                self._joined = True
                return [CancelTimer(("join",))]
        return []

    # ==================================================
    # Probing
    # ==================================================

    def _on_tick(self) -> list[Action]:
        actions: list[Action] = [SetTimer(("tick",), self.period)]
        self._tick += 1
        # The previous period's probe failed: suspect its target.
        probe = self._probe
        if probe is not None and not probe.acked:
            member = self._members.get(probe.target)
            if member is not None and member.state is MemberState.ALIVE:
                self._set(replace(member, state=MemberState.SUSPECT))
        self._probe = None
        self._relays = {
            s: r for s, r in self._relays.items() if r.tick >= self._tick - 1
        }

        target = self._next_target()
        if target is not None:
            seq = self._new_seq()
            self._probe = _Probe(target, seq)
            actions.append(self._send(target, Ping(seq)))
            actions.append(SetTimer(("ping-timeout", seq), self.ping_timeout))
        if self._tick % self.dead_probe_every == 0:
            dead = sorted(
                node
                for node, member in self._members.items()
                if member.state is MemberState.DEAD
            )
            if dead:
                # Its ack needs no tracking: if the node is alive, the
                # refutation it piggybacks brings it back.
                node = self._rng.choice(dead)
                actions.append(self._send(node, Ping(self._new_seq())))
        return actions + self._maintain_contacts()

    # ==================================================
    # Contacts in other cells
    # ==================================================

    def _maintain_contacts(self) -> list[Action]:
        """
        Once a tick: count unanswered probes as misses, probe the next
        contact every `link_probe_every` ticks, and ask for more contacts in
        any linked cell that is short of them.
        """
        table = self._contacts
        if table is None:
            return []
        for seq, (node, sent) in sorted(self._link_probes.items()):
            if sent < self._tick:
                del self._link_probes[seq]
                table.missed(node)
        actions: list[Action] = []
        if self._tick % self.link_probe_every == 0:
            node = table.probe_next()
            if node is not None:
                actions.append(self._probe_link(node))
        for cell in table.due(self._tick):
            actions += self._ask_for_contacts(cell)
        return actions

    def _probe_link(self, node: NodeId) -> Send:
        seq = self._new_seq()
        self._link_probes[seq] = (node, self._tick)
        return Send(node, Ping(seq))

    def _ask_for_contacts(self, cell: int) -> list[Action]:
        """
        Ask someone for nodes in `cell`: a contact there, an entry point, or
        a cell-mate (who holds contacts for the same cells), a different one
        each time we ask.
        """
        table = self._contacts
        assert table is not None
        attempt = table.asked(cell, self._tick)
        mates = sorted(self.live() - {self.ctx.node_id})
        sources = [m.node_id for m in table.known(cell)] + list(self.entry_points)
        if mates:
            sources.append(self._rng.choice(mates))
        sources = list(dict.fromkeys(sources))
        if not sources:
            return []
        return [Send(sources[(attempt - 1) % len(sources)], ContactRequest(cell, table.take_dead(cell)))]

    def _serve_contacts(
        self, sender: NodeId, cell: int, dead: tuple[NodeId, ...]
    ) -> list[Action]:
        """
        Name a few live nodes of `cell`: our own cell's members, or for
        another cell, the directory and our live contacts there.
        """
        if self.cell_of is None:
            return []
        for node_id in dead:
            self._directory.get(cell, {}).pop(node_id, None)
        pool: dict[NodeId, Member] = {}
        if cell == self.cell_of(self.ctx.node_id):
            pool = {n: m for n, m in self._members.items() if m.live}
        else:
            pool.update(self._directory.get(cell, {}))
            if self._contacts is not None:
                pool.update({m.node_id: m for m in self._contacts.known(cell)})
        pool.pop(sender, None)
        chosen = self._rng.sample(sorted(pool), min(self.redirect_size, len(pool)))
        return [Send(sender, ContactReply(cell, tuple(pool[n] for n in chosen)))]

    def _adopt_contacts(self, cell: int, members: tuple[Member, ...]) -> list[Action]:
        if self._contacts is None:
            return []
        return [self._probe_link(n) for n in self._contacts.adopt(cell, members)]

    def _next_target(self) -> NodeId | None:
        """
        The next live member in a round-robin over a shuffled list.
        """
        for _ in range(2):
            while self._next < len(self._order):
                node = self._order[self._next]
                self._next += 1
                member = self._members.get(node)
                if member is not None and member.live and node != self.ctx.node_id:
                    return node
            self._order = sorted(
                node
                for node, member in self._members.items()
                if member.live and node != self.ctx.node_id
            )
            self._rng.shuffle(self._order)
            self._next = 0
            if not self._order:
                return None
        return None

    def _ping_timed_out(self, seq: str) -> list[Action]:
        probe = self._probe
        if probe is None or probe.seq != seq or probe.acked:
            return []
        helpers = sorted(
            node for node in self.live() if node not in (self.ctx.node_id, probe.target)
        )
        chosen = self._rng.sample(helpers, min(self.indirect_probes, len(helpers)))
        return [self._send(helper, PingReq(seq, probe.target)) for helper in chosen]

    def _acked(self, seq: str, target: NodeId) -> list[Action]:
        relay = self._relays.pop(seq, None)
        if relay is not None:
            if relay.target != target:
                return []
            return [self._send(relay.requester, Ack(relay.seq, target))]
        if (
            self._probe is not None
            and self._probe.seq == seq
            and self._probe.target == target
        ):
            self._probe.acked = True
            return [CancelTimer(("ping-timeout", seq))]
        return []  # late, or from a dead member (its refutation is in the updates)

    def _suspicion_expired(self, node_id: NodeId) -> list[Action]:
        key = self._suspected.pop(node_id, None)
        member = self._members.get(node_id)
        if key is None or member is None or member.key() != key:
            return []
        self._set(replace(member, state=MemberState.DEAD))
        return []

    # ==================================================
    # Joining and leaving
    # ==================================================

    def _join(self) -> list[Action]:
        me = self._members[self.ctx.node_id]
        actions: list[Action] = [Send(node, Join(me)) for node in self.introducers]
        actions.append(SetTimer(("join",), self.join_retry))
        return actions

    def _remember(self, cell: int, member: Member) -> None:
        """
        Note a member of another cell in the directory, newest last,
        keeping at most `directory_size` per cell.
        """
        bucket = self._directory.setdefault(cell, {})
        bucket.pop(member.node_id, None)
        bucket[member.node_id] = member
        while len(bucket) > self.directory_size:
            del bucket[next(iter(bucket))]

    def _redirect(self, sender: NodeId, member: Member) -> list[Action]:
        """
        A node from another cell asks to join. Remember it, and point it at
        a few nodes of its own cell: from the directory, or this node's
        links into that cell. A different few each time, so a joiner whose
        first picks are down finds a live one on a retry.
        """
        if self.cell_of is None:
            return []
        cell = self.cell_of(member.node_id)
        known = {
            node_id: entry
            for node_id, entry in self._directory.get(cell, {}).items()
            if node_id != member.node_id
        }
        for node_id in sorted(self._links):
            if self.cell_of(node_id) == cell and node_id != member.node_id:
                known.setdefault(node_id, Member(node_id, boot=0))
        self._remember(cell, member)
        chosen = self._rng.sample(sorted(known), min(self.redirect_size, len(known)))
        return [Send(sender, JoinRedirect(cell, tuple(known[node_id] for node_id in chosen)))]

    def _redirected(self, cell: int, members: tuple[Member, ...]) -> list[Action]:
        """
        An introducer outside our cell named nodes of ours to join through.
        None named: we are probably the first node in our cell. A redirect
        is acted on even once joined, so two nodes that each found the cell
        empty can still meet.
        """
        me = self._members[self.ctx.node_id]
        if self.cell_of is None or cell != self.cell_of(self.ctx.node_id):
            return []
        fresh = [m for m in members if m.node_id not in self._members]
        self._merge(fresh)
        actions: list[Action] = [Send(m.node_id, Join(me)) for m in fresh]
        if not members and not self._joined:
            self._joined = True
            actions.append(CancelTimer(("join",)))
        return actions

    def _leave(self) -> list[Action]:
        me = self._members[self.ctx.node_id]
        if me.state is MemberState.LEFT:
            return []
        self._set(replace(me, state=MemberState.LEFT))
        actions: list[Action] = []
        peers = sorted(node for node in self.live() if node != self.ctx.node_id)
        for peer in self._rng.sample(
            peers, min(max(self.indirect_probes, 1), len(peers))
        ):
            actions.append(self._send(peer, Ping(self._new_seq())))
        return actions

    # ==================================================
    # Records
    # ==================================================

    def _in_scope(self, node_id: NodeId) -> bool:
        return self.scope is None or node_id == self.ctx.node_id or self.scope(node_id)

    def _merge(self, updates: Iterable[Member]) -> None:
        for update in updates:
            if update.node_id == self.ctx.node_id:
                self._about_me(update)
                continue
            if not self._in_scope(update.node_id):
                continue
            old = self._members.get(update.node_id)
            if old is not None and update.key() <= old.key():
                continue
            if old is not None and update.address is None and old.address is not None:
                update = replace(update, address=old.address)
            self._set(update)

    def _about_me(self, update: Member) -> None:
        me = self._members[self.ctx.node_id]
        if update.boot != me.boot or update.state is MemberState.ALIVE:
            return  # about an earlier life, or nothing to refute
        if me.state is MemberState.LEFT or update.key() <= me.key():
            return
        self._set(replace(me, refute=max(me.refute, update.refute) + 1))

    def _set(self, member: Member) -> None:
        """
        Store a newer record, spread it, and report it to the scheduler.
        """
        node_id = member.node_id
        self._members[node_id] = member
        self._version += 1
        self._enqueue(node_id)
        self._changed.append(member)
        if member.state is MemberState.SUSPECT:
            self._suspected[node_id] = member.key()
            self._timers.append(SetTimer(("suspect", node_id), self.suspicion_timeout))
        elif node_id in self._suspected:
            del self._suspected[node_id]
            self._timers.append(CancelTimer(("suspect", node_id)))
        if member.live or node_id == self.ctx.node_id:
            if self._forget.pop(node_id, None) is not None:
                self._timers.append(CancelTimer(("forget", node_id)))
        else:
            self._forget[node_id] = member.key()
            # The cluster may have grown since dead_ttl was checked.
            ttl = self.rumor_lifetime()
            if member.state is MemberState.DEAD:
                ttl = max(ttl, self.dead_ttl)
            self._timers.append(SetTimer(("forget", node_id), ttl))

    def _forget_record(self, node_id: NodeId) -> None:
        """
        Drop a dead or departed record that has outlived its rumors. Live
        membership is unchanged, so the scheduler is not told.
        """
        key = self._forget.pop(node_id, None)
        member = self._members.get(node_id)
        if key is None or member is None or member.key() != key:
            return
        del self._members[node_id]
        self._broadcasts.pop(node_id, None)
        self._version += 1

    def _retransmits(self) -> int:
        count = sum(1 for member in self._members.values() if member.live)
        return self.retransmit_mult * max(1, math.ceil(math.log2(count + 1)))

    def _enqueue(self, node_id: NodeId) -> None:
        self._broadcasts[node_id] = self._retransmits()

    def _send(self, to: NodeId, msg: Ping | PingReq | Ack) -> Send:
        return Send(to, replace(msg, updates=self._piggyback(to)))

    def _piggyback(self, to: NodeId) -> tuple[Member, ...]:
        """
        Updates for one message: the least-sent first, plus our record of
        the receiver if we hold it as anything but alive.
        """
        chosen: list[Member] = []
        about_receiver = self._members.get(to)
        if about_receiver is not None and about_receiver.state is not MemberState.ALIVE:
            chosen.append(about_receiver)
        pending = sorted(self._broadcasts.items(), key=lambda item: (-item[1], item[0]))
        for node_id, _ in pending:
            if len(chosen) >= self.piggyback_limit:
                break
            if node_id == to and about_receiver in chosen:
                continue
            chosen.append(self._members[node_id])
            self._broadcasts[node_id] -= 1
            if self._broadcasts[node_id] <= 0:
                del self._broadcasts[node_id]
        return tuple(chosen)

    def _new_seq(self) -> str:
        self._next_seq += 1
        return f"{self.ctx.node_id}:{self.ctx.incarnation}:{self._next_seq}"

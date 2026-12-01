"""
Membership for the centralized design: a registry at the coordinator.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import ClassVar

from torchsched.node import NodeContext
from torchsched.types.actions import Action, CancelTimer, Send, SetTimer
from torchsched.types.events import Boot, Event, Leave, Received, TimerFired
from torchsched.types.messages import (
    Alive,
    Join,
    JoinReply,
    MembershipChanged,
    ReportStatus,
)
from torchsched.types.models import Member, MemberState, NodeId


class CoordinatorMembership:
    """
    Only the coordinator needs to know the cluster, so workers simply
    register with it. There is no gossip.

    A worker sends `Join` on boot, every `join_retry` seconds until the
    coordinator replies, then renews its lease with `Alive` every
    `renew_every` seconds, idle or not. On `Leave` it sends `Alive` with
    its state set to `left`.

    The coordinator declares a worker `dead` when its lease (`lease`
    seconds) runs out, which interrupts the worker's jobs through
    `MembershipChanged`. The lease plays the role of job heartbeats, for
    every worker rather than only busy ones: an idle worker that dies must
    also leave the coordinator's view, or it keeps receiving placements.

    The coordinator answers a `Join`, and an `Alive` from a node it does
    not hold as alive (it restarted, or it thought the node dead), with
    `JoinReply`. A worker asks its dissemination to report its status
    again (`ReportStatus`) when it gets one and on every renewal, so lost
    status reports, or a restarted coordinator, never leave a worker
    invisible for longer than `renew_every`.

    The coordinator forgets a departed worker as soon as it has told the
    scheduler, and a dead one after `dead_ttl` seconds. There is no gossip,
    so the only stale news is a delayed `Alive`, and a worker it wrongly
    registers again is marked dead when its lease runs out. A worker that
    returns simply registers again.

    TODO: coordinator failover.
    """

    name: ClassVar[str] = "membership"
    accepts: ClassVar[frozenset[type]] = frozenset({Join, JoinReply, Alive})

    def __init__(
        self,
        ctx: NodeContext,
        *,
        coordinator: NodeId,
        lease: float = 3.0,
        renew_every: float = 1.0,
        join_retry: float = 1.0,
        dead_ttl: float = 300.0,
    ):
        if not 0 < renew_every < lease:
            raise ValueError("renew_every must be positive and shorter than lease")
        if join_retry <= 0 or dead_ttl <= 0:
            raise ValueError("join_retry and dead_ttl must be positive")
        self.ctx = ctx
        self.coordinator = coordinator
        self.lease = lease
        self.renew_every = renew_every
        self.join_retry = join_retry
        self.dead_ttl = dead_ttl
        me = Member(ctx.node_id, boot=ctx.incarnation, address=ctx.address)
        self._members: dict[NodeId, Member] = {ctx.node_id: me}
        if not self.is_coordinator:
            self._members[coordinator] = Member(coordinator, boot=0)
        self._version = 0
        self._joined = False
        self._leaving = False

    @property
    def is_coordinator(self) -> bool:
        return self.ctx.node_id == self.coordinator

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
        return self.live() - {self.ctx.node_id}

    def links(self) -> frozenset[NodeId]:
        return frozenset()

    # ==================================================
    # Events
    # ==================================================

    def handle(self, event: Event, now: float) -> list[Action]:
        if self.is_coordinator:
            return self._coordinator(event)
        return self._worker(event)

    def _worker(self, event: Event) -> list[Action]:
        me = self._members[self.ctx.node_id]
        match event:
            case Boot() | TimerFired(("join",)) if not self._joined:
                return [Send(self.coordinator, Join(me)), SetTimer(("join",), self.join_retry)]
            case Received(_, JoinReply(_)):
                actions: list[Action] = [Send(self.ctx.node_id, ReportStatus())]
                if not self._joined and not self._leaving:
                    self._joined = True
                    actions += [CancelTimer(("join",)), SetTimer(("renew",), self.renew_every)]
                return actions
            case TimerFired(("renew",)) if not self._leaving:
                return [
                    Send(self.coordinator, Alive(me)),
                    Send(self.ctx.node_id, ReportStatus()),
                    SetTimer(("renew",), self.renew_every),
                ]
            case Leave() if not self._leaving:
                self._leaving = True
                left = replace(me, state=MemberState.LEFT)
                self._members[self.ctx.node_id] = left
                self._version += 1
                return [
                    Send(self.coordinator, Alive(left)),
                    CancelTimer(("renew",)),
                    CancelTimer(("join",)),
                ]
        return []

    def _coordinator(self, event: Event) -> list[Action]:
        match event:
            case Received(sender, Join(member)) if member.node_id == sender:
                return [*self._register(member), self._reply(sender)]
            case Received(sender, Alive(member)) if member.node_id == sender:
                old = self._members.get(sender)
                if member.state is MemberState.LEFT:
                    if old is not None and old.boot > member.boot:
                        return []  # about an earlier life
                    return [CancelTimer(("lease", sender)), *self._change(member)]
                actions = self._register(member)
                if old is None or not old.live or member.boot > old.boot:
                    actions.append(self._reply(sender))
                return actions
            case TimerFired(("lease", node_id)):
                member = self._members.get(node_id)
                if member is None or not member.live:
                    return []
                return self._change(replace(member, state=MemberState.DEAD))
            case TimerFired(("forget", node_id)):
                member = self._members.get(node_id)
                if member is not None and member.state is MemberState.DEAD:
                    del self._members[node_id]
                    self._version += 1
        return []

    def _register(self, member: Member) -> list[Action]:
        """
        Record that `member` is alive and (re)start its lease.
        """
        old = self._members.get(member.node_id)
        actions: list[Action] = [SetTimer(("lease", member.node_id), self.lease)]
        if old is not None and old.boot > member.boot:
            return []  # a delayed message from before a restart
        if old is None or member.boot > old.boot:
            return actions + self._change(replace(member, state=MemberState.ALIVE))
        if not old.live:
            # The registry is the only view, so it can simply take a node
            # it wrongly thought dead back, at a higher refute number.
            back = replace(old, refute=old.refute + 1, state=MemberState.ALIVE)
            return actions + self._change(back)
        return actions

    def _change(self, member: Member) -> list[Action]:
        node_id = member.node_id
        self._members[node_id] = member
        self._version += 1
        actions: list[Action] = [Send(self.ctx.node_id, MembershipChanged((member,)))]
        match member.state:
            case MemberState.LEFT:
                del self._members[node_id]
                actions.append(CancelTimer(("forget", node_id)))
            case MemberState.DEAD:
                actions.append(SetTimer(("forget", node_id), self.dead_ttl))
            case _:
                actions.append(CancelTimer(("forget", node_id)))
        return actions

    def _reply(self, to: NodeId) -> Send:
        return Send(to, JoinReply((self._members[self.ctx.node_id],)))

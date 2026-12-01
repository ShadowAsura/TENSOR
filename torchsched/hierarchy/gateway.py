"""Local gateway election and an independent SWIM overlay for gateways."""

from __future__ import annotations

from typing import ClassVar

from torchsched.codec import decode, encode
from torchsched.membership.swim import SwimMembership
from torchsched.node import NodeContext
from torchsched.topology import FullMesh
from torchsched.types.actions import Action, CancelTimer, Send, SetTimer
from torchsched.types.events import Boot, Event, GatewayDirectory, Leave, Received, TimerFired
from torchsched.types.messages import (
    ClusterOffer, ClusterOfferAck, ClusterTransfer, ClusterTransferAck,
    GatewayEnvelope, GatewayHint, Join, MembershipChanged,
)
from torchsched.types.models import GatewayRecord, Member, NodeId


class GatewayMembership:
    """Elect the smallest live local node and track gateways with SWIM.

    Election is based on the local failure detector, so concurrent gateways
    are possible while membership views differ. Each promotion gets a new
    overlay incarnation, allowing it to supersede an earlier graceful exit.
    Directory entries only bootstrap discovery; SWIM determines liveness.
    """

    name: ClassVar[str] = "gateway"
    accepts: ClassVar[frozenset[type]] = frozenset({
        GatewayEnvelope, GatewayHint, GatewayDirectory, ClusterOffer, ClusterTransferAck,
    })

    def __init__(self, ctx: NodeContext, cluster_id: str, *, election_interval: float = 0.25,
                 swim_options: dict | None = None):
        if election_interval <= 0:
            raise ValueError("election_interval must be positive")
        if not cluster_id or not ctx.address:
            raise ValueError("gateway needs a cluster id and advertised address")
        self.ctx = ctx
        self.cluster_id = cluster_id
        self.election_interval = election_interval
        self.swim_options = dict(swim_options or {})
        self.generation = 0
        self.active = False
        self._stopping = False
        self._swim: SwimMembership | None = None
        self._addresses: dict[NodeId, str] = {}
        self._clusters: dict[NodeId, str] = {}
        self._timers: set[tuple[str, ...]] = set()
        self._hints: tuple[GatewayRecord, ...] = ()
        # Pending relays retain no job ownership. Completed relays are kept
        # briefly so a lost local acknowledgement cannot redirect a retry.
        self._relays: dict[str, tuple[NodeId, NodeId, ClusterOffer]] = {}
        self._relayed: dict[str, tuple[NodeId, ClusterOffer]] = {}
        self._route_cursor = 0

    def remember_peer(self, node_id: NodeId, cluster_id: str, address: str) -> None:
        self._addresses[node_id] = address
        self._clusters[node_id] = cluster_id

    def address_of(self, node_id: NodeId) -> str | None:
        if self._swim is not None:
            member = self._swim.view().get(node_id)
            if member is not None and member.address:
                return member.address
        return self._addresses.get(node_id)

    def view(self) -> dict[str, tuple[Member, ...]]:
        """Live gateway records grouped by cluster, including this cluster."""
        if self._swim is None:
            return {}
        grouped: dict[str, list[Member]] = {self.cluster_id: []}
        for node_id, member in self._swim.view().items():
            cluster = self.cluster_id if node_id == self.ctx.node_id else self._clusters.get(node_id)
            if cluster is not None and member.live:
                grouped.setdefault(cluster, []).append(member)
        return {cluster: tuple(sorted(members, key=lambda member: member.node_id))
                for cluster, members in sorted(grouped.items())}

    def handle(self, event: Event, now: float) -> list[Action]:
        if isinstance(event, Boot):
            return [*self._elect(now), SetTimer(("election",), self.election_interval)]
        if isinstance(event, Leave):
            self._stopping = True
            return [CancelTimer(("election",)), *self._demote(now)]
        if isinstance(event, TimerFired):
            if event.key == ("election",):
                return [*self._elect(now), SetTimer(("election",), self.election_interval)]
            if event.key == ("cleanup", str(self.generation)) and not self.active:
                self._addresses.clear()
                self._clusters.clear()
                return []
            if len(event.key) == 2 and event.key[0] == "relay-expire":
                self._relays.pop(event.key[1], None)
                return []
            if len(event.key) == 2 and event.key[0] == "relay-done":
                self._relayed.pop(event.key[1], None)
                return []
            if len(event.key) >= 3 and event.key[:2] == ("swim", str(self.generation)) and self._swim:
                self._timers.discard(event.key)
                return self._wrap(self._swim.handle(TimerFired(event.key[2:]), now))
            return []
        if isinstance(event, GatewayDirectory):
            return self._discover(event.records)
        if isinstance(event, Received) and isinstance(event.msg, ClusterOffer):
            return self._offer(event.sender, event.msg)
        if isinstance(event, Received) and isinstance(event.msg, ClusterTransferAck):
            return self._transfer_acked(event.sender, event.msg)
        if isinstance(event, Received) and isinstance(event.msg, GatewayHint):
            if event.sender in self.ctx.live():
                self._hints = tuple(record for record in event.msg.records
                                    if record.cluster_id != self.cluster_id)[:3]
            return []
        if isinstance(event, Received) and isinstance(event.msg, GatewayEnvelope) and self._swim:
            if event.msg.cluster_id == self.cluster_id:
                return []
            try:
                message = decode(event.msg.payload.encode())
            except ValueError:
                return []
            if type(message) not in self._swim.accepts:
                return []
            self._addresses[event.sender] = event.msg.address
            self._clusters[event.sender] = event.msg.cluster_id
            return self._wrap(self._swim.handle(Received(event.sender, message), now))
        return []

    def _offer(self, sender: NodeId, offer: ClusterOffer) -> list[Action]:
        completed = self._relayed.get(offer.handoff_id)
        if completed is not None:
            if completed == (sender, offer):
                return [Send(sender, ClusterOfferAck(offer.job.job_id, offer.handoff_id, True))]
            return []
        pending = self._relays.get(offer.handoff_id)
        if pending is not None:
            origin, target, original = pending
            if origin != sender or original != offer or not self.active:
                return []
            assert self.ctx.address is not None
            return [Send(target, ClusterTransfer(offer.job, offer.handoff_id,
                                                 offer.visited_clusters, self.ctx.address))]
        valid = (self.active and sender in self.ctx.live() and offer.visited_clusters and
                 offer.visited_clusters[-1] == self.cluster_id and
                 len(set(offer.visited_clusters)) == len(offer.visited_clusters) and
                 len(offer.visited_clusters) < self.ctx.max_cluster_visits)
        choices = [(cluster, member.node_id) for cluster, members in self.view().items()
                   if cluster not in offer.visited_clusters for member in members]
        if not valid or not choices:
            return [Send(sender, ClusterOfferAck(offer.job.job_id, offer.handoff_id, False))]
        clusters = sorted({cluster for cluster, _ in choices})
        selected = clusters[self._route_cursor % len(clusters)]
        self._route_cursor += 1
        target = min(node_id for cluster, node_id in choices if cluster == selected)
        self._relays[offer.handoff_id] = (sender, target, offer)
        assert self.ctx.address is not None
        return [Send(target, ClusterTransfer(offer.job, offer.handoff_id, offer.visited_clusters,
                                             self.ctx.address)),
                SetTimer(("relay-expire", offer.handoff_id), 30.0)]

    def _transfer_acked(self, sender: NodeId, ack: ClusterTransferAck) -> list[Action]:
        pending = self._relays.get(ack.handoff_id)
        if pending is None:
            return []
        origin, target, offer = pending
        if sender != target or ack.job_id != offer.job.job_id:
            return []
        del self._relays[ack.handoff_id]
        actions: list[Action] = [CancelTimer(("relay-expire", ack.handoff_id))]
        if ack.accepted:
            self._relayed[ack.handoff_id] = (origin, offer)
            actions.append(SetTimer(("relay-done", ack.handoff_id), 60.0))
        actions.append(Send(origin, ClusterOfferAck(ack.job_id, ack.handoff_id, ack.accepted)))
        return actions

    def _elect(self, now: float) -> list[Action]:
        live = self.ctx.live() | {self.ctx.node_id}
        elected = not self._stopping and self.ctx.node_id == min(live)
        if elected and not self.active:
            self.generation += 1
            # A new role incarnation outranks this node's previous promotion,
            # while a process restart outranks all promotions of the old one.
            boot = self.ctx.incarnation * (1 << 32) + self.generation
            overlay_ctx = NodeContext(self.ctx.spec, boot, self.generation, self.ctx.address)
            self._swim = SwimMembership(overlay_ctx, topology=FullMesh(), **self.swim_options)
            self.active = True
            return [*self._wrap(self._swim.handle(Boot(), now)), *self._discover(self._hints)]
        if not elected and self.active:
            return self._demote(now)
        return []

    def _demote(self, now: float) -> list[Action]:
        if self._swim is None:
            return []
        actions = self._wrap(self._swim.handle(Leave(), now))
        actions.extend(CancelTimer(key) for key in self._timers)
        self._timers.clear()
        self._swim = None
        self.active = False
        # Let the runtime send the SWIM leave before discarding remote state.
        return [*actions, SetTimer(("cleanup", str(self.generation)), 1.0)]

    def _discover(self, records: tuple[GatewayRecord, ...]) -> list[Action]:
        if self._swim is None:
            return []
        hints_by_cluster: dict[str, GatewayRecord] = {}
        for record in records:
            if record.cluster_id != self.cluster_id:
                hints_by_cluster.setdefault(record.cluster_id, record)
        hints = tuple(hints_by_cluster[cluster] for cluster in sorted(hints_by_cluster)[:3])
        if hints:
            self._hints = hints
        actions: list[Action] = []
        for record in records:
            if record.node_id == self.ctx.node_id or record.cluster_id == self.cluster_id:
                continue
            self._addresses[record.node_id] = record.address
            self._clusters[record.node_id] = record.cluster_id
            known = self._swim.view().get(record.node_id)
            if known is None or not known.live:
                me = self._swim.view()[self.ctx.node_id]
                actions += self._wrap([Send(record.node_id, Join(me))])
        # Keep entries that SWIM still needs for failure detection and healing.
        keep = set(self._swim.view()) | {record.node_id for record in records}
        self._addresses = {node: address for node, address in self._addresses.items() if node in keep}
        self._clusters = {node: cluster for node, cluster in self._clusters.items() if node in keep}
        if self._hints:
            actions.extend(Send(node, GatewayHint(self._hints)) for node in sorted(self.ctx.live())
                           if node != self.ctx.node_id)
        return actions

    def _wrap(self, actions: list[Action]) -> list[Action]:
        out: list[Action] = []
        for action in actions:
            if isinstance(action, Send):
                if isinstance(action.msg, MembershipChanged) and action.to == self.ctx.node_id:
                    continue
                assert self.ctx.address is not None
                out.append(Send(action.to, GatewayEnvelope(self.cluster_id, self.ctx.address,
                                                          encode(action.msg).decode())))
            elif isinstance(action, (SetTimer, CancelTimer)):
                key = ("swim", str(self.generation), *action.key)
                if isinstance(action, SetTimer):
                    self._timers.add(key)
                    out.append(SetTimer(key, action.delay))
                else:
                    self._timers.discard(key)
                    out.append(CancelTimer(key))
            else:
                out.append(action)
        return out

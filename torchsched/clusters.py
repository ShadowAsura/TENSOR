"""
Builders that assemble nodes into a cluster for one scheduling design.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

from torchsched import topology
from torchsched.beehive import BeehiveScheduler
from torchsched.codec import from_data
from torchsched.dissemination.centralized import CentralizedDissemination
from torchsched.dissemination.gossip import GossipDissemination
from torchsched.dissemination.periodic import PeriodicDissemination
from torchsched.dissemination.sampling import SamplingDissemination
from torchsched.forwarding.cells import DEFAULT_CELL_HOPS, ring_in_cells
from torchsched.forwarding.ring import RingForwarding
from torchsched.interfaces.component import DisseminationRole, MembershipRole
from torchsched.interfaces.policies import (
    ForwardingPolicy,
    PlacementPolicy,
    TopologyPolicy,
)
from torchsched.membership.coordinator import CoordinatorMembership
from torchsched.membership.static import StaticMembership
from torchsched.membership.swim import SwimMembership
from torchsched.node import Node, NodeContext
from torchsched.placement.first_fit import FirstFit
from torchsched.scheduler import Scheduler
from torchsched.topology import cell_groups, cell_links, cell_of, node_contacts
from torchsched.types.models import GpuGroup, NodeId, NodeSpec
from torchsched.worker import Worker

MembershipFactory = Callable[[NodeContext], MembershipRole]


def centralized(
    workers: Sequence[NodeSpec],
    *,
    placement: PlacementPolicy,
    coordinator: NodeId = "coordinator",
    seed: int = 0,
    lease_seconds: float = 30.0,
    membership: str = "static",
    member_lease: float = 3.0,
    renew_every: float = 1.0,
    member_dead_ttl: float = 300.0,
    addresses: Mapping[NodeId, str] | None = None,
) -> list[Node]:
    """
    One coordinator without GPUs schedules every job; workers report to it.

    Submit all jobs to `coordinator`. The coordinator is last in the list,
    so with a deterministic runtime the workers boot (and report) first.

    `membership="static"` fixes the workers, and job heartbeats detect
    crashes. `membership="registry"` uses `CoordinatorMembership`: workers
    register with the coordinator and renew a `member_lease` every
    `renew_every` seconds, which replaces job heartbeats, and new workers
    can join (see `centralized_worker`). The coordinator forgets a dead
    worker after `member_dead_ttl` seconds.
    """
    if any(spec.node_id == coordinator for spec in workers):
        raise ValueError(f"worker id {coordinator!r} collides with the coordinator")
    if membership not in ("static", "registry"):
        raise ValueError(f"unknown centralized membership {membership!r}")
    registry = membership == "registry"
    everyone = frozenset({coordinator, *(spec.node_id for spec in workers)})
    known = dict(addresses or {})

    def member(ctx: NodeContext) -> MembershipRole:
        if registry:
            return CoordinatorMembership(
                ctx,
                coordinator=coordinator,
                lease=member_lease,
                renew_every=renew_every,
                dead_ttl=member_dead_ttl,
            )
        return StaticMembership(members=everyone)

    def coordinator_node(incarnation: int) -> Node:
        ctx = NodeContext(
            NodeSpec(coordinator), incarnation=incarnation, seed=seed,
            address=known.get(coordinator),
        )
        return Node(
            ctx,
            membership=member(ctx),
            dissemination=CentralizedDissemination(ctx, coordinator=coordinator),
            scheduler=Scheduler(
                ctx, placement=placement, heartbeat_timeout=None if registry else 3.0
            ),
        )

    build = centralized_worker(
        coordinator=coordinator,
        seed=seed,
        lease_seconds=lease_seconds,
        membership=member,
        heartbeats=not registry,
        addresses=known,
    )
    return [*(build(spec) for spec in workers), _restartable(coordinator_node)]


def centralized_worker(
    *,
    coordinator: NodeId,
    seed: int,
    lease_seconds: float,
    membership: MembershipFactory,
    heartbeats: bool,
    addresses: Mapping[NodeId, str] | None = None,
) -> Callable[[NodeSpec], Node]:
    """
    A function that builds one restartable centralized worker from its
    spec, for example to add a worker partway through a simulation.
    """
    known = dict(addresses or {})

    def worker(spec: NodeSpec, incarnation: int) -> Node:
        ctx = NodeContext(
            spec, incarnation=incarnation, seed=seed, address=known.get(spec.node_id)
        )
        return Node(
            ctx,
            worker=Worker(
                ctx,
                lease_seconds=lease_seconds,
                heartbeat_interval=1.0 if heartbeats else None,
            ),
            membership=membership(ctx),
            dissemination=CentralizedDissemination(ctx, coordinator=coordinator),
        )

    return lambda spec: _restartable(partial(worker, spec))


def registry(
    *, coordinator: NodeId = "coordinator", lease: float = 3.0, renew_every: float = 1.0
) -> MembershipFactory:
    """
    A factory for `CoordinatorMembership`, for `centralized_worker`.
    """
    return lambda ctx: CoordinatorMembership(
        ctx, coordinator=coordinator, lease=lease, renew_every=renew_every
    )


def gossip(
    workers: Sequence[NodeSpec],
    *,
    neighborhoods: Mapping[NodeId, frozenset[NodeId]] | None = None,
    members: Mapping[NodeId, frozenset[NodeId]] | None = None,
    links: Mapping[NodeId, frozenset[NodeId]] | None = None,
    membership: MembershipFactory | None = None,
    addresses: Mapping[NodeId, str] | None = None,
    placement: PlacementPolicy,
    forwarding: ForwardingPolicy | None,
    interval: float,
    max_staleness: float,
    retry_interval: float,
    seed: int = 0,
    lease_seconds: float = 30.0,
) -> list[Node]:
    """
    Every node runs a worker and a scheduler and gossips with its neighbors.

    `neighborhoods` maps each node to its neighbors, for example from
    `topology.ring_with_shortcuts` or `topology.full_mesh`. Jobs may be
    submitted to any node, which places them using its own view.

    A job that no node in a scheduler's view has room for is handed to the
    next scheduler chosen by `forwarding`, for example
    `forwarding.ring.RingForwarding`. With `forwarding=None`, a job stays
    at the node it was submitted to, so a job that nothing in that node's
    neighborhood can run waits forever.
    """
    return _peer_to_peer(
        workers,
        neighborhoods=neighborhoods,
        members=members,
        links=links,
        membership=membership,
        addresses=addresses,
        placement=placement,
        forwarding=forwarding,
        retry_interval=retry_interval,
        seed=seed,
        lease_seconds=lease_seconds,
        dissemination=lambda ctx: GossipDissemination(
            ctx, interval=interval, max_staleness=max_staleness
        ),
    )


def periodic(
    workers: Sequence[NodeSpec],
    *,
    neighborhoods: Mapping[NodeId, frozenset[NodeId]] | None = None,
    members: Mapping[NodeId, frozenset[NodeId]] | None = None,
    links: Mapping[NodeId, frozenset[NodeId]] | None = None,
    membership: MembershipFactory | None = None,
    addresses: Mapping[NodeId, str] | None = None,
    placement: PlacementPolicy,
    forwarding: ForwardingPolicy | None,
    interval: float,
    max_staleness: float,
    retry_interval: float,
    seed: int = 0,
    lease_seconds: float = 30.0,
) -> list[Node]:
    """
    Like `gossip`, but every `interval` seconds each node sends only its own
    status to every neighbor (Navigator-style bounded staleness).
    """
    return _peer_to_peer(
        workers,
        neighborhoods=neighborhoods,
        members=members,
        links=links,
        membership=membership,
        addresses=addresses,
        placement=placement,
        forwarding=forwarding,
        retry_interval=retry_interval,
        seed=seed,
        lease_seconds=lease_seconds,
        dissemination=lambda ctx: PeriodicDissemination(
            ctx, interval=interval, max_staleness=max_staleness
        ),
    )


def sampling(
    workers: Sequence[NodeSpec],
    *,
    neighborhoods: Mapping[NodeId, frozenset[NodeId]] | None = None,
    members: Mapping[NodeId, frozenset[NodeId]] | None = None,
    links: Mapping[NodeId, frozenset[NodeId]] | None = None,
    membership: MembershipFactory | None = None,
    addresses: Mapping[NodeId, str] | None = None,
    placement: PlacementPolicy,
    forwarding: ForwardingPolicy | None,
    sample_size: int,
    retry_interval: float,
    probe_timeout: float = 1.0,
    seed: int = 0,
    lease_seconds: float = 30.0,
) -> list[Node]:
    """
    Like `gossip`, but schedulers probe `sample_size - 1` random neighbors
    per placement round instead of keeping a view (Sparrow-style).
    """
    return _peer_to_peer(
        workers,
        neighborhoods=neighborhoods,
        members=members,
        links=links,
        membership=membership,
        addresses=addresses,
        placement=placement,
        forwarding=forwarding,
        retry_interval=retry_interval,
        seed=seed,
        lease_seconds=lease_seconds,
        dissemination=lambda ctx: SamplingDissemination(
            ctx, sample_size=sample_size, probe_timeout=probe_timeout
        ),
    )


def beehive(
    workers: Sequence[NodeSpec], *,
    neighborhoods: Mapping[NodeId, frozenset[NodeId]] | None = None,
    members: Mapping[NodeId, frozenset[NodeId]] | None = None,
    links: Mapping[NodeId, frozenset[NodeId]] | None = None,
    membership: MembershipFactory | None = None,
    addresses: Mapping[NodeId, str] | None = None,
    probe_count: int = 2,
    probe_timeout: float = 1.0,
    route_wait: float = 0.005,
    max_hops: int = 20,
    retry_interval: float = 0.25,
    seed: int = 0,
    lease_seconds: float = 30.0,
    cells: int | None = None,
    cell_hops: int | None = DEFAULT_CELL_HOPS["beehive"],
) -> list[Node]:
    """
    Build a local-first Beehive cluster with reservation-based probing.

    With `cells`, a job that fits nowhere is passed around its cell for
    `cell_hops` hops (`None`: until it has tried everyone) and then goes
    on to other cells through the nodes' links (`cell_of` uses `seed`).
    """
    return _peer_to_peer(
        workers, neighborhoods=neighborhoods, members=members, links=links, membership=membership,
        addresses=addresses,
        placement=FirstFit(), forwarding=None, retry_interval=retry_interval,
        seed=seed, lease_seconds=lease_seconds,
        dissemination=lambda ctx: SamplingDissemination(ctx, sample_size=1),
        scheduler_factory=lambda ctx, heartbeats: BeehiveScheduler(
            ctx, probe_count=probe_count, probe_timeout=probe_timeout,
            route_wait=route_wait, max_hops=max_hops, retry_interval=retry_interval,
            heartbeat_timeout=3.0 if heartbeats else None, cells=cells, cell_seed=seed,
            cell_hops=cell_hops),
    )


def _peer_to_peer(
    workers: Sequence[NodeSpec],
    *,
    neighborhoods: Mapping[NodeId, frozenset[NodeId]] | None,
    members: Mapping[NodeId, frozenset[NodeId]] | None,
    links: Mapping[NodeId, frozenset[NodeId]] | None,
    membership: MembershipFactory | None,
    addresses: Mapping[NodeId, str] | None,
    placement: PlacementPolicy,
    forwarding: ForwardingPolicy | None,
    retry_interval: float,
    seed: int,
    lease_seconds: float,
    dissemination: Callable[[NodeContext], DisseminationRole],
    scheduler_factory=None,
) -> list[Node]:
    """
    Every node runs a worker, a scheduler, and the given dissemination.

    Pass exactly one of `neighborhoods` (static membership with a fixed
    layout) or `membership` (a factory, for example `swim(...)`). With
    `neighborhoods`, `members` may map each node to the nodes it counts as
    live, itself included (for example its cell). By default that is every
    worker. `links` maps each node to its contacts in other neighborhoods.
    """
    if (neighborhoods is None) == (membership is None):
        raise ValueError("pass exactly one of neighborhoods and membership")
    if neighborhoods is not None:
        missing = {spec.node_id for spec in workers} - set(neighborhoods)
        if missing:
            raise ValueError(f"no neighborhood for {sorted(missing)}")
        layout = neighborhoods
        everyone = frozenset(spec.node_id for spec in workers)
        scopes, contacts = members or {}, links or {}

        def membership(ctx: NodeContext) -> MembershipRole:
            return StaticMembership(
                layout[ctx.node_id],
                members=scopes.get(ctx.node_id, everyone),
                links=contacts.get(ctx.node_id, ()),
            )

        # Static membership knows no failures, so job heartbeats detect them.
        heartbeats = True
    else:
        heartbeats = False
    build = peer_node(
        membership=membership,
        dissemination=dissemination,
        placement=placement,
        forwarding=forwarding,
        retry_interval=retry_interval,
        seed=seed,
        lease_seconds=lease_seconds,
        heartbeats=heartbeats,
        addresses=addresses,
        scheduler_factory=scheduler_factory,
    )
    return [build(spec) for spec in workers]


def peer_node(
    *,
    membership: MembershipFactory,
    dissemination: Callable[[NodeContext], DisseminationRole],
    placement: PlacementPolicy,
    forwarding: ForwardingPolicy | None,
    retry_interval: float,
    seed: int,
    lease_seconds: float,
    heartbeats: bool,
    addresses: Mapping[NodeId, str] | None = None,
    scheduler_factory=None,
) -> Callable[[NodeSpec], Node]:
    """
    A function that builds one restartable peer-to-peer node from its spec,
    for example to add a node partway through a simulation.

    With `heartbeats=False`, workers send no job heartbeats and schedulers
    rely on membership to learn that a worker died. `addresses` gives each
    node the address membership advertises for it.
    """
    known = dict(addresses or {})

    def node(spec: NodeSpec, incarnation: int) -> Node:
        address = known.get(spec.node_id)
        ctx = NodeContext(spec, incarnation=incarnation, seed=seed, address=address)
        return Node(
            ctx,
            worker=Worker(
                ctx,
                lease_seconds=lease_seconds,
                heartbeat_interval=1.0 if heartbeats else None,
            ),
            membership=membership(ctx),
            dissemination=dissemination(ctx),
            scheduler=scheduler_factory(ctx, heartbeats) if scheduler_factory else Scheduler(
                ctx,
                placement=placement,
                forwarding=forwarding,
                retry_interval=retry_interval,
                heartbeat_timeout=3.0 if heartbeats else None,
            ),
        )

    return lambda spec: _restartable(partial(node, spec))


def swim(
    *,
    topology: TopologyPolicy,
    introducers: Sequence[NodeId] | None = (),
    seeds: Sequence[NodeId] = (),
    cells: int | None = None,
    cell_seed: int = 0,
    cell_radius: int = 1,
    contacts: int = 5,
    **options: Any,
) -> MembershipFactory:
    """
    A factory for `SwimMembership` with the given options, for the
    peer-to-peer builders' `membership` argument.

    With `cells`, every node runs SWIM within its own cell (`cell_of`) and
    knows nothing of the other cells: it gets only its cell's `seeds` and
    `introducers`, and ignores records about anyone else. `introducers=None`
    then means the first three seeds of the node's cell. It also gets up to
    `contacts` fixed links into each cell its own cell links to (within
    `cell_radius`), picked from `seeds` by `node_contacts`.

    The `introducers` are the cluster's entry points, a short list every
    node may be told. A node that is not in `seeds` (a joiner) also joins
    through them, so it can join even if no initial worker shares its cell:
    an introducer outside its cell points it at nodes of its own cell
    (`JoinRedirect`), from a directory it keeps with a few initial workers of
    every cell, plus every joiner it has seen.
    """
    if cells is None:
        return lambda ctx: SwimMembership(
            ctx, topology=topology, introducers=introducers or (), seeds=seeds, **options
        )

    groups = cell_groups(seeds, cells=cells, seed=cell_seed)
    if contacts < 1:
        raise ValueError("contacts must be positive")
    initial = set(seeds)
    entry_points = list(seeds[:3]) if introducers is None else list(introducers)

    def build(ctx: NodeContext) -> SwimMembership:
        known: dict[NodeId, bool] = {}
        mine = cell_of(ctx.node_id, cells=cells, seed=cell_seed)

        def same_cell(node_id: NodeId) -> bool:
            if node_id not in known:
                known[node_id] = cell_of(node_id, cells=cells, seed=cell_seed) == mine
            return known[node_id]

        local = groups.get(mine, [])
        entry = local[:3] if introducers is None else [i for i in introducers if same_cell(i)]
        if ctx.node_id not in initial:  # a joiner also joins through the entry points
            entry = [*entry, *(i for i in entry_points if i not in entry)]
        # An entry point knows a few initial workers of every other cell.
        listed = (
            [n for c, group in sorted(groups.items()) if c != mine for n in group[:3]]
            if ctx.node_id in entry_points else []
        )
        links = node_contacts(
            ctx.node_id, groups, cells=cells, radius=cell_radius, contacts=contacts,
            seed=cell_seed,
        )
        return SwimMembership(
            ctx,
            topology=topology,
            introducers=entry,
            seeds=local,
            scope=same_cell,
            links=links,
            cell_of=lambda node_id: cell_of(node_id, cells=cells, seed=cell_seed),
            directory=listed,
            linked_cells=cell_links(mine, cells=cells, radius=cell_radius, seed=cell_seed),
            contacts_per_cell=contacts,
            entry_points=entry_points,
            **options,
        )

    return build


def _restartable(make: Callable[[int], Node]) -> Node:
    """
    The first incarnation of a node. Every incarnation can rebuild itself
    after a crash.
    """

    def build(incarnation: int) -> Node:
        node = make(incarnation)
        node.rebuild = build
        return node

    return build(1)


def from_config(config: Mapping[str, Any], *, include_joiners: bool = False) -> list[Node]:
    """
    Build every node of a cluster from a JSON-style config.

    ```
    {
      "design": "centralized" | "gossip" | "periodic" | "sampling" | "beehive",
      "seed": 0,                              # optional
      "lease_seconds": 30,                    # optional
      "placement": {"kind": "first-fit" | "sia", "backfill": false}, # optional
      "workers": [
        {"id": "w1", "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]}
      ],
      "joiners": [same form as workers],      # optional, dynamic membership only
      "addresses": {"w1": "http://w1:8000"},  # optional; advertised by membership
      "centralized": {                        # optional
        "coordinator": "coordinator",
        "membership": "static" | "registry",  # optional, default "static"
        "lease": 3.0, "renew_every": 1.0,     # optional, registry only
        "dead_ttl": 300.0                     # optional, registry only
      },
      "gossip": {
        "interval": 0.5, "max_staleness": 3.0, "retry_interval": 0.25,
        "topology": "ring" | "stable-ring" | "full" | "cells",  # optional, see below
        "radius": 1,                   # optional, rings only
        "cells": 4,                    # required for "cells": how many cells
        "contacts": 5,                 # optional, cells: links per linked cell
        "cell_hops": 2,                # optional, cells: hops inside the cell
                                       #   before a job leaves; null: whole cell
        "forwarding": "ring" | null,   # optional, default "ring"
        "forward_hold": 0.0,           # optional: seconds to hold a job that
        "forward_jitter": 0.0,         #   fits nowhere; jitter is a 0-1 fraction
        "membership": "static" | "swim" | {"kind": "swim", ...}  # optional
      },
      "periodic": {same keys as gossip},
      "beehive": {
        "probe_count": 2, "probe_timeout": 1.0, "route_wait": 0.005,
        "max_hops": 20, "retry_interval": 0.25,
        "topology", "radius", "membership": as for gossip
      },
      "sampling": {
        "sample_size": 2, "retry_interval": 0.25,
        "probe_timeout": 1.0,          # optional
        "topology", "radius", "forwarding": as for gossip
      }
    }
    ```

    Membership defaults to `"static"`: a fixed layout over `workers`, in
    their order (`"ring"`, the default, is the legacy ring with shortcuts),
    with job heartbeats to detect crashes. `"swim"` runs `SwimMembership`:
    the topology must be `"stable-ring"` (the default with SWIM) or
    `"full"`, the ring order comes from hashed node ids, and the object
    form may set `introducers` (default: the first three workers) and any
    other `SwimMembership` option. Every worker starts knowing the others.

    `"cells"` splits the cluster into `cells` cells by hashing node ids.
    Within a cell everyone is a neighbor, as on a full mesh, and a node knows
    no one outside its cell, so no node holds the whole member list. With
    swim, each cell runs SWIM on its own: introducers default to the first
    three workers of each cell, and listed ones apply to their own cell.
    The introducers are also the entry points for `joiners`, which join
    through them even when no initial worker is in their cell: an
    introducer in another cell answers with nodes of the joiner's own cell
    (it keeps a directory of a few per cell), and an empty answer makes the
    joiner the first node of its cell. Set `directory_size` (default 8) and
    `redirect_size` (default 3) in the swim options.
    With static membership, each cell is a fixed group. Cells link to each
    other in a small world (`radius` cells either side, plus one shortcut),
    and a node keeps `contacts` fixed links into each linked cell, chosen
    from the initial workers (so joiners get links too, and nobody is
    probed or replaced: with enough contacts, all of them failing is
    unlikely, as with introducers).

    Jobs cross cells through those links. A job that fits nowhere is first
    passed around its cell for `cell_hops` hops (ring forwarding, or
    Beehive's random walk), then goes to a contact in a linked cell it has
    not visited, and so on until no unvisited cell is linked. Then the lap
    ends and a new one starts after the retry interval. The default is 0
    for gossip and periodic, which see their whole cell and so leave at
    once, and 2 for sampling and Beehive, which only sampled it. A contact that is down never
    acknowledges the handoff, so the scheduler gives up on it, and the next
    lap may pick another.

    `joiners` are nodes that are not part of the initial cluster: they
    find it through the introducers when they start. They are built only
    with `include_joiners`, for runtimes that host them (in the simulator,
    add nodes with scenario joins instead).

    Other keys are ignored, so one file can configure every process of a
    deployment.
    """
    design = config.get("design")
    seed = int(config.get("seed", 0))
    lease_seconds = float(config.get("lease_seconds", 30.0))
    placement_options = config.get("placement", {})
    placement_kind = placement_options.get("kind", "first-fit")
    if placement_kind == "first-fit":
        placement = FirstFit(backfill=bool(placement_options.get("backfill", False)))
    elif placement_kind == "sia":
        from torchsched.placement.sia import SiaPlacement

        placement = SiaPlacement()
    else:
        raise ValueError(f"unknown placement kind {placement_kind!r}")
    workers = _specs(config.get("workers", []))
    if not workers:
        raise ValueError("config needs at least one worker")
    joiners = _specs(config.get("joiners", []))
    if clash := {s.node_id for s in workers} & {s.node_id for s in joiners}:
        raise ValueError(f"nodes listed as both workers and joiners: {sorted(clash)}")
    addresses = {str(k): str(v) for k, v in config.get("addresses", {}).items()}

    if design == "centralized":
        options = config.get("centralized", {})
        membership_kind = options.get("membership", "static")
        if joiners and include_joiners and membership_kind != "registry":
            raise ValueError("joiners need dynamic membership")
        return centralized(
            [*workers, *joiners] if include_joiners else workers,
            placement=placement,
            coordinator=options.get("coordinator", "coordinator"),
            seed=seed,
            lease_seconds=lease_seconds,
            membership=membership_kind,
            member_lease=float(options.get("lease", 3.0)),
            renew_every=float(options.get("renew_every", 1.0)),
            member_dead_ttl=float(options.get("dead_ttl", 300.0)),
            addresses=addresses,
        )
    if design in ("gossip", "periodic", "sampling", "beehive"):
        options = config.get(design, {})
        neighborhoods, members, links, membership, forwarding = _peer_layout(
            workers, options, seed, design
        )
        if joiners and include_joiners and membership is None:
            raise ValueError("joiners need dynamic membership")
        if include_joiners:
            workers = [*workers, *joiners]
        if design == "beehive":
            return beehive(
                workers, neighborhoods=neighborhoods, members=members, links=links,
                membership=membership, addresses=addresses, seed=seed, lease_seconds=lease_seconds,
                probe_count=int(options.get("probe_count", 2)),
                probe_timeout=float(options.get("probe_timeout", 1.0)),
                route_wait=float(options.get("route_wait", 0.005)),
                max_hops=int(options.get("max_hops", 20)),
                retry_interval=float(options.get("retry_interval", 0.25)),
                cells=_cell_count(options) if options.get("topology") == "cells" else None,
                cell_hops=_cell_hops(options, "beehive"),
            )
        shared = dict(
            neighborhoods=neighborhoods,
            members=members,
            links=links,
            membership=membership,
            addresses=addresses,
            placement=placement,
            forwarding=forwarding,
            retry_interval=float(options["retry_interval"]),
            seed=seed,
            lease_seconds=lease_seconds,
        )
        if design in ("gossip", "periodic"):
            build = gossip if design == "gossip" else periodic
            return build(
                workers,
                interval=float(options["interval"]),
                max_staleness=float(options["max_staleness"]),
                **shared,
            )
        return sampling(
            workers,
            sample_size=int(options["sample_size"]),
            probe_timeout=float(options.get("probe_timeout", 1.0)),
            **shared,
        )
    raise ValueError(f"unknown design {design!r}")


def with_membership(config: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """
    A copy of `config` whose design uses membership `kind`: `"static"`, or
    the design's dynamic membership (`"swim"` for peer-to-peer designs,
    `"registry"` for centralized; either name works for both). A static
    ring layout becomes a stable ring.
    """
    if kind not in ("static", "swim", "registry"):
        raise ValueError(f"unknown membership {kind!r}")
    design = config.get("design")
    out = dict(config)
    section = dict(out.get(design, {}))
    if design == "centralized":
        section["membership"] = "static" if kind == "static" else "registry"
    else:
        current = section.get("membership", "static")
        options = dict(current) if isinstance(current, Mapping) else {"kind": current}
        options["kind"] = "static" if kind == "static" else "swim"
        section["membership"] = options if len(options) > 1 else options["kind"]
        layout = section.get("topology")
        if options["kind"] == "swim" and layout in (None, "ring"):
            section["topology"] = "stable-ring"
        if options["kind"] == "static" and layout == "stable-ring":
            section["topology"] = "ring"
    out[design] = section
    return out


def _specs(entries: Sequence[Mapping[str, Any]]) -> list[NodeSpec]:
    return [
        NodeSpec(str(entry["id"]), [from_data(GpuGroup, group) for group in entry.get("gpus", [])])
        for entry in entries
    ]


SWIM_OPTIONS = {
    "period": float,
    "ping_timeout": float,
    "indirect_probes": int,
    "suspicion_timeout": float,
    "piggyback_limit": int,
    "retransmit_mult": int,
    "join_retry": float,
    "dead_probe_every": int,
    "dead_ttl": float,
    "directory_size": int,
    "redirect_size": int,
    "link_probe_every": int,
    "link_misses": int,
    "contact_retry": int,
    "contact_retry_max": int,
}


def _peer_layout(
    workers: Sequence[NodeSpec], options: Mapping[str, Any], seed: int, design: str
) -> tuple[
    dict[NodeId, frozenset[NodeId]] | None,
    dict[NodeId, frozenset[NodeId]] | None,
    dict[NodeId, frozenset[NodeId]] | None,
    MembershipFactory | None,
    ForwardingPolicy | None,
]:
    """
    Neighborhoods, each node's members and each node's links (static) or a
    membership factory (dynamic), and forwarding, from a peer-to-peer
    design's config section. Static members and links are None unless the
    layout has them, as cells do.
    """
    ids = [spec.node_id for spec in workers]
    kind, membership_options = _membership_section(options.get("membership", "static"))
    radius = int(options.get("radius", 1))
    forwarding_name = options.get("forwarding", "ring")
    if forwarding_name not in ("ring", None):
        raise ValueError(f"unknown forwarding policy {forwarding_name!r}")
    ring = forwarding_name == "ring"
    hold = float(options.get("forward_hold", 0.0))
    jitter = float(options.get("forward_jitter", 0.0))

    if kind == "static":
        layout = options.get("topology", "ring")
        scopes = contacts = None
        if layout == "ring":
            neighborhoods = topology.ring_with_shortcuts(ids, radius=radius, seed=seed)
        elif layout == "full":
            neighborhoods = topology.full_mesh(ids)
        elif layout == "cells":
            scopes = topology.cell_members(ids, cells=_cell_count(options), seed=seed)
            neighborhoods = {node: cell - {node} for node, cell in scopes.items()}
            contacts = topology.cell_contacts(
                ids, cells=_cell_count(options), radius=radius,
                contacts=_contact_count(options), seed=seed,
            )
        else:
            raise ValueError(f"unknown topology {layout!r} for static membership")
        forwarding = None
        if ring and layout == "cells":
            forwarding = ring_in_cells(
                cells=_cell_count(options), seed=seed, hops=_cell_hops(options, design),
                hold=hold, jitter=jitter,
            )
        elif ring:
            forwarding = RingForwarding(ids, seed=seed, hold=hold, jitter=jitter)
        return neighborhoods, scopes, contacts, None, forwarding

    layout = options.get("topology", "stable-ring")
    policy: TopologyPolicy
    cells = None
    if layout == "stable-ring":
        policy = topology.StableRing(radius=radius, seed=seed)
    elif layout == "full":
        policy = topology.FullMesh()
    elif layout == "cells":
        cells = _cell_count(options)
        policy = topology.FullMesh()  # within a cell, everyone is a neighbor
    else:
        raise ValueError(f"unknown topology {layout!r} for swim membership")
    listed = membership_options.pop("introducers", None)
    introducers = None if listed is None else [str(i) for i in listed]
    if introducers is None and cells is None:
        introducers = ids[:3]
    unknown = set(membership_options) - set(SWIM_OPTIONS)
    if unknown:
        raise ValueError(f"unknown swim options: {sorted(unknown)}")
    swim_options = {name: SWIM_OPTIONS[name](value) for name, value in membership_options.items()}
    factory = swim(
        topology=policy, introducers=introducers, seeds=ids, cells=cells, cell_seed=seed,
        cell_radius=radius, contacts=_contact_count(options), **swim_options,
    )
    forwarding = None
    if ring and cells is not None:
        forwarding = ring_in_cells(
            cells=cells, seed=seed, hops=_cell_hops(options, design), hold=hold, jitter=jitter
        )
    elif ring:
        forwarding = RingForwarding(seed=seed, hold=hold, jitter=jitter)
    return None, None, None, factory, forwarding


def _contact_count(options: Mapping[str, Any]) -> int:
    contacts = int(options.get("contacts", 5))
    if contacts < 1:
        raise ValueError("contacts must be positive")
    return contacts


def _cell_hops(options: Mapping[str, Any], design: str) -> int | None:
    """
    How many nodes of its cell a design tries a job on before it leaves:
    the option `cell_hops` (null: the whole cell), or the design's default.
    """
    hops = options.get("cell_hops", DEFAULT_CELL_HOPS[design])
    if hops is not None and (isinstance(hops, bool) or not isinstance(hops, int) or hops < 0):
        raise ValueError("cell_hops must be a nonnegative integer or null")
    return hops


def _cell_count(options: Mapping[str, Any]) -> int:
    cells = int(options.get("cells", 0))
    if cells < 1:
        raise ValueError("the cells topology needs a positive number of cells")
    return cells


def _membership_section(section: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(section, str):
        section = {"kind": section}
    if not isinstance(section, Mapping) or "kind" not in section:
        raise ValueError(f"membership must be a name or an object with a kind: {section!r}")
    options = dict(section)
    kind = options.pop("kind")
    if kind not in ("static", "swim"):
        raise ValueError(f"unknown membership {kind!r}")
    if kind == "static" and options:
        raise ValueError("static membership takes no options")
    return kind, options

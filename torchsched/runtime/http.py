"""
Run one node as an HTTP service.

Each process hosts one `Node`. Messages travel as `torchsched.codec` bytes
in `POST /messages`, with the sender in the `X-Torch-Sender` header. A
single task feeds events to the node one at a time, so the node's
one-event-at-a-time guarantee holds just as in the simulator.

Run a node from a cluster config (see `torchsched.clusters.from_config`):

    python -m torchsched.runtime.http --cluster deploy/cluster.json --design centralized --node coordinator

The config's `"addresses"` maps node ids to base URLs. With static
membership it must list every node. With dynamic membership a node needs
only its own address (which membership advertises) and those of its
introducers; it learns the rest from membership. `--design` overrides the
config's `"design"`, so one file can hold every design's section.

A node leaves gracefully on `POST /leave`, or when the process is asked
to stop (SIGTERM, as from `docker compose stop`): it handles `Leave`,
keeps running for `--leave-grace` seconds so others hear about it and its
jobs are handed off, then stops handling events.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from random import Random
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response

from torchsched.clusters import from_config, with_membership
from torchsched.codec import decode, encode, from_data, to_data
from torchsched.hierarchy.assignment import Assignment
from torchsched.hierarchy.gateway import GatewayMembership
from torchsched.interfaces.component import GatewayRole
from torchsched.membership.static import StaticMembership
from torchsched.membership.swim import SwimMembership
from torchsched.node import Node, NodeContext
from torchsched.runtime.assignment import SQLiteAssignments
from torchsched.runtime.sim import Observation
from torchsched.scenarios import MessageLoss, is_dropped, loss_from_data, loss_to_data
from torchsched.types.actions import (
    Action,
    CancelTimer,
    Execute,
    Observe,
    Send,
    SetTimer,
    TimerKey,
)
from torchsched.types.events import (
    Boot,
    Event,
    ExecutionFinished,
    GatewayDirectory,
    JobSubmitted,
    Leave,
    Received,
    TimerFired,
)
from torchsched.types.messages import ClusterTransfer, ClusterTransferAck, GatewayEnvelope, Message
from torchsched.types.models import GatewayRecord, Job, NodeId, ReservationId

log = logging.getLogger(__name__)

SENDER_HEADER = "X-Torch-Sender"
CLUSTER_HEADER = "X-Torch-Cluster"
GATEWAY_LEASE = 5.0
GATEWAY_REFRESH = 0.5


def _bootstrap_address(address: object) -> str:
    if not isinstance(address, str) or not address:
        raise ValueError("address must be a nonempty string")
    try:
        url = httpx.URL(address)
    except httpx.InvalidURL as error:
        raise ValueError(f"invalid address: {error}") from None
    if url.scheme not in ("http", "https") or not url.host or url.query or url.fragment:
        raise ValueError("address must be an absolute HTTP URL without a query or fragment")
    return address.rstrip("/")


class HttpRuntime:
    """
    Drives one node with real time, real timers, and HTTP messages.

    `addresses` maps node ids to base URLs; nodes missing there are looked
    up in membership (`Node.address_of`). A message to a node with no
    known address, or one whose POST fails, is dropped and counted in
    `send_failures`, like a message lost on the network. `execution_scale` multiplies every job's
    runtime, so demos can run simulated jobs faster than real time.

    With `fault_injection`, `inject` installs message losses (as in the
    simulator, with times on this node's wall clock): matching messages are
    counted as sent, then dropped and counted in `dropped` instead of being
    posted. This is for chaos testing; the API exposes it only when enabled.
    """

    def __init__(
        self,
        node: Node,
        addresses: Mapping[NodeId, str],
        *,
        execution_scale: float = 1.0,
        client: httpx.AsyncClient | None = None,
        timeout: float = 5.0,
        fault_injection: bool = False,
        leave_grace: float = 2.0,
        assignment_store: SQLiteAssignments | None = None,
        assignment_url: str | None = None,
        gateway_factory: Callable[[NodeContext, str], GatewayRole] = GatewayMembership,
        max_cluster_visits: int = 8,
    ):
        if execution_scale <= 0:
            raise ValueError("execution_scale must be positive")
        if leave_grace < 0:
            raise ValueError("leave_grace must be nonnegative")
        if isinstance(max_cluster_visits, bool) or not isinstance(max_cluster_visits, int) or max_cluster_visits < 1:
            raise ValueError("max_cluster_visits must be a positive integer")
        self.leave_grace = leave_grace
        self.assignment_store = assignment_store
        self.assignment_url = assignment_url.rstrip("/") if assignment_url else None
        self.gateway_factory = gateway_factory
        self.cluster_id: str | None = None
        self._assignment_released = False
        self._leave_lock = asyncio.Lock()
        self.left = False  # left the cluster: no longer handles events
        self.node = node
        self.node.ctx.max_cluster_visits = max_cluster_visits
        self.addresses = {node_id: url.rstrip("/") for node_id, url in addresses.items()}
        self.execution_scale = execution_scale
        self._client = client
        self._owns_client = client is None
        self._timeout = timeout
        self.observations: list[Observation] = []
        self.messages_sent: Counter[str] = Counter()
        self.bytes_sent: Counter[str] = Counter()
        self.messages_received: Counter[str] = Counter()
        self.send_failures: Counter[str] = Counter()
        self.fault_injection = fault_injection
        self.losses: tuple[MessageLoss, ...] = ()
        self.dropped: Counter[str] = Counter()
        self._loss_rng = Random()
        self._queue: asyncio.Queue[Event] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started_at = 0.0
        self._timers: dict[TimerKey, asyncio.TimerHandle] = {}
        self._tasks: set[asyncio.Task] = set()
        self._consumer: asyncio.Task | None = None

    @property
    def node_id(self) -> NodeId:
        return self.node.node_id

    @property
    def started(self) -> bool:
        return self._queue is not None

    def now(self) -> float:
        """
        Wall-clock time in seconds.

        It must be shared across nodes, not per process: staleness compares
        a record's `observed_at`, stamped by another node, with this node's
        `now`. Like the design, this assumes loosely synchronized clocks.
        Timers use the event loop's monotonic clock instead.
        """
        return time.time()

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._started_at = self.now()
        if self._client is None:
            # No keep-alive: a pooled connection outlives the peer process or
            # network it was opened to (after a restart, or a partition that
            # healed), and requests on it fail or hang. A fresh connection
            # per message always reaches the peer as it is now.
            self._client = httpx.AsyncClient(
                timeout=self._timeout, limits=httpx.Limits(max_keepalive_connections=0)
            )
        if self.assignment_url is not None:
            await self._join_local_cluster()
        self._queue = asyncio.Queue()
        self._consumer = asyncio.create_task(self._consume())
        self.deliver(Boot())
        if self.cluster_id is not None:
            self._spawn(self._gateway_directory())

    async def _join_local_cluster(self) -> None:
        """Obtain a stable assignment before starting local SWIM."""
        membership = self.node.membership
        if not isinstance(membership, SwimMembership):
            raise ValueError("hierarchical bootstrap requires SWIM membership")
        address = self.node.ctx.address or self.addresses.get(self.node_id)
        if not address:
            raise ValueError("hierarchical bootstrap requires this node's address")
        address = _bootstrap_address(address)
        if self.assignment_store is not None:
            assignment, peers = await asyncio.to_thread(
                self.assignment_store.assign, self.node_id, address,
                incarnation=self.node.ctx.incarnation,
            )
        else:
            assert self._client is not None
            while True:
                try:
                    response = await self._client.post(
                        f"{self.assignment_url}/hierarchy/assign",
                        json={"node_id": self.node_id, "address": address,
                              "incarnation": self.node.ctx.incarnation},
                        timeout=self._timeout,
                    )
                    if 400 <= response.status_code < 500 and response.status_code != 404:
                        raise ValueError(f"assignment rejected: {response.status_code} {response.text}")
                    response.raise_for_status()
                    data = response.json()
                    assignment = from_data(Assignment, data["assignment"])
                    peers = tuple(from_data(Assignment, peer) for peer in data["peers"])
                    if (assignment.node_id != self.node_id or assignment not in peers
                            or len({peer.node_id for peer in peers}) != len(peers)
                            or any(peer.cluster_id != assignment.cluster_id for peer in peers)):
                        raise ValueError("invalid assignment response")
                    break
                except (httpx.TransportError, httpx.HTTPStatusError) as error:
                    log.warning("assignment service unavailable: %s", error)
                    await asyncio.sleep(1.0)
        self.cluster_id = assignment.cluster_id
        self.node.ctx.cluster_id = assignment.cluster_id
        self.node.ctx.address = address
        local = {peer.node_id: peer.address for peer in peers
                 if peer.node_id != self.node_id and peer.address}
        self.addresses = {self.node_id: address, **local}
        options = {name: getattr(membership, name) for name in (
            "period", "ping_timeout", "indirect_probes", "suspicion_timeout",
            "piggyback_limit", "retransmit_mult", "join_retry", "dead_probe_every", "dead_ttl"
        )}
        local_membership = SwimMembership(self.node.ctx, topology=membership.topology,
                                          introducers=local, **options)
        self.node = Node(self.node.ctx, membership=local_membership,
                         dissemination=self.node.dissemination,
                         scheduler=self.node.scheduler, worker=self.node.worker,
                         gateway=self.gateway_factory(self.node.ctx, self.cluster_id))

    async def _gateway_directory(self) -> None:
        """Refresh gateway bootstrap records without blocking node events."""
        previous: GatewayRecord | None = None
        while not self.left:
            gateway = self.node.gateway
            assert gateway is not None
            record = (GatewayRecord(gateway.cluster_id, self.node_id, self.node.ctx.address,
                                    self.node.ctx.incarnation, gateway.generation)
                      if gateway.active and self.node.ctx.address else None)
            try:
                if previous is not None and previous != record:
                    await self._withdraw_gateway(previous)
                    previous = None
                if record is not None:
                    records = await self._register_gateway(record)
                    previous = record
                    if gateway.active and gateway.generation == record.generation and not self.left:
                        self.deliver(GatewayDirectory(records))
            except (httpx.HTTPError, ValueError, OSError) as error:
                log.warning("gateway directory unavailable: %s", error)
            await asyncio.sleep(GATEWAY_REFRESH)
        if previous is not None:
            try:
                await self._withdraw_gateway(previous)
            except (httpx.HTTPError, ValueError, OSError) as error:
                log.warning("gateway withdrawal failed: %s", error)

    async def _register_gateway(self, record: GatewayRecord) -> tuple[GatewayRecord, ...]:
        if self.assignment_store is not None:
            return await asyncio.to_thread(self.assignment_store.register_gateway, record,
                                           now=time.time(), ttl=GATEWAY_LEASE)
        assert self._client is not None and self.assignment_url is not None
        response = await self._client.post(f"{self.assignment_url}/hierarchy/gateway",
                                           json=to_data(record), timeout=self._timeout)
        response.raise_for_status()
        return tuple(from_data(GatewayRecord, item) for item in response.json()["gateways"])

    async def _withdraw_gateway(self, record: GatewayRecord) -> None:
        if self.assignment_store is not None:
            await asyncio.to_thread(self.assignment_store.withdraw_gateway, record)
            return
        assert self._client is not None and self.assignment_url is not None
        response = await self._client.post(f"{self.assignment_url}/hierarchy/gateway/withdraw",
                                           json=to_data(record), timeout=self._timeout)
        response.raise_for_status()

    async def leave(self) -> None:
        """
        Leave the cluster gracefully: deliver `Leave`, keep running for
        `leave_grace` seconds, then stop handling events. Does nothing if
        the node already left.
        """
        async with self._leave_lock:
            if not self.started:
                return
            if not self.left:
                self.deliver(Leave())
                await asyncio.sleep(self.leave_grace)
                self.left = True
                for handle in self._timers.values():
                    handle.cancel()
                self._timers.clear()
            if self.cluster_id is not None and not self._assignment_released:
                await self._release_assignment()
                self._assignment_released = True

    async def _release_assignment(self) -> None:
        """Retry a fenced release while the introducer is unavailable."""
        incarnation = self.node.ctx.incarnation
        if self.assignment_store is not None:
            await asyncio.to_thread(self.assignment_store.release, self.node_id,
                                    incarnation=incarnation)
            return
        assert self._client is not None and self.assignment_url is not None
        while True:
            try:
                response = await self._client.post(
                    f"{self.assignment_url}/hierarchy/release",
                    json={"node_id": self.node_id, "incarnation": incarnation},
                    timeout=self._timeout,
                )
                if response.status_code == 409:
                    return  # a newer incarnation already owns the slot
                response.raise_for_status()
                return
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                log.warning("assignment release unavailable: %s", error)
                await asyncio.sleep(1.0)

    async def close(self) -> None:
        for handle in self._timers.values():
            handle.cancel()
        self._timers.clear()
        tasks = [*self._tasks, *([self._consumer] if self._consumer else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    def deliver(self, event: Event) -> None:
        """
        Queue an event for the node (from the network, a timer, or a client).
        """
        if self._queue is None:
            raise RuntimeError("runtime not started")
        self._queue.put_nowait(event)

    async def _consume(self) -> None:
        assert self._queue is not None
        while True:
            event = await self._queue.get()
            if self.left:
                continue
            try:
                actions = self.node.handle(event, self.now())
            except Exception:  # keep serving; one bad event must not stop the node
                log.exception("node %s failed to handle %r", self.node_id, event)
                continue
            self._apply(actions)

    def _apply(self, actions: list[Action]) -> None:
        for action in actions:
            match action:
                case Send(to, msg):
                    if to == self.node_id:
                        self.deliver(Received(self.node_id, msg))
                    else:
                        self._spawn(self._send(to, msg))
                case SetTimer(key, delay):
                    self._cancel_timer(key)
                    assert self._loop is not None
                    self._timers[key] = self._loop.call_later(delay, self._fire, key)
                case CancelTimer(key):
                    self._cancel_timer(key)
                case Execute(reservation_id, job, _, gpu_type):
                    duration = job.runtime_by_gpu[gpu_type] * self.execution_scale
                    self._spawn(self._execute(reservation_id, duration))
                case Observe(metric):
                    self.observations.append(Observation(self.now(), self.node_id, metric))

    def _spawn(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _fire(self, key: TimerKey) -> None:
        self._timers.pop(key, None)
        self.deliver(TimerFired(key))

    def _cancel_timer(self, key: TimerKey) -> None:
        handle = self._timers.pop(key, None)
        if handle is not None:
            handle.cancel()

    async def _execute(self, reservation_id: ReservationId, duration: float) -> None:
        await asyncio.sleep(duration)
        self.deliver(ExecutionFinished(reservation_id, True))

    async def _send(self, to: NodeId, msg: Message) -> None:
        kind = type(msg).__name__
        # Hierarchical bootstrap addresses are only initial contacts. A
        # restarted member may advertise a new address through local SWIM.
        if isinstance(msg, (GatewayEnvelope, ClusterTransfer, ClusterTransferAck)) and self.node.gateway is not None:
            url = self.node.gateway.address_of(to)
        elif self.cluster_id is not None:
            url = self.node.address_of(to) or self.addresses.get(to)
        else:
            url = self.addresses.get(to) or self.node.address_of(to)
        if url is None:
            self.send_failures[kind] += 1
            log.warning("node %s: no address for %s; dropped %s", self.node_id, to, kind)
            return
        body = encode(msg)
        self.messages_sent[kind] += 1
        self.bytes_sent[kind] += len(body)
        if self.losses and is_dropped(
            self.losses, (), self._loss_rng, self.now(), self.node_id, to, kind
        ):
            self.dropped[kind] += 1
            return
        assert self._client is not None
        try:
            headers = {SENDER_HEADER: self.node_id, "Content-Type": "application/json"}
            if self.cluster_id is not None:
                headers[CLUSTER_HEADER] = self.cluster_id
            response = await self._client.post(
                f"{url}/messages",
                content=body,
                headers=headers,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            self._failed(kind, to, error)

    def _failed(self, kind: str, to: NodeId, error: Exception) -> None:
        self.send_failures[kind] += 1
        log.warning(
            "node %s: sending %s to %s failed: %s: %s",
            self.node_id,
            kind,
            to,
            type(error).__name__,
            error,
        )

    def inject(self, losses: Sequence[MessageLoss], seed: int | None = None) -> None:
        """
        Replace the injected message losses; `seed` seeds random drops.
        """
        if not self.fault_injection:
            raise RuntimeError("fault injection is off")
        self.losses = tuple(losses)
        self._loss_rng = Random(seed)

    def metrics(self) -> dict[str, Any]:
        result = {
            "node_id": self.node_id,
            "uptime": self.now() - self._started_at,
            "messages_sent": dict(self.messages_sent),
            "bytes_sent": dict(self.bytes_sent),
            "messages_received": dict(self.messages_received),
            "send_failures": dict(self.send_failures),
            "dropped": dict(self.dropped),
            "observations": len(self.observations),
            "left": self.left,
            "members": {
                node_id: to_data(member)
                for node_id, member in sorted(self.node.membership.view().items())
            },
        }
        if self.cluster_id is not None:
            result["cluster_id"] = self.cluster_id
            result["assignment_release_pending"] = self.left and not self._assignment_released
            gateway = self.node.gateway
            if gateway is not None:
                result["gateway"] = {
                    "active": gateway.active,
                    "generation": gateway.generation,
                    "clusters": {cluster: [to_data(member) for member in members]
                                 for cluster, members in gateway.view().items()},
                }
        return result


def create_app(runtime: HttpRuntime) -> FastAPI:
    """
    The HTTP API for one node. The app's lifespan starts and stops `runtime`.
    """

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await runtime.start()
        try:
            yield
        finally:
            # Asked to stop: leave gracefully first. Incoming messages are
            # no longer accepted by then, but outgoing ones still go out.
            await runtime.leave()
            await runtime.close()

    app = FastAPI(title=f"TORCH node {runtime.node_id}", lifespan=lifespan)

    def require_started() -> None:
        if not runtime.started:
            raise HTTPException(503, "node is starting")

    @app.get("/health")
    async def health() -> dict:
        return {"node_id": runtime.node_id, "ok": runtime.started}

    @app.post("/hierarchy/assign")
    async def assign_cluster(request: Request) -> dict:
        """Assign a node and return its local bootstrap peers."""
        require_started()
        if runtime.left or runtime.assignment_store is None:
            raise HTTPException(404, "assignment service is unavailable")
        try:
            body = await request.json()
            if not isinstance(body, dict) or set(body) != {"node_id", "address", "incarnation"}:
                raise ValueError('expected node_id, address, and incarnation')
            node_id, address = body["node_id"], body["address"]
            if body["incarnation"] is None:
                raise ValueError("incarnation is required")
            address = _bootstrap_address(address)
            assignment, peers = await asyncio.to_thread(
                runtime.assignment_store.assign, node_id, address,
                incarnation=body["incarnation"],
            )
        except (TypeError, ValueError) as error:
            raise HTTPException(422, f"invalid assignment request: {error}") from None
        return {"assignment": to_data(assignment), "peers": [to_data(peer) for peer in peers]}

    @app.post("/hierarchy/release")
    async def release_cluster(request: Request) -> dict:
        require_started()
        if runtime.left or runtime.assignment_store is None:
            raise HTTPException(404, "assignment service is unavailable")
        try:
            body = await request.json()
            if not isinstance(body, dict) or set(body) != {"node_id", "incarnation"} or body["incarnation"] is None:
                raise ValueError("expected node_id and incarnation")
            released = await asyncio.to_thread(runtime.assignment_store.release,
                                               body["node_id"], incarnation=body["incarnation"])
        except (TypeError, ValueError) as error:
            raise HTTPException(422, f"invalid release request: {error}") from None
        if not released:
            raise HTTPException(409, "node incarnation does not own the assignment")
        return {"released": True}

    @app.post("/hierarchy/gateway")
    async def register_gateway(request: Request) -> dict:
        require_started()
        if runtime.left or runtime.assignment_store is None:
            raise HTTPException(404, "assignment service is unavailable")
        try:
            record = from_data(GatewayRecord, await request.json())
            if _bootstrap_address(record.address) != record.address:
                raise ValueError("gateway address must be normalized")
            records = await asyncio.to_thread(runtime.assignment_store.register_gateway, record,
                                              now=time.time(), ttl=GATEWAY_LEASE)
        except (TypeError, ValueError) as error:
            raise HTTPException(422, f"invalid gateway registration: {error}") from None
        return {"gateways": [to_data(record) for record in records]}

    @app.post("/hierarchy/gateway/withdraw")
    async def withdraw_gateway(request: Request) -> dict:
        require_started()
        if runtime.left or runtime.assignment_store is None:
            raise HTTPException(404, "assignment service is unavailable")
        try:
            record = from_data(GatewayRecord, await request.json())
            await asyncio.to_thread(runtime.assignment_store.withdraw_gateway, record)
        except (TypeError, ValueError) as error:
            raise HTTPException(422, f"invalid gateway withdrawal: {error}") from None
        return {"withdrawn": True}

    @app.post("/messages", status_code=202)
    async def receive(request: Request) -> Response:
        require_started()
        if runtime.left:
            raise HTTPException(410, f"{runtime.node_id} left the cluster")
        sender = request.headers.get(SENDER_HEADER)
        if not sender:
            raise HTTPException(400, f"missing {SENDER_HEADER} header")
        try:
            msg = decode(await request.body())
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        if isinstance(msg, GatewayEnvelope):
            if (runtime.cluster_id is None or runtime.node.gateway is None
                    or request.headers.get(CLUSTER_HEADER) != msg.cluster_id):
                raise HTTPException(409, "invalid gateway cluster")
        elif isinstance(msg, (ClusterTransfer, ClusterTransferAck)):
            origin_cluster = request.headers.get(CLUSTER_HEADER)
            gateway = runtime.node.gateway
            if (runtime.cluster_id is None or gateway is None or not origin_cluster
                    or origin_cluster == runtime.cluster_id):
                raise HTTPException(409, "invalid intercluster transfer")
            if isinstance(msg, ClusterTransfer):
                if not gateway.active or not msg.visited_clusters or msg.visited_clusters[-1] != origin_cluster:
                    raise HTTPException(409, "gateway is unavailable or transfer origin is invalid")
                try:
                    address = _bootstrap_address(msg.source_address)
                except ValueError as error:
                    raise HTTPException(422, str(error)) from None
                gateway.remember_peer(sender, origin_cluster, address)
        elif runtime.cluster_id is not None and request.headers.get(CLUSTER_HEADER) != runtime.cluster_id:
            raise HTTPException(409, "sender belongs to a different local cluster")
        runtime.messages_received[type(msg).__name__] += 1
        runtime.deliver(Received(sender, msg))
        return Response(status_code=202)

    @app.post("/jobs", status_code=202)
    async def submit(request: Request) -> dict:
        """
        Submit a job, given as the fields of `torchsched.types.models.Job`.
        """
        require_started()
        if runtime.left:
            raise HTTPException(410, f"{runtime.node_id} left the cluster")
        if runtime.node.scheduler is None:
            raise HTTPException(409, f"{runtime.node_id} does not schedule jobs")
        try:
            job = from_data(Job, await request.json())
        except (TypeError, ValueError) as error:
            raise HTTPException(422, f"invalid job: {error}") from None
        runtime.deliver(JobSubmitted(job))
        return {"job_id": job.job_id, "node_id": runtime.node_id}

    @app.post("/leave", status_code=202)
    async def leave() -> dict:
        """
        Leave the cluster gracefully. The node stops handling events
        `leave_grace` seconds later; the process keeps serving reads.
        """
        require_started()
        if not runtime.left or (runtime.cluster_id is not None and not runtime._assignment_released):
            asyncio.create_task(runtime.leave())
        return {"node_id": runtime.node_id, "leave_grace": runtime.leave_grace}

    @app.get("/jobs")
    async def jobs() -> dict:
        """
        Jobs this node's scheduler holds and has not finished (none for a
        node without a scheduler).
        """
        require_started()
        owned = runtime.node.scheduler.owned_jobs() if runtime.node.scheduler else []
        return {"node_id": runtime.node_id, "jobs": sorted(owned)}

    @app.get("/status")
    async def status() -> dict:
        """
        This node's own worker status, or null for a node without GPUs.
        """
        require_started()
        local = runtime.node.ctx.local_status(runtime.now())
        return {"node_id": runtime.node_id, "status": to_data(local) if local else None}

    @app.get("/observations")
    async def observations(since: int = 0) -> dict:
        """
        Metrics this node recorded, starting at index `since`.
        """
        entries = runtime.observations[max(since, 0) :]
        return {
            "next": since + len(entries),
            "observations": [
                {
                    "time": o.time,
                    "node_id": o.node_id,
                    "type": type(o.metric).__name__,
                    "metric": to_data(o.metric),
                }
                for o in entries
            ],
        }

    @app.put("/faults")
    async def faults(request: Request) -> dict:
        """
        Replace the injected message losses: `{"losses": [...], "seed": 1}`,
        each loss as in a scenario file, with times on this node's wall
        clock. Only when the node runs with fault injection enabled.
        """
        require_started()
        if not runtime.fault_injection:
            raise HTTPException(403, "fault injection is off")
        try:
            body = await request.json()
            if not isinstance(body, dict) or set(body) - {"losses", "seed"}:
                raise ValueError('expected {"losses": [...], "seed": ...}')
            losses = [loss_from_data(entry) for entry in body.get("losses", [])]
            seed = body.get("seed")
            runtime.inject(losses, None if seed is None else int(seed))
        except (TypeError, ValueError) as error:
            raise HTTPException(422, f"invalid faults: {error}") from None
        return {
            "node_id": runtime.node_id,
            "losses": [loss_to_data(loss) for loss in runtime.losses],
        }

    @app.get("/metrics")
    async def metrics() -> dict:
        require_started()
        return runtime.metrics()

    return app


def load_runtime(config: Mapping[str, Any], node_id: NodeId, *,
                 node_spec: Mapping[str, Any] | None = None,
                 advertised_address: str | None = None, **options) -> HttpRuntime:
    """
    Build `node_id`'s runtime from a cluster config with an `"addresses"` map.

    `node_id` may be a worker or one of the config's joiners.
    """
    if options.get("assignment_url"):
        if node_spec is None:
            node_spec = next((entry for entry in (*config.get("workers", []), *config.get("joiners", []))
                              if str(entry["id"]) == node_id), None)
        if not isinstance(node_spec, Mapping) or node_spec.get("id") != node_id:
            raise ValueError("hierarchical bootstrap needs this node's matching node_spec")
        if advertised_address is None:
            advertised_address = config.get("addresses", {}).get(node_id)
        if not advertised_address:
            raise ValueError("hierarchical bootstrap needs an advertised address")
        config = {**config, "workers": [node_spec], "joiners": [],
                  "addresses": {node_id: advertised_address}}
    elif node_spec is not None or advertised_address is not None:
        raise ValueError("node_spec and advertised_address require hierarchical bootstrap")
    joiners = {str(entry["id"]) for entry in config.get("joiners", [])}
    built = from_config(config, include_joiners=node_id in joiners)
    nodes = {node.node_id: node for node in built}
    if node_id not in nodes:
        raise ValueError(f"node {node_id!r} is not in the cluster ({sorted(nodes)})")
    addresses = config.get("addresses", {})
    node = nodes[node_id]
    if options.get("assignment_url"):
        if not isinstance(node.membership, SwimMembership):
            raise ValueError("hierarchical bootstrap requires SWIM membership")
        needed = {node_id}
    elif isinstance(node.membership, StaticMembership):
        needed = set(nodes)
    else:
        # The rest are learned from membership.
        membership = node.membership
        needed = {node_id, *getattr(membership, "introducers", ())}
        if (coordinator := getattr(membership, "coordinator", None)) is not None:
            needed.add(coordinator)
    missing = needed - set(addresses)
    if missing:
        raise ValueError(f"no address for {sorted(missing)}")
    if node.rebuild is not None:
        # A restarted process must outrank its earlier self, without
        # storing anything: boot time in milliseconds always grows (with
        # the loosely synchronized clocks staleness already assumes).
        node = node.rebuild(time.time_ns() if options.get("assignment_url") else int(time.time() * 1000))
    return HttpRuntime(node, addresses, **options)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run one TORCH node over HTTP.")
    parser.add_argument("--cluster", required=True, help="cluster config JSON file")
    parser.add_argument("--node", required=True, help="this process's node id")
    parser.add_argument("--design", help="override the config's design")
    parser.add_argument(
        "--membership",
        choices=("static", "swim", "registry"),
        help="override the design's membership (swim and registry are dynamic)",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--execution-scale",
        type=float,
        default=1.0,
        help="multiply job runtimes by this (for example 0.1 for faster demos)",
    )
    parser.add_argument(
        "--leave-grace",
        type=float,
        default=2.0,
        help="seconds a leaving node keeps running so its departure spreads",
    )
    parser.add_argument(
        "--allow-fault-injection",
        action="store_true",
        help="accept PUT /faults, which makes this node drop messages (chaos testing)",
    )
    parser.add_argument("--assignment-db", help="enable the assignment service using this SQLite file")
    parser.add_argument("--local-cluster-size", type=int, help="maximum members per local cluster")
    parser.add_argument("--assignment-url", help="introducer base URL for local SWIM bootstrap")
    parser.add_argument("--max-cluster-visits", type=int, default=8,
                        help="maximum clusters per placement attempt, including the starting cluster")
    parser.add_argument("--node-spec", help="JSON file describing this worker (id and gpus)")
    parser.add_argument("--advertise-address", help="this node's HTTP base URL for other nodes")
    args = parser.parse_args()
    if (args.assignment_db is None) != (args.local_cluster_size is None):
        parser.error("--assignment-db and --local-cluster-size must be provided together")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = json.loads(Path(args.cluster).read_text())
    if args.design:
        config["design"] = args.design
    if args.membership:
        config = with_membership(config, args.membership)
    runtime = load_runtime(
        config,
        args.node,
        execution_scale=args.execution_scale,
        fault_injection=args.allow_fault_injection,
        leave_grace=args.leave_grace,
        assignment_store=(SQLiteAssignments(args.assignment_db, args.local_cluster_size)
                          if args.assignment_db is not None else None),
        assignment_url=args.assignment_url,
        max_cluster_visits=args.max_cluster_visits,
        node_spec=json.loads(Path(args.node_spec).read_text()) if args.node_spec else None,
        advertised_address=args.advertise_address,
    )
    uvicorn.run(create_app(runtime), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

"""
Run one node as an HTTP service.

Each process hosts one `Node`. Messages travel as `torchsched.codec` bytes
in `POST /messages`, with the sender in the `X-Torch-Sender` header. A
single task feeds events to the node one at a time, so the node's
one-event-at-a-time guarantee holds just as in the simulator.

Run a node from a cluster config (see `torchsched.clusters.from_config`):

    python -m torchsched.runtime.http --cluster deploy/cluster.json --design centralized --node coordinator

The config's `"addresses"` maps node ids to base URLs. With static
membership it must list every member a node counts (with cells, its own
cell) and its links. With dynamic membership a node needs only its own
address (which membership advertises) and those of its introducers, entry
points and initial links; it learns the rest from membership. A node also
sends its own address with every message, so a node in another cell that
contacts it can be answered (`HttpRuntime.learn_address`). `--design` overrides the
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
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from random import Random
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response

from torchsched.clusters import from_config, with_membership
from torchsched.codec import decode, encode, from_data, to_data
from torchsched.membership.static import StaticMembership
from torchsched.node import Node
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
    JobSubmitted,
    Leave,
    Received,
    TimerFired,
)
from torchsched.types.messages import Message
from torchsched.types.models import Job, NodeId, ReservationId

log = logging.getLogger(__name__)

SENDER_HEADER = "X-Torch-Sender"
# The sender's own base URL, so the receiver can answer a node it has no
# other way to find (see `HttpRuntime.learn_address`).
SENDER_ADDRESS_HEADER = "X-Torch-Sender-Address"


class HttpRuntime:
    """
    Drives one node with real time, real timers, and HTTP messages.

    `addresses` maps node ids to base URLs; nodes missing there are looked
    up in membership (`Node.address_of`), then among the addresses senders
    gave (`learn_address`). A message to a node with no known address, or
    one whose POST fails, is dropped and counted in `send_failures`, like a
    message lost on the network. `execution_scale` multiplies every job's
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
        learned_limit: int = 256,
    ):
        if execution_scale <= 0:
            raise ValueError("execution_scale must be positive")
        if leave_grace < 0:
            raise ValueError("leave_grace must be nonnegative")
        if learned_limit < 1:
            raise ValueError("learned_limit must be positive")
        self.leave_grace = leave_grace
        self.learned_limit = learned_limit
        # sender -> base URL, from `SENDER_ADDRESS_HEADER`, oldest first
        self._learned: OrderedDict[NodeId, str] = OrderedDict()
        self.left = False  # left the cluster: no longer handles events
        self.node = node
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
        self._queue = asyncio.Queue()
        self._consumer = asyncio.create_task(self._consume())
        self.deliver(Boot())

    async def leave(self) -> None:
        """
        Leave the cluster gracefully: deliver `Leave`, keep running for
        `leave_grace` seconds, then stop handling events. Does nothing if
        the node already left.
        """
        if self.left or not self.started:
            return
        self.deliver(Leave())
        await asyncio.sleep(self.leave_grace)
        self.left = True
        for handle in self._timers.values():
            handle.cancel()
        self._timers.clear()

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

    def own_address(self) -> str | None:
        """
        The base URL this node tells the nodes it sends to.
        """
        return self.addresses.get(self.node_id) or self.node.ctx.address

    def learn_address(self, node_id: NodeId, url: str) -> None:
        """
        Remember the address a sender gave, to answer it with. A node in
        another cell that forwards a job to us, or probes us as a contact,
        is not one of our members, so membership cannot say where it is.
        Senders we can already find (in the config, or in membership) are
        not kept. At most `learned_limit` are, the most recently heard from,
        so the table does not grow with the cluster. The cluster is trusted:
        a sender can claim any address.
        """
        if not url.startswith(("http://", "https://")):
            return
        if node_id in self.addresses or self.node.address_of(node_id):
            return
        self._learned.pop(node_id, None)
        self._learned[node_id] = url.rstrip("/")
        while len(self._learned) > self.learned_limit:
            self._learned.popitem(last=False)

    async def _send(self, to: NodeId, msg: Message) -> None:
        kind = type(msg).__name__
        url = self.addresses.get(to) or self.node.address_of(to) or self._learned.get(to)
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
            if (own := self.own_address()) is not None:
                headers[SENDER_ADDRESS_HEADER] = own
            response = await self._client.post(f"{url}/messages", content=body, headers=headers)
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
        return {
            "node_id": self.node_id,
            "uptime": self.now() - self._started_at,
            "messages_sent": dict(self.messages_sent),
            "bytes_sent": dict(self.bytes_sent),
            "messages_received": dict(self.messages_received),
            "send_failures": dict(self.send_failures),
            "dropped": dict(self.dropped),
            "observations": len(self.observations),
            "learned_addresses": len(self._learned),
            "left": self.left,
            "members": {
                node_id: to_data(member)
                for node_id, member in sorted(self.node.membership.view().items())
            },
        }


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
        runtime.messages_received[type(msg).__name__] += 1
        if (address := request.headers.get(SENDER_ADDRESS_HEADER)) is not None:
            runtime.learn_address(sender, address)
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
        if not runtime.left:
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


def needed_addresses(node: Node) -> set[NodeId]:
    """
    The nodes whose addresses `node` must be given in the config.

    With static membership: itself, every member it counts (with cells, its
    own cell) and its links. With dynamic membership: itself, its
    introducers and entry points, its initial links, and the coordinator if
    there is one; the rest it learns from membership, or from the address a
    sender gives (`HttpRuntime.learn_address`).
    """
    membership = node.membership
    if isinstance(membership, StaticMembership):
        return {node.node_id, *membership.view(), *membership.links()}
    needed = {
        node.node_id,
        *getattr(membership, "introducers", ()),
        *getattr(membership, "entry_points", ()),
        *membership.links(),
    }
    if (coordinator := getattr(membership, "coordinator", None)) is not None:
        needed.add(coordinator)
    return needed


def load_runtime(config: Mapping[str, Any], node_id: NodeId, **options) -> HttpRuntime:
    """
    Build `node_id`'s runtime from a cluster config with an `"addresses"` map.

    `node_id` may be a worker or one of the config's joiners.
    """
    joiners = {str(entry["id"]) for entry in config.get("joiners", [])}
    built = from_config(config, include_joiners=node_id in joiners)
    nodes = {node.node_id: node for node in built}
    if node_id not in nodes:
        raise ValueError(f"node {node_id!r} is not in the cluster ({sorted(nodes)})")
    addresses = config.get("addresses", {})
    node = nodes[node_id]
    missing = needed_addresses(node) - set(addresses)
    if missing:
        raise ValueError(f"no address for {sorted(missing)}")
    if node.rebuild is not None:
        # A restarted process must outrank its earlier self, without
        # storing anything: boot time in milliseconds always grows (with
        # the loosely synchronized clocks staleness already assumes).
        node = node.rebuild(int(time.time() * 1000))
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
    args = parser.parse_args()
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
    )
    uvicorn.run(create_app(runtime), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

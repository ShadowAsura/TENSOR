"""
Submit a seeded workload to a running TENSOR cluster and check the results.

Start a cluster first (see compose.yaml in this folder), then run from the
repository root with the same design:

    python -m deploy.demo --cluster deploy/cluster.json --trace trace.tsv --design centralized
    python -m deploy.demo --cluster deploy/cluster.json --trace trace.tsv --design gossip \\
        --load 0.9 --duration 40 --seed 3

The jobs are `tensor-sweep`'s: requests drawn from the serving trace with
Poisson arrivals, offering `--load` to this cluster's GPUs for `--duration`
workload seconds. The trace is not in the repository; see
experiments/README.md for how to download and prepare it.

Jobs are submitted at their workload arrival times multiplied by
`--execution-scale` (keep it equal to the cluster's TENSOR_EXECUTION_SCALE).
The demo waits until every job completes, checks that every GPU is free
again and that no message failed while it ran, and prints per-job results
and the traffic it caused. Counters are compared with a snapshot taken just
before submitting, so startup traffic (for example, gossip to peers that
were not up yet) does not count. Job ids carry a per-run prefix, because
schedulers remember finished jobs and would ignore reused ids, so the demo
can run again on the same cluster. It exits nonzero if any check fails.

`--scenario FILE` injects the faults a scenario file describes (the format
is that of `tensorsched/src/scenarios.rs`; examples are in deploy/scenarios). Its times are
workload seconds, scaled by `--execution-scale` like arrivals, and random
crashes are picked with `--seed`:

    python -m deploy.demo --cluster deploy/cluster.json --trace trace.tsv --design gossip \\
        --scenario deploy/scenarios/crash-restart.json

* A crash kills the node's container (`docker compose kill`, so the whole
  node goes down at once); a restart starts it again with empty state.
  Just before each kill the demo saves the node's jobs, observations and
  counters (`GET /jobs`, `/observations`, `/metrics`), which live in memory.
  Jobs that reach the node between that save and its death are found from
  the other observations: their latest one shows the dead node owning them.
* A partition disconnects the nodes' containers from the cluster network
  (and connects a group of several to a network of its own), so they keep
  running but cannot reach, or be reached by, anyone else. The demo cannot
  reach them either until the partition heals, so here every partition
  must heal, and a node cannot crash while it is cut off.
* Losses are installed on every node with `PUT /faults` (the cluster must
  run with `--allow-fault-injection`, as compose.yaml does) and cleared
  when the demo ends.
* A join starts the node's container (`docker compose up -d`; it must be
  one of the config's `joiners`, with the same GPUs). A leave asks the
  node to leave (`POST /leave`); jobs it still holds once it has left are
  reported as lost with it. Both need dynamic membership: start the
  cluster with TENSOR_MEMBERSHIP=swim (or registry for centralized) and
  pass the same `--membership` here.

Jobs are submitted only to nodes the scenario never crashes, cuts off,
adds or removes.

`--backend ssh` runs the same scenarios against VMs from `deploy/aws`
(`--cluster deploy/aws/out/cluster.json`) instead of Compose: crashes and
restarts become `docker kill` and `docker start` over SSH, and message
losses and leaves work as before. Partitions and joins need Compose.

`--results FILE` writes the run's metrics as JSON, named like the rows
`tensor-sweep` writes, so a cluster run lines up with a simulated one.
Use `--execution-scale 1` for that: times are wall-clock seconds, so a
scaled run is not comparable with the simulator.
Jobs a crashed node's scheduler held (forwarded to it) are lost with it, as
there is no retry policy yet; they are reported but not counted as
failures. Failed sends are expected with crashes and partitions, as are
dropped messages with losses; both are reported.

The seeded workload, scenario parsing and validation, and random crashes
come from `tensor-tools`, a binary of the Rust crate, so the demo and the
simulator share one implementation. Build it once from the repository root
(or point TENSOR_BIN_DIR at a directory holding it):

    cargo build --release --manifest-path tensorsched/Cargo.toml

The demo needs only httpx and the standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

import httpx

COUNTERS = ("messages_sent", "bytes_sent", "send_failures", "dropped")
SEND_TIMEOUT = 5.0  # HttpRuntime's default request timeout
LEAVE_GRACE = 2.0  # HttpRuntime's default leave grace


BUILD_HINT = "cargo build --release --manifest-path tensorsched/Cargo.toml"


def percentile(values: Sequence[float], percent: float) -> float:
    """
    Linearly interpolated percentile, with no input mutation.
    """
    if not values:
        raise ValueError("percentile needs at least one value")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


class ToolError(Exception):
    """
    A `tensor-tools` binary that is missing, or that rejected its input.
    """


def find_tool(name: str = "tensor-tools") -> str:
    """
    The path of a binary of the Rust crate: in $TENSOR_BIN_DIR, else in
    tensorsched/target/release/, else on the PATH.
    """
    candidates = []
    if os.environ.get("TENSOR_BIN_DIR"):
        candidates.append(Path(os.environ["TENSOR_BIN_DIR"]) / name)
    candidates.append(Path(__file__).resolve().parent.parent / "tensorsched/target/release" / name)
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    if found := shutil.which(name):
        return found
    raise ToolError(
        f"cannot find the {name} binary (looked in "
        f"{', '.join(str(c.parent) for c in candidates)} and on the PATH); "
        f"build it with: {BUILD_HINT}"
    )


def run_tool(*args: str, stdin: str | None = None) -> dict:
    """
    Run `tensor-tools` and return its JSON output. A failure raises ToolError
    with the tool's own message.
    """
    done = subprocess.run(
        [find_tool(), *args], input=stdin, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        message = done.stderr.strip().removeprefix("tensor-tools: error: ").split("\n\n")[0]
        raise ToolError(message or f"tensor-tools exited with {done.returncode}")
    return json.loads(done.stdout)


@dataclass(frozen=True)
class Submission:
    """
    One job of the workload: `job` is the `POST /jobs` body.
    """

    at: float
    job: dict


@dataclass(frozen=True)
class Crash:
    node: str
    at: float
    restart_at: float | None


@dataclass(frozen=True)
class Partition:
    nodes: frozenset[str]
    at: float
    heal_at: float | None

    def active(self, time: float) -> bool:
        return self.at <= time and (self.heal_at is None or time < self.heal_at)


@dataclass(frozen=True)
class Join:
    node: str
    at: float
    gpus: list[dict]


@dataclass(frozen=True)
class Leave:
    node: str
    at: float


@dataclass
class Scenario:
    """
    A resolved scenario, as `tensor-tools scenario` prints it. `losses` are
    the `PUT /faults` entries, in scenario seconds.
    """

    crashes: list[Crash] = field(default_factory=list)
    partitions: list[Partition] = field(default_factory=list)
    losses: list[dict] = field(default_factory=list)
    joins: list[Join] = field(default_factory=list)
    leaves: list[Leave] = field(default_factory=list)
    crashed: frozenset[str] = frozenset()
    partitioned: frozenset[str] = frozenset()
    joined: frozenset[str] = frozenset()
    nodes: frozenset[str] = frozenset()

    @classmethod
    def from_data(cls, data: dict) -> "Scenario":
        return cls(
            crashes=[Crash(**c) for c in data["crashes"]],
            partitions=[
                Partition(frozenset(p["nodes"]), p["at"], p["heal_at"]) for p in data["partitions"]
            ],
            losses=data["losses"],
            joins=[Join(**j) for j in data["joins"]],
            leaves=[Leave(**e) for e in data["leaves"]],
            crashed=frozenset(data["crashed"]),
            partitioned=frozenset(data["partitioned"]),
            joined=frozenset(data["joined"]),
            nodes=frozenset(data["nodes"]),
        )


def load_workload(
    config: dict, trace: str, seed: int, load: float, duration: float, speedup: float
) -> list[Submission]:
    """
    The jobs `tensor-sweep` generates for a cluster with `config`'s workers.
    """
    data = run_tool(
        "workload", "--trace", trace, "--load", str(load), "--duration", str(duration),
        "--seed", str(seed), "--parallel-speedup", str(speedup),
        stdin=json.dumps(config),
    )
    return [Submission(s["at"], s["job"]) for s in data["submissions"]]


def ingress_order(seed: int, nodes: list[str]) -> list[str]:
    """
    The order jobs enter the nodes, the same seeded shuffle `tensor-sweep` uses.
    """
    return run_tool("ingress", "--seed", str(seed), "--nodes", ",".join(nodes))["ingress"]


def resolve_scenario(path: str, seed: int, workers: list[str], horizon: float) -> Scenario:
    """
    Load and validate a scenario file; random crashes hit `workers`, within
    the workload's `horizon` unless the scenario sets a window.
    """
    data = run_tool(
        "scenario", path, "--seed", str(seed), "--nodes", ",".join(workers), "--horizon", str(horizon)
    )
    return Scenario.from_data(data)


def with_membership(config: dict, kind: str) -> dict:
    """
    `config` with its design's membership set to `kind` (static, swim or
    registry), by the Rust crate's own rule.
    """
    return run_tool("membership", kind, stdin=json.dumps(config))


def new_client() -> httpx.Client:
    """
    A client that never reuses connections. Nodes close idle keep-alive
    connections after a few seconds, and over a real network a request that
    reuses one just as it closes fails with "Server disconnected".
    """
    headers = {}
    # The demo injects faults and makes nodes leave, which takes the admin
    # token on clusters that have one.
    if token := os.environ.get("TENSOR_ADMIN_TOKEN") or os.environ.get("TENSOR_AUTH_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(timeout=5, limits=httpx.Limits(max_keepalive_connections=0), headers=headers)


def fail(message: str) -> None:
    print(f"FAILED: {message}", file=sys.stderr)
    sys.exit(1)


def healthy(client: httpx.Client, urls: dict[str, str], timeout: float) -> set[str]:
    """
    Wait up to `timeout` seconds for `urls` to report healthy; return the
    nodes that did not.
    """
    deadline = time.monotonic() + timeout
    pending = dict(urls)
    while pending:
        for node_id, url in list(pending.items()):
            try:
                if client.get(f"{url}/health").json().get("ok"):
                    del pending[node_id]
            except (httpx.HTTPError, ValueError):
                pass
        if not pending or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    return set(pending)


def wait_healthy(client: httpx.Client, urls: dict[str, str], timeout: float) -> None:
    if unhealthy := healthy(client, urls, timeout):
        fail(f"nodes not healthy: {sorted(unhealthy)}")


def counters(client: httpx.Client, url: str) -> dict[str, Counter]:
    """
    One node's messages sent, bytes sent, send failures and injected drops,
    by kind.
    """
    response = client.get(f"{url}/metrics")
    response.raise_for_status()
    metrics = response.json()
    return {key: Counter(metrics[key]) for key in COUNTERS}


def node_observations(client: httpx.Client, url: str) -> list[dict]:
    response = client.get(f"{url}/observations")
    response.raise_for_status()
    return response.json()["observations"]


class ScenarioRunner:
    """
    Inject a resolved scenario's faults into the Compose cluster: losses up
    front, then crashes, restarts, partitions and heals at their times, in
    a background thread.
    """

    def __init__(
        self,
        scenario: Scenario,
        urls: dict[str, str],
        compose: str,
        scale: float,
        seed: int,
        control=None,
    ):
        self.scenario = scenario
        self.urls = urls
        self.compose = ["docker", "compose", "-f", compose]
        # With a control (`deploy.cloud.SshControl`), crashes and restarts go
        # over SSH to VMs; without one they go to Docker Compose.
        self.control = control
        self.scale = scale
        self.seed = seed
        events: list[tuple[float, str, object]] = []
        for crash in scenario.crashes:
            events.append((crash.at, "crash", crash.node))
            if crash.restart_at is not None:
                events.append((crash.restart_at, "restart", crash.node))
        for index, partition in enumerate(scenario.partitions):
            events.append((partition.at, "cut", index))
            assert partition.heal_at is not None
            events.append((partition.heal_at, "heal", index))
        for join in scenario.joins:
            events.append((join.at, "join", join.node))
        for leave in scenario.leaves:
            events.append((leave.at, "leave", leave.node))
        # At equal times, heal and restart before cutting and crashing.
        order = {"heal": 0, "restart": 1, "join": 2, "cut": 3, "leave": 4, "crash": 5}
        self.events = sorted(events, key=lambda e: (e[0], order[e[1]]))
        self.down: set[str] = set()  # crashed, not restarted
        # node -> wall-clock times it was killed, kept after a restart
        self.kills: dict[str, list[float]] = {}
        self.cut: set[str] = set()  # partitioned, not healed
        self.left: dict[str, float] = {}  # node -> when it was asked to leave
        self.joined: set[str] = set()
        self.lost_with: dict[str, str] = {}  # job id -> the node whose scheduler held it
        self.saved_observations: list[dict] = []
        self.saved_counters: dict[str, dict[str, Counter]] = {
            node_id: {key: Counter() for key in COUNTERS} for node_id in scenario.crashed
        }
        self.errors: list[str] = []
        self._active: dict[int, str | None] = {}  # partition index -> its own network
        self._containers: dict[str, str] = {}
        self._network = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        """
        Install losses on every node and start the clock: scenario time 0
        is now.
        """
        self._started = time.monotonic()
        self._wall_start = time.time()
        if self.scenario.partitions:
            self._find_containers()
        with new_client() as client:
            for node_id in self.urls:
                self._install_losses(client, node_id)
        self._thread.start()

    def join(self) -> None:
        self._thread.join()

    def check_crashes(self, seen: list[dict], settle: float = 10.0, skew: float = 0.1) -> None:
        """
        Record jobs that died with a crashed node but were missing from the
        jobs saved just before the kill: jobs it was handed, or worked on,
        between the save and its death. The node may have restarted since.

        A job's owner is told by its latest observation: the node it was
        forwarded to, else the node that observed it. The job is lost if
        that node was killed after the observation (give or take `skew`
        between clocks). Wait `settle` seconds after the kill first, because
        a sender that never got a handoff's acknowledgement takes the job
        back, and any owner still alive shows later activity.
        """
        latest: dict[str, dict] = {}
        for o in sorted(seen, key=lambda o: o["time"]):
            latest[o["metric"]["job_id"]] = o
        now = time.time()
        for job_id, o in latest.items():
            if o["type"] == "JobCompleted":
                continue
            owner = o["metric"]["to"] if o["type"] == "JobForwarded" else o["node_id"]
            if any(
                o["time"] <= killed + skew and now - killed > settle
                for killed in self.kills.get(owner, ())
            ):
                self.lost_with.setdefault(job_id, owner)

    def check_left(self, client: httpx.Client, grace: float) -> None:
        """
        Record the jobs that nodes which have finished leaving still hold.
        """
        for node_id, at in self.left.items():
            if time.monotonic() - at > grace + 1:
                for job_id in client.get(f"{self.urls[node_id]}/jobs").json()["jobs"]:
                    self.lost_with.setdefault(job_id, node_id)

    @property
    def finished(self) -> bool:
        """
        Whether every event has happened.
        """
        return not self._thread.is_alive()

    def cleanup(self) -> None:
        """
        Stop, heal any partition still in place, and clear losses. Crashed
        nodes stay down.
        """
        self._stop.set()
        if self._thread.ident is not None:  # start() may have failed before it
            self._thread.join(timeout=30)
        for index in list(self._active):
            try:
                self._heal(index)
            except (subprocess.CalledProcessError, OSError) as error:
                print(f"could not heal partition {index}: {error}", file=sys.stderr)
        if self.scenario.losses:
            with new_client() as client:
                for node_id, url in self.urls.items():
                    if node_id not in self.down:
                        try:
                            client.put(f"{url}/faults", json={"losses": []})
                        except httpx.HTTPError:
                            pass

    def _run(self) -> None:
        for at, action, target in self.events:
            delay = self._started + at * self.scale - time.monotonic()
            if self._stop.wait(max(delay, 0)):
                return
            try:
                match action:
                    case "crash":
                        self._save(str(target))
                        self._kill(str(target))
                        self.down.add(str(target))
                        self.kills.setdefault(str(target), []).append(time.time())
                        label = f"crashed {target}"
                    case "restart":
                        self._start(str(target))
                        self.down.discard(str(target))
                        self._after_restart(str(target))
                        label = f"restarted {target}"
                    case "join":
                        self._docker_compose("up", "-d", "--no-deps", str(target))
                        self._after_restart(str(target))
                        self.joined.add(str(target))
                        label = f"{target} joined"
                    case "leave":
                        with new_client() as client:
                            client.post(f"{self.urls[str(target)]}/leave").raise_for_status()
                        self.left[str(target)] = time.monotonic()
                        label = f"{target} is leaving"
                    case "cut":
                        self._cut(int(target))
                        label = f"cut off {self._names(int(target))}"
                    case _:
                        self._heal(int(target))
                        label = f"healed {self._names(int(target))}"
            except (httpx.HTTPError, subprocess.SubprocessError, RuntimeError, OSError) as error:
                self.errors.append(f"{action} {target}: {error}")
                return
            print(f"{label} at +{time.monotonic() - self._started:.2f} s")

    def _names(self, index: int) -> str:
        return ", ".join(sorted(self.scenario.partitions[index].nodes))

    def _save(self, node_id: str) -> None:
        url = self.urls[node_id]
        with new_client() as client:
            # A node crashing again soon after a restart may still be booting.
            if healthy(client, {node_id: url}, timeout=30):
                raise OSError(f"{node_id} is not healthy, so its state cannot be saved")
            for job_id in client.get(f"{url}/jobs").json()["jobs"]:
                self.lost_with[job_id] = node_id
            self.saved_observations += node_observations(client, url)
            for key, counter in counters(client, url).items():
                self.saved_counters[node_id][key] += counter

    def _after_restart(self, node_id: str) -> None:
        """
        A restarted node has forgotten its injected losses; install them
        again once it is up.
        """
        if not self.scenario.losses:
            return
        with new_client() as client:
            if healthy(client, {node_id: self.urls[node_id]}, timeout=30):
                raise OSError(f"{node_id} did not come back up")
            self._install_losses(client, node_id)

    def _install_losses(self, client: httpx.Client, node_id: str) -> None:
        """
        Send the scenario's losses to `node_id`, with scenario times turned
        into wall-clock times.
        """
        if not self.scenario.losses:
            return
        losses = []
        for loss in self.scenario.losses:
            data = dict(loss)
            data["start"] = self._wall_start + loss["start"] * self.scale
            if loss.get("end") is not None:
                data["end"] = self._wall_start + loss["end"] * self.scale
            losses.append(data)
        seed = self.seed * 1000 + sorted(self.urls).index(node_id)
        response = client.put(f"{self.urls[node_id]}/faults", json={"losses": losses, "seed": seed})
        if response.status_code == 403:
            raise OSError(f"{node_id} runs without --allow-fault-injection")
        response.raise_for_status()

    def _find_containers(self) -> None:
        nodes = self.scenario.partitioned
        for node_id in sorted(nodes):
            output = self._docker_compose("ps", "-q", node_id)
            self._containers[node_id] = output.strip()
        first = self._containers[min(nodes)]
        networks = self._docker(
            "inspect", "-f", "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}", first
        ).split()
        if len(networks) != 1:
            raise OSError(f"expected one cluster network, found {networks}")
        self._network = networks[0]

    def _cut(self, index: int) -> None:
        partition: Partition = self.scenario.partitions[index]
        own = None
        if len(partition.nodes) > 1:
            own = f"tensor-partition-{index}-{int(self._wall_start)}"
            self._docker("network", "create", own)
        self._active[index] = own
        for node_id in sorted(partition.nodes):
            self._docker("network", "disconnect", self._network, self._containers[node_id])
            if own is not None:
                self._docker(
                    "network", "connect", "--alias", node_id, own, self._containers[node_id]
                )
            self.cut.add(node_id)

    def _heal(self, index: int) -> None:
        own = self._active.pop(index)
        for node_id in sorted(self.scenario.partitions[index].nodes):
            container = self._containers[node_id]
            # Join the cluster network before leaving the group's own, so the
            # node is never on no network at all.
            self._docker("network", "connect", "--alias", node_id, self._network, container)
            if own is not None:
                self._docker("network", "disconnect", own, container)
            self.cut.discard(node_id)
        if own is not None:
            self._docker("network", "rm", own)

    def _kill(self, node_id: str) -> None:
        if self.control is not None:
            self.control.kill(node_id)
        else:
            self._docker_compose("kill", node_id)

    def _start(self, node_id: str) -> None:
        if self.control is not None:
            self.control.restart(node_id)
        else:
            self._docker_compose("start", node_id)

    def _docker_compose(self, *command: str) -> str:
        return self._docker(*self.compose[1:], *command)

    def _docker(self, *command: str) -> str:
        done = subprocess.run(["docker", *command], check=True, capture_output=True, text=True)
        return done.stdout


def check_scenario(
    parser: argparse.ArgumentParser,
    scenario: Scenario,
    nodes: list[str],
    joiners: dict[str, dict],
    dynamic: bool,
) -> None:
    """
    Reject what the demo cannot do: unknown nodes, partitions that never
    heal, crashes of a node while it is cut off, and joins that do not
    match the config's joiners.
    """
    if unknown := scenario.nodes - set(nodes) - scenario.joined:
        parser.error(f"the scenario names nodes this design does not run: {sorted(unknown)}")
    if (scenario.joins or scenario.leaves) and not dynamic:
        parser.error("joins and leaves need dynamic membership; pass --membership")
    for join in scenario.joins:
        entry = joiners.get(join.node)
        if entry is None:
            parser.error(f"{join.node} is not one of the config's joiners")
        if [(g["gpu_type"], g["count"], g["vram_gb"]) for g in entry["gpus"]] != [
            (g["gpu_type"], g["count"], g["vram_gb"]) for g in join.gpus
        ]:
            parser.error(f"{join.node}'s GPUs differ between the scenario and the config")
    for partition in scenario.partitions:
        if partition.heal_at is None:
            parser.error("every partition needs a heal_at: the demo must reach cut-off nodes")
        for crash in scenario.crashes:
            if crash.node in partition.nodes and partition.active(crash.at):
                parser.error(f"{crash.node} crashes while cut off; its state could not be saved")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cluster", required=True, help="cluster config JSON")
    parser.add_argument("--design", help="override the config's design")
    parser.add_argument(
        "--membership",
        choices=("static", "swim", "registry"),
        help="the membership the cluster runs (its TENSOR_MEMBERSHIP)",
    )
    parser.add_argument("--trace", required=True, help="the serving trace (experiments/prepare_trace.py)")
    parser.add_argument("--load", type=float, default=0.9, help="offered load, as in tensor-sweep")
    parser.add_argument("--duration", type=float, default=20.0, help="workload seconds of arrivals")
    parser.add_argument("--parallel-speedup", type=float, default=1.8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--execution-scale", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds to wait for jobs")
    parser.add_argument("--scenario", help="scenario file of faults")
    parser.add_argument(
        "--compose", default="deploy/compose.yaml", help="Compose file of the cluster"
    )
    parser.add_argument(
        "--backend",
        choices=("compose", "ssh"),
        default="compose",
        help="how scenarios crash and restart nodes: Docker Compose, or SSH to VMs",
    )
    parser.add_argument("--ssh-key", help="ssh private key, for --backend ssh")
    parser.add_argument("--results", type=Path, help="write the run's metrics here (JSON)")
    args = parser.parse_args()

    config = json.loads(Path(args.cluster).read_text())
    if args.design:
        config["design"] = args.design
    if not config.get("design"):
        parser.error("the config has no design; pass --design")
    if args.membership:
        try:
            config = with_membership(config, args.membership)
        except ToolError as error:
            parser.error(str(error))
    dynamic = args.membership in ("swim", "registry")
    joiners = {entry["id"]: entry for entry in config.get("joiners", [])}
    workers = [worker["id"] for worker in config["workers"]]
    if config["design"] == "centralized":
        targets = [config.get("centralized", {}).get("coordinator", "coordinator")]
        nodes = workers + targets
    else:
        targets = nodes = workers
    # The config may publish nodes this design does not run (the coordinator).
    urls = {node_id: config["published"][node_id] for node_id in nodes}

    run = f"{int(time.time()) % 100_000:05d}"
    try:
        workload = [
            Submission(s.at, {**s.job, "job_id": f"{run}-{s.job['job_id']}"})
            for s in load_workload(
                config, args.trace, args.seed, args.load, args.duration, args.parallel_speedup
            )
        ]
    except ToolError as error:
        parser.error(str(error))
    job_ids = {submission.job["job_id"] for submission in workload}

    runner = None
    scenario = Scenario()
    if args.scenario is not None:
        # Random crashes hit workers only, as in the simulator experiments.
        try:
            scenario = resolve_scenario(
                args.scenario, args.seed, workers, workload[-1].at if workload else 0.0
            )
        except ToolError as error:
            parser.error(str(error))
        check_scenario(parser, scenario, nodes, joiners, dynamic)
        if args.backend == "ssh":
            if scenario.partitions or scenario.joins:
                parser.error("--backend ssh supports crashes, losses and leaves, not partitions or joins")
            if not config.get("ssh"):
                parser.error("the config has no 'ssh' map; use the file deploy/aws writes")
        nodes += sorted(scenario.joined)
        urls.update({node_id: config["published"][node_id] for node_id in scenario.joined})
        affected = scenario.crashed | scenario.partitioned | scenario.joined
        affected |= {leave.node for leave in scenario.leaves}
        targets = [node_id for node_id in targets if node_id not in affected]
        if not targets:
            parser.error("the scenario crashes or cuts off every node jobs are submitted to")
        control = None
        if args.backend == "ssh":
            from deploy.cloud import SshControl

            control = SshControl(config["ssh"], key=args.ssh_key)
        runner = ScenarioRunner(
            scenario, urls, args.compose, args.execution_scale, args.seed, control
        )
        for crash in scenario.crashes:
            restart = f", restart at {crash.restart_at:.1f}" if crash.restart_at else ""
            print(f"scenario: crash {crash.node} at {crash.at:.1f}{restart} (workload s)")
    down = runner.down if runner else set()

    def observations(client: httpx.Client) -> list[dict]:
        """
        What every node recorded about this run's jobs, including what
        crashed nodes recorded before they went down.
        """
        found = list(runner.saved_observations) if runner else []
        for node_id, url in urls.items():
            try:
                found += node_observations(client, url)
            except httpx.HTTPError:
                if node_id not in scenario.crashed | scenario.partitioned | scenario.joined:
                    raise
        return [o for o in found if o["metric"].get("job_id") in job_ids]

    with new_client() as client:
        initial = {n: u for n, u in urls.items() if n not in scenario.joined}
        wait_healthy(client, initial, timeout=60)
        print(f"{config['design']} cluster healthy: {', '.join(urls)}")
        if config["design"] in ("gossip", "periodic"):
            time.sleep(2 * config[config["design"]]["interval"])  # let views fill in

        before = {
            node_id: counters(client, url) if node_id in initial else {}
            for node_id, url in urls.items()
        }
        try:
            started = time.monotonic()
            if runner:
                try:
                    runner.start()
                except (httpx.HTTPError, subprocess.CalledProcessError, OSError) as error:
                    fail(f"starting the scenario: {error}")
            targets = ingress_order(args.seed, targets)
            for index, submission in enumerate(workload):
                delay = started + submission.at * args.execution_scale - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                target = targets[index % len(targets)]
                response = client.post(f"{urls[target]}/jobs", json=submission.job)
                if response.status_code != 202:
                    fail(f"submitting {submission.job["job_id"]} to {target}: {response.text}")
            print(f"submitted {len(workload)} jobs (ids {run}-job-N) to {', '.join(targets)}")

            deadline = time.monotonic() + args.timeout
            while True:
                if runner and runner.errors:
                    fail("; ".join(runner.errors))
                if runner:
                    runner.check_left(client, LEAVE_GRACE)
                seen = observations(client)
                if runner:
                    runner.check_crashes(seen)
                completed = {o["metric"]["job_id"] for o in seen if o["type"] == "JobCompleted"}
                failed = [o for o in seen if o["type"] == "JobFailed"]
                if failed:
                    fail(f"jobs failed: {failed}")
                lost = (set(runner.lost_with) & job_ids) - completed if runner else set()
                if (runner is None or runner.finished) and completed | lost == job_ids:
                    break
                if time.monotonic() > deadline:
                    fail(
                        f"only {len(completed)} of {len(workload)} jobs completed, {len(lost)} lost"
                    )
                time.sleep(0.25)
            if runner:
                runner.join()
                if runner.errors:
                    fail("; ".join(runner.errors))
                wait_healthy(client, {n: u for n, u in urls.items() if n not in down}, 60)
                time.sleep(LEAVE_GRACE + 1)
                runner.check_left(client, LEAVE_GRACE)
                if scenario.partitions:
                    # A send in flight when a partition healed can take a full
                    # request timeout to fail; count it in this run.
                    time.sleep(SEND_TIMEOUT + 1)
                seen = observations(client)  # cut-off nodes are reachable again
        finally:
            if runner:
                runner.cleanup()

        lease_seconds = float(config.get("lease_seconds", 30.0))
        report(
            client,
            run,
            workload,
            seen,
            lost,
            runner,
            urls,
            workers,
            before,
            scenario,
            lease_seconds,
            results=args.results,
            meta={
                "design": config["design"],
                "membership": args.membership or "static",
                "seed": args.seed,
                "execution_scale": args.execution_scale,
                "backend": args.backend,
                "nodes": len(config["workers"]),
                **cell_meta(config),
                "load": args.load,
                "duration": args.duration,
                "parallel_speedup": args.parallel_speedup,
                "gpu_capacity": sum(
                    group["count"] for worker in config["workers"] for group in worker["gpus"]
                ),
            },
        )


def cell_meta(config: dict) -> dict:
    """
    The cell layout of `config`'s design, for result files; empty if flat.
    """
    options = config.get(config["design"], {})
    if options.get("topology") != "cells":
        return {}
    return {"cells": options["cells"], "contacts": options.get("contacts", 5)}


def metrics_row(
    workload,
    seen: list[dict],
    lost,
    *,
    sent: int,
    size: int,
    gpu_capacity: int,
    **meta,
) -> dict:
    """
    One run's metrics, named like the rows `tensor-sweep` writes.

    Times come from the nodes' wall clocks, so keep them synchronized (NTP).
    Arrival is when the first node accepted the job. A job's run is its last
    start on the worker that completed it, and its completion time is
    measured from arrival to that completion. Jobs lost with a crashed node
    are left out and counted in `lost`.
    """
    accepted = {o["metric"]["job_id"]: o["time"] for o in seen if o["type"] == "JobAccepted"}
    finished = {
        o["metric"]["job_id"]: o for o in seen if o["type"] == "JobCompleted"
    }
    jobs = {s.job["job_id"]: s.job for s in workload}
    starts: dict[str, float] = {}
    held: dict[str, int] = {}  # GPUs, which depend on the type a job ran on
    for o in sorted(seen, key=lambda o: o["time"]):
        finish = finished.get(o["metric"].get("job_id"))
        if (
            o["type"] == "JobStarted"
            and finish
            and o["metric"]["worker"] == finish["metric"]["worker"]
        ):
            job_id = o["metric"]["job_id"]
            starts[job_id] = o["time"]
            job = jobs[job_id]
            held[job_id] = job.get("gpus_by_type", {}).get(o["metric"]["gpu_type"], job["gpu_count"])
    done = [j for j in finished if j in accepted and j in starts]
    delays = [starts[j] - accepted[j] for j in done]
    completions = [finished[j]["time"] - accepted[j] for j in done]
    makespan = max(finished[j]["time"] for j in done) - min(accepted[j] for j in done)
    busy = sum(held[j] * (finished[j]["time"] - starts[j]) for j in done)
    return {
        **meta,
        "jobs": len(workload),
        "completed": len(done),
        "lost": len(lost),
        "delay": mean(delays),
        "p95_delay": percentile(delays, 95),
        "completion_time": mean(completions),
        "p95_completion_time": percentile(completions, 95),
        "makespan": makespan,
        "throughput": len(done) / makespan,
        "utilization": busy / (gpu_capacity * makespan),
        "rejected": sum(1 for o in seen if o["type"] == "ReservationRejected"),
        "retries": sum(1 for o in seen if o["type"] == "PlacementRetried"),
        "interrupted": sum(1 for o in seen if o["type"] == "JobInterrupted"),
        "messages": sent,
        "traffic_bytes": size,
    }


def report(
    client,
    run,
    workload,
    seen,
    lost,
    runner,
    urls,
    workers,
    before,
    scenario,
    lease_seconds,
    results: Path | None = None,
    meta: dict | None = None,
) -> None:
    """
    Print per-job results, faults and traffic; fail if a GPU is still held
    or, without crashes or partitions, if a send failed.
    """
    down = runner.down if runner else set()
    # A node that left stops handling events, so its GPUs are not checked.
    gone = down | (set(runner.left) if runner else set())
    accepted = {o["metric"]["job_id"]: o for o in seen if o["type"] == "JobAccepted"}
    finishes = {o["metric"]["job_id"]: o for o in seen if o["type"] == "JobCompleted"}
    forwards = Counter(o["metric"]["job_id"] for o in seen if o["type"] == "JobForwarded")
    runs = Counter(o["metric"]["job_id"] for o in seen if o["type"] == "JobStarted")
    # The start of the run that completed: the last start on the worker that
    # finished it.
    starts = {}
    for o in sorted(seen, key=lambda o: o["time"]):
        finish = finishes.get(o["metric"].get("job_id"))
        if (
            o["type"] == "JobStarted"
            and finish
            and o["metric"]["worker"] == finish["metric"]["worker"]
        ):
            starts[o["metric"]["job_id"]] = o
    print(
        f"\n{'job':8s} {'origin':14s} {'worker':14s} {'gpu':6s} {'delay':>7s} "
        f"{'run':>6s} {'fwd':>4s} {'runs':>5s}"
    )
    for submission in workload:
        job_id = submission.job["job_id"]
        short = job_id.removeprefix(f"{run}-")
        if job_id not in finishes:
            holder = runner.lost_with[job_id]
            print(f"{short:8s} {accepted[job_id]['node_id']:14s} lost with {holder}")
            continue
        start, finish = starts.get(job_id), finishes[job_id]
        if start is None:
            # Its StartReply was lost and its JobFinished arrived first.
            print(
                f"{short:8s} {accepted[job_id]['node_id']:14s} "
                f"{finish['metric']['worker']:14s} (start not observed)"
            )
            continue
        print(
            f"{short:8s} {accepted[job_id]['node_id']:14s} {start['metric']['worker']:14s} "
            f"{start['metric']['gpu_type']:6s} {start['time'] - accepted[job_id]['time']:7.3f} "
            f"{finish['time'] - start['time']:6.2f} {forwards[job_id]:4d} {runs[job_id]:5d}"
        )
    delays = [starts[j]["time"] - accepted[j]["time"] for j in starts]
    print(f"\nmean scheduling delay {mean(delays):.3f} s (wall clock, includes network)")
    if runner:
        interrupted = Counter(o["metric"]["reason"] for o in seen if o["type"] == "JobInterrupted")
        abandoned = Counter(o["metric"]["request"] for o in seen if o["type"] == "RequestAbandoned")
        lost_names = sorted(j.removeprefix(f"{run}-") for j in lost)
        print(f"interrupted runs: {sum(interrupted.values())} {dict(interrupted)}")
        print(f"abandoned requests: {sum(abandoned.values())} {dict(abandoned)}")
        print(f"jobs lost with crashed or departed nodes: {len(lost)} {lost_names}")

    # A reservation whose reply was lost holds its GPUs until its lease
    # expires, so with faults wait out a lease before checking.
    deadline = time.monotonic() + (lease_seconds + 5 if runner else 0)
    for worker in [*workers, *(sorted(runner.joined) if runner else [])]:
        if worker in gone:
            continue
        while True:
            status = client.get(f"{urls[worker]}/status").json()["status"]
            capacity = [group["count"] for group in status["spec"]["gpus"]]
            if status["free_gpus"] == capacity:
                break
            if time.monotonic() > deadline:
                fail(f"{worker} still holds GPUs: free {status['free_gpus']} of {capacity}")
            time.sleep(0.5)
    print(
        "every GPU released"
        + (f" (down or left, not checked: {', '.join(sorted(gone))})" if gone else "")
    )

    # A crashed node's counters restart from zero, so its traffic is what it
    # sent before each crash plus what it sent since its last restart.
    totals = {key: Counter() for key in COUNTERS}
    for node_id, url in urls.items():
        current = counters(client, url) if node_id not in down else {}
        saved = runner.saved_counters.get(node_id, {}) if runner else {}
        for key in COUNTERS:
            total = current.get(key, Counter()) + saved.get(key, Counter())
            totals[key] += total - before[node_id].get(key, Counter())
    sent, size, failures, dropped = (totals[key] for key in COUNTERS)
    print(
        f"traffic during the demo: {sum(sent.values())} messages, {sum(size.values()) / 1000:.1f} KB"
    )
    for kind, count in sent.most_common():
        print(f"  {kind:15s} {count:6d}  {size[kind] / 1000:8.1f} KB")
    if scenario.losses:
        print(f"dropped by injected losses: {sum(dropped.values())} {dict(dropped)}")
    if scenario.crashes or scenario.partitions or scenario.leaves or scenario.joins:
        print(
            "failed sends (expected with crashes, partitions, joins and leaves): "
            f"{sum(failures.values())} {dict(failures)}"
        )
    elif failures:
        fail(f"messages failed to send: {dict(failures)}")
    else:
        print("no failed messages")
    if results is not None:
        row = metrics_row(
            workload,
            seen,
            lost,
            sent=sum(sent.values()),
            size=sum(size.values()),
            **(meta or {}),
        )
        results.write_text(json.dumps(row, indent=2) + "\n")
        print(f"wrote {results}")
    print("OK")


if __name__ == "__main__":
    main()

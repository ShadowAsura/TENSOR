"""
Run a TENSOR cluster on VMs, controlled over SSH.

`deploy/aws` creates the VMs and writes `deploy/aws/out/cluster.json`: the
cluster config plus an `"ssh"` map (node id to `user@host`), a `"published"`
map (the URLs this machine reaches the nodes at) and an `"image"`. Each VM
has Docker, the image and `/etc/tensor/cluster.json`. This module starts and
stops the node containers, so one set of VMs can run every design:

    python -m deploy.cloud --config deploy/aws/out/cluster.json launch --design gossip
    python -m deploy.cloud --config deploy/aws/out/cluster.json launch --design centralized
    python -m deploy.cloud --config deploy/aws/out/cluster.json netem --delay-ms 10
    python -m deploy.cloud --config deploy/aws/out/cluster.json stop

`deploy.demo --backend ssh` uses `SshControl` to crash and restart nodes.
This module needs only the standard library; the image it starts holds the
Rust `tensor-node` binary (see tensorsched/README.md).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONTAINER = "tensor"
CLUSTER_FILE = "/etc/tensor/cluster.json"
SSH_OPTIONS = (
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
)  # fmt: skip

Runner = Callable[..., subprocess.CompletedProcess]


class SshControl:
    """
    Start, kill and restart node containers on VMs.

    `hosts` maps node ids to `user@host`. A node's container keeps no state
    on disk, so restarting it gives the empty state and fresh incarnation
    of a crashed machine coming back.
    """

    def __init__(
        self,
        hosts: Mapping[str, str],
        *,
        key: str | None = None,
        run: Runner = subprocess.run,
        timeout: float = 120.0,
    ):
        self.hosts = dict(hosts)
        self.key = key
        self._run = run
        self.timeout = timeout

    def ssh_command(self, node: str, command: str) -> list[str]:
        identity = ["-i", self.key] if self.key else []
        return ["ssh", *SSH_OPTIONS, *identity, self.hosts[node], command]

    def run(self, node: str, command: str, *, stdin: str | None = None) -> str:
        """
        Run a shell command on `node`'s VM and return its output. Pass
        secrets as `stdin`: the command shows up in process lists and errors.
        """
        done = self._run(
            self.ssh_command(node, command),
            check=True,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            input=stdin,
        )
        return done.stdout

    def kill(self, node: str) -> None:
        """
        Crash the node: its process dies at once, with no goodbye.
        """
        self.run(node, f"sudo docker kill {CONTAINER}")

    def restart(self, node: str) -> None:
        """
        Start a crashed node again, with empty state.
        """
        self.run(node, f"sudo docker start {CONTAINER}")

    def launch_command(
        self,
        node: str,
        *,
        image: str,
        design: str,
        membership: str | None,
        execution_scale: float,
        fault_injection: bool = True,
        auth: bool = False,
    ) -> str:
        arguments = [
            f"--cluster={CLUSTER_FILE}",
            f"--node={node}",
            f"--design={design}",
            f"--execution-scale={execution_scale}",
        ]
        if membership:
            arguments.append(f"--membership={membership}")
        if fault_injection:
            arguments.append("--allow-fault-injection")
        # With `auth`, the environment (the token) arrives on stdin. `cat` gives
        # Docker a pipe, since /dev/stdin cannot be opened if sshd uses a socket.
        feed, environment = ("cat | ", "--env-file /dev/stdin ") if auth else ("", "")
        # `docker run` would reuse the image the VM already has, so pull first.
        # The old container keeps running if that fails.
        pull = f"sudo docker pull -q {shlex.quote(image)} >/dev/null"
        registry = image.split("/", 1)[0]
        if ecr := re.fullmatch(r"\d+\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com", registry):
            # ECR logins expire after 12 hours; the VM's role gives a new one.
            pull = (
                f"aws ecr get-login-password --region {ecr[1]} | "
                f"sudo docker login --username AWS --password-stdin {registry} >/dev/null && {pull}"
            )
        return (
            f"{pull} && {{ sudo docker rm -f {CONTAINER} >/dev/null 2>&1; "
            f"{feed}sudo docker run -d --name {CONTAINER} --network host "
            f"{environment}"
            f"-v {CLUSTER_FILE}:{CLUSTER_FILE}:ro "
            f"{shlex.quote(image)} {' '.join(shlex.quote(a) for a in arguments)}; }}"
        )

    def launch(
        self,
        nodes: Sequence[str],
        *,
        image: str,
        design: str,
        membership: str | None = None,
        execution_scale: float = 1.0,
        fault_injection: bool = True,
        auth_token: str | None = None,
        admin_token: str | None = None,
    ) -> None:
        """
        Replace the containers on every VM: `nodes` pull `image` and run
        `design`, and every other VM runs nothing.
        """
        running = set(nodes)
        unknown = running - set(self.hosts)
        if unknown:
            raise ValueError(f"no ssh host for {sorted(unknown)}")

        tokens = {"TENSOR_AUTH_TOKEN": auth_token, "TENSOR_ADMIN_TOKEN": admin_token}
        environment = "".join(f"{name}={value}\n" for name, value in tokens.items() if value)

        def start(node: str) -> None:
            if node in running:
                self.run(
                    node,
                    self.launch_command(
                        node,
                        image=image,
                        design=design,
                        membership=membership,
                        execution_scale=execution_scale,
                        fault_injection=fault_injection,
                        auth=bool(environment),
                    ),
                    stdin=environment or None,
                )
            else:
                self.stop_node(node)

        self._parallel(start, sorted(self.hosts))

    def stop_node(self, node: str) -> None:
        self.run(node, f"sudo docker rm -f {CONTAINER} >/dev/null 2>&1 || true")

    def stop(self) -> None:
        self._parallel(self.stop_node, sorted(self.hosts))

    def netem(self, delay_ms: float | None, *, jitter_ms: float = 0.0) -> None:
        """
        Add `delay_ms` of one-way delay to every VM's outgoing traffic (so
        a message round trip gains twice that), or remove it with `None`.
        """

        def apply(node: str) -> None:
            device = "$(ip route show default | awk '{print $5; exit}')"
            self.run(node, f"sudo tc qdisc del dev {device} root 2>/dev/null || true")
            if delay_ms is not None:
                spread = f" {jitter_ms}ms" if jitter_ms else ""
                self.run(
                    node,
                    f"sudo tc qdisc add dev {device} root netem delay {delay_ms}ms{spread}",
                )

        self._parallel(apply, sorted(self.hosts))

    def wait_ready(self, timeout: float = 600.0) -> None:
        """
        Wait until every VM has finished its setup (Docker and the image).
        """
        deadline = time.monotonic() + timeout
        pending = set(self.hosts)
        while pending:
            for node in sorted(pending):
                try:
                    self.run(node, "test -f /etc/tensor/ready")
                    pending.discard(node)
                except (subprocess.SubprocessError, OSError):
                    pass
            if pending and time.monotonic() > deadline:
                raise TimeoutError(f"VMs not ready: {sorted(pending)}")
            if pending:
                time.sleep(5)

    def _parallel(self, function: Callable[[str], None], nodes: Sequence[str]) -> None:
        with ThreadPoolExecutor(max_workers=min(16, max(len(nodes), 1))) as pool:
            for node, future in [(n, pool.submit(function, n)) for n in nodes]:
                try:
                    future.result()
                except subprocess.CalledProcessError as error:
                    raise RuntimeError(f"{node}: {error.stderr.strip() or error}") from error
                except subprocess.TimeoutExpired as error:
                    raise RuntimeError(f"{node}: timed out after {error.timeout}s") from error


def nodes_to_run(config: Mapping, design: str) -> list[str]:
    """
    The nodes that run for `design`: every worker, plus the coordinator
    for the centralized design.
    """
    workers = [str(worker["id"]) for worker in config["workers"]]
    if design == "centralized":
        coordinator = config.get("centralized", {}).get("coordinator", "coordinator")
        return [*workers, coordinator]
    return workers


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="generated cluster config (JSON)")
    parser.add_argument("--key", help="ssh private key file")
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("launch", help="start the nodes of one design")
    launch.add_argument("--design", required=True)
    launch.add_argument("--membership", choices=("static", "swim", "registry"))
    launch.add_argument("--execution-scale", type=float, default=1.0)
    launch.add_argument("--no-fault-injection", action="store_true")
    launch.add_argument("--no-wait", action="store_true", help="do not wait for VM setup")
    commands.add_parser("stop", help="stop every node container")
    commands.add_parser("wait", help="wait until every VM has finished its setup")
    netem = commands.add_parser("netem", help="add network delay on every VM")
    netem.add_argument("--delay-ms", type=float, help="one-way delay; omit to remove")
    netem.add_argument("--jitter-ms", type=float, default=0.0)
    args = parser.parse_args(argv)

    config = json.loads(Path(args.config).read_text())
    if not config.get("ssh"):
        parser.error("the config has no 'ssh' map; use the file deploy/aws writes")
    control = SshControl(config["ssh"], key=args.key)
    if args.command == "launch":
        auth_token = os.environ.get("TENSOR_AUTH_TOKEN")
        if not auth_token:
            parser.error("set TENSOR_AUTH_TOKEN to the cluster's bearer token before launch")
        if len(auth_token) < 16 or any(c.isspace() for c in auth_token):
            parser.error("TENSOR_AUTH_TOKEN must be at least 16 characters and contain no whitespace")
        admin_token = os.environ.get("TENSOR_ADMIN_TOKEN")
        if config.get("public_api") and not admin_token:
            parser.error("this cluster's API is public: set TENSOR_ADMIN_TOKEN before launch")
        if admin_token and (
            len(admin_token) < 16 or any(c.isspace() for c in admin_token) or admin_token == auth_token
        ):
            parser.error(
                "TENSOR_ADMIN_TOKEN must be at least 16 characters, contain no whitespace "
                "and differ from TENSOR_AUTH_TOKEN"
            )
        if not args.no_wait:
            control.wait_ready()
        nodes = nodes_to_run(config, args.design)
        control.launch(
            nodes,
            image=config["image"],
            design=args.design,
            membership=args.membership,
            execution_scale=args.execution_scale,
            fault_injection=not args.no_fault_injection,
            auth_token=auth_token,
            admin_token=admin_token,
        )
        print(f"launched {args.design} on {len(nodes)} nodes")
    elif args.command == "stop":
        control.stop()
        print("stopped")
    elif args.command == "wait":
        control.wait_ready()
        print("ready")
    else:
        control.netem(args.delay_ms, jitter_ms=args.jitter_ms)
        print("delay removed" if args.delay_ms is None else f"added {args.delay_ms} ms")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, TimeoutError) as error:
        sys.exit(str(error))

"""
Tests for the HTTP runtime: whole clusters in one process.

Every node gets its own FastAPI app and `HttpRuntime`. A routing transport
delivers each HTTP request to the app named by the URL's host, so nodes talk
over real HTTP requests without opening ports.
"""

import asyncio

import httpx
import pytest

from torchsched.clusters import from_config
from torchsched.runtime.http import SENDER_HEADER, CLUSTER_HEADER, HttpRuntime, create_app, load_runtime
from torchsched.runtime.assignment import SQLiteAssignments
from torchsched.codec import encode
from torchsched.types.messages import Ping
from torchsched.scenarios import MessageLoss

CENTRALIZED = {
    "design": "centralized",
    "workers": [
        {"id": "w-l40", "gpus": [{"gpu_type": "L40", "count": 2, "vram_gb": 48}]},
        {"id": "w-a100", "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]},
    ],
}

GOSSIP = {
    "design": "gossip",
    "seed": 3,
    "workers": [
        {"id": f"l40-{i}", "gpus": [{"gpu_type": "L40", "count": 2, "vram_gb": 48}]}
        for i in range(1, 4)
    ]
    + [{"id": "a100-1", "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]}],
    "gossip": {"interval": 0.05, "max_staleness": 1.0, "retry_interval": 0.02},
}


class RoutingTransport(httpx.AsyncBaseTransport):
    """
    Sends each request to the ASGI app registered for its host.
    """

    def __init__(self):
        self.apps = {}

    async def handle_async_request(self, request):
        app = self.apps.get(request.url.host)
        if app is None:
            raise httpx.ConnectError(f"no node at {request.url.host}", request=request)
        return await httpx.ASGITransport(app).handle_async_request(request)


class Cluster:
    def __init__(self, config, *, addresses=None, execution_scale=0.01, fault_injection=False):
        self.transport = RoutingTransport()
        self.client = httpx.AsyncClient(transport=self.transport, timeout=5)
        nodes = from_config(config)
        addresses = addresses or {n.node_id: f"http://{n.node_id}" for n in nodes}
        self.runtimes = {
            n.node_id: HttpRuntime(
                n,
                addresses,
                execution_scale=execution_scale,
                client=self.client,
                fault_injection=fault_injection,
            )
            for n in nodes
        }
        for node_id, runtime in self.runtimes.items():
            self.transport.apps[node_id] = create_app(runtime)

    async def __aenter__(self):
        # ASGITransport does not run app lifespans, so start runtimes here.
        for runtime in self.runtimes.values():
            await runtime.start()
        return self

    async def __aexit__(self, *exc):
        for runtime in self.runtimes.values():
            await runtime.close()
        await self.client.aclose()

    async def submit(self, node_id, job):
        return await self.client.post(f"http://{node_id}/jobs", json=job)

    async def observations(self):
        found = []
        for node_id in self.runtimes:
            response = await self.client.get(f"http://{node_id}/observations")
            found += response.json()["observations"]
        return found

    async def wait_for_completions(self, count, timeout=10.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            done = [o for o in await self.observations() if o["type"] == "JobCompleted"]
            if len(done) >= count:
                return done
            if asyncio.get_running_loop().time() > deadline:
                pytest.fail(f"only {len(done)} of {count} jobs completed")
            await asyncio.sleep(0.02)


def job(job_id, gpus=1, vram=24.0, runtimes=None):
    return {
        "job_id": job_id,
        "gpu_count": gpus,
        "min_vram_gb": vram,
        "runtime_by_gpu": runtimes or {"L40": 1.0, "A100": 0.75},
    }


def test_assignment_service_persists_and_returns_only_local_peers(tmp_path):
    async def run():
        path = tmp_path / "assignments.sqlite"
        node = from_config(GOSSIP)[0]
        runtime = HttpRuntime(node, {}, assignment_store=SQLiteAssignments(path, 2))
        await runtime.start()
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(create_app(runtime)),
                                         base_url="http://introducer") as client:
                async def assign(node_id):
                    return await client.post("/hierarchy/assign", json={
                        "node_id": node_id, "address": f"http://{node_id}/", "incarnation": 1})
                a = await assign("a")
                b = await assign("b")
                c = await assign("c")
                assert a.status_code == b.status_code == c.status_code == 200
                assert a.json()["assignment"]["cluster_id"] == "cluster-0"
                assert b.json()["assignment"]["address"] == "http://b"
                assert [peer["node_id"] for peer in b.json()["peers"]] == ["a", "b"]
                assert [peer["node_id"] for peer in c.json()["peers"]] == ["c"]
                invalid = await client.post("/hierarchy/assign", json={"node_id": "d", "address": "not a url", "incarnation": 1})
                assert invalid.status_code == 422
                invalid = await client.post("/hierarchy/assign", json={"node_id": "d", "address": "http://host:abc", "incarnation": 1})
                assert invalid.status_code == 422
            assert SQLiteAssignments(path, 2).members("cluster-0")[0].node_id == "a"
        finally:
            await runtime.close()
    asyncio.run(run())


def test_hierarchical_bootstrap_scopes_swim_to_assigned_cluster(tmp_path):
    async def run():
        config = {
            **GOSSIP,
            "gossip": {**GOSSIP["gossip"], "membership": "swim", "topology": "stable-ring"},
        }
        nodes = from_config(config)
        addresses = {node.node_id: f"http://{node.node_id}" for node in nodes}
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=2)
        runtimes = []
        try:
            for i, node in enumerate(nodes):
                runtime = HttpRuntime(
                    node, addresses, client=client, assignment_url="http://introducer",
                    assignment_store=SQLiteAssignments(tmp_path / "assignment.sqlite", 2) if i == 0 else None,
                )
                runtimes.append(runtime)
                transport.apps[node.node_id] = create_app(runtime)
                if i == 0:
                    transport.apps["introducer"] = transport.apps[node.node_id]
                await runtime.start()
            for _ in range(100):
                views = [runtime.node.membership.live() for runtime in runtimes]
                if all(len(view) == 2 for view in views):
                    break
                await asyncio.sleep(0.02)
            ids = [node.node_id for node in nodes]
            assert [runtime.cluster_id for runtime in runtimes] == ["cluster-0", "cluster-0", "cluster-1", "cluster-1"]
            assert [runtime.node.membership.live() for runtime in runtimes] == [
                frozenset(ids[:2]), frozenset(ids[:2]), frozenset(ids[2:]), frozenset(ids[2:])
            ]
            for runtime in runtimes:
                assert set(runtime.addresses) <= set(runtime.node.membership.live())
            rejected = await client.post(f"http://{ids[0]}/messages", content=encode(Ping("old")),
                                         headers={SENDER_HEADER: ids[2], CLUSTER_HEADER: "cluster-1"})
            assert rejected.status_code == 409
            response = await client.post(f"http://{ids[0]}/jobs", json=job("local-job", runtimes={"L40": 0.01}))
            assert response.status_code == 202
            for _ in range(100):
                completed = [o for runtime in runtimes for o in runtime.observations
                             if type(o.metric).__name__ == "JobCompleted"]
                if completed:
                    break
                await asyncio.sleep(0.02)
            assert len(completed) == 1
            assert completed[0].node_id in ids[:2]
        finally:
            for runtime in runtimes:
                await runtime.close()
            await client.aclose()
    asyncio.run(run())


def test_unlisted_node_recovers_bootstrap_and_leave_when_introducer_returns(tmp_path):
    async def run():
        config = {"design": "gossip", "gossip": {
            "membership": "swim", "topology": "stable-ring", "interval": 0.05,
            "max_staleness": 1, "retry_interval": 0.02,
        }}
        spec = lambda node_id: {"id": node_id, "gpus": [{"gpu_type": "L40", "count": 2, "vram_gb": 48}]}
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=0.2)
        store = SQLiteAssignments(tmp_path / "bootstrap.sqlite", 2)
        introducer = load_runtime(config, "a", node_spec=spec("a"), advertised_address="http://a",
                                  assignment_url="http://intro", assignment_store=store,
                                  client=client, leave_grace=0)
        joining = load_runtime(config, "new-node", node_spec=spec("new-node"),
                               advertised_address="http://new-node", assignment_url="http://intro",
                               client=client, leave_grace=0)
        transport.apps["a"] = create_app(introducer)
        transport.apps["new-node"] = create_app(joining)
        pending = None
        try:
            await introducer.start()
            pending = asyncio.create_task(joining.start())
            await asyncio.sleep(0.05)
            assert not pending.done()
            transport.apps["intro"] = transport.apps["a"]
            await asyncio.wait_for(pending, 3)
            assert joining.cluster_id == introducer.cluster_id == "cluster-0"
            del transport.apps["intro"]
            pending = asyncio.create_task(joining.leave())
            await asyncio.sleep(0.05)
            assert joining.left and not pending.done()
            assert joining.metrics()["assignment_release_pending"]
            assert len(store.members("cluster-0")) == 2
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            transport.apps["intro"] = transport.apps["a"]
            pending = asyncio.create_task(joining.leave())
            await asyncio.wait_for(pending, 3)
            assert not joining.metrics()["assignment_release_pending"]
            assert [m.node_id for m in store.members("cluster-0")] == ["a"]
            assert store.assign("replacement", "http://replacement", incarnation=1)[0].cluster_id == "cluster-0"
        finally:
            if pending and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            await joining.close()
            await introducer.close()
            await client.aclose()
    asyncio.run(run())


def test_new_nodes_find_each_other_when_previous_local_peer_is_down(tmp_path):
    async def run():
        config = {"design": "gossip", "gossip": {
            "membership": {"kind": "swim", "period": 0.1, "ping_timeout": 0.03, "join_retry": 0.1},
            "topology": "stable-ring", "interval": 0.1, "max_staleness": 1, "retry_interval": 0.1,
        }}
        spec = lambda node_id: {"id": node_id, "gpus": [{"gpu_type": "L40", "count": 2, "vram_gb": 48}]}
        store = SQLiteAssignments(tmp_path / "bootstrap.sqlite", 3)
        store.assign("old", "http://old", incarnation=1)
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=0.2)
        introducer_node = from_config(GOSSIP)[0]
        introducer = HttpRuntime(introducer_node, {}, assignment_store=store, client=client)
        nodes = [load_runtime(config, name, node_spec=spec(name), advertised_address=f"http://{name}",
                              assignment_url="http://intro", client=client) for name in ("b", "c")]
        transport.apps["intro"] = create_app(introducer)
        for runtime in nodes:
            transport.apps[runtime.node_id] = create_app(runtime)
        try:
            await introducer.start()
            for runtime in nodes:
                await runtime.start()
            for _ in range(100):
                if all({"b", "c"} <= runtime.node.membership.live() for runtime in nodes):
                    break
                await asyncio.sleep(0.02)
            assert all({"b", "c"} <= runtime.node.membership.live() for runtime in nodes)
        finally:
            for runtime in nodes:
                await runtime.close()
            await introducer.close()
            await client.aclose()
    asyncio.run(run())


def test_gateway_overlay_discovers_clusters_and_replaces_failed_gateway(tmp_path):
    async def run():
        config = {"design": "gossip", "gossip": {
            "membership": {"kind": "swim", "period": 0.1, "ping_timeout": 0.03,
                           "suspicion_timeout": 0.2, "join_retry": 0.1},
            "topology": "stable-ring", "interval": 0.1, "max_staleness": 1, "retry_interval": 0.1,
        }}
        spec = lambda name: {"id": name, "gpus": [{"gpu_type": "L40", "count": 2, "vram_gb": 48}]}
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=0.3)
        store = SQLiteAssignments(tmp_path / "gateway.sqlite", 2)
        intro = HttpRuntime(from_config(GOSSIP)[0], {}, assignment_store=store, client=client)
        runtimes = {name: load_runtime(config, name, node_spec=spec(name), advertised_address=f"http://{name}",
                                      assignment_url="http://intro", client=client, fault_injection=True)
                    for name in ("a", "b", "c", "d")}
        transport.apps["intro"] = create_app(intro)
        for name, runtime in runtimes.items():
            transport.apps[name] = create_app(runtime)

        async def wait_for(predicate, timeout=10):
            deadline = asyncio.get_running_loop().time() + timeout
            while not predicate():
                if asyncio.get_running_loop().time() > deadline:
                    pytest.fail("gateway overlay did not converge")
                await asyncio.sleep(0.05)

        try:
            await intro.start()
            for runtime in runtimes.values():
                await runtime.start()
            await wait_for(lambda: runtimes["a"].node.gateway.active and
                           not runtimes["b"].node.gateway.active and
                           runtimes["c"].node.gateway.active and
                           not runtimes["d"].node.gateway.active and
                           "cluster-1" in runtimes["a"].node.gateway.view() and
                           "cluster-0" in runtimes["c"].node.gateway.view())
            # A local partition can elect two gateways; a healed view must
            # converge back to one without suppressing the cluster entirely.
            runtimes["a"].inject([MessageLoss(receivers=frozenset({"b"}))])
            runtimes["b"].inject([MessageLoss(receivers=frozenset({"a"}))])
            await wait_for(lambda: runtimes["a"].node.gateway.active and
                           runtimes["b"].node.gateway.active and any(
                               member.node_id == "b" for member in
                               runtimes["c"].node.gateway.view().get("cluster-0", ())))
            runtimes["a"].inject([])
            runtimes["b"].inject([])
            await wait_for(lambda: runtimes["a"].node.gateway.active and
                           not runtimes["b"].node.gateway.active)
            await wait_for(lambda: any(record.node_id == "c" for record in runtimes["b"].node.gateway._hints))
            # The replacement can bootstrap from local hints while the
            # introducer is unavailable.
            del transport.apps["intro"]
            await runtimes["a"].close()  # crash, with no graceful departure
            del transport.apps["a"]
            await wait_for(lambda: runtimes["b"].node.gateway.active and any(
                member.node_id == "b" for member in runtimes["c"].node.gateway.view().get("cluster-0", ())))
            await wait_for(lambda: all(member.node_id != "a" for member in
                                       runtimes["c"].node.gateway.view().get("cluster-0", ())))
            assert runtimes["b"].metrics()["gateway"]["active"]
            # Existing SWIM membership remains usable while bootstrap is down.
            await asyncio.sleep(0.7)
            assert "cluster-1" in runtimes["b"].node.gateway.view()
        finally:
            for runtime in runtimes.values():
                await runtime.close()
            await intro.close()
            await client.aclose()
    asyncio.run(run())


def test_centralized_cluster_runs_jobs_over_http():
    async def scenario():
        async with Cluster(CENTRALIZED) as cluster:
            for i in range(6):
                response = await cluster.submit("coordinator", job(f"j{i}", gpus=1 + i % 2))
                assert response.status_code == 202
            done = await cluster.wait_for_completions(6)
            assert {o["metric"]["job_id"] for o in done} == {f"j{i}" for i in range(6)}

            # Every worker is back to all GPUs free.
            for worker in ("w-l40", "w-a100"):
                status = (await cluster.client.get(f"http://{worker}/status")).json()
                assert status["status"]["free_gpus"] == [2]
            coordinator = (await cluster.client.get("http://coordinator/status")).json()
            assert coordinator["status"] is None

            metrics = (await cluster.client.get("http://coordinator/metrics")).json()
            assert metrics["send_failures"] == {}
            assert metrics["messages_sent"]["ReserveRequest"] >= 6
            assert metrics["bytes_sent"]["ReserveRequest"] > 0
            worker = (await cluster.client.get("http://w-l40/metrics")).json()
            assert worker["messages_received"].get("ReserveRequest", 0) > 0

    asyncio.run(scenario())


def test_gossip_cluster_forwards_jobs_to_a_capable_neighborhood():
    async def scenario():
        async with Cluster(GOSSIP) as cluster:
            await asyncio.sleep(0.15)  # let a few gossip rounds run
            a100_only = {"A100": 0.5}
            for i in range(4):
                # Submitted to an L40 node, but only the A100 node can run it.
                response = await cluster.submit("l40-1", job(f"big{i}", vram=64.0, runtimes=a100_only))
                assert response.status_code == 202
            done = await cluster.wait_for_completions(4)
            assert {o["metric"]["worker"] for o in done} == {"a100-1"}
            observed = await cluster.observations()
            assert any(o["type"] == "JobForwarded" for o in observed)
            pushes = (await cluster.client.get("http://l40-1/metrics")).json()
            assert pushes["messages_sent"].get("StatusPush", 0) > 0

    asyncio.run(scenario())


def test_api_rejects_bad_requests():
    async def scenario():
        async with Cluster(CENTRALIZED) as cluster:
            client = cluster.client
            # Workers in the centralized design do not schedule.
            assert (await cluster.submit("w-l40", job("x"))).status_code == 409
            invalid = {**job("x"), "gpu_count": 0}
            assert (await cluster.submit("coordinator", invalid)).status_code == 422
            missing = {k: v for k, v in job("x").items() if k != "min_vram_gb"}
            assert (await cluster.submit("coordinator", missing)).status_code == 422
            garbage = await client.post(
                "http://w-l40/messages", content=b"nope", headers={SENDER_HEADER: "coordinator"}
            )
            assert garbage.status_code == 400
            anonymous = await client.post("http://w-l40/messages", content=b"{}")
            assert anonymous.status_code == 400
            assert (await client.get("http://w-l40/health")).json() == {
                "node_id": "w-l40",
                "ok": True,
            }

    asyncio.run(scenario())


def test_unreachable_peers_count_as_send_failures():
    async def scenario():
        # The coordinator has no address, so the workers' boot pushes fail.
        addresses = {"w-l40": "http://w-l40", "w-a100": "http://w-a100"}
        async with Cluster(CENTRALIZED, addresses=addresses) as cluster:
            await asyncio.sleep(0.05)
            for worker in ("w-l40", "w-a100"):
                metrics = (await cluster.client.get(f"http://{worker}/metrics")).json()
                assert metrics["send_failures"] == {"StatusPush": 1}

    asyncio.run(scenario())


def test_jobs_lists_what_a_scheduler_holds():
    async def scenario():
        async with Cluster(CENTRALIZED) as cluster:
            await cluster.submit("coordinator", job("j1", runtimes={"L40": 100.0}))
            await asyncio.sleep(0.05)  # submissions are handled asynchronously
            held = (await cluster.client.get("http://coordinator/jobs")).json()
            assert held == {"node_id": "coordinator", "jobs": ["j1"]}
            await cluster.wait_for_completions(1)
            assert (await cluster.client.get("http://coordinator/jobs")).json()["jobs"] == []
            # Workers in the centralized design do not schedule.
            assert (await cluster.client.get("http://w-l40/jobs")).json()["jobs"] == []

    asyncio.run(scenario())


def test_fault_injection_is_off_unless_enabled():
    async def scenario():
        async with Cluster(CENTRALIZED) as cluster:
            response = await cluster.client.put("http://w-l40/faults", json={"losses": []})
            assert response.status_code == 403

    asyncio.run(scenario())


def test_injected_losses_drop_matching_messages():
    async def scenario():
        async with Cluster(CENTRALIZED, fault_injection=True) as cluster:
            client = cluster.client
            bad = await client.put("http://w-l40/faults", json={"losses": [{"kinds": "X"}]})
            assert bad.status_code == 422
            # Workers' status pushes to the coordinator are lost; the job
            # still runs, since reservation replies carry status too.
            await asyncio.sleep(0.05)  # let the boot pushes through first
            faults = {"losses": [{"kinds": ["StatusPush"]}], "seed": 1}
            for worker in ("w-l40", "w-a100"):
                response = await client.put(f"http://{worker}/faults", json=faults)
                assert response.json()["losses"] == [
                    {"start": 0.0, "probability": 1.0, "kinds": ["StatusPush"]}
                ]
            await cluster.submit("coordinator", job("j1"))
            [done] = await cluster.wait_for_completions(1)
            await asyncio.sleep(0.05)  # the push after the job finished
            metrics = (await client.get(f"http://{done['metric']['worker']}/metrics")).json()
            assert metrics["dropped"]["StatusPush"] >= 1
            assert metrics["send_failures"] == {}
            # Cleared again: nothing more is dropped.
            for worker in ("w-l40", "w-a100"):
                await client.put(f"http://{worker}/faults", json={"losses": []})

    asyncio.run(scenario())


def test_observations_can_be_read_incrementally():
    async def scenario():
        async with Cluster(CENTRALIZED) as cluster:
            await cluster.submit("coordinator", job("j1"))
            await cluster.wait_for_completions(1)
            first = (await cluster.client.get("http://coordinator/observations")).json()
            again = (
                await cluster.client.get(f"http://coordinator/observations?since={first['next']}")
            ).json()
            assert again == {"next": first["next"], "observations": []}
            types = [o["type"] for o in first["observations"]]
            assert types[0] == "JobAccepted" and "JobCompleted" in types

    asyncio.run(scenario())


SWIM = {
    "design": "gossip",
    "seed": 1,
    "workers": [
        {"id": f"l40-{i}", "gpus": [{"gpu_type": "L40", "count": 2, "vram_gb": 48}]}
        for i in range(1, 4)
    ],
    "joiners": [{"id": "a100-9", "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]}],
    "gossip": {
        "interval": 0.05,
        "max_staleness": 1.0,
        "retry_interval": 0.02,
        "membership": {
            "kind": "swim",
            "introducers": ["l40-1"],
            "period": 0.05,
            "ping_timeout": 0.02,
            "suspicion_timeout": 0.15,
            "join_retry": 0.1,
        },
    },
}


def test_swim_joiner_is_reached_through_its_advertised_address_and_leave_spreads():
    async def scenario():
        config = {**SWIM, "addresses": {n: f"http://{n}" for n in ("l40-1", "l40-2", "l40-3", "a100-9")}}
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=5)
        runtimes = {}
        for node in from_config(config, include_joiners=True):
            # Workers know only the workers' addresses; the joiner's comes
            # from membership.
            known = {k: v for k, v in config["addresses"].items() if k != "a100-9" or node.node_id == "a100-9"}
            runtimes[node.node_id] = HttpRuntime(
                node, known, execution_scale=0.01, client=client, leave_grace=0.2
            )
        for node_id, runtime in runtimes.items():
            transport.apps[node_id] = create_app(runtime)
        try:
            for node_id, runtime in runtimes.items():
                if node_id != "a100-9":
                    await runtime.start()
            await asyncio.sleep(0.2)
            await runtimes["a100-9"].start()
            await asyncio.sleep(0.5)
            for runtime in runtimes.values():
                assert runtime.node.ctx.live() == set(runtimes)
            # Only the joiner can run this job; it is submitted to a worker.
            response = await client.post(
                "http://l40-2/jobs", json=job("big", runtimes={"A100": 1.0})
            )
            assert response.status_code == 202
            deadline = asyncio.get_running_loop().time() + 10
            while True:
                found = []
                for node_id in runtimes:
                    found += (await client.get(f"http://{node_id}/observations")).json()[
                        "observations"
                    ]
                if any(o["type"] == "JobCompleted" for o in found):
                    break
                assert asyncio.get_running_loop().time() < deadline, "job never completed"
                await asyncio.sleep(0.02)
            started = [o for o in found if o["type"] == "JobStarted"]
            assert started[0]["metric"]["worker"] == "a100-9"
            assert runtimes["l40-2"].send_failures == {}

            assert (await client.post("http://l40-3/leave")).status_code == 202
            await asyncio.sleep(0.6)
            assert runtimes["l40-3"].left
            assert (await client.post("http://l40-3/jobs", json=job("x"))).status_code == 410
            for node_id in ("l40-1", "l40-2", "a100-9"):
                members = (await client.get(f"http://{node_id}/metrics")).json()["members"]
                assert members["l40-3"]["state"] == "left"
        finally:
            for runtime in runtimes.values():
                if runtime.started:
                    runtime.left = True  # skip the graceful leave on close
                    await runtime.close()
            await client.aclose()

    asyncio.run(scenario())


def test_beehive_reserves_neighbors_over_http():
    config = {
        "design": "beehive", "workers": [
            {"id": "l40", "gpus": [{"gpu_type": "L40", "count": 2, "vram_gb": 48}]},
            {"id": "a100", "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]},
        ], "beehive": {"topology": "full", "retry_interval": 0.02},
    }
    async def scenario():
        async with Cluster(config) as cluster:
            response = await cluster.submit("l40", job("gpu-job", vram=64, runtimes={"A100": 0.5}))
            assert response.status_code == 202
            [done] = await cluster.wait_for_completions(1)
            assert done["metric"]["worker"] == "a100"
    asyncio.run(scenario())

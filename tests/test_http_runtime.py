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
from torchsched.runtime.http import SENDER_HEADER, HttpRuntime, create_app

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


# ==================================================
# Cells
# ==================================================


def cells_config(membership):
    from torchsched.topology import cell_of

    ids = [f"n{i}" for i in range(18)]
    cell = lambda n: cell_of(n, cells=6, seed=0)  # noqa: E731
    submitter = ids[0]
    target = next(n for n in ids if cell(n) != cell(submitter))
    workers = [
        {"id": n, "gpus": [{"gpu_type": "H100" if n == target else "A100", "count": 1, "vram_gb": 80}]}
        for n in ids
    ]
    swim = {"kind": "swim", "period": 0.1, "ping_timeout": 0.04, "suspicion_timeout": 0.4}
    section = {
        "interval": 0.05, "max_staleness": 1.0, "retry_interval": 0.05,
        "topology": "cells", "cells": 6, "contacts": 2,
        "membership": swim if membership == "swim" else "static",
    }
    return (
        {"design": "gossip", "seed": 0, "workers": workers, "gossip": section,
         "addresses": {n: f"http://{n}" for n in ids}},
        target, submitter,
    )


@pytest.mark.parametrize("membership", ["static", "swim"])
def test_cells_cluster_runs_a_job_across_cells_with_only_the_addresses_a_node_needs(membership):
    from torchsched.runtime.http import needed_addresses

    async def scenario():
        config, target, submitter = cells_config(membership)
        nodes = {n.node_id: n for n in from_config(config)}
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=5)
        runtimes = {}
        for node_id, node in nodes.items():
            needed = needed_addresses(node)
            assert len(needed) < len(nodes)  # nobody is given the whole address list
            known = {n: config["addresses"][n] for n in needed}
            runtimes[node_id] = HttpRuntime(node, known, execution_scale=0.01, client=client)
            transport.apps[node_id] = create_app(runtimes[node_id])
        try:
            for runtime in runtimes.values():
                await runtime.start()
            await asyncio.sleep(1.5)  # addresses spread, and the first probes go out
            first_links = {n: set(r.node.membership.links()) for n, r in runtimes.items()}
            assert all(first_links.values())
            warm = {n: dict(r.send_failures) for n, r in runtimes.items()}
            assert (await client.post(f"http://{submitter}/jobs", json=job("far", runtimes={"H100": 1.0}))).status_code == 202
            deadline = asyncio.get_running_loop().time() + 10
            while True:
                found = []
                for node_id in runtimes:
                    found += (await client.get(f"http://{node_id}/observations")).json()["observations"]
                if any(o["type"] == "JobCompleted" for o in found):
                    break
                assert asyncio.get_running_loop().time() < deadline, "job never completed"
                await asyncio.sleep(0.02)
            started = [o for o in found if o["type"] == "JobStarted"]
            assert started[0]["metric"]["worker"] == target
            await asyncio.sleep(1.0)  # long enough for contacts that cannot be reached to be dropped
            # every reply found its way back: nothing new was undeliverable,
            # and no contact was given up on
            assert {n: dict(r.send_failures) for n, r in runtimes.items()} == warm
            assert {n: set(r.node.membership.links()) for n, r in runtimes.items()} == first_links
        finally:
            for runtime in runtimes.values():
                if runtime.started:
                    runtime.left = True
                    await runtime.close()
            await client.aclose()

    asyncio.run(scenario())


# ==================================================
# Addresses
# ==================================================


class Recording(RoutingTransport):
    def __init__(self):
        super().__init__()
        self.seen = []

    async def handle_async_request(self, request):
        self.seen.append((request.url.host, dict(request.headers)))
        return await super().handle_async_request(request)


def two_nodes(known_a, known_b, **options):
    from torchsched.runtime.http import SENDER_ADDRESS_HEADER  # noqa: F401

    nodes = {n.node_id: n for n in from_config(GOSSIP)}
    transport = Recording()
    client = httpx.AsyncClient(transport=transport, timeout=5)
    a = HttpRuntime(nodes["l40-1"], known_a, client=client, **options)
    b = HttpRuntime(nodes["l40-2"], known_b, client=client, **options)
    transport.apps = {"l40-1": create_app(a), "l40-2": create_app(b)}
    return transport, client, a, b


def test_a_sender_tells_the_receiver_where_to_answer_and_the_receiver_remembers_it():
    from torchsched.codec import encode
    from torchsched.runtime.http import SENDER_ADDRESS_HEADER
    from torchsched.types.messages import Ping

    async def scenario():
        transport, client, a, b = two_nodes({"l40-1": "http://l40-1", "l40-2": "http://l40-2"}, {})
        try:
            await a.start(), await b.start()
            await a._send("l40-2", Ping("x"))
            await asyncio.sleep(0.05)
            posted = [h for host, h in transport.seen if host == "l40-2"]
            assert posted[0][SENDER_ADDRESS_HEADER.lower()] == "http://l40-1"
            assert b._learned == {"l40-1": "http://l40-1"}
            # b was given no addresses, yet can now answer a
            before = a.messages_received["Ping"]
            await b._send("l40-1", Ping("y"))
            await asyncio.sleep(0.05)
            assert a.messages_received["Ping"] == before + 1 and b.send_failures["Ping"] == 0
            assert (await client.get("http://l40-2/metrics")).json()["learned_addresses"] == 1
            # without an address of its own a node sends no header
            transport.seen.clear()
            c = HttpRuntime(next(n for n in from_config(GOSSIP) if n.node_id == "l40-3"), {"l40-2": "http://l40-2"}, client=client)
            await c.start()
            await c._send("l40-2", Ping("z"))
            await asyncio.sleep(0.05)
            assert SENDER_ADDRESS_HEADER.lower() not in transport.seen[0][1]
            await c.close()
        finally:
            a.left = b.left = True
            await a.close(), await b.close()
            await client.aclose()

    asyncio.run(scenario())


def test_configured_and_membership_addresses_come_before_learned_ones():
    async def scenario():
        transport, client, a, b = two_nodes({"l40-1": "http://l40-1"}, {"l40-1": "http://elsewhere"})
        try:
            await b.start()
            b.learn_address("l40-1", "http://learned")
            transport.apps["elsewhere"] = transport.apps["l40-1"]
            await b._send("l40-1", __import__("torchsched.types.messages", fromlist=["Ping"]).Ping("x"))
            assert transport.seen[-1][0] == "elsewhere"
        finally:
            b.left = True
            await b.close()
            await client.aclose()

    asyncio.run(scenario())


def test_learned_addresses_are_bounded_checked_and_refreshed_by_use():
    node = next(iter(from_config(GOSSIP)))
    runtime = HttpRuntime(node, {}, learned_limit=3)
    for index in range(5):
        runtime.learn_address(f"p{index}", f"http://p{index}/")
    assert list(runtime._learned) == ["p2", "p3", "p4"]  # the oldest are forgotten
    assert runtime._learned["p4"] == "http://p4"  # without a trailing slash
    runtime.learn_address("p2", "http://p2")  # heard from again: now the newest
    runtime.learn_address("p5", "http://p5")
    assert list(runtime._learned) == ["p4", "p2", "p5"]
    runtime.learn_address("bad", "ftp://x"), runtime.learn_address("bad", "not a url")
    assert "bad" not in runtime._learned
    with pytest.raises(ValueError, match="learned_limit"):
        HttpRuntime(node, {}, learned_limit=0)


def test_needed_addresses_for_flat_and_cell_clusters():
    from torchsched.runtime.http import needed_addresses

    flat = {n.node_id: n for n in from_config(GOSSIP)}
    assert needed_addresses(flat["l40-1"]) == set(flat)  # a static ring lists every node
    config, _, _ = cells_config("static")
    static = {n.node_id: n for n in from_config(config)}
    for node in static.values():
        need = needed_addresses(node)
        assert need == {node.node_id, *node.membership.view(), *node.membership.links()}
        assert len(need) < len(static)
    config, _, _ = cells_config("swim")
    swim = {n.node_id: n for n in from_config(config)}
    for node in swim.values():
        membership = node.membership
        assert needed_addresses(node) == {
            node.node_id, *membership.introducers, *membership.entry_points, *membership.links()
        }
        assert len(needed_addresses(node)) < len(swim)
    centralized = {n.node_id: n for n in from_config(CENTRALIZED)}
    assert needed_addresses(centralized["w-l40"]) == set(centralized)


def test_load_runtime_asks_only_for_the_addresses_a_cell_node_needs():
    from torchsched.runtime.http import load_runtime, needed_addresses

    config, _, _ = cells_config("swim")
    node = next(n for n in from_config(config) if n.node_id == "n4")
    need = needed_addresses(node)
    partial = {**config, "addresses": {n: f"http://{n}" for n in need}}
    assert load_runtime(partial, "n4").node_id == "n4"
    gone = sorted(need - {"n4"})[0]
    short = {**config, "addresses": {n: f"http://{n}" for n in need - {gone}}}
    with pytest.raises(ValueError, match=gone):
        load_runtime(short, "n4")


def test_the_cells_example_runs_every_peer_design_with_only_the_addresses_each_node_needs():
    import json
    from pathlib import Path

    from torchsched.clusters import with_membership
    from torchsched.runtime.http import load_runtime, needed_addresses

    base = json.loads(Path("deploy/cluster-cells.json").read_text())
    assert all(base[d]["topology"] == "cells" for d in ("gossip", "periodic", "sampling", "beehive"))
    for design in ("gossip", "periodic", "sampling", "beehive"):
        for kind in ("static", "swim"):
            config = with_membership({**base, "design": design}, kind)
            joiners = {j["id"] for j in config["joiners"]}
            for node in from_config(config, include_joiners=kind == "swim"):
                assert needed_addresses(node) <= set(config["addresses"]), (design, kind, node.node_id)
            ids = [w["id"] for w in config["workers"]] + (sorted(joiners) if kind == "swim" else [])
            for node_id in ids:
                assert load_runtime(config, node_id).node_id == node_id


def test_senders_we_can_already_find_are_not_added_to_the_learned_addresses():
    node = next(n for n in from_config(GOSSIP) if n.node_id == "l40-1")
    runtime = HttpRuntime(node, {"l40-2": "http://configured"})
    runtime.learn_address("l40-2", "http://claimed")  # in the config
    assert runtime._learned == {}
    runtime.learn_address("l40-3", "http://l40-3")  # unknown: kept
    assert runtime._learned == {"l40-3": "http://l40-3"}

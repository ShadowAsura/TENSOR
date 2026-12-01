"""Cross-cluster forwarding over the HTTP gateway overlay."""

import asyncio

import httpx
import pytest

from torchsched.clusters import from_config
from torchsched.runtime.assignment import SQLiteAssignments
from torchsched.runtime.http import HttpRuntime, create_app, load_runtime
from torchsched.scenarios import MessageLoss
from torchsched.types.metrics import JobCompleted, JobStarted


class RoutingTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.apps = {}

    async def handle_async_request(self, request):
        app = self.apps.get(request.url.host)
        if app is None:
            raise httpx.ConnectError(f"no node at {request.url.host}", request=request)
        return await httpx.ASGITransport(app).handle_async_request(request)


@pytest.mark.parametrize("design", ["gossip", "gossip-sia", "gossip-no-forward", "gossip-offerack", "periodic", "sampling", "beehive"])
def test_local_scheduler_transfers_job_to_remote_cluster(tmp_path, design):
    async def run():
        policy = "gossip" if design in ("gossip-sia", "gossip-no-forward", "gossip-offerack") else design
        options = {
            "membership": {"kind": "swim", "period": 0.1, "ping_timeout": 0.03,
                           "suspicion_timeout": 0.2, "join_retry": 0.1},
            "topology": "stable-ring", "interval": 0.05, "max_staleness": 1,
            "retry_interval": 0.05, "sample_size": 2, "probe_timeout": 0.1,
        }
        if design in ("gossip-no-forward", "gossip-offerack"):
            options["forwarding"] = None
        config = {"design": policy, policy: options}
        if design == "gossip-sia":
            config["placement"] = {"kind": "sia"}
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=0.3)
        store = SQLiteAssignments(tmp_path / "assignment.sqlite", 2)
        intro_config = {"design": "gossip", "workers": [{"id": "intro-node", "gpus": [
            {"gpu_type": "L40", "count": 1, "vram_gb": 48}]}],
            "gossip": {"interval": 1, "max_staleness": 3, "retry_interval": 1}}
        intro = HttpRuntime(from_config(intro_config)[0], {}, assignment_store=store, client=client)
        def spec(node, gpu):
            return {"id": node, "gpus": [{"gpu_type": gpu, "count": 2,
                                          "vram_gb": 80 if gpu == "A100" else 48}]}
        runtimes = {name: load_runtime(config, name, node_spec=spec(name, gpu),
                                       advertised_address=f"http://{name}", assignment_url="http://intro",
                                       client=client, execution_scale=0.01, fault_injection=True)
                    for name, gpu in (("a", "L40"), ("b", "L40"), ("c", "A100"), ("d", "A100"))}
        transport.apps["intro"] = create_app(intro)
        for name, runtime in runtimes.items():
            transport.apps[name] = create_app(runtime)
        async def until(predicate, seconds=12):
            deadline = asyncio.get_running_loop().time() + seconds
            while not predicate():
                if asyncio.get_running_loop().time() > deadline:
                    pytest.fail(f"{design}: cross-cluster scenario did not converge")
                await asyncio.sleep(0.02)
        try:
            await intro.start()
            for runtime in runtimes.values():
                await runtime.start()
            await until(lambda: runtimes["a"].node.gateway.active and
                        not runtimes["b"].node.gateway.active and
                        runtimes["c"].node.gateway.active and
                        "cluster-1" in runtimes["a"].node.gateway.view() and
                        "b" in runtimes["a"].node.membership.live())
            # Lose the first remote acknowledgement. The source must keep the
            # job, and the retry must not start a second copy at the target.
            if design in ("gossip", "gossip-no-forward"):
                runtimes["c"].inject([MessageLoss(kinds=frozenset({"ClusterTransferAck"}))])
            if design == "gossip-offerack":
                runtimes["a"].inject([MessageLoss(kinds=frozenset({"ClusterOfferAck"}))])
            response = await client.post("http://b/jobs", json={"job_id": "remote", "gpu_count": 1,
                                         "min_vram_gb": 80, "runtime_by_gpu": {"A100": 0.5}})
            assert response.status_code == 202
            def metrics(kind):
                return [o.metric for runtime in runtimes.values() for o in runtime.observations
                        if isinstance(o.metric, kind) and o.metric.job_id == "remote"]
            if design in ("gossip", "gossip-no-forward"):
                await until(lambda: runtimes["c"].dropped["ClusterTransferAck"] > 0)
                assert any("remote" in runtime.node.scheduler.owned_jobs() for runtime in (runtimes["a"], runtimes["b"]))
                if design == "gossip-no-forward":
                    assert "remote" in runtimes["b"].node.scheduler.owned_jobs()
                    await runtimes["a"].close()
                    del transport.apps["a"]
                    await until(lambda: runtimes["b"].node.gateway.active)
                runtimes["c"].inject([])
            if design == "gossip-offerack":
                await until(lambda: runtimes["a"].dropped["ClusterOfferAck"] > 0)
                assert "remote" in runtimes["b"].node.scheduler.owned_jobs()
                runtimes["a"].inject([])
            await until(lambda: bool(metrics(JobCompleted)))
            await until(lambda: all("remote" not in runtime.node.scheduler.owned_jobs() for runtime in runtimes.values()))
            assert len(metrics(JobCompleted)) == len(metrics(JobStarted)) == 1
            assert metrics(JobCompleted)[0].worker in {"c", "d"}
            assert sum(runtime.messages_sent["ClusterTransfer"] for runtime in runtimes.values()) >= 1
            if design == "gossip-no-forward":
                assert runtimes["b"].messages_sent["ClusterTransfer"] >= 1
        finally:
            for runtime in runtimes.values():
                await runtime.close()
            await intro.close()
            await client.aclose()
    asyncio.run(run())


def test_job_crosses_multiple_clusters_without_revisiting(tmp_path):
    async def run():
        config = {"design": "gossip", "gossip": {
            "membership": {"kind": "swim", "period": 0.1, "ping_timeout": 0.03},
            "topology": "stable-ring", "interval": 0.05, "max_staleness": 1,
            "retry_interval": 0.05,
        }}
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=0.3)
        store = SQLiteAssignments(tmp_path / "many.sqlite", 1)
        intro_config = {"design": "gossip", "workers": [{"id": "intro-node", "gpus": [
            {"gpu_type": "L40", "count": 1, "vram_gb": 48}]}],
            "gossip": {"interval": 1, "max_staleness": 3, "retry_interval": 1}}
        intro = HttpRuntime(from_config(intro_config)[0], {}, assignment_store=store, client=client)
        runtimes = {}
        for name, gpu in (("a", "L40"), ("b", "T4"), ("c", "A100")):
            spec = {"id": name, "gpus": [{"gpu_type": gpu, "count": 1, "vram_gb": 80}]}
            runtimes[name] = load_runtime(config, name, node_spec=spec, advertised_address=f"http://{name}",
                                          assignment_url="http://intro", client=client, execution_scale=0.01)
            transport.apps[name] = create_app(runtimes[name])
        transport.apps["intro"] = create_app(intro)
        async def until(predicate):
            deadline = asyncio.get_running_loop().time() + 10
            while not predicate():
                if asyncio.get_running_loop().time() > deadline:
                    pytest.fail("multi-cluster handoff did not complete")
                await asyncio.sleep(0.02)
        try:
            await intro.start()
            for runtime in runtimes.values():
                await runtime.start()
            await until(lambda: all(len(runtime.node.gateway.view()) == 3 for runtime in runtimes.values()))
            response = await client.post("http://a/jobs", json={"job_id": "multi", "gpu_count": 1,
                                         "min_vram_gb": 1, "runtime_by_gpu": {"A100": 0.5}})
            assert response.status_code == 202
            await until(lambda: any(isinstance(o.metric, JobCompleted) and o.metric.job_id == "multi"
                                    for runtime in runtimes.values() for o in runtime.observations))
            assert runtimes["a"].messages_sent["ClusterTransfer"] == 1
            assert runtimes["b"].messages_sent["ClusterTransfer"] == 1
            assert runtimes["c"].messages_sent["ClusterTransfer"] == 0
        finally:
            for runtime in runtimes.values():
                await runtime.close()
            await intro.close()
            await client.aclose()
    asyncio.run(run())


def test_unplaceable_job_waits_until_remote_cluster_joins(tmp_path):
    async def run():
        config = {"design": "gossip", "gossip": {"membership": "swim", "topology": "stable-ring",
                  "interval": 0.05, "max_staleness": 1, "retry_interval": 0.05}}
        transport = RoutingTransport()
        client = httpx.AsyncClient(transport=transport, timeout=0.3)
        store = SQLiteAssignments(tmp_path / "join.sqlite", 1)
        intro_config = {"design": "gossip", "workers": [{"id": "intro-node", "gpus": [
            {"gpu_type": "L40", "count": 1, "vram_gb": 48}]}],
            "gossip": {"interval": 1, "max_staleness": 3, "retry_interval": 1}}
        intro = HttpRuntime(from_config(intro_config)[0], {}, assignment_store=store, client=client)
        def make(name, gpu):
            spec = {"id": name, "gpus": [{"gpu_type": gpu, "count": 1, "vram_gb": 80}]}
            return load_runtime(config, name, node_spec=spec, advertised_address=f"http://{name}",
                                assignment_url="http://intro", client=client, execution_scale=0.01)
        local, remote = make("a", "L40"), make("b", "A100")
        transport.apps.update({"intro": create_app(intro), "a": create_app(local), "b": create_app(remote)})
        async def until(predicate):
            deadline = asyncio.get_running_loop().time() + 10
            while not predicate():
                if asyncio.get_running_loop().time() > deadline:
                    pytest.fail("job did not make progress")
                await asyncio.sleep(0.02)
        try:
            await intro.start()
            await local.start()
            await client.post("http://a/jobs", json={"job_id": "waiting", "gpu_count": 1,
                              "min_vram_gb": 1, "runtime_by_gpu": {"A100": 0.5}})
            await until(lambda: local.node.scheduler.owned_jobs() == ["waiting"])
            await asyncio.sleep(0.25)
            assert local.node.scheduler.owned_jobs() == ["waiting"]
            assert not any(isinstance(o.metric, JobCompleted) for o in local.observations)
            await remote.start()
            await until(lambda: any(isinstance(o.metric, JobCompleted) and o.metric.job_id == "waiting"
                                    for o in remote.observations))
            await until(lambda: not local.node.scheduler.owned_jobs())
        finally:
            await local.close()
            await remote.close()
            await intro.close()
            await client.aclose()
    asyncio.run(run())

"""
Tests for the SSH cluster control and the demo's results row.
"""

import json
import subprocess
import time
from types import SimpleNamespace

import pytest

from deploy.cloud import SshControl, main, nodes_to_run
from deploy.demo import (
    Scenario,
    ScenarioRunner,
    Submission,
    ToolError,
    find_tool,
    metrics_row,
    percentile,
)

HOSTS = {"w1": "ec2-user@10.0.0.1", "w2": "ec2-user@10.0.0.2", "coordinator": "ec2-user@10.0.0.9"}


class FakeRun:
    def __init__(self, fail_on=None):
        self.calls = []
        self.inputs = {}  # host -> what was sent on stdin
        self.fail_on = fail_on

    def __call__(self, command, **options):
        self.calls.append(command)
        if options.get("input") is not None:
            self.inputs[command[-2]] = options["input"]
        if self.fail_on and self.fail_on in command[-1]:
            raise subprocess.CalledProcessError(1, command, stderr="boom")
        return SimpleNamespace(stdout="ok")


def remote_commands(run):
    return [(call[-2], call[-1]) for call in run.calls]


def test_kill_and_restart_target_the_nodes_container():
    run = FakeRun()
    control = SshControl(HOSTS, key="id", run=run)
    control.kill("w1")
    control.restart("w1")
    assert remote_commands(run) == [
        ("ec2-user@10.0.0.1", "sudo docker kill tensor"),
        ("ec2-user@10.0.0.1", "sudo docker start tensor"),
    ]
    assert run.calls[0][0] == "ssh"
    assert ["-i", "id"] == run.calls[0][run.calls[0].index("-i") : run.calls[0].index("-i") + 2]


def test_launch_runs_chosen_nodes_and_clears_the_rest():
    run = FakeRun()
    control = SshControl(HOSTS, run=run)
    control.launch(
        ["w1", "w2"],
        image="repo/tensor:1",
        design="gossip",
        membership="swim",
        execution_scale=0.5,
    )
    by_host = dict(remote_commands(run))
    for host, node in (("ec2-user@10.0.0.1", "w1"), ("ec2-user@10.0.0.2", "w2")):
        command = by_host[host]
        assert "docker run -d --name tensor --network host" in command
        assert f"--node={node}" in command
        assert "--design=gossip" in command
        assert "--membership=swim" in command
        assert "--execution-scale=0.5" in command
        assert "--allow-fault-injection" in command
        assert "repo/tensor:1" in command
    # The coordinator is not part of this design: nothing runs there.
    assert "docker run" not in by_host["ec2-user@10.0.0.9"]
    assert "docker rm -f tensor" in by_host["ec2-user@10.0.0.9"]


def test_launch_pulls_the_image_before_replacing_the_container():
    run = FakeRun()
    image = "123456789012.dkr.ecr.us-west-2.amazonaws.com/tensor:latest"
    SshControl({"w1": "h"}, run=run).launch(["w1"], image=image, design="gossip")
    command = run.calls[0][-1]
    login = command.index("aws ecr get-login-password --region us-west-2")
    pull = command.index(f"sudo docker pull -q {image}")
    assert login < pull < command.index("docker rm -f") < command.index("docker run")
    # A failed login or pull leaves the old container alone.
    assert ">/dev/null && { sudo docker rm" in command


def test_launch_does_not_log_in_to_other_registries():
    run = FakeRun()
    SshControl({"w1": "h"}, run=run).launch(["w1"], image="repo/tensor:1", design="gossip")
    assert run.calls[0][-1].startswith("sudo docker pull -q repo/tensor:1 ")


def test_launch_sends_the_bearer_token_on_stdin_only():
    run = FakeRun()
    control = SshControl(HOSTS, run=run)
    control.launch(
        ["w1"],
        image="repo/tensor:1",
        design="gossip",
        auth_token="0123456789abcdef",
    )
    command = dict(remote_commands(run))["ec2-user@10.0.0.1"]
    assert "cat | sudo docker run" in command
    assert "--env-file /dev/stdin" in command
    # Only the node being launched gets the token, and never in an argument.
    assert run.inputs == {"ec2-user@10.0.0.1": "TENSOR_AUTH_TOKEN=0123456789abcdef\n"}
    assert not any("0123456789abcdef" in argument for call in run.calls for argument in call)


def test_launch_sends_the_admin_token_on_stdin_too():
    run = FakeRun()
    SshControl({"w1": "h"}, run=run).launch(
        ["w1"],
        image="i",
        design="gossip",
        auth_token="0123456789abcdef",
        admin_token="fedcba9876543210",
    )
    assert run.inputs == {"h": "TENSOR_AUTH_TOKEN=0123456789abcdef\nTENSOR_ADMIN_TOKEN=fedcba9876543210\n"}
    assert not any("fedcba9876543210" in argument for call in run.calls for argument in call)


def test_a_public_cluster_does_not_launch_without_an_admin_token(tmp_path, monkeypatch, capsys):
    config = tmp_path / "cluster.json"
    config.write_text(json.dumps({"ssh": {"w1": "h"}, "public_api": True}))
    monkeypatch.setenv("TENSOR_AUTH_TOKEN", "0123456789abcdef")
    monkeypatch.delenv("TENSOR_ADMIN_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        main(["--config", str(config), "launch", "--design", "gossip"])
    assert "set TENSOR_ADMIN_TOKEN" in capsys.readouterr().err


def test_launch_timeout_is_reported_without_the_command():
    def run(command, **options):
        raise subprocess.TimeoutExpired(command, 120)

    control = SshControl({"w1": "h"}, run=run)
    with pytest.raises(RuntimeError, match="w1: timed out after 120s"):
        control.launch(["w1"], image="i", design="gossip", auth_token="0123456789abcdef")


def test_launch_rejects_unknown_nodes_and_reports_remote_failures():
    control = SshControl(HOSTS, run=FakeRun())
    with pytest.raises(ValueError):
        control.launch(["nope"], image="i", design="gossip")
    failing = SshControl(HOSTS, run=FakeRun(fail_on="docker run"))
    with pytest.raises(RuntimeError, match="boom"):
        failing.launch(["w1"], image="i", design="gossip")


def test_netem_adds_and_removes_delay():
    run = FakeRun()
    SshControl({"w1": "h"}, run=run).netem(10, jitter_ms=2)
    commands = [call[-1] for call in run.calls]
    assert "tc qdisc del" in commands[0]
    assert "netem delay 10ms 2ms" in commands[1]
    run = FakeRun()
    SshControl({"w1": "h"}, run=run).netem(None)
    assert len(run.calls) == 1


def test_only_centralized_runs_the_coordinator():
    config = {"workers": [{"id": "w1"}, {"id": "w2"}], "centralized": {"coordinator": "c"}}
    assert nodes_to_run(config, "gossip") == ["w1", "w2"]
    assert nodes_to_run(config, "centralized") == ["w1", "w2", "c"]


def test_cli_needs_the_generated_ssh_map(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"workers": []}))
    with pytest.raises(SystemExit):
        main(["--config", str(path), "stop"])


# ==================================================
# Results row
# ==================================================


def job(job_id, gpu_count):
    return {
        "job_id": job_id,
        "gpu_count": gpu_count,
        "min_vram_gb": 24,
        "runtime_by_gpu": {"L40": 5.0},
    }


def ob(time, kind, node="w1", **metric):
    return {"time": time, "node_id": node, "type": kind, "metric": metric}


def test_metrics_row_matches_the_simulator_definitions():
    jobs = [job("a", 2), job("b", 1)]
    workload = [Submission(0.0, jobs[0]), Submission(1.0, jobs[1])]
    seen = [
        ob(10.0, "JobAccepted", job_id="a"),
        ob(11.0, "JobAccepted", job_id="b"),
        ob(10.5, "ReservationRejected", job_id="a"),
        ob(10.6, "PlacementRetried", job_id="a"),
        ob(11.0, "JobStarted", node="w1", job_id="a", worker="w1", gpu_type="L40"),
        ob(14.0, "JobStarted", node="w2", job_id="b", worker="w2", gpu_type="L40"),
        ob(16.0, "JobCompleted", node="w1", job_id="a", worker="w1"),
        ob(20.0, "JobCompleted", node="w2", job_id="b", worker="w2"),
    ]
    row = metrics_row(workload, seen, set(), sent=100, size=5000, gpu_capacity=4, design="gossip")
    assert row["design"] == "gossip"
    assert row["completed"] == 2 and row["lost"] == 0
    assert row["delay"] == pytest.approx((1.0 + 3.0) / 2)
    assert row["completion_time"] == pytest.approx((6.0 + 9.0) / 2)
    assert row["makespan"] == pytest.approx(10.0)  # first arrival 10 to last finish 20
    assert row["throughput"] == pytest.approx(0.2)
    # busy: 2 GPUs for 5 s plus 1 GPU for 6 s, over 4 GPUs for 10 s
    assert row["utilization"] == pytest.approx(16 / 40)
    assert (row["rejected"], row["retries"]) == (1, 1)
    assert (row["messages"], row["traffic_bytes"]) == (100, 5000)


def test_metrics_row_uses_the_run_that_completed_after_a_crash():
    seen = [
        ob(0.0, "JobAccepted", job_id="a"),
        ob(1.0, "JobStarted", node="w1", job_id="a", worker="w1", gpu_type="L40"),  # crashed
        ob(4.0, "JobStarted", node="w2", job_id="a", worker="w2", gpu_type="L40"),
        ob(9.0, "JobCompleted", node="w2", job_id="a", worker="w2"),
    ]
    row = metrics_row([Submission(0.0, job("a", 1))], seen, set(), sent=0, size=0, gpu_capacity=2)
    assert row["delay"] == pytest.approx(4.0)  # to the start that finished
    assert row["completion_time"] == pytest.approx(9.0)


def test_percentile_interpolates_without_mutating():
    values = [4.0, 1.0, 3.0, 2.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == pytest.approx(2.5)
    assert percentile(values, 95) == pytest.approx(3.85)
    assert percentile([7.0], 95) == 7.0
    assert values == [4.0, 1.0, 3.0, 2.0]
    with pytest.raises(ValueError):
        percentile([], 50)


def test_find_tool_prefers_the_env_dir_and_explains_a_missing_build(tmp_path, monkeypatch):
    tool = tmp_path / "tensor-tools"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.setenv("TENSOR_BIN_DIR", str(tmp_path))
    assert find_tool() == str(tool)
    with pytest.raises(ToolError, match="cargo build --release --manifest-path tensorsched/Cargo.toml"):
        find_tool("tensor-no-such-tool")


def test_injected_losses_move_scenario_times_to_the_wall_clock():
    sent = {}

    def put(url, json):
        sent[url] = json
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    # the shape `tensor-tools scenario` prints: `end` only when the loss ends
    scenario = Scenario(
        losses=[
            {"probability": 0.05, "start": 0.0},
            {"probability": 1.0, "start": 1.0, "end": 3.0, "kinds": ["StatusPush"]},
        ]
    )
    runner = ScenarioRunner(scenario, {"w1": "http://w1"}, "compose.yaml", scale=0.5, seed=2)
    runner._wall_start = 100.0
    runner._install_losses(SimpleNamespace(put=put), "w1")
    assert sent["http://w1/faults"] == {
        "losses": [
            {"probability": 0.05, "start": 100.0},
            {"probability": 1.0, "start": 100.5, "end": 101.5, "kinds": ["StatusPush"]},
        ],
        "seed": 2000,
    }
    assert scenario.losses[1]["start"] == 1.0  # the scenario is not modified


def test_cleanup_of_a_runner_that_never_started_does_not_raise():
    ScenarioRunner(Scenario(), {}, "compose.yaml", scale=1.0, seed=0).cleanup()


def crashed_runner(**kills):
    runner = ScenarioRunner(Scenario(), {}, "compose.yaml", scale=1.0, seed=0)
    runner.kills = {node: list(times) for node, times in kills.items()}
    return runner


def test_jobs_that_died_with_a_node_are_counted_even_after_it_restarts():
    killed = time.time() - 60
    runner = crashed_runner(x=[killed])
    runner.check_crashes([
        # handed to x after its jobs were saved, just before it died
        ob(killed - 0.2, "JobForwarded", node="w1", job_id="handed", to="x"),
        # x worked on it and then went silent
        ob(killed - 0.4, "JobForwarded", node="w1", job_id="queued", to="x"),
        ob(killed - 0.3, "ReservationRejected", node="x", job_id="queued"),
    ])
    assert runner.lost_with == {"handed": "x", "queued": "x"}


def test_jobs_with_a_live_owner_are_not_counted_as_lost():
    killed = time.time() - 60
    runner = crashed_runner(x=[killed])
    runner.check_crashes([
        # x passed it on before dying
        ob(killed - 2, "JobForwarded", node="w1", job_id="moved", to="x"),
        ob(killed - 1, "JobForwarded", node="x", job_id="moved", to="w2"),
        # the sender took the handoff back
        ob(killed - 1, "JobForwarded", node="w1", job_id="back", to="x"),
        ob(killed + 5, "PlacementRetried", node="w1", job_id="back"),
        # handed to the restarted node
        ob(killed + 5, "JobForwarded", node="w1", job_id="after", to="x"),
        # finished before the crash
        ob(killed - 1, "JobCompleted", node="x", job_id="done", worker="x"),
        # never near the crashed node
        ob(killed - 1, "JobStarted", node="w1", job_id="elsewhere", worker="x"),
    ])
    assert runner.lost_with == {}


def test_a_crash_is_not_judged_until_senders_have_had_time_to_react():
    killed = time.time() - 1
    runner = crashed_runner(x=[killed])
    handoff = [ob(killed - 0.2, "JobForwarded", node="w1", job_id="a", to="x")]
    runner.check_crashes(handoff)
    assert runner.lost_with == {}
    runner.check_crashes(handoff, settle=0.5)
    assert runner.lost_with == {"a": "x"}


def test_any_of_several_crashes_of_a_node_can_lose_a_job():
    first, second = time.time() - 120, time.time() - 60
    runner = crashed_runner(x=[first, second])
    runner.check_crashes([ob(second - 0.2, "JobForwarded", node="w1", job_id="a", to="x")])
    assert runner.lost_with == {"a": "x"}

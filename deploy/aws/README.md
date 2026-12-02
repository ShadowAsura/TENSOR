# TORCH on AWS

Runs the same nodes as the Docker demo on EC2 VMs, to check that the
simulated behavior carries over to a real network, real clocks and real
failures. Terraform creates the VMs; `deploy/cloud.py` starts and stops the
nodes over SSH, so one set of VMs runs every design; `deploy/demo.py` submits
a seeded workload and writes metrics in the simulator's format. The
demo needs `httpx` and the `torch-tools` binary of the Rust crate; build it
once from the repository root with
`cargo build --release --manifest-path torchsched/Cargo.toml`
(or set `TORCH_BIN_DIR` to a directory that holds it).

**Jobs are still simulated.** A node sleeps for a job's runtime instead of
using a GPU, and the VMs are small CPU instances that declare GPUs in the
cluster config (`l40-N`: 2 L40; `a100-N`: 2 A100). That validates the
distributed system (HTTP, timers, membership, failure handling) and not GPU
performance.

## What gets created

| Resource | Purpose |
| --- | --- |
| VPC, one subnet in one AZ | the cluster network; nodes talk over fixed private IPs |
| security group | SSH and the node API (port 8000) from `operator_cidr` and from the cluster only |
| ECR repository | the node image |
| IAM role | lets VMs pull from ECR |
| `l40_nodes + a100_nodes + 1` VMs | the workers, plus a coordinator that only the centralized design runs |
| `out/cluster.json` | the config for the tools below, with each node's SSH and public addresses |

The node API has **no authentication**. Keep `operator_cidr` to your own
address (Terraform refuses `0.0.0.0/0`), and destroy the cluster when done.

## Prerequisites

* An AWS account and credentials in your environment (`aws sts get-caller-identity` works).
* `terraform` >= 1.5, `docker` and the `aws` CLI on your machine.
* A **passphrase-less** SSH key for this cluster:
  `ssh-keygen -t ed25519 -N "" -f ~/.ssh/torch_aws`. `deploy.cloud` makes many
  parallel, non-interactive SSH connections, so a key that asks for a
  passphrase fails with "Permission denied". Pass it to Terraform with
  `-var ssh_public_key_path=~/.ssh/torch_aws.pub` and to the tools with
  `--key ~/.ssh/torch_aws` (changing the key later replaces every VM).
* vCPU quota: the default `t3.small` has 2 vCPUs, and new accounts often
  allow 32 on-demand vCPUs in total, which is 16 VMs. The default 12 workers
  plus the coordinator is 13 VMs. Request more quota, or use `t3.micro`
  (also 2 vCPUs, so no help) or fewer nodes, if you hit the limit.

## Run

```sh
cd deploy/aws
terraform init
terraform apply -var operator_cidr="$(curl -s https://checkip.amazonaws.com)/32" \
    -var ssh_public_key_path=~/.ssh/torch_aws.pub
./push-image.sh          # VMs wait for the image, so apply and push in either order
```

Launch a design and run a workload (from the repository root):

```sh
CFG=deploy/aws/out/cluster.json KEY=~/.ssh/torch_aws
python -m deploy.cloud --config $CFG --key $KEY launch --design gossip
python -m deploy.demo --backend ssh --ssh-key $KEY --cluster $CFG --design gossip \
    --jobs 100 --execution-scale 1 --results results/aws-gossip-s1.json
```

`launch` waits for every VM to finish its setup first. Use
`--execution-scale 1` for anything you compare with the simulator: times are
wall-clock seconds, so a scaled run is not comparable. Add
`--membership swim` to both commands for dynamic membership.

Crash experiments reuse the scenario files in `deploy/scenarios`. Crashes
become `docker kill` and `docker start` on the node's VM:

```sh
python -m deploy.demo --backend ssh --ssh-key $KEY --cluster $CFG --design gossip \
    --scenario deploy/scenarios/rolling-crashes.json --execution-scale 1 \
    --results results/aws-gossip-rolling.json
```

Crashes, restarts, message loss and graceful leaves work. Partitions and
joins do not (they need Compose).

Latency: all VMs share one AZ, so round trips are about 0.2 ms. To match the
simulator's 20 ms, add delay and remove it afterwards:

```sh
python -m deploy.cloud --config $CFG --key $KEY netem --delay-ms 10   # one way
python -m deploy.cloud --config $CFG --key $KEY netem                 # remove
```

Switch designs with another `launch --design ...` (it replaces the
containers). Finish with `python -m deploy.cloud ... stop` and then
`terraform destroy`, which also removes the ECR images.

## Comparing with the simulator

`--results` writes the metrics named like the rows `torch-sweep` writes:
`delay`, `p95_delay`, `completion_time`, `p95_completion_time`, `makespan`,
`throughput`, `utilization`, `rejected`, `retries`, `messages` and
`traffic_bytes` (plus `lost`, the jobs a crashed node took with it). Run the
simulator with the same settings, using the measured round-trip time for
`--latency`, for example:

```sh
torchsched/target/release/torch-sweep --out results/sim --designs gossip --placement backfill \
    --membership static --jobs 100 --arrival-rate 5 --latency 0.0002 \
    --l40-nodes 6 --a100-nodes 6 --forward-hold 0.1
```

Measure the real round trip with `ping` between two VMs. Differences to
expect: HTTP and JSON handling cost, uneven clocks (AL2023 syncs with the
Amazon Time Sync Service, which is far tighter than job delays), and the
cluster's real startup behavior.

## Limits

* One region and one AZ. A multi-region deployment needs VPC peering or
  public addressing between nodes.
* VMs, not GPUs: no GPU is used and none is needed to validate scheduling.
* Terraform state is local. Do not commit `terraform.tfstate` or `out/`.

# TENSOR on AWS

Runs the same nodes as the Docker demo on EC2 VMs, to check that the
simulated behavior carries over to a real network, real clocks and real
failures. Terraform creates the VMs; `deploy/cloud.py` starts and stops the
nodes over SSH, so one set of VMs runs every design; `deploy/demo.py` submits
the simulator's jobs and writes metrics in the simulator's format. The
demo needs the prepared serving trace on your machine (see
[experiments/README.md](../../experiments/README.md#the-workload)), `httpx` and the `tensor-tools` binary of the Rust crate; build it
once from the repository root with
`cargo build --release --manifest-path tensorsched/Cargo.toml`
(or set `TENSOR_BIN_DIR` to a directory that holds it).

**Jobs are still simulated.** A node sleeps for a job's runtime instead of
using a GPU, and the VMs are small CPU instances that declare GPUs in the
cluster config (8 GPUs of one type each). That validates the
distributed system (HTTP, timers, membership, failure handling) and not GPU
performance.

## What gets created

| Resource | Purpose |
| --- | --- |
| VPC, one subnet in one AZ | the cluster network; nodes talk over fixed private IPs |
| security group | SSH from `operator_cidr`; the HTTPS API (8443) from `operator_cidr` and `api_cidrs`; certificate validation (80) from anywhere; plain HTTP (8000) between nodes only |
| ECR repository | the node image |
| IAM role | lets VMs pull from ECR |
| one VM per worker in `workers.json`, plus 1 | the workers, plus a coordinator that only the centralized design runs |
| `out/cluster.json` | the config for the tools below, with each node's SSH and public addresses |

## Security

* **HTTPS from outside.** Each VM runs [Caddy](https://caddyserver.com), which
  serves the node's API on port 8443 with a Let's Encrypt certificate for the
  VM's public IP, so clients need no extra CA file. These certificates last
  about six days; Caddy renews them, which needs port 80 to stay open.
* **Plain HTTP inside.** Nodes talk to each other on port 8000 over private
  addresses, unencrypted. Anything inside the VPC is trusted.
* **Two tokens.** Every request except `/health` needs one.
  `TENSOR_AUTH_TOKEN` is for users: submit jobs and read status and metrics.
  `TENSOR_ADMIN_TOKEN` also allows `/leave`, `/faults` and `/messages` (which
  nodes use with each other). Generate both before launching, and give users
  only the first. Without an admin token, the user token allows everything. To
  revoke a token, launch again with a new one.
* **Public access is opt-in.** `-var public_api=true` opens 8443 to everyone,
  and `launch` then requires the admin token. There is no rate limit, so use it
  for short demonstrations only. Apply it after launching with both tokens.
* **Addresses are public.** Certificates are recorded in public transparency
  logs, so expect the nodes' IPs to be discovered. Keep `operator_cidr` and
  `api_cidrs` narrow.

Someone who only uses the API needs their address in `api_cidrs` (unless the API
is public), the user token and
a node's `published` URL from `out/cluster.json`, but no SSH key:

```sh
curl -H "Authorization: Bearer $TENSOR_AUTH_TOKEN" https://<public IP>:8443/metrics
```

A VM's public IP changes if you stop and start the instance, and its
certificate and `out/cluster.json` no longer match; replace the VM with
`terraform apply -replace='aws_instance.node["<id>"]'`. Destroy the cluster
when done.

By default there are 32 VMs: the coordinator and the 31 workers `tensor-sweep`
simulates for 31 nodes (8 T4, 8 A10G, 6 L40S, 5 A100, 3 H100, 1 B200). For
another size, regenerate the list and check the quota below:

```sh
tensorsched/target/release/tensor-tools cluster --nodes 24 > deploy/aws/workers.json
```

## Cells or flat

Design options come from [deploy/cluster-cells.json](../cluster-cells.json),
so the peer-to-peer designs run in [cells](../../README.md#cells), with 2
contacts into each linked cell. The number of cells is the `cells` Terraform
variable (default 4, about 8 of the 31 workers each, though hashing makes them
uneven), not the file's count, which suits the Docker demo. It does not grow
with `workers.json`, so for another size set it too. For the flat ring, apply
with `-var cluster_file=../cluster.json`. Changing either replaces every VM.
Centralized is the same either way.

## Prerequisites

* An AWS account and credentials in your environment (`aws sts get-caller-identity` works).
* `terraform` >= 1.5, `docker` and the `aws` CLI on your machine.
* A **passphrase-less** SSH key for this cluster:
  `ssh-keygen -t ed25519 -N "" -f ~/.ssh/tensor_aws`. `deploy.cloud` makes many
  parallel, non-interactive SSH connections, so a key that asks for a
  passphrase fails with "Permission denied". Pass it to Terraform with
  `-var ssh_public_key_path=~/.ssh/tensor_aws.pub` and to the tools with
  `--key ~/.ssh/tensor_aws` (changing the key later replaces every VM).
* vCPU quota: new accounts often allow 32 on-demand vCPUs in total. The
  default 32 VMs are `t2.small` (1 vCPU each), so they use all of it: nothing
  else can run in the region beside them. The `t3` types have 2 vCPUs, which
  would need a quota of 64.

## Run

From the repository root:

```sh
deploy/aws/up.sh      # Terraform, image push and launch (--design gossip)
deploy/aws/down.sh    # destroy everything
```

`up.sh` creates the SSH key (`~/.ssh/tensor_aws`) and both tokens (in
`deploy/aws/out/`) if they are missing, and allows SSH from this machine's
public IP. It passes its arguments to `deploy.cloud launch`, for example
`up.sh --design centralized`. Put Terraform settings in
`deploy/aws/out/run.tfvars`, so that both scripts use them:

```
public_api = true
region     = "us-east-1"
```

Do not change `region` while a cluster exists. To run the steps by hand
instead:

```sh
export TENSOR_AUTH_TOKEN=$(openssl rand -hex 32)
export TENSOR_ADMIN_TOKEN=$(openssl rand -hex 32)
cd deploy/aws
terraform init
terraform apply -var operator_cidr="$(curl -s https://checkip.amazonaws.com)/32" \
    -var ssh_public_key_path=~/.ssh/tensor_aws.pub
./push-image.sh          # VMs wait for the image, so apply and push in either order
```

Launch a design and run a workload (from the repository root):

```sh
CFG=deploy/aws/out/cluster.json KEY=~/.ssh/tensor_aws
mkdir -p results/aws
python -m deploy.cloud --config $CFG --key $KEY launch --design gossip
python -m deploy.demo --backend ssh --ssh-key $KEY --cluster $CFG --design gossip \
    --trace trace.tsv --load 0.9 --duration 60 --execution-scale 1 --timeout 600 \
    --results results/aws/gossip-s1.json
```

`launch` pulls the latest pushed image, so after changing the code run
`./push-image.sh` and then `launch` again. It waits for every VM to finish its setup first, including its
certificate (if it times out, see `sudo docker logs tensor-proxy` on the VM). Use
`--execution-scale 1` for anything you compare with the simulator: times are
wall-clock seconds, so a scaled run is not comparable. Add
`--membership swim` to both commands for dynamic membership.

Long requests can run for minutes at full scale, hence `--timeout`.

Crash experiments reuse the scenario files in `deploy/scenarios`. Crashes
become `docker kill` and `docker start` on the node's VM:

```sh
python -m deploy.demo --backend ssh --ssh-key $KEY --cluster $CFG --design gossip \
    --trace trace.tsv --duration 90 --scenario deploy/scenarios/rolling-crashes.json \
    --execution-scale 1 --timeout 600 --results results/aws-crash/gossip-s1.json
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

`--results` writes the metrics named like the rows `tensor-sweep` writes:
`delay`, `p95_delay`, `completion_time`, `p95_completion_time`, `makespan`,
`throughput`, `utilization`, `rejected`, `retries`, `messages` and
`traffic_bytes` (plus `lost`, the jobs a crashed node took with it).
`compare_cloud` reruns each result file's design, seed and workload in the
simulator (a run in cells against the matching `cells-*` design), using the
measured one-way time for `--latency`:

```sh
python -m experiments.compare_cloud results/aws --trace trace.tsv --latency 0.0002
```

Measure the real round trip with `ping` between two VMs. Differences to
expect: HTTP and JSON handling cost, uneven clocks (AL2023 syncs with the
Amazon Time Sync Service, which is far tighter than job delays), and the
cluster's real startup behavior. With cells, which node lands in which cell
also differs: the cluster hashes with the config's `seed`, the simulator with
the run's seed.

## Limits

* One region and one AZ. A multi-region deployment needs VPC peering or
  public addressing between nodes.
* VMs, not GPUs: no GPU is used and none is needed to validate scheduling.
* Terraform state is local. Do not commit `terraform.tfstate` or `out/`.

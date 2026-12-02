# One image for every TORCH node; each container picks its node with --node.
# CPU only: jobs are simulated, so no GPU runtime is needed.
#
# Build from the repository root (docker compose and deploy/aws/push-image.sh
# do): `docker build -f deploy/Dockerfile .`. The node is the Rust
# `torch-node` binary (see torchsched/README.md); it has no system library
# dependencies beyond libc, and the Python package is not in the image.

FROM rust:1-slim-bookworm AS build
WORKDIR /src
COPY torchsched/Cargo.toml torchsched/Cargo.lock ./
COPY torchsched/src ./src
COPY torchsched/tests ./tests
RUN cargo build --release --locked --bin torch-node

FROM debian:bookworm-slim
WORKDIR /app
COPY --from=build /src/target/release/torch-node /usr/local/bin/torch-node
COPY deploy/cluster*.json ./deploy/

RUN useradd --create-home torch
USER torch
EXPOSE 8000
# Same flags as `python -m torchsched.runtime.http`: --cluster, --node,
# --design, --membership, --execution-scale, --leave-grace,
# --allow-fault-injection.
ENTRYPOINT ["torch-node", "--host", "0.0.0.0", "--port", "8000"]

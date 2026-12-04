# One image for every TENSOR node; each container picks its node with --node.
# CPU only: jobs are simulated, so no GPU runtime is needed.
#
# Build from the repository root (docker compose and deploy/aws/push-image.sh
# do): `docker build -f deploy/Dockerfile .`. The node is the Rust
# `tensor-node` binary (see tensorsched/README.md); it has no system library
# dependencies beyond libc, and the Python package is not in the image.

FROM rust:1-slim-bookworm AS build
WORKDIR /src
COPY tensorsched/Cargo.toml tensorsched/Cargo.lock ./
COPY tensorsched/src ./src
COPY tensorsched/tests ./tests
RUN cargo build --release --locked --bin tensor-node

FROM debian:bookworm-slim
WORKDIR /app
COPY --from=build /src/target/release/tensor-node /usr/local/bin/tensor-node
COPY deploy/cluster*.json ./deploy/

RUN useradd --create-home tensor
USER tensor
EXPOSE 8000
# Flags of `tensor-node`: --cluster, --node, --design, --membership,
# --execution-scale, --leave-grace, --allow-fault-injection.
ENTRYPOINT ["tensor-node", "--host", "0.0.0.0", "--port", "8000"]

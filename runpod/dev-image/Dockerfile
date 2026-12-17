# syntax=docker/dockerfile:1
FROM ubuntu:24.04 AS build

ENV DEBIAN_FRONTEND=noninteractive
ENV CARGO_HOME=/usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup
ENV ELAN_HOME=/usr/local/elan
ENV PATH=/usr/local/cargo/bin:/usr/local/elan/bin:${PATH}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates clang curl git libffi-dev pkg-config zstd \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable
COPY crates/catena-lean-core/lean/lean-toolchain /tmp/lean-toolchain
RUN curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
        | sh -s -- -y --default-toolchain "$(cat /tmp/lean-toolchain)" \
    && rm /tmp/lean-toolchain

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    cargo build --release --locked -p catena-cli \
    && install -Dm755 target/release/catena /out/catena

FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda
ENV CUDA_PATH=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64

# nvcc needs a host C++ compiler. Rust and Lean stay in the build stage.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates g++ libffi8 openssh-server rsync \
    && rm -rf /var/lib/apt/lists/*
RUN printf '%s\n' \
      'export CUDA_HOME=/usr/local/cuda CUDA_PATH=/usr/local/cuda' \
      'export PATH=/usr/local/cuda/bin:$PATH' \
      > /etc/profile.d/catena.sh
RUN mkdir -p /run/sshd \
    && rm -f /etc/ssh/ssh_host_* \
    && sed -i 's/^#\?PermitRootLogin .*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config \
    && sed -i 's/^#\?PasswordAuthentication .*/PasswordAuthentication no/' /etc/ssh/sshd_config \
    && sed -i 's/^#\?PubkeyAuthentication .*/PubkeyAuthentication yes/' /etc/ssh/sshd_config

COPY --from=build /out/catena /usr/local/bin/catena
COPY --chmod=755 runpod/dev-image/entrypoint.sh /usr/local/bin/runpod-entrypoint
# Check that the copied CLI runs without the build stage's libraries/toolchains.
RUN catena --help && catena runtime run --help

WORKDIR /workspace
EXPOSE 22/tcp
CMD ["runpod-entrypoint"]

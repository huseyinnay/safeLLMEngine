# syntax=docker/dockerfile:1
# 1. Aşama: Statik, sıfır-bağımlılıklı Go derlemesi
FROM golang:1.23-bookworm AS go-builder
WORKDIR /src
COPY go.mod ./
COPY cmd/ ./cmd/
COPY internal/ ./internal/
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/safellm ./cmd/safellm

# 2. Aşama: llama.cpp (llama-server) derlemesi (sadece yerel CPU/GPU çıkarımı, curl/uzak indirme KAPALI)
FROM debian:bookworm-slim AS llama-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp.git . && \
    cmake -B build \
      -DLLAMA_CURL=OFF \
      -DBUILD_SHARED_LIBS=OFF \
      -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build --target llama-server -j"$(nproc)"

# 3. Aşama: Minimal, ağ araçlarından arındırılmış çalışma imajı (curl, wget, sh ağ araçları yok)
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd -r safellm && useradd -r -g safellm -d /nonexistent -s /usr/sbin/nologin safellm && \
    mkdir -p /models /run/safellm && chown -R safellm:safellm /run/safellm && chmod 0700 /run/safellm

COPY --from=go-builder /out/safellm /usr/local/bin/safellm
COPY --from=llama-builder /build/build/bin/llama-server /usr/local/bin/llama-server

USER safellm:safellm
WORKDIR /run/safellm

# Çalıştırırken MUTLAKA --network=none ve --read-only ile başlatın:
# docker run --rm --network=none --read-only \
#   --tmpfs /run/safellm:rw,noexec,nosuid,size=16m,uid=999,gid=999,mode=0700 \
#   -v /srv/models/model.gguf:/models/model.gguf:ro \
#   -v /srv/safellm-sock:/sock:rw \
#   safellm:latest serve --require-airgap --model /models/model.gguf --listen unix:///sock/api.sock --runtime-dir /run/safellm/engine
ENTRYPOINT ["/usr/local/bin/safellm"]

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPLOY_DIR="$ROOT_DIR/deploy"

export SAFELLM_UID="$(id -u)"
export SAFELLM_GID="$(id -g)"

mkdir -p "$ROOT_DIR/run/api"
chmod 700 "$ROOT_DIR/run/api"

TOKEN_FILE="$DEPLOY_DIR/api.token"
if [ ! -f "$TOKEN_FILE" ]; then
  umask 077
  openssl rand -hex 32 > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
  echo "[safeLLMEngine] Yeni 256-bit API token oluşturuldu (0600): $TOKEN_FILE"
fi

# Önce NVIDIA CUDA + NVIDIA Container Toolkit kontrolü; yoksa sadece CPU (AMD/Intel taranmaz).
HAS_NVIDIA_GPU=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi "nvidia"; then
    HAS_NVIDIA_GPU=1
  else
    echo "[safeLLMEngine] NVIDIA GPU görüldü ancak Docker NVIDIA Container Toolkit bulunamadı; CPU moduna geçiliyor."
  fi
fi

if [ "$HAS_NVIDIA_GPU" -eq 1 ]; then
  export COMPUTE_BACKEND=cuda
  echo "[safeLLMEngine] Donanım: NVIDIA CUDA seçildi (multi-container zero-egress başlatılıyor)..."
  exec docker compose \
    -f "$DEPLOY_DIR/docker-compose.yml" \
    -f "$DEPLOY_DIR/docker-compose.gpu.yml" \
    up -d --build "$@"
else
  export COMPUTE_BACKEND=cpu
  echo "[safeLLMEngine] Donanım: CPU modu seçildi (multi-container zero-egress başlatılıyor)..."
  exec docker compose \
    -f "$DEPLOY_DIR/docker-compose.yml" \
    up -d --build "$@"
fi

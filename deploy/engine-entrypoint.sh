#!/bin/sh
set -eu

# Sadece sahip (UID 65532) okuyabilsin: engine.sock 0600 olarak oluşturulur.
umask 0077

MODEL_PATH="${MODEL_PATH:-/models/model.gguf}"
ENGINE_SOCKET="${ENGINE_SOCKET:-/run/safellm-engine/engine.sock}"
CTX_SIZE="${CTX_SIZE:-4096}"

if [ ! -f "$MODEL_PATH" ]; then
  echo "[llama-engine] HATA: Model dosyası bulunamadı: $MODEL_PATH" >&2
  exit 1
fi

rm -f "$ENGINE_SOCKET"

# Önce NVIDIA CUDA aygıtını kontrol et; yoksa sadece CPU moduna düş (AMD/Intel taranmaz).
if [ -n "${GPU_LAYERS:-}" ]; then
  NGL="$GPU_LAYERS"
  BACKEND="manual(ngl=$NGL)"
elif [ -e /dev/nvidia0 ]; then
  NGL="999"
  BACKEND="nvidia-cuda"
else
  NGL="0"
  BACKEND="cpu"
fi

echo "[llama-engine] başlatılıyor | backend=$BACKEND | socket=$ENGINE_SOCKET | log=KAPALI" >&2

exec /usr/local/bin/llama-server \
  --model "$MODEL_PATH" \
  --host "$ENGINE_SOCKET" \
  --ctx-size "$CTX_SIZE" \
  --n-gpu-layers "$NGL" \
  --no-webui \
  --log-disable

#!/bin/sh
set -eu

# Sadece sahip (UID 65532) okuyabilsin: engine.sock 0600 olarak oluşturulur.
umask 0077

MODEL_PATH="${MODEL_PATH:-/models/model.gguf}"
ENGINE_SOCKET="${ENGINE_SOCKET:-/run/safellm-engine/engine.sock}"
CTX_SIZE="${CTX_SIZE:-4096}"
VRAM_MAX_PERCENT="${VRAM_MAX_PERCENT:-90}"

if [ ! -f "$MODEL_PATH" ]; then
  echo "[llama-engine] HATA: Model dosyası bulunamadı: $MODEL_PATH" >&2
  exit 1
fi

rm -f "$ENGINE_SOCKET"

# Model dosyasının tahmini VRAM ihtiyacı (dosya boyutu MiB + KV/compute payı)
MODEL_BYTES="$(wc -c < "$MODEL_PATH" | tr -d ' ')"
MODEL_WEIGHTS_MIB=$(( MODEL_BYTES / 1048576 ))
KV_OVERHEAD_MIB=$(( 512 + (CTX_SIZE * 256) / 4096 ))
EST_MODEL_MIB=$(( MODEL_WEIGHTS_MIB + KV_OVERHEAD_MIB ))

FIT_ARGS=""

# 1) Manuel GPU_LAYERS verilmişse doğrudan onu kullan.
# 2) NVIDIA CUDA varsa VRAM'i sorgula: model %90 VRAM bütçesini dolduracak/aşacaksa
#    VRAM kullanımını %90 ile sınırla (%10 boş bırak) ve kalan katmanları sistem RAM'ine taşı.
if [ -n "${GPU_LAYERS:-}" ]; then
  NGL="$GPU_LAYERS"
  BACKEND="manual(ngl=$NGL)"
elif [ -e /dev/nvidia0 ]; then
  VRAM_LINE=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    VRAM_LINE="$(nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  fi

  if [ -n "$VRAM_LINE" ]; then
    TOTAL_VRAM_MIB="$(printf '%s' "$VRAM_LINE" | cut -d',' -f1 | tr -d ' ')"
    FREE_VRAM_MIB="$(printf '%s' "$VRAM_LINE" | cut -d',' -f2 | tr -d ' ')"

    if [ "$VRAM_MAX_PERCENT" -le 0 ] || [ "$VRAM_MAX_PERCENT" -ge 100 ]; then
      VRAM_MAX_PERCENT=90
    fi

    RESERVE_MIB=$(( TOTAL_VRAM_MIB * (100 - VRAM_MAX_PERCENT) / 100 ))
    if [ "$RESERVE_MIB" -lt 512 ]; then
      RESERVE_MIB=512
    fi
    BUDGET_MIB=$(( FREE_VRAM_MIB - RESERVE_MIB ))

    if [ "$BUDGET_MIB" -le 256 ]; then
      NGL="0"
      BACKEND="cpu-fallback(vram-dolu:bos=${FREE_VRAM_MIB}MiB)"
      echo "[llama-engine] VRAM Koruma: boş VRAM (${FREE_VRAM_MIB} MiB) %10 koruma payının (${RESERVE_MIB} MiB) altında -> CPU RAM moduna geçiliyor" >&2
    elif [ "$EST_MODEL_MIB" -ge "$BUDGET_MIB" ]; then
      NGL="auto"
      FIT_ARGS="--fit on --fit-target $RESERVE_MIB"
      BACKEND="nvidia-cuda-hybrid(max=${VRAM_MAX_PERCENT}%,reserve=${RESERVE_MIB}MiB,spill=RAM)"
      echo "[llama-engine] VRAM Koruma AKTİF: model (~${EST_MODEL_MIB} MiB) %${VRAM_MAX_PERCENT} VRAM bütçesini (${BUDGET_MIB} MiB / toplam ${TOTAL_VRAM_MIB} MiB) aşıyor -> VRAM en fazla %${VRAM_MAX_PERCENT} kullanılacak (${RESERVE_MIB} MiB boş), kalanı RAM'e taşınıyor" >&2
    else
      NGL="all"
      FIT_ARGS="--fit off"
      BACKEND="nvidia-cuda-full(model=${EST_MODEL_MIB}MiB<budget=${BUDGET_MIB}MiB)"
      echo "[llama-engine] VRAM Uygun: modelin tamamı (~${EST_MODEL_MIB} MiB) %${VRAM_MAX_PERCENT} VRAM bütçesine (${BUDGET_MIB} MiB / toplam ${TOTAL_VRAM_MIB} MiB) sığıyor -> tamamı doğrudan GPU'da" >&2
    fi
  else
    NGL="auto"
    FIT_ARGS="--fit on --fit-target 1024"
    BACKEND="nvidia-cuda-auto"
  fi
else
  NGL="0"
  BACKEND="cpu"
fi

echo "[llama-engine] başlatılıyor | backend=$BACKEND | socket=$ENGINE_SOCKET | log=KAPALI" >&2

# shellcheck disable=SC2086
exec /usr/local/bin/llama-server \
  --model "$MODEL_PATH" \
  --host "$ENGINE_SOCKET" \
  --ctx-size "$CTX_SIZE" \
  --n-gpu-layers "$NGL" \
  $FIT_ARGS \
  --no-webui \
  --log-disable

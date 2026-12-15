#!/usr/bin/env bash
# Launch/manage persistent multi-GPU SAM 3 Vision Perception Fleet in an independent tmux session.
#
# Usage:
#   ./scripts/launch_vision_fleet.sh [start|restart|status|stop] [--gpus 0-7] [--base-port 18900]
#
# Server-local paths (VISION_PYTHON, SAM3_MODEL_DIR) should be placed in untracked `.env.local`
# at the repository root (never hardcoded in tracked files).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

ACTION="start"
GPUS_SPEC="${VISION_GPUS:-0-7}"
BASE_PORT="${VISION_BASE_PORT:-18900}"
SESSION="${VISION_TMUX_SESSION:-skydive_vision_fleet}"
HOST="${VISION_HOST:-127.0.0.1}"
DTYPE="${VISION_DTYPE:-bfloat16}"
MASK_FMT="${VISION_DEFAULT_MASK_FMT:-zlib}"
WAIT_TIMEOUT="${VISION_BOOT_TIMEOUT:-120}"

VISION_PY="${VISION_PYTHON:-python3}"
MODEL_DIR="${SAM3_MODEL_DIR:-facebook/sam3}"
LOG_DIR="${VISION_LOG_DIR:-/var/tmp/skydive-vision-fleet}"

if [ $# -gt 0 ]; then
  case "$1" in
    start|restart|status|stop)
      ACTION="$1"
      shift
      ;;
  esac
fi

while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) GPUS_SPEC="$2"; shift 2 ;;
    --base-port) BASE_PORT="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --mask-format) MASK_FMT="$2"; shift 2 ;;
    --timeout) WAIT_TIMEOUT="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

expand_gpus() {
  local spec="$1"
  local out=()
  IFS=',' read -ra parts <<< "${spec// /,}"
  for part in "${parts[@]}"; do
    [ -z "$part" ] && continue
    if [[ "$part" == *-* ]]; then
      local a="${part%-*}"
      local b="${part#*-}"
      for ((i=a; i<=b; i++)); do out+=("$i"); done
    else
      out+=("$part")
    fi
  done
  echo "${out[@]}"
}

read -ra GPU_LIST <<< "$(expand_gpus "$GPUS_SPEC")"

check_health_url() {
  local url="$1"
  "$VISION_PY" - "$url" <<'PY' 2>/dev/null
import json, sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(sys.argv[1], timeout=2.0) as r:
    d = json.loads(r.read().decode("utf-8"))
    if d.get("ok"):
        print(f"OK gpu={d.get('gpu')} vram={d.get('vram_alloc_gb')}GB load={d.get('load_ms')}ms reqs={d.get('requests_served')} last={d.get('last_latency_ms')}ms")
        sys.exit(0)
sys.exit(1)
PY
}

fleet_status() {
  local ok_cnt=0
  local tot=${#GPU_LIST[@]}
  echo "[vision_fleet] host=$(hostname) user=$(whoami) cwd=$ROOT tmux=$SESSION"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[vision_fleet] tmux session '$SESSION' is RUNNING"
  else
    echo "[vision_fleet] tmux session '$SESSION' is NOT running"
  fi
  for g in "${GPU_LIST[@]}"; do
    local port=$((BASE_PORT + g))
    local url="http://${HOST}:${port}/health"
    local info=""
    if info="$(check_health_url "$url")"; then
      printf "  GPU %s -> %s : %s\n" "$g" "$url" "$info"
      ok_cnt=$((ok_cnt + 1))
    else
      printf "  GPU %s -> %s : DOWN\n" "$g" "$url"
    fi
  done
  echo "[vision_fleet] healthy=${ok_cnt}/${tot}"
  [ "$ok_cnt" -eq "$tot" ]
}

fleet_stop() {
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[vision_fleet] stopping tmux session '$SESSION' (leaving all other sessions untouched)..."
    tmux kill-session -t "$SESSION"
    sleep 1
  else
    echo "[vision_fleet] tmux session '$SESSION' not found."
  fi
}

fleet_start() {
  mkdir -p "$LOG_DIR/tmp"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[vision_fleet] tmux session '$SESSION' already exists; use 'restart' to recreate."
    fleet_status
    return $?
  fi

  # Pre-warm safetensors into OS page cache once so parallel GPU boots read at RAM bandwidth
  if [ -f "$MODEL_DIR/model.safetensors" ]; then
    echo "[vision_fleet] pre-warming model weights into OS page cache..."
    cat "$MODEL_DIR/model.safetensors" > /dev/null 2>&1 || true
  fi

  echo "[vision_fleet] launching ${#GPU_LIST[@]} GPU servers in tmux='$SESSION' (base_port=$BASE_PORT, dtype=$DTYPE)..."
  local first=1
  for g in "${GPU_LIST[@]}"; do
    local port=$((BASE_PORT + g))
    local logf="$LOG_DIR/gpu${g}_port${port}.log"
    local cmd
    cmd="cd '$ROOT' && \
      export CUDA_DEVICE_ORDER=PCI_BUS_ID \
      CUDA_VISIBLE_DEVICES=$g \
      VISION_GPU_ID=$g \
      VISION_HOST='$HOST' \
      VISION_PORT=$port \
      SAM3_MODEL_DIR='$MODEL_DIR' \
      VISION_DTYPE='$DTYPE' \
      VISION_DEFAULT_MASK_FMT='$MASK_FMT' \
      HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 \
      PYTHONDONTWRITEBYTECODE=1 \
      PYTHONNOUSERSITE=1 \
      OMP_NUM_THREADS=2 \
      OPENBLAS_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 \
      TOKENIZERS_PARALLELISM=false \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      TMPDIR='$LOG_DIR/tmp' && \
      exec '$VISION_PY' -u '$ROOT/src/vision_server.py' --host '$HOST' --port $port --gpu-id $g --model-dir '$MODEL_DIR' --dtype '$DTYPE' --default-mask-format '$MASK_FMT' 2>&1 | tee -a '$logf'"

    if [ "$first" -eq 1 ]; then
      tmux new-session -d -s "$SESSION" -n "gpu${g}" "bash -lc \"$cmd\""
      first=0
    else
      tmux new-window -t "$SESSION" -n "gpu${g}" "bash -lc \"$cmd\""
    fi
  done

  echo "[vision_fleet] waiting up to ${WAIT_TIMEOUT}s for all ${#GPU_LIST[@]} endpoints to pass /health..."
  local deadline=$((SECONDS + WAIT_TIMEOUT))
  while [ "$SECONDS" -lt "$deadline" ]; do
    local ready=0
    for g in "${GPU_LIST[@]}"; do
      local port=$((BASE_PORT + g))
      if check_health_url "http://${HOST}:${port}/health" >/dev/null 2>&1; then
        ready=$((ready + 1))
      fi
    done
    if [ "$ready" -eq "${#GPU_LIST[@]}" ]; then
      echo "[vision_fleet] ALL ${ready}/${#GPU_LIST[@]} GPU vision servers are LIVE!"
      fleet_status
      return 0
    fi
    sleep 2
  done

  echo "[vision_fleet] ERROR: timed out waiting for all GPUs to become healthy!" >&2
  fleet_status || true
  return 1
}

case "$ACTION" in
  start) fleet_start ;;
  stop) fleet_stop ;;
  restart) fleet_stop; fleet_start ;;
  status) fleet_status ;;
esac

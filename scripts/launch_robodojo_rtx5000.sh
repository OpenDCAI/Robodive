#!/usr/bin/env bash
# Launch Skydive-RUA RoboDojo Evaluation on RTX PRO 5000 (`openai/gpt-6.2-astra`, allow_sim_oracle=False).
#
# All cluster-local paths, credentials, and proxy settings MUST be placed in untracked `.env.local`
# (never hardcoded in tracked repository files):
#   ROBODOJO_REPO=/path/to/robodojo/repo
#   ROBODOJO_PYTHON=/path/to/python_isaac.sh
#   VISION_BASE_PORT=18900
#   OUTPUT_DIR=/path/to/outputs/robodojo_astra
#   OPENAI_API_KEY=...
#
# Usage:
#   ./scripts/launch_robodojo_rtx5000.sh --tasks stack_bowls --trials 1 --gpus 0
#   ./scripts/launch_robodojo_rtx5000.sh --mode benchmark --tasks auto --trials 3 --gpus 0-7 --loop-mode streaming_v4
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

MODEL="${SKYDIVE_MODEL:-openai/gpt-6.2-astra}"
LOOP_MODE="${SKYDIVE_LOOP_MODE:-streaming_v4}"
GPUS="${ROBODOJO_GPUS:-0}"
VISION_BASE_PORT="${VISION_BASE_PORT:-18900}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/robodojo_astra}"
ROBODOJO_PY="${ROBODOJO_PYTHON:-python3}"

ROBODOJO_REPO="${ROBODOJO_REPO:-${ROBODOJO_REPO_DIR:-}}"
if [ -z "${ROBODOJO_REPO:-}" ]; then
  echo "[launch_robodojo_rtx5000] ERROR: ROBODOJO_REPO / ROBODOJO_REPO_DIR is not set. Define it in .env.local or environment." >&2
  exit 2
fi

# RTX PRO 5000 single-node socket-only comms & pod-local /var/tmp caches (never touch /dev/shm)
CACHE_ROOT="${ROBODOJO_CACHE_ROOT:-/var/tmp/skydive-robodojo-cache}"
mkdir -p "$CACHE_ROOT/tmp" "$CACHE_ROOT/xdg" "$CACHE_ROOT/hf" "$CACHE_ROOT/omni" "$OUTPUT_DIR"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NCCL_NET=Socket
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
export NCCL_SHM_DISABLE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$CACHE_ROOT/tmp"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export OMNI_CACHE_DIR="$CACHE_ROOT/omni"
export ROBODOJO_CACHE_ROOT="$CACHE_ROOT"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=N
export ROBODOJO_REPO="$ROBODOJO_REPO"
export ROBODOJO_REPO_DIR="$ROBODOJO_REPO"
export ROBODOJO_PYTHON="$ROBODOJO_PY"
[ -n "${ROBODOJO_ASSETS_DIR:-}" ] && export ROBODOJO_ASSETS_DIR
[ -n "${ROBODOJO_EXPERIENCE_KIT:-}" ] && export ROBODOJO_EXPERIENCE_KIT
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "[launch_robodojo_rtx5000] model=$MODEL loop=$LOOP_MODE gpus=$GPUS"

exec "$ROBODOJO_PY" -u "$ROOT/src/eval_robodojo.py" \
  --model "$MODEL" \
  --loop-mode "$LOOP_MODE" \
  --perception-mode visual_rgbd \
  --robodojo-repo "$ROBODOJO_REPO" \
  --gpus "$GPUS" \
  --vision-base-port "$VISION_BASE_PORT" \
  --output-dir "$OUTPUT_DIR" \
  "$@"

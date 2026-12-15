#!/usr/bin/env bash
# Launch Skydive-RUA RoboDojo Evaluation on multi-user 3090 node (`deepseek/deepseek-v4.1-flash-1214`, allow_sim_oracle=False).
#
# CRITICAL SAFETY CONTRACT (zero root-disk writes, zero interference with occupied GPUs):
# - Never writes to `/` or `/tmp`: all temporary/cache dirs are routed under `$SKYDIVE_DATA_TMP`
#   (configured in untracked `.env.local` on a high-capacity data volume).
# - Never defaults to GPU 0; defaults to `--gpus 1` (or `$ROBODOJO_GPUS`) and supports dedicating
#   one GPU to the SAM 3 vision server via `$VISION_SERVER_URL` (e.g. http://127.0.0.1:18905).
#
# All node-local paths & credentials MUST be placed in untracked `.env.local`:
#   ROBODOJO_REPO=/path/to/RoboDojo
#   ROBODOJO_PYTHON=/path/to/python_or_wrapper
#   SKYDIVE_DATA_TMP=/path/to/large-disk/tmp
#   VISION_SERVER_URL=http://127.0.0.1:18905
#   OUTPUT_DIR=/path/to/outputs/robodojo_3090_deepseek
#   NOVITA_API_KEY=...
#
# Usage:
#   ./scripts/launch_robodojo_3090.sh --tasks stack_bowls --trials 1 --gpus 1
#   ./scripts/launch_robodojo_3090.sh --mode benchmark --tasks auto --trials 3 --gpus 1,2,3,4
set -euo pipefail

ROOT="${SKYDIVE_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

MODEL="${SKYDIVE_MODEL:-deepseek/deepseek-v4.1-flash-1214}"
LOOP_MODE="${SKYDIVE_LOOP_MODE:-streaming_v4}"
GPUS="${ROBODOJO_GPUS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/robodojo_3090_deepseek}"
ROBODOJO_PY="${ROBODOJO_PYTHON:-python3}"
ROBODOJO_REPO="${ROBODOJO_REPO:-${ROBODOJO_REPO_DIR:-}}"

if [ -z "${ROBODOJO_REPO:-}" ]; then
  echo "[launch_robodojo_3090] ERROR: ROBODOJO_REPO / ROBODOJO_REPO_DIR is not set. Define it in .env.local or environment." >&2
  exit 2
fi

DATA_TMP="${SKYDIVE_DATA_TMP:-$ROOT/.runtime_tmp}"
mkdir -p "$DATA_TMP/tmp" "$DATA_TMP/cache" "$DATA_TMP/hf" "$DATA_TMP/omni" "$OUTPUT_DIR"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$DATA_TMP/tmp"
export XDG_CACHE_HOME="$DATA_TMP/cache"
export HF_HOME="$DATA_TMP/hf"
export OMNI_CACHE_DIR="$DATA_TMP/omni"
export ROBODOJO_CACHE_ROOT="$DATA_TMP/omni"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PRIVACY_CONSENT=N
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"
export ROBODOJO_REPO="$ROBODOJO_REPO"
export ROBODOJO_PYTHON="$ROBODOJO_PY"
export PYTHONPATH="$ROOT/src${SKYDIVE_EXTRA_SITE:+:$SKYDIVE_EXTRA_SITE}${PYTHONPATH:+:$PYTHONPATH}"

VISION_ARGS=()
if [ -n "${VISION_SERVER_URL:-}" ]; then
  VISION_ARGS+=(--vision-server-url "$VISION_SERVER_URL")
else
  VISION_ARGS+=(--vision-base-port "${VISION_BASE_PORT:-18900}")
fi

echo "[launch_robodojo_3090] model=$MODEL loop=$LOOP_MODE gpus=$GPUS"

exec "$ROBODOJO_PY" -u "$ROOT/src/eval_robodojo.py" \
  --model "$MODEL" \
  --loop-mode "$LOOP_MODE" \
  --perception-mode visual_rgbd \
  --robodojo-repo "$ROBODOJO_REPO" \
  --gpus "$GPUS" \
  "${VISION_ARGS[@]}" \
  --output-dir "$OUTPUT_DIR" \
  "$@"

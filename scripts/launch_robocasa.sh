#!/usr/bin/env bash
# Launch Skydive-RUA Zero-Oracle RoboCasa Evaluation (`allow_sim_oracle=False`).
#
# All machine-local paths, credentials, and optional proxy settings MUST live in untracked
# `.env.local` (never hardcoded in tracked repository files):
#   ROBOCASA_PYTHON=/path/to/conda-robocasa/bin/python
#   ROBOCASA_REPO=/path/to/robocasa
#   ROBOSUITE_REPO=/path/to/robosuite
#   MESA_DIR=/path/to/mesa-env   # optional software EGL fallback
#   VISION_BASE_PORT=18900
#
# Usage:
#   ./scripts/launch_robocasa.sh --mode smoke --tasks TurnOnStove --trials 1 --gpus 0
#   ./scripts/launch_robocasa.sh --mode benchmark --tasks auto --trials 1 --gpus 0-7 --output-dir outputs/robocasa/sprint_v1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

ROBOCASA_PY="${ROBOCASA_PYTHON:-python3}"
MODEL="${SKYDIVE_MODEL:-openai/gpt-6.2-astra}"
LOOP_MODE="${SKYDIVE_LOOP_MODE:-streaming_v4}"
VISION_BASE_PORT="${VISION_BASE_PORT:-18900}"

# Private per-run temporary cache under node-local /var/tmp (chmod 700, NEVER /dev/shm)
CACHE_BASE="${ROBOCASA_CACHE_BASE:-/var/tmp}"
CACHE_ROOT="$(mktemp -d "${CACHE_BASE}/skydive-robocasa-XXXXXX")"
chmod 700 "$CACHE_ROOT"
trap 'rm -rf "$CACHE_ROOT"' EXIT
mkdir -p "$CACHE_ROOT/tmp" "$CACHE_ROOT/xdg" "$CACHE_ROOT/numba"

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$CACHE_ROOT/tmp"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export NUMBA_CACHE_DIR="$CACHE_ROOT/numba"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"

# Use Mesa EGL software renderer when MESA_DIR is configured (set ROBOCASA_USE_MESA=0 for native GPU EGL)
if [ -n "${MESA_DIR:-}" ] && [ -d "$MESA_DIR/lib" ] && [ "${ROBOCASA_USE_MESA:-1}" != "0" ]; then
  export LD_LIBRARY_PATH="$MESA_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export __EGL_VENDOR_LIBRARY_FILENAMES="$MESA_DIR/share/glvnd/egl_vendor.d/50_mesa.json"
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
  export EGL_PLATFORM="${EGL_PLATFORM:-surfaceless}"
  export GALLIUM_DRIVER="${GALLIUM_DRIVER:-llvmpipe}"
  export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
  export LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
else
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi

export ROBOCASA_PYTHON="$ROBOCASA_PY"
EXTRA_PY_PATHS="$ROOT/src"
[ -n "${ROBOCASA_REPO:-}" ] && [ -d "$ROBOCASA_REPO" ] && EXTRA_PY_PATHS="$ROBOCASA_REPO:$EXTRA_PY_PATHS"
[ -n "${ROBOSUITE_REPO:-}" ] && [ -d "$ROBOSUITE_REPO" ] && EXTRA_PY_PATHS="$ROBOSUITE_REPO:$EXTRA_PY_PATHS"
export PYTHONPATH="$EXTRA_PY_PATHS${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT"
echo "[launch_robocasa] model=$MODEL loop=$LOOP_MODE vision_base_port=$VISION_BASE_PORT"

"$ROBOCASA_PY" -u "$ROOT/src/eval_robocasa.py" \
  --model "$MODEL" \
  --loop-mode "$LOOP_MODE" \
  --perception-mode visual_rgbd \
  --vision-base-port "$VISION_BASE_PORT" \
  "$@"

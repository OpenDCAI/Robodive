#!/usr/bin/env bash
# Skydive-RUA v3 (Real2Real · Zero Sim Oracle) — Multi-GPU LIBERO Benchmark & Ablation Runner
# Usage:
#   ./run_eval.sh --mode smoke --gpus 0 --output-dir outputs/v3_smoke
#   ./run_eval.sh --mode benchmark --suite all4 --tasks all --trials 3 --gpus 0-7 --output-dir outputs/v3_bench_all4
#   ./run_eval.sh --mode ablation --suite libero_spatial --tasks all --trials 1 --gpus 0-7 --output-dir outputs/v3_ablation
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

PY="${LIBERO_PYTHON:-python3}"
LIBERO_REPO="${LIBERO_REPO:-$ROOT/third_party/LIBERO}"

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export TOKENIZERS_PARALLELISM=false

# Keep temporary caches on local fast disk, never /dev/shm
export TMPDIR="${TMPDIR:-/var/tmp/skydive-eval-tmp}"
mkdir -p "$TMPDIR"

if [ -n "${MESA_DIR:-}" ] && [ -d "$MESA_DIR/lib" ]; then
  export LD_LIBRARY_PATH="$MESA_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export __EGL_VENDOR_LIBRARY_FILENAMES="$MESA_DIR/share/glvnd/egl_vendor.d/50_mesa.json"
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
  export EGL_PLATFORM="${EGL_PLATFORM:-surfaceless}"
  export GALLIUM_DRIVER="${GALLIUM_DRIVER:-llvmpipe}"
  export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
  export LP_NUM_THREADS="${LP_NUM_THREADS:-8}"
else
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi

if [[ -n "${TMUX:-}" ]] && [[ -z "${TMUX_SESSION_NAME:-}" ]]; then
  export TMUX_SESSION_NAME="$(tmux display-message -p '#S' 2>/dev/null || true)"
fi

export PYTHONPATH="$LIBERO_REPO:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
echo "[run_eval.sh] cwd=$(pwd) tmux=${TMUX_SESSION_NAME:-none} PY=${PY}"
exec "$PY" -u "$ROOT/src/eval_libero.py" "$@"

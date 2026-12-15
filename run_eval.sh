#!/usr/bin/env bash
# Skydive-RUA — LIBERO Benchmark & Ablation Runner
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

PY="${LIBERO_PYTHON:-python3}"
LIBERO_REPO="${LIBERO_REPO:-$ROOT/third_party/LIBERO}"

export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false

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

export PYTHONPATH="$LIBERO_REPO:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
exec "$PY" -u "$ROOT/src/eval_libero.py" "$@"

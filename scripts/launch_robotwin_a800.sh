#!/usr/bin/env bash
# Launch Skydive-RUA RoboTwin 2.0 Evaluation on A800 (Real2Real · Zero Sim Oracle).
#
# All cluster-local paths, driver ICD paths, credentials, and proxy settings MUST live
# in untracked `.env.local` or the caller's environment (never hardcoded in tracked files):
#   ROBOTWIN_REPO_DIR=/path/to/robotwin/repo
#   ROBOTWIN_PYTHON=/path/to/conda-robotwin/bin/python
#   ROBOTWIN_EXTRA_SITE=/path/to/.robotwin_site
#   ROBOTWIN_VK_ICD=/path/to/nvidia_icd.json
#   ROBOTWIN_EGL_ICD=/path/to/10_nvidia.json
#   ROBOTWIN_NV_GL_LIB=/path/to/nvidia-gl/usr/lib/x86_64-linux-gnu
#   ROBOTWIN_EGL_LIB=/path/to/libegl/lib
#   VISION_BASE_PORT=18900
#   OUTPUT_DIR=/path/to/outputs/robotwin
#   OPENAI_API_KEY=...
#
# Usage:
#   bash scripts/launch_robotwin_a800.sh --tasks click_bell --seeds 0 --gpus 0
#   bash scripts/launch_robotwin_a800.sh --tasks auto --seeds 0-2 --gpus 0-7 --loop-mode streaming_v4
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

MODEL="${SKYDIVE_MODEL:-openai/gpt-6.2-astra}"
LOOP_MODE="${SKYDIVE_LOOP_MODE:-streaming_v4}"
GPUS="${ROBOTWIN_GPUS:-0}"
VISION_BASE_PORT="${VISION_BASE_PORT:-18900}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/robotwin}"
ROBOTWIN_PY="${ROBOTWIN_PYTHON:-python3}"

ROBOTWIN_REPO="${ROBOTWIN_REPO_DIR:-${ROBOTWIN_REPO:-}}"
if [ -z "${ROBOTWIN_REPO:-}" ]; then
  echo "[launch_robotwin_a800] ERROR: ROBOTWIN_REPO_DIR is not set. Define it in .env.local or environment." >&2
  exit 2
fi

CACHE_ROOT="${ROBOTWIN_CACHE_ROOT:-/var/tmp/skydive-robotwin-cache}"
mkdir -p "$CACHE_ROOT/tmp" "$CACHE_ROOT/xdg" "$CACHE_ROOT/vk" "$CACHE_ROOT/warp" "$OUTPUT_DIR"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export ROBOTWIN_SHADER="${ROBOTWIN_SHADER:-default}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$CACHE_ROOT/tmp"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export WARP_CACHE_PATH="$CACHE_ROOT/warp"
export ROBOTWIN_REPO_DIR="$ROBOTWIN_REPO"
export ROBOTWIN_PYTHON="$ROBOTWIN_PY"

# Vulkan / EGL ICD configuration (from untracked .env.local or caller env)
[ -n "${ROBOTWIN_VK_ICD:-}" ] && export VK_ICD_FILENAMES="$ROBOTWIN_VK_ICD"
[ -n "${ROBOTWIN_EGL_ICD:-}" ] && export __EGL_VENDOR_LIBRARY_FILENAMES="$ROBOTWIN_EGL_ICD"

EXTRA_LD=""
[ -n "${ROBOTWIN_NV_GL_LIB:-}" ] && EXTRA_LD="${ROBOTWIN_NV_GL_LIB}"
if [ -n "${ROBOTWIN_EGL_LIB:-}" ]; then
  EXTRA_LD="${EXTRA_LD:+${EXTRA_LD}:}${ROBOTWIN_EGL_LIB}"
fi
if [ -n "$EXTRA_LD" ]; then
  export LD_LIBRARY_PATH="${EXTRA_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Auto-detect SAPIEN bundled Vulkan 1.3 loader when host loader is older
if [ -z "${SAPIEN_VULKAN_LIBRARY_PATH:-}" ]; then
  SAPIEN_VK_CANDIDATE="$("$ROBOTWIN_PY" -c 'import importlib.util, os; s=importlib.util.find_spec("sapien"); p=os.path.join(os.path.dirname(s.origin), "vulkan_library", "libvulkan.so.1.3.224") if s and s.origin else ""; print(p if p and os.path.isfile(p) else "")' 2>/dev/null || true)"
  if [ -n "$SAPIEN_VK_CANDIDATE" ]; then
    export SAPIEN_VULKAN_LIBRARY_PATH="$SAPIEN_VK_CANDIDATE"
  fi
fi

EXTRA_PY="$ROOT/src"
if [ -n "${ROBOTWIN_EXTRA_SITE:-}" ] && [ -d "${ROBOTWIN_EXTRA_SITE}" ]; then
  EXTRA_PY="${EXTRA_PY}:${ROBOTWIN_EXTRA_SITE}"
fi
export PYTHONPATH="${EXTRA_PY}${PYTHONPATH:+:$PYTHONPATH}"

echo "[launch_robotwin_a800] model=$MODEL loop=$LOOP_MODE gpus=$GPUS"

exec "$ROBOTWIN_PY" -u "$ROOT/src/eval_robotwin.py" \
  --model "$MODEL" \
  --loop-mode "$LOOP_MODE" \
  --robotwin-repo "$ROBOTWIN_REPO" \
  --gpus "$GPUS" \
  --vision-base-port "$VISION_BASE_PORT" \
  --output-dir "$OUTPUT_DIR" \
  "$@"

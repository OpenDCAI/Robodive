#!/usr/bin/env bash
# Zero-leak, isolated launcher for Skydive-RUA LIBERO-Plus & LIBERO-Pro evaluation.
# Strictly uses `conda-libero-plus` + independent `LIBERO_CONFIG_PATH` & `LIBERO_REPO`
# (never mixes with base `conda-libero` and never writes outputs to read-only benchmark dirs).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Load optional untracked server-local environment overrides (gitignored)
if [ -f "${REPO_ROOT}/.env.local" ]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env.local"
fi

# Resolve LIBERO-Plus & LIBERO-Pro paths purely via environment variables
: "${LIBERO_PLUS_ROOT:?Set LIBERO_PLUS_ROOT (e.g. in .env.local or env) to the pre-installed libero-plus root}"
LIBERO_PLUS_PYTHON="${LIBERO_PLUS_PYTHON:-${LIBERO_PLUS_ROOT}/conda-libero-plus/bin/python}"
LIBERO_PLUS_REPO="${LIBERO_PLUS_REPO:-${LIBERO_PLUS_ROOT}/repo}"
LIBERO_PLUS_CONFIG="${LIBERO_PLUS_CONFIG:-${LIBERO_PLUS_ROOT}/config}"
LIBERO_PLUS_EXTRA_SITE="${LIBERO_PLUS_EXTRA_SITE:-${REPO_ROOT}/.libero_plus_site}"
MAGICK_HOME="${MAGICK_HOME:-${LIBERO_PLUS_ROOT}/conda-imagemagick}"

if [ ! -x "${LIBERO_PLUS_PYTHON}" ]; then
  echo "ERROR: LIBERO_PLUS_PYTHON not executable: ${LIBERO_PLUS_PYTHON}" >&2
  exit 1
fi
if [ ! -d "${LIBERO_PLUS_REPO}" ]; then
  echo "ERROR: LIBERO_PLUS_REPO directory not found: ${LIBERO_PLUS_REPO}" >&2
  exit 1
fi

# Override base LIBERO_REPO / LIBERO_CONFIG_PATH strictly to LIBERO-Plus!
export LIBERO_REPO="${LIBERO_PLUS_REPO}"
export LIBERO_CONFIG_PATH="${LIBERO_PLUS_CONFIG}"
export LIBERO_PLUS_REPO
export MAGICK_HOME
export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export LP_NUM_THREADS="${LP_NUM_THREADS:-8}"

# Mesa software EGL + ImageMagick library paths (preserving existing LD_LIBRARY_PATH)
EXTRA_LD=""
if [ -n "${MESA_DIR:-}" ] && [ -d "${MESA_DIR}/lib" ]; then
  EXTRA_LD="${MESA_DIR}/lib"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${MESA_DIR}/share/glvnd/egl_vendor.d/50_mesa.json"
  export MUJOCO_GL=egl
  export MUJOCO_EGL_DEVICE_ID=0
  export EGL_PLATFORM=surfaceless
  export GALLIUM_DRIVER=llvmpipe
  export LIBGL_ALWAYS_SOFTWARE=1
fi
if [ -d "${MAGICK_HOME}/lib" ]; then
  EXTRA_LD="${EXTRA_LD:+${EXTRA_LD}:}${MAGICK_HOME}/lib"
fi
if [ -n "${EXTRA_LD}" ]; then
  export LD_LIBRARY_PATH="${EXTRA_LD}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

EXTRA_PY="${LIBERO_PLUS_REPO}:${REPO_ROOT}/src"
if [ -d "${LIBERO_PLUS_EXTRA_SITE}" ]; then
  EXTRA_PY="${LIBERO_PLUS_EXTRA_SITE}:${EXTRA_PY}"
fi
export PYTHONPATH="${EXTRA_PY}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${LIBERO_PLUS_PYTHON}" "${REPO_ROOT}/src/eval_libero_plus_pro.py" "$@"

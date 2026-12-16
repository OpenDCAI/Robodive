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

# Parse --benchmark strictly (reject repeated --benchmark flags to prevent shell/argparse divergence)
BENCHMARK_MODE="libero_plus"
BENCHMARK_SEEN=0
PREV_ARG=""
for arg in "$@"; do
  if [ "${PREV_ARG}" = "--benchmark" ]; then
    BENCHMARK_MODE="${arg}"
    BENCHMARK_SEEN=$((BENCHMARK_SEEN + 1))
    PREV_ARG=""
    continue
  fi
  case "${arg}" in
    --benchmark)
      PREV_ARG="--benchmark"
      continue
      ;;
    --benchmark=*)
      BENCHMARK_MODE="${arg#--benchmark=}"
      BENCHMARK_SEEN=$((BENCHMARK_SEEN + 1))
      PREV_ARG=""
      continue
      ;;
  esac
  PREV_ARG=""
done
if [ "${PREV_ARG}" = "--benchmark" ]; then
  echo "ERROR: --benchmark requires a value (libero_plus or libero_pro)" >&2
  exit 1
fi
if [ "${BENCHMARK_SEEN}" -gt 1 ]; then
  echo "ERROR: Repeated --benchmark flags are forbidden (found ${BENCHMARK_SEEN})" >&2
  exit 1
fi

# Resolve LIBERO-Plus & LIBERO-Pro paths purely via environment variables
: "${LIBERO_PLUS_ROOT:?Set LIBERO_PLUS_ROOT (e.g. in .env.local or env) to the pre-installed libero-plus root}"
LIBERO_PLUS_PYTHON="${LIBERO_PLUS_PYTHON:-${LIBERO_PLUS_ROOT}/conda-libero-plus/bin/python}"
if [ -n "${LIBERO_PRO_REPO:-}" ] && [ ! -d "${LIBERO_PRO_REPO}" ]; then
  echo "ERROR: LIBERO_PRO_REPO is set but is not a directory: ${LIBERO_PRO_REPO}" >&2
  exit 1
fi
if [ "${BENCHMARK_MODE}" = "libero_pro" ]; then
  : "${LIBERO_PRO_REPO:?Set LIBERO_PRO_REPO (e.g. in .env.local or env) for --benchmark libero_pro; refusing fallback to LIBERO-Plus repo}"
  : "${LIBERO_PRO_CONFIG:?Set LIBERO_PRO_CONFIG (e.g. in .env.local or env) for --benchmark libero_pro; refusing fallback to LIBERO-Plus config}"
  ACTIVE_LIBERO_REPO="${LIBERO_PRO_REPO}"
  ACTIVE_LIBERO_CONFIG="${LIBERO_PRO_CONFIG}"
elif [ "${BENCHMARK_MODE}" = "libero_plus" ]; then
  ACTIVE_LIBERO_REPO="${LIBERO_PLUS_REPO:-${LIBERO_PLUS_ROOT}/repo}"
  ACTIVE_LIBERO_CONFIG="${LIBERO_PLUS_CONFIG:-${LIBERO_PLUS_ROOT}/config}"
else
  echo "ERROR: Unsupported --benchmark mode '${BENCHMARK_MODE}' (expected libero_plus or libero_pro)" >&2
  exit 1
fi
LIBERO_PLUS_EXTRA_SITE="${LIBERO_PLUS_EXTRA_SITE:-${REPO_ROOT}/.libero_plus_site}"
MAGICK_HOME="${MAGICK_HOME:-${LIBERO_PLUS_ROOT}/conda-imagemagick}"

if [ ! -x "${LIBERO_PLUS_PYTHON}" ]; then
  echo "ERROR: LIBERO_PLUS_PYTHON not executable: ${LIBERO_PLUS_PYTHON}" >&2
  exit 1
fi
if [ ! -d "${ACTIVE_LIBERO_REPO}" ]; then
  echo "ERROR: ACTIVE_LIBERO_REPO directory not found: ${ACTIVE_LIBERO_REPO}" >&2
  exit 1
fi
if [ ! -d "${ACTIVE_LIBERO_CONFIG}" ]; then
  echo "ERROR: ACTIVE_LIBERO_CONFIG directory not found: ${ACTIVE_LIBERO_CONFIG}" >&2
  exit 1
fi

# Override base LIBERO_REPO / LIBERO_CONFIG_PATH strictly to the active benchmark repo!
export LIBERO_REPO="${ACTIVE_LIBERO_REPO}"
export LIBERO_CONFIG_PATH="${ACTIVE_LIBERO_CONFIG}"
export LIBERO_PLUS_REPO="${LIBERO_PLUS_REPO:-${LIBERO_PLUS_ROOT}/repo}"
export MAGICK_HOME
export PYTHONNOUSERSITE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export LP_NUM_THREADS="${LP_NUM_THREADS:-4}"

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

# Place ACTIVE_LIBERO_REPO strictly FIRST on PYTHONPATH ahead of any extra site-packages!
EXTRA_PY="${ACTIVE_LIBERO_REPO}:${REPO_ROOT}/src"
if [ -d "${LIBERO_PLUS_EXTRA_SITE}" ]; then
  EXTRA_PY="${EXTRA_PY}:${LIBERO_PLUS_EXTRA_SITE}"
fi
export PYTHONPATH="${EXTRA_PY}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${LIBERO_PLUS_PYTHON}" "${REPO_ROOT}/src/eval_libero_plus_pro.py" "$@"

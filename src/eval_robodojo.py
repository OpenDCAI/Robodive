"""Skydive-RUA Unified RoboDojo Benchmark & Ablation Runner (Real2Real · Zero Sim Oracle).

Supports BOTH multi-GPU RTX PRO 5000 / A800 (`openai/gpt-6.2-astra` -> `ASTRA_PROFILE`) AND 3090 clusters
(`deepseek/deepseek-v4.1-flash-1214` -> `DEEPSEEK_PROFILE`) using 100% of the unified
Skydive-RUA core (`VisualRGBDPerception`, `run_episode` / `run_episode_async_3clock`,
`SmoothHotSwapOTG`, `HUDRecorder`, and `VLMClient`) with ZERO edits to LIBERO files.

Key Guarantees:
- Strict `allow_sim_oracle=False` on `RoboDojoHarnessEnv`: policy sees ONLY calibrated
  RGB-D cameras (`cam_head` + active wrist), robot proprioception, and URDF kinematics.
- Strict external post-episode evaluation: `harness_loop.run_episode()` NEVER reads
  `env.check_success()` or `env.get_task_score()`. Immediately after `run_episode()` returns,
  this evaluator grades the frozen policy-terminal state via RoboDojo's official
  `env.evaluate_task_outcome()` (`success` + `score` in `[0, 100]`) with zero post-policy motion.
- Multi-GPU parallel worker pool supporting BOTH per-GPU vision fleets
  (`--vision-base-port 18900`) AND shared dedicated-GPU vision servers (`--vision-server-url`).
- Crash-safe atomic per-episode JSON saving, single-pass immutable finalization, `--recompute-report`, and RAM/SHM guard.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import copy
import datetime
import hashlib
import inspect
import json
import math
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import EpisodeResult, HarnessConfig, run_episode
from hud_renderer import HUDRecorder
from robodojo_env import (
    RoboDojoHarnessEnv,
    close_simulation_app,
    list_robodojo_tasks,
)

DEFAULT_SMOKE_TASKS = ("stack_bowls",)
DEFAULT_BENCHMARK_TASKS = (
    "stack_bowls",
    "stack_blocks",
    "align_blocks",
    "pack_objects_into_box",
    "put_bottles_into_dustbin",
    "organize_table",
    "push_T",
    "general_pickup",
)

DIMENSION_ORDER = ("generalization", "memory", "precision", "long-horizon", "open")


# ---------------------------------------------------------------------------
# Condition / Ablation Config Builder (Unified with eval_libero.py)
# ---------------------------------------------------------------------------
def _resolve_model_profile_name(model: str) -> str:
    try:
        from vlm_client import get_model_profile

        return str(get_model_profile(model).name)
    except Exception:
        low = str(model or "").lower()
        return "deepseek" if "deepseek" in low else "astra"


def _make_harness_config(**kwargs: Any) -> HarnessConfig:
    sig = inspect.signature(HarnessConfig)
    unsupported = sorted(set(kwargs.keys()) - set(sig.parameters.keys()))
    if unsupported:
        raise TypeError(f"Unsupported HarnessConfig parameter(s): {unsupported}")
    return HarnessConfig(**kwargs)


_KNOWN_CONDITIONS = frozenset(
    {
        "A0_single_move_legacy",
        "A0_baseline_single_move",
        "A1_multimove_4phase",
        "A1_multimove_3d",
        "B0_turn_batch",
        "B0_batch_json",
        "A2_skydive_rua_full",
        "B1_skydive_rua_full",
        "C0_skydive_v5_async_3clock",
        "v5_async_3clock",
    }
)


def resolve_effective_loop_mode(condition: str, requested_loop_mode: str) -> str:
    """Resolve the exact effective execution loop mode for a condition (never silently mismatched)."""
    if condition not in _KNOWN_CONDITIONS:
        raise ValueError(
            f"Unknown RoboDojo evaluation condition {condition!r}; expected one of {sorted(_KNOWN_CONDITIONS)}."
        )
    if condition in ("C0_skydive_v5_async_3clock", "v5_async_3clock"):
        return "async_3clock"
    if condition in (
        "A0_single_move_legacy",
        "A0_baseline_single_move",
        "A1_multimove_4phase",
        "A1_multimove_3d",
        "B0_turn_batch",
        "B0_batch_json",
    ):
        return "streaming_v4"
    if requested_loop_mode not in ("streaming_v4", "async_3clock"):
        raise ValueError(f"Unsupported loop_mode={requested_loop_mode!r}.")
    return str(requested_loop_mode)


def build_robodojo_harness_config(
    name: str,
    *,
    max_turns: int = 12,
    max_tokens: int = 1000,
    max_episode_s: float = 450.0,
    enable_midflight_hotswap: bool = False,
    loop_mode: str = "streaming_v4",
    verbose: bool = False,
) -> HarnessConfig:
    """Build a unified `HarnessConfig` for RoboDojo supporting `streaming_v4` & `async_3clock`."""
    eff_loop = resolve_effective_loop_mode(name, loop_mode)
    use_async = eff_loop == "async_3clock"
    if name in ("A0_single_move_legacy", "A0_baseline_single_move"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=False,
            enable_watchdog=False,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=True,
            enable_streaming_liftoff=False,
            enable_otg_servo=False,
            enable_midflight_hotswap=False,
            enable_async_3clock=False,
            max_phases_per_turn=1,
            max_tokens=min(max_tokens, 320),
            force_effort="low",
            verbose=verbose,
        )
    if name in ("A1_multimove_4phase", "A1_multimove_3d"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=False,
            enable_watchdog=False,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=True,
            enable_streaming_liftoff=False,
            enable_otg_servo=False,
            enable_midflight_hotswap=False,
            enable_async_3clock=False,
            max_phases_per_turn=4,
            max_tokens=max_tokens,
            force_effort="low",
            verbose=verbose,
        )
    if name in ("B0_turn_batch", "B0_batch_json"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            enable_streaming_liftoff=False,
            enable_otg_servo=True,
            otg_v_max=0.65,
            otg_a_max=4.0,
            otg_max_plant_lead_m=0.06,
            enable_midflight_hotswap=False,
            enable_async_3clock=False,
            max_phases_per_turn=16,
            max_tokens=max_tokens,
            force_effort=None,
            verbose=verbose,
        )
    # Default: Full Skydive-RUA (v4 SSE Streaming or v5 3-Clock Async)
    return _make_harness_config(
        max_turns=max_turns,
        enable_preview=True,
        enable_watchdog=True,
        enable_escalation=True,
        enable_lookahead=not use_async,
        enable_active_3d=True,
        enable_streaming_liftoff=True,
        enable_otg_servo=True,
        otg_v_max=0.65,
        otg_a_max=4.0,
        otg_max_plant_lead_m=0.06,
        enable_midflight_hotswap=bool(enable_midflight_hotswap),
        enable_async_3clock=bool(use_async),
        async_max_episode_s=float(max(30.0, float(max_episode_s))),
        async_max_vlm_calls=int(max(1, int(max_turns))),
        max_phases_per_turn=16,
        max_tokens=max_tokens,
        force_effort=None,
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# Resource Guard & Health Checks
# ---------------------------------------------------------------------------
def sample_system_resources(gpu_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    info: Dict[str, Any] = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds")}
    try:
        meminfo: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = int(parts[1]) * 1024
        tot = meminfo.get("MemTotal", 0)
        avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        used = max(0, tot - avail)
        info["ram_total_gb"] = round(tot / (1024 ** 3), 2)
        info["ram_used_gb"] = round(used / (1024 ** 3), 2)
        info["ram_used_pct"] = round((used / tot) * 100.0, 2) if tot > 0 else 0.0
    except Exception as exc:
        info["ram_error"] = str(exc)

    try:
        st = os.statvfs("/dev/shm")
        shm_tot = st.f_blocks * st.f_frsize
        shm_used = (st.f_blocks - st.f_bavail) * st.f_frsize
        cap = min(8_000_000_000, shm_tot) if shm_tot > 0 else 8_000_000_000
        info["shm_used_mb"] = round(shm_used / (1024 ** 2), 2)
        info["shm_used_pct_cap"] = round((shm_used / cap) * 100.0, 2) if cap > 0 else 0.0
    except Exception as exc:
        info["shm_error"] = str(exc)

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        gpus = []
        want = set(int(g) for g in gpu_ids) if gpu_ids else None
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                idx = int(parts[0])
                if want is not None and idx not in want:
                    continue
                mem_u, mem_t = float(parts[3]), float(parts[4])
                gpus.append(
                    {
                        "index": idx,
                        "name": parts[1],
                        "util_pct": float(parts[2]),
                        "mem_used_mib": mem_u,
                        "mem_total_mib": mem_t,
                        "mem_pct": round((mem_u / mem_t) * 100.0, 2) if mem_t > 0 else 0.0,
                    }
                )
        info["gpus"] = gpus
    except Exception as exc:
        info["gpu_error"] = str(exc)

    info["compliant_ram_shm"] = (
        info.get("ram_used_pct", 0.0) < 85.0 and info.get("shm_used_pct_cap", 0.0) < 85.0
    )
    return info


def check_resource_guard_or_abort(snapshot: Dict[str, Any]) -> None:
    ram_pct = float(snapshot.get("ram_used_pct", 0.0))
    shm_pct = float(snapshot.get("shm_used_pct_cap", 0.0))
    if ram_pct >= 85.0 or shm_pct >= 85.0:
        raise RuntimeError(
            f"RESOURCE GUARD ABORT: RAM={ram_pct:.1f}% /dev/shm={shm_pct:.1f}% (>=85% threshold!)"
        )


_VISION_ATTESTATION_REQUIRED_STR_KEYS = (
    "model",
    "dtype",
    "weights_sha256",
    "config_sha256",
    "server_code_sha256",
)
_VISION_HEX64_KEYS = ("weights_sha256", "config_sha256", "server_code_sha256")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VISION_OPTIONAL_IDENTITY_KEYS = (
    "model_id",
    "model_name",
    "checkpoint",
    "version",
    "backend",
    "vision_model",
    "service",
    "max_concept_batch",
    "default_mask_format",
)
UNVERIFIED_VISION_DIAGNOSTIC_TOKEN = "unverified_diagnostic_only"


def _stream_file_sha256(fp: Path, chunk_size: int = 1_048_576) -> str:
    """Compute full-file streaming SHA-256 in 1 MiB chunks (never size-only or head/tail sampling)."""
    h = hashlib.sha256()
    with open(fp, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_local_vision_server_code_sha256() -> str:
    """Independently compute the full 64-hex SHA-256 of the local repository's `src/vision_server.py`."""
    vs_path = SRC_DIR / "vision_server.py"
    if not vs_path.is_file():
        raise FileNotFoundError("Local src/vision_server.py not found; cannot verify vision server code digest.")
    return _stream_file_sha256(vs_path)


def probe_vision_health_identity(
    url: str,
    timeout_s: float = 3.0,
    *,
    verify_local_server_code: bool = True,
    expected_weights_sha256: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Probe live vision `/health`, strictly enforce 64-hex digests (`weights_sha256`, `config_sha256`,
    `server_code_sha256`), strict field types (`ok`, `ready`, `model`, `dtype`, `roi_input_size`,
    `roi_cuda_graph`), and local `src/vision_server.py` SHA-256 cross-check; return a privacy-preserving
    64-hex digest hashed from RAW unredacted identity fields (zero URLs/paths persisted)."""
    health_url = url.rstrip("/") + "/health"
    try:
        req = urllib.request.Request(health_url, method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            if not (200 <= resp.status < 300):
                return False, {"status": "http_error"}
            raw_body = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return False, {"status": "unreachable"}

    try:
        data = json.loads(raw_body)
    except Exception:
        return False, {"status": "invalid_health_payload"}
    if not isinstance(data, dict):
        return False, {"status": "invalid_health_payload"}
    if data.get("ok") is not True or data.get("ready") is not True:
        return False, {"status": "not_ready"}

    raw_identity: Dict[str, Any] = {"ok": True, "ready": True}
    for k in _VISION_ATTESTATION_REQUIRED_STR_KEYS:
        val = data.get(k)
        if not isinstance(val, str) or not val.strip():
            return False, {"status": f"missing_vision_attestation:{k}"}
        if k in _VISION_HEX64_KEYS and not _HEX64_RE.match(val.lower()):
            return False, {"status": f"invalid_hex64_digest:{k}"}
        raw_identity[k] = val.lower() if k in _VISION_HEX64_KEYS else val

    if verify_local_server_code:
        try:
            local_vs_sha = compute_local_vision_server_code_sha256()
        except OSError:
            return False, {"status": "missing_local_vision_server_code"}
        if raw_identity["server_code_sha256"] != local_vs_sha:
            return False, {"status": "server_code_sha256_mismatch"}

    if expected_weights_sha256 is not None:
        exp_w = str(expected_weights_sha256).strip().lower()
        if not _HEX64_RE.match(exp_w):
            return False, {"status": "invalid_expected_weights_sha256"}
        if raw_identity["weights_sha256"] != exp_w:
            return False, {"status": "weights_sha256_mismatch"}

    roi_sz = data.get("roi_input_size")
    if type(roi_sz) is not int or roi_sz <= 0:
        return False, {"status": "missing_vision_attestation:roi_input_size"}
    raw_identity["roi_input_size"] = roi_sz

    roi_cg = data.get("roi_cuda_graph")
    if type(roi_cg) is not bool:
        return False, {"status": "missing_vision_attestation:roi_cuda_graph"}
    raw_identity["roi_cuda_graph"] = roi_cg

    for k in _VISION_OPTIONAL_IDENTITY_KEYS:
        if k in data and data[k] is not None and data[k] != "":
            raw_identity[k] = data[k]

    # Hash RAW, UNREDACTED canonical identity keys so distinct checkpoint paths/weights never collapse!
    identity_sha = hashlib.sha256(
        json.dumps(raw_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    sanitized_meta: Dict[str, Any] = {}
    for k, v in raw_identity.items():
        if isinstance(v, (bool, int, float)):
            sanitized_meta[k] = v
        elif isinstance(v, str):
            # Keep short non-path, non-URL identifiers & SHA digests; redact local paths/URLs
            if "://" in v or v.startswith("/") or "\\" in v or ":" in v:
                sanitized_meta[k] = "<REDACTED>"
            else:
                sanitized_meta[k] = v
    verification_mode = (
        "server_code_and_weights_pinned"
        if expected_weights_sha256 is not None
        else "server_code_verified_self_reported_weights"
    )
    return True, {
        "vision_identity_sha256": identity_sha,
        "meta": sanitized_meta,
        "vision_verification_mode": verification_mode,
    }


def resolve_vision_identity_for_urls(
    urls: Sequence[str],
    *,
    skip_health_check: bool = False,
    expected_weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify every vision endpoint is healthy, code-verified, and homogeneous across the fleet."""
    if skip_health_check:
        return {
            "vision_identity_sha256": UNVERIFIED_VISION_DIAGNOSTIC_TOKEN,
            "meta": {},
            "diagnostic_only": True,
            "vision_verification_mode": "diagnostic_unverified",
        }
    if not urls:
        raise RuntimeError("No vision server URLs configured for scored RoboDojo run.")
    seen_sha: Optional[str] = None
    seen_meta: Dict[str, Any] = {}
    seen_mode = "server_code_verified_self_reported_weights"
    for idx, url in enumerate(sorted(set(urls))):
        ok, info = probe_vision_health_identity(
            url,
            verify_local_server_code=True,
            expected_weights_sha256=expected_weights_sha256,
        )
        if not ok:
            raise RuntimeError(
                f"Vision server health/identity verification failed on endpoint #{idx} ({info.get('status', 'error')}). "
                "Start healthy SAM 3 vision server(s) matching local src/vision_server.py and exposing valid 64-hex "
                "weights_sha256/config_sha256/server_code_sha256 digests, or pass --skip-vision-health-check "
                "for non-scorable diagnostic runs."
            )
        sha = str(info["vision_identity_sha256"])
        if seen_sha is None:
            seen_sha = sha
            seen_meta = dict(info.get("meta") or {})
            seen_mode = str(info.get("vision_verification_mode") or seen_mode)
        elif sha != seen_sha:
            raise RuntimeError(
                f"Heterogeneous vision server identities detected across GPU fleet "
                f"({sha!r} != {seen_sha!r}); all workers in one run must use identical vision servers."
            )
    return {
        "vision_identity_sha256": str(seen_sha),
        "meta": seen_meta,
        "diagnostic_only": False,
        "vision_verification_mode": seen_mode,
    }


def check_vision_url(url: str, timeout_s: float = 3.0) -> bool:
    ok, _ = probe_vision_health_identity(url, timeout_s=timeout_s)
    return ok


# ---------------------------------------------------------------------------
# Task / GPU / Layout Spec Parsing
# ---------------------------------------------------------------------------
def parse_int_list(spec: str, default_n: int = 1) -> List[int]:
    s = spec.strip().lower()
    if s in ("all", "*"):
        return list(range(default_n))
    out: List[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return sorted(set(out))


def parse_gpu_list(spec: Optional[str]) -> List[int]:
    """Parse GPU slot list preserving explicit duplicates (e.g. '0,0,1,1' for multi-slot stacking)."""
    if not spec:
        env_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip()
        if not env_cvd:
            return [0]
        return [int(x.strip()) for x in env_cvd.split(",") if x.strip().isdigit()]
    s = spec.strip().lower()
    if s in ("all", "*"):
        return list(range(8))
    out: List[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out or [0]


def resolve_task_episodes(
    *,
    mode: str,
    tasks_spec: str,
    dimension: Optional[str],
    trials: int,
    layout_ids_spec: Optional[str],
    robodojo_repo: Optional[str],
) -> Tuple[List[Tuple[str, int]], Dict[str, str]]:
    """Resolve ordered `(task_name, layout_id)` pairs + `{task_name: dimension}` lookup."""
    dim_map: Dict[str, str] = {}
    inventory_names: List[str] = []
    try:
        inv = list_robodojo_tasks(robodojo_repo=robodojo_repo, dimension=dimension)
        for row in inv:
            tname = str(row["name"])
            inventory_names.append(tname)
            dim_map[tname] = str(row.get("dimension") or "unknown")
    except Exception:
        # Allows unit tests or --recompute-report without ROBODOJO_REPO mounted
        inv = []

    raw = tasks_spec.strip()
    if raw.lower() in ("all", "*"):
        if not inventory_names:
            raise RuntimeError("Cannot expand --tasks all without a valid ROBODOJO_REPO.")
        task_names = inventory_names
    elif raw.lower() == "auto":
        if dimension and dimension.strip().lower() not in ("all", "*"):
            if not inventory_names:
                raise RuntimeError(
                    f"Explicit --dimension={dimension!r} could not be resolved from RoboDojo task inventory "
                    "(missing ROBODOJO_REPO or zero runnable tasks match this dimension)."
                )
            task_names = inventory_names
        elif mode == "smoke":
            task_names = list(DEFAULT_SMOKE_TASKS)
        else:
            task_names = list(DEFAULT_BENCHMARK_TASKS)
    else:
        task_names = [t.strip() for t in raw.split(",") if t.strip()]
        if dimension and dimension.strip().lower() not in ("all", "*"):
            if not inventory_names:
                raise RuntimeError(
                    f"Explicit --dimension={dimension!r} could not be validated against RoboDojo task inventory."
                )
            inv_set = set(inventory_names)
            outside = [t for t in task_names if t not in inv_set]
            if outside:
                raise ValueError(
                    f"Explicit --tasks {outside} do not belong to requested --dimension={dimension!r}."
                )

    if layout_ids_spec:
        lids = parse_int_list(layout_ids_spec, default_n=max(1, trials))
    else:
        n_trials = max(1, int(trials))
        lids = list(range(n_trials))

    episodes: List[Tuple[str, int]] = []
    for tname in task_names:
        for lid in lids:
            episodes.append((tname, lid))
    return episodes, dim_map


def episode_json_path(out_dir: Path, condition: str, task_name: str, layout_id: int) -> Path:
    return out_dir / "episodes" / condition / f"{task_name}_layout{layout_id:03d}.json"


def trial_claim_lock_path(out_dir: Path, condition: str, task_name: str, layout_id: int) -> Path:
    return out_dir / ".claims" / f"{condition}__{task_name}__layout{layout_id:03d}.lock"


def _acquire_trial_claim_lock(lock_path: Path) -> None:
    """Atomically claim a trial via `O_CREAT | O_EXCL` so duplicate/concurrent workers never race."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Exclusive trial claim lock already held ({lock_path.name}); refusing duplicate execution."
        ) from exc
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(f"pid={os.getpid()} ts={time.time():.3f}\n".encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_once_json(path: Path, payload: Any) -> None:
    """Atomically commit a write-once JSON file; raises `FileExistsError` if already committed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite committed file: {path.name}")
    payload_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(payload_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(str(tmp), str(path))
        except (OSError, AttributeError) as link_exc:
            if isinstance(link_exc, FileExistsError):
                raise FileExistsError(f"Refusing to overwrite committed file: {path.name}") from link_exc
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload_bytes)
                fh.flush()
                os.fsync(fh.fileno())
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Immutable Run Manifest & Effective Configuration Hashing (#453 B1/B2)
# ---------------------------------------------------------------------------
_MANIFEST_SOURCE_FILES = (
    "src/robodojo_env.py",
    "src/eval_robodojo.py",
    "src/harness_loop.py",
    "src/visual_perception.py",
    "src/prompts.py",
    "src/vlm_client.py",
    "src/streaming_otg.py",
    "src/async_clocks.py",
    "src/fast_controller.py",
    "src/hud_renderer.py",
    "src/vision_server.py",
    "src/vlm_tools.json",
)


def _git_head_rev(repo_dir: Optional[Path]) -> str:
    if repo_dir is None or not repo_dir.is_dir():
        return "unavailable"
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        return out or "unavailable"
    except Exception:
        return "unavailable"


def compute_code_revision() -> Dict[str, Any]:
    """Hash git HEAD plus local contents of core + RoboDojo modules so any edit alters the run manifest."""
    file_hashes: Dict[str, str] = {}
    h_all = hashlib.sha256()
    git_head = _git_head_rev(ROOT_DIR)
    h_all.update(git_head.encode("utf-8"))
    for rel in _MANIFEST_SOURCE_FILES:
        fp = ROOT_DIR / rel
        if fp.is_file():
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
        else:
            digest = "absent"
        file_hashes[rel] = digest
        h_all.update(f"{rel}:{digest}\n".encode("utf-8"))
    return {
        "git_head": git_head,
        "fingerprint": h_all.hexdigest()[:16],
        "files": file_hashes,
    }


def _load_yaml_strict(fp: Path) -> Any:
    if not fp.is_file():
        return {}
    text = fp.read_text(encoding="utf-8")
    try:
        import yaml

        parsed = yaml.safe_load(text)
        return {} if parsed is None else parsed
    except Exception as exc:
        raise ValueError(f"Failed to parse RoboDojo YAML config {fp.name}: {exc}") from exc


def _extract_layout_asset_refs(layout_obj: Any) -> Tuple[set[Tuple[str, Optional[int]]], set[str]]:
    """Extract referenced `(category, category_idx)` object tuples and material/background names from a layout JSON."""
    obj_refs: set[Tuple[str, Optional[int]]] = set()
    mat_refs: set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            cat = node.get("category")
            if isinstance(cat, str) and cat.strip():
                raw_idx = node.get("category_idx")
                idx_val: Optional[int] = None
                if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                    idx_val = raw_idx
                elif isinstance(raw_idx, str) and raw_idx.isdigit():
                    idx_val = int(raw_idx)
                obj_refs.add((cat.strip(), idx_val))
            for mk, mv in node.items():
                if isinstance(mv, str) and (
                    mv.startswith("material_") or mv.endswith((".mdl", ".hdr", ".usd", ".usda", ".usdc"))
                ):
                    mat_refs.add(mv)
                _walk(mv)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(layout_obj)
    return obj_refs, mat_refs


def _hash_directory_full_streaming(
    h: "hashlib._Hash", base_root: Path, target_dir: Path, prefix: str, seen_rel: set[str]
) -> None:
    """Hash EVERY file under `target_dir` using full-file 1 MiB streaming SHA-256 (fail closed on OSError)."""
    if not target_dir.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(target_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".git"))
        for fname in sorted(filenames):
            fp = Path(dirpath) / fname
            if not fp.is_file():
                continue
            rel = fp.relative_to(base_root).as_posix()
            if rel in seen_rel:
                continue
            seen_rel.add(rel)
            h.update(f"{prefix}:{rel}:{_stream_file_sha256(fp)}\n".encode("utf-8"))


def _resolve_sim_runtime_identity() -> Tuple[str, str]:
    """Return `(sim_device, experience_kit_sha256)` strictly without persisting local paths."""
    sim_dev = os.environ.get("ROBODOJO_SIM_DEVICE", "cpu").strip() or "cpu"
    raw_kit = os.environ.get("ROBODOJO_EXPERIENCE_KIT", "").strip()
    if not raw_kit:
        return sim_dev, "default"
    kp = Path(raw_kit).expanduser()
    if not kp.is_file():
        raise FileNotFoundError("Configured ROBODOJO_EXPERIENCE_KIT file does not exist.")
    return sim_dev, _stream_file_sha256(kp)


def compute_assets_and_layouts_digest(
    *,
    robodojo_repo: Optional[str],
    env_cfg_type: str,
    scheduled_trials: Sequence[Mapping[str, Any]],
    seed: int = 0,
) -> str:
    """Compute a zero-leak full-file streaming SHA-256 digest (1 MiB chunks; NEVER size-only or
    head/tail sampling) over ALL RoboDojo simulator/task/env_cfg source & config files, exact
    scheduled layout JSONs, and every loaded robot/background/scene/material/object asset file."""
    rd_repo_path: Optional[Path] = None
    raw_rd = (
        robodojo_repo
        or os.environ.get("ROBODOJO_REPO", "").strip()
        or os.environ.get("ROBODOJO_REPO_DIR", "").strip()
    )
    if raw_rd:
        p = Path(raw_rd).expanduser()
        if not p.is_dir():
            raise FileNotFoundError("Configured ROBODOJO_REPO directory does not exist.")
        rd_repo_path = p.resolve()

    raw_assets = os.environ.get("ROBODOJO_ASSETS_DIR", "").strip()
    assets_root: Optional[Path] = None
    if raw_assets:
        ap = Path(raw_assets).expanduser()
        if not ap.is_dir():
            raise FileNotFoundError("Configured ROBODOJO_ASSETS_DIR directory does not exist.")
        assets_root = ap.resolve()
        # Canonicalize relative ROBODOJO_ASSETS_DIR once to an absolute path BEFORE any chdir!
        os.environ["ROBODOJO_ASSETS_DIR"] = str(assets_root)
    elif rd_repo_path is not None:
        default_assets = rd_repo_path / "Assets"
        if not default_assets.is_dir():
            raise FileNotFoundError(
                "Required RoboDojo Assets directory is missing under ROBODOJO_REPO (and ROBODOJO_ASSETS_DIR is unset)."
            )
        assets_root = default_assets.resolve()

    if rd_repo_path is None and assets_root is None:
        return "unavailable"

    h = hashlib.sha256()
    scheduled_tasks = sorted({str(t["task_name"]) for t in scheduled_trials})
    scheduled_pairs = sorted({(str(t["task_name"]), int(t["layout_id"])) for t in scheduled_trials})
    robot_names: set[str] = set()
    scene_materials: set[str] = set()
    scene_rooms: set[str] = set()
    obj_refs: set[Tuple[str, Optional[int]]] = set()

    # 1. Full streaming SHA-256 over ALL source & config files across env_cfg/, env/, task/, src/, utils/
    if rd_repo_path is not None:
        env_cfg_file: Optional[Path] = None
        if env_cfg_type:
            for ext in (".yml", ".yaml"):
                cand = rd_repo_path / "env_cfg" / f"{env_cfg_type}{ext}"
                if cand.is_file():
                    env_cfg_file = cand
                    break
            if env_cfg_file is None:
                raise FileNotFoundError(
                    f"Required RoboDojo env_cfg file for env_cfg_type={env_cfg_type!r} is missing."
                )
            cfg_doc = _load_yaml_strict(env_cfg_file)
            cfg_sec = cfg_doc.get("config") if isinstance(cfg_doc, dict) else {}
            if isinstance(cfg_sec, dict):
                rob_name_cfg = cfg_sec.get("robot")
                if isinstance(rob_name_cfg, str) and rob_name_cfg.strip():
                    for ext in (".yml", ".yaml"):
                        rfp = rd_repo_path / "env_cfg" / "robot" / f"{rob_name_cfg}{ext}"
                        if rfp.is_file():
                            rdoc = _load_yaml_strict(rfp)
                            for entry in (rdoc.get("robots") or []) if isinstance(rdoc, dict) else []:
                                if isinstance(entry, dict) and entry.get("robot_name"):
                                    robot_names.add(str(entry["robot_name"]))
                            break
                sc_name_cfg = cfg_sec.get("scene")
                if isinstance(sc_name_cfg, str) and sc_name_cfg.strip():
                    for ext in (".yml", ".yaml"):
                        sfp = rd_repo_path / "env_cfg" / "scene" / f"{sc_name_cfg}{ext}"
                        if sfp.is_file():
                            sdoc = _load_yaml_strict(sfp)
                            if isinstance(sdoc, dict):
                                r_obj, m_obj = _extract_layout_asset_refs(sdoc)
                                obj_refs.update(r_obj)
                                scene_materials.update(m_obj)
                                room_d = (sdoc.get("Room") or {}).get("default")
                                if isinstance(room_d, str) and room_d.strip():
                                    scene_rooms.add(room_d.strip())
                                for g_entry in (sdoc.get("Geometry") or []):
                                    if isinstance(g_entry, dict):
                                        for c_entry in (g_entry.get("category") or []):
                                            if isinstance(c_entry, dict) and c_entry.get("name"):
                                                idxs = c_entry.get("index") or [None]
                                                for ci in (idxs if isinstance(idxs, list) else [idxs]):
                                                    obj_refs.add((str(c_entry["name"]), int(ci) if isinstance(ci, int) else None))
                            break

        task_cfg_dir = rd_repo_path / "task" / "RoboDojo" / "config"
        if task_cfg_dir.is_dir():
            for tname in scheduled_tasks:
                t_found: Optional[Path] = None
                for ext in (".yml", ".yaml"):
                    cand = task_cfg_dir / f"{tname}{ext}"
                    if cand.is_file():
                        t_found = cand
                        break
                if t_found is None:
                    raise FileNotFoundError(
                        f"Required RoboDojo task config for task={tname!r} is missing under task/RoboDojo/config."
                    )
                tdoc = _load_yaml_strict(t_found)
                if isinstance(tdoc, dict):
                    for sec_val in tdoc.values():
                        if isinstance(sec_val, list):
                            for block in sec_val:
                                if isinstance(block, dict):
                                    for c_entry in (block.get("category") or []):
                                        if isinstance(c_entry, dict) and c_entry.get("name"):
                                            idxs = c_entry.get("index") or [None]
                                            for ci in (idxs if isinstance(idxs, list) else [idxs]):
                                                obj_refs.add((str(c_entry["name"]), int(ci) if isinstance(ci, int) else None))

        for subtree in ("env_cfg", "env", "task", "src", "utils"):
            sub_dir = rd_repo_path / subtree
            if not sub_dir.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(sub_dir):
                dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".git"))
                for fname in sorted(filenames):
                    fp = Path(dirpath) / fname
                    if fp.suffix.lower() not in (".py", ".yml", ".yaml", ".json", ".urdf", ".xml", ".txt"):
                        continue
                    if not fp.is_file():
                        continue
                    rel = fp.relative_to(rd_repo_path).as_posix()
                    h.update(f"repo:{rel}:{_stream_file_sha256(fp)}\n".encode("utf-8"))

    # 2. Full streaming SHA-256 over scheduled Eval_Layout files + ALL loaded robot/background/scene/object/material assets
    if assets_root is not None:
        h.update(b"assets_root_present\n")
        seen_asset_rel: set[str] = set()

        eval_layout_dir = assets_root / "Eval_Layout"
        if not eval_layout_dir.is_dir():
            raise FileNotFoundError("Required RoboDojo Eval_Layout directory is missing under assets root.")
        seed_dir = eval_layout_dir / "RoboDojo" / env_cfg_type / str(int(seed))
        if not seed_dir.is_dir():
            raise FileNotFoundError(
                f"Required RoboDojo seed layout directory for env_cfg_type={env_cfg_type!r}, seed={int(seed)} is missing."
            )
        layouts_hashed = 0
        for tname, lid in scheduled_pairs:
            fname = f"{tname}_{lid}.json"
            exact_fp = seed_dir / fname
            if not exact_fp.is_file():
                raise FileNotFoundError(
                    f"Required exact-seed RoboDojo layout file {fname!r} is missing under seed={int(seed)} "
                    "(refusing cross-seed layout fallback)."
                )
            rel = exact_fp.relative_to(assets_root).as_posix()
            if rel not in seen_asset_rel:
                seen_asset_rel.add(rel)
                h.update(f"layout:{rel}:{_stream_file_sha256(exact_fp)}\n".encode("utf-8"))
                layouts_hashed += 1
            ldoc = json.loads(exact_fp.read_text(encoding="utf-8"))
            l_objs, l_mats = _extract_layout_asset_refs(ldoc)
            obj_refs.update(l_objs)
            scene_materials.update(l_mats)
        if layouts_hashed < len(scheduled_pairs) or layouts_hashed == 0:
            raise FileNotFoundError(
                f"Expected {len(scheduled_pairs)} scheduled RoboDojo layout file(s), hashed {layouts_hashed}."
            )

        # Robot assets (full streaming SHA-256 over EVERY configured robot; fallback to full Robots/ if any is unmatched)
        robots_dir = assets_root / "Robots"
        if robots_dir.is_dir():
            all_robots_matched = bool(robot_names)
            for rname in sorted(robot_names):
                matched_this = False
                for cand in sorted(robots_dir.iterdir()):
                    if cand.is_dir() and rname.lower() in cand.name.lower():
                        _hash_directory_full_streaming(h, assets_root, cand, "robot", seen_asset_rel)
                        matched_this = True
                if not matched_this:
                    all_robots_matched = False
            if not all_robots_matched:
                _hash_directory_full_streaming(h, assets_root, robots_dir, "robot", seen_asset_rel)

        # Background HDR/lighting assets (full streaming SHA-256)
        _hash_directory_full_streaming(h, assets_root, assets_root / "Background", "bg", seen_asset_rel)

        # Room assets if present (full streaming SHA-256)
        for room_name in sorted(scene_rooms):
            for room_root in (assets_root / "Room", assets_root / "Scene", assets_root / "Object" / "RoboDojo"):
                rcand = room_root / room_name
                if rcand.is_dir():
                    _hash_directory_full_streaming(h, assets_root, rcand, "room", seen_asset_rel)
                elif rcand.is_file():
                    rel = rcand.relative_to(assets_root).as_posix()
                    if rel not in seen_asset_rel:
                        seen_asset_rel.add(rel)
                        h.update(f"room:{rel}:{_stream_file_sha256(rcand)}\n".encode("utf-8"))

        # Referenced scene/layout Material assets (full streaming SHA-256)
        mat_root = assets_root / "Material"
        if mat_root.is_dir():
            for mname in sorted(scene_materials):
                stem = Path(mname).stem
                for cand in (mat_root / mname, mat_root / stem):
                    if cand.is_dir():
                        _hash_directory_full_streaming(h, assets_root, cand, "mat", seen_asset_rel)
                    elif cand.is_file():
                        rel = cand.relative_to(assets_root).as_posix()
                        if rel not in seen_asset_rel:
                            seen_asset_rel.add(rel)
                            h.update(f"mat:{rel}:{_stream_file_sha256(cand)}\n".encode("utf-8"))

        # Referenced Object assets for scheduled tasks & scene geometry (full streaming SHA-256)
        obj_root = assets_root / "Object" / "RoboDojo"
        if obj_root.is_dir():
            for cat, cidx in sorted(obj_refs, key=lambda x: (x[0], -1 if x[1] is None else x[1])):
                cat_dir = obj_root / cat
                if not cat_dir.is_dir():
                    continue
                hashed_specific = False
                if cidx is not None:
                    for sub_name in (str(cidx), f"{cat}_{cidx}", f"{cidx:02d}", f"{cidx:03d}"):
                        sub = cat_dir / sub_name
                        if sub.is_dir():
                            _hash_directory_full_streaming(h, assets_root, sub, "obj", seen_asset_rel)
                            hashed_specific = True
                        elif sub.is_file():
                            rel = sub.relative_to(assets_root).as_posix()
                            if rel not in seen_asset_rel:
                                seen_asset_rel.add(rel)
                                h.update(f"obj:{rel}:{_stream_file_sha256(sub)}\n".encode("utf-8"))
                            hashed_specific = True
                if not hashed_specific:
                    _hash_directory_full_streaming(h, assets_root, cat_dir, "obj", seen_asset_rel)
    else:
        raise FileNotFoundError("Required RoboDojo assets_root is missing.")

    sim_dev, exp_kit_sha = _resolve_sim_runtime_identity()
    h.update(f"env_cfg_type:{env_cfg_type}:seed:{int(seed)}:sim_device:{sim_dev}:kit:{exp_kit_sha}\n".encode("utf-8"))
    return h.hexdigest()


def _canonical_manifest_hash_payload(
    *,
    identity_meta: Mapping[str, Any],
    conditions: Sequence[str],
    condition_loop_modes: Mapping[str, str],
    scheduled_trials: Sequence[Mapping[str, Any]],
    code_fingerprint: str,
    robodojo_revision: str,
    env_cfg_sha: str,
    assets_and_layouts_sha256: str,
    vision_identity_sha256: str,
) -> Dict[str, Any]:
    return {
        "identity_meta": dict(sorted(identity_meta.items())),
        "conditions": [str(c) for c in conditions],
        "condition_loop_modes": {str(k): str(v) for k, v in sorted(condition_loop_modes.items())},
        "scheduled_trials": [
            {
                "condition": str(t["condition"]),
                "task_name": str(t["task_name"]),
                "dimension": str(t.get("dimension") or "unknown"),
                "layout_id": int(t["layout_id"]),
            }
            for t in scheduled_trials
        ],
        "code_fingerprint": str(code_fingerprint),
        "robodojo_revision": str(robodojo_revision),
        "env_cfg_sha": str(env_cfg_sha),
        "assets_and_layouts_sha256": str(assets_and_layouts_sha256),
        "vision_identity_sha256": str(vision_identity_sha256),
    }


def compute_manifest_config_hash(manifest: Mapping[str, Any]) -> str:
    """Deterministically recompute canonical `config_hash` directly from manifest fields."""
    code_rev = manifest.get("code_revision") or {}
    payload = _canonical_manifest_hash_payload(
        identity_meta=manifest.get("run_meta") or {},
        conditions=manifest.get("conditions") or [],
        condition_loop_modes=manifest.get("condition_loop_modes") or {},
        scheduled_trials=manifest.get("scheduled_trials") or [],
        code_fingerprint=str(code_rev.get("fingerprint") or ""),
        robodojo_revision=str(manifest.get("robodojo_revision") or "unavailable"),
        env_cfg_sha=str(manifest.get("env_cfg_sha") or "unavailable"),
        assets_and_layouts_sha256=str(manifest.get("assets_and_layouts_sha256") or "unavailable"),
        vision_identity_sha256=str(manifest.get("vision_identity_sha256") or UNVERIFIED_VISION_DIAGNOSTIC_TOKEN),
    )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]


def verify_manifest_integrity(manifest: Mapping[str, Any]) -> None:
    """Strictly verify on-disk manifest uniqueness, non-emptiness, and canonical `config_hash` parity."""
    if not isinstance(manifest, Mapping):
        raise ValueError("Invalid run_manifest.json: expected JSON object.")
    rid = manifest.get("run_id")
    if not isinstance(rid, str) or not rid.strip():
        raise ValueError("Invalid run_manifest.json: missing non-empty run_id.")
    stored_hash = manifest.get("config_hash")
    if not isinstance(stored_hash, str) or not stored_hash.strip():
        raise ValueError("Invalid run_manifest.json: missing non-empty config_hash.")
    conds = manifest.get("conditions")
    if not isinstance(conds, list) or not conds or len(set(conds)) != len(conds):
        raise ValueError("Invalid run_manifest.json: conditions must be non-empty and unique.")
    trials = manifest.get("scheduled_trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("Invalid run_manifest.json: scheduled_trials must be non-empty.")
    seen_keys: set[Tuple[str, str, int]] = set()
    for t in trials:
        k = (str(t["condition"]), str(t["task_name"]), int(t["layout_id"]))
        if k in seen_keys:
            raise ValueError(f"Invalid run_manifest.json: duplicate scheduled trial {k}.")
        seen_keys.add(k)
    recomputed = compute_manifest_config_hash(manifest)
    if recomputed != stored_hash:
        raise RuntimeError(
            f"Tampered or inconsistent run_manifest.json: recomputed config_hash={recomputed!r} "
            f"!= stored config_hash={stored_hash!r}."
        )
    vis_sha = str(manifest.get("vision_identity_sha256") or "")
    rm_dict = manifest.get("run_meta") or {}
    rm_diag = bool(rm_dict.get("diagnostic_only", False))
    top_diag = bool(manifest.get("diagnostic_only", rm_diag))
    vis_unverified = vis_sha in ("", "skipped", UNVERIFIED_VISION_DIAGNOSTIC_TOKEN)
    if top_diag != rm_diag or (vis_unverified and not top_diag):
        raise RuntimeError(
            "Tampered or inconsistent run_manifest.json: diagnostic_only disagrees with vision_identity_sha256."
        )
    vvm = rm_dict.get("vision_verification_mode")
    if vvm is not None:
        if not isinstance(vvm, str) or not vvm.strip():
            raise RuntimeError("Invalid run_manifest.json: run_meta.vision_verification_mode must be non-empty.")
        if top_diag and vvm != "diagnostic_unverified":
            raise RuntimeError("Tampered run_manifest.json: diagnostic_only disagrees with vision_verification_mode.")
        if (not top_diag) and vvm == "diagnostic_unverified":
            raise RuntimeError("Tampered run_manifest.json: scored manifest cannot carry diagnostic_unverified mode.")
    if "vision_verification_mode" in manifest and manifest.get("vision_verification_mode") != vvm:
        raise RuntimeError("Tampered run_manifest.json: top-level vision_verification_mode disagrees with run_meta.")


def compute_episode_file_digests(
    out_dir: Path, manifest: Mapping[str, Any]
) -> Dict[str, Optional[str]]:
    """Compute exact 64-hex full-file SHA-256 over every scheduled trial's episode JSON (or None if absent)."""
    digests: Dict[str, Optional[str]] = {}
    for trial in manifest.get("scheduled_trials", []):
        cond = str(trial["condition"])
        tname = str(trial["task_name"])
        lid = int(trial["layout_id"])
        key = f"{cond}/{tname}_layout{lid:03d}.json"
        ep_path = episode_json_path(out_dir, cond, tname, lid)
        digests[key] = _stream_file_sha256(ep_path) if ep_path.is_file() else None
    return digests


def write_run_finalization(
    out_dir: Path,
    manifest: Mapping[str, Any],
    *,
    worker_failures: Sequence[Tuple[int, int]],
    sys_start: Mapping[str, Any],
    sys_end: Mapping[str, Any],
    attempts: Optional[Sequence[Mapping[str, Any]]] = None,
    precomputed_digests: Optional[Mapping[str, Optional[str]]] = None,
) -> Dict[str, Any]:
    """Persist immutable `run_finalization.json` bound to `(config_hash, run_id)` via SHA-256 over
    `worker_failures`, immutable `attempts` history, and every scheduled episode JSON's content digest."""
    wf_norm = [[int(a), int(b)] for a, b in worker_failures]
    attempts_norm = (
        [dict(a) for a in attempts]
        if attempts is not None
        else [{"attempt": 1, "ran_jobs": len(manifest.get("scheduled_trials") or []), "worker_failures": wf_norm}]
    )
    ep_digests = (
        dict(precomputed_digests)
        if precomputed_digests is not None
        else compute_episode_file_digests(out_dir, manifest)
    )
    core_payload = {
        "config_hash": str(manifest["config_hash"]),
        "run_id": str(manifest["run_id"]),
        "worker_failures": wf_norm,
        "attempts": attempts_norm,
        "episode_digests": ep_digests,
        "system_start": dict(sys_start),
        "system_end": dict(sys_end),
    }
    fin_sha = hashlib.sha256(
        json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    record = {
        **core_payload,
        "finalized_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "finalization_sha256": fin_sha,
    }
    _atomic_write_json(out_dir / "run_finalization.json", record)
    return record


def _read_episode_file_digests_and_bytes(
    out_dir: Path, manifest: Mapping[str, Any]
) -> Tuple[Dict[str, Optional[str]], Dict[str, bytes]]:
    """Read every scheduled trial's episode JSON ONCE into memory and return `(digests, raw_bytes)`
    so verification and JSON parsing operate on the exact same verified byte buffers (zero TOCTOU!)."""
    digests: Dict[str, Optional[str]] = {}
    raw_bytes: Dict[str, bytes] = {}
    for trial in manifest.get("scheduled_trials", []):
        cond = str(trial["condition"])
        tname = str(trial["task_name"])
        lid = int(trial["layout_id"])
        key = f"{cond}/{tname}_layout{lid:03d}.json"
        ep_path = episode_json_path(out_dir, cond, tname, lid)
        if ep_path.is_file():
            data = ep_path.read_bytes()
            digests[key] = hashlib.sha256(data).hexdigest()
            raw_bytes[key] = data
        else:
            digests[key] = None
    return digests, raw_bytes


def load_verified_run_finalization(
    out_dir: Path,
    manifest: Mapping[str, Any],
    *,
    verify_episode_digests: bool = True,
    verified_bytes_out: Optional[Dict[str, bytes]] = None,
) -> Dict[str, Any]:
    """Load and cryptographically verify `run_finalization.json` bound to `manifest` and on-disk episode JSONs.

    When `verified_bytes_out` is provided, populates it with the exact in-memory byte buffers whose
    SHA-256 matched `episode_digests` so callers parse directly from verified bytes (zero re-open!).
    """
    fpath = out_dir / "run_finalization.json"
    if not fpath.is_file():
        raise FileNotFoundError(
            f"Cannot --recompute-report without immutable {fpath.name}; refusing to drop original worker_failures."
        )
    fin = json.loads(fpath.read_text(encoding="utf-8"))
    if fin.get("config_hash") != manifest.get("config_hash") or fin.get("run_id") != manifest.get("run_id"):
        raise RuntimeError(
            "run_finalization.json does not match run_manifest.json (config_hash/run_id mismatch)."
        )
    ep_digests = fin.get("episode_digests")
    if not isinstance(ep_digests, dict):
        raise RuntimeError("Invalid run_finalization.json: missing episode_digests map.")
    attempts = fin.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise RuntimeError("Invalid run_finalization.json: missing immutable attempts history.")
    core_payload = {
        "config_hash": str(fin["config_hash"]),
        "run_id": str(fin["run_id"]),
        "worker_failures": [[int(a), int(b)] for a, b in (fin.get("worker_failures") or [])],
        "attempts": list(attempts),
        "episode_digests": dict(ep_digests),
        "system_start": dict(fin.get("system_start") or {}),
        "system_end": dict(fin.get("system_end") or {}),
    }
    expected_sha = hashlib.sha256(
        json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if fin.get("finalization_sha256") != expected_sha:
        raise RuntimeError("Tampered run_finalization.json (finalization_sha256 mismatch).")
    if verify_episode_digests:
        actual_digests, raw_map = _read_episode_file_digests_and_bytes(out_dir, manifest)
        if actual_digests != ep_digests:
            raise RuntimeError(
                "Episode JSON content digest mismatch vs immutable run_finalization.json "
                "(episode file modified, deleted, or injected after finalization)."
            )
        if verified_bytes_out is not None:
            verified_bytes_out.clear()
            verified_bytes_out.update(raw_map)
    return fin


def build_run_manifest(
    *,
    run_meta: Dict[str, Any],
    conditions: Sequence[str],
    scheduled_trials: Sequence[Dict[str, Any]],
    code_revision: Optional[Dict[str, Any]] = None,
    robodojo_repo: Optional[str] = None,
    vision_identity: Optional[Mapping[str, Any]] = None,
    assets_and_layouts_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct an immutable run manifest with deterministic config_hash covering model/seed/code/assets/vision/trials."""
    code_rev = code_revision if code_revision is not None else compute_code_revision()
    rd_repo_path: Optional[Path] = None
    raw_rd = (
        robodojo_repo
        or os.environ.get("ROBODOJO_REPO", "").strip()
        or os.environ.get("ROBODOJO_REPO_DIR", "").strip()
    )
    if raw_rd:
        p = Path(raw_rd).expanduser()
        if p.is_dir():
            rd_repo_path = p.resolve()
    robodojo_rev = _git_head_rev(rd_repo_path)
    env_cfg_sha = "unavailable"
    env_cfg_name = str(run_meta.get("env_cfg_type") or "")
    if rd_repo_path is not None and env_cfg_name:
        cfg_yml = rd_repo_path / "env_cfg" / f"{env_cfg_name}.yml"
        if cfg_yml.is_file():
            env_cfg_sha = hashlib.sha256(cfg_yml.read_bytes()).hexdigest()[:16]

    cond_list = [str(c) for c in conditions]
    if not cond_list or len(set(cond_list)) != len(cond_list):
        raise ValueError(f"Conditions must be non-empty and unique; got {cond_list!r}.")
    req_loop = str(run_meta.get("loop_mode") or "streaming_v4")
    condition_loop_modes = {c: resolve_effective_loop_mode(c, req_loop) for c in cond_list}

    # Exclude transient hardware placement (`gpus`) and run_id from identity hash so resume works across GPU slots
    identity_meta = {
        k: v
        for k, v in sorted(run_meta.items())
        if k
        not in (
            "gpus",
            "config_hash",
            "run_id",
            "code_revision",
            "robodojo_revision",
            "env_cfg_sha",
            "assets_and_layouts_sha256",
            "vision_identity_sha256",
            "vision_identity_meta",
            "vision_verification_mode",
            "condition_loop_modes",
        )
    }
    norm_trials = [
        {
            "condition": str(t["condition"]),
            "task_name": str(t["task_name"]),
            "dimension": str(t.get("dimension") or "unknown"),
            "layout_id": int(t["layout_id"]),
        }
        for t in scheduled_trials
    ]
    seen_keys: set[Tuple[str, str, int]] = set()
    for t in norm_trials:
        k = (t["condition"], t["task_name"], int(t["layout_id"]))
        if k in seen_keys:
            raise ValueError(
                f"Duplicate scheduled RoboDojo trial key detected: condition={k[0]!r}, task={k[1]!r}, layout_id={k[2]}."
            )
        seen_keys.add(k)
    if not norm_trials:
        raise ValueError("Cannot build RoboDojo run manifest with zero scheduled trials.")

    assets_sha = (
        str(assets_and_layouts_sha256)
        if assets_and_layouts_sha256 is not None
        else compute_assets_and_layouts_digest(
            robodojo_repo=robodojo_repo,
            env_cfg_type=env_cfg_name,
            scheduled_trials=norm_trials,
            seed=int(run_meta.get("seed") or 0),
        )
    )
    vis_sha = str((vision_identity or {}).get("vision_identity_sha256") or UNVERIFIED_VISION_DIAGNOSTIC_TOKEN)
    vis_meta = dict((vision_identity or {}).get("meta") or {})
    diag_only = bool(
        identity_meta.get("diagnostic_only", False)
        or (vision_identity or {}).get("diagnostic_only", False)
        or vis_sha in ("skipped", UNVERIFIED_VISION_DIAGNOSTIC_TOKEN)
    )
    vis_ver_mode = str(
        (vision_identity or {}).get("vision_verification_mode")
        or ("diagnostic_unverified" if diag_only else "server_code_verified_self_reported_weights")
    )
    sim_dev, exp_kit_sha = _resolve_sim_runtime_identity()
    identity_meta.setdefault("sim_device", sim_dev)
    identity_meta.setdefault("experience_kit_sha256", exp_kit_sha)
    identity_meta["diagnostic_only"] = diag_only
    identity_meta["vision_verification_mode"] = vis_ver_mode

    manifest: Dict[str, Any] = {
        "manifest_version": 2,
        "run_id": uuid.uuid4().hex[:12],
        "config_hash": "",
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "diagnostic_only": diag_only,
        "code_revision": code_rev,
        "robodojo_revision": robodojo_rev,
        "env_cfg_sha": env_cfg_sha,
        "assets_and_layouts_sha256": assets_sha,
        "vision_identity_sha256": vis_sha,
        "vision_identity_meta": vis_meta,
        "condition_loop_modes": condition_loop_modes,
        "run_meta": dict(identity_meta),
        "conditions": cond_list,
        "scheduled_trials": norm_trials,
    }
    manifest["config_hash"] = compute_manifest_config_hash(manifest)
    return manifest


def load_or_create_run_manifest(
    out_dir: Path,
    manifest: Dict[str, Any],
    *,
    resume: bool = False,
) -> Dict[str, Any]:
    """Persist an immutable `run_manifest.json` (O_CREAT|O_EXCL) into a clean output directory.

    Scored `--resume` is strictly disabled for single-pass grading integrity: use a fresh output
    directory for new runs, or `--recompute-report` to re-verify an already-finalized run.
    """
    if resume:
        raise RuntimeError(
            "Scored --resume is disabled for strict single-pass grading integrity; "
            "use a fresh output directory (or --recompute-report on an already-finalized run)."
        )
    mpath = out_dir / "run_manifest.json"
    fin_path = out_dir / "run_finalization.json"
    ep_root = out_dir / "episodes"
    if (
        mpath.is_file()
        or fin_path.is_file()
        or (ep_root.is_dir() and any(ep_root.rglob("*.json")))
    ):
        raise FileExistsError(
            "Output directory already contains existing run_manifest.json, run_finalization.json, "
            "or episode JSON artifacts; refusing to reuse or mix records. Use a clean output directory."
        )
    mpath.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    try:
        fd = os.open(str(mpath), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Concurrent creation of {mpath.name} detected in output dir; refusing to overwrite."
        ) from exc
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload_bytes)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            mpath.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return manifest


# ---------------------------------------------------------------------------
# Component Builders & Failure Diagnosis
# ---------------------------------------------------------------------------
def _construct_perception(
    env: RoboDojoHarnessEnv,
    task_instruction: str,
    vision_server_url: str,
    concepts: Optional[List[str]] = None,
) -> Any:
    from visual_perception import VisualRGBDPerception

    sig = inspect.signature(VisualRGBDPerception.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "env" in params:
        kwargs["env"] = env
    if "task_instruction" in params:
        kwargs["task_instruction"] = task_instruction
    elif "instruction" in params:
        kwargs["instruction"] = task_instruction
    if "concepts" in params and concepts is not None:
        kwargs["concepts"] = concepts
    bound_url = False
    for k in ("server_url", "vision_server_url", "endpoint", "url"):
        if k in params:
            kwargs[k] = vision_server_url
            bound_url = True
            break
    if vision_server_url and not bound_url:
        raise TypeError(
            "VisualRGBDPerception.__init__ does not accept a vision server URL parameter "
            "(expected one of server_url, vision_server_url, endpoint, url)."
        )
    perc = VisualRGBDPerception(**kwargs)
    if hasattr(perc, "set_task_instruction"):
        perc.set_task_instruction(task_instruction)
    elif hasattr(perc, "set_concepts") and concepts is not None:
        perc.set_concepts(concepts)
    return perc


def diagnose_episode(ep_result: EpisodeResult, robodojo_score: Optional[float], evaluator_ok: bool = True) -> Dict[str, Any]:
    diag: Dict[str, Any] = {
        "env_success": ep_result.env_success,
        "robodojo_score": round(float(robodojo_score), 2) if robodojo_score is not None else None,
        "evaluator_ok": bool(evaluator_ok),
        "strict_finish_success": ep_result.strict_finish_success,
        "finish_status": ep_result.finish_status,
        "finish_reason": ep_result.finish_reason,
        "categories": [],
    }
    if not evaluator_ok:
        diag["categories"] = ["EVALUATOR_ERROR"]
        diag["summary"] = "EVALUATOR_ERROR"
        return diag
    if ep_result.env_success:
        diag["summary"] = "SUCCESS"
        return diag

    cats: List[str] = []
    if ep_result.finish_status in ("success", "end_after_macro"):
        cats.append("PREMATURE_FINISH_CALL")
    elif ep_result.finish_status == "unrecoverable":
        cats.append("VLM_DECLARED_UNRECOVERABLE")
    elif "max_turns" in str(ep_result.finish_status):
        cats.append("MAX_TURNS_EXHAUSTED")
    if ep_result.watchdog_empty_grasp_count > 0:
        cats.append(f"EMPTY_GRASP_x{ep_result.watchdog_empty_grasp_count}")
    if ep_result.watchdog_collision_count > 0:
        cats.append(f"COLLISION_x{ep_result.watchdog_collision_count}")
    if ep_result.preview_rejections > 0:
        cats.append(f"PREVIEW_REJECT_x{ep_result.preview_rejections}")
    if robodojo_score is not None and robodojo_score > 0.0:
        cats.append(f"PARTIAL_SCORE_{robodojo_score:.0f}")

    diag["categories"] = cats
    diag["summary"] = ", ".join(cats) if cats else "GOAL_NOT_MET"
    return diag


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report (Scheduled-Denominator Reconciliation · #453 B1-B3)
# ---------------------------------------------------------------------------
def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def _pct(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def _record_has_valid_official_score(rec: Mapping[str, Any]) -> bool:
    if rec.get("evaluator_ok") is not True:
        return False
    if rec.get("official_score_available") is not True:
        return False
    raw_sc = rec.get("robodojo_score")
    if raw_sc is None or isinstance(raw_sc, bool):
        return False
    try:
        v = float(raw_sc)
        return math.isfinite(v) and (0.0 <= v <= 100.0)
    except Exception:
        return False


def _record_is_graded_ok(rec: Mapping[str, Any], *, require_run_id: bool = True) -> bool:
    """Strictly verify every required grading-integrity & reward/score consistency field before
    counting an episode as graded (zero favorable defaults for missing fields!)."""
    if require_run_id:
        rid = rec.get("run_id")
        if not isinstance(rid, str) or not rid.strip():
            return False
    if rec.get("allow_sim_oracle") is not False:
        return False
    pmode = rec.get("perception_mode")
    if not isinstance(pmode, str) or pmode != "visual_rgbd":
        return False
    fstat = rec.get("finish_status")
    if not isinstance(fstat, str) or not fstat.strip() or fstat in ("error", "evaluator_error"):
        return False
    if rec.get("evaluator_ok") is not True:
        return False
    if type(rec.get("env_success")) is not bool:
        return False
    if type(rec.get("strict_finish_success")) is not bool:
        return False
    expected_strict = bool(rec["env_success"] and fstat in ("success", "end_after_macro"))
    if rec["strict_finish_success"] is not expected_strict:
        return False
    slim = rec.get("step_lim")
    asteps = rec.get("action_steps_taken")
    if type(slim) is not int or slim <= 0 or type(asteps) is not int or not (0 <= asteps <= slim):
        return False
    rew = rec.get("robodojo_reward")
    if rew is None or isinstance(rew, bool):
        return False
    try:
        rew_f = float(rew)
        if not math.isfinite(rew_f):
            return False
    except Exception:
        return False
    raw_rew_lst = rec.get("raw_reward_list")
    if not isinstance(raw_rew_lst, list) or len(raw_rew_lst) == 0:
        return False
    try:
        rew_vals = [float(x) for x in raw_rew_lst if not isinstance(x, bool)]
        if len(rew_vals) != len(raw_rew_lst) or not all(math.isfinite(v) for v in rew_vals):
            return False
    except Exception:
        return False
    if abs(rew_f - rew_vals[0]) >= 1e-6:
        return False
    # Exact RoboDojo official threshold parity (robodojo_env.py:L1247 / eval_env.py:L853)
    if rec["env_success"] is not bool(rew_vals[0] > (1.0 - 1e-3)):
        return False
    if not _record_has_valid_official_score(rec):
        return False
    raw_sc_lst = rec.get("raw_score_list")
    if not isinstance(raw_sc_lst, list) or len(raw_sc_lst) == 0:
        return False
    try:
        sc_vals = [float(x) for x in raw_sc_lst if not isinstance(x, bool)]
        if len(sc_vals) != len(raw_sc_lst) or not all(math.isfinite(v) and (0.0 <= v <= 100.0) for v in sc_vals):
            return False
    except Exception:
        return False
    if abs(float(rec["robodojo_score"]) - sc_vals[0]) >= 1e-6:
        return False
    for num_key in ("total_turns", "total_wall_s", "avg_vlm_wall_ms"):
        if num_key in rec and rec[num_key] is not None:
            if isinstance(rec[num_key], bool):
                return False
            try:
                if not math.isfinite(float(rec[num_key])):
                    return False
            except Exception:
                return False
    turns_val = rec.get("turns")
    if turns_val is not None and (not isinstance(turns_val, list) or any(not isinstance(t, dict) for t in turns_val)):
        return False
    return True


def aggregate_records(
    records: List[Dict[str, Any]],
    *,
    scheduled_trials: Optional[Sequence[Dict[str, Any]]] = None,
    expected_config_hash: Optional[str] = None,
    unreadable_count: int = 0,
    mismatched_count: int = 0,
) -> Dict[str, Any]:
    """Reconcile episode records strictly against scheduled trials (never dropping missing/failed trials
    from the CR denominator and never imputing missing official process scores)."""
    # Filter hash mismatches if expected_config_hash is provided
    valid_records: List[Dict[str, Any]] = []
    extra_mismatched = 0
    for r in records:
        if expected_config_hash is not None and r.get("run_config_hash") != expected_config_hash:
            extra_mismatched += 1
            continue
        valid_records.append(r)
    total_mismatched = int(mismatched_count) + extra_mismatched

    if scheduled_trials is not None:
        sched_list = [
            {
                "task_name": str(t["task_name"]),
                "dimension": str(t.get("dimension") or "unknown"),
                "layout_id": int(t["layout_id"]),
            }
            for t in scheduled_trials
        ]
        sched_map: Dict[Tuple[str, int], Dict[str, Any]] = {
            (t["task_name"], t["layout_id"]): t for t in sched_list
        }
        matched_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
        duplicate_count = 0
        for r in valid_records:
            key = (str(r.get("task_name") or ""), int(r.get("layout_id", -1)))
            if key in sched_map:
                if key in matched_by_key:
                    duplicate_count += 1
                    continue
                matched_by_key[key] = r
        reconciled = [matched_by_key[k] for k in sched_map if k in matched_by_key]
        scheduled_count = len(sched_list)
        missing_count = max(0, scheduled_count - len(reconciled) - int(unreadable_count) - total_mismatched)
    else:
        reconciled = list(valid_records)
        duplicate_count = 0
        scheduled_count = len(reconciled) + int(unreadable_count) + total_mismatched
        sched_list = [
            {
                "task_name": str(r.get("task_name") or "unknown"),
                "dimension": str(r.get("dimension") or "unknown"),
                "layout_id": int(r.get("layout_id", idx)),
            }
            for idx, r in enumerate(reconciled)
        ]
        missing_count = 0

    if scheduled_count == 0:
        return {
            "n_episodes": 0,
            "scheduled_count": 0,
            "graded_count": 0,
            "failed_count": 0,
            "missing_count": 0,
            "unreadable_count": int(unreadable_count),
            "mismatched_count": total_mismatched,
            "duplicate_count": duplicate_count,
            "complete": True,
        }

    require_rid = scheduled_trials is not None
    graded_records = [r for r in reconciled if _record_is_graded_ok(r, require_run_id=require_rid)]
    failed_records = [r for r in reconciled if not _record_is_graded_ok(r, require_run_id=require_rid)]
    graded_count = len(graded_records)
    failed_count = len(failed_records)
    complete = bool(
        graded_count == scheduled_count
        and failed_count == 0
        and missing_count == 0
        and int(unreadable_count) == 0
        and total_mismatched == 0
        and duplicate_count == 0
    )

    env_succ = sum(1 for r in graded_records if r.get("env_success") is True)
    strict_succ = sum(1 for r in graded_records if r.get("strict_finish_success") is True)
    official_scores = [float(r["robodojo_score"]) for r in graded_records if _record_has_valid_official_score(r)]
    avg_official_score: Optional[float] = (
        round(_mean(official_scores), 2) if official_scores else None
    )
    succ_records = [r for r in graded_records if r.get("env_success") is True]

    all_turns: List[Dict[str, Any]] = []
    for r in graded_records:
        all_turns.extend(r.get("turns") or [])

    vlm_ms = [float(t.get("vlm_wall_ms") or 0.0) for t in all_turns if float(t.get("vlm_wall_ms") or 0.0) > 0]
    ttft_ms = [float(t.get("vlm_ttft_ms") or 0.0) for t in all_turns if float(t.get("vlm_ttft_ms") or 0.0) > 0]
    vis_ms = [float(t.get("visible_pause_ms") or 0.0) for t in all_turns if t.get("visible_pause_ms") is not None]
    perc_ms = [float(t.get("perception_ms") or 0.0) for t in all_turns if float(t.get("perception_ms") or 0.0) > 0]
    prev_ms = [float(t.get("preview_ms") or 0.0) for t in all_turns if float(t.get("preview_ms") or 0.0) > 0]

    prompt_toks = sum(int(t.get("prompt_tokens") or 0) for t in all_turns)
    cached_toks = sum(int(t.get("cached_tokens") or 0) for t in all_turns)

    # Reconcile per-dimension and per-task strictly against scheduled counts
    sched_by_dim: Dict[str, int] = defaultdict(int)
    sched_by_task: Dict[str, int] = defaultdict(int)
    task_dim_lookup: Dict[str, str] = {}
    for t in sched_list:
        dname = str(t.get("dimension") or "unknown")
        tname = str(t.get("task_name") or "unknown")
        sched_by_dim[dname] += 1
        sched_by_task[tname] += 1
        task_dim_lookup.setdefault(tname, dname)

    rec_by_dim: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rec_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in reconciled:
        tname_r = str(r.get("task_name") or "unknown")
        # Group strictly by the manifest's authoritative dimension for this task (never unverified record field)
        auth_dim = task_dim_lookup.get(tname_r, str(r.get("dimension") or "unknown"))
        rec_by_dim[auth_dim].append(r)
        rec_by_task[tname_r].append(r)

    per_dimension = []
    for dname in sorted(sched_by_dim.keys(), key=lambda d: (DIMENSION_ORDER.index(d) if d in DIMENSION_ORDER else 99, d)):
        s_cnt = sched_by_dim[dname]
        items = rec_by_dim.get(dname, [])
        g_items = [x for x in items if _record_is_graded_ok(x, require_run_id=require_rid)]
        ds = sum(1 for x in g_items if x.get("env_success") is True)
        d_scores = [float(x["robodojo_score"]) for x in g_items if _record_has_valid_official_score(x)]
        per_dimension.append(
            {
                "dimension": dname,
                "n_episodes": s_cnt,
                "scheduled_count": s_cnt,
                "graded_count": len(g_items),
                "env_success_count": ds,
                "env_success_rate": round(ds / s_cnt, 4) if s_cnt > 0 else 0.0,
                "scored_count": len(d_scores),
                "avg_robodojo_score": round(_mean(d_scores), 2) if d_scores else None,
                "avg_turns": round(_mean([float(x.get("total_turns", 0)) for x in g_items]), 2),
                "avg_wall_s": round(_mean([float(x.get("total_wall_s", 0.0)) for x in g_items]), 2),
            }
        )

    per_task = []
    for tname in sorted(sched_by_task.keys()):
        s_cnt = sched_by_task[tname]
        items = rec_by_task.get(tname, [])
        g_items = [x for x in items if _record_is_graded_ok(x, require_run_id=require_rid)]
        ts = sum(1 for x in g_items if x.get("env_success") is True)
        t_scores = [float(x["robodojo_score"]) for x in g_items if _record_has_valid_official_score(x)]
        fails = [
            (x.get("diagnosis") or {}).get("summary", x.get("finish_status", "FAILED"))
            for x in items
            if not (_record_is_graded_ok(x, require_run_id=require_rid) and x.get("env_success") is True)
        ]
        n_miss_t = max(0, s_cnt - len(items))
        if n_miss_t > 0:
            fails.append(f"MISSING_OR_UNREADABLE_x{n_miss_t}")
        per_task.append(
            {
                "task_name": tname,
                "dimension": task_dim_lookup.get(tname, "unknown"),
                "task_instruction": items[0].get("task_instruction", "") if items else "",
                "n_trials": s_cnt,
                "scheduled_count": s_cnt,
                "graded_count": len(g_items),
                "env_success_count": ts,
                "env_success_rate": round(ts / s_cnt, 4) if s_cnt > 0 else 0.0,
                "scored_count": len(t_scores),
                "avg_robodojo_score": round(_mean(t_scores), 2) if t_scores else None,
                "avg_turns": round(_mean([float(x.get("total_turns", 0)) for x in g_items]), 2),
                "avg_wall_s": round(_mean([float(x.get("total_wall_s", 0.0)) for x in g_items]), 2),
                "avg_vlm_wall_ms": round(_mean([float(x.get("avg_vlm_wall_ms", 0.0)) for x in g_items]), 1),
                "failure_summaries": fails,
            }
        )

    return {
        "n_episodes": scheduled_count,
        "scheduled_count": scheduled_count,
        "graded_count": graded_count,
        "failed_count": failed_count,
        "missing_count": missing_count,
        "unreadable_count": int(unreadable_count),
        "mismatched_count": total_mismatched,
        "duplicate_count": duplicate_count,
        "complete": complete,
        "env_success_count": env_succ,
        "env_success_rate": round(env_succ / scheduled_count, 4),
        "strict_finish_success_count": strict_succ,
        "strict_finish_success_rate": round(strict_succ / scheduled_count, 4),
        "scored_count": len(official_scores),
        "avg_robodojo_score": avg_official_score,
        "avg_turns": round(_mean([float(r.get("total_turns", 0)) for r in graded_records]), 2),
        "avg_wall_s": round(_mean([float(r.get("total_wall_s", 0.0)) for r in graded_records]), 2),
        "avg_success_wall_s": round(_mean([float(r.get("total_wall_s", 0.0)) for r in succ_records]), 2),
        "p50_wall_s": round(_pct([float(r.get("total_wall_s", 0.0)) for r in graded_records], 0.50), 2),
        "latency_ms": {
            "perception_mean": round(_mean(perc_ms), 2),
            "preview_mean": round(_mean(prev_ms), 2),
            "vlm_wall_mean": round(_mean(vlm_ms), 1),
            "vlm_ttft_mean": round(_mean(ttft_ms), 1),
            "visible_pause_mean": round(_mean(vis_ms), 1),
        },
        "prompt_cache": {
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "hit_ratio": round(cached_toks / prompt_toks, 4) if prompt_toks > 0 else 0.0,
        },
        "per_dimension": per_dimension,
        "per_task": per_task,
    }


def write_summary_and_report(
    out_dir: Path,
    records: List[Dict[str, Any]],
    *,
    run_meta: Dict[str, Any],
    sys_start: Dict[str, Any],
    sys_end: Dict[str, Any],
    manifest: Optional[Dict[str, Any]] = None,
    finalization: Optional[Mapping[str, Any]] = None,
    verified_bytes: Optional[Mapping[str, bytes]] = None,
    unreadable_by_cond: Optional[Dict[str, int]] = None,
    mismatched_by_cond: Optional[Dict[str, int]] = None,
    worker_failures: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    if manifest is not None and finalization is not None:
        if (
            finalization.get("config_hash") != manifest.get("config_hash")
            or finalization.get("run_id") != manifest.get("run_id")
        ):
            raise ValueError("write_summary_and_report: finalization does not match manifest.")

    vis_sha_eff = manifest.get("vision_identity_sha256") if manifest else run_meta.get("vision_identity_sha256")
    unmanifested_or_unfinalized = bool(manifest is None or finalization is None)
    diagnostic_only = bool(
        unmanifested_or_unfinalized
        or (manifest or {}).get("diagnostic_only", False)
        or (manifest or {}).get("run_meta", {}).get("diagnostic_only", False)
        or run_meta.get("diagnostic_only", False)
        or (manifest is not None and vis_sha_eff in (None, "", "skipped", UNVERIFIED_VISION_DIAGNOSTIC_TOKEN))
    )
    scored_eligible = not diagnostic_only

    eff_records = records
    eff_unreadable = dict(unreadable_by_cond or {})
    eff_mismatched = dict(mismatched_by_cond or {})
    if scored_eligible:
        assert manifest is not None and finalization is not None
        # B1 (#605): Cryptographically bind EVERY scored report's records & worker_failures strictly to
        # the verified manifest + finalization (no caller can override worker_failures or forge records!).
        verify_manifest_integrity(manifest)
        ep_digests = finalization.get("episode_digests")
        attempts = finalization.get("attempts")
        if not isinstance(ep_digests, Mapping) or not isinstance(attempts, list) or not attempts:
            raise ValueError("write_summary_and_report: invalid finalization missing episode_digests/attempts.")
        fin_wf_list = [[int(a), int(b)] for a, b in (finalization.get("worker_failures") or [])]
        core_fin = {
            "config_hash": str(finalization["config_hash"]),
            "run_id": str(finalization["run_id"]),
            "worker_failures": fin_wf_list,
            "attempts": list(attempts),
            "episode_digests": dict(ep_digests),
            "system_start": dict(finalization.get("system_start") or {}),
            "system_end": dict(finalization.get("system_end") or {}),
        }
        expected_fin_sha = hashlib.sha256(
            json.dumps(core_fin, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if finalization.get("finalization_sha256") != expected_fin_sha:
            raise ValueError("write_summary_and_report: tampered finalization_sha256.")
        if worker_failures is not None:
            arg_wf_list = [[int(a), int(b)] for a, b in worker_failures]
            if arg_wf_list != fin_wf_list:
                raise ValueError(
                    f"worker_failures_mismatch_with_finalization: caller={arg_wf_list!r} != finalization={fin_wf_list!r}"
                )
        eff_wf_list = fin_wf_list

        # Verify in-memory verified_bytes (or read & hash from disk) against finalization["episode_digests"]
        if verified_bytes is not None:
            checked_digests: Dict[str, Optional[str]] = {}
            expected_keys: set[str] = set()
            for trial in manifest.get("scheduled_trials", []):
                key = f"{trial['condition']}/{trial['task_name']}_layout{int(trial['layout_id']):03d}.json"
                expected_keys.add(key)
                raw = verified_bytes.get(key)
                checked_digests[key] = hashlib.sha256(raw).hexdigest() if raw is not None else None
            if set(verified_bytes.keys()) - expected_keys or checked_digests != dict(ep_digests):
                raise ValueError("verified_bytes_mismatch_with_finalization")
            checked_bytes = dict(verified_bytes)
        else:
            disk_digests, checked_bytes = _read_episode_file_digests_and_bytes(out_dir, manifest)
            if disk_digests != dict(ep_digests):
                raise ValueError("episode_digests_mismatch_with_finalization")

        canon_recs, canon_unread, canon_mism = _load_manifest_records(
            out_dir, manifest, verified_bytes=checked_bytes
        )
        if records != canon_recs:
            raise ValueError("records_mismatch_with_finalization")
        if unreadable_by_cond is not None and dict(unreadable_by_cond) != canon_unread:
            raise ValueError("unreadable_counts_mismatch_with_finalization")
        if mismatched_by_cond is not None and dict(mismatched_by_cond) != canon_mism:
            raise ValueError("mismatched_counts_mismatch_with_finalization")
        eff_records = canon_recs
        eff_unreadable = canon_unread
        eff_mismatched = canon_mism
    else:
        eff_wf_list = (
            [[int(a), int(b)] for a, b in (finalization.get("worker_failures") or [])]
            if finalization is not None and worker_failures is None
            else [[int(a), int(b)] for a, b in (worker_failures or [])]
        )

    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in eff_records:
        by_cond[str(r.get("condition", "A2_skydive_rua_full"))].append(r)

    cond_summaries: Dict[str, Dict[str, Any]] = {}
    if manifest is not None:
        sched_by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for t in manifest.get("scheduled_trials", []):
            sched_by_cond[str(t["condition"])].append(t)
        expected_hash = manifest.get("config_hash")
        for c in manifest.get("conditions", sorted(sched_by_cond.keys())):
            cond_summaries[c] = aggregate_records(
                by_cond.get(c, []),
                scheduled_trials=sched_by_cond.get(c, []),
                expected_config_hash=expected_hash,
                unreadable_count=eff_unreadable.get(c, 0),
                mismatched_count=eff_mismatched.get(c, 0),
            )
    else:
        for c, recs in sorted(by_cond.items()):
            cond_summaries[c] = aggregate_records(
                recs,
                unreadable_count=eff_unreadable.get(c, 0),
                mismatched_count=eff_mismatched.get(c, 0),
            )

    cond_loop_modes = dict((manifest or {}).get("condition_loop_modes") or run_meta.get("condition_loop_modes") or {})
    for c, cs in cond_summaries.items():
        if c in cond_loop_modes:
            cs["effective_loop_mode"] = cond_loop_modes[c]

    all_complete = bool(
        scored_eligible
        and (not eff_wf_list)
        and bool(cond_summaries)
        and all(bool(s.get("complete", False)) for s in cond_summaries.values())
    )

    vis_ver_mode = str(
        ((manifest or {}).get("run_meta") or {}).get("vision_verification_mode")
        or run_meta.get("vision_verification_mode")
        or ("diagnostic_unverified" if diagnostic_only else "server_code_verified_self_reported_weights")
    )
    summary: Dict[str, Any] = {
        "benchmark": "RoboDojo",
        "complete": all_complete,
        "diagnostic_only": diagnostic_only,
        "scored_eligible": scored_eligible,
        "benchmark_eligible": all_complete,
        "vision_verification_mode": vis_ver_mode,
        "worker_failures": eff_wf_list,
        "config_hash": manifest.get("config_hash") if manifest else run_meta.get("config_hash"),
        "assets_and_layouts_sha256": manifest.get("assets_and_layouts_sha256") if manifest else run_meta.get("assets_and_layouts_sha256"),
        "vision_identity_sha256": vis_sha_eff,
        "run_meta": run_meta,
        "system_start": sys_start,
        "system_end": sys_end,
        "conditions": cond_summaries,
    }

    if diagnostic_only:
        summary_path = out_dir / "DIAGNOSTIC_SUMMARY.json"
        report_path = out_dir / "DIAGNOSTIC_REPORT.md"
        for stale in (out_dir / "summary.json", out_dir / "report.md"):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
    else:
        summary_path = out_dir / "summary.json"
        report_path = out_dir / "report.md"

    _atomic_write_json(summary_path, summary)

    if diagnostic_only:
        status_banner = (
            "DIAGNOSTIC ONLY — UNMANIFESTED/UNFINALIZED OR UNVERIFIED VISION (DO NOT REPORT AS SCORED BENCHMARK)"
        )
    elif all_complete:
        status_banner = "COMPLETE"
    else:
        status_banner = "INCOMPLETE RUN (DO NOT REPORT AS FINAL)"
    lines: List[str] = [
        f"# Skydive-RUA RoboDojo Benchmark Report — {status_banner}",
        "",
        f"- **Model**: `{run_meta.get('model')}` (profile: `{run_meta.get('model_profile')}`)",
        f"- **Loop Mode**: `{run_meta.get('loop_mode')}` | **Perception**: `{run_meta.get('perception_mode')}`",
        f"- **Env Config**: `{run_meta.get('env_cfg_type')}` | **Seed**: `{run_meta.get('seed')}` | **Config Hash**: `{summary.get('config_hash')}`",
        f"- **Assets/Layouts SHA**: `{summary.get('assets_and_layouts_sha256')}` | **Vision Identity SHA**: `{summary.get('vision_identity_sha256')}` (`{vis_ver_mode}`)",
        f"- **Complete / Benchmark Eligible**: `{all_complete}` (`diagnostic_only={diagnostic_only}`) | **Generated**: `{datetime.datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## Overall Summary",
        "",
        "| Condition | Effective Loop | Scheduled | Graded | Failed | Missing | Unreadable | Completion Rate (over Scheduled) | Avg Official Score | Avg Wall (s) | Avg Turns | VLM Wall (ms) | Cache Hit |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c, s in summary["conditions"].items():
        lat = s.get("latency_ms", {})
        pc = s.get("prompt_cache", {})
        eff_lm = s.get("effective_loop_mode") or run_meta.get("loop_mode", "streaming_v4")
        sc_str = f"**{s['avg_robodojo_score']:.1f}** ({s['scored_count']})" if s.get("avg_robodojo_score") is not None else "N/A"
        lines.append(
            f"| `{c}` | `{eff_lm}` | {s['scheduled_count']} | {s['graded_count']} | {s['failed_count']} "
            f"| {s['missing_count']} | {s['unreadable_count']} "
            f"| **{s['env_success_count']}/{s['scheduled_count']} ({s['env_success_rate']*100:.1f}%)** "
            f"| {sc_str} | {s.get('avg_wall_s', 0.0):.2f} | {s.get('avg_turns', 0.0):.2f} "
            f"| {lat.get('vlm_wall_mean', 0.0):.0f} | {pc.get('hit_ratio', 0.0)*100:.1f}% |"
        )

    for c, s in summary["conditions"].items():
        lines.extend(
            [
                "",
                f"## Per-Task Breakdown (`{c}`)",
                "",
                "| Task | Dimension | Scheduled | Graded | CR | Avg Official Score | Avg Wall (s) | Avg Turns | Failures |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for t in s.get("per_task", []):
            fails = "; ".join(f for f in t.get("failure_summaries", []) if f) or "-"
            tsc = f"{t['avg_robodojo_score']:.1f}" if t.get("avg_robodojo_score") is not None else "N/A"
            lines.append(
                f"| `{t['task_name']}` | `{t['dimension']}` | {t['scheduled_count']} | {t['graded_count']} "
                f"| {t['env_success_count']}/{t['scheduled_count']} ({t['env_success_rate']*100:.0f}%) "
                f"| {tsc} | {t['avg_wall_s']:.2f} | {t['avg_turns']:.2f} | {fails} |"
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Main-Thread Kit/IsaacSim Dispatcher (Zero Asyncio/KitTask Re-Entrancy!)
# ---------------------------------------------------------------------------
class _MainThreadEnvProxy:
    """Marshal all `env` method/property accesses onto the synchronous main thread.

    Omniverse Kit (`SimulationApp`) owns its own internal asyncio task (`KitTask`) on the main
    thread and raises `RuntimeError: Cannot enter into task <KitTask>` if `AppLauncher` or
    rendering is invoked inside an active Python `asyncio.run()` coroutine on the same thread.
    By keeping the main thread 100% synchronous and running `asyncio.run(run_episode(...))` on a
    dedicated worker thread that dispatches every `env.*` call back to the main thread queue,
    both `streaming_v4` and multi-threaded `async_3clock` run cleanly with zero Kit conflicts.
    """

    __slots__ = ("_dispatch",)

    # Strict explicit allowlist of policy-visible real-robot read-only properties
    # (excludes task_name, layout_id, detailed_instruction, step_lim, _backend, and all grading hooks)
    _ALLOWED_ATTRS = frozenset(
        {
            "allow_sim_oracle",
            "coordinate_frame",
            "frame_id",
            "z_table_safe",
            "empty_grasp_width",
            "max_gripper_width",
            "max_gripper_width_m",
            "max_reach_m",
            "horizon_reached",
            "remaining_action_steps",
            "control_dt",
            "control_freq",
            "task_instruction",
            "language_instruction",
            "support_plane_valid",
            "shoulder_pos_frame",
            "workspace_x_bounds",
            "workspace_y_bounds",
            "workspace_z_max",
            "max_arm_reach_m",
            "min_base_radius_m",
            "frame_origin",
            "frame_rot",
            "active_arm",
            "arm_keys",
        }
    )

    # Strict explicit allowlist of policy-visible real-robot sensor/kinematic/control methods
    _ALLOWED_METHODS = frozenset(
        {
            "get_observation",
            "get_tcp_pose",
            "get_gripper_width",
            "get_robot_qpos",
            "get_robot_link_positions",
            "get_safety_envelope",
            "gateway_preview",
            "check_ik_reachable",
            "resolve_reachable_pose",
            "select_arm_for_target",
            "interpolate_40hz",
            "step_controller",
            "world_to_frame",
            "frame_to_world",
            "project_3d_to_agentview",
            "project_3d_to_camera",
        }
    )

    # Optional legacy LIBERO attributes probed via getattr/hasattr in shared harness_loop.py
    # (must raise AttributeError rather than PermissionError so getattr(env, name, default) falls back cleanly)
    _OPTIONAL_ABSENT_ATTRS = frozenset({"fast_ctrl", "_get_tcp_pos_and_mat"})
    _STATE_ADVANCING_METHODS = frozenset({"step_controller", "interpolate_40hz"})

    def __init__(
        self,
        env: Any,
        dispatch_queue: "queue.Queue[Any]",
        main_tid: int,
        terminated: threading.Event,
        gate_lock: threading.Lock,
    ) -> None:
        allowed_attrs = self._ALLOWED_ATTRS
        allowed_methods = self._ALLOWED_METHODS
        optional_absent = self._OPTIONAL_ABSENT_ATTRS
        state_advancing = self._STATE_ADVANCING_METHODS

        def _call_on_main(fn: Any, is_mutating: bool, *args: Any, **kwargs: Any) -> Any:
            with gate_lock:
                if terminated.is_set():
                    raise RuntimeError("Episode policy already terminated; no further env actuation/calls permitted.")
                if threading.get_ident() == main_tid:
                    return fn(*args, **kwargs)
                fut: concurrent.futures.Future = concurrent.futures.Future()
                dispatch_queue.put((fn, args, kwargs, fut, is_mutating))
            return fut.result()

        def _dispatch(name: str) -> Any:
            with gate_lock:
                if terminated.is_set():
                    raise RuntimeError("Episode policy already terminated; proxy is closed.")
            if name in allowed_attrs:
                return getattr(env, name)
            if name == "tcp_pose":
                return _call_on_main(env.get_tcp_pose, False)
            if name in allowed_methods:
                attr = getattr(env, name)
                is_mut = name in state_advancing
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    return _call_on_main(attr, is_mut, *args, **kwargs)
                return _wrapped
            if name in optional_absent:
                raise AttributeError(name)
            raise PermissionError(
                f"Access to '{name}' through _MainThreadEnvProxy is forbidden (outside strict policy allowlist)."
            )

        object.__setattr__(self, "_dispatch", _dispatch)

    def __getattr__(self, name: str) -> Any:
        return object.__getattribute__(self, "_dispatch")(name)


def _run_coro_with_main_thread_env(
    env: Any,
    coro_factory: Any,
    *,
    barrier_info: Optional[Dict[str, Any]] = None,
) -> Any:
    """Run an `async def` episode coroutine on a worker thread while servicing `env.*` on main thread.

    Seals the actuation barrier immediately upon `await coro` completion (BEFORE `asyncio.run` teardown)
    under `gate_lock`, capturing `pre_seal_steps` at the exact instant of policy return and comparing
    against `post_seal_steps` after draining any already-admitted in-flight main-thread call so any
    post-return actuation is deterministically detected and fails closed!
    """
    dispatch_q: "queue.Queue[Any]" = queue.Queue()
    main_tid = threading.get_ident()
    terminated = threading.Event()
    gate_lock = threading.Lock()
    exec_lock = threading.Lock()
    proxy = _MainThreadEnvProxy(env, dispatch_q, main_tid, terminated, gate_lock)
    outcome_box: Dict[str, Any] = {}
    sentinel = object()
    in_flight_calls = 0
    sealed_state: Dict[str, Any] = {
        "pre_seal_steps": None,
        "post_seal_steps": None,
        "had_in_flight_at_seal": False,
        "post_return_in_flight_actuation": False,
    }

    def _seal_barrier() -> None:
        with gate_lock:
            already = terminated.is_set()
            if not already:
                terminated.set()
                sealed_state["pre_seal_steps"] = int(getattr(env, "_sim_steps_total", 0))
                if in_flight_calls > 0:
                    # B2 (#592): Catch any already-admitted main-thread call executing across policy
                    # return even when step_controller already reserved _sim_steps_total += 1!
                    sealed_state["had_in_flight_at_seal"] = True
                    sealed_state["post_return_in_flight_actuation"] = True
        if not already:
            # Drain any already-admitted in-flight main-thread dispatch and verify no post-return step drift!
            with exec_lock:
                post_steps = int(getattr(env, "_sim_steps_total", 0))
            sealed_state["post_seal_steps"] = post_steps
            if post_steps != sealed_state["pre_seal_steps"]:
                sealed_state["post_return_in_flight_actuation"] = True

    def _worker() -> None:
        try:
            coro = coro_factory(proxy)
            if inspect.isawaitable(coro):
                async def _guarded(inner: Any) -> Any:
                    try:
                        return await inner
                    finally:
                        _seal_barrier()

                outcome_box["result"] = asyncio.run(_guarded(coro))
            else:
                outcome_box["result"] = coro
        except BaseException as exc:
            outcome_box["error"] = exc
        finally:
            _seal_barrier()
            dispatch_q.put(sentinel)

    worker = threading.Thread(target=_worker, name="skydive-episode-asyncio", daemon=True)
    worker.start()

    while True:
        item = dispatch_q.get()
        if item is sentinel:
            break
        fn, args, kwargs, fut, is_mutating = item
        with exec_lock:
            with gate_lock:
                is_term = terminated.is_set()
                if not is_term and is_mutating:
                    in_flight_calls += 1
            if is_term:
                fut.set_exception(
                    RuntimeError("Episode policy already terminated; rejecting late queued env call.")
                )
                continue
            call_exc: Optional[BaseException] = None
            call_res: Any = None
            try:
                call_res = fn(*args, **kwargs)
            except BaseException as exc:
                call_exc = exc
            finally:
                if is_mutating:
                    # Decrement strictly BEFORE fut.set_result/set_exception wakes the worker thread!
                    with gate_lock:
                        in_flight_calls -= 1
            if call_exc is not None:
                fut.set_exception(call_exc)
            else:
                fut.set_result(call_res)

    worker.join()
    # Drain any late items queued concurrently with termination so no future hangs
    while not dispatch_q.empty():
        try:
            extra = dispatch_q.get_nowait()
        except queue.Empty:
            break
        if extra is not sentinel:
            _, _, _, fut, _ = extra
            if not fut.done():
                fut.set_exception(RuntimeError("Episode policy already terminated."))
    final_steps = int(getattr(env, "_sim_steps_total", 0))
    if sealed_state["pre_seal_steps"] is not None and final_steps != sealed_state["pre_seal_steps"]:
        sealed_state["post_return_in_flight_actuation"] = True
        sealed_state["post_seal_steps"] = final_steps
    if barrier_info is not None:
        barrier_info.clear()
        barrier_info.update(sealed_state)
    if "error" in outcome_box:
        raise outcome_box["error"]
    return outcome_box.get("result")


# ---------------------------------------------------------------------------
# Episode Execution (Reuses Unified Skydive-RUA Core 100%)
# ---------------------------------------------------------------------------
def run_single_episode(
    *,
    env: RoboDojoHarnessEnv,
    vlm_client: Any,
    condition: str,
    task_name: str,
    dimension: str,
    layout_id: int,
    cfg: HarnessConfig,
    vision_server_url: str,
    out_dir: Path,
    save_video: bool,
    post_grade_park_home: bool = False,
    run_config_hash: Optional[str] = None,
    run_id: Optional[str] = None,
    code_revision: Optional[Dict[str, Any]] = None,
    assets_and_layouts_sha256: Optional[str] = None,
    vision_identity_sha256: Optional[str] = None,
    effective_loop_mode: Optional[str] = None,
) -> Dict[str, Any]:
    import prompts
    from vlm_client import select_reasoning_effort

    t0 = time.perf_counter()
    env.reset(layout_id=layout_id)
    instruction = env.task_instruction

    # Bind official post-reset RoboDojo step_lim into HarnessConfig (keeping step_lim off policy proxy!)
    effective_cfg = copy.copy(cfg)
    if hasattr(effective_cfg, "max_sim_steps"):
        setattr(effective_cfg, "max_sim_steps", int(env.step_lim))
    if hasattr(effective_cfg, "enforce_horizon"):
        setattr(effective_cfg, "enforce_horizon", True)

    extract_concepts_fn = getattr(prompts, "extract_scene_concepts", None)
    concepts = extract_concepts_fn(instruction) if callable(extract_concepts_fn) else None

    video_path_str: Optional[str] = None
    hud = None
    if save_video:
        vid_dir = out_dir / "videos" / condition
        vid_dir.mkdir(parents=True, exist_ok=True)
        vpath = vid_dir / f"{task_name}_layout{layout_id:03d}.mp4"
        video_path_str = str(vpath)
        hud = HUDRecorder(
            output_mp4=vpath,
            fps=20,
            snapshot_dir=vid_dir / f"snaps_{task_name}_layout{layout_id:03d}",
        )

    cond_system_prompt = (
        prompts.build_system_prompt(max_phases=cfg.max_phases_per_turn)
        if hasattr(prompts, "build_system_prompt")
        else getattr(prompts, "STATIC_SYSTEM_PROMPT", None)
    )
    cond_tools = (
        prompts.build_tools(max_phases=cfg.max_phases_per_turn)
        if hasattr(prompts, "build_tools")
        else getattr(prompts, "STATIC_TOOLS", None)
    )

    # Policy / loop runs STRICTLY WITHOUT sim oracle or check_success(), with Kit calls on main thread
    # Exact same declared task_instruction passed unchanged to BOTH perception and VLM.
    def _episode_coro(env_proxy: Any) -> Any:
        perception = _construct_perception(env_proxy, instruction, vision_server_url, concepts=concepts)
        return run_episode(
            task_instruction=instruction,
            env=env_proxy,
            perception=perception,
            vlm_client=vlm_client,
            config=effective_cfg,
            system_prompt=cond_system_prompt,
            tools=cond_tools,
            select_effort_fn=select_reasoning_effort,
            hud=hud,
        )

    barrier_info: Dict[str, Any] = {}
    ep_res = _run_coro_with_main_thread_env(env, _episode_coro, barrier_info=barrier_info)

    # B2 (#579): Verify ZERO in-flight physics actuation mutated state after policy coroutine returned!
    graded_step_lim = int(env.step_lim)
    pre_seal_steps = barrier_info.get("pre_seal_steps")
    graded_action_steps = int(pre_seal_steps) if pre_seal_steps is not None else int(env._sim_steps_total)
    graded_horizon_reached = bool(env.horizon_reached)
    post_return_drift = bool(
        barrier_info.get("post_return_in_flight_actuation", False)
        or int(env._sim_steps_total) != graded_action_steps
    )

    if post_return_drift:
        outcome = {
            "evaluator_ok": False,
            "evaluator_error": "post_return_in_flight_actuation",
            "success": False,
            "reward": None,
            "score": None,
            "official_score_available": False,
            "raw_reward_list": None,
            "raw_score_list": None,
        }
    else:
        # STRICTLY EXTERNAL post-episode RoboDojo evaluation on the FROZEN policy-terminal state
        outcome = env.evaluate_task_outcome()
        if int(env._sim_steps_total) != graded_action_steps:
            outcome = {
                "evaluator_ok": False,
                "evaluator_error": "post_return_in_flight_actuation",
                "success": False,
                "reward": None,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": None,
                "raw_score_list": None,
            }
    evaluator_ok = bool(outcome.get("evaluator_ok", False))
    evaluator_error = outcome.get("evaluator_error")
    official_score_available = bool(outcome.get("official_score_available", False))
    raw_score_val = outcome.get("score")
    robodojo_score: Optional[float] = (
        float(raw_score_val) if (evaluator_ok and official_score_available and raw_score_val is not None) else None
    )
    raw_reward_val = outcome.get("reward")
    robodojo_reward: Optional[float] = (
        float(raw_reward_val) if (raw_reward_val is not None and math.isfinite(float(raw_reward_val))) else None
    )

    if evaluator_ok:
        ep_res.env_success = bool(outcome.get("success", False))
        ep_res.strict_finish_success = bool(
            ep_res.env_success and ep_res.finish_status in ("success", "end_after_macro")
        )
    else:
        ep_res.env_success = False
        ep_res.strict_finish_success = False
        ep_res.finish_status = "evaluator_error"
        ep_res.finish_reason = f"evaluator_error: {evaluator_error}"

    # Optional physical arm cleanup STRICTLY AFTER grading has already frozen the episode outcome
    park_steps = 0
    if post_grade_park_home:
        try:
            park_steps = env.park_arms_home(max_steps=35, open_unloaded_grippers=True)
        except Exception:
            park_steps = 0

    if hud is not None:
        try:
            if hasattr(hud, "finalize"):
                hud.finalize()
            elif hasattr(hud, "close"):
                hud.close()
        except Exception:
            pass

    diag = diagnose_episode(ep_res, robodojo_score, evaluator_ok=evaluator_ok)
    rec = ep_res.to_dict() if hasattr(ep_res, "to_dict") else dict(ep_res.__dict__)
    rec.update(
        {
            "benchmark": "RoboDojo",
            "allow_sim_oracle": False,
            "perception_mode": "visual_rgbd",
            "run_id": run_id,
            "run_config_hash": run_config_hash,
            "code_revision": code_revision,
            "assets_and_layouts_sha256": assets_and_layouts_sha256,
            "vision_identity_sha256": vision_identity_sha256,
            "effective_loop_mode": effective_loop_mode,
            "condition": condition,
            "task_name": task_name,
            "dimension": dimension,
            "layout_id": int(layout_id),
            "task_instruction": instruction,
            "evaluator_ok": evaluator_ok,
            "evaluator_error": evaluator_error,
            "official_score_available": official_score_available,
            "raw_reward_list": outcome.get("raw_reward_list"),
            "raw_score_list": outcome.get("raw_score_list"),
            "env_success": bool(ep_res.env_success),
            "strict_finish_success": bool(ep_res.strict_finish_success),
            "robodojo_score": float(robodojo_score) if robodojo_score is not None else None,
            "robodojo_reward": robodojo_reward,
            "step_lim": graded_step_lim,
            "action_steps_taken": graded_action_steps,
            "horizon_reached": graded_horizon_reached,
            "post_grade_park_steps": int(park_steps),
            "episode_wall_s_total": round(time.perf_counter() - t0, 3),
            "diagnosis": diag,
            "video_path": video_path_str,
        }
    )

    ep_path = episode_json_path(out_dir, condition, task_name, layout_id)
    _write_once_json(ep_path, rec)
    return rec


def _verify_worker_effective_manifest(
    *,
    args: argparse.Namespace,
    out_dir: Path,
    expected_config_hash: Optional[str],
    expected_run_id: Optional[str],
    expected_code_revision: Optional[Dict[str, Any]],
    vision_url: Optional[str] = None,
    jobs: Optional[Sequence[Tuple[str, str, str, int]]] = None,
) -> Tuple[str, str, Dict[str, Any], str, str]:
    """Independently recompute local code revision, assets/layouts digest, live vision identity,
    AND full config_hash from the worker's own effective CLI args + on-disk `run_manifest.json`,
    and verify every assigned shard job belongs strictly to the manifest's `scheduled_trials`."""
    local_code_rev = compute_code_revision()
    if expected_code_revision is not None and local_code_rev.get("fingerprint") != expected_code_revision.get("fingerprint"):
        raise RuntimeError(
            f"Worker local code revision mismatch: local={local_code_rev.get('fingerprint')!r} "
            f"!= manifest={expected_code_revision.get('fingerprint')!r}."
        )
    mpath = out_dir / "run_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(
            f"Worker requires immutable {mpath.name} in output dir to verify effective config_hash."
        )
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    verify_manifest_integrity(manifest)

    if jobs is not None:
        manifest_trial_set = {
            (
                str(t["condition"]),
                str(t["task_name"]),
                str(t.get("dimension") or "unknown"),
                int(t["layout_id"]),
            )
            for t in (manifest.get("scheduled_trials") or [])
        }
        for job in jobs:
            j_norm = (str(job[0]), str(job[1]), str(job[2] or "unknown"), int(job[3]))
            if j_norm not in manifest_trial_set:
                raise RuntimeError(
                    f"Worker shard job {j_norm!r} is not present in verified run_manifest.json scheduled_trials."
                )

    expected_vis_sha = str(manifest.get("vision_identity_sha256") or UNVERIFIED_VISION_DIAGNOSTIC_TOKEN)
    is_diag_manifest = bool(
        manifest.get("diagnostic_only", False)
        or (manifest.get("run_meta") or {}).get("diagnostic_only", False)
        or expected_vis_sha in ("skipped", UNVERIFIED_VISION_DIAGNOSTIC_TOKEN)
    )
    if args.resume:
        raise RuntimeError(
            "Worker refusing --resume: scored --resume is disabled for strict single-pass grading integrity."
        )
    if not is_diag_manifest:
        if bool(args.skip_vision_health_check):
            raise RuntimeError(
                "Worker received --skip-vision-health-check against an attested scored run_manifest.json."
            )
        if not vision_url:
            raise RuntimeError("Worker missing vision_url while manifest requires verified vision_identity_sha256.")
        vis_identity = resolve_vision_identity_for_urls(
            [vision_url],
            skip_health_check=False,
            expected_weights_sha256=getattr(args, "expected_vision_weights_sha256", None),
        )
    else:
        vis_identity = {
            "vision_identity_sha256": UNVERIFIED_VISION_DIAGNOSTIC_TOKEN,
            "meta": {},
            "diagnostic_only": True,
            "vision_verification_mode": "diagnostic_unverified",
        }

    profile_name = _resolve_model_profile_name(args.model)
    sim_dev, exp_kit_sha = _resolve_sim_runtime_identity()
    worker_meta = {
        "benchmark": "RoboDojo",
        "mode": args.mode,
        "loop_mode": args.loop_mode,
        "perception_mode": args.perception_mode,
        "allow_sim_oracle": False,
        "diagnostic_only": bool(args.skip_vision_health_check or is_diag_manifest),
        "sim_device": sim_dev,
        "experience_kit_sha256": exp_kit_sha,
        "model": args.model,
        "model_profile": profile_name,
        "env_cfg_type": args.env_cfg_type,
        "seed": args.seed,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "max_episode_s": float(getattr(args, "max_episode_s", 450.0)),
        "enable_midflight_hotswap": bool(args.enable_midflight_hotswap),
        "post_grade_park_home": bool(args.post_grade_park_home),
    }
    recomputed = build_run_manifest(
        run_meta=worker_meta,
        conditions=manifest.get("conditions") or [],
        scheduled_trials=manifest.get("scheduled_trials") or [],
        code_revision=local_code_rev,
        robodojo_repo=args.robodojo_repo,
        vision_identity=vis_identity,
    )
    local_hash = recomputed["config_hash"]
    manifest_hash = manifest.get("config_hash")
    if local_hash != manifest_hash:
        raise RuntimeError(
            f"Worker effective config_hash mismatch vs run_manifest.json: "
            f"worker={local_hash!r} != manifest={manifest_hash!r}."
        )
    if expected_config_hash is not None and local_hash != expected_config_hash:
        raise RuntimeError(
            f"Worker effective config_hash mismatch vs job file: "
            f"worker={local_hash!r} != job={expected_config_hash!r}."
        )
    manifest_run_id = str(manifest.get("run_id") or "")
    if expected_run_id is not None and manifest_run_id != expected_run_id:
        raise RuntimeError(
            f"Worker run_id mismatch: manifest={manifest_run_id!r} != job={expected_run_id!r}."
        )
    return (
        local_hash,
        manifest_run_id,
        local_code_rev,
        str(recomputed["assets_and_layouts_sha256"]),
        str(recomputed["vision_identity_sha256"]),
    )


def _run_worker_jobs(
    args: argparse.Namespace,
    jobs: List[Tuple[str, str, str, int]],
    vision_url: str,
    local_device_id: int,
    out_dir: Path,
    run_config_hash: Optional[str] = None,
    run_id: Optional[str] = None,
    code_revision: Optional[Dict[str, Any]] = None,
    close_app_on_exit: bool = True,
) -> List[Dict[str, Any]]:
    run_config_hash, run_id, effective_code_rev, assets_sha, vis_sha = _verify_worker_effective_manifest(
        args=args,
        out_dir=out_dir,
        expected_config_hash=run_config_hash,
        expected_run_id=run_id,
        expected_code_revision=code_revision,
        vision_url=vision_url,
        jobs=jobs,
    )

    from vlm_client import AstraVLMClient

    profile_name = _resolve_model_profile_name(args.model)
    vc_sig = inspect.signature(AstraVLMClient.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in vc_sig.parameters.values())
    vc_kwargs: Dict[str, Any] = {}
    if args.model:
        if "model" not in vc_sig.parameters and not has_var_kw:
            raise TypeError(
                "AstraVLMClient.__init__ does not accept required 'model' parameter; refusing to drop --model."
            )
        vc_kwargs["model"] = args.model
    vlm_client = AstraVLMClient(**vc_kwargs)
    print(
        f"[eval_robodojo][worker dev={local_device_id}] jobs={len(jobs)} "
        f"model={args.model} (profile={profile_name}) loop={args.loop_mode} hash={run_config_hash}",
        flush=True,
    )

    # Group jobs by task_name so IsaacSim USD stage is built once per task across multiple layouts
    grouped: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)
    task_order: List[str] = []
    for cond, tname, dim, lid in jobs:
        if tname not in grouped:
            task_order.append(tname)
        grouped[tname].append((cond, dim, lid))

    records: List[Dict[str, Any]] = []
    worker_exc: Optional[BaseException] = None
    try:
        for tname in task_order:
            env = RoboDojoHarnessEnv(
                task_name=tname,
                layout_id=grouped[tname][0][2],
                env_cfg_type=args.env_cfg_type,
                seed=args.seed,
                device_id=local_device_id,
                robodojo_repo=args.robodojo_repo,
                headless=not args.no_headless,
                allow_sim_oracle=False,
                enable_reward_tracker=True,
            )
            try:
                avail_lids = getattr(env._backend, "available_layout_ids", None)
                avail_set = {int(x) for x in avail_lids} if avail_lids else None
                for cond, dim, lid in grouped[tname]:
                    check_resource_guard_or_abort(sample_system_resources())
                    ep_path = episode_json_path(out_dir, cond, tname, lid)
                    eff_loop = resolve_effective_loop_mode(cond, args.loop_mode)
                    if ep_path.is_file():
                        raise FileExistsError(
                            f"Committed episode JSON already exists ({ep_path.name}); "
                            "refusing to overwrite or pool write-once trial output."
                        )

                    if avail_set is not None and int(lid) not in avail_set:
                        raise ValueError(
                            f"Requested layout_id={lid} for task '{tname}' is not in official "
                            f"available_layout_ids ({sorted(avail_set)[:10]}...)."
                        )

                    cfg = build_robodojo_harness_config(
                        cond,
                        max_turns=args.max_turns,
                        max_tokens=args.max_tokens,
                        max_episode_s=float(getattr(args, "max_episode_s", 450.0)),
                        enable_midflight_hotswap=args.enable_midflight_hotswap,
                        loop_mode=args.loop_mode,
                        verbose=args.verbose,
                    )
                    save_vid = bool(
                        args.save_videos
                        and (args.video_limit == 0 or len(records) < args.video_limit)
                    )
                    lock_path = trial_claim_lock_path(out_dir, cond, tname, lid)
                    _acquire_trial_claim_lock(lock_path)
                    rec: Optional[Dict[str, Any]] = None
                    try:
                        if ep_path.is_file():
                            raise FileExistsError(
                                f"Committed episode JSON appeared under lock ({ep_path.name}); refusing overwrite."
                            )
                        try:
                            rec = run_single_episode(
                                env=env,
                                vlm_client=vlm_client,
                                condition=cond,
                                task_name=tname,
                                dimension=dim,
                                layout_id=lid,
                                cfg=cfg,
                                vision_server_url=vision_url,
                                out_dir=out_dir,
                                save_video=save_vid,
                                post_grade_park_home=bool(args.post_grade_park_home),
                                run_config_hash=run_config_hash,
                                run_id=run_id,
                                code_revision=effective_code_rev,
                                assets_and_layouts_sha256=assets_sha,
                                vision_identity_sha256=vis_sha,
                                effective_loop_mode=eff_loop,
                            )
                            records.append(rec)
                        except Exception as exc:
                            tb = traceback.format_exc()
                            print(f"  [ERROR] {tname}:layout{lid:03d}: {exc}\n{tb}", flush=True)
                            err_rec = {
                                "benchmark": "RoboDojo",
                                "allow_sim_oracle": False,
                                "perception_mode": "visual_rgbd",
                                "run_id": run_id,
                                "run_config_hash": run_config_hash,
                                "code_revision": effective_code_rev,
                                "assets_and_layouts_sha256": assets_sha,
                                "vision_identity_sha256": vis_sha,
                                "effective_loop_mode": eff_loop,
                                "condition": cond,
                                "task_name": tname,
                                "dimension": dim,
                                "layout_id": lid,
                                "evaluator_ok": False,
                                "evaluator_error": f"episode_exception: {type(exc).__name__}",
                                "official_score_available": False,
                                "raw_reward_list": None,
                                "raw_score_list": None,
                                "env_success": False,
                                "strict_finish_success": False,
                                "robodojo_score": None,
                                "robodojo_reward": None,
                                "finish_status": "error",
                                "finish_reason": f"{type(exc).__name__}: {exc}",
                                "total_turns": 0,
                                "total_wall_s": 0.0,
                                "turns": [],
                                "diagnosis": {"summary": f"ERROR:{type(exc).__name__}"},
                            }
                            if not ep_path.is_file():
                                _write_once_json(ep_path, err_rec)
                            records.append(err_rec)
                    finally:
                        try:
                            lock_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    if rec is not None:
                        sc_disp = f"{rec['robodojo_score']:.1f}" if rec.get("robodojo_score") is not None else "N/A"
                        print(
                            f"  [{cond}] {tname}:layout{lid:03d} -> "
                            f"success={rec['env_success']} score={sc_disp} "
                            f"eval_ok={rec.get('evaluator_ok')} "
                            f"wall={rec.get('total_wall_s', 0.0):.2f}s turns={rec.get('total_turns', 0)} "
                            f"status={rec.get('finish_status')}",
                            flush=True,
                        )
            finally:
                env.close()
    except BaseException as exc:
        worker_exc = exc
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        if hasattr(vlm_client, "close"):
            try:
                vlm_client.close()
            except Exception:
                pass
        elif hasattr(vlm_client, "aclose"):
            try:
                asyncio.run(vlm_client.aclose())
            except Exception:
                pass
        sys.stdout.flush()
        sys.stderr.flush()
        # Only call IsaacSim SimulationApp.close() (which may invoke os._exit(0)) on clean worker exit;
        # on exceptions, let Python propagate a non-zero exit code so master records worker_failures!
        if close_app_on_exit and worker_exc is None:
            close_simulation_app()
    return records


def _load_manifest_records(
    out_dir: Path,
    manifest: Dict[str, Any],
    *,
    verified_bytes: Optional[Mapping[str, bytes]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], Dict[str, int]]:
    """Load ONLY manifest-listed scheduled trials, strictly checking JSON readability, schema types,
    trial identity, `run_config_hash`, `run_id`, `code_revision`, `assets_and_layouts_sha256`,
    `vision_identity_sha256`, and `effective_loop_mode`.

    When `verified_bytes` is provided, parses directly from the in-memory verified byte buffers
    whose SHA-256 already matched `run_finalization.json` (zero TOCTOU file re-open!).
    """
    records: List[Dict[str, Any]] = []
    unreadable_by_cond: Dict[str, int] = defaultdict(int)
    mismatched_by_cond: Dict[str, int] = defaultdict(int)
    expected_hash = manifest.get("config_hash")
    expected_run_id = manifest.get("run_id")
    expected_code_fp = (manifest.get("code_revision") or {}).get("fingerprint")
    expected_vis_sha = manifest.get("vision_identity_sha256")
    expected_assets_sha = manifest.get("assets_and_layouts_sha256")
    expected_loop_modes = manifest.get("condition_loop_modes") or {}

    for trial in manifest.get("scheduled_trials", []):
        cond = str(trial["condition"])
        tname = str(trial["task_name"])
        lid = int(trial["layout_id"])
        trial_key = f"{cond}/{tname}_layout{lid:03d}.json"
        if verified_bytes is not None:
            if trial_key not in verified_bytes:
                continue
            raw_text = verified_bytes[trial_key].decode("utf-8", errors="replace")
        else:
            ep_path = episode_json_path(out_dir, cond, tname, lid)
            if not ep_path.is_file():
                continue
            try:
                raw_text = ep_path.read_text(encoding="utf-8")
            except Exception:
                unreadable_by_cond[cond] += 1
                continue
        try:
            rec = json.loads(raw_text)
        except Exception:
            unreadable_by_cond[cond] += 1
            continue
        if (
            not isinstance(rec, dict)
            or type(rec.get("env_success")) is not bool
            or type(rec.get("strict_finish_success")) is not bool
            or type(rec.get("evaluator_ok")) is not bool
            or not isinstance(rec.get("finish_status"), str)
            or not str(rec.get("finish_status")).strip()
        ):
            unreadable_by_cond[cond] += 1
            continue
        try:
            rec_lid = int(rec.get("layout_id", -1))
        except Exception:
            mismatched_by_cond[cond] += 1
            continue
        if (
            str(rec.get("condition") or "") != cond
            or str(rec.get("task_name") or "") != tname
            or rec_lid != lid
        ):
            mismatched_by_cond[cond] += 1
            continue
        if expected_hash is not None and rec.get("run_config_hash") != expected_hash:
            mismatched_by_cond[cond] += 1
            continue
        if expected_run_id is not None and rec.get("run_id") != expected_run_id:
            mismatched_by_cond[cond] += 1
            continue
        if expected_code_fp is not None and (rec.get("code_revision") or {}).get("fingerprint") != expected_code_fp:
            mismatched_by_cond[cond] += 1
            continue
        if expected_vis_sha is not None and rec.get("vision_identity_sha256") != expected_vis_sha:
            mismatched_by_cond[cond] += 1
            continue
        if expected_assets_sha is not None and rec.get("assets_and_layouts_sha256") != expected_assets_sha:
            mismatched_by_cond[cond] += 1
            continue
        exp_lm = expected_loop_modes.get(cond)
        if exp_lm is not None and rec.get("effective_loop_mode") != exp_lm:
            mismatched_by_cond[cond] += 1
            continue
        records.append(rec)
    return records, dict(unreadable_by_cond), dict(mismatched_by_cond)


def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Canonicalize any relative ROBODOJO_ASSETS_DIR ONCE at process start BEFORE any worker or chdir!
    raw_assets_env = os.environ.get("ROBODOJO_ASSETS_DIR", "").strip()
    if raw_assets_env:
        ap = Path(raw_assets_env).expanduser().resolve()
        if not ap.is_dir():
            raise FileNotFoundError("Configured ROBODOJO_ASSETS_DIR directory does not exist.")
        os.environ["ROBODOJO_ASSETS_DIR"] = str(ap)
    gpu_ids = parse_gpu_list(args.gpus)
    profile_name = _resolve_model_profile_name(args.model)

    sim_dev, exp_kit_sha = _resolve_sim_runtime_identity()
    run_meta = {
        "benchmark": "RoboDojo",
        "mode": args.mode,
        "loop_mode": args.loop_mode,
        "perception_mode": args.perception_mode,
        "allow_sim_oracle": False,
        "diagnostic_only": bool(args.skip_vision_health_check),
        "sim_device": sim_dev,
        "experience_kit_sha256": exp_kit_sha,
        "model": args.model,
        "model_profile": profile_name,
        "env_cfg_type": args.env_cfg_type,
        "seed": args.seed,
        "gpus": gpu_ids,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "max_episode_s": float(getattr(args, "max_episode_s", 450.0)),
        "enable_midflight_hotswap": bool(args.enable_midflight_hotswap),
        "post_grade_park_home": bool(args.post_grade_park_home),
    }
    sys_start = sample_system_resources(gpu_ids)

    # Worker subprocess mode (parent coordinator already holds .coordinator.lock)
    if args.worker_job_file:
        job_data = json.loads(Path(args.worker_job_file).read_text(encoding="utf-8"))
        jobs = [(j["condition"], j["task_name"], j["dimension"], int(j["layout_id"])) for j in job_data["jobs"]]
        vision_url = str(job_data["vision_server_url"])
        run_config_hash = job_data.get("run_config_hash")
        run_id = job_data.get("run_id")
        code_revision = job_data.get("code_revision")
        recs = _run_worker_jobs(
            args,
            jobs,
            vision_url,
            local_device_id=0,
            out_dir=out_dir,
            run_config_hash=run_config_hash,
            run_id=run_id,
            code_revision=code_revision,
        )
        return {"n_completed_in_worker": len(recs)}

    # Acquire ONE exclusive coordinator lifecycle lock across --recompute-report AND master runs!
    coord_lock_path = out_dir / ".coordinator.lock"
    _acquire_trial_claim_lock(coord_lock_path)
    try:
        if args.recompute_report:
            mpath = out_dir / "run_manifest.json"
            if not mpath.is_file():
                raise FileNotFoundError(
                    f"Cannot --recompute-report without immutable {mpath.name}; refusing to relabel unmanifested records."
                )
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            verify_manifest_integrity(manifest)
            verified_bytes: Dict[str, bytes] = {}
            fin = load_verified_run_finalization(
                out_dir, manifest, verify_episode_digests=True, verified_bytes_out=verified_bytes
            )
            wf = [(int(a), int(b)) for a, b in (fin.get("worker_failures") or [])]
            recs, unreadable_by_cond, mismatched_by_cond = _load_manifest_records(
                out_dir, manifest, verified_bytes=verified_bytes
            )
            return write_summary_and_report(
                out_dir,
                recs,
                run_meta=manifest.get("run_meta", run_meta),
                sys_start=fin.get("system_start") or sys_start,
                sys_end=fin.get("system_end") or sys_start,
                manifest=manifest,
                finalization=fin,
                verified_bytes=verified_bytes,
                unreadable_by_cond=unreadable_by_cond,
                mismatched_by_cond=mismatched_by_cond,
                worker_failures=wf,
            )
        # Resolve episodes and conditions
        episodes, dim_map = resolve_task_episodes(
            mode=args.mode,
            tasks_spec=args.tasks,
            dimension=args.dimension,
            trials=args.trials,
            layout_ids_spec=args.layout_ids,
            robodojo_repo=args.robodojo_repo,
        )
        if args.mode == "ablation":
            conds = (
                ["A0_single_move_legacy", "A1_multimove_4phase", "A2_skydive_rua_full"]
                if args.ablation.strip().lower() == "all"
                else [c.strip() for c in args.ablation.split(",") if c.strip()]
            )
        else:
            conds = [args.condition]

        scheduled_trials: List[Dict[str, Any]] = []
        for c in conds:
            for tname, lid in episodes:
                scheduled_trials.append(
                    {
                        "condition": c,
                        "task_name": tname,
                        "dimension": dim_map.get(tname, "unknown"),
                        "layout_id": int(lid),
                    }
                )

        if args.resume:
            raise RuntimeError(
                "Scored --resume is disabled for strict single-pass grading integrity; "
                "use a fresh output directory (or --recompute-report on an already-finalized run)."
            )

        # Resolve vision URL(s) and verify live vision identity BEFORE creating/verifying run manifest!
        def _vision_url_for_gpu(g: int) -> str:
            if args.vision_server_url:
                return args.vision_server_url
            return f"http://127.0.0.1:{int(args.vision_base_port) + int(g)}"

        urls_to_check = sorted({_vision_url_for_gpu(g) for g in gpu_ids})
        vision_identity = resolve_vision_identity_for_urls(
            urls_to_check,
            skip_health_check=bool(args.skip_vision_health_check),
            expected_weights_sha256=getattr(args, "expected_vision_weights_sha256", None),
        )

        code_rev = compute_code_revision()
        manifest_req = build_run_manifest(
            run_meta=run_meta,
            conditions=conds,
            scheduled_trials=scheduled_trials,
            code_revision=code_rev,
            robodojo_repo=args.robodojo_repo,
            vision_identity=vision_identity,
        )
        manifest = load_or_create_run_manifest(out_dir, manifest_req, resume=False)
        run_config_hash = manifest["config_hash"]
        run_id = manifest["run_id"]
        run_meta["run_id"] = run_id
        run_meta["config_hash"] = run_config_hash
        run_meta["diagnostic_only"] = bool(manifest.get("diagnostic_only", False))
        run_meta["vision_verification_mode"] = str((manifest.get("run_meta") or {}).get("vision_verification_mode") or "")
        run_meta["code_revision"] = manifest["code_revision"]
        run_meta["robodojo_revision"] = manifest["robodojo_revision"]
        run_meta["assets_and_layouts_sha256"] = manifest["assets_and_layouts_sha256"]
        run_meta["vision_identity_sha256"] = manifest["vision_identity_sha256"]
        run_meta["condition_loop_modes"] = manifest["condition_loop_modes"]

        all_jobs: List[Tuple[str, str, str, int]] = [
            (t["condition"], t["task_name"], t["dimension"], int(t["layout_id"]))
            for t in scheduled_trials
        ]

        n_workers = int(args.workers) if int(args.workers) > 0 else len(gpu_ids)
        n_workers = max(1, min(n_workers, max(1, len(all_jobs))))
        worker_failures: List[Tuple[int, int]] = []

        ran_in_process_sim = False
        if n_workers == 1 or len(all_jobs) <= 1:
            if all_jobs:
                ran_in_process_sim = True
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
                try:
                    _run_worker_jobs(
                        args,
                        all_jobs,
                        _vision_url_for_gpu(gpu_ids[0]),
                        local_device_id=0,
                        out_dir=out_dir,
                        run_config_hash=run_config_hash,
                        run_id=run_id,
                        code_revision=manifest["code_revision"],
                        close_app_on_exit=False,
                    )
                except BaseException:
                    # Persist immutable crash receipt from one in-memory byte snapshot before propagating!
                    crash_wf = [(int(gpu_ids[0]), 1)]
                    ep_digests_c, _ = _read_episode_file_digests_and_bytes(out_dir, manifest)
                    write_run_finalization(
                        out_dir,
                        manifest,
                        worker_failures=crash_wf,
                        sys_start=sys_start,
                        sys_end=sample_system_resources(gpu_ids),
                        attempts=[{"attempt": 1, "ran_jobs": len(all_jobs), "worker_failures": [[int(gpu_ids[0]), 1]]}],
                        precomputed_digests=ep_digests_c,
                    )
                    raise
        else:
            # Shard jobs across worker slots (supports multiple stacked slots per GPU)
            shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
            for i, (c, tname, dim, lid) in enumerate(all_jobs):
                shards[i % n_workers].append(
                    {"condition": c, "task_name": tname, "dimension": dim, "layout_id": lid}
                )

            procs: List[Tuple[int, subprocess.Popen]] = []
            job_dir = out_dir / "_worker_jobs"
            job_dir.mkdir(parents=True, exist_ok=True)
            for w_idx in range(n_workers):
                if not shards[w_idx]:
                    continue
                gpu_id = gpu_ids[w_idx % len(gpu_ids)]
                jf = job_dir / f"worker_w{w_idx:02d}_gpu{gpu_id}.json"
                _atomic_write_json(
                    jf,
                    {
                        "vision_server_url": _vision_url_for_gpu(gpu_id),
                        "run_id": run_id,
                        "run_config_hash": run_config_hash,
                        "code_revision": manifest["code_revision"],
                        "jobs": shards[w_idx],
                    },
                )
                worker_py = shlex.split(os.environ.get("ROBODOJO_PYTHON", "").strip()) or [sys.executable]
                cmd = [
                    *worker_py,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--mode",
                    args.mode,
                    "--loop-mode",
                    args.loop_mode,
                    "--perception-mode",
                    args.perception_mode,
                    "--env-cfg-type",
                    args.env_cfg_type,
                    "--output-dir",
                    str(out_dir),
                    "--max-turns",
                    str(args.max_turns),
                    "--max-tokens",
                    str(args.max_tokens),
                    "--max-episode-s",
                    str(float(getattr(args, "max_episode_s", 450.0))),
                    "--seed",
                    str(args.seed),
                    "--model",
                    args.model,
                    "--gpus",
                    str(gpu_id),
                    "--workers",
                    "1",
                    "--vision-server-url",
                    _vision_url_for_gpu(gpu_id),
                    "--worker-job-file",
                    str(jf),
                    "--skip-report-write",
                ]
                if args.skip_vision_health_check:
                    cmd.append("--skip-vision-health-check")
                if getattr(args, "expected_vision_weights_sha256", None):
                    cmd.extend(["--expected-vision-weights-sha256", str(args.expected_vision_weights_sha256)])
                if args.robodojo_repo:
                    cmd.extend(["--robodojo-repo", args.robodojo_repo])
                if args.save_videos:
                    cmd.extend(["--save-videos", "--video-limit", str(args.video_limit)])
                if args.enable_midflight_hotswap:
                    cmd.append("--enable-midflight-hotswap")
                if args.post_grade_park_home:
                    cmd.append("--post-grade-park-home")
                if args.no_headless:
                    cmd.append("--no-headless")
                if args.verbose:
                    cmd.append("--verbose")

                env_sub = os.environ.copy()
                env_sub["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env_sub["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                procs.append((gpu_id, subprocess.Popen(cmd, env=env_sub)))

            for gpu_id, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    worker_failures.append((gpu_id, rc))
            if worker_failures:
                print(f"[eval_robodojo] ERROR: worker failures={worker_failures}", flush=True)

        if args.skip_report_write:
            return {"ok": len(worker_failures) == 0}

        # B1 (#592): Capture ONE immutable in-memory byte snapshot of every scheduled episode JSON and
        # derive BOTH `run_finalization.json` episode_digests AND aggregated `all_records` from that
        # exact same verified buffer (zero file re-open / zero TOCTOU!).
        ep_digests_snap, ep_bytes_snap = _read_episode_file_digests_and_bytes(out_dir, manifest)
        all_records, unreadable_by_cond, mismatched_by_cond = _load_manifest_records(
            out_dir, manifest, verified_bytes=ep_bytes_snap
        )
        sys_end = sample_system_resources(gpu_ids)
        effective_wf = list(worker_failures)
        eff_sys_start = sys_start
        eff_sys_end = sys_end
        active_fin = write_run_finalization(
            out_dir,
            manifest,
            worker_failures=effective_wf,
            sys_start=eff_sys_start,
            sys_end=eff_sys_end,
            attempts=[
                {
                    "attempt": 1,
                    "ran_jobs": len(all_jobs),
                    "worker_failures": [[int(a), int(b)] for a, b in worker_failures],
                }
            ],
            precomputed_digests=ep_digests_snap,
        )

        summary = write_summary_and_report(
            out_dir,
            all_records,
            run_meta=run_meta,
            sys_start=eff_sys_start,
            sys_end=eff_sys_end,
            manifest=manifest,
            finalization=active_fin,
            verified_bytes=ep_bytes_snap,
            unreadable_by_cond=unreadable_by_cond,
            mismatched_by_cond=mismatched_by_cond,
            worker_failures=effective_wf,
        )
        tag = "DONE" if summary["complete"] else "INCOMPLETE"
        print(f"\n[eval_robodojo] {tag}! Wrote summary.json and report.md (complete={summary['complete']})", flush=True)
        for c, s in summary["conditions"].items():
            sc_disp = f"{s['avg_robodojo_score']:.1f}" if s.get("avg_robodojo_score") is not None else "N/A"
            print(
                f"  SUMMARY {c}: CR={s['env_success_count']}/{s['scheduled_count']} ({s['env_success_rate']*100:.1f}%) "
                f"[graded={s['graded_count']} failed={s['failed_count']} missing={s['missing_count']} "
                f"unreadable={s['unreadable_count']}] | score={sc_disp} | wall={s['avg_wall_s']:.2f}s | turns={s['avg_turns']:.2f}",
                flush=True,
            )
        sys.stdout.flush()
        sys.stderr.flush()
        if ran_in_process_sim and summary["complete"]:
            close_simulation_app()
        return summary
    finally:
        try:
            coord_lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Skydive-RUA Unified RoboDojo Benchmark & Ablation Runner (Zero Sim Oracle)"
    )
    p.add_argument("--mode", choices=["smoke", "benchmark", "ablation", "single"], default="smoke")
    p.add_argument("--loop-mode", choices=["streaming_v4", "async_3clock"], default="streaming_v4")
    p.add_argument(
        "--perception-mode",
        choices=["visual_rgbd"],
        default="visual_rgbd",
        help="Strict real-robot calibrated RGB-D perception (allow_sim_oracle=False).",
    )
    p.add_argument(
        "--tasks",
        default="auto",
        help="Comma-separated RoboDojo task names, 'auto', or 'all'.",
    )
    p.add_argument(
        "--dimension",
        default=None,
        help="Optional RoboDojo capability dimension filter (generalization, memory, precision, long-horizon, open, all).",
    )
    p.add_argument("--trials", type=int, default=1, help="Number of official eval layouts per task.")
    p.add_argument("--layout-ids", default=None, help="Optional explicit layout IDs (e.g. '0,1,2' or '0-4').")
    p.add_argument("--env-cfg-type", default="arx_x5", help="RoboDojo env config name (default: arx_x5).")
    p.add_argument("--robodojo-repo", default=None, help="Path to RoboDojo repo (defaults to $ROBODOJO_REPO).")
    p.add_argument("--condition", default="A2_skydive_rua_full")
    p.add_argument("--ablation", default="all")
    p.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "outputs" / f"robodojo_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=1000)
    p.add_argument(
        "--max-episode-s",
        type=float,
        default=450.0,
        help="Wall-clock episode timeout in seconds for async_3clock mode (default: 450.0).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--model",
        default="openai/gpt-6.2-astra",
        help="VLM model ID (e.g. openai/gpt-6.2-astra or deepseek/deepseek-v4.1-flash-1214).",
    )
    p.add_argument("--gpus", default=None, help="Comma/range GPU IDs (e.g. '0-7' or '1,2,3,4').")
    p.add_argument("--workers", type=int, default=0, help="Parallel GPU workers (0=auto match len(--gpus)).")
    p.add_argument("--vision-base-port", type=int, default=18900)
    p.add_argument(
        "--vision-server-url",
        default=None,
        help="Shared vision server URL override (e.g. http://127.0.0.1:18905 when dedicating one GPU to SAM 3).",
    )
    p.add_argument("--skip-vision-health-check", action="store_true")
    p.add_argument(
        "--expected-vision-weights-sha256",
        default=None,
        help="Optional 64-hex SHA-256 to pin live vision server weights_sha256.",
    )
    p.add_argument("--save-videos", action="store_true")
    p.add_argument("--video-limit", type=int, default=3)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Disabled for strict single-pass grading integrity; fails closed if passed.",
    )
    p.add_argument("--recompute-report", action="store_true")
    p.add_argument("--enable-midflight-hotswap", action="store_true")
    p.add_argument(
        "--post-grade-park-home",
        action="store_true",
        help="Optional physical home-park strictly AFTER official outcome grading has completed.",
    )
    p.add_argument("--no-headless", action="store_true")
    p.add_argument("--worker-job-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--skip-report-write", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    res = run_all(args)
    if isinstance(res, dict) and res.get("complete") is False:
        sys.exit(1)
    if isinstance(res, dict) and res.get("ok") is False:
        sys.exit(1)


if __name__ == "__main__":
    main()

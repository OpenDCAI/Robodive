"""Skydive-RUA v4 (Streaming · Real2Real · Zero Sim Oracle) LIBERO Benchmark & Ablation Runner.

Supports:
- Strict real-robot perception mode by default: `--perception-mode visual_rgbd` (`allow_sim_oracle=False`),
  paired with GPU visual perception servers (`src/vision_server.py` + `src/visual_perception.py`).
- Strict external post-episode evaluation: `harness_loop.run_episode()` NEVER reads `env.check_success()`;
  this evaluator queries `env.check_success()` strictly AFTER `run_episode()` returns.
- Multi-GPU parallel execution (`--gpus 0,1,2,3,4,5,6,7`, `--vision-base-port 18900`), binding each
  worker to its dedicated GPU and vision server port (`http://127.0.0.1:<base_port + gpu_id>`).
- Full 4-Suite LIBERO sweeps (`--suite all4`: libero_spatial, libero_object, libero_goal, libero_10).
- Controlled Ablation Presets on identical (suite, task_id, init_state_id, seed):
    - A0_single_move_legacy   : max_phases_per_turn=1, no preview/watchdog/escalation/lookahead/streaming
    - A1_multimove_4phase     : max_phases_per_turn=4, active 3D + prompt cache, no streaming/watchdog/escalation
    - B0_turn_batch           : 16-phase + preview/watchdog/escalation/lookahead + OTG, batch JSON (no SSE liftoff)
    - A2_skydive_rua_full     : full Skydive-RUA v4 Streaming (SSE First-Phase Liftoff + C2 OTG + 16-phase +
                                Pure Visual RGB-D 3D Affordance + Gateway Preview + Watchdog + Escalation + Lookahead)
- Crash-safe atomic per-episode JSON saving + --resume + --recompute-report
- Automated failure diagnosis + System resource guard (RAM <85%, /dev/shm <85%, GPU telemetry)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime
import inspect
import json
import math
import os
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import EpisodeResult, HarnessConfig, run_episode
from hud_renderer import HUDRecorder


# ---------------------------------------------------------------------------
# Ablation Presets (controlled identical init states)
# ---------------------------------------------------------------------------

OFFICIAL_LIBERO_SUITE_MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
OFFICIAL_LIBERO_SUITE_NUM_TASKS: Dict[str, int] = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_10": 10,
    "libero_90": 90,
}


def official_num_tasks_for_suite(suite_name: str) -> int:
    """Return official LIBERO per-suite task count; raises ValueError on unknown suite."""
    key = str(suite_name).strip().lower()
    if key not in OFFICIAL_LIBERO_SUITE_NUM_TASKS:
        raise ValueError(
            f"Unknown LIBERO suite {suite_name!r}; expected one of {sorted(OFFICIAL_LIBERO_SUITE_NUM_TASKS)}"
        )
    return int(OFFICIAL_LIBERO_SUITE_NUM_TASKS[key])


def official_max_steps_for_suite(suite_name: str) -> int:
    """Return official LIBERO per-suite action-step horizon (20 Hz sim steps); raises on unknown suite."""
    key = str(suite_name).strip().lower()
    if key not in OFFICIAL_LIBERO_SUITE_MAX_STEPS:
        raise ValueError(
            f"Unknown LIBERO suite {suite_name!r}; expected one of {sorted(OFFICIAL_LIBERO_SUITE_MAX_STEPS)}"
        )
    return int(OFFICIAL_LIBERO_SUITE_MAX_STEPS[key])


def _make_harness_config(**kwargs: Any) -> HarnessConfig:
    """Filter kwargs against current HarnessConfig signature for clean forward/backward compat."""
    sig = inspect.signature(HarnessConfig)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return HarnessConfig(**filtered)


def build_ablation_config(
    condition: str,
    *,
    max_turns: int = 25,
    max_tokens: int = 1000,
    enable_midflight_hotswap: bool = False,
    enable_rtc_handover: bool = False,
    enable_proprio_stream_feed: bool = False,
    loop_mode: str = "streaming_v4",
    max_sim_steps: Optional[int] = None,
    verbose: bool = False,
) -> HarnessConfig:
    cfg = _build_ablation_config_inner(
        condition,
        max_turns=max_turns,
        max_tokens=max_tokens,
        enable_midflight_hotswap=enable_midflight_hotswap,
        enable_rtc_handover=enable_rtc_handover,
        enable_proprio_stream_feed=enable_proprio_stream_feed,
        loop_mode=loop_mode,
        max_sim_steps=max_sim_steps,
        verbose=verbose,
    )
    if max_sim_steps is not None and int(max_sim_steps) > 0:
        if hasattr(cfg, "max_sim_steps"):
            cfg.max_sim_steps = int(max_sim_steps)
    return cfg


def _build_ablation_config_inner(
    name: str,
    *,
    max_turns: int = 25,
    max_tokens: int = 1000,
    enable_midflight_hotswap: bool = False,
    enable_rtc_handover: bool = False,
    enable_proprio_stream_feed: bool = False,
    loop_mode: str = "streaming_v4",
    max_sim_steps: Optional[int] = None,
    verbose: bool = False,
) -> HarnessConfig:
    """Return a HarnessConfig for a named benchmark/ablation preset."""
    use_async_3clock = (loop_mode == "async_3clock") or (name in ("C0_skydive_v5_async_3clock", "v5_async_3clock"))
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
    if name == "A0_no_3d":
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=False,
            enable_watchdog=False,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=False,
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
            max_tokens=min(max_tokens, 480),
            force_effort="low",
            verbose=verbose,
        )
    if name in ("B0_turn_batch", "A2_turn_batch"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            enable_streaming_liftoff=False,
            enable_otg_servo=True,
            enable_midflight_hotswap=False,
            enable_async_3clock=False,
            max_phases_per_turn=16,
            max_tokens=max_tokens,
            force_effort=None,
            verbose=verbose,
        )
    if name in ("A2_skydive_rua_full", "A2_full_skydive", "B1_skydive_v4_streaming", "C0_skydive_v5_async_3clock", "v5_async_3clock"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            enable_streaming_liftoff=True,
            enable_otg_servo=True,
            enable_midflight_hotswap=enable_midflight_hotswap,
            enable_async_3clock=use_async_3clock,
            enable_rtc_handover=enable_rtc_handover,
            enable_proprio_stream_feed=enable_proprio_stream_feed,
            max_phases_per_turn=16,
            max_tokens=max_tokens,
            force_effort=None,
            verbose=verbose,
        )
    raise ValueError(
        f"Unknown ablation preset '{name}'. Valid: "
        "A0_single_move_legacy, A1_multimove_4phase, B0_turn_batch, "
        "A2_skydive_rua_full, B1_skydive_v4_streaming, C0_skydive_v5_async_3clock, "
        "A0_baseline_single_move, A1_multimove_3d, A2_full_skydive, A0_no_3d"
    )


DEFAULT_ABLATION_ORDER = [
    "A0_single_move_legacy",
    "A0_baseline_single_move",
    "A0_no_3d",
    "A1_multimove_4phase",
    "A1_multimove_3d",
    "B0_turn_batch",
    "A2_turn_batch",
    "A2_skydive_rua_full",
    "A2_full_skydive",
    "B1_skydive_v4_streaming",
    "C0_skydive_v5_async_3clock",
]

DEFAULT_3WAY_ABLATION = [
    "A0_single_move_legacy",
    "A1_multimove_4phase",
    "A2_skydive_rua_full",
]

SUITE_ORDER = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


# ---------------------------------------------------------------------------
# System Resource Health Telemetry & Guard (RAM, /dev/shm, Multi-GPU)
# ---------------------------------------------------------------------------

def sample_system_resources(gpu_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Capture system resource snapshot: RAM %, /dev/shm %, and GPU util/VRAM."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "tmux_session": os.environ.get("TMUX_SESSION_NAME", ""),
    }

    try:
        mem: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    mem[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total = mem.get("MemTotal", 0)
        avail = mem.get("MemAvailable", mem.get("MemFree", 0))
        used = max(0, total - avail)
        info["ram_total_gib"] = round(total / (1024 ** 3), 2)
        info["ram_used_gib"] = round(used / (1024 ** 3), 2)
        info["ram_used_pct"] = round((used / total) * 100.0, 2) if total > 0 else 0.0
    except Exception as exc:
        info["ram_error"] = str(exc)

    try:
        st = os.statvfs("/dev/shm")
        tmpfs_total = st.f_frsize * st.f_blocks
        tmpfs_used = st.f_frsize * (st.f_blocks - st.f_bfree)
        hard_cap = min(8_000_000_000, tmpfs_total)
        info["shm_used_mib"] = round(tmpfs_used / (1024 ** 2), 2)
        info["shm_total_gib"] = round(tmpfs_total / (1024 ** 3), 2)
        info["shm_used_pct_cap"] = round((tmpfs_used / hard_cap) * 100.0, 2) if hard_cap > 0 else 0.0
    except Exception as exc:
        info["shm_error"] = str(exc)

    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
        if gpu_ids:
            cmd.extend(["-i", ",".join(str(g) for g in gpu_ids)])
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=5).strip()
        gpus: List[Dict[str, Any]] = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                mem_used = float(parts[3])
                mem_tot = float(parts[4])
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "util_pct": float(parts[2]),
                    "mem_used_mib": mem_used,
                    "mem_total_mib": mem_tot,
                    "mem_pct": round((mem_used / mem_tot) * 100.0, 2) if mem_tot > 0 else 0.0,
                })
        info["gpus"] = gpus
        if gpus:
            info["gpu_count"] = len(gpus)
            info["gpu_min_util_pct"] = min(g["util_pct"] for g in gpus)
            info["gpu_min_mem_pct"] = min(g["mem_pct"] for g in gpus)
            info["gpu_max_mem_mib"] = max(g["mem_used_mib"] for g in gpus)
            info["gpu0_util_pct"] = gpus[0]["util_pct"]
            info["gpu0_mem_used_mib"] = gpus[0]["mem_used_mib"]
            info["gpu0_mem_total_mib"] = gpus[0]["mem_total_mib"]
            info["gpu0_mem_pct"] = gpus[0]["mem_pct"]
    except Exception as exc:
        info["gpu_error"] = str(exc)

    info["compliant_ram_shm"] = (
        info.get("ram_used_pct", 0.0) < 85.0
        and info.get("shm_used_pct_cap", 0.0) < 85.0
    )
    return info


def check_resource_guard_or_abort(snapshot: Dict[str, Any]) -> None:
    """Enforce 85% RAM / /dev/shm soft ceiling before launching the next episode."""
    ram_pct = float(snapshot.get("ram_used_pct", 0.0))
    shm_pct = float(snapshot.get("shm_used_pct_cap", 0.0))
    if ram_pct >= 85.0 or shm_pct >= 85.0:
        raise RuntimeError(
            f"RESOURCE GUARD ABORT: RAM={ram_pct:.1f}% /dev/shm={shm_pct:.1f}% (>=85% threshold!)"
        )


_VISION_IDENTITY_KEYS = (
    "model", "model_id", "checkpoint", "weights_sha256", "config_sha256", "server_code_sha256",
    "version", "backend", "dtype", "roi_input_size", "roi_cuda_graph", "vision_model",
)
_VISION_MODEL_KEYS = ("model", "model_id", "checkpoint", "weights_sha256", "vision_model")


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def compute_local_vision_server_sha256() -> str:
    import hashlib

    return hashlib.sha256((SRC_DIR / "vision_server.py").read_bytes()).hexdigest()


def query_vision_server_identity(vision_url: str, timeout_s: float = 3.0) -> Dict[str, Any]:
    """Fetch strict 64-hex attested model/weights/config/code identity + raw identity_sha256 from /health."""
    import hashlib

    url = str(vision_url).rstrip("/") + "/health"
    try:
        req = urllib.request.Request(url, method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            if not (200 <= resp.status < 300):
                return {"status": "unreachable"}
            raw = json.loads(resp.read().decode("utf-8"))
        if not isinstance(raw, dict):
            return {"status": "invalid_health_payload"}
        if raw.get("ok") is not True or raw.get("ready") is not True:
            return {"status": "not_ready"}
        if not isinstance(raw.get("model"), str) or not raw["model"].strip():
            return {"status": "invalid_health_payload"}
        if not isinstance(raw.get("dtype"), str) or not raw["dtype"].strip():
            return {"status": "invalid_health_payload"}
        roi_sz = raw.get("roi_input_size")
        if isinstance(roi_sz, bool) or not isinstance(roi_sz, int) or roi_sz <= 0:
            return {"status": "invalid_health_payload"}
        if not isinstance(raw.get("roi_cuda_graph"), bool):
            return {"status": "invalid_health_payload"}
        for digest_key in ("weights_sha256", "config_sha256", "server_code_sha256"):
            if not _is_hex64(raw.get(digest_key)):
                return {"status": "invalid_health_payload"}
        local_vs_sha = compute_local_vision_server_sha256()
        if str(raw.get("server_code_sha256")).lower() != local_vs_sha.lower():
            return {"status": "invalid_health_payload"}
        raw_ident = {k: raw[k] for k in _VISION_IDENTITY_KEYS if k in raw and raw[k] is not None}
        ident_sha = hashlib.sha256(json.dumps(raw_ident, sort_keys=True).encode("utf-8")).hexdigest()
        sanitized: Dict[str, Any] = {}
        for k, v in raw_ident.items():
            if isinstance(v, str) and ("/" in v and os.path.isabs(v)):
                sanitized[k] = os.path.basename(v)
            else:
                sanitized[k] = v
        sanitized["identity_sha256"] = ident_sha
        sanitized["vision_verification_mode"] = "server_code_verified_self_reported_weights"
        return sanitized
    except Exception:
        return {"status": "unreachable"}


def conditions_require_active_3d(conditions: Sequence[str]) -> bool:
    """Return True if any scheduled condition requires active 3D vision (i.e. anything other than A0_no_3d)."""
    return any(str(c).strip() != "A0_no_3d" for c in conditions)


def resolve_vision_identity_for_gpus(
    perception_mode: str,
    gpu_ids: Sequence[int],
    base_port: int,
    explicit_url: Optional[str] = None,
    require_active_3d: bool = True,
    expected_weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve and strictly attest homogeneous vision server identity across EVERY target GPU (#597 B1).

    Fails closed (RuntimeError) if ANY scheduled GPU's /health endpoint is unreachable, not ready,
    invalid, or heterogeneous when perception_mode == 'visual_rgbd' and require_active_3d is True.
    Never relabels an unreachable HTTP endpoint as 'local_inprocess'.
    """
    if str(perception_mode) == "oracle_sim":
        return {"mode": "oracle_sim"}
    if not require_active_3d:
        return {"mode": "raw_rgb_no_3d"}
    urls = (
        [explicit_url]
        if explicit_url
        else [f"http://127.0.0.1:{int(base_port) + int(g)}" for g in gpu_ids]
    )
    if not urls:
        raise RuntimeError("[eval_libero] REFUSING to run: no target GPU vision server URLs to attest.")
    identities: List[Dict[str, Any]] = []
    for u in urls:
        ident = query_vision_server_identity(u)
        status = ident.get("status")
        if status in ("unreachable", "invalid_health_payload", "not_ready") or not ident.get("identity_sha256"):
            raise RuntimeError(
                f"[eval_libero] REFUSING to run: strict vision server /health attestation failed for {u}: {ident}"
            )
        identities.append(ident)
    first = identities[0]
    if any(x != first for x in identities[1:]):
        raise RuntimeError(
            "[eval_libero] REFUSING to run: heterogeneous vision server /health identities across GPUs: %s"
            % identities[:4]
        )
    if expected_weights_sha256:
        exp_w = str(expected_weights_sha256).strip().lower()
        got_w = str(first.get("weights_sha256") or "").strip().lower()
        if not _is_hex64(exp_w) or got_w != exp_w:
            raise RuntimeError(
                f"[eval_libero] REFUSING to run: vision weights_sha256 mismatch: got={got_w!r} expected={exp_w!r}"
            )
        first = dict(first)
        first["vision_verification_mode"] = "server_code_and_weights_pinned"
    return first


def check_vision_servers(gpu_ids: Sequence[int], base_port: int, timeout_s: float = 3.0) -> Dict[int, bool]:
    """Ping http://127.0.0.1:<base_port + gpu_id>/health for each target GPU."""
    status: Dict[int, bool] = {}
    for g in gpu_ids:
        url = f"http://127.0.0.1:{base_port + g}/health"
        ok = False
        try:
            req = urllib.request.Request(url, method="GET")
            # Bypass any external HTTP proxy for localhost health checks
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=timeout_s) as resp:
                ok = 200 <= resp.status < 300
        except Exception:
            ok = False
        status[g] = ok
    return status


# ---------------------------------------------------------------------------
# Task Spec Parsing & Dynamic Component Builders
# ---------------------------------------------------------------------------

def parse_id_list(spec: str, n_tasks: int = 10) -> List[int]:
    """Parse 'all', '0,1,2', or '0-4,7' into sorted unique IDs."""
    s = spec.strip().lower()
    if s in ("all", "*"):
        return list(range(n_tasks))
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
    if not spec:
        env_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip()
        if not env_cvd:
            return [0]
        return [int(x.strip()) for x in env_cvd.split(",") if x.strip().isdigit()]
    return parse_id_list(spec, n_tasks=8)


def parse_suite_specs(
    mode: str,
    suite: str,
    tasks: str,
    trials: int,
    suite_spec: Optional[str] = None,
) -> List[Tuple[str, int, int]]:
    """Build ordered list of (suite_name, task_id, init_state_id) episodes."""
    episodes: List[Tuple[str, int, int]] = []
    if suite_spec:
        sep = ";" if ";" in suite_spec else ","
        for item in suite_spec.split(sep):
            item = item.strip()
            if not item:
                continue
            parts = item.split(":")
            sname = parts[0].strip().lower()
            n_suite_tasks = official_num_tasks_for_suite(sname)
            tids = parse_id_list(parts[1] if len(parts) > 1 else "all", n_tasks=n_suite_tasks)
            if any(t < 0 or t >= n_suite_tasks for t in tids):
                raise ValueError(f"Task ID out of range for {sname} (0..{n_suite_tasks - 1}): {tids}")
            ntrials = int(parts[2]) if len(parts) > 2 else trials
            for tid in tids:
                for init_id in range(ntrials):
                    episodes.append((sname, tid, init_id))
        return episodes

    if suite.strip().lower() == "all4":
        ntrials = trials if trials > 0 else 1
        for sname in SUITE_ORDER:
            n_suite_tasks = official_num_tasks_for_suite(sname)
            tids = parse_id_list(tasks if tasks != "auto" else "all", n_tasks=n_suite_tasks)
            if any(t < 0 or t >= n_suite_tasks for t in tids):
                raise ValueError(f"Task ID out of range for {sname} (0..{n_suite_tasks - 1}): {tids}")
            for tid in tids:
                for init_id in range(ntrials):
                    episodes.append((sname, tid, init_id))
        return episodes

    sname = suite.strip().lower()
    n_suite_tasks = official_num_tasks_for_suite(sname)
    if mode == "smoke":
        tids = parse_id_list(tasks if tasks != "auto" else "0,1,2", n_tasks=n_suite_tasks)
        ntrials = trials if trials > 0 else 1
    elif mode == "ablation":
        tids = parse_id_list(tasks if tasks != "auto" else "0-4", n_tasks=n_suite_tasks)
        ntrials = trials if trials > 0 else 1
    else:
        tids = parse_id_list(tasks if tasks != "auto" else "all", n_tasks=n_suite_tasks)
        ntrials = trials if trials > 0 else 2
    if any(t < 0 or t >= n_suite_tasks for t in tids):
        raise ValueError(f"Task ID out of range for {sname} (0..{n_suite_tasks - 1}): {tids}")

    for tid in tids:
        for init_id in range(ntrials):
            episodes.append((sname, tid, init_id))
    return episodes


def _construct_env(
    LiberoHarnessEnv: Any,
    suite_name: str,
    task_id: int,
    init_state_id: int,
    seed: int,
    allow_sim_oracle: bool,
) -> Any:
    """Strictly construct, attest, and reset LiberoHarnessEnv (#597 B2 鈥?fail closed on missing kwargs/metadata)."""
    sig = inspect.signature(LiberoHarnessEnv.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "suite_name" in params:
        kwargs["suite_name"] = str(suite_name)
    elif "task_suite" in params:
        kwargs["task_suite"] = str(suite_name)
    elif "task_suite_name" in params:
        kwargs["task_suite_name"] = str(suite_name)
    else:
        raise TypeError("Env constructor missing required suite parameter (suite_name/task_suite/task_suite_name)")
    for req_name, req_val in (
        ("task_id", int(task_id)),
        ("seed", int(seed)),
        ("allow_sim_oracle", bool(allow_sim_oracle)),
    ):
        if req_name not in params:
            raise TypeError(f"Env constructor missing required parameter: {req_name!r}")
        kwargs[req_name] = req_val
    if "init_state_id" in params:
        kwargs["init_state_id"] = int(init_state_id)
    elif "init_state_idx" in params:
        kwargs["init_state_idx"] = int(init_state_id)
    else:
        raise TypeError("Env constructor missing required init_state_id / init_state_idx parameter")

    env = LiberoHarnessEnv(**kwargs)

    # Verify constructed env metadata matches scheduled trial BEFORE resetting
    env_suite = getattr(env, "suite_name", getattr(env, "task_suite", getattr(env, "task_suite_name", None)))
    if str(env_suite) != str(suite_name):
        raise ValueError(f"Constructed env suite mismatch: {env_suite!r} != {suite_name!r}")
    env_tid = getattr(env, "task_id", None)
    if isinstance(env_tid, bool) or not isinstance(env_tid, int) or env_tid != int(task_id):
        raise ValueError(f"Constructed env task_id mismatch: {env_tid!r} != {task_id!r}")
    env_init = getattr(env, "init_state_idx", getattr(env, "init_state_id", None))
    if isinstance(env_init, bool) or not isinstance(env_init, int) or env_init != int(init_state_id):
        raise ValueError(f"Constructed env init_state mismatch: {env_init!r} != {init_state_id!r}")
    env_seed = getattr(env, "seed_val", getattr(env, "seed", None))
    if isinstance(env_seed, bool) or not isinstance(env_seed, int) or env_seed != int(seed):
        raise ValueError(f"Constructed env seed mismatch: {env_seed!r} != {seed!r}")
    env_oracle = getattr(env, "allow_sim_oracle", None)
    if not isinstance(env_oracle, bool) or env_oracle is not bool(allow_sim_oracle):
        raise ValueError(f"Constructed env allow_sim_oracle mismatch: {env_oracle!r} != {allow_sim_oracle!r}")

    if not hasattr(env, "reset") or not callable(env.reset):
        raise TypeError("Constructed env missing callable reset()")
    rsig = inspect.signature(env.reset)
    if "init_state_id" in rsig.parameters:
        env.reset(init_state_id=int(init_state_id))
    elif "init_state_idx" in rsig.parameters:
        env.reset(init_state_idx=int(init_state_id))
    else:
        raise TypeError("Env.reset() missing required init_state_id / init_state_idx parameter")

    env_init_after = getattr(env, "init_state_idx", getattr(env, "init_state_id", None))
    if isinstance(env_init_after, bool) or not isinstance(env_init_after, int) or env_init_after != int(init_state_id):
        raise ValueError(f"Post-reset env init_state mismatch: {env_init_after!r} != {init_state_id!r}")
    return env


def _construct_perception(
    perception_mode: str,
    env: Any,
    task_instruction: str,
    vision_server_url: Optional[str],
    concepts: Optional[List[str]] = None,
) -> Any:
    """Build either strict real-robot VisualRGBDPerception or diagnostic oracle Libero3DPerception."""
    if perception_mode == "visual_rgbd":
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
        if vision_server_url:
            for k in ("server_url", "vision_server_url", "endpoint", "url"):
                if k in params:
                    kwargs[k] = vision_server_url
                    break
        perc = VisualRGBDPerception(**kwargs)
        # Allow post-init task instruction / concept binding if supported
        if hasattr(perc, "set_task_instruction"):
            perc.set_task_instruction(task_instruction)
        elif hasattr(perc, "set_concepts") and concepts is not None:
            perc.set_concepts(concepts)
        return perc

    if perception_mode == "oracle_sim":
        from perception import Libero3DPerception

        sig = inspect.signature(Libero3DPerception.__init__)
        params = [p for k, p in sig.parameters.items() if k != "self"]
        if any(p.name == "env" for p in params):
            return Libero3DPerception(env=env)
        if params and params[0].default is inspect.Parameter.empty:
            return Libero3DPerception(env)
        return Libero3DPerception()

    raise ValueError(f"Unknown perception_mode '{perception_mode}'. Use 'visual_rgbd' or 'oracle_sim'.")


def _extract_task_instruction(env: Any, suite_name: str, task_id: int) -> str:
    for attr in ("task_instruction", "language", "task_description", "instruction"):
        val = getattr(env, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if hasattr(env, "task") and getattr(env.task, "language", None):
        return str(env.task.language).strip()
    raise ValueError(f"Missing official task instruction for {suite_name} task {task_id}")


# ---------------------------------------------------------------------------
# Failure Diagnosis Helper
# ---------------------------------------------------------------------------

def diagnose_episode(ep_result: EpisodeResult, env: Any = None, perception: Any = None) -> Dict[str, Any]:
    diag: Dict[str, Any] = {
        "env_success": ep_result.env_success,
        "strict_finish_success": ep_result.strict_finish_success,
        "finish_status": ep_result.finish_status,
        "finish_reason": ep_result.finish_reason,
        "categories": [],
    }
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

    completed_all: List[str] = []
    for t in ep_result.turns:
        completed_all.extend(t.get("completed_phases") or [])
    if "lift" not in completed_all and "push" not in completed_all:
        cats.append("NEVER_LIFTED")
    elif "release" not in completed_all:
        cats.append("NO_RELEASE")
    else:
        cats.append("RELEASED_GOAL_NOT_MET")

    tail = []
    for t in ep_result.turns[-3:]:
        tail.append({
            "turn": t.get("turn"),
            "effort": t.get("reasoning_effort"),
            "tool": t.get("tool"),
            "subgoal": t.get("subgoal_summary"),
            "receipt": t.get("receipt_status"),
            "reason": (t.get("receipt_reason") or "")[:140],
            "completed": t.get("completed_phases"),
            "aborted": t.get("aborted_phase"),
        })
    diag["last_turns"] = tail

    if env is not None and perception is not None:
        try:
            obs = env.get_observation()
            scene_3d, _ = perception.extract_3d_and_som(obs)
            diag["final_scene_objects"] = [
                {
                    "id": o.get("id"),
                    "label": o.get("label"),
                    "center": [round(float(x), 4) for x in o.get("center", [])],
                }
                for o in scene_3d
            ]
        except Exception:
            pass

    diag["categories"] = cats
    diag["summary"] = ", ".join(cats) if cats else "UNKNOWN_FAILURE"
    return diag


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report Generation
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


# ---------------------------------------------------------------------------
# Evaluation-integrity helpers (#449 B1/B2)
#   B1: headline CR uses the SCHEDULED manifest as denominator; missing / crashed /
#       unreadable episodes count as failures and make the run exit nonzero.
#   B2: every episode record is stamped with an effective-config fingerprint and a
#       run-scoped code revision; resume + aggregation reject mismatching records.
# ---------------------------------------------------------------------------

_EXTRA_RUNTIME_FILES = (
    "eval_libero.py",
    "harness_loop.py",
    "streaming_otg.py",
    "async_clocks.py",
    "visual_perception.py",
    "vlm_client.py",
    "prompts.py",
    "libero_env.py",
    "vision_server.py",
    "vlm_tools.json",
)


def _src_import_closure() -> List[str]:
    """Deterministic static import closure of eval_libero.py inside src/ plus runtime schemas/servers."""
    import ast

    py_names = {p.stem for p in SRC_DIR.glob("*.py")}
    seen: List[str] = []
    stack = ["eval_libero"]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.append(n)
        try:
            tree = ast.parse((SRC_DIR / (n + ".py")).read_text(encoding="utf-8"))
        except Exception:
            continue
        for node in ast.walk(tree):
            mods: List[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m in py_names and m not in seen:
                    stack.append(m)
    files = {n + ".py" for n in seen}
    for extra in _EXTRA_RUNTIME_FILES:
        files.add(extra)
    return sorted(files)


def compute_code_revision() -> str:
    """sha256 of the src/ runtime files (import closure + vision_server.py + vlm_tools.json); always measured locally."""
    import hashlib

    h = hashlib.sha256()
    for fname in _src_import_closure():
        h.update(fname.encode("utf-8"))
        h.update(b"\0")
        try:
            h.update((SRC_DIR / fname).read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()[:16]


def assert_pinned_code_revision(local_rev: str) -> None:
    """A worker must be running exactly the code revision the coordinator pinned for this run."""
    pinned = os.environ.get("SKYDIVE_RUN_CODE_REV", "").strip()
    if pinned and pinned != local_rev:
        raise SystemExit(
            "[eval_libero] REFUSING to run: local code revision %s != run-pinned revision %s "
            "(source files changed after the run was launched)." % (local_rev, pinned)
        )


def _filter_tools_for_config(tools: Any, cfg: Any) -> Any:
    """B5 (#474): omit query_3d_point when 3D perception is disabled (e.g. A0_no_3d strictly RGB-only)."""
    if tools is None:
        return None
    if getattr(cfg, "enable_active_3d", True) and getattr(cfg, "enable_3d_perception", True):
        return tools
    filtered = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        name = (fn.get("name") if isinstance(fn, dict) else None) or (t.get("name") if isinstance(t, dict) else None)
        if name == "query_3d_point":
            continue
        filtered.append(t)
    return filtered


def effective_config_fields(
    args: argparse.Namespace,
    vision_identity: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "model": str(args.model),
        "seed": int(args.seed),
        "perception_mode": str(args.perception_mode),
        "loop_mode": str(args.loop_mode),
        "max_turns": int(args.max_turns),
        "max_tokens": int(args.max_tokens),
        "enable_midflight_hotswap": bool(getattr(args, "enable_midflight_hotswap", False)),
        "enable_rtc_handover": bool(getattr(args, "enable_rtc_handover", False)),
        "enable_proprio_stream_feed": bool(getattr(args, "enable_proprio_stream_feed", False)),
        "no_stop_on_env_success": bool(getattr(args, "no_stop_on_env_success", False)),
        "save_videos": bool(getattr(args, "save_videos", False)),
        "video_limit": int(getattr(args, "video_limit", 3)),
        "official_suite_max_steps": OFFICIAL_LIBERO_SUITE_MAX_STEPS,
        "vision_identity": vision_identity if vision_identity is not None else {"mode": "unspecified"},
    }


def effective_config_fingerprint(
    args: argparse.Namespace,
    vision_identity: Optional[Dict[str, Any]] = None,
) -> str:
    import hashlib

    blob = json.dumps(effective_config_fields(args, vision_identity=vision_identity), sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _record_key(r: Dict[str, Any]) -> Tuple[str, str, int, int]:
    return (
        str(r.get("condition", "A2_skydive_rua_full")),
        str(r.get("suite", "")),
        int(r.get("task_id", -1)),
        int(r.get("init_state_id", 0)),
    )


def expected_episode_perception_mode(condition: str, requested_perception_mode: str) -> str:
    """Authoritative per-condition observed perception_mode (#553 B1): A0_no_3d uses raw_rgb under visual_rgbd."""
    req = str(requested_perception_mode).strip().lower()
    if req == "oracle_sim":
        return "oracle_sim"
    if str(condition).strip() == "A0_no_3d":
        return "raw_rgb"
    return "visual_rgbd"


def _validate_oracle_provenance(
    rec: Dict[str, Any],
    *,
    expected_requested_perception_mode: Optional[str] = None,
) -> Optional[str]:
    """B1 (#523/#553): require explicit, mutually consistent, manifest-matching provenance on every record."""
    pm = rec.get("perception_mode")
    a = rec.get("allow_sim_oracle")
    s_flag = rec.get("sim_oracle_allowed")
    if not isinstance(pm, str) or not pm.strip():
        return f"missing perception_mode: {pm!r}"
    if not isinstance(a, bool):
        return f"missing or non-bool allow_sim_oracle: {a!r}"
    if not isinstance(s_flag, bool):
        return f"missing or non-bool sim_oracle_allowed: {s_flag!r}"
    if a is not s_flag:
        return f"contradictory allow_sim_oracle={a!r} vs sim_oracle_allowed={s_flag!r}"
    pm_s = pm.strip().lower()
    if pm_s == "oracle_sim":
        if a is not True:
            return f"perception_mode=oracle_sim contradicts allow_sim_oracle={a!r}"
    elif pm_s in ("visual_rgbd", "raw_rgb"):
        if a is not False:
            return f"perception_mode={pm_s} contradicts allow_sim_oracle={a!r}"
    else:
        return f"unknown perception_mode={pm!r}"
    if expected_requested_perception_mode is not None:
        cond = str(rec.get("condition", "A2_skydive_rua_full"))
        exp_pm = expected_episode_perception_mode(cond, expected_requested_perception_mode)
        exp_oracle = str(expected_requested_perception_mode).strip().lower() == "oracle_sim"
        if pm_s != exp_pm:
            return f"perception_mode={pm_s!r} != manifest expected {exp_pm!r} for condition={cond!r}"
        if a is not exp_oracle:
            return f"allow_sim_oracle={a!r} != manifest expected {exp_oracle!r}"
    return None


def canonical_episode_path(ep_root: Path, key: Tuple[str, str, int, int]) -> Path:
    """Single canonical pathname for a scheduled (condition, suite, task_id, init_state_id) key."""
    cond, sname, tid, init_id = key
    return ep_root / str(cond) / f"{sname}__task{int(tid):02d}__init{int(init_id):02d}.json"


def find_unexpected_episode_files(
    ep_root: Path, expected_keys: Sequence[Tuple[str, str, int, int]]
) -> List[str]:
    """Return relative POSIX paths of any non-hidden .json files under ep_root outside canonical scheduled paths."""
    if not ep_root.exists():
        return []
    expected_paths = {canonical_episode_path(ep_root, k).resolve() for k in expected_keys}
    unexpected: List[str] = []
    for p in sorted(ep_root.rglob("*.json")):
        if p.name.startswith("."):
            continue
        if p.resolve() not in expected_paths:
            try:
                rel = p.relative_to(ep_root).as_posix()
            except ValueError:
                rel = p.name
            unexpected.append(rel)
    return unexpected


def load_canonical_records_checked(
    ep_root: Path, expected_keys: Sequence[Tuple[str, str, int, int]]
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """Load each scheduled key ONLY from its single canonical pathname (#573 B2).

    Non-canonical / subdir JSON files under ep_root are never loaded as scheduled records;
    they are returned in `unexpected` so reconciliation & finalization fail closed.
    """
    _validate_unique_schedule(expected_keys)
    records: List[Dict[str, Any]] = []
    unreadable: List[str] = []
    unexpected = find_unexpected_episode_files(ep_root, expected_keys)
    if not ep_root.exists():
        return records, unreadable, unexpected
    for key in expected_keys:
        ep_file = canonical_episode_path(ep_root, key)
        if not ep_file.exists():
            continue
        try:
            d = json.loads(ep_file.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                raise ValueError("record is not a JSON object")
            rec_k = _record_key(d)
            if rec_k != tuple(key):
                raise ValueError(f"canonical path key mismatch: record={rec_k} != expected={tuple(key)}")
            records.append(d)
        except Exception as exc:
            try:
                rel = ep_file.relative_to(ep_root).as_posix()
            except ValueError:
                rel = ep_file.name
            unreadable.append(f"{rel}: {type(exc).__name__}")
    return records, unreadable, unexpected


@contextlib.contextmanager
def _coordinator_lock(out_dir: Path):
    """Exclusive non-blocking lock on out_dir/.coordinator.lock across coordinator/recompute lifecycle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".coordinator.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            pass
        except BlockingIOError as exc:
            raise RuntimeError(f"Another eval_libero coordinator already holds lock: {lock_path}") from exc
        os.ftruncate(fd, 0)
        os.write(fd, (str(os.getpid()) + chr(10)).encode("utf-8"))
        yield lock_path
    finally:
        try:
            try:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
            except ImportError:
                pass
        finally:
            os.close(fd)


def reconcile_with_manifest(
    all_recs: List[Dict[str, Any]],
    unreadable: Sequence[str],
    expected_keys: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
    worker_rcs: Optional[Dict[int, int]] = None,
    expected_perception_mode: Optional[str] = None,
    unexpected_files: Sequence[str] = (),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Return (valid_records, failure_placeholders, integrity) against the scheduled manifest.

    Failure placeholders (counted as failures in the CR denominator, excluded from timing stats) cover:
    missing episodes, infrastructure-exception episodes, config/code-mismatched, duplicate and malformed records.
    """
    _validate_unique_schedule(expected_keys)
    expected = set(expected_keys)
    by_key: Dict[Tuple[str, str, int, int], List[Dict[str, Any]]] = {}
    mismatched: List[str] = []
    foreign: List[str] = [f"unexpected_file:{u}" for u in (unexpected_files or ())]
    malformed: List[str] = []
    for r in all_recs:
        try:
            key = _record_key(r)
        except Exception:
            foreign.append("<unparseable key>")
            continue
        label = "%s/%s/t%d/i%d" % key
        if key not in expected:
            foreign.append(label)
            continue
        by_key.setdefault(key, []).append(r)

    valid: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    errored: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    duplicates: List[str] = []
    for key, items in by_key.items():
        label = "%s/%s/t%d/i%d" % key
        if len(items) > 1:
            duplicates.append(label)
            continue
        r = items[0]
        if r.get("config_hash") != cfg_fp or r.get("code_revision") != code_rev:
            mismatched.append(label)
            continue
        if not (isinstance(r.get("env_success"), bool) and isinstance(r.get("strict_finish_success"), bool)):
            malformed.append(label)
            continue
        if _validate_oracle_provenance(r, expected_requested_perception_mode=expected_perception_mode) is not None:
            malformed.append(label)
            continue
        if str(r.get("finish_status", "")) == "exception":
            errored[key] = r
            continue
        valid[key] = r

    bad_keys = set(expected) - set(valid.keys())
    placeholders: List[Dict[str, Any]] = []
    for k in sorted(bad_keys):
        ph = {
            "_missing_placeholder": True,
            "condition": k[0],
            "suite": k[1],
            "task_id": k[2],
            "init_state_id": k[3],
            "env_success": False,
            "strict_finish_success": False,
            "finish_status": "missing_or_crashed",
        }
        if k in errored:
            ph["_errored"] = True
            ph["finish_status"] = "exception"
            ph["finish_reason"] = str(errored[k].get("finish_reason", ""))[:200]
        placeholders.append(ph)
    n_errored = sum(1 for p in placeholders if p.get("_errored"))
    n_missing = len([k for k in bad_keys if k not in by_key])
    bad_rc = {int(w): int(rc) for w, rc in (worker_rcs or {}).items() if int(rc) != 0}
    integrity = {
        "ok": not (len(bad_keys) or list(unreadable) or mismatched or foreign or duplicates or malformed or bad_rc),
        "scheduled_episodes": len(expected),
        "completed_episodes": len(valid),
        "n_failure_placeholders": len(placeholders),
        "n_errored_episodes": n_errored,
        "n_missing": n_missing,
        "failure_placeholders_first": ["%s/%s/t%d/i%d" % (p["condition"], p["suite"], p["task_id"], p["init_state_id"])
                                       for p in placeholders[:25]],
        "unreadable_records": list(unreadable)[:25],
        "config_or_code_mismatched_records": mismatched[:25],
        "duplicate_records": duplicates[:25],
        "malformed_outcome_records": malformed[:25],
        "foreign_records_not_in_manifest": foreign[:25],
        "worker_nonzero_exit": bad_rc,
        "config_hash": cfg_fp,
        "code_revision": code_rev,
    }
    return list(valid.values()), placeholders, integrity


def _validate_unique_schedule(expected_keys: Sequence[Tuple[str, str, int, int]]) -> None:
    """B3 (#474): reject duplicate scheduled (condition, suite, task_id, init_state_id) keys."""
    seen = set()
    dups = []
    for k in expected_keys:
        if k in seen:
            dups.append("%s/%s/t%d/i%d" % k)
        else:
            seen.add(k)
    if dups:
        raise ValueError(
            "Duplicate scheduled episode key(s) in manifest (%d): %s" % (len(dups), dups[:10])
        )


def _prepare_or_validate_manifest(
    out_dir: Path,
    ep_root: Path,
    expected_keys: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
    cfg_fields: Dict[str, Any],
    resume: bool,
) -> None:
    """B3 (#474): on --resume validate existing run_manifest.json BEFORE writing anything;
    on fresh run clear stale scheduled episode JSONs and write a fresh run_manifest.json."""
    _validate_unique_schedule(expected_keys)
    expected_list = [tuple(k) for k in expected_keys]
    if resume:
        existing = load_run_manifest(out_dir)
        if existing is None:
            raise SystemExit(
                "[eval_libero] REFUSING --resume: no valid run_manifest.json in %s; "
                "cannot verify schedule/config/code compatibility." % out_dir
            )
        if (
            existing.get("scheduled") != expected_list
            or existing.get("config_hash") != cfg_fp
            or existing.get("code_revision") != code_rev
        ):
            raise SystemExit(
                "[eval_libero] REFUSING --resume: existing run_manifest.json in %s does not match "
                "current schedule, effective config, or code revision. Use a clean --output-dir." % out_dir
            )
        return
    # Fresh run (not --resume): remove stale scheduled episode files so crashed episodes cannot inherit old files
    for cond, sname, tid, init_id in expected_list:
        stale = ep_root / cond / f"{sname}__task{tid:02d}__init{init_id:02d}.json"
        if stale.exists():
            stale.unlink()
    stale_fin = out_dir / "run_finalization.json"
    if stale_fin.exists():
        stale_fin.unlink()
    write_run_manifest(out_dir, expected_list, cfg_fp, code_rev, cfg_fields)


def write_run_manifest(
    out_dir: Path, expected_keys: Sequence[Tuple[str, str, int, int]], cfg_fp: str, code_rev: str, cfg_fields: Dict[str, Any]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / ".run_manifest.json.tmp"
    tmp.write_text(
        json.dumps(
            {"scheduled": [list(k) for k in expected_keys], "config_hash": cfg_fp, "code_revision": code_rev,
             "config_fields": cfg_fields},
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(out_dir / "run_manifest.json")


def load_run_manifest(out_dir: Path) -> Optional[Dict[str, Any]]:
    p = out_dir / "run_manifest.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        d["scheduled"] = [(str(c), str(s), int(t), int(i)) for c, s, t, i in d["scheduled"]]
        return d
    except Exception:
        return None


def compute_manifest_sha256(
    scheduled: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
    cfg_fields: Dict[str, Any],
) -> str:
    import hashlib

    payload = {
        "scheduled": [list(k) for k in scheduled],
        "config_hash": str(cfg_fp),
        "code_revision": str(code_rev),
        "config_fields": cfg_fields,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def compute_episode_file_digests(
    ep_root: Path, expected_keys: Sequence[Tuple[str, str, int, int]]
) -> Dict[str, Optional[str]]:
    import hashlib

    digests: Dict[str, Optional[str]] = {}
    for cond, sname, tid, init_id in expected_keys:
        k_str = f"{cond}/{sname}/t{tid}/i{init_id}"
        ep_file = canonical_episode_path(ep_root, (cond, sname, tid, init_id))
        if ep_file.exists():
            digests[k_str] = hashlib.sha256(ep_file.read_bytes()).hexdigest()
        else:
            digests[k_str] = None
    return digests


def write_run_finalization(
    out_dir: Path,
    ep_root: Path,
    *,
    expected_keys: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
    manifest_sha256: str,
    worker_rcs: Dict[int, int],
    integrity: Dict[str, Any],
    prior_attempts: Optional[List[Dict[str, Any]]] = None,
    in_progress: bool = False,
) -> Dict[str, Any]:
    import hashlib

    ep_digests = compute_episode_file_digests(ep_root, expected_keys)
    attempts = list(prior_attempts or [])
    attempts.append({"worker_rcs": {str(k): int(v) for k, v in sorted(worker_rcs.items())}})
    body = {
        "config_hash": str(cfg_fp),
        "code_revision": str(code_rev),
        "manifest_sha256": str(manifest_sha256),
        "worker_rcs": {str(k): int(v) for k, v in sorted(worker_rcs.items())},
        "attempts": attempts,
        "in_progress": bool(in_progress),
        "integrity_ok": bool(integrity.get("ok")) and (not bool(in_progress)),
        "scheduled_episodes": int(integrity.get("scheduled_episodes", len(expected_keys))),
        "completed_episodes": int(integrity.get("completed_episodes", 0)),
        "n_failure_placeholders": int(integrity.get("n_failure_placeholders", 0)),
        "n_errored_episodes": int(integrity.get("n_errored_episodes", 0)),
        "n_missing": int(integrity.get("n_missing", 0)),
        "n_unreadable": len(integrity.get("unreadable_records") or []),
        "n_mismatched": len(integrity.get("config_or_code_mismatched_records") or []),
        "n_duplicates": len(integrity.get("duplicate_records") or []),
        "n_malformed": len(integrity.get("malformed_outcome_records") or []),
        "n_foreign": len(integrity.get("foreign_records_not_in_manifest") or []),
        "episode_digests": ep_digests,
    }
    fin_sha = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    rec = dict(body)
    rec["finalization_sha256"] = fin_sha
    tmp = out_dir / ".run_finalization.json.tmp"
    tmp.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out_dir / "run_finalization.json")
    return rec


def load_verified_run_finalization(
    out_dir: Path,
    ep_root: Path,
    *,
    expected_keys: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
    manifest_sha256: str,
    require_exists: bool = False,
) -> Optional[Dict[str, Any]]:
    import hashlib

    p = out_dir / "run_finalization.json"
    if not p.exists():
        if require_exists:
            raise FileNotFoundError(f"Missing required run_finalization.json in {out_dir}")
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("run_finalization.json is not a JSON object")
    claimed = raw.get("finalization_sha256")
    body = {k: v for k, v in raw.items() if k != "finalization_sha256"}
    recomputed = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    if claimed != recomputed:
        raise ValueError("run_finalization.json tamper detected: finalization_sha256 mismatch")
    if (
        raw.get("config_hash") != str(cfg_fp)
        or raw.get("code_revision") != str(code_rev)
        or raw.get("manifest_sha256") != str(manifest_sha256)
    ):
        raise ValueError("run_finalization.json manifest hash mismatch")
    cur_digests = compute_episode_file_digests(ep_root, expected_keys)
    saved_digests = raw.get("episode_digests")
    if not isinstance(saved_digests, dict) or set(saved_digests.keys()) != set(cur_digests.keys()):
        raise ValueError("run_finalization.json episode_digests key set mismatch")
    for k_str, cur_d in cur_digests.items():
        saved_d = saved_digests.get(k_str)
        if saved_d is not None and cur_d != saved_d:
            raise ValueError(f"Previously finalized episode tampered or missing: {k_str}")
        if saved_d is None and cur_d is not None:
            raise ValueError(f"Unexplained episode file on disk for previously unfinalized (None) key: {k_str}")
    unexpected = find_unexpected_episode_files(ep_root, expected_keys)
    if unexpected:
        raise ValueError(f"Unexpected non-canonical episode file(s) under {ep_root}: {unexpected[:5]}")
    return raw


def _assert_integrity_matches_finalization(
    integrity: Dict[str, Any], fin: Dict[str, Any], *, require_not_in_progress: bool = False
) -> None:
    """Assert recomputed integrity & eligibility match run_finalization.json verbatim BEFORE writing summary/report."""
    if require_not_in_progress and bool(fin.get("in_progress", False)):
        raise ValueError("run_finalization.json is marked in_progress (unfinalized/crashed run)")
    checks = [
        ("integrity_ok", bool(integrity.get("ok")), bool(fin.get("integrity_ok"))),
        ("scheduled_episodes", int(integrity.get("scheduled_episodes", 0)), int(fin.get("scheduled_episodes", -1))),
        ("completed_episodes", int(integrity.get("completed_episodes", 0)), int(fin.get("completed_episodes", -1))),
    ]
    optional_int_fields = [
        ("n_failure_placeholders", int(integrity.get("n_failure_placeholders", 0))),
        ("n_errored_episodes", int(integrity.get("n_errored_episodes", 0))),
        ("n_missing", int(integrity.get("n_missing", 0))),
        ("n_unreadable", len(integrity.get("unreadable_records") or [])),
        ("n_mismatched", len(integrity.get("config_or_code_mismatched_records") or [])),
        ("n_duplicates", len(integrity.get("duplicate_records") or [])),
        ("n_malformed", len(integrity.get("malformed_outcome_records") or [])),
        ("n_foreign", len(integrity.get("foreign_records_not_in_manifest") or [])),
    ]
    for fld, cur_val in optional_int_fields:
        if fld in fin:
            checks.append((fld, cur_val, int(fin[fld])))
    mismatches = [f"{name}: recomputed={cur!r} != finalized={exp!r}" for name, cur, exp in checks if cur != exp]
    if mismatches:
        raise ValueError("Recomputed integrity mismatch against run_finalization.json: " + "; ".join(mismatches))


def _verify_worker_against_manifest(
    out_dir: Path,
    explicit_jobs: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
) -> Dict[str, Any]:
    """Workers launched via --worker-job-file MUST bind to coordinator run_manifest.json (#613 B1)."""
    manifest = load_run_manifest(out_dir)
    if manifest is None:
        raise FileNotFoundError(
            f"[eval_libero:worker] REFUSING to run: missing valid run_manifest.json in {out_dir}"
        )
    if manifest.get("config_hash") != str(cfg_fp) or manifest.get("code_revision") != str(code_rev):
        raise ValueError(
            f"[eval_libero:worker] REFUSING to run: manifest hash mismatch "
            f"(manifest cfg={manifest.get('config_hash')} rev={manifest.get('code_revision')} "
            f"vs worker cfg={cfg_fp} rev={code_rev})"
        )
    scheduled_set = set(manifest.get("scheduled") or [])
    invalid_jobs = [k for k in explicit_jobs if tuple(k) not in scheduled_set]
    if invalid_jobs:
        raise ValueError(
            f"[eval_libero:worker] REFUSING to run: {len(invalid_jobs)} job(s) not in coordinator manifest: {invalid_jobs[:5]}"
        )
    return manifest


def _claim_trial_slot(out_dir: Path, key: Tuple[str, str, int, int]) -> Path:
    """Atomically claim exclusive ownership of a trial key via O_CREAT|O_EXCL (#613 B1)."""
    cond, sname, tid, init_id = key
    claims_dir = out_dir / ".claims"
    claims_dir.mkdir(parents=True, exist_ok=True)
    claim_path = claims_dir / f"{cond}__{sname}__task{int(tid):02d}__init{int(init_id):02d}.claim"
    fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        os.write(fd, (str(os.getpid()) + chr(10)).encode("utf-8"))
    finally:
        os.close(fd)
    return claim_path


def _write_episode_once(ep_file: Path, payload_text: str) -> None:
    """Atomic write-once commit for canonical episode JSON; refuses to overwrite existing files (#613 B1)."""
    ep_file.parent.mkdir(parents=True, exist_ok=True)
    if ep_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing canonical episode record: {ep_file}")
    tmp_ep = ep_file.with_name(f".{ep_file.name}.{os.getpid()}.tmp")
    tmp_ep.write_text(payload_text, encoding="utf-8")
    try:
        os.link(str(tmp_ep), str(ep_file))
    except OSError:
        if ep_file.exists():
            tmp_ep.unlink(missing_ok=True)
            raise FileExistsError(f"Refusing to overwrite existing canonical episode record: {ep_file}")
        fd = os.open(str(ep_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            os.write(fd, payload_text.encode("utf-8"))
        finally:
            os.close(fd)
    finally:
        if tmp_ep.exists():
            tmp_ep.unlink()


def _verify_resume_state(
    out_dir: Path,
    ep_root: Path,
    *,
    expected_keys: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
    manifest_sha256: str,
) -> Optional[Dict[str, Any]]:
    """Shared --resume verification for BOTH single-process and multi-process paths (#573 B1)."""
    prior_fin = load_verified_run_finalization(
        out_dir,
        ep_root,
        expected_keys=expected_keys,
        cfg_fp=cfg_fp,
        code_rev=code_rev,
        manifest_sha256=manifest_sha256,
        require_exists=False,
    )
    if prior_fin is None:
        existing_jsons = [p for p in ep_root.rglob("*.json") if not p.name.startswith(".")] if ep_root.exists() else []
        if existing_jsons:
            raise FileNotFoundError(
                f"REFUSING --resume: {len(existing_jsons)} episode file(s) exist in {ep_root} "
                f"without a verified run_finalization.json"
            )
    return prior_fin


def _reconcile_only(
    ep_root: Path,
    *,
    run_meta: Dict[str, Any],
    expected_keys: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
    worker_rcs: Optional[Dict[int, int]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    all_recs, unreadable, unexpected = load_canonical_records_checked(ep_root, expected_keys)
    exp_pm = (run_meta or {}).get("perception_mode")
    valid, placeholders, integrity = reconcile_with_manifest(
        all_recs,
        unreadable,
        expected_keys,
        cfg_fp,
        code_rev,
        worker_rcs,
        expected_perception_mode=str(exp_pm) if exp_pm else None,
        unexpected_files=unexpected,
    )
    meta = dict(run_meta or {})
    meta["integrity"] = integrity
    meta["config_hash"] = cfg_fp
    meta["code_revision"] = code_rev
    meta["scheduled_episodes"] = len(expected_keys)
    return valid, placeholders, integrity, meta


def _reconciled_write(
    out_dir: Path,
    ep_root: Path,
    *,
    run_meta: Dict[str, Any],
    sys_start: Optional[Dict[str, Any]],
    sys_end: Optional[Dict[str, Any]],
    expected_keys: Sequence[Tuple[str, str, int, int]],
    cfg_fp: str,
    code_rev: str,
    worker_rcs: Optional[Dict[int, int]],
    final: bool,
    verify_against_finalization: Optional[Dict[str, Any]] = None,
    require_not_in_progress: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    valid, placeholders, integrity, meta = _reconcile_only(
        ep_root,
        run_meta=run_meta,
        expected_keys=expected_keys,
        cfg_fp=cfg_fp,
        code_rev=code_rev,
        worker_rcs=worker_rcs,
    )
    if verify_against_finalization is not None:
        _assert_integrity_matches_finalization(
            integrity, verify_against_finalization, require_not_in_progress=require_not_in_progress
        )
    recs_out = valid + (placeholders if final else [])
    summary = None
    if recs_out:
        summary = write_summary_and_report(
            out_dir, recs_out, run_meta=meta, sys_start=sys_start, sys_end=sys_end, partial=not final
        )
    return summary, valid, integrity


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate episode records; failure placeholders (missing / errored / invalid) count as failures
    in the CR denominator (overall, per-suite, AND per-task) while excluded from latency / token statistics."""
    placeholders = [r for r in records if r.get("_missing_placeholder")]
    real = [r for r in records if not r.get("_missing_placeholder")]
    n_real, n_missing = len(real), len(placeholders)
    n_errored = sum(1 for p in placeholders if p.get("_errored"))
    n_sched = n_real + n_missing
    miss_by_suite: Dict[str, int] = defaultdict(int)
    miss_by_task: Dict[Tuple[str, int], int] = defaultdict(int)
    for p in placeholders:
        sn = str(p.get("suite", ""))
        tid = int(p.get("task_id", -1))
        miss_by_suite[sn] += 1
        miss_by_task[(sn, tid)] += 1

    def _task_sort_key(item: Dict[str, Any]) -> Tuple[int, str, int]:
        sn = str(item.get("suite", ""))
        return (SUITE_ORDER.index(sn) if sn in SUITE_ORDER else 99, sn, int(item.get("task_id", -1)))

    if n_real == 0:
        if not n_missing:
            return {"n_episodes": 0}
        dummy = {
            "condition": str(placeholders[0].get("condition", "")), "suite": str(placeholders[0].get("suite", "")),
            "task_id": 0, "init_state_id": 0, "env_success": False, "strict_finish_success": False,
            "total_turns": 0, "total_wall_s": 0.0, "turns": [],
        }
        base = _aggregate_real_records([dummy])
        base["n_episodes"] = n_missing
        base["env_success_count"] = 0
        base["env_success_rate"] = 0.0
        if "strict_finish_success_count" in base:
            base["strict_finish_success_count"] = 0
        if "strict_finish_success_rate" in base:
            base["strict_finish_success_rate"] = 0.0
        base["per_task"] = sorted(
            [
                {
                    "suite": sn, "task_id": tid, "task_instruction": "", "n_trials": m,
                    "env_success_count": 0, "env_success_rate": 0.0,
                    "strict_finish_success_count": 0, "strict_finish_success_rate": 0.0,
                    "avg_turns": 0.0, "avg_wall_s": 0.0, "avg_visible_pause_ms": 0.0, "avg_vlm_wall_ms": 0.0,
                    "high_tier_turns": 0, "watchdog_events": 0, "preview_rejections": 0,
                    "failure_summaries": ["missing_or_crashed"] * m,
                    "missing_or_crashed_episodes": m,
                }
                for (sn, tid), m in miss_by_task.items()
            ],
            key=_task_sort_key,
        )
        base["per_suite"] = [
            {"suite": suite, "n_episodes": m, "env_success_count": 0, "env_success_rate": 0.0,
             "avg_turns": 0.0, "avg_wall_s": 0.0, "avg_success_wall_s": 0.0,
             "avg_visible_pause_ms": 0.0, "avg_vlm_wall_ms": 0.0, "missing_or_crashed_episodes": m}
            for suite, m in sorted(miss_by_suite.items())
        ]
        base["scheduled_episodes"] = n_sched
        base["completed_episodes"] = 0
        base["missing_or_crashed_episodes"] = n_missing
        base["errored_episodes"] = n_errored
        return base
    base = _aggregate_real_records(real)
    base["scheduled_episodes"] = n_sched
    base["completed_episodes"] = n_real
    base["missing_or_crashed_episodes"] = n_missing
    base["errored_episodes"] = n_errored
    if n_missing:
        succ = int(base.get("env_success_count", 0))
        strict = int(base.get("strict_finish_success_count", 0))
        base["n_episodes"] = n_sched
        base["env_success_rate"] = round(succ / n_sched, 4)
        if "strict_finish_success_rate" in base:
            base["strict_finish_success_rate"] = round(strict / n_sched, 4)
        seen = set()
        for ps in base.get("per_suite", []):
            seen.add(ps["suite"])
            m = miss_by_suite.get(ps["suite"], 0)
            if m:
                n = int(ps["n_episodes"]) + m
                ps["n_episodes"] = n
                ps["env_success_rate"] = round(int(ps["env_success_count"]) / n, 4)
                ps["missing_or_crashed_episodes"] = m
        for suite, m in miss_by_suite.items():
            if suite not in seen:
                base.setdefault("per_suite", []).append({
                    "suite": suite, "n_episodes": m, "env_success_count": 0, "env_success_rate": 0.0,
                    "avg_turns": 0.0, "avg_wall_s": 0.0, "avg_success_wall_s": 0.0,
                    "avg_visible_pause_ms": 0.0, "avg_vlm_wall_ms": 0.0,
                    "missing_or_crashed_episodes": m,
                })
        seen_tasks = set()
        for pt in base.get("per_task", []):
            tk = (str(pt["suite"]), int(pt["task_id"]))
            seen_tasks.add(tk)
            m = miss_by_task.get(tk, 0)
            if m:
                nt = int(pt["n_trials"]) + m
                pt["n_trials"] = nt
                pt["env_success_rate"] = round(int(pt["env_success_count"]) / nt, 4)
                pt["strict_finish_success_rate"] = round(int(pt.get("strict_finish_success_count", 0)) / nt, 4)
                pt["missing_or_crashed_episodes"] = m
                pt.setdefault("failure_summaries", []).extend(["missing_or_crashed"] * m)
        for (sn, tid), m in miss_by_task.items():
            if (sn, tid) not in seen_tasks:
                base.setdefault("per_task", []).append({
                    "suite": sn, "task_id": tid, "task_instruction": "", "n_trials": m,
                    "env_success_count": 0, "env_success_rate": 0.0,
                    "strict_finish_success_count": 0, "strict_finish_success_rate": 0.0,
                    "avg_turns": 0.0, "avg_wall_s": 0.0, "avg_visible_pause_ms": 0.0, "avg_vlm_wall_ms": 0.0,
                    "high_tier_turns": 0, "watchdog_events": 0, "preview_rejections": 0,
                    "failure_summaries": ["missing_or_crashed"] * m,
                    "missing_or_crashed_episodes": m,
                })
        base["per_task"] = sorted(base.get("per_task", []), key=_task_sort_key)
    return base


def _aggregate_real_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate metrics across a list of episode record dicts."""
    n = len(records)
    if n == 0:
        return {"n_episodes": 0}

    env_succ = sum(1 for r in records if r.get("env_success"))
    strict_succ = sum(1 for r in records if r.get("strict_finish_success"))
    succ_records = [r for r in records if r.get("env_success")]

    all_turns: List[Dict[str, Any]] = []
    for r in records:
        all_turns.extend(r.get("turns") or [])

    perc_ms = [float(t.get("perception_ms") or 0.0) for t in all_turns if float(t.get("perception_ms") or 0.0) > 0]
    prev_ms = [float(t.get("preview_ms") or 0.0) for t in all_turns if float(t.get("preview_ms") or 0.0) > 0]
    vlm_ms = [float(t.get("vlm_wall_ms") or 0.0) for t in all_turns if float(t.get("vlm_wall_ms") or 0.0) > 0]
    ttft_ms = [float(t.get("vlm_ttft_ms") or 0.0) for t in all_turns if float(t.get("vlm_ttft_ms") or 0.0) > 0]
    ttfa_ms = [float(t.get("ttfa_ms") or 0.0) for t in all_turns if t.get("ttfa_ms") is not None and float(t.get("ttfa_ms") or 0.0) > 0]
    stream_hidden_all_ms = [float(t.get("streaming_decode_hidden_ms") or 0.0) for t in all_turns]
    stream_hidden_used_ms = [
        float(t.get("streaming_decode_hidden_ms") or 0.0)
        for t in all_turns
        if t.get("streaming_liftoff_used") or float(t.get("streaming_decode_hidden_ms") or 0.0) > 0
    ]
    stream_liftoff_turns = sum(int(r.get("streaming_liftoff_turns") or 0) for r in records)
    stream_abort_count = sum(int(r.get("stream_abort_count") or 0) for r in records)
    midflight_hotswaps = sum(int(r.get("total_midflight_hotswaps") or 0) for r in records)
    ep_stream_hidden_ms = [float(r.get("total_streaming_decode_hidden_ms") or 0.0) for r in records]
    # v5.0 3-Clock Async telemetry
    fast_hz_vals = [float(r.get("fast_hz_avg") or 0.0) for r in records if float(r.get("fast_hz_avg") or 0.0) > 0]
    med_hz_vals = [float(r.get("medium_hz_avg") or 0.0) for r in records if float(r.get("medium_hz_avg") or 0.0) > 0]
    inter_turn_pause_vals = [float(r.get("inter_turn_pause_ms_total") or 0.0) for r in records]
    min_turn_speed_vals = [float(r.get("min_turn_speed_mps") or 0.0) for r in records if float(r.get("min_turn_speed_mps") or 0.0) > 0]
    async_3clock_eps = sum(1 for r in records if r.get("async_3clock_mode"))
    queue_revs_total = sum(int(r.get("queue_revisions") or 0) for r in records)
    roi_updates_total = sum(int(r.get("roi_anchor_updates") or 0) for r in records)
    commit_guards_total = sum(int(r.get("commit_guard_activations") or 0) for r in records)
    http_protos = sorted({str(r.get("vlm_http_protocol", "")) for r in records if r.get("vlm_http_protocol")})
    ep_exec_s = [
        sum(float(t.get("exec_wall_ms") or 0.0) for t in (r.get("turns") or [])) / 1000.0
        for r in records
    ]
    ep_vlm_s = [
        sum(float(t.get("visible_pause_ms", 0.0)) for t in (r.get("turns") or [])) / 1000.0
        for r in records
    ]
    vis_ms = [
        float(t.get("visible_pause_ms", 0.0))
        for t in all_turns
        if float(t.get("vlm_wall_ms", 0.0)) > 0 or float(t.get("visible_pause_ms", 0.0)) > 0
    ]
    hidden_all_ms = [float(t.get("lookahead_hidden_ms", 0.0)) for t in all_turns]
    hidden_used_ms = [
        float(t.get("lookahead_hidden_ms", 0.0))
        for t in all_turns
        if t.get("lookahead_used") or float(t.get("lookahead_hidden_ms", 0.0)) > 0
    ]

    total_prompt = sum(int(r.get("total_prompt_tokens", 0)) for r in records)
    total_cached = sum(int(r.get("total_cached_tokens", 0)) for r in records)
    cache_ratio = (total_cached / total_prompt) if total_prompt > 0 else 0.0

    # Support 2-tier (low/high) and 3-tier (minimal|none / low / high) routing telemetry directly from turns
    min_turns = sum(1 for t in all_turns if str(t.get("reasoning_effort", "")).lower() in ("minimal", "none"))
    low_turns = sum(1 for t in all_turns if str(t.get("reasoning_effort", "")).lower() == "low")
    high_turns = sum(1 for t in all_turns if str(t.get("reasoning_effort", "")).lower() == "high")
    if (min_turns + low_turns + high_turns) == 0:
        low_turns = sum(int(r.get("low_tier_turns", 0)) for r in records)
        high_turns = sum(int(r.get("high_tier_turns", 0)) for r in records)
    tot_routed = min_turns + low_turns + high_turns

    prev_rej = sum(int(r.get("preview_rejections", 0)) for r in records)
    wd_empty = sum(int(r.get("watchdog_empty_grasp_count", 0)) for r in records)
    wd_coll = sum(int(r.get("watchdog_collision_count", 0)) for r in records)
    ep_with_wd = sum(
        1 for r in records
        if (int(r.get("watchdog_empty_grasp_count", 0)) + int(r.get("watchdog_collision_count", 0))) > 0
    )
    ep_recov_wd = sum(
        1 for r in records
        if r.get("env_success")
        and (int(r.get("watchdog_empty_grasp_count", 0)) + int(r.get("watchdog_collision_count", 0))) > 0
    )

    la_trig = sum(int(r.get("lookahead_triggers", 0)) for r in records)
    la_hits = sum(int(r.get("lookahead_hits", 0)) for r in records)
    la_cancels = sum(int(r.get("lookahead_cancels", 0)) for r in records)

    # Per-suite summary
    by_suite: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_suite[str(r.get("suite", ""))].append(r)

    ordered_suites = [s for s in SUITE_ORDER if s in by_suite]
    for s in sorted(by_suite.keys()):
        if s not in ordered_suites:
            ordered_suites.append(s)

    per_suite = []
    for sname in ordered_suites:
        items = by_suite[sname]
        s_env = sum(1 for x in items if x.get("env_success"))
        s_succ_items = [x for x in items if x.get("env_success")]
        per_suite.append({
            "suite": sname,
            "n_episodes": len(items),
            "env_success_count": s_env,
            "env_success_rate": round(s_env / len(items), 4),
            "avg_turns": round(_mean([float(x.get("total_turns", 0)) for x in items]), 2),
            "avg_wall_s": round(_mean([float(x.get("total_wall_s", 0.0)) for x in items]), 2),
            "avg_success_wall_s": round(_mean([float(x.get("total_wall_s", 0.0)) for x in s_succ_items]), 2),
            "avg_visible_pause_ms": round(_mean([float(x.get("avg_visible_pause_ms", 0.0)) for x in items]), 1),
            "avg_vlm_wall_ms": round(_mean([float(x.get("avg_vlm_wall_ms", 0.0)) for x in items]), 1),
        })

    # Task-level aggregation
    by_task: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_task[(str(r.get("suite", "")), int(r.get("task_id", -1)))].append(r)

    per_task = []
    for (sname, tid), items in sorted(
        by_task.items(),
        key=lambda kv: (SUITE_ORDER.index(kv[0][0]) if kv[0][0] in SUITE_ORDER else 99, kv[0][0], kv[0][1]),
    ):
        t_env = sum(1 for x in items if x.get("env_success"))
        t_strict = sum(1 for x in items if x.get("strict_finish_success"))
        per_task.append({
            "suite": sname,
            "task_id": tid,
            "task_instruction": items[0].get("task_instruction", ""),
            "n_trials": len(items),
            "env_success_count": t_env,
            "env_success_rate": round(t_env / len(items), 4),
            "strict_finish_success_count": t_strict,
            "strict_finish_success_rate": round(t_strict / len(items), 4),
            "avg_turns": round(_mean([float(x.get("total_turns", 0)) for x in items]), 2),
            "avg_wall_s": round(_mean([float(x.get("total_wall_s", 0.0)) for x in items]), 2),
            "avg_visible_pause_ms": round(_mean([float(x.get("avg_visible_pause_ms", 0.0)) for x in items]), 1),
            "avg_vlm_wall_ms": round(_mean([float(x.get("avg_vlm_wall_ms", 0.0)) for x in items]), 1),
            "high_tier_turns": sum(int(x.get("high_tier_turns", 0)) for x in items),
            "watchdog_events": sum(
                int(x.get("watchdog_empty_grasp_count", 0)) + int(x.get("watchdog_collision_count", 0))
                for x in items
            ),
            "preview_rejections": sum(int(x.get("preview_rejections", 0)) for x in items),
            "failure_summaries": [
                (x.get("diagnosis") or {}).get("summary", "")
                for x in items if not x.get("env_success")
            ],
        })

    return {
        "n_episodes": n,
        "env_success_count": env_succ,
        "env_success_rate": round(env_succ / n, 4),
        "strict_finish_success_count": strict_succ,
        "strict_finish_success_rate": round(strict_succ / n, 4),
        "avg_turns": round(_mean([float(r.get("total_turns", 0)) for r in records]), 2),
        "avg_success_turns": round(_mean([float(r.get("total_turns", 0)) for r in succ_records]), 2),
        "avg_sim_steps": round(_mean([float(r.get("total_sim_steps", 0)) for r in records]), 1),
        "avg_wall_s": round(_mean([float(r.get("total_wall_s", 0.0)) for r in records]), 2),
        "avg_exec_s": round(_mean(ep_exec_s), 2),
        "avg_visible_pause_total_s": round(_mean(ep_vlm_s), 2),
        "avg_success_wall_s": round(_mean([float(r.get("total_wall_s", 0.0)) for r in succ_records]), 2),
        "p50_wall_s": round(_pct([float(r.get("total_wall_s", 0.0)) for r in records], 0.50), 2),
        "latency_ms": {
            "perception_mean": round(_mean(perc_ms), 2),
            "perception_p95": round(_pct(perc_ms, 0.95), 2),
            "preview_mean": round(_mean(prev_ms), 2),
            "preview_p95": round(_pct(prev_ms, 0.95), 2),
            "vlm_wall_mean": round(_mean(vlm_ms), 1),
            "vlm_wall_p50": round(_pct(vlm_ms, 0.50), 1),
            "vlm_wall_p95": round(_pct(vlm_ms, 0.95), 1),
            "vlm_ttft_mean": round(_mean(ttft_ms), 1),
            "vlm_ttft_p50": round(_pct(ttft_ms, 0.50), 1),
            "ttfa_mean": round(_mean(ttfa_ms), 1),
            "ttfa_p50": round(_pct(ttfa_ms, 0.50), 1),
            "streaming_decode_hidden_mean_all_turns": round(_mean(stream_hidden_all_ms), 1),
            "streaming_decode_hidden_mean_when_used": round(_mean(stream_hidden_used_ms), 1),
            "streaming_decode_hidden_per_ep_ms": round(_mean(ep_stream_hidden_ms), 1),
            "lookahead_hidden_mean_all_turns": round(_mean(hidden_all_ms), 1),
            "lookahead_hidden_mean_when_used": round(_mean(hidden_used_ms), 1),
            "visible_pause_mean": round(_mean(vis_ms), 1),
            "visible_pause_p50": round(_pct(vis_ms, 0.50), 1),
            "visible_pause_p95": round(_pct(vis_ms, 0.95), 1),
        },
        "streaming": {
            "liftoff_turns": stream_liftoff_turns,
            "stream_aborts": stream_abort_count,
            "midflight_hotswaps": midflight_hotswaps,
            "decode_hidden_per_ep_ms": round(_mean(ep_stream_hidden_ms), 1),
        },
        "async_3clock": {
            "episodes_async_3clock": async_3clock_eps,
            "fast_hz_mean": round(_mean(fast_hz_vals), 2),
            "medium_hz_mean": round(_mean(med_hz_vals), 2),
            "queue_revisions_total": queue_revs_total,
            "roi_anchor_updates_total": roi_updates_total,
            "commit_guard_activations_total": commit_guards_total,
            "inter_turn_pause_ms_mean": round(_mean(inter_turn_pause_vals), 1),
            "min_turn_speed_mps_mean": round(_mean(min_turn_speed_vals), 4),
            "http_protocols": http_protos,
        },
        "prompt_cache": {
            "total_prompt_tokens": total_prompt,
            "total_cached_tokens": total_cached,
            "hit_ratio": round(cache_ratio, 4),
        },
        "routing": {
            "minimal_tier_turns": min_turns,
            "low_tier_turns": low_turns,
            "high_tier_turns": high_turns,
            "minimal_ratio": round(min_turns / tot_routed, 4) if tot_routed > 0 else 0.0,
            "low_ratio": round(low_turns / tot_routed, 4) if tot_routed > 0 else 0.0,
            "high_ratio": round(high_turns / tot_routed, 4) if tot_routed > 0 else 0.0,
        },
        "safety_and_watchdog": {
            "preview_rejections": prev_rej,
            "watchdog_empty_grasp_count": wd_empty,
            "watchdog_collision_count": wd_coll,
            "episodes_with_watchdog": ep_with_wd,
            "episodes_recovered_after_watchdog": ep_recov_wd,
            "watchdog_recovery_rate": round(ep_recov_wd / ep_with_wd, 4) if ep_with_wd > 0 else None,
        },
        "lookahead": {
            "triggers": la_trig,
            "hits": la_hits,
            "cancels": la_cancels,
            "hit_rate": round(la_hits / la_trig, 4) if la_trig > 0 else 0.0,
        },
        "per_suite": per_suite,
        "per_task": per_task,
    }


def build_summary_and_report(
    output_dir: Path,
    all_records: List[Dict[str, Any]],
    *,
    run_meta: Optional[Dict[str, Any]] = None,
    sys_start: Optional[Dict[str, Any]] = None,
    sys_end: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_records:
        by_cond[str(r.get("condition", "A2_skydive_rua_full"))].append(r)

    ordered_conds = [c for c in DEFAULT_ABLATION_ORDER if c in by_cond]
    for c in sorted(by_cond.keys()):
        if c not in ordered_conds:
            ordered_conds.append(c)

    conditions_summary = {c: aggregate_records(by_cond[c]) for c in ordered_conds}

    matched_ablation: Dict[str, Any] = {}
    if len(ordered_conds) >= 2:
        # B4 (#474): scheduled common keys for CR vs strictly completed (non-placeholder) common keys for timing speedup
        sched_key_sets = [
            {(r["suite"], r["task_id"], r["init_state_id"]) for r in by_cond[c]}
            for c in ordered_conds
        ]
        completed_key_sets = [
            {
                (r["suite"], r["task_id"], r["init_state_id"])
                for r in by_cond[c]
                if not r.get("_missing_placeholder")
            }
            for c in ordered_conds
        ]
        common_keys = set.intersection(*sched_key_sets) if sched_key_sets else set()
        common_completed_keys = set.intersection(*completed_key_sets) if completed_key_sets else set()
        if common_keys:
            matched_ablation["common_episode_count"] = len(common_keys)
            matched_ablation["common_completed_episode_count"] = len(common_completed_keys)
            mc_dict = {
                c: aggregate_records(
                    [r for r in by_cond[c] if (r["suite"], r["task_id"], r["init_state_id"]) in common_keys]
                )
                for c in ordered_conds
            }
            mc_timing = {
                c: aggregate_records(
                    [
                        r for r in by_cond[c]
                        if (not r.get("_missing_placeholder"))
                        and (r["suite"], r["task_id"], r["init_state_id"]) in common_completed_keys
                    ]
                )
                for c in ordered_conds
            } if common_completed_keys else {}
            base_c = ordered_conds[0]
            base_wall = float((mc_timing.get(base_c) or {}).get("avg_wall_s", 0.0))
            base_turns = float((mc_timing.get(base_c) or {}).get("avg_turns", 0.0))
            for c in ordered_conds:
                cw = float((mc_timing.get(c) or {}).get("avg_wall_s", 0.0))
                ct = float((mc_timing.get(c) or {}).get("avg_turns", 0.0))
                mc_dict[c]["matched_completed_avg_wall_s"] = cw
                mc_dict[c]["matched_completed_avg_turns"] = ct
                mc_dict[c]["wall_speedup_vs_base"] = round(base_wall / cw, 2) if (cw > 0 and base_wall > 0) else 0.0
                mc_dict[c]["turn_reduction_vs_base"] = round(base_turns / ct, 2) if (ct > 0 and base_turns > 0) else 0.0
            matched_ablation["baseline_condition"] = base_c
            matched_ablation["conditions"] = mc_dict

    perc_modes = sorted({
        str(r.get("perception_mode") or "missing")
        for r in all_records if not r.get("_missing_placeholder")
    }) or ["missing"]

    summary = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "perception_modes": perc_modes,
        "run_meta": run_meta or {},
        "system_resources": {
            "start": sys_start,
            "end": sys_end,
        },
        "conditions": conditions_summary,
        "matched_ablation": matched_ablation,
        "episodes_index": [
            {
                "condition": r.get("condition"),
                "perception_mode": r.get("perception_mode") or "missing",
                "allow_sim_oracle": r.get("allow_sim_oracle", False),
                "suite": r.get("suite"),
                "task_id": r.get("task_id"),
                "init_state_id": r.get("init_state_id"),
                "task_instruction": r.get("task_instruction"),
                "env_success": r.get("env_success"),
                "strict_finish_success": r.get("strict_finish_success"),
                "total_turns": r.get("total_turns"),
                "total_wall_s": round(float(r.get("total_wall_s", 0.0)), 2),
                "avg_visible_pause_ms": round(float(r.get("avg_visible_pause_ms", 0.0)), 1),
                "avg_vlm_wall_ms": round(float(r.get("avg_vlm_wall_ms", 0.0)), 1),
                "diagnosis": (r.get("diagnosis") or {}).get("summary", ""),
                "file": (
                    os.path.relpath(str(r.get("episode_file", "")), str(output_dir))
                    if r.get("episode_file") and os.path.isabs(str(r.get("episode_file")))
                    else str(r.get("episode_file", ""))
                ),
            }
            for r in all_records
        ],
    }

    md: List[str] = []
    if perc_modes == ["visual_rgbd"]:
        vi = (run_meta or {}).get("vision_identity") or {}
        vmodel = str(vi.get("model") or "unverified_vision_model").strip()
        vmode = str(vi.get("vision_verification_mode") or vi.get("mode") or "unverified").strip()
        mode_tag = f"PURE VISUAL RGB-D + {vmodel} (0% SIM ORACLE; {vmode})"
    else:
        mode_tag = ", ".join(perc_modes)
    loop_tag = str((run_meta or {}).get("loop_mode", "streaming_v4"))
    ver_tag = "v5.0 (3-Clock Async)" if loop_tag == "async_3clock" else "v4 (Streaming)"
    md.append(f"# Skydive-RUA {ver_tag} — LIBERO Benchmark & Ablation Report ({mode_tag})")
    md.append("")
    if (run_meta or {}).get("UNVERIFIED_no_manifest"):
        md.append("> [!WARNING]")
        md.append("> **UNVERIFIED - NO MANIFEST**: Recomputed with `--allow-unverified-recompute` without `run_manifest.json`; missing, deleted, or mismatched trials cannot be verified.")
        md.append("")
    md.append(f"- **Generated (UTC)**: `{summary['generated_utc']}`")
    if run_meta:
        md.append(
            f"- **Perception**: `{mode_tag}` | **Loop Mode**: `{loop_tag}` | **Mode**: `{run_meta.get('mode', '')}` | "
            f"**Model**: `{run_meta.get('model', 'openai/gpt-6.2-astra')}` | "
            f"**GPUs**: `{run_meta.get('gpus', [0])}`"
        )
    md.append("")

    md.append("## 1. Headline Metrics: Completion Rate & Completion Time")
    md.append("")
    md.append(
        "| Condition | Episodes | **Completion Rate** | **Avg Wall Time (All) (s)** | **Avg Completion Time (Successes Only) (s)** | Exec / Pause (s) | Avg VLM Turns | "
        "Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT / **TTFA (ms)** | **Decode Overlap (ms)** | "
        "**Visible Pause (ms)** | Cache Hit | Low/High | Watchdog (Empty/Coll) | Preview Rej |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in ordered_conds:
        s = conditions_summary[c]
        lat = s["latency_ms"]
        pc = s["prompt_cache"]
        rt = s["routing"]
        sw = s["safety_and_watchdog"]
        tier_str = (
            f"{rt['low_ratio']*100:.0f}%/{rt['high_ratio']*100:.0f}% "
            f"({rt['low_tier_turns']}/{rt['high_tier_turns']})"
        )
        ttfa_val = lat.get("ttfa_mean", 0.0)
        dec_hid = lat.get("streaming_decode_hidden_mean_when_used", 0.0)
        dec_ep = lat.get("streaming_decode_hidden_per_ep_ms", 0.0)
        md.append(
            f"| `{c}` | {s['n_episodes']} | "
            f"**{s['env_success_rate']*100:.1f}%** ({s['env_success_count']}/{s['n_episodes']}) | "
            f"**{s['avg_wall_s']:.2f}s** (p50 {s['p50_wall_s']:.1f}s) | "
            f"{s.get('avg_success_wall_s', 0.0):.2f}s | "
            f"{s['avg_exec_s']:.2f}s / {s['avg_visible_pause_total_s']:.2f}s | "
            f"{s['avg_turns']:.2f} | "
            f"{lat['perception_mean']:.1f} | {lat['preview_mean']:.1f} | "
            f"{lat['vlm_wall_mean']:.0f} | {lat['vlm_ttft_mean']:.0f} / **{ttfa_val:.0f}** | "
            f"**{dec_hid:.0f}** ({dec_ep:.0f}/ep) | "
            f"**{lat['visible_pause_mean']:.0f}** (p50 {lat['visible_pause_p50']:.0f}) | "
            f"{pc['hit_ratio']*100:.1f}% | {tier_str} | "
            f"{sw['watchdog_empty_grasp_count']}/{sw['watchdog_collision_count']} | "
            f"{sw['preview_rejections']} |"
        )
    md.append("")
    has_async3 = any((conditions_summary[c].get("async_3clock") or {}).get("episodes_async_3clock", 0) > 0 for c in ordered_conds)
    if has_async3:
        md.append("### 1b. Skydive-RUA v5.0 3-Clock Async Telemetry")
        md.append("")
        md.append("| Condition | Async Eps | Fast Hz | Med ROI Hz | Queue Revs | ROI Updates | Commit Guards | Inter-Turn Pause (ms) | Min Turn Speed (m/s) | HTTP Protocol |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for c in ordered_conds:
            a3 = conditions_summary[c].get("async_3clock") or {}
            md.append(
                f"| `{c}` | {a3.get('episodes_async_3clock', 0)} | {a3.get('fast_hz_mean', 0.0):.1f} | "
                f"{a3.get('medium_hz_mean', 0.0):.1f} | {a3.get('queue_revisions_total', 0)} | "
                f"{a3.get('roi_anchor_updates_total', 0)} | {a3.get('commit_guard_activations_total', 0)} | "
                f"{a3.get('inter_turn_pause_ms_mean', 0.0):.0f} | {a3.get('min_turn_speed_mps_mean', 0.0):.3f} | "
                f"{','.join(a3.get('http_protocols') or []) or 'n/a'} |"
            )
        md.append("")

    md.append("## 2. Per-Suite LIBERO Breakdown (Completion Rate & Completion Time)")
    md.append("")
    for c in ordered_conds:
        s = conditions_summary[c]
        md.append(f"### Condition: `{c}`")
        md.append("")
        md.append(
            "| Suite | Episodes | **Completion Rate** | **Avg Wall Time (All) (s)** | **Avg Completion Time (Successes Only) (s)** | "
            "Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |"
        )
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for ps in s["per_suite"]:
            md.append(
                f"| `{ps['suite']}` | {ps['n_episodes']} | "
                f"**{ps['env_success_rate']*100:.1f}%** ({ps['env_success_count']}/{ps['n_episodes']}) | "
                f"**{ps['avg_wall_s']:.2f}s** | {ps['avg_success_wall_s']:.2f}s | "
                f"{ps['avg_turns']:.2f} | {ps['avg_vlm_wall_ms']:.0f} | {ps['avg_visible_pause_ms']:.0f} |"
            )
        md.append(
            f"| **OVERALL** | **{s['n_episodes']}** | "
            f"**{s['env_success_rate']*100:.1f}% ({s['env_success_count']}/{s['n_episodes']})** | "
            f"**{s['avg_wall_s']:.2f}s** | **{s['avg_success_wall_s']:.2f}s** | "
            f"**{s['avg_turns']:.2f}** | **{s['latency_ms']['vlm_wall_mean']:.0f}** | "
            f"**{s['latency_ms']['visible_pause_mean']:.0f}** |"
        )
        md.append("")

    if matched_ablation.get("common_episode_count", 0) > 0:
        mc = matched_ablation["conditions"]
        base_c = matched_ablation["baseline_condition"]
        timing_n = matched_ablation.get("common_completed_episode_count", 0)
        md.append(
            f"## 3. Controlled Matched Ablation (`N_sched = {matched_ablation['common_episode_count']}` Scheduled, "
            f"`timing_n = {timing_n}` Common Completed, Baseline=`{base_c}`)"
        )
        md.append("")
        md.append(
            "| Condition | **Completion Rate** | **Matched Timing Wall (s)** (`timing_n`) | **Speedup vs Base** | "
            "Matched Timing Turns | **Turn Reduction** | VLM Wall (ms) | **TTFA (ms)** | **Decode Overlap (ms)** | "
            "Visible Pause (ms) | Cache Hit | Watchdog Recoveries |"
        )
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in ordered_conds:
            s = mc[c]
            lat = s["latency_ms"]
            sw = s["safety_and_watchdog"]
            rec_str = f"{sw['episodes_recovered_after_watchdog']}/{sw['episodes_with_watchdog']}"
            mt_wall = float(s.get("matched_completed_avg_wall_s", 0.0))
            mt_turns = float(s.get("matched_completed_avg_turns", 0.0))
            md.append(
                f"| `{c}` | **{s['env_success_rate']*100:.1f}%** ({s['env_success_count']}/{s['n_episodes']}) | "
                f"**{mt_wall:.2f}s** (n={timing_n}) | **{s['wall_speedup_vs_base']:.2f}x** | "
                f"{mt_turns:.2f} | **{s['turn_reduction_vs_base']:.2f}x** | "
                f"{lat['vlm_wall_mean']:.0f} | **{lat.get('ttfa_mean', 0.0):.0f}** | "
                f"**{lat.get('streaming_decode_hidden_per_ep_ms', 0.0):.0f}** | "
                f"**{lat['visible_pause_mean']:.0f}** | {s['prompt_cache']['hit_ratio']*100:.1f}% | {rec_str} |"
            )
        md.append("")

    md.append("## 4. Task-by-Task Breakdown")
    md.append("")
    for c in ordered_conds:
        s = conditions_summary[c]
        md.append(f"### Condition: `{c}` ({s['env_success_count']}/{s['n_episodes']} = {s['env_success_rate']*100:.1f}%)")
        md.append("")
        md.append(
            "| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | "
            "Visible Pause (ms) | High Calls | Watchdog | Failures |"
        )
        md.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
        for t in s["per_task"]:
            fails = "; ".join(x for x in t["failure_summaries"] if x) or "—"
            md.append(
                f"| `{t['suite']}` | {t['task_id']} | {t['task_instruction']} | "
                f"{t['env_success_count']}/{t['n_trials']} ({t['env_success_rate']*100:.0f}%) | "
                f"{t['avg_turns']:.1f} | {t['avg_wall_s']:.1f} | {t['avg_visible_pause_ms']:.0f} | "
                f"{t['high_tier_turns']} | {t['watchdog_events']} | {fails} |"
            )
        md.append("")

    failed_eps = [r for r in all_records if not r.get("env_success")]
    md.append("## 5. Failure Diagnostics")
    md.append("")
    if not failed_eps:
        md.append("No failed episodes! 100% completion across all evaluated runs.")
        md.append("")
    else:
        for r in failed_eps:
            d = r.get("diagnosis") or {}
            md.append(
                f"- **`{r.get('condition')}` | `{r.get('suite')}` task {r.get('task_id')} init {r.get('init_state_id')}`**: "
                f"`{d.get('summary', 'UNKNOWN')}` (turns={r.get('total_turns')}, wall={r.get('total_wall_s', 0):.1f}s, finish=`{r.get('finish_status')}`)"
            )
            for lt in (d.get("last_turns") or []):
                md.append(
                    f"  - Turn {lt.get('turn')} [{lt.get('effort')}]: `{lt.get('tool')}` "
                    f"subgoal=`{lt.get('subgoal')}` -> `{lt.get('receipt')}` "
                    f"(completed={lt.get('completed')}, aborted={lt.get('aborted')}) {lt.get('reason')}"
                )
        md.append("")

    md.append("## 6. System Resource Telemetry & Guard Compliance")
    md.append("")
    for label, snap in (("Start", sys_start), ("End", sys_end)):
        if not snap:
            continue
        gpu_str = (
            f"{snap.get('gpu_count', 1)} GPUs (min util `{snap.get('gpu_min_util_pct', 'N/A')}%`, "
            f"min VRAM `{snap.get('gpu_min_mem_pct', 'N/A')}%`, max VRAM `{snap.get('gpu_max_mem_mib', 'N/A')} MiB`)"
        )
        md.append(
            f"- **{label}** (`{snap.get('timestamp_utc', '')}`): {gpu_str} | "
            f"RAM `{snap.get('ram_used_gib', 'N/A')}/{snap.get('ram_total_gib', 'N/A')} GiB` (`{snap.get('ram_used_pct', 'N/A')}%`) | "
            f"`/dev/shm` `{snap.get('shm_used_mib', 'N/A')} MiB` (`{snap.get('shm_used_pct_cap', 'N/A')}%` of cap) | "
            f"Compliant (<85%): `{snap.get('compliant_ram_shm')}`"
        )
    md.append("")

    return summary, "\n".join(md)


def write_summary_and_report(
    output_dir: Path,
    all_records: List[Dict[str, Any]],
    *,
    run_meta: Optional[Dict[str, Any]] = None,
    sys_start: Optional[Dict[str, Any]] = None,
    sys_end: Optional[Dict[str, Any]] = None,
    partial: bool = False,
) -> Dict[str, Any]:
    meta = dict(run_meta or {})
    if partial:
        meta["partial_in_progress"] = True
    summary, report_md = build_summary_and_report(
        output_dir, all_records, run_meta=meta, sys_start=sys_start, sys_end=sys_end
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    sfx_s, sfx_r = ("summary.partial.json", "report.partial.md") if partial else ("summary.json", "report.md")
    tmp_s = output_dir / ("." + sfx_s + ".tmp")
    tmp_r = output_dir / ("." + sfx_r + ".tmp")
    tmp_s.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_r.write_text(report_md, encoding="utf-8")
    tmp_s.replace(output_dir / sfx_s)
    tmp_r.replace(output_dir / sfx_r)
    if not partial:
        for stale in ("summary.partial.json", "report.partial.md"):
            try:
                (output_dir / stale).unlink()
            except OSError:
                pass
    return summary


def load_all_saved_records_checked(ep_root: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Load episode records; unreadable / non-object files are returned, never silently dropped."""
    records: List[Dict[str, Any]] = []
    unreadable: List[str] = []
    if not ep_root.exists():
        return records, unreadable
    for p in sorted(ep_root.rglob("*.json")):
        if p.name.startswith("."):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                raise ValueError("record is not a JSON object")
            records.append(d)
        except Exception as exc:
            unreadable.append("%s: %s" % (p.name, type(exc).__name__))
    return records, unreadable


def load_all_saved_records(ep_root: Path) -> List[Dict[str, Any]]:
    records, unreadable = load_all_saved_records_checked(ep_root)
    for u in unreadable:
        print("[eval_libero] WARNING: unreadable episode record excluded: %s" % u, file=sys.stderr, flush=True)
    return records


# ---------------------------------------------------------------------------
# Multi-GPU Parallel Subprocess Worker Coordinator (--gpus / --workers)
# ---------------------------------------------------------------------------

def run_parallel_coordinator(
    args: argparse.Namespace,
    conditions: List[str],
    episodes: List[Tuple[str, int, int]],
    gpu_ids: List[int],
) -> Dict[str, Any]:
    """Fan out (condition, suite, task_id, init_state_id) jobs across N GPU-pinned subprocess workers."""
    out_dir = Path(args.output_dir).resolve()
    ep_root = out_dir / "episodes"
    ep_root.mkdir(parents=True, exist_ok=True)

    sys_start = sample_system_resources(gpu_ids)
    check_resource_guard_or_abort(sys_start)

    vision_identity = resolve_vision_identity_for_gpus(
        args.perception_mode,
        gpu_ids,
        args.vision_base_port,
        explicit_url=args.vision_server_url,
        require_active_3d=conditions_require_active_3d(conditions),
        expected_weights_sha256=getattr(args, "expected_vision_weights_sha256", None),
    )
    cfg_fields = effective_config_fields(args, vision_identity=vision_identity)
    cfg_fp = effective_config_fingerprint(args, vision_identity=vision_identity)
    code_rev = compute_code_revision()
    os.environ["SKYDIVE_RUN_CODE_REV"] = code_rev  # pin one revision for every worker of this run
    expected_keys: List[Tuple[str, str, int, int]] = [
        (cond, sname, tid, init_id) for cond in conditions for (sname, tid, init_id) in episodes
    ]
    _prepare_or_validate_manifest(
        out_dir, ep_root, expected_keys, cfg_fp, code_rev, cfg_fields, resume=bool(args.resume)
    )
    manifest_sha = compute_manifest_sha256(expected_keys, cfg_fp, code_rev, cfg_fields)
    prior_fin = None
    if args.resume:
        try:
            prior_fin = _verify_resume_state(
                out_dir,
                ep_root,
                expected_keys=expected_keys,
                cfg_fp=cfg_fp,
                code_rev=code_rev,
                manifest_sha256=manifest_sha,
            )
        except Exception as exc:
            raise SystemExit(f"[eval_libero:parallel] REFUSING --resume: invalid run_finalization.json: {exc}")

    jobs: List[Tuple[str, str, int, int]] = []
    resume_mismatch: List[str] = []
    for cond, sname, tid, init_id in expected_keys:
        ep_file = canonical_episode_path(ep_root, (cond, sname, tid, init_id))
        if args.resume and ep_file.exists():
            try:
                cached = json.loads(ep_file.read_text(encoding="utf-8"))
            except Exception:
                cached = None
            if (
                not isinstance(cached, dict)
                or cached.get("config_hash") != cfg_fp
                or cached.get("code_revision") != code_rev
                or _record_key(cached) != (cond, sname, tid, init_id)
            ):
                resume_mismatch.append(ep_file.name)
            continue
        jobs.append((cond, sname, tid, init_id))
    if resume_mismatch:
        raise SystemExit(
            "[eval_libero:parallel] REFUSING --resume: %d cached episode record(s) were produced under a different "
            "effective config / code revision (model, seed, perception mode, loop mode, flags, or code) or are "
            "unverifiable: %s ... Use a clean --output-dir." % (len(resume_mismatch), resume_mismatch[:5])
        )

    requested_workers = int(args.workers) if int(args.workers) > 0 else len(gpu_ids)
    n_workers = max(1, min(requested_workers, len(jobs) if jobs else 1))
    lp_threads = int(os.environ.get("LP_NUM_THREADS", "8"))

    # All scheduled GPU vision servers were strictly attested by resolve_vision_identity_for_gpus() above (#597 B1).

    run_meta = {
        "mode": args.mode,
        "loop_mode": args.loop_mode,
        "perception_mode": args.perception_mode,
        "allow_sim_oracle": args.perception_mode == "oracle_sim",
        "vision_identity": vision_identity,
        "conditions": conditions,
        "num_planned_episodes_per_condition": len(episodes),
        "gpus": gpu_ids,
        "workers": n_workers,
        "vision_base_port": args.vision_base_port,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "model": args.model,
        "tmux_session": os.environ.get("TMUX_SESSION_NAME", ""),
    }

    print(
        f"[eval_libero:parallel] mode={args.mode} perception={args.perception_mode} "
        f"conditions={conditions} remaining_jobs={len(jobs)} workers={n_workers} "
        f"gpus={gpu_ids} LP_NUM_THREADS={lp_threads} out={out_dir}",
        flush=True,
    )

    if not jobs:
        preserved_rcs = {int(k): int(v) for k, v in (prior_fin.get("worker_rcs") or {}).items()} if prior_fin else {}
        try:
            summary, _valid, integrity = _reconciled_write(
                out_dir,
                ep_root,
                run_meta=run_meta,
                sys_start=sys_start,
                sys_end=sample_system_resources(gpu_ids),
                expected_keys=expected_keys,
                cfg_fp=cfg_fp,
                code_rev=code_rev,
                worker_rcs=preserved_rcs,
                final=True,
                verify_against_finalization=prior_fin,
            )
        except Exception as exc:
            raise SystemExit(f"[eval_libero:parallel] INTEGRITY FAILURE on no-work --resume: {exc}")
        if not integrity["ok"]:
            print("[eval_libero:parallel] INTEGRITY FAILURE: %s" % json.dumps(integrity), flush=True)
            raise SystemExit(2)
        return summary or {}

    shards: List[List[Tuple[str, str, int, int]]] = [[] for _ in range(n_workers)]
    for i, job in enumerate(jobs):
        shards[i % n_workers].append(job)

    log_dir = out_dir / "worker_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def _run_shard(wid: int, shard_jobs: List[Tuple[str, str, int, int]]) -> int:
        gpu_id = gpu_ids[wid % len(gpu_ids)]
        vision_url = f"http://127.0.0.1:{args.vision_base_port + gpu_id}"
        job_file = log_dir / f"shard_{wid}_gpu{gpu_id}.json"
        job_file.write_text(json.dumps(shard_jobs), encoding="utf-8")
        log_file = log_dir / f"worker_{wid}_gpu{gpu_id}.log"
        env = os.environ.copy()
        # Keep EGL device index 0 for MuJoCo/Mesa inside each worker; GPU routing goes to vision_server_url (ports 18900+gpu_id)
        env["CUDA_VISIBLE_DEVICES"] = "0" if args.perception_mode == "visual_rgbd" else str(gpu_id)
        env["MUJOCO_EGL_DEVICE_ID"] = "0"
        env["VISION_SERVER_URL"] = vision_url
        env["LP_NUM_THREADS"] = str(lp_threads)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--mode", args.mode,
            "--loop-mode", args.loop_mode,
            "--perception-mode", args.perception_mode,
            "--vision-server-url", vision_url,
            "--output-dir", str(out_dir),
            "--max-turns", str(args.max_turns),
            "--max-tokens", str(args.max_tokens),
            "--seed", str(args.seed),
            "--model", args.model,
            "--workers", "1",
            "--gpus", str(gpu_id),
            "--worker-job-file", str(job_file),
            "--skip-report-write",
        ]
        if args.resume:
            cmd.append("--resume")
        if args.enable_midflight_hotswap:
            cmd.append("--enable-midflight-hotswap")
        if getattr(args, "enable_rtc_handover", False):
            cmd.append("--enable-rtc-handover")
        if getattr(args, "enable_proprio_stream_feed", False):
            cmd.append("--enable-proprio-stream-feed")
        if getattr(args, "save_videos", False):
            cmd.append("--save-videos")
        cmd.extend(["--video-limit", str(int(getattr(args, "video_limit", 3)))])
        if getattr(args, "expected_vision_weights_sha256", None):
            cmd.extend(["--expected-vision-weights-sha256", str(args.expected_vision_weights_sha256)])
        if args.verbose:
            cmd.append("--verbose")
        with open(log_file, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        return proc.returncode

    prior_attempts = list(prior_fin.get("attempts") or []) if prior_fin else []
    write_run_finalization(
        out_dir,
        ep_root,
        expected_keys=expected_keys,
        cfg_fp=cfg_fp,
        code_rev=code_rev,
        manifest_sha256=manifest_sha,
        worker_rcs={-1: -1},
        integrity={"ok": False, "scheduled_episodes": len(expected_keys), "completed_episodes": 0},
        prior_attempts=prior_attempts,
        in_progress=True,
    )
    worker_rcs: Dict[int, int] = {}
    par_finalized = False
    try:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(_run_shard, wid, sh): wid for wid, sh in enumerate(shards) if sh}
            while futs:
                done_now = [f for f in list(futs.keys()) if f.done()]
                for f in done_now:
                    wid = futs.pop(f)
                    try:
                        rc = int(f.result())
                    except Exception as exc:  # a crashed coordinator thread is a failed worker, never silent
                        print(f"[eval_libero:parallel] worker {wid} coordinator thread raised {type(exc).__name__}: {exc}", flush=True)
                        rc = -1
                    worker_rcs[wid] = rc
                    print(f"[eval_libero:parallel] worker {wid} (gpu {gpu_ids[wid % len(gpu_ids)]}) exited rc={rc}", flush=True)
                sys_now = sample_system_resources(gpu_ids)
                _sm, recs, _ig = _reconciled_write(
                    out_dir, ep_root, run_meta=run_meta, sys_start=sys_start, sys_end=sys_now,
                    expected_keys=expected_keys, cfg_fp=cfg_fp, code_rev=code_rev, worker_rcs=worker_rcs, final=False,
                )
                if recs:
                    succ = sum(1 for r in recs if r.get("env_success"))
                    print(
                        f"[eval_libero:parallel] progress: {len(recs)}/{len(conditions)*len(episodes)} eps "
                        f"(succ={succ}/{len(recs)}={succ/len(recs)*100:.1f}%) "
                        f"RAM={sys_now.get('ram_used_pct')}% SHM={sys_now.get('shm_used_pct_cap')}% "
                        f"GPU_min_util={sys_now.get('gpu_min_util_pct')}%",
                        flush=True,
                    )
                if futs:
                    time.sleep(10.0)

        sys_end = sample_system_resources(gpu_ids)
        valid_recs, _ph_recs, integrity, _meta = _reconcile_only(
            ep_root, run_meta=run_meta, expected_keys=expected_keys,
            cfg_fp=cfg_fp, code_rev=code_rev, worker_rcs=worker_rcs,
        )
        fin_rec = write_run_finalization(
            out_dir, ep_root, expected_keys=expected_keys, cfg_fp=cfg_fp, code_rev=code_rev,
            manifest_sha256=manifest_sha, worker_rcs=worker_rcs, integrity=integrity,
            prior_attempts=prior_attempts, in_progress=False,
        )
        par_finalized = True
        summary, valid_recs, integrity = _reconciled_write(
            out_dir, ep_root, run_meta=run_meta, sys_start=sys_start, sys_end=sys_end,
            expected_keys=expected_keys, cfg_fp=cfg_fp, code_rev=code_rev, worker_rcs=worker_rcs,
            final=True, verify_against_finalization=fin_rec, require_not_in_progress=True,
        )
    finally:
        if not par_finalized:
            crash_rcs = dict(worker_rcs)
            crash_rcs[-1] = -1
            _, _, crash_integ, _ = _reconcile_only(
                ep_root, run_meta=run_meta, expected_keys=expected_keys,
                cfg_fp=cfg_fp, code_rev=code_rev, worker_rcs=crash_rcs,
            )
            write_run_finalization(
                out_dir, ep_root, expected_keys=expected_keys, cfg_fp=cfg_fp, code_rev=code_rev,
                manifest_sha256=manifest_sha, worker_rcs=crash_rcs, integrity=crash_integ,
                prior_attempts=prior_attempts, in_progress=False,
            )
    if summary is None:
        print("[eval_libero:parallel] INTEGRITY FAILURE: no valid episode records: %s" % json.dumps(integrity), flush=True)
        raise SystemExit(2)
    print(
        f"\n[eval_libero:parallel] DONE! {integrity['completed_episodes']}/{integrity['scheduled_episodes']} scheduled episodes "
        f"completed (missing/crashed counted as failures) -> {out_dir / 'summary.json'} & report.md",
        flush=True,
    )
    for c, s in summary["conditions"].items():
        lat = s["latency_ms"]
        print(
            f"  SUMMARY {c}: completion={s['env_success_count']}/{s['n_episodes']} ({s['env_success_rate']*100:.1f}%) "
            f"| time={s['avg_wall_s']:.2f}s | turns={s['avg_turns']:.2f} "
            f"| vis_pause={lat['visible_pause_mean']:.0f}ms | cache={s['prompt_cache']['hit_ratio']*100:.1f}%",
            flush=True,
        )
    if not integrity["ok"]:
        print("[eval_libero:parallel] INTEGRITY FAILURE (exit 2): %s" % json.dumps(integrity), flush=True)
        raise SystemExit(2)
    return summary


# ---------------------------------------------------------------------------
# Single-Process Async Episode Runner
# ---------------------------------------------------------------------------

async def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_cm = contextlib.nullcontext() if getattr(args, "worker_job_file", None) else _coordinator_lock(out_dir)
    with lock_cm:
        return await _run_all_locked(args, out_dir)


async def _run_all_locked(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    ep_root = out_dir / "episodes"
    ep_root.mkdir(parents=True, exist_ok=True)

    gpu_ids = parse_gpu_list(args.gpus)

    if args.recompute_report:
        manifest = load_run_manifest(out_dir)
        if manifest is None and not getattr(args, "allow_unverified_recompute", False):
            raise SystemExit(
                "[recompute] REFUSING: no valid run_manifest.json in %s, so missing/deleted trials cannot be detected. "
                "Pass --allow-unverified-recompute to publish an explicitly unverified report." % out_dir
            )
        sys_now = sample_system_resources(gpu_ids)
        if manifest is not None:
            mf_cfg = dict(manifest.get("config_fields") or {})
            recomp_meta = {
                "mode": "recompute",
                "gpus": gpu_ids,
                "model": mf_cfg.get("model", "unknown"),
                "loop_mode": mf_cfg.get("loop_mode", "unknown"),
                "perception_mode": mf_cfg.get("perception_mode", "unknown"),
                "seed": mf_cfg.get("seed"),
                "max_turns": mf_cfg.get("max_turns"),
                "max_tokens": mf_cfg.get("max_tokens"),
                "vision_identity": mf_cfg.get("vision_identity"),
            }
            mf_sha = compute_manifest_sha256(
                manifest["scheduled"], manifest["config_hash"], manifest["code_revision"], mf_cfg
            )
            fin = load_verified_run_finalization(
                out_dir,
                ep_root,
                expected_keys=manifest["scheduled"],
                cfg_fp=manifest["config_hash"],
                code_rev=manifest["code_revision"],
                manifest_sha256=mf_sha,
                require_exists=True,
            )
            assert fin is not None
            fin_rcs = {int(k): int(v) for k, v in (fin.get("worker_rcs") or {}).items()}
            summary, valid_recs, integrity = _reconciled_write(
                out_dir,
                ep_root,
                run_meta=recomp_meta,
                sys_start=None,
                sys_end=sys_now,
                expected_keys=manifest["scheduled"],
                cfg_fp=manifest["config_hash"],
                code_rev=manifest["code_revision"],
                worker_rcs=fin_rcs,
                final=True,
                verify_against_finalization=fin,
                require_not_in_progress=True,
            )
            print(f"[recompute] manifest-verified: {integrity['completed_episodes']}/{integrity['scheduled_episodes']} "
                  f"completed -> {out_dir / 'summary.json'} & report.md")
            if not integrity["ok"]:
                print("[recompute] INTEGRITY FAILURE: %s" % json.dumps(integrity), flush=True)
                raise SystemExit(2)
            return summary or {}
        records, unreadable = load_all_saved_records_checked(ep_root)
        summary = write_summary_and_report(
            out_dir,
            records,
            run_meta={"mode": "recompute", "gpus": gpu_ids, "UNVERIFIED_no_manifest": True,
                      "unreadable_records": unreadable[:25]},
            sys_end=sys_now,
        )
        print(f"[recompute] UNVERIFIED (no manifest): loaded {len(records)} episode files -> {out_dir / 'summary.json'} & report.md")
        if unreadable:
            print(f"[recompute] INTEGRITY FAILURE: {len(unreadable)} unreadable record(s): {unreadable[:5]}", flush=True)
            raise SystemExit(2)
        return summary

    if (not getattr(args, "worker_job_file", None)) and bool(getattr(args, "resume", False)):
        raise RuntimeError(
            "Scored --resume is disabled for strict single-pass grading integrity; use a fresh --output-dir."
        )
    if not getattr(args, "worker_job_file", None):
        existing_ep_files = [p for p in ep_root.rglob("*.json") if not p.name.startswith(".")] if ep_root.exists() else []
        if (out_dir / "run_manifest.json").exists() or (out_dir / "run_finalization.json").exists() or existing_ep_files:
            raise FileExistsError(
                f"Output directory {out_dir} already contains manifest/finalization/episode artifacts; "
                f"use a fresh --output-dir for scored runs."
            )

    explicit_jobs: Optional[List[Tuple[str, str, int, int]]] = None
    if args.worker_job_file:
        raw_jobs = json.loads(Path(args.worker_job_file).read_text(encoding="utf-8"))
        explicit_jobs = [(str(c), str(s), int(t), int(i)) for c, s, t, i in raw_jobs]
        conditions = sorted({c for c, _, _, _ in explicit_jobs})
        episodes = [(s, t, i) for _, s, t, i in explicit_jobs]
    else:
        if args.mode == "ablation":
            if args.ablation == "all":
                conditions = list(DEFAULT_3WAY_ABLATION)
            else:
                conditions = [c.strip() for c in args.ablation.split(",") if c.strip()]
        else:
            conditions = [args.condition]

        episodes = parse_suite_specs(
            mode=args.mode,
            suite=args.suite,
            tasks=args.tasks,
            trials=args.trials,
            suite_spec=args.suite_spec,
        )

        effective_workers = int(args.workers) if int(args.workers) > 0 else len(gpu_ids)
        if effective_workers > 1 or len(gpu_ids) > 1:
            return run_parallel_coordinator(args, conditions, episodes, gpu_ids)

        explicit_jobs = [
            (cond, sname, tid, init_id)
            for cond in conditions
            for (sname, tid, init_id) in episodes
        ]

    from libero_env import LiberoHarnessEnv
    import prompts
    from vlm_client import AstraVLMClient, select_reasoning_effort

    system_prompt = getattr(prompts, "STATIC_SYSTEM_PROMPT", None)
    tools = getattr(prompts, "STATIC_TOOLS", None)
    extract_concepts_fn = getattr(prompts, "extract_scene_concepts", None)

    allow_sim_oracle = args.perception_mode == "oracle_sim"
    vision_url = args.vision_server_url or os.environ.get(
        "VISION_SERVER_URL", f"http://127.0.0.1:{args.vision_base_port + gpu_ids[0]}"
    )

    sys_start = sample_system_resources(gpu_ids)
    check_resource_guard_or_abort(sys_start)

    vision_identity = resolve_vision_identity_for_gpus(
        args.perception_mode,
        gpu_ids,
        args.vision_base_port,
        explicit_url=vision_url,
        require_active_3d=conditions_require_active_3d(conditions),
        expected_weights_sha256=getattr(args, "expected_vision_weights_sha256", None),
    )
    cfg_fields = effective_config_fields(args, vision_identity=vision_identity)
    cfg_fp = effective_config_fingerprint(args, vision_identity=vision_identity)
    code_rev = compute_code_revision()
    assert_pinned_code_revision(code_rev)
    sp_manifest_sha: Optional[str] = None
    sp_prior_fin: Optional[Dict[str, Any]] = None
    if args.worker_job_file:
        _verify_worker_against_manifest(out_dir, list(explicit_jobs), cfg_fp, code_rev)
    else:
        _prepare_or_validate_manifest(
            out_dir, ep_root, list(explicit_jobs), cfg_fp, code_rev, cfg_fields, resume=bool(args.resume)
        )
        sp_manifest_sha = compute_manifest_sha256(list(explicit_jobs), cfg_fp, code_rev, cfg_fields)
        if args.resume:
            try:
                sp_prior_fin = _verify_resume_state(
                    out_dir,
                    ep_root,
                    expected_keys=list(explicit_jobs),
                    cfg_fp=cfg_fp,
                    code_rev=code_rev,
                    manifest_sha256=sp_manifest_sha,
                )
            except Exception as exc:
                raise SystemExit(f"[eval_libero] REFUSING --resume: invalid run_finalization.json: {exc}")
    run_meta = {
        "mode": args.mode,
        "loop_mode": args.loop_mode,
        "perception_mode": args.perception_mode,
        "allow_sim_oracle": allow_sim_oracle,
        "vision_identity": vision_identity,
        "config_hash": cfg_fp,
        "code_revision": code_rev,
        "conditions": conditions,
        "num_planned_jobs": len(explicit_jobs),
        "gpus": gpu_ids,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "model": args.model,
        "tmux_session": os.environ.get("TMUX_SESSION_NAME", ""),
    }

    print(
        f"[eval_libero] mode={args.mode} perception={args.perception_mode} "
        f"allow_sim_oracle={allow_sim_oracle} gpu={gpu_ids[0]} vision_url={vision_url} "
        f"jobs={len(explicit_jobs)} out={out_dir}",
        flush=True,
    )

    vc_sig = inspect.signature(AstraVLMClient.__init__)
    vc_kwargs: Dict[str, Any] = {}
    if "model" in vc_sig.parameters and args.model:
        vc_kwargs["model"] = args.model
    vlm_client = AstraVLMClient(**vc_kwargs)

    all_records: List[Dict[str, Any]] = []
    cfg_cache: Dict[Tuple[str, str], HarnessConfig] = {}

    if not args.worker_job_file:
        sp_remaining: List[Tuple[str, str, int, int]] = []
        for cond, sname, tid, init_id in explicit_jobs:
            ep_file = canonical_episode_path(ep_root, (cond, sname, tid, init_id))
            if args.resume and ep_file.exists():
                try:
                    cached = json.loads(ep_file.read_text(encoding="utf-8"))
                except Exception:
                    cached = None
                if (
                    not isinstance(cached, dict)
                    or cached.get("config_hash") != cfg_fp
                    or cached.get("code_revision") != code_rev
                    or _record_key(cached) != (cond, sname, tid, init_id)
                ):
                    raise SystemExit(
                        f"[eval_libero] REFUSING resume of {ep_file.name}: cached record was produced under a different "
                        f"effective config / code revision (or is unverifiable). Use a clean --output-dir."
                    )
                continue
            sp_remaining.append((cond, sname, tid, init_id))

        if args.resume and not sp_remaining:
            if hasattr(vlm_client, "aclose"):
                try:
                    await vlm_client.aclose()
                except Exception:
                    pass
            elif hasattr(vlm_client, "close"):
                try:
                    vlm_client.close()
                except Exception:
                    pass
            preserved_rcs = (
                {int(k): int(v) for k, v in (sp_prior_fin.get("worker_rcs") or {}).items()} if sp_prior_fin else {}
            )
            try:
                summary, _valid_recs, integrity = _reconciled_write(
                    out_dir,
                    ep_root,
                    run_meta=run_meta,
                    sys_start=sys_start,
                    sys_end=sample_system_resources(gpu_ids),
                    expected_keys=list(explicit_jobs),
                    cfg_fp=cfg_fp,
                    code_rev=code_rev,
                    worker_rcs=preserved_rcs,
                    final=True,
                    verify_against_finalization=sp_prior_fin,
                )
            except Exception as exc:
                raise SystemExit(f"[eval_libero] INTEGRITY FAILURE on no-work --resume: {exc}")
            if not integrity["ok"]:
                print("[eval_libero] INTEGRITY FAILURE (exit 2): %s" % json.dumps(integrity), flush=True)
                raise SystemExit(2)
            return summary or {}

        assert sp_manifest_sha is not None
        write_run_finalization(
            out_dir,
            ep_root,
            expected_keys=list(explicit_jobs),
            cfg_fp=cfg_fp,
            code_rev=code_rev,
            manifest_sha256=sp_manifest_sha,
            worker_rcs={0: -1},
            integrity={"ok": False, "scheduled_episodes": len(explicit_jobs), "completed_episodes": 0},
            prior_attempts=(sp_prior_fin.get("attempts") if sp_prior_fin else None),
            in_progress=True,
        )

    sp_loop_completed = False
    try:
        for idx, (cond, sname, tid, init_id) in enumerate(explicit_jobs, 1):
            cond_dir = ep_root / cond
            cond_dir.mkdir(parents=True, exist_ok=True)
            cfg_key = (cond, sname)
            if cfg_key not in cfg_cache:
                cfg_cache[cfg_key] = build_ablation_config(
                    cond,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    enable_midflight_hotswap=args.enable_midflight_hotswap,
                    enable_rtc_handover=getattr(args, "enable_rtc_handover", False),
                    enable_proprio_stream_feed=getattr(args, "enable_proprio_stream_feed", False),
                    loop_mode=args.loop_mode,
                    max_sim_steps=official_max_steps_for_suite(sname),
                    verbose=args.verbose,
                )
            cfg = cfg_cache[cfg_key]

            ep_file = cond_dir / f"{sname}__task{tid:02d}__init{init_id:02d}.json"
            if args.resume and ep_file.exists():
                cached = json.loads(ep_file.read_text(encoding="utf-8"))
                if cached.get("config_hash") != cfg_fp or cached.get("code_revision") != code_rev:
                    raise SystemExit(
                        f"[eval_libero] REFUSING resume of {ep_file.name}: cached record was produced under a different "
                        f"effective config / code revision (or is unverifiable). Use a clean --output-dir."
                    )
                all_records.append(cached)
                print(
                    f"  [RESUME {cond}] ({idx}/{len(explicit_jobs)}) {sname} task={tid} init={init_id} "
                    f"env_success={cached.get('env_success')} turns={cached.get('total_turns')}",
                    flush=True,
                )
                continue

            _claim_trial_slot(out_dir, (cond, sname, tid, init_id))
            sys_snap = sample_system_resources(gpu_ids)
            check_resource_guard_or_abort(sys_snap)

            ep_seed = int(args.seed) + tid * 100 + init_id
            env = None
            hud = None
            t0 = time.perf_counter()
            try:
                env = _construct_env(
                    LiberoHarnessEnv, sname, tid, init_id, ep_seed, allow_sim_oracle=allow_sim_oracle
                )
                instruction = _extract_task_instruction(env, sname, tid)
                concepts = extract_concepts_fn(instruction) if callable(extract_concepts_fn) else None
                perception = _construct_perception(
                    args.perception_mode,
                    env=env,
                    task_instruction=instruction,
                    vision_server_url=vision_url,
                    concepts=concepts,
                )

                if args.save_videos and (args.video_limit <= 0 or idx <= args.video_limit):
                    vid_dir = out_dir / "videos" / cond
                    vid_dir.mkdir(parents=True, exist_ok=True)
                    hud = HUDRecorder(
                        output_mp4=vid_dir / f"{sname}__task{tid:02d}__init{init_id:02d}.mp4",
                        fps=20,
                        snapshot_dir=vid_dir / f"snaps_task{tid:02d}_init{init_id:02d}",
                    )

                print(
                    f"  [RUN {cond}] ({idx}/{len(explicit_jobs)}) {sname} task={tid} init={init_id}: "
                    f"\"{instruction}\"",
                    flush=True,
                )
                cond_system_prompt = (
                    prompts.build_system_prompt(max_phases=cfg.max_phases_per_turn)
                    if hasattr(prompts, "build_system_prompt")
                    else system_prompt
                )
                cond_tools = (
                    prompts.build_tools(max_phases=cfg.max_phases_per_turn)
                    if hasattr(prompts, "build_tools")
                    else tools
                )
                cond_tools = _filter_tools_for_config(cond_tools, cfg)
                ep_res = await run_episode(
                    task_instruction=instruction,
                    env=env,
                    perception=perception,
                    vlm_client=vlm_client,
                    config=cfg,
                    system_prompt=cond_system_prompt,
                    tools=cond_tools,
                    select_effort_fn=select_reasoning_effort,
                    hud=hud,
                )
                # Strict external post-episode evaluation (0% sim oracle inside policy/controller!)
                env_ok = bool(env.check_success())
                strict_ok = bool(env_ok and ep_res.finish_status in ("success", "end_after_macro"))
                ep_res.env_success = env_ok
                ep_res.strict_finish_success = strict_ok
                diag = diagnose_episode(ep_res, env=env, perception=perception)
                rec = ep_res.to_dict()
                # B1 (#523/#553): verify EpisodeResult provenance matches expected WITHOUT overwriting it!
                exp_ep_pm = expected_episode_perception_mode(cond, args.perception_mode)
                ep_pm = rec.get("perception_mode")
                ep_oracle = rec.get("sim_oracle_allowed")
                if not isinstance(ep_pm, str) or ep_pm.strip().lower() != exp_ep_pm:
                    raise ValueError(
                        f"Contradictory EpisodeResult.perception_mode={ep_pm!r} vs expected {exp_ep_pm!r} "
                        f"(condition={cond!r}, requested={args.perception_mode!r})"
                    )
                if not isinstance(ep_oracle, bool) or ep_oracle is not allow_sim_oracle:
                    raise ValueError(
                        f"Contradictory EpisodeResult.sim_oracle_allowed={ep_oracle!r} vs "
                        f"expected allow_sim_oracle={allow_sim_oracle!r}"
                    )
                rec["env_success"] = env_ok
                rec["strict_finish_success"] = strict_ok
                rec.update({
                    "condition": cond,
                    "perception_mode": ep_pm.strip().lower(),
                    "requested_perception_mode": args.perception_mode,
                    "allow_sim_oracle": allow_sim_oracle,
                    "sim_oracle_allowed": ep_oracle,
                    "gpu_id": gpu_ids[0],
                    "suite": sname,
                    "task_id": tid,
                    "init_state_id": init_id,
                    "seed": ep_seed,
                    "concepts": concepts,
                    "diagnosis": diag,
                    "episode_file": str(ep_file.relative_to(out_dir)),
                    "resource_snapshot": sample_system_resources(gpu_ids),
                })
                prov_err = _validate_oracle_provenance(
                    rec, expected_requested_perception_mode=args.perception_mode
                )
                if prov_err is not None:
                    raise ValueError(f"Episode record provenance violation: {prov_err}")
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                tb = traceback.format_exc()
                print(f"  [ERROR {cond}] {sname} task={tid} init={init_id}: {exc}\n{tb}", flush=True)
                rec = {
                    "condition": cond,
                    "perception_mode": expected_episode_perception_mode(cond, args.perception_mode),
                    "requested_perception_mode": args.perception_mode,
                    "allow_sim_oracle": allow_sim_oracle,
                    "sim_oracle_allowed": allow_sim_oracle,
                    "gpu_id": gpu_ids[0],
                    "suite": sname,
                    "task_id": tid,
                    "init_state_id": init_id,
                    "seed": ep_seed,
                    "task_instruction": f"{sname}_task_{tid}",
                    "env_success": False,
                    "strict_finish_success": False,
                    "finish_status": "exception",
                    "finish_reason": str(exc),
                    "total_turns": 0,
                    "total_sim_steps": 0,
                    "total_wall_s": wall_s,
                    "avg_perception_ms": 0.0,
                    "avg_preview_ms": 0.0,
                    "avg_vlm_wall_ms": 0.0,
                    "avg_vlm_ttft_ms": 0.0,
                    "avg_lookahead_hidden_ms": 0.0,
                    "avg_visible_pause_ms": 0.0,
                    "total_lookahead_hidden_ms": 0.0,
                    "total_prompt_tokens": 0,
                    "total_cached_tokens": 0,
                    "prompt_cache_hit_ratio": 0.0,
                    "low_tier_turns": 0,
                    "high_tier_turns": 0,
                    "preview_rejections": 0,
                    "watchdog_empty_grasp_count": 0,
                    "watchdog_collision_count": 0,
                    "lookahead_triggers": 0,
                    "lookahead_hits": 0,
                    "lookahead_cancels": 0,
                    "turns": [],
                    "diagnosis": {"summary": f"EXCEPTION: {type(exc).__name__}: {exc}", "traceback": tb[-1500:]},
                    "episode_file": str(ep_file.relative_to(out_dir)),
                }
            finally:
                if env is not None and hasattr(env, "close"):
                    try:
                        env.close()
                    except Exception:
                        pass

            rec["config_hash"] = cfg_fp

            rec["code_revision"] = code_rev

            _write_episode_once(ep_file, json.dumps(rec, indent=2, ensure_ascii=False))
            all_records.append(rec)

            print(
                f"    -> env_success={rec['env_success']} finish={rec.get('finish_status')} turns={rec['total_turns']} "
                f"wall={rec['total_wall_s']:.2f}s ttfa={float(rec.get('avg_ttfa_ms') or 0.0):.0f}ms "
                f"dec_hid={float(rec.get('total_streaming_decode_hidden_ms') or 0.0):.0f}ms "
                f"vlm={rec['avg_vlm_wall_ms']:.0f}ms vis_pause={rec['avg_visible_pause_ms']:.0f}ms "
                f"cache={rec['prompt_cache_hit_ratio']*100:.0f}% "
                f"high={rec['high_tier_turns']} wd={rec['watchdog_empty_grasp_count']}/{rec['watchdog_collision_count']} "
                f"[{rec['diagnosis'].get('summary', '')}]",
                flush=True,
            )

            if (not args.skip_report_write) and (not args.worker_job_file):
                _reconciled_write(
                    out_dir,
                    ep_root,
                    run_meta=run_meta,
                    sys_start=sys_start,
                    sys_end=sample_system_resources(gpu_ids),
                    expected_keys=list(explicit_jobs),
                    cfg_fp=cfg_fp,
                    code_rev=code_rev,
                    worker_rcs={},
                    final=False,
                )
        sp_loop_completed = True
    finally:
        if hasattr(vlm_client, "aclose"):
            try:
                await vlm_client.aclose()
            except Exception:
                pass
        elif hasattr(vlm_client, "close"):
            try:
                vlm_client.close()
            except Exception:
                pass
        if (not args.worker_job_file) and (not sp_loop_completed) and sp_manifest_sha is not None:
            _, _, crash_integ, _ = _reconcile_only(
                ep_root, run_meta=run_meta, expected_keys=list(explicit_jobs),
                cfg_fp=cfg_fp, code_rev=code_rev, worker_rcs={0: -1},
            )
            write_run_finalization(
                out_dir,
                ep_root,
                expected_keys=list(explicit_jobs),
                cfg_fp=cfg_fp,
                code_rev=code_rev,
                manifest_sha256=sp_manifest_sha,
                worker_rcs={0: -1},
                integrity=crash_integ,
                prior_attempts=(sp_prior_fin.get("attempts") if sp_prior_fin else None),
                in_progress=False,
            )

    if args.skip_report_write or args.worker_job_file:
        return {"n_completed_in_worker": len(all_records)}

    sys_end = sample_system_resources(gpu_ids)
    _valid_recs, _ph_recs, integrity, _meta = _reconcile_only(
        ep_root,
        run_meta=run_meta,
        expected_keys=list(explicit_jobs),
        cfg_fp=cfg_fp,
        code_rev=code_rev,
        worker_rcs={},
    )
    assert sp_manifest_sha is not None
    sp_rc = {0: 0 if integrity["ok"] else 2}
    _valid_recs, _ph_recs, integrity, _meta = _reconcile_only(
        ep_root,
        run_meta=run_meta,
        expected_keys=list(explicit_jobs),
        cfg_fp=cfg_fp,
        code_rev=code_rev,
        worker_rcs=sp_rc,
    )
    fin_rec = write_run_finalization(
        out_dir,
        ep_root,
        expected_keys=list(explicit_jobs),
        cfg_fp=cfg_fp,
        code_rev=code_rev,
        manifest_sha256=sp_manifest_sha,
        worker_rcs=sp_rc,
        integrity=integrity,
        prior_attempts=(sp_prior_fin.get("attempts") if sp_prior_fin else None),
        in_progress=False,
    )
    summary, _valid_recs, integrity = _reconciled_write(
        out_dir,
        ep_root,
        run_meta=run_meta,
        sys_start=sys_start,
        sys_end=sys_end,
        expected_keys=list(explicit_jobs),
        cfg_fp=cfg_fp,
        code_rev=code_rev,
        worker_rcs=sp_rc,
        final=True,
        verify_against_finalization=fin_rec,
        require_not_in_progress=True,
    )
    if summary is None:
        print("[eval_libero] INTEGRITY FAILURE: no valid episode records: %s" % json.dumps(integrity), flush=True)
        raise SystemExit(2)
    print(
        f"\n[eval_libero] DONE! {integrity['completed_episodes']}/{integrity['scheduled_episodes']} scheduled episodes "
        f"completed -> {out_dir / 'summary.json'} & report.md",
        flush=True,
    )
    for c, s in summary["conditions"].items():
        lat = s["latency_ms"]
        print(
            f"  SUMMARY {c}: completion={s['env_success_count']}/{s['n_episodes']} ({s['env_success_rate']*100:.1f}%) "
            f"| wall_all={s['avg_wall_s']:.2f}s | turns={s['avg_turns']:.2f} "
            f"| vis_pause={lat['visible_pause_mean']:.0f}ms (vlm={lat['vlm_wall_mean']:.0f}ms, hidden={lat['lookahead_hidden_mean_all_turns']:.0f}ms) "
            f"| cache={s['prompt_cache']['hit_ratio']*100:.1f}%",
            flush=True,
        )
    if not integrity["ok"]:
        print("[eval_libero] INTEGRITY FAILURE (exit 2): %s" % json.dumps(integrity), flush=True)
        raise SystemExit(2)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Skydive-RUA v5.0 (3-Clock Async & v4 Streaming · Real2Real) LIBERO Benchmark & Ablation Runner")
    p.add_argument("--mode", choices=["smoke", "benchmark", "ablation", "single"], default="smoke")
    p.add_argument(
        "--loop-mode",
        choices=["streaming_v4", "async_3clock"],
        default="streaming_v4",
        help="Execution loop topology: 'streaming_v4' (proven v4 SSE streaming) or 'async_3clock' (v5.0 3-clock non-turn-bounded async)",
    )
    p.add_argument(
        "--perception-mode",
        choices=["visual_rgbd", "oracle_sim"],
        default="visual_rgbd",
        help="Perception pipeline: 'visual_rgbd' (0%% sim oracle, default) or 'oracle_sim' (diagnostic upper bound)",
    )
    p.add_argument("--suite", default="libero_spatial", help="LIBERO suite name or 'all4'")
    p.add_argument("--tasks", default="auto", help="Task IDs: 'auto', 'all', '0,1,2', or '0-4'")
    p.add_argument("--trials", type=int, default=1, help="Number of init states per task")
    p.add_argument(
        "--suite-spec",
        default=None,
        help="Multi-suite spec, e.g. 'libero_spatial:0-9:3;libero_object:0-9:3;libero_goal:0-9:3;libero_10:0-9:3'",
    )
    p.add_argument("--condition", default="A2_skydive_rua_full", help="Condition for smoke/benchmark/single modes")
    p.add_argument(
        "--ablation",
        default="all",
        help="Comma-separated ablation presets or 'all' (A0_single_move_legacy,A1_multimove_4phase,A2_skydive_rua_full)",
    )
    p.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "outputs" / f"eval_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    p.add_argument("--max-turns", type=int, default=25)
    p.add_argument("--max-tokens", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="openai/gpt-6.2-astra")
    p.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU IDs (e.g. '0,1,2,3,4,5,6,7' or '0-7'); defaults to CUDA_VISIBLE_DEVICES",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of parallel subprocess workers (0 = auto match len(--gpus))",
    )
    p.add_argument("--vision-base-port", type=int, default=18900, help="Base port for GPU vision servers (port = base + gpu_id)")
    p.add_argument("--vision-server-url", default=None, help="Explicit single-worker vision server URL override")
    p.add_argument("--expected-vision-weights-sha256", default=None, help="Optional 64-hex vision model weights SHA-256 pin")
    p.add_argument("--skip-vision-health-check", action="store_true")
    p.add_argument("--worker-job-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--skip-report-write", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--save-videos", action="store_true", help="Export HUD MP4 videos")
    p.add_argument("--video-limit", type=int, default=3, help="Max videos per condition (0=unlimited)")
    p.add_argument("--resume", action="store_true", help="Skip already-completed episode JSONs in output-dir")
    p.add_argument("--recompute-report", action="store_true", help="Recompute summary.json + report.md from saved episodes (requires run_manifest.json)")
    p.add_argument("--allow-unverified-recompute", action="store_true", help="Allow --recompute-report without run_manifest.json (report is marked UNVERIFIED)")
    p.add_argument("--enable-rtc-handover", action="store_true", help="Opt-in RTC inference-delay-aware handover & C2 cross-fade splicing (default: False)")
    p.add_argument("--enable-proprio-stream-feed", action="store_true", help="Opt-in continuous decimated proprioception & contact stream feed in user turn (default: False)")
    p.add_argument(
        "--enable-midflight-hotswap",
        action="store_true",
        help="Enable live mid-flight SAM3 RGB-D object tracking + C2 OTG hot-swap during static benchmarks",
    )
    p.add_argument("--no-stop-on-env-success", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()

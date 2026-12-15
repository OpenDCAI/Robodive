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

def _make_harness_config(**kwargs: Any) -> HarnessConfig:
    """Filter kwargs against current HarnessConfig signature for clean forward/backward compat."""
    sig = inspect.signature(HarnessConfig)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return HarnessConfig(**filtered)


def build_ablation_config(
    name: str,
    *,
    max_turns: int = 25,
    max_tokens: int = 1000,
    enable_midflight_hotswap: bool = False,
    loop_mode: str = "streaming_v4",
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
            sname = parts[0].strip()
            tids = parse_id_list(parts[1] if len(parts) > 1 else "all")
            ntrials = int(parts[2]) if len(parts) > 2 else trials
            for tid in tids:
                for init_id in range(ntrials):
                    episodes.append((sname, tid, init_id))
        return episodes

    if suite.strip().lower() == "all4":
        tids = parse_id_list(tasks if tasks != "auto" else "all")
        ntrials = trials if trials > 0 else 1
        for sname in SUITE_ORDER:
            for tid in tids:
                for init_id in range(ntrials):
                    episodes.append((sname, tid, init_id))
        return episodes

    if mode == "smoke":
        tids = parse_id_list(tasks if tasks != "auto" else "0,1,2")
        ntrials = trials if trials > 0 else 1
    elif mode == "ablation":
        tids = parse_id_list(tasks if tasks != "auto" else "0-4")
        ntrials = trials if trials > 0 else 1
    else:
        tids = parse_id_list(tasks if tasks != "auto" else "all")
        ntrials = trials if trials > 0 else 2

    for tid in tids:
        for init_id in range(ntrials):
            episodes.append((suite, tid, init_id))
    return episodes


def _construct_env(
    LiberoHarnessEnv: Any,
    suite_name: str,
    task_id: int,
    init_state_id: int,
    seed: int,
    allow_sim_oracle: bool,
) -> Any:
    sig = inspect.signature(LiberoHarnessEnv.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "suite_name" in params:
        kwargs["suite_name"] = suite_name
    elif "task_suite" in params:
        kwargs["task_suite"] = suite_name
    elif "task_suite_name" in params:
        kwargs["task_suite_name"] = suite_name
    if "task_id" in params:
        kwargs["task_id"] = task_id
    if "init_state_id" in params:
        kwargs["init_state_id"] = init_state_id
    elif "init_state_idx" in params:
        kwargs["init_state_idx"] = init_state_id
    if "seed" in params:
        kwargs["seed"] = seed
    if "allow_sim_oracle" in params:
        kwargs["allow_sim_oracle"] = allow_sim_oracle

    env = LiberoHarnessEnv(**kwargs)
    if hasattr(env, "reset"):
        rsig = inspect.signature(env.reset)
        if "init_state_id" in rsig.parameters:
            env.reset(init_state_id=init_state_id)
        else:
            env.reset()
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
    return f"{suite_name}_task_{task_id}"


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


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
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
        key_sets = [
            {(r["suite"], r["task_id"], r["init_state_id"]) for r in by_cond[c]}
            for c in ordered_conds
        ]
        common_keys = set.intersection(*key_sets) if key_sets else set()
        if common_keys:
            matched_ablation["common_episode_count"] = len(common_keys)
            mc_dict = {
                c: aggregate_records(
                    [r for r in by_cond[c] if (r["suite"], r["task_id"], r["init_state_id"]) in common_keys]
                )
                for c in ordered_conds
            }
            base_c = ordered_conds[0]
            base_wall = mc_dict[base_c]["avg_wall_s"]
            base_turns = mc_dict[base_c]["avg_turns"]
            for c in ordered_conds:
                cw = mc_dict[c]["avg_wall_s"]
                ct = mc_dict[c]["avg_turns"]
                mc_dict[c]["wall_speedup_vs_base"] = round(base_wall / cw, 2) if cw > 0 else 0.0
                mc_dict[c]["turn_reduction_vs_base"] = round(base_turns / ct, 2) if ct > 0 else 0.0
            matched_ablation["baseline_condition"] = base_c
            matched_ablation["conditions"] = mc_dict

    perc_modes = sorted({str(r.get("perception_mode", "visual_rgbd")) for r in all_records})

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
                "perception_mode": r.get("perception_mode", "visual_rgbd"),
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
    mode_tag = "PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE)" if perc_modes == ["visual_rgbd"] else ", ".join(perc_modes)
    loop_tag = str((run_meta or {}).get("loop_mode", "streaming_v4"))
    ver_tag = "v5.0 (3-Clock Async)" if loop_tag == "async_3clock" else "v4 (Streaming)"
    md.append(f"# Skydive-RUA {ver_tag} — LIBERO Benchmark & Ablation Report ({mode_tag})")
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
        "| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Exec / Pause (s) | Avg VLM Turns | "
        "Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT / **TTFA (ms)** | **Decode Overlap (ms)** | "
        "**Visible Pause (ms)** | Cache Hit | Low/High | Watchdog (Empty/Coll) | Preview Rej |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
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
            "| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | "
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
        md.append(
            f"## 3. Controlled Matched Ablation (`N = {matched_ablation['common_episode_count']}` Identical Init States, Baseline=`{base_c}`)"
        )
        md.append("")
        md.append(
            "| Condition | **Completion Rate** | **Completion Time (s)** | **Speedup vs Base** | Avg Turns | **Turn Reduction** | "
            "VLM Wall (ms) | **TTFA (ms)** | **Decode Overlap (ms)** | Visible Pause (ms) | Cache Hit | Watchdog Recoveries |"
        )
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in ordered_conds:
            s = mc[c]
            lat = s["latency_ms"]
            sw = s["safety_and_watchdog"]
            rec_str = f"{sw['episodes_recovered_after_watchdog']}/{sw['episodes_with_watchdog']}"
            md.append(
                f"| `{c}` | **{s['env_success_rate']*100:.1f}%** ({s['env_success_count']}/{s['n_episodes']}) | "
                f"**{s['avg_wall_s']:.2f}s** | **{s['wall_speedup_vs_base']:.2f}x** | "
                f"{s['avg_turns']:.2f} | **{s['turn_reduction_vs_base']:.2f}x** | "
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
) -> Dict[str, Any]:
    summary, report_md = build_summary_and_report(
        output_dir, all_records, run_meta=run_meta, sys_start=sys_start, sys_end=sys_end
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_s = output_dir / ".summary.json.tmp"
    tmp_r = output_dir / ".report.md.tmp"
    tmp_s.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_r.write_text(report_md, encoding="utf-8")
    tmp_s.replace(output_dir / "summary.json")
    tmp_r.replace(output_dir / "report.md")
    return summary


def load_all_saved_records(ep_root: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not ep_root.exists():
        return records
    for p in sorted(ep_root.rglob("*.json")):
        if p.name.startswith("."):
            continue
        try:
            records.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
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

    jobs: List[Tuple[str, str, int, int]] = []
    for cond in conditions:
        for sname, tid, init_id in episodes:
            ep_file = ep_root / cond / f"{sname}__task{tid:02d}__init{init_id:02d}.json"
            if args.resume and ep_file.exists():
                continue
            jobs.append((cond, sname, tid, init_id))

    requested_workers = int(args.workers) if int(args.workers) > 0 else len(gpu_ids)
    n_workers = max(1, min(requested_workers, len(jobs) if jobs else 1))
    lp_threads = int(os.environ.get("LP_NUM_THREADS", "8"))

    # Pre-flight health check for GPU vision servers in visual_rgbd mode
    active_gpus = sorted({gpu_ids[w % len(gpu_ids)] for w in range(n_workers)})
    if args.perception_mode == "visual_rgbd" and not args.skip_vision_health_check:
        vhealth = check_vision_servers(active_gpus, args.vision_base_port)
        dead = [g for g, ok in vhealth.items() if not ok]
        if dead:
            print(
                f"[eval_libero:parallel] WARNING: vision servers not reachable on GPUs {dead} "
                f"(base_port={args.vision_base_port}); falling back to healthy GPUs if any.",
                flush=True,
            )
            healthy = [g for g, ok in vhealth.items() if ok]
            if healthy:
                gpu_ids = healthy
                n_workers = max(1, min(n_workers, len(gpu_ids)))
            else:
                print(
                    "[eval_libero:parallel] WARNING: no HTTP vision server responded; "
                    "proceeding assuming VisualRGBDPerception loads local GPU model directly.",
                    flush=True,
                )

    run_meta = {
        "mode": args.mode,
        "loop_mode": args.loop_mode,
        "perception_mode": args.perception_mode,
        "allow_sim_oracle": args.perception_mode == "oracle_sim",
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
        recs = load_all_saved_records(ep_root)
        return write_summary_and_report(
            out_dir, recs, run_meta=run_meta, sys_start=sys_start, sys_end=sample_system_resources(gpu_ids)
        )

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
        if args.verbose:
            cmd.append("--verbose")
        with open(log_file, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        return proc.returncode

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_run_shard, wid, sh): wid for wid, sh in enumerate(shards) if sh}
        while futs:
            done_now = [f for f in list(futs.keys()) if f.done()]
            for f in done_now:
                wid = futs.pop(f)
                rc = f.result()
                print(f"[eval_libero:parallel] worker {wid} (gpu {gpu_ids[wid % len(gpu_ids)]}) exited rc={rc}", flush=True)
            recs = load_all_saved_records(ep_root)
            sys_now = sample_system_resources(gpu_ids)
            if recs:
                write_summary_and_report(out_dir, recs, run_meta=run_meta, sys_start=sys_start, sys_end=sys_now)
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

    all_recs = load_all_saved_records(ep_root)
    sys_end = sample_system_resources(gpu_ids)
    summary = write_summary_and_report(out_dir, all_recs, run_meta=run_meta, sys_start=sys_start, sys_end=sys_end)
    print(f"\n[eval_libero:parallel] DONE! {len(all_recs)} episodes -> {out_dir / 'summary.json'} & report.md", flush=True)
    for c, s in summary["conditions"].items():
        lat = s["latency_ms"]
        print(
            f"  SUMMARY {c}: completion={s['env_success_count']}/{s['n_episodes']} ({s['env_success_rate']*100:.1f}%) "
            f"| time={s['avg_wall_s']:.2f}s | turns={s['avg_turns']:.2f} "
            f"| vis_pause={lat['visible_pause_mean']:.0f}ms | cache={s['prompt_cache']['hit_ratio']*100:.1f}%",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# Single-Process Async Episode Runner
# ---------------------------------------------------------------------------

async def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_root = out_dir / "episodes"
    ep_root.mkdir(parents=True, exist_ok=True)

    gpu_ids = parse_gpu_list(args.gpus)

    if args.recompute_report:
        records = load_all_saved_records(ep_root)
        sys_now = sample_system_resources(gpu_ids)
        summary = write_summary_and_report(
            out_dir,
            records,
            run_meta={"mode": "recompute", "gpus": gpu_ids},
            sys_end=sys_now,
        )
        print(f"[recompute] Loaded {len(records)} episode files -> {out_dir / 'summary.json'} & report.md")
        return summary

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

    run_meta = {
        "mode": args.mode,
        "loop_mode": args.loop_mode,
        "perception_mode": args.perception_mode,
        "allow_sim_oracle": allow_sim_oracle,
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
    cfg_cache: Dict[str, HarnessConfig] = {}

    try:
        for idx, (cond, sname, tid, init_id) in enumerate(explicit_jobs, 1):
            cond_dir = ep_root / cond
            cond_dir.mkdir(parents=True, exist_ok=True)
            if cond not in cfg_cache:
                cfg_cache[cond] = build_ablation_config(
                    cond,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    enable_midflight_hotswap=args.enable_midflight_hotswap,
                    loop_mode=args.loop_mode,
                    verbose=args.verbose,
                )
            cfg = cfg_cache[cond]

            ep_file = cond_dir / f"{sname}__task{tid:02d}__init{init_id:02d}.json"
            if args.resume and ep_file.exists():
                cached = json.loads(ep_file.read_text(encoding="utf-8"))
                all_records.append(cached)
                print(
                    f"  [RESUME {cond}] ({idx}/{len(explicit_jobs)}) {sname} task={tid} init={init_id} "
                    f"env_success={cached.get('env_success')} turns={cached.get('total_turns')}",
                    flush=True,
                )
                continue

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
                rec["env_success"] = env_ok
                rec["strict_finish_success"] = strict_ok
                rec.update({
                    "condition": cond,
                    "perception_mode": args.perception_mode,
                    "allow_sim_oracle": allow_sim_oracle,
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
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                tb = traceback.format_exc()
                print(f"  [ERROR {cond}] {sname} task={tid} init={init_id}: {exc}\n{tb}", flush=True)
                rec = {
                    "condition": cond,
                    "perception_mode": args.perception_mode,
                    "allow_sim_oracle": allow_sim_oracle,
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

            tmp_ep = ep_file.with_suffix(".json.tmp")
            tmp_ep.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_ep.replace(ep_file)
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

            if not args.skip_report_write:
                write_summary_and_report(
                    out_dir,
                    all_records,
                    run_meta=run_meta,
                    sys_start=sys_start,
                    sys_end=sample_system_resources(gpu_ids),
                )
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

    if args.skip_report_write:
        return {"n_completed_in_worker": len(all_records)}

    sys_end = sample_system_resources(gpu_ids)
    summary = write_summary_and_report(
        out_dir,
        all_records,
        run_meta=run_meta,
        sys_start=sys_start,
        sys_end=sys_end,
    )
    print(f"\n[eval_libero] DONE! Wrote {out_dir / 'summary.json'} and {out_dir / 'report.md'}", flush=True)
    for c, s in summary["conditions"].items():
        lat = s["latency_ms"]
        print(
            f"  SUMMARY {c}: completion={s['env_success_count']}/{s['n_episodes']} ({s['env_success_rate']*100:.1f}%) "
            f"| time={s['avg_wall_s']:.2f}s | turns={s['avg_turns']:.2f} "
            f"| vis_pause={lat['visible_pause_mean']:.0f}ms (vlm={lat['vlm_wall_mean']:.0f}ms, hidden={lat['lookahead_hidden_mean_all_turns']:.0f}ms) "
            f"| cache={s['prompt_cache']['hit_ratio']*100:.1f}%",
            flush=True,
        )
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
    p.add_argument("--skip-vision-health-check", action="store_true")
    p.add_argument("--worker-job-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--skip-report-write", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--save-videos", action="store_true", help="Export HUD MP4 videos")
    p.add_argument("--video-limit", type=int, default=3, help="Max videos per condition (0=unlimited)")
    p.add_argument("--resume", action="store_true", help="Skip already-completed episode JSONs in output-dir")
    p.add_argument("--recompute-report", action="store_true", help="Recompute summary.json + report.md from saved episodes")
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

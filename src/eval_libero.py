"""Skydive-RUA LIBERO Benchmark Runner, Controlled Ablation Harness & Report Generator.

Supports:
- Smoke & diagnostic sweeps across all 4 LIBERO suites (libero_spatial, libero_object, libero_goal, libero_10)
- Full 4-Suite Skydive-RUA benchmark (40 tasks x multiple trials) with optional parallel subprocess workers (--workers N)
- Controlled 3-way Ablation Study on identical (suite, task_id, init_state_id, seed):
    - A0_single_move_legacy : max_phases_per_turn=1, no preview/watchdog/escalation/lookahead (low only)
    - A1_multimove_4phase   : max_phases_per_turn=4, active 3D + prompt cache, no preview/watchdog/escalation/lookahead (low only)
    - A2_skydive_rua_full   : full Skydive-RUA (max_phases_per_turn=8 + Reachability-Aware 3D Affordance + Gateway Preview
                              + Watchdog + Dual-Tier low/high + Lookahead Async Prefetch)
    - Legacy aliases: A0_baseline_single_move, A1_multimove_3d, A2_full_skydive, A0_no_3d
- Crash-safe atomic per-episode JSON saving + --resume + --recompute-report
- Automated failure diagnosis + host resource health telemetry (RAM <85%, /dev/shm <85%, GPU 0 reserve intact)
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
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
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

def build_ablation_config(
    name: str,
    *,
    max_turns: int = 25,
    max_tokens: int = 700,
    stop_on_env_success: bool = True,
    verbose: bool = False,
) -> HarnessConfig:
    """Return a HarnessConfig for a named benchmark/ablation preset."""
    if name in ("A0_single_move_legacy", "A0_baseline_single_move"):
        return HarnessConfig(
            max_turns=max_turns,
            enable_preview=False,
            enable_watchdog=False,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=True,
            max_phases_per_turn=1,
            max_tokens=min(max_tokens, 300),
            force_effort="low",
            stop_on_env_success=stop_on_env_success,
            verbose=verbose,
        )
    if name == "A0_no_3d":
        return HarnessConfig(
            max_turns=max_turns,
            enable_preview=False,
            enable_watchdog=False,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=False,
            max_phases_per_turn=1,
            max_tokens=min(max_tokens, 300),
            force_effort="low",
            stop_on_env_success=stop_on_env_success,
            verbose=verbose,
        )
    if name in ("A1_multimove_4phase", "A1_multimove_3d"):
        return HarnessConfig(
            max_turns=max_turns,
            enable_preview=False,
            enable_watchdog=False,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=True,
            max_phases_per_turn=4,
            max_tokens=min(max_tokens, 480),
            force_effort="low",
            stop_on_env_success=stop_on_env_success,
            verbose=verbose,
        )
    if name in ("A2_skydive_rua_full", "A2_full_skydive"):
        return HarnessConfig(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            max_phases_per_turn=8,
            max_tokens=max_tokens,
            force_effort=None,
            stop_on_env_success=stop_on_env_success,
            verbose=verbose,
        )
    raise ValueError(
        f"Unknown ablation preset '{name}'. Valid: "
        "A0_single_move_legacy, A1_multimove_4phase, A2_skydive_rua_full, "
        "A0_baseline_single_move, A1_multimove_3d, A2_full_skydive, A0_no_3d"
    )


DEFAULT_ABLATION_ORDER = [
    "A0_single_move_legacy",
    "A0_baseline_single_move",
    "A0_no_3d",
    "A1_multimove_4phase",
    "A1_multimove_3d",
    "A2_skydive_rua_full",
    "A2_full_skydive",
]

DEFAULT_3WAY_ABLATION = [
    "A0_single_move_legacy",
    "A1_multimove_4phase",
    "A2_skydive_rua_full",
]

SUITE_ORDER = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


# ---------------------------------------------------------------------------
# Host Resource Health Telemetry (RAM, /dev/shm, GPU 0)
# ---------------------------------------------------------------------------

def sample_host_resources() -> Dict[str, Any]:
    """Capture host resource compliance snapshot: hostname, RAM %, /dev/shm %, GPU 0 util/VRAM."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.gethostname(),
        "user": os.environ.get("USER", "root"),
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
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 4:
            mem_used = float(parts[2])
            mem_tot = float(parts[3])
            info["gpu0_name"] = parts[0]
            info["gpu0_util_pct"] = float(parts[1])
            info["gpu0_mem_used_mib"] = mem_used
            info["gpu0_mem_total_mib"] = mem_tot
            info["gpu0_mem_pct"] = round((mem_used / mem_tot) * 100.0, 2) if mem_tot > 0 else 0.0
    except Exception as exc:
        info["gpu0_error"] = str(exc)

    info["compliant_ram_shm"] = (
        info.get("ram_used_pct", 0.0) < 85.0
        and info.get("shm_used_pct_cap", 0.0) < 85.0
    )
    return info


def check_resource_guard_or_abort(snapshot: Dict[str, Any]) -> None:
    """Enforce host 85% RAM / /dev/shm soft ceiling before launching the next episode."""
    ram_pct = float(snapshot.get("ram_used_pct", 0.0))
    shm_pct = float(snapshot.get("shm_used_pct_cap", 0.0))
    if ram_pct >= 85.0 or shm_pct >= 85.0:
        raise RuntimeError(
            f"HOST RESOURCE GUARD ABORT: RAM={ram_pct:.1f}% /dev/shm={shm_pct:.1f}% (>=85% threshold!)"
        )


# ---------------------------------------------------------------------------
# Task Spec Parsing & Dynamic Component Builders
# ---------------------------------------------------------------------------

def parse_id_list(spec: str, n_tasks: int = 10) -> List[int]:
    """Parse 'all', '0,1,2', or '0-4,7' into sorted unique task IDs."""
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
        # Format: "libero_spatial:0-9:2;libero_object:0,4,9:1" (use ';' between suites; ',' also works if tasks have no commas)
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


def _construct_env(LiberoHarnessEnv: Any, suite_name: str, task_id: int, init_state_id: int, seed: int) -> Any:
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

    env = LiberoHarnessEnv(**kwargs)
    if hasattr(env, "reset"):
        rsig = inspect.signature(env.reset)
        if "init_state_id" in rsig.parameters:
            env.reset(init_state_id=init_state_id)
        else:
            env.reset()
    return env


def _construct_perception(Libero3DPerception: Any, env: Any) -> Any:
    sig = inspect.signature(Libero3DPerception.__init__)
    params = [p for k, p in sig.parameters.items() if k != "self"]
    if any(p.name == "env" for p in params):
        return Libero3DPerception(env=env)
    if params and params[0].default is inspect.Parameter.empty:
        return Libero3DPerception(env)
    return Libero3DPerception()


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
    if ep_result.finish_status == "success":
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

    perc_ms = [float(t.get("perception_ms", 0.0)) for t in all_turns if float(t.get("perception_ms", 0.0)) > 0]
    prev_ms = [float(t.get("preview_ms", 0.0)) for t in all_turns if float(t.get("preview_ms", 0.0)) > 0]
    vlm_ms = [float(t.get("vlm_wall_ms", 0.0)) for t in all_turns if float(t.get("vlm_wall_ms", 0.0)) > 0]
    ttft_ms = [float(t.get("vlm_ttft_ms", 0.0)) for t in all_turns if float(t.get("vlm_ttft_ms", 0.0)) > 0]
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

    low_turns = sum(int(r.get("low_tier_turns", 0)) for r in records)
    high_turns = sum(int(r.get("high_tier_turns", 0)) for r in records)
    tot_routed = low_turns + high_turns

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
    for (sname, tid), items in sorted(by_task.items(), key=lambda kv: (SUITE_ORDER.index(kv[0][0]) if kv[0][0] in SUITE_ORDER else 99, kv[0][0], kv[0][1])):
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
            "lookahead_hidden_mean_all_turns": round(_mean(hidden_all_ms), 1),
            "lookahead_hidden_mean_when_used": round(_mean(hidden_used_ms), 1),
            "visible_pause_mean": round(_mean(vis_ms), 1),
            "visible_pause_p50": round(_pct(vis_ms, 0.50), 1),
            "visible_pause_p95": round(_pct(vis_ms, 0.95), 1),
        },
        "prompt_cache": {
            "total_prompt_tokens": total_prompt,
            "total_cached_tokens": total_cached,
            "hit_ratio": round(cache_ratio, 4),
        },
        "routing": {
            "low_tier_turns": low_turns,
            "high_tier_turns": high_turns,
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
    host_start: Optional[Dict[str, Any]] = None,
    host_end: Optional[Dict[str, Any]] = None,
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
            # Compute speedup relative to first condition (baseline A0)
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

    summary = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_meta": run_meta or {},
        "host_resources": {
            "start": host_start,
            "end": host_end,
        },
        "conditions": conditions_summary,
        "matched_ablation": matched_ablation,
        "episodes_index": [
            {
                "condition": r.get("condition"),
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
                "file": r.get("episode_file", ""),
            }
            for r in all_records
        ],
    }

    md: List[str] = []
    md.append("# Skydive-RUA — LIBERO Benchmark & Ablation Report")
    md.append("")
    md.append(f"- **Generated (UTC)**: `{summary['generated_utc']}`")
    if run_meta:
        md.append(
            f"- **Mode**: `{run_meta.get('mode', '')}` | **Model**: `{run_meta.get('model', 'openai/gpt-6.2-astra')}` | "
            f"**Output Dir**: `{output_dir}`"
        )
    md.append("")

    # 1. Top-Level Headline Table (Completion Rate + Completion Time!)
    md.append("## 1. Headline Metrics: Completion Rate & Completion Time")
    md.append("")
    md.append(
        "| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | "
        "Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT (ms) | Lookahead Hidden (ms) | "
        "**Visible Pause (ms)** | Cache Hit | Low / High | Watchdog (Empty/Coll) | Preview Rej |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in ordered_conds:
        s = conditions_summary[c]
        lat = s["latency_ms"]
        pc = s["prompt_cache"]
        rt = s["routing"]
        sw = s["safety_and_watchdog"]
        md.append(
            f"| `{c}` | {s['n_episodes']} | "
            f"**{s['env_success_rate']*100:.1f}%** ({s['env_success_count']}/{s['n_episodes']}) | "
            f"**{s['avg_wall_s']:.2f}s** (p50 {s['p50_wall_s']:.1f}s) | "
            f"{s['avg_success_wall_s']:.2f}s | "
            f"{s['avg_turns']:.2f} | "
            f"{lat['perception_mean']:.1f} | {lat['preview_mean']:.1f} | "
            f"{lat['vlm_wall_mean']:.0f} | {lat['vlm_ttft_mean']:.0f} | "
            f"{lat['lookahead_hidden_mean_all_turns']:.0f} (used: {lat['lookahead_hidden_mean_when_used']:.0f}) | "
            f"**{lat['visible_pause_mean']:.0f}** (p50 {lat['visible_pause_p50']:.0f}) | "
            f"{pc['hit_ratio']*100:.1f}% | "
            f"{rt['low_ratio']*100:.0f}%/{rt['high_ratio']*100:.0f}% ({rt['low_tier_turns']}/{rt['high_tier_turns']}) | "
            f"{sw['watchdog_empty_grasp_count']}/{sw['watchdog_collision_count']} | "
            f"{sw['preview_rejections']} |"
        )
    md.append("")

    # 2. Per-Suite Breakdown (when >=1 condition has suites)
    md.append("## 2. Per-Suite LIBERO Breakdown (Completion Rate & Completion Time)")
    md.append("")
    for c in ordered_conds:
        s = conditions_summary[c]
        md.append(f"### Condition: `{c}`")
        md.append("")
        md.append("| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |")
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
            f"**{s['avg_turns']:.2f}** | **{s['latency_ms']['vlm_wall_mean']:.0f}** | **{s['latency_ms']['visible_pause_mean']:.0f}** |"
        )
        md.append("")

    # 3. Controlled Matched Ablation with Speedup Ratios
    if matched_ablation.get("common_episode_count", 0) > 0:
        mc = matched_ablation["conditions"]
        base_c = matched_ablation["baseline_condition"]
        md.append(
            f"## 3. Controlled Matched Ablation (`N = {matched_ablation['common_episode_count']}` Identical Init States, Baseline=`{base_c}`)"
        )
        md.append("")
        md.append(
            "| Condition | **Completion Rate** | **Completion Time (s)** | **Speedup vs A0** | Avg Turns | **Turn Reduction** | "
            "VLM Wall (ms) | Lookahead Hidden (ms) | Visible Pause (ms) | Cache Hit | Watchdog Recoveries |"
        )
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in ordered_conds:
            s = mc[c]
            lat = s["latency_ms"]
            sw = s["safety_and_watchdog"]
            rec_str = f"{sw['episodes_recovered_after_watchdog']}/{sw['episodes_with_watchdog']}"
            md.append(
                f"| `{c}` | **{s['env_success_rate']*100:.1f}%** ({s['env_success_count']}/{s['n_episodes']}) | "
                f"**{s['avg_wall_s']:.2f}s** | **{s['wall_speedup_vs_base']:.2f}x** | "
                f"{s['avg_turns']:.2f} | **{s['turn_reduction_vs_base']:.2f}x** | "
                f"{lat['vlm_wall_mean']:.0f} | {lat['lookahead_hidden_mean_all_turns']:.0f} | "
                f"**{lat['visible_pause_mean']:.0f}** | {s['prompt_cache']['hit_ratio']*100:.1f}% | {rec_str} |"
            )
        md.append("")

    # 4. Task-by-Task Breakdown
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

    # 5. Failure Diagnostics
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

    # 6. Host Resource Compliance
    md.append("## 6. Host Resource Health & Compliance")
    md.append("")
    for label, snap in (("Start", host_start), ("End", host_end)):
        if not snap:
            continue
        md.append(
            f"- **{label}** (`{snap.get('timestamp_utc', '')}` on `{snap.get('hostname', '')}`, user `{snap.get('user', '')}`): "
            f"GPU0 `{snap.get('gpu0_util_pct', 'N/A')}%` util / "
            f"`{snap.get('gpu0_mem_used_mib', 'N/A')}/{snap.get('gpu0_mem_total_mib', 'N/A')} MiB` ({snap.get('gpu0_mem_pct', 'N/A')}%) | "
            f"RAM `{snap.get('ram_used_gib', 'N/A')}/{snap.get('ram_total_gib', 'N/A')} GiB` (`{snap.get('ram_used_pct', 'N/A')}%`) | "
            f"`/dev/shm` `{snap.get('shm_used_mib', 'N/A')} MiB` (`{snap.get('shm_used_pct_cap', 'N/A')}%` of cap) | "
            f"Compliant: `{snap.get('compliant_ram_shm')}`"
        )
    md.append("")

    return summary, "\n".join(md)


def write_summary_and_report(
    output_dir: Path,
    all_records: List[Dict[str, Any]],
    *,
    run_meta: Optional[Dict[str, Any]] = None,
    host_start: Optional[Dict[str, Any]] = None,
    host_end: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    summary, report_md = build_summary_and_report(
        output_dir, all_records, run_meta=run_meta, host_start=host_start, host_end=host_end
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
# Parallel Subprocess Worker Coordinator (--workers N)
# ---------------------------------------------------------------------------

def run_parallel_coordinator(args: argparse.Namespace, conditions: List[str], episodes: List[Tuple[str, int, int]]) -> Dict[str, Any]:
    """Fan out (condition, suite, task_id, init_state_id) jobs across isolated subprocess workers."""
    out_dir = Path(args.output_dir).resolve()
    ep_root = out_dir / "episodes"
    ep_root.mkdir(parents=True, exist_ok=True)

    host_start = sample_host_resources()
    check_resource_guard_or_abort(host_start)

    jobs: List[Tuple[str, str, int, int]] = []
    for cond in conditions:
        for sname, tid, init_id in episodes:
            ep_file = ep_root / cond / f"{sname}__task{tid:02d}__init{init_id:02d}.json"
            if args.resume and ep_file.exists():
                continue
            jobs.append((cond, sname, tid, init_id))

    n_workers = max(1, min(int(args.workers), len(jobs) if jobs else 1))
    lp_threads = max(2, 16 // n_workers)

    run_meta = {
        "mode": args.mode,
        "conditions": conditions,
        "num_planned_episodes_per_condition": len(episodes),
        "workers": n_workers,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "model": args.model,
        "server": socket.gethostname(),
        "tmux_session": os.environ.get("TMUX_SESSION_NAME", ""),
        "workdir": str(ROOT_DIR),
        "user": os.environ.get("USER", "root"),
    }

    print(
        f"[eval_libero:parallel] mode={args.mode} conditions={conditions} "
        f"remaining_jobs={len(jobs)} workers={n_workers} LP_NUM_THREADS={lp_threads} out={out_dir}",
        flush=True,
    )

    if not jobs:
        recs = load_all_saved_records(ep_root)
        return write_summary_and_report(out_dir, recs, run_meta=run_meta, host_start=host_start, host_end=sample_host_resources())

    # Round-robin shard jobs across workers so suites/tasks balance evenly
    shards: List[List[Tuple[str, str, int, int]]] = [[] for _ in range(n_workers)]
    for i, job in enumerate(jobs):
        shards[i % n_workers].append(job)

    log_dir = out_dir / "worker_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def _run_shard(wid: int, shard_jobs: List[Tuple[str, str, int, int]]) -> int:
        job_file = log_dir / f"shard_{wid}.json"
        job_file.write_text(json.dumps(shard_jobs), encoding="utf-8")
        log_file = log_dir / f"worker_{wid}.log"
        env = os.environ.copy()
        env["LP_NUM_THREADS"] = str(lp_threads)
        env["OMP_NUM_THREADS"] = "2"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--mode", args.mode,
            "--output-dir", str(out_dir),
            "--max-turns", str(args.max_turns),
            "--max-tokens", str(args.max_tokens),
            "--seed", str(args.seed),
            "--model", args.model,
            "--workers", "1",
            "--worker-job-file", str(job_file),
            "--skip-report-write",
        ]
        if args.resume:
            cmd.append("--resume")
        if args.no_stop_on_env_success:
            cmd.append("--no-stop-on-env-success")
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
                print(f"[eval_libero:parallel] worker {wid} exited rc={rc}", flush=True)
            # Refresh incremental summary & check KML guard every 10s
            recs = load_all_saved_records(ep_root)
            host_now = sample_host_resources()
            if recs:
                write_summary_and_report(out_dir, recs, run_meta=run_meta, host_start=host_start, host_end=host_now)
                succ = sum(1 for r in recs if r.get("env_success"))
                print(
                    f"[eval_libero:parallel] progress: {len(recs)}/{len(conditions)*len(episodes)} eps "
                    f"(succ={succ}/{len(recs)}={succ/len(recs)*100:.1f}%) "
                    f"RAM={host_now.get('ram_used_pct')}% SHM={host_now.get('shm_used_pct_cap')}%",
                    flush=True,
                )
            if futs:
                time.sleep(10.0)

    all_recs = load_all_saved_records(ep_root)
    host_end = sample_host_resources()
    summary = write_summary_and_report(out_dir, all_recs, run_meta=run_meta, host_start=host_start, host_end=host_end)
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

    if args.recompute_report:
        records = load_all_saved_records(ep_root)
        host_now = sample_host_resources()
        summary = write_summary_and_report(
            out_dir,
            records,
            run_meta={"mode": "recompute", "output_dir": str(out_dir)},
            host_end=host_now,
        )
        print(f"[recompute] Loaded {len(records)} episode files -> {out_dir / 'summary.json'} & report.md")
        return summary

    # Build job list: either from worker shard file or CLI args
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

        # Dispatch to parallel subprocess workers if requested
        if int(args.workers) > 1:
            return run_parallel_coordinator(args, conditions, episodes)

        explicit_jobs = [
            (cond, sname, tid, init_id)
            for cond in conditions
            for (sname, tid, init_id) in episodes
        ]

    from libero_env import LiberoHarnessEnv
    from perception import Libero3DPerception
    import prompts
    from vlm_client import AstraVLMClient, select_reasoning_effort

    system_prompt = getattr(prompts, "STATIC_SYSTEM_PROMPT", None)
    tools = getattr(prompts, "STATIC_TOOLS", None)

    host_start = sample_host_resources()
    check_resource_guard_or_abort(host_start)

    run_meta = {
        "mode": args.mode,
        "conditions": conditions,
        "num_planned_jobs": len(explicit_jobs),
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "model": args.model,
        "server": socket.gethostname(),
        "tmux_session": os.environ.get("TMUX_SESSION_NAME", ""),
        "workdir": str(ROOT_DIR),
        "user": os.environ.get("USER", "root"),
    }

    print(
        f"[eval_libero] mode={args.mode} jobs={len(explicit_jobs)} out={out_dir}",
        flush=True,
    )
    print(
        f"[eval_libero] Host start: GPU0={host_start.get('gpu0_util_pct')}% "
        f"VRAM={host_start.get('gpu0_mem_used_mib')}/{host_start.get('gpu0_mem_total_mib')}MiB "
        f"RAM={host_start.get('ram_used_pct')}% SHM={host_start.get('shm_used_pct_cap')}%",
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
                    stop_on_env_success=not args.no_stop_on_env_success,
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

            host_snap = sample_host_resources()
            check_resource_guard_or_abort(host_snap)

            ep_seed = int(args.seed) + tid * 100 + init_id
            env = None
            hud = None
            t0 = time.perf_counter()
            try:
                env = _construct_env(LiberoHarnessEnv, sname, tid, init_id, ep_seed)
                perception = _construct_perception(Libero3DPerception, env)
                instruction = _extract_task_instruction(env, sname, tid)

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
                # Condition-specific prompt & tool schema (1 / 4 / 8 phases) for clean ablations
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
                diag = diagnose_episode(ep_res, env=env, perception=perception)
                rec = ep_res.to_dict()
                rec.update({
                    "condition": cond,
                    "suite": sname,
                    "task_id": tid,
                    "init_state_id": init_id,
                    "seed": ep_seed,
                    "diagnosis": diag,
                    "episode_file": str(ep_file),
                    "host_snapshot": sample_host_resources(),
                })
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                tb = traceback.format_exc()
                print(f"  [ERROR {cond}] {sname} task={tid} init={init_id}: {exc}\n{tb}", flush=True)
                rec = {
                    "condition": cond,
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
                    "episode_file": str(ep_file),
                }
            finally:
                if env is not None and hasattr(env, "close"):
                    try:
                        env.close()
                    except Exception:
                        pass

            # Atomic write so parallel coordinator never reads partial JSON
            tmp_ep = ep_file.with_suffix(".json.tmp")
            tmp_ep.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_ep.replace(ep_file)
            all_records.append(rec)

            print(
                f"    -> env_success={rec['env_success']} turns={rec['total_turns']} wall={rec['total_wall_s']:.2f}s "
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
                    host_start=host_start,
                    host_end=sample_host_resources(),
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

    host_end = sample_host_resources()
    summary = write_summary_and_report(
        out_dir,
        all_records,
        run_meta=run_meta,
        host_start=host_start,
        host_end=host_end,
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
    p = argparse.ArgumentParser(description="Skydive-RUA LIBERO Benchmark & Ablation Runner")
    p.add_argument("--mode", choices=["smoke", "benchmark", "ablation", "single"], default="smoke")
    p.add_argument("--suite", default="libero_spatial", help="LIBERO suite name or 'all4'")
    p.add_argument("--tasks", default="auto", help="Task IDs: 'auto', 'all', '0,1,2', or '0-4'")
    p.add_argument("--trials", type=int, default=1, help="Number of init states per task")
    p.add_argument(
        "--suite-spec",
        default=None,
        help="Multi-suite spec, e.g. 'libero_spatial:0-9:2,libero_object:0-9:2,libero_goal:0-9:2,libero_10:0-9:2'",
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
    p.add_argument("--max-tokens", type=int, default=700)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="openai/gpt-6.2-astra")
    p.add_argument("--workers", type=int, default=1, help="Number of parallel subprocess workers")
    p.add_argument("--worker-job-file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--skip-report-write", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--save-videos", action="store_true", help="Export HUD MP4 videos")
    p.add_argument("--video-limit", type=int, default=3, help="Max videos per condition (0=unlimited)")
    p.add_argument("--resume", action="store_true", help="Skip already-completed episode JSONs in output-dir")
    p.add_argument("--recompute-report", action="store_true", help="Recompute summary.json + report.md from saved episodes")
    p.add_argument("--no-stop-on-env-success", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()

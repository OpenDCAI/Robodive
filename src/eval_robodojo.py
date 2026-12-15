"""Skydive-RUA Unified RoboDojo Benchmark & Ablation Runner (Real2Real · Zero Sim Oracle).

Supports BOTH KML 5000P (`openai/gpt-6.2-astra` -> `ASTRA_PROFILE`) AND 3090 clusters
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
- Crash-safe atomic per-episode JSON saving, `--resume`, `--recompute-report`, and RAM/SHM guard.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import datetime
import inspect
import json
import math
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return HarnessConfig(**filtered)


def build_robodojo_harness_config(
    name: str,
    *,
    max_turns: int = 12,
    max_tokens: int = 1000,
    enable_midflight_hotswap: bool = False,
    loop_mode: str = "streaming_v4",
    verbose: bool = False,
) -> HarnessConfig:
    """Build a unified `HarnessConfig` for RoboDojo supporting `streaming_v4` & `async_3clock`."""
    use_async = (loop_mode == "async_3clock") or (name in ("C0_skydive_v5_async_3clock", "v5_async_3clock"))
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
        enable_midflight_hotswap=bool(enable_midflight_hotswap),
        enable_async_3clock=bool(use_async),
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


def check_vision_url(url: str, timeout_s: float = 3.0) -> bool:
    health_url = url.rstrip("/") + "/health"
    try:
        req = urllib.request.Request(health_url, method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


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
        if dimension and inventory_names:
            task_names = inventory_names
        elif mode == "smoke":
            task_names = list(DEFAULT_SMOKE_TASKS)
        else:
            task_names = list(DEFAULT_BENCHMARK_TASKS)
    else:
        task_names = [t.strip() for t in raw.split(",") if t.strip()]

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


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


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
    for k in ("server_url", "vision_server_url", "endpoint", "url"):
        if k in params:
            kwargs[k] = vision_server_url
            break
    perc = VisualRGBDPerception(**kwargs)
    if hasattr(perc, "set_task_instruction"):
        perc.set_task_instruction(task_instruction)
    elif hasattr(perc, "set_concepts") and concepts is not None:
        perc.set_concepts(concepts)
    return perc


def diagnose_episode(ep_result: EpisodeResult, robodojo_score: float) -> Dict[str, Any]:
    diag: Dict[str, Any] = {
        "env_success": ep_result.env_success,
        "robodojo_score": round(float(robodojo_score), 2),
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
    if robodojo_score > 0.0:
        cats.append(f"PARTIAL_SCORE_{robodojo_score:.0f}")

    diag["categories"] = cats
    diag["summary"] = ", ".join(cats) if cats else "GOAL_NOT_MET"
    return diag


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report (Unified Schema + RoboDojo Score 0..100)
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
    n = len(records)
    if n == 0:
        return {"n_episodes": 0}

    env_succ = sum(1 for r in records if r.get("env_success"))
    strict_succ = sum(1 for r in records if r.get("strict_finish_success"))
    scores = [float(r.get("robodojo_score", 100.0 if r.get("env_success") else 0.0)) for r in records]
    succ_records = [r for r in records if r.get("env_success")]

    all_turns: List[Dict[str, Any]] = []
    for r in records:
        all_turns.extend(r.get("turns") or [])

    vlm_ms = [float(t.get("vlm_wall_ms") or 0.0) for t in all_turns if float(t.get("vlm_wall_ms") or 0.0) > 0]
    ttft_ms = [float(t.get("vlm_ttft_ms") or 0.0) for t in all_turns if float(t.get("vlm_ttft_ms") or 0.0) > 0]
    vis_ms = [float(t.get("visible_pause_ms") or 0.0) for t in all_turns]
    perc_ms = [float(t.get("perception_ms") or 0.0) for t in all_turns if float(t.get("perception_ms") or 0.0) > 0]
    prev_ms = [float(t.get("preview_ms") or 0.0) for t in all_turns if float(t.get("preview_ms") or 0.0) > 0]

    prompt_toks = sum(int(t.get("prompt_tokens") or 0) for t in all_turns)
    cached_toks = sum(int(t.get("cached_tokens") or 0) for t in all_turns)

    by_dim: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_dim[str(r.get("dimension") or "unknown")].append(r)
        by_task[str(r.get("task_name") or "unknown")].append(r)

    per_dimension = []
    for dname in sorted(by_dim.keys(), key=lambda d: (DIMENSION_ORDER.index(d) if d in DIMENSION_ORDER else 99, d)):
        items = by_dim[dname]
        ds = sum(1 for x in items if x.get("env_success"))
        per_dimension.append(
            {
                "dimension": dname,
                "n_episodes": len(items),
                "env_success_count": ds,
                "env_success_rate": round(ds / len(items), 4),
                "avg_robodojo_score": round(_mean([float(x.get("robodojo_score", 0.0)) for x in items]), 2),
                "avg_turns": round(_mean([float(x.get("total_turns", 0)) for x in items]), 2),
                "avg_wall_s": round(_mean([float(x.get("total_wall_s", 0.0)) for x in items]), 2),
            }
        )

    per_task = []
    for tname in sorted(by_task.keys()):
        items = by_task[tname]
        ts = sum(1 for x in items if x.get("env_success"))
        per_task.append(
            {
                "task_name": tname,
                "dimension": items[0].get("dimension", "unknown"),
                "task_instruction": items[0].get("task_instruction", ""),
                "n_trials": len(items),
                "env_success_count": ts,
                "env_success_rate": round(ts / len(items), 4),
                "avg_robodojo_score": round(_mean([float(x.get("robodojo_score", 0.0)) for x in items]), 2),
                "avg_turns": round(_mean([float(x.get("total_turns", 0)) for x in items]), 2),
                "avg_wall_s": round(_mean([float(x.get("total_wall_s", 0.0)) for x in items]), 2),
                "avg_vlm_wall_ms": round(_mean([float(x.get("avg_vlm_wall_ms", 0.0)) for x in items]), 1),
                "failure_summaries": [
                    (x.get("diagnosis") or {}).get("summary", "") for x in items if not x.get("env_success")
                ],
            }
        )

    return {
        "n_episodes": n,
        "env_success_count": env_succ,
        "env_success_rate": round(env_succ / n, 4),
        "strict_finish_success_count": strict_succ,
        "strict_finish_success_rate": round(strict_succ / n, 4),
        "avg_robodojo_score": round(_mean(scores), 2),
        "avg_turns": round(_mean([float(r.get("total_turns", 0)) for r in records]), 2),
        "avg_wall_s": round(_mean([float(r.get("total_wall_s", 0.0)) for r in records]), 2),
        "avg_success_wall_s": round(_mean([float(r.get("total_wall_s", 0.0)) for r in succ_records]), 2),
        "p50_wall_s": round(_pct([float(r.get("total_wall_s", 0.0)) for r in records], 0.50), 2),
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
) -> Dict[str, Any]:
    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cond[str(r.get("condition", "A2_skydive_rua_full"))].append(r)

    summary: Dict[str, Any] = {
        "benchmark": "RoboDojo",
        "run_meta": run_meta,
        "system_start": sys_start,
        "system_end": sys_end,
        "conditions": {c: aggregate_records(recs) for c, recs in sorted(by_cond.items())},
    }
    _atomic_write_json(out_dir / "summary.json", summary)

    lines: List[str] = [
        "# Skydive-RUA RoboDojo Benchmark Report (Zero Sim Oracle · `allow_sim_oracle=False`)",
        "",
        f"- **Model**: `{run_meta.get('model')}` (profile: `{run_meta.get('model_profile')}`)",
        f"- **Loop Mode**: `{run_meta.get('loop_mode')}` | **Perception**: `{run_meta.get('perception_mode')}`",
        f"- **Env Config**: `{run_meta.get('env_cfg_type')}` | **Seed**: `{run_meta.get('seed')}`",
        f"- **Generated**: `{datetime.datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## Overall Summary",
        "",
        "| Condition | Episodes | Completion Rate | Avg RoboDojo Score | Avg Wall (s) | Avg Turns | VLM Wall (ms) | Cache Hit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c, s in summary["conditions"].items():
        lat = s["latency_ms"]
        pc = s["prompt_cache"]
        lines.append(
            f"| `{c}` | {s['n_episodes']} | **{s['env_success_count']}/{s['n_episodes']} ({s['env_success_rate']*100:.1f}%)** "
            f"| **{s['avg_robodojo_score']:.1f}** | {s['avg_wall_s']:.2f} | {s['avg_turns']:.2f} "
            f"| {lat['vlm_wall_mean']:.0f} | {pc['hit_ratio']*100:.1f}% |"
        )

    for c, s in summary["conditions"].items():
        lines.extend(
            [
                "",
                f"## Per-Task Breakdown (`{c}`)",
                "",
                "| Task | Dimension | Trials | CR | Avg Score | Avg Wall (s) | Avg Turns | Failures |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for t in s.get("per_task", []):
            fails = "; ".join(f for f in t.get("failure_summaries", []) if f) or "-"
            lines.append(
                f"| `{t['task_name']}` | `{t['dimension']}` | {t['n_trials']} "
                f"| {t['env_success_count']}/{t['n_trials']} ({t['env_success_rate']*100:.0f}%) "
                f"| {t['avg_robodojo_score']:.1f} | {t['avg_wall_s']:.2f} | {t['avg_turns']:.2f} | {fails} |"
            )

    report_path = out_dir / "report.md"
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

    def __init__(self, env: Any, dispatch_queue: "queue.Queue[Any]", main_tid: int) -> None:
        allowed_attrs = self._ALLOWED_ATTRS
        allowed_methods = self._ALLOWED_METHODS
        optional_absent = self._OPTIONAL_ABSENT_ATTRS

        def _call_on_main(fn: Any, *args: Any, **kwargs: Any) -> Any:
            if threading.get_ident() == main_tid:
                return fn(*args, **kwargs)
            fut: concurrent.futures.Future = concurrent.futures.Future()
            dispatch_queue.put((fn, args, kwargs, fut))
            return fut.result()

        def _dispatch(name: str) -> Any:
            if name in allowed_attrs:
                return getattr(env, name)
            if name == "tcp_pose":
                return _call_on_main(env.get_tcp_pose)
            if name in allowed_methods:
                attr = getattr(env, name)
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    return _call_on_main(attr, *args, **kwargs)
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
) -> Any:
    """Run an `async def` episode coroutine on a worker thread while servicing `env.*` on main thread."""
    dispatch_q: "queue.Queue[Any]" = queue.Queue()
    main_tid = threading.get_ident()
    proxy = _MainThreadEnvProxy(env, dispatch_q, main_tid)
    outcome_box: Dict[str, Any] = {}
    sentinel = object()

    def _worker() -> None:
        try:
            coro = coro_factory(proxy)
            if inspect.isawaitable(coro):
                outcome_box["result"] = asyncio.run(coro)
            else:
                outcome_box["result"] = coro
        except BaseException as exc:
            outcome_box["error"] = exc
        finally:
            dispatch_q.put(sentinel)

    worker = threading.Thread(target=_worker, name="skydive-episode-asyncio", daemon=True)
    worker.start()

    while True:
        item = dispatch_q.get()
        if item is sentinel:
            break
        fn, args, kwargs, fut = item
        try:
            res = fn(*args, **kwargs)
            fut.set_result(res)
        except BaseException as exc:
            fut.set_exception(exc)

    worker.join()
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
) -> Dict[str, Any]:
    import prompts
    from vlm_client import select_reasoning_effort

    t0 = time.perf_counter()
    env.reset(layout_id=layout_id)
    instruction = env.task_instruction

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
            config=cfg,
            system_prompt=cond_system_prompt,
            tools=cond_tools,
            select_effort_fn=select_reasoning_effort,
            hud=hud,
        )

    ep_res = _run_coro_with_main_thread_env(env, _episode_coro)

    # STRICTLY EXTERNAL post-episode RoboDojo evaluation on the FROZEN policy-terminal state
    # (zero post-policy actuation before grading; any homing required by a task belongs inside the policy)
    outcome = env.evaluate_task_outcome()
    ep_res.env_success = bool(outcome.get("success", False))
    ep_res.strict_finish_success = bool(
        ep_res.env_success and ep_res.finish_status in ("success", "end_after_macro")
    )
    robodojo_score = float(outcome.get("score", 100.0 if ep_res.env_success else 0.0))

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

    diag = diagnose_episode(ep_res, robodojo_score)
    rec = ep_res.to_dict() if hasattr(ep_res, "to_dict") else dict(ep_res.__dict__)
    rec.update(
        {
            "benchmark": "RoboDojo",
            "condition": condition,
            "task_name": task_name,
            "dimension": dimension,
            "layout_id": int(layout_id),
            "task_instruction": instruction,
            "env_success": bool(ep_res.env_success),
            "strict_finish_success": bool(ep_res.strict_finish_success),
            "robodojo_score": round(robodojo_score, 2),
            "robodojo_reward": float(outcome.get("reward", 0.0)),
            "post_grade_park_steps": int(park_steps),
            "episode_wall_s_total": round(time.perf_counter() - t0, 3),
            "diagnosis": diag,
            "video_path": video_path_str,
        }
    )

    ep_path = episode_json_path(out_dir, condition, task_name, layout_id)
    _atomic_write_json(ep_path, rec)
    return rec


def _run_worker_jobs(
    args: argparse.Namespace,
    jobs: List[Tuple[str, str, str, int]],
    vision_url: str,
    local_device_id: int,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    from vlm_client import AstraVLMClient

    profile_name = _resolve_model_profile_name(args.model)
    vc_sig = inspect.signature(AstraVLMClient.__init__)
    vc_kwargs: Dict[str, Any] = {}
    if "model" in vc_sig.parameters and args.model:
        vc_kwargs["model"] = args.model
    vlm_client = AstraVLMClient(**vc_kwargs)
    print(
        f"[eval_robodojo][worker dev={local_device_id}] jobs={len(jobs)} "
        f"model={args.model} (profile={profile_name}) loop={args.loop_mode} vision={vision_url}",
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
                for cond, dim, lid in grouped[tname]:
                    check_resource_guard_or_abort(sample_system_resources())
                    ep_path = episode_json_path(out_dir, cond, tname, lid)
                    if args.resume and ep_path.is_file():
                        records.append(json.loads(ep_path.read_text(encoding="utf-8")))
                        continue

                    cfg = build_robodojo_harness_config(
                        cond,
                        max_turns=args.max_turns,
                        max_tokens=args.max_tokens,
                        enable_midflight_hotswap=args.enable_midflight_hotswap,
                        loop_mode=args.loop_mode,
                        verbose=args.verbose,
                    )
                    save_vid = bool(
                        args.save_videos
                        and (args.video_limit == 0 or len(records) < args.video_limit)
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
                        )
                        records.append(rec)
                        print(
                            f"  [{cond}] {tname}:layout{lid:03d} -> "
                            f"success={rec['env_success']} score={rec['robodojo_score']:.1f} "
                            f"wall={rec.get('total_wall_s', 0.0):.2f}s turns={rec.get('total_turns', 0)} "
                            f"status={rec.get('finish_status')}",
                            flush=True,
                        )
                    except Exception as exc:
                        tb = traceback.format_exc()
                        print(f"  [ERROR] {tname}:layout{lid:03d}: {exc}\n{tb}", flush=True)
                        err_rec = {
                            "benchmark": "RoboDojo",
                            "condition": cond,
                            "task_name": tname,
                            "dimension": dim,
                            "layout_id": lid,
                            "env_success": False,
                            "strict_finish_success": False,
                            "robodojo_score": 0.0,
                            "finish_status": "error",
                            "finish_reason": f"{type(exc).__name__}: {exc}",
                            "total_turns": 0,
                            "total_wall_s": 0.0,
                            "turns": [],
                            "diagnosis": {"summary": f"ERROR:{type(exc).__name__}"},
                        }
                        _atomic_write_json(ep_path, err_rec)
                        records.append(err_rec)
            finally:
                env.close()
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
        close_simulation_app()
    return records


def _load_all_saved_records(out_dir: Path) -> List[Dict[str, Any]]:
    ep_root = out_dir / "episodes"
    if not ep_root.is_dir():
        return []
    records: List[Dict[str, Any]] = []
    for p in sorted(ep_root.rglob("*.json")):
        try:
            records.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return records


def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = parse_gpu_list(args.gpus)
    profile_name = _resolve_model_profile_name(args.model)

    run_meta = {
        "benchmark": "RoboDojo",
        "mode": args.mode,
        "loop_mode": args.loop_mode,
        "perception_mode": args.perception_mode,
        "allow_sim_oracle": False,
        "model": args.model,
        "model_profile": profile_name,
        "env_cfg_type": args.env_cfg_type,
        "seed": args.seed,
        "gpus": gpu_ids,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
    }
    sys_start = sample_system_resources(gpu_ids)

    if args.recompute_report:
        recs = _load_all_saved_records(out_dir)
        return write_summary_and_report(
            out_dir, recs, run_meta=run_meta, sys_start=sys_start, sys_end=sys_start
        )

    # Worker subprocess mode
    if args.worker_job_file:
        job_data = json.loads(Path(args.worker_job_file).read_text(encoding="utf-8"))
        jobs = [(j["condition"], j["task_name"], j["dimension"], int(j["layout_id"])) for j in job_data["jobs"]]
        vision_url = str(job_data["vision_server_url"])
        recs = _run_worker_jobs(args, jobs, vision_url, local_device_id=0, out_dir=out_dir)
        return {"n_completed_in_worker": len(recs)}

    # Master mode: resolve episodes and conditions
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

    all_jobs: List[Tuple[str, str, str, int]] = []
    for c in conds:
        for tname, lid in episodes:
            if args.resume and episode_json_path(out_dir, c, tname, lid).is_file():
                continue
            all_jobs.append((c, tname, dim_map.get(tname, "unknown"), lid))

    # Resolve vision URL(s)
    def _vision_url_for_gpu(g: int) -> str:
        if args.vision_server_url:
            return args.vision_server_url
        return f"http://127.0.0.1:{int(args.vision_base_port) + int(g)}"

    if not args.skip_vision_health_check and all_jobs:
        urls_to_check = sorted({_vision_url_for_gpu(g) for g in gpu_ids})
        dead = [u for u in urls_to_check if not check_vision_url(u)]
        if dead:
            raise RuntimeError(
                f"Vision server health check failed for {dead}. Start SAM 3 vision server(s) first "
                f"or pass --vision-server-url / --skip-vision-health-check."
            )

    n_workers = int(args.workers) if int(args.workers) > 0 else len(gpu_ids)
    n_workers = max(1, min(n_workers, max(1, len(all_jobs))))

    if n_workers == 1 or len(all_jobs) <= 1:
        if all_jobs:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
            _run_worker_jobs(
                args, all_jobs, _vision_url_for_gpu(gpu_ids[0]), local_device_id=0, out_dir=out_dir
            )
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
                jf, {"vision_server_url": _vision_url_for_gpu(gpu_id), "jobs": shards[w_idx]}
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
                "--skip-vision-health-check",
                "--worker-job-file",
                str(jf),
                "--skip-report-write",
            ]
            if args.robodojo_repo:
                cmd.extend(["--robodojo-repo", args.robodojo_repo])
            if args.save_videos:
                cmd.extend(["--save-videos", "--video-limit", str(args.video_limit)])
            if args.resume:
                cmd.append("--resume")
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

        failed = []
        for gpu_id, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((gpu_id, rc))
        if failed:
            print(f"[eval_robodojo] WARNING: worker failures={failed}", flush=True)

    if args.skip_report_write:
        return {"ok": True}

    all_records = _load_all_saved_records(out_dir)
    sys_end = sample_system_resources(gpu_ids)
    summary = write_summary_and_report(
        out_dir, all_records, run_meta=run_meta, sys_start=sys_start, sys_end=sys_end
    )
    print(f"\n[eval_robodojo] DONE! Wrote {out_dir / 'summary.json'} and {out_dir / 'report.md'}", flush=True)
    for c, s in summary["conditions"].items():
        print(
            f"  SUMMARY {c}: CR={s['env_success_count']}/{s['n_episodes']} ({s['env_success_rate']*100:.1f}%) "
            f"| score={s['avg_robodojo_score']:.1f} | wall={s['avg_wall_s']:.2f}s | turns={s['avg_turns']:.2f}",
            flush=True,
        )
    return summary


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
    p.add_argument("--save-videos", action="store_true")
    p.add_argument("--video-limit", type=int, default=3)
    p.add_argument("--resume", action="store_true")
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
    run_all(args)


if __name__ == "__main__":
    main()

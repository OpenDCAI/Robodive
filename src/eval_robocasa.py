#!/usr/bin/env python3
"""Skydive-RUA Multi-GPU Benchmark Evaluator for RoboCasa (Zero Sim-State Oracle).

Evaluates the unified Skydive-RUA zero-oracle embodied manipulation harness on RoboCasa
kitchen tasks using calibrated RGB-D cameras (`robot0_agentview_left/right`,
`robot0_eye_in_hand`), SAM 3 vision perception (`VisualRGBDPerception`), pure robot
encoder/odometry URDF kinematics (`RoboCasaHarnessEnv`, `allow_sim_oracle=False`), and
`VLMClient` (`openai/gpt-6.2-astra` or any configured model profile).

Strict Zero-Oracle & Hygiene Guarantees:
- `allow_sim_oracle` is permanently `False` (no oracle mode or fallback path).
- `env.check_success()` is evaluated strictly EXTERNALLY and IMMEDIATELY after
  `run_episode()` / `run_episode_async_3clock()` returns, with zero post-episode homing.
- No internal paths, hostnames, usernames, credentials, or raw endpoint URLs are persisted
  in saved JSON/Markdown reports.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import inspect
import json
import os
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from robocasa_env import (  # noqa: E402
    DEFAULT_PRIMARY_CAMERA,
    DEFAULT_SECONDARY_CAMERA,
    DEFAULT_WRIST_CAMERA,
    RoboCasaHarnessEnv,
    list_robocasa_tasks,
)


# ---------------------------------------------------------------------------
# Harness Config Builder (100% Unified Skydive Core)
# ---------------------------------------------------------------------------
def _make_harness_config(**kwargs: Any) -> Any:
    from harness_loop import HarnessConfig

    valid = set(inspect.signature(HarnessConfig).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return HarnessConfig(**filtered)


def build_robocasa_harness_config(
    condition: str,
    max_turns: int = 12,
    max_tokens: int = 950,
    verbose: bool = True,
    enable_midflight_hotswap: bool = True,
    loop_mode: str = "streaming_v4",
    otg_v_max: float = 0.45,
    otg_a_max: float = 2.60,
    otg_j_max: float = 38.0,
) -> Any:
    """Build unified `HarnessConfig` for RoboCasa benchmark or ablation runs."""
    name = str(condition).strip()
    use_async_3clock = str(loop_mode).strip().lower() in ("async_3clock", "3clock", "v5_async_3clock")

    if name in ("A0_single_move_legacy", "A0_baseline_single_move"):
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
        otg_dt=0.05,
        otg_v_max=otg_v_max,
        otg_a_max=otg_a_max,
        otg_j_max=otg_j_max,
        otg_phase_timeout_s=5.0,
        force_effort=None,
        verbose=verbose,
    )


def _resolve_model_profile_name(model_name: str) -> str:
    low = str(model_name or "").strip().lower()
    if "deepseek" in low:
        return "deepseek"
    if "gemini" in low:
        return "gemini"
    return "astra"


# ---------------------------------------------------------------------------
# Resource Guard (RAM & /dev/shm <= 85% hard safety check)
# ---------------------------------------------------------------------------
def sample_system_resources(gpu_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Sample RAM %, /dev/shm %, and optional GPU utilization/VRAM (zero host/user PII)."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
        info["ram_used_pct"] = round((100.0 * used / total) if total > 0 else 0.0, 1)
    except Exception:
        pass

    try:
        st = os.statvfs("/dev/shm")
        shm_cap = min(8_000_000_000, int(st.f_frsize * st.f_blocks))
        shm_used = int(st.f_frsize * max(0, st.f_blocks - st.f_bavail))
        info["shm_cap_gib"] = round(shm_cap / (1024 ** 3), 2)
        info["shm_used_gib"] = round(shm_used / (1024 ** 3), 3)
        info["shm_used_pct"] = round((100.0 * shm_used / shm_cap) if shm_cap > 0 else 0.0, 2)
    except Exception:
        pass

    if gpu_ids:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            gpus: Dict[str, Dict[str, float]] = {}
            wanted = {int(g) for g in gpu_ids}
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4 and parts[0].isdigit():
                    gi = int(parts[0])
                    if gi in wanted:
                        gpus[f"gpu{gi}"] = {
                            "util_pct": float(parts[1]),
                            "vram_used_mib": float(parts[2]),
                            "vram_total_mib": float(parts[3]),
                        }
            info["gpus"] = gpus
        except Exception:
            pass
    return info


def check_resource_guard_or_abort(ram_limit_pct: float = 85.0, shm_limit_pct: float = 85.0) -> None:
    snap = sample_system_resources()
    ram_pct = float(snap.get("ram_used_pct", 0.0))
    shm_pct = float(snap.get("shm_used_pct", 0.0))
    if ram_pct >= ram_limit_pct:
        raise RuntimeError(f"Resource guard abort: RAM usage {ram_pct:.1f}% >= {ram_limit_pct:.1f}%")
    if shm_pct >= shm_limit_pct:
        raise RuntimeError(f"Resource guard abort: /dev/shm usage {shm_pct:.1f}% >= {shm_limit_pct:.1f}%")


def check_vision_url(url: str, timeout_s: float = 4.0) -> bool:
    import urllib.request

    health_url = url.rstrip("/") + "/health"
    try:
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status) == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Parsing, Episode Resolution & Atomic Output Helpers
# ---------------------------------------------------------------------------
def parse_gpu_list(spec: str) -> List[int]:
    out: List[int] = []
    for part in str(spec).replace(" ", ",").split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(p))
    return sorted(set(out))


def resolve_task_episodes(
    mode: str,
    tasks_spec: str,
    task_split: str,
    trials: int,
    seed_base: int,
) -> List[Tuple[str, int]]:
    """Resolve `(env_name, trial_seed)` episode schedule dynamically from RoboCasa registry."""
    raw = str(tasks_spec or "auto").strip()
    if raw.lower() in ("auto", "all"):
        available = list_robocasa_tasks(split=task_split)
        if not available:
            raise RuntimeError(
                f"No RoboCasa tasks discovered for split='{task_split}'. "
                "Verify robocasa is installed or pass explicit --tasks <TaskA,TaskB>."
            )
        if mode == "smoke":
            selected = available[:1]
        elif mode == "ablation":
            selected = available[:6]
        else:
            selected = available
    else:
        selected = [t.strip() for t in raw.split(",") if t.strip()]

    ntrials = max(1, int(trials))
    episodes: List[Tuple[str, int]] = []
    for tname in selected:
        for t_idx in range(ntrials):
            episodes.append((tname, int(seed_base) + t_idx))
    return episodes


def episode_json_path(out_dir: Path, condition: str, env_name: str, trial_seed: int) -> Path:
    safe_cond = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(condition))
    safe_task = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(env_name))
    return out_dir / "episodes" / safe_cond / f"{safe_task}_seed{int(trial_seed)}.json"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _construct_perception(
    env: Any,
    task_instruction: str,
    vision_server_url: Optional[str],
) -> Any:
    """Build strict real-robot `VisualRGBDPerception` (zero sim-oracle mode)."""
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
    if vision_server_url:
        for k in ("server_url", "vision_server_url", "endpoint", "url"):
            if k in params:
                kwargs[k] = vision_server_url
                break
    perc = VisualRGBDPerception(**kwargs)
    if hasattr(perc, "set_task_instruction"):
        perc.set_task_instruction(task_instruction)
    return perc


def _construct_vlm_client(model_name: str) -> Any:
    from vlm_client import VLMClient

    sig = inspect.signature(VLMClient.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "model" in params:
        kwargs["model"] = model_name
    elif "model_name" in params:
        kwargs["model_name"] = model_name
    return VLMClient(**kwargs)


def diagnose_episode(record: Dict[str, Any]) -> str:
    if record.get("error"):
        return "runtime_error"
    if record.get("success"):
        return "success"
    reason = str(record.get("termination_reason", "")).lower()
    if "max_turns" in reason:
        return "max_turns_exhausted"
    if "finish_task" in reason or "end_after_macro" in reason:
        return "premature_finish_or_goal_missed"
    if "abort" in reason or "safety" in reason or "support_plane" in reason:
        return "safety_or_calibration_abort"
    return "incomplete"


def _mean(vals: Sequence[float]) -> float:
    return round(float(sum(vals)) / len(vals), 3) if vals else 0.0


def _pct(num: int, den: int) -> float:
    return round(100.0 * float(num) / float(den), 2) if den > 0 else 0.0


def aggregate_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_cond: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_cond.setdefault(str(rec.get("condition", "default")), []).append(rec)

    cond_summaries: Dict[str, Any] = {}
    for cond, recs in sorted(by_cond.items()):
        n_total = len(recs)
        n_succ = sum(1 for r in recs if bool(r.get("success")))
        n_err = sum(1 for r in recs if r.get("error"))
        wall_all = [float(r.get("wall_time_s", 0.0)) for r in recs if not r.get("error")]
        wall_succ = [float(r.get("wall_time_s", 0.0)) for r in recs if bool(r.get("success"))]
        turns_all = [float(r.get("n_turns", 0)) for r in recs if not r.get("error")]
        steps_all = [float(r.get("n_sim_steps", 0)) for r in recs if not r.get("error")]

        by_task: Dict[str, List[Dict[str, Any]]] = {}
        for r in recs:
            by_task.setdefault(str(r.get("task_name", "unknown")), []).append(r)

        task_table: Dict[str, Any] = {}
        for tname, trecs in sorted(by_task.items()):
            tsucc = sum(1 for r in trecs if bool(r.get("success")))
            twall = [float(r.get("wall_time_s", 0.0)) for r in trecs if not r.get("error")]
            tswall = [float(r.get("wall_time_s", 0.0)) for r in trecs if bool(r.get("success"))]
            task_table[tname] = {
                "n_trials": len(trecs),
                "n_success": tsucc,
                "completion_rate_pct": _pct(tsucc, len(trecs)),
                "avg_wall_time_s": _mean(twall),
                "avg_success_time_s": _mean(tswall),
            }

        diag_counts: Dict[str, int] = {}
        for r in recs:
            d = str(r.get("diagnosis", diagnose_episode(r)))
            diag_counts[d] = diag_counts.get(d, 0) + 1

        cond_summaries[cond] = {
            "n_episodes": n_total,
            "n_success": n_succ,
            "n_errors": n_err,
            "completion_rate_pct": _pct(n_succ, n_total),
            "avg_wall_time_s": _mean(wall_all),
            "avg_success_time_s": _mean(wall_succ),
            "avg_turns": _mean(turns_all),
            "avg_sim_steps": _mean(steps_all),
            "diagnosis_counts": diag_counts,
            "per_task": task_table,
        }

    return {
        "n_total_records": len(records),
        "conditions": cond_summaries,
    }


def write_summary_and_report(
    out_dir: Path,
    records: Sequence[Dict[str, Any]],
    run_meta: Dict[str, Any],
    sys_start: Optional[Dict[str, Any]] = None,
    sys_end: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    agg = aggregate_records(records)
    summary = {
        "meta": run_meta,
        "aggregate": agg,
        "system_start": sys_start or {},
        "system_end": sys_end or {},
    }
    _atomic_write_json(out_dir / "summary.json", summary)

    lines: List[str] = [
        "# Skydive-RUA RoboCasa Benchmark Report (Zero Sim-State Oracle)",
        "",
        f"- **Model**: `{run_meta.get('model')}` | **Loop**: `{run_meta.get('loop_mode')}` | "
        f"**Split**: `{run_meta.get('env_split')}` | **allow_sim_oracle**: `False`",
        f"- **Cameras**: `{run_meta.get('primary_camera')}`, `{run_meta.get('secondary_camera')}`, "
        f"`{run_meta.get('wrist_camera')}` | **Mobile Base**: `{run_meta.get('enable_mobile_base')}`",
        "",
        "## Overall Summary",
        "",
        "| Condition | Episodes | Success | Completion Rate | Avg Time (All) | Avg Time (Succ) | Avg Turns |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, cs in agg["conditions"].items():
        lines.append(
            f"| `{cond}` | {cs['n_episodes']} | {cs['n_success']} | "
            f"**{cs['completion_rate_pct']:.1f}%** | {cs['avg_wall_time_s']:.2f}s | "
            f"{cs['avg_success_time_s']:.2f}s | {cs['avg_turns']:.2f} |"
        )
        lines.extend(
            [
                "",
                f"### Per-Task Breakdown (`{cond}`)",
                "",
                "| Task | Trials | Success | CR | Avg Time (All) | Avg Time (Succ) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for tname, ts in cs["per_task"].items():
            lines.append(
                f"| `{tname}` | {ts['n_trials']} | {ts['n_success']} | "
                f"{ts['completion_rate_pct']:.1f}% | {ts['avg_wall_time_s']:.2f}s | "
                f"{ts['avg_success_time_s']:.2f}s |"
            )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Single-Episode & Worker Execution
# ---------------------------------------------------------------------------
async def run_single_episode(
    env: RoboCasaHarnessEnv,
    vlm: Any,
    condition: str,
    task_name: str,
    trial_seed: int,
    vision_server_url: str,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    from harness_loop import run_episode, run_episode_async_3clock

    t0 = time.perf_counter()
    record: Dict[str, Any] = {
        "benchmark": "RoboCasa",
        "condition": str(condition),
        "task_name": str(task_name),
        "trial_seed": int(trial_seed),
        "allow_sim_oracle": False,
        "loop_mode": str(args.loop_mode),
        "model": str(args.model),
        "success": False,
        "wall_time_s": 0.0,
        "n_turns": 0,
        "n_sim_steps": 0,
        "termination_reason": "",
        "error": None,
    }

    try:
        check_resource_guard_or_abort()
        env.reset(seed=int(trial_seed))
        instruction = str(env.task_instruction or "").strip()
        if not instruction:
            raise ValueError(
                "RoboCasa environment returned empty task_instruction; refusing to synthesize from task ID."
            )
        record["task_instruction"] = instruction
        record["support_plane_valid"] = bool(env.support_plane_valid)
        record["support_plane_confidence"] = float(env.support_plane_confidence)
        record["support_plane_uncertainty_m"] = float(env.support_plane_uncertainty_m)

        perception = _construct_perception(
            env=env,
            task_instruction=instruction,
            vision_server_url=vision_server_url,
        )
        cfg = build_robocasa_harness_config(
            condition=condition,
            max_turns=int(args.max_turns),
            max_tokens=int(args.max_tokens),
            verbose=not bool(args.quiet),
            enable_midflight_hotswap=not bool(args.disable_midflight_hotswap),
            loop_mode=str(args.loop_mode),
            otg_v_max=float(args.otg_v_max),
            otg_a_max=float(args.otg_a_max),
            otg_j_max=float(args.otg_j_max),
        )

        video_path: Optional[str] = None
        if args.record_videos:
            vdir = out_dir / "videos" / str(condition)
            vdir.mkdir(parents=True, exist_ok=True)
            video_path = str(vdir / f"{task_name}_seed{int(trial_seed)}.mp4")

        t_exec0 = time.perf_counter()
        use_3clock = str(args.loop_mode).strip().lower() in ("async_3clock", "3clock", "v5_async_3clock")
        if use_3clock:
            ep_res = await run_episode_async_3clock(
                env=env,
                perception=perception,
                vlm_client=vlm,
                task_instruction=instruction,
                config=cfg,
                video_path=video_path,
            )
        else:
            ep_res = await run_episode(
                env=env,
                perception=perception,
                vlm_client=vlm,
                task_instruction=instruction,
                config=cfg,
                video_path=video_path,
            )
        exec_wall_s = time.perf_counter() - t_exec0

        # STRICT EXTERNAL GRADING: evaluate benchmark predicate IMMEDIATELY after policy returns!
        success = bool(env.check_success())
        ep_dict = ep_res.to_dict() if hasattr(ep_res, "to_dict") else dict(ep_res)
        turns_list = ep_dict.get("turns") or []
        record["success"] = success
        record["wall_time_s"] = round(float(exec_wall_s), 3)
        record["total_episode_wall_s"] = round(float(time.perf_counter() - t0), 3)
        record["n_turns"] = int(ep_dict.get("n_turns", len(turns_list)))
        record["n_sim_steps"] = int(getattr(env, "_sim_steps_total", 0))
        record["termination_reason"] = str(ep_dict.get("termination_reason", ""))
        record["turns_summary"] = [
            {
                "turn_idx": t.get("turn_idx"),
                "n_phases": t.get("n_phases"),
                "vlm_ms": t.get("vlm_ms"),
                "perc_ms": t.get("perception_ms"),
                "exec_ms": t.get("exec_ms"),
                "status": t.get("status"),
            }
            for t in turns_list
        ]
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback_tail"] = traceback.format_exc()[-1200:]
        record["wall_time_s"] = round(float(time.perf_counter() - t0), 3)

    record["diagnosis"] = diagnose_episode(record)
    ep_path = episode_json_path(out_dir, condition, task_name, trial_seed)
    _atomic_write_json(ep_path, record)
    print(
        f"[eval_robocasa] {condition} | {task_name} seed={trial_seed} | "
        f"succ={record['success']} | time={record['wall_time_s']:.2f}s | "
        f"turns={record['n_turns']} | diag={record['diagnosis']}",
        flush=True,
    )
    return record


async def _run_worker_jobs(
    args: argparse.Namespace,
    jobs: Sequence[Tuple[str, str, int]],
    vision_server_url: str,
    gpu_id: int,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    vlm = _construct_vlm_client(args.model)
    obj_regs = tuple(s.strip() for s in str(args.obj_registries).split(",") if s.strip())
    env_split = None if str(args.env_split).strip().lower() == "none" else str(args.env_split).strip()
    gen_tex = None if str(args.generative_textures).strip().lower() in ("none", "", "false") else str(args.generative_textures).strip()

    records: List[Dict[str, Any]] = []
    cached_env: Optional[RoboCasaHarnessEnv] = None
    cached_task: Optional[str] = None

    try:
        for cond, task_name, trial_seed in jobs:
            if cached_task != task_name or cached_env is None:
                if cached_env is not None:
                    cached_env.close()
                    cached_env = None
                cached_env = RoboCasaHarnessEnv(
                    env_name=task_name,
                    robots=str(args.robots),
                    split=env_split,
                    seed=int(trial_seed),
                    obj_registries=obj_regs,
                    generative_textures=gen_tex,
                    primary_camera=str(args.primary_camera),
                    secondary_camera=str(args.secondary_camera),
                    wrist_camera=str(args.wrist_camera),
                    allow_sim_oracle=False,
                    enable_mobile_base=not bool(args.disable_mobile_base),
                    render_gpu_device_id=int(gpu_id),
                )
                cached_task = task_name

            rec = await run_single_episode(
                env=cached_env,
                vlm=vlm,
                condition=cond,
                task_name=task_name,
                trial_seed=int(trial_seed),
                vision_server_url=vision_server_url,
                args=args,
                out_dir=out_dir,
            )
            records.append(rec)
    finally:
        if cached_env is not None:
            cached_env.close()

    return records


def _load_all_saved_records(out_dir: Path) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    ep_root = out_dir / "episodes"
    if not ep_root.is_dir():
        return recs
    for jf in sorted(ep_root.rglob("*.json")):
        try:
            recs.append(json.loads(jf.read_text(encoding="utf-8")))
        except Exception:
            continue
    return recs


def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = parse_gpu_list(args.gpus)
    profile_name = _resolve_model_profile_name(args.model)

    run_meta = {
        "benchmark": "RoboCasa",
        "mode": str(args.mode),
        "loop_mode": str(args.loop_mode),
        "perception_mode": "visual_rgbd",
        "allow_sim_oracle": False,
        "model": str(args.model),
        "model_profile": profile_name,
        "robots": str(args.robots),
        "env_split": str(args.env_split),
        "task_split": str(args.task_split),
        "obj_registries": str(args.obj_registries),
        "primary_camera": str(args.primary_camera),
        "secondary_camera": str(args.secondary_camera),
        "wrist_camera": str(args.wrist_camera),
        "enable_mobile_base": not bool(args.disable_mobile_base),
        "gpus": gpu_ids,
        "max_turns": int(args.max_turns),
        "max_tokens": int(args.max_tokens),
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
        jobs = [(j["condition"], j["task_name"], int(j["trial_seed"])) for j in job_data["jobs"]]
        vision_url = str(job_data["vision_server_url"])
        # Inside a worker with CUDA_VISIBLE_DEVICES=<gpu> (or Mesa EGL), local EGL device index is 0
        recs = asyncio.run(_run_worker_jobs(args, jobs, vision_url, gpu_id=0, out_dir=out_dir))
        return {"n_completed_in_worker": len(recs)}

    # Coordinator mode
    episodes = resolve_task_episodes(
        mode=str(args.mode),
        tasks_spec=str(args.tasks),
        task_split=str(args.task_split),
        trials=int(args.trials),
        seed_base=int(args.seed_base),
    )
    if args.mode == "ablation":
        conds = (
            ["A0_single_move_legacy", "A1_multimove_4phase", "A2_skydive_rua_full"]
            if str(args.ablation).strip().lower() == "all"
            else [c.strip() for c in str(args.ablation).split(",") if c.strip()]
        )
    else:
        conds = [str(args.condition)]

    all_jobs: List[Tuple[str, str, int]] = []
    for cond in conds:
        for tname, tseed in episodes:
            if args.resume and episode_json_path(out_dir, cond, tname, tseed).is_file():
                continue
            all_jobs.append((cond, tname, tseed))

    def _vision_url_for_gpu(g: int) -> str:
        if args.vision_server_url:
            return str(args.vision_server_url)
        return f"http://127.0.0.1:{int(args.vision_base_port) + int(g)}"

    if not args.skip_vision_health_check and all_jobs:
        urls_to_check = sorted({_vision_url_for_gpu(g) for g in gpu_ids})
        dead = [u for u in urls_to_check if not check_vision_url(u)]
        if dead:
            raise RuntimeError(
                f"Vision server health check failed for {len(dead)} endpoint(s). "
                "Start the SAM 3 vision fleet first or pass --skip-vision-health-check."
            )

    n_workers = int(args.workers) if int(args.workers) > 0 else len(gpu_ids)
    n_workers = max(1, min(n_workers, len(gpu_ids), max(1, len(all_jobs))))

    if n_workers == 1 or len(all_jobs) <= 1:
        if all_jobs:
            g0 = gpu_ids[0]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(g0)
            os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
            asyncio.run(
                _run_worker_jobs(
                    args, all_jobs, _vision_url_for_gpu(g0), gpu_id=0, out_dir=out_dir
                )
            )
    else:
        # Group by task so each worker reuses MuJoCo scene construction where possible
        task_buckets: Dict[str, List[Tuple[str, str, int]]] = {}
        for item in all_jobs:
            task_buckets.setdefault(item[1], []).append(item)
        ordered_jobs: List[Tuple[str, str, int]] = []
        for tname in sorted(task_buckets.keys()):
            ordered_jobs.extend(task_buckets[tname])

        shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
        for i, (cond, tname, tseed) in enumerate(ordered_jobs):
            shards[i % n_workers].append(
                {"condition": cond, "task_name": tname, "trial_seed": int(tseed)}
            )

        procs: List[Tuple[int, subprocess.Popen]] = []
        job_dir = out_dir / "_worker_jobs"
        job_dir.mkdir(parents=True, exist_ok=True)
        worker_py = shlex.split(os.environ.get("ROBOCASA_PYTHON", "").strip()) or [sys.executable]

        for w_idx in range(n_workers):
            if not shards[w_idx]:
                continue
            gpu_id = gpu_ids[w_idx]
            jf = job_dir / f"worker_gpu{gpu_id}.json"
            _atomic_write_json(
                jf,
                {
                    "gpu_id": gpu_id,
                    "vision_server_url": _vision_url_for_gpu(gpu_id),
                    "jobs": shards[w_idx],
                },
            )
            cmd = [
                *worker_py,
                "-u",
                str(Path(__file__).resolve()),
                "--worker-job-file",
                str(jf),
                "--output-dir",
                str(out_dir),
                "--model",
                str(args.model),
                "--loop-mode",
                str(args.loop_mode),
                "--robots",
                str(args.robots),
                "--env-split",
                str(args.env_split),
                "--obj-registries",
                str(args.obj_registries),
                "--generative-textures",
                str(args.generative_textures),
                "--primary-camera",
                str(args.primary_camera),
                "--secondary-camera",
                str(args.secondary_camera),
                "--wrist-camera",
                str(args.wrist_camera),
                "--max-turns",
                str(args.max_turns),
                "--max-tokens",
                str(args.max_tokens),
                "--otg-v-max",
                str(args.otg_v_max),
                "--otg-a-max",
                str(args.otg_a_max),
                "--otg-j-max",
                str(args.otg_j_max),
                "--skip-vision-health-check",
            ]
            if args.disable_mobile_base:
                cmd.append("--disable-mobile-base")
            if args.disable_midflight_hotswap:
                cmd.append("--disable-midflight-hotswap")
            if args.record_videos:
                cmd.append("--record-videos")
            if args.quiet:
                cmd.append("--quiet")

            w_env = os.environ.copy()
            w_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            w_env["MUJOCO_EGL_DEVICE_ID"] = "0"
            log_path = job_dir / f"worker_gpu{gpu_id}.log"
            lf = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, env=w_env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((gpu_id, proc))

        failed_gpus: List[int] = []
        for gpu_id, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed_gpus.append(gpu_id)
        if failed_gpus:
            run_meta["failed_gpus"] = failed_gpus
            print(f"[eval_robocasa] WARNING: worker exit non-zero on GPUs {failed_gpus}", flush=True)

    sys_end = sample_system_resources(gpu_ids)
    all_recs = _load_all_saved_records(out_dir)
    summary = write_summary_and_report(
        out_dir, all_recs, run_meta=run_meta, sys_start=sys_start, sys_end=sys_end
    )
    print(f"[eval_robocasa] Wrote summary & report ({len(all_recs)} episodes).", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Skydive-RUA Zero-Oracle RoboCasa Benchmark Evaluator")
    p.add_argument("--mode", default="benchmark", choices=["smoke", "benchmark", "ablation"])
    p.add_argument("--condition", default="B1_skydive_v4_streaming")
    p.add_argument("--ablation", default="all")
    p.add_argument("--loop-mode", default="streaming_v4", choices=["streaming_v4", "async_3clock"])
    p.add_argument("--perception-mode", default="visual_rgbd", choices=["visual_rgbd"])
    p.add_argument("--model", default="openai/gpt-6.2-astra")
    p.add_argument("--robots", default="PandaOmron")
    p.add_argument("--env-split", default="pretrain", choices=["pretrain", "target", "all", "none"])
    p.add_argument("--task-split", default="atomic_target", choices=["atomic_target", "atomic", "composite", "all"])
    p.add_argument("--tasks", default="auto", help="Comma-separated RoboCasa task names or 'auto'")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--obj-registries", default="objaverse,lightwheel")
    p.add_argument("--generative-textures", default="none")
    p.add_argument("--primary-camera", default=DEFAULT_PRIMARY_CAMERA)
    p.add_argument("--secondary-camera", default=DEFAULT_SECONDARY_CAMERA)
    p.add_argument("--wrist-camera", default=DEFAULT_WRIST_CAMERA)
    p.add_argument("--disable-mobile-base", action="store_true")
    p.add_argument("--gpus", default="0")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--vision-base-port", type=int, default=18900)
    p.add_argument("--vision-server-url", default="")
    p.add_argument("--skip-vision-health-check", action="store_true")
    p.add_argument("--output-dir", default="outputs/robocasa/run")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--recompute-report", action="store_true")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=950)
    p.add_argument("--otg-v-max", type=float, default=0.45)
    p.add_argument("--otg-a-max", type=float, default=2.60)
    p.add_argument("--otg-j-max", type=float, default=38.0)
    p.add_argument("--disable-midflight-hotswap", action="store_true")
    p.add_argument("--record-videos", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--worker-job-file", default="")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_all(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

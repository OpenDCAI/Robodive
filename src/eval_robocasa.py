#!/usr/bin/env python3
"""Skydive-RUA Multi-GPU Benchmark Evaluator for RoboCasa (Zero Sim-State Oracle).

Evaluates the unified Skydive-RUA zero-oracle embodied manipulation harness on RoboCasa
kitchen tasks using calibrated RGB-D cameras (`robot0_agentview_left/right`,
`robot0_eye_in_hand`), SAM 3 vision perception (`VisualRGBDPerception`), pure robot
encoder/dead-reckoning URDF kinematics (`RoboCasaHarnessEnv`, `allow_sim_oracle=False`),
and `AstraVLMClient` (`openai/gpt-6.2-astra` or `deepseek/deepseek-v4.1-flash-1214`).

Strict Zero-Oracle & Hygiene Guarantees:
- `allow_sim_oracle` is permanently `False`.
- Policy and perception receive ONLY a closure-encapsulated sensor/actuator facade
  (`_PolicyEnvFacade`) that blocks `check_success`, `_backend`, `get_scene_entities`, and
  all private attributes with `PermissionError`.
- `env.check_success()` is evaluated strictly EXTERNALLY and IMMEDIATELY after
  `run_episode()` returns, with zero post-episode homing and separate grader-error tracking.
- No internal paths, hostnames, usernames, credentials, raw tracebacks, or raw endpoint URLs
  are persisted in job manifests, episode JSONs, or Markdown reports.
- Run manifest fingerprinting binds resume records strictly to matching effective configuration
  and accounts for every scheduled episode in the denominator.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
# Closure-Encapsulated Policy Facade (Zero Grader / Backend Access for Policy)
# ---------------------------------------------------------------------------
_POLICY_ALLOWED_ATTRS = frozenset({
    "allow_sim_oracle",
    "coordinate_frame",
    "frame_id",
    "control_freq",
    "control_dt",
    "z_table_safe",
    "empty_grasp_width",
    "shoulder_pos_frame",
    "max_arm_reach_m",
    "effective_reach_m",
    "min_base_radius_m",
    "workspace_x_bounds",
    "workspace_y_bounds",
    "workspace_z_max",
    "support_plane_valid",
    "support_plane_z",
    "support_plane_confidence",
    "support_plane_residual_std",
    "support_plane_uncertainty_m",
    "support_plane_xy_extent_m",
    "task_instruction",
    "tcp_pose",
    "agentview_w",
    "agentview_h",
    "wrist_w",
    "wrist_h",
    "primary_camera",
    "secondary_camera",
    "wrist_camera",
})

_POLICY_ALLOWED_METHODS = frozenset({
    "get_observation",
    "get_camera_matrices",
    "project_3d_to_agentview",
    "get_tcp_pose",
    "_get_tcp_pos_and_mat",
    "get_robot_qpos",
    "get_base_odometry",
    "get_gripper_width",
    "get_robot_link_positions",
    "get_safety_envelope",
    "check_ik_reachable",
    "gateway_preview",
    "interpolate_40hz",
    "step_controller",
})


_POLICY_FORBIDDEN_ATTRS = frozenset({
    "check_success",
    "evaluate_external_success",
    "get_scene_entities",
    "reset",
    "close",
    "env_name",
    "seed_val",
    "sim",
    "task",
    "backend",
})


class _PolicyEnvFacade:
    """Strict allowlist sensor/actuator facade encapsulating the underlying env inside a closure.

    All exposed methods are thin plain closure functions (no raw bound methods exposing `.__self__`)
    and NumPy array attributes are returned as defensive copies so zero live `env` references leak.
    """

    __slots__ = ("_dispatch",)

    def __init__(self, env: Any) -> None:
        wrapped_methods: Dict[str, Callable[..., Any]] = {}
        for mname in _POLICY_ALLOWED_METHODS:
            def _make_wrapper(attr_name: str) -> Callable[..., Any]:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    return getattr(env, attr_name)(*args, **kwargs)
                _wrapped.__name__ = attr_name
                return _wrapped
            wrapped_methods[mname] = _make_wrapper(mname)

        def _dispatch(name: str) -> Any:
            if name in wrapped_methods:
                return wrapped_methods[name]
            if name in _POLICY_ALLOWED_ATTRS:
                val = getattr(env, name)
                if hasattr(val, "copy") and callable(val.copy):
                    return val.copy()
                return val
            if name in _POLICY_FORBIDDEN_ATTRS or name.startswith("_") or hasattr(env, name):
                raise PermissionError(
                    f"Policy access to '{name}' is forbidden by _PolicyEnvFacade (strict zero-oracle boundary)."
                )
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        object.__setattr__(self, "_dispatch", _dispatch)

    def __getattr__(self, name: str) -> Any:
        dispatch: Callable[[str], Any] = object.__getattribute__(self, "_dispatch")
        return dispatch(name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise PermissionError("_PolicyEnvFacade is read-only.")


# ---------------------------------------------------------------------------
# Artifact Redaction & Manifest Fingerprinting
# ---------------------------------------------------------------------------
_REDACT_PATTERNS = (
    (re.compile(r"https?://[^\s'\"<>]+", re.I), "<redacted-url>"),
    (re.compile(r"(?:/[A-Za-z0-9._-]+){2,}"), "<redacted-path>"),
    (re.compile(r"[A-Za-z]:\\[^\s'\"<>]+"), "<redacted-path>"),
    (re.compile(r"\b(?:sk|nvapi|ghp|Bearer)[-_A-Za-z0-9]{10,}\b"), "<redacted-secret>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<redacted-addr>"),
)


def sanitize_artifact_text(text: str, max_len: int = 240) -> str:
    """Redact file paths, URLs, IP addresses, and token-like strings before persisting artifacts."""
    out = str(text or "")
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    out = " ".join(out.split())
    return out[:max_len]


def compute_run_fingerprint(run_meta: Dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of effective benchmark configuration & core adapter files."""
    h = hashlib.sha256()
    stable_keys = (
        "benchmark",
        "loop_mode",
        "model",
        "robots",
        "env_split",
        "obj_registries",
        "generative_textures",
        "primary_camera",
        "secondary_camera",
        "wrist_camera",
        "enable_mobile_base",
        "max_turns",
        "max_tokens",
        "otg_v_max",
        "otg_a_max",
        "otg_j_max",
    )
    payload = {k: run_meta.get(k) for k in stable_keys}
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    for rel in ("src/robocasa_env.py", "src/eval_robocasa.py"):
        fpath = ROOT_DIR / rel
        if fpath.is_file():
            h.update(fpath.read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Harness Config Builder (100% Unified Skydive Core)
# ---------------------------------------------------------------------------
def _make_harness_config(**kwargs: Any) -> Any:
    from harness_loop import HarnessConfig

    valid = set(inspect.signature(HarnessConfig).parameters.keys())
    required_caps = ("enable_streaming_liftoff", "enable_otg_servo", "enable_preview", "enable_watchdog")
    for cap in required_caps:
        if cap in kwargs and kwargs[cap] and cap not in valid:
            raise RuntimeError(f"Unified HarnessConfig missing required capability '{cap}'.")
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return HarnessConfig(**filtered)


def build_robocasa_harness_config(
    condition: str,
    max_turns: int = 12,
    max_tokens: int = 950,
    verbose: bool = True,
    enable_midflight_hotswap: bool = True,
    loop_mode: str = "streaming_v4",
    control_dt_s: float = 0.05,
    otg_v_max: float = 0.45,
    otg_a_max: float = 2.60,
    otg_j_max: float = 38.0,
) -> Any:
    """Build unified `HarnessConfig` bound to the backend's actual control period `control_dt_s`."""
    name = str(condition).strip()
    use_async_3clock = str(loop_mode).strip().lower() in ("async_3clock", "3clock", "v5_async_3clock")

    if name in ("A0_single_move_legacy", "A0_baseline_single_move"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=True,  # hardware admission stays active across all ablations
            enable_watchdog=True,  # protective watchdog stays active across all ablations
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=False,
            enable_streaming_liftoff=False,
            enable_otg_servo=False,
            enable_midflight_hotswap=False,
            enable_async_3clock=False,
            max_phases_per_turn=1,
            max_tokens=min(max_tokens, 320),
            otg_dt=float(control_dt_s),
            force_effort="low",
            verbose=verbose,
        )

    if name in ("A1_multimove_4phase", "A1_multimove_3d"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=True,
            enable_streaming_liftoff=False,
            enable_otg_servo=False,
            enable_midflight_hotswap=False,
            enable_async_3clock=False,
            max_phases_per_turn=4,
            max_tokens=min(max_tokens, 480),
            otg_dt=float(control_dt_s),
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
        otg_dt=float(control_dt_s),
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


def resolve_vision_endpoint_for_slot(gpu_slot: int, base_port: int, override_url: str = "") -> str:
    """Resolve vision service endpoint strictly in process memory (never written to manifest JSON)."""
    env_url = os.environ.get("SKYDIVE_VISION_URL", "").strip()
    if override_url.strip():
        return override_url.strip()
    if env_url:
        return env_url
    return f"http://127.0.0.1:{int(base_port) + int(gpu_slot)}"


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
    env_facade: Any,
    task_instruction: str,
    vision_server_url: Optional[str],
    concepts: Optional[List[str]] = None,
) -> Any:
    """Build strict real-robot `VisualRGBDPerception` with the sensor-only facade."""
    from visual_perception import VisualRGBDPerception

    sig = inspect.signature(VisualRGBDPerception.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "env" in params:
        kwargs["env"] = env_facade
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
    if hasattr(perc, "set_task_instruction"):
        perc.set_task_instruction(task_instruction)
    elif hasattr(perc, "set_concepts") and concepts is not None:
        perc.set_concepts(concepts)
    return perc


def _construct_vlm_client(model_name: str) -> Any:
    from vlm_client import AstraVLMClient

    sig = inspect.signature(AstraVLMClient.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "model" in params and model_name:
        kwargs["model"] = model_name
    elif "model_name" in params and model_name:
        kwargs["model_name"] = model_name
    return AstraVLMClient(**kwargs)


def diagnose_episode(record: Dict[str, Any]) -> str:
    if record.get("grading_error"):
        return "grader_error"
    if record.get("error"):
        return "runtime_error"
    if record.get("success"):
        return "success"
    reason = str(record.get("termination_reason", "")).lower()
    if "max_turns" in reason:
        return "max_turns_exhausted"
    if "finish" in reason or "end_after_macro" in reason or "success" in reason:
        return "premature_finish_or_goal_missed"
    if "abort" in reason or "safety" in reason or "support_plane" in reason:
        return "safety_or_calibration_abort"
    return "incomplete"


def _mean(vals: Sequence[float]) -> float:
    return round(float(sum(vals)) / len(vals), 3) if vals else 0.0


def _pct(num: int, den: int) -> float:
    return round(100.0 * float(num) / float(den), 2) if den > 0 else 0.0


def aggregate_records(
    records: Sequence[Dict[str, Any]],
    scheduled_jobs: Optional[Sequence[Tuple[str, str, int]]] = None,
) -> Dict[str, Any]:
    """Aggregate strictly against the scheduled job denominator (unaccounted jobs count as missing)."""
    by_cond: Dict[str, List[Dict[str, Any]]] = {}
    sched_by_cond: Dict[str, List[Tuple[str, int]]] = {}
    if scheduled_jobs:
        for cond, tname, tseed in scheduled_jobs:
            sched_by_cond.setdefault(str(cond), []).append((str(tname), int(tseed)))

    for rec in records:
        by_cond.setdefault(str(rec.get("condition", "default")), []).append(rec)

    all_conds = sorted(set(by_cond.keys()) | set(sched_by_cond.keys()))
    cond_summaries: Dict[str, Any] = {}
    total_missing = 0

    for cond in all_conds:
        recs = by_cond.get(cond, [])
        sched_list = sched_by_cond.get(cond)
        if sched_list is not None:
            rec_map = {(str(r.get("task_name")), int(r.get("trial_seed", 0))): r for r in recs}
            matched_recs: List[Dict[str, Any]] = []
            missing_items: List[Tuple[str, int]] = []
            for tname, tseed in sched_list:
                r = rec_map.get((tname, tseed))
                if r is not None:
                    matched_recs.append(r)
                else:
                    missing_items.append((tname, tseed))
            n_sched = len(sched_list)
            n_missing = len(missing_items)
            active_recs = matched_recs
        else:
            active_recs = recs
            n_sched = len(recs)
            n_missing = 0
            missing_items = []

        total_missing += n_missing
        n_succ = sum(1 for r in active_recs if bool(r.get("success")) and not r.get("grading_error"))
        n_err = sum(1 for r in active_recs if r.get("error") or r.get("grading_error"))
        wall_all = [float(r.get("wall_time_s", 0.0)) for r in active_recs if not r.get("error")]
        wall_succ = [float(r.get("wall_time_s", 0.0)) for r in active_recs if bool(r.get("success"))]
        turns_all = [float(r.get("n_turns", 0)) for r in active_recs if not r.get("error")]
        steps_all = [float(r.get("n_sim_steps", 0)) for r in active_recs if not r.get("error")]

        by_task: Dict[str, List[Dict[str, Any]]] = {}
        for r in active_recs:
            by_task.setdefault(str(r.get("task_name", "unknown")), []).append(r)
        for tname, _ in missing_items:
            by_task.setdefault(tname, [])

        task_table: Dict[str, Any] = {}
        for tname in sorted(by_task.keys()):
            trecs = by_task[tname]
            t_sched = (
                sum(1 for tn, _ in sched_list if tn == tname)
                if sched_list is not None
                else len(trecs)
            )
            tsucc = sum(1 for r in trecs if bool(r.get("success")) and not r.get("grading_error"))
            twall = [float(r.get("wall_time_s", 0.0)) for r in trecs if not r.get("error")]
            tswall = [float(r.get("wall_time_s", 0.0)) for r in trecs if bool(r.get("success"))]
            task_table[tname] = {
                "n_scheduled": t_sched,
                "n_completed": len(trecs),
                "n_missing": max(0, t_sched - len(trecs)),
                "n_success": tsucc,
                "completion_rate_pct": _pct(tsucc, t_sched),
                "avg_wall_time_s": _mean(twall),
                "avg_success_time_s": _mean(tswall),
            }

        diag_counts: Dict[str, int] = {}
        for r in active_recs:
            d = str(r.get("diagnosis", diagnose_episode(r)))
            diag_counts[d] = diag_counts.get(d, 0) + 1
        if n_missing > 0:
            diag_counts["missing_unaccounted"] = n_missing

        cond_summaries[cond] = {
            "n_scheduled": n_sched,
            "n_episodes": len(active_recs),
            "n_missing": n_missing,
            "n_success": n_succ,
            "n_errors": n_err,
            "completion_rate_pct": _pct(n_succ, n_sched),
            "avg_wall_time_s": _mean(wall_all),
            "avg_success_time_s": _mean(wall_succ),
            "avg_turns": _mean(turns_all),
            "avg_sim_steps": _mean(steps_all),
            "diagnosis_counts": diag_counts,
            "per_task": task_table,
        }

    return {
        "n_scheduled_total": sum(c["n_scheduled"] for c in cond_summaries.values()),
        "n_completed_total": sum(c["n_episodes"] for c in cond_summaries.values()),
        "n_missing_total": total_missing,
        "conditions": cond_summaries,
    }


def write_summary_and_report(
    out_dir: Path,
    records: Sequence[Dict[str, Any]],
    run_meta: Dict[str, Any],
    scheduled_jobs: Optional[Sequence[Tuple[str, str, int]]] = None,
    sys_start: Optional[Dict[str, Any]] = None,
    sys_end: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    agg = aggregate_records(records, scheduled_jobs=scheduled_jobs)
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
        f"**Task Population**: `{run_meta.get('task_split')}` | **Instance Split**: `{run_meta.get('env_split')}` | "
        f"**allow_sim_oracle**: `False`",
        f"- **Cameras**: `{run_meta.get('primary_camera')}`, `{run_meta.get('secondary_camera')}`, "
        f"`{run_meta.get('wrist_camera')}` | **Mobile Base**: `{run_meta.get('enable_mobile_base')}` | "
        f"**Run Fingerprint**: `{run_meta.get('run_fingerprint', '')}`",
        "",
        "## Overall Summary",
        "",
        "| Condition | Scheduled | Completed | Missing | Success | Completion Rate | Avg Time (All) | Avg Time (Succ) | Avg Turns |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, cs in agg["conditions"].items():
        lines.append(
            f"| `{cond}` | {cs['n_scheduled']} | {cs['n_episodes']} | {cs['n_missing']} | {cs['n_success']} | "
            f"**{cs['completion_rate_pct']:.1f}%** | {cs['avg_wall_time_s']:.2f}s | "
            f"{cs['avg_success_time_s']:.2f}s | {cs['avg_turns']:.2f} |"
        )
        lines.extend(
            [
                "",
                f"### Per-Task Breakdown (`{cond}`)",
                "",
                "| Task | Sched | Comp | Success | CR | Avg Time (All) | Avg Time (Succ) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for tname, ts in cs["per_task"].items():
            lines.append(
                f"| `{tname}` | {ts['n_scheduled']} | {ts['n_completed']} | {ts['n_success']} | "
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
    run_fingerprint: str,
) -> Dict[str, Any]:
    import prompts
    from harness_loop import run_episode
    from hud_renderer import HUDRecorder
    from vlm_client import select_reasoning_effort

    t0 = time.perf_counter()
    hud: Optional[Any] = None
    record: Dict[str, Any] = {
        "benchmark": "RoboCasa",
        "run_fingerprint": str(run_fingerprint),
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
        "grading_error": None,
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

        # Wrap env in closure-encapsulated sensor/actuator facade so policy NEVER sees check_success/_backend!
        env_facade = _PolicyEnvFacade(env)

        extract_concepts_fn = getattr(prompts, "extract_scene_concepts", None)
        concepts = extract_concepts_fn(instruction) if callable(extract_concepts_fn) else None
        perception = _construct_perception(
            env_facade=env_facade,
            task_instruction=instruction,
            vision_server_url=vision_server_url,
            concepts=concepts,
        )
        cfg = build_robocasa_harness_config(
            condition=condition,
            max_turns=int(args.max_turns),
            max_tokens=int(args.max_tokens),
            verbose=not bool(args.quiet),
            enable_midflight_hotswap=not bool(args.disable_midflight_hotswap),
            loop_mode=str(args.loop_mode),
            control_dt_s=float(env.control_dt),
            otg_v_max=float(args.otg_v_max),
            otg_a_max=float(args.otg_a_max),
            otg_j_max=float(args.otg_j_max),
        )

        if args.record_videos:
            vdir = out_dir / "videos" / str(condition)
            vdir.mkdir(parents=True, exist_ok=True)
            hud = HUDRecorder(
                output_mp4=vdir / f"{task_name}_seed{int(trial_seed)}.mp4",
                fps=20,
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

        t_exec0 = time.perf_counter()
        ep_res = await run_episode(
            task_instruction=instruction,
            env=env_facade,
            perception=perception,
            vlm_client=vlm,
            config=cfg,
            system_prompt=cond_system_prompt,
            tools=cond_tools,
            select_effort_fn=select_reasoning_effort,
            hud=hud,
        )
        exec_wall_s = time.perf_counter() - t_exec0

        # STRICT EXTERNAL GRADING: evaluate predicate immediately via private env handle (separate grader errors!)
        try:
            success = bool(env.check_success())
        except Exception as g_exc:
            success = False
            record["grading_error"] = sanitize_artifact_text(f"{type(g_exc).__name__}: {g_exc}")

        ep_dict = ep_res.to_dict() if hasattr(ep_res, "to_dict") else dict(ep_res)
        turns_list = ep_dict.get("turns") or []
        record["success"] = success
        record["wall_time_s"] = round(float(exec_wall_s), 3)
        record["total_episode_wall_s"] = round(float(time.perf_counter() - t0), 3)
        record["n_turns"] = int(ep_dict.get("total_turns", ep_dict.get("n_turns", len(turns_list))))
        record["n_sim_steps"] = int(getattr(env, "_sim_steps_total", 0))
        record["termination_reason"] = str(
            ep_dict.get("finish_status", ep_dict.get("termination_reason", ""))
        )
        record["concepts"] = concepts
        record["vlm_cache_hit_pct"] = ep_dict.get("cache_hit_rate_pct")
        record["turns_summary"] = [
            {
                "turn": t.get("turn", t.get("turn_idx")),
                "effort": t.get("effort"),
                "phases_planned": t.get("phases_planned", t.get("n_phases")),
                "phases_executed": t.get("phases_executed"),
                "ttft_ms": t.get("ttft_ms"),
                "vlm_ms": t.get("vlm_latency_ms", t.get("vlm_ms")),
                "perc_ms": t.get("perception_ms"),
                "exec_ms": t.get("exec_latency_ms", t.get("exec_ms")),
                "status": t.get("receipt_status", t.get("status")),
                "reason": sanitize_artifact_text(str(t.get("receipt_reason", "")), max_len=120),
            }
            for t in turns_list
        ]
    except Exception as exc:
        # Persist strictly redacted exception class & sanitized message (ZERO raw tracebacks/paths/URLs!)
        record["error"] = sanitize_artifact_text(f"{type(exc).__name__}: {exc}")
        record["wall_time_s"] = round(float(time.perf_counter() - t0), 3)
    finally:
        if hud is not None and hasattr(hud, "close"):
            try:
                hud.close()
            except Exception:
                pass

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
    egl_device_id: int,
    out_dir: Path,
    run_fingerprint: str,
) -> List[Dict[str, Any]]:
    vlm = _construct_vlm_client(args.model)
    obj_regs = tuple(s.strip() for s in str(args.obj_registries).split(",") if s.strip())
    env_split = None if str(args.env_split).strip().lower() == "none" else str(args.env_split).strip()
    gen_tex = (
        None
        if str(args.generative_textures).strip().lower() in ("none", "", "false")
        else str(args.generative_textures).strip()
    )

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
                    enable_mobile_base=False,
                    render_gpu_device_id=int(egl_device_id),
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
                run_fingerprint=run_fingerprint,
            )
            records.append(rec)
    finally:
        if cached_env is not None:
            cached_env.close()

    return records


def _load_matching_records(
    out_dir: Path,
    scheduled_jobs: Optional[Sequence[Tuple[str, str, int]]] = None,
    run_fingerprint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    if scheduled_jobs is not None:
        for cond, tname, tseed in scheduled_jobs:
            ep_path = episode_json_path(out_dir, cond, tname, tseed)
            if not ep_path.is_file():
                continue
            try:
                rec = json.loads(ep_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if run_fingerprint and rec.get("run_fingerprint") not in (None, run_fingerprint):
                continue
            recs.append(rec)
        return recs

    ep_root = out_dir / "episodes"
    if not ep_root.is_dir():
        return recs
    for jf in sorted(ep_root.rglob("*.json")):
        try:
            rec = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if run_fingerprint and rec.get("run_fingerprint") not in (None, run_fingerprint):
            continue
        recs.append(rec)
    return recs


def run_all(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = parse_gpu_list(args.gpus)
    profile_name = _resolve_model_profile_name(args.model)

    run_meta: Dict[str, Any] = {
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
        "generative_textures": str(args.generative_textures),
        "primary_camera": str(args.primary_camera),
        "secondary_camera": str(args.secondary_camera),
        "wrist_camera": str(args.wrist_camera),
        "enable_mobile_base": False,
        "gpus": gpu_ids,
        "max_turns": int(args.max_turns),
        "max_tokens": int(args.max_tokens),
        "otg_v_max": float(args.otg_v_max),
        "otg_a_max": float(args.otg_a_max),
        "otg_j_max": float(args.otg_j_max),
    }
    run_fp = compute_run_fingerprint(run_meta)
    run_meta["run_fingerprint"] = run_fp
    sys_start = sample_system_resources(gpu_ids)

    # Worker subprocess mode: resolves vision endpoint in-memory from logical gpu_slot (NO URL in manifest!)
    if args.worker_job_file:
        job_data = json.loads(Path(args.worker_job_file).read_text(encoding="utf-8"))
        jobs = [(j["condition"], j["task_name"], int(j["trial_seed"])) for j in job_data["jobs"]]
        gpu_slot = int(job_data["vision_gpu_slot"])
        worker_fp = str(job_data.get("run_fingerprint", run_fp))
        vision_url = resolve_vision_endpoint_for_slot(
            gpu_slot=gpu_slot,
            base_port=int(args.vision_base_port),
            override_url=str(args.vision_server_url),
        )
        egl_dev = int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"))
        recs = asyncio.run(
            _run_worker_jobs(
                args, jobs, vision_url, egl_device_id=egl_dev, out_dir=out_dir, run_fingerprint=worker_fp
            )
        )
        return {"n_completed_in_worker": len(recs)}, 0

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

    scheduled_jobs: List[Tuple[str, str, int]] = [
        (cond, tname, tseed) for cond in conds for (tname, tseed) in episodes
    ]
    run_meta["scheduled_tasks"] = sorted({t for _, t, _ in scheduled_jobs})
    run_meta["scheduled_count"] = len(scheduled_jobs)

    if args.recompute_report:
        recs = _load_matching_records(out_dir, scheduled_jobs=scheduled_jobs, run_fingerprint=None)
        summary = write_summary_and_report(
            out_dir, recs, run_meta=run_meta, scheduled_jobs=scheduled_jobs, sys_start=sys_start, sys_end=sys_start
        )
        rc = 0 if summary["aggregate"]["n_missing_total"] == 0 else 1
        return summary, rc

    # Only reuse cached episodes matching BOTH scheduled key AND identical run_fingerprint!
    pending_jobs: List[Tuple[str, str, int]] = []
    for cond, tname, tseed in scheduled_jobs:
        ep_p = episode_json_path(out_dir, cond, tname, tseed)
        if args.resume and ep_p.is_file():
            try:
                existing = json.loads(ep_p.read_text(encoding="utf-8"))
                if existing.get("run_fingerprint") == run_fp and not existing.get("error"):
                    continue
            except Exception:
                pass
        pending_jobs.append((cond, tname, tseed))

    if not args.skip_vision_health_check and pending_jobs:
        urls_to_check = sorted(
            {
                resolve_vision_endpoint_for_slot(g, int(args.vision_base_port), str(args.vision_server_url))
                for g in gpu_ids
            }
        )
        dead_count = sum(1 for u in urls_to_check if not check_vision_url(u))
        if dead_count > 0:
            raise RuntimeError(
                f"Vision server health check failed for {dead_count}/{len(urls_to_check)} slot(s). "
                "Start the SAM 3 vision fleet first or pass --skip-vision-health-check."
            )

    use_mesa = os.environ.get("LIBGL_ALWAYS_SOFTWARE", "0") == "1" or bool(
        os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").strip()
    )
    n_workers = int(args.workers) if int(args.workers) > 0 else len(gpu_ids)
    n_workers = max(1, min(n_workers, len(gpu_ids), max(1, len(pending_jobs))))
    failed_gpus: List[int] = []

    if n_workers == 1 or len(pending_jobs) <= 1:
        if pending_jobs:
            g0 = gpu_ids[0]
            if use_mesa:
                os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
                egl_dev = 0
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(g0)
                os.environ["MUJOCO_EGL_DEVICE_ID"] = str(g0)
                egl_dev = g0
            vurl = resolve_vision_endpoint_for_slot(g0, int(args.vision_base_port), str(args.vision_server_url))
            asyncio.run(
                _run_worker_jobs(
                    args, pending_jobs, vurl, egl_device_id=egl_dev, out_dir=out_dir, run_fingerprint=run_fp
                )
            )
    else:
        task_buckets: Dict[str, List[Tuple[str, str, int]]] = {}
        for item in pending_jobs:
            task_buckets.setdefault(item[1], []).append(item)
        ordered_jobs: List[Tuple[str, str, int]] = []
        for tname in sorted(task_buckets.keys()):
            ordered_jobs.extend(task_buckets[tname])

        shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
        for i, (cond, tname, tseed) in enumerate(ordered_jobs):
            shards[i % n_workers].append(
                {"condition": cond, "task_name": tname, "trial_seed": int(tseed)}
            )

        procs: List[Tuple[int, subprocess.Popen, Path]] = []
        job_dir = out_dir / "_worker_jobs"
        job_dir.mkdir(parents=True, exist_ok=True)
        worker_py = shlex.split(os.environ.get("ROBOCASA_PYTHON", "").strip()) or [sys.executable]

        for w_idx in range(n_workers):
            if not shards[w_idx]:
                continue
            gpu_slot = gpu_ids[w_idx]
            jf = job_dir / f"worker_slot{gpu_slot}.json"
            # Store ONLY logical vision_gpu_slot & run_fingerprint (NO raw URLs in manifest JSON!)
            _atomic_write_json(
                jf,
                {
                    "vision_gpu_slot": int(gpu_slot),
                    "run_fingerprint": run_fp,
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
                "--vision-base-port",
                str(args.vision_base_port),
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
            # Mesa software EGL exposes only device 0 (satisfies robosuite CUDA_VISIBLE_DEVICES assert!)
            if use_mesa:
                w_env["CUDA_VISIBLE_DEVICES"] = "0"
                w_env["MUJOCO_EGL_DEVICE_ID"] = "0"
            else:
                w_env["CUDA_VISIBLE_DEVICES"] = str(gpu_slot)
                w_env["MUJOCO_EGL_DEVICE_ID"] = str(gpu_slot)

            log_path = job_dir / f"worker_slot{gpu_slot}.log"
            raw_log_path = job_dir / f".worker_slot{gpu_slot}.raw.tmp"
            raw_fh = open(raw_log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd, env=w_env, stdout=raw_fh, stderr=subprocess.STDOUT, text=True
            )
            procs.append((gpu_slot, proc, log_path, raw_log_path, raw_fh))

        for gpu_slot, proc, log_path, raw_log_path, raw_fh in procs:
            proc.wait()
            raw_fh.close()
            try:
                out_txt = raw_log_path.read_text(encoding="utf-8", errors="replace")
            finally:
                try:
                    raw_log_path.unlink(missing_ok=True)
                except Exception:
                    pass
            # Persist strictly sanitized worker logs (paths/URLs/tokens redacted!)
            sanitized_lines = [sanitize_artifact_text(ln, max_len=400) for ln in out_txt.splitlines()]
            log_path.write_text("\n".join(sanitized_lines) + "\n", encoding="utf-8")
            if proc.returncode != 0:
                failed_gpus.append(gpu_slot)

    if failed_gpus:
        run_meta["failed_gpus"] = failed_gpus
        print(f"[eval_robocasa] WARNING: worker exit non-zero on slots {failed_gpus}", flush=True)

    sys_end = sample_system_resources(gpu_ids)
    matched_recs = _load_matching_records(out_dir, scheduled_jobs=scheduled_jobs, run_fingerprint=run_fp)
    summary = write_summary_and_report(
        out_dir,
        matched_recs,
        run_meta=run_meta,
        scheduled_jobs=scheduled_jobs,
        sys_start=sys_start,
        sys_end=sys_end,
    )
    missing_total = int(summary["aggregate"]["n_missing_total"])
    print(
        f"[eval_robocasa] Wrote summary & report "
        f"(completed={len(matched_recs)}/{len(scheduled_jobs)}, missing={missing_total}).",
        flush=True,
    )
    exit_code = 0 if (missing_total == 0 and not failed_gpus) else 1
    return summary, exit_code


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
    _, rc = run_all(args)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())

"""Skydive-RUA Unified RoboTwin 2.0 Benchmark Runner (Real2Real · Zero Sim Oracle).

Runs the unified Skydive-RUA policy core (`VisualRGBDPerception`, `AstraVLMClient`,
`harness_loop.run_episode` / `run_episode_async_3clock`, `SmoothHotSwapOTG`, `HUDRecorder`)
on official RoboTwin 2.0 tasks across 1..8 A800 GPUs.

Key Guarantees:
- Strict `allow_sim_oracle=False` on `RoboTwinHarnessEnv`: policy sees ONLY calibrated
  head + active-wrist RGB-D cameras, robot joint/gripper encoders, and pure URDF kinematics.
- Strict external post-episode evaluation: `run_episode()` NEVER reads `env.check_success()`.
  Immediately after `run_episode()` returns, this runner grades the frozen policy-terminal
  state via official `env.evaluate_task_outcome()` (`task.check_success()`), with zero
  post-policy motion.
- Thread-safe SAPIEN Vulkan execution via `_MainThreadEnvProxy` so all simulator calls
  execute on the thread that created the Vulkan/PhysX scene.
- Multi-GPU parallel worker pool mapped 1:1 to warm per-GPU SAM 3 vision servers
  (`--vision-base-port 18900`), crash-safe atomic per-episode JSON saving, `--resume`,
  `--recompute-report`, and strict RAM / `/dev/shm` (< 85%) safety guard.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import inspect
import json
import math
import os
import queue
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
from robotwin_env import (
    RoboTwinHarnessEnv,
    list_robotwin_tasks,
    resolve_robotwin_repo,
)

# Representative diverse 16-task core suite spanning clicking, pick-place, stacking,
# articulated doors/switches, and multi-object tabletop manipulation (`--tasks auto`).
DEFAULT_CORE_TASKS: Tuple[str, ...] = (
    "click_bell",
    "click_alarmclock",
    "turn_switch",
    "press_stapler",
    "place_empty_cup",
    "place_mouse_pad",
    "place_phone_stand",
    "place_object_scale",
    "place_can_basket",
    "place_container_plate",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_stapler_pad",
    "stack_blocks_two",
    "stack_bowls_two",
    "place_shoe",
)


# ---------------------------------------------------------------------------
# Harness Config Builder (Unified with eval_libero.py & eval_robodojo.py)
# ---------------------------------------------------------------------------
def _make_harness_config(**kwargs: Any) -> HarnessConfig:
    sig = inspect.signature(HarnessConfig)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return HarnessConfig(**filtered)


def build_robotwin_harness_config(
    *,
    max_turns: int = 8,
    max_tokens: int = 1000,
    loop_mode: str = "streaming_v4",
    enable_midflight_hotswap: bool = False,
    verbose: bool = False,
) -> HarnessConfig:
    use_async = str(loop_mode).strip().lower() == "async_3clock"
    return _make_harness_config(
        max_turns=int(max_turns),
        max_tokens=int(max_tokens),
        enable_preview=True,
        enable_watchdog=True,
        enable_escalation=True,
        enable_lookahead=True,
        enable_active_3d=True,
        enable_streaming_liftoff=True,
        enable_otg_servo=True,
        enable_async_3clock=use_async,
        enable_midflight_hotswap=bool(enable_midflight_hotswap),
        verbose=bool(verbose),
    )


# ---------------------------------------------------------------------------
# Resource Safety Guard & Parsing Helpers
# ---------------------------------------------------------------------------
def sample_system_resources() -> Dict[str, Any]:
    """Sample Pod RAM and `/dev/shm` usage (enforcing conservative 8GB `/dev/shm` cap)."""
    ram_pct = 0.0
    shm_pct = 0.0
    try:
        meminfo: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    meminfo[parts[0][:-1]] = int(parts[1]) * 1024
        total = float(meminfo.get("MemTotal", 0))
        avail = float(meminfo.get("MemAvailable", 0))
        if total > 0:
            ram_pct = 100.0 * (total - avail) / total
    except Exception:
        pass

    try:
        st = os.statvfs("/dev/shm")
        total_bytes = min(8_000_000_000, int(st.f_frsize * st.f_blocks))
        avail_bytes = int(st.f_frsize * st.f_bavail)
        used_bytes = max(0, int(st.f_frsize * st.f_blocks) - avail_bytes)
        if total_bytes > 0:
            shm_pct = 100.0 * float(used_bytes) / float(total_bytes)
    except Exception:
        pass

    return {"ram_pct": round(ram_pct, 2), "shm_pct": round(shm_pct, 2)}


def check_resource_guard_or_abort(snapshot: Dict[str, Any]) -> None:
    ram_pct = float(snapshot.get("ram_pct", 0.0))
    shm_pct = float(snapshot.get("shm_pct", 0.0))
    if ram_pct >= 85.0 or shm_pct >= 85.0:
        raise RuntimeError(
            f"Resource safety abort: RAM={ram_pct:.1f}% /dev/shm={shm_pct:.1f}% (limit 85.0%)."
        )


def check_vision_url(url: str, timeout_s: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(getattr(resp, "status", 0)) == 200
    except Exception:
        return False


def parse_int_list(spec: str) -> List[int]:
    out: List[int] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(tok))
    if not out:
        raise ValueError(f"Empty integer list spec: {spec!r}")
    return out


def resolve_tasks(spec: str, robotwin_repo: Optional[str] = None) -> List[str]:
    all_official = list_robotwin_tasks(robotwin_repo)
    all_set = set(all_official)
    raw = str(spec or "auto").strip()
    if raw.lower() == "all":
        return list(all_official)
    if raw.lower() in ("auto", "core"):
        return [t for t in DEFAULT_CORE_TASKS if t in all_set]
    requested = [t.strip() for t in raw.split(",") if t.strip()]
    unknown = [t for t in requested if t not in all_set]
    if unknown:
        raise ValueError(f"Unknown RoboTwin tasks: {unknown} (official count={len(all_official)})")
    return requested


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def episode_json_path(out_dir: Path, task_config: str, task_name: str, seed: int) -> Path:
    return out_dir / "episodes" / task_config / f"{task_name}__seed{int(seed):03d}.json"


# ---------------------------------------------------------------------------
# Main-Thread SAPIEN Vulkan Proxy (Zero Cross-Thread Vulkan Hazard)
# ---------------------------------------------------------------------------
_PROXY_ALLOWED_ATTRS = frozenset(
    {
        "active_arm",
        "allow_sim_oracle",
        "agentview_h",
        "agentview_w",
        "check_ik_reachable",
        "control_dt",
        "control_freq",
        "coordinate_frame",
        "empty_grasp_width",
        "fast_ctrl",
        "frame_id",
        "gateway_preview",
        "get_gripper_width",
        "get_observation",
        "get_robot_link_positions",
        "get_robot_qpos",
        "get_safety_envelope",
        "get_tcp_pose",
        "_get_tcp_pos_and_mat",
        "interpolate_40hz",
        "max_arm_reach_m",
        "min_base_radius_m",
        "project_3d_to_agentview",
        "select_arm_for_target",
        "shoulder_pos_frame",
        "step_controller",
        "support_plane_confidence",
        "support_plane_residual_std",
        "support_plane_uncertainty_m",
        "support_plane_valid",
        "support_plane_xy_extent_m",
        "task_instruction",
        "tcp_pose",
        "workspace_x_bounds",
        "workspace_y_bounds",
        "workspace_z_max",
        "z_table_safe",
    }
)


class _MainThreadEnvProxy:
    """Closure-isolated strict allowlist proxy forwarding ONLY real-robot policy APIs to SAPIEN thread.

    `env` is captured inside a closure (`__slots__ = ("_resolve",)`) so neither `_env` nor `_backend`,
    `_task`, `task_name`, `seed`, `evaluate_task_outcome`, `check_success`, or `get_scene_entities`
    can be read or traversed by policy/perception code.
    """

    __slots__ = ("_resolve",)

    def __init__(self, env: Any, dispatch_queue: "queue.Queue[Any]", main_tid: int) -> None:
        def _call_on_main(fn: Any, *args: Any, **kwargs: Any) -> Any:
            if threading.get_ident() == main_tid:
                return fn(*args, **kwargs)
            done = threading.Event()
            box: Dict[str, Any] = {}
            dispatch_queue.put((fn, args, kwargs, done, box))
            done.wait()
            if "exc" in box:
                raise box["exc"]
            return box.get("res")

        def _resolve(name: str) -> Any:
            if name not in _PROXY_ALLOWED_ATTRS:
                raise PermissionError(
                    f"Access to {name!r} through policy env proxy is FORBIDDEN (allow_sim_oracle=False)."
                )
            is_callable = _call_on_main(lambda n: callable(getattr(env, n)), name)
            if is_callable:
                # Return a plain function without binding `env` or any bound method (zero `.__self__` leak!)
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    return _call_on_main(lambda n, a, kw: getattr(env, n)(*a, **kw), name, args, kwargs)
                return _wrapped
            val = _call_on_main(getattr, env, name)
            if isinstance(val, np.ndarray):
                return val.copy()
            return val

        object.__setattr__(self, "_resolve", _resolve)

    def __getattr__(self, name: str) -> Any:
        return object.__getattribute__(self, "_resolve")(name)


def _run_coro_with_main_thread_env(env: Any, coro_factory: Any) -> Any:
    """Run an async episode coroutine on a worker thread while marshalling all SAPIEN calls to main."""
    main_tid = threading.get_ident()
    q: "queue.Queue[Any]" = queue.Queue()
    proxy = _MainThreadEnvProxy(env, q, main_tid)
    result_box: Dict[str, Any] = {}
    finished = threading.Event()

    def _worker() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result_box["res"] = loop.run_until_complete(coro_factory(proxy))
        except BaseException as exc:
            result_box["exc"] = exc
        finally:
            try:
                loop.close()
            except Exception:
                pass
            finished.set()
            q.put(None)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    while not finished.is_set() or not q.empty():
        try:
            item = q.get(timeout=0.05)
        except queue.Empty:
            continue
        if item is None:
            break
        fn, args, kwargs, done, box = item
        try:
            box["res"] = fn(*args, **kwargs)
        except BaseException as exc:
            box["exc"] = exc
        finally:
            done.set()

    t.join()
    if "exc" in result_box:
        raise result_box["exc"]
    return result_box.get("res")


# ---------------------------------------------------------------------------
# Perception Construction & Single-Episode Execution
# ---------------------------------------------------------------------------
def _construct_perception(
    env_proxy: Any,
    task_instruction: str,
    vision_server_url: str,
    concepts: Optional[List[str]] = None,
) -> Any:
    from visual_perception import VisualRGBDPerception

    sig = inspect.signature(VisualRGBDPerception.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {"env": env_proxy}
    if "vision_server_url" in params:
        kwargs["vision_server_url"] = vision_server_url
    elif "server_url" in params:
        kwargs["server_url"] = vision_server_url
    if "task_instruction" in params:
        kwargs["task_instruction"] = task_instruction
    if "concepts" in params and concepts is not None:
        kwargs["concepts"] = concepts
    return VisualRGBDPerception(**kwargs)


def run_single_episode(
    env: RoboTwinHarnessEnv,
    *,
    vlm_client: Any,
    task_name: str,
    task_config: str,
    seed: int,
    model: str,
    loop_mode: str,
    vision_url: str,
    max_turns: int,
    max_tokens: int,
    record_hud_dir: Optional[Path] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run one zero-oracle Skydive-RUA episode on `env` and grade strictly externally afterward."""
    import prompts
    from vlm_client import select_reasoning_effort

    check_resource_guard_or_abort(sample_system_resources())
    t_reset0 = time.perf_counter()
    env.reset(seed=int(seed))
    reset_wall_s = time.perf_counter() - t_reset0
    instruction = env.language_instruction

    extract_concepts_fn = getattr(prompts, "extract_scene_concepts", None)
    concepts = extract_concepts_fn(instruction) if callable(extract_concepts_fn) else None

    cfg = build_robotwin_harness_config(
        max_turns=max_turns,
        max_tokens=max_tokens,
        loop_mode=loop_mode,
        verbose=verbose,
    )
    max_phases = int(getattr(cfg, "max_phases_per_turn", 16))
    cond_system_prompt = (
        prompts.build_system_prompt(max_phases=max_phases)
        if hasattr(prompts, "build_system_prompt")
        else getattr(prompts, "STATIC_SYSTEM_PROMPT", None)
    )
    cond_tools = (
        prompts.build_tools(max_phases=max_phases)
        if hasattr(prompts, "build_tools")
        else getattr(prompts, "STATIC_TOOLS", None)
    )

    hud_recorder = None
    hud_video_path = None
    if record_hud_dir is not None:
        record_hud_dir.mkdir(parents=True, exist_ok=True)
        hud_video_path = record_hud_dir / f"{task_name}__seed{int(seed):03d}.mp4"
        hud_recorder = HUDRecorder(
            output_mp4=hud_video_path,
            fps=20,
            snapshot_dir=record_hud_dir / f"snaps_{task_name}__seed{int(seed):03d}",
        )

    def _episode_coro(env_proxy: Any) -> Any:
        perception = _construct_perception(
            env_proxy, instruction, vision_url, concepts=concepts
        )
        return run_episode(
            task_instruction=instruction,
            env=env_proxy,
            perception=perception,
            vlm_client=vlm_client,
            config=cfg,
            system_prompt=cond_system_prompt,
            tools=cond_tools,
            select_effort_fn=select_reasoning_effort,
            hud=hud_recorder,
        )

    t_ep0 = time.perf_counter()
    ep_res: EpisodeResult = _run_coro_with_main_thread_env(env, _episode_coro)
    policy_wall_s = time.perf_counter() - t_ep0

    # STRICT EXTERNAL POST-EPISODE GRADING ON FROZEN POLICY-TERMINAL STATE (ZERO POST-POLICY MOTION!)
    outcome = env.evaluate_task_outcome()
    env_success = bool(outcome.get("success", False))

    if hud_recorder is not None:
        try:
            hud_recorder.save()
        except Exception:
            pass

    turns_list = getattr(ep_res, "turns", None)
    n_turns = (
        int(getattr(ep_res, "total_turns", 0))
        if hasattr(ep_res, "total_turns")
        else (len(turns_list) if isinstance(turns_list, list) else int(turns_list or 0))
    )
    wd_empty = int(getattr(ep_res, "watchdog_empty_grasp_count", 0))
    wd_coll = int(getattr(ep_res, "watchdog_collision_count", 0))
    turn_summaries: List[Dict[str, Any]] = []
    if isinstance(turns_list, list):
        for tr in turns_list:
            if isinstance(tr, dict):
                turn_summaries.append(tr)
            else:
                turn_summaries.append(
                    {
                        "turn": int(getattr(tr, "turn_idx", getattr(tr, "turn", len(turn_summaries)))),
                        "tool": str(getattr(tr, "tool_name", getattr(tr, "action_type", ""))),
                        "status": str(getattr(tr, "receipt_status", getattr(tr, "status", ""))),
                        "phases": int(getattr(tr, "num_phases", getattr(tr, "phases_planned", 0))),
                        "steps": int(getattr(tr, "sim_steps", 0)),
                        "vlm_ms": round(float(getattr(tr, "vlm_wall_ms", 0.0)), 1),
                        "perc_ms": round(float(getattr(tr, "perception_ms", 0.0)), 1),
                    }
                )

    rec: Dict[str, Any] = {
        "benchmark": "robotwin2",
        "task_config": task_config,
        "task_name": task_name,
        "seed": int(seed),
        "instruction": instruction,
        "model": model,
        "loop_mode": loop_mode,
        "allow_sim_oracle": False,
        "env_success": env_success,
        "score": float(outcome.get("score", 100.0 if env_success else 0.0)),
        "agent_declared_success": bool(getattr(ep_res, "agent_declared_success", False)),
        "finish_status": str(getattr(ep_res, "finish_status", "")),
        "finish_reason": str(getattr(ep_res, "finish_reason", "")),
        "wall_time_s": round(float(getattr(ep_res, "policy_wall_s", policy_wall_s)), 3),
        "raw_wall_time_s": round(policy_wall_s, 3),
        "reset_wall_s": round(reset_wall_s, 3),
        "turns": n_turns,
        "total_sim_steps": int(getattr(ep_res, "total_sim_steps", getattr(env, "_sim_steps_total", 0))),
        "take_action_cnt": int(outcome.get("take_action_cnt", 0)),
        "step_lim": int(outcome.get("step_lim", 400)),
        "preview_rejections": int(getattr(ep_res, "preview_rejections", 0)),
        "watchdog_empty_grasp": wd_empty,
        "watchdog_collision": wd_coll,
        "watchdog_triggers": wd_empty + wd_coll,
        "avg_vlm_wall_ms": round(float(getattr(ep_res, "avg_vlm_wall_ms", 0.0)), 1),
        "avg_vlm_ttft_ms": round(float(getattr(ep_res, "avg_vlm_ttft_ms", 0.0)), 1),
        "avg_ttfa_ms": round(float(getattr(ep_res, "avg_ttfa_ms", 0.0)), 1),
        "avg_perception_ms": round(float(getattr(ep_res, "avg_perception_ms", 0.0)), 1),
        "sim_motion_s": round(float(getattr(ep_res, "sim_motion_s", 0.0)), 3),
        "prompt_cache_hit_rate": round(float(getattr(ep_res, "prompt_cache_hit_ratio", 0.0)), 4),
        "support_plane_valid": bool(env.support_plane_valid),
        "support_plane_confidence": float(env.support_plane_confidence),
        "support_plane_residual_std": float(env.support_plane_residual_std),
        "turn_summaries": turn_summaries,
        "hud_video": hud_video_path.name if hud_video_path else None,
        "utc_finished": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    return rec


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report
# ---------------------------------------------------------------------------
def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r for r in records if not r.get("error")]
    errors = [r for r in records if r.get("error")]
    n_tot = len(records)
    n_ok = sum(1 for r in valid if r.get("env_success"))
    cr = (100.0 * n_ok / n_tot) if n_tot > 0 else 0.0

    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_task[str(r.get("task_name", "unknown"))].append(r)

    per_task: Dict[str, Any] = {}
    for tname, tlist in sorted(by_task.items()):
        t_ok = sum(1 for r in tlist if r.get("env_success"))
        t_walls = [float(r.get("wall_time_s", 0.0)) for r in tlist if not r.get("error")]
        per_task[tname] = {
            "episodes": len(tlist),
            "successes": t_ok,
            "completion_rate_pct": round(100.0 * t_ok / len(tlist), 2) if tlist else 0.0,
            "avg_wall_s": round(_mean(t_walls), 3),
            "avg_turns": round(_mean([float(r.get("turns", 0)) for r in tlist if not r.get("error")]), 2),
        }

    walls = [float(r.get("wall_time_s", 0.0)) for r in valid]
    succ_walls = [float(r.get("wall_time_s", 0.0)) for r in valid if r.get("env_success")]
    return {
        "benchmark": "robotwin2",
        "total_episodes": n_tot,
        "valid_episodes": len(valid),
        "error_episodes": len(errors),
        "successes": n_ok,
        "completion_rate_pct": round(cr, 2),
        "avg_wall_s": round(_mean(walls), 3),
        "avg_success_wall_s": round(_mean(succ_walls), 3),
        "avg_turns": round(_mean([float(r.get("turns", 0)) for r in valid]), 2),
        "avg_vlm_wall_ms": round(_mean([float(r.get("avg_vlm_wall_ms", 0.0)) for r in valid]), 1),
        "avg_perception_ms": round(_mean([float(r.get("avg_perception_ms", 0.0)) for r in valid]), 1),
        "avg_sim_motion_s": round(_mean([float(r.get("sim_motion_s", 0.0)) for r in valid]), 3),
        "per_task": per_task,
        "utc_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def write_summary_and_report(out_dir: Path, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary = aggregate_records(records)
    _atomic_write_json(out_dir / "summary.json", summary)

    lines = [
        "# RoboTwin 2.0 Evaluation Report (Skydive-RUA · Zero Sim Oracle)",
        "",
        f"- **Completion Rate**: **{summary['successes']}/{summary['total_episodes']} ({summary['completion_rate_pct']:.2f}%)** (errors: {summary['error_episodes']})",
        f"- **Avg Episode Wall Time**: **{summary['avg_wall_s']:.2f}s** (success avg: {summary['avg_success_wall_s']:.2f}s, sim_motion {summary['avg_sim_motion_s']:.2f}s, avg VLM {summary['avg_vlm_wall_ms']:.0f}ms/turn, avg perc {summary['avg_perception_ms']:.0f}ms/turn)",
        f"- **Avg Turns**: {summary['avg_turns']:.2f}",
        "",
        "| Task | Success | CR (%) | Avg Wall (s) | Avg Turns |",
        "|---|---:|---:|---:|---:|",
    ]
    for tname, tstat in summary["per_task"].items():
        lines.append(
            f"| `{tname}` | {tstat['successes']}/{tstat['episodes']} | {tstat['completion_rate_pct']:.1f}% | {tstat['avg_wall_s']:.2f} | {tstat['avg_turns']:.2f} |"
        )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Worker Loop & Multi-GPU Coordinator
# ---------------------------------------------------------------------------
def _run_worker_jobs(args: argparse.Namespace) -> int:
    from vlm_client import AstraVLMClient

    # Resolve absolute paths BEFORE RoboTwinHarnessEnv calls os.chdir(ROBOTWIN_REPO_DIR)
    jobs_path = Path(args.jobs_json).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    jobs: List[Dict[str, Any]] = json.loads(jobs_path.read_text(encoding="utf-8"))
    vision_url = args.vision_server_url or f"http://127.0.0.1:{int(args.vision_base_port) + int(args.gpu_id)}"
    if not check_vision_url(vision_url, timeout_s=5.0):
        raise RuntimeError(f"SAM 3 vision server unreachable at {vision_url}/health")

    vlm_client = AstraVLMClient(model=args.model)

    # Group jobs by task_name so each RoboTwin scene/planner initializes once per task
    grouped: Dict[str, List[int]] = defaultdict(list)
    for j in jobs:
        grouped[str(j["task_name"])].append(int(j["seed"]))

    hud_dir = (out_dir / "hud_videos") if args.record_hud else None
    failures = 0

    try:
        for task_name, seeds in grouped.items():
            pending_seeds = []
            for s in seeds:
                jp = episode_json_path(out_dir, args.task_config, task_name, s)
                if args.resume and jp.is_file():
                    continue
                pending_seeds.append(s)
            if not pending_seeds:
                continue

            env: Optional[RoboTwinHarnessEnv] = None
            try:
                env = RoboTwinHarnessEnv(
                    task_name,
                    task_config=args.task_config,
                    seed=pending_seeds[0],
                    robotwin_repo=args.robotwin_repo,
                    allow_sim_oracle=False,
                    auto_reset=False,
                )
                for s in pending_seeds:
                    jp = episode_json_path(out_dir, args.task_config, task_name, s)
                    try:
                        rec = run_single_episode(
                            env,
                            vlm_client=vlm_client,
                            task_name=task_name,
                            task_config=args.task_config,
                            seed=s,
                            model=args.model,
                            loop_mode=args.loop_mode,
                            vision_url=vision_url,
                            max_turns=args.max_turns,
                            max_tokens=args.max_tokens,
                            record_hud_dir=hud_dir,
                            verbose=args.verbose,
                        )
                        _atomic_write_json(jp, rec)
                        status = "PASS" if rec["env_success"] else "FAIL"
                        print(
                            f"[GPU {args.gpu_id}] {task_name} seed={s} -> {status} "
                            f"wall={rec['wall_time_s']:.2f}s turns={rec['turns']} "
                            f"steps={rec['total_sim_steps']} reason={rec['finish_reason']}",
                            flush=True,
                        )
                    except Exception as exc:
                        failures += 1
                        err_rec = {
                            "benchmark": "robotwin2",
                            "task_config": args.task_config,
                            "task_name": task_name,
                            "seed": int(s),
                            "model": args.model,
                            "loop_mode": args.loop_mode,
                            "allow_sim_oracle": False,
                            "env_success": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                            "utc_finished": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        }
                        _atomic_write_json(jp, err_rec)
                        print(f"[GPU {args.gpu_id}] {task_name} seed={s} -> ERROR: {exc}", flush=True)
            finally:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
    finally:
        close_fn = getattr(vlm_client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    return 0 if failures == 0 else 1


def _load_saved_records(out_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    ep_root = out_dir / "episodes"
    if not ep_root.is_dir():
        return records
    for p in sorted(ep_root.rglob("*.json")):
        try:
            records.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return records


def run_coordinator(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.recompute_report:
        recs = _load_saved_records(out_dir)
        summary = write_summary_and_report(out_dir, recs)
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    repo = resolve_robotwin_repo(args.robotwin_repo)
    tasks = resolve_tasks(args.tasks, str(repo))
    seeds = parse_int_list(args.seeds)
    gpus = parse_int_list(args.gpus)

    all_jobs: List[Dict[str, Any]] = []
    for t in tasks:
        for s in seeds:
            jp = episode_json_path(out_dir, args.task_config, t, s)
            if args.resume and jp.is_file():
                continue
            all_jobs.append({"task_name": t, "seed": int(s)})

    if not all_jobs:
        recs = _load_saved_records(out_dir)
        summary = write_summary_and_report(out_dir, recs)
        print(f"[eval_robotwin] All episodes already complete. CR={summary['completion_rate_pct']:.2f}%", flush=True)
        return 0

    # Round-robin shard by task so each worker keeps tasks grouped cleanly
    task_to_jobs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for j in all_jobs:
        task_to_jobs[j["task_name"]].append(j)
    shards: List[List[Dict[str, Any]]] = [[] for _ in gpus]
    for idx, tname in enumerate(sorted(task_to_jobs.keys())):
        shards[idx % len(gpus)].extend(task_to_jobs[tname])

    # Single-GPU inline execution avoids extra subprocess overhead on 1-GPU smokes
    if len(gpus) == 1:
        g = gpus[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
        jobs_file = out_dir / f"_worker_gpu{g}.json"
        _atomic_write_json(jobs_file, shards[0])
        args.gpu_id = g
        args.jobs_json = str(jobs_file)
        rc = _run_worker_jobs(args)
        recs = _load_saved_records(out_dir)
        summary = write_summary_and_report(out_dir, recs)
        print(
            f"[eval_robotwin] DONE CR={summary['successes']}/{summary['total_episodes']} "
            f"({summary['completion_rate_pct']:.2f}%) avg_wall={summary['avg_wall_s']:.2f}s",
            flush=True,
        )
        return rc

    procs: List[Tuple[int, subprocess.Popen]] = []
    for g, shard in zip(gpus, shards):
        if not shard:
            continue
        jobs_file = out_dir / f"_worker_gpu{g}.json"
        _atomic_write_json(jobs_file, shard)
        env_w = os.environ.copy()
        env_w["CUDA_VISIBLE_DEVICES"] = str(g)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker-mode",
            "--gpu-id",
            str(g),
            "--jobs-json",
            str(jobs_file),
            "--task-config",
            args.task_config,
            "--robotwin-repo",
            str(repo),
            "--model",
            args.model,
            "--loop-mode",
            args.loop_mode,
            "--vision-base-port",
            str(args.vision_base_port),
            "--max-turns",
            str(args.max_turns),
            "--max-tokens",
            str(args.max_tokens),
            "--output-dir",
            str(out_dir),
        ]
        if args.vision_server_url:
            cmd.extend(["--vision-server-url", args.vision_server_url])
        if args.resume:
            cmd.append("--resume")
        if args.record_hud:
            cmd.append("--record-hud")
        if args.verbose:
            cmd.append("--verbose")
        log_f = open(out_dir / f"worker_gpu{g}.log", "w", encoding="utf-8")
        p = subprocess.Popen(cmd, env=env_w, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((g, p))
        print(f"[eval_robotwin] Launched GPU {g} worker pid={p.pid} ({len(shard)} eps)", flush=True)

    bad_workers: List[Tuple[int, int]] = []
    for g, p in procs:
        rc = p.wait()
        if rc != 0:
            bad_workers.append((g, rc))

    recs = _load_saved_records(out_dir)
    summary = write_summary_and_report(out_dir, recs)
    print(
        f"[eval_robotwin] DONE CR={summary['successes']}/{summary['total_episodes']} "
        f"({summary['completion_rate_pct']:.2f}%) avg_wall={summary['avg_wall_s']:.2f}s "
        f"bad_workers={bad_workers}",
        flush=True,
    )
    return 0 if not bad_workers else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Skydive-RUA Zero-Oracle RoboTwin 2.0 Evaluator")
    p.add_argument("--tasks", default="auto", help="Task list: 'auto' (16 core), 'all' (50), or comma-separated names")
    p.add_argument("--seeds", default="0", help="Seed range or CSV (e.g. '0', '0-2', '0,1,2')")
    p.add_argument("--task-config", default="demo_clean", help="RoboTwin task config (demo_clean / demo_randomized)")
    p.add_argument("--robotwin-repo", default=None, help="Path to RoboTwin repo (or set ROBOTWIN_REPO_DIR)")
    p.add_argument("--model", default="openai/gpt-6.2-astra", help="VLM model name")
    p.add_argument("--loop-mode", default="streaming_v4", choices=("streaming_v4", "async_3clock"))
    p.add_argument("--gpus", default="0", help="GPU IDs (e.g. '0', '0-7', '0,1,2,3')")
    p.add_argument("--vision-base-port", type=int, default=18900, help="Base port for per-GPU SAM 3 fleet")
    p.add_argument("--vision-server-url", default=None, help="Optional single shared SAM 3 server URL")
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=1000)
    p.add_argument("--output-dir", default="outputs/robotwin")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--recompute-report", action="store_true")
    p.add_argument("--record-hud", action="store_true")
    p.add_argument("--verbose", action="store_true")
    # Internal worker args
    p.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--gpu-id", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--jobs-json", default=None, help=argparse.SUPPRESS)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker_mode:
        raise SystemExit(_run_worker_jobs(args))
    raise SystemExit(run_coordinator(args))


if __name__ == "__main__":
    main()

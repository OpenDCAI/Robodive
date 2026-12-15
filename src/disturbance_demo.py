"""Live Disturbance Self-Recovery Demo & Clean Solved HUD Video Generator.

Runs real LIBERO episodes on GPU with GPT-6.2 Astra using the unmodified Skydive
async closed loop (`harness_loop.run_episode`) and `HUDRecorder`:
1. `clean` mode: Solves a LIBERO task cleanly and exports a crisp 1280x720 split-screen
   HUD MP4 with 3D waypoint reprojection and latency telemetry.
2. `disturbance` mode: Right as the robot is about to close its gripper on the first grasp,
   `env.inject_disturbance(...)` nudges the target object ~6cm laterally. Demonstrates the
   signature Skydive closed-loop recovery:
   EARLY_STOP_EMPTY_GRASP (ms) -> aborts wasted lift -> immediate 3D re-scan ->
   Astra re-targets updated 3D coordinates -> grasps & completes the task!

Exports annotated H.264 MP4s, PNG keyframe snapshots, and JSON recovery telemetry under
`outputs/disturbance_demo/`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import HarnessConfig, _extract_camera_views, _get_gripper_width, _get_robot_tcp, run_episode
from hud_renderer import HUDRecorder, HUDState


def _import_live_components() -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Import @env-3d and @infra-api modules dynamically with clear diagnostics."""
    from libero_env import LiberoHarnessEnv
    from perception import Libero3DPerception
    import prompts
    from vlm_client import AstraVLMClient, select_reasoning_effort

    system_prompt = getattr(prompts, "STATIC_SYSTEM_PROMPT", None)
    tools = getattr(prompts, "STATIC_TOOLS", None)
    return LiberoHarnessEnv, Libero3DPerception, AstraVLMClient, select_reasoning_effort, system_prompt, tools


def _choose_disturbance_target(
    env: Any,
    perception: Any,
    grasp_xyz: np.ndarray,
    preferred_object: Optional[str] = None,
) -> Tuple[str, np.ndarray, int]:
    """Pick the movable (non-fixture) object closest to the planned grasp waypoint."""
    obs = env.get_observation(render_depth=True)
    scene_3d, _ = perception.extract_3d_and_som(obs)

    def _resolve(obj: Dict[str, Any]) -> str:
        if hasattr(perception, "resolve_mujoco_name") and "id" in obj:
            mj = perception.resolve_mujoco_name(int(obj["id"]))
            if mj:
                return str(mj)
        return str(obj.get("sim_name") or obj.get("body_name") or obj.get("name") or obj.get("label"))

    if preferred_object:
        for obj in scene_3d:
            if obj.get("is_fixture", False):
                continue
            lbl = str(obj.get("label", obj.get("name", "")))
            mj = _resolve(obj)
            if preferred_object.lower() in lbl.lower() or preferred_object.lower() in mj.lower():
                return mj, np.asarray(obj["center"], dtype=np.float64), int(obj.get("id", -1))
        return preferred_object, grasp_xyz, -1

    best_name: Optional[str] = None
    best_center = grasp_xyz
    best_id = -1
    best_dist = 1e9
    for obj in scene_3d:
        if obj.get("is_fixture", False):
            continue
        center = obj.get("center")
        if center is None:
            continue
        c = np.asarray(center, dtype=np.float64)
        gp = np.asarray(obj.get("grasp_point", c), dtype=np.float64)
        d = min(
            float(np.linalg.norm(c[:2] - grasp_xyz[:2])),
            float(np.linalg.norm(gp[:2] - grasp_xyz[:2])),
        )
        if d < best_dist:
            best_dist = d
            best_name = _resolve(obj)
            best_center = c
            best_id = int(obj.get("id", -1))

    if best_name is None:
        raise RuntimeError("Could not find any movable target object in scene_3d for disturbance injection.")
    return best_name, best_center, best_id


def _pick_safe_nudge_delta(
    obj_center: np.ndarray,
    scene_3d: List[Dict[str, Any]],
    target_id: int,
    requested_delta: Optional[List[float]] = None,
    magnitude_m: float = 0.06,
) -> List[float]:
    """Choose a ~6cm lateral nudge that stays within robot workspace and clears nearby objects."""
    if requested_delta is not None:
        return [float(x) for x in requested_delta]

    candidates = [
        np.array([0.0, -magnitude_m, 0.0]),
        np.array([0.0, magnitude_m, 0.0]),
        np.array([-magnitude_m, 0.0, 0.0]),
        np.array([magnitude_m, 0.0, 0.0]),
        np.array([-magnitude_m * 0.75, -magnitude_m * 0.75, 0.0]),
        np.array([magnitude_m * 0.75, -magnitude_m * 0.75, 0.0]),
    ]

    other_centers: List[np.ndarray] = []
    for obj in scene_3d:
        if int(obj.get("id", -2)) == target_id or obj.get("center") is None:
            continue
        other_centers.append(np.asarray(obj["center"], dtype=np.float64))

    best_delta = candidates[0]
    best_clearance = -1.0
    for cand in candidates:
        new_pos = obj_center + cand
        # Stay safely inside robot_base reachable table area (x in [0.28, 0.78], y in [-0.36, 0.36])
        if not (0.28 <= new_pos[0] <= 0.78 and -0.36 <= new_pos[1] <= 0.36):
            continue
        if not other_centers:
            best_delta = cand
            break
        clearance = min(float(np.linalg.norm(new_pos[:2] - oc[:2])) for oc in other_centers)
        if clearance > best_clearance:
            best_clearance = clearance
            best_delta = cand

    return [round(float(best_delta[0]), 4), round(float(best_delta[1]), 4), 0.0]


async def run_clean_demo(
    suite: str,
    task_id: int,
    init_idx: int,
    out_dir: Path,
    max_turns: int = 15,
    fps: int = 20,
) -> Dict[str, Any]:
    """Run a clean LIBERO episode with full Skydive harness & export HUD MP4."""
    LiberoHarnessEnv, Libero3DPerception, AstraVLMClient, select_reasoning_effort, system_prompt, tools = (
        _import_live_components()
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "clean_snapshots"
    mp4_path = out_dir / f"clean_{suite}_task{task_id}_hud.mp4"

    env = LiberoHarnessEnv(suite_name=suite, task_id=task_id, init_state_idx=init_idx)
    vlm_client = AstraVLMClient()
    try:
        obs0 = env.reset()
        task_instruction = getattr(env, "task_instruction", None) or getattr(env, "language_instruction", f"{suite} task {task_id}")
        perception = Libero3DPerception(env)
        hud = HUDRecorder(output_mp4=mp4_path, fps=fps, snapshot_dir=snap_dir)

        cfg = HarnessConfig(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            max_phases_per_turn=8,
            hud_stride=3,
            hud_hold_key_frames=12,
        )
        res = await run_episode(
            task_instruction,
            env,
            perception,
            vlm_client,
            config=cfg,
            system_prompt=system_prompt,
            tools=tools,
            select_effort_fn=select_reasoning_effort,
            hud=hud,
        )
    finally:
        if hasattr(vlm_client, "close"):
            vlm_client.close()
        if hasattr(env, "close"):
            env.close()

    res_dict = res.to_dict()
    log_path = out_dir / f"clean_{suite}_task{task_id}_telemetry.json"
    log_path.write_text(json.dumps(res_dict, indent=2), encoding="utf-8")
    return {
        "mode": "clean",
        "suite": suite,
        "task_id": task_id,
        "env_success": res.env_success,
        "strict_finish_success": res.strict_finish_success,
        "total_turns": res.total_turns,
        "avg_vlm_wall_ms": res.avg_vlm_wall_ms,
        "avg_lookahead_hidden_ms": res.avg_lookahead_hidden_ms,
        "avg_visible_pause_ms": res.avg_visible_pause_ms,
        "lookahead_hits": res.lookahead_hits,
        "mp4_path": str(mp4_path),
        "hud_info": res.hud_info,
        "log_path": str(log_path),
    }


async def run_disturbance_recovery_demo(
    suite: str,
    task_id: int,
    init_idx: int,
    out_dir: Path,
    max_turns: int = 18,
    fps: int = 20,
    target_object: Optional[str] = None,
    delta_xyz: Optional[List[float]] = None,
    nudge_m: float = 0.06,
) -> Dict[str, Any]:
    """Run the live disturbance self-recovery demo with real GPT-6.2 Astra."""
    LiberoHarnessEnv, Libero3DPerception, AstraVLMClient, select_reasoning_effort, system_prompt, tools = (
        _import_live_components()
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "recovery_snapshots"
    mp4_path = out_dir / "disturbance_recovery_hud.mp4"

    env = LiberoHarnessEnv(suite_name=suite, task_id=task_id, init_state_idx=init_idx)
    vlm_client = AstraVLMClient()
    disturbance_log: Dict[str, Any] = {
        "injected": False,
        "target_object": None,
        "delta_xyz": None,
        "inject_turn": None,
        "inject_phase": None,
        "inject_step_i": None,
        "inject_wall_s": None,
        "pre_center": None,
        "post_center": None,
    }
    demo_t0 = time.perf_counter()

    try:
        env.reset()
        task_instruction = getattr(env, "task_instruction", None) or getattr(env, "language_instruction", f"{suite} task {task_id}")
        perception = Libero3DPerception(env)
        hud = HUDRecorder(output_mp4=mp4_path, fps=fps, snapshot_dir=snap_dir)
        project_fn = getattr(env, "project_3d_to_agentview", None)

        def disturbance_hook(
            *,
            turn: int,
            phase_idx: int,
            phase: Dict[str, Any],
            step_i: int,
            n_steps: int,
            env: Any,
            hud: Optional[HUDRecorder],
            hud_state: HUDState,
        ) -> None:
            # Trigger once, right as the first grasp phase begins (before fingers close on object!)
            pname = str(phase.get("name", "")).lower()
            is_closing_grasp = (pname == "grasp") or (float(phase.get("gripper", 1.0)) < 0.3 and step_i == 0)
            if disturbance_log["injected"] or not is_closing_grasp or step_i != 0:
                return

            obs_pre = env.get_observation(render_depth=True)
            scene_pre, _ = perception.extract_3d_and_som(obs_pre)
            grasp_xyz = np.asarray(phase["tcp_pose"][:3], dtype=np.float64)
            obj_name, obj_center, obj_id = _choose_disturbance_target(
                env, perception, grasp_xyz, preferred_object=target_object
            )
            chosen_delta = _pick_safe_nudge_delta(
                obj_center, scene_pre, obj_id, requested_delta=delta_xyz, magnitude_m=nudge_m
            )

            # Inject real physical disturbance in MuJoCo!
            inj_res = env.inject_disturbance(obj_name, chosen_delta)
            inject_wall_s = time.perf_counter() - demo_t0

            obs_post = env.get_observation(render_depth=True)
            scene_post, imgs_post = perception.extract_3d_and_som(obs_post)
            post_center = inj_res.get("post_frame") if isinstance(inj_res, dict) else None
            if post_center is None:
                for o in scene_post:
                    if int(o.get("id", -2)) == obj_id:
                        post_center = [round(float(x), 4) for x in o["center"]]
                        break

            disturbance_log.update({
                "injected": True,
                "target_object": obj_name,
                "delta_xyz": chosen_delta,
                "inject_turn": turn,
                "inject_phase": pname,
                "inject_step_i": step_i,
                "inject_wall_s": round(inject_wall_s, 4),
                "pre_center": [round(float(x), 4) for x in obj_center],
                "post_center": post_center,
                "inject_receipt": inj_res if isinstance(inj_res, dict) else None,
            })

            if hud is not None:
                ag_img, wr_img = _extract_camera_views(obs_post, imgs_post)
                dist_cm = float(np.linalg.norm(chosen_delta[:2])) * 100.0
                hud_state.episode_status = "RECOVERY"
                hud_state.gateway_status = f"EXTERNAL DISTURBANCE (+{dist_cm:.1f}cm)"
                hud_state.gateway_detail = f"Object '{obj_name}' displaced right before grasp!"
                hud_state.gateway_level = "warn"
                hud_state.alert_banner = f"DISTURBANCE INJECTED: '{obj_name}' NUDGED {dist_cm:.1f}cm!"
                hud_state.alert_banner_level = "warn"
                hud_state.robot_tcp = _get_robot_tcp(obs_post, env)
                hud_state.gripper_width_m = _get_gripper_width(obs_post, env)
                hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=14)
                hud.save_snapshot("02_disturbance_injected")
                hud_state.alert_banner = ""

        cfg = HarnessConfig(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            max_phases_per_turn=8,
            hud_stride=3,
            hud_hold_key_frames=14,
        )
        res = await run_episode(
            task_instruction,
            env,
            perception,
            vlm_client,
            config=cfg,
            system_prompt=system_prompt,
            tools=tools,
            select_effort_fn=select_reasoning_effort,
            hud=hud,
            step_hook=disturbance_hook,
        )
    finally:
        if hasattr(vlm_client, "close"):
            vlm_client.close()
        if hasattr(env, "close"):
            env.close()

    # Extract explicit recovery latency breakdown
    recovery_summary: Dict[str, Any] = {
        "disturbance": disturbance_log,
        "early_stop_empty_grasp_triggered": res.watchdog_empty_grasp_count > 0,
        "watchdog_empty_grasp_count": res.watchdog_empty_grasp_count,
        "env_success": res.env_success,
        "strict_finish_success": res.strict_finish_success,
        "total_turns": res.total_turns,
        "total_wall_s": res.total_wall_s,
    }
    # Find the exact turn where EARLY_STOP_EMPTY_GRASP happened and the immediately following recovery turn
    for idx, t in enumerate(res.turns):
        if t.get("receipt_status") == "EARLY_STOP_EMPTY_GRASP":
            recovery_summary["abort_turn"] = t["turn"]
            recovery_summary["aborted_phase"] = t.get("aborted_phase")
            recovery_summary["abort_reason"] = t.get("receipt_reason")
            if idx + 1 < len(res.turns):
                nxt = res.turns[idx + 1]
                recovery_summary["recovery_replan_turn"] = nxt["turn"]
                recovery_summary["recovery_effort"] = nxt["reasoning_effort"]
                recovery_summary["recovery_perception_ms"] = nxt["perception_ms"]
                recovery_summary["recovery_vlm_wall_ms"] = nxt["vlm_wall_ms"]
                recovery_summary["recovery_preview_ms"] = nxt["preview_ms"]
                recovery_summary["recovery_total_replan_ms"] = round(
                    nxt["perception_ms"] + nxt["vlm_wall_ms"] + nxt["preview_ms"], 2
                )
            break

    full_report = {
        "recovery_summary": recovery_summary,
        "episode": res.to_dict(),
    }
    log_path = out_dir / "disturbance_recovery_log.json"
    log_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    return {
        "mode": "disturbance",
        "suite": suite,
        "task_id": task_id,
        "recovery_summary": recovery_summary,
        "mp4_path": str(mp4_path),
        "hud_info": res.hud_info,
        "log_path": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Skydive HUD & Live Disturbance Self-Recovery Demo")
    parser.add_argument("--mode", choices=["clean", "disturbance", "both"], default="both")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-idx", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        default="outputs/disturbance_demo",
    )
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--target-object", default=None)
    parser.add_argument("--nudge-m", type=float, default=0.06)
    parser.add_argument("--delta-xyz", type=float, nargs=3, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    results: Dict[str, Any] = {}

    if args.mode in ("clean", "both"):
        results["clean"] = asyncio.run(
            run_clean_demo(
                suite=args.suite,
                task_id=args.task_id,
                init_idx=args.init_idx,
                out_dir=out_dir,
                max_turns=args.max_turns,
                fps=args.fps,
            )
        )

    if args.mode in ("disturbance", "both"):
        results["disturbance"] = asyncio.run(
            run_disturbance_recovery_demo(
                suite=args.suite,
                task_id=args.task_id,
                init_idx=args.init_idx,
                out_dir=out_dir,
                max_turns=args.max_turns,
                fps=args.fps,
                target_object=args.target_object,
                delta_xyz=args.delta_xyz,
                nudge_m=args.nudge_m,
            )
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

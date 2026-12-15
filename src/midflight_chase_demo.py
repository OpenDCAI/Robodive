"""Skydive-RUA v4 Signature Demo: Mid-Flight 13cm Chase & C2 OTG Hot-Swap (100% Pure RGB-D + SAM 3).

Implements skydive_harness.md §6.2 Shot #2:
- Real GPT-6.2 Astra plans a single 8-phase pick-and-place macro from Pure RGB-D + SAM 3 (`allow_sim_oracle=False`).
- While the Franka arm is flying mid-air toward the bowl (`SmoothHotSwapOTG`), the bowl is physically
  displaced 12-14cm across the table.
- Zero braking, zero abort, zero extra VLM turn: `VisualRGBDPerception.track_target_midflight()` locates
  the displaced bowl via GPU SAM 3 + RGB-D, `SharedControlState.hot_swap()` bends the arm mid-air along
  a silky C2 velocity-continuous arc (`min_turn_speed > 0.15 m/s`), grasps the displaced bowl, and places
  it cleanly on the plate in ONE continuous Skydive AR shot (`1.0` VLM turn, `env_success=True`)!
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import _extract_camera_views, _get_fast_hud_obs, _get_gripper_width, _get_robot_tcp
from hud_renderer import HUDRecorder, HUDState, export_preview_gif
from streaming_otg import OTGConfig, SharedControlState, SmoothHotSwapOTG


def _pick_closest_visual_object(
    scene_3d: List[Dict[str, Any]],
    grasp_xyz: np.ndarray,
) -> Dict[str, Any]:
    best_obj: Optional[Dict[str, Any]] = None
    best_d = 1e9
    for obj in scene_3d:
        if obj.get("is_fixture", False):
            continue
        c = obj.get("center")
        gp = obj.get("grasp_point", c)
        if c is None:
            continue
        d = min(
            float(np.linalg.norm(np.asarray(c[:2]) - grasp_xyz[:2])),
            float(np.linalg.norm(np.asarray(gp[:2]) - grasp_xyz[:2])),
        )
        if d < best_d:
            best_d = d
            best_obj = obj
    if best_obj is None:
        raise RuntimeError("No movable object found in visual scene_3d.")
    return best_obj


def _choose_midflight_displacement(
    obj_center: np.ndarray,
    scene_3d: List[Dict[str, Any]],
    target_id: int,
    magnitude_m: float = 0.13,
    requested_delta: Optional[List[float]] = None,
) -> List[float]:
    if requested_delta is not None:
        return [float(x) for x in requested_delta]
    # Prefer dramatic lateral -Y / +Y displacement within reachable table space
    candidates = [
        np.array([0.0, -magnitude_m, 0.0]),
        np.array([0.0, magnitude_m, 0.0]),
        np.array([-magnitude_m * 0.7, -magnitude_m * 0.7, 0.0]),
        np.array([-magnitude_m, 0.0, 0.0]),
    ]
    others = [
        np.asarray(o["center"], dtype=np.float64)
        for o in scene_3d
        if int(o.get("id", -2)) != target_id and o.get("center") is not None
    ]
    best_cand = candidates[0]
    best_clr = -1.0
    for cand in candidates:
        pos = obj_center + cand
        if not (0.35 <= pos[0] <= 0.74 and -0.34 <= pos[1] <= 0.34):
            continue
        clr = min((float(np.linalg.norm(pos[:2] - oc[:2])) for oc in others), default=1.0)
        if clr > best_clr:
            best_clr = clr
            best_cand = cand
    return [round(float(best_cand[0]), 4), round(float(best_cand[1]), 4), 0.0]


async def run_midflight_chase_demo(
    *,
    suite: str = "libero_spatial",
    task_id: int = 0,
    init_idx: int = 0,
    vision_url: str = "http://127.0.0.1:18900",
    out_dir: Path = Path("outputs/demos_v4"),
    mp4_name: str = "demo6_midflight_chase_hotswap.mp4",
    fps: int = 24,
    displace_m: float = 0.13,
    displace_tick: int = 7,
    delta_xyz: Optional[List[float]] = None,
    export_gif: bool = True,
) -> Dict[str, Any]:
    from eval_disturbance import EvaluatorDisturbanceHandle
    from libero_env import LiberoHarnessEnv
    import prompts
    from visual_perception import VisualRGBDPerception
    from vlm_client import AstraVLMClient

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "midflight_chase_snapshots"
    mp4_path = out_dir / mp4_name

    env = LiberoHarnessEnv(
        suite_name=suite,
        task_id=task_id,
        init_state_idx=init_idx,
        allow_sim_oracle=False,
    )
    disturb_handle = EvaluatorDisturbanceHandle(env)
    vlm_client = AstraVLMClient()
    hud_overhead_s = 0.0

    try:
        env.reset()
        task_instruction = getattr(env, "task_instruction", f"{suite} task {task_id}")
        perception = VisualRGBDPerception(env, vision_server_url=vision_url, task_instruction=task_instruction)
        hud = HUDRecorder(output_mp4=mp4_path, fps=fps, snapshot_dir=snap_dir)
        project_fn = env.project_3d_to_agentview

        ep_t0 = time.perf_counter()
        # 1. Pure Visual RGB-D + SAM 3 Scene Scan
        obs0 = env.get_observation(render_depth=True)
        p_t0 = time.perf_counter()
        scene_3d, imgs0 = perception.extract_3d_and_som(obs0, task_instruction=task_instruction)
        perc_ms = (time.perf_counter() - p_t0) * 1000.0

        # 2. Single-Call GPT-6.2 Astra 8-Phase Macro Plan
        v_t0 = time.perf_counter()
        plan = await vlm_client.call_with_cache(
            system_prompt=prompts.STATIC_SYSTEM_PROMPT,
            tools=prompts.STATIC_TOOLS,
            belief=f"Task: {task_instruction}. No steps completed yet.",
            receipt={"status": "INIT"},
            scene_3d=scene_3d,
            robot_tcp=_get_robot_tcp(obs0, env),
            gripper_width_m=_get_gripper_width(obs0, env),
            step=0,
            task_instruction=task_instruction,
            images=imgs0,
            reasoning_effort="low",
            max_tokens=950,
        )
        vlm_ms = float(getattr(plan, "latency_ms", 0.0) or ((time.perf_counter() - v_t0) * 1000.0))
        vlm_ttft_ms = float(getattr(plan, "ttft_ms", 0.0) or 0.0)

        phases: List[Dict[str, Any]] = [dict(p) for p in (plan.args.get("phases") or [])]
        if not phases:
            raise RuntimeError(f"VLM returned empty phases: {plan}")

        # Preview initial macro
        prev_t0 = time.perf_counter()
        prev_err = env.gateway_preview(phases, z_min=env.z_table_safe)
        prev_ms = (time.perf_counter() - prev_t0) * 1000.0
        if prev_err:
            raise RuntimeError(f"Initial gateway_preview rejected: {prev_err}")

        # Locate visual target closest to planned grasp phase
        grasp_phase_idx = next((i for i, p in enumerate(phases) if str(p.get("name", "")).lower() == "grasp"), 2)
        grasp_xyz = np.asarray(phases[min(grasp_phase_idx, len(phases) - 1)]["tcp_pose"][:3], dtype=np.float64)
        target_obj = _pick_closest_visual_object(scene_3d, grasp_xyz)
        target_label = str(target_obj.get("label", "black_bowl"))
        target_id = int(target_obj.get("id", -1))
        old_center = np.asarray(target_obj["center"], dtype=np.float64)
        old_rim_off = np.asarray(target_obj.get("rim_offset_xy") or [0.0, 0.0], dtype=np.float64)
        chosen_delta = _choose_midflight_displacement(
            old_center, scene_3d, target_id, magnitude_m=displace_m, requested_delta=delta_xyz
        )

        # Initialize HUD state
        hud_state = HUDState(
            task_instruction=task_instruction,
            turn=1,
            sim_step=0,
            perception_mode="visual_rgbd",
            sim_oracle_allowed=False,
            reasoning_effort="low",
            gateway_status=f"PREVIEW OK ({prev_ms:.1f}ms) | C2 OTG ARMED",
            gateway_detail=f"1-call {len(phases)}-phase macro + live SAM3 mid-flight tracker",
            gateway_level="ok",
            perception_ms=perc_ms,
            preview_ms=prev_ms,
            vlm_wall_ms=vlm_ms,
            vlm_ttft_ms=vlm_ttft_ms,
            visible_pause_ms=perc_ms + vlm_ms + prev_ms,
            prompt_tokens=int(getattr(plan, "prompt_tokens", 0) or 0),
            cached_tokens=int(getattr(plan, "cached_tokens", 0) or 0),
            subgoal_summary=str(plan.args.get("subgoal_summary", "Mid-flight chase & place")),
            phases=phases,
            active_phase_idx=0,
            robot_tcp=_get_robot_tcp(obs0, env),
            gripper_width_m=_get_gripper_width(obs0, env),
            empty_grasp_threshold_m=env.empty_grasp_width,
            belief=str(plan.args.get("updated_belief", "")),
        )

        def _push_hud(repeat: int = 1, snap_name: Optional[str] = None, obs_override: Any = None, imgs_override: Any = None) -> None:
            nonlocal hud_overhead_s
            h0 = time.perf_counter()
            obs_h = obs_override if obs_override is not None else _get_fast_hud_obs(env)
            ag, wr = _extract_camera_views(obs_h, imgs_override)
            if imgs_override is None and isinstance(ag, np.ndarray) and hasattr(perception, "_render_som_and_contours"):
                try:
                    ag = perception._render_som_and_contours(ag, perception.last_scene_3d, perception.last_masks)
                except Exception:
                    pass
            hud_state.elapsed_wall_s = max(0.0, h0 - ep_t0 - hud_overhead_s)
            hud_state.robot_tcp = _get_robot_tcp(obs_h, env)
            hud_state.gripper_width_m = _get_gripper_width(obs_h, env)
            hud.add_frame(ag, wr, hud_state, project_fn=project_fn, repeat=repeat)
            if snap_name:
                hud.save_snapshot(snap_name)
            hud_overhead_s += time.perf_counter() - h0

        _push_hud(repeat=4, snap_name="01_initial_approach", obs_override=obs0, imgs_override=imgs0)

        # 3. Execute Phase 0 (Approach) via C2 Velocity-Continuous SmoothHotSwapOTG with Live Mid-Flight Chase!
        otg = SmoothHotSwapOTG(OTGConfig(v_max=0.40, a_max=2.40, j_max=35.0, max_plant_lead_m=0.040))
        otg.reset(env.get_tcp_pose())
        p0_target = list(phases[0]["tcp_pose"])
        ctrl_state = SharedControlState(
            target_tcp=list(p0_target),
            target_gripper=float(phases[0].get("gripper", 1.0)),
            speed_scale=1.0,
            phase_name="approach",
        )

        sim_steps = 0
        last_force = 0.0
        hotswap_done = False
        hotswap_metrics: Dict[str, Any] = {}
        turn_speeds: List[float] = []
        max_pos_err = 0.0

        for tick in range(85):
            # Trigger mid-flight 13cm bowl displacement via standalone evaluator-only disturbance handle
            if not hotswap_done and tick == displace_tick:
                inj_res = disturb_handle.inject_disturbance(target_label, chosen_delta)
                t_track0 = time.perf_counter()
                obs_mid = env.get_observation(render_depth=True, render_wrist=False)
                track = perception.track_target_midflight(obs_mid, concept=target_label, prev_center=old_center)
                track_ms = (time.perf_counter() - t_track0) * 1000.0
                if not track.get("found"):
                    raise RuntimeError(f"Mid-flight SAM 3 tracker did not find {target_label!r}: {track}")

                t_swap0 = time.perf_counter()
                new_gp = [float(x) for x in track["grasp_point"]]
                new_yaw = float(track["grasp_yaw"])
                new_center = [float(x) for x in track["center"]]
                new_rim_off = np.asarray(track.get("rim_offset_xy") or [0.0, 0.0], dtype=np.float64)
                shift_cm = float(track["shift_m"]) * 100.0

                # Hot-swap active OTG approach target MID-FLIGHT (ZERO braking!)
                approach_z = max(float(p0_target[2]), float(track["z_top"]) + 0.11)
                new_approach = [new_gp[0], new_gp[1], approach_z, 3.1416, 0.0, new_yaw]
                ctrl_state.hot_swap(
                    new_approach,
                    target_gripper=1.0,
                    speed_label="fast",
                    phase_name="approach_chase",
                )
                ctrl_react_ms = (time.perf_counter() - t_swap0) * 1000.0

                # Dynamically shift downstream descend/grasp/lift (and update plate rim compensation)
                phases[0]["tcp_pose"] = list(new_approach)
                for pi in range(1, len(phases)):
                    pn = str(phases[pi].get("name", "")).lower()
                    if pi <= grasp_phase_idx + 1 and pn in ("descend", "grasp", "lift"):
                        pose_i = list(phases[pi]["tcp_pose"])
                        pose_i[0] = new_gp[0]
                        pose_i[1] = new_gp[1]
                        if pn in ("descend", "grasp"):
                            pose_i[2] = new_gp[2]
                        pose_i[5] = new_yaw
                        phases[pi]["tcp_pose"] = pose_i
                    elif pi > grasp_phase_idx + 1 and pn in ("move", "descend", "release", "lift"):
                        # Adjust placement XY if rim_offset_xy rotated from old_rim_off -> new_rim_off
                        rim_delta = new_rim_off - old_rim_off
                        pose_i = list(phases[pi]["tcp_pose"])
                        pose_i[0] = round(pose_i[0] + float(rim_delta[0]), 4)
                        pose_i[1] = round(pose_i[1] + float(rim_delta[1]), 4)
                        pose_i[5] = new_yaw
                        phases[pi]["tcp_pose"] = pose_i

                hotswap_done = True
                hotswap_metrics = {
                    "displace_tick": tick,
                    "target_label": target_label,
                    "delta_applied": inj_res.get("delta_applied", chosen_delta) if isinstance(inj_res, dict) else chosen_delta,
                    "tracked_shift_cm": round(shift_cm, 2),
                    "track_ms": round(track_ms, 2),
                    "ctrl_hotswap_ms": round(ctrl_react_ms, 3),
                    "old_center": [round(float(x), 4) for x in old_center],
                    "new_center": [round(float(x), 4) for x in new_center],
                    "new_grasp_point": [round(float(x), 4) for x in new_gp],
                    "new_grasp_yaw": round(new_yaw, 4),
                    "otg_revision": ctrl_state.revision,
                }

                # Update live AR overlays with ghost old target -> glowing cyan lock + bending C2 OTG arc!
                hud_state.phases = phases
                hud_state.hotswap_count = 1
                hud_state.hotswap_old_pt_3d = old_center.tolist()
                hud_state.hotswap_new_pt_3d = new_center
                hud_state.hotswap_label = f"HOT-SWAP +{shift_cm:.1f}cm ({track_ms:.0f}ms)"
                hud_state.otg_arc_3d = [
                    [float(x) for x in p[:3]]
                    for p in otg.preview_arc(ctrl_state.target_tcp, n_points=14, dt=0.05, speed_scale=ctrl_state.speed_scale)
                ]
                hud_state.gateway_status = f"C2 OTG MID-FLIGHT HOT-SWAP (+{shift_cm:.1f}cm)"
                hud_state.gateway_detail = f"ZERO STOP! SAM3 tracked in {track_ms:.0f}ms -> curved C2 arc"
                hud_state.gateway_level = "prefetch"
                hud_state.alert_banner = f"MID-FLIGHT HOT-SWAP (+{shift_cm:.1f}cm) -> NO STOP · C2 OTG CURVE!"
                hud_state.alert_banner_level = "prefetch"
                _push_hud(repeat=10, snap_name="02_midflight_hotswap_arc")
                hud_state.alert_banner = ""

            nxt_tcp, grip_cmd = otg.step_shared_state(
                ctrl_state,
                current_tcp=env.get_tcp_pose(),
                cur_force_n=last_force,
                dt=0.05,
            )
            st = env.step_controller(nxt_tcp, grip_cmd)
            sim_steps += 1
            last_force = float(getattr(st, "max_contact_force_n", 0.0))
            max_pos_err = max(max_pos_err, float(st.pos_error))
            hud_state.sim_step = sim_steps
            hud_state.pos_error_m = float(st.pos_error)

            cur_v_norm = float(np.linalg.norm(otg.vel[:3]))
            if hotswap_done and len(turn_speeds) < 12:
                turn_speeds.append(cur_v_norm)

            if tick % 2 == 0 or (hotswap_done and len(turn_speeds) <= 10):
                if hotswap_done:
                    hud_state.otg_arc_3d = [
                        [float(x) for x in p[:3]]
                        for p in otg.preview_arc(ctrl_state.target_tcp, n_points=12, dt=0.05, speed_scale=ctrl_state.speed_scale)
                    ]
                hud_state.active_phase_progress = min(0.99, tick / 35.0)
                _push_hud(repeat=1)

            dist_to_tgt = float(np.linalg.norm(np.asarray(st.tcp_pose[:3]) - np.asarray(ctrl_state.target_tcp[:3])))
            if hotswap_done and dist_to_tgt < 0.012:
                break

        hud_state.otg_arc_3d = None
        if turn_speeds:
            hotswap_metrics["min_turn_speed_mps"] = round(min(turn_speeds), 4)
            hotswap_metrics["max_turn_speed_mps"] = round(max(turn_speeds), 4)

        # 4. Seamlessly flow into remaining phases 1..N (descend -> grasp -> lift -> move -> descend -> release)
        for pi in range(1, len(phases)):
            ph = phases[pi]
            pname = str(ph.get("name", "move"))
            hud_state.active_phase_idx = pi
            hud_state.active_phase_progress = 0.0
            hud_state.gateway_status = f"C2 FLOW · PHASE {pi + 1}/{len(phases)} ({pname})"
            hud_state.gateway_detail = "Continuous 1-call execution (0 extra VLM turns!)"
            hud_state.gateway_level = "ok"

            traj = env.interpolate_40hz(ph["tcp_pose"], speed=ph.get("speed", "normal"), gripper=float(ph.get("gripper", 1.0)))
            n_st = len(traj)
            for si, tgt in enumerate(traj):
                st = env.step_controller(tgt, float(ph.get("gripper", 1.0)))
                sim_steps += 1
                max_pos_err = max(max_pos_err, float(st.pos_error))
                hud_state.sim_step = sim_steps
                hud_state.pos_error_m = float(st.pos_error)
                if si == 0 or si == n_st - 1 or si % 3 == 0:
                    hud_state.active_phase_progress = (si + 1) / max(n_st, 1)
                    snap = "03_curved_regrasp" if (pname == "grasp" and si == n_st - 1) else None
                    _push_hud(repeat=1, snap_name=snap)
            hud_state.completed_phases = list(hud_state.completed_phases) + [pname]
            hud_state.active_phase_idx = pi + 1

        policy_wall_s = max(0.0, time.perf_counter() - ep_t0 - hud_overhead_s)
        # External evaluator check strictly AFTER all planned phases complete (0% sim oracle during control!)
        solved = bool(env.check_success())
        hud_state.env_success = solved
        hud_state.episode_status = "SUCCESS" if solved else "FAILED"
        hud_state.gateway_status = "MID-FLIGHT CHASE SOLVED | 1 VLM TURN!" if solved else "DEMO ENDED"
        hud_state.gateway_detail = f"13cm hot-swap -> zero stop -> 1st-try grasp & place ({policy_wall_s:.2f}s)"
        hud_state.gateway_level = "ok" if solved else "warn"
        hud_state.alert_banner = (
            f"1-TURN SOLVED ({policy_wall_s:.1f}s) | ZERO-STOP +{hotswap_metrics.get('tracked_shift_cm', 0):.1f}cm MID-FLIGHT CHASE!"
            if solved
            else ""
        )
        hud_state.alert_banner_level = "ok"
        _push_hud(repeat=24, snap_name="04_task_solved_1turn")
        hud_info = hud.close()
        hud_info["hud_render_overhead_s"] = round(hud_overhead_s, 3)

        gif_info = None
        if export_gif:
            gif_info = export_preview_gif(mp4_path, out_dir / f"{mp4_path.stem}_preview.gif", width=720, fps=12, max_mb=7.5)

        summary = {
            "demo": "demo6_midflight_chase_hotswap",
            "perception_mode": "visual_rgbd",
            "allow_sim_oracle": False,
            "suite": suite,
            "task_id": task_id,
            "task_instruction": task_instruction,
            "env_success": solved,
            "total_vlm_turns": 1,
            "total_sim_steps": sim_steps,
            "policy_wall_s": round(policy_wall_s, 3),
            "perception_ms": round(perc_ms, 2),
            "vlm_wall_ms": round(vlm_ms, 2),
            "preview_ms": round(prev_ms, 2),
            "max_pos_err_m": round(max_pos_err, 4),
            "hotswap": hotswap_metrics,
            "hud_info": hud_info,
            "gif": gif_info,
        }
        log_path = out_dir / "demo6_midflight_chase_telemetry.json"
        log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        vlm_client.close()
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Skydive-RUA v4 Mid-Flight Chase & C2 OTG Hot-Swap Demo")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-idx", type=int, default=0)
    parser.add_argument("--vision-url", default=os.getenv("VISION_SERVER_URL", "http://127.0.0.1:18900"))
    parser.add_argument("--out-dir", default="outputs/demos_v4")
    parser.add_argument("--mp4-name", default="demo6_midflight_chase_hotswap.mp4")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--displace-m", type=float, default=0.13)
    parser.add_argument("--displace-tick", type=int, default=7)
    parser.add_argument("--delta-xyz", type=float, nargs=3, default=None)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    res = asyncio.run(
        run_midflight_chase_demo(
            suite=args.suite,
            task_id=args.task_id,
            init_idx=args.init_idx,
            vision_url=args.vision_url,
            out_dir=Path(args.out_dir),
            mp4_name=args.mp4_name,
            fps=args.fps,
            displace_m=args.displace_m,
            displace_tick=args.displace_tick,
            delta_xyz=args.delta_xyz,
            export_gif=not args.no_gif,
        )
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

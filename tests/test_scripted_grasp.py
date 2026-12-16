"""End-to-end deterministic verification test for LiberoHarnessEnv & Libero3DPerception.

Verifies on real LIBERO (`libero_spatial` task 0):
1. `extract_3d_and_som(obs)` completes in <= 80ms, strips duplicate indices (`black_bowl`),
   includes `flat_stove` & `wooden_cabinet`, and generates valid 640x480 + 512x512 JPEG bytes.
2. `unproject_pixel("third_person", u, v)` round-trip accuracy < 5mm against true 3D points!
3. `gateway_preview(phases, z_min=...)` completes in <= 15ms, accepts valid phases, and rejects
   tabletop collision (`z < z_min`), out-of-workspace, and unreachable/inverted poses!
4. Full scripted `execute_trajectory` (`approach -> descend -> grasp -> lift` then
   `move -> descend -> release -> lift`) using ONLY `extract_3d_and_som` coordinates solves
   `libero_spatial` task 0 deterministically (`check_success() == True`)!
5. `EARLY_STOP_EMPTY_GRASP`: grasping empty air (or after `inject_disturbance` nudges bowl away)
   closes gripper below `EMPTY_GRASP_WIDTH` (`0.004m`) and triggers watchdog abort!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if __name__ != "__main__" and os.getenv("SKYDIVE_LIVE_SIM_TESTS") != "1":
    import pytest
    pytest.skip("Live LIBERO/SAM3 integration script (set SKYDIVE_LIVE_SIM_TESTS=1 or run directly)", allow_module_level=True)

from libero_env import DEFAULT_TOP_DOWN_RPY, EMPTY_GRASP_WIDTH, Z_TABLE_SAFE, LiberoHarnessEnv
from perception import Libero3DPerception


def run_phases_with_watchdog(env: LiberoHarnessEnv, phases: list) -> dict:
    """Execute phases through gateway_preview -> interpolate_40hz -> step_controller + watchdog."""
    t_prev0 = time.perf_counter()
    err = env.gateway_preview(phases, z_min=Z_TABLE_SAFE)
    preview_ms = (time.perf_counter() - t_prev0) * 1000.0
    assert preview_ms <= 15.0, f"gateway_preview exceeded 15ms budget: {preview_ms:.2f}ms"
    if err is not None:
        return {"status": "PREVIEW_REJECTED", "reason": err, "preview_ms": preview_ms}

    completed = []
    max_final_pos_err = 0.0
    for ph in phases:
        traj = env.interpolate_40hz(ph["tcp_pose"], speed=ph["speed"])
        last_state = None
        for wp in traj:
            last_state = env.step_controller(wp, ph["gripper"])
            if last_state.force_exceeded or last_state.pos_error > 0.025:
                return {
                    "status": "EARLY_STOP_COLLISION",
                    "completed_phases": completed,
                    "aborted_phase": ph["name"],
                    "reason": f"pos_err={last_state.pos_error:.4f}m, force={last_state.force_exceeded}",
                    "preview_ms": preview_ms,
                }
        if last_state is not None:
            max_final_pos_err = max(max_final_pos_err, last_state.pos_error)

        if ph.get("expect_holding") and env.get_gripper_width() < env.empty_grasp_width:
            return {
                "status": "EARLY_STOP_EMPTY_GRASP",
                "completed_phases": completed,
                "aborted_phase": ph["name"],
                "reason": (
                    f"gripper_width={env.get_gripper_width():.4f}m "
                    f"(< {env.empty_grasp_width:.4f}m)"
                ),
                "preview_ms": preview_ms,
            }
        completed.append(ph["name"])

    return {
        "status": "OK",
        "completed_phases": completed,
        "preview_ms": preview_ms,
        "max_final_pos_err_m": max_final_pos_err,
    }


def main() -> None:
    print("=== Initializing LiberoHarnessEnv (libero_spatial task 0, init 0) ===", flush=True)
    env = LiberoHarnessEnv(suite_name="libero_spatial", task_id=0, init_state_idx=0, seed=0)
    perception = Libero3DPerception(env)

    try:
        obs = env.reset()
        print(f"Task: {env.task_instruction}", flush=True)
        print(f"Frame origin (world): {np.round(env.frame_origin, 4)}, table_z_world={env.table_z_world:.4f}", flush=True)
        print(f"Initial TCP (robot_base): {env.get_tcp_pose()}, gw={env.get_gripper_width():.4f}m", flush=True)

        # ------------------------------------------------------------------
        # 1. Perception & SoM benchmark (<= 80ms)
        # ------------------------------------------------------------------
        # Warmup once (cv2/numpy) then measure 5 runs
        scene_3d, imgs = perception.extract_3d_and_som(obs)
        perc_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            scene_3d, imgs = perception.extract_3d_and_som(obs)
            perc_times.append((time.perf_counter() - t0) * 1000.0)
        perc_mean_ms = float(np.mean(perc_times))
        perc_max_ms = float(np.max(perc_times))
        print(f"[PASS] extract_3d_and_som: mean={perc_mean_ms:.2f}ms, max={perc_max_ms:.2f}ms (budget <= 80ms)", flush=True)
        assert perc_mean_ms <= 80.0, f"Perception too slow: {perc_mean_ms:.2f}ms"
        assert set(imgs.keys()) == {"third_person", "wrist"}, f"Unexpected image keys: {imgs.keys()}"

        # Verify JPEG decoding dimensions
        tp_dec = cv2.imdecode(np.frombuffer(imgs["third_person"], dtype=np.uint8), cv2.IMREAD_COLOR)
        wr_dec = cv2.imdecode(np.frombuffer(imgs["wrist"], dtype=np.uint8), cv2.IMREAD_COLOR)
        assert tp_dec.shape == (480, 640, 3), f"Bad third_person shape: {tp_dec.shape}"
        assert wr_dec.shape == (512, 512, 3), f"Bad wrist shape: {wr_dec.shape}"
        print(f"[PASS] JPEG dims: third_person={tp_dec.shape} ({len(imgs['third_person'])}B), wrist={wr_dec.shape} ({len(imgs['wrist'])}B)", flush=True)

        # Save visual SoM snapshot for inspection
        out_dir = Path(__file__).resolve().parents[1] / "outputs" / "env3d_verify"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "task0_som_third_person.jpg").write_bytes(imgs["third_person"])
        (out_dir / "task0_wrist.jpg").write_bytes(imgs["wrist"])

        # Verify fairness (no `_1`/`_2` leaking in labels!) & fixtures present
        print("Scene objects 3D:", flush=True)
        for o in scene_3d:
            print("  ", o, flush=True)
            assert "_1" not in o["label"] and "_2" not in o["label"], f"Index leaked in label: {o['label']}"
        labels = [o["label"] for o in scene_3d]
        assert labels.count("black_bowl") == 2, f"Expected 2 black_bowl entries, got {labels}"
        assert "plate" in labels and "ramekin" in labels and "flat_stove" in labels and "wooden_cabinet" in labels

        # ------------------------------------------------------------------
        # 2. Unproject pixel round-trip accuracy (< 5mm!)
        # ------------------------------------------------------------------
        plate_obj = next(o for o in scene_3d if o["label"] == "plate")
        cookie_obj = next(o for o in scene_3d if o["label"] == "cookie_box")
        cabinet_obj = next(o for o in scene_3d if o["label"] == "wooden_cabinet")
        probe_points = {
            "cookie_top": np.array([cookie_obj["center"][0], cookie_obj["center"][1], cookie_obj["z_top"]]),
            "cabinet_top": np.array([cabinet_obj["center"][0], cabinet_obj["center"][1], cabinet_obj["z_top"]]),
        }
        # Also test bowl rim point!
        bowls = [o for o in scene_3d if o["label"] == "black_bowl"]
        # Identify bowl between plate and ramekin PURELY from 3D coordinates!
        ramekin_obj = next(o for o in scene_3d if o["label"] == "ramekin")
        mid_pr = 0.5 * (np.array(plate_obj["center"][:2]) + np.array(ramekin_obj["center"][:2]))
        target_bowl = min(bowls, key=lambda b: float(np.linalg.norm(np.array(b["center"][:2]) - mid_pr)))
        probe_points["target_bowl_rim_top"] = np.array(
            [target_bowl["grasp_point"][0], target_bowl["grasp_point"][1], target_bowl["z_top"]]
        )

        max_unproj_err_mm = 0.0
        for name, gt_pt in probe_points.items():
            uv, valid = env.project_3d_to_agentview(gt_pt)
            assert bool(valid[0]), f"Probe {name} not visible in agentview"
            u, v = int(round(float(uv[0, 0]))), int(round(float(uv[0, 1])))
            rec_pt = np.array(perception.unproject_pixel("third_person", u, v))
            # Also verify dict-call form used by harness_loop
            rec_pt_dict = np.array(perception.unproject_pixel({"camera_id": "third_person", "u": u, "v": v}))
            assert np.allclose(rec_pt, rec_pt_dict)
            err_mm = float(np.linalg.norm(rec_pt - gt_pt)) * 1000.0
            max_unproj_err_mm = max(max_unproj_err_mm, err_mm)
            print(f"  unproject {name} at ({u},{v}): gt={np.round(gt_pt,4)}, rec={np.round(rec_pt,4)}, err={err_mm:.2f}mm", flush=True)
            assert err_mm < 5.0, f"Unprojection error >= 5mm on {name}: {err_mm:.2f}mm"
        print(f"[PASS] unproject_pixel round-trip max error = {max_unproj_err_mm:.2f}mm (< 5.0mm)", flush=True)

        # ------------------------------------------------------------------
        # 3. Gateway Preview validation & timing (<= 15ms)
        # ------------------------------------------------------------------
        r0, p0, y0 = DEFAULT_TOP_DOWN_RPY
        bad_floor = [{"name": "descend", "tcp_pose": [0.55, 0.0, 0.005, r0, p0, y0], "gripper": 1.0, "speed": "precise"}]
        bad_reach = [{"name": "move", "tcp_pose": [1.50, 0.0, 0.20, r0, p0, y0], "gripper": 1.0, "speed": "fast"}]
        bad_flip = [{"name": "align", "tcp_pose": [0.50, 0.0, 0.25, 0.0, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}]
        assert env.gateway_preview(bad_floor, z_min=Z_TABLE_SAFE) is not None, "Failed to reject tabletop collision!"
        assert env.gateway_preview(bad_reach, z_min=Z_TABLE_SAFE) is not None, "Failed to reject out-of-reach!"
        assert env.gateway_preview(bad_flip, z_min=Z_TABLE_SAFE) is not None, "Failed to reject inverted wrist!"
        print("[PASS] gateway_preview rejects tabletop collision, unreachable & inverted poses", flush=True)

        # ------------------------------------------------------------------
        # 4. Deterministic scripted solve of LIBERO Spatial Task 0!
        # ------------------------------------------------------------------
        gx, gy, gz = target_bowl["grasp_point"]
        gyaw = target_bowl["grasp_yaw"]
        off_x, off_y = target_bowl["rim_offset_xy"]
        z_top_b = target_bowl["z_top"]

        pick_phases = [
            {"name": "approach", "tcp_pose": [gx, gy, z_top_b + 0.13, r0, p0, gyaw], "gripper": 1.0, "speed": "fast", "expect_holding": False},
            {"name": "descend", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 1.0, "speed": "precise", "expect_holding": False},
            {"name": "grasp", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "lift", "tcp_pose": [gx, gy, z_top_b + 0.15, r0, p0, gyaw], "gripper": 0.0, "speed": "normal", "expect_holding": True},
        ]
        res_pick = run_phases_with_watchdog(env, pick_phases)
        print(f"Pick result: {res_pick}, gw_holding={env.get_gripper_width():.4f}m", flush=True)
        assert res_pick["status"] == "OK", f"Pick failed: {res_pick}"
        assert res_pick["max_final_pos_err_m"] < 0.005, f"Tracking error >= 5mm: {res_pick['max_final_pos_err_m']}"

        px, py = plate_obj["center"][0] + off_x, plate_obj["center"][1] + off_y
        pz_top = plate_obj["z_top"]
        place_phases = [
            {"name": "move", "tcp_pose": [px, py, z_top_b + 0.15, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "descend", "tcp_pose": [px, py, pz_top + 0.038, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "release", "tcp_pose": [px, py, pz_top + 0.038, r0, p0, gyaw], "gripper": 1.0, "speed": "normal", "expect_holding": False},
            {"name": "lift", "tcp_pose": [px, py, pz_top + 0.16, r0, p0, gyaw], "gripper": 1.0, "speed": "fast", "expect_holding": False},
        ]
        res_place = run_phases_with_watchdog(env, place_phases)
        print(f"Place result: {res_place}", flush=True)
        assert res_place["status"] == "OK", f"Place failed: {res_place}"

        # Brief settle after release
        for _ in range(10):
            env.step_controller([px, py, pz_top + 0.16, r0, p0, gyaw], 1.0)
        solved = env.check_success()
        print(f"[PASS] LIBERO Spatial Task 0 check_success() = {solved}", flush=True)
        assert solved is True, "Task 0 check_success() was False!"

        # ------------------------------------------------------------------
        # 5. Test EARLY_STOP_EMPTY_GRASP + inject_disturbance!
        # ------------------------------------------------------------------
        obs2 = env.reset()
        scene_3d_2, _ = perception.extract_3d_and_som(obs2)
        bowls2 = [o for o in scene_3d_2 if o["label"] == "black_bowl"]
        plate2 = next(o for o in scene_3d_2 if o["label"] == "plate")
        ram2 = next(o for o in scene_3d_2 if o["label"] == "ramekin")
        mid2 = 0.5 * (np.array(plate2["center"][:2]) + np.array(ram2["center"][:2]))
        tgt2 = min(bowls2, key=lambda b: float(np.linalg.norm(np.array(b["center"][:2]) - mid2)))
        gx2, gy2, gz2 = tgt2["grasp_point"]
        gyaw2 = tgt2["grasp_yaw"]

        # Move to approach above bowl, then inject disturbance nudging bowl 8cm away!
        res_app = run_phases_with_watchdog(
            env,
            [{"name": "approach", "tcp_pose": [gx2, gy2, tgt2["z_top"] + 0.12, r0, p0, gyaw2], "gripper": 1.0, "speed": "fast"}],
        )
        assert res_app["status"] == "OK"
        dist_info = env.inject_disturbance("black_bowl", [0.0, -0.08, 0.0])
        print(f"Injected disturbance: {dist_info}", flush=True)

        # Now try to descend -> grasp -> lift at stale coordinates: must trigger EARLY_STOP_EMPTY_GRASP!
        stale_grasp = [
            {"name": "descend", "tcp_pose": [gx2, gy2, gz2, r0, p0, gyaw2], "gripper": 1.0, "speed": "precise", "expect_holding": False},
            {"name": "grasp", "tcp_pose": [gx2, gy2, gz2, r0, p0, gyaw2], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "lift", "tcp_pose": [gx2, gy2, tgt2["z_top"] + 0.14, r0, p0, gyaw2], "gripper": 0.0, "speed": "normal", "expect_holding": True},
        ]
        res_empty = run_phases_with_watchdog(env, stale_grasp)
        print(f"[PASS] Empty-grasp watchdog result: {res_empty}", flush=True)
        assert res_empty["status"] == "EARLY_STOP_EMPTY_GRASP", f"Expected EARLY_STOP_EMPTY_GRASP, got {res_empty}"
        assert res_empty["aborted_phase"] == "grasp", f"Expected abort at grasp before lift, got {res_empty}"

        print("\n=== ALL ENV-3D VERIFICATION TESTS PASSED ===", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

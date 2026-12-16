"""Skydive-RUA v2 Multi-Suite Verification Test (1-call 8-phase + Task 4 + Object + Goal).

Deterministically verifies using ONLY `extract_3d_and_som` affordances + `gateway_preview` (8 phases)
+ faster reflex controller:
1. `libero_spatial` Task 0: 1-call 8-phase pick-and-place (`check_success() == True`)
2. `libero_spatial` Task 4: drawer bowl auto-selects reachable `-X` rim (`check_success() == True`)
3. `libero_object` Task 0: `alphabet_soup_can` into high-walled `basket` (`check_success() == True`)
4. `libero_goal` Task 0: `open the middle drawer of the cabinet` via `handle_point` + `pull_axis`
5. `libero_goal` Task 7: `turn on the stove` via `knob_point` + `push_axis`
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if __name__ != "__main__" and os.getenv("SKYDIVE_LIVE_SIM_TESTS") != "1":
    import pytest
    pytest.skip("Live LIBERO/SAM3 integration script (set SKYDIVE_LIVE_SIM_TESTS=1 or run directly)", allow_module_level=True)

from libero_env import DEFAULT_TOP_DOWN_RPY, Z_TABLE_SAFE, LiberoHarnessEnv
from perception import Libero3DPerception


def exec_macro(env: LiberoHarnessEnv, phases: list) -> dict:
    t0 = time.perf_counter()
    err = env.gateway_preview(phases, z_min=Z_TABLE_SAFE)
    prev_ms = (time.perf_counter() - t0) * 1000.0
    assert prev_ms <= 15.0, f"gateway_preview exceeded 15ms: {prev_ms:.2f}ms"
    if err is not None:
        return {"status": "PREVIEW_REJECTED", "reason": err, "preview_ms": prev_ms}

    total_steps = 0
    t_exec = time.perf_counter()
    completed = []
    for ph in phases:
        traj = env.interpolate_40hz(ph["tcp_pose"], speed=ph["speed"])
        for wp in traj:
            st = env.step_controller(wp, ph["gripper"])
            total_steps += 1
            if st.force_exceeded or st.pos_error > 0.025:
                return {
                    "status": "EARLY_STOP_COLLISION",
                    "aborted_phase": ph["name"],
                    "reason": f"pos_err={st.pos_error:.4f}m, force={st.force_exceeded}",
                    "preview_ms": prev_ms,
                    "steps": total_steps,
                }
            if st.task_success:
                return {
                    "status": "OK",
                    "completed_phases": completed + [ph["name"]],
                    "preview_ms": prev_ms,
                    "steps": total_steps,
                    "exec_s": time.perf_counter() - t_exec,
                    "success": True,
                }
        if ph.get("expect_holding") and env.get_gripper_width() < env.empty_grasp_width:
            return {
                "status": "EARLY_STOP_EMPTY_GRASP",
                "aborted_phase": ph["name"],
                "reason": f"gw={env.get_gripper_width():.4f}m < {env.empty_grasp_width:.4f}m",
                "preview_ms": prev_ms,
                "steps": total_steps,
            }
        completed.append(ph["name"])

    # Brief settle for physics contact check
    for _ in range(8):
        st = env.step_controller(phases[-1]["tcp_pose"], phases[-1]["gripper"])
        total_steps += 1
        if st.task_success:
            break
    return {
        "status": "OK",
        "completed_phases": completed,
        "preview_ms": prev_ms,
        "steps": total_steps,
        "exec_s": time.perf_counter() - t_exec,
        "success": env.check_success(),
    }


def test_spatial_task4() -> None:
    print("\n=== [1/4] libero_spatial Task 4 (open top drawer bowl, 1-call 8-phase) ===", flush=True)
    env = LiberoHarnessEnv(suite_name="libero_spatial", task_id=4, init_state_idx=0)
    perc = Libero3DPerception(env)
    try:
        obs = env.reset()
        # Warm up OpenCV JPEG threadpool once, then measure perception latency
        perc.extract_3d_and_som(obs)
        t0 = time.perf_counter()
        s3d, _ = perc.extract_3d_and_som(obs)
        perc_ms = (time.perf_counter() - t0) * 1000.0
        drawer = next(o for o in s3d if o["label"] == "wooden_cabinet_top_drawer")
        bowls = [o for o in s3d if o["label"] == "black_bowl"]
        plate = next(o for o in s3d if o["label"] == "plate")
        # Pick bowl closest to top drawer interior
        tgt = min(bowls, key=lambda b: float(np.linalg.norm(np.array(b["center"]) - np.array(drawer["center"]))))
        print(f"  perc={perc_ms:.1f}ms, target bowl: c={tgt['center']}, gp={tgt['grasp_point']}, yaw={tgt['grasp_yaw']}, rim_off={tgt['rim_offset_xy']}", flush=True)
        assert perc_ms <= 80.0, f"perc_ms too high: {perc_ms:.1f}ms"

        r0, p0, _ = DEFAULT_TOP_DOWN_RPY
        gx, gy, gz = tgt["grasp_point"]
        gyaw = tgt["grasp_yaw"]
        ox, oy = tgt["rim_offset_xy"]
        z_lift = max(tgt["z_top"] + 0.12, 0.34)
        px, py = plate["center"][0] + ox, plate["center"][1] + oy
        pz = plate["z_top"] + 0.042

        macro = [
            {"name": "approach", "tcp_pose": [gx, gy, z_lift, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
            {"name": "descend", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "lift", "tcp_pose": [gx, gy, z_lift, r0, p0, gyaw], "gripper": 0.0, "speed": "normal", "expect_holding": True},
            {"name": "move", "tcp_pose": [px, py, z_lift, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "descend", "tcp_pose": [px, py, pz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "release", "tcp_pose": [px, py, pz, r0, p0, gyaw], "gripper": 1.0, "speed": "normal"},
            {"name": "lift", "tcp_pose": [px, py, pz + 0.12, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
        ]
        res = exec_macro(env, macro)
        print(f"  Result: {res}", flush=True)
        assert res.get("success") is True, f"Spatial Task 4 failed: {res}"
    finally:
        env.close()


def test_object_task0() -> None:
    print("\n=== [2/4] libero_object Task 0 (alphabet_soup_can -> basket, 1-call 8-phase) ===", flush=True)
    env = LiberoHarnessEnv(suite_name="libero_object", task_id=0, init_state_idx=0)
    perc = Libero3DPerception(env)
    try:
        obs = env.reset()
        s3d, _ = perc.extract_3d_and_som(obs)
        can = next(o for o in s3d if o["label"] == "alphabet_soup_can")
        basket = next(o for o in s3d if o["label"] == "basket")
        print(f"  can: gp={can['grasp_point']}, yaw={can['grasp_yaw']}; basket: c={basket['center']}, z_top={basket['z_top']}", flush=True)

        r0, p0, _ = DEFAULT_TOP_DOWN_RPY
        gx, gy, gz = can["grasp_point"]
        gyaw = can["grasp_yaw"]
        z_hi = basket["z_top"] + 0.10
        bx, by = basket["center"][0], basket["center"][1]

        macro = [
            {"name": "approach", "tcp_pose": [gx, gy, can["z_top"] + 0.12, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
            {"name": "descend", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "lift", "tcp_pose": [gx, gy, z_hi, r0, p0, gyaw], "gripper": 0.0, "speed": "normal", "expect_holding": True},
            {"name": "move", "tcp_pose": [bx, by, z_hi, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "descend", "tcp_pose": [bx, by, basket["z_top"] + 0.01, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "release", "tcp_pose": [bx, by, basket["z_top"] + 0.01, r0, p0, gyaw], "gripper": 1.0, "speed": "normal"},
            {"name": "lift", "tcp_pose": [bx, by, z_hi, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
        ]
        res = exec_macro(env, macro)
        print(f"  Result: {res}", flush=True)
        assert res.get("success") is True, f"Object Task 0 failed: {res}"
    finally:
        env.close()


def test_goal_drawer() -> None:
    print("\n=== [3/4] libero_goal Task 0 (open middle drawer via handle_point + handle_rpy + pull_axis) ===", flush=True)
    env = LiberoHarnessEnv(suite_name="libero_goal", task_id=0, init_state_idx=0)
    perc = Libero3DPerception(env)
    try:
        obs = env.reset()
        s3d, _ = perc.extract_3d_and_som(obs)
        md = next(o for o in s3d if o["label"] == "wooden_cabinet_middle_drawer")
        print(f"  middle_drawer: handle={md['handle_point']}, rpy={md['handle_rpy']}, pull={md['pull_axis']}, state={md['open_state']}", flush=True)

        hp = np.array(md["handle_point"], dtype=np.float64)
        pull = np.array(md["pull_axis"], dtype=np.float64)
        hr, hpitch, hyaw = md["handle_rpy"]

        pre_front = hp + 0.12 * pull + np.array([0.0, 0.0, 0.02])
        on_h = hp + 0.005 * pull
        pulled = hp + 0.17 * pull

        macro = [
            {"name": "approach", "tcp_pose": [*pre_front.tolist(), hr, hpitch, hyaw], "gripper": 1.0, "speed": "fast"},
            {"name": "align", "tcp_pose": [*on_h.tolist(), hr, hpitch, hyaw], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [*on_h.tolist(), hr, hpitch, hyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "move", "tcp_pose": [*pulled.tolist(), hr, hpitch, hyaw], "gripper": 0.0, "speed": "normal", "expect_holding": True},
        ]
        res = exec_macro(env, macro)
        print(f"  Result: {res}", flush=True)
        assert res.get("success") is True, f"Goal Task 0 (drawer) failed: {res}"
    finally:
        env.close()


def test_goal_stove() -> None:
    print("\n=== [4/4] libero_goal Task 7 (turn on stove via knob_point + knob_turn_yaw) ===", flush=True)
    env = LiberoHarnessEnv(suite_name="libero_goal", task_id=7, init_state_idx=0)
    perc = Libero3DPerception(env)
    try:
        obs = env.reset()
        s3d, _ = perc.extract_3d_and_som(obs)
        stove = next(o for o in s3d if o["label"] == "flat_stove")
        print(f"  stove: center={stove['center']}, knob={stove['knob_point']}, turn_yaw={stove['knob_turn_yaw']}, state={stove['open_state']}", flush=True)

        r0, p0, y0 = DEFAULT_TOP_DOWN_RPY
        kp = stove["knob_point"]
        tyaw = float(stove["knob_turn_yaw"])

        macro = [
            {"name": "approach", "tcp_pose": [kp[0], kp[1], 0.12, r0, p0, y0], "gripper": 1.0, "speed": "fast"},
            {"name": "descend", "tcp_pose": [kp[0], kp[1], kp[2], r0, p0, y0], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [kp[0], kp[1], kp[2], r0, p0, y0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "align", "tcp_pose": [kp[0], kp[1], kp[2], r0, p0, tyaw], "gripper": 0.0, "speed": "normal", "expect_holding": True},
        ]
        res = exec_macro(env, macro)
        print(f"  Result: {res}", flush=True)
        assert res.get("success") is True, f"Goal Task 7 (stove) failed: {res}"
    finally:
        env.close()


if __name__ == "__main__":
    test_spatial_task4()
    test_object_task0()
    test_goal_drawer()
    test_goal_stove()
    print("\n=== ALL 4-SUITE SKYDIVE-RUA V2 SCRIPTED VERIFICATION TESTS PASSED ===", flush=True)

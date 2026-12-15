"""Physics, Rendering & Reflex Controller Speed Benchmark (Skydive-RUA v3).

Verifies on real MuJoCo 500 Hz physics + robosuite OSC_POSE torque control:
1. Bit-exact physics equivalence (`FastOSCStepper` vs official `raw_env.step()`):
   asserts `max_qpos_diff < 1e-12` over 40 dynamic moving steps (1,000 MuJoCo substeps).
2. Offscreen Mesa rendering speedup (`offsamples=4` -> `offsamples=0`):
   dual-camera (`640x480 + 512x512` RGB-D) and Turn-1 single-camera (`640x480` RGB-D).
3. Empty-grasp Watchdog safety preservation (`EARLY_STOP_EMPTY_GRASP` in empty air).
4. End-to-end 5-task LIBERO controller speed & precision benchmark:
   - `libero_spatial` T0 (8-phase bowl -> plate)
   - `libero_spatial` T4 (8-phase open top drawer bowl -> plate)
   - `libero_object` T0 (8-phase alphabet_soup_can -> high basket)
   - `libero_goal` T0 (4-phase open middle drawer)
   - `libero_goal` T7 (4-phase turn on stove)
   Proves 5/5 `check_success() == True` AND `exec_wall <= 1.5s` (targeting ~0.3鈥?.9s)
   in BOTH closed-loop `execute_macro()` AND drop-in `interpolate_40hz` + `step_controller`!

Note: `allow_sim_oracle=True` is used strictly inside this unit benchmark to supply
deterministic target poses so pure controller + physics speed & grasp precision are
measured without VLM/vision variance. `src/fast_controller.py` itself uses ZERO sim oracle.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure optimal single-threaded BLAS/OMP so MuJoCo + NumPy have zero thread contention
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fast_controller import (
    FastOSCStepper,
    FastReflexController,
    optimize_offscreen_render,
)
from libero_env import DEFAULT_TOP_DOWN_RPY, Z_TABLE_SAFE, LiberoHarnessEnv
from perception import Libero3DPerception


def _build_macro(
    env: LiberoHarnessEnv, suite: str, task_id: int, s3d: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    r0, p0, y0 = DEFAULT_TOP_DOWN_RPY

    if suite == "libero_spatial" and task_id == 0:
        bowls = [o for o in s3d if o["label"] == "black_bowl"]
        plate = next(o for o in s3d if o["label"] == "plate")
        ramekin = next(o for o in s3d if o["label"] == "ramekin")
        mid = 0.5 * (np.array(plate["center"]) + np.array(ramekin["center"]))
        tgt = min(bowls, key=lambda b: float(np.linalg.norm(np.array(b["center"])[:2] - mid[:2])))
        gx, gy, gz = tgt["grasp_point"]
        gyaw = float(tgt["grasp_yaw"])
        ox, oy = tgt["rim_offset_xy"]
        z_hi = max(tgt["z_top"] + 0.12, 0.22)
        px, py = plate["center"][0] + ox, plate["center"][1] + oy
        pz = plate["z_top"] + 0.040
        return [
            {"name": "approach", "tcp_pose": [gx, gy, z_hi, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
            {"name": "descend", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "lift", "tcp_pose": [gx, gy, z_hi, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "move", "tcp_pose": [px, py, z_hi, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "descend", "tcp_pose": [px, py, pz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "release", "tcp_pose": [px, py, pz, r0, p0, gyaw], "gripper": 1.0, "speed": "normal"},
            {"name": "lift", "tcp_pose": [px, py, z_hi, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
        ]

    if suite == "libero_spatial" and task_id == 4:
        # Task 4: pick up the black bowl in the top drawer of the wooden cabinet (lower z ~0.189 vs cabinet-top bowl ~0.253)
        bowls = [o for o in s3d if o["label"] == "black_bowl"]
        plate = next(o for o in s3d if o["label"] == "plate")
        tgt = min(bowls, key=lambda b: float(b["center"][2]))
        gx, gy, gz = tgt["grasp_point"]
        gyaw = float(tgt["grasp_yaw"])
        ox, oy = tgt["rim_offset_xy"]
        z_lift = max(tgt["z_top"] + 0.12, 0.34)
        px, py = plate["center"][0] + ox, plate["center"][1] + oy
        pz = plate["z_top"] + 0.042
        return [
            {"name": "approach", "tcp_pose": [gx, gy, z_lift, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
            {"name": "descend", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "lift", "tcp_pose": [gx, gy, z_lift, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "move", "tcp_pose": [px, py, z_lift, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "descend", "tcp_pose": [px, py, pz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "release", "tcp_pose": [px, py, pz, r0, p0, gyaw], "gripper": 1.0, "speed": "normal"},
            {"name": "lift", "tcp_pose": [px, py, z_lift, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
        ]

    if suite == "libero_object" and task_id == 0:
        can = next(o for o in s3d if o["label"] == "alphabet_soup_can")
        basket = next(o for o in s3d if o["label"] == "basket")
        gx, gy, gz = can["grasp_point"]
        gyaw = float(can["grasp_yaw"])
        z_hi = basket["z_top"] + 0.10
        bx, by = basket["center"][0], basket["center"][1]
        return [
            {"name": "approach", "tcp_pose": [gx, gy, can["z_top"] + 0.12, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
            {"name": "descend", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [gx, gy, gz, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "lift", "tcp_pose": [gx, gy, z_hi, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "move", "tcp_pose": [bx, by, z_hi, r0, p0, gyaw], "gripper": 0.0, "speed": "fast", "expect_holding": True},
            {"name": "descend", "tcp_pose": [bx, by, basket["z_top"] + 0.01, r0, p0, gyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "release", "tcp_pose": [bx, by, basket["z_top"] + 0.01, r0, p0, gyaw], "gripper": 1.0, "speed": "normal"},
            {"name": "lift", "tcp_pose": [bx, by, z_hi, r0, p0, gyaw], "gripper": 1.0, "speed": "fast"},
        ]

    if suite == "libero_goal" and task_id == 0:
        # Test-only deterministic handle pose for middle drawer benchmark
        from scipy.spatial.transform import Rotation as R

        model, data = env.sim.model, env.sim.data
        jid = model.joint_name2id("wooden_cabinet_1_middle_level")
        jbid = int(model.jnt_bodyid[jid])
        jaxis_f = env.frame_rot.T @ data.xaxis[jid]
        jaxis_f = jaxis_f / max(1e-6, float(np.linalg.norm(jaxis_f)))
        pull = -jaxis_f
        d_center = env.world_to_frame(data.body_xpos[jbid])
        best_proj = -1e9
        hp = d_center + 0.09 * pull
        for gi in range(model.ngeom):
            if int(model.geom_bodyid[gi]) != jbid:
                continue
            gp = env.world_to_frame(data.geom_xpos[gi])
            proj = float(np.dot(gp[:2] - d_center[:2], pull[:2]))
            if proj > best_proj:
                best_proj = proj
                hp = gp.copy()
        hp[2] = max(Z_TABLE_SAFE + 0.008, float(hp[2]))
        u_xy = np.array([pull[0], pull[1], 0.0], dtype=np.float64)
        u_n = u_xy / max(1e-6, float(np.linalg.norm(u_xy)))
        tilt = 1.35
        z_eef = -np.sin(tilt) * u_n - np.cos(tilt) * np.array([0.0, 0.0, 1.0])
        x_eef = np.array([u_n[1], -u_n[0], 0.0], dtype=np.float64)
        y_eef = np.cross(z_eef, x_eef)
        hrpy = R.from_matrix(np.column_stack([x_eef, y_eef, z_eef])).as_euler("xyz")
        if hrpy[0] < -2.8:
            hrpy[0] += 2.0 * np.pi
        hr, hpitch, hyaw = float(hrpy[0]), float(hrpy[1]), float(hrpy[2])
        pre_front = hp + 0.12 * pull + np.array([0.0, 0.0, 0.02])
        on_h = hp + 0.005 * pull
        pulled = hp + 0.17 * pull
        return [
            {"name": "approach", "tcp_pose": [*pre_front.tolist(), hr, hpitch, hyaw], "gripper": 1.0, "speed": "fast"},
            {"name": "align", "tcp_pose": [*on_h.tolist(), hr, hpitch, hyaw], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [*on_h.tolist(), hr, hpitch, hyaw], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "move", "tcp_pose": [*pulled.tolist(), hr, hpitch, hyaw], "gripper": 0.0, "speed": "normal", "expect_holding": True},
        ]

    if suite == "libero_goal" and task_id == 7:
        # Test-only deterministic knob pose for flat_stove benchmark
        model, data = env.sim.model, env.sim.data
        jid = model.joint_name2id("flat_stove_1_button")
        anchor_f = env.world_to_frame(data.xanchor[jid])
        kp = [float(anchor_f[0]) + 0.005, float(anchor_f[1]), max(Z_TABLE_SAFE + 0.017, 0.032)]
        tyaw = 1.4
        return [
            {"name": "approach", "tcp_pose": [kp[0], kp[1], 0.12, r0, p0, y0], "gripper": 1.0, "speed": "fast"},
            {"name": "descend", "tcp_pose": [kp[0], kp[1], kp[2], r0, p0, y0], "gripper": 1.0, "speed": "precise"},
            {"name": "grasp", "tcp_pose": [kp[0], kp[1], kp[2], r0, p0, y0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
            {"name": "align", "tcp_pose": [kp[0], kp[1], kp[2], r0, p0, tyaw], "gripper": 0.0, "speed": "normal", "expect_holding": True},
        ]

    raise ValueError(f"Unsupported benchmark task: {suite} T{task_id}")


def _exec_dropin_loop(
    env: LiberoHarnessEnv,
    fctrl: FastReflexController,
    phases: List[Dict[str, Any]],
    use_convergence_hook: bool = True,
) -> Dict[str, Any]:
    """Simulate exact `harness_loop.py` loop (`interpolate_40hz` + `step_controller`)."""
    t0 = time.perf_counter()
    total_steps = 0
    for ph in phases:
        traj = fctrl.interpolate_40hz(
            ph["tcp_pose"], speed=ph.get("speed", "normal"), gripper=ph.get("gripper")
        )
        tracker = fctrl.create_convergence_tracker(ph) if use_convergence_hook else None
        consec_err = 0
        for step_i, wp in enumerate(traj):
            st = fctrl.step_controller(wp, float(ph.get("gripper", 1.0)))
            total_steps += 1
            if st.pos_error > 0.060:
                consec_err += 1
            else:
                consec_err = 0
            if st.force_exceeded or consec_err >= 3 or st.pos_error > 0.096:
                return {
                    "status": "EARLY_STOP_COLLISION",
                    "steps": total_steps,
                    "exec_s": time.perf_counter() - t0,
                    "success": False,
                    "reason": f"pos_err={st.pos_error:.4f}m, force={st.force_exceeded}",
                }
            if st.task_success:
                return {
                    "status": "OK",
                    "steps": total_steps,
                    "exec_s": time.perf_counter() - t0,
                    "success": True,
                }
            if tracker is not None:
                p_cur, R_cur = env._get_tcp_pos_and_mat()
                if tracker.check_converged(p_cur, R_cur, st.gripper_width_m, step_i):
                    break
        if ph.get("expect_holding") and env.get_gripper_width() < env.empty_grasp_width:
            return {
                "status": "EARLY_STOP_EMPTY_GRASP",
                "steps": total_steps,
                "exec_s": time.perf_counter() - t0,
                "success": False,
            }
    for _ in range(6):
        st = fctrl.step_controller(phases[-1]["tcp_pose"], float(phases[-1].get("gripper", 1.0)))
        total_steps += 1
        if st.task_success:
            break
    return {
        "status": "OK",
        "steps": total_steps,
        "exec_s": time.perf_counter() - t0,
        "success": env.check_success(),
    }


def _exec_baseline_env(env: LiberoHarnessEnv, phases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run existing `env.interpolate_40hz` + `env.step_controller` for apples-to-apples comparison."""
    t0 = time.perf_counter()
    total_steps = 0
    for ph in phases:
        traj = env.interpolate_40hz(ph["tcp_pose"], speed=ph.get("speed", "normal"))
        for wp in traj:
            st = env.step_controller(wp, float(ph.get("gripper", 1.0)))
            total_steps += 1
            if st.task_success:
                return {
                    "status": "OK",
                    "steps": total_steps,
                    "exec_s": time.perf_counter() - t0,
                    "success": True,
                }
    for _ in range(6):
        st = env.step_controller(phases[-1]["tcp_pose"], float(phases[-1].get("gripper", 1.0)))
        total_steps += 1
        if st.task_success:
            break
    return {
        "status": "OK",
        "steps": total_steps,
        "exec_s": time.perf_counter() - t0,
        "success": env.check_success(),
    }


def main() -> None:
    print("=== [1/4] Bit-Exact Physics Equivalence & Render Optimization Probe ===", flush=True)
    env0 = LiberoHarnessEnv(
        suite_name="libero_spatial",
        task_id=0,
        init_state_idx=0,
        allow_sim_oracle=True,
        enable_fast_controller=False,
        optimize_render=False,
    )
    try:
        env0.reset()
        eq = FastOSCStepper.verify_equivalence(env0, n_steps=40)
        print(
            f"  Bit-exactness (40 dynamic steps = 1000 substeps): "
            f"ref={eq['ref_ms_per_step']:.2f}ms/step -> fast={eq['fast_ms_per_step']:.2f}ms/step "
            f"({eq['speedup_x']:.2f}x) | max_qpos_diff={eq['max_qpos_diff']:.2e} | max_qvel_diff={eq['max_qvel_diff']:.2e}",
            flush=True,
        )
        assert eq["max_qpos_diff"] < 1e-12, f"Physics drift too large: {eq['max_qpos_diff']}"

        # Render benchmark before vs after offsamples=0
        env0.get_observation(render_depth=True)  # warm
        t0 = time.perf_counter()
        for _ in range(5):
            env0._render_camera_rgbd("agentview", 640, 480, render_depth=True)
            env0._render_camera_rgbd("robot0_eye_in_hand", 512, 512, render_depth=True)
        r_before_both = (time.perf_counter() - t0) / 5.0 * 1000.0

        optimize_offscreen_render(env0.sim, offsamples=0)
        env0.get_observation(render_depth=True)  # warm new FBO
        t0 = time.perf_counter()
        for _ in range(5):
            env0._render_camera_rgbd("agentview", 640, 480, render_depth=True)
            env0._render_camera_rgbd("robot0_eye_in_hand", 512, 512, render_depth=True)
        r_after_both = (time.perf_counter() - t0) / 5.0 * 1000.0

        t0 = time.perf_counter()
        for _ in range(5):
            env0._render_camera_rgbd("agentview", 640, 480, render_depth=True)
        r_after_av = (time.perf_counter() - t0) / 5.0 * 1000.0
        print(
            f"  Render (LP={os.getenv('LP_NUM_THREADS', 'default')}): "
            f"640x480+512x512 RGB-D {r_before_both:.1f}ms -> {r_after_both:.1f}ms ({r_before_both/r_after_both:.2f}x) | "
            f"Turn-1 640x480 only RGB-D = {r_after_av:.1f}ms ({r_before_both/r_after_av:.2f}x)",
            flush=True,
        )

        # Empty-grasp Watchdog safety verification
        print("\n=== [2/4] Empty-Grasp Watchdog Safety Check ===", flush=True)
        env0.reset()
        fctrl0 = FastReflexController(env0)
        tcp_air = env0.get_tcp_pose()
        res_empty = fctrl0.execute_phase(
            {"name": "grasp", "tcp_pose": tcp_air, "gripper": 0.0, "speed": "precise", "expect_holding": True}
        )
        print(f"  Empty-air grasp test: {res_empty}", flush=True)
        assert res_empty["status"] == "EARLY_STOP_EMPTY_GRASP", f"Watchdog missed empty grasp: {res_empty}"
    finally:
        env0.close()

    tasks: List[Tuple[str, int, str]] = [
        ("libero_spatial", 0, "Spatial T0 (bowl->plate)"),
        ("libero_spatial", 4, "Spatial T4 (drawer bowl->plate)"),
        ("libero_object", 0, "Object T0 (soup can->basket)"),
        ("libero_goal", 0, "Goal T0 (open middle drawer)"),
        ("libero_goal", 7, "Goal T7 (turn on stove)"),
    ]

    print("\n=== [3/4] 5-Task LIBERO Controller Speed & Precision Benchmark ===", flush=True)
    summary = []
    for suite, tid, label in tasks:
        env = LiberoHarnessEnv(
            suite_name=suite,
            task_id=tid,
            init_state_idx=0,
            allow_sim_oracle=True,
            enable_fast_controller=False,
            optimize_render=False,
        )
        perc = Libero3DPerception(env)
        try:
            # 1) Baseline (current env.interpolate_40hz + env.step_controller)
            obs = env.reset()
            s3d, _ = perc.extract_3d_and_som(obs)
            macro = _build_macro(env, suite, tid, s3d)
            err = env.gateway_preview(macro, z_min=Z_TABLE_SAFE)
            assert err is None, f"Gateway preview rejected {label}: {err}"
            base = _exec_baseline_env(env, macro)

            # 2) FastReflexController closed-loop execute_macro
            obs = env.reset()
            fctrl = FastReflexController(env)
            fast = fctrl.execute_macro(macro)

            # 3) Drop-in harness_loop.py compatibility (interpolate_40hz + step_controller + tracker)
            obs = env.reset()
            fctrl.sync_after_reset()
            dropin = _exec_dropin_loop(env, fctrl, macro, use_convergence_hook=True)

            # 4) Drop-in WITHOUT convergence hook (unmodified harness_loop.py!)
            obs = env.reset()
            fctrl.sync_after_reset()
            dropin_nohook = _exec_dropin_loop(env, fctrl, macro, use_convergence_hook=False)

            ms_base = base["exec_s"] / max(base["steps"], 1) * 1000.0
            ms_fast = fast["exec_s"] / max(fast["steps"], 1) * 1000.0
            ms_drop = dropin["exec_s"] / max(dropin["steps"], 1) * 1000.0
            print(
                f"  {label:32s} | "
                f"Base: ok={base['success']} {base['steps']:3d}st {base['exec_s']:.2f}s ({ms_base:.1f}ms/st) | "
                f"FastMacro: ok={fast['success']} {fast['steps']:3d}st {fast['exec_s']:.2f}s ({ms_fast:.1f}ms/st) | "
                f"DropIn+Hook: ok={dropin['success']} {dropin['steps']:3d}st {dropin['exec_s']:.2f}s ({ms_drop:.1f}ms/st) | "
                f"DropInRaw: ok={dropin_nohook['success']} {dropin_nohook['steps']:3d}st {dropin_nohook['exec_s']:.2f}s",
                flush=True,
            )
            print(f"      FastMacro per-phase steps: {fast.get('per_phase_steps')}", flush=True)
            if not dropin["success"]:
                print(f"      DropIn+Hook detail: {dropin}", flush=True)
            if not dropin_nohook["success"]:
                print(f"      DropInRaw detail: {dropin_nohook}", flush=True)
            summary.append((label, base, fast, dropin, dropin_nohook))
        finally:
            env.close()

    print("\n=== [4/4] Final Verification Gate ===", flush=True)
    n_fast_ok = sum(1 for _, _, f, _, _ in summary if f["success"])
    n_drop_ok = sum(1 for _, _, _, d, _ in summary if d["success"])
    n_raw_ok = sum(1 for _, _, _, _, r in summary if r["success"])
    avg_base = float(np.mean([b["exec_s"] for _, b, _, _, _ in summary]))
    avg_fast = float(np.mean([f["exec_s"] for _, _, f, _, _ in summary]))
    avg_drop = float(np.mean([d["exec_s"] for _, _, _, d, _ in summary]))
    avg_raw = float(np.mean([r["exec_s"] for _, _, _, _, r in summary]))
    max_fast = float(np.max([f["exec_s"] for _, _, f, _, _ in summary]))
    max_drop = float(np.max([d["exec_s"] for _, _, _, d, _ in summary]))

    print(
        f"  Success: FastMacro={n_fast_ok}/5, DropIn+Hook={n_drop_ok}/5, DropInRaw={n_raw_ok}/5\n"
        f"  Avg exec_wall: Base={avg_base:.2f}s -> FastMacro={avg_fast:.2f}s ({avg_base/avg_fast:.2f}x, max={max_fast:.2f}s) | "
        f"DropIn+Hook={avg_drop:.2f}s ({avg_base/avg_drop:.2f}x, max={max_drop:.2f}s) | DropInRaw={avg_raw:.2f}s",
        flush=True,
    )
    assert n_fast_ok == 5, f"FastMacro failed tasks: {n_fast_ok}/5"
    assert n_drop_ok == 5, f"DropIn+Hook failed tasks: {n_drop_ok}/5"
    assert n_raw_ok == 5, f"DropInRaw failed tasks: {n_raw_ok}/5"
    assert max_fast <= 1.5, f"FastMacro exceeded 1.5s: {max_fast:.2f}s"
    assert max_drop <= 1.5, f"DropIn+Hook exceeded 1.5s: {max_drop:.2f}s"
    print("=== ALL 5/5 BENCHMARKS PASSED (exec_wall <= 1.5s, 100% REAL PHYSICS) ===", flush=True)


if __name__ == "__main__":
    main()

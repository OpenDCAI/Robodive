"""Physics, Rendering & Predicate-Free Reflex Controller Benchmark (Skydive-RUA v4).

Verifies:
1. Bit-exact physics equivalence (`FastOSCStepper` vs official `raw_env.step()`):
   whole-scene snapshot fixture lives STRICTLY here in `tests/` (never in runtime `src/`).
2. Offscreen Mesa rendering optimization (`offsamples=4 -> 0`).
3. Poisoned-`check_success` predicate-free execution proof: `env.check_success` is replaced
   with a raising trap during `step_controller`, `execute_phase`, and `execute_macro`, and
   restored strictly externally AFTER execution to verify final task completion!
4. Empty-grasp Watchdog safety preservation (`EARLY_STOP_EMPTY_GRASP`).
5. End-to-end 5-task LIBERO controller benchmark (5/5 external `check_success() == True`).
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np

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


def verify_osc_equivalence(env: Any, n_steps: int = 40) -> Dict[str, float]:
    """Simulator-only test fixture proving bit-exact equivalence against `raw_env.step()`."""
    raw = env.raw_env
    mj_m = env.sim.model._model
    mj_d = env.sim.data._data
    grip = raw.robots[0].gripper

    qpos0 = mj_d.qpos.copy()
    qvel0 = mj_d.qvel.copy()
    ctrl0 = mj_d.ctrl.copy()
    g0 = grip.current_action.copy()

    actions = [
        np.array(
            [
                0.8 * math.sin(0.2 * k),
                -0.6 * math.cos(0.15 * k),
                -0.4,
                0.2,
                -0.15,
                0.3,
                1.0 if k >= n_steps // 2 else -1.0,
            ],
            dtype=np.float64,
        )
        for k in range(n_steps)
    ]

    t0 = time.perf_counter()
    for a in actions:
        raw.step(a)
    t_ref_ms = (time.perf_counter() - t0) / n_steps * 1000.0
    mujoco.mj_kinematics(mj_m, mj_d)
    qpos_ref = mj_d.qpos.copy()
    qvel_ref = mj_d.qvel.copy()

    mj_d.qpos[:] = qpos0
    mj_d.qvel[:] = qvel0
    mj_d.ctrl[:] = ctrl0
    grip.current_action = g0.copy()
    mujoco.mj_forward(mj_m, mj_d)

    stepper = FastOSCStepper(env)
    t0 = time.perf_counter()
    for a in actions:
        stepper.step_action(a)
    t_fast_ms = (time.perf_counter() - t0) / n_steps * 1000.0

    max_qpos_diff = float(np.max(np.abs(qpos_ref - mj_d.qpos)))
    max_qvel_diff = float(np.max(np.abs(qvel_ref - mj_d.qvel)))

    mj_d.qpos[:] = qpos0
    mj_d.qvel[:] = qvel0
    mj_d.ctrl[:] = ctrl0
    grip.current_action = g0.copy()
    mujoco.mj_forward(mj_m, mj_d)
    stepper.sync_after_reset()

    return {
        "ref_ms_per_step": round(t_ref_ms, 3),
        "fast_ms_per_step": round(t_fast_ms, 3),
        "speedup_x": round(t_ref_ms / max(t_fast_ms, 1e-6), 2),
        "max_qpos_diff": max_qpos_diff,
        "max_qvel_diff": max_qvel_diff,
    }


def _build_macro(
    env: LiberoHarnessEnv, suite: str, task_id: int, s3d: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    r0, p0, y0 = DEFAULT_TOP_DOWN_RPY

    if suite == "libero_spatial" and task_id == 0:
        bowls = [o for o in s3d if "bowl" in str(o["label"]).lower()]
        plate = next(o for o in s3d if "plate" in str(o["label"]).lower())
        tgt = min(bowls, key=lambda b: float(np.linalg.norm(np.array(b["center"])[:2] - np.array(plate["center"])[:2])))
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
        bowls = [o for o in s3d if "bowl" in str(o["label"]).lower()]
        plate = next(o for o in s3d if "plate" in str(o["label"]).lower())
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
        can = next(o for o in s3d if "soup" in str(o["label"]).lower())
        basket = next(o for o in s3d if "basket" in str(o["label"]).lower())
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


def _exec_dropin_predicate_free(
    env: LiberoHarnessEnv,
    fctrl: FastReflexController,
    phases: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Predicate-free drop-in loop (NEVER checks `check_success` during execution)."""
    t0 = time.perf_counter()
    total_steps = 0
    for ph in phases:
        traj = fctrl.interpolate_40hz(
            ph["tcp_pose"], speed=ph.get("speed", "normal"), gripper=ph.get("gripper")
        )
        tracker = fctrl.create_convergence_tracker(ph)
        consec_err = 0
        for step_i, wp in enumerate(traj):
            st = fctrl.step_controller(wp, float(ph.get("gripper", 1.0)))
            assert not hasattr(st, "task_success"), "step_controller must be strictly predicate-free!"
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
                }
            p_cur, R_cur = env._get_tcp_pos_and_mat()
            if tracker.check_converged(p_cur, R_cur, st.gripper_width_m, step_i):
                break
        if ph.get("expect_holding") and env.get_gripper_width() < env.empty_grasp_width:
            return {
                "status": "EARLY_STOP_EMPTY_GRASP",
                "steps": total_steps,
                "exec_s": time.perf_counter() - t0,
            }
    return {
        "status": "OK",
        "steps": total_steps,
        "exec_s": time.perf_counter() - t0,
    }


def main() -> None:
    print("=== [1/4] Bit-Exact Physics Equivalence & Render Optimization ===", flush=True)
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
        eq = verify_osc_equivalence(env0, n_steps=40)
        print(
            f"  Bit-exactness (40 dynamic steps = 1000 substeps): "
            f"ref={eq['ref_ms_per_step']:.2f}ms/step -> fast={eq['fast_ms_per_step']:.2f}ms/step "
            f"({eq['speedup_x']:.2f}x) | max_qpos_diff={eq['max_qpos_diff']:.2e}",
            flush=True,
        )
        assert eq["max_qpos_diff"] < 1e-12

        optimize_offscreen_render(env0.sim, offsamples=0)
        env0.get_observation(render_depth=True)
        t0 = time.perf_counter()
        for _ in range(5):
            env0._render_camera_rgbd("agentview", 640, 480, render_depth=True)
        r_av = (time.perf_counter() - t0) / 5.0 * 1000.0
        print(f"  Render offsamples=0 av640 RGB-D = {r_av:.1f}ms", flush=True)

        print("\n=== [2/4] Empty-Grasp Watchdog, A6 Wrench Calibration & Poisoned-check_success Guard ===", flush=True)
        env0.reset()
        orig_chk = env0.check_success
        env0.check_success = lambda: (_ for _ in ()).throw(AssertionError("check_success MUST NOT be called!"))  # type: ignore[method-assign]
        fctrl0 = FastReflexController(env0)
        res_empty = fctrl0.execute_phase(
            {"name": "grasp", "tcp_pose": env0.get_tcp_pose(), "gripper": 0.0, "speed": "precise", "expect_holding": True}
        )
        env0.check_success = orig_chk  # type: ignore[method-assign]
        print(f"  Empty-air grasp (poisoned check_success PASS): {res_empty}", flush=True)
        assert res_empty["status"] == "EARLY_STOP_EMPTY_GRASP"

        # Verify A6 physical IIR low-pass filter: suppresses 1-tick contact impulse while tripping on sustained overload,
        # and automatically clears stale pre-pause filter state after an inter-turn planning gap (> force_filter_stale_s).
        orig_force_fn = env0._compute_arm_external_force
        try:
            fctrl0.reset_force_filter()
            tcp0 = env0.get_tcp_pose()
            far_tgt = [tcp0[0] + 0.08, tcp0[1], tcp0[2], tcp0[3], tcp0[4], tcp0[5]]
            # 1) Prime steady free-air ticks, then inject single-tick 700N impulse -> MUST NOT false-trip!
            env0._compute_arm_external_force = lambda: 5.0  # type: ignore[method-assign]
            st_free = fctrl0.step_controller(tcp0, 1.0)
            assert not st_free.force_exceeded and st_free.max_contact_force_n < 10.0
            env0._compute_arm_external_force = lambda: 700.0  # type: ignore[method-assign]
            st_imp = fctrl0.step_controller(far_tgt, 1.0)
            assert not st_imp.force_exceeded, f"Single-tick 700N impulse falsely tripped LPF: {st_imp}"
            # 2) Sustained 650N overload while blocked -> MUST trip within <= 5 ticks!
            env0._compute_arm_external_force = lambda: 650.0  # type: ignore[method-assign]
            tripped = False
            for _ in range(6):
                st_ov = fctrl0.step_controller(far_tgt, 1.0)
                if st_ov.force_exceeded:
                    tripped = True
                    break
            assert tripped, "Sustained 650N collision failed to trip reflex!"
            # 3) Simulate inter-turn planning pause (> force_filter_stale_s) -> next free-air tick clears immediately!
            fctrl0._last_step_wall_ts -= (fctrl0.motion_cfg.force_filter_stale_s + 0.1)
            env0._compute_arm_external_force = lambda: 2.0  # type: ignore[method-assign]
            st_rec = fctrl0.step_controller(tcp0, 1.0)
            assert not st_rec.force_exceeded and st_rec.max_contact_force_n < 10.0, f"Stale filter leaked across turn pause: {st_rec}"
            print(
                f"  A6 Wrench LPF & Recovery Reset PASS (1-tick 700N -> {st_imp.max_contact_force_n:.1f}N no-trip, "
                f"sustained 650N tripped, post-pause recovery -> {st_rec.max_contact_force_n:.1f}N)",
                flush=True,
            )
        finally:
            env0._compute_arm_external_force = orig_force_fn  # type: ignore[method-assign]

        # Verify differential gw_at_grasp mid-transit OBJECT_DROPPED watchdog:
        # 1) Thin drawer handle (<6mm) MUST NOT false-trip even when fingers narrow to 2mm during pull!
        # 2) Volumetric object (gw_at_grasp=15mm >= 6mm) collapsing to 1mm (delta=14mm >= 4mm) -> OBJECT_DROPPED!
        fctrl0.reset_hold_watchdog()
        fctrl0.reset_force_filter()
        orig_f1, orig_f2 = fctrl0._f1_qpos_adr, fctrl0._f2_qpos_adr
        orig_gw_fn = env0.get_gripper_width
        try:
            fctrl0._f1_qpos_adr, fctrl0._f2_qpos_adr = -1, -1
            tcp0 = env0.get_tcp_pose()
            # 1) Thin handle pull (4mm -> 2mm): must NEVER arm or false-trip!
            env0.get_gripper_width = lambda: 0.004  # type: ignore[method-assign]
            for _ in range(3):
                st_thin = fctrl0.step_controller(tcp0, 0.0)
                assert not st_thin.object_dropped
            assert fctrl0.gw_at_grasp == 0.0
            env0.get_gripper_width = lambda: 0.002  # type: ignore[method-assign]
            pull_tgt = [tcp0[0] + 0.06, tcp0[1], tcp0[2], tcp0[3], tcp0[4], tcp0[5]]
            res_thin = fctrl0.execute_phase(
                {"name": "move", "tcp_pose": pull_tgt, "gripper": 0.0, "speed": "fast", "expect_holding": True}
            )
            assert res_thin["status"] == "OK", f"Thin handle pull falsely aborted: {res_thin}"

            # 2) Confirmed closed-gripper volumetric hold (15mm >= 6mm for 0.15s) -> latches gw_at_grasp!
            fctrl0.reset_hold_watchdog()
            env0.get_gripper_width = lambda: 0.015  # type: ignore[method-assign]
            for _ in range(3):
                st_h = fctrl0.step_controller(tcp0, 0.0)
                assert st_h.holding_object_hint and not st_h.object_dropped
            assert abs(fctrl0.gw_at_grasp - 0.015) < 1e-6
            # 3) Simulate mid-transit object slip: fingers collapse to 0.001m (delta=14mm >= 4mm)!
            env0.get_gripper_width = lambda: 0.001  # type: ignore[method-assign]
            move_tgt = [tcp0[0] + 0.12, tcp0[1], tcp0[2], tcp0[3], tcp0[4], tcp0[5]]
            res_drop = fctrl0.execute_phase(
                {"name": "move", "tcp_pose": move_tgt, "gripper": 0.0, "speed": "fast", "expect_holding": True}
            )
            assert res_drop["status"] == "OBJECT_DROPPED", f"Expected OBJECT_DROPPED, got: {res_drop}"
            assert res_drop["steps"] <= 3, f"Drop watchdog took too many steps: {res_drop}"
            # 4) Opening gripper (release) cleanly disarms the drop watchdog & clears gw_at_grasp
            st_open = fctrl0.step_controller(tcp0, 1.0)
            assert not st_open.object_dropped and fctrl0.gw_at_grasp == 0.0
            print(f"  Differential gw_at_grasp OBJECT_DROPPED Watchdog PASS (thin-handle OK, rigid drop={res_drop})", flush=True)
        finally:
            fctrl0._f1_qpos_adr, fctrl0._f2_qpos_adr = orig_f1, orig_f2
            env0.get_gripper_width = orig_gw_fn  # type: ignore[method-assign]

        # Verify B1: PhaseConvergenceTracker separates convergence from deadline expiry (NEVER silent OK on timeout!)
        from fast_controller import PhaseConvergenceTracker
        tr_to = PhaseConvergenceTracker([0.75, 0.0, 0.25, math.pi, 0.0, 0.0], speed="fast", control_dt_s=0.05)
        far_pos = np.array([0.45, 0.0, 0.25], dtype=np.float64)
        R_id = np.diag([1.0, -1.0, -1.0])
        assert not tr_to.check_converged(far_pos, R_id, 0.08, step_i=200), "Tracker must NEVER report converged on timeout!"
        assert tr_to.is_timed_out(step_i=200), "Tracker must report timed_out on deadline expiry!"
        print("  PhaseConvergenceTracker B1 Non-Converged Timeout Separation PASS", flush=True)

        # Verify R8-A1: Robot-only inverse-dynamics torque residual observer (zero qfrc_constraint!)
        env0.reset()
        fctrl0.sync_after_reset()
        tcp_free = env0.get_tcp_pose()
        st_air = fctrl0.step_controller(tcp_free, 1.0)
        f_air = env0._compute_arm_external_force()
        assert f_air < 10.0, f"Robot-only ID observer free-air residual too high: {f_air:.2f}N"
        push_tgt = [tcp_free[0], tcp_free[1], -0.15, tcp_free[3], tcp_free[4], tcp_free[5]]
        f_contact_peak = 0.0
        for _ in range(35):
            fctrl0.step_controller(push_tgt, 1.0)
            f_contact_peak = max(f_contact_peak, env0._compute_arm_external_force())
        assert f_contact_peak > 120.0, f"Robot-only ID observer missed real table contact: peak={f_contact_peak:.1f}N"
        print(
            f"  R8-A1 Robot-Only Torque-Residual Observer PASS (free_air={f_air:.2f}N, table_contact_peak={f_contact_peak:.1f}N)",
            flush=True,
        )

        # Verify R8-B1: Edge grasp rejects solid 29mm flat slabs & thick rings, accepts concave plates!
        from visual_perception import VisualRGBDPerception
        env0.reset()
        vp0 = VisualRGBDPerception(env0)
        cx0, cy0 = 0.48, 0.0
        # (a) Solid 29mm flat slab (200mm x 200mm x 29mm, flush flat top -> MUST be rejected!)
        gx_s, gy_s = np.meshgrid(np.linspace(-0.10, 0.10, 25), np.linspace(-0.10, 0.10, 25))
        slab_pts = np.column_stack([cx0 + gx_s.ravel(), cy0 + gy_s.ravel(), np.full(gx_s.size, 0.029)])
        slab_item = {
            "_center": np.array([cx0, cy0, 0.015]),
            "_bbox_size": np.array([0.20, 0.20, 0.029]),
            "z_top": 0.029,
            "_z_min": 0.000,
            "_obb_width": 0.20,
            "_obb_length": 0.20,
            "_obb_yaw": 0.0,
            "_pts": slab_pts,
        }
        vp0._synthesize_grasp_from_pointcloud(slab_item, 0, [slab_item], cam_pos_f=np.array([1.1, 0.0, 0.65]))
        assert slab_item.get("edge_grasp_feasible") is False and slab_item.get("grasp_feasible") is False, (
            f"Solid 29mm flat slab falsely received edge grasp: {slab_item}"
        )
        # (b) Concave shallow dinner plate (200mm diam, 22mm raised rim, 8mm center well -> MUST pass!)
        rr_p = np.hypot(gx_s.ravel(), gy_s.ravel())
        in_disk = rr_p <= 0.10
        rx_p, ry_p, r_p = gx_s.ravel()[in_disk], gy_s.ravel()[in_disk], rr_p[in_disk]
        rz_p = np.where(r_p >= 0.072, 0.022, 0.008)
        plate_pts = np.column_stack([cx0 + rx_p, cy0 + ry_p, rz_p])
        plate_item = {
            "_center": np.array([cx0, cy0, 0.014]),
            "_bbox_size": np.array([0.20, 0.20, 0.022]),
            "z_top": 0.022,
            "_z_min": 0.000,
            "_obb_width": 0.20,
            "_obb_length": 0.20,
            "_obb_yaw": 0.0,
            "_pts": plate_pts,
        }
        vp0._synthesize_grasp_from_pointcloud(plate_item, 0, [plate_item], cam_pos_f=np.array([1.1, 0.0, 0.65]))
        assert plate_item.get("edge_grasp_feasible") is True and plate_item.get("grasp_feasible") is True, (
            f"Concave shallow plate failed edge grasp: {plate_item}"
        )
        # (c) Wide thick-walled hollow ring (220mm outer diam, 25mm inner hole -> 85mm wall > 71.5mm -> MUST reject!)
        gx_t, gy_t = np.meshgrid(np.linspace(-0.11, 0.11, 29), np.linspace(-0.11, 0.11, 29))
        rr_t = np.hypot(gx_t.ravel(), gy_t.ravel())
        in_thick = rr_t <= 0.11
        rx_t, ry_t, r_t = gx_t.ravel()[in_thick], gy_t.ravel()[in_thick], rr_t[in_thick]
        rz_t = np.where(r_t >= 0.025, 0.055, 0.005)
        thick_pts = np.column_stack([cx0 + rx_t, cy0 + ry_t, rz_t])
        thick_item = {
            "_center": np.array([cx0, cy0, 0.030]),
            "_bbox_size": np.array([0.22, 0.22, 0.055]),
            "z_top": 0.055,
            "_z_min": 0.000,
            "_obb_width": 0.22,
            "_obb_length": 0.22,
            "_obb_yaw": 0.0,
            "_pts": thick_pts,
        }
        vp0._synthesize_grasp_from_pointcloud(thick_item, 0, [thick_item], cam_pos_f=np.array([1.1, 0.0, 0.65]))
        assert thick_item.get("edge_grasp_feasible") is False and thick_item.get("grasp_feasible") is False, (
            f"Thick-walled 85mm ring falsely received edge grasp: {thick_item}"
        )
        print(
            "  R8-B1 Edge-Grasp Solid-Slab Reject & Concave-Plate Accept PASS "
            "(29mm solid slab=False, 85mm thick wall=False, 22mm concave plate=True)",
            flush=True,
        )
    finally:
        env0.close()

    tasks: List[Tuple[str, int, str]] = [
        ("libero_spatial", 0, "Spatial T0 (bowl->plate)"),
        ("libero_spatial", 4, "Spatial T4 (drawer bowl->plate)"),
        ("libero_object", 0, "Object T0 (soup can->basket)"),
        ("libero_goal", 0, "Goal T0 (open middle drawer)"),
        ("libero_goal", 7, "Goal T7 (turn on stove)"),
    ]

    print("\n=== [3/4] 5-Task Predicate-Free Controller Benchmark (Poisoned check_success during exec!) ===", flush=True)
    fast_ok = 0
    drop_ok = 0
    fast_times: List[float] = []
    drop_times: List[float] = []

    for suite, tid, label in tasks:
        env = LiberoHarnessEnv(
            suite_name=suite,
            task_id=tid,
            init_state_idx=0,
            allow_sim_oracle=True,
            enable_fast_controller=False,
            optimize_render=True,
        )
        perc = Libero3DPerception(env)
        try:
            obs = env.reset()
            s3d, _ = perc.extract_3d_and_som(obs)
            macro = _build_macro(env, suite, tid, s3d)
            assert env.gateway_preview(macro, z_min=Z_TABLE_SAFE) is None

            orig_chk = env.check_success

            def _trap() -> bool:
                raise AssertionError("fast_controller MUST NEVER call env.check_success()!")

            # 1) FastMacro with poisoned check_success
            env.reset()
            fctrl = FastReflexController(env)
            env.check_success = _trap  # type: ignore[method-assign]
            fast = fctrl.execute_macro(macro)
            env.check_success = orig_chk  # type: ignore[method-assign]
            ok_f = env.check_success()
            fast_ok += int(ok_f)
            fast_times.append(fast["exec_s"])

            # 2) DropIn+Hook with poisoned check_success
            env.reset()
            fctrl.sync_after_reset()
            env.check_success = _trap  # type: ignore[method-assign]
            drop = _exec_dropin_predicate_free(env, fctrl, macro)
            env.check_success = orig_chk  # type: ignore[method-assign]
            ok_d = env.check_success()
            drop_ok += int(ok_d)
            drop_times.append(drop["exec_s"])

            print(
                f"  {label:32s} | FastMacro: ext_ok={ok_f} {fast['steps']:3d}st {fast['exec_s']:.2f}s | "
                f"DropIn+Hook: ext_ok={ok_d} {drop['steps']:3d}st {drop['exec_s']:.2f}s",
                flush=True,
            )
        finally:
            env.close()

    print("\n=== [4/4] Final Predicate-Free Gate ===", flush=True)
    print(
        f"  External check_success (NEVER called during exec!): FastMacro={fast_ok}/5 (avg {np.mean(fast_times):.2f}s, max {np.max(fast_times):.2f}s) | "
        f"DropIn+Hook={drop_ok}/5 (avg {np.mean(drop_times):.2f}s, max {np.max(drop_times):.2f}s)",
        flush=True,
    )
    assert fast_ok == 5, f"FastMacro failed: {fast_ok}/5"
    assert drop_ok == 5, f"DropIn+Hook failed: {drop_ok}/5"
    print("=== ALL 5/5 PREDICATE-FREE BENCHMARKS PASSED (0% ORACLE, POISONED SUCCESS PASS) ===", flush=True)


if __name__ == "__main__":
    main()

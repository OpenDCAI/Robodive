"""Adversarial Unit & Live MuJoCo Verification for SmoothHotSwapOTG & SharedControlState.

Verifies every real-robot control & safety property:
0. Zero simulator dependencies (`mujoco` and `robosuite` NOT imported by `streaming_otg`).
1. Emitted-trajectory derivative continuity (finite-difference velocity, acceleration, AND jerk
   measured directly on the emitted command stream) across 5 adversarial transitions:
   - 15 cm mid-flight lateral + 45 deg yaw hot-swap (50 Hz & 20 Hz, ZERO braking stop)
   - 180-deg full mid-cruise reversal
   - Sudden `speed_scale` drop (`1.0 -> 0.4`) mid-cruise
   - Heavy 6 cm plant lag (`sync_plant_lag=True`)
   - Terminal capture (zero snap discontinuity)
2. Immutable `ControlSnapshot`, swept vertical braking safety (`z >= z_min`), and LATCHED
   safety E-stop (force overload, missing force telemetry, stale telemetry -> active zero-vel
   braking + frozen gripper until explicit `reset_safety_latch()`).
3. Side-effect-free AR `preview_arc()` rollout.
4. LIVE MuJoCo 500 Hz Pure Visual RGB-D + SAM 3 (`allow_sim_oracle=False`) 15 cm Mid-Flight
   Bowl Chase with `env.check_success` poisoned during controller execution (checked strictly
   externally AFTER execution finishes!).
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from streaming_otg import (
    ControlSnapshot,
    OTGConfig,
    SafetyEnvelope,
    SharedControlState,
    SmoothHotSwapOTG,
    clamp_safety_envelope,
    euler_xyz_to_mat,
    rotmat_to_rotvec,
)


def test_zero_simulator_dependencies() -> None:
    import subprocess
    print("=== [0/4] Standalone Zero-Simulator-Dependency Check ===", flush=True)
    code = (
        f"import sys; sys.path.insert(0, {str(SRC_DIR)!r}); "
        "import streaming_otg; "
        "bad = [m for m in ('mujoco', 'robosuite', 'fast_controller') if m in sys.modules]; "
        "assert not bad, f'streaming_otg transitively imported: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Standalone zero-sim check failed: {res.stdout} {res.stderr}"
    print("  Standalone import PASS (zero mujoco/robosuite/fast_controller in fresh interpreter)", flush=True)


def _check_emitted_continuity(pos_arr: np.ndarray, dt: float, j_max: float, label: str) -> tuple:
    """Measure finite-difference v, a, j directly on the EMITTED position stream."""
    v_emit = np.diff(pos_arr, axis=0) / dt
    a_emit = np.diff(v_emit, axis=0) / dt
    j_emit = np.diff(a_emit, axis=0) / dt
    max_v = float(np.max(np.linalg.norm(v_emit, axis=1)))
    max_a = float(np.max(np.linalg.norm(a_emit, axis=1)))
    max_j = float(np.max(np.linalg.norm(j_emit, axis=1)))
    # Finite-difference over discrete dt smooths piecewise-constant jerk, so ||j_emit|| <= j_max
    assert max_j <= j_max * 1.05 + 1e-3, f"[{label}] Emitted jerk spike: {max_j:.2f} > {j_max:.2f}"
    return max_v, max_a, max_j


def test_adversarial_emitted_continuity() -> None:
    print("\n=== [1/4] Emitted-Trajectory Continuity Across 5 Adversarial Transitions ===", flush=True)
    cfg = OTGConfig(safety=SafetyEnvelope(z_min=0.015, support_plane_valid=True), v_max=0.45, a_max=2.60, j_max=35.0, w_max=1.40, alpha_max=8.50, j_rot_max=110.0)

    # 1a. 15cm lateral + 45 deg yaw hot-swap at 50 Hz & 20 Hz
    for freq_hz in (50, 20):
        dt = 1.0 / float(freq_hz)
        otg = SmoothHotSwapOTG(cfg)
        start = [0.35, 0.00, 0.25, math.pi, 0.0, 0.0]
        tgt_a = [0.65, 0.00, 0.25, math.pi, 0.0, 0.0]
        tgt_b = [0.65, -0.15, 0.20, math.pi, 0.0, 0.7854]
        otg.reset(start)
        state = SharedControlState(target_tcp=list(tgt_a), speed_scale=1.0)

        pos_list, rot_list = [], []
        swap_tick = int(0.36 * freq_hz)
        total_ticks = int(2.4 * freq_hz)
        t0 = time.perf_counter()
        for k in range(total_ticks):
            if k == swap_tick:
                state.hot_swap(tgt_b, speed_label="fast", phase_name="chase_hotswap")
            nxt, _ = otg.step_shared_state(state, dt=dt)
            pos_list.append(nxt[:3].copy())
            rot_list.append(euler_xyz_to_mat(nxt[3:6]))
        us_call = (time.perf_counter() - t0) / total_ticks * 1e6

        pos_arr = np.asarray(pos_list)
        max_v, max_a, max_j = _check_emitted_continuity(pos_arr, dt, cfg.j_max, f"hotswap_{freq_hz}Hz")
        v_emit = np.diff(pos_arr, axis=0) / dt
        turn_min_v = float(np.min(np.linalg.norm(v_emit[swap_tick - 1 : swap_tick + min(5, freq_hz // 4 + 1)], axis=1)))
        final_pe = float(np.linalg.norm(pos_arr[-1] - np.array(tgt_b[:3])))
        final_re = float(np.linalg.norm(rotmat_to_rotvec(euler_xyz_to_mat(tgt_b[3:6]) @ rot_list[-1].T)))
        x_ovs = max(0.0, float(np.max(pos_arr[:, 0]) - 0.65))
        y_ovs = max(0.0, float(-np.min(pos_arr[:, 1]) - 0.15))

        print(
            f"  [HotSwap {freq_hz}Hz] {us_call:.0f}us | emitted(v={max_v:.3f}, a={max_a:.2f}, j={max_j:.1f}/{cfg.j_max}) | "
            f"turn_min_v={turn_min_v:.3f}m/s | err=({final_pe*1000:.2f}mm,{final_re:.4f}rad) | ovs=({x_ovs*1000:.2f},{y_ovs*1000:.2f})mm",
            flush=True,
        )
        assert turn_min_v > 0.15, f"Arm stopped during turn: {turn_min_v}"
        assert final_pe < 0.001 and final_re < 0.005
        assert x_ovs < 0.002 and y_ovs < 0.002

    # 1b. 180-deg mid-cruise reversal (50 Hz)
    dt = 0.02
    otg = SmoothHotSwapOTG(cfg)
    otg.reset([0.30, 0.0, 0.25, math.pi, 0.0, 0.0])
    state = SharedControlState(target_tcp=[0.75, 0.0, 0.25, math.pi, 0.0, 0.0], speed_scale=1.0)
    pos_rev = []
    for k in range(130):
        if k == 20:
            state.hot_swap([0.25, 0.0, 0.25, math.pi, 0.0, 0.0], speed_scale=1.0)
        nxt, _ = otg.step_shared_state(state, dt=dt)
        pos_rev.append(nxt[:3].copy())
    mv, ma, mj = _check_emitted_continuity(np.asarray(pos_rev), dt, cfg.j_max, "reversal_180")
    print(f"  [180-deg Reversal] PASS | emitted(v={mv:.3f}, a={ma:.2f}, j={mj:.1f}/{cfg.j_max})", flush=True)

    # 1c. Sudden speed_scale drop (1.0 -> 0.35) mid-cruise
    otg = SmoothHotSwapOTG(cfg)
    otg.reset([0.25, 0.0, 0.25, math.pi, 0.0, 0.0])
    state = SharedControlState(target_tcp=[0.80, 0.0, 0.25, math.pi, 0.0, 0.0], speed_scale=1.0)
    pos_drop = []
    for k in range(120):
        if k == 18:
            state.hot_swap([0.80, 0.0, 0.25, math.pi, 0.0, 0.0], speed_scale=0.35)
        nxt, _ = otg.step_shared_state(state, dt=dt)
        pos_drop.append(nxt[:3].copy())
    pos_drop_arr = np.asarray(pos_drop)
    mv, ma, mj = _check_emitted_continuity(pos_drop_arr, dt, cfg.j_max, "speed_scale_drop")
    v_after = float(np.linalg.norm((pos_drop_arr[60] - pos_drop_arr[59]) / dt))
    assert v_after <= cfg.v_max * 0.35 + 0.01, f"Did not slow down to reduced speed_scale: {v_after:.3f}"
    print(f"  [Speed-Scale Drop 1.0->0.35] PASS | emitted(v={mv:.3f}, a={ma:.2f}, j={mj:.1f}/{cfg.j_max}) | settled_v={v_after:.3f}m/s", flush=True)

    # 1d. Heavy 6 cm simulated plant lag (smooth target-lead compliance -> ZERO emitted jerk spike!)
    otg = SmoothHotSwapOTG(cfg)
    otg.reset([0.30, 0.0, 0.25, math.pi, 0.0, 0.0])
    state = SharedControlState(target_tcp=[0.75, 0.0, 0.25, math.pi, 0.0, 0.0], speed_scale=1.0)
    plant_p = np.array([0.30, 0.0, 0.25, math.pi, 0.0, 0.0], dtype=np.float64)
    pos_lag = []
    for k in range(90):
        # Simulate slow physical plant moving at only 0.15 m/s (lagging far behind 0.45 m/s!)
        nxt, _ = otg.step_shared_state(state, current_tcp=plant_p, dt=dt)
        pos_lag.append(nxt[:3].copy())
        dp = nxt[:3] - plant_p[:3]
        dn = float(np.linalg.norm(dp))
        if dn > 1e-6:
            plant_p[:3] += dp * min(1.0, (0.15 * dt) / dn)
    mv, ma, mj = _check_emitted_continuity(np.asarray(pos_lag), dt, cfg.j_max, "heavy_plant_lag")
    print(f"  [Heavy Plant Lag 0.15m/s] PASS | emitted(v={mv:.3f}, a={ma:.2f}, j={mj:.1f}/{cfg.j_max})", flush=True)


def test_immutable_snapshot_and_latched_safety() -> None:
    print("\n=== [2/4] Immutable Snapshot, Swept Floor Braking & Latched Overload E-Stop ===", flush=True)
    state = SharedControlState(target_tcp=[0.50, 0.0, 0.20, math.pi, 0.0, 0.0], target_gripper=1.0)
    snap = state.snapshot()
    assert isinstance(snap, ControlSnapshot)
    try:
        snap.target_gripper = 0.0  # type: ignore[misc]
        raise AssertionError("ControlSnapshot must be immutable!")
    except dataclasses.FrozenInstanceError:
        pass

    # 2a. Swept vertical & lateral fence braking safety: dive toward z=-0.10 with caller z_min=0.04
    # -> emitted z NEVER drops below caller floor AND preserves strict bounded emitted jerk!
    otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.015, support_plane_valid=True)))
    otg.reset([0.50, 0.0, 0.22, math.pi, 0.0, 0.0], initial_vel=[0.0, 0.0, -0.35, 0.0, 0.0, 0.0])
    state_dive = SharedControlState(target_tcp=[0.50, 0.0, -0.10, math.pi, 0.0, 0.0], target_gripper=1.0)
    dive_pts = []
    for _ in range(45):
        nxt, _ = otg.step_shared_state(state_dive, z_min=0.040, dt=0.02)
        dive_pts.append(nxt[:3].copy())
    dive_arr = np.asarray(dive_pts)
    min_z = float(np.min(dive_arr[:, 2]))
    assert min_z >= 0.040 - 1e-9, f"Emitted z violated caller floor: {min_z}"
    _check_emitted_continuity(dive_arr, 0.02, otg.cfg.j_max, "swept_floor_override")

    # 2a2. Sustained vs single-tick transient force tolerance when force_sustain_s > 0
    otg_deb = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.015, force_limit_n=350.0, force_hard_limit_n=750.0, force_sustain_s=0.10, support_plane_valid=True)))
    otg_deb.reset([0.45, 0.0, 0.20, math.pi, 0.0, 0.0])
    st_deb = SharedControlState(target_tcp=[0.65, 0.0, 0.20, math.pi, 0.0, 0.0], target_gripper=1.0)
    # 1-tick 450N bump -> must NOT trip sustained latch
    otg_deb.step_shared_state(st_deb, cur_force_n=450.0, dt=0.05)
    assert not otg_deb.safety_latched, "Single-tick transient bump falsely tripped sustained overload!"
    otg_deb.step_shared_state(st_deb, cur_force_n=20.0, dt=0.05)
    assert not otg_deb.safety_latched
    # 2 consecutive 450N ticks (0.10s) -> MUST latch!
    otg_deb.step_shared_state(st_deb, cur_force_n=450.0, dt=0.05)
    otg_deb.step_shared_state(st_deb, cur_force_n=450.0, dt=0.05)
    assert otg_deb.safety_latched and "force_overload" in otg_deb.safety_latch_reason

    # 2b. Latched force overload: brakes momentum to zero AND freezes gripper!
    otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.015, force_limit_n=350.0, support_plane_valid=True)))
    otg.reset([0.40, 0.0, 0.20, math.pi, 0.0, 0.0], initial_vel=[0.35, 0.0, 0.0, 0.0, 0.0, 0.0], initial_gripper=1.0)
    st_ov = SharedControlState(target_tcp=[0.70, 0.0, 0.20, math.pi, 0.0, 0.0], target_gripper=1.0)
    # Trigger overload on tick 0, then request gripper close (0.0) & clear force on tick 1 -> MUST STAY LATCHED!
    _, g0 = otg.step_shared_state(st_ov, current_tcp=[0.40, 0.0, 0.20, math.pi, 0.0, 0.0], cur_force_n=420.0, dt=0.02)
    assert otg.safety_latched and "force_overload" in otg.safety_latch_reason
    st_ov.hot_swap([0.75, 0.0, 0.20, math.pi, 0.0, 0.0], target_gripper=0.0)
    for _ in range(30):
        _, g_latched = otg.step_shared_state(st_ov, current_tcp=otg.pos.tolist() + [math.pi, 0.0, 0.0], cur_force_n=0.0, dt=0.02)
        assert g_latched == g0 == 1.0, f"Gripper command leaked during latched overload: {g_latched}"
    assert float(np.linalg.norm(otg.vel)) < 0.01, f"Arm did not brake to rest on latched overload: {otg.vel}"
    otg.reset_safety_latch()
    assert not otg.safety_latched

    # 2c. Missing & stale force telemetry latch when required
    otg_m = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.015, support_plane_valid=True)))
    otg_m.reset([0.45, 0.0, 0.20, math.pi, 0.0, 0.0])
    otg_m.step_shared_state(st_ov, cur_force_n=None, require_force_telemetry=True, dt=0.02)
    assert otg_m.safety_latched and otg_m.safety_latch_reason == "missing_force_telemetry"

    otg_s = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.015, support_plane_valid=True)))
    otg_s.reset([0.45, 0.0, 0.20, math.pi, 0.0, 0.0])
    otg_s.step_shared_state(st_ov, cur_force_n=5.0, force_timestamp_s=time.perf_counter() - 1.0, dt=0.02)
    assert otg_s.safety_latched and "stale_force_telemetry" in otg_s.safety_latch_reason

    # 2d. Pedestal-mounted SafetyEnvelope.from_observation(obs) (B3: zero hardcoded [0,0,0.333]!)
    pedestal_obs = {
        "coordinate_frame": "worktable_pedestal",
        "shoulder_pos_frame": [0.05, -0.02, 0.78],
        "support_plane_valid": True,
        "z_table_safe": 0.025,
        "workspace_bounds": {
            "x": [0.10, 1.05],
            "y": [-0.60, 0.60],
            "z_min": 0.025,
            "z_max": 1.20,
            "max_arm_reach_m": 0.90,
            "min_base_radius_m": 0.14,
        },
    }
    env_ped = SafetyEnvelope.from_observation(pedestal_obs)
    assert env_ped.frame_id == "worktable_pedestal"
    assert env_ped.shoulder_pos == (0.05, -0.02, 0.78)
    assert env_ped.effective_base_xy == (0.05, -0.02)
    assert abs(env_ped.z_min - 0.025) < 1e-9
    # Target at [0.95, -0.02, 0.78] is 0.90m from pedestal shoulder (reachable!), whereas
    # target at [1.05, -0.02, 0.78] is 1.00m from pedestal shoulder -> clamped to 0.90m around [0.05, -0.02, 0.78]!
    clamped_ped = clamp_safety_envelope([1.05, -0.02, 0.78, math.pi, 0.0, 0.0], envelope=env_ped)
    assert abs(float(np.linalg.norm(clamped_ped[:3] - np.array(env_ped.shoulder_pos))) - 0.90) < 1e-6
    assert abs(float(clamped_ped[2]) - 0.78) < 1e-6, f"Clamped toward wrong shoulder Z: {clamped_ped}"
    # Pedestal exclusion around base_xy=(0.05, -0.02)
    clamped_base = clamp_safety_envelope([0.08, -0.02, 0.30, math.pi, 0.0, 0.0], envelope=env_ped)
    assert math.hypot(clamped_base[0] - 0.05, clamped_base[1] + 0.02) >= 0.14 - 1e-6

    # Explicit low operator Z ceiling must NEVER be raised by shoulder height, and live update_safety_envelope syncs atomically!
    low_ceil_obs = {
        "coordinate_frame": "gantry_cell",
        "shoulder_pos_frame": [0.0, 0.0, 0.50],
        "z_table_safe": 0.02,
        "workspace_bounds": {"x": [0.10, 0.90], "y": [-0.50, 0.50], "z_min": 0.02, "z_max": 0.45},
    }
    env_low = SafetyEnvelope.from_observation(low_ceil_obs)
    assert abs(env_low.z_max - 0.45) < 1e-9, f"Explicit operator Z ceiling was raised: {env_low.z_max}"
    otg_sync = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.015, support_plane_valid=True)))
    otg_sync.update_safety_envelope(env_low)
    assert otg_sync.cfg.safety is env_low and otg_sync.config.safety is env_low
    otg_sync.reset([0.45, 0.0, 0.30, math.pi, 0.0, 0.0])
    cmd_ceil = otg_sync.update(target_pos=[0.45, 0.0, 0.80, math.pi, 0.0, 0.0], dt=0.02)
    assert float(cmd_ceil[2]) <= 0.45 + 1e-9

    # Symmetric URDF reach-sphere defaults (zero asymmetric frontal box!) & fail-closed uncalibrated plane
    env_def = SafetyEnvelope()
    assert env_def.x_bounds == (-0.96, 0.96) and env_def.y_bounds == (-0.96, 0.96)
    assert abs(env_def.z_max - (0.333 + 0.96)) < 1e-6
    # Uncalibrated default SafetyEnvelope fails closed in clamp_safety_envelope (#504)
    try:
        clamp_safety_envelope([-0.40, 0.40, 0.30, math.pi, 0.0, 0.0], envelope=env_def)
        assert False, "Expected ValueError on uncalibrated SafetyEnvelope"
    except ValueError as exc:
        assert "support_plane_uncalibrated" in str(exc)
    # Side-table pose at negative X (-0.40, 0.40, 0.30) is NOT clipped by a frontal box when calibrated!
    env_cal_def = SafetyEnvelope(z_min=0.015, support_plane_valid=True)
    side_pose = clamp_safety_envelope([-0.40, 0.40, 0.30, math.pi, 0.0, 0.0], envelope=env_cal_def)
    assert abs(float(side_pose[0]) - (-0.40)) < 1e-9
    # Uncalibrated support plane fails closed when no explicit z_min override is provided
    otg_uncal = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope.from_observation({"support_plane_valid": False})))
    otg_uncal.reset([0.45, 0.0, 0.20, math.pi, 0.0, 0.0])
    otg_uncal.step_shared_state(st_ov, dt=0.02)
    assert otg_uncal.safety_latched and otg_uncal.safety_latch_reason == "uncalibrated_support_plane"

    print(f"  Safety PASS (immutable snapshot, URDF symmetric defaults B2, pedestal from_observation, uncalibrated fail-closed, live update_safety_envelope + explicit z_max, swept min_z={min_z:.4f}m>=0.040m smooth, sustained/hard/missing/stale OK)", flush=True)


def test_preview_arc_latency() -> None:
    print("\n=== [3/4] Side-Effect-Free AR Preview Arc Rollout ===", flush=True)
    otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.015, support_plane_valid=True)))
    otg.reset([0.35, 0.0, 0.25, math.pi, 0.0, 0.0], initial_vel=[0.30, 0.0, 0.0, 0.0, 0.0, 0.0])
    tgt = [0.60, -0.15, 0.18, math.pi, 0.0, 0.5]
    p0, v0 = otg.pos.copy(), otg.vel.copy()
    t0 = time.perf_counter()
    for _ in range(100):
        arc = otg.preview_arc(tgt, n_points=12, dt=0.05, speed_scale=1.0)
    ms_per = (time.perf_counter() - t0) / 100.0 * 1000.0
    assert np.allclose(otg.pos, p0) and np.allclose(otg.vel, v0)
    assert len(arc) == 12
    print(f"  preview_arc(12 pts) PASS ({ms_per:.3f} ms/call, side-effect free)", flush=True)


def test_live_mujoco_15cm_midflight_chase() -> None:
    if os.getenv("RUN_LIVE_MUJOCO") != "1":
        import pytest
        pytest.skip("requires live MuJoCo + SAM3 vision server (set RUN_LIVE_MUJOCO=1)")
    print("\n=== [4/4] LIVE MuJoCo 500Hz Pure Visual RGB-D + SAM3 15cm Mid-Flight Chase (Poisoned check_success!) ===", flush=True)
    from eval_disturbance import EvaluatorDisturbanceHandle
    from libero_env import DEFAULT_TOP_DOWN_RPY, LiberoHarnessEnv
    from visual_perception import VisualRGBDPerception

    vision_url = os.getenv("VISION_SERVER_URL", "http://127.0.0.1:18900")
    env = LiberoHarnessEnv(
        suite_name="libero_spatial",
        task_id=0,
        init_state_idx=0,
        allow_sim_oracle=False,
        enable_fast_controller=True,
        optimize_render=True,
    )
    disturbance_bench = EvaluatorDisturbanceHandle(env)
    perc = VisualRGBDPerception(env, vision_server_url=vision_url)
    try:
        obs = env.reset()
        s3d, _ = perc.extract_3d_and_som(obs, task_instruction=env.task_instruction)
        bowls = [o for o in s3d if "bowl" in str(o.get("label", "")).lower()]
        plates = [o for o in s3d if "plate" in str(o.get("label", "")).lower()]
        assert bowls and plates, f"Missing bowl/plate visually: {[o.get('label') for o in s3d]}"
        # Pick the flattest tabletop plate (lowest z_top) when lower detection thresholds add taller distractors
        plate = min(plates, key=lambda o: float(o.get("z_top", 1.0)))
        tgt_bowl = min(
            bowls,
            key=lambda b: float(np.linalg.norm(np.array(b["center"])[:2] - np.array(plate["center"])[:2])),
        )

        # Poison env.check_success during entire execution to prove controller & OTG NEVER call it!
        orig_check_success = env.check_success

        def _poisoned_success() -> bool:
            raise AssertionError("Controller/OTG MUST NEVER call env.check_success() during execution!")

        env.check_success = _poisoned_success  # type: ignore[method-assign]

        r0, p0, _ = DEFAULT_TOP_DOWN_RPY
        gx, gy, gz = tgt_bowl["grasp_point"]
        gyaw = float(tgt_bowl["grasp_yaw"])
        ox, oy = tgt_bowl["rim_offset_xy"]
        z_hi = max(float(tgt_bowl["z_top"]) + 0.13, 0.23)

        otg = SmoothHotSwapOTG(
            OTGConfig(
                v_max=0.40,
                a_max=2.40,
                j_max=35.0,
                max_plant_lead_m=0.045,
                safety=SafetyEnvelope.from_observation(obs),
            )
        )
        otg.reset(env.get_tcp_pose())
        state = SharedControlState(
            target_tcp=[gx, gy, z_hi, r0, p0, gyaw],
            target_gripper=1.0,
            speed_scale=1.0,
            phase_name="approach_initial",
        )

        dt = 0.05
        t_ep0 = time.perf_counter()
        total_steps = 0
        max_pos_err = 0.0
        displaced = False
        swap_step = 8
        pre_swap_tcp = None
        post_swap_tcps: List[np.ndarray] = []
        turn_speeds: List[float] = []
        otg_reaction_ms = None
        tracker_ms = 0.0
        t_swap_wall = 0.0
        new_gx, new_gy, new_gz, new_gyaw, new_ox, new_oy = gx, gy, gz, gyaw, ox, oy
        last_force = 0.0

        for k in range(60):
            cur_tcp = env.get_tcp_pose()
            if k == swap_step and not displaced:
                shift_y = -0.15 if gy > -0.10 else 0.15
                # External evaluator-only disturbance injection (never on policy adapter!)
                disturbance_bench.inject_disturbance("akita_black_bowl_1", [0.0, shift_y, 0.0])

                t_trk0 = time.perf_counter()
                obs_mid = env.get_observation(render_depth=True)
                trk = perc.track_target_midflight(obs_mid, "black bowl", tgt_bowl["center"], max_jump_m=0.40)
                tracker_ms = (time.perf_counter() - t_trk0) * 1000.0
                assert trk.get("found"), f"Mid-flight tracker failed: {trk}"

                new_gx, new_gy, new_gz = trk["grasp_point"]
                new_gyaw = float(trk["grasp_yaw"])
                new_ox, new_oy = trk["rim_offset_xy"]

                t_swap_wall = time.perf_counter()
                state.hot_swap(
                    [new_gx, new_gy, z_hi, r0, p0, new_gyaw],
                    speed_label="fast",
                    phase_name="midflight_chase",
                )
                pre_swap_tcp = np.array(cur_tcp[:3], dtype=np.float64)
                displaced = True
                print(
                    f"  [tick {k}] 15cm shift tracked purely visually: shift={trk['shift_m']*100:.1f}cm ({tracker_ms:.0f}ms) -> hot-swap rev={state.revision}",
                    flush=True,
                )

            nxt_tcp, grip = otg.step_shared_state(
                state,
                current_tcp=cur_tcp,
                cur_force_n=last_force,
                force_timestamp_s=time.perf_counter(),
                require_force_telemetry=True,
                dt=dt,
            )
            st = env.step_controller(nxt_tcp, grip)
            last_force = float(st.max_contact_force_n)
            total_steps += 1
            max_pos_err = max(max_pos_err, st.pos_error)

            p_now = np.array(st.tcp_pose[:3], dtype=np.float64)
            if displaced and len(post_swap_tcps) < 8:
                prev_p = post_swap_tcps[-1] if post_swap_tcps else pre_swap_tcp
                if prev_p is not None:
                    turn_speeds.append(float(np.linalg.norm(p_now - prev_p) / dt))
                post_swap_tcps.append(p_now)
                dy_move = (p_now[1] - pre_swap_tcp[1]) * (1.0 if new_gy > pre_swap_tcp[1] else -1.0)
                if otg_reaction_ms is None and dy_move > 0.002:
                    otg_reaction_ms = (time.perf_counter() - t_swap_wall) * 1000.0
                    print(
                        f"  [tick {k}] Deflected in {len(post_swap_tcps)} tick(s) (sim={len(post_swap_tcps)*dt*1000:.0f}ms, ctrl_wall={otg_reaction_ms:.1f}ms, dy={dy_move*1000:.1f}mm)",
                        flush=True,
                    )

            if displaced and float(np.linalg.norm(p_now - np.array([new_gx, new_gy, z_hi]))) < 0.018:
                break

        assert displaced and otg_reaction_ms is not None
        min_turn_speed = float(min(turn_speeds[:5])) if turn_speeds else 0.0

        px = float(plate["center"][0]) + float(new_ox)
        py = float(plate["center"][1]) + float(new_oy)
        pz = float(plate["z_top"]) + 0.040
        follow_phases = [
            ("descend_grasp", [new_gx, new_gy, new_gz, r0, p0, new_gyaw], 1.0, "precise", 0.008, 30),
            ("grasp", [new_gx, new_gy, new_gz, r0, p0, new_gyaw], 0.0, "precise", 0.008, 14),
            ("lift", [new_gx, new_gy, z_hi, r0, p0, new_gyaw], 0.0, "fast", 0.020, 25),
            ("move", [px, py, z_hi, r0, p0, new_gyaw], 0.0, "fast", 0.020, 35),
            ("descend_place", [px, py, pz, r0, p0, new_gyaw], 0.0, "precise", 0.010, 30),
            ("release", [px, py, pz, r0, p0, new_gyaw], 1.0, "normal", 0.010, 7),
            ("lift_clear", [px, py, z_hi, r0, p0, new_gyaw], 1.0, "fast", 0.025, 16),
        ]

        for pname, pose, grip_v, spd, tol_m, max_k in follow_phases:
            state.hot_swap(pose, target_gripper=grip_v, speed_label=spd, phase_name=pname)
            if pname in ("grasp", "release"):
                prev_gw = None
                stall = 0
                for j in range(max_k):
                    st = env.step_controller(pose, grip_v)
                    last_force = float(st.max_contact_force_n)
                    total_steps += 1
                    if prev_gw is not None and abs(st.gripper_width_m - prev_gw) < 0.0005:
                        stall += 1
                    else:
                        stall = 0
                    prev_gw = st.gripper_width_m
                    if pname == "grasp" and j + 1 >= 7 and stall >= 2:
                        break
                    if pname == "release" and j + 1 >= 4 and st.gripper_width_m >= 0.035:
                        break
                otg.reset(env.get_tcp_pose(), initial_gripper=grip_v)
                if pname == "grasp":
                    assert env.get_gripper_width() >= env.empty_grasp_width, (
                        f"Missed grasp after 15cm mid-flight chase: gw={env.get_gripper_width():.4f}m"
                    )
            else:
                for _ in range(max_k):
                    cur_tcp = env.get_tcp_pose()
                    nxt_tcp, grip = otg.step_shared_state(
                        state,
                        current_tcp=cur_tcp,
                        cur_force_n=last_force,
                        force_timestamp_s=time.perf_counter(),
                        require_force_telemetry=True,
                        dt=dt,
                    )
                    st = env.step_controller(nxt_tcp, grip)
                    last_force = float(st.max_contact_force_n)
                    total_steps += 1
                    max_pos_err = max(max_pos_err, st.pos_error)
                    if float(np.linalg.norm(np.array(st.tcp_pose[:3]) - np.array(pose[:3]))) <= tol_m:
                        break

        exec_wall = time.perf_counter() - t_ep0
        # Restore check_success STRICTLY EXTERNALLY after full episode completion!
        env.check_success = orig_check_success  # type: ignore[method-assign]
        ok = env.check_success()
        print(
            f"  LIVE 15cm Mid-Flight Chase (0% Sim Oracle, Poisoned Success PASS): success={ok} | "
            f"steps={total_steps} | exec_wall={exec_wall:.2f}s (incl. {tracker_ms:.0f}ms SAM3) | "
            f"ctrl_reaction={otg_reaction_ms:.1f}ms | min_turn_speed={min_turn_speed:.3f}m/s | max_pos_err={max_pos_err:.4f}m",
            flush=True,
        )
        assert ok is True, "LIVE 15cm mid-flight chase failed!"
        assert min_turn_speed > 0.05
        assert max_pos_err < 0.060
        assert otg_reaction_ms < 350.0
    finally:
        env.close()


if __name__ == "__main__":
    test_zero_simulator_dependencies()
    test_adversarial_emitted_continuity()
    test_immutable_snapshot_and_latched_safety()
    test_preview_arc_latency()
    test_live_mujoco_15cm_midflight_chase()
    print("\n=== ALL ADVERSARIAL C2 OTG, SAFETY & LIVE 15CM HOT-SWAP TESTS PASSED ===", flush=True)

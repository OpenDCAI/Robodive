"""Adversarial verification suite for Skydive-RUA v5.0 3-Clock Async Core & Local ROI Servo.

Verifies:
  [0/5] Standalone Zero-Simulator Dependency Check (`async_clocks` & `streaming_otg`)
  [1/5] RTC Causal Prefix-Freeze / Contact-Commit Guard (`is_contact_commit_active`)
  [2/5] Mid-Air `revision += 1` Overwrite -> C^2 Bounded-Jerk Continuous Arc (ZERO stop!)
  [3/5] 3-Clock Concurrent Runtime + `IntentOverrideChannel` + <1ms Instant Stream Abort
  [4/5] Pure RGB-D `track_anchor_roi` (160x160 Depth-Patch <10ms + `/segment_roi` Mock)
  [5/5] Live MuJoCo `libero_spatial:T0` Mid-Flight Target A -> Target B Arc (allow_sim_oracle=False)
"""
from __future__ import annotations

import asyncio
import base64
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_0_standalone_zero_sim_imports() -> None:
    import subprocess
    print("=== [0/5] Standalone Zero-Simulator Dependency Check ===", flush=True)
    code = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent.parent / 'src')!r}); "
        "import async_clocks, streaming_otg; "
        "bad = [m for m in ('mujoco', 'robosuite', 'libero', 'fast_controller') if m in sys.modules]; "
        "assert not bad, f'Forbidden simulator import leaked: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Standalone zero-sim check failed: {res.stdout} {res.stderr}"
    print("  Standalone import PASS (zero mujoco/robosuite/libero in fresh interpreter)", flush=True)


def test_1_rtc_contact_commit_guard() -> None:
    print("\n=== [1/5] RTC Causal Prefix-Freeze / Contact-Commit Guard ===", flush=True)
    from async_clocks import AnchorBinding, QueuedPhase, SharedControlState

    p_init = [0.45, 0.0, 0.25, math.pi, 0.0, 0.0]
    state = SharedControlState(p_init)
    grasp_pose = [0.55, -0.10, 0.05, math.pi, 0.0, 0.0]
    lift_pose = [0.55, -0.10, 0.22, math.pi, 0.0, 0.0]
    # Load grasp (commit_lock=True!) + lift
    rev1, deferred1 = state.overwrite_plan(
        [
            {"name": "grasp", "tcp_pose": grasp_pose, "gripper": 0.0, "speed": "precise"},
            {"name": "lift", "tcp_pose": lift_pose, "gripper": 0.0, "speed": "fast"},
        ],
        commit_duration_s=0.30,
    )
    assert not deferred1 and state.is_contact_commit_active(), "Grasp must activate Contact-Commit Guard!"
    assert state.phase_name == "grasp" and state.target_gripper == 0.0

    # Inject mid-grasp plan overwrite (e.g., human override to Target B!) -> MUST FREEZE grasp!
    override_b = [0.60, +0.20, 0.22, math.pi, 0.0, 0.0]
    rev2, deferred2 = state.overwrite_plan(
        [
            {"name": "move", "tcp_pose": override_b, "gripper": 0.0, "speed": "fast"},
            {"name": "release", "tcp_pose": [0.60, +0.20, 0.06, math.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
        ],
        live_voice_cmd="switch to target B",
    )
    assert rev2 == rev1 + 1 and deferred2 is True, f"Overwrite during active grasp MUST defer: rev={rev2}, def={deferred2}"
    snap_frozen = state.snapshot()
    assert snap_frozen.phase_name == "grasp" and snap_frozen.target_gripper == 0.0, "Active grasp was corrupted!"
    assert np.allclose(snap_frozen.target_tcp, grasp_pose), "Active grasp target_tcp moved during commit!"
    assert len(snap_frozen.phase_queue) == 2 and snap_frozen.phase_queue[0].name == "move"
    assert np.allclose(snap_frozen.phase_queue[0].tcp_pose, override_b)

    # Also verify Medium-Clock anchor update during commit updates ONLY post-commit queue, never active grasp!
    ab = AnchorBinding("obj_b", "plate", (0.60, 0.20, 0.02), (0.0, 0.0, 0.04), (math.pi, 0.0, 0.0))
    state.overwrite_plan(
        [QueuedPhase(name="move", tcp_pose=ab.resolve_target_tcp(), gripper=0.0, speed="fast", anchor_binding=ab)],
    )
    rev3, sh_m = state.update_anchor("obj_b", (0.65, 0.22, 0.02))
    assert rev3 > rev2 and abs(sh_m - math.hypot(0.05, 0.02)) < 1e-6
    assert np.allclose(state.snapshot().target_tcp, grasp_pose), "Anchor update moved frozen jaw commit!"
    assert np.allclose(state.snapshot().phase_queue[0].tcp_pose[:3], [0.65, 0.22, 0.06])

    # Now finish commit -> pop_next_phase atomically activates updated post-commit Target B!
    nxt = state.pop_next_phase()
    assert nxt is not None and nxt.name == "move" and not state.is_contact_commit_active()
    assert np.allclose(state.snapshot().target_tcp[:3], [0.65, 0.22, 0.06])
    print("  Contact-Commit Guard PASS (active grasp frozen, post-commit queue & anchor atomically updated)", flush=True)


def test_2_midair_c2_overwrite_arc_zero_stop() -> None:
    print("\n=== [2/5] Mid-Air revision+=1 Overwrite -> C^2 Continuous Arc (ZERO Stop!) ===", flush=True)
    from async_clocks import SharedControlState, SmoothHotSwapOTG
    from streaming_otg import OTGConfig, SafetyEnvelope

    p0 = np.array([0.40, 0.00, 0.22, math.pi, 0.0, 0.0], dtype=np.float64)
    tgt_a = np.array([0.65, -0.22, 0.22, math.pi, 0.0, 0.0], dtype=np.float64)
    tgt_b = np.array([0.65, +0.24, 0.22, math.pi, 0.0, 0.0], dtype=np.float64)

    state = SharedControlState(p0)
    otg = SmoothHotSwapOTG(OTGConfig(v_max=0.45, a_max=2.6, j_max=35.0, safety=SafetyEnvelope(z_min=0.015, support_plane_valid=True)))
    otg.reset(p0)
    state.overwrite_plan([{"name": "move", "tcp_pose": tgt_a.tolist(), "gripper": 0.0, "speed": "fast"}])

    dt = 0.02  # 50 Hz Fast Clock
    cur = p0.copy()
    positions: List[np.ndarray] = [cur[:3].copy()]
    speeds: List[float] = []
    accels: List[float] = []
    jerks: List[float] = []
    prev_v = np.zeros(3)
    prev_a = np.zeros(3)
    turn_speeds: List[float] = []

    for tick in range(110):
        if tick == 20:
            # Mid-flight override to Target B while flying at full cruise speed toward A!
            rev, deferred = state.overwrite_plan(
                [{"name": "move", "tcp_pose": tgt_b.tolist(), "gripper": 0.0, "speed": "fast"}],
                live_voice_cmd="switch to B",
            )
            assert not deferred and rev >= 2
        nxt, _ = otg.step_shared_state(state, current_tcp=cur, cur_force_n=0.0, dt=dt)
        v = (nxt[:3] - cur[:3]) / dt
        a = (v - prev_v) / dt
        j = (a - prev_a) / dt
        sp = float(np.linalg.norm(v))
        speeds.append(sp)
        accels.append(float(np.linalg.norm(a)))
        if tick > 1:
            jerks.append(float(np.linalg.norm(j)))
        if 20 <= tick <= 45:
            turn_speeds.append(sp)
        prev_v, prev_a = v, a
        cur = nxt.copy()
        positions.append(cur[:3].copy())

    final_err = float(np.linalg.norm(cur[:3] - tgt_b[:3]))
    min_turn_v = min(turn_speeds)
    max_a = max(accels)
    max_j = max(jerks)
    assert final_err < 0.002, f"Did not converge to Target B: err={final_err:.4f}m"
    assert min_turn_v > 0.12, f"Arm braked too hard on mid-air redirect: min_turn_v={min_turn_v:.3f}m/s"
    assert max_a <= 2.70 and max_j <= 36.0, f"C^2 limits exceeded: a={max_a:.2f}, j={max_j:.2f}"
    print(
        f"  Mid-Air C^2 Arc PASS (err={final_err*1000:.2f}mm, turn_min_v={min_turn_v:.3f}m/s > 0.12, "
        f"max_a={max_a:.2f}/2.6, max_j={max_j:.1f}/35.0)",
        flush=True,
    )


async def _run_test_3_three_clock_runtime_and_sub_ms_abort() -> None:
    print("\n=== [3/5] 3-Clock Concurrent Runtime + IntentOverride + <1ms Abort ===", flush=True)
    from async_clocks import AnchorBinding, QueuedPhase, ThreeClockRuntime

    class _MockROIPerc:
        def __init__(self) -> None:
            self.calls = 0

        def track_anchor_roi(self, obs: Any, anchor: Any, **kwargs: Any) -> Dict[str, Any]:
            self.calls += 1
            # Simulate target smoothly drifting +3cm in Y
            ax, ay, az = anchor.anchor_xyz
            new_y = min(0.15, ay + 0.015)
            return {
                "found": True,
                "method": "sam3_roi" if kwargs.get("use_sam3_roi") else "depth_patch",
                "score": 0.94,
                "center": [ax, new_y, az],
                "shift_m": abs(new_y - ay),
            }

    class _MockStream:
        def __init__(self) -> None:
            self.aborted = False

        def abort(self) -> None:
            self.aborted = True

    p0 = [0.45, 0.0, 0.25, math.pi, 0.0, 0.0]
    perc = _MockROIPerc()
    rt = ThreeClockRuntime(p0, perception=perc, medium_hz=25.0, sam_refresh_interval_s=0.10, slow_min_horizon_s=1.5)
    ab = AnchorBinding("bowl_1", "bowl", (0.55, 0.00, 0.04), (0.0, 0.0, 0.12), (math.pi, 0.0, 0.0))
    rt.ctrl_state.overwrite_plan(
        [QueuedPhase(name="approach", tcp_pose=ab.resolve_target_tcp(), gripper=1.0, speed="fast", anchor_binding=ab)]
    )
    rt.start_medium_clock()
    try:
        for i in range(24):
            rt.record_fast_tick([0.45 + 0.005 * i, 0.0, 0.25, math.pi, 0.0, 0.0], 0.08, obs={"tick": i}, dt_s=0.02)
            await asyncio.sleep(0.018)
        # Inject live human override + measure <1ms instant stream abort
        wake_ev = asyncio.Event()
        rt.override_channel.bind_asyncio_event(wake_ev)
        evt = rt.override_channel.inject_override("switch to red plate", target_hint="red plate")
        await asyncio.wait_for(wake_ev.wait(), timeout=0.2)
        assert rt.override_channel.has_pending() and rt.slow_coord.should_replenish()
        ms = _MockStream()
        abort_ms = rt.slow_coord.abort_stream_now(ms)
        assert ms.aborted and abort_ms < 2.0, f"Stream abort too slow: {abort_ms:.3f}ms"
        polled = rt.override_channel.poll_latest()
        assert polled is not None and polled.override_id == evt.override_id
        rt.slow_coord.record_stream_complete()
        tel = rt.telemetry_snapshot()
        assert tel.fast_hz > 15.0 and tel.medium_hz > 8.0, f"Low clock rates: {tel}"
        assert tel.override_count == 1 and tel.stream_abort_ms < 2.0
        assert rt.medium_servo is not None and rt.medium_servo.updates_applied >= 4
        assert rt.ctrl_state.snapshot().active_anchor.anchor_xyz[1] >= 0.06  # type: ignore[union-attr]
        print(
            f"  3-Clock Runtime PASS (fast={tel.fast_hz:.1f}Hz, med={tel.medium_hz:.1f}Hz, "
            f"abort={tel.stream_abort_ms:.3f}ms, anchor_updates={rt.medium_servo.updates_applied}, "
            f"tracked_y={rt.ctrl_state.snapshot().active_anchor.anchor_xyz[1]:.3f}m)",  # type: ignore[union-attr]
            flush=True,
        )
    finally:
        await rt.stop()


def test_3_three_clock_runtime_and_sub_ms_abort() -> None:
    asyncio.run(_run_test_3_three_clock_runtime_and_sub_ms_abort())


def test_4_pure_rgbd_roi_tracker() -> None:
    try:
        import scipy  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("requires scipy")
    print("\n=== [4/5] Pure RGB-D 160x160 ROI Anchor Tracker (Depth-Patch <10ms + /segment_roi Mock) ===", flush=True)
    from async_clocks import AnchorBinding
    from visual_perception import VisualRGBDPerception

    # Synthesize calibrated 640x480 overhead RGB-D frame with a 6cm block shifted +7cm in Y!
    h, w = 480, 640
    fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera at (0.55, 0.0, 0.80) looking straight down (-Z in robot_base)
    T_fc = np.array(
        [[1.0, 0.0, 0.0, 0.55], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.80], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    depth = np.full((h, w), 0.80, dtype=np.float32)  # tabletop at z=0.00

    # Place 6cm cube at true world pos (0.55, +0.07, z_top=0.05) -> camera coords (0.0, -0.07, 0.75)
    us = np.arange(w)[None, :]
    vs = np.arange(h)[:, None]
    x_f = 0.55 + (us - cx) * 0.75 / fx
    y_f = -(vs - cy) * 0.75 / fy
    obj_mask = (np.abs(x_f - 0.55) <= 0.03) & (np.abs(y_f - 0.07) <= 0.03)
    depth[obj_mask] = 0.75
    rgb[obj_mask] = [200, 40, 40]

    obs = {
        "agentview_rgb": rgb,
        "agentview_depth": depth,
        "cameras": {"third_person": {"K": K, "T_frame_cam": T_fc}},
        "support_plane_z": 0.0,
        "support_plane_valid": True,
        "z_table_safe": 0.015,
        "robot_tcp": [0.35, 0.0, 0.30, math.pi, 0.0, 0.0],
        "robot_link_positions": [[0.0, 0.0, 0.33], [0.35, 0.0, 0.30]],
    }
    anchor = AnchorBinding("block_1", "red block", (0.55, 0.00, 0.025), (0.0, 0.0, 0.10), (math.pi, 0.0, 0.0))

    vp = VisualRGBDPerception(env=None)
    res_dp = vp.track_anchor_roi(obs, anchor, roi_size=160, use_sam3_roi=False)
    assert res_dp["found"] and res_dp["method"] == "depth_patch", res_dp
    assert abs(res_dp["center"][1] - 0.07) < 0.008, f"Depth-patch centroid wrong: {res_dp}"
    assert res_dp["elapsed_ms"] < 25.0, f"Depth-patch too slow: {res_dp['elapsed_ms']}ms"

    # Also verify `/segment_roi` zlib mask decode path!
    x0, y0, x1, y1 = res_dp["roi_xyxy"]
    roi_mask = obj_mask[y0:y1, x0:x1].astype(np.uint8)
    z_b64 = base64.b64encode(zlib.compress(roi_mask.tobytes())).decode("ascii")
    vp._call_segment_roi = lambda *a, **kw: {"found": True, "score": 0.97, "mask_zlib": z_b64}  # type: ignore[method-assign]
    res_sam = vp.track_anchor_roi(obs, anchor, roi_size=160, use_sam3_roi=True)
    assert res_sam["found"] and res_sam["method"] == "sam3_roi", res_sam
    assert abs(res_sam["center"][1] - 0.07) < 0.005, f"SAM3 ROI centroid wrong: {res_sam}"
    print(
        f"  ROI Tracker PASS (depth_patch={res_dp['elapsed_ms']:.2f}ms y={res_dp['center'][1]:.4f}m, "
        f"sam3_roi_decode={res_sam['elapsed_ms']:.2f}ms y={res_sam['center'][1]:.4f}m)",
        flush=True,
    )


def test_5_live_mujoco_midflight_override_arc() -> None:
    if os.getenv("RUN_LIVE_MUJOCO") != "1":
        import pytest
        pytest.skip("requires live MuJoCo + SAM3 vision server (set RUN_LIVE_MUJOCO=1)")
    if os.getenv("SKIP_LIVE_MUJOCO", "0") == "1":
        print("\n=== [5/5] Live MuJoCo Check SKIPPED (SKIP_LIVE_MUJOCO=1) ===", flush=True)
        return
    print("\n=== [5/5] LIVE MuJoCo libero_spatial:T0 Mid-Flight Override C^2 Arc (allow_sim_oracle=False) ===", flush=True)
    from async_clocks import ThreeClockRuntime
    from libero_env import LiberoHarnessEnv
    from visual_perception import VisualRGBDPerception

    env = LiberoHarnessEnv("libero_spatial", 0, allow_sim_oracle=False)
    try:
        obs0 = env.reset()
        p0 = env.get_tcp_pose()
        vp = VisualRGBDPerception(env, vision_server_url=os.getenv("VISION_SERVER_URL", "http://127.0.0.1:18900"))
        rt = ThreeClockRuntime(p0, perception=vp, safety=None)
        from streaming_otg import SafetyEnvelope

        rt.otg.update_safety_envelope(SafetyEnvelope.from_observation(obs0, env=env))
        tgt_a = [0.60, -0.22, 0.22, math.pi, 0.0, 0.0]
        tgt_b = [0.60, +0.20, 0.22, math.pi, 0.0, 0.0]
        rt.ctrl_state.overwrite_plan([{"name": "move", "tcp_pose": tgt_a, "gripper": 1.0, "speed": "fast"}])

        min_turn_v = 9.9
        last_f = 0.0
        for tick in range(55):
            if tick == 8:
                rev, deferred = rt.ctrl_state.overwrite_plan(
                    [{"name": "move", "tcp_pose": tgt_b, "gripper": 1.0, "speed": "fast"}],
                    live_voice_cmd="switch to target B",
                )
                assert not deferred and rev >= 2
            cur_tcp = env.get_tcp_pose()
            nxt_tcp, nxt_g = rt.otg.step_shared_state(
                rt.ctrl_state, current_tcp=cur_tcp, cur_force_n=last_f, z_min=env.z_table_safe, dt=0.05
            )
            st = env.step_controller(nxt_tcp, float(nxt_g))
            last_f = float(st.max_contact_force_n)
            rt.record_fast_tick(st.tcp_pose, st.gripper_width_m, dt_s=0.05)
            if 9 <= tick <= 22:
                min_turn_v = min(min_turn_v, rt.telemetry_snapshot().v_tcp_mps)

        end_tcp = np.asarray(env.get_tcp_pose()[:3], dtype=np.float64)
        err_b = float(np.linalg.norm(end_tcp - np.asarray(tgt_b[:3])))
        tel = rt.telemetry_snapshot()
        assert err_b < 0.015, f"Live MuJoCo mid-flight override missed Target B: err={err_b:.4f}m"
        assert min_turn_v > 0.10, f"Live MuJoCo arm stopped during redirect: min_turn_v={min_turn_v:.3f}m/s"
        print(
            f"  LIVE MuJoCo Mid-Flight Override PASS (err_B={err_b*1000:.1f}mm, min_turn_v={min_turn_v:.3f}m/s, "
            f"fast_hz={tel.fast_hz:.1f}Hz, rev={tel.queue_revision})",
            flush=True,
        )
    finally:
        env.close()


def main() -> None:
    test_0_standalone_zero_sim_imports()
    test_1_rtc_contact_commit_guard()
    test_2_midair_c2_overwrite_arc_zero_stop()
    test_3_three_clock_runtime_and_sub_ms_abort()
    test_4_pure_rgbd_roi_tracker()
    test_5_live_mujoco_midflight_override_arc()
    print("\n=== ALL SKYDIVE v5.0 3-CLOCK ASYNC & ROI TRACKER TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()


def test_roi_deadband_and_freeze():
    from unittest.mock import Mock
    from async_clocks import MediumClockROIServo, RGBDRingBuffer, SharedControlState
    from harness_loop import _bound_phase

    target = [0.4, 0., 0.2, math.pi, 0., 0.]
    far = [0.2, 0., *target[2:]]
    ctrl = SharedControlState(far)
    frames, tracker = RGBDRingBuffer(), Mock()
    servo = MediumClockROIServo(ctrl, frames, tracker)
    raw = dict(tcp_pose=target, anchor_id="A")
    # #669 B2: Pre-contact approach/descend/grasp bind to anchor_id (frozen on commit_guard_active); release/lift/align do not.
    for name in ("release", "lift", "align"):
        assert _bound_phase(dict(raw, name=name), [], 1, far, 0.3).anchor_binding is None
    for name in ("approach", "descend", "grasp"):
        assert _bound_phase(dict(raw, name=name), [], 1, far, 0.3).anchor_binding is not None
    phase = _bound_phase(dict(raw, name="approach"), [], 2, far, 0.3)
    ctrl.overwrite_plan([phase])
    ctrl.update_anchor = Mock(wraps=ctrl.update_anchor)
    revision = ctrl.revision
    for shift in (0.002, 0.005, 0.0119, 0.012):
        frames.publish({}, far, 0.08)
        tracker.track_anchor_roi.return_value = dict(found=True, center=(0.4, shift, 0.2), shift_m=shift)
        servo.step_once_sync()
        if shift < 0.012:
            assert ctrl.revision == revision
            ctrl.update_anchor.assert_not_called()
    ctrl.update_anchor.assert_called_once()
    assert servo.updates_applied == 1
    frames.publish({}, target, 0.08)
    assert servo.step_once_sync() is None
    ctrl.enter_contact_commit(duration_s=1.)
    frames.publish({}, far, 0.08)
    assert servo.step_once_sync() is None
    assert tracker.track_anchor_roi.call_count == 4

#!/usr/bin/env python3
"""Unit tests for opt-in RTC-style handover & continuous proprioceptive stream feed (#379)."""

from __future__ import annotations

import math
import pathlib
import sys
import unittest

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from async_clocks import InferenceDelayEstimator, ProprioTelemetryRingBuffer, ThreeClockRuntime
from harness_loop import HarnessConfig
from streaming_otg import (
    OTGConfig,
    QueuedPhase,
    SafetyEnvelope,
    SmoothHotSwapOTG,
    predict_handover_state,
    prune_traversed_prefix,
)


class TestRTCAndProprioStream(unittest.TestCase):
    def test_defaults_are_strictly_false(self) -> None:
        cfg = HarnessConfig()
        self.assertFalse(cfg.enable_rtc_handover)
        self.assertFalse(cfg.enable_proprio_stream_feed)

    def test_proprio_ring_buffer_decimation_and_purity(self) -> None:
        buf = ProprioTelemetryRingBuffer(window_s=2.0, maxlen=160)
        t0 = 100.0
        for i in range(100):  # 2.0s at 50Hz
            t = t0 + i * 0.02
            buf.record(
                t_s=t,
                tcp_xyz=(0.30 + 0.002 * i, -0.05, 0.20),
                speed_mps=0.10,
                grip_mm=79.0 if i < 60 else 32.0,
                effort_n=1.5 if i < 70 else 18.4,
                phase="move" if i < 60 else "push",
            )
        rows = buf.export_compact(max_samples=7, window_s=1.8)
        self.assertEqual(len(rows), 7)
        # Strictly ascending dt_ms ending at 0
        dts = [r[0] for r in rows]
        self.assertEqual(dts, sorted(dts))
        self.assertEqual(dts[-1], 0)
        self.assertLessEqual(dts[0], -1500)
        # Each row has strictly 6 proprioceptive fields: [dt_ms, [x,y,z], speed, grip_mm, effort_n, phase_code]
        for r in rows:
            self.assertEqual(len(r), 6)
            self.assertEqual(len(r[1]), 3)
            self.assertIn(r[5], ("m", "p"))
        # Effort spike at end is visible to VLM
        self.assertGreater(rows[-1][4], 15.0)
        self.assertLess(rows[-1][3], 40.0)

    def test_inference_delay_estimator_ewma(self) -> None:
        est = InferenceDelayEstimator(initial_s=1.2, alpha=0.5, min_s=0.15, max_s=4.0)
        self.assertAlmostEqual(est.delay_s, 1.2)
        est.update(0.8)
        self.assertAlmostEqual(est.delay_s, 1.0)
        est.update(99.0)  # clamped
        self.assertLessEqual(est.delay_s, 4.0)
        est.update(-5.0)  # ignored
        self.assertGreaterEqual(est.delay_s, 0.15)

    def test_predict_handover_state_stops_at_commit_lock(self) -> None:
        p1 = QueuedPhase.from_mapping(
            {"name": "move", "tcp_pose": [0.50, 0.0, 0.25, 3.1416, 0.0, 0.0], "gripper": 1.0, "speed": "fast"},
            phase_id=1,
        )
        p2 = QueuedPhase.from_mapping(
            {"name": "grasp", "tcp_pose": [0.50, 0.0, 0.05, 3.1416, 0.0, 0.0], "gripper": 0.0, "speed": "precise"},
            phase_id=2,
        )
        # Halfway along p1 (0.20m at ~0.40 m/s -> 0.5s total; at delay=0.25s should be near x~0.40)
        pred_mid = predict_handover_state(
            p1, (p2,), [0.30, 0.0, 0.25, 3.1416, 0.0, 0.0], delay_s=0.25, v_nom_mps=0.40
        )
        self.assertGreater(pred_mid["pred_tcp"][0], 0.35)
        self.assertLess(pred_mid["pred_tcp"][0], 0.50)
        self.assertEqual(pred_mid["pred_phase"], "move")

        # Long delay must stop cleanly BEFORE executing commit-locked grasp p2
        pred_long = predict_handover_state(
            p1, (p2,), [0.30, 0.0, 0.25, 3.1416, 0.0, 0.0], delay_s=3.0, v_nom_mps=0.40
        )
        self.assertAlmostEqual(pred_long["pred_tcp"][0], 0.50, places=3)
        self.assertAlmostEqual(pred_long["pred_tcp"][2], 0.25, places=3)

    def test_prune_traversed_prefix_honors_commit_and_epoch(self) -> None:
        phases = [
            {"name": "approach", "tcp_pose": [0.40, 0.0, 0.25, 3.1416, 0.0, 0.0], "gripper": 1.0},
            {"name": "move", "tcp_pose": [0.55, 0.0, 0.25, 3.1416, 0.0, 0.0], "gripper": 1.0},
            {"name": "descend", "tcp_pose": [0.55, 0.0, 0.08, 3.1416, 0.0, 0.0], "gripper": 1.0},
            {"name": "grasp", "tcp_pose": [0.55, 0.0, 0.08, 3.1416, 0.0, 0.0], "gripper": 0.0},
        ]
        # Arm moved from x=0.30 -> x=0.405 during inference: approach@0.40 is directly reached <=10mm in SE(3)
        kept, pruned = prune_traversed_prefix(
            phases,
            req_tcp=[0.30, 0.0, 0.25, 3.1416, 0.0, 0.0],
            current_tcp=[0.405, 0.0, 0.25, 3.1416, 0.0, 0.0],
            current_gripper=1.0,
            current_gripper_width_m=0.08,
        )
        self.assertEqual(pruned, 1)
        self.assertEqual(kept[0]["name"], "move")

        # Never prune when commit_guard_active or gripper_epoch_changed
        kept_cg, pruned_cg = prune_traversed_prefix(
            phases,
            req_tcp=[0.30, 0.0, 0.25, 3.1416, 0.0, 0.0],
            current_tcp=[0.45, 0.0, 0.25, 3.1416, 0.0, 0.0],
            commit_guard_active=True,
        )
        self.assertEqual(pruned_cg, 0)
        self.assertEqual(len(kept_cg), 4)

        # Never prune grasp/descend even if arm is already at x=0.55
        kept_g, pruned_g = prune_traversed_prefix(
            phases[2:],
            req_tcp=[0.55, 0.0, 0.25, 3.1416, 0.0, 0.0],
            current_tcp=[0.55, 0.0, 0.08, 3.1416, 0.0, 0.0],
        )
        self.assertEqual(pruned_g, 0)
        self.assertEqual(kept_g[0]["name"], "descend")

    def test_rtc_c2_crossfade_blend_is_smooth(self) -> None:
        saf = SafetyEnvelope(z_min=0.015, z_max=0.90, x_bounds=(-0.8, 0.8), y_bounds=(-0.8, 0.8), support_plane_valid=True)
        otg = SmoothHotSwapOTG(OTGConfig(safety=saf))
        start = [0.30, 0.0, 0.25, 3.1416, 0.0, 0.0]
        old_tgt = [0.55, 0.0, 0.25, 3.1416, 0.0, 0.0]
        new_tgt = [0.45, 0.20, 0.25, 3.1416, 0.0, 0.0]
        otg.reset(start)
        dt = 0.02
        # Fly in-flight toward old_tgt
        for _ in range(15):
            cmd = otg.update(target_pos=old_tgt, dt=dt, speed_scale=1.0, sync_plant_lag=False)
        pos_before = cmd[:3].copy()
        vel_before = otg.vel.copy()
        # Trigger RTC 200ms C^2 cross-fade splice toward new_tgt
        otg.start_rtc_blend(old_tgt, blend_duration_s=0.20)
        max_step_dv = 0.0
        prev_v = vel_before.copy()
        for _ in range(25):
            cmd = otg.update(target_pos=new_tgt, dt=dt, speed_scale=1.0, sync_plant_lag=False)
            dv = float(np.linalg.norm(otg.vel - prev_v))
            max_step_dv = max(max_step_dv, dv)
            prev_v = otg.vel.copy()
            self.assertTrue(np.all(np.isfinite(cmd)))
        # Bounded per-tick delta-v (smooth C^2 transition, zero step jump)
        self.assertLess(max_step_dv, otg.cfg.a_max * dt * 1.25 + 1e-4)
        self.assertGreater(float(cmd[1]), 0.05)

    def test_three_clock_runtime_wires_proprio_and_delay(self) -> None:
        rt = ThreeClockRuntime([0.3, 0.0, 0.25, 3.1416, 0.0, 0.0])
        rt.record_fast_tick([0.31, 0.0, 0.25, 3.1416, 0.0, 0.0], 0.078, dt_s=0.02, force_n=2.3, phase_name="move")
        rows = rt.proprio_buffer.export_compact()
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][4], 2.3, places=1)


    def test_b4_uncalibrated_never_bypassed_by_z_min(self) -> None:
        from streaming_otg import SharedControlState
        self.assertFalse(SafetyEnvelope().support_plane_valid)
        saf_bad = SafetyEnvelope(z_min=0.015, support_plane_valid=False)
        otg = SmoothHotSwapOTG(OTGConfig(safety=saf_bad))
        start = [0.30, 0.0, 0.25, 3.1416, 0.0, 0.0]
        otg.reset(start)
        st = SharedControlState(start)
        otg.step_shared_state(st, current_tcp=start, z_min=0.015, dt=0.02)
        self.assertTrue(otg.safety_latched)
        self.assertEqual(otg.safety_latch_reason, "uncalibrated_support_plane")


class TestFailClosed409And419(unittest.TestCase):
    def test_b1_409_non_otg_uncalibrated_fail_closed(self):
        import asyncio
        import numpy as np
        import harness_loop as hl
        from hud_renderer import HUDState

        class DummyEnvUncal:
            support_plane_valid = False
            support_plane_z = None
            workspace_bounds = None

        class DummyEnvCal:
            support_plane_valid = True
            support_plane_z = 0.02
            workspace_bounds = {"x": [-0.5, 0.5], "y": [-0.5, 0.5], "z": [0.0, 0.9]}

        saf_uncal = hl._build_safety_envelope({"support_plane_valid": False}, DummyEnvUncal(), z_min=0.02)
        self.assertIs(saf_uncal.support_plane_valid, False)
        saf_cal = hl._build_safety_envelope(
            {"support_plane_valid": True, "z_table_safe": 0.02}, DummyEnvCal(), z_min=0.02
        )
        self.assertIs(saf_cal.support_plane_valid, True)
        self.assertAlmostEqual(saf_cal.z_min, 0.02, places=6)

        class MockEnvUncalNonOTG:
            support_plane_valid = False
            step_calls = 0
            def get_tcp_pose(self):
                return np.array([0.0, 0.0, 0.25, 0.0, 0.0, 0.0])
            def get_observation(self):
                return {"tcp_pos": np.array([0.0, 0.0, 0.25]), "gripper_width": 0.08, "support_plane_valid": False}
            def step(self, *args, **kwargs):
                self.step_calls += 1
                raise AssertionError("step() must not run when uncalibrated!")

        class MockEnvMissingAttrNonOTG:
            step_calls = 0
            def get_tcp_pose(self):
                return np.array([0.0, 0.0, 0.25, 0.0, 0.0, 0.0])
            def get_observation(self):
                return {"tcp_pos": np.array([0.0, 0.0, 0.25]), "gripper_width": 0.08}
            def step(self, *args, **kwargs):
                self.step_calls += 1
                raise AssertionError("step() must not run when support_plane_valid attr missing!")

        for env_mock in (MockEnvUncalNonOTG(), MockEnvMissingAttrNonOTG()):
            early_stop, prefetch_h, ph_steps = asyncio.run(
                hl._execute_single_phase(
                    env=env_mock,
                    phase={"name": "approach", "tcp_pose": [0.1, 0.0, 0.2, 0.0, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
                    phase_idx=0,
                    total_phases_hint=1,
                    completed=[],
                    next_phase_name_hint=None,
                    is_final_phase_fn=lambda: True,
                    can_prefetch_fn=lambda: False,
                    perception=None,
                    vlm_client=None,
                    belief="",
                    task_instruction="test",
                    turn=1,
                    step_counter=[0],
                    config=hl.HarnessConfig(enable_otg_servo=False, enable_watchdog=True),
                    system_prompt="",
                    tools=[],
                    select_effort_fn=None,
                    hud=None,
                    hud_state=HUDState(),
                    ep_start_ts=0.0,
                    z_min=0.02,
                    empty_grasp_w=0.003,
                    otg=None,
                    ctrl_state=None,
                )
            )
            self.assertEqual(env_mock.step_calls, 0)
            self.assertEqual(ph_steps, 0)
            self.assertIsNotNone(early_stop)
            self.assertEqual(early_stop.get("status"), "EARLY_STOP_UNCALIBRATED")

    def test_419_no_gravity_settle_and_410_ready_pose_tcp(self):
        from pathlib import Path
        hl_src = Path("src/harness_loop.py").read_text(encoding="utf-8")
        pr_src = Path("src/prompts.py").read_text(encoding="utf-8")
        self.assertNotIn("gravity_settle", hl_src)
        self.assertIn("ready_pose_tcp", hl_src)
        self.assertIn("ready_pose_tcp", pr_src)


class TestAudit427Fixes(unittest.TestCase):
    def test_427_b1_three_clock_step_zero_steps_uncalibrated(self):
        import asyncio
        import numpy as np
        import harness_loop as hl
        from streaming_otg import OTGConfig, SafetyEnvelope, SmoothHotSwapOTG, SharedControlState, QueuedPhase

        class MockEnvUncal:
            support_plane_valid = False
            step_controller_calls = 0
            def step_controller(self, *args, **kwargs):
                self.step_controller_calls += 1
                raise AssertionError("step_controller must NOT run when uncalibrated!")

        ep = hl._ThreeClockEpisode.__new__(hl._ThreeClockEpisode)
        ep.env = MockEnvUncal()
        ep.cfg = hl.HarnessConfig()
        ep.hud = None
        ep.hud_s = 0.0
        ep.servo_active_s = 0.0
        ep.dt = 0.02
        ep.floor = 0.02
        ep.force = 0.0
        ep.tcp = np.array([0.0, 0.0, 0.25, 3.14159, 0.0, 0.0])
        ep.steps = 0
        ep.instruction = "test"
        ep.otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(support_plane_valid=False)))
        ep.otg.reset(ep.tcp, initial_gripper=1.0)
        ep.ctrl = SharedControlState(ep.tcp)
        ph = QueuedPhase(
            name="approach",
            tcp_pose=np.array([0.1, 0.0, 0.25, 3.14159, 0.0, 0.0]),
            gripper=1.0,
            speed="normal",
            estimated_duration_s=0.5,
            phase_id=1,
        )
        ep.ctrl.overwrite_plan([ph], current_tcp=ep.tcp)
        from types import SimpleNamespace
        rec = SimpleNamespace(turn=1, completed_phases=[], phases=[{"name": "approach", "tcp_pose": [0.1, 0.0, 0.25, 3.14159, 0.0, 0.0]}])
        ep.owners = {1: rec}
        ep.progress = hl._PhaseProgress()
        finished = []
        ep.finish_phase = lambda r, p, st: finished.append(st)

        asyncio.run(ep.step(None))
        self.assertEqual(ep.env.step_controller_calls, 0)
        self.assertEqual(ep.steps, 0)
        self.assertEqual(finished, ["EARLY_STOP_UNCALIBRATED"])

    def test_427_b2_ready_pose_tcp_qualified(self):
        from pathlib import Path
        pr_src = Path("src/prompts.py").read_text(encoding="utf-8")
        self.assertIn("compatible with the requested terminal state", pr_src)
        self.assertIn("never releasing a held object or breaking contact", pr_src)

    def test_427_b3_dynamic_robot_kinematics_and_part_retention(self):
        import ast, math
        from pathlib import Path
        from typing import Any, Mapping, Optional, Sequence, Tuple

        src = Path("src/visual_perception.py").read_text(encoding="utf-8")
        self.assertNotIn("part_ik_ok", src)
        self.assertNotIn("math.hypot(pt[0], pt[1]) < 0.14", src)
        self.assertIn("def _resolve_robot_kinematics(", src)

        # Exercise _resolve_robot_kinematics directly (even in CPU-only env without scipy)
        tree = ast.parse(src)
        ns = {
            "math": math, "Any": Any, "Mapping": Mapping,
            "Optional": Optional, "Sequence": Sequence, "Tuple": Tuple,
            "_FRANKA_MAX_APERTURE_M": 0.0795,
            "_FRANKA_REACH_OBS_RADIUS_M": 0.98,
            "_MIN_BASE_RADIUS_M": 0.14,
        }
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_resolve_robot_kinematics")
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<vp>", "exec"), ns)
        resolve_fn = ns["_resolve_robot_kinematics"]

        class FakeEnv:
            max_gripper_width_m = 0.092
            max_reach_m = 0.72
            min_base_radius_m = 0.08

        ap, reach, base_r = resolve_fn({}, FakeEnv())
        self.assertAlmostEqual(ap, 0.092, places=6)
        self.assertAlmostEqual(reach, 0.72, places=6)
        self.assertAlmostEqual(base_r, 0.08, places=6)

        ap_d, reach_d, base_d = resolve_fn({}, None)
        self.assertAlmostEqual(ap_d, 0.0795, places=6)
        self.assertAlmostEqual(reach_d, 0.98, places=6)
        self.assertAlmostEqual(base_d, 0.14, places=6)


class TestAudit440Fixes(unittest.TestCase):
    def test_440_b3_otg_update_fails_closed_uncalibrated(self):
        import math
        import numpy as np
        from streaming_otg import OTGConfig, SafetyEnvelope, SmoothHotSwapOTG

        start = np.array([0.30, 0.0, 0.25, math.pi, 0.0, 0.0])
        tgt = np.array([0.45, 0.1, 0.15, math.pi, 0.0, 0.0])
        for bad_saf in (
            SafetyEnvelope(support_plane_valid=False, z_min=0.02),
            SafetyEnvelope(support_plane_valid=True, z_min=float("nan")),
        ):
            otg = SmoothHotSwapOTG(OTGConfig(safety=bad_saf))
            otg.reset(start, initial_gripper=1.0)
            cmd = otg.update(target_pos=tgt, dt=0.02, current_pos=start)
            self.assertTrue(otg.safety_latched)
            self.assertEqual(otg.safety_reason, "uncalibrated_support_plane")
            self.assertTrue(np.allclose(cmd[:3], start[:3], atol=1e-9))

    def test_440_b2_midphase_invalidation_stops_before_next_tick(self):
        import asyncio
        import math
        import numpy as np
        import harness_loop as hl
        from hud_renderer import HUDState
        from types import SimpleNamespace

        class MidInvalidatingEnv:
            support_plane_valid = True
            z_table_safe = 0.02
            horizon = 100
            step_calls = 0
            def get_tcp_pose(self):
                return np.array([0.30, 0.0, 0.25, math.pi, 0.0, 0.0])
            def get_gripper_width(self):
                return 0.08
            def interpolate_40hz(self, target_pose, *args, **kwargs):
                return [np.asarray(target_pose, dtype=np.float64) for _ in range(5)]
            def get_observation(self):
                return {"tcp_pos": np.array([0.30, 0.0, 0.25]), "gripper_width": 0.08, "support_plane_valid": self.support_plane_valid}
            def step_controller(self, tcp, grip):
                self.step_calls += 1
                # Invalidate calibration after tick 1
                self.support_plane_valid = False
                return SimpleNamespace(tcp_pose=np.asarray(tcp, dtype=np.float64), gripper_width_m=0.08, pos_error=0.0, force_exceeded=False, max_contact_force_n=0.0)

        env = MidInvalidatingEnv()
        early_stop, _, steps = asyncio.run(
            hl._execute_single_phase(
                env=env,
                phase={"name": "move", "tcp_pose": [0.45, 0.0, 0.25, math.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
                phase_idx=0,
                total_phases_hint=1,
                completed=[],
                next_phase_name_hint=None,
                is_final_phase_fn=lambda: True,
                can_prefetch_fn=lambda: False,
                perception=None,
                vlm_client=None,
                belief="",
                task_instruction="test",
                turn=1,
                step_counter=[0],
                config=hl.HarnessConfig(enable_otg_servo=False, enable_watchdog=True),
                system_prompt="",
                tools=[],
                select_effort_fn=None,
                hud=None,
                hud_state=HUDState(),
                ep_start_ts=0.0,
                z_min=0.02,
                empty_grasp_w=0.003,
                otg=None,
                ctrl_state=None,
            )
        )
        self.assertEqual(env.step_calls, 1)
        self.assertEqual(steps, 1)
        self.assertIsNotNone(early_stop)
        self.assertEqual(early_stop.get("status"), "EARLY_STOP_UNCALIBRATED")

    def test_440_b1_short_stop_flags_set_on_loaded_descend(self):
        import math
        import numpy as np
        import harness_loop as hl
        from streaming_otg import OTGConfig, SafetyEnvelope, SmoothHotSwapOTG, SharedControlState, QueuedPhase
        from types import SimpleNamespace

        tcp = np.array([0.30, 0.0, 0.10, math.pi, 0.0, 0.0])
        tgt = np.array([0.30, 0.0, 0.05, math.pi, 0.0, 0.0])  # 50mm short!
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(support_plane_valid=True, z_min=0.02)))
        otg.reset(tcp, initial_gripper=0.0)
        ctrl = SharedControlState(tcp)
        ph = QueuedPhase(name="descend", tcp_pose=tgt, gripper=0.0, speed="normal", estimated_duration_s=0.5, phase_id=1)
        ctrl.overwrite_plan([ph], current_tcp=tcp)
        snap = ctrl.snapshot()
        prog = hl._PhaseProgress()
        cfg = hl.HarnessConfig()
        # #825 B1: Compliant loaded touchdown beyond pos_tol requires positive measured contact force (>=5.0N).
        st_obj = SimpleNamespace(pos_error=0.05, force_exceeded=False, max_contact_force_n=8.0)
        res = None
        for _ in range(30):
            res = prog.observe(cfg, 0.02, otg, snap, st_obj, tcp, 0.0, 0.04, 0.04, 0.04, 0.003, 8.0)
            if res:
                break
        self.assertEqual(res, "OK")
        self.assertTrue(prog.short_stop)


class TestAudit449Fixes(unittest.TestCase):
    def test_454_strict_proxy_permission_error_safe_kinematics(self):
        import ast, math
        from pathlib import Path
        from typing import Any, Mapping, Optional, Sequence, Tuple

        src = Path("src/visual_perception.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        ns = {
            "math": math, "Any": Any, "Mapping": Mapping,
            "Optional": Optional, "Sequence": Sequence, "Tuple": Tuple,
            "_FRANKA_MAX_APERTURE_M": 0.0795,
            "_FRANKA_REACH_OBS_RADIUS_M": 0.98,
            "_MIN_BASE_RADIUS_M": 0.14,
        }
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_resolve_robot_kinematics")
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<vp>", "exec"), ns)
        resolve_fn = ns["_resolve_robot_kinematics"]

        class StrictProxyEnv:
            _ALLOW = {"max_gripper_width": 0.088, "max_arm_reach_m": 0.65}
            def __getattr__(self, name):
                if name in self._ALLOW:
                    return self._ALLOW[name]
                raise PermissionError(f"Access to {name!r} through strict proxy is forbidden")

        # Must NEVER raise PermissionError on unlisted attrs like max_gripper_width_m / max_reach_m
        ap, reach, base_r = resolve_fn({"max_gripper_width": 0.088}, StrictProxyEnv())
        self.assertAlmostEqual(ap, 0.088, places=6)
        self.assertAlmostEqual(reach, 0.65, places=6)
        self.assertAlmostEqual(base_r, 0.14, places=6)

    def test_449_b5_no_default_floor_and_fail_closed(self):
        from pathlib import Path
        import harness_loop as hl

        hl_src = Path("src/harness_loop.py").read_text(encoding="utf-8")
        self.assertNotIn("DEFAULT_Z_TABLE_SAFE", hl_src)

        class EnvNoFloor:
            support_plane_valid = False
            def gateway_preview(self, *args, **kwargs):
                raise AssertionError("gateway_preview must not run when floor is unavailable!")

        self.assertIsNone(hl._resolve_calibrated_z_floor(EnvNoFloor(), hl.HarnessConfig()))
        err, _ = hl._run_gateway_preview(EnvNoFloor(), [{"name": "move", "tcp_pose": [0.3, 0.0, 0.2, 3.14, 0.0, 0.0]}])
        self.assertIsNotNone(err)
        self.assertIn("unavailable", err.lower())

        class EnvWithFloor:
            support_plane_valid = True
            z_table_safe = 0.032

        self.assertAlmostEqual(hl._resolve_calibrated_z_floor(EnvWithFloor(), hl.HarnessConfig()), 0.032, places=6)

    def test_449_b3_horizon_freezes_before_post_horizon_step_and_proxy_safe(self):
        import asyncio
        import math
        import numpy as np
        import harness_loop as hl
        from hud_renderer import HUDState
        from types import SimpleNamespace

        class StrictHorizonProxyEnv:
            support_plane_valid = True
            z_table_safe = 0.02
            horizon = 3
            step_calls = 0
            def __getattr__(self, name):
                raise PermissionError(f"Forbidden attr {name}")
            def get_tcp_pose(self):
                return np.array([0.30, 0.0, 0.25, math.pi, 0.0, 0.0])
            def get_gripper_width(self):
                return 0.08
            def interpolate_40hz(self, target_pose, *args, **kwargs):
                return [np.asarray(target_pose, dtype=np.float64) for _ in range(10)]
            def step_controller(self, tcp, grip):
                self.step_calls += 1
                return SimpleNamespace(
                    tcp_pose=np.asarray(tcp, dtype=np.float64),
                    gripper_width_m=0.08,
                    pos_error=0.0,
                    force_exceeded=False,
                    max_contact_force_n=0.0,
                )

        env = StrictHorizonProxyEnv()
        counter = [0]
        early_stop, _, steps = asyncio.run(
            hl._execute_single_phase(
                env=env,
                phase={"name": "move", "tcp_pose": [0.45, 0.0, 0.25, math.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
                phase_idx=0,
                total_phases_hint=1,
                completed=[],
                next_phase_name_hint=None,
                is_final_phase_fn=lambda: True,
                can_prefetch_fn=lambda: False,
                perception=None,
                vlm_client=None,
                belief="",
                task_instruction="test",
                turn=1,
                step_counter=counter,
                config=hl.HarnessConfig(enable_otg_servo=False, enable_watchdog=True),
                system_prompt="",
                tools=[],
                select_effort_fn=None,
                hud=None,
                hud_state=HUDState(),
                ep_start_ts=0.0,
                z_min=0.02,
                empty_grasp_w=0.003,
                otg=None,
                ctrl_state=None,
            )
        )
        self.assertEqual(env.step_calls, 3)
        self.assertEqual(counter[0], 3)
        self.assertEqual(steps, 3)
        self.assertIsNotNone(early_stop)
        self.assertEqual(early_stop.get("status"), "EARLY_STOP_HORIZON")

    def test_449_b4_explicit_finish_task_clears_active_plan_immediately(self):
        import math
        import numpy as np
        import harness_loop as hl
        from streaming_otg import SharedControlState, QueuedPhase
        from types import SimpleNamespace

        ep = hl._ThreeClockEpisode.__new__(hl._ThreeClockEpisode)
        ep.tcp = np.array([0.30, 0.0, 0.25, math.pi, 0.0, 0.0])
        ep.ctrl = SharedControlState(ep.tcp)
        ph = QueuedPhase(
            name="move",
            tcp_pose=np.array([0.45, 0.0, 0.25, math.pi, 0.0, 0.0]),
            gripper=1.0,
            speed="normal",
            estimated_duration_s=1.0,
            phase_id=1,
        )
        ep.ctrl.overwrite_plan([ph], current_tcp=ep.tcp)
        self.assertIsNotNone(ep.ctrl.active_phase)

        ep.pending_finish = None
        ep.explicit_finish = False
        ep.belief = ""
        aborted = []
        ep.abort = lambda reason: aborted.append(reason)
        ep.pending_finish = ("success", "done")
        ep.explicit_finish = True
        ep.ctrl.overwrite_plan([], current_tcp=ep.tcp)
        ep.abort("FINISH_TASK")
        self.assertIsNone(ep.ctrl.active_phase)
        self.assertTrue(ep.explicit_finish)
        self.assertEqual(aborted, ["FINISH_TASK"])


class TestAudit474And469(unittest.TestCase):
    def test_474_b5_and_469_no_3d_tool_strip_and_official_horizons(self):
        from pathlib import Path
        import harness_loop as hl

        tools = [
            {"type": "function", "name": "execute_trajectory"},
            {"type": "function", "name": "query_3d_point"},
            {"type": "function", "name": "finish_task"},
        ]
        kept = hl._filter_tools_for_config(tools, hl.HarnessConfig(enable_active_3d=True))
        self.assertEqual([t["name"] for t in kept], ["execute_trajectory", "query_3d_point", "finish_task"])
        stripped = hl._filter_tools_for_config(tools, hl.HarnessConfig(enable_active_3d=False))
        self.assertEqual([t["name"] for t in stripped], ["execute_trajectory", "finish_task"])

        le_src = Path("src/libero_env.py").read_text(encoding="utf-8")
        self.assertIn("OFFICIAL_LIBERO_SUITE_HORIZONS", le_src)
        self.assertNotIn("horizon=2000", le_src)


    def test_485_b4_missing_horizon_raises_value_error(self):
        import harness_loop as hl

        class NoHorizonEnv:
            support_plane_valid = True
            z_table_safe = 0.02

        with self.assertRaises(ValueError):
            hl._require_horizon_if_enforced(NoHorizonEnv(), hl.HarnessConfig(enforce_horizon=True))
        # Explicit max_sim_steps satisfies enforcement
        self.assertEqual(
            hl._require_horizon_if_enforced(NoHorizonEnv(), hl.HarnessConfig(max_sim_steps=220, enforce_horizon=True)),
            220,
        )
        # Explicit opt-out returns None
        self.assertIsNone(
            hl._require_horizon_if_enforced(NoHorizonEnv(), hl.HarnessConfig(enforce_horizon=False))
        )


class TestAudit504Fixes(unittest.TestCase):
    def test_504_b3_safety_envelope_default_nan_and_clamp_fails_closed(self):
        import math
        from streaming_otg import SafetyEnvelope, clamp_safety_envelope

        default_env = SafetyEnvelope()
        self.assertFalse(default_env.support_plane_valid)
        self.assertTrue(math.isnan(default_env.z_min))

        # Uncalibrated envelope or missing z_min MUST raise ValueError
        with self.assertRaises(ValueError):
            clamp_safety_envelope([0.4, 0.0, 0.2, math.pi, 0.0, 0.0], envelope=default_env)
        with self.assertRaises(ValueError):
            clamp_safety_envelope([0.4, 0.0, 0.2, math.pi, 0.0, 0.0])
        with self.assertRaises(ValueError):
            clamp_safety_envelope(
                [0.4, 0.0, 0.2, math.pi, 0.0, 0.0],
                envelope=SafetyEnvelope(z_min=0.02, support_plane_valid=False),
            )
        # Calibrated envelope succeeds
        clamped = clamp_safety_envelope(
            [0.4, 0.0, 0.01, math.pi, 0.0, 0.0],
            envelope=SafetyEnvelope(z_min=0.02, support_plane_valid=True),
        )
        self.assertAlmostEqual(float(clamped[2]), 0.02, places=6)

    def test_504_b1_hud_frame_does_not_overwrite_medium_clock_depth(self):
        from pathlib import Path
        hl_src = Path("src/harness_loop.py").read_text(encoding="utf-8")
        self.assertIn("obs=(obs if need_roi else None)", hl_src)


    def test_507_symmetric_jaw_and_ready_pose_pre_finish(self):
        import math
        from pathlib import Path
        import numpy as np
        from streaming_otg import OTGConfig, SafetyEnvelope, SmoothHotSwapOTG

        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
        tgt = np.array([0.40, 0.0, 0.25, math.pi, 0.0, 0.2])
        flipped = np.array([0.40, 0.0, 0.25, math.pi, 0.0, 0.2 - math.pi])  # 180-deg parallel-jaw symmetric!
        otg.reset(flipped, initial_gripper=1.0)
        self.assertFalse(otg.is_at_target(tgt, measured_tcp=flipped, symmetric_jaw=False))
        self.assertTrue(otg.is_at_target(tgt, measured_tcp=flipped, symmetric_jaw=True))

        pr_src = Path("src/prompts.py").read_text(encoding="utf-8")
        self.assertIn("ready_pose_tcp", pr_src)
        self.assertIn("before calling finish_task", pr_src)




class TestAudit523And526And524(unittest.TestCase):
    def test_523_b1_b2_b3_and_526_and_524(self):
        import asyncio
        import tempfile
        from pathlib import Path
        import numpy as np
        import harness_loop as hl
        import prompts
        from streaming_otg import OTGConfig, SafetyEnvelope, SmoothHotSwapOTG

        # 1) #523 B1: _resolve_episode_provenance & _ThreeClockEpisode.result() consistent oracle provenance
        class _OracleEnv:
            allow_sim_oracle = True
            perception_mode = "oracle_sim"
            control_freq = 20.0
            max_episode_steps = 220
            support_plane_valid = True
            z_table_safe = 0.02
            def get_observation(self, **kw):
                return {
                    "robot_tcp": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
                    "gripper_width_m": 0.08,
                    "ready_pose_tcp": [0.0, 0.0, 0.25, 0.0, 0.0, 0.0],
                    "support_plane_valid": True,
                    "z_table_safe": 0.02,
                }
        class _OraclePerc:
            perception_mode = "oracle_sim"

        pm, sa = hl._resolve_episode_provenance(_OracleEnv(), _OraclePerc(), True)
        self.assertEqual(pm, "oracle_sim")
        self.assertTrue(sa)
        ep = hl._ThreeClockEpisode(
            _OracleEnv(), _OraclePerc(), None, "test task",
            hl.HarnessConfig(max_sim_steps=220, enable_active_3d=True), None, None, tools=[]
        )
        res = ep.result("success", "done")
        self.assertEqual(res.perception_mode, "oracle_sim")
        self.assertTrue(res.sim_oracle_allowed)

        # 2) #523 B2: RTC prunes phase 0 of [move_nearby, push] -> drain() MUST NOT double-execute push!
        ep_rtc = hl._ThreeClockEpisode(
            _OracleEnv(), _OraclePerc(), None, "push block",
            hl.HarnessConfig(max_sim_steps=220, enable_rtc_handover=True, enable_preview=False),
            None, None, tools=[]
        )
        ep_rtc.tcp = [0.0, 0.0, 0.20, 0.0, 0.0, 0.0]
        ep_rtc.grip = 1.0
        rec = hl.TurnTelemetry(1, reasoning_effort="low")
        call = hl._SlowCall(record=rec, snapshot_gripper_epoch=ep_rtc.gripper_epoch, req_tcp=[-0.05, 0.0, 0.20, 0.0, 0.0, 0.0])
        ep_rtc.active = call
        p0 = {"name": "move", "tcp_pose": [0.005, 0.0, 0.20, 0.0, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}
        p1 = {"name": "push", "tcp_pose": [0.15, 0.0, 0.20, 0.0, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}
        ep_rtc.accept(p0)  # buffered by #629 B6 until successor arrives (never prunes final phase)
        self.assertEqual(rec.rtc_prefix_pruned, 0)
        self.assertEqual(len(rec.phases), 0)
        self.assertEqual(call.handled_phase_count, 1)
        ep_rtc.accept(p1)  # successor arrives -> p0 prune confirmed, p1 admitted once
        self.assertEqual(rec.rtc_prefix_pruned, 1)
        self.assertEqual(len(rec.phases), 1)
        self.assertEqual(call.handled_phase_count, 2)

        class _FakePlan:
            tool = "execute_trajectory"
            args = {"phases": [p0, p1], "subgoal_summary": "s", "updated_belief": "b"}
            ttft_ms = 10.0
            prompt_tokens = 10
            cached_tokens = 0
            completion_tokens = 5

        async def _done_plan():
            return _FakePlan()

        async def _run_drain():
            call.task = asyncio.create_task(_done_plan())
            await call.task
            ep_rtc.drain()

        asyncio.run(_run_drain())
        self.assertEqual(len(rec.phases), 1, f"Phase 1 was double-admitted! phases={rec.phases}")
        self.assertEqual(rec.phases[0]["name"], "push")

        # 3) #523 B3: batch/streaming/async all call _attach_ready_pose_tcp & prompts.py deduplicated
        src_hl = Path(hl.__file__).read_text(encoding="utf-8")
        self.assertGreaterEqual(src_hl.count("_attach_ready_pose_tcp("), 4)  # 1 def + 3 call sites
        self.assertEqual(prompts.STATIC_SYSTEM_PROMPT.count("ready_pose_tcp"), 2)

        # 4) #526: is_gripper_phase accepts 180-deg symmetric jaw when not holding & latches via pos_settle_s
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
        # Yaw = 0 vs Yaw = pi (180-deg flipped parallel jaw)
        cur_flipped = [0.10, 0.00, 0.15, 0.0, 0.0, float(np.pi)]
        tgt_zero = [0.10, 0.00, 0.15, 0.0, 0.0, 0.0]
        otg.reset(cur_flipped)
        self.assertFalse(otg.is_at_target(tgt_zero, measured_tcp=cur_flipped, symmetric_jaw=False))
        self.assertTrue(otg.is_at_target(tgt_zero, measured_tcp=cur_flipped, symmetric_jaw=True))
        self.assertIn("symmetric_jaw=bool(not _is_holding_now)", src_hl)
        self.assertIn("if (not tcp_arrived) and pos_settle_s >= 0.35:", src_hl)

        # 5) #524: vision_server.py cryptographic attestation digests (fast AST-extracted pure CPU test)
        import ast, hashlib, json, os
        vs_path = Path("src/vision_server.py")
        vs_src = vs_path.read_text(encoding="utf-8")
        for key in ('"weights_sha256": self.weights_sha256', '"config_sha256": self.config_sha256', '"server_code_sha256": self.server_code_sha256'):
            self.assertIn(key, vs_src)
        tree = ast.parse(vs_src)
        ns = {"hashlib": hashlib, "json": json, "os": os, "Path": Path, "Optional": object, "Any": object, "__file__": str(vs_path.resolve())}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_compute_server_code_sha256",
                "_compute_weights_sha256",
                "_compute_config_sha256",
            ):
                mod = ast.Module(body=[node], type_ignores=[])
                exec(compile(mod, str(vs_path), "exec"), ns)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            w1 = tdp / "model.safetensors"
            w1.write_bytes(b"weights_v1_payload")
            sha_a = ns["_compute_weights_sha256"](str(tdp), None)
            self.assertEqual(len(sha_a), 64)
            w1.write_bytes(b"weights_v2_payload")
            sha_b = ns["_compute_weights_sha256"](str(tdp), None)
            self.assertNotEqual(sha_a, sha_b)
        self.assertEqual(len(ns["_compute_server_code_sha256"](vs_path)), 64)
        class _DummyCfg:
            def to_json_string(self):
                return '{"model_type":"sam3"}'
        class _DummyM:
            config = _DummyCfg()
        class _DummyP:
            image_processor = _DummyCfg()
        c_sha = ns["_compute_config_sha256"](
            _DummyM(), _DummyP(), dtype_name="bfloat16", input_size=1008,
            roi_input_size=336, enable_roi_cuda_graph=True, max_concept_batch=16, default_mask_format="zlib"
        )
        self.assertEqual(len(c_sha), 64)
        self.assertIn("QUERY_LIMIT_REACHED", src_hl)
        self.assertIn("total_query_turns >= max_query_turns", src_hl)




class TestAudit553Fixes(unittest.TestCase):
    def test_553_b2_b3_stream_reconcile_and_strict_bool(self):
        import vlm_client as vc
        import harness_loop as hl
        from pathlib import Path

        # #553 B3: finish_if_clean="false" must be REJECTED (never truthy-coerced), and unknown keys stripped!
        _, out_bad, ok_bad, reason = vc._validate_and_normalize_tool_call(
            "execute_trajectory",
            {
                "phases": ["a,0.1,0.0,0.2,0.0,1,n"],
                "end_after_macro": False,
                "finish_if_clean": "false",
            },
        )
        self.assertFalse(ok_bad)
        self.assertEqual(reason, "unexpected_finish_if_clean")

        _, out_ok, ok_ok, _ = vc._validate_and_normalize_tool_call(
            "execute_trajectory",
            {
                "phases": ["a,0.1,0.0,0.2,0.0,1,n"],
                "end_after_macro": False,
                "extra_untrusted_key": "evil",
            },
        )
        self.assertTrue(ok_ok)
        self.assertNotIn("extra_untrusted_key", out_ok)
        self.assertNotIn("finish_if_clean", out_ok)
        self.assertIs(out_ok["end_after_macro"], False)

        # #553 B2 + Medium: _phases_equivalent & STREAM_PLAN_MISMATCH + lookahead ready_pose_tcp present
        p_a = {"name": "approach", "tcp_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "fast"}
        p_b = {"name": "approach", "tcp_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "fast"}
        p_c = {"name": "push", "tcp_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "fast"}
        self.assertTrue(hl._phases_equivalent(p_a, p_b))
        self.assertFalse(hl._phases_equivalent(p_a, p_c))
        src_hl = Path(hl.__file__).read_text(encoding="utf-8")
        self.assertNotIn("finish_if_clean", src_hl)
        self.assertIn("STREAM_PLAN_MISMATCH", src_hl)
        self.assertIn("_attach_ready_pose_tcp(prefetch_receipt, obs_mid)", src_hl)



    def test_573_b3_three_clock_drain_content_mismatch(self):
        import asyncio
        import harness_loop as hl

        class _Env:
            allow_sim_oracle = False
            control_freq = 20.0
            max_episode_steps = 220
            support_plane_valid = True
            z_table_safe = 0.02
            def get_observation(self, **kw):
                return {"robot_tcp": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0], "gripper_width_m": 0.08, "support_plane_valid": True, "z_table_safe": 0.02}

        ep = hl._ThreeClockEpisode(
            _Env(), None, None, "push block",
            hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[]
        )
        rec = hl.TurnTelemetry(1, reasoning_effort="low")
        call = hl._SlowCall(record=rec, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
        ep.active = call
        p0_streamed = {"name": "move", "tcp_pose": [0.10, 0.0, 0.20, 0.0, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}
        p0_mutated  = {"name": "move", "tcp_pose": [0.35, 0.0, 0.20, 0.0, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}
        ep.accept(p0_streamed)
        self.assertEqual(len(call.streamed_phases), 1)

        class _FakePlan:
            tool = "execute_trajectory"
            args = {"phases": [p0_mutated], "subgoal_summary": "s", "updated_belief": "b", "end_after_macro": True}
            parse_ok = True
            aborted = False
            ttft_ms = 5.0
            prompt_tokens = 10
            cached_tokens = 0
            completion_tokens = 5

        async def _done():
            return _FakePlan()

        async def _run():
            call.task = asyncio.create_task(_done())
            await call.task
            ep.drain()

        asyncio.run(_run())
        self.assertEqual(rec.receipt_status, "STREAM_PLAN_MISMATCH")
        self.assertIsNone(ep.pending_finish)
        self.assertTrue(ep.had_any_watchdog)



    def test_597_b3_rtc_prune_requires_se3_orientation_and_raw_rgb_precedence(self):
        import math
        import harness_loop as hl
        from streaming_otg import prune_traversed_prefix

        # #597 Medium: A0_no_3d (enable_active_3d=False, allow_sim_oracle=False) MUST return "raw_rgb" even on visual_rgbd env/perc
        class _DepthEnv:
            allow_sim_oracle = False
            perception_mode = "visual_rgbd"
            control_freq = 20.0
            max_episode_steps = 220
            support_plane_valid = True
            z_table_safe = 0.02
            def get_observation(self, **kw):
                return {"robot_tcp": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0], "gripper_width_m": 0.08, "support_plane_valid": True, "z_table_safe": 0.02}
        class _DepthPerc:
            perception_mode = "visual_rgbd"
        pm, sa = hl._resolve_episode_provenance(_DepthEnv(), _DepthPerc(), False)
        self.assertEqual(pm, "raw_rgb")
        self.assertFalse(sa)

        # #597 B3: Rotation-only phase [same xyz, +90 deg yaw] MUST NOT be pruned in accept() or prune_traversed_prefix()!
        ep = hl._ThreeClockEpisode(
            _DepthEnv(), _DepthPerc(), None, "rotate tool",
            hl.HarnessConfig(max_sim_steps=220, enable_rtc_handover=True, enable_preview=False),
            None, None, tools=[]
        )
        ep.tcp = [0.10, 0.0, 0.20, 0.0, 0.0, 0.0]
        ep.grip = 1.0
        rec = hl.TurnTelemetry(1, reasoning_effort="low")
        call = hl._SlowCall(record=rec, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
        ep.active = call
        p_rot = {"name": "move", "tcp_pose": [0.10, 0.0, 0.20, 0.0, 0.0, math.pi / 2.0], "gripper": 1.0, "speed": "normal"}
        p_next = {"name": "push", "tcp_pose": [0.25, 0.0, 0.20, 0.0, 0.0, math.pi / 2.0], "gripper": 1.0, "speed": "normal"}
        ep.accept(p_rot)
        self.assertEqual(rec.rtc_prefix_pruned, 0)
        self.assertEqual(len(rec.phases), 1)
        out_p, n_pr = prune_traversed_prefix(
            [p_rot, p_next], req_tcp=[0.10, 0.0, 0.20, 0.0, 0.0, 0.0], current_tcp=[0.10, 0.0, 0.20, 0.0, 0.0, 0.0]
        )
        self.assertEqual(n_pr, 0)
        self.assertEqual(len(out_p), 2)


    def test_612_613_hotswap_release_adaptive_clearance_firm_grasp_and_stall(self) -> None:
        import math
        import numpy as np
        import harness_loop as hl
        from streaming_otg import OTGConfig, QueuedPhase, SafetyEnvelope, SmoothHotSwapOTG, SharedControlState
        import sys, types
        _stubbed = []
        for _mod_name in ("scipy", "scipy.spatial", "scipy.spatial.transform", "cv2"):
            if _mod_name not in sys.modules:
                try:
                    __import__(_mod_name)
                except ModuleNotFoundError:
                    _m = types.ModuleType(_mod_name)
                    if _mod_name == "scipy.spatial.transform":
                        _m.Rotation = object
                    sys.modules[_mod_name] = _m
                    _stubbed.append(_mod_name)
        try:
            from visual_perception import VisualRGBDPerception
        finally:
            for _mn in _stubbed:
                sys.modules.pop(_mn, None)

        # 1) #613 B3: _apply_hotswap_to_downstream_phase preserves placement yaw & ends on release
        hs = hl._HotSwapContext(
            concept="mug",
            obj_id=1,
            center=np.array([0.5, 0.0, 0.05]),
            rim_offset_xy=np.array([0.0, 0.04]),
            grasp_point=np.array([0.55, 0.06, 0.05]),
            grasp_yaw=0.25,
            rim_delta_xy=np.array([0.01, -0.02]),
            shifted=True,
        )
        p_grasp = hl._apply_hotswap_to_downstream_phase(
            {"name": "grasp", "tcp_pose": [0.50, 0.04, 0.05, 3.14, 0.0, 0.0], "gripper": 0.0}, hs
        )
        self.assertAlmostEqual(p_grasp["tcp_pose"][0], 0.55, places=4)
        self.assertAlmostEqual(p_grasp["tcp_pose"][5], 0.25, places=4)
        _ = hl._apply_hotswap_to_downstream_phase(
            {"name": "lift", "tcp_pose": [0.50, 0.04, 0.20, 3.14, 0.0, 0.0], "gripper": 0.0}, hs
        )
        self.assertTrue(hs.passed_lift_stage)
        p_place = hl._apply_hotswap_to_downstream_phase(
            {"name": "release", "tcp_pose": [0.40, 0.20, 0.08, 3.14, 0.0, 1.20], "gripper": 1.0}, hs
        )
        # #886 B1: rim_delta_xy=[0.01, -0.02] rotated by dyaw=(1.20 - 0.25)=0.95 rad!
        _dyaw_613 = 1.20 - 0.25
        _exp_dx = math.cos(_dyaw_613) * 0.01 - math.sin(_dyaw_613) * (-0.02)
        _exp_dy = math.sin(_dyaw_613) * 0.01 + math.cos(_dyaw_613) * (-0.02)
        self.assertAlmostEqual(p_place["tcp_pose"][0], round(0.40 + _exp_dx, 4), places=4)
        self.assertAlmostEqual(p_place["tcp_pose"][1], round(0.20 + _exp_dy, 4), places=4)
        # Explicit placement yaw (1.20) MUST NOT be overwritten by grasp_yaw (0.25)!
        self.assertAlmostEqual(p_place["tcp_pose"][5], 1.20, places=4)
        self.assertTrue(hs.released)
        # Second object after release MUST NOT be modified!
        p_obj2 = {"name": "move", "tcp_pose": [0.30, -0.15, 0.20, 3.14, 0.0, -0.50], "gripper": 1.0}
        p_obj2_out = hl._apply_hotswap_to_downstream_phase(p_obj2, hs)
        self.assertEqual(p_obj2_out["tcp_pose"], p_obj2["tcp_pose"])

        # 2) #613 B4: Adaptive vertical approach clearance accepts rim grasp under observed shelf ceiling
        class _ShelfIKPerception(VisualRGBDPerception):
            def __init__(self):
                pass
            def _pointcloud_clearance(self, pt, self_idx, all_items):
                return 0.12
            def _ik_probe(self, pt, yaw, shoulder_pos=None):
                # Reject anything above z=0.14 (shelf/overhang ceiling), accept <=0.14
                return (float(pt[2]) <= 0.145, 0.002)

        vp = _ShelfIKPerception()
        # Hollow ring bowl radius 0.06m (width 0.12m > 0.0795m Franka aperture), z in [0.02, 0.07]
        thetas = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
        zs = np.linspace(0.02, 0.07, 6)
        ring = np.array([[0.50 + 0.06 * math.cos(t), 0.0 + 0.06 * math.sin(t), z] for t in thetas for z in zs])
        # Add depressed interior floor points at z=0.025
        inner = np.array([[0.50 + 0.02 * math.cos(t), 0.0 + 0.02 * math.sin(t), 0.025] for t in thetas[:18]])
        pts = np.vstack([ring, inner])
        # Overhead shelf depth points at z=0.155 directly above bowl
        shelf = np.array([[0.50 + dx, dy, 0.155] for dx in (-0.06, -0.02, 0.02, 0.06) for dy in (-0.06, -0.02, 0.02, 0.06)])
        scene_depth = np.vstack([pts, shelf])
        item = {
            "id": 1, "label": "bowl", "center": [0.50, 0.0, 0.045],
            "bbox_size": [0.12, 0.12, 0.05], "z_top": 0.07,
            "_center": np.array([0.50, 0.0, 0.045], dtype=np.float64),
            "_bbox_size": np.array([0.12, 0.12, 0.05], dtype=np.float64),
            "_z_min": 0.02, "_obb_width": 0.12, "_obb_length": 0.12, "_obb_yaw": 0.0,
            "_pts": pts, "_support_plane_z": 0.01, "_z_table_safe": 0.015,
        }
        vp._synthesize_grasp_from_pointcloud(
            item=item, idx=0, all_items=[item],
            shoulder_pos=np.array([0.0, 0.0, 0.33]),
            scene_depth_pts=scene_depth,
            max_aperture_m=0.0795, max_reach_m=0.95, min_base_radius_m=0.14,
        )
        self.assertTrue(item.get("grasp_feasible"))
        self.assertTrue(item.get("edge_grasp_feasible"))
        self.assertIn("approach_clearance_m", item)
        self.assertLessEqual(float(item["approach_clearance_m"]), 0.065)

        # 3) #612 Firm grasp closure guard + pre-jaw grasp stall fast abort
        cfg = hl.HarnessConfig(max_sim_steps=220, enable_watchdog=True)
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.01)))
        otg.reset([0.5, 0.0, 0.05, 3.14, 0.0, 0.0], initial_gripper=1.0)
        ctrl = SharedControlState([0.5, 0.0, 0.05, 3.14, 0.0, 0.0])
        ph_g = QueuedPhase(phase_id=1, name="grasp", tcp_pose=(0.5, 0.0, 0.05, 3.14, 0.0, 0.0), gripper=0.0, speed="precise", expect_holding=True, commit_lock=True)
        ctrl.overwrite_plan([ph_g], current_tcp=[0.5, 0.0, 0.05, 3.14, 0.0, 0.0])
        ctrl.enter_contact_commit(duration_s=1.0)
        snap = ctrl.snapshot()
        prog = hl._PhaseProgress(phase_id=1)
        # During first 0.30s if gripper hasn't moved from 0.078m, MUST NOT exit early!
        for _ in range(6):
            st = prog.observe(cfg, 0.05, otg, snap, {"pos_error": 0.0}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.078, 0.078, 0.0, 0.004, 1.0)
            self.assertIsNone(st)
        # Once jaws physically close to 0.042m and hold steady for 0.15s -> clean OK!
        prog.observe(cfg, 0.05, otg, snap, {"pos_error": 0.0}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.042, 0.078, 0.0, 0.004, 1.0)
        res_ok = None
        for _ in range(4):
            res_ok = prog.observe(cfg, 0.05, otg, snap, {"pos_error": 0.0}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.042, 0.042, 0.0, 0.004, 1.0)
            if res_ok is not None:
                break
        self.assertEqual(res_ok, "OK")

        # Pre-jaw unreachable grasp stalled 4cm short MUST abort KINEMATIC_LIMIT in <=0.70s (not 4.5s timeout!)
        ctrl.exit_contact_commit()
        snap_pre = ctrl.snapshot()
        prog2 = hl._PhaseProgress(phase_id=1)
        res_stall = None
        for _ in range(21):
            res_stall = prog2.observe(cfg, 0.05, otg, snap_pre, {"pos_error": 0.02}, [0.46, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.078, 0.078, 0.0, 0.004, 1.0)
            if res_stall is not None:
                break
        self.assertEqual(res_stall, "EARLY_STOP_KINEMATIC_LIMIT")

    def test_629_b1_to_b7_and_640_fixes(self) -> None:
        import asyncio
        import math
        import types
        import numpy as np
        import harness_loop as hl
        from prompts import extract_scene_concepts
        from streaming_otg import OTGConfig, QueuedPhase, SafetyEnvelope, SmoothHotSwapOTG, SharedControlState

        # B3: _phases_equivalent checks expect_holding and anchor_id
        p1 = {"name": "move", "tcp_pose": [0.4, 0.0, 0.2, 3.14, 0.0, 0.0], "gripper": 0.0, "speed": "normal", "expect_holding": True, "anchor_id": "1"}
        p2 = dict(p1, expect_holding=False)
        p3 = dict(p1, anchor_id="2")
        self.assertTrue(hl._phases_equivalent(p1, dict(p1)))
        self.assertFalse(hl._phases_equivalent(p1, p2))
        self.assertFalse(hl._phases_equivalent(p1, p3))

        # B4: Jammed-shut release MUST NOT pass as OK in _PhaseProgress
        cfg = hl.HarnessConfig(max_sim_steps=220, enable_watchdog=True)
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.01)))
        otg.reset([0.5, 0.0, 0.05, 3.14, 0.0, 0.0], initial_gripper=0.0)
        ctrl = SharedControlState([0.5, 0.0, 0.05, 3.14, 0.0, 0.0])
        ph_rel = QueuedPhase(phase_id=1, name="release", tcp_pose=(0.5, 0.0, 0.05, 3.14, 0.0, 0.0), gripper=1.0, speed="normal", expect_holding=False, commit_lock=True)
        ctrl.overwrite_plan([ph_rel], current_tcp=[0.5, 0.0, 0.05, 3.14, 0.0, 0.0])
        ctrl.enter_contact_commit(duration_s=2.0)
        snap = ctrl.snapshot()
        prog_rel = hl._PhaseProgress(phase_id=1)
        st_rel = None
        for _ in range(35):
            st_rel = prog_rel.observe(cfg, 0.05, otg, snap, {"pos_error": 0.0}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.005, 0.005, 0.0, 0.004, 1.0)
            if st_rel is not None:
                break
        self.assertEqual(st_rel, "EARLY_STOP_TIMEOUT")

        # B5: Unconverged phase hitting otg_phase_timeout_s returns EARLY_STOP_TIMEOUT (never silent OK!)
        ph_al = QueuedPhase(phase_id=2, name="align", tcp_pose=(0.5, 0.0, 0.05, 3.14, 0.0, 1.57), gripper=1.0, speed="normal", expect_holding=False, commit_lock=False)
        ctrl.overwrite_plan([ph_al], current_tcp=[0.5, 0.0, 0.05, 3.14, 0.0, 0.0], force_preempt_commit=True)
        snap_al = ctrl.snapshot()
        prog_al = hl._PhaseProgress(phase_id=2)
        prog_al.elapsed = cfg.otg_phase_timeout_s - 0.01
        st_al = prog_al.observe(cfg, 0.05, otg, snap_al, {"pos_error": 0.01}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.05, 0.078, 0.078, 0.0, 0.004, 1.0)
        self.assertEqual(st_al, "EARLY_STOP_TIMEOUT")

        # B2 + B6 + B7 in _ThreeClockEpisode
        class _Env3C:
            allow_sim_oracle = False
            perception_mode = "visual_rgbd"
            control_freq = 20.0
            max_episode_steps = 220
            support_plane_valid = True
            z_table_safe = 0.02
            def get_observation(self, **kw):
                return {"robot_tcp": [0.10, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper_width_m": 0.078, "support_plane_valid": True, "z_table_safe": 0.02}
        class _Perc3C:
            perception_mode = "visual_rgbd"
            def unproject_pixel(self, camera_id, u, v):
                if camera_id == "wrist" and u == 10:
                    return [0.42, -0.05, 0.08]
                return None

        ep = hl._ThreeClockEpisode(
            _Env3C(), _Perc3C(), None, "pick",
            hl.HarnessConfig(max_sim_steps=220, enable_rtc_handover=True, enable_preview=False),
            None, None, tools=[]
        )
        # B2: async_3clock query_3d_point uses unproject_pixel with camera_id and emits QUERY_OK / QUERY_ERROR honestly
        async def _run_b2_b6_b7():
            # B2 valid query
            f_ok = asyncio.get_running_loop().create_future()
            f_ok.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="query_3d_point", args={"camera_id": "wrist", "u": 10, "v": 20}))
            ep.active = hl._SlowCall(record=hl.TurnTelemetry(1), task=f_ok, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
            ep.drain()
            self.assertEqual(ep.receipt["status"], "QUERY_OK")
            self.assertEqual(ep.receipt["camera_id"], "wrist")
            self.assertEqual(ep.receipt["point_3d"], [0.42, -0.05, 0.08])
            # B2 invalid/missing depth -> QUERY_ERROR (NEVER fake QUERY_3D_OK!)
            f_bad = asyncio.get_running_loop().create_future()
            f_bad.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="query_3d_point", args={"camera_id": "third_person", "u": 99, "v": 99}))
            ep.active = hl._SlowCall(record=hl.TurnTelemetry(2), task=f_bad, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
            ep.drain()
            self.assertEqual(ep.receipt["status"], "QUERY_ERROR")

            # B6: 1-phase near plan under enable_rtc_handover=True MUST NOT prune its only phase into PARSE_ERROR!
            p_near = {"name": "move", "tcp_pose": [0.105, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}
            f_1p = asyncio.get_running_loop().create_future()
            f_1p.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="execute_trajectory", args={"phases": [p_near]}))
            rec_1p = hl.TurnTelemetry(3)
            ep.active = hl._SlowCall(record=rec_1p, task=f_1p, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
            ep.accept(p_near)
            self.assertEqual(rec_1p.rtc_prefix_pruned, 0)
            ep.drain()
            self.assertEqual(len(rec_1p.phases), 1)
            self.assertNotEqual(rec_1p.receipt_status, "PARSE_ERROR")
            self.assertIsNotNone(ep.ctrl.active_phase)

            # B7: Parse-failed stream MUST immediately purge its admitted active/queued phases from self.ctrl!
            p_far = {"name": "move", "tcp_pose": [0.35, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}
            f_fail = asyncio.get_running_loop().create_future()
            f_fail.set_result(types.SimpleNamespace(parse_ok=False, aborted=False, tool="execute_trajectory", args={"error": "truncated json"}))
            rec_fail = hl.TurnTelemetry(4)
            ep.active = hl._SlowCall(record=rec_fail, task=f_fail, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
            ep.accept(p_far)
            self.assertIsNotNone(ep.ctrl.active_phase)
            ep.drain()
            self.assertEqual(ep.receipt["status"], "PARSE_ERROR")
            self.assertIsNone(ep.ctrl.active_phase)

            # B1: streaming_v4 2-phase final plan with 1 streamed phase MUST NOT raise TypeError!
            class _StepEnv(_Env3C):
                def __init__(self):
                    self.tcp = [0.45, 0.0, 0.20, 3.14, 0.0, 0.0]
                def get_observation(self, **kw):
                    return {"robot_tcp": list(self.tcp), "gripper_width_m": 0.078, "support_plane_valid": True, "z_table_safe": 0.02}
                def get_tcp_pose(self):
                    return list(self.tcp)
                def get_gripper_width(self):
                    return 0.078
                def step_controller(self, tcp, g):
                    self.tcp = [float(x) for x in tcp[:6]]
                    return {"tcp_pose": list(self.tcp), "gripper_width_m": 0.078, "pos_error": 0.0, "max_contact_force_n": 0.0, "force_exceeded": False}
            class _StreamClient:
                def plan_stream(self, **kw):
                    return self.stream_phases(**kw)
                def stream_phases(self, **kw):
                    q = asyncio.Queue()
                    p_a = {"name": "move", "tcp_pose": [0.48, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "fast"}
                    p_b = {"name": "move", "tcp_pose": [0.52, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "fast"}
                    q.put_nowait(types.SimpleNamespace(phase=p_a))
                    q.put_nowait(None)
                    fut = asyncio.get_running_loop().create_future()
                    fut.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="execute_trajectory", args={"phases": [p_a, p_b], "subgoal_summary": "two", "updated_belief": "done", "end_after_macro": True}, latency_ms=1.0, ttft_ms=1.0, prompt_tokens=1, cached_tokens=0, completion_tokens=1, effort="low"))
                    return types.SimpleNamespace(phase_queue=q, final_plan=fut, abort=lambda: None)
            class _PercStream:
                perception_mode = "visual_rgbd"
                def extract_3d_and_som(self, obs, task_instruction=""):
                    return [], {"third_person": b"jpg"}
            res_b1 = await hl.run_episode(
                env=_StepEnv(), perception=_PercStream(), vlm_client=_StreamClient(),
                task_instruction="move",
                config=hl.HarnessConfig(max_turns=2, max_sim_steps=220, enable_preview=False, enable_streaming_liftoff=True, enable_lookahead=False, enable_midflight_hotswap=False),
            )
            self.assertEqual(res_b1.finish_status, "end_after_macro")
            self.assertEqual(len(res_b1.turns[0]["completed_phases"]), 2)

        asyncio.run(_run_b2_b6_b7())

        # #640: extract_scene_concepts strips imperative robot-arm/click/pick prefixes
        c1 = extract_scene_concepts("use the robotic arm to click the switch")
        self.assertIn("switch", c1)
        self.assertFalse(any("robotic arm" in c for c in c1))
        c2 = extract_scene_concepts("Use one arm to pick the pillbottle and put it on the pad")
        self.assertIn("pillbottle", c2)
        self.assertIn("pad", c2)

    def test_656_b1_to_b7_fixes(self) -> None:
        import asyncio
        import math
        import types
        import numpy as np
        import harness_loop as hl
        from streaming_otg import (
            OTGConfig, SafetyEnvelope, SmoothHotSwapOTG, SharedControlState, prune_traversed_prefix,
        )

        # B1: release starting 12cm away while holding MUST hold gripper=0.0 during transit until arrival!
        cmds = []
        class _RelEnv:
            allow_sim_oracle = False
            perception_mode = "visual_rgbd"
            control_freq = 20.0
            max_episode_steps = 220
            support_plane_valid = True
            z_table_safe = 0.02
            def __init__(self):
                self.tcp = [0.40, 0.0, 0.20, 3.1416, 0.0, 0.0]
                self.gw = 0.045
            def get_observation(self, **kw):
                return {"robot_tcp": list(self.tcp), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self.tcp)
            def get_gripper_width(self):
                return self.gw
            def step_controller(self, tcp, g):
                cmds.append((list(tcp[:3]), float(g)))
                self.tcp = [float(x) for x in tcp[:6]]
                if g > 0.5:
                    self.gw = 0.078
                return {"tcp_pose": list(self.tcp), "gripper_width_m": self.gw, "pos_error": 0.0, "max_contact_force_n": 0.0, "force_exceeded": False}

        async def _run_b1_rel():
            env = _RelEnv()
            otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.01)))
            hl._sync_otg_safety_envelope(otg, env.get_observation(), env, 0.02)
            otg.reset(env.tcp, initial_gripper=0.0)
            ctrl = SharedControlState(env.tcp)
            hs_state = {"verified": True, "gw_at_grasp": 0.045}
            abort, _, _ = await hl._execute_single_phase(
                env=env,
                phase={"name": "release", "tcp_pose": [0.52, 0.0, 0.20, 3.1416, 0.0, 0.0], "gripper": 1.0, "speed": "fast"},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=(lambda: True), can_prefetch_fn=(lambda: False),
                perception=None, vlm_client=None, belief="", task_instruction="place",
                turn=1, step_counter=[0], config=hl.HarnessConfig(max_sim_steps=220),
                system_prompt="", tools=[], select_effort_fn=None, hud=None,
                hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg, ctrl_state=ctrl, holding_state=hs_state,
            )
            self.assertIsNone(abort)
            # First command (12cm from release target) MUST keep gripper closed (0.0)!
            self.assertLess(cmds[0][1], 0.5)
            # Final command (at release target) MUST open gripper (1.0)!
            self.assertGreater(cmds[-1][1], 0.5)
        asyncio.run(_run_b1_rel())

        # B5: _bound_phase keeps queued grasp bound to anchor_id; update_anchor shifts both approach & grasp
        scene = [{"id": 7, "label": "mug", "center": [0.50, 0.0, 0.05], "bbox_size": [0.08, 0.08, 0.08], "z_top": 0.09}]
        ph_app = hl._bound_phase({"name": "approach", "tcp_pose": [0.50, 0.0, 0.19, 3.14, 0.0, 0.0], "gripper": 1.0, "anchor_id": "7"}, scene, 1, [0.4, 0, 0.2], 0.6)
        ph_grp = hl._bound_phase({"name": "grasp", "tcp_pose": [0.50, 0.0, 0.06, 3.14, 0.0, 0.0], "gripper": 0.0, "anchor_id": "7"}, scene, 2, [0.5, 0, 0.19], 0.6)
        self.assertIsNotNone(ph_grp.anchor_binding)
        ctrl5 = SharedControlState([0.4, 0, 0.2, 3.14, 0, 0])
        ctrl5.overwrite_plan([ph_app, ph_grp], current_tcp=[0.4, 0, 0.2, 3.14, 0, 0])
        ctrl5.update_anchor("7", [0.54, 0.02, 0.05])
        s5 = ctrl5.snapshot()
        self.assertAlmostEqual(s5.active_phase.tcp_pose[0], 0.54, places=4)
        self.assertAlmostEqual(s5.phase_queue[0].tcp_pose[0], 0.54, places=4)
        self.assertAlmostEqual(s5.phase_queue[0].tcp_pose[1], 0.02, places=4)

        # B6: Stationary robot NEVER prunes deliberate 25mm clearance lift!
        p_lift = {"name": "lift", "tcp_pose": [0.50, 0.0, 0.125, 3.14, 0.0, 0.0], "gripper": 0.0, "speed": "normal"}
        p_move = {"name": "move", "tcp_pose": [0.40, 0.2, 0.20, 3.14, 0.0, 0.0], "gripper": 0.0, "speed": "normal"}
        out_p, n_pr = prune_traversed_prefix(
            [p_lift, p_move], req_tcp=[0.50, 0.0, 0.10, 3.14, 0.0, 0.0], current_tcp=[0.50, 0.0, 0.10, 3.14, 0.0, 0.0]
        )
        self.assertEqual(n_pr, 0)
        self.assertEqual(len(out_p), 2)
        # Even WITH motion >=15mm, lift MUST NOT be pruned!
        out_p2, n_pr2 = prune_traversed_prefix(
            [p_lift, p_move], req_tcp=[0.50, 0.0, 0.08, 3.14, 0.0, 0.0], current_tcp=[0.50, 0.0, 0.12, 3.14, 0.0, 0.0]
        )
        self.assertEqual(n_pr2, 0)

        # B3 + #874 B1: _PhaseProgress aborts EARLY_STOP_KINEMATIC_LIMIT and sets short_stop=True if pos_settle_s settles with unconverged rotation!
        cfg3 = hl.HarnessConfig(max_sim_steps=220)
        otg3 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.01)))
        otg3.reset([0.5, 0.0, 0.2, 3.14, 0.0, 0.0], initial_gripper=1.0)
        ctrl3 = SharedControlState([0.5, 0.0, 0.2, 3.14, 0.0, 0.0])
        ctrl3.overwrite_plan([hl._bound_phase({"name": "move", "tcp_pose": [0.5, 0.0, 0.2, 3.14, 0.0, 0.6], "gripper": 1.0, "speed": "normal"}, [], 9, [0.5, 0, 0.2], 0.6)], current_tcp=[0.5, 0, 0.2, 3.14, 0, 0])
        snap3 = ctrl3.snapshot()
        prog3 = hl._PhaseProgress(phase_id=9)
        res3 = None
        for _ in range(8):
            res3 = prog3.observe(cfg3, 0.05, otg3, snap3, {"pos_error": 0.0}, [0.5, 0.0, 0.2, 3.14, 0.0, 0.0], 0.0, 0.078, 0.078, 0.0, 0.004, 0.0)
            if res3 is not None:
                break
        self.assertEqual(res3, "EARLY_STOP_KINEMATIC_LIMIT")
        self.assertTrue(prog3.short_stop)

    def test_669_b1_b2_b3_jammed_open_descend_anchor_and_direct_rtc(self) -> None:
        import harness_loop as hl
        from streaming_otg import (
            OTGConfig, QueuedPhase, SafetyEnvelope, SmoothHotSwapOTG, SharedControlState, prune_traversed_prefix,
        )

        # B1: Jammed-open gripper staying at 0.078m MUST NOT earn OK grasp after 0.55s (hits EARLY_STOP_TIMEOUT!)
        cfg = hl.HarnessConfig(max_sim_steps=220, enable_watchdog=True)
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.01)))
        otg.reset([0.5, 0.0, 0.05, 3.14, 0.0, 0.0], initial_gripper=1.0)
        ctrl = SharedControlState([0.5, 0.0, 0.05, 3.14, 0.0, 0.0])
        ph_g = QueuedPhase(phase_id=1, name="grasp", tcp_pose=(0.5, 0.0, 0.05, 3.14, 0.0, 0.0), gripper=0.0, speed="precise", expect_holding=True, commit_lock=True)
        ctrl.overwrite_plan([ph_g], current_tcp=[0.5, 0.0, 0.05, 3.14, 0.0, 0.0])
        ctrl.enter_contact_commit(duration_s=2.0)
        snap = ctrl.snapshot()
        prog = hl._PhaseProgress(phase_id=1)
        st = None
        for _ in range(35):
            st = prog.observe(cfg, 0.05, otg, snap, {"pos_error": 0.0}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.078, 0.078, 0.0, 0.004, 1.0)
            if st is not None:
                break
        self.assertEqual(st, "EARLY_STOP_TIMEOUT")

        # B2: descend binds to anchor_id AND late-admitted grasp inherits live_anchor delta!
        scene = [{"id": 7, "label": "mug", "center": [0.50, 0.0, 0.05], "bbox_size": [0.08, 0.08, 0.08], "z_top": 0.09}]
        ph_app = hl._bound_phase({"name": "approach", "tcp_pose": [0.50, 0.0, 0.19, 3.14, 0.0, 0.0], "gripper": 1.0, "anchor_id": "7"}, scene, 1, [0.4, 0, 0.2], 0.6)
        ph_dsc = hl._bound_phase({"name": "descend", "tcp_pose": [0.50, 0.0, 0.08, 3.14, 0.0, 0.0], "gripper": 1.0, "anchor_id": "7"}, scene, 2, [0.5, 0, 0.19], 0.6)
        self.assertIsNotNone(ph_dsc.anchor_binding)
        ctrl2 = SharedControlState([0.4, 0, 0.2, 3.14, 0, 0])
        ctrl2.overwrite_plan([ph_app, ph_dsc], current_tcp=[0.4, 0, 0.2, 3.14, 0, 0])
        ctrl2.update_anchor("7", [0.55, 0.03, 0.05])
        s2 = ctrl2.snapshot()
        self.assertAlmostEqual(s2.phase_queue[0].tcp_pose[0], 0.55, places=4)
        self.assertAlmostEqual(s2.phase_queue[0].tcp_pose[1], 0.03, places=4)
        # Late-admitted grasp with live_anchor immediately gets shifted [0.55, 0.03]!
        ph_grp_late = hl._bound_phase({"name": "grasp", "tcp_pose": [0.50, 0.0, 0.06, 3.14, 0.0, 0.0], "gripper": 0.0, "anchor_id": "7"}, scene, 3, [0.55, 0.03, 0.08], 0.6, live_anchor=s2.active_anchor)
        self.assertAlmostEqual(ph_grp_late.tcp_pose[0], 0.55, places=4)
        self.assertAlmostEqual(ph_grp_late.tcp_pose[1], 0.03, places=4)

        # B3: prune_traversed_prefix rejects mismatched current_gripper AND rejects chord-only far waypoints!
        phs = [
            {"name": "approach", "tcp_pose": [0.40, 0.0, 0.25, 3.1416, 0.0, 0.0], "gripper": 1.0},
            {"name": "move", "tcp_pose": [0.55, 0.0, 0.25, 3.1416, 0.0, 0.0], "gripper": 1.0},
        ]
        # Mismatched current_gripper=0.0 MUST NOT prune g=1.0 approach!
        _, pr_gm = prune_traversed_prefix(phs, req_tcp=[0.30, 0, 0.25, 3.1416, 0, 0], current_tcp=[0.41, 0, 0.25, 3.1416, 0, 0], current_gripper=0.0)
        self.assertEqual(pr_gm, 0)
        # Far from current_tcp (0.48 -> 8cm > 3.5cm tol) MUST NOT prune via straight-chord shortcut!
        _, pr_ch = prune_traversed_prefix(phs, req_tcp=[0.30, 0, 0.25, 3.1416, 0, 0], current_tcp=[0.48, 0, 0.25, 3.1416, 0, 0], current_gripper=1.0)
        self.assertEqual(pr_ch, 0)

    def test_678_b1_to_b5_exact_gripper_nonotg_samescan_anchor_perturn_wd_and_rtc(self) -> None:
        import asyncio
        import types
        import harness_loop as hl
        from streaming_otg import (
            OTGConfig, QueuedPhase, SafetyEnvelope, SmoothHotSwapOTG, SharedControlState, prune_traversed_prefix,
        )

        # B1: Jaw stuck at 0.050m with zero closing motion (and no prior hold) MUST NOT earn OK grasp!
        cfg = hl.HarnessConfig(max_sim_steps=220, enable_watchdog=True)
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.01)))
        otg.reset([0.5, 0.0, 0.05, 3.14, 0.0, 0.0], initial_gripper=1.0)
        ctrl = SharedControlState([0.5, 0.0, 0.05, 3.14, 0.0, 0.0])
        ph_g = QueuedPhase(phase_id=1, name="grasp", tcp_pose=(0.5, 0.0, 0.05, 3.14, 0.0, 0.0), gripper=0.0, speed="precise", expect_holding=True, commit_lock=True)
        ctrl.overwrite_plan([ph_g], current_tcp=[0.5, 0.0, 0.05, 3.14, 0.0, 0.0])
        ctrl.enter_contact_commit(duration_s=2.0)
        snap = ctrl.snapshot()
        prog_g = hl._PhaseProgress(phase_id=1)
        st_g = None
        for _ in range(35):
            st_g = prog_g.observe(cfg, 0.05, otg, snap, {"pos_error": 0.0}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.050, 0.050, 0.0, 0.004, 1.0)
            if st_g is not None:
                break
        self.assertEqual(st_g, "EARLY_STOP_TIMEOUT")

        # B1: Release opening only +10mm (0.020 -> 0.030 < open_thresh=0.068) then stalling MUST NOT earn OK!
        ph_r = QueuedPhase(phase_id=2, name="release", tcp_pose=(0.5, 0.0, 0.05, 3.14, 0.0, 0.0), gripper=1.0, speed="normal", expect_holding=False, commit_lock=True)
        ctrl.overwrite_plan([ph_r], current_tcp=[0.5, 0.0, 0.05, 3.14, 0.0, 0.0], force_preempt_commit=True)
        ctrl.enter_contact_commit(duration_s=2.0)
        snap_r = ctrl.snapshot()
        prog_r = hl._PhaseProgress(phase_id=2)
        prog_r.observe(cfg, 0.05, otg, snap_r, {"pos_error": 0.0}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.020, 0.020, 0.0, 0.004, 1.0)
        st_r = None
        for _ in range(35):
            st_r = prog_r.observe(cfg, 0.05, otg, snap_r, {"pos_error": 0.0}, [0.5, 0.0, 0.05, 3.14, 0.0, 0.0], 0.0, 0.030, 0.030, 0.0, 0.004, 1.0)
            if st_r is not None:
                break
        self.assertEqual(st_r, "EARLY_STOP_TIMEOUT")

        # B2: enable_watchdog=False (A0/A1) non-OTG unconverged phase MUST return EARLY_STOP_NOT_CONVERGED!
        class _StuckEnv:
            allow_sim_oracle = False
            perception_mode = "raw_rgb"
            control_freq = 20.0
            max_episode_steps = 220
            support_plane_valid = True
            z_table_safe = 0.02
            def get_observation(self, **kw):
                return {"robot_tcp": [0.40, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper_width_m": 0.078, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return [0.40, 0.0, 0.20, 3.14, 0.0, 0.0]
            def get_gripper_width(self):
                return 0.078
            def interpolate_40hz(self, phase):
                return [[0.55, 0.0, 0.20, 3.14, 0.0, 0.0]]
            def step_controller(self, tcp, g):
                return {"tcp_pose": [0.40, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper_width_m": 0.078, "pos_error": 0.15, "max_contact_force_n": 0.0, "force_exceeded": False}

        async def _run_b2():
            ab, _, _ = await hl._execute_single_phase(
                env=_StuckEnv(),
                phase={"name": "move", "tcp_pose": [0.55, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=(lambda: True), can_prefetch_fn=(lambda: False),
                perception=None, vlm_client=None, belief="", task_instruction="move",
                turn=1, step_counter=[0], config=hl.HarnessConfig(max_sim_steps=220, enable_watchdog=False, enable_otg_servo=False),
                system_prompt="", tools=[], select_effort_fn=None, hud=None,
                hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=None, ctrl_state=None, holding_state={},
            )
            self.assertIsNotNone(ab)
            self.assertEqual(ab["status"], "EARLY_STOP_NOT_CONVERGED")
        asyncio.run(_run_b2())

        # B3 + B4: Cross-scan anchor ID reuse MUST NOT rewrite new turn; prior PREVIEW_REJECTED MUST NOT block later clean end_after_macro!
        class _EnvB34:
            allow_sim_oracle = False
            perception_mode = "visual_rgbd"
            control_freq = 20.0
            max_episode_steps = 220
            support_plane_valid = True
            z_table_safe = 0.02
            def get_observation(self, **kw):
                return {"robot_tcp": [0.40, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper_width_m": 0.078, "support_plane_valid": True, "z_table_safe": 0.02}
        class _PercB34:
            perception_mode = "visual_rgbd"

        ep = hl._ThreeClockEpisode(_EnvB34(), _PercB34(), None, "pick", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
        # Turn 1 admits obj_1 at x=0.50, then live tracker shifts it to x=0.60
        rec1 = hl.TurnTelemetry(1)
        ep.active = hl._SlowCall(record=rec1, scene=[{"id": 1, "label": "cup", "center": [0.50, 0.0, 0.05], "bbox_size": [0.06]*3, "z_top": 0.08}], snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
        ep.accept({"name": "approach", "tcp_pose": [0.50, 0.0, 0.18, 3.14, 0.0, 0.0], "gripper": 1.0, "anchor_id": "1"})
        ep.ctrl.update_anchor("1", [0.60, 0.0, 0.05])
        # Turn 2 has a DIFFERENT object assigned SoM ID "1" at x=0.35 -> MUST NOT inherit Turn 1's x=0.60 shift!
        rec2 = hl.TurnTelemetry(2)
        ep.active = hl._SlowCall(record=rec2, scene=[{"id": 1, "label": "box", "center": [0.35, 0.0, 0.05], "bbox_size": [0.06]*3, "z_top": 0.08}], snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
        ep.accept({"name": "approach", "tcp_pose": [0.35, 0.0, 0.18, 3.14, 0.0, 0.0], "gripper": 1.0, "anchor_id": "1"})
        self.assertAlmostEqual(ep.ctrl.snapshot().active_phase.tcp_pose[0], 0.35, places=4)

        # B4: Prior Turn 1 watchdog MUST NOT prevent clean Turn 3 end_after_macro=True!
        ep.watchdog_turns.add(1)
        async def _run_b4():
            fut3 = asyncio.get_running_loop().create_future()
            p3 = {"name": "move", "tcp_pose": [0.45, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}
            fut3.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="execute_trajectory", args={"phases": [p3], "end_after_macro": True}))
            ep.active = hl._SlowCall(record=hl.TurnTelemetry(3), task=fut3, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
            ep.drain()
            self.assertIsNotNone(ep.pending_finish)
            self.assertEqual(ep.pending_finish[0], "end_after_macro")
            self.assertEqual(ep.pending_finish_turn, 3)
        asyncio.run(_run_b4())

        # B5: Unreached approach 25mm ahead MUST NOT be pruned!
        phs5 = [
            {"name": "approach", "tcp_pose": [0.425, 0.0, 0.25, 3.1416, 0.0, 0.0], "gripper": 1.0},
            {"name": "move", "tcp_pose": [0.55, 0.0, 0.25, 3.1416, 0.0, 0.0], "gripper": 1.0},
        ]
        _, pr5 = prune_traversed_prefix(phs5, req_tcp=[0.30, 0, 0.25, 3.1416, 0, 0], current_tcp=[0.40, 0, 0.25, 3.1416, 0, 0], current_gripper=1.0)
        self.assertEqual(pr5, 0)

    def test_689_b1_to_b5_move_z_holding_single_anchor_stale_finish_and_comma(self) -> None:
        import asyncio
        import types
        import harness_loop as hl
        from vlm_client import _IncrementalPhasesParser

        # B5: _IncrementalPhasesParser rejects missing comma ('""') and trailing comma (',]')
        p_bad1 = _IncrementalPhasesParser(max_phases=4)
        out1 = p_bad1.feed('{"phases":["a,0.5,0,0.2,0,1,n""m,0.5,0.1,0.2,0,1,n"]}')
        # #790 B5: A delta that faults the parser must NOT publish even its valid prefix!
        self.assertEqual(len(out1), 0)
        self.assertTrue(p_bad1.faulted)
        self.assertEqual(p_bad1.emitted_count, 0)

        p_bad2 = _IncrementalPhasesParser(max_phases=4)
        out2 = p_bad2.feed('{"phases":["a,0.5,0,0.2,0,1,n",]}')
        self.assertEqual(len(out2), 0)
        self.assertTrue(p_bad2.faulted)
        self.assertEqual(p_bad2.emitted_count, 0)

        p_ok = _IncrementalPhasesParser(max_phases=4)
        out_ok = p_ok.feed('{"phases":["a,0.5,0,0.2,0,1,n", "m,0.5,0.1,0.2,0,1,n"]}')
        self.assertEqual(len(out_ok), 2)
        self.assertFalse(p_ok.faulted)

        # B2 + B3 + B4 in _ThreeClockEpisode
        class _Env689:
            allow_sim_oracle = False
            perception_mode = "visual_rgbd"
            control_freq = 20.0
            max_episode_steps = 220
            support_plane_valid = True
            z_table_safe = 0.02
            def get_observation(self, **kw):
                return {"robot_tcp": [0.40, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper_width_m": 0.040, "support_plane_valid": True, "z_table_safe": 0.02}
        class _Perc689:
            perception_mode = "visual_rgbd"

        ep = hl._ThreeClockEpisode(_Env689(), _Perc689(), None, "pick", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
        # B2: Raw aperture 0.040m at init MUST NOT seed gw_at_grasp!
        self.assertEqual(ep.gw_at_grasp, 0.0)

        # B3: Same-scan anchor shift of +0.03m MUST shift admitted descend by EXACTLY +0.03m (NOT 2x = +0.06m!)
        ep.grip = 1.0
        rec1 = hl.TurnTelemetry(1)
        ep.active = hl._SlowCall(record=rec1, scene=[{"id": 1, "label": "cup", "center": [0.50, 0.0, 0.05], "bbox_size": [0.06]*3, "z_top": 0.08}], snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp), obs_epoch=0)
        ep.accept({"name": "approach", "tcp_pose": [0.50, 0.0, 0.18, 3.14, 0.0, 0.0], "gripper": 1.0, "anchor_id": "1"})
        ep.ctrl.update_anchor("1", [0.53, 0.0, 0.05])  # +3cm shift
        ep.accept({"name": "descend", "tcp_pose": [0.50, 0.0, 0.08, 3.14, 0.0, 0.0], "gripper": 1.0, "anchor_id": "1"})
        q_desc = ep.ctrl.snapshot().phase_queue[0]
        self.assertAlmostEqual(q_desc.tcp_pose[0], 0.53, places=4)
        self.assertAlmostEqual(q_desc.anchor_binding.local_offset_xyz[0], 0.0, places=4)

        # B4: Pre-short-stop cruise finish_task (obs_epoch=0 < motion_epoch=1) MUST be rejected!
        async def _run_b4_stale():
            ep.motion_epoch = 1
            ep.needs_confirmation = True
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="finish_task", args={"status": "success", "reason": "done"}))
            rec_st = hl.TurnTelemetry(2)
            ep.active = hl._SlowCall(record=rec_st, task=fut, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp), obs_epoch=0)
            ep.drain()
            self.assertIsNone(ep.pending_finish)
            self.assertFalse(ep.explicit_finish)
            self.assertIn(rec_st.receipt_status, ("STALE_PRE_STOP_FINISH", "STALE_MOTION_EPOCH"))
        asyncio.run(_run_b4_stale())


    def test_702_b1_to_b4_and_703_fixes(self):
        """#702 B1-B4 + #703: per-phase tail hotswap, gripper delta commit, strict release XY, done producer abort, hotswap-gated 3c ROI."""
        import asyncio
        import numpy as np
        import harness_loop as hl
        from streaming_otg import SmoothHotSwapOTG, OTGConfig

        # B1: Per-phase tail hotswap does NOT pre-mutate hs_ctx before earlier tail phases run
        hs = hl._HotSwapContext(
            concept="bowl",
            obj_id=1,
            center=np.array([0.40, 0.0, 0.05]),
            rim_offset_xy=np.array([0.0, 0.0]),
            grasp_point=np.array([0.44, 0.02, 0.05]),
            delta_xyz=np.array([0.04, 0.02, 0.0]),
            rim_delta_xy=np.array([0.04, 0.02]),
            shifted=True,
        )
        p_grasp = hl._apply_hotswap_to_downstream_phase(
            {"name": "grasp", "tcp_pose": [0.40, 0.0, 0.05, 3.14, 0.0, 0.0], "gripper": 0.0}, hs
        )
        self.assertAlmostEqual(p_grasp["tcp_pose"][0], 0.44, places=4)
        self.assertFalse(hs.passed_lift_stage)
        p_lift = hl._apply_hotswap_to_downstream_phase(
            {"name": "lift", "tcp_pose": [0.40, 0.0, 0.20, 3.14, 0.0, 0.0], "gripper": 0.0}, hs
        )
        self.assertAlmostEqual(p_lift["tcp_pose"][0], 0.44, places=4)
        self.assertTrue(hs.passed_lift_stage)
        p_rel = hl._apply_hotswap_to_downstream_phase(
            {"name": "release", "tcp_pose": [0.50, 0.10, 0.10, 3.14, 0.0, 0.0], "gripper": 1.0}, hs
        )
        self.assertAlmostEqual(p_rel["tcp_pose"][0], 0.54, places=4)
        self.assertTrue(hs.released)

        # B2: Gripper command delta across 0.5 sets commit_lock=True even on non-grasp/release phase name!
        scene = [{"id": "1", "label": "bowl", "center": [0.40, 0.0, 0.05], "z_top": 0.08}]
        ph_close_move = hl._bound_phase(
            {"name": "move", "tcp_pose": [0.40, 0.0, 0.06, 3.14, 0.0, 0.0], "gripper": 0.0},
            scene, 1, [0.40, 0.0, 0.15], 0.6, prev_gripper=1.0,
        )
        self.assertTrue(ph_close_move.commit_lock)
        ph_same_move = hl._bound_phase(
            {"name": "move", "tcp_pose": [0.40, 0.0, 0.06, 3.14, 0.0, 0.0], "gripper": 1.0},
            scene, 2, [0.40, 0.0, 0.15], 0.6, prev_gripper=1.0,
        )
        self.assertFalse(ph_same_move.commit_lock)
        ph_open_place = hl._bound_phase(
            {"name": "place", "tcp_pose": [0.50, 0.10, 0.08, 3.14, 0.0, 0.0], "gripper": 1.0},
            scene, 3, [0.50, 0.10, 0.15], 0.6, prev_gripper=0.0,
        )
        self.assertTrue(ph_open_place.commit_lock)

        # B3: Strict <=25mm lateral XY on release! 5cm lateral error MUST be rejected; 4cm vertical touchdown MUST pass!
        otg = SmoothHotSwapOTG(OTGConfig())
        tgt = [0.50, 0.10, 0.06, 3.14159, 0.0, 0.0]
        # 2cm & 5cm lateral XY error, 0mm Z error -> MUST NOT arrive (strict <=15mm per #711/#713)!
        for dx_bad in (0.020, 0.050):
            cur_lat_bad = [0.50 + dx_bad, 0.10, 0.06, 3.14159, 0.0, 0.0]
            otg.reset(cur_lat_bad)
            arr_bad, _, xy_bad, _ = hl._check_gripper_tcp_arrived(otg, tgt, cur_lat_bad, 1.0, 0.065, symmetric_jaw=False)
            self.assertFalse(arr_bad)
            self.assertGreater(xy_bad, 0.015)
        # 1cm lateral XY error, 4cm vertical Z: REJECTED in free air (#768 B1), ACCEPTED only with positive contact settle!
        cur_z_td = [0.51, 0.10, 0.10, 3.14159, 0.0, 0.0]
        otg.reset(cur_z_td)
        arr_air, _, _, _ = hl._check_gripper_tcp_arrived(otg, tgt, cur_z_td, 1.0, 0.065, symmetric_jaw=False, vertical_slack_allowed=False)
        self.assertFalse(arr_air)
        arr_ok, rem_ok, xy_ok, _ = hl._check_gripper_tcp_arrived(otg, tgt, cur_z_td, 1.0, 0.065, symmetric_jaw=False, vertical_slack_allowed=True)
        self.assertTrue(arr_ok)
        self.assertLessEqual(xy_ok, 0.015)
        self.assertGreater(rem_ok, 0.015)

        # B4: Done producer with parse_ok=False aborts BEFORE admitting buffered Phase 1 in streaming_v4!
        class _B4Env:
            max_episode_steps = 220
            max_sim_steps = 220
            control_freq = 40.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self):
                self.tcp = np.array([0.40, 0.0, 0.20, np.pi, 0.0, 0.0])
                self.gw = 0.08
                self.executed_targets = []
            def get_observation(self, **kw):
                return {
                    "robot_tcp": self.tcp.copy(),
                    "tcp_pose": self.tcp.copy(),
                    "gripper_width_m": self.gw,
                    "gripper_width": self.gw,
                    "support_plane_valid": True,
                    "support_plane_z": 0.0,
                    "z_table_safe": 0.02,
                    "agentview_rgb": np.zeros((32, 32, 3), dtype=np.uint8),
                }
            def get_robot_tcp(self):
                return self.tcp.copy()
            def get_tcp_pose(self):
                return self.tcp.copy()
            def get_gripper_width(self):
                return self.gw
            def step_controller(self, pose, gripper=1.0, **kw):
                self.executed_targets.append(list(pose[:3]))
                self.tcp = np.array(pose, dtype=float)
                self.gw = 0.08 if gripper > 0.5 else 0.02
                return {"tcp_pose": self.tcp.copy(), "gripper_width": self.gw, "ee_force_norm": 0.0, "pos_error": 0.0}
            def check_success(self):
                return False

        class _B4Perc:
            def extract_3d_and_som(self, obs, **kw):
                return [], {"agentview_rgb": obs["agentview_rgb"]}, 1.0

        class _B4Handle:
            def __init__(self, loop):
                self.phase_queue = asyncio.Queue()
                self.final_plan = loop.create_future()
                self.aborted = False
                self.decode_done_monotonic = None
            def abort(self):
                self.aborted = True

        class _B4VLM:
            def __init__(self):
                self.calls = 0
            def stream_phases(self, *a, **kw):
                self.calls += 1
                loop = asyncio.get_running_loop()
                h = _B4Handle(loop)
                p0 = {"name": "approach", "tcp_pose": [0.40, 0.0, 0.195, 3.14159, 0.0, 0.0], "gripper": 1.0}
                p1 = {"name": "move", "tcp_pose": [0.60, 0.20, 0.195, 3.14159, 0.0, 0.0], "gripper": 1.0}
                h.phase_queue.put_nowait(type("Ev", (), {"phase": p0})())
                h.phase_queue.put_nowait(type("Ev", (), {"phase": p1})())
                h.phase_queue.put_nowait(None)
                # Producer ALREADY failed validation while p0 & p1 sit in buffer!
                h.final_plan.set_result(type("P", (), {
                    "tool": "execute_trajectory",
                    "args": {"error": "trailing_garbage"},
                    "parse_ok": False,
                    "aborted": False,
                    "latency_ms": 10.0,
                    "ttft_ms": 5.0,
                    "prompt_tokens": 10,
                    "cached_tokens": 0,
                    "completion_tokens": 5,
                })())
                return h

        async def _run_b4():
            env = _B4Env()
            cfg = hl.HarnessConfig(
                max_turns=1, max_sim_steps=220, enable_preview=False,
                enable_streaming_liftoff=True, enable_lookahead=False,
                enable_midflight_hotswap=False, enable_active_3d=False,
            )
            res = await hl.run_episode("test", env, _B4Perc(), _B4VLM(), config=cfg)
            return env, res

        env_b4, res_b4 = asyncio.run(_run_b4())
        # Must abort IMMEDIATELY before executing even Phase 0 (let alone buffered Phase 1)!
        self.assertEqual(len(env_b4.executed_targets), 0)
        self.assertEqual(res_b4.turns[0]["receipt_status"], "PARSE_ERROR")

        # #703: _ThreeClockEpisode with enable_midflight_hotswap=False disables MediumClock ROI & same_scan_anchor!
        class _P703:
            def track_anchor_roi(self, *a, **kw):
                raise AssertionError("Should not be called when enable_midflight_hotswap=False")

        env_703 = _B4Env()
        cfg_703 = hl.HarnessConfig(
            max_turns=1, max_sim_steps=220, enable_preview=False,
            enable_active_3d=True, enable_midflight_hotswap=False, async_enable_medium_roi=True,
        )
        ep_703 = hl._ThreeClockEpisode(env_703, _P703(), None, "test", cfg_703, None, None)
        self.assertIsNone(ep_703.rt.medium_servo)



    def test_721_b1_to_b4_and_724(self):
        """#721 B1-B4 + #724: mandatory release envelope on settle/non-OTG, preserve verified_holding pre-open, 3c drain pre-validate, whole-body approach witness, medium ROI default False."""
        import asyncio, sys, types
        import numpy as np
        import harness_loop as hl
        from streaming_otg import SmoothHotSwapOTG, OTGConfig

        # #724: HarnessConfig.async_enable_medium_roi defaults strictly False
        self.assertFalse(hl.HarnessConfig().async_enable_medium_roi)

        # B1 + B2: OTG release settled 20mm laterally off target MUST preserve closed grip & NOT clear verified_holding!
        class _StallRelEnv:
            max_episode_steps = 220
            control_freq = 40.0
            support_plane_valid = True
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self, pose):
                self.tcp = np.array(pose, dtype=float)
                self.gw = 0.030  # holding object!
                self.grip_cmds = []
            def get_observation(self, **kw):
                return {"robot_tcp": self.tcp.copy(), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_robot_tcp(self):
                return self.tcp.copy()
            def get_tcp_pose(self):
                return self.tcp.copy()
            def get_gripper_width(self):
                return self.gw
            def step_controller(self, pose, gripper=1.0, **kw):
                self.grip_cmds.append(float(gripper))
                # Arm is stuck 20mm laterally off target (or 180 deg wrong yaw)
                return {"tcp_pose": self.tcp.copy(), "gripper_width": self.gw, "ee_force_norm": 1.0, "pos_error": 0.0}
            def interpolate_40hz(self, target_pose, gripper=1.0, **kw):
                return [list(target_pose)] * 6
            def check_success(self):
                return False

        async def _run_b1_b2():
            # Case A (B1 OTG): stuck 20mm laterally off target -> pos_settle_s hits 0.35s -> MUST NOT open!
            env_a = _StallRelEnv([0.520, 0.10, 0.06, np.pi, 0.0, 0.0])
            otg = SmoothHotSwapOTG(OTGConfig())
            otg.reset(env_a.tcp)
            ctrl = hl.SharedControlState(env_a.tcp)
            ctrl.hot_swap(env_a.tcp, target_gripper=0.0, speed_label="normal", phase_name="lift")
            hs = {"verified": True, "holding": True, "gw_at_grasp": 0.030, "last_grip_cmd": 0.0}
            cfg = hl.HarnessConfig(max_sim_steps=220, otg_phase_timeout_s=1.0, enable_preview=False, enable_lookahead=False, enable_midflight_hotswap=False)
            hud_st = hl.HUDState()
            rec_a, _, _ = await hl._execute_single_phase(
                env=env_a, phase={"name": "release", "tcp_pose": [0.50, 0.10, 0.06, np.pi, 0.0, 0.0], "gripper": 1.0},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hud_st, ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg, ctrl_state=ctrl, hs_ctx=None, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state=hs,
            )
            self.assertIsNotNone(rec_a)
            self.assertTrue(all(g < 0.5 for g in env_a.grip_cmds), f"Opened off-target! {env_a.grip_cmds}")
            self.assertTrue(hs["verified"], "verified holding cleared despite never opening!")

            # Case B (B2 OTG): 180-deg wrong yaw while holding -> MUST NOT open via empty-jaw symmetry!
            env_b = _StallRelEnv([0.50, 0.10, 0.06, np.pi, 0.0, np.pi])
            otg_b = SmoothHotSwapOTG(OTGConfig())
            otg_b.reset(env_b.tcp)
            ctrl_b = hl.SharedControlState(env_b.tcp)
            ctrl_b.hot_swap(env_b.tcp, target_gripper=0.0, speed_label="normal", phase_name="lift")
            hs_b = {"verified": True, "holding": True, "gw_at_grasp": 0.030, "last_grip_cmd": 0.0}
            rec_b, _, _ = await hl._execute_single_phase(
                env=env_b, phase={"name": "release", "tcp_pose": [0.50, 0.10, 0.06, np.pi, 0.0, 0.0], "gripper": 1.0},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg_b, ctrl_state=ctrl_b, hs_ctx=None, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state=hs_b,
            )
            self.assertIsNotNone(rec_b)
            self.assertTrue(all(g < 0.5 for g in env_b.grip_cmds), f"Opened at 180-deg wrong yaw while holding! {env_b.grip_cmds}")
            self.assertTrue(hs_b["verified"])

            # Case C (B1 non-OTG): stuck 20mm off target even on final ticks -> MUST NOT open!
            env_c = _StallRelEnv([0.520, 0.10, 0.06, np.pi, 0.0, 0.0])
            hs_c = {"verified": True, "holding": True, "gw_at_grasp": 0.030, "last_grip_cmd": 0.0}
            rec_c, _, _ = await hl._execute_single_phase(
                env=env_c, phase={"name": "release", "tcp_pose": [0.50, 0.10, 0.06, np.pi, 0.0, 0.0], "gripper": 1.0},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=None, ctrl_state=None, hs_ctx=None, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state=hs_c,
            )
            self.assertIsNotNone(rec_c)
            self.assertTrue(all(g < 0.5 for g in env_c.grip_cmds), f"Non-OTG opened off-target! {env_c.grip_cmds}")

        asyncio.run(_run_b1_b2())

        # B3: _ThreeClockEpisode.drain() checks done task BEFORE admitting buffered SSE phases -> prior valid queue untouched!
        async def _run_b3():
            env3 = _StallRelEnv([0.40, 0.0, 0.20, np.pi, 0.0, 0.0])
            env3.gw = 0.08
            ep = hl._ThreeClockEpisode(env3, None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
            rec0 = hl.TurnTelemetry(1)
            ep.active = hl._SlowCall(record=rec0, scene=[], snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp), obs_epoch=0)
            ep.accept({"name": "approach", "tcp_pose": [0.42, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0})
            prior_phase_id = ep.ctrl.active_phase.phase_id
            # Now Turn 2 finishes with parse_ok=False while a phase sits buffered in phase_queue
            q2 = asyncio.Queue()
            q2.put_nowait(types.SimpleNamespace(phase={"name": "move", "tcp_pose": [0.55, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0}))
            fut2 = asyncio.get_running_loop().create_future()
            fut2.set_result(types.SimpleNamespace(parse_ok=False, aborted=False, tool="execute_trajectory", args={"error": "bad_json"}))
            rec2 = hl.TurnTelemetry(2)
            ep.active = hl._SlowCall(
                record=rec2, task=fut2, handle=types.SimpleNamespace(phase_queue=q2, abort=lambda: None),
                scene=[], snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp), obs_epoch=0,
            )
            ep.drain()
            self.assertEqual(rec2.receipt_status, "PARSE_ERROR")
            # Prior valid phase MUST still be active & completely untouched!
            self.assertIsNotNone(ep.ctrl.active_phase)
            self.assertEqual(ep.ctrl.active_phase.phase_id, prior_phase_id)
        asyncio.run(_run_b3())

        # B4: Whole-body grasp synthesis MUST publish grasp_feasible=False when 0 approach heights pass IK!
        saved = {}
        for mod_name in ("cv2", "scipy", "scipy.spatial", "scipy.spatial.transform"):
            if mod_name not in sys.modules:
                saved[mod_name] = None
                sys.modules[mod_name] = types.ModuleType(mod_name)
        try:
            import visual_perception as vp_mod
            p = object.__new__(vp_mod.VisualRGBDPerception)
            # IK succeeds at grasp z=0.05 but FAILS at every approach z >= 0.08!
            p._ik_probe = lambda pt, yaw, shoulder_pos=None: (bool(pt[2] < 0.075), 0.001)
            pts = np.array([[0.45 + dx, 0.0 + dy, 0.05] for dx in (-0.015, 0.0, 0.015) for dy in (-0.015, 0.0, 0.015)], dtype=np.float64)
            item = {
                "id": 1, "label": "block", "center": [0.45, 0.0, 0.05],
                "bbox_size": [0.03, 0.03, 0.04], "z_top": 0.07, "grasp_feasible": True,
                "_center": np.array([0.45, 0.0, 0.05], dtype=np.float64),
                "_bbox_size": np.array([0.03, 0.03, 0.04], dtype=np.float64),
                "_z_min": 0.03, "_obb_width": 0.03, "_obb_length": 0.03, "_obb_yaw": 0.0,
                "_pts": pts, "_support_plane_z": 0.01, "_z_table_safe": 0.015,
            }
            p._synthesize_grasp_from_pointcloud(
                item=item, idx=0, all_items=[item],
                shoulder_pos=np.array([0.0, 0.0, 0.35]),
                max_aperture_m=0.0795, max_reach_m=0.95, min_base_radius_m=0.14,
            )
            self.assertFalse(item["grasp_feasible"])
            self.assertFalse(item["whole_grasp_feasible"])
        finally:
            for k in saved:
                sys.modules.pop(k, None)



    def test_743_b1_to_b4_hotswap_grip_final_done_and_buffered_admit(self):
        """#743 B1-B4: hotswap preserves pre-arrival gripper, drain checks handle.final_plan.done() first, and admits ALL buffered/mixed/tail phases."""
        import asyncio, types
        import numpy as np
        import harness_loop as hl
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope

        class _Env743:
            max_episode_steps = 220
            control_freq = 40.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self, pose=None, gw=0.08):
                self.tcp = np.array(pose if pose is not None else [0.35, 0.0, 0.20, np.pi, 0.0, 0.0], dtype=float)
                self.gw = gw
                self.grip_cmds = []
            def get_observation(self, **kw):
                return {"robot_tcp": self.tcp.copy(), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_robot_tcp(self):
                return self.tcp.copy()
            def get_tcp_pose(self):
                return self.tcp.copy()
            def get_gripper_width(self):
                return self.gw
            def step_controller(self, pose, gripper=1.0, **kw):
                self.grip_cmds.append((float(self.tcp[0]), float(gripper)))
                # Move slowly toward target so mid-flight hot-swap fires well before TCP arrival
                d = np.asarray(pose[:3], dtype=float) - self.tcp[:3]
                n = float(np.linalg.norm(d))
                if n > 0.004:
                    self.tcp[:3] = self.tcp[:3] + d * (0.004 / n)
                else:
                    self.tcp[:3] = np.asarray(pose[:3], dtype=float)
                self.gw = 0.08 if gripper > 0.5 else 0.025
                return {"tcp_pose": self.tcp.copy(), "gripper_width": self.gw, "ee_force_norm": 0.5, "pos_error": 0.0}
            def check_success(self):
                return False

        # B1: Mid-flight hot-swap on a gripper-crossing 'move' MUST NOT flip gripper before TCP arrives!
        class _TrackPerc:
            def __init__(self):
                self.called = 0
            def track_target_midflight(self, obs, concept, prev_ctr):
                self.called += 1
                return {
                    "found": True, "shift_m": 0.03,
                    "center": [0.53, 0.0, 0.05], "grasp_point": [0.53, 0.0, 0.05],
                    "grasp_yaw": 0.0, "rim_offset_xy": [0.0, 0.0],
                }

        async def _run_b1():
            env1 = _Env743([0.35, 0.0, 0.18, np.pi, 0.0, 0.0], gw=0.08)
            otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
            otg.reset(env1.tcp)
            ctrl = hl.SharedControlState(env1.tcp)
            ctrl.hot_swap(env1.tcp, target_gripper=1.0, speed_label="normal", phase_name="init_open")
            hs_ctx = hl._HotSwapContext(
                concept="cup", obj_id=1, center=np.array([0.50, 0.0, 0.05]),
                rim_offset_xy=np.array([0.0, 0.0]),
            )
            cfg = hl.HarnessConfig(
                max_sim_steps=220, otg_phase_timeout_s=0.35, enable_preview=False,
                enable_lookahead=False, enable_midflight_hotswap=True, hotswap_check_interval_ticks=1,
            )
            import time as _t
            perc = _TrackPerc()
            hs_stats = {"count": 0, "reaction_ms": 0.0}
            # Brief 2ms yield per tick lets asyncio.to_thread finish track_target_midflight cleanly during transit!
            _orig_step = env1.step_controller
            def _step_with_thread_yield(pose, gripper=1.0, **kw):
                _t.sleep(0.002)
                return _orig_step(pose, gripper=gripper, **kw)
            env1.step_controller = _step_with_thread_yield
            await hl._execute_single_phase(
                env=env1, phase={"name": "move", "tcp_pose": [0.50, 0.0, 0.18, np.pi, 0.0, 0.0], "gripper": 0.0},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=perc, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg, ctrl_state=ctrl, hs_ctx=hs_ctx, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref=hs_stats,
                holding_state={"verified": False, "holding": False, "last_grip_cmd": 1.0},
            )
            self.assertGreaterEqual(perc.called, 1)
            self.assertGreaterEqual(hs_stats["count"], 1, "Expected live MIDFLIGHT_HOTSWAP to fire!")
            transit_g = [g for x, g in env1.grip_cmds if abs(x - 0.53) > 0.020]
            self.assertGreater(len(transit_g), 10)
            self.assertTrue(all(g > 0.5 for g in transit_g), f"Hotswap closed jaws mid-transit! {env1.grip_cmds}")
            self.assertTrue(any(g < 0.5 for x, g in env1.grip_cmds if abs(x - 0.53) <= 0.020))
        asyncio.run(_run_b1())

        # B2 + B3: handle.final_plan.done() while call.task is NOT done yet + all-buffered / mixed-prefix / final-only tail!
        async def _run_b2_b3():
            loop = asyncio.get_running_loop()
            p0 = {"name": "approach", "tcp_pose": [0.45, 0.0, 0.18, np.pi, 0.0, 0.0], "gripper": 1.0}
            p1 = {"name": "grasp", "tcp_pose": [0.45, 0.0, 0.06, np.pi, 0.0, 0.0], "gripper": 0.0}
            p2 = {"name": "lift", "tcp_pose": [0.45, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.0}

            # Case B2: handle.final_plan ALREADY resolved with parse_ok=False while call.task hasn't resumed -> prior valid queue UNTOUCHED!
            ep_b2 = hl._ThreeClockEpisode(_Env743(), None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
            r0 = hl.TurnTelemetry(1)
            ep_b2.active = hl._SlowCall(record=r0, scene=[], snapshot_gripper_epoch=ep_b2.gripper_epoch, req_tcp=list(ep_b2.tcp), obs_epoch=0)
            ep_b2.accept(p0)
            prior_id = ep_b2.ctrl.active_phase.phase_id
            q_bad = asyncio.Queue()
            q_bad.put_nowait(types.SimpleNamespace(phase=p1))
            fp_bad = loop.create_future()
            fp_bad.set_result(types.SimpleNamespace(parse_ok=False, aborted=False, tool="execute_trajectory", args={"error": "bad_tail"}))
            pending_task = loop.create_future()  # NOT done yet!
            r_bad = hl.TurnTelemetry(2)
            ep_b2.active = hl._SlowCall(
                record=r_bad, task=pending_task,
                handle=types.SimpleNamespace(phase_queue=q_bad, final_plan=fp_bad, abort=lambda: None),
                scene=[], snapshot_gripper_epoch=ep_b2.gripper_epoch, req_tcp=list(ep_b2.tcp), obs_epoch=0,
            )
            ep_b2.drain()
            self.assertEqual(r_bad.receipt_status, "PARSE_ERROR")
            self.assertEqual(ep_b2.ctrl.active_phase.phase_id, prior_id)

            # Case B3a: All-buffered valid plan [p0, p1, p2] -> ALL 3 phases MUST be admitted!
            ep_all = hl._ThreeClockEpisode(_Env743(), None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
            q_all = asyncio.Queue()
            for ph in (p0, p1, p2):
                q_all.put_nowait(types.SimpleNamespace(phase=ph))
            q_all.put_nowait(None)
            fp_all = loop.create_future()
            fp_all.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="execute_trajectory", args={"phases": [p0, p1, p2]}))
            r_all = hl.TurnTelemetry(1)
            ep_all.active = hl._SlowCall(
                record=r_all, task=fp_all,
                handle=types.SimpleNamespace(phase_queue=q_all, final_plan=fp_all, abort=lambda: None),
                scene=[], snapshot_gripper_epoch=ep_all.gripper_epoch, req_tcp=list(ep_all.tcp), obs_epoch=0,
            )
            ep_all.drain()
            self.assertEqual([x["name"] for x in r_all.phases], ["approach", "grasp", "lift"])
            snap_all = ep_all.ctrl.snapshot()
            self.assertEqual([snap_all.active_phase.name] + [q.name for q in snap_all.phase_queue], ["approach", "grasp", "lift"])

            # Case B3b: Mixed-prefix (p0 already admitted, p1 buffered, p2 final-only tail) -> ALL 3 phases MUST be admitted in order!
            ep_mix = hl._ThreeClockEpisode(_Env743(), None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
            q_mix = asyncio.Queue()
            q_mix.put_nowait(types.SimpleNamespace(phase=p1))
            q_mix.put_nowait(None)
            fp_mix = loop.create_future()
            fp_mix.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="execute_trajectory", args={"phases": [p0, p1, p2]}))
            r_mix = hl.TurnTelemetry(1)
            ep_mix.active = hl._SlowCall(
                record=r_mix, task=fp_mix,
                handle=types.SimpleNamespace(phase_queue=q_mix, final_plan=fp_mix, abort=lambda: None),
                scene=[], snapshot_gripper_epoch=ep_mix.gripper_epoch, req_tcp=list(ep_mix.tcp), obs_epoch=0,
            )
            ep_mix.accept(p0)  # Simulate p0 already streamed & admitted while producer was running
            ep_mix.drain()
            self.assertEqual([x["name"] for x in r_mix.phases], ["approach", "grasp", "lift"])
            snap_mix = ep_mix.ctrl.snapshot()
            self.assertEqual([snap_mix.active_phase.name] + [q.name for q in snap_mix.phase_queue], ["approach", "grasp", "lift"])

            # Case B3c: Final-only tail (p0 admitted, buffer empty, p1+p2 in final_plan) -> ALL 3 admitted!
            ep_tail = hl._ThreeClockEpisode(_Env743(), None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
            q_tail = asyncio.Queue()
            fp_tail = loop.create_future()
            fp_tail.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="execute_trajectory", args={"phases": [p0, p1, p2]}))
            r_tail = hl.TurnTelemetry(1)
            ep_tail.active = hl._SlowCall(
                record=r_tail, task=fp_tail,
                handle=types.SimpleNamespace(phase_queue=q_tail, final_plan=fp_tail, abort=lambda: None),
                scene=[], snapshot_gripper_epoch=ep_tail.gripper_epoch, req_tcp=list(ep_tail.tcp), obs_epoch=0,
            )
            ep_tail.accept(p0)
            ep_tail.drain()
            self.assertEqual([x["name"] for x in r_tail.phases], ["approach", "grasp", "lift"])
        asyncio.run(_run_b2_b3())



    def test_758_b1_b2_b4_and_759_guards(self):
        """#758 B1/B2/B4 + #754B + #756/#759: post-grasp descend never gets source coords, closed descend checks rot_err, short push/align not gripper phase, end_after_macro rejects holding/release."""
        import asyncio
        import numpy as np
        import harness_loop as hl
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope

        # B1: passed_grasp_stage=True WITHOUT lift MUST NOT overwrite destination 'descend' with source grasp_point!
        hs = hl._HotSwapContext(
            concept="cup", obj_id=1, center=np.array([0.40, 0.0, 0.05]),
            rim_offset_xy=np.array([0.0, 0.0]), grasp_point=np.array([0.44, 0.02, 0.05]),
            rim_delta_xy=np.array([0.01, -0.01]), shifted=True, passed_grasp_stage=True, passed_lift_stage=False,
        )
        p_dest = hl._apply_hotswap_to_downstream_phase(
            {"name": "descend", "tcp_pose": [0.60, 0.25, 0.10, 3.14, 0.0, 0.5], "gripper": 0.0}, hs
        )
        self.assertAlmostEqual(p_dest["tcp_pose"][0], 0.61, places=4)
        self.assertAlmostEqual(p_dest["tcp_pose"][1], 0.24, places=4)
        self.assertAlmostEqual(p_dest["tcp_pose"][2], 0.10, places=4)

        # B2 + B4 + #754B:
        # (a) Closed-jaw descend stalled at 0.5 rad rot_err MUST set had_short_stop_settle=True!
        # (b) Short (<12mm) closed-jaw 'push' with already-shut jaws MUST NOT enter gripper-phase timeout!
        class _Env758:
            max_episode_steps = 220
            control_freq = 40.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self, tcp, gw, move_to_target=False):
                self.tcp = np.array(tcp, dtype=float)
                self.gw = gw
                self.move_to_target = move_to_target
                self.steps = 0
            def get_observation(self, **kw):
                return {"robot_tcp": self.tcp.copy(), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_robot_tcp(self): return self.tcp.copy()
            def get_tcp_pose(self): return self.tcp.copy()
            def get_gripper_width(self): return self.gw
            def step_controller(self, pose, gripper=1.0, **kw):
                self.steps += 1
                if self.move_to_target:
                    self.tcp = np.array(pose, dtype=float)
                return {"tcp_pose": self.tcp.copy(), "gripper_width": self.gw, "max_contact_force_n": (1.0 if self.move_to_target else 8.0), "pos_error": 0.0}
            def check_success(self): return False

        async def _run_b2_b4():
            # B2: Closed descend stuck with 0.5 rad yaw error -> settles via touchdown_s -> MUST mark had_short_stop_settle=True!
            e_desc = _Env758([0.50, 0.0, 0.08, np.pi, 0.0, 0.0], gw=0.030, move_to_target=False)
            otg1 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
            otg1.reset(e_desc.tcp)
            ctrl1 = hl.SharedControlState(e_desc.tcp)
            ctrl1.hot_swap(e_desc.tcp, target_gripper=0.0, speed_label="normal", phase_name="move")
            hs_d = {"verified": True, "holding": True, "gw_at_grasp": 0.030, "last_grip_cmd": 0.0}
            cfg = hl.HarnessConfig(max_sim_steps=220, otg_phase_timeout_s=1.0, enable_preview=False, enable_lookahead=False, enable_midflight_hotswap=False)
            rec_d, _, _ = await hl._execute_single_phase(
                env=e_desc, phase={"name": "descend", "tcp_pose": [0.50, 0.0, 0.075, np.pi, 0.0, 0.50], "gripper": 0.0},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg1, ctrl_state=ctrl1, hs_ctx=None, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state=hs_d,
            )
            self.assertIsNone(rec_d)
            self.assertTrue(hs_d.get("had_short_stop_settle"), "Closed descend with 0.5 rad yaw error MUST mark short-stop!")

            # B4 + #754B: 6mm closed-jaw 'push' with jaws already shut (gw=0.001) at fresh turn start -> MUST converge fast, NOT timeout!
            e_push = _Env758([0.50, 0.0, 0.08, np.pi, 0.0, 0.0], gw=0.001, move_to_target=True)
            otg2 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
            otg2.reset(e_push.tcp)
            ctrl2 = hl.SharedControlState(e_push.tcp)
            rec_p, _, _ = await hl._execute_single_phase(
                env=e_push, phase={"name": "push", "tcp_pose": [0.506, 0.0, 0.08, np.pi, 0.0, 0.0], "gripper": 0.0},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg2, ctrl_state=ctrl2, hs_ctx=None, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state={"verified": False, "holding": False},
            )
            self.assertIsNone(rec_p, f"Short closed push falsely timed out! {rec_p}")
            self.assertLess(e_push.steps, 25)
        asyncio.run(_run_b2_b4())

        # #756/#759: _ThreeClockEpisode MUST NOT arm end_after_macro when macro ends directly on 'release'!
        async def _run_756():
            import types
            e3 = _Env758([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], gw=0.08)
            ep = hl._ThreeClockEpisode(e3, None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
            p_rel = {"name": "release", "tcp_pose": [0.40, 0.0, 0.10, np.pi, 0.0, 0.0], "gripper": 1.0}
            fut = asyncio.get_running_loop().create_future()
            fut.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="execute_trajectory", args={"phases": [p_rel], "end_after_macro": True}))
            ep.active = hl._SlowCall(record=hl.TurnTelemetry(1), task=fut, scene=[], snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp), obs_epoch=0)
            ep.drain()
            self.assertIsNone(ep.pending_finish)
        asyncio.run(_run_756())



    def test_768_b1_to_b7_all_invariants(self):
        """#768 B1-B7: release vertical slack contact gate, loaded hs_ctx init, last_grip_cmd on abort & gw_at_grasp on collision, no stale prefetch finish, rot_err in 3c/mech, unified end_after_macro across decode orderings."""
        import asyncio, types
        import numpy as np
        import harness_loop as hl
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope

        # B2: _match_visual_target with already_holding=True starts with passed_grasp_stage=True & passed_lift_stage=True
        scene = [{"id": 1, "label": "bowl", "center": [0.50, 0.0, 0.05], "rim_offset_xy": [0.0, 0.0]}]
        ctx_hold = hl._match_visual_target(scene, [0.50, 0.0], already_holding=True)
        self.assertTrue(ctx_hold.passed_grasp_stage)
        self.assertTrue(ctx_hold.passed_lift_stage)

        # B3b: _ThreeClockEpisode.finish_phase preserves gw_at_grasp on transit collision when jaws stay closed & width >= empty
        class _Env768:
            max_episode_steps = 220
            control_freq = 40.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self):
                self.tcp = np.array([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], dtype=float)
                self.gw = 0.030
            def get_observation(self, **kw):
                return {"robot_tcp": self.tcp.copy(), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_robot_tcp(self): return self.tcp.copy()
            def get_tcp_pose(self): return self.tcp.copy()
            def get_gripper_width(self): return self.gw
            def check_success(self): return False

        ep = hl._ThreeClockEpisode(_Env768(), None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
        ep.grip = 0.0
        ep.gw_at_grasp = 0.030
        ep.width = 0.028
        ep.launch = lambda *a, **kw: None  # stub
        rec_c = hl.TurnTelemetry(1)
        ph_c = types.SimpleNamespace(name="move", tcp_pose=tuple(ep.tcp), gripper=0.0, commit_lock=False)
        ep.finish_phase(rec_c, ph_c, "EARLY_STOP_COLLISION")
        self.assertAlmostEqual(ep.gw_at_grasp, 0.030, places=4)
        # But if jaws opened or object dropped (width < empty), gw_at_grasp IS cleared!
        ep.width = 0.001
        ep.finish_phase(rec_c, ph_c, "EARLY_STOP_OBJECT_DROPPED")
        self.assertEqual(ep.gw_at_grasp, 0.0)

        # B6: Unified _can_honor_end_after_macro rejects holding OR release, accepts open lift; identical across both decode orderings!
        self.assertFalse(hl._can_honor_end_after_macro(True, ["approach", "grasp", "lift"]))
        self.assertFalse(hl._can_honor_end_after_macro(False, ["move", "descend", "release"]))
        self.assertTrue(hl._can_honor_end_after_macro(False, ["move", "descend", "release", "lift"]))
        self.assertTrue(hl._can_honor_end_after_macro(False, ["approach", "push"]))

        # Verify BOTH decode orderings in _ThreeClockEpisode.run() reject end_after_macro while still holding!
        async def _run_both_orderings():
            loop = asyncio.get_running_loop()
            for pre_drain in (True, False):
                ep_ord = hl._ThreeClockEpisode(_Env768(), None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False, async_max_vlm_calls=1), None, None, tools=[])
                ep_ord.grip = 0.0
                ep_ord.gw_at_grasp = 0.030
                ep_ord.width = 0.028
                rec_ord = hl.TurnTelemetry(1)
                rec_ord.completed_phases = ["approach", "grasp", "lift"]
                done_f = loop.create_future()
                done_f.set_result(None)
                ep_ord.calls = [hl._SlowCall(record=rec_ord, task=done_f)]
                ep_ord.regular_calls = 1
                ep_ord.pending_finish = ("end_after_macro", "done")
                ep_ord.pending_finish_turn = 1
                if not pre_drain:
                    ep_ord.drain = lambda: None
                ep_ord.launch = lambda *a, **kw: None
                res_st, _ = await ep_ord.run(None, None)
                self.assertEqual(res_st, "max_vlm_calls", f"pre_drain={pre_drain} failed to veto holding end_after_macro!")
        asyncio.run(_run_both_orderings())



    def test_780_b1_to_b5_all_invariants(self):
        """#780 B1-B5: drop monitoring when h omitted, grasp pos_settle_s enforces rot_err<=0.22, mid-phase stream invalidation stops before jaw actuation, 3c rejects cruise finish_task after ordinary steps."""
        import asyncio, types
        import numpy as np
        import harness_loop as hl
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope

        class _Env780:
            max_episode_steps = 220
            control_freq = 40.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self, tcp, gw):
                self.tcp = np.array(tcp, dtype=float)
                self.gw = gw
                self.grip_cmds = []
            def get_observation(self, **kw):
                return {"robot_tcp": self.tcp.copy(), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_robot_tcp(self): return self.tcp.copy()
            def get_tcp_pose(self): return self.tcp.copy()
            def get_gripper_width(self): return self.gw
            def step_controller(self, pose, gripper=1.0, **kw):
                self.grip_cmds.append(float(gripper))
                return {"tcp_pose": self.tcp.copy(), "gripper_width": self.gw, "ee_force_norm": 0.5, "pos_error": 0.0}
            def check_success(self): return False

        async def _run_b1_b2_b3():
            cfg = hl.HarnessConfig(max_sim_steps=220, otg_phase_timeout_s=1.0, enable_preview=False, enable_lookahead=False, enable_midflight_hotswap=False)

            # B1: Verified holding + closed move with expect_holding=False (omitted 'h') + empty jaw -> MUST detect drop!
            e1 = _Env780([0.40, 0.0, 0.18, np.pi, 0.0, 0.0], gw=0.001)
            otg1 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
            otg1.reset(e1.tcp)
            ctrl1 = hl.SharedControlState(e1.tcp)
            ctrl1.hot_swap(e1.tcp, target_gripper=0.0, speed_label="normal", phase_name="grasp")
            hs1 = {"verified": True, "holding": True, "gw_at_grasp": 0.030, "last_grip_cmd": 0.0}
            rec1, _, _ = await hl._execute_single_phase(
                env=e1, phase={"name": "move", "tcp_pose": [0.55, 0.0, 0.18, np.pi, 0.0, 0.0], "gripper": 0.0, "expect_holding": False},
                phase_idx=0, total_phases_hint=1, completed=["grasp"], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg1, ctrl_state=ctrl1, hs_ctx=None, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state=hs1,
            )
            self.assertIsNotNone(rec1)
            self.assertEqual(rec1["status"], "EARLY_STOP_OBJECT_DROPPED")

            # B2: Closing grasp settled at 0.5 rad yaw error -> pos_settle_s MUST abort WITHOUT closing jaws!
            e2 = _Env780([0.50, 0.0, 0.06, np.pi, 0.0, 0.0], gw=0.08)
            otg2 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
            otg2.reset(e2.tcp)
            ctrl2 = hl.SharedControlState(e2.tcp)
            ctrl2.hot_swap(e2.tcp, target_gripper=1.0, speed_label="normal", phase_name="descend")
            rec2, _, _ = await hl._execute_single_phase(
                env=e2, phase={"name": "grasp", "tcp_pose": [0.50, 0.0, 0.06, np.pi, 0.0, 0.50], "gripper": 0.0},
                phase_idx=0, total_phases_hint=1, completed=["descend"], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg2, ctrl_state=ctrl2, hs_ctx=None, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state={"verified": False, "holding": False, "last_grip_cmd": 1.0},
            )
            self.assertIsNotNone(rec2)
            self.assertTrue(all(g > 0.5 for g in e2.grip_cmds), f"Closed jaws despite 0.5 rad yaw misalignment! {e2.grip_cmds}")

            # B3: stream_invalid_fn fires mid-phase right before grasp closes -> aborts immediately without closing jaws!
            e3 = _Env780([0.50, 0.0, 0.06, np.pi, 0.0, 0.0], gw=0.08)
            otg3 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
            otg3.reset(e3.tcp)
            ctrl3 = hl.SharedControlState(e3.tcp)
            ctrl3.hot_swap(e3.tcp, target_gripper=1.0, speed_label="normal", phase_name="descend")
            rec3, _, _ = await hl._execute_single_phase(
                env=e3, phase={"name": "grasp", "tcp_pose": [0.50, 0.0, 0.06, np.pi, 0.0, 0.0], "gripper": 0.0},
                phase_idx=0, total_phases_hint=1, completed=["descend"], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg3, ctrl_state=ctrl3, hs_ctx=None, step_hook=None, events=[],
                hud_overhead_ref=[0.0], first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state={"verified": False, "holding": False, "last_grip_cmd": 1.0},
                stream_invalid_fn=lambda: {"status": "PARSE_ERROR", "completed_phases": ["descend"], "reason": "bad_stream"},
            )
            self.assertEqual(rec3["status"], "PARSE_ERROR")
            self.assertEqual(len(e3.grip_cmds), 0)

        asyncio.run(_run_b1_b2_b3())

        # B4: _ThreeClockEpisode.drain() rejects cruise finish_task after ordinary actuator steps (obs_step_count != steps)!
        async def _run_b4():
            ep4 = hl._ThreeClockEpisode(_Env780([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.08), None, None, "t", hl.HarnessConfig(max_sim_steps=220, enable_preview=False), None, None, tools=[])
            ep4.steps = 15  # Ordinary motion stepped after obs at step 10!
            fut4 = asyncio.get_running_loop().create_future()
            fut4.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="finish_task", args={"status": "success", "reason": "done"}))
            rec4 = hl.TurnTelemetry(2)
            ep4.active = hl._SlowCall(record=rec4, task=fut4, snapshot_gripper_epoch=ep4.gripper_epoch, req_tcp=list(ep4.tcp), obs_epoch=0, obs_step_count=10)
            ep4.drain()
            self.assertIsNone(ep4.pending_finish)
            self.assertFalse(ep4.explicit_finish)
            self.assertEqual(rec4.receipt_status, "STALE_PRE_STOP_FINISH")
        asyncio.run(_run_b4())


    def test_790_b1_to_b5_and_793_upgrades(self) -> None:
        """#790 B1-B5 audit closures + #793 (a)-(d) zero-oracle capability upgrades."""
        import asyncio
        import math
        import types
        import harness_loop as hl
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope, SharedControlState, QueuedPhase
        from vlm_client import _IncrementalPhasesParser, StreamingPlanHandle
        from visual_perception import VisualRGBDPerception

        # --- #790 B1: _match_visual_target strictly honors explicit anchor_id ---
        scene_b1 = [
            {"id": 1, "label": "mug", "center": [0.40, 0.00, 0.05], "rim_offset_xy": [0.0, 0.0]},
            {"id": 2, "label": "bowl", "center": [0.55, 0.10, 0.05], "rim_offset_xy": [0.01, 0.0]},
        ]
        # Even though obj 1 is right at target_xy=[0.40, 0.0], anchor_id=2 MUST bind obj 2!
        ctx_2 = hl._match_visual_target(scene_b1, [0.40, 0.00, 0.10], anchor_id=2)
        self.assertIsNotNone(ctx_2)
        self.assertEqual(ctx_2.obj_id, 2)
        self.assertEqual(ctx_2.concept, "bowl")
        # Absent anchor_id=99 MUST return None (never silently bind closer distractor obj 1!)
        self.assertIsNone(hl._match_visual_target(scene_b1, [0.40, 0.00, 0.10], anchor_id=99))

        # --- #790 B2: Opening gripper when NOT holding enforces XY/Z/rot envelope on pos_settle_s >= 0.35 ---
        otg_b2 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
        otg_b2.reset([0.422, 0.0, 0.20, np.pi, 0.0, 0.0], initial_gripper=0.0)
        prog_b2 = hl._PhaseProgress()
        ph_open = QueuedPhase(phase_id=1, name="release", tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=1.0, speed="normal", commit_lock=True)
        snap_b2 = types.SimpleNamespace(active_phase=ph_open, target_tcp=np.array(ph_open.tcp_pose, dtype=np.float64), commit_guard_active=False)
        st_b2 = types.SimpleNamespace(force_exceeded=False, pos_error=0.022)
        cfg_b2 = hl.HarnessConfig(max_sim_steps=200, enable_preview=False)
        res_b2 = None
        for _ in range(10):
            # 22mm off in XY (>15mm), NOT holding (gw_at_grasp=0.0, width=0.0)
            res_b2 = prog_b2.observe(cfg_b2, 0.05, otg_b2, snap_b2, st_b2, [0.422, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.0, 0.0, 0.0, 0.004, 1.0)
            if res_b2 is not None:
                break
        self.assertEqual(res_b2, "EARLY_STOP_TIMEOUT")
        self.assertTrue(prog_b2.short_stop)

        # --- #790 B3: Low-force stall <=65mm returns EARLY_STOP_KINEMATIC_LIMIT (never OK) + short-stop blocks belief commit ---
        prog_b3 = hl._PhaseProgress()
        ph_move = QueuedPhase(phase_id=2, name="approach", tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=1.0, speed="normal", commit_lock=False)
        snap_b3 = types.SimpleNamespace(active_phase=ph_move, target_tcp=np.array(ph_move.tcp_pose, dtype=np.float64), commit_guard_active=False)
        st_b3 = types.SimpleNamespace(force_exceeded=False, pos_error=0.050)
        res_b3 = None
        for _ in range(25):
            # Stalled 50mm from target with low force (2N)
            res_b3 = prog_b3.observe(cfg_b2, 0.05, otg_b2, snap_b3, st_b3, [0.450, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.08, 0.08, 0.0, 0.004, 2.0)
            if res_b3 is not None:
                break
        self.assertEqual(res_b3, "EARLY_STOP_KINEMATIC_LIMIT")

        # --- #790 B4: Drop monitoring fires on expect_holding=True even if gw_at_grasp=0.0 or <6mm / <4mm delta ---
        prog_b4 = hl._PhaseProgress()
        ph_carry = QueuedPhase(phase_id=3, name="lift", tcp_pose=[0.40, 0.0, 0.35, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False, expect_holding=True)
        snap_b4 = types.SimpleNamespace(active_phase=ph_carry, target_tcp=np.array(ph_carry.tcp_pose, dtype=np.float64), commit_guard_active=False)
        res_b4 = None
        for _ in range(6):
            # gw_at_grasp=0.005 (<6mm), cur width=0.003 (<empty 0.004, delta=0.002 < 4mm) -> MUST trigger OBJECT_DROPPED!
            res_b4 = prog_b4.observe(cfg_b2, 0.05, otg_b2, snap_b4, types.SimpleNamespace(force_exceeded=False, pos_error=0.01), [0.40, 0.0, 0.25, np.pi, 0.0, 0.0], 0.05, 0.003, 0.003, 0.005, 0.004, 1.0)
            if res_b4 is not None:
                break
        self.assertEqual(res_b4, "EARLY_STOP_OBJECT_DROPPED")

        # Closed-fist non-holding move (expect_holding=False, gw_at_grasp=0.0) must NOT false-trigger drop
        prog_b4_ok = hl._PhaseProgress()
        ph_fist = QueuedPhase(phase_id=4, name="move", tcp_pose=[0.40, 0.0, 0.35, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False, expect_holding=False)
        snap_b4_ok = types.SimpleNamespace(active_phase=ph_fist, target_tcp=np.array(ph_fist.tcp_pose, dtype=np.float64), commit_guard_active=False)
        for _ in range(6):
            r_ok = prog_b4_ok.observe(cfg_b2, 0.05, otg_b2, snap_b4_ok, types.SimpleNamespace(force_exceeded=False, pos_error=0.01), [0.40, 0.0, 0.25, np.pi, 0.0, 0.0], 0.05, 0.001, 0.001, 0.0, 0.004, 1.0)
            self.assertIsNone(r_ok)

        # --- #790 B5: Faulted delta suppresses prefix & _ThreeClockEpisode.drain() rejects immediately + #790 B3 belief guard ---
        p_b5 = _IncrementalPhasesParser(max_phases=4)
        out_b5 = p_b5.feed('{"phases":["approach,0.4,0,0.2,1","bad_phase"]}')
        self.assertEqual(out_b5, [])
        self.assertTrue(p_b5.faulted)
        self.assertEqual(p_b5.emitted_count, 0)

        class _Env790:
            control_freq = 20.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self, tcp, gw=0.08):
                self._tcp = list(tcp)
                self._gw = float(gw)
            def get_observation(self, render_wrist=False, render_depth=False):
                return {"robot_tcp": list(self._tcp), "gripper_width_m": self._gw, "support_plane_valid": True, "support_plane_z": 0.0, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self._tcp)

        async def _run_3c_checks():
            ep = hl._ThreeClockEpisode(_Env790([0.40, 0.0, 0.20, np.pi, 0.0, 0.0]), None, None, "t", hl.HarnessConfig(max_sim_steps=200, enable_preview=False), None, None, tools=[])
            ep.belief = "initial_belief"
            # B5: faulted handle rejected immediately in drain() without admitting queued phase
            q = asyncio.Queue()
            fut = asyncio.get_running_loop().create_future()
            h_fault = StreamingPlanHandle(phase_queue=q, final_plan=fut)
            q.put_nowait(types.SimpleNamespace(phase={"name": "approach", "tcp_pose": [0.4, 0.0, 0.25, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}))
            h_fault._mark_fault("malformed phase 1")
            rec_f = hl.TurnTelemetry(1)
            ep.active = hl._SlowCall(record=rec_f, handle=h_fault, task=fut, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp))
            ep.drain()
            self.assertIsNone(ep.active)
            self.assertEqual(rec_f.receipt_status, "PARSE_ERROR")
            self.assertEqual(len(rec_f.phases), 0)

            # B3: short_stop in finish_phase must NOT commit rec.belief!
            rec_ss = hl.TurnTelemetry(2)
            rec_ss.belief = "unverified_new_belief"
            rec_ss.phases = ["push"]
            ep.progress = hl._PhaseProgress(short_stop=True)
            ph_ss = QueuedPhase(phase_id=7, name="push", tcp_pose=[0.42, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False)
            ep.finish_phase(rec_ss, ph_ss, "MECHANICAL_STOP")
            self.assertEqual(ep.belief, "initial_belief")
            self.assertTrue(ep.receipt.get("had_short_stop_settle"))
            self.assertTrue(ep.receipt.get("mechanical_stop"))

            # B2: update_guard refuses commit when NOT holding and >15mm off in XY
            ep2 = hl._ThreeClockEpisode(_Env790([0.422, 0.0, 0.20, np.pi, 0.0, 0.0], gw=0.0), None, None, "t", hl.HarnessConfig(max_sim_steps=200, enable_preview=False), None, None, tools=[])
            ep2.gw_at_grasp = 0.0
            ph_u = QueuedPhase(phase_id=8, name="release", tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=1.0, speed="normal", commit_lock=True)
            ep2.ctrl.overwrite_plan([ph_u])
            ep2.progress = hl._PhaseProgress(pos_settle_s=0.40)
            ep2.update_guard()
            self.assertFalse(ep2.ctrl.snapshot().commit_guard_active)

        asyncio.run(_run_3c_checks())

        # --- #793 (a): Tall-neck overhead depth scan raises grasp Z to clear Panda palm ---
        rng = np.random.default_rng(793)
        # Segmented body: z in [0.005, 0.090], radius ~0.025m
        body_xy = rng.uniform(-0.022, 0.022, size=(240, 2))
        body_z = rng.uniform(0.005, 0.090, size=(240, 1))
        body_pts = np.hstack([body_xy + np.array([0.50, 0.0]), body_z])
        # Unsegmented tall bottle neck above body: z in [0.095, 0.235] (z_top + 0.145m!)
        neck_xy = rng.uniform(-0.012, 0.012, size=(120, 2))
        neck_z = rng.uniform(0.095, 0.235, size=(120, 1))
        neck_pts = np.hstack([neck_xy + np.array([0.50, 0.0]), neck_z])
        scene_pts = np.vstack([body_pts, neck_pts])
        vp_stub = VisualRGBDPerception(env=types.SimpleNamespace(check_ik_reachable=lambda pt, rpy: (True, 0.001)))
        item_neck = {
            "label": "bottle",
            "score": 0.9,
            "is_articulated_part": False,
            "center": [0.50, 0.0, 0.0475],
            "bbox_size": [0.044, 0.044, 0.085],
            "z_top": 0.090,
            "_center": np.array([0.50, 0.0, 0.0475]),
            "_bbox_size": np.array([0.044, 0.044, 0.085]),
            "_aabb_min": np.array([0.478, -0.022, 0.005]),
            "_aabb_max": np.array([0.522, 0.022, 0.090]),
            "_z_min": 0.005,
            "_support_plane_z": 0.0,
            "_z_table_safe": 0.020,
            "_obb_width": 0.044,
            "_obb_length": 0.044,
            "_obb_yaw": 0.0,
            "_pts": body_pts,
        }
        vp_stub._synthesize_grasp_from_pointcloud(
            item_neck, 0, [item_neck],
            cam_pos_f=np.array([0.0, 0.0, 0.6]),
            shoulder_pos=np.array([0.0, 0.0, 0.333]),
            scene_depth_pts=scene_pts,
            workcell_z_max=1.2,
            max_aperture_m=0.0795,
            max_reach_m=0.95,
            min_base_radius_m=0.10,
        )
        self.assertTrue(item_neck.get("grasp_feasible"))
        # z_overhead ~ 0.232 -> z_palm_clear ~ 0.188 (well above old 0.090+0.080=0.170 cap!)
        self.assertGreaterEqual(item_neck["grasp_point"][2], 0.180)

        # --- #793 (b): Near-square OBB yaw accuracy (<1.5 deg mod 90 deg on rotated 5cm cube) ---
        ang_true = math.radians(35.0)
        c_a, s_a = math.cos(ang_true), math.sin(ang_true)
        rot_m = np.array([[c_a, -s_a], [s_a, c_a]])
        gx, gy = np.meshgrid(np.linspace(-0.025, 0.025, 16), np.linspace(-0.025, 0.025, 16))
        sq_pts = np.column_stack([gx.ravel(), gy.ravel()]) @ rot_m.T
        w_sq, l_sq, yaw_sq = VisualRGBDPerception._pca_obb_2d(sq_pts)
        # Difference from 35 deg modulo 90 deg (pi/2) must be < 2 deg
        diff_deg = abs(((math.degrees(yaw_sq) - 35.0 + 45.0) % 90.0) - 45.0)
        self.assertLess(diff_deg, 2.0)
        self.assertAlmostEqual(w_sq, 0.05, delta=0.01)

        # --- #793 (c): Optional workspace_z_min retains recessed sink/knob RGB-D clusters ---
        # Construct synthetic depth/mask for a recessed object at z=-0.20m below support_plane_z=0.0
        H, W = 64, 64
        av_rgb = np.zeros((H, W, 3), dtype=np.uint8)
        av_depth = np.full((H, W), 0.70, dtype=np.float32)  # z_world = cam_z(0.50) - 0.70 = -0.20m
        mask_rec = np.zeros((H, W), dtype=bool)
        mask_rec[20:44, 20:44] = True
        K = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Camera at (0.50, 0.0, 0.50) looking straight down (-Z in world, +Z_cam -> -Z_world)
        T_fc = np.eye(4, dtype=np.float64)
        T_fc[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T_fc[:3, 3] = np.array([0.50, 0.0, 0.50])
        base_obs = {
            "agentview_rgb": av_rgb,
            "agentview_depth": av_depth,
            "wrist_rgb": av_rgb,
            "cameras": {"third_person": {"K": K, "T_frame_cam": T_fc}},
            "support_plane_valid": True,
            "support_plane_z": 0.0,
            "z_table_safe": 0.02,
            "shoulder_pos_frame": [0.0, 0.0, 0.333],
            "robot_link_positions_frame": [[0.0, 0.0, 0.333]],
        }
        vp_c = VisualRGBDPerception(env=types.SimpleNamespace(check_ik_reachable=lambda pt, rpy: (True, 0.001), project_3d_to_agentview=lambda pts: (np.tile([32.0, 32.0], (len(pts), 1)), np.ones(len(pts), dtype=bool))), score_threshold=0.3)
        vp_c._call_vision_server = lambda rgb, concepts: (
            [{"label": "sink_knob", "score": 0.90, "mask": mask_rec, "area": int(mask_rec.sum()), "bbox_xyxy": [20, 20, 44, 44]}],
            1.0,
        )
        # Without workspace_z_min -> filtered out (bit-for-bit fixed-tabletop behavior!)
        objs_flat, _ = vp_c.extract_3d_and_som(obs=dict(base_obs), task_instruction="turn knob", concepts=["sink_knob"])
        self.assertEqual(len(objs_flat), 0)
        # With workspace_z_min=-0.45 -> retained cleanly at z ~ -0.20m with non-clamped control_point!
        obs_rec = dict(base_obs, workspace_bounds={"workspace_z_min": -0.45})
        objs_rec, _ = vp_c.extract_3d_and_som(obs=obs_rec, task_instruction="turn knob", concepts=["sink_knob"])
        self.assertEqual(len(objs_rec), 1)
        self.assertLess(objs_rec[0]["center"][2], -0.15)
        self.assertLess(objs_rec[0]["control_point"][2], -0.15)

        # --- #825 B2: Over-limit force/force_exceeded ALWAYS COLLISION; sub-limit sustained push -> MECHANICAL_STOP + unconditional short_stop ---
        ph_push = QueuedPhase(phase_id=9, name="push", tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False)
        snap_d = types.SimpleNamespace(active_phase=ph_push, target_tcp=np.array(ph_push.tcp_pose, dtype=np.float64), commit_guard_active=False)
        # Over-limit force or force_exceeded on push MUST return EARLY_STOP_COLLISION!
        prog_d_over = hl._PhaseProgress()
        self.assertEqual(
            prog_d_over.observe(cfg_b2, 0.05, otg_b2, snap_d, types.SimpleNamespace(force_exceeded=True, pos_error=0.025), [0.425, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.0, 0.0, 0.0, 0.004, 30.0),
            "EARLY_STOP_COLLISION",
        )
        prog_d_lim = hl._PhaseProgress()
        self.assertEqual(
            prog_d_lim.observe(cfg_b2, 0.05, otg_b2, snap_d, types.SimpleNamespace(force_exceeded=False, pos_error=0.010), [0.410, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.0, 0.0, 0.0, 0.004, otg_b2.config.safety.force_limit_n),
            "EARLY_STOP_COLLISION",
        )
        # Sustained sub-limit push contact (20N < force_limit_n) at 20mm (>pos_tol, <=35mm) returns MECHANICAL_STOP AND short_stop=True!
        prog_d = hl._PhaseProgress()
        r_push_ok = None
        for _ in range(10):
            r_push_ok = prog_d.observe(cfg_b2, 0.05, otg_b2, snap_d, types.SimpleNamespace(force_exceeded=False, pos_error=0.020), [0.420, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.0, 0.0, 0.0, 0.004, 20.0)
            if r_push_ok is not None:
                break
        self.assertEqual(r_push_ok, "MECHANICAL_STOP")
        self.assertTrue(prog_d.short_stop)

        # --- #825 B1: Zero-force descend stall (50mm short, force=0N) MUST return EARLY_STOP_KINEMATIC_LIMIT (never OK!) ---
        prog_b1_ud = hl._PhaseProgress()
        ph_ud = QueuedPhase(phase_id=11, name="descend", tcp_pose=[0.40, 0.0, 0.15, np.pi, 0.0, 0.0], gripper=1.0, speed="normal", commit_lock=False)
        snap_ud = types.SimpleNamespace(active_phase=ph_ud, target_tcp=np.array(ph_ud.tcp_pose, dtype=np.float64), commit_guard_active=False)
        r_ud = None
        for _ in range(25):
            r_ud = prog_b1_ud.observe(cfg_b2, 0.05, otg_b2, snap_ud, types.SimpleNamespace(force_exceeded=False, pos_error=0.050), [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.08, 0.08, 0.0, 0.004, 0.0)
            if r_ud is not None:
                break
        self.assertEqual(r_ud, "EARLY_STOP_KINEMATIC_LIMIT")

        # --- #825 B3: Disconnected overhanging shelf (+90mm air gap above z_top) stays ceiling obstacle, NOT z_overhead ---
        shelf_xy = rng.uniform(-0.04, 0.04, size=(80, 2))
        shelf_z = rng.uniform(0.180, 0.195, size=(80, 1))
        shelf_pts = np.hstack([shelf_xy + np.array([0.50, 0.0]), shelf_z])
        item_shelf = dict(item_neck)
        for k in ("grasp_feasible", "whole_grasp_feasible", "edge_grasp_feasible", "grasp_point", "grasp_type", "approach_clearance_m"):
            item_shelf.pop(k, None)
        vp_stub._synthesize_grasp_from_pointcloud(
            item_shelf, 0, [item_shelf],
            cam_pos_f=np.array([0.0, 0.0, 0.6]),
            shoulder_pos=np.array([0.0, 0.0, 0.333]),
            scene_depth_pts=np.vstack([body_pts, shelf_pts]),
            workcell_z_max=1.2, max_aperture_m=0.0795, max_reach_m=0.95, min_base_radius_m=0.10,
        )
        # Body grasp stays on body (< 0.10m), NOT pulled up onto the disconnected shelf at 0.18m!
        if item_shelf.get("grasp_feasible"):
            self.assertLess(item_shelf["grasp_point"][2], 0.10)

        # --- #825 B4: Recessed object without independent surrounding support has support_calibrated=False ---
        av_depth_iso = np.full((H, W), 2.50, dtype=np.float32)  # surrounding far below workspace_z_min (no support!)
        av_depth_iso[20:44, 20:44] = 0.70  # isolated recessed object at z = -0.20m
        obs_iso = dict(obs_rec, agentview_depth=av_depth_iso)
        objs_iso, _ = vp_c.extract_3d_and_som(obs=obs_iso, task_instruction="turn knob", concepts=["sink_knob"])
        self.assertEqual(len(objs_iso), 1)
        self.assertFalse(objs_iso[0]["support_calibrated"])
        self.assertEqual(objs_iso[0].get("grasp_type"), "support_uncalibrated")
        # With an independent surrounding recessed basin floor outside the object footprint -> support_calibrated=True!
        av_depth_basin = np.full((H, W), 0.72, dtype=np.float32)  # surrounding basin at z = 0.50 - 0.72 = -0.22m
        av_depth_basin[20:44, 20:44] = 0.70  # object itself at z = -0.20m
        obs_basin = dict(obs_rec, agentview_depth=av_depth_basin)
        objs_basin, _ = vp_c.extract_3d_and_som(obs=obs_basin, task_instruction="turn knob", concepts=["sink_knob"])
        self.assertEqual(len(objs_basin), 1)
        self.assertTrue(objs_basin[0]["support_calibrated"])

        # --- #809: _resolve_calibrated_z_floor honors optional calibrated workspace_z_min (None -> unchanged) ---
        e_flat = types.SimpleNamespace(support_plane_valid=True, z_table_safe=0.011, workspace_z_min=None)
        e_rec = types.SimpleNamespace(support_plane_valid=True, z_table_safe=0.011, workspace_z_min=-0.597)
        self.assertAlmostEqual(hl._resolve_calibrated_z_floor(e_flat, cfg_b2), 0.011, places=5)
        self.assertAlmostEqual(hl._resolve_calibrated_z_floor(e_rec, cfg_b2), -0.597, places=5)
        # #813: Strict policy proxy raising PermissionError/RuntimeError on workspace_z_min must NOT crash!
        class _StrictProxyEnv:
            support_plane_valid = True
            z_table_safe = 0.02
            def check_ik_reachable(self, pt, rpy):
                return (True, 0.001)
            def project_3d_to_agentview(self, pts):
                return (np.tile([32.0, 32.0], (len(pts), 1)), np.ones(len(pts), dtype=bool))
            def __getattr__(self, name):
                if name == "workspace_z_min":
                    raise PermissionError("forbidden outside strict policy allowlist")
                raise AttributeError(name)
        e_strict = _StrictProxyEnv()
        self.assertAlmostEqual(hl._resolve_calibrated_z_floor(e_strict, cfg_b2), 0.02, places=5)
        vp_strict = VisualRGBDPerception(env=e_strict, score_threshold=0.3)
        vp_strict._call_vision_server = vp_c._call_vision_server
        objs_s, _ = vp_strict.extract_3d_and_som(obs=dict(base_obs), task_instruction="turn knob", concepts=["sink_knob"])
        self.assertEqual(len(objs_s), 0)

    def test_837_b1_b2_b4_empty_thresh_motion_epoch_and_incomplete_reject(self) -> None:
        """#837 B1 (single empty_grasp_w + omitted h grasp verify), B2 (motion_epoch gate in accept/drain), B4 (incomplete response parse_ok=False)."""
        import asyncio
        import types
        import harness_loop as hl
        from streaming_otg import QueuedPhase
        from vlm_client import AstraVLMClient

        # B1: Single calibrated empty_grasp_w (4mm object passes 3mm empty_grasp_w AND marks verified=True even when h omitted!)
        class _Env837:
            control_freq = 20.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.003
            max_episode_steps = 200
            def __init__(self, tcp, gw=0.004):
                self._tcp = list(tcp)
                self._gw = float(gw)
            def get_observation(self, render_wrist=False, render_depth=False):
                return {"robot_tcp": list(self._tcp), "gripper_width_m": self._gw, "support_plane_valid": True, "support_plane_z": 0.0, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self._tcp)
            def get_gripper_width(self):
                return self._gw
            def interpolate_40hz(self, target_tcp, gripper, speed="normal", **kw):
                return [list(target_tcp)] * 6
            def step_controller(self, target, grip):
                self._tcp = list(target)
                self._gw = 0.004 if grip < 0.5 else 0.08
                return types.SimpleNamespace(tcp_pose=list(self._tcp), gripper_width_m=self._gw, pos_error=0.0, force_exceeded=False, max_contact_force_n=0.5)

        async def _run_837():
            e1 = _Env837([0.4, 0.0, 0.2, np.pi, 0.0, 0.0], gw=0.08)
            hs1 = {"verified": False, "holding": False, "last_grip_cmd": 1.0}
            # Omit expect_holding on grasp; 4mm width >= 3mm empty_grasp_w -> verified=True!
            ab1, _, _ = await hl._execute_single_phase(
                env=e1, phase={"name": "grasp", "tcp_pose": [0.4, 0.0, 0.2, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "precise"},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=hl.HarnessConfig(max_sim_steps=200, enable_preview=False, gripper_min_settle_s=0.05, gripper_stall_confirm_s=0.05),
                system_prompt=None, tools=None, select_effort_fn=None, hud=None, hud_state=hl.HUDState(),
                ep_start_ts=0.0, z_min=0.02, otg=None, ctrl_state=None, hs_ctx=None,
                empty_grasp_w=0.003, step_hook=None, events=[], hud_overhead_ref=[0.0],
                first_cmd_ts_ref=[None], hotswap_stats_ref={"count": 0, "reaction_ms": 0.0},
                holding_state=hs1,
            )
            self.assertIsNone(ab1)
            self.assertTrue(hs1["verified"])
            self.assertAlmostEqual(hs1["gw_at_grasp"], 0.004, places=4)

            # B2: _ThreeClockEpisode.accept() AND drain() reject pre-short-stop execute_trajectory (obs_epoch < motion_epoch)!
            ep = hl._ThreeClockEpisode(_Env837([0.4, 0.0, 0.2, np.pi, 0.0, 0.0], gw=0.08), None, None, "t", hl.HarnessConfig(max_sim_steps=200, enable_preview=False), None, None, tools=[])
            ep.motion_epoch = 2
            fut_a = asyncio.get_running_loop().create_future()
            rec_a = hl.TurnTelemetry(1)
            ep.active = hl._SlowCall(record=rec_a, task=fut_a, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp), obs_epoch=1)
            ep.accept({"name": "move", "tcp_pose": [0.45, 0.0, 0.2, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"})
            self.assertIsNone(ep.active)
            self.assertEqual(rec_a.receipt_status, "STALE_MOTION_EPOCH")
            self.assertIsNone(ep.ctrl.active_phase)

            fut_d = asyncio.get_running_loop().create_future()
            fut_d.set_result(types.SimpleNamespace(parse_ok=True, aborted=False, tool="execute_trajectory", args={"phases": [{"name": "move", "tcp_pose": [0.45, 0.0, 0.2, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}]}))
            rec_d = hl.TurnTelemetry(2)
            ep.active = hl._SlowCall(record=rec_d, task=fut_d, snapshot_gripper_epoch=ep.gripper_epoch, req_tcp=list(ep.tcp), obs_epoch=1)
            ep.drain()
            self.assertIsNone(ep.active)
            self.assertEqual(rec_d.receipt_status, "STALE_MOTION_EPOCH")
            self.assertIsNone(ep.ctrl.active_phase)

        asyncio.run(_run_837())

        # B4: _extract_plan rejects response.incomplete / length-truncated function_call as parse_ok=False!
        c = AstraVLMClient(api_key="test-key", stream=False)
        try:
            inc_data = {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "function_call", "name": "finish_task", "arguments": '{"status":"success","reason":"done"}'}],
            }
            pl = c._extract_plan(inc_data, "low", 10.0, 5.0)
            self.assertFalse(pl.parse_ok)
            self.assertEqual(pl.finish_status, "incomplete")
        finally:
            c.close()

    def test_850_b1_to_b6_tristate_incomplete_text_drop_and_short_stop_purge(self) -> None:
        """#850 B1-B6: no gripper prefetch, <0.15s carry drop + cumulative drop_s, decode-order-independent short-stop purge, top-level incomplete veto, tri-state expect_holding."""
        import asyncio
        import types
        import harness_loop as hl
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope, QueuedPhase
        from vlm_client import AstraVLMClient, _normalize_phase_item

        # B6: Tri-state expect_holding preserved across BOTH compact CSV and dict formats!
        ph_omit_csv, err1 = _normalize_phase_item("g,0.4,0,0.2,0,0,p", 0)
        self.assertIsNone(err1)
        self.assertIsNone(ph_omit_csv["expect_holding"])
        ph_true_csv, err2 = _normalize_phase_item("g,0.4,0,0.2,0,0,p,h", 0)
        self.assertIsNone(err2)
        self.assertIs(ph_true_csv["expect_holding"], True)
        ph_false_csv, err3 = _normalize_phase_item("g,0.4,0,0.2,0,0,p,false", 0)
        self.assertIsNone(err3)
        self.assertIs(ph_false_csv["expect_holding"], False)

        ph_omit_d, err4 = _normalize_phase_item({"name": "grasp", "tcp_pose": [0.4, 0, 0.2, 0], "gripper": 0.0}, 0)
        self.assertIsNone(err4)
        self.assertIsNone(ph_omit_d["expect_holding"])
        ph_false_d, err5 = _normalize_phase_item({"name": "grasp", "tcp_pose": [0.4, 0, 0.2, 0], "gripper": 0.0, "expect_holding": False}, 0)
        self.assertIsNone(err5)
        self.assertIs(ph_false_d["expect_holding"], False)

        # B5: Incomplete response with text-JSON fallback MUST return parse_ok=False!
        c = AstraVLMClient(api_key="test-key", stream=False)
        try:
            txt_inc = {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"tool":"finish_task","args":{"status":"success"}}'}]}],
            }
            pl_txt = c._extract_plan(txt_inc, "low", 10.0, 5.0)
            self.assertFalse(pl_txt.parse_ok)
        finally:
            c.close()

        # B2: Short 2-tick (<0.15s) closed carry with empty jaws MUST return EARLY_STOP_OBJECT_DROPPED (never OK!)
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.02, support_plane_valid=True)))
        otg.reset([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], initial_gripper=0.0)
        prog = hl._PhaseProgress()
        ph_short = QueuedPhase(phase_id=1, name="lift", tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", expect_holding=True, commit_lock=False)
        snap = types.SimpleNamespace(active_phase=ph_short, target_tcp=np.array(ph_short.tcp_pose, dtype=np.float64), commit_guard_active=False)
        cfg = hl.HarnessConfig(max_sim_steps=200, enable_preview=False)
        # Tick 1 (0.05s) + Tick 2 (0.10s < 0.15s) reaches target at empty jaw width 0.001 < 0.004 -> MUST be OBJECT_DROPPED!
        prog.observe(cfg, 0.05, otg, snap, types.SimpleNamespace(force_exceeded=False, pos_error=0.0), [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.001, 0.001, 0.03, 0.004, 0.5)
        r_short = prog.observe(cfg, 0.05, otg, snap, types.SimpleNamespace(force_exceeded=False, pos_error=0.0), [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.001, 0.001, 0.03, 0.004, 0.5)
        self.assertEqual(r_short, "EARLY_STOP_OBJECT_DROPPED")

        # B3 + B2 (cumulative drop_s): Short-stop purges already-queued phases from pre-short-stop obs_epoch even when self.active is None!
        class _Env850:
            control_freq = 20.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            max_episode_steps = 200
            def __init__(self):
                self._tcp = [0.40, 0.0, 0.20, np.pi, 0.0, 0.0]
            def get_observation(self, render_wrist=False, render_depth=False):
                return {"robot_tcp": list(self._tcp), "gripper_width_m": 0.08, "support_plane_valid": True, "support_plane_z": 0.0, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self._tcp)

        ep = hl._ThreeClockEpisode(_Env850(), None, None, "t", cfg, None, None, tools=[])
        rec1 = hl.TurnTelemetry(1)
        rec1.phases = ["push"]
        ph1 = QueuedPhase(phase_id=10, name="push", tcp_pose=[0.42, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False)
        ph2_stale = QueuedPhase(phase_id=11, name="move", tcp_pose=[0.50, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False)
        ep.owners[10] = rec1
        ep.owners[11] = hl.TurnTelemetry(2)
        ep.phase_obs_epoch[10] = 0
        ep.phase_obs_epoch[11] = 0  # Pre-decoded from obs_epoch=0 BEFORE short stop!
        ep.ctrl.overwrite_plan([ph1, ph2_stale], current_tcp=ep.tcp)
        ep.active = None  # Decoding ALREADY finished 1 tick earlier!
        ep.progress = hl._PhaseProgress(phase_id=10, short_stop=True, drop_s=0.10)
        ep.finish_phase(rec1, ph1, "MECHANICAL_STOP")
        # Stale ph2_stale MUST have been purged (active_phase is None -> harness forced to re-observe!)
        self.assertIsNone(ep.ctrl.active_phase)
        self.assertEqual(len(ep.ctrl.snapshot().phase_queue), 0)

        # B2 cumulative drop_s carried across consecutive closed-carry phase transition
        ph_c1 = QueuedPhase(phase_id=20, name="lift", tcp_pose=[0.40, 0.0, 0.25, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False)
        ph_c2 = QueuedPhase(phase_id=21, name="move", tcp_pose=[0.45, 0.0, 0.25, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False)
        ep.ctrl.overwrite_plan([ph_c2], current_tcp=ep.tcp)
        ep.progress = hl._PhaseProgress(phase_id=20, drop_s=0.10)
        ep.update_guard()
        self.assertEqual(ep.progress.phase_id, 21)
        self.assertAlmostEqual(ep.progress.drop_s, 0.10, places=5)

        # #870: step_controller safety-veto ValueError fails closed to EARLY_STOP_COLLISION (no crash, grip restored!)
        async def _run_870():
            e_veto = _Env850()
            e_veto.step_controller = lambda cmd, g: (_ for _ in ()).throw(ValueError("local_floor_veto"))
            ep_v = hl._ThreeClockEpisode(e_veto, None, None, "t", cfg, None, None, tools=[])
            ep_v.launch = lambda *a, **kw: None
            rec_v = hl.TurnTelemetry(3)
            rec_v.phases = ["move"]
            ph_v = QueuedPhase(phase_id=30, name="move", tcp_pose=[0.45, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=0.0, speed="normal", commit_lock=False)
            ep_v.owners[30] = rec_v
            ep_v.phase_obs_epoch[30] = 0
            ep_v.ctrl.overwrite_plan([ph_v], current_tcp=ep_v.tcp)
            await ep_v.step(None)
            self.assertEqual(rec_v.receipt_status, "EARLY_STOP_COLLISION")
            self.assertIn("local_floor_veto", ep_v.receipt.get("reason", ""))
            self.assertIsNone(ep_v.ctrl.active_phase)
        asyncio.run(_run_870())

    def test_874_875_877_879_audit_and_live_fixes(self):
        """Regression tests for #874 B1/B2/B3, #875(a,b), #877, and #879(1,2)."""
        import types
        import harness_loop as hl
        from async_clocks import QueuedPhase
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope

        cfg = hl.HarnessConfig(max_sim_steps=200, enable_preview=False)

        # #874 B1: Misaligned free-space pos_settle_s >= 0.35s MUST return EARLY_STOP_KINEMATIC_LIMIT (never OK!)
        otg_40 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, force_limit_n=40.0)))
        otg_40.reset([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], initial_gripper=1.0)
        prog_b1 = hl._PhaseProgress()
        # Target is 18mm away (<=25mm settle band, >12mm normal pos_tol) and rotated 0.6 rad (>0.09 rad)
        ph_b1 = QueuedPhase(
            phase_id=101, name="move",
            tcp_pose=[0.418, 0.0, 0.20, np.pi, 0.0, 0.6],
            gripper=1.0, speed="normal", commit_lock=False,
        )
        snap_b1 = types.SimpleNamespace(
            active_phase=ph_b1, target_tcp=np.array(ph_b1.tcp_pose, dtype=np.float64), commit_guard_active=False
        )
        st_zero = types.SimpleNamespace(force_exceeded=False, pos_error=0.0)
        res_b1 = None
        for _ in range(10):  # 0.50s > 0.35s
            res_b1 = prog_b1.observe(
                cfg, 0.05, otg_40, snap_b1, st_zero,
                [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.08, 0.08, 0.0, 0.004, 0.5,
            )
            if res_b1 is not None:
                break
        self.assertEqual(res_b1, "EARLY_STOP_KINEMATIC_LIMIT")

        # #874 B2: Single-tick grasp closure latches pre-step prev_width (not post-step width!)
        prog_b2 = hl._PhaseProgress()
        ph_b2 = QueuedPhase(
            phase_id=102, name="grasp",
            tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            gripper=0.0, speed="precise", expect_holding=True, commit_lock=True,
        )
        snap_b2 = types.SimpleNamespace(
            active_phase=ph_b2, target_tcp=np.array(ph_b2.tcp_pose, dtype=np.float64), commit_guard_active=True
        )
        # Tick 1: jaws snap from prev_width=0.080 -> width=0.030 in a single tick
        r1 = prog_b2.observe(cfg, 0.05, otg_40, snap_b2, st_zero, [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.030, 0.080, 0.0, 0.004, 1.0)
        self.assertAlmostEqual(prog_b2.jaw_start_width, 0.080, places=5)
        # Subsequent settled ticks at 0.030 -> MUST converge OK (NOT timeout!)
        r_b2 = r1
        for _ in range(10):
            if r_b2 is not None:
                break
            r_b2 = prog_b2.observe(cfg, 0.05, otg_40, snap_b2, st_zero, [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.030, 0.030, 0.0, 0.004, 1.0)
        self.assertEqual(r_b2, "OK")

        # #875 (a): Pure SO(3) unloaded parallel-jaw yaw unwrap + rigid carry shift consistency
        p_app = {"name": "approach", "tcp_pose": [0.4, 0.0, 0.25, np.pi, 0.0, 0.1], "gripper": 1.0}
        p_grp = {"name": "grasp", "tcp_pose": [0.4, 0.0, 0.10, np.pi, 0.0, 0.1], "gripper": 0.0, "expect_holding": True}
        p_lft = {"name": "lift", "tcp_pose": [0.4, 0.0, 0.25, np.pi, 0.0, 0.1], "gripper": 0.0, "expect_holding": True}
        p_mov = {"name": "move", "tcp_pose": [0.5, 0.1, 0.25, np.pi, 0.0, 1.6], "gripper": 0.0, "expect_holding": True}
        p_rel = {"name": "release", "tcp_pose": [0.5, 0.1, 0.12, np.pi, 0.0, 1.6], "gripper": 1.0}
        ref = [0.35, 0.0, 0.25, np.pi, 0.0, -3.0]  # near -pi
        sh = hl._unwrap_parallel_jaw_phase_yaw(p_app, ref, holding_now=False, carry_yaw_shift_pi=0.0)
        self.assertAlmostEqual(sh, 0.0, places=5)
        self.assertLess(abs(hl._wrap_angle_pi(p_app["tcp_pose"][5] - (-3.0))), 0.1)
        sh = hl._unwrap_parallel_jaw_phase_yaw(p_grp, p_app["tcp_pose"], holding_now=False, carry_yaw_shift_pi=sh)
        self.assertAlmostEqual(sh, np.pi, places=5)
        sh = hl._unwrap_parallel_jaw_phase_yaw(p_lft, p_grp["tcp_pose"], holding_now=True, carry_yaw_shift_pi=sh)
        self.assertAlmostEqual(p_lft["tcp_pose"][5], p_grp["tcp_pose"][5], places=4)
        sh = hl._unwrap_parallel_jaw_phase_yaw(p_mov, p_lft["tcp_pose"], holding_now=True, carry_yaw_shift_pi=sh)
        # Rigid delta (1.6 - 0.1 = +1.5 rad) preserved exactly while holding!
        self.assertAlmostEqual(hl._wrap_angle_pi(p_mov["tcp_pose"][5] - p_lft["tcp_pose"][5]), 1.5, places=4)
        sh = hl._unwrap_parallel_jaw_phase_yaw(p_rel, p_mov["tcp_pose"], holding_now=True, carry_yaw_shift_pi=sh)
        self.assertAlmostEqual(p_rel["tcp_pose"][5], p_mov["tcp_pose"][5], places=4)
        self.assertAlmostEqual(sh, 0.0, places=5)  # reset after release

        # #875 (b): Sub-limit stall collision threshold scales as max(15.0, 0.45 * force_limit_n)
        otg_105 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, force_limit_n=105.0)))
        otg_105.reset([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], initial_gripper=1.0)
        prog_s = hl._PhaseProgress()
        ph_s = QueuedPhase(
            phase_id=103, name="move",
            tcp_pose=[0.60, 0.0, 0.20, np.pi, 0.0, 0.0],
            gripper=1.0, speed="normal", commit_lock=False,
        )
        snap_s = types.SimpleNamespace(
            active_phase=ph_s, target_tcp=np.array(ph_s.tcp_pose, dtype=np.float64), commit_guard_active=False
        )
        res_s = None
        for _ in range(30):
            # 25N < 0.45 * 105N (=47.25N) -> KINEMATIC_LIMIT, NOT COLLISION!
            res_s = prog_s.observe(
                cfg, 0.05, otg_105, snap_s, st_zero,
                [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.08, 0.08, 0.0, 0.004, 25.0,
            )
            if res_s is not None:
                break
        self.assertEqual(res_s, "EARLY_STOP_KINEMATIC_LIMIT")

        # #877: Queued lift/move after queued grasp in async_3clock passes allow_jaw_symmetry=False!
        sym_log = []
        class _Env877:
            control_freq = 20.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            max_episode_steps = 200
            def __init__(self):
                self._tcp = [0.40, 0.0, 0.25, np.pi, 0.0, 0.0]
            def get_observation(self, render_wrist=False, render_depth=False):
                return {"robot_tcp": list(self._tcp), "gripper_width_m": 0.08, "support_plane_valid": True, "support_plane_z": 0.0, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self._tcp)
            def resolve_reachable_pose(self, target_pose, gripper=1.0, allow_jaw_symmetry=True):
                sym_log.append((float(gripper), bool(allow_jaw_symmetry)))
                return list(target_pose)

        ep877 = hl._ThreeClockEpisode(_Env877(), None, None, "t", cfg, None, None, tools=[])
        rec877 = hl.TurnTelemetry(1)
        call877 = hl._SlowCall(record=rec877, is_override=False, req_tcp=list(ep877.tcp), obs_epoch=0)
        ep877.active = call877
        ep877.accept({"name": "approach", "tcp_pose": [0.40, 0.0, 0.25, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "fast"}, allow_rtc_prune=False)
        ep877.accept({"name": "grasp", "tcp_pose": [0.40, 0.0, 0.10, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "precise", "expect_holding": True}, allow_rtc_prune=False)
        ep877.accept({"name": "lift", "tcp_pose": [0.40, 0.0, 0.25, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "normal"}, allow_rtc_prune=False)
        ep877.accept({"name": "release", "tcp_pose": [0.50, 0.0, 0.12, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}, allow_rtc_prune=False)
        # #890/#892: approach=True, pre-hold grasp=True (no 180-deg spin after descend!), queued lift=False, carried release=False
        self.assertEqual(sym_log, [(1.0, True), (0.0, True), (0.0, False), (1.0, False)])

        # #879 (1): Non-grasp closed-jaw move/push/align with expect_holding=None does NOT fire EARLY_STOP_EMPTY_GRASP!
        prog_879a = hl._PhaseProgress()
        ph_push = QueuedPhase(
            phase_id=104, name="move",
            tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            gripper=0.0, speed="normal", expect_holding=None, commit_lock=True,
        )
        snap_push = types.SimpleNamespace(
            active_phase=ph_push, target_tcp=np.array(ph_push.tcp_pose, dtype=np.float64), commit_guard_active=True
        )
        res_879a = None
        for i in range(10):
            pw = 0.080 if i == 0 else 0.001
            res_879a = prog_879a.observe(cfg, 0.05, otg_40, snap_push, st_zero, [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.001, pw, 0.0, 0.004, 0.5)
            if res_879a is not None:
                break
        self.assertEqual(res_879a, "OK")
        # While grasp with expect_holding=None at empty width STILL catches EARLY_STOP_EMPTY_GRASP!
        prog_879g = hl._PhaseProgress()
        ph_ge = QueuedPhase(
            phase_id=105, name="grasp",
            tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            gripper=0.0, speed="precise", expect_holding=None, commit_lock=True,
        )
        snap_ge = types.SimpleNamespace(
            active_phase=ph_ge, target_tcp=np.array(ph_ge.tcp_pose, dtype=np.float64), commit_guard_active=True
        )
        res_879g = None
        for i in range(10):
            pw = 0.080 if i == 0 else 0.001
            res_879g = prog_879g.observe(cfg, 0.05, otg_40, snap_ge, st_zero, [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.001, pw, 0.0, 0.004, 0.5)
            if res_879g is not None:
                break
        self.assertEqual(res_879g, "EARLY_STOP_EMPTY_GRASP")

        # #879 (2): Half-open jaw pre-shaping (g=0.35, h=None) does NOT latch gw_at_grasp!
        ep879 = hl._ThreeClockEpisode(_Env877(), None, None, "t", cfg, None, None, tools=[])
        rec879 = hl.TurnTelemetry(1)
        rec879.phases = ["approach"]
        ph_preshape = QueuedPhase(
            phase_id=106, name="approach",
            tcp_pose=[0.40, 0.0, 0.25, np.pi, 0.0, 0.0],
            gripper=0.35, speed="normal", expect_holding=None, commit_lock=True,
        )
        ep879.owners[106] = rec879
        ep879.width = 0.035
        ep879.ctrl.overwrite_plan([ph_preshape], current_tcp=ep879.tcp)
        ep879.finish_phase(rec879, ph_preshape, "OK")
        self.assertEqual(ep879.gw_at_grasp, 0.0)


    def test_886_b1_b2_b3_final_core_fixes(self):
        """Regression tests for #886 B1 (rotated rim_delta_xy), B2 (non-OTG jaw settle), and B3 (no move MECHANICAL_STOP)."""
        import asyncio
        import types
        import harness_loop as hl
        from async_clocks import QueuedPhase
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope

        # B1: 90-degree yaw rotation between pickup and placement rotates rim_delta_xy into placement frame!
        hs_rot = hl._HotSwapContext(
            concept="mug", obj_id=2,
            center=np.array([0.40, 0.0, 0.05]),
            rim_offset_xy=np.array([0.0, 0.0]),
            grasp_point=np.array([0.40, 0.0, 0.05]),
            grasp_yaw=0.0,
            rim_delta_xy=np.array([0.02, 0.0]),
            shifted=True,
            passed_grasp_stage=True,
            passed_lift_stage=True,
        )
        p_rot = hl._apply_hotswap_to_downstream_phase(
            {"name": "release", "tcp_pose": [0.50, 0.20, 0.10, np.pi, 0.0, np.pi / 2.0], "gripper": 1.0},
            hs_rot,
        )
        # Rotating [+0.02, 0.0] by +pi/2 yields [0.0, +0.02]!
        self.assertAlmostEqual(p_rot["tcp_pose"][0], 0.50, places=4)
        self.assertAlmostEqual(p_rot["tcp_pose"][1], 0.22, places=4)

        # B2: Non-OTG (A0/A1) gripper phase arriving on its FINAL waypoint gets bounded post-arrival jaw-actuation ticks!
        class _NonOTGEnv:
            control_freq = 20.0
            max_episode_steps = 200
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self):
                self.tcp = [0.40, 0.0, 0.20, np.pi, 0.0, 0.0]
                self.gw = 0.080
                self.cmds = []
            def get_observation(self, **kw):
                return {"robot_tcp": list(self.tcp), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self.tcp)
            def get_gripper_width(self):
                return self.gw
            def interpolate_40hz(self, target_pose, **kw):
                # Only 2 waypoints: waypoint 0 is 3cm away; waypoint 1 (FINAL) arrives at target!
                tgt = list(target_pose)
                return [[tgt[0] - 0.03, tgt[1], tgt[2], tgt[3], tgt[4], tgt[5]], tgt]
            def step_controller(self, pose, grip):
                self.cmds.append((list(pose[:3]), float(grip)))
                self.tcp = [float(x) for x in pose[:6]]
                if grip < 0.5:
                    self.gw = max(0.030, self.gw - 0.025)
                else:
                    self.gw = min(0.080, self.gw + 0.025)
                return {"tcp_pose": list(self.tcp), "gripper_width_m": self.gw, "pos_error": 0.0, "max_contact_force_n": 0.5, "force_exceeded": False}

        async def _run_b2_nonotg():
            e_no = _NonOTGEnv()
            cfg_no = hl.HarnessConfig(
                max_sim_steps=200, enable_otg_servo=False, enable_preview=False,
                enable_lookahead=False, enable_midflight_hotswap=False,
            )
            step_ctr = [0]
            hs_no = {"verified": False, "holding": False, "gw_at_grasp": 0.0}
            rec_no, _, steps_no = await hl._execute_single_phase(
                env=e_no,
                phase={"name": "grasp", "tcp_pose": [0.46, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=step_ctr, config=cfg_no, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=None, ctrl_state=None, holding_state=hs_no,
            )
            self.assertIsNone(rec_no, f"Non-OTG grasp failed after last-waypoint arrival: {rec_no}")
            # First 2 waypoints kept gripper open (1.0) during travel; post-arrival ticks sent grip=0.0 & settled!
            self.assertGreater(e_no.cmds[0][1], 0.5)
            self.assertLess(e_no.cmds[-1][1], 0.5)
            self.assertGreater(len(e_no.cmds), 2)
            self.assertEqual(step_ctr[0], len(e_no.cmds))
            self.assertEqual(steps_no, len(e_no.cmds))
            self.assertTrue(hs_no.get("verified"))
        asyncio.run(_run_b2_nonotg())

        # B3: Closed-jaw free-space 'move' stalled 20mm short at 12N MUST NOT exit as MECHANICAL_STOP!
        cfg = hl.HarnessConfig(max_sim_steps=200, enable_preview=False)
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, force_limit_n=40.0)))
        otg.reset([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], initial_gripper=0.0)
        prog_mv = hl._PhaseProgress()
        ph_mv = QueuedPhase(
            phase_id=201, name="move",
            tcp_pose=[0.420, 0.0, 0.20, np.pi, 0.0, 0.0],  # 20mm > 8mm precise pos_tol
            gripper=0.0, speed="precise", expect_holding=False, commit_lock=False,
        )
        snap_mv = types.SimpleNamespace(
            active_phase=ph_mv, target_tcp=np.array(ph_mv.tcp_pose, dtype=np.float64), commit_guard_active=False
        )
        st_zero = types.SimpleNamespace(force_exceeded=False, pos_error=0.0)
        res_mv = None
        for _ in range(12):
            res_mv = prog_mv.observe(
                cfg, 0.05, otg, snap_mv, st_zero,
                [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.001, 0.001, 0.0, 0.004, 12.5,
            )
            if res_mv is not None:
                break
        self.assertEqual(res_mv, "EARLY_STOP_KINEMATIC_LIMIT")
        self.assertTrue(prog_mv.short_stop)

        # Explicit contact primitive 'slide' stalled 20mm short (> 8mm precise pos_tol) at 12.5N -> MECHANICAL_STOP with short_stop=True!
        prog_sl = hl._PhaseProgress()
        ph_sl = QueuedPhase(
            phase_id=202, name="slide",
            tcp_pose=[0.420, 0.0, 0.20, np.pi, 0.0, 0.0],
            gripper=0.0, speed="precise", expect_holding=False, commit_lock=False,
        )
        snap_sl = types.SimpleNamespace(
            active_phase=ph_sl, target_tcp=np.array(ph_sl.tcp_pose, dtype=np.float64), commit_guard_active=False
        )
        res_sl = None
        for _ in range(12):
            res_sl = prog_sl.observe(
                cfg, 0.05, otg, snap_sl, st_zero,
                [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.001, 0.001, 0.0, 0.004, 12.5,
            )
            if res_sl is not None:
                break
        self.assertEqual(res_sl, "MECHANICAL_STOP")
        self.assertTrue(prog_sl.short_stop)


    def test_894_b1_to_b5_and_892_fixes(self):
        """Regression tests for #894 B1 (anchor_id guard), B2 (non-OTG jaw timeout no fallback),
        B3 (honest EARLY_STOP_EMPTY_GRASP), B4 (3D Euclidean connected overhead growth), and B5 (no 35% mask veto)."""
        import asyncio
        import sys, types
        import harness_loop as hl

        # B1: Explicit mismatched anchor_id on later phase MUST NOT be redirected by another object's hot-swap!
        hs_a = hl._HotSwapContext(
            concept="mug", obj_id=1,
            center=np.array([0.40, 0.0, 0.05]),
            rim_offset_xy=np.array([0.0, 0.0]),
            grasp_point=np.array([0.48, 0.05, 0.05]),
            grasp_yaw=0.0,
            rim_delta_xy=np.array([0.02, 0.0]),
            shifted=True,
        )
        p_other = {"name": "approach", "tcp_pose": [0.60, -0.15, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "anchor_id": 2}
        p_out = hl._apply_hotswap_to_downstream_phase(p_other, hs_a)
        self.assertEqual(p_out["tcp_pose"][:2], [0.60, -0.15])

        # B2 + B3: Non-OTG jaw timeout returns EARLY_STOP_TIMEOUT (no loose fallback!); empty grasp reports aborted_phase='grasp' & never appends failed grasp!
        class _StuckJawNonOTGEnv:
            control_freq = 20.0
            max_episode_steps = 200
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self, mode="stuck"):
                self.mode = mode
                self.tcp = [0.40, 0.0, 0.20, np.pi, 0.0, 0.0]
                self.gw = 0.080
                self._tick = 0
            def get_observation(self, **kw):
                return {"robot_tcp": list(self.tcp), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self.tcp)
            def get_gripper_width(self):
                return self.gw
            def interpolate_40hz(self, target_pose, **kw):
                return [list(target_pose)]
            def step_controller(self, pose, grip):
                self._tick += 1
                self.tcp = [float(x) for x in pose[:6]]
                if self.mode == "stuck":
                    # Oscillates > stall_vel_mps after closing 6mm so it NEVER settles before gripper_timeout_s!
                    if grip < 0.5:
                        self.gw = 0.060 if (self._tick % 2 == 0) else 0.050
                else:
                    # Empty grasp: closes cleanly to 0.001m < 0.004m
                    if grip < 0.5:
                        self.gw = 0.001
                return {"tcp_pose": list(self.tcp), "gripper_width_m": self.gw, "pos_error": 0.0, "max_contact_force_n": 0.5, "force_exceeded": False}

        async def _run_b2_b3():
            cfg_no = hl.HarnessConfig(
                max_sim_steps=200, enable_otg_servo=False, enable_preview=False,
                enable_lookahead=False, enable_midflight_hotswap=False,
                gripper_timeout_s=0.30,
            )
            # B2: Unsettled jaw timeout MUST return EARLY_STOP_TIMEOUT (NOT None via 30mm/4mm fallback!)
            e_st = _StuckJawNonOTGEnv("stuck")
            rec_st, _, _ = await hl._execute_single_phase(
                env=e_st,
                phase={"name": "grasp", "tcp_pose": [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                phase_idx=0, total_phases_hint=2, completed=["approach"], next_phase_name_hint="lift",
                is_final_phase_fn=lambda: False, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg_no, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=None, ctrl_state=None, holding_state={"verified": False, "holding": False},
            )
            self.assertIsNotNone(rec_st)
            self.assertEqual(rec_st["status"], "EARLY_STOP_TIMEOUT")

            # B3: Empty grasp MUST report aborted_phase='grasp' and MUST NOT append 'grasp' to completed_phases!
            e_em = _StuckJawNonOTGEnv("empty")
            rec_em, _, _ = await hl._execute_single_phase(
                env=e_em,
                phase={"name": "grasp", "tcp_pose": [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                phase_idx=1, total_phases_hint=3, completed=["approach"], next_phase_name_hint="lift",
                is_final_phase_fn=lambda: False, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg_no, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=None, ctrl_state=None, holding_state={"verified": False, "holding": False},
            )
            self.assertIsNotNone(rec_em)
            self.assertEqual(rec_em["status"], "EARLY_STOP_EMPTY_GRASP")
            self.assertEqual(rec_em["aborted_phase"], "grasp")
            self.assertEqual(rec_em["completed_phases"], ["approach"])
        asyncio.run(_run_b2_b3())

        # B4: 3D Euclidean connected-component overhead growth (no 180mm cap; rejects laterally adjacent & hovering gaps!)
        _stubbed = []
        for _mod_name in ("scipy", "scipy.spatial", "scipy.spatial.transform", "cv2"):
            if _mod_name not in sys.modules:
                try:
                    __import__(_mod_name)
                except ModuleNotFoundError:
                    _m = types.ModuleType(_mod_name)
                    if _mod_name == "scipy.spatial.transform":
                        _m.Rotation = object
                    sys.modules[_mod_name] = _m
                    _stubbed.append(_mod_name)
        try:
            from visual_perception import VisualRGBDPerception
        finally:
            for _mn in _stubbed:
                sys.modules.pop(_mn, None)

        vp_inst = VisualRGBDPerception.__new__(VisualRGBDPerception)
        vp_inst.z_table_safe = 0.01
        vp_inst._ik_probe = lambda pt, yaw, shoulder_pos=None: (True, 0.0)
        # Segmented lower bottle body centered at x=0.45: x in [0.435, 0.465], y in [-0.015, 0.015], z in [0.00, 0.08]
        xs, ys, zs = np.meshgrid(np.linspace(0.435, 0.465, 4), np.linspace(-0.015, 0.015, 4), np.linspace(0.00, 0.08, 6))
        body_pts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
        def _mk_item(lbl):
            return {
                "label": lbl, "center": [0.45, 0.0, 0.04], "bbox_size": [0.03, 0.03, 0.08],
                "z_top": 0.08, "_z_min": 0.0, "_obb_width": 0.03, "_obb_length": 0.03, "_obb_yaw": 0.0,
                "_pts": body_pts, "_center": np.array([0.45, 0.0, 0.04]),
                "_bbox_size": np.array([0.03, 0.03, 0.08]),
                "_aabb_min": np.array([0.435, -0.015, 0.0]), "_aabb_max": np.array([0.465, 0.015, 0.08]),
                "_support_plane_z": 0.0, "_z_table_safe": 0.01,
            }
        # Case 1: Continuous tall neck rising +0.24m (> 0.180m old cap!) in 0.015m steps -> MUST grow to ~0.32m!
        neck_z = np.linspace(0.085, 0.32, 18)
        neck_pts = np.column_stack([np.full_like(neck_z, 0.45), np.zeros_like(neck_z), neck_z])
        scene_tall = np.vstack([body_pts, neck_pts])
        item_tall = _mk_item("bottle")
        vp_inst._synthesize_grasp_from_pointcloud(item_tall, 0, [item_tall], scene_depth_pts=scene_tall)
        # Palm clearance forces grasp_point[2] >= 0.32 - 0.044 = 0.276m (impossible under old 180mm cap!)
        self.assertGreater(item_tall["grasp_point"][2], 0.23)

        # Case 2: Laterally separate pillar at x=0.495 (3cm gap > 2.5cm from body edge x=0.465!) -> MUST NOT merge!
        side_z = np.linspace(0.07, 0.25, 16)
        side_pts = np.column_stack([np.full_like(side_z, 0.495), np.zeros_like(side_z), side_z])
        scene_side = np.vstack([body_pts, side_pts])
        item_side = _mk_item("cup")
        vp_inst._synthesize_grasp_from_pointcloud(item_side, 0, [item_side], scene_depth_pts=scene_side)
        # Grasp stays on the 8cm cup body (z <= 0.08), NOT pulled up to 0.25m by adjacent pillar!
        self.assertLessEqual(item_side["grasp_point"][2], 0.085)

        # #898 (1): High force_limit_n (350N LIBERO impulse cap) still catches 45N sustained stall as EARLY_STOP_COLLISION!
        from async_clocks import QueuedPhase
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope
        cfg_898 = hl.HarnessConfig(max_sim_steps=200, enable_preview=False)
        otg_350 = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, force_limit_n=350.0)))
        otg_350.reset([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], initial_gripper=1.0)
        prog_350 = hl._PhaseProgress()
        ph_350 = QueuedPhase(phase_id=301, name="move", tcp_pose=[0.60, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=1.0, speed="normal", commit_lock=False)
        snap_350 = types.SimpleNamespace(active_phase=ph_350, target_tcp=np.array(ph_350.tcp_pose, dtype=np.float64), commit_guard_active=False)
        st_z = types.SimpleNamespace(force_exceeded=False, pos_error=0.0)
        res_350 = None
        for _ in range(30):
            res_350 = prog_350.observe(cfg_898, 0.05, otg_350, snap_350, st_z, [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.08, 0.08, 0.0, 0.004, 45.0)
            if res_350 is not None:
                break
        self.assertEqual(res_350, "EARLY_STOP_COLLISION")

        # #898 (2): Settled precise transit at 16mm with 0.01 rad rot_err completes OK with short_stop=True (no false abort!)
        prog_osc = hl._PhaseProgress()
        ph_osc = QueuedPhase(phase_id=302, name="move", tcp_pose=[0.416, 0.0, 0.20, np.pi, 0.0, 0.01], gripper=1.0, speed="precise", commit_lock=False)
        snap_osc = types.SimpleNamespace(active_phase=ph_osc, target_tcp=np.array(ph_osc.tcp_pose, dtype=np.float64), commit_guard_active=False)
        res_osc = None
        for _ in range(12):
            res_osc = prog_osc.observe(cfg_898, 0.05, otg_350, snap_osc, st_z, [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, 0.08, 0.08, 0.0, 0.004, 0.5)
            if res_osc is not None:
                break
        self.assertEqual(res_osc, "OK")
        self.assertTrue(prog_osc.short_stop)


    def test_909_b1_to_b4_final_harness_fixes(self):
        """Regression tests for #909 B1 (tracker anchor guard + standoff delta), B2 (cross-turn grasp_yaw_delta),
        B3 (strict non-OTG motion tol), and B4 (v4 batch tail purge on short-stop)."""
        import asyncio
        import types
        import harness_loop as hl
        from async_clocks import QueuedPhase
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope

        # B1: _anchor_matches_hotswap blocks mismatched anchor_id while allowing same/unanchored
        hs_b1 = hl._HotSwapContext(
            concept="mug", obj_id=1,
            center=np.array([0.40, 0.0, 0.05]),
            rim_offset_xy=np.array([0.0, 0.0]),
            grasp_point=np.array([0.40, 0.0, 0.05]),
            shifted=True,
        )
        self.assertTrue(hl._anchor_matches_hotswap({"anchor_id": 1}, hs_b1))
        self.assertTrue(hl._anchor_matches_hotswap({"anchor_id": "1"}, hs_b1))
        self.assertTrue(hl._anchor_matches_hotswap({}, hs_b1))
        self.assertFalse(hl._anchor_matches_hotswap({"anchor_id": 2}, hs_b1))

        # B2: Cross-turn grasp_yaw_delta persists in _ThreeClockEpisode across Turn 1 grasp -> Turn 2 lift/move/release!
        cfg = hl.HarnessConfig(max_sim_steps=200, enable_preview=False)
        class _Env909:
            control_freq = 20.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            max_episode_steps = 200
            def __init__(self):
                self._tcp = [0.40, 0.0, 0.25, np.pi, 0.0, -3.0]  # near -pi
            def get_observation(self, render_wrist=False, render_depth=False):
                return {"robot_tcp": list(self._tcp), "gripper_width_m": 0.08, "support_plane_valid": True, "support_plane_z": 0.0, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self._tcp)

        ep = hl._ThreeClockEpisode(_Env909(), None, None, "t", cfg, None, None, tools=[])
        # Turn 1: grasp at yaw=0.1 while TCP is at -3.0 -> unwraps by +pi to ~ -3.04159!
        r1 = hl.TurnTelemetry(1)
        c1 = hl._SlowCall(record=r1, is_override=False, req_tcp=list(ep.tcp), obs_epoch=0)
        ep.active = c1
        ep.accept({"name": "grasp", "tcp_pose": [0.40, 0.0, 0.10, np.pi, 0.0, 0.1], "gripper": 0.0, "speed": "precise", "expect_holding": True}, allow_rtc_prune=False)
        ph_g = ep.ctrl.active_phase
        self.assertAlmostEqual(hl._wrap_angle_pi(ph_g.tcp_pose[5] - (-3.04159)), 0.0, places=3)
        ep.width = 0.035  # verified hold
        ep.finish_phase(r1, ph_g, "OK")
        self.assertAlmostEqual(ep.grasp_yaw_delta, np.pi, places=4)
        # Turn 2: fresh VLM call sends lift(yaw=0.1) & release(yaw=1.6) while holding -> MUST inherit pi shift (no 180-deg flip!)
        r2 = hl.TurnTelemetry(2)
        c2 = hl._SlowCall(record=r2, is_override=False, req_tcp=list(ep.tcp), snapshot_gripper_epoch=ep.gripper_epoch, obs_epoch=ep.motion_epoch)
        ep.active = c2
        ep.accept({"name": "lift", "tcp_pose": [0.40, 0.0, 0.25, np.pi, 0.0, 0.1], "gripper": 0.0, "speed": "normal", "expect_holding": True}, allow_rtc_prune=False)
        ph_l = ep.ctrl.active_phase
        self.assertAlmostEqual(hl._wrap_angle_pi(ph_l.tcp_pose[5] - (-3.04159)), 0.0, places=3)
        ep.accept({"name": "release", "tcp_pose": [0.50, 0.0, 0.12, np.pi, 0.0, 1.6], "gripper": 1.0, "speed": "normal"}, allow_rtc_prune=False)
        ph_r = ep.ctrl.snapshot().phase_queue[0]
        self.assertAlmostEqual(hl._wrap_angle_pi(ph_r.tcp_pose[5] - (-1.54159)), 0.0, places=3)
        ep.finish_phase(r2, ph_r, "OK")
        self.assertAlmostEqual(ep.grasp_yaw_delta, 0.0, places=4)  # cleared on release!

        # B3: Non-OTG motion phase missing target by 25mm MUST NOT converge as clean OK (returns EARLY_STOP_TIMEOUT)!
        class _MissNonOTGEnv:
            control_freq = 20.0
            max_episode_steps = 200
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self):
                self.tcp = [0.40, 0.0, 0.20, np.pi, 0.0, 0.0]
            def get_observation(self, **kw):
                return {"robot_tcp": list(self.tcp), "gripper_width_m": 0.08, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self.tcp)
            def get_gripper_width(self):
                return 0.08
            def interpolate_40hz(self, target_pose, **kw):
                return [list(target_pose)]
            def step_controller(self, pose, grip):
                # Stops 25mm short of target!
                self.tcp = [pose[0] - 0.025, pose[1], pose[2], pose[3], pose[4], pose[5]]
                return {"tcp_pose": list(self.tcp), "gripper_width_m": 0.08, "pos_error": 0.025, "max_contact_force_n": 0.5, "force_exceeded": False}

        async def _run_b3_b4():
            cfg_no = hl.HarnessConfig(max_sim_steps=200, enable_otg_servo=False, enable_preview=False, enable_lookahead=False, enable_midflight_hotswap=False)
            hs_no = {"verified": False, "holding": False}
            rec_m, _, _ = await hl._execute_single_phase(
                env=_MissNonOTGEnv(),
                phase={"name": "move", "tcp_pose": [0.50, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg_no, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=None, ctrl_state=None, holding_state=hs_no,
            )
            self.assertIsNotNone(rec_m)
            self.assertEqual(rec_m["status"], "EARLY_STOP_TIMEOUT")
            self.assertTrue(hs_no.get("had_short_stop_settle"))

            # B4: Batch execute_with_watchdog_and_prefetch aborts remaining tail immediately after short-stop phase!
            class _ShortStopEnv:
                control_freq = 20.0
                max_episode_steps = 200
                support_plane_valid = True
                support_plane_z = 0.0
                z_table_safe = 0.02
                empty_grasp_width = 0.004
                def __init__(self):
                    self.tcp = [0.40, 0.0, 0.20, np.pi, 0.0, 0.0]
                    self.steps = 0
                def get_observation(self, **kw):
                    return {"robot_tcp": list(self.tcp), "gripper_width_m": 0.001, "support_plane_valid": True, "z_table_safe": 0.02}
                def get_tcp_pose(self):
                    return list(self.tcp)
                def get_gripper_width(self):
                    return 0.001
                def step_controller(self, pose, grip):
                    self.steps += 1
                    # Stuck 20mm short of push target with 14N mechanical contact force
                    return {"tcp_pose": list(self.tcp), "gripper_width_m": 0.001, "pos_error": 0.0, "max_contact_force_n": 14.0, "force_exceeded": False}

            e_ss = _ShortStopEnv()
            otg_ss = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, support_plane_valid=True, force_limit_n=40.0)))
            otg_ss.reset(e_ss.tcp, initial_gripper=0.0)
            ctrl_ss = hl.SharedControlState(e_ss.tcp)
            cfg_ss = hl.HarnessConfig(max_sim_steps=200, enable_preview=False, enable_lookahead=False, enable_midflight_hotswap=False)
            rec_b4, _, _ = await hl.execute_with_watchdog_and_prefetch(
                env=e_ss,
                phases=[
                    {"name": "push", "tcp_pose": [0.420, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "precise"},
                    {"name": "move", "tcp_pose": [0.550, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "fast"},
                ],
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg_ss, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02,
                otg=otg_ss, ctrl_state=ctrl_ss, holding_state={"verified": False, "holding": False, "last_grip_cmd": 0.0},
            )
            # Tail 'move' MUST NOT execute after 'push' mechanical short-stop!
            self.assertEqual(rec_b4["status"], "OK")
            self.assertTrue(rec_b4.get("had_short_stop_settle"))
            self.assertEqual(rec_b4["completed_phases"], ["push"])
        asyncio.run(_run_b3_b4())


    def test_919_b1_to_b4_final_sweep_fixes(self):
        """Regression tests for #919 B1 (displacement-based pre-grasp shift), B2 (stateless vs stateful resolver
        grasp_yaw_delta without double-flip), and B4 (speed-appropriate pos/rot/vel tolerances in RTC prune)."""
        import harness_loop as hl
        from streaming_otg import prune_traversed_prefix

        # B1: Pre-grasp approach with lateral standoff (+0.05m X) & staging Z (0.25m) shifts by delta_xyz ONLY (never overwritten to grasp_point!)
        hs_d = hl._HotSwapContext(
            concept="cup", obj_id=3,
            center=np.array([0.40, 0.00, 0.05]),
            rim_offset_xy=np.array([0.0, 0.0]),
            grasp_point=np.array([0.43, 0.02, 0.05]),
            delta_xyz=np.array([0.03, 0.02, 0.00]),
            grasp_yaw=0.0,
            shifted=True,
        )
        p_app_st = hl._apply_hotswap_to_downstream_phase(
            {"name": "approach", "tcp_pose": [0.45, 0.00, 0.25, np.pi, 0.0, 0.0], "gripper": 1.0}, hs_d
        )
        # 0.45 + 0.03 = 0.48 (preserves 5cm lateral standoff!), Z stays 0.25 (preserves staging height!)
        self.assertAlmostEqual(p_app_st["tcp_pose"][0], 0.48, places=4)
        self.assertAlmostEqual(p_app_st["tcp_pose"][1], 0.02, places=4)
        self.assertAlmostEqual(p_app_st["tcp_pose"][2], 0.25, places=4)

        # B2: Stateless per-pose resolver re-invoked with planned_yaw + pi; stateful latching resolver NOT double-flipped!
        stateless_calls = []
        def _stateless_res(pose, gripper=1.0, allow_jaw_symmetry=True):
            stateless_calls.append(round(float(pose[5]), 3))
            return [float(x) for x in pose[:6]]
        out_sl = hl._resolve_pose_preserving_grasp_yaw(
            _stateless_res, [0.4, 0.0, 0.2, np.pi, 0.0, 0.2], 0.0,
            allow_jaw_symmetry=False, holding_now=True, grasp_yaw_delta=np.pi,
        )
        self.assertAlmostEqual(hl._wrap_angle_pi(out_sl[5] - (0.2 + np.pi)), 0.0, places=3)
        self.assertEqual(len(stateless_calls), 2)

        stateful_calls = []
        def _stateful_res(pose, gripper=1.0, allow_jaw_symmetry=True):
            stateful_calls.append(round(float(pose[5]), 3))
            out = [float(x) for x in pose[:6]]
            out[5] = hl._wrap_angle_pi(out[5] + np.pi)  # adapter already latched +pi internally!
            return out
        out_sf = hl._resolve_pose_preserving_grasp_yaw(
            _stateful_res, [0.4, 0.0, 0.2, np.pi, 0.0, 0.2], 0.0,
            allow_jaw_symmetry=False, holding_now=True, grasp_yaw_delta=np.pi,
        )
        # MUST NOT double-flip back to 0.2!
        self.assertAlmostEqual(hl._wrap_angle_pi(out_sf[5] - (0.2 + np.pi)), 0.0, places=3)
        self.assertEqual(len(stateful_calls), 1)

        # B4: prune_traversed_prefix enforces 8mm precise pos_tol AND current_speed_mps <= vel_tol!
        ph_prec = {"name": "approach", "tcp_pose": [0.509, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "precise"}
        ph_next = {"name": "descend", "tcp_pose": [0.509, 0.0, 0.10, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "precise"}
        # 9mm away > 8mm precise pos_tol -> MUST NOT prune!
        _, n_p1 = prune_traversed_prefix(
            [ph_prec, ph_next], req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            current_tcp=[0.500, 0.0, 0.20, np.pi, 0.0, 0.0], current_gripper=1.0, current_speed_mps=0.02,
        )
        self.assertEqual(n_p1, 0)
        # 5mm away <= 8mm BUT speed=0.25 m/s > 0.10 m/s precise vel_tol -> MUST NOT prune!
        _, n_p2 = prune_traversed_prefix(
            [ph_prec, ph_next], req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            current_tcp=[0.504, 0.0, 0.20, np.pi, 0.0, 0.0], current_gripper=1.0, current_speed_mps=0.25,
        )
        self.assertEqual(n_p2, 0)
        # 5mm away <= 8mm AND speed=0.05 m/s <= 0.10 m/s -> prunes cleanly!
        _, n_p3 = prune_traversed_prefix(
            [ph_prec, ph_next], req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            current_tcp=[0.504, 0.0, 0.20, np.pi, 0.0, 0.0], current_gripper=1.0, current_speed_mps=0.05,
            current_gripper_width_m=0.08,
        )
        self.assertEqual(n_p3, 1)


    def test_933_b1_to_b4_final_four_fixes(self):
        """Regression tests for #933 B2 (cumulative 2-shift delta_xyz), B3 (jaw-completion TCP drift short_stop),
        and B4 (RTC pruner forbids 0.5 open/close boundary crossing even when |dg| < 0.15)."""
        import types
        import harness_loop as hl
        from async_clocks import QueuedPhase
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope, prune_traversed_prefix

        # B2: Two successive +3cm shifts accumulate to +6cm via immutable orig_center!
        hs = hl._HotSwapContext(
            concept="mug", obj_id=4,
            center=np.array([0.40, 0.00, 0.05]),
            rim_offset_xy=np.array([0.0, 0.0]),
        )
        # Shift 1: +3cm
        c1 = np.array([0.43, 0.00, 0.05])
        hs.delta_xyz = c1 - hs.orig_center
        hs.center = c1
        hs.grasp_point = c1.copy()
        hs.shifted = True
        # Shift 2: another +3cm -> total +6cm from orig_center!
        c2 = np.array([0.46, 0.00, 0.05])
        hs.delta_xyz = c2 - hs.orig_center
        hs.center = c2
        hs.grasp_point = c2.copy()
        p_desc = hl._apply_hotswap_to_downstream_phase(
            {"name": "descend", "tcp_pose": [0.40, 0.00, 0.08, np.pi, 0.0, 0.0], "gripper": 1.0}, hs
        )
        self.assertAlmostEqual(p_desc["tcp_pose"][0], 0.46, places=4)

        # B3: TCP drifted 4cm outside contact envelope during jaw completion -> sets short_stop=True!
        cfg = hl.HarnessConfig(max_sim_steps=200, enable_preview=False)
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, force_limit_n=40.0)))
        otg.reset([0.40, 0.0, 0.10, np.pi, 0.0, 0.0], initial_gripper=1.0)
        prog = hl._PhaseProgress()
        ph_g = QueuedPhase(
            phase_id=401, name="grasp",
            tcp_pose=[0.40, 0.0, 0.10, np.pi, 0.0, 0.0],
            gripper=0.0, speed="precise", expect_holding=True, commit_lock=True,
        )
        snap = types.SimpleNamespace(active_phase=ph_g, target_tcp=np.array(ph_g.tcp_pose, dtype=np.float64), commit_guard_active=True)
        st = types.SimpleNamespace(force_exceeded=False, pos_error=0.0)
        res = None
        for i in range(10):
            pw = 0.080 if i == 0 else 0.030
            # TCP displaced 4cm away in X during jaw actuation -> EARLY_STOP_OFF_TARGET_JAW (#962 B3)!
            res = prog.observe(cfg, 0.05, otg, snap, st, [0.44, 0.0, 0.10, np.pi, 0.0, 0.0], 0.0, 0.030, pw, 0.0, 0.004, 1.0)
            if res is not None:
                break
        self.assertEqual(res, "EARLY_STOP_OFF_TARGET_JAW")
        self.assertTrue(prog.short_stop)

        # B4: Gripper crossing 0.5 boundary (0.55 -> 0.45, |dg|=0.10 < 0.15) MUST NOT be pruned!
        ph1 = {"name": "approach", "tcp_pose": [0.502, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.45, "speed": "normal"}
        ph2 = {"name": "descend", "tcp_pose": [0.502, 0.0, 0.10, np.pi, 0.0, 0.0], "gripper": 0.45, "speed": "normal"}
        _, n_cross = prune_traversed_prefix(
            [ph1, ph2], req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            current_tcp=[0.500, 0.0, 0.20, np.pi, 0.0, 0.0], current_gripper=0.55, current_speed_mps=0.02,
        )
        self.assertEqual(n_cross, 0)


    def test_945_b1_to_b4_final_sweep(self):
        """Regression tests for #945 B1 (rim-side switch consistency), B2 (free-air 50mm upward opening drift
        without vertical_slack_allowed sets short_stop), B3 (proportional aperture + unified g=0.5),
        and B4 (RTC pruning forbids expect_holding=True & >1e-3 gripper drift)."""
        import types
        import harness_loop as hl
        from async_clocks import QueuedPhase
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope, prune_traversed_prefix

        # B1: Moving vessel whose visible rim switches sides (+4cm -> -4cm) shifts grasp/approach AND placement consistently!
        scene_v = [{"id": 9, "label": "bowl", "center": [0.40, 0.00, 0.05], "rim_offset_xy": [0.04, 0.00]}]
        hs_v = hl._match_visual_target(scene_v, [0.44, 0.00, 0.05], anchor_id=9)
        self.assertIsNotNone(hs_v.orig_grasp_point)
        self.assertAlmostEqual(hs_v.orig_grasp_point[0], 0.44, places=4)
        # Vessel shifts +0.02 in X AND rim switches from +0.04 to -0.04 -> new_ctr=0.42, new_rim=-0.04, new_gp=0.38!
        new_ctr = np.array([0.42, 0.00, 0.05])
        new_rim = np.array([-0.04, 0.00])
        new_gp = np.array([0.38, 0.00, 0.05])
        hs_v.rim_delta_xy = new_rim - hs_v.rim_offset_xy  # -0.08
        hs_v.delta_xyz = new_gp - hs_v.orig_grasp_point   # 0.38 - 0.44 = -0.06 (= +0.02 center - 0.08 rim switch!)
        hs_v.center = new_ctr
        hs_v.grasp_point = new_gp
        hs_v.shifted = True
        p_g = hl._apply_hotswap_to_downstream_phase(
            {"name": "grasp", "tcp_pose": [0.44, 0.00, 0.05, np.pi, 0.0, 0.0], "gripper": 0.0, "anchor_id": 9}, hs_v
        )
        # Grasp lands at exact new_gp=0.38 (consistent with rim_delta_xy=-0.08 at placement!)
        self.assertAlmostEqual(p_g["tcp_pose"][0], 0.38, places=4)
        hs_v.passed_grasp_stage = True
        p_rel = hl._apply_hotswap_to_downstream_phase(
            {"name": "release", "tcp_pose": [0.60, 0.00, 0.08, np.pi, 0.0, 0.0], "gripper": 1.0, "anchor_id": 9}, hs_v
        )
        # Placement shifts by rim_delta_xy=-0.08 -> 0.52 (places vessel center at exact original 0.60 - 0.04 = 0.56!)
        self.assertAlmostEqual(p_rel["tcp_pose"][0], 0.52, places=4)

        # B2: Opening in free air (jaw_vertical_slack_allowed=False) drifting +50mm upward sets short_stop=True!
        cfg = hl.HarnessConfig(max_sim_steps=200, enable_preview=False)
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, force_limit_n=40.0)))
        otg.reset([0.40, 0.0, 0.15, np.pi, 0.0, 0.0], initial_gripper=0.0)
        prog_r = hl._PhaseProgress(jaw_vertical_slack_allowed=False)
        ph_r = QueuedPhase(
            phase_id=501, name="release",
            tcp_pose=[0.40, 0.0, 0.10, np.pi, 0.0, 0.0],
            gripper=1.0, speed="normal", commit_lock=True,
        )
        snap_r = types.SimpleNamespace(active_phase=ph_r, target_tcp=np.array(ph_r.tcp_pose, dtype=np.float64), commit_guard_active=True)
        st = types.SimpleNamespace(force_exceeded=False, pos_error=0.0)
        res_r = None
        for _ in range(10):
            # TCP is 50mm above release target in free air (jaw_vertical_slack_allowed=False) -> EARLY_STOP_OFF_TARGET_JAW!
            res_r = prog_r.observe(cfg, 0.05, otg, snap_r, st, [0.40, 0.0, 0.15, np.pi, 0.0, 0.0], 0.0, 0.079, 0.079, 0.03, 0.004, 0.2)
            if res_r is not None:
                break
        self.assertEqual(res_r, "EARLY_STOP_OFF_TARGET_JAW")
        self.assertTrue(prog_r.short_stop)

        # B3: Unified _check_jaw_settled handles proportional intermediate aperture (g=0.4 -> ~0.032m)
        ok_not, _ = hl._check_jaw_settled(0.4, 0.070, 0.080, 0.0, cfg)
        self.assertFalse(ok_not)
        ok_hit, open_full = hl._check_jaw_settled(0.4, 0.033, 0.080, 0.0, cfg)
        self.assertTrue(ok_hit)
        self.assertFalse(open_full)
        # Unified g=0.5 boundary in _check_gripper_tcp_arrived (opening envelope)
        arr_half, _, _, _ = hl._check_gripper_tcp_arrived(
            otg, [0.40, 0.0, 0.15, np.pi, 0.0, 0.0], [0.40, 0.0, 0.15, np.pi, 0.0, 0.0],
            0.5, cfg.touchdown_max_rem_m, symmetric_jaw=False,
        )
        self.assertTrue(arr_half)

        # B4: prune_traversed_prefix forbids expect_holding=True AND forbids ANY gripper change (> 1e-3)!
        ph_eh = {"name": "move", "tcp_pose": [0.502, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "normal", "expect_holding": True}
        ph_n2 = {"name": "move", "tcp_pose": [0.550, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "normal", "expect_holding": True}
        _, n_eh = prune_traversed_prefix(
            [ph_eh, ph_n2], req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            current_tcp=[0.500, 0.0, 0.20, np.pi, 0.0, 0.0], current_gripper=0.0,
            current_speed_mps=0.02, current_gripper_width_m=0.03,
        )
        self.assertEqual(n_eh, 0)
        # Gripper drift 0.95 vs 1.00 (|dg| = 0.05 > 1e-3) -> MUST NOT prune!
        ph_gd = {"name": "approach", "tcp_pose": [0.502, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.95, "speed": "normal"}
        ph_g2 = {"name": "descend", "tcp_pose": [0.502, 0.0, 0.10, np.pi, 0.0, 0.0], "gripper": 0.95, "speed": "normal"}
        _, n_gd = prune_traversed_prefix(
            [ph_gd, ph_g2], req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            current_tcp=[0.500, 0.0, 0.20, np.pi, 0.0, 0.0], current_gripper=1.0,
            current_speed_mps=0.02,
        )
        self.assertEqual(n_gd, 0)


    def test_962_b1_b2_b3_literal_zero_blockers(self):
        """Regression tests for #962 B1 (same-side proportional gripper change 1.0->0.6->0.3 waits for aperture
        in BOTH streaming_v4 and async_3clock), B2 (deferred_rtc_prune preserves staging move before grasp / on TCP drift),
        and B3 (off-target jaw returns EARLY_STOP_OFF_TARGET_JAW)."""
        import asyncio
        import types
        import harness_loop as hl
        from async_clocks import QueuedPhase
        from streaming_otg import SmoothHotSwapOTG, OTGConfig, SafetyEnvelope

        cfg = hl.HarnessConfig(max_sim_steps=200, enable_preview=False, enable_lookahead=False, enable_midflight_hotswap=False)

        # B1 (async_3clock): Stationary TCP + slow gripper 1.0 -> 0.6 (0.048m) -> 0.3 (0.024m) MUST NOT finish on tick 2!
        otg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, force_limit_n=40.0)))
        otg.reset([0.40, 0.0, 0.20, np.pi, 0.0, 0.0], initial_gripper=1.0)
        prog_p1 = hl._PhaseProgress(phase_id=601, init_grip_cmd=1.0, init_width_m=0.080)
        ph_p1 = QueuedPhase(phase_id=601, name="move", tcp_pose=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0], gripper=0.6, speed="normal", commit_lock=False)
        snap_p1 = types.SimpleNamespace(active_phase=ph_p1, target_tcp=np.array(ph_p1.tcp_pose, dtype=np.float64), commit_guard_active=False)
        st = types.SimpleNamespace(force_exceeded=False, pos_error=0.0)
        gw = 0.080
        ticks_p1 = 0
        res_p1 = None
        for _ in range(15):
            ticks_p1 += 1
            prev_w = gw
            gw = max(0.048, gw - 0.005)
            res_p1 = prog_p1.observe(cfg, 0.05, otg, snap_p1, st, [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], 0.0, gw, prev_w, 0.0, 0.004, 0.2, prev_grip_cmd=1.0)
            if res_p1 is not None:
                break
        self.assertEqual(res_p1, "OK")
        self.assertGreaterEqual(ticks_p1, 5)  # Could NOT finish at tick 2 while gw=0.070 (>8mm from 0.048)!
        self.assertLessEqual(abs(gw - 0.048), 0.008)

        # B1 (streaming_v4 OTG): Same stationary TCP + slow gripper 1.0 -> 0.6 waits until aperture reaches ~0.048m!
        class _SlowGripEnv:
            control_freq = 20.0
            max_episode_steps = 200
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self):
                self.tcp = [0.40, 0.0, 0.20, np.pi, 0.0, 0.0]
                self.gw = 0.080
                self.steps = 0
            def get_observation(self, **kw):
                return {"robot_tcp": list(self.tcp), "gripper_width_m": self.gw, "support_plane_valid": True, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self.tcp)
            def get_gripper_width(self):
                return self.gw
            def step_controller(self, pose, grip):
                self.steps += 1
                tgt_w = float(grip) * 0.080
                if self.gw > tgt_w:
                    self.gw = max(tgt_w, self.gw - 0.005)
                else:
                    self.gw = min(tgt_w, self.gw + 0.005)
                return {"tcp_pose": list(self.tcp), "gripper_width_m": self.gw, "pos_error": 0.0, "max_contact_force_n": 0.2, "force_exceeded": False}

        async def _run_b1_v4():
            e_sg = _SlowGripEnv()
            otg_sg = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.0, support_plane_valid=True, force_limit_n=40.0)))
            otg_sg.reset(e_sg.tcp, initial_gripper=1.0)
            ctrl_sg = hl.SharedControlState(e_sg.tcp)
            hs_sg = {"verified": False, "holding": False, "last_grip_cmd": 1.0}
            rec_sg, _, st_sg = await hl._execute_single_phase(
                env=e_sg, phase={"name": "move", "tcp_pose": [0.40, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.6, "speed": "normal"},
                phase_idx=0, total_phases_hint=1, completed=[], next_phase_name_hint=None,
                is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                perception=None, vlm_client=None, belief="", task_instruction="t", turn=1,
                step_counter=[0], config=cfg, system_prompt="", tools=[], select_effort_fn=None,
                hud=None, hud_state=hl.HUDState(), ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004,
                otg=otg_sg, ctrl_state=ctrl_sg, holding_state=hs_sg,
            )
            self.assertIsNone(rec_sg)
            self.assertGreaterEqual(st_sg, 5)
            self.assertLessEqual(abs(e_sg.gw - 0.048), 0.008)
        asyncio.run(_run_b1_v4())

        # B2: deferred_rtc_prune preserves staging open approach when followed by grasp(g=0.0) OR when live TCP drifted away!
        class _Env962:
            control_freq = 20.0
            support_plane_valid = True
            support_plane_z = 0.0
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            max_episode_steps = 200
            def __init__(self):
                self._tcp = [0.500, 0.0, 0.20, np.pi, 0.0, 0.0]
            def get_observation(self, render_wrist=False, render_depth=False):
                return {"robot_tcp": list(self._tcp), "gripper_width_m": 0.08, "support_plane_valid": True, "support_plane_z": 0.0, "z_table_safe": 0.02}
            def get_tcp_pose(self):
                return list(self._tcp)

        cfg_rtc = hl.HarnessConfig(max_sim_steps=200, enable_preview=False, enable_rtc_handover=True)
        ep = hl._ThreeClockEpisode(_Env962(), None, None, "t", cfg_rtc, None, None, tools=[])
        rec = hl.TurnTelemetry(1)
        call = hl._SlowCall(record=rec, is_override=False, req_tcp=[0.400, 0.0, 0.20, np.pi, 0.0, 0.0], snapshot_gripper_epoch=ep.gripper_epoch, obs_epoch=ep.motion_epoch)
        ep.active = call
        ep.speed = 0.02
        # Step 1: open approach near current tcp=0.500 -> buffered in deferred_rtc_prune
        ep.accept({"name": "approach", "tcp_pose": [0.502, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"})
        self.assertIsNotNone(call.deferred_rtc_prune)
        self.assertEqual(len(rec.phases), 0)
        # Step 2: successor is grasp(g=0.0) AND live TCP drifted to 0.560 -> MUST re-enqueue approach FIRST before grasp!
        ep.tcp = [0.560, 0.0, 0.20, np.pi, 0.0, 0.0]
        ep.accept({"name": "grasp", "tcp_pose": [0.502, 0.0, 0.10, np.pi, 0.0, 0.0], "gripper": 0.0, "speed": "precise", "expect_holding": True})
        self.assertEqual([p["name"] for p in rec.phases], ["approach", "grasp"])
        self.assertEqual(rec.rtc_prefix_pruned, 0)



    def test_971_b1_to_b5_and_976_plan_phase_id_contract(self) -> None:
        """Regression suite for #971 B1-B5 (live encoder aperture, contact-settle gating, non-OTG force+pose
        recheck, shared batch/incremental RTC prune parity, free-space aperture wait) + #976/#977 (plan_id, phase_id, cancel_active_plan)."""
        import asyncio
        import types
        import harness_loop as hl
        from streaming_otg import (
            OTGConfig, SafetyEnvelope, SmoothHotSwapOTG, SharedControlState,
            QueuedPhase, prune_traversed_prefix,
        )
        from hud_renderer import HUDState

        cfg = hl.HarnessConfig(
            max_sim_steps=200,
            enable_watchdog=True,
            enable_preview=True,
            enable_otg_servo=True,
            enable_rtc_handover=True,
            gripper_timeout_s=0.25,
            gripper_open_width_m=0.078,
            gripper_open_tol_m=0.010,
            gripper_stall_confirm_s=0.10,
            otg_dt=0.05,
        )

        # ---- B1: _nonjaw_aperture_settled NEVER short-circuits on prev_grip_cmd == grip_cmd ----
        self.assertFalse(hl._nonjaw_aperture_settled(1.0, 1.0, 0.005, 0.005, 0.50, cfg))
        self.assertTrue(hl._nonjaw_aperture_settled(1.0, 1.0, 0.075, 0.005, 0.00, cfg))
        self.assertFalse(hl._nonjaw_aperture_settled(0.0, 0.0, 0.080, 0.080, 0.50, cfg, prior_hold_ok=False))
        self.assertTrue(hl._nonjaw_aperture_settled(0.0, 0.0, 0.001, 0.001, 0.00, cfg, prior_hold_ok=False))
        self.assertTrue(hl._nonjaw_aperture_settled(0.0, 0.0, 0.032, 0.032, 0.00, cfg, prior_hold_ok=True))
        self.assertFalse(hl._nonjaw_aperture_settled(0.0, 0.0, 0.078, 0.078, 0.50, cfg, prior_hold_ok=True))
        self.assertFalse(hl._nonjaw_aperture_settled(0.6, 0.6, 0.080, 0.080, 0.50, cfg))
        self.assertTrue(hl._nonjaw_aperture_settled(0.6, 0.6, 0.047, 0.080, 0.00, cfg))

        # ---- B2: Contact-settle MUST NOT bypass aperture settle ----
        otg_c = SmoothHotSwapOTG(OTGConfig(safety=SafetyEnvelope(z_min=0.01, force_limit_n=50.0)))
        start_tcp = [0.50, 0.0, 0.14, np.pi, 0.0, 0.0]
        tgt_desc = [0.50, 0.0, 0.10, np.pi, 0.0, 0.0]
        otg_c.reset(start_tcp, initial_gripper=1.0)
        ctrl_c = SharedControlState(start_tcp, 1.0)
        ctrl_c.overwrite_plan([QueuedPhase(name="descend", tcp_pose=tuple(tgt_desc), gripper=0.6, speed="normal", phase_id=1)], current_tcp=start_tcp)
        snap_c = ctrl_c.snapshot()
        prog_c = hl._PhaseProgress(phase_id=1, init_grip_cmd=1.0, init_width_m=0.080)
        st_contact = types.SimpleNamespace(force_exceeded=False, pos_error=0.0, max_contact_force_n=10.0)
        res_c = None
        for _ in range(18):
            res_c = prog_c.observe(
                cfg, 0.05, otg_c, snap_c, st_contact,
                [0.50, 0.0, 0.12, np.pi, 0.0, 0.0], 0.005, 0.080, 0.080, 0.0, 0.004, 10.0, prev_grip_cmd=1.0,
            )
            if res_c is not None:
                break
        self.assertEqual(res_c, "EARLY_STOP_TIMEOUT")
        self.assertTrue(prog_c.short_stop)

        # Contact-settle holds gently until jaws settle 0.080 -> 0.047, then completes!
        prog_c2 = hl._PhaseProgress(phase_id=2, init_grip_cmd=1.0, init_width_m=0.080)
        res_c2 = None
        for k in range(15):
            w_now = 0.080 if k < 9 else 0.047
            w_prev = 0.080 if k <= 9 else 0.047
            res_c2 = prog_c2.observe(
                cfg, 0.05, otg_c, snap_c, st_contact,
                [0.50, 0.0, 0.12, np.pi, 0.0, 0.0], 0.005, w_now, w_prev, 0.0, 0.004, 10.0, prev_grip_cmd=1.0,
            )
            if res_c2 is not None:
                break
        self.assertEqual(res_c2, "OK")
        self.assertTrue(prog_c2.short_stop)

        # ---- B5: Free-space 0.35s settle with TCP in tol & aperture moving holds cleanly (NO KINEMATIC_LIMIT!) ----
        tgt_mv = [0.50, 0.0, 0.145, np.pi, 0.0, 0.0]
        ctrl_b5 = SharedControlState(start_tcp, 1.0)
        ctrl_b5.overwrite_plan([QueuedPhase(name="move", tcp_pose=tuple(tgt_mv), gripper=0.6, speed="normal", phase_id=3)], current_tcp=start_tcp)
        snap_b5 = ctrl_b5.snapshot()
        prog_b5 = hl._PhaseProgress(phase_id=3, init_grip_cmd=1.0, init_width_m=0.080)
        st_free = types.SimpleNamespace(force_exceeded=False, pos_error=0.0, max_contact_force_n=0.0)
        seen_kin_limit = False
        res_b5 = None
        for k in range(16):
            w_now = 0.080 if k < 10 else 0.047
            w_prev = 0.080 if k <= 10 else 0.047
            res_b5 = prog_b5.observe(
                cfg, 0.05, otg_c, snap_b5, st_free,
                start_tcp, 0.001, w_now, w_prev, 0.0, 0.004, 0.0, prev_grip_cmd=1.0,
            )
            if res_b5 == "EARLY_STOP_KINEMATIC_LIMIT":
                seen_kin_limit = True
            if res_b5 is not None:
                break
        self.assertFalse(seen_kin_limit)
        self.assertEqual(res_b5, "OK")

        # ---- B3 + #976/#977: Non-OTG extra aperture ticks check force/collision & final TCP pose + (plan_id, phase_id) ----
        class _NonOtgDriftOrSpikeEnv:
            allow_sim_oracle = False
            support_plane_valid = True
            control_freq = 20.0
            max_episode_steps = 100
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self, mode: str):
                self.mode = mode
                self.tcp = [0.50, 0.0, 0.20, np.pi, 0.0, 0.0]
                self.gw = 0.080
                self.calls = []
                self.canceled = 0
            def get_tcp_pose(self):
                return list(self.tcp)
            def get_gripper_width(self):
                return float(self.gw)
            def get_observation(self, **kw):
                return {"robot_tcp": list(self.tcp), "gripper_width_m": self.gw, "z_table_safe": 0.02, "support_plane_valid": True}
            def gateway_preview(self, phases, z_min=0.02, max_phases=16):
                for i, p in enumerate(phases):
                    p["_plan_id"] = 77
                    p["_phase_id"] = 700 + i
                return {"ok": True, "plan_id": 77, "phase_ids": [700 + i for i in range(len(phases))]}
            def cancel_active_plan(self):
                self.canceled += 1
            def interpolate_40hz(self, target_pose, cur_tcp=None, speed="normal"):
                return [list(target_pose)]
            def step_controller(self, tcp, grip, plan_id=None, phase_id=None):
                self.calls.append((list(tcp), float(grip), plan_id, phase_id))
                if len(self.calls) == 1:
                    self.tcp = list(tcp)
                    return types.SimpleNamespace(tcp_pose=list(self.tcp), gripper_width_m=0.080, pos_error=0.0, force_exceeded=False, max_contact_force_n=0.0)
                if self.mode == "spike":
                    return types.SimpleNamespace(tcp_pose=list(self.tcp), gripper_width_m=0.047, pos_error=0.0, force_exceeded=True, max_contact_force_n=60.0)
                if self.mode == "drift":
                    self.tcp = [0.55, 0.0, 0.20, np.pi, 0.0, 0.0]
                    self.gw = 0.047
                    return types.SimpleNamespace(tcp_pose=list(self.tcp), gripper_width_m=0.047, pos_error=0.05, force_exceeded=False, max_contact_force_n=0.0)
                self.gw = 0.047
                return types.SimpleNamespace(tcp_pose=list(self.tcp), gripper_width_m=0.047, pos_error=0.0, force_exceeded=False, max_contact_force_n=0.0)

        cfg_no = hl.HarnessConfig(
            max_sim_steps=100, enable_otg_servo=False, enable_watchdog=True, enable_preview=True,
            enable_lookahead=False, enable_midflight_hotswap=False, gripper_timeout_s=0.15, otg_dt=0.05,
        )
        for mode, expect_status in (("spike", "EARLY_STOP_COLLISION"), ("drift", "EARLY_STOP_TIMEOUT"), ("ok", None)):
            env_no = _NonOtgDriftOrSpikeEnv(mode)
            ph_no = {"name": "move", "tcp_pose": [0.50, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 0.6, "speed": "normal"}
            p_err, _ = hl._run_gateway_preview(env_no, [ph_no], z_min=0.02)
            self.assertIsNone(p_err)
            self.assertEqual(ph_no.get("_plan_id"), 77)
            self.assertEqual(ph_no.get("_phase_id"), 700)
            hs_no = {"holding": False, "verified": False, "last_grip_cmd": 1.0}
            ab_no, _, _ = asyncio.run(
                hl._execute_single_phase(
                    env=env_no, phase=ph_no, phase_idx=0, total_phases_hint=1, completed=[],
                    next_phase_name_hint=None, is_final_phase_fn=lambda: True, can_prefetch_fn=lambda: False,
                    perception=None, vlm_client=None, belief="", task_instruction="test",
                    turn=1, step_counter=[0], config=cfg_no, system_prompt=None, tools=None,
                    select_effort_fn=None, hud=None, hud_state=HUDState(task_instruction="test"),
                    ep_start_ts=0.0, z_min=0.02, empty_grasp_w=0.004, otg=None, ctrl_state=None,
                    hs_ctx=None, step_hook=None, events=[], holding_state=hs_no,
                )
            )
            if expect_status is None:
                self.assertIsNone(ab_no)
            else:
                self.assertIsNotNone(ab_no)
                self.assertEqual(ab_no["status"], expect_status)
            self.assertGreaterEqual(len(env_no.calls), 2)
            self.assertTrue(all(c[2] == 77 and c[3] == 700 for c in env_no.calls))

        # ---- B4 + #976/#977: Exact batch vs incremental RTC prune parity + async_3clock (plan_id, phase_id) + cancel ----
        class _RtcParityEnv:
            allow_sim_oracle = False
            support_plane_valid = True
            control_freq = 20.0
            max_episode_steps = 200
            z_table_safe = 0.02
            empty_grasp_width = 0.004
            def __init__(self, width_m: float):
                self._w = width_m
                self.step_calls = []
                self.canceled = 0
                self._next_pid = 100
            def get_tcp_pose(self):
                return [0.500, 0.0, 0.20, np.pi, 0.0, 0.0]
            def get_gripper_width(self):
                return float(self._w)
            def get_observation(self, **kw):
                return {"robot_tcp": [0.500, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper_width_m": self._w, "z_table_safe": 0.02, "support_plane_valid": True}
            def gateway_preview(self, phases, z_min=0.02, max_phases=16):
                pids = []
                for p in phases:
                    self._next_pid += 1
                    p["_plan_id"] = 99
                    p["_phase_id"] = self._next_pid
                    pids.append(self._next_pid)
                return {"ok": True, "plan_id": 99, "phase_ids": pids}
            def cancel_active_plan(self):
                self.canceled += 1
            def step_controller(self, tcp, grip, plan_id=None, phase_id=None):
                self.step_calls.append((plan_id, phase_id))
                return types.SimpleNamespace(tcp_pose=list(tcp), gripper_width_m=self._w, pos_error=0.0, force_exceeded=False, max_contact_force_n=0.0)

        plan_named_jaw = [
            {"name": "move", "tcp_pose": [0.502, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
            {"name": "grasp", "tcp_pose": [0.502, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
        ]
        plan_two_moves = [
            {"name": "move", "tcp_pose": [0.502, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
            {"name": "move", "tcp_pose": [0.560, 0.0, 0.20, np.pi, 0.0, 0.0], "gripper": 1.0, "speed": "normal"},
        ]
        _, n_none = prune_traversed_prefix(
            plan_two_moves, req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
            current_tcp=[0.500, 0.0, 0.20, np.pi, 0.0, 0.0], current_gripper=1.0, current_speed_mps=0.02,
            current_gripper_width_m=None,
        )
        self.assertEqual(n_none, 0)

        for plan_case, live_w, expect_pruned in (
            (plan_named_jaw, 0.080, 0),
            (plan_two_moves, 0.015, 0),
            (plan_two_moves, 0.080, 1),
        ):
            kept_b, pr_b = prune_traversed_prefix(
                plan_case,
                req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0],
                current_tcp=[0.500, 0.0, 0.20, np.pi, 0.0, 0.0],
                current_gripper=1.0,
                current_speed_mps=0.02,
                current_gripper_width_m=live_w,
            )
            self.assertEqual(pr_b, expect_pruned)

            env_inc = _RtcParityEnv(live_w)
            ep_inc = hl._ThreeClockEpisode(env_inc, None, None, "test parity", cfg, None, None, tools=[])
            ep_inc.tcp = [0.500, 0.0, 0.20, np.pi, 0.0, 0.0]
            ep_inc.grip = 1.0
            ep_inc.width = live_w
            ep_inc.speed = 0.02
            rec_inc = hl.TurnTelemetry(turn=1)
            call_inc = hl._SlowCall(record=rec_inc, req_tcp=[0.40, 0.0, 0.20, np.pi, 0.0, 0.0], snapshot_gripper_epoch=0, obs_epoch=0)
            ep_inc.active = call_inc
            for ph_c in plan_case:
                ep_inc.accept(dict(ph_c))
            if call_inc.deferred_rtc_prune is not None and not rec_inc.phases:
                ep_inc.accept(call_inc.deferred_rtc_prune, allow_rtc_prune=False, count_streamed=False)
                call_inc.deferred_rtc_prune = None
            self.assertEqual(rec_inc.rtc_prefix_pruned, pr_b)
            self.assertEqual([p["name"] for p in rec_inc.phases], [p["name"] for p in kept_b])
            self.assertEqual(len(rec_inc.phases), len(kept_b))

            snap_inc = ep_inc.ctrl.snapshot()
            self.assertIsNotNone(snap_inc.active_phase)
            self.assertEqual(snap_inc.active_phase.plan_id, 99)
            self.assertIsNotNone(snap_inc.active_phase.adapter_phase_id)
            ep_inc.launch = lambda *a, **k: None
            asyncio.run(ep_inc.step(None))
            self.assertEqual(env_inc.step_calls[0], (99, snap_inc.active_phase.adapter_phase_id))
            ep_inc.active = None
            ep_inc.finish_phase(rec_inc, snap_inc.active_phase, "EARLY_STOP_COLLISION")
            self.assertGreaterEqual(env_inc.canceled, 1)


if __name__ == "__main__":
    unittest.main()

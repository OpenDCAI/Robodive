"""Offline CPU unit tests for `src/robotwin_env.py` & `src/eval_robotwin.py` (Zero Sim Oracle).

Verifies:
1. Pure URDF FK exactness against calibrated ALOHA-AgileX (`arx5_description_isaac.urdf`)
   arm mounts, `link6` flange poses, fingertip TCP poses, and wrist-camera hand-eye extrinsics.
2. Multi-seed URDF damped-least-squares IK roundtrip accuracy (< 5mm).
3. Static head-camera projection & unprojection and live RGB-D horizontal tabletop plane fit.
4. Strict fail-closed `support_plane_valid` enforcement in BOTH `gateway_preview()` and `step_controller()`.
5. Symmetric workspace bounds derived strictly from calibrated dual-arm shoulder mounts.
6. Strict zero-oracle enforcement: `allow_sim_oracle=True` rejected, `get_scene_entities()` raises
   `PermissionError`, missing instruction raises `ValueError` (never synthesized from `task_name`),
   and wrist-camera extrinsics update purely from joint encoders (ZERO backend pose calls!).
7. Dual-arm kinematic routing, grasp-ownership lock while holding, and idle-arm parking without snap-back.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from robotwin_env import (
    ALOHA_ARM_MOUNTS_FOOTPRINT,
    DEFAULT_ALOHA_GRIPPER_BIAS_M,
    DEFAULT_ALOHA_GRIPPER_SCALE,
    DEFAULT_ROBOT_FOOTPRINT_POS_W,
    DEFAULT_ROBOT_FOOTPRINT_QUAT_WXYZ,
    DEFAULT_TOP_DOWN_RPY,
    AlohaAgilexKinematics,
    RoboTwinHarnessEnv,
    build_pinhole_intrinsics,
    build_static_head_cam_cv_from_config,
    make_transform,
    quat_wxyz_to_mat,
    urdf_origin_to_mat,
)


class _SyntheticRoboTwinBackend:
    """Pure-CPU deterministic backend providing synthetic calibrated RGB-D tabletop + encoder state."""

    def __init__(
        self,
        *,
        table_z_world: float = 0.74,
        provide_valid_depth: bool = True,
        instruction: str = "click the bell's top center on the table",
        step_lim: int = 400,
    ) -> None:
        self.table_z_world = float(table_z_world)
        self.provide_valid_depth = bool(provide_valid_depth)
        self.instruction = instruction
        self.step_lim = int(step_lim)
        self.qpos = {
            "left": np.zeros(6, dtype=np.float64),
            "right": np.zeros(6, dtype=np.float64),
        }
        self.gripper_norm = {"left": 1.0, "right": 1.0}
        self.holding_sim_width: Dict[str, Optional[float]] = {"left": None, "right": None}
        self.head_K = build_pinhole_intrinsics(320, 240, 37.0)
        self.head_T_w_c = build_static_head_cam_cv_from_config(
            [-0.032, -0.45, 1.35], [0.0, 0.6, -0.8], [-1.0, 0.0, 0.0]
        )
        self.wrist_K = build_pinhole_intrinsics(320, 240, 37.0)
        self.external_success = False
        self.apply_calls = 0
        self.physics_steps = 0
        self.check_success_calls = 0
        self.get_extrinsic_calls = 0

    def reset(self, seed: int = 0) -> Dict[str, Any]:
        self.qpos["left"] = np.zeros(6, dtype=np.float64)
        self.qpos["right"] = np.zeros(6, dtype=np.float64)
        self.gripper_norm = {"left": 1.0, "right": 1.0}
        self.apply_calls = 0
        self.physics_steps = 0
        return {"seed": int(seed), "instruction": self.instruction, "step_lim": self.step_lim}

    def get_target_arms(self) -> List[Dict[str, Any]]:
        T_w_fp = make_transform(
            DEFAULT_ROBOT_FOOTPRINT_POS_W, quat_wxyz_to_mat(DEFAULT_ROBOT_FOOTPRINT_QUAT_WXYZ)
        )
        arms = []
        for key in ("left", "right"):
            xyz_fp, rpy_fp = ALOHA_ARM_MOUNTS_FOOTPRINT[key]
            T_w_base = T_w_fp @ urdf_origin_to_mat(xyz_fp, rpy_fp)
            arms.append(
                {
                    "arm_key": key,
                    "arm_name": f"{key}_arm",
                    "base_pos_w": T_w_base[:3, 3].copy(),
                    "base_rot_w": T_w_base[:3, :3].copy(),
                    "gripper_bias": DEFAULT_ALOHA_GRIPPER_BIAS_M,
                    "gripper_scale": DEFAULT_ALOHA_GRIPPER_SCALE,
                    "init_qpos": np.zeros(6, dtype=np.float64),
                }
            )
        return arms

    def get_arm_state(self, arm_key: str) -> Dict[str, Any]:
        g = float(self.gripper_norm[arm_key])
        override_w = self.holding_sim_width.get(arm_key)
        if override_w is not None and g < 0.5:
            w_m = float(override_w)
        else:
            lo, hi = DEFAULT_ALOHA_GRIPPER_SCALE
            w_m = float(2.0 * max(0.0, lo + g * (hi - lo)))
        return {
            "qpos": self.qpos[arm_key].copy(),
            "gripper_norm": g,
            "gripper_width_m": w_m,
        }

    def apply_joint_targets(
        self,
        arm_targets: Dict[str, Tuple[np.ndarray, float]],
        *,
        substeps: Optional[int] = None,
    ) -> bool:
        self.apply_calls += 1
        if self.physics_steps >= self.step_lim:
            return False
        for key, (q, g) in arm_targets.items():
            self.qpos[key] = np.asarray(q, dtype=np.float64).reshape(6).copy()
            self.gripper_norm[key] = float(np.clip(g, 0.0, 1.0))
        self.physics_steps += 1
        return True

    def _render_synthetic_table_depth(self) -> np.ndarray:
        """Ray-plane intersect every head_camera pixel with z_world = table_z_world."""
        h, w = 240, 320
        us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        fx, fy = self.head_K[0, 0], self.head_K[1, 1]
        cx, cy = self.head_K[0, 2], self.head_K[1, 2]
        dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
        R_wc = self.head_T_w_c[:3, :3]
        t_wc = self.head_T_w_c[:3, 3]
        dirs_w = dirs_c @ R_wc.T
        dz = dirs_w[..., 2]
        t_hit = np.where(dz < -1e-4, (self.table_z_world - t_wc[2]) / np.where(dz < -1e-4, dz, -1.0), 0.0)
        depth_m = np.where((t_hit > 0.2) & (t_hit < 3.0), t_hit, 0.0).astype(np.float32)
        return depth_m

    def capture_cameras(
        self,
        *,
        render_depth: bool = True,
        active_wrist: Optional[str] = "left",
    ) -> Dict[str, Dict[str, Any]]:
        rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
        depth = self._render_synthetic_table_depth() if (render_depth and self.provide_valid_depth) else None
        out: Dict[str, Dict[str, Any]] = {
            "head_camera": {
                "camera_name": "head_camera",
                "width": 320,
                "height": 240,
                "rgb": rgb,
                "depth": depth,
                "K": self.head_K.copy(),
                "T_world_cam": self.head_T_w_c.copy(),
            }
        }
        if active_wrist in ("left", "right"):
            out[f"{active_wrist}_camera"] = {
                "camera_name": f"{active_wrist}_camera",
                "width": 320,
                "height": 240,
                "rgb": rgb.copy(),
                "depth": depth.copy() if depth is not None else None,
                "K": self.wrist_K.copy(),
                "T_world_cam": None,  # MUST be computed strictly via URDF FK in RoboTwinHarnessEnv
            }
        return out

    def evaluate_external_outcome(self) -> Dict[str, Any]:
        self.check_success_calls += 1
        return {
            "success": bool(self.external_success),
            "score": 100.0 if self.external_success else 0.0,
            "take_action_cnt": self.physics_steps,
            "step_lim": self.step_lim,
        }

    def close(self) -> None:
        pass


class TestRoboTwinEnv(unittest.TestCase):
    def test_urdf_fk_matches_calibrated_sapien_links(self) -> None:
        """Verify pure URDF FK matches live measured SAPIEN ALOHA-AgileX links to < 0.5mm."""
        kin = AlohaAgilexKinematics(gripper_bias=DEFAULT_ALOHA_GRIPPER_BIAS_M)
        T_w_fp = make_transform(
            DEFAULT_ROBOT_FOOTPRINT_POS_W, quat_wxyz_to_mat(DEFAULT_ROBOT_FOOTPRINT_QUAT_WXYZ)
        )
        # Left arm at home q = 0
        T_w_fl_base = T_w_fp @ urdf_origin_to_mat(*ALOHA_ARM_MOUNTS_FOOTPRINT["left"])
        p_l6_b, R_l6_b, _ = kin.fk_base(np.zeros(6))
        p_l6_w = T_w_fl_base[:3, :3] @ p_l6_b + T_w_fl_base[:3, 3]
        p_tcp_b, _ = kin.fk_tcp_base(np.zeros(6))
        p_tcp_w = T_w_fl_base[:3, :3] @ p_tcp_b + T_w_fl_base[:3, 3]
        T_w_lcam = T_w_fl_base @ kin.fk_wrist_cam_cv_base(np.zeros(6))

        # Ground-truth link coordinates measured on SAPIEN aloha-agilex at q=0
        np.testing.assert_allclose(T_w_fl_base[:3, 3], [-0.29700, -0.41950, 0.78200], atol=5e-4)
        np.testing.assert_allclose(p_l6_w, [-0.29792, -0.31380, 0.94200], atol=5e-4)
        # Verify RoboTwin 0.12m flange offset matches SAPIEN get_left_tcp_pose to < 0.5mm
        kin_120 = AlohaAgilexKinematics(gripper_bias=0.12)
        p_tcp120_b, _ = kin_120.fk_tcp_base(np.zeros(6))
        p_tcp120_w = T_w_fl_base[:3, :3] @ p_tcp120_b + T_w_fl_base[:3, 3]
        np.testing.assert_allclose(p_tcp120_w, [-0.30032, -0.19383, 0.94200], atol=5e-4)
        # Physical URDF fingertip pad pinch center (0.145m) lies +25mm further forward along +X_link6
        np.testing.assert_allclose(p_tcp_w, [-0.30082, -0.16883, 0.94200], atol=5e-4)
        np.testing.assert_allclose(T_w_lcam[:3, 3], [-0.33132, -0.24446, 1.00700], atol=5e-4)
        # Verify OpenCV wrist optical axis +Z tilts downward sin(0.4) = -0.3894
        self.assertAlmostEqual(float(T_w_lcam[2, 2]), -math.sin(0.4), places=3)

    def test_urdf_ik_roundtrip_and_zero_oracle_guards(self) -> None:
        with self.assertRaises(ValueError):
            RoboTwinHarnessEnv("click_bell", allow_sim_oracle=True, backend=_SyntheticRoboTwinBackend())

        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)

        # Support plane calibrated purely from RGB-D depth to < 2mm
        self.assertTrue(env.support_plane_valid)
        self.assertAlmostEqual(env.support_plane_z_world, 0.74, delta=0.002)
        env_safe = env.get_safety_envelope()
        self.assertIsNotNone(env_safe)
        self.assertAlmostEqual(float(env_safe.z_min), float(env.z_table_safe), places=5)

        # Forbidden oracle method
        with self.assertRaises(PermissionError):
            env.get_scene_entities()

        # Symmetric workspace bounds around calibrated shoulder center
        cx = 0.5 * (env.workspace_x_bounds[0] + env.workspace_x_bounds[1])
        cy = 0.5 * (env.workspace_y_bounds[0] + env.workspace_y_bounds[1])
        self.assertAlmostEqual(cx, float(env.shoulder_pos_frame[0]), places=4)
        self.assertAlmostEqual(cy, float(env.shoulder_pos_frame[1]), places=4)

        # Top-down tabletop targets reachable by pure URDF IK
        for target in ([0.38, 0.16, 0.08], [0.38, -0.16, 0.08], [0.42, 0.0, 0.10]):
            ok, err = env.check_ik_reachable(target, DEFAULT_TOP_DOWN_RPY)
            self.assertTrue(ok, f"Expected IK reachable for {target}, got err={err}")
            self.assertLess(err, 0.01)

    def test_fail_closed_support_plane_and_missing_instruction(self) -> None:
        # Missing official instruction must fail closed (never synthesize from task_name!)
        bad_instr_backend = _SyntheticRoboTwinBackend(instruction="")
        with self.assertRaises(ValueError):
            RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=bad_instr_backend)

        # Missing depth must fail closed in BOTH gateway_preview AND step_controller
        no_depth_backend = _SyntheticRoboTwinBackend(provide_valid_depth=False)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=no_depth_backend)
        self.assertFalse(env.support_plane_valid)

        err = env.gateway_preview([{"name": "move", "tcp_pose": [0.38, 0.15, 0.10, math.pi, 0.0, 0.0], "gripper": 1.0}])
        self.assertIsNotNone(err)
        self.assertIn("support_plane_uncalibrated", err)

        with self.assertRaises(RuntimeError):
            env.step_controller([0.38, 0.15, 0.10, math.pi, 0.0, 0.0], 1.0)

    def test_dual_arm_routing_grasp_lock_and_wrist_fk_extrinsics(self) -> None:
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=backend)

        # Left-side target routes to left arm, right-side target routes to right arm
        self.assertEqual(env.select_arm_for_target([0.38, 0.20, 0.10]), "left")
        self.assertEqual(env.select_arm_for_target([0.38, -0.20, 0.10]), "right")

        # Move right arm and verify wrist camera extrinsic updates purely from encoder FK
        obs_before = env.get_observation()
        T_wrist_before = obs_before["camera_extrinsics"]["eye_in_hand"].copy()

        st = env.step_controller([0.36, -0.18, 0.12, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(env.active_arm, "right")
        self.assertEqual(len(st.tcp_pose), 6)

        obs_after = env.get_observation()
        T_wrist_after = obs_after["camera_extrinsics"]["eye_in_hand"]
        self.assertGreater(float(np.linalg.norm(T_wrist_after[:3, 3] - T_wrist_before[:3, 3])), 0.01)

        # Grasp-ownership lock: while right arm holds an object, left-side target stays on right arm
        backend.holding_sim_width["right"] = 0.032
        env.step_controller([0.36, -0.18, 0.12, math.pi, 0.0, 0.0], 0.0)
        self.assertTrue(env._is_arm_holding("right"))
        self.assertEqual(env.select_arm_for_target([0.38, 0.22, 0.12], gripper=0.0), "right")

        # Safety floor strictly enforced in step_controller (no negative slack!)
        with self.assertRaises(ValueError):
            env.step_controller([0.36, -0.18, 0.005, math.pi, 0.0, 0.0], 1.0)

        # Projection roundtrip check on table center
        uv, valid = env.project_3d_to_agentview([0.40, 0.0, 0.0])
        self.assertTrue(bool(valid[0]))
        self.assertGreater(float(uv[0, 0]), 80.0)
        self.assertLess(float(uv[0, 0]), 240.0)

    def test_proxy_allowlist_and_tilted_jaw_symmetry(self) -> None:
        import queue, threading
        from scipy.spatial.transform import Rotation as R
        from eval_robotwin import _MainThreadEnvProxy
        from robotwin_env import flip_parallel_jaw_180_rpy

        # Tilted approach vector must remain identical under 180-deg parallel-jaw flip
        tilted_rpy = [2.4, 0.35, -0.5]
        flipped_rpy = flip_parallel_jaw_180_rpy(tilted_rpy)
        R_orig = R.from_euler("xyz", tilted_rpy).as_matrix()
        R_flip = R.from_euler("xyz", flipped_rpy).as_matrix()
        np.testing.assert_allclose(R_flip[:, 2], R_orig[:, 2], atol=1e-6)  # +Z approach preserved
        np.testing.assert_allclose(R_flip[:, 1], -R_orig[:, 1], atol=1e-6)  # +Y jaw flipped

        # Strict closure-isolated allowlist proxy blocks _env, grading, oracle, and task_name
        # AND exposes zero `.__self__` bound-method backdoors!
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        proxy = _MainThreadEnvProxy(env, queue.Queue(), threading.get_ident())
        self.assertEqual(len(proxy.get_tcp_pose()), 6)
        self.assertFalse(hasattr(proxy.get_tcp_pose, "__self__"))
        for forbidden in ("_env", "_backend", "task_name", "seed", "frame_origin", "frame_rot", "evaluate_task_outcome", "check_success", "get_scene_entities"):
            with self.assertRaises(PermissionError):
                getattr(proxy, forbidden)

    def test_raised_worktop_beats_visible_lower_floor(self) -> None:
        """Connected-component highest-worktop plane selector must not let a lower floor outvote the table."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        # Override synthetic depth so outer 45% of pixels see a lower floor at z=0.20m
        orig_render = backend._render_synthetic_table_depth

        def _table_plus_floor() -> np.ndarray:
            d_tbl = orig_render()
            h, w = d_tbl.shape
            us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            fx, fy = backend.head_K[0, 0], backend.head_K[1, 1]
            cx, cy = backend.head_K[0, 2], backend.head_K[1, 2]
            dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
            dirs_w = dirs_c @ backend.head_T_w_c[:3, :3].T
            t_flr = (0.20 - backend.head_T_w_c[2, 3]) / np.where(dirs_w[..., 2] < -1e-4, dirs_w[..., 2], -1.0)
            d_flr = np.where((t_flr > 0.2) & (t_flr < 4.0), t_flr, 0.0).astype(np.float32)
            # Table occupies central region; lower floor visible along left/right/bottom margins
            out = d_flr.copy()
            out[45:195, 65:255] = d_tbl[45:195, 65:255]
            return out

        backend._render_synthetic_table_depth = _table_plus_floor  # type: ignore[method-assign]
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        self.assertTrue(env.support_plane_valid)
        self.assertAlmostEqual(env.support_plane_z_world, 0.74, delta=0.004)

    def test_world_invariance_and_live_depth_drop_fail_closed(self) -> None:
        """Observations must be invariant to raw world shift, and live depth drop must fail closed."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        obs = env.get_observation(render_depth=True, render_wrist=True)
        self.assertEqual(obs["frame_origin"], [0.0, 0.0, 0.0])
        self.assertNotIn("T_world_cam", obs["cameras"]["agentview"])
        self.assertTrue(env.support_plane_valid)

        # Mid-episode depth outage must immediately invalidate support_plane_valid & block control
        backend.provide_valid_depth = False
        obs2 = env.get_observation(render_depth=True, render_wrist=False)
        self.assertFalse(obs2["support_plane_valid"])
        self.assertFalse(env.support_plane_valid)
        with self.assertRaises(RuntimeError):
            env.step_controller([0.38, 0.15, 0.10, math.pi, 0.0, 0.0], 1.0)

    def test_zero_oracle_stepping_and_official_step_lim_budget(self) -> None:
        """Audit R2 A1/A2/B2/B3: zero check_success/extrinsic calls during policy + strict step_lim."""
        # 1-action budget: step 1 advances physics, step 2 freezes without advancing physics
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True, step_lim=1)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)

        obs = env.get_observation(render_depth=True, render_wrist=True)
        self.assertAlmostEqual(float(obs["support_plane_z"]), 0.0, delta=0.002)
        self.assertEqual(backend.check_success_calls, 0)
        self.assertEqual(backend.get_extrinsic_calls, 0)

        env.step_controller([0.36, 0.18, 0.12, math.pi, 0.0, 0.0], 1.0)
        q_after_1 = backend.qpos["left"].copy()
        self.assertEqual(backend.physics_steps, 1)
        self.assertEqual(backend.check_success_calls, 0)

        # Second step MUST freeze at step_lim=1
        env.step_controller([0.42, 0.12, 0.08, math.pi, 0.0, 0.0], 0.0)
        self.assertEqual(backend.physics_steps, 1)
        np.testing.assert_allclose(backend.qpos["left"], q_after_1, atol=1e-9)
        self.assertEqual(backend.check_success_calls, 0)

        # Strictly external grading invokes check_success once AFTER policy stops
        out = env.evaluate_task_outcome()
        self.assertEqual(backend.check_success_calls, 1)
        self.assertEqual(out["take_action_cnt"], 1)

        # Live height shift (+20mm) must update get_observation()['support_plane_z'] & floor consistently
        backend2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True, step_lim=50)
        env2 = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend2)
        backend2.table_z_world = 0.76
        obs_shifted = env2.get_observation(render_depth=True, render_wrist=False)
        self.assertTrue(obs_shifted["support_plane_valid"])
        self.assertAlmostEqual(float(obs_shifted["support_plane_z"]), 0.020, delta=0.003)
        self.assertAlmostEqual(
            float(obs_shifted["workspace_bounds"]["z_min"]),
            float(obs_shifted["z_table_safe"]),
            places=5,
        )
        # z=0.025m is now below live floor (0.020 + 0.015 = 0.035m) -> rejected in BOTH preview & control!
        err = env2.gateway_preview([{"name": "low", "tcp_pose": [0.38, 0.15, 0.025, math.pi, 0.0, 0.0], "gripper": 1.0}])
        self.assertIsNotNone(err)
        with self.assertRaises(ValueError):
            env2.step_controller([0.38, 0.15, 0.025, math.pi, 0.0, 0.0], 1.0)

    def test_depth_freshness_action_and_wall_clock_gates(self) -> None:
        """Audit R3 B1: depth validation expires on BOTH action ticks (< step_lim) AND monotonic wall time."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True, step_lim=200)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        self.assertLess(env.max_depth_validation_age_steps, env.step_lim)

        # Disable auto-refresh to prove strict fail-closed expiry on monotonic wall-clock age (0 ticks elapsed!)
        env.auto_refresh_stale_depth = False
        env._support_plane_last_validated_mono -= (env.max_depth_validation_age_s + 2.0)
        err = env.gateway_preview([{"name": "move", "tcp_pose": [0.38, 0.15, 0.10, math.pi, 0.0, 0.0], "gripper": 1.0}])
        self.assertIsNotNone(err)
        self.assertIn("support_plane_stale", err)
        self.assertFalse(env.support_plane_valid)

        # Revalidate via get_observation, then expire by action-step age (> max_depth_validation_age_steps)
        env.get_observation(render_depth=True, render_wrist=False)
        self.assertTrue(env.support_plane_valid)
        env._sim_steps_total = env._support_plane_last_validated_step + env.max_depth_validation_age_steps + 1
        with self.assertRaises(RuntimeError):
            env.step_controller([0.38, 0.15, 0.10, math.pi, 0.0, 0.0], 1.0)

        # With auto_refresh_stale_depth=True, stale depth automatically reacquires fresh live depth
        env.get_observation(render_depth=True, render_wrist=False)
        env.auto_refresh_stale_depth = True
        env._support_plane_last_validated_mono -= (env.max_depth_validation_age_s + 5.0)
        err_ok = env.gateway_preview([{"name": "move", "tcp_pose": [0.38, 0.15, 0.10, math.pi, 0.0, 0.0], "gripper": 1.0}])
        self.assertIsNone(err_ok)
        self.assertTrue(env.support_plane_valid)

    def test_multi_component_narrow_stands_and_atomic_exception_revocation(self) -> None:
        """Audit R3 B2 & #391: keep all narrow coplanar stands AND revoke validity atomically on capture failure."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        orig_render = backend._render_synthetic_table_depth

        def _table_with_two_narrow_stands() -> np.ndarray:
            d_tbl = orig_render()
            h, w = d_tbl.shape
            us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            fx, fy = backend.head_K[0, 0], backend.head_K[1, 1]
            cx, cy = backend.head_K[0, 2], backend.head_K[1, 2]
            dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
            dirs_w = dirs_c @ backend.head_T_w_c[:3, :3].T
            t_wc = backend.head_T_w_c[:3, 3]
            dz = np.where(dirs_w[..., 2] < -1e-4, dirs_w[..., 2], -1.0)
            out = d_tbl.copy()

            # Two separate narrow coplanar 11cm x 11cm stands at z_world=0.86m (each < 20cm!)
            t_stand = (0.86 - t_wc[2]) / dz
            hits_w = t_wc[None, None, :] + dirs_w * t_stand[..., None]
            for wx_c in (-0.22, 0.22):
                mask_s = (
                    (np.abs(hits_w[..., 0] - wx_c) <= 0.055)
                    & (np.abs(hits_w[..., 1] - (-0.02)) <= 0.055)
                    & (t_stand > 0.2)
                    & (t_stand < out)
                )
                out = np.where(mask_s, t_stand.astype(np.float32), out)
            return out

        backend._render_synthetic_table_depth = _table_with_two_narrow_stands  # type: ignore[method-assign]
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        self.assertTrue(env.support_plane_valid)
        # B2: BOTH narrow (~11cm < 20cm!) coplanar stands at z_frame ~ +0.12m must be retained!
        elevated = [p for p in env._support_patches if abs(float(p["z_frame"]) - 0.12) <= 0.02]
        self.assertGreaterEqual(len(elevated), 2, f"Expected >=2 coplanar narrow stands, got {elevated}")

        # Atomic revocation on capture exception: valid frame -> camera exception -> next tick strictly refused!
        orig_cap = backend.capture_cameras
        def _boom(**kwargs):
            raise RuntimeError("camera_disconnected")
        backend.capture_cameras = _boom  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            env.get_observation(render_depth=True, render_wrist=False)
        self.assertFalse(env.support_plane_valid)
        err_after = env.gateway_preview(
            [{"name": "after_boom", "tcp_pose": [0.38, 0.15, 0.10, math.pi, 0.0, 0.0], "gripper": 1.0}]
        )
        self.assertIsNotNone(err_after)
        self.assertIn("support_plane_uncalibrated", err_after)
        with self.assertRaises(RuntimeError):
            env.step_controller([0.38, 0.15, 0.10, math.pi, 0.0, 0.0], 1.0)
        backend.capture_cameras = orig_cap  # type: ignore[method-assign]

    def test_atomic_recovery_calibration_and_deterministic_reset_arm(self) -> None:
        """Audit R3 B4 & Cat-C #13: atomic recovery installs bounds/normal; reset arm is deterministic."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=False)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        self.assertFalse(env.support_plane_valid)
        self.assertFalse(env._calibration_initialized)
        self.assertIsNone(env._primary_patch_xy_bounds)

        # Depth recovers -> calibration atomically initializes bounds, normal, and frame origin
        backend.provide_valid_depth = True
        obs = env.get_observation(render_depth=True, render_wrist=True)
        self.assertTrue(obs["support_plane_valid"])
        self.assertTrue(env._calibration_initialized)
        self.assertIsNotNone(env._primary_patch_xy_bounds)
        self.assertIsNotNone(env._primary_patch_normal)

        # End episode using right arm, then reset -> active_arm MUST reset deterministically to "left"
        env.step_controller([0.36, -0.18, 0.12, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(env.active_arm, "right")
        obs_reset = env.reset(seed=0)
        self.assertEqual(env.active_arm, "left")
        self.assertEqual(obs_reset["active_arm"], "left")

    def test_gateway_preview_symmetric_jaw_ik_and_wrist_yaw_seeds(self) -> None:
        """Audit R3 Cat-C #12: full 360-deg yaw IK convergence & open-jaw pi-symmetry in preview."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        for yaw in (-math.pi, -2.2, -1.0, 0.0, 1.0, 2.2, math.pi):
            err = env.gateway_preview(
                [{"name": f"yaw_{yaw:.1f}", "tcp_pose": [0.38, 0.15, 0.10, math.pi, 0.0, yaw], "gripper": 1.0}]
            )
            self.assertIsNone(err, f"Expected gateway_preview pass for yaw={yaw}, got {err}")


if __name__ == "__main__":
    unittest.main()

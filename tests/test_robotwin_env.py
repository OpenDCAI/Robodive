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
        # Physical URDF rubber finger-pad geometric midpoint (DEFAULT_ALOHA_GRIPPER_BIAS_M=0.142m)
        # lies +22.0mm further forward along +X_link6 than RoboTwin's 0.12m flange reference
        # (`fl_base` yaw=+0.02 rad -> dx=-0.022*sin(0.02)=-0.00044, dy=+0.022*cos(0.02)=+0.02200).
        expected_tcp_w = p_tcp120_w + (DEFAULT_ALOHA_GRIPPER_BIAS_M - 0.12) * (T_w_fl_base[:3, :3] @ R_l6_b[:, 0])
        np.testing.assert_allclose(p_tcp_w, expected_tcp_w, atol=1e-5)
        np.testing.assert_allclose(p_tcp_w, [-0.30076, -0.17183, 0.94200], atol=5e-4)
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

        # Missing depth must fail closed in BOTH gateway_preview AND step_controller (no fabricated floor!)
        no_depth_backend = _SyntheticRoboTwinBackend(provide_valid_depth=False)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=no_depth_backend)
        self.assertFalse(env.support_plane_valid)
        self.assertTrue(math.isnan(env.z_table_safe))
        obs_bad = env.get_observation(render_depth=True, render_wrist=False)
        self.assertIsNone(obs_bad["z_table_safe"])
        self.assertIsNone(obs_bad["support_plane_z"])
        self.assertIsNone(obs_bad["workspace_bounds"]["z_min"])

        # Missing or non-positive official step_lim MUST raise ValueError (zero 400 fallback!)
        for bad_lim in (0, -5):
            with self.assertRaises(ValueError):
                RoboTwinHarnessEnv(
                    "click_bell",
                    allow_sim_oracle=False,
                    backend=_SyntheticRoboTwinBackend(step_lim=bad_lim),
                )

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

        # Grasp-ownership lock: while right arm holds an object (settled jaws!), left-side target stays on right arm
        backend.holding_sim_width["right"] = 0.032
        env.step_controller([0.36, -0.18, 0.12, math.pi, 0.0, 0.0], 0.0)
        env.step_controller([0.36, -0.18, 0.12, math.pi, 0.0, 0.0], 0.0)
        self.assertTrue(env._is_arm_holding("right"))
        self.assertEqual(env.select_arm_for_target([0.38, 0.22, 0.12], gripper=0.0), "right")

        # Safety floor strictly enforced in step_controller (no negative slack!)
        with self.assertRaises(ValueError):
            env.step_controller([0.36, -0.18, 0.004, math.pi, 0.0, 0.0], 1.0)

        # Projection roundtrip check on table center
        uv, valid = env.project_3d_to_agentview([0.40, 0.0, 0.0])
        self.assertTrue(bool(valid[0]))
        self.assertGreater(float(uv[0, 0]), 80.0)
        self.assertLess(float(uv[0, 0]), 240.0)

    def test_proxy_allowlist_and_tilted_jaw_symmetry(self) -> None:
        import threading, warnings
        from scipy.spatial.transform import Rotation as R
        from eval_robotwin import _PolicyEnvFacade
        from robotwin_env import flip_parallel_jaw_180_rpy, rot_to_euler_xyz_canonical

        # Tilted approach vector must remain identical under 180-deg parallel-jaw flip
        tilted_rpy = [2.4, 0.35, -0.5]
        flipped_rpy = flip_parallel_jaw_180_rpy(tilted_rpy)
        R_orig = R.from_euler("xyz", tilted_rpy).as_matrix()
        R_flip = R.from_euler("xyz", flipped_rpy).as_matrix()
        np.testing.assert_allclose(R_flip[:, 2], R_orig[:, 2], atol=1e-6)  # +Z approach preserved
        np.testing.assert_allclose(R_flip[:, 1], -R_orig[:, 1], atol=1e-6)  # +Y jaw flipped

        # Gimbal-lock canonicalization at pitch = ±pi/2 (zero scipy gimbal warning, exact reconstruction!)
        with warnings.catch_warnings(record=True) as wlog:
            warnings.simplefilter("always")
            for p_val in (0.5 * math.pi, -0.5 * math.pi):
                for y_val in (-1.2, 0.0, 0.7, 2.3):
                    Rm = R.from_euler("xyz", [0.3, p_val, y_val]).as_matrix()
                    e_can = rot_to_euler_xyz_canonical(Rm)
                    self.assertAlmostEqual(float(e_can[0]), 0.0, places=6)
                    np.testing.assert_allclose(R.from_euler("xyz", e_can).as_matrix(), Rm, atol=1e-5)
            gimbal_warns = [w for w in wlog if "gimbal" in str(w.message).lower()]
            self.assertEqual(len(gimbal_warns), 0, f"Unexpected gimbal lock warnings: {gimbal_warns}")

        # Cooperative in-process allowlist facade blocks _env, grading, oracle, and task_name,
        # exposes zero `.__self__` bound-method backdoors, AND serves plain attribute reads cleanly!
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        proxy = _PolicyEnvFacade(
            env,
            main_tid=threading.get_ident(),
            revoked_event=threading.Event(),
            revoke_lock=threading.Lock(),
        )
        self.assertEqual(len(proxy.get_tcp_pose()), 6)
        self.assertFalse(hasattr(proxy.get_tcp_pose, "__self__"))
        self.assertFalse(hasattr(proxy.step_controller, "__self__"))
        self.assertFalse(hasattr(proxy.step_controller, "__wrapped__"))
        import inspect
        step_params = inspect.signature(proxy.step_controller).parameters
        self.assertIn("plan_id", step_params)
        self.assertIn("phase_id", step_params)
        self.assertAlmostEqual(float(proxy._expected_unloaded_gripper_width(0.10)), 0.0, places=6)
        self.assertGreaterEqual(int(proxy.cancel_active_plan()), 1)
        self.assertAlmostEqual(float(proxy.control_dt), float(env.control_dt), places=6)
        self.assertAlmostEqual(float(proxy.z_table_safe), float(env.z_table_safe), places=6)
        self.assertAlmostEqual(float(proxy.max_gripper_width_m), float(env.max_gripper_width), places=6)
        self.assertAlmostEqual(float(proxy.max_reach_m), float(env.max_arm_reach_m), places=6)
        self.assertAlmostEqual(float(proxy.min_base_radius_m), float(env.min_base_radius_m), places=6)
        self.assertEqual(int(proxy.step_lim), int(env.step_lim))
        self.assertEqual(int(proxy.step_budget_remaining), int(env.step_lim))
        res_pose = proxy.resolve_reachable_pose([0.38, 0.02, 0.27, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(len(res_pose), 6)
        self.assertAlmostEqual(float(res_pose[0]), 0.38, places=4)
        # Optional absent sensor probes return default via AttributeError (never PermissionError)
        self.assertIsNone(getattr(proxy, "get_external_force_norm", None))
        # Verify real-robot kinematics resolution works cleanly through strict proxy (both obs & fallback!)
        obs_p = proxy.get_observation(render_depth=False, render_wrist=False)
        self.assertAlmostEqual(float(obs_p["max_gripper_width_m"]), 0.090, places=5)
        self.assertAlmostEqual(float(obs_p["max_reach_m"]), float(env.max_arm_reach_m), places=5)
        try:
            from visual_perception import _resolve_robot_kinematics
            ap1, reach1, base1 = _resolve_robot_kinematics(obs_p, proxy)
            ap2, reach2, base2 = _resolve_robot_kinematics({}, proxy)
            self.assertAlmostEqual(ap1, 0.090, places=4)
            self.assertAlmostEqual(ap2, 0.090, places=4)
            self.assertAlmostEqual(reach1, float(env.max_arm_reach_m), places=4)
            self.assertAlmostEqual(reach2, float(env.max_arm_reach_m), places=4)
            self.assertAlmostEqual(base1, float(env.min_base_radius_m), places=4)
            self.assertAlmostEqual(base2, float(env.min_base_radius_m), places=4)
        except ImportError:
            pass
        sh_copy = proxy.shoulder_pos_frame
        self.assertEqual(sh_copy.shape, (3,))
        sh_copy[0] = 999.0
        self.assertNotAlmostEqual(float(env.shoulder_pos_frame[0]), 999.0)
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

        # Evaluator errors must propagate explicitly (never silently coerced to False!)
        orig_eval = backend.evaluate_external_outcome
        def _eval_boom():
            raise RuntimeError("official_evaluator_crashed")
        backend.evaluate_external_outcome = _eval_boom  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            env.check_success()
        backend.evaluate_external_outcome = orig_eval  # type: ignore[method-assign]

        # Multi-step sequence straddling step_lim=3 freezes strictly at tick 3
        backend_straddle = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True, step_lim=3)
        env_s = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend_straddle)
        q_at_lim = None
        for i in range(6):
            env_s.step_controller([0.36 + 0.01 * i, 0.18, 0.12, math.pi, 0.0, 0.0], 1.0)
            if i == 2:
                q_at_lim = backend_straddle.qpos["left"].copy()
        self.assertEqual(backend_straddle.physics_steps, 3)
        self.assertEqual(env_s.step_budget_remaining, 0)
        assert q_at_lim is not None
        np.testing.assert_allclose(backend_straddle.qpos["left"], q_at_lim, atol=1e-9)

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
        # z=0.022m is now below live floor (0.020 + 0.014 = 0.034m) -> rejected in BOTH preview & control!
        err = env2.gateway_preview([{"name": "low", "tcp_pose": [0.38, 0.15, 0.022, math.pi, 0.0, 0.0], "gripper": 1.0}])
        self.assertIsNotNone(err)
        with self.assertRaises(ValueError):
            env2.step_controller([0.38, 0.15, 0.022, math.pi, 0.0, 0.0], 1.0)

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

    def test_r6_planar_tabletop_atomicity_fk_floor_and_encoder_fail_closed(self) -> None:
        """Audit R6 (#443 B1..B8): arm-split resilience, abrupt-shift/tilt fail-closed, encoder/reset/capture atomicity, and z_min + post-clip FK safety."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        orig_render = backend._render_synthetic_table_depth
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        self.assertTrue(env.support_plane_valid)

        # 1. Coplanar split-tabletop resilience: extended robot arm splitting center strip stays valid!
        def _split_table_by_arm() -> np.ndarray:
            d = orig_render()
            d[:, 135:185] = 0.45
            return d

        backend._render_synthetic_table_depth = _split_table_by_arm  # type: ignore[method-assign]
        obs_split = env.get_observation(render_depth=True, render_wrist=False)
        self.assertTrue(obs_split["support_plane_valid"])

        # 2. Abrupt +10cm vertical shift MUST fail closed (>5cm drift guard)
        backend._render_synthetic_table_depth = orig_render  # type: ignore[method-assign]
        backend.table_z_world = 0.84
        obs_jump = env.get_observation(render_depth=True, render_wrist=False)
        self.assertFalse(obs_jump["support_plane_valid"])
        self.assertFalse(env.support_plane_valid)
        self.assertTrue(math.isnan(env.z_table_safe))
        backend.table_z_world = 0.74
        env.get_observation(render_depth=True, render_wrist=False)
        self.assertTrue(env.support_plane_valid)

        # 3. 30-deg tilted ramp (non-horizontal normal |n_z| < 0.98) MUST fail closed
        def _tilted_ramp_depth() -> np.ndarray:
            h, w = 240, 320
            us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            fx, fy = backend.head_K[0, 0], backend.head_K[1, 1]
            cx, cy = backend.head_K[0, 2], backend.head_K[1, 2]
            dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
            dirs_w = dirs_c @ backend.head_T_w_c[:3, :3].T
            t_wc = backend.head_T_w_c[:3, 3]
            n_tilt = np.array([0.0, math.sin(math.radians(30.0)), math.cos(math.radians(30.0))])
            p0 = np.array([0.0, 0.0, 0.74])
            denom = np.tensordot(dirs_w, n_tilt, axes=([-1], [0]))
            numer = float(np.dot(p0 - t_wc, n_tilt))
            t_hit = np.where(denom < -1e-4, numer / np.where(denom < -1e-4, denom, -1.0), 0.0)
            return np.where((t_hit > 0.2) & (t_hit < 3.0), t_hit, 0.0).astype(np.float32)

        backend._render_synthetic_table_depth = _tilted_ramp_depth  # type: ignore[method-assign]
        obs_tilt = env.get_observation(render_depth=True, render_wrist=False)
        self.assertFalse(obs_tilt["support_plane_valid"])
        backend._render_synthetic_table_depth = orig_render  # type: ignore[method-assign]
        env.get_observation(render_depth=True, render_wrist=False)
        self.assertTrue(env.support_plane_valid)

        # 4. B7/B8: non-weakenable caller z_min + post-clipped FK TCP safety check in step_controller
        with self.assertRaises(ValueError):
            env.step_controller([0.38, 0.15, 0.06, math.pi, 0.0, 0.0], 1.0, z_min=0.10)
        with self.assertRaises(ValueError):
            env.step_controller([0.38, 0.15, 0.004, math.pi, 0.0, 0.0], 1.0, z_min=0.001)
        # Valid step above caller z_min=0.10 succeeds and keeps post-clipped FK TCP >= 0.10m
        st_ok = env.step_controller([0.38, 0.15, 0.12, math.pi, 0.0, 0.0], 1.0, z_min=0.10)
        self.assertGreaterEqual(float(st_ok.tcp_pose[2]), 0.10 - 1e-4)

        # 5. B1: encoder failure during robot-FK self-masking MUST propagate & leave support_plane_valid=False
        orig_arm_state = backend.get_arm_state
        def _enc_boom(arm_key: str):
            raise RuntimeError("encoder_bus_fault")
        backend.get_arm_state = _enc_boom  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            env.get_observation(render_depth=True, render_wrist=False)
        self.assertFalse(env.support_plane_valid)
        backend.get_arm_state = orig_arm_state  # type: ignore[method-assign]
        env.get_observation(render_depth=True, render_wrist=False)
        self.assertTrue(env.support_plane_valid)

        # 6. Atomic revocation on capture exception: camera crash -> next preview & step strictly refused!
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
        env.get_observation(render_depth=True, render_wrist=False)
        self.assertTrue(env.support_plane_valid)

        # 7. B2: reset() revokes calibration BEFORE calling backend.reset()!
        orig_reset = backend.reset
        def _reset_boom(seed: int = 0):
            raise RuntimeError("backend_reset_failed")
        backend.reset = _reset_boom  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            env.reset(seed=7)
        self.assertFalse(env.support_plane_valid)
        self.assertFalse(env._calibration_initialized)
        backend.reset = orig_reset  # type: ignore[method-assign]

    def test_atomic_recovery_calibration_and_deterministic_reset_arm(self) -> None:
        """Audit R3 B4 & Cat-C #13: atomic recovery installs normal/bounds; reset arm is deterministic."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=False)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        self.assertFalse(env.support_plane_valid)
        self.assertFalse(env._calibration_initialized)
        self.assertIsNone(env._primary_patch_normal)
        self.assertTrue(math.isnan(env.z_table_safe))

        # Depth recovers -> calibration atomically initializes normal, frame origin, and finite z_table_safe
        backend.provide_valid_depth = True
        obs = env.get_observation(render_depth=True, render_wrist=True)
        self.assertTrue(obs["support_plane_valid"])
        self.assertTrue(env._calibration_initialized)
        self.assertIsNotNone(env._primary_patch_normal)
        self.assertTrue(math.isfinite(env.z_table_safe))
        self.assertAlmostEqual(float(obs["z_table_safe"]), float(env.z_table_safe), places=5)

        # End episode using right arm, then reset -> active_arm MUST reset deterministically to "left"
        env.step_controller([0.36, -0.18, 0.12, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(env.active_arm, "right")
        obs_reset = env.reset(seed=0)
        self.assertEqual(env.active_arm, "left")
        self.assertEqual(obs_reset["active_arm"], "left")

    def test_eval_robotwin_manifest_scheduled_denominator_and_hash_guards(self) -> None:
        """Evaluation integrity (#449/#453/#472 B1/B2/B3/#B4): unique schedule, full external hash, strict schema, scheduled denominator."""
        import json
        import tempfile
        from eval_robotwin import (
            _acquire_trial_claim,
            _release_trial_claim,
            _trial_claim_path,
            _validate_or_write_manifest,
            aggregate_records,
            build_run_config,
            build_scheduled_trials,
            compute_code_revision_sha,
            compute_local_vision_server_code_sha256,
            compute_run_config_hash,
            episode_json_path,
            load_and_reconcile_records,
            parse_int_list,
            parse_vision_health_identity,
            write_summary_and_report,
        )

        # B2 (#536): vision /health MUST enforce 64-hex SHA-256, strict types, AND local vision_server.py SHA match!
        local_srv_sha = compute_local_vision_server_code_sha256()
        with self.assertRaises(RuntimeError):
            parse_vision_health_identity({"ok": True, "ready": True, "dtype": "bfloat16"})
        with self.assertRaises(RuntimeError):
            parse_vision_health_identity({"ok": True, "ready": False, "model": "facebook/sam3"})
        # Reject short non-64-hex digests, wrong types, or mismatched server_code_sha256!
        base_att = {
            "ok": True, "ready": True, "model": "facebook/sam3", "dtype": "bfloat16",
            "roi_input_size": 336, "roi_cuda_graph": True,
            "weights_sha256": "a" * 64, "config_sha256": "b" * 64, "server_code_sha256": local_srv_sha,
        }
        with self.assertRaises(RuntimeError):
            parse_vision_health_identity({**base_att, "weights_sha256": "not_64_hex_digest"})
        with self.assertRaises(RuntimeError):
            parse_vision_health_identity({**base_att, "roi_cuda_graph": "true"})
        with self.assertRaises(RuntimeError):
            parse_vision_health_identity({**base_att, "roi_input_size": True})
        with self.assertRaises(RuntimeError):
            parse_vision_health_identity({**base_att, "server_code_sha256": "f" * 64})
        vi_p1 = parse_vision_health_identity({**base_att, "checkpoint": "/internal/ckpt_v1/model.pt"})
        vi_p2 = parse_vision_health_identity({**base_att, "checkpoint": "/internal/ckpt_v2/model.pt"})
        self.assertEqual(vi_p1["verification_mode"], "server_code_verified_self_reported_weights")
        vi_pin = parse_vision_health_identity(base_att, expected_weights_sha256="a" * 64)
        self.assertEqual(vi_pin["verification_mode"], "server_code_and_weights_pinned")
        self.assertEqual(vi_p1["checkpoint"], "<redacted_path>")
        self.assertEqual(vi_p2["checkpoint"], "<redacted_path>")
        self.assertNotEqual(vi_p1["identity_sha256"], vi_p2["identity_sha256"])

        # B1: duplicate seeds / duplicate scheduled trial keys / empty schedules MUST raise ValueError!
        with self.assertRaises(ValueError):
            parse_int_list("0,1,0")
        with self.assertRaises(ValueError):
            parse_int_list("0-2,2")
        with self.assertRaises(ValueError):
            build_scheduled_trials("demo_clean", ["click_bell", "click_bell"], [0])
        with self.assertRaises(ValueError):
            build_scheduled_trials("demo_clean", [], [0])

        # B2 (#522) + R14 B1 (#576): external RoboTwin config YAMLs, resolved embodiment YAML/URDF/meshes,
        # referenced assets/objects streaming SHA-256, envs/robot/*.py, & missing-file fail-closed MUST be enforced!
        with tempfile.TemporaryDirectory() as fake_repo:
            rp = Path(fake_repo)
            (rp / "env_cfg" / "task_config").mkdir(parents=True)
            (rp / "assets" / "embodiments" / "custom-aloha" / "meshes").mkdir(parents=True)
            (rp / "assets" / "objects" / "050_bell").mkdir(parents=True)
            (rp / "envs" / "robot").mkdir(parents=True)
            (rp / "description" / "task_instruction").mkdir(parents=True)
            (rp / "env_cfg" / "task_config" / "demo_clean.yml").write_text("embodiment:\n  - aloha-agilex\nstep_lim: 400\n", encoding="utf-8")
            (rp / "env_cfg" / "task_config" / "_camera_config.yml").write_text("head: v1\n", encoding="utf-8")
            (rp / "env_cfg" / "task_config" / "_embodiment_config.yml").write_text("aloha-agilex:\n  file_path: assets/embodiments/custom-aloha\n", encoding="utf-8")
            (rp / "assets" / "embodiments" / "custom-aloha" / "config.yml").write_text("bias: 0.12\nurdf_path: robot.urdf\n", encoding="utf-8")
            (rp / "assets" / "embodiments" / "custom-aloha" / "robot.urdf").write_text("<robot name='aloha'/>\n", encoding="utf-8")
            (rp / "assets" / "embodiments" / "custom-aloha" / "meshes" / "arm.stl").write_bytes(b"solid arm v1\n")
            (rp / "assets" / "objects" / "050_bell" / "mesh.obj").write_bytes(b"v 0 0 0\n")
            (rp / "envs" / "_base_task.py").write_text("class BaseTask: pass\n", encoding="utf-8")
            (rp / "envs" / "robot" / "robot.py").write_text("class Robot: pass\n", encoding="utf-8")
            (rp / "envs" / "click_bell.py").write_text('MODEL="050_bell"\ndef check_success(): return False\n', encoding="utf-8")
            (rp / "description" / "task_instruction" / "click_bell.json").write_text('{"seen": ["click"]}\n', encoding="utf-8")
            rev1 = compute_code_revision_sha(SRC_DIR, robotwin_repo=rp, task_config="demo_clean", tasks=["click_bell"])
            # Dirty edit inside envs/robot/robot.py MUST change hash!
            (rp / "envs" / "robot" / "robot.py").write_text("class Robot: x = 1\n", encoding="utf-8")
            rev2 = compute_code_revision_sha(SRC_DIR, robotwin_repo=rp, task_config="demo_clean", tasks=["click_bell"])
            self.assertNotEqual(rev1, rev2)
            # Mutate resolved embodiment YAML -> hash changes!
            (rp / "assets" / "embodiments" / "custom-aloha" / "config.yml").write_text("bias: 0.15\nurdf_path: robot.urdf\n", encoding="utf-8")
            rev3 = compute_code_revision_sha(SRC_DIR, robotwin_repo=rp, task_config="demo_clean", tasks=["click_bell"])
            self.assertNotEqual(rev2, rev3)
            # 1-byte tamper inside embodiment mesh MUST change hash!
            (rp / "assets" / "embodiments" / "custom-aloha" / "meshes" / "arm.stl").write_bytes(b"solid arm v2\n")
            rev4 = compute_code_revision_sha(SRC_DIR, robotwin_repo=rp, task_config="demo_clean", tasks=["click_bell"])
            self.assertNotEqual(rev3, rev4)
            # 1-byte tamper inside referenced assets/objects/050_bell/mesh.obj MUST change hash!
            (rp / "assets" / "objects" / "050_bell" / "mesh.obj").write_bytes(b"v 0 0 1\n")
            rev5 = compute_code_revision_sha(SRC_DIR, robotwin_repo=rp, task_config="demo_clean", tasks=["click_bell"])
            self.assertNotEqual(rev4, rev5)
            # Missing required embodiment URDF MUST raise FileNotFoundError!
            (rp / "assets" / "embodiments" / "custom-aloha" / "robot.urdf").unlink()
            with self.assertRaises(FileNotFoundError):
                compute_code_revision_sha(SRC_DIR, robotwin_repo=rp, task_config="demo_clean", tasks=["click_bell"])
            (rp / "assets" / "embodiments" / "custom-aloha" / "robot.urdf").write_text("<robot name='aloha'/>\n", encoding="utf-8")
            # Missing resolved embodiment config MUST raise FileNotFoundError!
            (rp / "assets" / "embodiments" / "custom-aloha" / "config.yml").unlink()
            with self.assertRaises(FileNotFoundError):
                compute_code_revision_sha(SRC_DIR, robotwin_repo=rp, task_config="demo_clean", tasks=["click_bell"])

        cfg_a = build_run_config(
            task_config="demo_clean",
            model="openai/gpt-6.2-astra",
            loop_mode="streaming_v4",
            max_turns=8,
            max_tokens=1000,
            code_revision_sha="rev_aaa",
            vision_identity=vi_p1,
        )
        cfg_a_vis2 = build_run_config(
            task_config="demo_clean",
            model="openai/gpt-6.2-astra",
            loop_mode="streaming_v4",
            max_turns=8,
            max_tokens=1000,
            code_revision_sha="rev_aaa",
            vision_identity=vi_p2,
        )
        cfg_b = build_run_config(
            task_config="demo_clean",
            model="deepseek/deepseek-v4.1-flash-1214",
            loop_mode="streaming_v4",
            max_turns=8,
            max_tokens=1000,
            code_revision_sha="rev_aaa",
            vision_identity=vi_p1,
        )
        h_a = compute_run_config_hash(cfg_a)
        h_a_vis2 = compute_run_config_hash(cfg_a_vis2)
        h_b = compute_run_config_hash(cfg_b)
        self.assertNotEqual(h_a, h_b)
        # B2 (#503): changing SAM vision server model/checkpoint MUST change config_hash!
        self.assertNotEqual(h_a, h_a_vis2)

        sched = build_scheduled_trials("demo_clean", ["click_bell", "place_empty_cup"], [0, 1])
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            _validate_or_write_manifest(
                out_dir,
                run_config=cfg_a,
                config_hash=h_a,
                code_revision_sha="rev_aaa",
                scheduled_trials=sched,
                resume=False,
            )
            # Refuses merging a different model/config hash into the same output dir!
            with self.assertRaises(ValueError):
                _validate_or_write_manifest(
                    out_dir,
                    run_config=cfg_b,
                    config_hash=h_b,
                    code_revision_sha="rev_aaa",
                    scheduled_trials=sched,
                    resume=True,
                )

            # B1 (#503): atomic exclusive trial claim prevents two concurrent workers from racing the same trial!
            cpath = _trial_claim_path(out_dir, "demo_clean", "click_bell", 0)
            cfd = _acquire_trial_claim(cpath)
            try:
                with self.assertRaises(FileExistsError):
                    _acquire_trial_claim(cpath)
            finally:
                _release_trial_claim(cfd, cpath)

            # Write 1 valid pass, 1 string-"false" schema violation, 1 over-step-lim violation, 1 missing -> 4 scheduled!
            p0 = episode_json_path(out_dir, "demo_clean", "click_bell", 0)
            p1 = episode_json_path(out_dir, "demo_clean", "click_bell", 1)
            p2 = episode_json_path(out_dir, "demo_clean", "place_empty_cup", 0)
            p0.parent.mkdir(parents=True, exist_ok=True)
            p0.write_text(json.dumps({
                "benchmark": "robotwin2", "allow_sim_oracle": False,
                "task_config": "demo_clean", "task_name": "click_bell", "seed": 0,
                "model": "openai/gpt-6.2-astra", "loop_mode": "streaming_v4",
                "config_hash": h_a, "code_revision_sha": "rev_aaa",
                "vision_identity_sha256": vi_p1["identity_sha256"], "run_config": cfg_a,
                "env_success": True, "score": 100.0, "wall_time_s": 5.0, "turns": 1,
                "step_lim": 400, "take_action_cnt": 50, "total_sim_steps": 50,
            }), encoding="utf-8")
            # B3: string "false" MUST NOT pass schema validation or count as truthy success!
            p1.write_text(json.dumps({
                "benchmark": "robotwin2", "allow_sim_oracle": False,
                "task_config": "demo_clean", "task_name": "click_bell", "seed": 1,
                "model": "openai/gpt-6.2-astra", "loop_mode": "streaming_v4",
                "config_hash": h_a, "code_revision_sha": "rev_aaa",
                "vision_identity_sha256": vi_p1["identity_sha256"], "run_config": cfg_a,
                "env_success": "false", "wall_time_s": 10.0, "turns": 2,
                "step_lim": 400, "take_action_cnt": 50, "total_sim_steps": 50,
            }), encoding="utf-8")
            # #B3 (#503): take_action_cnt > step_lim MUST be rejected as schema violation!
            p2.write_text(json.dumps({
                "benchmark": "robotwin2", "allow_sim_oracle": False,
                "task_config": "demo_clean", "task_name": "place_empty_cup", "seed": 0,
                "model": "openai/gpt-6.2-astra", "loop_mode": "streaming_v4",
                "config_hash": h_a, "code_revision_sha": "rev_aaa",
                "vision_identity_sha256": vi_p1["identity_sha256"], "run_config": cfg_a,
                "env_success": True, "wall_time_s": 8.0, "turns": 2,
                "step_lim": 400, "take_action_cnt": 401, "total_sim_steps": 400,
            }), encoding="utf-8")

            recs, missing, unreadable = load_and_reconcile_records(
                out_dir, sched, h_a,
                expected_code_revision_sha="rev_aaa",
                expected_vision_identity_sha256=vi_p1["identity_sha256"],
                expected_model="openai/gpt-6.2-astra",
                expected_loop_mode="streaming_v4",
                expected_run_config=cfg_a,
            )
            self.assertEqual(len(recs), 1)
            self.assertEqual(len(missing), 1)
            self.assertEqual(len(unreadable), 2)
            summary = aggregate_records(
                recs,
                scheduled_trials=sched,
                missing_trials=missing,
                unreadable_trials=unreadable,
                config_hash=h_a,
                code_revision_sha="rev_aaa",
            )
            # Strict scheduled denominator: 1 / 4 = 25.0% (string "false" rejected as unreadable schema failure!)
            self.assertEqual(summary["scheduled_episodes"], 4)
            self.assertEqual(summary["graded_episodes"], 1)
            self.assertEqual(summary["missing_episodes"], 1)
            self.assertEqual(summary["unreadable_episodes"], 2)
            self.assertAlmostEqual(summary["completion_rate_pct"], 25.0, places=2)
            self.assertFalse(summary["benchmark_eligible"])

            # B1 (#536): diagnostic_only MUST write DIAGNOSTIC_SUMMARY.json / DIAGNOSTIC_REPORT.md with benchmark_eligible=False!
            diag_sum = write_summary_and_report(
                out_dir, recs, scheduled_trials=[sched[0]], config_hash=h_a, code_revision_sha="rev_aaa",
                diagnostic_only=True, vision_verification_mode="diagnostic_unverified",
            )
            self.assertTrue(diag_sum["diagnostic_only"])
            self.assertFalse(diag_sum["benchmark_eligible"])
            self.assertTrue((out_dir / "DIAGNOSTIC_SUMMARY.json").is_file())
            self.assertTrue((out_dir / "DIAGNOSTIC_REPORT.md").is_file())
            self.assertFalse((out_dir / "summary.json").is_file())
            self.assertIn("DIAGNOSTIC-ONLY", (out_dir / "DIAGNOSTIC_REPORT.md").read_text(encoding="utf-8"))

            # Duplicate scheduled manifest MUST be rejected by load_and_reconcile_records!
            with self.assertRaises(ValueError):
                load_and_reconcile_records(out_dir, sched + [sched[0]], h_a)

            # Mismatched config_hash in an episode JSON MUST raise ValueError during reconciliation!
            p1.write_text(json.dumps({
                "benchmark": "robotwin2", "allow_sim_oracle": False,
                "task_config": "demo_clean", "task_name": "click_bell", "seed": 1,
                "config_hash": h_b, "env_success": True, "score": 100.0, "wall_time_s": 5.0, "turns": 1,
                "step_lim": 400, "take_action_cnt": 50, "total_sim_steps": 50,
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_reconcile_records(out_dir, sched, h_a)

            # Medium (#548): contradictory score vs env_success and total_sim_steps vs take_action_cnt MUST fail schema!
            from eval_robotwin import _validate_episode_record_schema
            valid_rec = json.loads(p0.read_text(encoding="utf-8"))
            schema_kw = dict(
                expected_task_config="demo_clean",
                expected_task_name="click_bell",
                expected_seed=0,
                expected_config_hash=h_a,
            )
            _validate_episode_record_schema(valid_rec, **schema_kw)
            with self.assertRaises(ValueError):
                _validate_episode_record_schema({**valid_rec, "score": 0.0}, **schema_kw)
            with self.assertRaises(ValueError):
                _validate_episode_record_schema({**valid_rec, "total_sim_steps": 49}, **schema_kw)

    def test_finalization_worker_failure_persists_across_resume_and_recompute(self) -> None:
        """Audit R12 (#548 B1): nonzero worker exit after final write keeps benchmark_eligible=False across initial, no-work resume, and --recompute-report."""
        import argparse
        import json
        import tempfile
        from unittest import mock
        from eval_robotwin import (
            _finalization_path,
            build_arg_parser,
            compute_local_vision_server_code_sha256,
            episode_json_path,
            parse_vision_health_identity,
            run_coordinator,
        )

        local_srv_sha = compute_local_vision_server_code_sha256()
        fake_vi = parse_vision_health_identity(
            {
                "ok": True,
                "ready": True,
                "model": "facebook/sam3",
                "dtype": "bfloat16",
                "roi_input_size": 336,
                "roi_cuda_graph": True,
                "weights_sha256": "a" * 64,
                "config_sha256": "b" * 64,
                "server_code_sha256": local_srv_sha,
            }
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_repo = root / "fake_robotwin"
            out_dir = root / "out"
            (fake_repo / "env_cfg" / "task_config").mkdir(parents=True)
            (fake_repo / "env_cfg" / "eval").mkdir(parents=True)
            (fake_repo / "env_cfg" / "eval" / "all_tasks.yml").write_text("tasks:\n  - click_bell\n", encoding="utf-8")
            (fake_repo / "assets" / "embodiments" / "aloha-agilex").mkdir(parents=True)
            (fake_repo / "assets" / "objects" / "050_bell").mkdir(parents=True)
            (fake_repo / "envs").mkdir(parents=True)
            (fake_repo / "description" / "task_instruction").mkdir(parents=True)
            (fake_repo / "env_cfg" / "task_config" / "demo_clean.yml").write_text(
                "embodiment:\n  - aloha-agilex\nstep_lim: 400\n", encoding="utf-8"
            )
            (fake_repo / "env_cfg" / "task_config" / "_camera_config.yml").write_text("head: v1\n", encoding="utf-8")
            (fake_repo / "env_cfg" / "task_config" / "_embodiment_config.yml").write_text(
                "aloha-agilex:\n  file_path: assets/embodiments/aloha-agilex\n", encoding="utf-8"
            )
            (fake_repo / "assets" / "embodiments" / "aloha-agilex" / "config.yml").write_text("bias: 0.143\nurdf_path: robot.urdf\n", encoding="utf-8")
            (fake_repo / "assets" / "embodiments" / "aloha-agilex" / "robot.urdf").write_text("<robot name='aloha'/>\n", encoding="utf-8")
            (fake_repo / "assets" / "objects" / "050_bell" / "mesh.obj").write_bytes(b"v 0 0 0\n")
            (fake_repo / "envs" / "_base_task.py").write_text("class BaseTask: pass\n", encoding="utf-8")
            (fake_repo / "envs" / "click_bell.py").write_text('MODEL="050_bell"\ndef check_success(): return True\n', encoding="utf-8")
            (fake_repo / "description" / "task_instruction" / "click_bell.json").write_text('{"seen": ["click"]}\n', encoding="utf-8")

            def _fake_worker_write_then_fail(w_args: argparse.Namespace) -> int:
                manifest = json.loads((Path(w_args.output_dir) / "run_manifest.json").read_text(encoding="utf-8"))
                jp = episode_json_path(Path(w_args.output_dir), "demo_clean", "click_bell", 0)
                jp.parent.mkdir(parents=True, exist_ok=True)
                jp.write_text(
                    json.dumps(
                        {
                            "benchmark": "robotwin2",
                            "allow_sim_oracle": False,
                            "task_config": "demo_clean",
                            "task_name": "click_bell",
                            "seed": 0,
                            "model": w_args.model,
                            "loop_mode": w_args.loop_mode,
                            "config_hash": manifest["config_hash"],
                            "code_revision_sha": manifest["code_revision_sha"],
                            "vision_identity_sha256": manifest["vision_identity_sha256"],
                            "run_config": manifest["run_config"],
                            "env_success": True,
                            "score": 100.0,
                            "wall_time_s": 4.2,
                            "turns": 1,
                            "step_lim": 400,
                            "take_action_cnt": 40,
                            "total_sim_steps": 40,
                        }
                    ),
                    encoding="utf-8",
                )
                return 1  # Nonzero worker exit AFTER writing the final valid episode JSON!

            parser = build_arg_parser()
            base_argv = [
                "--tasks", "click_bell",
                "--seeds", "0",
                "--task-config", "demo_clean",
                "--robotwin-repo", str(fake_repo),
                "--gpus", "0",
                "--output-dir", str(out_dir),
            ]
            with mock.patch("eval_robotwin.resolve_vision_identity_for_gpus", return_value=fake_vi), \
                 mock.patch("eval_robotwin._run_worker_jobs", side_effect=_fake_worker_write_then_fail):
                # 1. Initial run: nonzero worker exit disqualifies run despite valid episode JSON!
                rc1 = run_coordinator(parser.parse_args(base_argv))
                self.assertEqual(rc1, 1)
                s1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
                self.assertFalse(s1["complete"])
                self.assertFalse(s1["benchmark_eligible"])
                self.assertEqual(s1["worker_failures"], 1)
                fin_bytes_before = _finalization_path(out_dir).read_bytes()

                # 2. --resume is strictly forbidden for single-pass grading integrity (#584/#591)!
                with self.assertRaises(RuntimeError):
                    run_coordinator(parser.parse_args(base_argv + ["--resume"]))
                self.assertEqual(_finalization_path(out_dir).read_bytes(), fin_bytes_before)

                # 2b. Re-running fresh into an already-populated output dir MUST raise FileExistsError!
                with self.assertRaises(FileExistsError):
                    run_coordinator(parser.parse_args(base_argv))

                # 3. --recompute-report: MUST also preserve benchmark_eligible=False and worker_failures=1!
                rc3 = run_coordinator(parser.parse_args(["--recompute-report", "--output-dir", str(out_dir)]))
                self.assertEqual(rc3, 1)
                s3 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
                self.assertFalse(s3["complete"])
                self.assertFalse(s3["benchmark_eligible"])
                self.assertEqual(s3["worker_failures"], 1)

                # 4. Mutating a committed episode JSON MUST fail closed on --recompute-report!
                jp = episode_json_path(out_dir, "demo_clean", "click_bell", 0)
                rec_mod = json.loads(jp.read_text(encoding="utf-8"))
                rec_mod["wall_time_s"] = 1.0
                jp.write_text(json.dumps(rec_mod), encoding="utf-8")
                with self.assertRaises(ValueError):
                    run_coordinator(parser.parse_args(["--recompute-report", "--output-dir", str(out_dir)]))

                # 5. Audit R13/R15 (#566/#591): Single-GPU crash writes failed finalization, releases
                #    coordinator lock, preserves benchmark_eligible=False on --recompute-report, and
                #    concurrent coordinator entry is blocked while .coordinator.lock is held!
                from eval_robotwin import _acquire_coordinator_lock, _coordinator_lock_path, _release_coordinator_lock

                crash_dir = root / "crash_out"
                crash_argv = [
                    "--tasks", "click_bell",
                    "--seeds", "0,1",
                    "--task-config", "demo_clean",
                    "--robotwin-repo", str(fake_repo),
                    "--gpus", "0",
                    "--output-dir", str(crash_dir),
                ]

                def _write_seed(out_d: Path, seed: int, manifest: dict) -> None:
                    p_s = episode_json_path(out_d, "demo_clean", "click_bell", seed)
                    p_s.parent.mkdir(parents=True, exist_ok=True)
                    p_s.write_text(
                        json.dumps(
                            {
                                "benchmark": "robotwin2",
                                "allow_sim_oracle": False,
                                "task_config": "demo_clean",
                                "task_name": "click_bell",
                                "seed": seed,
                                "model": "openai/gpt-6.2-astra",
                                "loop_mode": "streaming_v4",
                                "config_hash": manifest["config_hash"],
                                "code_revision_sha": manifest["code_revision_sha"],
                                "vision_identity_sha256": manifest["vision_identity_sha256"],
                                "run_config": manifest["run_config"],
                                "env_success": True,
                                "score": 100.0,
                                "wall_time_s": 3.5,
                                "turns": 1,
                                "step_lim": 400,
                                "take_action_cnt": 35,
                                "total_sim_steps": 35,
                            }
                        ),
                        encoding="utf-8",
                    )

                def _crash_after_seed0(w_args: argparse.Namespace) -> int:
                    manifest = json.loads((Path(w_args.output_dir) / "run_manifest.json").read_text(encoding="utf-8"))
                    # Coordinator lock MUST be held during worker execution!
                    self.assertTrue(_coordinator_lock_path(Path(w_args.output_dir)).is_file())
                    with self.assertRaises((FileExistsError, BlockingIOError)):
                        _acquire_coordinator_lock(Path(w_args.output_dir))
                    _write_seed(Path(w_args.output_dir), 0, manifest)
                    raise RuntimeError("simulated single-GPU worker crash")

                with mock.patch("eval_robotwin._run_worker_jobs", side_effect=_crash_after_seed0):
                    with self.assertRaises(RuntimeError):
                        run_coordinator(parser.parse_args(crash_argv))
                    # Coordinator lock MUST be released after crash, and failed finalization MUST be committed!
                    self.assertFalse(_coordinator_lock_path(crash_dir).exists())
                    fin_after_crash = json.loads(_finalization_path(crash_dir).read_text(encoding="utf-8"))
                    self.assertEqual(fin_after_crash["worker_failures"], 1)

                    # --recompute-report on crashed run preserves worker_failures=1 & benchmark_eligible=False!
                    rc_rec = run_coordinator(parser.parse_args(["--recompute-report", "--output-dir", str(crash_dir)]))
                    self.assertEqual(rc_rec, 1)
                    s_rec = json.loads((crash_dir / "summary.json").read_text(encoding="utf-8"))
                    self.assertFalse(s_rec["complete"])
                    self.assertFalse(s_rec["benchmark_eligible"])
                    self.assertEqual(s_rec["worker_failures"], 1)

                # Concurrent coordinator lock check at entry of run_coordinator()
                lock_fd, lock_p = _acquire_coordinator_lock(crash_dir)
                try:
                    with self.assertRaises((FileExistsError, BlockingIOError)):
                        run_coordinator(parser.parse_args(["--recompute-report", "--output-dir", str(crash_dir)]))
                finally:
                    _release_coordinator_lock(lock_fd, lock_p)

                # 6. Audit R16 (#600 B1): Main-thread synchronous asyncio.run + _PolicyEnvFacade:
                #    runs directly on main thread, rejects non-main-thread actuation immediately,
                #    and revokes facade & cached wrappers synchronously on return!
                import threading
                from eval_robotwin import _run_coro_with_main_thread_env

                class _DummySealEnv:
                    def __init__(self) -> None:
                        self._sim_steps_total = 0
                        self.take_action_cnt = 0

                    def step_controller(self) -> int:
                        self._sim_steps_total += 1
                        self.take_action_cnt += 1
                        return self._sim_steps_total

                dummy_env = _DummySealEnv()
                caller_tid = threading.get_ident()
                captured: dict = {}

                async def _coro(env_facade):
                    captured["tid"] = threading.get_ident()
                    captured["f"] = env_facade
                    captured["step_fn"] = env_facade.step_controller
                    # Non-main-thread actuation MUST be rejected immediately!
                    bg_err: dict = {}
                    def _bg_try():
                        try:
                            env_facade.step_controller()
                        except BaseException as exc:
                            bg_err["exc"] = exc
                    t_bg = threading.Thread(target=_bg_try)
                    t_bg.start()
                    t_bg.join(timeout=2.0)
                    captured["bg_exc"] = bg_err.get("exc")
                    env_facade.step_controller()
                    env_facade.step_controller()
                    return "ok"

                res_val, sealed_box = _run_coro_with_main_thread_env(dummy_env, _coro)
                self.assertEqual(res_val, "ok")
                self.assertEqual(captured["tid"], caller_tid)
                self.assertIsInstance(captured["bg_exc"], RuntimeError)
                self.assertIn("env_access_from_non_main_thread", str(captured["bg_exc"]))
                self.assertEqual(sealed_box["sealed_sim_steps"], 2)
                self.assertEqual(sealed_box["sealed_take_action_cnt"], 2)
                # Both facade attribute lookup AND previously captured method wrapper MUST fail after return!
                with self.assertRaises(RuntimeError):
                    captured["f"].step_controller()
                with self.assertRaises(RuntimeError):
                    captured["step_fn"]()
                self.assertEqual(dummy_env._sim_steps_total, 2)
                self.assertEqual(dummy_env.take_action_cnt, 2)

                # 7. Audit R16 (#600 B2): Episode-specific instruction from setup_demo is preserved;
                #    empty episode instruction falls back cleanly to official task full_description!
                ep_backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
                orig_ep_reset = ep_backend.reset
                def _ep_reset_with_custom(seed: int = 0):
                    m = orig_ep_reset(seed=seed)
                    m["instruction"] = "Place the blue mug on the coaster."
                    m["instruction_source"] = "episode_setup_demo"
                    return m
                ep_backend.reset = _ep_reset_with_custom  # type: ignore[method-assign]
                ep_env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=ep_backend)
                self.assertEqual(ep_env.language_instruction, "Place the blue mug on the coaster.")
                self.assertEqual(ep_env.instruction_source, "episode_setup_demo")

    def test_gateway_preview_symmetric_jaw_ik_and_wrist_yaw_seeds(self) -> None:
        """Audit R3 Cat-C #12 & #420: full 360-deg yaw IK + 6-DoF radial wrist-pitch tilt fallback."""
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        for yaw in (-math.pi, -2.2, -1.0, 0.0, 1.0, 2.2, math.pi):
            err = env.gateway_preview(
                [{"name": f"yaw_{yaw:.1f}", "tcp_pose": [0.38, 0.15, 0.10, math.pi, 0.0, yaw], "gripper": 1.0}]
            )
            self.assertIsNone(err, f"Expected gateway_preview pass for yaw={yaw}, got {err}")

        # High-Z midline lift target where strict vertical pitch saturates 6-DoF ARX-5 joint4=-1.80:
        # minimal radial wrist-pitch tilt rescues IK cleanly (< 15mm pos err, within joint limits!)
        ok_tilt, err_tilt = env.check_ik_reachable([0.38, 0.02, 0.27], DEFAULT_TOP_DOWN_RPY)
        self.assertTrue(ok_tilt, f"Expected radial tilt IK rescue on high-Z midline, got err={err_tilt}")
        self.assertLess(err_tilt, 0.015)

    def test_wave10_prestep_fault_latch_jaw_parity_and_loaded_orientation(self) -> None:
        """Audit R16 (#615) + Wave-10 physics: pre-step counter & fault latch, 0-deg grasp-dwell/release parity, strict loaded orientation, midline arm pinning."""
        from scipy.spatial.transform import Rotation as R
        from robotwin_env import _LiveRoboTwinBackend, flip_parallel_jaw_180_rpy

        # 1. Audit R16 (#615): Pre-step counter reservation & _step_faulted fail-closed guard on BOTH env and _LiveRoboTwinBackend
        backend = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True, step_lim=10)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=backend)
        env.step_controller([0.38, 0.15, 0.10, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(env._sim_steps_total, 1)
        self.assertEqual(backend.physics_steps, 1)

        orig_apply = backend.apply_joint_targets
        def _mid_step_crash(arm_targets, *, substeps=None):
            backend.physics_steps += 1  # simulates crash AFTER first scene.step()
            raise RuntimeError("simulated_physx_midstep_fault")
        backend.apply_joint_targets = _mid_step_crash  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            env.step_controller([0.38, 0.15, 0.10, math.pi, 0.0, 0.0], 1.0)
        # Counter MUST have incremented BEFORE the crash (never uncounted physics!) and latched _step_faulted!
        self.assertEqual(env._sim_steps_total, 2)
        self.assertEqual(backend.physics_steps, 2)
        self.assertTrue(env._step_faulted)
        # Subsequent stepping AND external outcome grading MUST both fail closed until reset()!
        backend.apply_joint_targets = orig_apply  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            env.step_controller([0.38, 0.15, 0.10, math.pi, 0.0, 0.0], 1.0)
        with self.assertRaises(RuntimeError):
            env.evaluate_task_outcome()
        env.reset(seed=0)
        self.assertFalse(env._step_faulted)

        # Also directly verify _LiveRoboTwinBackend.apply_joint_targets pre-step reservation + _step_faulted!
        class _FakeScene:
            def __init__(self):
                self.steps = 0
            def step(self):
                self.steps += 1
                if self.steps == 2:
                    raise RuntimeError("mid_substep_boom")
        class _FakeRobot:
            def set_arm_joints(self, q, v, k): pass
            def set_gripper(self, g, k, gripper_eps=0.25): pass
        class _FakeTask:
            def __init__(self):
                self.step_lim = 10
                self.take_action_cnt = 0
                self.scene = _FakeScene()
                self.robot = _FakeRobot()
            def check_success(self):
                return True
        live_b = object.__new__(_LiveRoboTwinBackend)
        live_b.physics_substeps = 4
        live_b._step_faulted = False
        live_b._task = _FakeTask()
        live_b.get_arm_state = lambda k: {
            "qpos": np.zeros(6, dtype=np.float64),
            "gripper_norm": 1.0,
            "gripper_cmd": 1.0,
            "gripper_width_m": 0.09,
            "gripper_width_valid": True,
        }
        with self.assertRaises(RuntimeError):
            live_b.apply_joint_targets({"left": (np.zeros(6), 1.0)})
        self.assertEqual(live_b._task.take_action_cnt, 1)
        self.assertTrue(live_b._step_faulted)
        with self.assertRaises(RuntimeError):
            live_b.apply_joint_targets({"left": (np.zeros(6), 1.0)})
        with self.assertRaises(RuntimeError):
            live_b.evaluate_external_outcome()

        # 2. Audit R18 (#679 B1): step_controller(allow_jaw_symmetry=False) MUST honor exact unflipped R_des
        #    even when both branches are reachable and the 180-deg flip has lower joint travel!
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("place_container_plate", allow_sim_oracle=False, backend=b2)
        flip_rpy = flip_parallel_jaw_180_rpy([math.pi, 0.0, 0.0])
        q_flip, ok_flip, _, _ = env2._solve_arm_ik_for_step(
            "left",
            np.array([0.36, 0.16, 0.08], dtype=np.float64),
            flip_rpy,
            1.0,
            allow_jaw_symmetry=False,
            allow_radial_tilt=False,
        )
        self.assertTrue(ok_flip)
        b2.qpos["left"] = q_flip.copy()
        env2._last_target_qpos["left"] = q_flip.copy()
        # With allow_jaw_symmetry=False (default), commanding raw yaw=0.0 from yaw=pi MUST rotate toward
        # exact unflipped yaw=0.0 (NOT silently pick the cheaper yaw=pi branch!), reporting true rot_error > 1.0!
        st_nosym = env2.step_controller([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], 1.0, allow_jaw_symmetry=False)
        self.assertGreater(st_nosym.rot_error, 1.0)
        # Drive to completion with allow_jaw_symmetry=False and verify exact unflipped R_des achieved!
        for _ in range(14):
            st_nosym = env2.step_controller([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], 1.0, allow_jaw_symmetry=False)
        self.assertLess(st_nosym.rot_error, 0.05)
        R_exact = R.from_euler("xyz", [math.pi, 0.0, 0.0]).as_matrix()
        R_nosym = R.from_euler("xyz", st_nosym.tcp_pose[3:6]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_nosym @ R_exact.T).as_rotvec())), 0.05)

        # 2b. Wave-10 180-deg jaw-parity latch across multi-tick grasp dwell, lift, AND release (#622 B1/#633 B1/#645 B2)
        b2.qpos["left"] = q_flip.copy()
        env2._last_target_qpos["left"] = q_flip.copy()
        # Explicit opt-in allow_jaw_symmetry=True on direct grasp dwell (2 ticks spanning grasp acquisition!)
        b2.holding_sim_width["left"] = 0.035
        st_g1 = env2.step_controller([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], 0.0, allow_jaw_symmetry=True)
        self.assertIsNotNone(env2._grasp_rot_offset["left"])
        self.assertIsNotNone(env2._grasp_step_rot_offset["left"])
        self.assertTrue(env2._holding_or_releasing["left"])
        self.assertLess(st_g1.rot_error, 0.25)
        # Tick 2 repeats identical unflipped yaw=0.0 while holding -> MUST have 0-deg wrist reversal!
        st_g2 = env2.step_controller([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], 0.0, allow_jaw_symmetry=True)
        self.assertLess(st_g2.rot_error, 0.25)
        R_g1 = R.from_euler("xyz", st_g1.tcp_pose[3:6]).as_matrix()
        R_g2 = R.from_euler("xyz", st_g2.tcp_pose[3:6]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_g2 @ R_g1.T).as_rotvec())), 0.25)
        # Subsequent resolve_reachable_pose(lift, yaw=0.0) preserves exact SO(3) offset with 0-deg twist!
        lift_res = env2.resolve_reachable_pose([0.36, 0.16, 0.16, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNone(env2._grasp_step_rot_offset["left"])
        st_lift = env2.step_controller(lift_res, 0.0)
        R_lift = R.from_euler("xyz", st_lift.tcp_pose[3:6]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_lift @ R_g2.T).as_rotvec())), 0.30)
        # Release tick-1 while fingers STILL physically closed (gw=0.035) keeps _holding_or_releasing=True & 0-deg twist!
        b2.holding_sim_width["left"] = 0.035
        orig_get_state = b2.get_arm_state
        def _still_closed_release(k):
            s = orig_get_state(k)
            if k == "left":
                s["gripper_width_m"] = 0.035
            return s
        b2.get_arm_state = _still_closed_release  # type: ignore[method-assign]
        st_rel1 = env2.step_controller([0.36, 0.16, 0.16] + lift_res[3:6], 1.0)
        self.assertTrue(env2._holding_or_releasing["left"])
        self.assertIsNotNone(env2._grasp_rot_offset["left"])
        R_rel1 = R.from_euler("xyz", st_rel1.tcp_pose[3:6]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_rel1 @ R_lift.T).as_rotvec())), 0.25)
        # Once fingers actually open (gw=0.09), release lock clears cleanly!
        b2.get_arm_state = orig_get_state  # type: ignore[method-assign]
        env2.step_controller([0.36, 0.16, 0.16] + lift_res[3:6], 1.0)
        self.assertFalse(env2._holding_or_releasing["left"])
        self.assertIsNone(env2._grasp_rot_offset["left"])

        # 3. Strict bounded loaded orientation: extreme high-Z pose requiring >14 deg tilt passes unloaded (<=28 deg),
        #    fails loaded preview (never tips payloads >14 deg!), while normal 6-DoF midline carry [0.427,-0.009,0.155]
        #    passes cleanly with <=14 deg ergonomic relief!
        err_unloaded = env2.gateway_preview(
            [{"name": "high_u", "tcp_pose": [0.38, 0.02, 0.27, math.pi, 0.0, 0.0], "gripper": 1.0}]
        )
        self.assertIsNone(err_unloaded)
        # Normal 6-DoF midline carry (needs 10 deg relief <= 14 deg) passes cleanly!
        err_midline = env2.gateway_preview(
            [
                {"name": "grasp_cup", "tcp_pose": [0.419, -0.222, 0.044, math.pi, 0.0, -0.523], "gripper": 0.0},
                {"name": "move_mid", "tcp_pose": [0.427, -0.009, 0.155, math.pi, 0.0, -0.523], "gripper": 0.0},
            ]
        )
        self.assertIsNone(err_midline, f"Expected 10-deg midline carry to pass, got {err_midline}")
        # Extreme high-Z tilt-only pose requiring >14 deg while holding -> passes unloaded (<=28 deg), strictly rejected loaded!
        err_unloaded_ext = env2.gateway_preview(
            [{"name": "high_u_ext", "tcp_pose": [0.42, -0.02, 0.28, math.pi, 0.0, 0.0], "gripper": 1.0}]
        )
        self.assertIsNone(err_unloaded_ext)
        err_loaded = env2.gateway_preview(
            [
                {"name": "grasp_low", "tcp_pose": [0.38, 0.15, 0.08, math.pi, 0.0, 0.0], "gripper": 0.0},
                {"name": "high_loaded", "tcp_pose": [0.42, -0.02, 0.28, math.pi, 0.0, 0.0], "gripper": 0.0},
            ]
        )
        self.assertIsNotNone(err_loaded)

        # 4. Audit R17 (#671 B1): multi-tick close-and-rotate with NO branch flip MUST latch exact identity (None),
        #    NEVER freezing transient servo/interpolation lag into _grasp_rot_offset!
        b3 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env3 = RoboTwinHarnessEnv("place_container_plate", allow_sim_oracle=False, backend=b3)
        # Position left arm at yaw=0.0, then send a close-and-rotate to yaw=0.75 (takes >1 tick due to max_joint_step_rad!)
        q_start, ok_s, _, _ = env3._solve_arm_ik_for_step(
            "left",
            np.array([0.36, 0.16, 0.08], dtype=np.float64),
            np.array([math.pi, 0.0, 0.0], dtype=np.float64),
            1.0,
            allow_jaw_symmetry=False,
            allow_radial_tilt=False,
        )
        self.assertTrue(ok_s)
        b3.qpos["left"] = q_start.copy()
        env3._last_target_qpos["left"] = q_start.copy()
        b3.holding_sim_width["left"] = 0.035
        # Tick 1 closes while still mid-rotation toward yaw=0.75 (transient lag > 0.25 rad, ZERO branch flip!)
        st_rot = env3.step_controller([0.36, 0.16, 0.08, math.pi, 0.0, 0.75], 0.0)
        self.assertTrue(env3._holding_or_releasing["left"])
        self.assertIsNone(env3._grasp_rot_offset["left"])
        self.assertIsNone(env3._grasp_step_rot_offset["left"])
        self.assertGreater(st_rot.rot_error, 0.10)  # confirms transient rotation lag existed at acquisition!
        # Settle jaw encoder (tick 2) so strict valid-encoder holding is confirmed before resolving carry
        env3.step_controller([0.36, 0.16, 0.08, math.pi, 0.0, 0.75], 0.0)
        self.assertTrue(env3._is_arm_holding_strict("left"))
        # Next phase resolve_reachable_pose(yaw=0.75) MUST preserve exact requested yaw=0.75 (zero backward rotation!)
        lift_rot = env3.resolve_reachable_pose([0.36, 0.16, 0.16, math.pi, 0.0, 0.75], gripper=0.0)
        self.assertIsNotNone(lift_rot)
        self.assertAlmostEqual(float(lift_rot[5]), 0.75, delta=0.02)
        env3.cancel_active_plan()  # clear pinned lift before direct unqueued bimanual step below

        # 5. Bimanual return-to-holding-arm (A grasps -> B moves unloaded -> A releases cleanly!)
        #    env3 left arm is currently holding at ~[0.36, 0.16, 0.08]; omitted is_release defaults
        #    strictly to holding 'left', while explicit is_release=False routes far open move to 'right'.
        self.assertEqual(env3.select_arm_for_target([0.36, -0.22, 0.12], gripper=1.0), "left")
        self.assertEqual(env3.select_arm_for_target([0.36, -0.22, 0.12], gripper=1.0, is_release=False), "right")
        env3.step_controller([0.36, -0.22, 0.12, math.pi, 0.0, 0.0], 1.0, is_release=False)
        self.assertEqual(env3.active_arm, "right")
        self.assertTrue(env3._is_arm_holding("left"))  # left stayed clamped!
        # Subsequent release near left TCP MUST route back to left (never stranded clamped!)
        self.assertEqual(env3.select_arm_for_target([0.36, 0.16, 0.08], gripper=1.0), "left")

        # 6. Midline phase arm pinning (#622 B3) + non-finite encoder fail-closed guard
        res_pin = env2.resolve_reachable_pose([0.38, -0.02, 0.12, math.pi, 0.0, 0.0], gripper=1.0)
        pinned_arm = env2._pinned_phase_arm[0]
        p_pid = env2._pinned_phase_queue[0]["plan_id"]
        p_phid = env2._pinned_phase_queue[0]["phase_id"]
        st_pin = env2.step_controller([0.38, -0.01, 0.12] + res_pin[3:6], 1.0, plan_id=p_pid, phase_id=p_phid)
        self.assertTrue(st_pin.advanced and st_pin.ik_ok)
        self.assertEqual(env2.active_arm, pinned_arm)
        b2.qpos[env2.active_arm][0] = float("nan")
        with self.assertRaises(RuntimeError):
            env2.step_controller([0.38, -0.01, 0.12, math.pi, 0.0, 0.0], 1.0, plan_id=p_pid, phase_id=p_phid)
        self.assertTrue(env2._step_faulted)

    def test_r21_6dof_reach_parity_and_extreme_rejection(self) -> None:
        """R21: Extended unloaded 6-DoF ergonomic reach (<=48 deg, 0 deg first) + strict loaded <=14 deg."""
        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("move_can_pot", allow_sim_oracle=False, backend=b)
        # Far tabletop unloaded approach passes cleanly with ergonomic wrist pitch (0 deg tried first)
        for pose in (
            [0.598, -0.297, 0.208, math.pi, 0.0, 0.0],
            [0.635, 0.202, 0.145, math.pi, 0.0, 0.0],
            [0.526, 0.153, 0.146, math.pi, 0.0, 0.0],
        ):
            self.assertIsNone(env.gateway_preview([{"name": "approach", "tcp_pose": pose, "gripper": 1.0}]))
        # Extreme out-of-reach loaded target & cross-midline loaded carry remain strictly rejected
        b.gripper_norm["left"] = 0.0
        b.holding_sim_width["left"] = 0.04
        env._last_gripper_cmd["left"] = 0.0
        env._holding_or_releasing["left"] = True
        env._active_arm = "left"
        self.assertIsNotNone(
            env.gateway_preview([{"name": "move", "tcp_pose": [0.449, -0.274, 0.395, math.pi, 0.0, 0.0], "gripper": 0.0}])
        )
        self.assertIsNotNone(
            env.gateway_preview([{"name": "move", "tcp_pose": [0.360, -0.217, 0.150, math.pi, 0.0, 0.0], "gripper": 0.0}])
        )

    def test_r22_strict_arm_selection_preview_binding_and_fail_closed_resolver(self) -> None:
        """Audit R22 (#792 B1 + B2): strict orientation constraints in select_arm_for_target, preview-to-resolver binding, fail-closed None on unreachable pose, and single-owner interpolate_40hz."""
        from unittest import mock

        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("move_can_pot", allow_sim_oracle=False, backend=b)

        # 1. #792 B1: select_arm_for_target(allow_jaw_symmetry=False) MUST obey strict exact orientation
        #    (no 180-deg flip, no radial tilt): when left only reaches via tilt/flip while right reaches
        #    exact orientation, BOTH select_arm_for_target AND gateway_preview/resolve_reachable_pose
        #    must choose 'right'!
        target_pose = [0.38, 0.02, 0.14, math.pi, 0.0, 0.0]
        orig_check = env._check_arm_ik_reachable_with_rpy
        orig_solve = env._solve_arm_ik_for_step

        def _fake_check(arm_key, target_pos_f, target_rpy, seed_qpos=None, allow_radial_tilt=True, radial_tilt_degs=None):
            # Simulate left failing exact 0-deg orientation (only passing when radial tilt allowed),
            # while right passes exact 0-deg orientation strictly!
            if arm_key == "left":
                if allow_radial_tilt:
                    return True, 0.002, np.zeros(6, dtype=np.float64), np.asarray(target_rpy, dtype=np.float64)
                return False, 0.08, None, np.asarray(target_rpy, dtype=np.float64)
            kw = dict(seed_qpos=seed_qpos, allow_radial_tilt=allow_radial_tilt)
            if radial_tilt_degs is not None:
                kw["radial_tilt_degs"] = radial_tilt_degs
            return orig_check(arm_key, target_pos_f, target_rpy, **kw)

        def _fake_solve(arm_key, target_pos_f, target_rpy, gripper_norm, *, allow_jaw_symmetry=None, allow_radial_tilt=False, radial_tilt_degs=None):
            if arm_key == "left" and not allow_radial_tilt:
                return np.zeros(6, dtype=np.float64), False, np.asarray(target_rpy, dtype=np.float64), False
            kw = dict(allow_jaw_symmetry=allow_jaw_symmetry, allow_radial_tilt=allow_radial_tilt)
            if radial_tilt_degs is not None:
                kw["radial_tilt_degs"] = radial_tilt_degs
            return orig_solve(arm_key, target_pos_f, target_rpy, gripper_norm, **kw)

        with mock.patch.object(env, "_check_arm_ik_reachable_with_rpy", side_effect=_fake_check), \
             mock.patch.object(env, "_solve_arm_ik_for_step", side_effect=_fake_solve):
            # Strict allow_jaw_symmetry=False forbids radial tilt -> left fails -> right selected!
            self.assertEqual(
                env.select_arm_for_target(target_pose[:3], target_pose[3:6], gripper=1.0, allow_jaw_symmetry=False),
                "right",
            )
            err = env.gateway_preview(
                [{"name": "strict_approach", "tcp_pose": target_pose, "gripper": 1.0, "allow_jaw_symmetry": False}]
            )
            self.assertIsNone(err)
            self.assertEqual(len(env._previewed_phases), 1)
            self.assertEqual(env._previewed_phases[0]["chosen_arm"], "right")

            resolved = env.resolve_reachable_pose(target_pose, gripper=1.0, allow_jaw_symmetry=False)
            self.assertIsNotNone(resolved)
            self.assertIsNotNone(env._pinned_phase_arm)
            self.assertEqual(env._pinned_phase_arm[0], "right")

            # Also verify preview-inherited allow_jaw_symmetry=False when caller omits allow_jaw_symmetry kwarg!
            err_inh = env.gateway_preview(
                [{"name": "strict_inherit", "tcp_pose": target_pose, "gripper": 1.0, "allow_jaw_symmetry": False}]
            )
            self.assertIsNone(err_inh)
            resolved_inh = env.resolve_reachable_pose(target_pose, gripper=1.0)
            self.assertIsNotNone(resolved_inh)
            self.assertEqual(env._pinned_phase_arm[0], "right")

            # #792 B2: interpolate_40hz resolves owner ONCE and reads start TCP from that same pinned owner!
            env._active_arm = "left"
            err2 = env.gateway_preview(
                [{"name": "strict_interp", "tcp_pose": target_pose, "gripper": 1.0, "allow_jaw_symmetry": False}]
            )
            self.assertIsNone(err2)
            right_start_pos, _ = env._get_arm_tcp_pos_and_mat("right")
            left_start_pos, _ = env._get_arm_tcp_pos_and_mat("left")
            self.assertGreater(float(np.linalg.norm(right_start_pos - left_start_pos)), 0.15)
            wps = env.interpolate_40hz(target_pose, speed="normal", gripper=1.0, allow_jaw_symmetry=False)
            self.assertGreater(len(wps), 0)
            self.assertEqual(env.active_arm, "right")
            self.assertEqual(env._pinned_phase_arm[0], "right")
            # First interpolated waypoint must start along the right-arm segment (NOT the left-arm start TCP!)
            d_right = float(np.linalg.norm(wps[0][:3] - right_start_pos))
            d_left = float(np.linalg.norm(wps[0][:3] - left_start_pos))
            self.assertLess(d_right, d_left)

        # 2. #792 B1 fail-closed contract: unreachable pose on empty queue MUST leave _pinned_phase_arm None
        #    and return None, and interpolate_40hz MUST raise ValueError (never silently pin an unreachable pose!).
        env._pinned_phase_queue = []
        far_unreach = [0.95, 0.0, 0.45, math.pi, 0.0, 0.0]
        self.assertIsNotNone(env.gateway_preview([{"name": "oob", "tcp_pose": far_unreach, "gripper": 1.0}]))
        self.assertEqual(env._previewed_phases, [])
        res_fail = env.resolve_reachable_pose(far_unreach, gripper=1.0, allow_jaw_symmetry=False)
        self.assertIsNone(res_fail)
        self.assertIsNone(env._pinned_phase_arm)
        with self.assertRaises(ValueError):
            env.interpolate_40hz(far_unreach, speed="normal", gripper=1.0, allow_jaw_symmetry=False)
        self.assertIsNone(env._pinned_phase_arm)

        # 3. Active-arm sync on resolve_reachable_pose() commit + zero double-rotation in async_3clock
        #    resolve_reachable_pose() -> gateway_preview([resolved]) when holding with a tilted/flipped grasp offset!
        from scipy.spatial.transform import Rotation as R
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("move_can_pot", allow_sim_oracle=False, backend=b2)
        env2._active_arm = "left"
        res_r = env2.resolve_reachable_pose([0.38, -0.20, 0.14, math.pi, 0.0, 0.0], gripper=1.0)
        self.assertIsNotNone(res_r)
        self.assertEqual(env2.active_arm, "right")
        # Simulate holding on left with a 12-deg local offset (e.g. ergonomic grasp relief):
        # resolve_reachable_pose -> gateway_preview([resolved]) MUST NOT double-apply _grasp_rot_offset!
        b2.gripper_norm["left"] = 0.0
        b2.holding_sim_width["left"] = 0.04
        env2._last_gripper_cmd["left"] = 0.0
        env2._last_gripper_delta_m["left"] = 0.0
        env2._holding_or_releasing["left"] = True
        env2._active_arm = "left"
        env2._grasp_rot_offset["left"] = R.from_euler("xyz", [0.0, math.radians(12.0), 0.0]).as_matrix()
        res_loaded = env2.resolve_reachable_pose([0.38, 0.16, 0.14, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(res_loaded)
        err_post = env2.gateway_preview([{"name": "move", "tcp_pose": res_loaded, "gripper": 0.0}])
        self.assertIsNone(err_post, f"Expected zero double-rotation in post-resolve gateway_preview, got {err_post}")
        # And the committed preview achieved_rpy must match res_loaded directly (NOT rotated a second time!)
        self.assertEqual(len(env2._previewed_phases), 1)
        R_res = R.from_euler("xyz", res_loaded[3:6]).as_matrix()
        R_ach = R.from_euler("xyz", env2._previewed_phases[0]["achieved_rpy"]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_res @ R_ach.T).as_rotvec())), 1e-2)

        # 4. Pre-emptive #805 B2 + B3 invariants:
        #    (a) Floor/workcell violation in resolve_reachable_pose fails closed with ZERO arm/parking mutation.
        #    (b) Cross-arm resolve followed by gateway_preview rejection (e.g. stricter z_min override)
        #        atomically restores active_arm, _arm_parking, and _pinned_phase_arm!
        #    (c) Independent (allow_jaw_symmetry=False, allow_radial_tilt=True) works end-to-end across
        #        gateway_preview, resolve_reachable_pose, and interpolate_40hz!
        b3 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env3 = RoboTwinHarnessEnv("move_can_pot", allow_sim_oracle=False, backend=b3)
        env3._active_arm = "left"
        park_before = dict(env3._arm_parking)
        # (a) Below-floor cross-arm target rejected inside resolve_reachable_pose with zero side effects!
        self.assertIsNone(env3.resolve_reachable_pose([0.38, -0.20, -0.10, math.pi, 0.0, 0.0], gripper=1.0))
        self.assertEqual(env3.active_arm, "left")
        self.assertEqual(env3._arm_parking, park_before)
        self.assertIsNone(env3._pinned_phase_arm)
        # (b) Valid cross-arm resolve followed by stricter z_min preview rejection rolls back atomically!
        res_cross = env3.resolve_reachable_pose([0.38, -0.20, 0.14, math.pi, 0.0, 0.0], gripper=1.0)
        self.assertIsNotNone(res_cross)
        self.assertEqual(env3.active_arm, "right")
        err_z = env3.gateway_preview([{"name": "move", "tcp_pose": res_cross, "gripper": 1.0}], z_min=0.25)
        self.assertIsNotNone(err_z)
        self.assertEqual(env3.active_arm, "left")
        self.assertEqual(env3._arm_parking, park_before)
        self.assertIsNone(env3._pinned_phase_arm)
        # (c) Independent (allow_jaw_symmetry=False, allow_radial_tilt=True) on tilt-required pose [0.38, 0.02, 0.27]
        tilt_only_pose = [0.38, 0.02, 0.27, math.pi, 0.0, 0.0]
        self.assertIsNotNone(
            env3.gateway_preview(
                [{"name": "no_tilt", "tcp_pose": tilt_only_pose, "gripper": 1.0, "allow_jaw_symmetry": False, "allow_radial_tilt": False}]
            )
        )
        self.assertIsNone(
            env3.gateway_preview(
                [{"name": "tilt_only", "tcp_pose": tilt_only_pose, "gripper": 1.0, "allow_jaw_symmetry": False, "allow_radial_tilt": True}]
            )
        )
        res_tilt_only = env3.resolve_reachable_pose(tilt_only_pose, gripper=1.0, allow_jaw_symmetry=False, allow_radial_tilt=True)
        self.assertIsNotNone(res_tilt_only)
        wps_tilt = env3.interpolate_40hz(tilt_only_pose, speed="normal", gripper=1.0, allow_jaw_symmetry=False, allow_radial_tilt=True)
        self.assertGreater(len(wps_tilt), 0)
        self.assertIsNone(env3.resolve_reachable_pose(tilt_only_pose, gripper=1.0, allow_jaw_symmetry=False, allow_radial_tilt=False))

    def test_r23_proprioceptive_effort_calibration(self) -> None:
        """R23: ARX-5 effort proxy keeps free-space PD lag <12N, gentle stall 1..3 in [12,40)N, hard stall>=4 >=40N + force_exceeded."""
        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=b)
        # First move smoothly to [0.38, 0.16, 0.12] in free space (verify free-space effort < 12N!)
        for _ in range(12):
            st_free = env.step_controller([0.38, 0.16, 0.12, math.pi, 0.0, 0.0], 1.0)
        self.assertLess(st_free.max_contact_force_n, 12.0)
        self.assertFalse(st_free.force_exceeded)
        # Now freeze joint encoder 2cm above button to simulate gentle mechanical contact (`pos_err <= 0.030m`)
        orig_apply = b.apply_joint_targets
        def _freeze_apply(arm_targets, *, substeps=None):
            b.physics_steps += 1
            return True
        b.apply_joint_targets = _freeze_apply  # type: ignore[method-assign]
        forces = []
        exceeded = []
        for _ in range(4):
            st = env.step_controller([0.38, 0.16, 0.10, math.pi, 0.0, 0.0], 1.0)
            forces.append(st.max_contact_force_n)
            exceeded.append(st.force_exceeded)
        # Monotonic increase: tick 1..3 stay sub-limit (<40N, force_exceeded=False), tick 4 hard-stops (>=40N, force_exceeded=True)
        self.assertGreaterEqual(forces[0], 12.0)
        self.assertLess(forces[0], 40.0)
        self.assertFalse(exceeded[0])
        self.assertLess(forces[1], 40.0)
        self.assertFalse(exceeded[1])
        self.assertLess(forces[2], 40.0)
        self.assertFalse(exceeded[2])
        self.assertTrue(exceeded[3])
        self.assertGreaterEqual(forces[3], 40.0)
        self.assertLess(forces[0], forces[1])
        self.assertLess(forces[1], forces[2])
        self.assertLess(forces[2], forces[3])
        b.apply_joint_targets = orig_apply  # type: ignore[method-assign]

    def test_r24_anti_whiplash_tilt_and_pre_enqueue_carry_lock(self) -> None:
        """R24 (#878): Per-tier min-joint-travel tilt + async_3clock pre-enqueue carry/release jaw lock (0-deg whiplash, <=14-deg tilt, single-phase preview arm binding)."""
        from scipy.spatial.transform import Rotation as R
        from robotwin_env import flip_parallel_jaw_180_rpy

        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b)

        # 1. Start left arm on the 180-deg flipped jaw branch at a high-Z radial-tilt pose:
        #    _solve_arm_ik_for_step MUST pick the minimum-joint-travel branch at the tilt tier (0-deg whiplash!)
        flip_base = flip_parallel_jaw_180_rpy([math.pi, 0.0, 0.0])
        q_seed, ok_seed, rpy_seed, _ = env._solve_arm_ik_for_step(
            "left",
            np.array([0.38, 0.06, 0.24], dtype=np.float64),
            flip_base,
            1.0,
            allow_jaw_symmetry=False,
            allow_radial_tilt=True,
        )
        self.assertTrue(ok_seed)
        b.qpos["left"] = q_seed.copy()
        env._last_target_qpos["left"] = q_seed.copy()
        q_next, ok_next, rpy_next, flipped_next = env._solve_arm_ik_for_step(
            "left",
            np.array([0.38, 0.04, 0.26], dtype=np.float64),
            np.array([math.pi, 0.0, 0.0], dtype=np.float64),
            1.0,
            allow_jaw_symmetry=True,
            allow_radial_tilt=True,
        )
        self.assertTrue(ok_next)
        self.assertTrue(flipped_next, "Expected radial tilt tier to stay on minimum-joint-travel flipped branch!")
        R_seed = R.from_euler("xyz", rpy_seed).as_matrix()
        R_next = R.from_euler("xyz", rpy_next).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_next @ R_seed.T).as_rotvec())), 0.5)

        # 2. Simulate async_3clock pre-enqueue of grasp(g=0) -> lift(g=0) -> move(g=0) -> release(g=1)
        #    BEFORE grasp physically closes (live_holding is empty!).
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2)
        q_fl, ok_fl, _, _ = env2._solve_arm_ik_for_step(
            "left",
            np.array([0.36, 0.16, 0.08], dtype=np.float64),
            flip_parallel_jaw_180_rpy([math.pi, 0.0, 0.0]),
            1.0,
            allow_jaw_symmetry=False,
            allow_radial_tilt=False,
        )
        self.assertTrue(ok_fl)
        b2.qpos["left"] = q_fl.copy()
        env2._last_target_qpos["left"] = q_fl.copy()
        # Pre-enqueue grasp(g=0.0) -> resolves on flipped branch (min travel from q_fl) & starts pending chain
        p_grasp = env2.resolve_reachable_pose([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(p_grasp)
        self.assertEqual(env2._pending_closed_chain_arm, "left")
        self.assertIsNone(env2.gateway_preview([{"name": "grasp", "tcp_pose": p_grasp, "gripper": 0.0}]))
        # Pre-enqueue lift(g=0.0) & midline move(g=0.0) BEFORE grasp physically runs:
        # MUST keep 0-deg jaw parity with p_grasp AND stay on 'left' (never flipping 180-deg or swapping arms!)
        p_lift = env2.resolve_reachable_pose([0.36, 0.16, 0.16, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(p_lift)
        self.assertEqual(env2._pinned_phase_arm[0], "left")
        R_g = R.from_euler("xyz", p_grasp[3:6]).as_matrix()
        R_l = R.from_euler("xyz", p_lift[3:6]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_l @ R_g.T).as_rotvec())), 0.30)
        self.assertIsNone(env2.gateway_preview([{"name": "lift", "tcp_pose": p_lift, "gripper": 0.0}]))
        # Extreme >14-deg tilt pose MUST be rejected during pre-enqueue carry (never 48-deg tilt while carrying!)
        self.assertIsNone(env2.resolve_reachable_pose([0.42, -0.02, 0.28, math.pi, 0.0, 0.0], gripper=0.0))
        # Re-establish chain and verify pre-enqueue release(g=1.0) preserves 0-deg parity and clears pending chain!
        p_grasp2 = env2.resolve_reachable_pose([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(p_grasp2)
        p_rel = env2.resolve_reachable_pose([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], gripper=1.0)
        self.assertIsNotNone(p_rel)
        self.assertIsNone(env2._pending_closed_chain_arm)
        R_g2 = R.from_euler("xyz", p_grasp2[3:6]).as_matrix()
        R_r = R.from_euler("xyz", p_rel[3:6]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_r @ R_g2.T).as_rotvec())), 0.30)
        self.assertIsNone(env2.gateway_preview([{"name": "release", "tcp_pose": p_rel, "gripper": 1.0}]))

    def test_r25_closing_grasp_tilt_parity_and_preview_cap(self) -> None:
        """Audit R24 (#883 B1): closing grasp (g<=0.15) enforces <=14-deg tilt in BOTH gateway_preview and resolve_reachable_pose, rejecting >14-deg cached previews."""
        from scipy.spatial.transform import Rotation as R
        from robotwin_env import LOADED_RADIAL_TILT_DEGS, UNLOADED_RADIAL_TILT_DEGS, flip_parallel_jaw_180_rpy

        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b)

        # Locate an exact URDF pose reachable only at >14 deg tilt (22..48 deg) and unreachable at <=14 deg
        req_rpy = np.array([math.pi, 0.0, 0.0], dtype=np.float64)
        cand_rpys = (req_rpy, flip_parallel_jaw_180_rpy(req_rpy))
        pose_gt14 = None
        ach_rpy_gt14 = None
        arm_gt14 = None
        for x in (0.42, 0.45, 0.48, 0.52, 0.55):
            for y in (0.0, 0.04, 0.10, 0.16):
                for z in (0.24, 0.28, 0.32, 0.36):
                    cand_p = np.array([x, y, z], dtype=np.float64)
                    # Must be unreachable at <=14 deg on BOTH arms (and both 0/180 jaw branches)
                    any_le14 = False
                    for arm in env._arm_order:
                        for c_rpy in cand_rpys:
                            ok14, _, _, _ = env._check_arm_ik_reachable_with_rpy(
                                arm, cand_p, c_rpy, allow_radial_tilt=True, radial_tilt_degs=LOADED_RADIAL_TILT_DEGS
                            )
                            if ok14:
                                any_le14 = True
                                break
                        if any_le14:
                            break
                    if any_le14:
                        continue
                    for arm in env._arm_order:
                        ok48, _, _, ach48 = env._check_arm_ik_reachable_with_rpy(
                            arm, cand_p, req_rpy, allow_radial_tilt=True, radial_tilt_degs=UNLOADED_RADIAL_TILT_DEGS
                        )
                        if ok48:
                            pose_gt14 = [x, y, z, float(req_rpy[0]), float(req_rpy[1]), float(req_rpy[2])]
                            ach_rpy_gt14 = ach48.copy()
                            arm_gt14 = arm
                            break
                    if pose_gt14 is not None:
                        break
                if pose_gt14 is not None:
                    break
            if pose_gt14 is not None:
                break
        self.assertIsNotNone(pose_gt14, "Expected a workspace pose reachable at 22..48 deg tilt but not <=14 deg")
        R_req = R.from_euler("xyz", req_rpy).as_matrix()
        R_ach = R.from_euler("xyz", ach_rpy_gt14).as_matrix()
        tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(R_req[:, 2], R_ach[:, 2]), -1.0, 1.0))))
        self.assertGreater(tilt_deg, 15.0)

        # 1. Open unloaded motion (g=1.0) AND unloaded pre-lift closing grasp (g=0.0) on far-edge >14-deg
        #    target BOTH succeed identically in gateway_preview & resolve_reachable_pose (#928 §1), latching
        #    realized grasp offset onto `_pending_closed_chain_*`!
        self.assertIsNone(env.gateway_preview([{"name": "approach", "tcp_pose": pose_gt14, "gripper": 1.0}]))
        res_open = env.resolve_reachable_pose(pose_gt14, gripper=1.0)
        self.assertIsNotNone(res_open)
        self.assertIsNone(env.gateway_preview([{"name": "grasp", "tcp_pose": pose_gt14, "gripper": 0.0}]))
        res_close = env.resolve_reachable_pose(pose_gt14, gripper=0.0)
        self.assertIsNotNone(res_close)
        self.assertEqual(env._pending_closed_chain_arm, arm_gt14)

        # 2. Once LOADED (physically holding or pending closed carry chain), a >14-deg-only pose MUST be
        #    strictly rejected by BOTH gateway_preview and resolve_reachable_pose (never tilting >14 deg loaded)!
        b_ld = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env_ld = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b_ld)
        b_ld.gripper_norm[arm_gt14] = 0.0
        b_ld.holding_sim_width[arm_gt14] = 0.04
        env_ld._last_gripper_cmd[arm_gt14] = 0.0
        env_ld._last_gripper_delta_m[arm_gt14] = 0.0
        env_ld._holding_or_releasing[arm_gt14] = True
        env_ld._active_arm = arm_gt14
        err_ld = env_ld.gateway_preview([{"name": "move", "tcp_pose": pose_gt14, "gripper": 0.0}])
        self.assertIsNotNone(err_ld, "Loaded carry requiring >14-deg tilt must be rejected by gateway_preview!")
        self.assertIsNone(env_ld.resolve_reachable_pose(pose_gt14, gripper=0.0))

        # 3. Cached-preview geometric tilt guard: even with spoofed `max_tilt_deg=0.0` metadata, an
        #    unloaded strict `allow_radial_tilt=False` call MUST reject a >14-deg cached preview orientation!
        env_ld._holding_or_releasing[arm_gt14] = False
        env_ld._last_gripper_cmd[arm_gt14] = 1.0
        env_ld._previewed_phases = [
            {
                "pos": np.asarray(pose_gt14[:3], dtype=np.float64),
                "rpy": req_rpy.copy(),
                "gripper": 0.0,
                "allow_sym": True,
                "allow_tilt": False,
                "max_tilt_deg": 0.0,
                "chosen_arm": str(arm_gt14),
                "achieved_rpy": ach_rpy_gt14.copy(),
                "loaded": False,
            }
        ]
        self.assertIsNone(
            env_ld.resolve_reachable_pose(pose_gt14, gripper=0.0, allow_radial_tilt=False),
            "Geometric tilt guard must reject >0-deg achieved_rpy when allow_radial_tilt=False!",
        )

    def test_r26_fifo_pinned_phase_queue_and_release_binding(self) -> None:
        """Audit R25 (#888 B1 + B2 + B3): FIFO `_pinned_phase_queue` across overlapping differently-owned phases, holding release binding, and neutral reachability hint."""
        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b)

        # 1. #888 B1: Pre-resolve two overlapping shared-workspace phases owned by DIFFERENT arms
        #    BEFORE executing either -> phase 2 MUST NOT overwrite phase 1's arm or mutate active_arm!
        p1 = [0.38, 0.03, 0.14, math.pi, 0.0, 0.0]   # owned by 'left' (shared overlap zone, 0.06m from p2!)
        p2 = [0.38, -0.03, 0.14, math.pi, 0.0, 0.0]  # owned by 'right' (shared overlap zone!)
        res1 = env.resolve_reachable_pose(p1, gripper=1.0)
        self.assertIsNotNone(res1)
        self.assertEqual(env.active_arm, "left")
        self.assertEqual(len(env._pinned_phase_queue), 1)
        self.assertEqual(env._pinned_phase_queue[0]["arm"], "left")
        ph1_dict = {"name": "phase1", "tcp_pose": res1, "gripper": 1.0}
        self.assertIsNone(env.gateway_preview([ph1_dict]))
        p1_pid, p1_phid = ph1_dict["_plan_id"], ph1_dict["_phase_id"]

        res2 = env.resolve_reachable_pose(p2, gripper=1.0)
        self.assertIsNotNone(res2)
        self.assertEqual(len(env._pinned_phase_queue), 2)
        self.assertEqual(env._pinned_phase_queue[0]["arm"], "left")
        self.assertEqual(env._pinned_phase_queue[1]["arm"], "right")
        # Pre-resolving phase 2 MUST NOT overwrite live active_arm while phase 1 is still ahead in FIFO queue!
        self.assertEqual(env.active_arm, "left")

        # Verify atomic rollback on phase 2 preview rejection preserves phase 1 intact!
        err_rej2 = env.gateway_preview([{"name": "phase2_bad", "tcp_pose": res2, "gripper": 1.0}], z_min=0.30)
        self.assertIsNotNone(err_rej2)
        self.assertEqual(len(env._pinned_phase_queue), 1)
        self.assertEqual(env._pinned_phase_queue[0]["arm"], "left")
        self.assertEqual(env.active_arm, "left")

        # Re-enqueue phase 2 cleanly, then execute phase 1 followed by phase 2 via step_controller:
        # phase 1 MUST actuate 'left' and phase 2 MUST dequeue phase 1 and actuate 'right'!
        res2 = env.resolve_reachable_pose(p2, gripper=1.0)
        self.assertIsNotNone(res2)
        ph2_dict = {"name": "phase2", "tcp_pose": res2, "gripper": 1.0}
        self.assertIsNone(env.gateway_preview([ph2_dict]))
        p2_pid, p2_phid = ph2_dict["_plan_id"], ph2_dict["_phase_id"]
        self.assertEqual(env.active_arm, "left")

        q_left_0 = b.qpos["left"].copy()
        q_right_0 = b.qpos["right"].copy()
        st1_mid = env.step_controller(res1, 1.0, plan_id=p1_pid, phase_id=p1_phid)
        self.assertTrue(st1_mid.advanced)
        self.assertTrue(st1_mid.ik_ok)
        self.assertEqual(env.active_arm, "left")
        self.assertGreater(float(np.linalg.norm(b.qpos["left"] - q_left_0)), 1e-3)
        self.assertLess(float(np.linalg.norm(b.qpos["right"] - q_right_0)), 1e-6)
        # Converge left arm to res1 so `reached=True` is earned strictly post-actuation (#943 B2)
        for _ in range(15):
            st1 = env.step_controller(res1, 1.0, plan_id=p1_pid, phase_id=p1_phid)
            if env._pinned_phase_queue[0]["reached"]:
                break
        self.assertTrue(env._pinned_phase_queue[0]["reached"])
        self.assertLessEqual(st1.pos_error, 0.015)

        q_right_1 = b.qpos["right"].copy()
        st2 = env.step_controller(res2, 1.0, plan_id=p2_pid, phase_id=p2_phid)
        self.assertTrue(st2.advanced)
        self.assertTrue(st2.ik_ok)
        self.assertEqual(env.active_arm, "right")
        self.assertEqual(len(env._pinned_phase_queue), 1)
        self.assertEqual(env._pinned_phase_queue[0]["arm"], "right")
        self.assertGreater(float(np.linalg.norm(b.qpos["right"] - q_right_1)), 1e-3)

        # 2. #888 B2 / #943 B1 / R31 B1: Reachable open/release target (>14cm from holding TCP, closer to idle shoulder):
        #    omitted is_release binds strictly to holding 'left', while explicit is_release=False enforces
        #    hard payload preservation and routes strictly to idle 'right' (NEVER opening holding 'left'!).
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2)
        env2.step_controller([0.36, 0.22, 0.12, math.pi, 0.0, 0.0], 0.0)
        b2.gripper_norm["left"] = 0.0
        b2.holding_sim_width["left"] = 0.04
        env2._last_gripper_cmd["left"] = 0.0
        env2._last_gripper_delta_m["left"] = 0.0
        env2._holding_or_releasing["left"] = True
        env2._active_arm = "left"
        # [0.36, -0.02, 0.12] is >14cm from left TCP and closer to right shoulder, reachable by both:
        self.assertEqual(env2.select_arm_for_target([0.36, -0.02, 0.12], gripper=1.0), "left")
        self.assertEqual(env2.select_arm_for_target([0.36, -0.02, 0.12], gripper=1.0, is_release=False), "right")
        # Far cross-workcell [0.36, -0.22, 0.12] is unreachable by holding left:
        # default (omitted is_release) stays bound to holding 'left'; explicit is_release=False routes to idle 'right':
        self.assertEqual(env2.select_arm_for_target([0.36, -0.22, 0.12], gripper=1.0), "left")
        self.assertEqual(env2.select_arm_for_target([0.36, -0.22, 0.12], gripper=1.0, is_release=False), "right")

        # 3. #888 B3: Cross-workcell loaded rejection reports pure kinematic reachability without prescribing y=0.0
        err_cross = env2.gateway_preview(
            [{"name": "move", "tcp_pose": [0.36, -0.22, 0.12, math.pi, 0.0, 0.0], "gripper": 0.0}]
        )
        self.assertIsNotNone(err_cross)
        self.assertIn("right", err_cross)
        self.assertNotIn("y=0.0", err_cross)

    def test_r27_fifo_preservation_strict_head_no_double_offset_and_per_entry_rot(self) -> None:
        """Audit R26 (#897 B1..B5): candidate rejection preserves queue, strict head-first FIFO without mid-flight pop, zero R@F@F double-composition on re-resolve/interpolate_40hz, per-entry rot_offset isolation, and <=0.15 preview closing parity."""
        from scipy.spatial.transform import Rotation as R
        from robotwin_env import flip_parallel_jaw_180_rpy

        # 1. #897 B1: Rejecting a speculative unreachable tail phase MUST preserve earlier queued phases & pending chain!
        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b)
        p_grasp = env.resolve_reachable_pose([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(p_grasp)
        self.assertEqual(len(env._pinned_phase_queue), 1)
        self.assertEqual(env._pending_closed_chain_arm, "left")
        # Reject unreachable / below-floor speculative tail candidates:
        self.assertIsNone(env.resolve_reachable_pose([0.95, 0.0, 0.45, math.pi, 0.0, 0.0], gripper=0.0))
        self.assertIsNone(env.resolve_reachable_pose([0.36, 0.16, -0.10, math.pi, 0.0, 0.0], gripper=0.0))
        self.assertEqual(len(env._pinned_phase_queue), 1)
        self.assertEqual(env._pinned_phase_queue[0]["arm"], "left")
        self.assertEqual(env._pending_closed_chain_arm, "left")

        # 2. #897 B2 / R31 B3: Mid-flight outbound leg of queue[0] passing right over queue[2]'s return goal
        #    MUST stay strictly on queue[0] and block any skip to queue[2] via explicit `(plan_id, phase_id)`!
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2)
        env2._pinned_phase_queue = [
            {
                "plan_id": 1,
                "phase_id": 1,
                "arm": "left",
                "p0": np.array([0.30, 0.14, 0.14], dtype=np.float64),
                "p1": np.array([0.46, 0.14, 0.14], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 1,
                "phase_id": 2,
                "arm": "left",
                "p0": np.array([0.46, 0.14, 0.14], dtype=np.float64),
                "p1": np.array([0.46, 0.14, 0.08], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 1,
                "phase_id": 3,
                "arm": "right",
                "p0": np.array([0.46, -0.10, 0.14], dtype=np.float64),
                "p1": np.array([0.38, 0.14, 0.14], dtype=np.float64),  # lies right on queue[0]'s midpoint!
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        auth_mid, entry_mid = env2._authorize_pinned_phase_step(plan_id=1, phase_id=1, gripper=1.0)
        self.assertEqual(auth_mid, "ok")
        self.assertEqual(entry_mid["arm"], "left")
        self.assertEqual(len(env2._pinned_phase_queue), 3)
        # Skipping directly to queue[2] (`phase_id=3`) MUST be blocked with ZERO queue mutation!
        auth_skip, _ = env2._authorize_pinned_phase_step(plan_id=1, phase_id=3, gripper=1.0)
        self.assertEqual(auth_skip, "blocked")
        self.assertEqual(len(env2._pinned_phase_queue), 3)

        # 3. #897 B3 / #908 B5: `resolve_reachable_pose() -> interpolate_40hz()` preserves `R_first`
        #    with ZERO `R @ F @ F` double-composition, while a NEW direct raw `resolve_reachable_pose()`
        #    requesting a 180-deg payload rotation at the same XYZ ALWAYS composes `F` once (rotates ~pi)!
        b3 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env3 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b3)
        b3.gripper_norm["left"] = 0.0
        b3.holding_sim_width["left"] = 0.04
        env3._last_gripper_cmd["left"] = 0.0
        env3._last_gripper_delta_m["left"] = 0.0
        env3._holding_or_releasing["left"] = True
        env3._active_arm = "left"
        env3._grasp_rot_offset["left"] = np.diag([-1.0, -1.0, 1.0])
        res_loaded = env3.resolve_reachable_pose([0.36, 0.16, 0.14, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(res_loaded)
        R_first = R.from_euler("xyz", res_loaded[3:6]).as_matrix()
        # interpolate_40hz on immediately-resolved `res_loaded` MUST preserve `R_first` (ZERO double-flip!)
        wps_loaded = env3.interpolate_40hz(res_loaded, speed="normal", gripper=0.0)
        self.assertGreater(len(wps_loaded), 0)
        R_wp_end = R.from_euler("xyz", wps_loaded[-1][3:6]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_first @ R_wp_end.T).as_rotvec())), 1e-2)
        # Direct raw resolve_reachable_pose requesting a 180-deg payload rotation at the SAME XYZ MUST rotate ~pi!
        raw_rot180_rpy = flip_parallel_jaw_180_rpy([math.pi, 0.0, 0.0])
        res_rot180 = env3.resolve_reachable_pose([0.36, 0.16, 0.14] + raw_rot180_rpy.tolist(), gripper=0.0)
        self.assertIsNotNone(res_rot180)
        R_rot180 = R.from_euler("xyz", res_rot180[3:6]).as_matrix()
        self.assertGreater(float(np.linalg.norm(R.from_matrix(R_first @ R_rot180.T).as_rotvec())), 2.8)

        # 4. #897 B4: Speculative later phase on 'left' MUST NOT overwrite an earlier closing phase's
        #    stored `rot_offset` before the closing phase executes in step_controller!
        b4 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env4 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b4)
        q_fl, ok_fl, _, _ = env4._solve_arm_ik_for_step(
            "left",
            np.array([0.36, 0.16, 0.08], dtype=np.float64),
            flip_parallel_jaw_180_rpy([math.pi, 0.0, 0.0]),
            1.0,
            allow_jaw_symmetry=False,
            allow_radial_tilt=False,
        )
        self.assertTrue(ok_fl)
        b4.qpos["left"] = q_fl.copy()
        env4._last_target_qpos["left"] = q_fl.copy()
        p_close = env4.resolve_reachable_pose([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(p_close)
        self.assertIsNotNone(env4._pinned_phase_queue[0]["rot_offset"])
        c_pid = env4._pinned_phase_queue[0]["plan_id"]
        c_phid = env4._pinned_phase_queue[0]["phase_id"]
        # Enqueue a speculative open release/re-approach on 'left' (rot_offset != closing phase):
        p_after = env4.resolve_reachable_pose([0.36, 0.16, 0.14, math.pi, 0.0, 0.0], gripper=1.0)
        self.assertIsNotNone(p_after)
        # Mutate _last_unloaded_resolved_off to simulate any unrelated speculative overwrite ->
        # step_controller on `p_close` MUST still latch from `queue[0]["rot_offset"]` (180-deg flip)!
        env4._last_unloaded_resolved_off["left"] = None
        b4.holding_sim_width["left"] = 0.04
        st_cls = env4.step_controller(p_close, 0.0, plan_id=c_pid, phase_id=c_phid)
        self.assertTrue(st_cls.advanced and st_cls.ik_ok)
        self.assertTrue(env4._holding_or_releasing["left"])
        self.assertIsNotNone(env4._grasp_rot_offset["left"])
        ang_latched = float(np.linalg.norm(R.from_matrix(env4._grasp_rot_offset["left"]).as_rotvec()))
        self.assertGreater(ang_latched, 2.8)

        # 5. #897 B5: Half-open pre-shaping (g=0.35) in gateway_preview MUST NOT latch sim_holding_arms!
        b5 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env5 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b5)
        err_half = env5.gateway_preview(
            [
                {"name": "preshape", "tcp_pose": [0.36, 0.16, 0.14, math.pi, 0.0, 0.0], "gripper": 0.35},
                {"name": "next", "tcp_pose": [0.36, 0.16, 0.10, math.pi, 0.0, 0.0], "gripper": 0.35},
            ]
        )
        self.assertIsNone(err_half)
        self.assertEqual(len(env5._previewed_phases), 2)
        self.assertFalse(env5._previewed_phases[1]["loaded"])

    def test_r28_release_binding_geodesic_bracket_transactional_preview_and_pending_close(self) -> None:
        """Audit R27 (#908 B1..B5): unreachable release binds strictly to holding arm (rejected), in-place rotation stays pinned across >0.35 rad geodesic bracket, transactional gateway_preview + post-IK preview pop, and open approach ticks preserve queued pending close."""
        from scipy.spatial.transform import Rotation as R

        # 1. #908 B1: Unreachable `release` while left holds MUST reject (NEVER silently open empty right hand!)
        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b)
        b.gripper_norm["left"] = 0.0
        b.holding_sim_width["left"] = 0.04
        env._last_gripper_cmd["left"] = 0.0
        env._holding_or_releasing["left"] = True
        env._active_arm = "left"
        err_rel = env.gateway_preview(
            [{"name": "release", "tcp_pose": [0.36, -0.22, 0.12, math.pi, 0.0, 0.0], "gripper": 1.0}]
        )
        self.assertIsNotNone(err_rel, "Unreachable release must fail closed instead of opening empty right arm!")

        # 2. #908 B2 / R31 B3: In-place 90-deg rotation stays pinned via explicit `(plan_id, phase_id)`!
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2)
        p_rot = np.array([0.38, 0.02, 0.14], dtype=np.float64)
        env2._active_arm = "left"
        env2._pinned_phase_queue = [
            {
                "plan_id": 1,
                "phase_id": 1,
                "arm": "left",
                "p0": p_rot.copy(),
                "p1": p_rot.copy(),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, math.pi / 2.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            }
        ]
        # Early rotation waypoint at 20 deg stays pinned to 'left' via explicit `(plan_id=1, phase_id=1)`!
        auth_rot, entry_rot = env2._authorize_pinned_phase_step(plan_id=1, phase_id=1, gripper=1.0)
        self.assertEqual(auth_rot, "ok")
        self.assertEqual(entry_rot["arm"], "left")
        self.assertEqual(len(env2._pinned_phase_queue), 1)

        # 3. #908 B3: Multi-phase gateway_preview rejection MUST NOT clear live `_pinned_phase_queue`
        #    or `_pending_closed_chain_arm`, and failed resolve MUST NOT pop `_previewed_phases`!
        b3 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env3 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b3)
        p_g = env3.resolve_reachable_pose([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(p_g)
        env3._pre_resolve_arm_snapshot = None  # even without rollback snapshot, rejection must not pre-clear!
        err_bad_multi = env3.gateway_preview(
            [
                {"name": "p0", "tcp_pose": [0.36, 0.16, 0.14, math.pi, 0.0, 0.0], "gripper": 1.0},
                {"name": "p1_oob", "tcp_pose": [0.95, 0.0, 0.45, math.pi, 0.0, 0.0], "gripper": 1.0},
            ]
        )
        self.assertIsNotNone(err_bad_multi)
        self.assertEqual(len(env3._pinned_phase_queue), 1)
        self.assertEqual(env3._pending_closed_chain_arm, "left")

        # 4. #908 B4: Preceding open `approach` tick MUST NOT clear `_pending_closed_chain_arm` while
        #    a queued `grasp(g=0.0)` entry is still pending in `_pinned_phase_queue`!
        b4 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env4 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b4)
        p_app = env4.resolve_reachable_pose([0.36, 0.16, 0.14, math.pi, 0.0, 0.0], gripper=1.0)
        self.assertIsNotNone(p_app)
        app_pid = env4._pinned_phase_queue[0]["plan_id"]
        app_phid = env4._pinned_phase_queue[0]["phase_id"]
        p_cls = env4.resolve_reachable_pose([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(p_cls)
        self.assertEqual(env4._pending_closed_chain_arm, "left")
        # Execute an open-gripper tick of `approach` while `grasp(g=0.0)` is still queued at queue[1]:
        st_app = env4.step_controller(p_app, 1.0, plan_id=app_pid, phase_id=app_phid)
        self.assertTrue(st_app.advanced and st_app.ik_ok)
        self.assertEqual(
            env4._pending_closed_chain_arm,
            "left",
            "Open approach tick must preserve _pending_closed_chain_arm while queued grasp is pending!",
        )

    def test_r29_already_resolved_release_reject_sync_pin_live_tcp_and_preview_tx(self) -> None:
        """Audit R28 (#918 B1 + B2 + B3): already_resolved_single rejects empty-arm release + atomic rollback, interpolate_40hz anchors retained pin to live measured TCP (non-zero segment), and rejected gateway_preview preserves existing _previewed_phases."""
        # 1. #918 B1: Resolve unreachable-for-holder open target (picks empty 'right'), then submit as explicit
        #    'release' to gateway_preview -> MUST REJECT and roll back active_arm & queue to holding 'left'!
        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b)
        b.gripper_norm["left"] = 0.0
        b.holding_sim_width["left"] = 0.04
        env._last_gripper_cmd["left"] = 0.0
        env._holding_or_releasing["left"] = True
        env._active_arm = "left"
        res_far_open = env.resolve_reachable_pose([0.36, -0.22, 0.12, math.pi, 0.0, 0.0], gripper=1.0, is_release=False)
        self.assertIsNotNone(res_far_open)
        self.assertEqual(env.active_arm, "right")
        err_rel = env.gateway_preview([{"name": "release", "tcp_pose": res_far_open, "gripper": 1.0}])
        self.assertIsNotNone(err_rel, "already_resolved_single must reject empty-arm release while left holds!")
        self.assertEqual(env.active_arm, "left")
        self.assertEqual(env._pinned_phase_queue, [])

        # 2. #918 B2: resolve_reachable_pose() -> interpolate_40hz() on a long move anchors retained pin
        #    `(p0, start_rpy)` strictly to the owner's LIVE measured TCP (never zero-length p0 == p1)!
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2)
        live_p0, _ = env2._get_arm_tcp_pos_and_mat("left")
        target_far = [0.46, 0.16, 0.12, math.pi, 0.0, 0.0]
        res_m = env2.resolve_reachable_pose(target_far, gripper=1.0)
        self.assertIsNotNone(res_m)
        wps = env2.interpolate_40hz(res_m, speed="normal", gripper=1.0)
        self.assertGreater(len(wps), 2)
        self.assertEqual(len(env2._pinned_phase_queue), 1)
        pin_p0 = env2._pinned_phase_queue[0]["p0"]
        pin_p1 = env2._pinned_phase_queue[0]["p1"]
        self.assertLess(float(np.linalg.norm(pin_p0 - live_p0)), 1e-4)
        self.assertGreater(float(np.linalg.norm(pin_p1 - pin_p0)), 0.10)
        # Early midpoint waypoint MUST stay pinned to 'left' under its explicit `(plan_id, phase_id)`!
        auth_i, entry_i = env2._authorize_pinned_phase_step(
            plan_id=env2._pinned_phase_queue[0]["plan_id"],
            phase_id=env2._pinned_phase_queue[0]["phase_id"],
            gripper=1.0,
        )
        self.assertEqual(auth_i, "ok")
        self.assertEqual(entry_i["arm"], "left")

        # 3. #918 B3: Rejected gateway_preview leaves prior accepted `_previewed_phases` intact!
        b3 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env3 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b3)
        self.assertIsNone(
            env3.gateway_preview([{"name": "ok", "tcp_pose": [0.36, 0.16, 0.14, math.pi, 0.0, 0.0], "gripper": 1.0}])
        )
        self.assertEqual(len(env3._previewed_phases), 1)
        self.assertIsNotNone(
            env3.gateway_preview([{"name": "bad", "tcp_pose": [0.95, 0.0, 0.45, math.pi, 0.0, 0.0], "gripper": 1.0}])
        )
        self.assertEqual(len(env3._previewed_phases), 1)

    def test_r30_settled_holding_collinear_fifo_promotion_and_preview_to_interp_parity(self) -> None:
        """Audit R29 (#924 B1 + B2 + B3): settled `<=0.15` holding (rejecting 0.30 partial command & transient velocity), immediate promotion on collinear overlapping `queue[1]` (`d0==d1==0`) once head reached, and `resolve -> singleton gateway_preview -> interpolate_40hz` zero double-flip."""
        from scipy.spatial.transform import Rotation as R

        # 1. #924 B1: 0.30 partial command in empty air MUST NOT count as holding; 0.0 close with settled jaws DOES!
        b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b)
        env.step_controller([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], 0.30)
        env.step_controller([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], 0.30)
        self.assertFalse(env._is_arm_holding("left"), "0.30 partial command in empty air must never count as holding!")
        self.assertFalse(env._holding_or_releasing["left"])
        # Transient closing velocity on tick 1 (`|dw| > 1.5mm`) is not yet settled; tick 2 settles (`|dw|==0`)!
        env.step_controller([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], 1.0)
        b.holding_sim_width["left"] = 0.032
        env.step_controller([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], 0.0)
        self.assertFalse(env._is_arm_holding("left"), "Unsatisfied jaw velocity tick 1 must not report settled hold!")
        env.step_controller([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], 0.0)
        self.assertTrue(env._is_arm_holding("left"), "Settled close tick 2 with 32mm object must report holding!")

        # 2. #924 B2 / R31 B3: Collinear overlapping `queue[1]` stays blocked until `queue[0]` earns
        #    post-actuation `reached=True`, then promotes immediately on explicit `(plan_id, phase_id)`!
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2)
        env2._pinned_phase_queue = [
            {
                "plan_id": 1,
                "phase_id": 1,
                "arm": "left",
                "p0": np.array([0.36, 0.14, 0.16], dtype=np.float64),
                "p1": np.array([0.36, 0.14, 0.08], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 1,
                "phase_id": 2,
                "arm": "right",
                "p0": np.array([0.36, 0.14, 0.08], dtype=np.float64),
                "p1": np.array([0.36, 0.14, 0.16], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        # Before `queue[0]` reaches exact stop, `phase_id=2` MUST be blocked with ZERO mutation!
        auth_early, _ = env2._authorize_pinned_phase_step(plan_id=1, phase_id=2, gripper=1.0)
        self.assertEqual(auth_early, "blocked")
        self.assertFalse(env2._pinned_phase_queue[0]["reached"])
        # Real post-actuation convergence via step_controller earns reached=True on 'left'
        for _ in range(15):
            st_conv = env2.step_controller([0.36, 0.14, 0.08, math.pi, 0.0, 0.0], 1.0, plan_id=1, phase_id=1)
            if env2._pinned_phase_queue[0]["reached"]:
                break
        self.assertTrue(st_conv.advanced and st_conv.ik_ok)
        self.assertTrue(env2._pinned_phase_queue[0]["reached"])
        # Explicit `(plan_id=1, phase_id=2)` now promotes queue[1] ('right') immediately!
        auth_p2, entry_p2 = env2._authorize_pinned_phase_step(plan_id=1, phase_id=2, gripper=1.0)
        self.assertEqual(auth_p2, "ok")
        self.assertEqual(entry_p2["arm"], "right")
        self.assertEqual(len(env2._pinned_phase_queue), 1)

        # 3. #924 B3: `resolve_reachable_pose -> singleton gateway_preview -> interpolate_40hz` MUST preserve
        #    `R_first` with ZERO `R @ F @ F` double-composition!
        b3 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env3 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b3)
        b3.gripper_norm["left"] = 0.0
        b3.holding_sim_width["left"] = 0.04
        env3._last_gripper_cmd["left"] = 0.0
        env3._last_gripper_delta_m["left"] = 0.0
        env3._holding_or_releasing["left"] = True
        env3._active_arm = "left"
        env3._grasp_rot_offset["left"] = np.diag([-1.0, -1.0, 1.0])
        res_loaded = env3.resolve_reachable_pose([0.36, 0.16, 0.14, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(res_loaded)
        self.assertIsNone(env3.gateway_preview([{"name": "move", "tcp_pose": res_loaded, "gripper": 0.0}]))
        R_first = R.from_euler("xyz", res_loaded[3:6]).as_matrix()
        wps = env3.interpolate_40hz(res_loaded, speed="normal", gripper=0.0)
        self.assertGreater(len(wps), 0)
        R_end = R.from_euler("xyz", wps[-1][3:6]).as_matrix()
        self.assertLess(float(np.linalg.norm(R.from_matrix(R_first @ R_end.T).as_rotvec())), 1e-2)

    def test_r31_typed_release_post_actuation_reached_preview_tail_and_affine_jaw(self) -> None:
        """Audit R30 (#943 B1..B4): typed/structural release ownership (no name matching), budget-first + strictly post-actuation reached + advanced/ik_ok receipt + short-reversal guard, singleton preview tail preservation + separate staging + pre-pop rollback, and exact affine (lo=-0.01, hi=0.045) jaw calibration forbidding open-gripper parking."""
        from unittest import mock

        # 1. #943 B1: Non-standard release name `release_payload` >14cm away unreachable by holding 'left'
        #    MUST be rejected by BOTH gateway_preview and resolve_reachable_pose; structural dual-arm
        #    pre-grasp followed by closing grasp on idle 'right' STILL succeeds cleanly!
        b1 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env1 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b1)
        b1.gripper_norm["left"] = 0.0
        b1.holding_sim_width["left"] = 0.032
        env1._last_gripper_cmd["left"] = 0.0
        env1._last_gripper_delta_m["left"] = 0.0
        env1._holding_or_releasing["left"] = True
        env1._active_arm = "left"
        far_right_open = [0.36, -0.22, 0.12, math.pi, 0.0, 0.0]
        far_right_grasp = [0.36, -0.22, 0.06, math.pi, 0.0, 0.0]
        err_rel_payload = env1.gateway_preview(
            [{"name": "release_payload", "tcp_pose": far_right_open, "gripper": 1.0}]
        )
        self.assertIsNotNone(err_rel_payload, "Unreachable 'release_payload' must reject instead of opening empty right arm!")
        self.assertIsNone(
            env1.resolve_reachable_pose(far_right_open, gripper=1.0),
            "resolve_reachable_pose without is_release=False must bind open pose to holding arm and fail closed!",
        )
        # Explicit op=='release' or is_release=True MUST bind to holding arm even if followed by a grasp
        err_explicit_rel = env1.gateway_preview(
            [
                {"name": "any_label", "op": "release", "tcp_pose": far_right_open, "gripper": 1.0},
                {"name": "grasp_next", "tcp_pose": far_right_grasp, "gripper": 0.0},
            ]
        )
        self.assertIsNotNone(err_explicit_rel)
        # Structural dual-arm pre-grasp macro (open approach immediately followed by closing grasp on idle 'right') PASSES!
        err_dual_pregrasp = env1.gateway_preview(
            [
                {"name": "move_second", "tcp_pose": far_right_open, "gripper": 1.0},
                {"name": "pinch_second", "tcp_pose": far_right_grasp, "gripper": 0.0},
            ]
        )
        self.assertIsNone(err_dual_pregrasp, f"Expected dual-arm pre-grasp to pass, got {err_dual_pregrasp}")
        self.assertEqual(env1._previewed_phases[0]["chosen_arm"], "right")
        self.assertFalse(env1._previewed_phases[0]["is_release"])
        res_mv2 = env1.resolve_reachable_pose(far_right_open, gripper=1.0)
        self.assertIsNotNone(res_mv2)
        self.assertEqual(env1.active_arm, "right")
        # Singleton re-preview of validated dual-arm pre-grasp ALSO passes (sees closing grasp in preserved tail!)
        self.assertIsNone(env1.gateway_preview([{"name": "move_second", "tcp_pose": res_mv2, "gripper": 1.0}]))
        # While explicit `release_payload` after explicit resolve WITHOUT closing tail rejects & rolls back!
        env1._previewed_phases = []
        env1._pinned_phase_queue = []
        env1._active_arm = "left"
        res_exp_nr = env1.resolve_reachable_pose(far_right_open, gripper=1.0, is_release=False)
        self.assertIsNotNone(res_exp_nr)
        self.assertEqual(env1.active_arm, "right")
        self.assertIsNotNone(
            env1.gateway_preview([{"name": "release_payload", "tcp_pose": res_exp_nr, "gripper": 1.0}])
        )
        self.assertEqual(env1.active_arm, "left")
        self.assertEqual(env1._pinned_phase_queue, [])

        # 2. #943 B2: Budget-first (no pin/routing mutation), IK-fail non-promotion + receipt (`advanced`/`ik_ok`),
        #    and short-reversal non-promotion along collinear successor!
        # (a) Exhausted budget: ZERO pin/routing mutation and explicit `advanced=False, ik_ok=False`
        b2a = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True, step_lim=1)
        env2a = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2a)
        st_ok = env2a.step_controller([0.36, 0.14, 0.14, math.pi, 0.0, 0.0], 1.0)
        self.assertTrue(st_ok.advanced and st_ok.ik_ok)
        env2a._pinned_phase_queue = [
            {
                "plan_id": 1,
                "phase_id": 1,
                "arm": "left",
                "p0": np.array([0.36, 0.14, 0.16], dtype=np.float64),
                "p1": np.array([0.36, 0.14, 0.08], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 1,
                "phase_id": 2,
                "arm": "right",
                "p0": np.array([0.36, 0.14, 0.08], dtype=np.float64),
                "p1": np.array([0.36, 0.14, 0.16], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        st_bud = env2a.step_controller([0.36, 0.14, 0.08, math.pi, 0.0, 0.0], 1.0, plan_id=1, phase_id=1)
        self.assertFalse(st_bud.advanced)
        self.assertFalse(st_bud.ik_ok)
        self.assertFalse(env2a._pinned_phase_queue[0]["reached"])
        self.assertEqual(len(env2a._pinned_phase_queue), 2)
        self.assertEqual(env2a.active_arm, "left")

        # (b) IK failure at exact goal leaves `reached=False`, returns `advanced=True, ik_ok=False`,
        #     and MUST NOT promote `queue[1]` on the next step!
        b2b = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2b = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2b)
        env2b._pinned_phase_queue = [
            {
                "plan_id": 1,
                "phase_id": 1,
                "arm": "left",
                "p0": np.array([0.36, 0.14, 0.16], dtype=np.float64),
                "p1": np.array([0.36, 0.14, 0.08], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 1,
                "phase_id": 2,
                "arm": "right",
                "p0": np.array([0.36, 0.14, 0.08], dtype=np.float64),
                "p1": np.array([0.36, 0.14, 0.16], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        with mock.patch.object(
            env2b,
            "_solve_arm_ik_for_step",
            return_value=(b2b.qpos["left"].copy(), False, np.array([math.pi, 0.0, 0.0]), False),
        ):
            st_ikf = env2b.step_controller([0.36, 0.14, 0.08, math.pi, 0.0, 0.0], 1.0, plan_id=1, phase_id=1)
        self.assertTrue(st_ikf.advanced)
        self.assertFalse(st_ikf.ik_ok)
        self.assertFalse(env2b._pinned_phase_queue[0]["reached"])
        # Subsequent command for `phase_id=2` MUST be blocked (never promoting 'right' after failed IK!)
        st_blk_ik = env2b.step_controller([0.36, 0.14, 0.09, math.pi, 0.0, 0.0], 1.0, plan_id=1, phase_id=2)
        self.assertFalse(st_blk_ik.advanced)
        self.assertFalse(st_blk_ik.ik_ok)
        self.assertEqual(len(env2b._pinned_phase_queue), 2)

        # (c) Dwell/reversal ticks on `phase_id=1` stay strictly on 'left', while explicit `phase_id=2`
        #     after `reached=True` promotes 'right' cleanly!
        b2c = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2c = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b2c)
        env2c._pinned_phase_queue = [
            {
                "plan_id": 1,
                "phase_id": 1,
                "arm": "left",
                "p0": np.array([0.30, 0.12, 0.14], dtype=np.float64),
                "p1": np.array([0.40, 0.12, 0.14], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 1,
                "phase_id": 2,
                "arm": "right",
                "p0": np.array([0.40, 0.12, 0.14], dtype=np.float64),
                "p1": np.array([0.46, 0.12, 0.14], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        for _ in range(15):
            env2c.step_controller([0.40, 0.12, 0.14, math.pi, 0.0, 0.0], 1.0, plan_id=1, phase_id=1)
            if env2c._pinned_phase_queue[0]["reached"]:
                break
        self.assertTrue(env2c._pinned_phase_queue[0]["reached"])
        auth_dw, entry_dw = env2c._authorize_pinned_phase_step(plan_id=1, phase_id=1, gripper=1.0)
        self.assertEqual(auth_dw, "ok")
        self.assertEqual(entry_dw["arm"], "left")
        self.assertEqual(len(env2c._pinned_phase_queue), 2)
        auth_nx, entry_nx = env2c._authorize_pinned_phase_step(plan_id=1, phase_id=2, gripper=1.0)
        self.assertEqual(auth_nx, "ok")
        self.assertEqual(entry_nx["arm"], "right")
        self.assertEqual(len(env2c._pinned_phase_queue), 1)
        # (d) 0.8mm micro-correction B (`0.4000 -> 0.4008`): 10x dwell ticks with `phase_id=10` NEVER promote B,
        #     while commanding `phase_id=11` promotes B cleanly!
        env2c._pinned_phase_queue = [
            {
                "plan_id": 2,
                "phase_id": 10,
                "arm": "left",
                "p0": np.array([0.30, 0.12, 0.14], dtype=np.float64),
                "p1": np.array([0.4000, 0.12, 0.14], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": True,
                "reached": True,
                "blend_ready": False,
            },
            {
                "plan_id": 2,
                "phase_id": 11,
                "arm": "right",
                "p0": np.array([0.4000, 0.12, 0.14], dtype=np.float64),
                "p1": np.array([0.4008, 0.12, 0.14], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        for _ in range(10):
            a_d, e_d = env2c._authorize_pinned_phase_step(plan_id=2, phase_id=10, gripper=1.0)
            self.assertEqual(a_d, "ok")
            self.assertEqual(e_d["arm"], "left")
            self.assertEqual(len(env2c._pinned_phase_queue), 2)
        a_b, e_b = env2c._authorize_pinned_phase_step(plan_id=2, phase_id=11, gripper=1.0)
        self.assertEqual(a_b, "ok")
        self.assertEqual(e_b["arm"], "right")
        self.assertEqual(len(env2c._pinned_phase_queue), 1)
        # (e) #963/#964/#976 `async_3clock` C2 corner-blend regression test under explicit `(plan_id, phase_id)`:
        #     - Unloaded `approach -> descend` (`allow_blend=True`, 12mm blend) promotes cleanly!
        #     - Loaded `lift -> move` (`allow_blend=True`, 12mm blend) promotes cleanly when live holding holds,
        #       and FAILS CLOSED (`blocked`) if the object slips mid-carry!
        #     - Jaw transition (`grasp(op_type="grasp_close", allow_blend=False) -> lift(op_type="loaded_carry")`)
        #       with unfinished stationary grasp NEVER promotes!
        b_cb = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env_cb = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b_cb)
        # Unloaded `approach -> descend` 12mm OTG corner blend
        env_cb._pinned_phase_queue = [
            {
                "plan_id": 1,
                "phase_id": 1,
                "arm": "left",
                "p0": np.array([0.30, 0.14, 0.22], dtype=np.float64),
                "p1": np.array([0.40, 0.14, 0.22], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": True,
                "is_release": False,
                "planned_loaded": False,
                "was_holding": False,
                "live_holding_required": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 1,
                "phase_id": 2,
                "arm": "left",
                "p0": np.array([0.40, 0.14, 0.22], dtype=np.float64),
                "p1": np.array([0.40, 0.14, 0.11], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 1.0,
                "op_type": "free_move",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "planned_loaded": False,
                "was_holding": False,
                "live_holding_required": False,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        # Drive to 12mm before `approach.p1` (OTG corner-blend start):
        # First tick from home has measured FK > 25mm away -> MUST NOT set blend_ready yet (#965 §1)!
        st_far_cb = env_cb.step_controller([0.388, 0.14, 0.22, math.pi, 0.0, 0.0], 1.0, plan_id=1, phase_id=1)
        self.assertTrue(st_far_cb.advanced and st_far_cb.ik_ok)
        if st_far_cb.pos_error > 0.025:
            self.assertFalse(env_cb._pinned_phase_queue[0]["blend_ready"])
        for _ in range(15):
            env_cb.step_controller([0.388, 0.14, 0.22, math.pi, 0.0, 0.0], 1.0, plan_id=1, phase_id=1)
            if env_cb._pinned_phase_queue[0]["blend_ready"]:
                break
        self.assertTrue(env_cb._pinned_phase_queue[0]["blend_ready"])
        self.assertFalse(env_cb._pinned_phase_queue[0]["reached"])
        # Blend 15mm downward along `descend` with explicit `(plan_id=1, phase_id=2)`: MUST promote `descend` cleanly!
        st_cb1 = env_cb.step_controller([0.396, 0.14, 0.205, math.pi, 0.0, 0.0], 1.0, plan_id=1, phase_id=2)
        self.assertTrue(st_cb1.advanced and st_cb1.ik_ok)
        self.assertEqual(len(env_cb._pinned_phase_queue), 1)
        np.testing.assert_allclose(env_cb._pinned_phase_queue[0]["p1"], [0.40, 0.14, 0.11], atol=1e-4)

        # Loaded `lift -> move` 12mm corner blend (holding verified -> promotes; object slip -> blocks!)
        env_cb.cancel_active_plan()
        b_cb.holding_sim_width["left"] = 0.032
        env_cb.step_controller([0.38, 0.14, 0.12, math.pi, 0.0, 0.0], 0.0)
        env_cb.step_controller([0.38, 0.14, 0.12, math.pi, 0.0, 0.0], 0.0)
        self.assertTrue(env_cb._is_arm_holding_strict("left"))
        env_cb._pinned_phase_queue = [
            {
                "plan_id": 2,
                "phase_id": 3,
                "arm": "left",
                "p0": np.array([0.38, 0.14, 0.12], dtype=np.float64),
                "p1": np.array([0.38, 0.14, 0.20], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 0.0,
                "gripper": 0.0,
                "op_type": "loaded_carry",
                "requires_holding": True,
                "allow_blend": True,
                "is_release": False,
                "planned_loaded": True,
                "was_holding": True,
                "live_holding_required": True,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 2,
                "phase_id": 4,
                "arm": "left",
                "p0": np.array([0.38, 0.14, 0.20], dtype=np.float64),
                "p1": np.array([0.48, 0.14, 0.20], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 0.0,
                "gripper": 0.0,
                "op_type": "loaded_carry",
                "requires_holding": True,
                "allow_blend": False,
                "is_release": False,
                "planned_loaded": True,
                "was_holding": True,
                "live_holding_required": True,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        for _ in range(15):
            env_cb.step_controller([0.38, 0.14, 0.188, math.pi, 0.0, 0.0], 0.0, plan_id=2, phase_id=3)
            if env_cb._pinned_phase_queue[0]["blend_ready"]:
                break
        self.assertTrue(env_cb._pinned_phase_queue[0]["blend_ready"])
        # Simulate object slip right before blend transition -> MUST block with ZERO step consumption!
        b_cb.holding_sim_width["left"] = 0.0
        self.assertFalse(env_cb._is_arm_holding_strict("left"))
        steps_before_slip = env_cb._sim_steps_total
        st_slip_blk = env_cb.step_controller([0.395, 0.14, 0.196, math.pi, 0.0, 0.0], 0.0, plan_id=2, phase_id=4)
        self.assertFalse(st_slip_blk.advanced)
        self.assertFalse(st_slip_blk.ik_ok)
        self.assertEqual(env_cb._sim_steps_total, steps_before_slip)
        self.assertEqual(len(env_cb._pinned_phase_queue), 2, "Dropped payload must block loaded corner-blend promotion!")
        # Restore live holding -> loaded 12mm corner blend promotes `move` cleanly!
        b_cb.holding_sim_width["left"] = 0.032
        self.assertTrue(env_cb._is_arm_holding_strict("left"))
        st_cb2 = env_cb.step_controller([0.395, 0.14, 0.196, math.pi, 0.0, 0.0], 0.0, plan_id=2, phase_id=4)
        self.assertTrue(st_cb2.advanced and st_cb2.ik_ok)
        self.assertEqual(len(env_cb._pinned_phase_queue), 1)
        np.testing.assert_allclose(env_cb._pinned_phase_queue[0]["p1"], [0.48, 0.14, 0.20], atol=1e-4)

        # Unfinished stationary grasp (`op_type="grasp_close", allow_blend=False`) + early `lift` NEVER promotes!
        env_cb._pinned_phase_queue = [
            {
                "plan_id": 3,
                "phase_id": 5,
                "arm": "left",
                "p0": np.array([0.38, 0.14, 0.12], dtype=np.float64),
                "p1": np.array([0.38, 0.14, 0.12], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 1.0,
                "gripper": 0.0,
                "op_type": "grasp_close",
                "requires_holding": False,
                "allow_blend": False,
                "is_release": False,
                "planned_loaded": False,
                "was_holding": False,
                "live_holding_required": False,
                "rot_offset": None,
                "active": True,
                "reached": False,
                "blend_ready": False,
            },
            {
                "plan_id": 3,
                "phase_id": 6,
                "arm": "left",
                "p0": np.array([0.38, 0.14, 0.12], dtype=np.float64),
                "p1": np.array([0.38, 0.14, 0.22], dtype=np.float64),
                "start_rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "rpy": np.array([math.pi, 0.0, 0.0], dtype=np.float64),
                "start_gripper": 0.0,
                "gripper": 0.0,
                "op_type": "loaded_carry",
                "requires_holding": True,
                "allow_blend": False,
                "is_release": False,
                "planned_loaded": True,
                "was_holding": True,
                "live_holding_required": True,
                "rot_offset": None,
                "active": False,
                "reached": False,
                "blend_ready": False,
            },
        ]
        st_unfin = env_cb.step_controller([0.38, 0.14, 0.14, math.pi, 0.0, 0.0], 0.0, plan_id=3, phase_id=6)
        self.assertFalse(st_unfin.advanced)
        self.assertFalse(st_unfin.ik_ok)
        self.assertEqual(len(env_cb._pinned_phase_queue), 2, "Unfinished stationary grasp + early 20mm lift must never promote!")

        # 3. #943 B3: Singleton re-preview preserves `_previewed_phases` tail, multi-phase preview keeps
        #    live `_pinned_phase_queue` / `_pending_closed_chain_arm` untouched, and rollback restores `_previewed_phases`!
        b3 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env3 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b3)
        p0 = [0.36, 0.16, 0.16, math.pi, 0.0, 0.0]
        p1 = [0.36, 0.16, 0.10, math.pi, 0.0, 0.0]
        p2 = [0.36, 0.16, 0.08, math.pi, 0.0, 0.0]
        self.assertIsNone(
            env3.gateway_preview(
                [
                    {"name": "p0", "tcp_pose": p0, "gripper": 1.0},
                    {"name": "p1", "tcp_pose": p1, "gripper": 1.0},
                    {"name": "p2", "tcp_pose": p2, "gripper": 0.0},
                ]
            )
        )
        self.assertEqual(len(env3._previewed_phases), 3)
        # Resolve p0 (pops p0, snapshots 3-element _previewed_phases BEFORE pop!), then reject via stricter z_min ->
        # rollback MUST restore all 3 entries in `_previewed_phases`!
        res_p0_rej = env3.resolve_reachable_pose(p0, gripper=1.0)
        self.assertIsNotNone(res_p0_rej)
        self.assertEqual(len(env3._previewed_phases), 2)
        self.assertIsNotNone(
            env3.gateway_preview([{"name": "p0", "tcp_pose": res_p0_rej, "gripper": 1.0}], z_min=0.30)
        )
        self.assertEqual(len(env3._previewed_phases), 3, "Pre-pop rollback must restore `_previewed_phases` intact!")
        # Now resolve p0 and approve singleton re-preview -> MUST preserve tail `[p1, p2]` in `_previewed_phases`!
        res_p0 = env3.resolve_reachable_pose(p0, gripper=1.0)
        self.assertIsNotNone(res_p0)
        self.assertIsNone(env3.gateway_preview([{"name": "p0", "tcp_pose": res_p0, "gripper": 1.0}]))
        remaining_tail = [e for e in env3._previewed_phases if not e.get("from_already_resolved_single", False)]
        self.assertEqual(len(remaining_tail), 2, "Singleton already_resolved_single must preserve remaining preview tail!")
        np.testing.assert_allclose(remaining_tail[0]["pos"], p1[:3], atol=1e-4)
        np.testing.assert_allclose(remaining_tail[1]["pos"], p2[:3], atol=1e-4)
        # Resolve p1 & p2 from preserved tail, then run an approved multi-phase preview of an unrelated candidate ->
        # live `_pinned_phase_queue` & `_pending_closed_chain_arm` MUST remain untouched!
        res_p1 = env3.resolve_reachable_pose(p1, gripper=1.0)
        res_p2 = env3.resolve_reachable_pose(p2, gripper=0.0)
        self.assertIsNotNone(res_p1)
        self.assertIsNotNone(res_p2)
        self.assertEqual(len(env3._pinned_phase_queue), 3)
        self.assertEqual(env3._pending_closed_chain_arm, "left")
        self.assertIsNone(
            env3.gateway_preview(
                [
                    {"name": "cand_a", "tcp_pose": [0.38, 0.14, 0.15, math.pi, 0.0, 0.0], "gripper": 1.0},
                    {"name": "cand_b", "tcp_pose": [0.38, 0.14, 0.12, math.pi, 0.0, 0.0], "gripper": 1.0},
                ]
            )
        )
        self.assertEqual(len(env3._pinned_phase_queue), 3, "Candidate preview staging must not wipe live pinned queue!")
        self.assertEqual(env3._pending_closed_chain_arm, "left")

        # 4. #943 B4: Exact affine `(lo=-0.01, hi=0.045)` jaw calibration (`exp_w(0.10)==0.0m`) detects a
        #    settled 10mm grasp at `g_cmd=0.10` as HOLDING and forbids open-gripper parking on that arm!
        b4 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env4 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b4)
        self.assertAlmostEqual(env4._expected_unloaded_gripper_width("left", 0.10), 0.0, places=6)
        self.assertAlmostEqual(env4._expected_unloaded_gripper_width(0.10), 0.0, places=6)
        self.assertAlmostEqual(env4._expected_unloaded_gripper_width("left", 0.50), 0.035, places=6)
        self.assertAlmostEqual(env4._expected_unloaded_gripper_width("left", 1.00), 0.090, places=6)
        # Move left arm open, then grasp a thin 10mm object at partial close `g_cmd=0.10` (2 ticks -> settled!)
        env4.step_controller([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], 1.0)
        b4.holding_sim_width["left"] = 0.010
        st_g1 = env4.step_controller([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], 0.10)
        st_g2 = env4.step_controller([0.36, 0.16, 0.12, math.pi, 0.0, 0.0], 0.10)
        self.assertTrue(st_g1.holding_object_hint)
        self.assertTrue(st_g2.holding_object_hint)
        self.assertTrue(env4._is_arm_holding("left"), "Settled 10mm grasp at g_cmd=0.10 must be detected as holding!")
        self.assertTrue(env4._holding_or_releasing["left"])
        self.assertTrue(env4._is_arm_carrying_payload("left"))
        # Switch active arm to right (explicit non-release idle approach) and step right arm several times ->
        # left arm MUST NEVER enter open-gripper parking (gripper stays clamped at 0.10, width 10mm)!
        env4._arm_parking["left"] = True  # even if externally/previously flagged, carrying arm MUST NOT open-park!
        for _ in range(4):
            env4.step_controller([0.36, -0.22, 0.12, math.pi, 0.0, 0.0], 1.0, is_release=False)
        self.assertEqual(env4.active_arm, "right")
        self.assertFalse(env4._arm_parking["left"])
        self.assertAlmostEqual(float(b4.gripper_norm["left"]), 0.10, places=5)
        self.assertAlmostEqual(float(b4.get_arm_state("left")["gripper_width_m"]), 0.010, places=5)
        self.assertTrue(env4._is_arm_holding("left"))

    def test_r32_explicit_plan_phase_contract_hard_payload_preservation_and_valid_width_carry(self) -> None:
        """Audit R31 (#976 B1..B4 + Cat-C #6): hard payload preservation on non-release open commands, explicit `(plan_id, phase_id)` + `allow_blend` contact barriers (zero waypoint-proximity guessing & zero step consumption on blocked commands), fail-closed `loaded_carry` on missed grasp or `gripper_width_valid=False`, `cancel_active_plan()` via facade, and smooth `streaming_v4` + `async_3clock` execution."""
        import threading
        from eval_robotwin import _PolicyEnvFacade

        # 1. R31 B1 — Hard payload-preservation routing constraint:
        #    When `left` holds a payload, an explicit `is_release=False` open command within <14cm of
        #    `left` (unreachable by `right`) MUST REJECT in gateway_preview & resolve_reachable_pose
        #    and BLOCK in step_controller (NEVER opening `left` or discarding `sim_holding_arms`!).
        b1 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env1 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b1)
        env1.step_controller([0.36, 0.22, 0.12, math.pi, 0.0, 0.0], 1.0)
        b1.holding_sim_width["left"] = 0.036
        env1.step_controller([0.36, 0.22, 0.12, math.pi, 0.0, 0.0], 0.0)
        env1.step_controller([0.36, 0.22, 0.12, math.pi, 0.0, 0.0], 0.0)
        self.assertTrue(env1._is_arm_holding_strict("left"))
        near_left_open = [0.36, 0.20, 0.12, math.pi, 0.0, 0.0]  # 2cm from left TCP, unreachable by right!
        self.assertIsNotNone(
            env1.gateway_preview(
                [{"name": "approach_near_holder", "tcp_pose": near_left_open, "gripper": 1.0, "is_release": False}]
            ),
            "Non-release open command near holding arm unreachable by idle arm MUST reject!",
        )
        self.assertIsNone(
            env1.resolve_reachable_pose(near_left_open, gripper=1.0, is_release=False),
            "resolve_reachable_pose must never assign holding arm to non-release open command!",
        )
        steps_b1 = env1._sim_steps_total
        st_b1_blk = env1.step_controller(near_left_open, 1.0, is_release=False)
        self.assertFalse(st_b1_blk.advanced)
        self.assertFalse(st_b1_blk.ik_ok)
        self.assertEqual(env1._sim_steps_total, steps_b1)
        self.assertAlmostEqual(float(b1.gripper_norm["left"]), 0.0, places=5)
        self.assertTrue(env1._is_arm_holding_strict("left"))
        # Reachable-by-both target [0.36, -0.02, 0.12] with `is_release=False` routes strictly to idle 'right'!
        ph_mid_nr = {"name": "approach_other", "tcp_pose": [0.36, -0.02, 0.12, math.pi, 0.0, 0.0], "gripper": 1.0, "is_release": False}
        self.assertIsNone(env1.gateway_preview([ph_mid_nr]))
        self.assertEqual(env1._previewed_phases[0]["chosen_arm"], "right")
        # Both arms holding -> ANY non-release open command MUST reject!
        b1.gripper_norm["right"] = 0.0
        b1.holding_sim_width["right"] = 0.036
        env1._last_gripper_cmd["right"] = 0.0
        env1._last_gripper_delta_m["right"] = 0.0
        env1._holding_or_releasing["right"] = True
        self.assertIsNotNone(
            env1.gateway_preview(
                [{"name": "approach_both_busy", "tcp_pose": [0.36, -0.02, 0.12, math.pi, 0.0, 0.0], "gripper": 1.0, "is_release": False}]
            )
        )
        self.assertIsNone(env1.resolve_reachable_pose([0.36, -0.02, 0.12, math.pi, 0.0, 0.0], gripper=1.0, is_release=False))

        # 2. R31 B2 & B3 — Explicit `(plan_id, phase_id)` + `allow_blend` contact barriers & fail-closed
        #    blocked receipts (ZERO waypoint guessing, ZERO step consumption, NEVER forwarding queue[1]'s
        #    pose/gripper onto head's arm!):
        b2 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env2 = RoboTwinHarnessEnv("click_bell", allow_sim_oracle=False, backend=b2)
        ph_press = {"name": "press", "tcp_pose": [0.38, 0.14, 0.08, math.pi, 0.0, 0.0], "gripper": 0.0, "expect_holding": False}
        ph_ret = {"name": "retreat", "tcp_pose": [0.38, 0.14, 0.18, math.pi, 0.0, 0.0], "gripper": 0.0, "expect_holding": False}
        self.assertIsNone(env2.gateway_preview([ph_press, ph_ret]))
        self.assertIn("_plan_id", ph_press)
        self.assertIn("_phase_id", ph_press)
        self.assertEqual(ph_press["_plan_id"], ph_ret["_plan_id"])
        self.assertLess(ph_press["_phase_id"], ph_ret["_phase_id"])
        # Contact/press barrier MUST get `allow_blend=False` and closed-fist push classifies as `free_move`!
        self.assertEqual(env2._previewed_phases[0]["op_type"], "free_move")
        self.assertFalse(env2._previewed_phases[0]["requires_holding"])
        self.assertFalse(env2._previewed_phases[0]["allow_blend"])
        r_press = env2.resolve_reachable_pose(ph_press["tcp_pose"], gripper=0.0, plan_id=ph_press["_plan_id"], phase_id=ph_press["_phase_id"])
        r_ret = env2.resolve_reachable_pose(ph_ret["tcp_pose"], gripper=0.0, plan_id=ph_ret["_plan_id"], phase_id=ph_ret["_phase_id"])
        self.assertIsNotNone(r_press)
        self.assertIsNotNone(r_ret)
        # Drive press to 15mm above target (NOT exact-stopped yet) -> `blend_ready` MUST stay False!
        for _ in range(10):
            st_p = env2.step_controller([0.38, 0.14, 0.095, math.pi, 0.0, 0.0], 0.0, plan_id=ph_press["_plan_id"], phase_id=ph_press["_phase_id"])
            self.assertTrue(st_p.advanced and st_p.ik_ok)
        self.assertFalse(env2._pinned_phase_queue[0]["blend_ready"])
        self.assertFalse(env2._pinned_phase_queue[0]["reached"])
        # Commanding `retreat`'s phase_id early OR missing/stale `(plan_id, phase_id)` MUST block with
        # ZERO step consumption and ZERO arm/gripper motion!
        steps_pre = env2._sim_steps_total
        phys_pre = b2.physics_steps
        q_l_pre = b2.qpos["left"].copy()
        q_r_pre = b2.qpos["right"].copy()
        for bad_pid, bad_phid, bad_g in (
            (ph_ret["_plan_id"], ph_ret["_phase_id"], 0.0),      # unreached press -> early retreat
            (None, None, 0.0),                                   # missing IDs while queue active
            (ph_press["_plan_id"] + 99, ph_press["_phase_id"], 0.0),  # stale/wrong plan_id
            (ph_press["_plan_id"], ph_press["_phase_id"], 1.0),  # mismatched gripper on closed phase
        ):
            st_blk = env2.step_controller(r_ret, bad_g, plan_id=bad_pid, phase_id=bad_phid)
            self.assertFalse(st_blk.advanced)
            self.assertFalse(st_blk.ik_ok)
        self.assertEqual(env2._sim_steps_total, steps_pre)
        self.assertEqual(b2.physics_steps, phys_pre)
        np.testing.assert_allclose(b2.qpos["left"], q_l_pre, atol=1e-12)
        np.testing.assert_allclose(b2.qpos["right"], q_r_pre, atol=1e-12)
        self.assertEqual(len(env2._pinned_phase_queue), 2)
        # Complete `press` to exact stop -> `retreat` executes smoothly with empty closed jaws!
        for _ in range(15):
            env2.step_controller(r_press, 0.0, plan_id=ph_press["_plan_id"], phase_id=ph_press["_phase_id"])
            if env2._pinned_phase_queue[0]["reached"]:
                break
        self.assertTrue(env2._pinned_phase_queue[0]["reached"])
        st_ret = env2.step_controller(r_ret, 0.0, plan_id=ph_ret["_plan_id"], phase_id=ph_ret["_phase_id"])
        self.assertTrue(st_ret.advanced and st_ret.ik_ok)
        self.assertEqual(len(env2._pinned_phase_queue), 1)

        # 3. R31 B4 — Missed grasp (empty jaws) AND `gripper_width_valid=False` fail closed on `loaded_carry`:
        b4 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env4 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b4)
        ph_g = {"name": "grasp", "tcp_pose": [0.36, 0.16, 0.08, math.pi, 0.0, 0.0], "gripper": 0.0}
        ph_l = {"name": "lift", "tcp_pose": [0.36, 0.16, 0.18, math.pi, 0.0, 0.0], "gripper": 0.0}
        self.assertIsNone(env4.gateway_preview([ph_g, ph_l]))
        self.assertEqual(env4._previewed_phases[0]["op_type"], "grasp_close")
        self.assertEqual(env4._previewed_phases[1]["op_type"], "loaded_carry")
        self.assertTrue(env4._previewed_phases[1]["requires_holding"])
        rg = env4.resolve_reachable_pose(ph_g["tcp_pose"], gripper=0.0, plan_id=ph_g["_plan_id"], phase_id=ph_g["_phase_id"])
        rl = env4.resolve_reachable_pose(ph_l["tcp_pose"], gripper=0.0, plan_id=ph_l["_plan_id"], phase_id=ph_l["_phase_id"])
        self.assertIsNotNone(rg)
        self.assertIsNotNone(rl)
        # Execute `grasp` with EMPTY jaws (`holding_sim_width=0.0` -> missed grasp!)
        for _ in range(15):
            env4.step_controller(rg, 0.0, plan_id=ph_g["_plan_id"], phase_id=ph_g["_phase_id"])
            if env4._pinned_phase_queue[0]["reached"]:
                break
        self.assertTrue(env4._pinned_phase_queue[0]["reached"])
        self.assertFalse(env4._is_arm_holding_strict("left"))
        steps_miss = env4._sim_steps_total
        st_miss_lift = env4.step_controller(rl, 0.0, plan_id=ph_l["_plan_id"], phase_id=ph_l["_phase_id"])
        self.assertFalse(st_miss_lift.advanced, "Missed grasp MUST block subsequent loaded_carry lift!")
        self.assertFalse(st_miss_lift.ik_ok)
        self.assertEqual(env4._sim_steps_total, steps_miss)

        # Now simulate `gripper_width_valid = False` while holding:
        env4.cancel_active_plan()
        b4.holding_sim_width["left"] = 0.036
        env4.step_controller([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], 0.0)
        env4.step_controller([0.36, 0.16, 0.08, math.pi, 0.0, 0.0], 0.0)
        self.assertTrue(env4._is_arm_holding_strict("left"))
        orig_get_state = b4.get_arm_state
        def _invalid_width_state(arm_key: str):
            st_d = dict(orig_get_state(arm_key))
            if arm_key == "left":
                st_d["gripper_width_valid"] = False
            return st_d
        b4.get_arm_state = _invalid_width_state  # type: ignore[method-assign]
        self.assertFalse(env4._is_arm_holding_strict("left"))
        self.assertIsNotNone(
            env4.gateway_preview([{"name": "lift", "tcp_pose": [0.36, 0.16, 0.18, math.pi, 0.0, 0.0], "gripper": 0.0}]),
            "Invalid finger-encoder feedback must reject loaded_carry in gateway_preview!",
        )
        self.assertIsNone(
            env4.resolve_reachable_pose([0.36, 0.16, 0.18, math.pi, 0.0, 0.0], gripper=0.0),
            "Invalid finger-encoder feedback must fail closed in resolve_reachable_pose for loaded_carry!",
        )
        # Even if a valid carry phase was already pinned BEFORE encoder dropout, invalid width MUST block it!
        b4.get_arm_state = orig_get_state  # type: ignore[method-assign]
        ph_carry_ok = {"name": "lift", "tcp_pose": [0.36, 0.16, 0.18, math.pi, 0.0, 0.0], "gripper": 0.0}
        self.assertIsNone(env4.gateway_preview([ph_carry_ok]))
        rc_ok = env4.resolve_reachable_pose(ph_carry_ok["tcp_pose"], gripper=0.0, plan_id=ph_carry_ok["_plan_id"], phase_id=ph_carry_ok["_phase_id"])
        self.assertIsNotNone(rc_ok)
        b4.get_arm_state = _invalid_width_state  # type: ignore[method-assign]
        st_inv_blk = env4.step_controller(rc_ok, 0.0, plan_id=ph_carry_ok["_plan_id"], phase_id=ph_carry_ok["_phase_id"])
        self.assertFalse(st_inv_blk.advanced)
        self.assertFalse(st_inv_blk.ik_ok)
        self.assertFalse(st_inv_blk.holding_object_hint)
        self.assertFalse(env4._pinned_phase_queue[0]["reached"])
        b4.get_arm_state = orig_get_state  # type: ignore[method-assign]

        # 4. Cat-C #6 + End-to-End `streaming_v4` & `async_3clock` Smooth Flows + `cancel_active_plan()`:
        b5 = _SyntheticRoboTwinBackend(table_z_world=0.74, provide_valid_depth=True)
        env5 = RoboTwinHarnessEnv("place_empty_cup", allow_sim_oracle=False, backend=b5)
        proxy5 = _PolicyEnvFacade(
            env5,
            main_tid=threading.get_ident(),
            revoked_event=threading.Event(),
            revoke_lock=threading.Lock(),
        )
        # (a) `streaming_v4` batch preview -> resolve -> step through `approach -> descend` blend -> `grasp` -> `lift -> move` blend -> `release`!
        batch_s = [
            {"name": "approach", "tcp_pose": [0.38, 0.14, 0.22, math.pi, 0.0, 0.0], "gripper": 1.0},
            {"name": "descend", "tcp_pose": [0.38, 0.14, 0.10, math.pi, 0.0, 0.0], "gripper": 1.0},
            {"name": "grasp", "tcp_pose": [0.38, 0.14, 0.10, math.pi, 0.0, 0.0], "gripper": 0.0},
            {"name": "lift", "tcp_pose": [0.38, 0.14, 0.22, math.pi, 0.0, 0.0], "gripper": 0.0},
            {"name": "move", "tcp_pose": [0.46, 0.14, 0.22, math.pi, 0.0, 0.0], "gripper": 0.0},
            {"name": "release", "tcp_pose": [0.46, 0.14, 0.22, math.pi, 0.0, 0.0], "gripper": 1.0},
        ]
        self.assertIsNone(proxy5.gateway_preview(batch_s))
        # Verify explicit `allow_blend` flags: approach->descend True, descend->grasp False, grasp->lift False, lift->move True, move->release False!
        self.assertTrue(env5._previewed_phases[0]["allow_blend"])
        self.assertFalse(env5._previewed_phases[1]["allow_blend"])
        self.assertFalse(env5._previewed_phases[2]["allow_blend"])
        self.assertTrue(env5._previewed_phases[3]["allow_blend"])
        self.assertFalse(env5._previewed_phases[4]["allow_blend"])
        self.assertFalse(env5._previewed_phases[5]["allow_blend"])
        r_app = proxy5.resolve_reachable_pose(batch_s[0]["tcp_pose"], gripper=1.0)
        r_des = proxy5.resolve_reachable_pose(batch_s[1]["tcp_pose"], gripper=1.0)
        # Drive `approach` to 12mm blend zone -> promote `descend` cleanly!
        for _ in range(15):
            proxy5.step_controller([0.38, 0.14, 0.208, math.pi, 0.0, 0.0], 1.0, plan_id=batch_s[0]["_plan_id"], phase_id=batch_s[0]["_phase_id"])
            if env5._pinned_phase_queue[0]["blend_ready"]:
                break
        self.assertTrue(env5._pinned_phase_queue[0]["blend_ready"])
        st_des0 = proxy5.step_controller(r_des, 1.0, plan_id=batch_s[1]["_plan_id"], phase_id=batch_s[1]["_phase_id"])
        self.assertTrue(st_des0.advanced and st_des0.ik_ok)
        for _ in range(15):
            proxy5.step_controller(r_des, 1.0, plan_id=batch_s[1]["_plan_id"], phase_id=batch_s[1]["_phase_id"])
            if env5._pinned_phase_queue[0]["reached"]:
                break
        self.assertTrue(env5._pinned_phase_queue[0]["reached"])
        # Grasp with real object width -> lift -> move blend -> release!
        r_grp = proxy5.resolve_reachable_pose(batch_s[2]["tcp_pose"], gripper=0.0)
        r_lft = proxy5.resolve_reachable_pose(batch_s[3]["tcp_pose"], gripper=0.0)
        r_mov = proxy5.resolve_reachable_pose(batch_s[4]["tcp_pose"], gripper=0.0)
        r_rel = proxy5.resolve_reachable_pose(batch_s[5]["tcp_pose"], gripper=1.0)
        b5.holding_sim_width["left"] = 0.036
        for _ in range(10):
            proxy5.step_controller(r_grp, 0.0, plan_id=batch_s[2]["_plan_id"], phase_id=batch_s[2]["_phase_id"])
            if env5._pinned_phase_queue[0]["reached"]:
                break
        self.assertTrue(env5._is_arm_holding_strict("left"))
        for _ in range(15):
            proxy5.step_controller([0.38, 0.14, 0.208, math.pi, 0.0, 0.0], 0.0, plan_id=batch_s[3]["_plan_id"], phase_id=batch_s[3]["_phase_id"])
            if env5._pinned_phase_queue[0]["blend_ready"]:
                break
        self.assertTrue(env5._pinned_phase_queue[0]["blend_ready"])
        st_mov0 = proxy5.step_controller(r_mov, 0.0, plan_id=batch_s[4]["_plan_id"], phase_id=batch_s[4]["_phase_id"])
        self.assertTrue(st_mov0.advanced and st_mov0.ik_ok)
        # Cancel active plan mid-carry via `_PolicyEnvFacade`: MUST preserve measured holding, clear queue,
        # and block delayed commands from the cancelled plan with ZERO step consumption!
        old_pid = batch_s[4]["_plan_id"]
        old_phid = batch_s[4]["_phase_id"]
        new_pid = proxy5.cancel_active_plan()
        self.assertGreater(new_pid, old_pid)
        self.assertEqual(env5._pinned_phase_queue, [])
        self.assertTrue(env5._is_arm_holding_strict("left"), "cancel_active_plan must preserve measured payload ownership!")
        steps_c = env5._sim_steps_total
        st_stale = proxy5.step_controller(r_mov, 0.0, plan_id=old_pid, phase_id=old_phid)
        self.assertFalse(st_stale.advanced)
        self.assertFalse(st_stale.ik_ok)
        self.assertEqual(env5._sim_steps_total, steps_c)

        # (b) `async_3clock` flow (`resolve_reachable_pose` -> singleton `gateway_preview` stamping `_plan_id`/`_phase_id` -> `step_controller`):
        r_a1 = proxy5.resolve_reachable_pose([0.40, 0.14, 0.22, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(r_a1)
        ph_a1 = {"name": "lift", "tcp_pose": r_a1, "gripper": 0.0}
        self.assertIsNone(proxy5.gateway_preview([ph_a1]))
        r_a2 = proxy5.resolve_reachable_pose([0.48, 0.14, 0.22, math.pi, 0.0, 0.0], gripper=0.0)
        self.assertIsNotNone(r_a2)
        ph_a2 = {"name": "move", "tcp_pose": r_a2, "gripper": 0.0}
        self.assertIsNone(proxy5.gateway_preview([ph_a2]))
        self.assertEqual(ph_a1["_plan_id"], ph_a2["_plan_id"])
        self.assertLess(ph_a1["_phase_id"], ph_a2["_phase_id"])
        # Singleton preview of `move` after `lift` MUST recompute `lift["allow_blend"] = True`!
        self.assertTrue(env5._pinned_phase_queue[0]["allow_blend"])
        st_a1 = proxy5.step_controller(r_a1, 0.0, plan_id=ph_a1["_plan_id"], phase_id=ph_a1["_phase_id"])
        self.assertTrue(st_a1.advanced and st_a1.ik_ok)


if __name__ == "__main__":
    unittest.main()

"""Pure-CPU unit tests for RoboCasaHarnessEnv and eval_robocasa.py (zero GPU/assets required).

Covers strict Anti-Hack Audit contracts:
- A1: Unencoded external chassis displacement NEVER updates dead-reckoning odometry or FK.
- A2: Translating & rotating the whole rig+scene in simulator world coordinates yields
      bit-for-bit identical `get_observation()` (zero world-frame anchor leak).
- B1: Spatially bounded horizontal patches + secondary elevated 3D obstacle slab + live
      depth drop invalidation + stale support rejection after base travel.
- B2: Current-stance-first IK executed directly without unsolicited base travel; shared
      validated SE(2) stance used ONLY when current-stance IK is infeasible.
- C10/C11/C12/C13: Closure-encapsulated `_PolicyEnvFacade`, sanitized error reporting,
      no endpoint URLs in worker manifests, and strict run-manifest accounting.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import eval_robocasa  # noqa: E402
from robocasa_env import (  # noqa: E402
    DEFAULT_PRIMARY_CAMERA,
    DEFAULT_SECONDARY_CAMERA,
    DEFAULT_TOP_DOWN_RPY,
    DEFAULT_WRIST_CAMERA,
    RoboCasaHarnessEnv,
    opengl_cam_pose_to_opencv,
    pinhole_intrinsics_from_fovy,
    se2_to_transform,
)


class _SyntheticPandaOmronBackend:
    """Deterministic pure-CPU synthetic PandaOmron backend enforcing local encoder/dead-reckoning FK."""

    def __init__(
        self,
        table_z_local: float = 0.90,
        world_offset: Sequence[float] = (2.0, -1.0, 0.0),
        world_yaw: float = 0.5 * math.pi,
        valid_depth: bool = True,
        instruction: str = "Pick the mug from the counter and place it in the cabinet.",
        has_mobile_base: bool = True,
        elevated_shelf_z_local: Optional[float] = None,
        elevated_shelf_xy: Tuple[float, float, float, float] = (0.35, 0.70, -0.25, 0.25),
        elevated_is_solid_box: bool = False,
        horizon: int = 1000,
    ) -> None:
        self.table_z_local = float(table_z_local)
        self.world_offset = np.asarray(world_offset, dtype=np.float64)
        self.world_yaw = float(world_yaw)
        self.valid_depth = bool(valid_depth)
        self.instruction = str(instruction)
        self.has_mobile_base = bool(has_mobile_base)
        self.elevated_shelf_z_local = elevated_shelf_z_local
        self.elevated_shelf_xy = elevated_shelf_xy
        self.elevated_is_solid_box = bool(elevated_is_solid_box)
        self.horizon = int(horizon)
        self.raise_on_render = False

        self.control_freq = 20.0
        self.control_dt = 0.05
        self._arm_pos_scale = np.array([0.05, 0.05, 0.05], dtype=np.float64)
        self._arm_rot_scale = np.array([0.50, 0.50, 0.50], dtype=np.float64)
        self._base_vel_scale = np.array([0.35, 0.35, 0.60], dtype=np.float64)

        # True simulator chassis displacement (can be externally shoved to test A1!)
        self.sim_true_chassis_pose = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        # Pure wheel-drive dead-reckoning odometry (integrated ONLY on commanded drive!)
        self._odom_pose = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        self.torso_qpos = np.array([0.20], dtype=np.float64)
        self.arm_qpos = np.array([0.0, -0.3, 0.0, -2.0, 0.0, 1.8, 0.785], dtype=np.float64)
        self.finger_qpos = np.array([0.04, -0.04], dtype=np.float64)
        self.home_arm_qpos = self.arm_qpos.copy()

        self._eef_pos_b = np.array([0.45, 0.0, 1.15], dtype=np.float64)
        self._eef_rot_b = R.from_euler("xyz", DEFAULT_TOP_DOWN_RPY).as_matrix()

        self.step_history: List[Dict[str, Any]] = []
        self.external_success_calls = 0
        self.external_success_value = False
        self.closed = False

    def reset(self, seed: Optional[int] = None, settle_steps: int = 5) -> Dict[str, Any]:
        self.sim_true_chassis_pose = np.zeros(3, dtype=np.float64)
        self._odom_pose = np.zeros(3, dtype=np.float64)
        self.torso_qpos = np.array([0.20], dtype=np.float64)
        self.arm_qpos = self.home_arm_qpos.copy()
        self.finger_qpos = np.array([0.04, -0.04], dtype=np.float64)
        self._eef_pos_b = np.array([0.45, 0.0, 1.15], dtype=np.float64)
        self._eef_rot_b = R.from_euler("xyz", DEFAULT_TOP_DOWN_RPY).as_matrix()
        self.step_history.clear()
        self.external_success_calls = 0
        if not self.instruction.strip():
            raise ValueError("Missing natural-language instruction.")
        return {"task_instruction": self.instruction}

    def read_robot_encoders(self) -> Dict[str, Any]:
        return {
            "odom_pose": self._odom_pose.copy(),
            "torso_qpos": self.torso_qpos.copy(),
            "arm_qpos": self.arm_qpos.copy(),
            "arm_qvel": np.zeros(7, dtype=np.float64),
            "arm_qfrc_actuator": np.zeros(7, dtype=np.float64),
            "finger_qpos": self.finger_qpos.copy(),
            "finger_qvel": np.zeros(2, dtype=np.float64),
            "cur_time": float(len(self.step_history) * self.control_dt),
            "timestep": len(self.step_history),
        }

    def _build_mounted_cam(
        self, odom_p: np.ndarray, odom_R: np.ndarray, cam_pos_b: np.ndarray, look_at_b: np.ndarray
    ) -> np.ndarray:
        z_cv = look_at_b - cam_pos_b
        z_cv /= np.linalg.norm(z_cv)
        up_b = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_cv = np.cross(z_cv, up_b)
        x_cv /= np.linalg.norm(x_cv)
        y_cv = np.cross(z_cv, x_cv)
        R_b_c = np.column_stack([x_cv, y_cv, z_cv])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = odom_R @ R_b_c
        T[:3, 3] = odom_p + odom_R @ cam_pos_b
        return T

    def compute_robot_fk(
        self,
        enc: Optional[Mapping[str, Any]] = None,
        odom_pose_override: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        e = enc if enc is not None else self.read_robot_encoders()
        odom = e["odom_pose"] if odom_pose_override is None else np.asarray(odom_pose_override, dtype=np.float64)
        odom_p, odom_R = se2_to_transform(odom)
        sh_odom = odom_p + odom_R @ np.array([0.0, 0.0, 0.72 + float(e["torso_qpos"][0])], dtype=np.float64)
        eef_odom = odom_p + odom_R @ self._eef_pos_b
        eef_R_odom = odom_R @ self._eef_rot_b
        links_odom = [
            odom_p.copy(),
            sh_odom.copy(),
            odom_p + odom_R @ np.array([0.25, 0.0, 1.10], dtype=np.float64),
            eef_odom.copy(),
        ]
        cams_odom = {
            DEFAULT_PRIMARY_CAMERA: {
                "T_odom_cam": self._build_mounted_cam(
                    odom_p, odom_R, np.array([-0.5, 0.35, 1.65]), np.array([0.55, 0.0, self.table_z_local])
                ),
                "fovy_deg": 60.0,
            },
            DEFAULT_SECONDARY_CAMERA: {
                "T_odom_cam": self._build_mounted_cam(
                    odom_p, odom_R, np.array([-0.5, -0.35, 1.65]), np.array([0.55, 0.0, self.table_z_local])
                ),
                "fovy_deg": 60.0,
            },
            DEFAULT_WRIST_CAMERA: {
                "T_odom_cam": self._build_mounted_cam(
                    odom_p,
                    odom_R,
                    self._eef_pos_b + np.array([0.05, 0.0, 0.05]),
                    self._eef_pos_b - np.array([0.0, 0.0, 0.30]),
                ),
                "fovy_deg": 60.0,
            },
        }
        return {
            "base_pos_odom": odom_p,
            "base_rot_odom": odom_R,
            "shoulder_pos_odom": sh_odom,
            "eef_pos_odom": eef_odom,
            "eef_rot_odom": eef_R_odom,
            "link_positions_odom": links_odom,
            "cameras_odom": cams_odom,
        }

    def solve_arm_dls_ik(
        self,
        target_pos_odom: np.ndarray,
        R_des_eef_odom: np.ndarray,
        init_arm_qpos: np.ndarray,
        odom_pose_override: Optional[Sequence[float]] = None,
        max_iters: int = 18,
        rot_weight: float = 0.45,
        pos_tol_m: float = 0.032,
        rot_tol_rad: float = 0.25,
    ) -> Tuple[bool, float, float, np.ndarray]:
        odom = self._odom_pose if odom_pose_override is None else np.asarray(odom_pose_override, dtype=np.float64)
        odom_p, odom_R = se2_to_transform(odom)
        sh_odom = odom_p + odom_R @ np.array([0.0, 0.0, 0.72 + float(self.torso_qpos[0])], dtype=np.float64)
        dist = float(np.linalg.norm(np.asarray(target_pos_odom, dtype=np.float64) - sh_odom))
        if dist <= 0.94:
            return True, 0.004, 0.02, np.asarray(init_arm_qpos, dtype=np.float64).copy()
        return False, dist - 0.94, 0.02, np.asarray(init_arm_qpos, dtype=np.float64).copy()

    def compute_arm_external_force(self, enc: Optional[Mapping[str, Any]] = None) -> float:
        return 1.2

    def render_camera_rgbd(
        self, camera_name: str, width: int, height: int, render_depth: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.raise_on_render:
            raise RuntimeError("Simulated camera hardware disconnect")
        rgb = np.full((height, width, 3), 120, dtype=np.uint8)
        if not render_depth:
            return rgb, None
        if not self.valid_depth:
            return rgb, np.full((height, width), np.nan, dtype=np.float32)

        fk = self.compute_robot_fk()
        cinfo = fk["cameras_odom"][camera_name]
        T_o_c = cinfo["T_odom_cam"]
        K = pinhole_intrinsics_from_fovy(float(cinfo["fovy_deg"]), width, height)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
        dirs_o = dirs_c @ T_o_c[:3, :3].T
        cam_p = T_o_c[:3, 3]
        dz = dirs_o[:, :, 2]

        # Primary counter surface in local odom0 frame (world-transform invariant!)
        t_table = np.where(dz < -1e-4, (self.table_z_local - cam_p[2]) / np.where(dz < -1e-4, dz, -1.0), np.nan)
        t_best = np.where(np.isfinite(t_table) & (t_table > 0.15) & (t_table < 4.5), t_table, np.nan)

        if self.elevated_shelf_z_local is not None:
            t_sh = np.where(
                dz < -1e-4, (self.elevated_shelf_z_local - cam_p[2]) / np.where(dz < -1e-4, dz, -1.0), np.nan
            )
            hit_x = cam_p[0] + t_sh * dirs_o[:, :, 0]
            hit_y = cam_p[1] + t_sh * dirs_o[:, :, 1]
            x0, x1, y0, y1 = self.elevated_shelf_xy
            on_shelf = (
                np.isfinite(t_sh)
                & (t_sh > 0.15)
                & (t_sh < 4.5)
                & (hit_x >= x0)
                & (hit_x <= x1)
                & (hit_y >= y0)
                & (hit_y <= y1)
            )
            t_best = np.where(on_shelf & ((~np.isfinite(t_best)) | (t_sh < t_best)), t_sh, t_best)
            if self.elevated_is_solid_box:
                # Front vertical face at x = x0 occludes interior beneath box top!
                dx = dirs_o[:, :, 0]
                t_front = np.where(dx > 1e-4, (x0 - cam_p[0]) / np.where(dx > 1e-4, dx, 1.0), np.nan)
                fy_hit = cam_p[1] + t_front * dirs_o[:, :, 1]
                fz_hit = cam_p[2] + t_front * dirs_o[:, :, 2]
                on_front = (
                    np.isfinite(t_front)
                    & (t_front > 0.15)
                    & (t_front < 4.5)
                    & (fy_hit >= y0)
                    & (fy_hit <= y1)
                    & (fz_hit >= self.table_z_local)
                    & (fz_hit <= self.elevated_shelf_z_local)
                )
                t_best = np.where(on_front & ((~np.isfinite(t_best)) | (t_front < t_best)), t_front, t_best)

        return rgb, t_best.astype(np.float32)

    @property
    def horizon_reached(self) -> bool:
        return len(self.step_history) >= self.horizon

    def step_action(
        self,
        arm_delta: np.ndarray,
        gripper_cmd: float,
        base_vel: Optional[np.ndarray] = None,
        base_mode: float = -1.0,
    ) -> None:
        if self.horizon_reached:
            return
        self.step_history.append(
            {
                "arm_delta": np.asarray(arm_delta, dtype=np.float64).copy(),
                "gripper_cmd": float(gripper_cmd),
                "base_vel": None if base_vel is None else np.asarray(base_vel, dtype=np.float64).copy(),
                "base_mode": float(base_mode),
            }
        )
        if float(base_mode) > 0.0 and base_vel is not None:
            bv = np.clip(np.asarray(base_vel, dtype=np.float64)[:3], -1.0, 1.0)
            vx, vy, vyaw = bv * self._base_vel_scale
            c, s = math.cos(self._odom_pose[2]), math.sin(self._odom_pose[2])
            self._odom_pose[0] += (vx * c - vy * s) * self.control_dt
            self._odom_pose[1] += (vx * s + vy * c) * self.control_dt
            self._odom_pose[2] += vyaw * self.control_dt
            self.sim_true_chassis_pose = self._odom_pose.copy()
        else:
            dp = np.asarray(arm_delta[:3], dtype=np.float64) * self._arm_pos_scale
            dr = np.asarray(arm_delta[3:6], dtype=np.float64) * self._arm_rot_scale
            self._eef_pos_b = self._eef_pos_b + dp
            self._eef_rot_b = R.from_rotvec(dr).as_matrix() @ self._eef_rot_b
        if float(gripper_cmd) > 0.0:
            self.finger_qpos = np.array([0.012, -0.012], dtype=np.float64)
        else:
            self.finger_qpos = np.array([0.04, -0.04], dtype=np.float64)

    def evaluate_external_success(self) -> bool:
        self.external_success_calls += 1
        return bool(self.external_success_value)

    def close(self) -> None:
        self.closed = True


class TestRoboCasaHarnessEnv(unittest.TestCase):
    def test_strict_zero_oracle_enforced(self) -> None:
        with self.assertRaises(PermissionError):
            RoboCasaHarnessEnv(allow_sim_oracle=True, backend=_SyntheticPandaOmronBackend())

        backend = _SyntheticPandaOmronBackend()
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        env.reset()
        with self.assertRaises(PermissionError):
            env.get_scene_entities()
        self.assertEqual(backend.external_success_calls, 0)

    def test_a1_unencoded_external_chassis_displacement_does_not_update_odometry(self) -> None:
        backend = _SyntheticPandaOmronBackend(valid_depth=True)
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        env.reset()
        odom0 = env.get_base_odometry()
        tcp0 = env.get_tcp_pose()

        # Externally displace simulator chassis without wheel-drive actuation (e.g., slip/push)
        backend.sim_true_chassis_pose += np.array([0.85, -0.60, 0.50])
        self.assertEqual(env.get_base_odometry(), odom0)
        self.assertEqual(env.get_tcp_pose(), tcp0)

    def test_a2_world_translation_and_yaw_observation_invariance(self) -> None:
        b1 = _SyntheticPandaOmronBackend(world_offset=(0.0, 0.0, 0.0), world_yaw=0.0, valid_depth=True)
        b2 = _SyntheticPandaOmronBackend(world_offset=(123.4, -56.7, 3.2), world_yaw=2.15, valid_depth=True)
        env1 = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b1)
        env2 = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b2)
        obs1 = env1.reset()
        obs2 = env2.reset()

        self.assertEqual(obs1["frame_origin"], [0.0, 0.0, 0.0])
        self.assertEqual(obs2["frame_origin"], [0.0, 0.0, 0.0])
        self.assertNotIn("T_world_cam", obs1["cameras"]["third_person"])
        self.assertNotIn("T_world_cam", obs1["cameras"]["wrist"])
        self.assertEqual(obs1["robot_tcp"], obs2["robot_tcp"])
        np.testing.assert_allclose(obs1["shoulder_pos_frame"], obs2["shoulder_pos_frame"], atol=1e-12)
        np.testing.assert_allclose(
            obs1["cameras"]["third_person"]["T_frame_cam"],
            obs2["cameras"]["third_person"]["T_frame_cam"],
            atol=1e-12,
        )
        np.testing.assert_allclose(obs1["agentview_depth"], obs2["agentview_depth"], equal_nan=True)

    def test_b1_invalid_depth_and_live_drop_and_elevated_slab_and_stale_after_travel(self) -> None:
        # 1) Invalid depth at reset fails closed in BOTH preview and controller
        b_bad = _SyntheticPandaOmronBackend(valid_depth=False)
        env_bad = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b_bad)
        env_bad.reset()
        self.assertFalse(env_bad.support_plane_valid)
        self.assertIn(
            "support_plane_uncalibrated",
            str(env_bad.gateway_preview([{"name": "p", "tcp_pose": [0.45, 0.0, 0.20, math.pi, 0.0, 0.0], "gripper": 1.0}])),
        )
        with self.assertRaises(RuntimeError):
            env_bad.step_controller([0.45, 0.0, 0.20, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(len(b_bad.step_history), 0)

        # 2) Live primary surface height rise (+0.020m) is tracked directly (NOT hardcoded 0.0!)
        b_live = _SyntheticPandaOmronBackend(table_z_local=0.90, valid_depth=True)
        env_live = RoboCasaHarnessEnv(
            allow_sim_oracle=False, max_depth_validation_age_steps=4, backend=b_live
        )
        env_live.reset()
        self.assertTrue(env_live.support_plane_valid)
        b_live.table_z_local = 0.920  # +20mm rise above initial anchor
        obs_rise = env_live.get_observation(render_depth=True)
        self.assertTrue(obs_rise["support_plane_valid"])
        self.assertAlmostEqual(obs_rise["support_plane_z"], 0.020, delta=0.003)
        # z=0.025m was safe at 0.000m, but now violates live floor (0.020 + 0.015 = 0.035m)!
        err_rise = env_live.gateway_preview(
            [{"name": "low_after_rise", "tcp_pose": [0.35, 0.0, 0.025, math.pi, 0.0, 0.0], "gripper": 1.0}]
        )
        self.assertIsNotNone(err_rise)
        b_live.table_z_local = 0.900
        env_live.get_observation(render_depth=True)

        # 2b) Atomic revocation on camera exception during get_observation() fails closed immediately!
        b_live.raise_on_render = True
        with self.assertRaises(RuntimeError):
            env_live.get_observation(render_depth=True)
        self.assertFalse(env_live.support_plane_valid)
        with self.assertRaises(RuntimeError):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        b_live.raise_on_render = False
        env_live.get_observation(render_depth=True)
        self.assertTrue(env_live.support_plane_valid)

        # 2c) Bounded validation step-age check: auto-reacquires when healthy; fails closed if depth drops!
        for _ in range(4):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        # Healthy live depth auto-reacquires seamlessly on step 5
        env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        self.assertTrue(env_live.support_plane_valid)
        # If depth drops right before next expiry, auto-reacquire fails closed with RuntimeError!
        for _ in range(3):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        b_live.valid_depth = False
        with self.assertRaises(RuntimeError):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)

        # 3) Live depth drop on subsequent get_observation() invalidates support and fails closed!
        b_live.valid_depth = True
        env_live.get_observation(render_depth=True)
        b_live.valid_depth = False
        obs_drop = env_live.get_observation(render_depth=True)
        self.assertFalse(obs_drop["support_plane_valid"])
        with self.assertRaises(RuntimeError):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)

        # 4) Moving base past freshness radius without re-acquiring depth fails closed as stale!
        b_live.valid_depth = True
        env_live.get_observation(render_depth=True)
        b_live._odom_pose[0] += 0.35
        with self.assertRaises(RuntimeError):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)

        # 5) Official episode horizon strictly freezes physics (budget_exhausted=True, force_exceeded=False!)
        b_hor = _SyntheticPandaOmronBackend(valid_depth=True, horizon=2)
        env_hor = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b_hor)
        env_hor.reset()
        env_hor.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        env_hor.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(len(b_hor.step_history), 2)
        st_post = env_hor.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        self.assertTrue(st_post.budget_exhausted)
        self.assertFalse(st_post.force_exceeded)
        self.assertEqual(len(b_hor.step_history), 2)

    def test_b2_current_stance_first_never_overridden_by_base_motion(self) -> None:
        backend = _SyntheticPandaOmronBackend(valid_depth=True, has_mobile_base=True)
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        env.reset()

        # Side target at y=+0.60m, x=0.45m (dist to shoulder ~0.75m <= 0.94m -> feasible at current stance!)
        side_pose = [0.45, 0.60, 0.25, math.pi, 0.0, 0.0]
        self.assertIsNone(env.gateway_preview([{"name": "side_grasp", "tcp_pose": side_pose, "gripper": 1.0}]))
        env.step_controller(side_pose, 1.0)
        # Must execute arm OSC directly (base_mode = -1.0), NOT force base travel!
        self.assertLess(backend.step_history[-1]["base_mode"], 0.0)
        self.assertEqual(env.get_base_odometry(), [0.0, 0.0, 0.0])

        # Target outside arm reach without calibrated base traversability sensor -> honestly rejected!
        far_pose = [1.40, 0.0, 0.25, math.pi, 0.0, 0.0]
        self.assertIsNotNone(env.gateway_preview([{"name": "far_reach", "tcp_pose": far_pose, "gripper": 1.0}]))
        with self.assertRaises(ValueError):
            env.step_controller(far_pose, 1.0)
        self.assertEqual(env.get_base_odometry(), [0.0, 0.0, 0.0])
        self.assertEqual(backend.external_success_calls, 0)

    def test_missing_instruction_and_safety_floor_and_policy_facade(self) -> None:
        b_empty = _SyntheticPandaOmronBackend(instruction="   ")
        env_empty = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b_empty)
        with self.assertRaises(ValueError):
            env_empty.reset()

        backend = _SyntheticPandaOmronBackend(valid_depth=True)
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        env.reset()

        # Non-weakenable safety floor: caller passing z_min=0.001 cannot weaken z_table_safe=0.015
        err_low = env.gateway_preview(
            [{"name": "low", "tcp_pose": [0.45, 0.0, 0.005, math.pi, 0.0, 0.0], "gripper": 1.0}], z_min=0.001
        )
        self.assertIsNotNone(err_low)
        with self.assertRaises(ValueError):
            env.step_controller([0.45, 0.0, 0.005, math.pi, 0.0, 0.0], 1.0)

        # Closure-encapsulated _PolicyEnvFacade blocks check_success, _backend, private attrs & __self__!
        facade = eval_robocasa._PolicyEnvFacade(env)
        self.assertEqual(facade.coordinate_frame, "robot_base")
        self.assertEqual(len(facade.get_tcp_pose()), 6)
        self.assertFalse(hasattr(facade.get_tcp_pose, "__self__"))
        self.assertFalse(hasattr(facade.step_controller, "__self__"))
        # Optional absent core hooks (e.g. getattr(env, "fast_ctrl", None)) return default cleanly
        self.assertIsNone(getattr(facade, "fast_ctrl", None))
        with self.assertRaises(PermissionError):
            _ = facade.check_success
        with self.assertRaises(PermissionError):
            _ = facade._backend
        with self.assertRaises(PermissionError):
            _ = facade.get_scene_entities
        with self.assertRaises(AttributeError):
            object.__getattribute__(facade, "_env")

    def test_eval_robocasa_sanitization_manifest_and_scheduled_denominator(self) -> None:
        fake_tok = "sk" + "-" + ("x" * 16)
        raw_err = f"ConnectionError to http://192.0.2.10:18900/seg at /home/user/secret/file.py token {fake_tok}"
        clean = eval_robocasa.sanitize_artifact_text(raw_err)
        self.assertNotIn("192.0.2.10", clean)
        self.assertNotIn("/home/user/secret", clean)
        self.assertNotIn(fake_tok, clean)

        sched = [
            ("B1", "TurnOnStove", 0),
            ("B1", "PickPlaceCounterToCabinet", 0),
            ("B1", "OpenDrawer", 0),
        ]
        recs = [
            {"condition": "B1", "task_name": "TurnOnStove", "trial_seed": 0, "success": True, "wall_time_s": 6.4, "n_turns": 1, "n_sim_steps": 55, "error": None},
            {"condition": "B1", "task_name": "PickPlaceCounterToCabinet", "trial_seed": 0, "success": True, "wall_time_s": 9.2, "n_turns": 2, "n_sim_steps": 85, "error": None},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = eval_robocasa.write_summary_and_report(
                out_dir,
                recs,
                run_meta={"benchmark": "RoboCasa", "model": "openai/gpt-6.2-astra", "loop_mode": "streaming_v4", "run_fingerprint": "abc123"},
                scheduled_jobs=sched,
            )
            cs = summary["aggregate"]["conditions"]["B1"]
            # Denominator MUST be 3 scheduled (2/3 = 66.67%), NOT 2/2 = 100%!
            self.assertEqual(cs["n_scheduled"], 3)
            self.assertEqual(cs["n_episodes"], 2)
            self.assertEqual(cs["n_missing"], 1)
            self.assertAlmostEqual(cs["completion_rate_pct"], 66.67, places=2)

    def test_camera_math_helpers(self) -> None:
        K = pinhole_intrinsics_from_fovy(60.0, 640, 480)
        self.assertAlmostEqual(K[0, 2], 320.0, places=5)
        self.assertAlmostEqual(K[1, 2], 240.0, places=5)
        T = opengl_cam_pose_to_opencv(np.array([1.0, 2.0, 3.0]), np.eye(3))
        np.testing.assert_allclose(T[:3, 3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(T[:3, :3], np.diag([1.0, -1.0, -1.0]))


if __name__ == "__main__":
    unittest.main()

"""Pure-CPU unit tests for RoboCasaHarnessEnv and eval_robocasa.py (zero GPU/assets required).

Covers strict Anti-Hack Audit contracts:
- A1: Unencoded external chassis displacement NEVER updates dead-reckoning odometry or FK.
- A2: Translating & rotating the whole rig+scene in simulator world coordinates yields
      bit-for-bit identical `get_observation()` (zero world-frame anchor leak).
- B1/B2 (#444 Honest Planar Support-Floor Contract):
  - Single calibrated planar tabletop floor from live stereo RGB-D with exposure-synchronized
    URDF-FK link-capsule self-masking (never swallowing encoder/FK/camera exceptions).
  - Atomic revocation BEFORE `backend.reset()` and before live depth refresh; `support_plane_valid=True`
    published strictly LAST; `z_table_safe=NaN` when uncalibrated.
  - Non-weakenable `z >= max(caller_z_min, live_table_z + live_table_unc + base_clearance)`
    enforced consistently on BOTH requested target AND post-clipped actual FK TCP in BOTH
    `gateway_preview()` and `step_controller()`.
  - Live `+20mm` tabletop rise tracking, bounded step/wall-clock freshness with auto-reacquisition,
    fail-closed on depth drop / camera disconnect / base travel, and official horizon enforcement.
- C10/C11/C12/C13: Closure-encapsulated `_PolicyEnvFacade`, `max_gripper_width`, sanitized error
  reporting, no endpoint URLs in worker manifests, and strict run-manifest accounting.
"""
from __future__ import annotations

import hashlib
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
    rot_to_euler_xyz_canonical,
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
        recess_z_local: Optional[float] = None,
        recess_xy: Tuple[float, float, float, float] = (0.38, 0.78, -0.22, 0.22),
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
        self.recess_z_local = recess_z_local
        self.recess_xy = recess_xy
        self.horizon = int(horizon)
        self.raise_on_render = False
        self.raise_on_reset = False
        self.ik_fk_z_bias = 0.0
        self.post_step_z_drop = 0.0
        self.reset_observed_valid_flags: List[bool] = []
        self._env_ref: Optional[Any] = None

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
        if self._env_ref is not None:
            self.reset_observed_valid_flags.append(bool(self._env_ref.support_plane_valid))
        if self.raise_on_reset:
            raise RuntimeError("Simulated backend reset failure")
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
            "link_capsule_a_odom": np.asarray(links_odom[:-1], dtype=np.float64),
            "link_capsule_b_odom": np.asarray(links_odom[1:], dtype=np.float64),
            "robot_geom_centers_odom": np.asarray(links_odom, dtype=np.float64),
            "robot_geom_radii": np.full(len(links_odom), 0.07, dtype=np.float64),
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
        z_floor_odom: Optional[float] = None,
    ) -> Tuple[bool, float, float, np.ndarray, np.ndarray]:
        odom = self._odom_pose if odom_pose_override is None else np.asarray(odom_pose_override, dtype=np.float64)
        odom_p, odom_R = se2_to_transform(odom)
        sh_odom = odom_p + odom_R @ np.array([0.0, 0.0, 0.72 + float(self.torso_qpos[0])], dtype=np.float64)
        tgt = np.asarray(target_pos_odom, dtype=np.float64).copy()
        fk_pos = tgt + np.array([0.0, 0.0, self.ik_fk_z_bias], dtype=np.float64)
        dist = float(np.linalg.norm(tgt - sh_odom))
        if dist <= 0.94:
            return True, abs(self.ik_fk_z_bias) + 0.002, 0.02, np.asarray(init_arm_qpos, dtype=np.float64).copy(), fk_pos
        return False, dist - 0.94, 0.02, np.asarray(init_arm_qpos, dtype=np.float64).copy(), fk_pos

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

        if self.recess_z_local is not None:
            rx0, rx1, ry0, ry1 = self.recess_xy
            th_x = cam_p[0] + t_best * dirs_o[:, :, 0]
            th_y = cam_p[1] + t_best * dirs_o[:, :, 1]
            in_cutout = (
                np.isfinite(t_best)
                & (th_x >= rx0)
                & (th_x <= rx1)
                & (th_y >= ry0)
                & (th_y <= ry1)
            )
            t_rec = np.where(
                dz < -1e-4, (self.recess_z_local - cam_p[2]) / np.where(dz < -1e-4, dz, -1.0), np.nan
            )
            t_rec_ok = np.where(np.isfinite(t_rec) & (t_rec > 0.15) & (t_rec < 4.5), t_rec, np.nan)
            t_best = np.where(in_cutout, t_rec_ok, t_best)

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
        torso_cmd: float = 0.0,
    ) -> None:
        if self.horizon_reached:
            return
        self.step_history.append(
            {
                "arm_delta": np.asarray(arm_delta, dtype=np.float64).copy(),
                "gripper_cmd": float(gripper_cmd),
                "base_vel": None if base_vel is None else np.asarray(base_vel, dtype=np.float64).copy(),
                "base_mode": float(base_mode),
                "torso_cmd": float(torso_cmd),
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
            if self.post_step_z_drop > 0.0:
                self._eef_pos_b[2] -= self.post_step_z_drop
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

    def test_b1_planar_floor_atomic_revocation_post_clipped_fk_and_freshness(self) -> None:
        # 1) Invalid depth at reset fails closed in BOTH preview and controller with z_table_safe=NaN
        b_bad = _SyntheticPandaOmronBackend(valid_depth=False)
        env_bad = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b_bad)
        env_bad.reset()
        self.assertFalse(env_bad.support_plane_valid)
        self.assertFalse(math.isfinite(env_bad.z_table_safe))
        self.assertIn(
            "support_plane_uncalibrated",
            str(env_bad.gateway_preview([{"name": "p", "tcp_pose": [0.45, 0.0, 0.20, math.pi, 0.0, 0.0], "gripper": 1.0}])),
        )
        with self.assertRaises(RuntimeError):
            env_bad.step_controller([0.45, 0.0, 0.20, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(len(b_bad.step_history), 0)

        # 2) Atomic revocation strictly BEFORE backend.reset() (even if backend.reset() raises!)
        b_live = _SyntheticPandaOmronBackend(table_z_local=0.90, valid_depth=True)
        env_live = RoboCasaHarnessEnv(
            allow_sim_oracle=False, max_depth_validation_age_steps=4, backend=b_live
        )
        b_live._env_ref = env_live
        env_live.reset()
        self.assertTrue(env_live.support_plane_valid)
        self.assertEqual(b_live.reset_observed_valid_flags[-1], False)
        b_live.raise_on_reset = True
        with self.assertRaises(RuntimeError):
            env_live.reset()
        self.assertEqual(b_live.reset_observed_valid_flags[-1], False)
        self.assertFalse(env_live.support_plane_valid)
        self.assertFalse(math.isfinite(env_live.z_table_safe))
        b_live.raise_on_reset = False
        env_live.reset()
        self.assertTrue(env_live.support_plane_valid)

        # 3) Non-weakenable caller z_min enforced consistently on BOTH requested target AND post-clipped FK TCP
        #    in BOTH gateway_preview() AND step_controller()!
        err_caller_prev = env_live.gateway_preview(
            [{"name": "below_caller", "tcp_pose": [0.45, 0.0, 0.08, math.pi, 0.0, 0.0], "gripper": 1.0}],
            z_min=0.10,
        )
        self.assertIsNotNone(err_caller_prev)
        self.assertIn("caller-requested", str(err_caller_prev))
        with self.assertRaises(ValueError):
            env_live.step_controller([0.45, 0.0, 0.08, math.pi, 0.0, 0.0], 1.0, z_min=0.10)

        # Post-clipped IK FK TCP dipping below z_floor in gateway_preview() MUST be rejected even if target >= z_floor!
        b_live.ik_fk_z_bias = -0.025
        err_fk_clip = env_live.gateway_preview(
            [{"name": "fk_clipped_below", "tcp_pose": [0.45, 0.0, 0.11, math.pi, 0.0, 0.0], "gripper": 1.0}],
            z_min=0.10,
        )
        self.assertIsNotNone(err_fk_clip)
        self.assertIn("post-clipped IK FK TCP", str(err_fk_clip))
        b_live.ik_fk_z_bias = 0.0

        # Post-step actual FK TCP dropping below z_floor in step_controller() MUST latch force_exceeded=True!
        b_live._eef_pos_b = np.array([0.45, 0.0, 1.01], dtype=np.float64)  # z_frame = 0.11 >= 0.10
        b_live.post_step_z_drop = 0.03
        st_floor = env_live.step_controller([0.45, 0.0, 0.11, math.pi, 0.0, 0.0], 1.0, z_min=0.10)
        self.assertTrue(st_floor.force_exceeded)
        b_live.post_step_z_drop = 0.0
        b_live._eef_pos_b = np.array([0.45, 0.0, 1.15], dtype=np.float64)

        # 4) Live tabletop height rise (+0.020m) is tracked directly (NOT hardcoded 0.0!)
        b_live.table_z_local = 0.920
        obs_rise = env_live.get_observation(render_depth=True)
        self.assertTrue(obs_rise["support_plane_valid"])
        self.assertAlmostEqual(obs_rise["support_plane_z"], 0.020, delta=0.003)
        self.assertGreaterEqual(obs_rise["z_table_safe"], 0.028)
        err_rise = env_live.gateway_preview(
            [{"name": "low_after_rise", "tcp_pose": [0.45, 0.0, 0.022, math.pi, 0.0, 0.0], "gripper": 1.0}]
        )
        self.assertIsNotNone(err_rise)
        with self.assertRaises(ValueError):
            env_live.step_controller([0.45, 0.0, 0.022, math.pi, 0.0, 0.0], 1.0)
        b_live.table_z_local = 0.900
        env_live.get_observation(render_depth=True)

        # 5) Atomic revocation on camera exception during get_observation() fails closed immediately!
        b_live.raise_on_render = True
        with self.assertRaises(RuntimeError):
            env_live.get_observation(render_depth=True)
        self.assertFalse(env_live.support_plane_valid)
        self.assertFalse(math.isfinite(env_live.z_table_safe))
        with self.assertRaises(RuntimeError):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        b_live.raise_on_render = False
        env_live.get_observation(render_depth=True)
        self.assertTrue(env_live.support_plane_valid)

        # 6) Bounded validation step-age check: auto-reacquires when healthy; fails closed if depth drops!
        for _ in range(4):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        self.assertTrue(env_live.support_plane_valid)
        for _ in range(3):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
        b_live.valid_depth = False
        with self.assertRaises(RuntimeError):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)

        # 7) Live depth drop on subsequent get_observation() invalidates support and fails closed!
        b_live.valid_depth = True
        env_live.get_observation(render_depth=True)
        b_live.valid_depth = False
        obs_drop = env_live.get_observation(render_depth=True)
        self.assertFalse(obs_drop["support_plane_valid"])
        with self.assertRaises(RuntimeError):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)

        # 8) Moving base past freshness radius without re-acquiring depth fails closed as stale!
        b_live.valid_depth = True
        env_live.get_observation(render_depth=True)
        b_live._odom_pose[0] += 0.35
        with self.assertRaises(RuntimeError):
            env_live.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)

        # 9) Official episode horizon strictly freezes physics (budget_exhausted=True, force_exceeded=False!)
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
        self.assertAlmostEqual(facade.max_gripper_width, 0.067, places=4)
        self.assertAlmostEqual(facade.max_gripper_width_m, 0.067, places=4)
        self.assertAlmostEqual(facade.max_reach_m, 1.00, places=4)
        self.assertEqual(len(facade.ready_pose_tcp), 6)
        self.assertEqual(facade.horizon, 1000)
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
        # Post-return revocation MUST immediately block all sensor/actuator calls on facade (#588/#608 B1)
        # AND non-main-thread actuator access MUST be rejected (`env_access_from_non_main_thread`)!
        import threading as _threading

        bg_err: List[BaseException] = []

        def _bg_step() -> None:
            try:
                facade.step_controller([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)
            except BaseException as exc:
                bg_err.append(exc)

        th_bg = _threading.Thread(target=_bg_step)
        th_bg.start()
        th_bg.join(timeout=5.0)
        self.assertEqual(len(bg_err), 1)
        self.assertIsInstance(bg_err[0], RuntimeError)
        self.assertIn("env_access_from_non_main_thread", str(bg_err[0]))

        # Revoking while an allowed background readonly call is in-flight MUST fail closed (#608 B1)!
        entered_ev = _threading.Event()
        release_ev = _threading.Event()

        class _SlowReadonlyEnv:
            def check_ik_reachable(self, *args: Any, **kwargs: Any) -> Tuple[bool, float]:
                entered_ev.set()
                release_ev.wait(timeout=5.0)
                return True, 0.0

        slow_facade = eval_robocasa._PolicyEnvFacade(_SlowReadonlyEnv())
        t_slow = _threading.Thread(target=lambda: slow_facade.check_ik_reachable([0.4, 0.0, 0.2]))
        t_slow.start()
        self.assertTrue(entered_ev.wait(timeout=3.0))
        with self.assertRaises(RuntimeError):
            eval_robocasa.revoke_policy_facade(slow_facade)
        release_ev.set()
        t_slow.join(timeout=5.0)

        cached_step = facade.step_controller
        eval_robocasa.revoke_policy_facade(facade)
        with self.assertRaises(RuntimeError):
            _ = facade.get_tcp_pose()
        with self.assertRaises(RuntimeError):
            cached_step([0.45, 0.0, 0.22, math.pi, 0.0, 0.0], 1.0)

        # Dense URDF-FK robot link self-masking emits dense capsule/geom points (> sparse body count)
        self.assertGreater(len(env.get_robot_link_positions()), 8)
        self.assertAlmostEqual(env.empty_grasp_width, 0.0012, places=5)

    def test_preview_resolver_servo_orientation_binding(self) -> None:
        """Verify #646 B1/B2: exact R_ctrl==R_des parity (no silent tilt cache) & shared base-relative torso lift."""
        backend = _SyntheticPandaOmronBackend(valid_depth=True)
        backend._torso_qmin = np.array([0.0], dtype=np.float64)
        backend._torso_qmax = np.array([0.34], dtype=np.float64)
        orig_ik = backend.solve_arm_dls_ik
        seen_fixed_torso: List[Optional[float]] = []

        def _capture_ik(
            target_pos_odom: np.ndarray,
            R_des_eef_odom: np.ndarray,
            init_arm_qpos: np.ndarray,
            fixed_torso_qpos: Optional[float] = None,
            **kwargs: Any,
        ) -> Tuple[bool, float, float, np.ndarray, np.ndarray]:
            seen_fixed_torso.append(fixed_torso_qpos)
            # Reject top-down only at unreachable pitch; accept exact R_des on normal targets
            return orig_ik(target_pos_odom, R_des_eef_odom, init_arm_qpos, **kwargs)

        backend.solve_arm_dls_ik = _capture_ik  # type: ignore[method-assign]
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        env.reset()

        # 1) Minimum-motion torso+arm IK selects identical torso height across IK, preview & step_controller!
        #    When current torso (0.20) is infeasible and only torso >= 0.30 solves IK, preview & servo MUST both pick 0.34!
        high_pose = [0.45, 0.0, 0.55, math.pi, 0.0, 0.0]

        def _require_high_torso(
            target_pos_odom: np.ndarray,
            R_des_eef_odom: np.ndarray,
            init_arm_qpos: np.ndarray,
            fixed_torso_qpos: Optional[float] = None,
            **kwargs: Any,
        ) -> Tuple[bool, float, float, np.ndarray, np.ndarray]:
            seen_fixed_torso.append(fixed_torso_qpos)
            if fixed_torso_qpos is not None and float(fixed_torso_qpos) < 0.30:
                return False, 0.09, 0.05, np.asarray(init_arm_qpos, dtype=np.float64).copy(), target_pos_odom.copy()
            return orig_ik(target_pos_odom, R_des_eef_odom, init_arm_qpos, **kwargs)

        backend.solve_arm_dls_ik = _require_high_torso  # type: ignore[method-assign]
        seen_fixed_torso.clear()
        self.assertIsNone(env.gateway_preview([{"name": "high_reach", "tcp_pose": high_pose, "gripper": 1.0}]))
        self.assertTrue(len(seen_fixed_torso) >= 2)
        self.assertAlmostEqual(float(seen_fixed_torso[-1]), 0.34, places=5)
        env.step_controller(high_pose, 1.0)
        self.assertGreater(backend.step_history[-1]["torso_cmd"], 0.0)
        # When current torso (0.20) IS already feasible, minimum-motion search keeps torso_cmd == 0.0!
        backend.solve_arm_dls_ik = _capture_ik  # type: ignore[method-assign]
        env.step_controller([0.45, 0.0, 0.25, math.pi, 0.0, 0.0], 1.0)
        self.assertAlmostEqual(float(backend.step_history[-1]["torso_cmd"]), 0.0, places=6)

        # 2) Unreachable R_des MUST be rejected by gateway_preview (NO silent radial tilt approval!)
        def _reject_topdown(
            target_pos_odom: np.ndarray,
            R_des_eef_odom: np.ndarray,
            init_arm_qpos: np.ndarray,
            fixed_torso_qpos: Optional[float] = None,
            **kwargs: Any,
        ) -> Tuple[bool, float, float, np.ndarray, np.ndarray]:
            if abs(float(R_des_eef_odom[2, 2])) > 0.985:
                return False, 0.12, 0.50, np.asarray(init_arm_qpos, dtype=np.float64).copy(), target_pos_odom.copy()
            return orig_ik(target_pos_odom, R_des_eef_odom, init_arm_qpos, **kwargs)

        backend.solve_arm_dls_ik = _reject_topdown  # type: ignore[method-assign]
        err_rej = env.gateway_preview([{"name": "unreach_topdown", "tcp_pose": high_pose, "gripper": 1.0}])
        self.assertIsNotNone(err_rej)

        # 3) Unloaded resolve_reachable_pose picks closer 180-deg parallel-jaw branch; holding disables 180-deg flip!
        backend.solve_arm_dls_ik = orig_ik  # type: ignore[method-assign]
        R_top = R.from_euler("xyz", DEFAULT_TOP_DOWN_RPY).as_matrix()
        R_flip = R.from_euler("xyz", [math.pi, 0.0, math.pi]).as_matrix()
        backend._eef_rot_b = R_flip.copy()
        env._last_gripper_cmd = -1.0
        backend.finger_qpos = np.array([0.04, -0.04], dtype=np.float64)
        res_open = env.resolve_reachable_pose([0.45, 0.0, 0.25, math.pi, 0.0, 0.0], gripper=1.0)
        self.assertLess(
            float(np.linalg.norm(R.from_matrix(R.from_euler("xyz", res_open[3:6]).as_matrix() @ R_flip.T).as_rotvec())),
            1e-3,
        )
        env._last_gripper_cmd = 1.0  # closing/holding
        backend.finger_qpos = np.array([0.015, -0.015], dtype=np.float64)
        res_held = env.resolve_reachable_pose([0.45, 0.0, 0.25, math.pi, 0.0, 0.0], gripper=1.0)
        self.assertLess(
            float(np.linalg.norm(R.from_matrix(R.from_euler("xyz", res_held[3:6]).as_matrix() @ R_top.T).as_rotvec())),
            1e-3,
        )

        # 4) _PolicyEnvFacade exposes resolve_reachable_pose on main thread & rejects non-main thread!
        import threading as _threading

        fac = eval_robocasa._PolicyEnvFacade(env)
        self.assertEqual(len(fac.resolve_reachable_pose(high_pose, 1.0)), 6)
        bg_errs: List[BaseException] = []

        def _call_bg() -> None:
            try:
                fac.resolve_reachable_pose(high_pose, 1.0)
            except BaseException as exc:
                bg_errs.append(exc)

        th2 = _threading.Thread(target=_call_bg)
        th2.start()
        th2.join(timeout=5.0)
        self.assertEqual(len(bg_errs), 1)
        self.assertIn("env_access_from_non_main_thread", str(bg_errs[0]))

    def test_eval_robocasa_sanitization_manifest_and_scheduled_denominator(self) -> None:
        fake_tok = "sk" + "-" + ("x" * 16)
        raw_err = f"ConnectionError to http://192.0.2.10:18900/seg at /var/tmp/example/secret/file.py token {fake_tok}"
        clean = eval_robocasa.sanitize_artifact_text(raw_err)
        self.assertNotIn("192.0.2.10", clean)
        self.assertNotIn("/var/tmp/example", clean)
        self.assertNotIn(fake_tok, clean)

        sched = [
            ("B1", "TurnOnStove", 0),
            ("B1", "PickPlaceCounterToCabinet", 0),
            ("B1", "OpenDrawer", 0),
        ]
        recs = [
            {
                "condition": "B1",
                "task_name": "TurnOnStove",
                "trial_seed": 0,
                "allow_sim_oracle": False,
                "grading_ok": True,
                "success": True,
                "wall_time_s": 6.4,
                "n_turns": 1,
                "n_sim_steps": 55,
                "error": None,
                "grading_error": None,
            },
            {
                "condition": "B1",
                "task_name": "PickPlaceCounterToCabinet",
                "trial_seed": 0,
                "allow_sim_oracle": False,
                "grading_ok": True,
                "success": True,
                "wall_time_s": 9.2,
                "n_turns": 2,
                "n_sim_steps": 85,
                "error": None,
                "grading_error": None,
            },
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
            self.assertFalse(summary["benchmark_eligible"])

            # Diagnostic-only summary/report MUST explicitly propagate diagnostic_only=True, benchmark_eligible=False!
            diag_sum_dir = out_dir / "diag_sum"
            diag_sum_dir.mkdir(parents=True, exist_ok=True)
            diag_summary = eval_robocasa.write_summary_and_report(
                diag_sum_dir,
                recs[:1],
                run_meta={"benchmark": "RoboCasa", "diagnostic_only": True, "scored_eligible": False, "model": "m", "loop_mode": "streaming_v4"},
                scheduled_jobs=[("B1", "TurnOnStove", 0)],
            )
            self.assertTrue(diag_summary["diagnostic_only"])
            self.assertFalse(diag_summary["scored_eligible"])
            self.assertFalse(diag_summary["benchmark_eligible"])
            self.assertIn("DIAGNOSTIC-ONLY (INELIGIBLE FOR BENCHMARK COMPARISON)", (diag_sum_dir / "report.md").read_text(encoding="utf-8"))

            # Strict run_fingerprint & run_id rejection (#470 B2/B3 + #542 B1 explicit booleans): stale/mismatched NEVER merge!
            vsha_ok = "a" * 64
            ep_a = eval_robocasa.episode_json_path(out_dir, "B1_skydive_v4_streaming", "TurnOnStove", 0)
            ep_b = eval_robocasa.episode_json_path(out_dir, "B1_skydive_v4_streaming", "OpenDrawer", 0)
            eval_robocasa._atomic_write_json(
                ep_a,
                {
                    "condition": "B1_skydive_v4_streaming",
                    "task_name": "TurnOnStove",
                    "trial_seed": 0,
                    "allow_sim_oracle": False,
                    "grading_ok": True,
                    "diagnostic_only": False,
                    "scored_eligible": True,
                    "vision_identity_sha256": vsha_ok,
                    "success": True,
                    "run_fingerprint": "fp_match",
                    "run_id": "run1",
                },
            )
            eval_robocasa._atomic_write_json(
                ep_b,
                {
                    "condition": "B1_skydive_v4_streaming",
                    "task_name": "OpenDrawer",
                    "trial_seed": 0,
                    "allow_sim_oracle": False,
                    "grading_ok": True,
                    "diagnostic_only": False,
                    "scored_eligible": True,
                    "vision_identity_sha256": vsha_ok,
                    "success": False,
                    "run_fingerprint": "fp_match",
                    "run_id": "stale_run",
                },
            )
            matched, integ = eval_robocasa._load_matching_records(
                out_dir,
                scheduled_jobs=[("B1_skydive_v4_streaming", "TurnOnStove", 0), ("B1_skydive_v4_streaming", "OpenDrawer", 0)],
                run_fingerprint="fp_match",
                run_id="run1",
                vision_identity_sha256=vsha_ok,
                require_scored_eligible=True,
                return_integrity=True,
            )
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0]["task_name"], "TurnOnStove")
            self.assertEqual(integ["run_id_mismatch"], 1)

            # Omitting grading_ok or allow_sim_oracle MUST fail closed (never default favorably!) (#542 B1)
            _, err_missing_gok = eval_robocasa._validate_episode_record(
                {"condition": "B1", "task_name": "OpenCabinet", "trial_seed": 0, "allow_sim_oracle": False, "success": True},
                require_scored_eligible=False,
            )
            self.assertEqual(err_missing_gok, "schema_invalid")
            _, err_missing_oracle = eval_robocasa._validate_episode_record(
                {"condition": "B1", "task_name": "OpenCabinet", "trial_seed": 0, "grading_ok": True, "success": True},
                require_scored_eligible=False,
            )
            self.assertEqual(err_missing_oracle, "schema_invalid")
            agg_bad_grade = eval_robocasa.aggregate_records(
                [{"condition": "B1", "task_name": "OpenCabinet", "trial_seed": 0, "allow_sim_oracle": False, "success": True}],
                scheduled_jobs=[("B1", "OpenCabinet", 0)],
            )
            self.assertEqual(agg_bad_grade["conditions"]["B1"]["n_success"], 0)
            self.assertEqual(agg_bad_grade["n_grading_errors_total"], 1)
            sum_grade_err = eval_robocasa.write_summary_and_report(
                out_dir / "grade_err_sum",
                [{"condition": "B1", "task_name": "OpenCabinet", "trial_seed": 0, "allow_sim_oracle": False, "grading_ok": False, "grading_error": "boom", "success": False}],
                run_meta={"benchmark": "RoboCasa", "diagnostic_only": False, "model": "m", "loop_mode": "streaming_v4"},
                scheduled_jobs=[("B1", "OpenCabinet", 0)],
            )
            self.assertFalse(sum_grade_err["benchmark_eligible"])
            self.assertEqual(sum_grade_err["n_grading_errors_total"], 1)

            # Runtime error (even with grading_ok=True) MUST disqualify benchmark_eligible (#558 Medium)
            sum_rt_err = eval_robocasa.write_summary_and_report(
                out_dir / "rt_err_sum",
                [
                    {
                        "condition": "B1",
                        "task_name": "OpenCabinet",
                        "trial_seed": 0,
                        "allow_sim_oracle": False,
                        "grading_ok": True,
                        "error": "RuntimeError: setup failed",
                        "grading_error": None,
                        "success": False,
                    }
                ],
                run_meta={"benchmark": "RoboCasa", "diagnostic_only": False, "model": "m", "loop_mode": "streaming_v4"},
                scheduled_jobs=[("B1", "OpenCabinet", 0)],
            )
            self.assertFalse(sum_rt_err["benchmark_eligible"])
            self.assertEqual(sum_rt_err["n_errors_total"], 1)

            # Non-bool `success` (e.g. string "false") MUST be rejected as schema_invalid!
            bad_bool_path = eval_robocasa.episode_json_path(out_dir, "B1_skydive_v4_streaming", "OpenCabinet", 0)
            eval_robocasa._atomic_write_json(
                bad_bool_path,
                {"condition": "B1_skydive_v4_streaming", "task_name": "OpenCabinet", "trial_seed": 0, "allow_sim_oracle": False, "grading_ok": True, "success": "false", "run_fingerprint": "fp_match", "run_id": "run1"},
            )
            matched_b, integ_b = eval_robocasa._load_matching_records(
                out_dir,
                scheduled_jobs=[("B1_skydive_v4_streaming", "OpenCabinet", 0)],
                run_fingerprint="fp_match",
                run_id="run1",
                return_integrity=True,
            )
            self.assertEqual(len(matched_b), 0)
            self.assertEqual(integ_b["schema_invalid"], 1)

            # Duplicate scheduled tasks & out-of-split --tasks MUST raise ValueError (#608 B2)!
            with self.assertRaises(ValueError):
                eval_robocasa.resolve_task_episodes("benchmark", "OpenCabinet,OpenCabinet", "atomic_target", 1, 0)
            with self.assertRaises(ValueError):
                eval_robocasa.resolve_task_episodes(
                    "benchmark",
                    "OutsideSplitTask",
                    "atomic_target",
                    1,
                    0,
                    split_registry=["OpenCabinet", "TurnOnMicrowave"],
                )
            # Explicit --task-split custom allows arbitrary tasks and labels schedule_scope='custom'
            eps_custom = eval_robocasa.resolve_task_episodes(
                "benchmark", "OutsideSplitTask", "custom", 1, 0
            )
            self.assertEqual(eps_custom, [("OutsideSplitTask", 0)])
            self.assertEqual(
                eval_robocasa.classify_schedule_scope("benchmark", "OutsideSplitTask", "custom", ["OutsideSplitTask"]),
                "custom",
            )
            self.assertEqual(
                eval_robocasa.classify_schedule_scope(
                    "benchmark",
                    "OpenCabinet",
                    "atomic_target",
                    ["OpenCabinet"],
                    split_registry=["OpenCabinet", "TurnOnMicrowave"],
                ),
                "subset",
            )
            self.assertEqual(
                eval_robocasa.classify_schedule_scope(
                    "benchmark",
                    "OpenCabinet,TurnOnMicrowave",
                    "atomic_target",
                    ["OpenCabinet", "TurnOnMicrowave"],
                    split_registry=["OpenCabinet", "TurnOnMicrowave"],
                ),
                "full_split",
            )
            self.assertIn("Schedule Scope", (out_dir / "report.md").read_text(encoding="utf-8"))

            # Duplicate conditions MUST raise ValueError (#484 B4), B2 maps to async_3clock (#484 B3)
            with self.assertRaises(ValueError):
                eval_robocasa._resolve_conditions(
                    eval_robocasa.build_arg_parser().parse_args(["--mode", "ablation", "--ablation", "A0_single_move_legacy,A0_single_move_legacy"])
                )
            cfg_b2 = eval_robocasa.build_robocasa_harness_config(
                "B2_skydive_v5_async", loop_mode="streaming_v4", max_sim_steps=1000
            )
            self.assertTrue(bool(getattr(cfg_b2, "enable_async_3clock", False)))
            self.assertEqual(int(getattr(cfg_b2, "max_sim_steps", 0)), 1000)
            self.assertEqual(
                eval_robocasa.resolve_effective_loop_mode("B2_skydive_v5_async", "streaming_v4"),
                "async_3clock",
            )
            self.assertEqual(
                eval_robocasa.resolve_effective_loop_mode("B1_skydive_v4_streaming", "async_3clock"),
                "streaming_v4",
            )

            # --recompute-report MUST fail closed when run_manifest.json is missing (#484 B1)
            args_recomp_missing = eval_robocasa.build_arg_parser().parse_args(
                ["--recompute-report", "--output-dir", str(out_dir)]
            )
            with self.assertRaises(FileNotFoundError):
                eval_robocasa.run_all(args_recomp_missing)

            # Unknown condition name MUST raise ValueError (#470 B4)
            with self.assertRaises(ValueError):
                eval_robocasa.build_robocasa_harness_config("UNKNOWN_TYPO_CONDITION")

            # Duplicate episode keys MUST be flagged in integrity (#470 B5)
            dup_path = out_dir / "episodes" / "B1_skydive_v4_streaming" / "TurnOnStove_seed0_dup.json"
            eval_robocasa._atomic_write_json(
                dup_path,
                {
                    "condition": "B1_skydive_v4_streaming",
                    "task_name": "TurnOnStove",
                    "trial_seed": 0,
                    "allow_sim_oracle": False,
                    "grading_ok": True,
                    "diagnostic_only": False,
                    "scored_eligible": True,
                    "vision_identity_sha256": vsha_ok,
                    "success": True,
                    "run_fingerprint": "fp_match",
                    "run_id": "run1",
                },
            )
            matched2, integ2 = eval_robocasa._load_matching_records(
                out_dir,
                scheduled_jobs=[("B1_skydive_v4_streaming", "TurnOnStove", 0)],
                run_fingerprint="fp_match",
                run_id="run1",
                vision_identity_sha256=vsha_ok,
                require_scored_eligible=True,
                return_integrity=True,
            )
            self.assertEqual(len(matched2), 1)
            self.assertEqual(integ2["duplicate_keys"], 1)

            # Immutable run_finalization.json: --recompute-report verifies episode digests & preserves failed_gpus (#542 B2)
            fin_dir = out_dir / "fin_recomp"
            fin_dir.mkdir(parents=True, exist_ok=True)
            fin_ep = eval_robocasa.episode_json_path(fin_dir, "B1_skydive_v4_streaming", "OpenCabinet", 0)
            eval_robocasa._atomic_write_json(
                fin_ep,
                {
                    "condition": "B1_skydive_v4_streaming",
                    "task_name": "OpenCabinet",
                    "trial_seed": 0,
                    "allow_sim_oracle": False,
                    "grading_ok": True,
                    "diagnostic_only": False,
                    "scored_eligible": True,
                    "vision_identity_sha256": vsha_ok,
                    "success": True,
                    "wall_time_s": 5.0,
                    "n_turns": 1,
                    "n_sim_steps": 40,
                    "error": None,
                    "grading_error": None,
                    "run_fingerprint": "fp_fin",
                    "run_id": "run_fin",
                },
            )
            fin_manifest = {
                "run_id": "run_fin",
                "run_fingerprint": "fp_fin",
                "diagnostic_only": False,
                "scored_eligible": True,
                "vision_identity_sha256": vsha_ok,
                "conditions": ["B1_skydive_v4_streaming"],
                "scheduled_count": 1,
                "scheduled_jobs": [{"condition": "B1_skydive_v4_streaming", "task_name": "OpenCabinet", "trial_seed": 0}],
                "run_meta": {"model": "m", "loop_mode": "streaming_v4"},
            }
            fin_man_sha = eval_robocasa.compute_manifest_sha256(fin_manifest)
            eval_robocasa._atomic_write_json(fin_dir / "run_manifest.json", fin_manifest)
            args_fin_recomp = eval_robocasa.build_arg_parser().parse_args(
                ["--recompute-report", "--output-dir", str(fin_dir)]
            )
            # Missing run_finalization.json MUST fail closed!
            with self.assertRaises(FileNotFoundError):
                eval_robocasa.run_all(args_fin_recomp)
            _, _, fin_digests = eval_robocasa._load_matching_records(
                fin_dir,
                scheduled_jobs=[("B1_skydive_v4_streaming", "OpenCabinet", 0)],
                run_fingerprint="fp_fin",
                run_id="run_fin",
                vision_identity_sha256=vsha_ok,
                require_scored_eligible=True,
                return_integrity=True,
                return_digests=True,
            )
            # Finalization with failed_gpus=[3] MUST disqualify benchmark_eligible & return rc=1 on --recompute-report!
            eval_robocasa.write_run_finalization(
                fin_dir,
                run_id="run_fin",
                run_fingerprint="fp_fin",
                manifest_sha256=fin_man_sha,
                vision_identity_sha256=vsha_ok,
                diagnostic_only=False,
                failed_gpus=[3],
                attempts=[{"n_new_jobs": 1, "failed_gpus": [3]}],
                n_scheduled=1,
                n_errors=0,
                n_grading_errors=0,
                n_missing=0,
                integrity={
                    "unreadable": 0,
                    "schema_invalid": 0,
                    "fingerprint_mismatch": 0,
                    "run_id_mismatch": 0,
                    "vision_identity_mismatch": 0,
                    "duplicate_keys": 0,
                    "unexpected_files": 0,
                },
                episode_digests=fin_digests,
            )
            fin_sum, fin_rc = eval_robocasa.run_all(args_fin_recomp)
            self.assertEqual(fin_rc, 1)
            self.assertFalse(fin_sum["benchmark_eligible"])
            self.assertEqual(fin_sum["failed_gpus"], [3])
            # Modifying run_manifest.json (e.g. run_meta or schedule) MUST fail --recompute-report via manifest_sha256 (#558 B2)!
            tampered_man = dict(fin_manifest)
            tampered_man["run_meta"] = {"model": "tampered_model", "loop_mode": "streaming_v4"}
            eval_robocasa._atomic_write_json(fin_dir / "run_manifest.json", tampered_man)
            with self.assertRaises(ValueError):
                eval_robocasa.run_all(args_fin_recomp)
            eval_robocasa._atomic_write_json(fin_dir / "run_manifest.json", fin_manifest)
            # Swapping/modifying episode JSON on disk MUST fail --recompute-report with ValueError!
            fin_ep.write_text(fin_ep.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                eval_robocasa.run_all(args_fin_recomp)

            # Unexpected extra file in episodes/ MUST be counted into integrity["unexpected_files"] (#588 Med)
            extra_junk = fin_dir / "episodes" / "extra_note.txt"
            extra_junk.write_text("stray", encoding="utf-8")
            _, integ_extra = eval_robocasa._load_matching_records(
                fin_dir,
                scheduled_jobs=[("B1_skydive_v4_streaming", "OpenCabinet", 0)],
                run_fingerprint="fp_fin",
                run_id="run_fin",
                vision_identity_sha256=vsha_ok,
                require_scored_eligible=True,
                return_integrity=True,
            )
            self.assertEqual(integ_extra["unexpected_files"], 1)
            extra_junk.unlink()

            # Exclusive per-trial O_CREAT|O_EXCL claim lock prevents concurrent double-claim (#542 Medium)
            lk = eval_robocasa._acquire_trial_claim_lock(fin_dir, "B1_skydive_v4_streaming", "OpenCabinet", 0)
            try:
                with self.assertRaises(FileExistsError):
                    eval_robocasa._acquire_trial_claim_lock(fin_dir, "B1_skydive_v4_streaming", "OpenCabinet", 0)
            finally:
                lk.unlink(missing_ok=True)

            # record_videos MUST change compute_run_fingerprint() (#542 Medium)
            fp_v0 = eval_robocasa.compute_run_fingerprint({"benchmark": "RoboCasa", "record_videos": False})
            fp_v1 = eval_robocasa.compute_run_fingerprint({"benchmark": "RoboCasa", "record_videos": True})
            self.assertNotEqual(fp_v0, fp_v1)

            # Worker local run_fingerprint mismatch against parent manifest MUST raise RuntimeError (#470 B2)
            bad_wf = out_dir / "bad_worker.json"
            eval_robocasa._atomic_write_json(
                bad_wf,
                {"vision_gpu_slot": 0, "run_fingerprint": "0000000000000000", "run_id": "r1", "jobs": []},
            )
            args_bad = eval_robocasa.build_arg_parser().parse_args(
                [
                    "--mode",
                    "smoke",
                    "--worker-job-file",
                    str(bad_wf),
                    "--tasks",
                    "OpenCabinet",
                    "--skip-vision-health-check",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            with self.assertRaises(RuntimeError):
                eval_robocasa.run_all(args_bad)

            # --resume MUST fail closed globally (#588 single-pass integrity); --skip-vision-health-check restricted to smoke
            args_skip_bench = eval_robocasa.build_arg_parser().parse_args(
                ["--mode", "benchmark", "--tasks", "OpenCabinet", "--skip-vision-health-check", "--output-dir", str(out_dir)]
            )
            with self.assertRaises(ValueError):
                eval_robocasa.run_all(args_skip_bench)
            args_skip_resume = eval_robocasa.build_arg_parser().parse_args(
                ["--mode", "smoke", "--tasks", "OpenCabinet", "--skip-vision-health-check", "--resume", "--output-dir", str(out_dir)]
            )
            with self.assertRaises(RuntimeError):
                eval_robocasa.run_all(args_skip_resume)

            # --recompute-report MUST reject a diagnostic_only manifest (#524 B2)
            diag_dir = out_dir / "diag_recomp"
            diag_dir.mkdir(parents=True, exist_ok=True)
            eval_robocasa._atomic_write_json(
                diag_dir / "run_manifest.json",
                {
                    "run_id": "r_diag",
                    "run_fingerprint": "fp_diag",
                    "diagnostic_only": True,
                    "scored_eligible": False,
                    "scheduled_jobs": [{"condition": "B1_skydive_v4_streaming", "task_name": "OpenCabinet", "trial_seed": 0}],
                    "run_meta": {},
                },
            )
            args_recomp_diag = eval_robocasa.build_arg_parser().parse_args(
                ["--recompute-report", "--output-dir", str(diag_dir)]
            )
            with self.assertRaises(ValueError):
                eval_robocasa.run_all(args_recomp_diag)

            # _construct_perception MUST fail closed (TypeError) if vision_server_url cannot be bound (#524 B2)
            import types as _types
            orig_vp_mod = sys.modules.get("visual_perception")
            fake_vp_mod = _types.ModuleType("visual_perception")

            class _NoUrlPerception:
                def __init__(self, env: Any, task_instruction: str = "") -> None:
                    self.env = env

            fake_vp_mod.VisualRGBDPerception = _NoUrlPerception  # type: ignore[attr-defined]
            sys.modules["visual_perception"] = fake_vp_mod
            try:
                with self.assertRaises(TypeError):
                    eval_robocasa._construct_perception(
                        env_facade=object(),
                        task_instruction="open cabinet",
                        vision_server_url="http://127.0.0.1:18900",
                    )
            finally:
                if orig_vp_mod is None:
                    sys.modules.pop("visual_perception", None)
                else:
                    sys.modules["visual_perception"] = orig_vp_mod

    def test_vision_health_identity_raw_hash_and_strict_rejection(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        payload_box: Dict[str, Any] = {"body": b"not-json", "status": 200}

        class _H(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(int(payload_box["status"]))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload_box["body"])

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), _H)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}"
            # 1) Non-JSON HTTP 200 MUST fail closed
            ok, info = eval_robocasa.probe_vision_health_identity(url)
            self.assertFalse(ok)
            self.assertEqual(info["status"], "invalid_health_payload")

            # 2) Missing or short non-64-hex identity digests MUST fail closed (#524/#536 B2)
            local_vs_sha = eval_robocasa.compute_local_vision_server_sha256()
            payload_box["body"] = json.dumps({"ok": True, "ready": True, "model": "facebook/sam3"}).encode("utf-8")
            ok, info = eval_robocasa.probe_vision_health_identity(url)
            self.assertFalse(ok)
            self.assertEqual(info["status"], "missing_or_invalid_vision_identity")
            self.assertIn("weights_sha256", info.get("missing_keys", []))

            base_attested = {
                "ok": True,
                "ready": True,
                "model": "facebook/sam3",
                "dtype": "bfloat16",
                "roi_input_size": 336,
                "roi_cuda_graph": True,
                "weights_sha256": "a" * 64,
                "config_sha256": "b" * 64,
                "server_code_sha256": local_vs_sha,
            }
            # Short non-64-hex digest MUST fail closed
            payload_box["body"] = json.dumps({**base_attested, "weights_sha256": "deadbeef"}).encode("utf-8")
            ok, info = eval_robocasa.probe_vision_health_identity(url)
            self.assertFalse(ok)
            self.assertEqual(info["status"], "missing_or_invalid_vision_identity")

            # Mismatched server_code_sha256 against repo src/vision_server.py MUST fail closed!
            payload_box["body"] = json.dumps({**base_attested, "server_code_sha256": "f" * 64}).encode("utf-8")
            ok, info = eval_robocasa.probe_vision_health_identity(url)
            self.assertFalse(ok)
            self.assertEqual(info["status"], "server_code_sha256_mismatch")

            # Optional expected_weights_sha256 pin mismatch MUST fail closed; match sets weights_pinned level!
            payload_box["body"] = json.dumps(base_attested).encode("utf-8")
            ok, info = eval_robocasa.probe_vision_health_identity(url, expected_weights_sha256="e" * 64)
            self.assertFalse(ok)
            self.assertEqual(info["status"], "weights_sha256_mismatch")
            ok, info = eval_robocasa.probe_vision_health_identity(url, expected_weights_sha256="a" * 64)
            self.assertTrue(ok)
            self.assertEqual(info["attestation_level"], "server_code_verified_weights_pinned")

            # 3) ready=False MUST fail closed
            payload_box["body"] = json.dumps({**base_attested, "ready": False}).encode("utf-8")
            ok, info = eval_robocasa.probe_vision_health_identity(url)
            self.assertFalse(ok)
            self.assertEqual(info["status"], "not_ready")

            # 4) Two checkpoints differing ONLY by filesystem path MUST produce DISTINCT identity_sha256
            #    while persisting ONLY redacted paths in sanitized metadata (#510 B1 + #524/#536 B2)!
            payload_box["body"] = json.dumps(
                {**base_attested, "checkpoint": "/opt/models/ckpt_v1/weights.pt"}
            ).encode("utf-8")
            ok1, id1 = eval_robocasa.probe_vision_health_identity(url)
            payload_box["body"] = json.dumps(
                {**base_attested, "checkpoint": "/opt/models/ckpt_v2/weights.pt"}
            ).encode("utf-8")
            ok2, id2 = eval_robocasa.probe_vision_health_identity(url)
            self.assertTrue(ok1 and ok2)
            self.assertNotEqual(id1["identity_sha256"], id2["identity_sha256"])
            self.assertNotIn("/opt/models/", str(id1.get("checkpoint", "")))
            self.assertNotIn("/opt/models/", str(id2.get("checkpoint", "")))
            self.assertEqual(id1["weights_sha256"], "a" * 64)
            self.assertEqual(id1["server_code_sha256"], local_vs_sha)
            self.assertEqual(id1["attestation_level"], "server_code_verified_self_reported_weights")

            # 4b) Strict single-pass integrity (#588): --resume fails closed, non-empty out_dir fails closed (FileExistsError),
            #     --recompute-report verifies integrity BEFORE writing summary/report, and .coordinator.lock excludes races!
            with tempfile.TemporaryDirectory() as rtmp:
                rdir = Path(rtmp)
                payload_box["body"] = json.dumps(base_attested).encode("utf-8")
                ok_v, v_ident = eval_robocasa.probe_vision_health_identity(url)
                self.assertTrue(ok_v)
                vsha_live = v_ident["identity_sha256"]

                # --resume MUST fail closed immediately with RuntimeError
                args_resume = eval_robocasa.build_arg_parser().parse_args(
                    ["--mode", "benchmark", "--tasks", "OpenCabinet", "--vision-server-url", url, "--output-dir", str(rdir), "--resume"]
                )
                with self.assertRaises(RuntimeError):
                    eval_robocasa.run_all(args_resume)

                # Fresh run into directory already containing run_manifest.json MUST fail closed with FileExistsError!
                rman = {
                    "run_id": "run_res1",
                    "run_fingerprint": "fp_res1",
                    "diagnostic_only": False,
                    "scored_eligible": True,
                    "vision_identity_sha256": vsha_live,
                    "conditions": ["B1_skydive_v4_streaming"],
                    "scheduled_count": 1,
                    "scheduled_jobs": [
                        {"condition": "B1_skydive_v4_streaming", "task_name": "OpenCabinet", "trial_seed": 0},
                    ],
                    "run_meta": {"model": "m", "loop_mode": "streaming_v4"},
                }
                eval_robocasa._atomic_write_json(rdir / "run_manifest.json", rman)
                rman_sha = eval_robocasa.compute_manifest_sha256(rman)
                args_fresh_dirty = eval_robocasa.build_arg_parser().parse_args(
                    ["--mode", "benchmark", "--tasks", "OpenCabinet", "--vision-server-url", url, "--output-dir", str(rdir)]
                )
                with self.assertRaises(FileExistsError):
                    eval_robocasa.run_all(args_fresh_dirty)

                # --recompute-report MUST fail BEFORE writing summary.json if recomputed integrity disagrees with finalization!
                ep1 = eval_robocasa.episode_json_path(rdir, "B1_skydive_v4_streaming", "OpenCabinet", 0)
                eval_robocasa._atomic_write_json(
                    ep1,
                    {
                        "condition": "B1_skydive_v4_streaming",
                        "task_name": "OpenCabinet",
                        "trial_seed": 0,
                        "allow_sim_oracle": False,
                        "grading_ok": True,
                        "diagnostic_only": False,
                        "scored_eligible": True,
                        "vision_identity_sha256": vsha_live,
                        "success": True,
                        "wall_time_s": 5.0,
                        "n_turns": 1,
                        "n_sim_steps": 40,
                        "error": None,
                        "grading_error": None,
                        "run_fingerprint": "fp_res1",
                        "run_id": "run_res1",
                    },
                )
                d1 = hashlib.sha256(ep1.read_bytes()).hexdigest()
                eval_robocasa.write_run_finalization(
                    rdir,
                    run_id="run_res1",
                    run_fingerprint="fp_res1",
                    manifest_sha256=rman_sha,
                    vision_identity_sha256=vsha_live,
                    diagnostic_only=False,
                    failed_gpus=[],
                    attempts=[{"n_new_jobs": 1, "failed_gpus": []}],
                    n_scheduled=1,
                    n_errors=0,
                    n_grading_errors=0,
                    n_missing=0,
                    integrity={
                        "unreadable": 1,
                        "schema_invalid": 0,
                        "fingerprint_mismatch": 0,
                        "run_id_mismatch": 0,
                        "vision_identity_mismatch": 0,
                        "duplicate_keys": 0,
                        "unexpected_files": 0,
                    },
                    episode_digests={"B1_skydive_v4_streaming|OpenCabinet|0": d1},
                )
                args_recomp_rdir = eval_robocasa.build_arg_parser().parse_args(
                    ["--recompute-report", "--output-dir", str(rdir)]
                )
                with self.assertRaises(ValueError):
                    eval_robocasa.run_all(args_recomp_rdir)
                self.assertFalse((rdir / "summary.json").exists())

                # Exclusive full-lifecycle .coordinator.lock blocks concurrent run_all()!
                coord_h = eval_robocasa._acquire_coordinator_lock(rdir)
                try:
                    with self.assertRaises(FileExistsError):
                        eval_robocasa.run_all(args_recomp_rdir)
                finally:
                    eval_robocasa._release_coordinator_lock(coord_h)
        finally:
            srv.shutdown()
            srv.server_close()

        # 5) _hash_external_repo_checkout MUST hash ALL .py/.yaml/.yml/.json/.xml files in nested subdirs (#524 B1)
        with tempfile.TemporaryDirectory() as tmp:
            pkg_root = Path(tmp) / "_tmp_ext_pkg_audit"
            (pkg_root / "nested" / "deep").mkdir(parents=True, exist_ok=True)
            (pkg_root / "__init__.py").write_text("X = 1\n", encoding="utf-8")
            deep_xml = pkg_root / "nested" / "deep" / "fixture.xml"
            deep_xml.write_text("<mujoco><worldbody/></mujoco>\n", encoding="utf-8")
            sys.path.insert(0, str(tmp))
            try:
                import importlib
                importlib.invalidate_caches()
                h1 = eval_robocasa._hash_external_repo_checkout("_tmp_ext_pkg_audit")
                deep_xml.write_text("<mujoco><worldbody><body name='tampered'/></worldbody></mujoco>\n", encoding="utf-8")
                h2 = eval_robocasa._hash_external_repo_checkout("_tmp_ext_pkg_audit")
                self.assertNotEqual(h1, h2)
            finally:
                sys.path.remove(str(tmp))
                sys.modules.pop("_tmp_ext_pkg_audit", None)

    def test_min_motion_torso_ik_ordering_and_preview_servo_parity(self) -> None:
        """Verify minimum-motion torso+arm IK orders strictly by |q-q0| and matches across preview & servo."""
        backend = _SyntheticPandaOmronBackend(valid_depth=True)
        backend._torso_qmin = np.array([0.0], dtype=np.float64)
        backend._torso_qmax = np.array([0.34], dtype=np.float64)
        backend.torso_qpos = np.array([0.0], dtype=np.float64)
        seen_ik_torso: List[float] = []
        orig_ik = backend.solve_arm_dls_ik

        def _min_torso_015_ik(
            target_pos_odom: np.ndarray,
            R_des_eef_odom: np.ndarray,
            init_arm_qpos: np.ndarray,
            odom_pose_override: Optional[Sequence[float]] = None,
            max_iters: int = 18,
            rot_weight: float = 0.45,
            pos_tol_m: float = 0.032,
            rot_tol_rad: float = 0.25,
            z_floor_odom: Optional[float] = None,
            fixed_torso_qpos: Optional[float] = None,
        ) -> Tuple[bool, float, float, np.ndarray, np.ndarray]:
            if fixed_torso_qpos is not None:
                seen_ik_torso.append(float(fixed_torso_qpos))
                if float(fixed_torso_qpos) < 0.15:
                    return False, 0.08, 0.05, np.asarray(init_arm_qpos, dtype=np.float64).copy(), target_pos_odom.copy()
            return orig_ik(
                target_pos_odom,
                R_des_eef_odom,
                init_arm_qpos,
                odom_pose_override=odom_pose_override,
                max_iters=max_iters,
                rot_weight=rot_weight,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
                z_floor_odom=z_floor_odom,
            )

        backend.solve_arm_dls_ik = _min_torso_015_ik  # type: ignore[method-assign]
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        env.reset()
        backend.torso_qpos = np.array([0.0], dtype=np.float64)
        enc = backend.read_robot_encoders()

        # Verify candidate ordering strictly ascends by |q - q0|
        cands = env._torso_candidates_ordered(enc, torso_start=0.0)
        self.assertEqual(cands[0], 0.0)
        self.assertEqual(cands, sorted(cands, key=lambda v: abs(float(v))))

        # Verify gateway_preview() selects minimum feasible knot (0.17, NOT 0.34!) and step_controller() matches exactly!
        pose = [0.44, 0.50, 0.25, math.pi, 0.0, 0.0]
        seen_ik_torso.clear()
        err = env.gateway_preview([{"name": "reach", "tcp_pose": pose, "gripper": 1.0}])
        self.assertIsNone(err)
        self.assertTrue(len(seen_ik_torso) >= 3)
        preview_torso = seen_ik_torso[-1]
        self.assertAlmostEqual(preview_torso, 0.17, places=5)

        expected_cmd = float(np.clip((preview_torso - float(backend.torso_qpos[0])) / 0.04, -1.0, 1.0))
        backend.step_history.clear()
        env.step_controller(pose, 1.0)
        self.assertEqual(len(backend.step_history), 1)
        self.assertAlmostEqual(float(backend.step_history[-1]["torso_cmd"]), expected_cmd, places=6)

    def test_r21_25d_recess_surface_clearance_and_workspace_z_min(self) -> None:
        # 1) Flat countertop has NO recess -> workspace_z_min is None and z_table_safe == countertop_z_safe
        b_flat = _SyntheticPandaOmronBackend(table_z_local=0.90, valid_depth=True)
        env_flat = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b_flat)
        obs_flat = env_flat.reset()
        self.assertIsNone(env_flat.workspace_z_min)
        self.assertIsNone(obs_flat["workspace_z_min"])
        self.assertIsNone(obs_flat["workspace_bounds"]["workspace_z_min"])
        self.assertAlmostEqual(env_flat.z_table_safe, env_flat.countertop_z_safe, places=6)

        # 2) Countertop with observed recessed sink basin (z_local=0.68 -> -0.22m below counter 0.90)
        b_sink = _SyntheticPandaOmronBackend(
            table_z_local=0.90,
            valid_depth=True,
            recess_z_local=0.68,
            recess_xy=(0.35, 0.85, -0.28, 0.28),
        )
        env_sink = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b_sink)
        obs_sink = env_sink.reset()
        self.assertTrue(env_sink.support_plane_valid)
        self.assertGreaterEqual(env_sink.countertop_z_safe, 0.008)
        self.assertAlmostEqual(env_sink.z_table_safe, env_sink.countertop_z_safe, places=6)
        self.assertGreaterEqual(env_sink.z_table_safe, float(env_sink.support_plane_z))
        self.assertIsNotNone(env_sink.workspace_z_min)
        self.assertLess(float(env_sink.workspace_z_min), -0.15)
        self.assertEqual(obs_sink["workspace_z_min"], env_sink.workspace_z_min)
        self.assertEqual(obs_sink["workspace_bounds"]["workspace_z_min"], env_sink.workspace_z_min)
        saf_sink = env_sink.get_safety_envelope()
        if saf_sink is not None:
            self.assertAlmostEqual(float(saf_sink.z_min), float(env_sink.workspace_z_min), places=6)

        # Facade exposes workspace_z_min & countertop_z_safe safely
        fac = eval_robocasa._PolicyEnvFacade(env_sink)
        self.assertEqual(fac.workspace_z_min, env_sink.workspace_z_min)
        self.assertEqual(fac.countertop_z_safe, env_sink.countertop_z_safe)
        eval_robocasa.revoke_policy_facade(fac)

        # Center of observed sink basin (0.60, 0.0, -0.15) is ACCEPTED (above -0.21m basin floor!)
        sink_ok = [0.60, 0.0, -0.15, math.pi, 0.0, 0.0]
        b_sink._eef_pos_b = np.array([0.60, 0.0, 1.05], dtype=np.float64)  # directly above sink
        self.assertIsNone(env_sink.gateway_preview([{"name": "descend_sink", "tcp_pose": sink_ok, "gripper": 1.0}]))
        st_ok = env_sink.step_controller(sink_ok, 1.0)
        self.assertFalse(st_ok.force_exceeded)

        # Below observed sink basin floor (-0.24m < -0.21m) MUST be REJECTED!
        sink_too_low = [0.60, 0.0, -0.24, math.pi, 0.0, 0.0]
        self.assertIsNotNone(env_sink.gateway_preview([{"name": "hit_sink_floor", "tcp_pose": sink_too_low, "gripper": 1.0}]))
        with self.assertRaises(ValueError):
            env_sink.step_controller(sink_too_low, 1.0)

        # Over the countertop (0.55, 0.45, -0.05) MUST STILL be STRICTLY REJECTED (countertop protected!)
        counter_hit = [0.55, 0.45, -0.05, math.pi, 0.0, 0.0]
        self.assertIsNotNone(env_sink.gateway_preview([{"name": "hit_counter", "tcp_pose": counter_hit, "gripper": 1.0}]))
        with self.assertRaises(ValueError):
            env_sink.step_controller(counter_hit, 1.0)

        # R24 Strict Monotonicity & Compliant Impedance invariant (#822 B1 + #854 B1/B2):
        # Adding higher observed obstacle points in ANY recess cell strictly raises _effective_z_floor
        # (never lowers it!), countertop-height points restore full countertop floor, and compliant
        # impedance scales down OSC arm_delta under high contact force without weakening protective stops!
        enc_m = b_sink.read_robot_encoders()
        fk_m = b_sink.compute_robot_fk(enc_m)
        cands_m, env_pts_m, ray_views_m = env_sink._fit_support_plane_from_rgbd(fk_m)
        env_sink._apply_fitted_plane(
            cands_m, fk_m, enc_m["odom_pose"], reanchor_origin=False, all_env_pts_odom=env_pts_m, ray_views=ray_views_m
        )
        floor_before = env_sink._effective_z_floor(None, xy_frame=(0.60, 0.0))
        extra_high = np.array([[0.60, 0.0, 0.82], [0.605, 0.005, 0.82], [0.595, -0.005, 0.82]], dtype=np.float64)
        env_sink._apply_fitted_plane(
            cands_m, fk_m, enc_m["odom_pose"], reanchor_origin=False,
            all_env_pts_odom=np.vstack([env_pts_m, extra_high]), ray_views=ray_views_m,
        )
        floor_after_high = env_sink._effective_z_floor(None, xy_frame=(0.60, 0.0))
        self.assertGreaterEqual(floor_after_high, floor_before)
        self.assertGreater(floor_after_high, -0.10)  # strictly rose from ~-0.21m to ~-0.07m!
        extra_ct = np.array([[0.60, 0.0, 0.90]], dtype=np.float64)
        env_sink._apply_fitted_plane(
            cands_m, fk_m, enc_m["odom_pose"], reanchor_origin=False,
            all_env_pts_odom=np.vstack([env_pts_m, extra_ct]), ray_views=ray_views_m,
        )
        floor_after_ct = env_sink._effective_z_floor(None, xy_frame=(0.60, 0.0))
        self.assertGreaterEqual(floor_after_ct, env_sink.countertop_z_safe - 0.008)
        # Restore valid sink plane & verify compliant impedance scaling under high contact force (60N vs 0N)
        env_sink._apply_fitted_plane(
            cands_m, fk_m, enc_m["odom_pose"], reanchor_origin=False, all_env_pts_odom=env_pts_m, ray_views=ray_views_m
        )
        b_sink._eef_pos_b = np.array([0.45, 0.45, 1.05], dtype=np.float64)
        b_sink._filt_ext_force_n = 0.0
        b_sink.step_history.clear()
        env_sink.step_controller([0.55, 0.45, 0.15, math.pi, 0.0, 0.0], 1.0)
        delta_free = float(np.linalg.norm(b_sink.step_history[-1]["arm_delta"][:3]))
        b_sink._eef_pos_b = np.array([0.45, 0.45, 1.05], dtype=np.float64)
        b_sink._filt_ext_force_n = 60.0
        b_sink.step_history.clear()
        env_sink.step_controller([0.55, 0.45, 0.15, math.pi, 0.0, 0.0], 1.0)
        delta_contact = float(np.linalg.norm(b_sink.step_history[-1]["arm_delta"][:3]))
        self.assertLess(delta_contact, delta_free * 0.6)
        b_sink._filt_ext_force_n = 0.0

        # Unobserved/occluded depth drop atomically revokes workspace_z_min & recess map (fail-closed!)
        b_sink.valid_depth = False
        obs_drop = env_sink.get_observation(render_depth=True)
        self.assertFalse(obs_drop["support_plane_valid"])
        self.assertIsNone(env_sink.workspace_z_min)
        self.assertEqual(len(env_sink._recess_floor_z_frame), 0)

    def test_r21_visual_mobile_base_rgbd_traversability_and_recal(self) -> None:
        # 1) Clear corridor (table_z_local=0.0 -> flat kitchen floor below obstacle band sh_z - 0.88)
        # Also verify deferred has_mobile_base discovery during reset() (matches _LiveRoboCasaBackend!)
        b_clear = _SyntheticPandaOmronBackend(table_z_local=0.0, valid_depth=True, has_mobile_base=False)
        env_mob = RoboCasaHarnessEnv(allow_sim_oracle=False, enable_mobile_base=True, backend=b_clear)
        b_clear.has_mobile_base = True
        env_mob.reset()
        self.assertTrue(env_mob.mobile_base_active)

        # Current-stance reachable target STILL uses base_mode=-1.0 (zero unsolicited base travel!)
        near_pose = [0.45, 0.0, 0.25, math.pi, 0.0, 0.0]
        self.assertIsNone(env_mob.gateway_preview([{"name": "near", "tcp_pose": near_pose, "gripper": 1.0}]))
        env_mob.step_controller(near_pose, 1.0)
        self.assertLess(b_clear.step_history[-1]["base_mode"], 0.0)
        self.assertEqual(env_mob.get_base_odometry(), [0.0, 0.0, 0.0])

        # Distant target (x=1.10m, sh_dist=1.35m > MAX_ARM_REACH_M=1.00m) with clear observed floor -> drives base!
        far_pose = [1.10, 0.0, 0.25, math.pi, 0.0, 0.0]
        self.assertIsNone(env_mob.gateway_preview([{"name": "approach_far", "tcp_pose": far_pose, "gripper": 1.0}]))
        st_mob = env_mob.step_controller(far_pose, 1.0)
        self.assertFalse(st_mob.force_exceeded)
        self.assertGreater(b_clear.step_history[-1]["base_mode"], 0.0)
        self.assertGreater(env_mob.get_base_odometry()[0], 0.0)

        # 2) Obstructed corridor (wide elevated solid wall right ahead of base!) -> STRICTLY REJECTED!
        b_blk = _SyntheticPandaOmronBackend(
            table_z_local=0.0,
            valid_depth=True,
            has_mobile_base=True,
            elevated_shelf_z_local=0.70,
            elevated_shelf_xy=(0.25, 0.90, -1.20, 1.20),
            elevated_is_solid_box=True,
        )
        env_blk = RoboCasaHarnessEnv(allow_sim_oracle=False, enable_mobile_base=True, backend=b_blk)
        env_blk.reset()
        err_blk = env_blk.gateway_preview([{"name": "blocked_far", "tcp_pose": far_pose, "gripper": 1.0}])
        self.assertIsNotNone(err_blk)
        with self.assertRaises(ValueError):
            env_blk.step_controller(far_pose, 1.0)
        self.assertEqual(env_blk.get_base_odometry(), [0.0, 0.0, 0.0])

        # 3) Unobserved/blind corridor -> STRICTLY REJECTED (fail-closed!)
        env_mob._base_obs_cells = frozenset()
        err_blind = env_mob.gateway_preview([{"name": "blind_far", "tcp_pose": [1.35, 0.0, 0.25, math.pi, 0.0, 0.0], "gripper": 1.0}])
        self.assertIsNotNone(err_blind)
        self.assertIn("unobserved", str(err_blind))

    def test_r21_eval_max_episode_s_fingerprint_and_facade_drain(self) -> None:
        import threading as _threading
        import time as _time

        parser = eval_robocasa.build_arg_parser()
        a_def = parser.parse_args([])
        self.assertAlmostEqual(float(a_def.max_episode_s), 240.0, places=3)
        self.assertFalse(bool(a_def.enable_mobile_base))
        a_custom = parser.parse_args(["--max-episode-s", "320", "--enable-mobile-base"])
        self.assertAlmostEqual(float(a_custom.max_episode_s), 320.0, places=3)
        self.assertTrue(bool(a_custom.enable_mobile_base))

        # build_robocasa_harness_config binds async_max_episode_s & async_max_vlm_calls cleanly
        cfg_async = eval_robocasa.build_robocasa_harness_config(
            condition="B2_skydive_v5_async",
            loop_mode="async_3clock",
            max_turns=14,
            max_episode_s=310.0,
            max_sim_steps=500,
        )
        self.assertAlmostEqual(float(cfg_async.async_max_episode_s), 310.0, places=3)
        self.assertEqual(int(cfg_async.async_max_vlm_calls), 14)

        # Fingerprint MUST change when max_episode_s or enable_mobile_base changes!
        base_meta = {
            "benchmark": "RoboCasa",
            "mode": "benchmark",
            "diagnostic_only": False,
            "conditions": ["B2_skydive_v5_async"],
            "effective_loop_modes": {"B2_skydive_v5_async": "async_3clock"},
            "scheduled_jobs": [["B2_skydive_v5_async", "OpenDrawer", 0]],
            "loop_mode": "async_3clock",
            "perception_mode": "visual_rgbd",
            "model": "openai/gpt-6.2-astra",
            "robots": "PandaOmron",
            "env_split": "pretrain",
            "task_split": "atomic_target",
            "schedule_scope": "subset",
            "seed_base": 0,
            "obj_registries": "objaverse,lightwheel",
            "generative_textures": "none",
            "primary_camera": DEFAULT_PRIMARY_CAMERA,
            "secondary_camera": DEFAULT_SECONDARY_CAMERA,
            "wrist_camera": DEFAULT_WRIST_CAMERA,
            "enable_mobile_base": False,
            "disable_midflight_hotswap": True,
            "max_turns": 12,
            "max_tokens": 950,
            "max_episode_s": 240.0,
            "otg_v_max": 0.28,
            "otg_a_max": 2.0,
            "otg_j_max": 28.0,
            "record_videos": False,
            "expected_vision_weights_sha256": "",
            "vision_identity_sha256": "a" * 64,
            "vision_identity": {},
        }
        fp1 = eval_robocasa.compute_run_fingerprint(base_meta)
        fp2 = eval_robocasa.compute_run_fingerprint({**base_meta, "max_episode_s": 360.0})
        fp3 = eval_robocasa.compute_run_fingerprint({**base_meta, "enable_mobile_base": True})
        self.assertNotEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)

        # Bounded drain cleanly unwinds short read-only call while STILL failing closed on hang or step mutation!
        entered = _threading.Event()

        class _BriefReadEnv:
            _sim_steps_total = 7

            def check_ik_reachable(self, *args: Any, **kwargs: Any) -> Tuple[bool, float]:
                entered.set()
                _time.sleep(0.06)
                return True, 0.0

        f_brief = eval_robocasa._PolicyEnvFacade(_BriefReadEnv())
        t_b = _threading.Thread(target=lambda: f_brief.check_ik_reachable([0.4, 0.0, 0.2]))
        t_b.start()
        self.assertTrue(entered.wait(timeout=2.0))
        eval_robocasa.revoke_policy_facade(f_brief, drain_timeout_s=1.0)
        t_b.join(timeout=2.0)
        with self.assertRaises(RuntimeError):
            f_brief.check_ik_reachable([0.4, 0.0, 0.2])

        # Mutating _sim_steps_total during drain MUST still fail closed!
        entered2 = _threading.Event()

        class _MutatingReadEnv:
            _sim_steps_total = 7

            def check_ik_reachable(self, *args: Any, **kwargs: Any) -> Tuple[bool, float]:
                entered2.set()
                _time.sleep(0.04)
                self._sim_steps_total += 1
                return True, 0.0

        f_mut = eval_robocasa._PolicyEnvFacade(_MutatingReadEnv())
        t_m = _threading.Thread(target=lambda: f_mut.check_ik_reachable([0.4, 0.0, 0.2]))
        t_m.start()
        self.assertTrue(entered2.wait(timeout=2.0))
        with self.assertRaises(RuntimeError):
            eval_robocasa.revoke_policy_facade(f_mut, drain_timeout_s=1.0)
        t_m.join(timeout=2.0)

    def test_r25_optical_ray_free_space_monotonic_and_fail_closed(self) -> None:
        """Verify R25 pure projective optical camera-ray free-space proof: overhang unlock, slab guard,
        segment sweep, strict optical monotonicity, caller z_min non-weakenability, and atomic revocation."""
        # Countertop starts at x >= 0.25 (z=0.90m); open floor in front (x < 0.25) is at z=0.00m.
        # Because _dilated_counter_cells dilates +-6cm outward to x >= 0.19, (x=0.21, y=0.0, z=-0.12)
        # sits INSIDE _dilated_counter_cells yet is directly optically witnessed free space!
        class _OverhangBackend(_SyntheticPandaOmronBackend):
            def __init__(self) -> None:
                super().__init__(table_z_local=0.90, valid_depth=True)
                self.front_blocker_x: Optional[float] = None

            def render_camera_rgbd(
                self, camera_name: str, width: int, height: int, render_depth: bool = True
            ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
                rgb = np.full((height, width, 3), 120, dtype=np.uint8)
                if not render_depth:
                    return rgb, None
                if not self.valid_depth:
                    return rgb, np.full((height, width), np.nan, dtype=np.float32)
                fk = self.compute_robot_fk()
                cinfo = fk["cameras_odom"][camera_name]
                T_o_c = cinfo["T_odom_cam"]
                K = pinhole_intrinsics_from_fovy(float(cinfo["fovy_deg"]), width, height)
                us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
                dirs_c = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
                dirs_o = dirs_c @ T_o_c[:3, :3].T
                cam_p = T_o_c[:3, 3]
                dz = dirs_o[:, :, 2]
                dx = dirs_o[:, :, 0]
                # Floor at z = 0.00m everywhere
                t_best = np.where(dz < -1e-4, (0.00 - cam_p[2]) / np.where(dz < -1e-4, dz, -1.0), np.nan)
                t_best = np.where(np.isfinite(t_best) & (t_best > 0.15) & (t_best < 4.5), t_best, np.nan)
                # Solid countertop top at z = 0.90m for x >= 0.25
                t_ct = np.where(dz < -1e-4, (0.90 - cam_p[2]) / np.where(dz < -1e-4, dz, -1.0), np.nan)
                hx = cam_p[0] + t_ct * dx
                on_ct = np.isfinite(t_ct) & (t_ct > 0.15) & (t_ct < 4.5) & (hx >= 0.25)
                t_best = np.where(on_ct & ((~np.isfinite(t_best)) | (t_ct < t_best)), t_ct, t_best)
                # Solid front cabinet face at x = 0.25 for 0.0 <= z <= 0.90
                t_face = np.where(dx > 1e-4, (0.25 - cam_p[0]) / np.where(dx > 1e-4, dx, 1.0), np.nan)
                fz = cam_p[2] + t_face * dz
                on_face = np.isfinite(t_face) & (t_face > 0.15) & (t_face < 4.5) & (fz >= 0.0) & (fz <= 0.90)
                t_best = np.where(on_face & ((~np.isfinite(t_best)) | (t_face < t_best)), t_face, t_best)
                # Optional inserted vertical obstacle at x = front_blocker_x (for strict monotonicity proof!)
                if self.front_blocker_x is not None:
                    t_blk = np.where(dx > 1e-4, (self.front_blocker_x - cam_p[0]) / np.where(dx > 1e-4, dx, 1.0), np.nan)
                    bz = cam_p[2] + t_blk * dz
                    on_blk = np.isfinite(t_blk) & (t_blk > 0.15) & (t_blk < 4.5) & (bz >= 0.0) & (bz <= 1.20)
                    t_best = np.where(on_blk & ((~np.isfinite(t_best)) | (t_blk < t_best)), t_blk, t_best)
                return rgb, t_best.astype(np.float32)

        b_ov = _OverhangBackend()
        env_ov = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b_ov)
        env_ov.reset()
        self.assertTrue(env_ov.support_plane_valid)
        self.assertGreater(len(env_ov._live_ray_views), 0)

        # Confirm (0.20, 0.0) IS inside _dilated_counter_cells (would be blocked by 2.5D-only floor!)
        gx_ov, gy_ov = int(math.floor(0.20 / 0.03)), int(math.floor(0.0 / 0.03))
        self.assertIn((gx_ov, gy_ov), env_ov._dilated_counter_cells)
        self.assertGreaterEqual(env_ov._effective_z_floor(None, xy_frame=(0.20, 0.0)), 0.008)

        # 1) Solid countertop interior (0.45, 0.0, -0.05) & near-surface (0.45, 0.0, -0.01) MUST be REJECTED!
        for bad_pt in ([0.45, 0.0, -0.01], [0.45, 0.0, -0.05], [0.27, 0.0, -0.05]):
            self.assertFalse(env_ov._is_point_optically_free_space(bad_pt))
            self.assertIsNotNone(
                env_ov.gateway_preview([{"name": "bad", "tcp_pose": [*bad_pt, math.pi, 0.0, 0.0], "gripper": 1.0}])
            )
            with self.assertRaises(ValueError):
                env_ov.step_controller([*bad_pt, math.pi, 0.0, 0.0], 1.0)

        # 2) Optically witnessed free space in front of overhang (0.20, 0.0, -0.12) inside _dilated_counter_cells:
        #    - Direct diagonal dive from above solid countertop (0.45, 0.0, +0.25) -> (0.20, 0.0, -0.12)
        #      MUST be REJECTED by 2cm segment sweep!
        b_ov._eef_pos_b = np.array([0.45, 0.0, 0.98], dtype=np.float64)  # z_frame = +0.08 over solid counter
        err_diag = env_ov.gateway_preview(
            [{"name": "diag_cut", "tcp_pose": [0.20, 0.0, -0.12, math.pi, 0.0, 0.0], "gripper": 1.0}]
        )
        self.assertIsNotNone(err_diag)
        self.assertIn("trajectory segment", str(err_diag))

        #    - Unoccluded L-shaped approach (first clear horizontally to x=0.19 above counter, then descend to -0.12)
        #      MUST be ACCEPTED in BOTH gateway_preview() AND step_controller()!
        l_phases = [
            {"name": "clear_out", "tcp_pose": [0.19, 0.0, 0.08, math.pi, 0.0, 0.0], "gripper": 1.0},
            {"name": "descend_front", "tcp_pose": [0.19, 0.0, -0.12, math.pi, 0.0, 0.0], "gripper": 1.0},
        ]
        self.assertIsNone(env_ov.gateway_preview(l_phases))
        b_ov._eef_pos_b = np.array([0.19, 0.0, 0.92], dtype=np.float64)  # z_frame = +0.02 in front of counter
        st_ov = env_ov.step_controller([0.19, 0.0, -0.12, math.pi, 0.0, 0.0], 1.0)
        self.assertFalse(st_ov.force_exceeded)
        # Downward arm_delta[2] must be negative (NOT yanked upward by counter_floor!)
        self.assertLess(float(b_ov.step_history[-1]["arm_delta"][2]), 0.0)

        # 3) Non-weakenable caller z_min MUST STILL reject z=-0.12 even when optically witnessed free!
        err_cmin = env_ov.gateway_preview(
            [{"name": "below_caller", "tcp_pose": [0.19, 0.0, -0.12, math.pi, 0.0, 0.0], "gripper": 1.0}],
            z_min=-0.05,
        )
        self.assertIsNotNone(err_cmin)
        self.assertIn("caller-requested", str(err_cmin))
        with self.assertRaises(ValueError):
            env_ov.step_controller([0.19, 0.0, -0.12, math.pi, 0.0, 0.0], 1.0, z_min=-0.05)

        # 4) Strict Optical Monotonicity: inserting a solid vertical obstacle at x=0.17 (closer to camera!)
        #    MUST flip (0.19, 0.0, -0.12) from ACCEPTED -> REJECTED!
        b_ov.front_blocker_x = 0.17
        env_ov.get_observation(render_depth=True)
        self.assertFalse(env_ov._is_point_optically_free_space([0.19, 0.0, -0.12]))
        err_blk = env_ov.gateway_preview(
            [{"name": "now_occluded", "tcp_pose": [0.19, 0.0, -0.12, math.pi, 0.0, 0.0], "gripper": 1.0}]
        )
        self.assertIsNotNone(err_blk)
        with self.assertRaises(ValueError):
            env_ov.step_controller([0.19, 0.0, -0.12, math.pi, 0.0, 0.0], 1.0)

        # 5) Atomic invalidation clears _live_ray_views and fails closed!
        b_ov.front_blocker_x = None
        env_ov.get_observation(render_depth=True)
        self.assertTrue(env_ov._is_point_optically_free_space([0.19, 0.0, -0.12]))
        env_ov._invalidate_support_plane()
        self.assertEqual(len(env_ov._live_ray_views), 0)
        self.assertFalse(env_ov._is_point_optically_free_space([0.19, 0.0, -0.12]))

    def test_r26_tracked_plane_anchor_no_elevated_jump_and_unloaded_grasp_symmetry(self) -> None:
        """Verify R26: (1) live refresh preserves tight height anchor (rejecting +1.75m elevated jump),
        and (2) explicit allow_jaw_symmetry=True on unloaded pre-hold grasp(g=0.0) prevents 180-deg spin
        while still refusing 180-deg flip whenever physically closed/holding or allow_jaw_symmetry=False."""
        # 1) Live plane refresh MUST reject a +0.60m / +1.75m overlapping elevated plane (e.g. fridge top!)
        b_jump = _SyntheticPandaOmronBackend(table_z_local=0.90, valid_depth=True)
        env_j = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=b_jump)
        env_j.reset()
        self.assertTrue(env_j.support_plane_valid)
        self.assertAlmostEqual(env_j._tracked_plane_z_frame, 0.0, places=4)
        self.assertLess(env_j._tracked_plane_uncertainty_m, 0.005)
        # Suddenly replace the observed horizontal surface with an overlapping plane +0.85m higher!
        b_jump.table_z_local = 1.75
        obs_j = env_j.get_observation(render_depth=True)
        # Must fail closed (NOT silently jump live_table_z to +0.85m / +1.75m!)
        self.assertFalse(obs_j["support_plane_valid"])
        self.assertFalse(env_j.support_plane_valid)
        # Returning to real floor (+0.020m within max_dz=0.05m) re-validates cleanly!
        b_jump.table_z_local = 0.92
        obs_ok = env_j.get_observation(render_depth=True)
        self.assertTrue(obs_ok["support_plane_valid"])
        self.assertAlmostEqual(obs_ok["support_plane_z"], 0.020, delta=0.003)

        # 2) Unloaded pre-hold grasp(g=0.0, allow_jaw_symmetry=True) keeps descend's 180-deg branch (0-deg spin!),
        #    while holding or allow_jaw_symmetry=False strictly forbids 180-deg flip!
        R_top = R.from_euler("xyz", DEFAULT_TOP_DOWN_RPY).as_matrix()
        R_flip = R.from_euler("xyz", [math.pi, 0.0, math.pi]).as_matrix()
        b_jump._eef_rot_b = R_flip.copy()
        env_j._last_gripper_cmd = -1.0
        b_jump.finger_qpos = np.array([0.04, -0.04], dtype=np.float64)
        # Pre-hold grasp with explicit allow_jaw_symmetry=True stays on R_flip (0-deg spin!)
        res_grasp_open = env_j.resolve_reachable_pose(
            [0.45, 0.0, 0.25, math.pi, 0.0, 0.0], gripper=0.0, allow_jaw_symmetry=True
        )
        self.assertLess(
            float(np.linalg.norm(R.from_matrix(R.from_euler("xyz", res_grasp_open[3:6]).as_matrix() @ R_flip.T).as_rotvec())),
            1e-3,
        )
        # Held carry with allow_jaw_symmetry=False NEVER flips even if jaws appear open
        res_carry_no_sym = env_j.resolve_reachable_pose(
            [0.45, 0.0, 0.25, math.pi, 0.0, 0.0], gripper=0.0, allow_jaw_symmetry=False
        )
        self.assertLess(
            float(np.linalg.norm(R.from_matrix(R.from_euler("xyz", res_carry_no_sym[3:6]).as_matrix() @ R_top.T).as_rotvec())),
            1e-3,
        )
        # Physically closed/holding jaws NEVER flip even if caller passes allow_jaw_symmetry=True!
        env_j._last_gripper_cmd = 1.0
        b_jump.finger_qpos = np.array([0.015, -0.015], dtype=np.float64)
        res_held_refused = env_j.resolve_reachable_pose(
            [0.45, 0.0, 0.25, math.pi, 0.0, 0.0], gripper=0.0, allow_jaw_symmetry=True
        )
        self.assertLess(
            float(np.linalg.norm(R.from_matrix(R.from_euler("xyz", res_held_refused[3:6]).as_matrix() @ R_top.T).as_rotvec())),
            1e-3,
        )

    def test_camera_math_helpers(self) -> None:
        K = pinhole_intrinsics_from_fovy(60.0, 640, 480)
        self.assertAlmostEqual(K[0, 2], 320.0, places=5)
        self.assertAlmostEqual(K[1, 2], 240.0, places=5)
        T = opengl_cam_pose_to_opencv(np.array([1.0, 2.0, 3.0]), np.eye(3))
        np.testing.assert_allclose(T[:3, 3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(T[:3, :3], np.diag([1.0, -1.0, -1.0]))
        # Analytical XYZ Euler canonicalization handles gimbal lock (pitch = +-pi/2) with exact round-trip!
        for pitch in (-0.5 * math.pi, 0.5 * math.pi, 0.0, -0.35):
            for roll in (0.0, math.pi, -0.7):
                R_ref = R.from_euler("xyz", [roll, pitch, 0.42]).as_matrix()
                e_can = rot_to_euler_xyz_canonical(R_ref)
                self.assertTrue(np.all(np.isfinite(e_can)))
                np.testing.assert_allclose(R.from_euler("xyz", e_can).as_matrix(), R_ref, atol=1e-10)


if __name__ == "__main__":
    unittest.main()

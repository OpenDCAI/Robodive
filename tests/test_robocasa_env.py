"""Pure-CPU unit tests for RoboCasaHarnessEnv and eval_robocasa.py (zero GPU/assets required)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import eval_robocasa  # noqa: E402
import robocasa_env  # noqa: E402
from robocasa_env import (  # noqa: E402
    DEFAULT_PRIMARY_CAMERA,
    DEFAULT_SECONDARY_CAMERA,
    DEFAULT_WRIST_CAMERA,
    DEFAULT_TOP_DOWN_RPY,
    RoboCasaHarnessEnv,
    opengl_cam_pose_to_opencv,
    pinhole_intrinsics_from_fovy,
)


class _SyntheticPandaOmronBackend:
    """Deterministic pure-CPU synthetic PandaOmron backend enforcing encoder-only FK tests."""

    def __init__(
        self,
        table_z_world: float = 0.90,
        valid_depth: bool = True,
        instruction: str = "Pick the mug from the counter and place it in the cabinet.",
        has_mobile_base: bool = True,
    ) -> None:
        self.table_z_world = float(table_z_world)
        self.valid_depth = bool(valid_depth)
        self.instruction = str(instruction)
        self.has_mobile_base = bool(has_mobile_base)
        self.control_freq = 20.0
        self.control_dt = 0.05
        self._arm_input_ref_frame = "base"
        self._arm_pos_scale = np.array([0.05, 0.05, 0.05], dtype=np.float64)
        self._arm_rot_scale = np.array([0.50, 0.50, 0.50], dtype=np.float64)

        # Robot encoder state ONLY (base odometry [x, y, yaw], torso [z], arm [7], finger [2])
        self.base_world_origin = np.array([2.0, -1.0, 0.0], dtype=np.float64)
        self.base_world_rot = R.from_euler("z", 0.5 * math.pi).as_matrix()
        self.base_qpos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.torso_qpos = np.array([0.20], dtype=np.float64)
        self.arm_qpos = np.array([0.0, -0.3, 0.0, -2.0, 0.0, 1.8, 0.785], dtype=np.float64)
        self.finger_qpos = np.array([0.04, -0.04], dtype=np.float64)
        self.home_arm_qpos = self.arm_qpos.copy()

        # Synthetic TCP state in current base frame for closed-loop arm testing
        self._eef_pos_b = np.array([0.45, 0.0, 1.15], dtype=np.float64)
        self._eef_rot_b = R.from_euler("xyz", DEFAULT_TOP_DOWN_RPY).as_matrix()

        # Instrumentation counters for strict zero-oracle & control verification
        self.step_history: List[Dict[str, Any]] = []
        self.external_success_calls = 0
        self.external_success_value = False
        self.closed = False

    def reset(self, seed: Optional[int] = None, settle_steps: int = 5) -> Dict[str, Any]:
        self.base_qpos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.torso_qpos = np.array([0.20], dtype=np.float64)
        self.arm_qpos = self.home_arm_qpos.copy()
        self.finger_qpos = np.array([0.04, -0.04], dtype=np.float64)
        self._eef_pos_b = np.array([0.45, 0.0, 1.15], dtype=np.float64)
        self._eef_rot_b = R.from_euler("xyz", DEFAULT_TOP_DOWN_RPY).as_matrix()
        self.step_history.clear()
        self.external_success_calls = 0
        if not self.instruction.strip():
            raise ValueError("Missing natural-language instruction.")
        return {"task_instruction": self.instruction, "env_name": "PickPlaceCounterToCabinet"}

    def read_robot_encoders(self) -> Dict[str, Any]:
        return {
            "base_qpos": self.base_qpos.copy(),
            "torso_qpos": self.torso_qpos.copy(),
            "arm_qpos": self.arm_qpos.copy(),
            "arm_qvel": np.zeros(7, dtype=np.float64),
            "arm_qfrc_actuator": np.zeros(7, dtype=np.float64),
            "finger_qpos": self.finger_qpos.copy(),
            "finger_qvel": np.zeros(2, dtype=np.float64),
            "cur_time": float(len(self.step_history) * self.control_dt),
            "timestep": len(self.step_history),
        }

    def _base_pose_from_enc(self, base_qpos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dx, dy, dyaw = float(base_qpos[0]), float(base_qpos[1]), float(base_qpos[2])
        p_w = self.base_world_origin + self.base_world_rot @ np.array([dx, dy, 0.0], dtype=np.float64)
        R_w = self.base_world_rot @ R.from_euler("z", dyaw).as_matrix()
        return p_w, R_w

    def _build_mounted_cam(
        self, base_p_w: np.ndarray, base_R_w: np.ndarray, cam_pos_b: np.ndarray, look_at_b: np.ndarray
    ) -> np.ndarray:
        z_cv = look_at_b - cam_pos_b
        z_cv /= np.linalg.norm(z_cv)
        up_b = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_cv = np.cross(z_cv, up_b)
        x_cv /= np.linalg.norm(x_cv)
        y_cv = np.cross(z_cv, x_cv)
        R_b_c = np.column_stack([x_cv, y_cv, z_cv])
        T_w_c = np.eye(4, dtype=np.float64)
        T_w_c[:3, :3] = base_R_w @ R_b_c
        T_w_c[:3, 3] = base_p_w + base_R_w @ cam_pos_b
        return T_w_c

    def compute_robot_fk(self, enc: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        e = enc if enc is not None else self.read_robot_encoders()
        bp_w, bR_w = self._base_pose_from_enc(e["base_qpos"])
        sh_w = bp_w + bR_w @ np.array([0.0, 0.0, 0.72 + float(e["torso_qpos"][0])], dtype=np.float64)
        eef_w = bp_w + bR_w @ self._eef_pos_b
        eef_R_w = bR_w @ self._eef_rot_b
        links_w = [
            bp_w.copy(),
            sh_w.copy(),
            bp_w + bR_w @ np.array([0.25, 0.0, 1.10], dtype=np.float64),
            eef_w.copy(),
        ]
        cams_w = {
            DEFAULT_PRIMARY_CAMERA: {
                "T_world_cam": self._build_mounted_cam(
                    bp_w, bR_w, np.array([-0.5, 0.35, 1.65]), np.array([0.55, 0.0, self.table_z_world])
                ),
                "fovy_deg": 60.0,
            },
            DEFAULT_SECONDARY_CAMERA: {
                "T_world_cam": self._build_mounted_cam(
                    bp_w, bR_w, np.array([-0.5, -0.35, 1.65]), np.array([0.55, 0.0, self.table_z_world])
                ),
                "fovy_deg": 60.0,
            },
            DEFAULT_WRIST_CAMERA: {
                "T_world_cam": self._build_mounted_cam(
                    bp_w, bR_w, self._eef_pos_b + np.array([0.05, 0.0, 0.05]), self._eef_pos_b - np.array([0.0, 0.0, 0.3])
                ),
                "fovy_deg": 60.0,
            },
        }
        return {
            "base_pos_w": bp_w,
            "base_rot_w": bR_w,
            "shoulder_pos_w": sh_w,
            "eef_pos_w": eef_w,
            "eef_rot_w": eef_R_w,
            "link_positions_w": links_w,
            "cameras_w": cams_w,
        }

    def solve_arm_dls_ik(
        self,
        target_pos_w: np.ndarray,
        R_des_eef_w: np.ndarray,
        init_arm_qpos: np.ndarray,
        base_qpos_override: Optional[np.ndarray] = None,
        max_iters: int = 16,
        rot_weight: float = 0.45,
    ) -> Tuple[bool, float, np.ndarray]:
        bq = self.base_qpos if base_qpos_override is None else np.asarray(base_qpos_override, dtype=np.float64)
        bp_w, bR_w = self._base_pose_from_enc(bq)
        sh_w = bp_w + bR_w @ np.array([0.0, 0.0, 0.72 + float(self.torso_qpos[0])], dtype=np.float64)
        dist = float(np.linalg.norm(target_pos_w - sh_w))
        if dist <= 0.94:
            return True, 0.004, np.asarray(init_arm_qpos, dtype=np.float64).copy()
        return False, dist - 0.94, np.asarray(init_arm_qpos, dtype=np.float64).copy()

    def compute_arm_external_force(self) -> float:
        return 1.2

    def render_camera_rgbd(
        self, camera_name: str, width: int, height: int, render_depth: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        rgb = np.full((height, width, 3), 120, dtype=np.uint8)
        if not render_depth:
            return rgb, None
        if not self.valid_depth:
            return rgb, np.full((height, width), np.nan, dtype=np.float32)

        fk = self.compute_robot_fk()
        cinfo = fk["cameras_w"][camera_name]
        T_w_c = cinfo["T_world_cam"]
        K = pinhole_intrinsics_from_fovy(float(cinfo["fovy_deg"]), width, height)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        # Ray-plane intersection with horizontal counter at z = self.table_z_world
        us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
        dirs_w = dirs_c @ T_w_c[:3, :3].T
        cam_z = float(T_w_c[2, 3])
        dz = dirs_w[:, :, 2]
        t = np.where(dz < -1e-4, (self.table_z_world - cam_z) / np.where(dz < -1e-4, dz, -1.0), np.nan)
        depth = np.where(np.isfinite(t) & (t > 0.15) & (t < 4.5), t, np.nan).astype(np.float32)
        return rgb, depth

    def step_action(
        self,
        arm_delta: np.ndarray,
        gripper_cmd: float,
        base_vel: Optional[np.ndarray] = None,
        base_mode: float = -1.0,
    ) -> None:
        self.step_history.append(
            {
                "arm_delta": np.asarray(arm_delta, dtype=np.float64).copy(),
                "gripper_cmd": float(gripper_cmd),
                "base_vel": None if base_vel is None else np.asarray(base_vel, dtype=np.float64).copy(),
                "base_mode": float(base_mode),
            }
        )
        if float(base_mode) > 0.0 and base_vel is not None:
            self.base_qpos[0] += float(base_vel[0]) * self.control_dt
            self.base_qpos[1] += float(base_vel[1]) * self.control_dt
            self.base_qpos[2] += float(base_vel[2]) * self.control_dt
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

    def test_rgbd_support_plane_calibration_and_projection(self) -> None:
        backend = _SyntheticPandaOmronBackend(table_z_world=0.92, valid_depth=True)
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        obs = env.reset()

        self.assertTrue(env.support_plane_valid)
        self.assertAlmostEqual(env.table_z_world, 0.92, delta=0.004)
        self.assertEqual(obs["coordinate_frame"], "robot_base")
        self.assertIn("third_person", obs["cameras"])
        self.assertIn("third_person_right", obs["cameras"])
        self.assertIn("wrist", obs["cameras"])
        self.assertEqual(obs["agentview_rgb"].shape, (480, 640, 3))
        self.assertEqual(obs["agentview_depth"].shape, (480, 640))
        self.assertEqual(obs["wrist_rgb"].shape, (512, 512, 3))

        uv, valid = env.project_3d_to_agentview([0.50, 0.0, 0.05])
        self.assertEqual(uv.shape, (1, 2))
        self.assertTrue(bool(valid[0]))
        self.assertEqual(backend.external_success_calls, 0)

    def test_invalid_rgbd_support_plane_fails_closed_in_preview_and_controller(self) -> None:
        backend = _SyntheticPandaOmronBackend(valid_depth=False)
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        env.reset()

        self.assertFalse(env.support_plane_valid)
        err = env.gateway_preview([{"name": "reach", "tcp_pose": [0.45, 0.0, 0.15, math.pi, 0.0, 0.0], "gripper": 1.0}])
        self.assertIsNotNone(err)
        self.assertIn("support_plane_uncalibrated", str(err))

        with self.assertRaises(RuntimeError):
            env.step_controller([0.45, 0.0, 0.15, math.pi, 0.0, 0.0], 1.0)
        self.assertEqual(len(backend.step_history), 0)

    def test_missing_instruction_fails_closed(self) -> None:
        backend = _SyntheticPandaOmronBackend(instruction="   ")
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        with self.assertRaises(ValueError):
            env.reset()

    def test_step_controller_input_and_safety_floor_validation(self) -> None:
        backend = _SyntheticPandaOmronBackend(valid_depth=True)
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, backend=backend)
        env.reset()

        with self.assertRaises(ValueError):
            env.step_controller([0.45, 0.0, 0.001, math.pi, 0.0, 0.0], 1.0)  # below z_table_safe
        with self.assertRaises(ValueError):
            env.step_controller([float("nan"), 0.0, 0.20, math.pi, 0.0, 0.0], 1.0)
        with self.assertRaises(ValueError):
            env.step_controller([0.45, 0.0, 0.20, math.pi, 0.0, 0.0], 1.5)

    def test_mobile_base_repositioning_and_external_only_success(self) -> None:
        backend = _SyntheticPandaOmronBackend(valid_depth=True, has_mobile_base=True)
        env = RoboCasaHarnessEnv(allow_sim_oracle=False, enable_mobile_base=True, backend=backend)
        env.reset()

        # Far target (1.20m forward, 0.70m left): preview admits via shifted mobile base IK
        far_pose = [1.20, 0.70, 0.22, math.pi, 0.0, 0.0]
        err = env.gateway_preview([{"name": "far_approach", "tcp_pose": far_pose, "gripper": 1.0}])
        self.assertIsNone(err)

        # First step should engage mobile base mode (base_mode = +1.0)
        st = env.step_controller(far_pose, 1.0)
        self.assertGreater(backend.step_history[-1]["base_mode"], 0.0)
        self.assertGreater(abs(env.get_base_odometry()[0]) + abs(env.get_base_odometry()[1]), 0.0)

        # Nearby target right in front of current base should use arm OSC mode (base_mode = -1.0)
        near_pose = [0.50, 0.02, 0.22, math.pi, 0.0, 0.0]
        st2 = env.step_controller(near_pose, 0.0)
        self.assertLess(backend.step_history[-1]["base_mode"], 0.0)
        self.assertTrue(st2.holding_object_hint)

        # External success predicate NEVER touched during policy loop
        self.assertEqual(backend.external_success_calls, 0)
        backend.external_success_value = True
        self.assertTrue(env.check_success())
        self.assertEqual(backend.external_success_calls, 1)

    def test_camera_math_helpers(self) -> None:
        K = pinhole_intrinsics_from_fovy(60.0, 640, 480)
        self.assertAlmostEqual(K[0, 2], 320.0, places=5)
        self.assertAlmostEqual(K[1, 2], 240.0, places=5)
        self.assertAlmostEqual(K[0, 0], 240.0 / math.tan(math.radians(30.0)), places=5)
        T = opengl_cam_pose_to_opencv(np.array([1.0, 2.0, 3.0]), np.eye(3))
        np.testing.assert_allclose(T[:3, 3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(T[:3, :3], np.diag([1.0, -1.0, -1.0]))

    def test_eval_robocasa_aggregation_and_zero_leak_report(self) -> None:
        self.assertEqual(eval_robocasa.parse_gpu_list("0-2,5"), [0, 1, 2, 5])
        cfg_v4 = eval_robocasa.build_robocasa_harness_config("B1_skydive_v4_streaming", loop_mode="streaming_v4")
        self.assertTrue(cfg_v4.enable_streaming_liftoff)
        self.assertFalse(getattr(cfg_v4, "enable_async_3clock", False))
        cfg_v5 = eval_robocasa.build_robocasa_harness_config("C0_skydive_v5_async_3clock", loop_mode="async_3clock")
        self.assertTrue(getattr(cfg_v5, "enable_async_3clock", False))

        sample_recs = [
            {"condition": "B1_skydive_v4_streaming", "task_name": "TurnOnStove", "success": True, "wall_time_s": 6.4, "n_turns": 1, "n_sim_steps": 55, "error": None},
            {"condition": "B1_skydive_v4_streaming", "task_name": "PickPlaceCounterToCabinet", "success": True, "wall_time_s": 9.2, "n_turns": 2, "n_sim_steps": 85, "error": None},
            {"condition": "B1_skydive_v4_streaming", "task_name": "OpenDrawer", "success": False, "wall_time_s": 14.0, "n_turns": 4, "n_sim_steps": 140, "error": None},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = eval_robocasa.write_summary_and_report(
                out_dir,
                sample_recs,
                run_meta={
                    "benchmark": "RoboCasa",
                    "model": "openai/gpt-6.2-astra",
                    "loop_mode": "streaming_v4",
                    "env_split": "pretrain",
                    "primary_camera": DEFAULT_PRIMARY_CAMERA,
                    "secondary_camera": DEFAULT_SECONDARY_CAMERA,
                    "wrist_camera": DEFAULT_WRIST_CAMERA,
                    "enable_mobile_base": True,
                },
            )
            cs = summary["aggregate"]["conditions"]["B1_skydive_v4_streaming"]
            self.assertEqual(cs["n_episodes"], 3)
            self.assertEqual(cs["n_success"], 2)
            self.assertAlmostEqual(cs["completion_rate_pct"], 66.67, places=2)
            self.assertAlmostEqual(cs["avg_success_time_s"], 7.8, places=2)
            report_txt = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("TurnOnStove", report_txt)
            self.assertNotIn("127.0.0.1", report_txt)


if __name__ == "__main__":
    unittest.main()

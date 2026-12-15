"""RoboDojo Dual-Arm ARX X5 / IsaacSim Environment Adapter for Skydive-RUA (Real2Real · Zero Sim Oracle).

Real-Robot Deployable Design (`allow_sim_oracle: bool = False` strictly enforced by default):
- Policy, perception, planning, and control see ONLY hardware-equivalent sensor modalities:
  1. Calibrated RGB-D cameras (`cam_head` as `agentview`/`third_person`, active-arm wrist camera
     `cam_left_wrist` / `cam_right_wrist` as `wrist`/`eye_in_hand`, metric depth in meters,
     pinhole intrinsics `K`, and OpenCV-convention extrinsics `T_frame_cam` / `T_cam_frame`).
  2. Robot proprioception ONLY: arm joint encoders (`qpos`, `qvel`), fingertip TCP pose via
     robot-only URDF forward kinematics (`link6` + `gripper_bias` along `+X_link6`), parallel-jaw
     finger opening width (`gripper_width_m`), and pure robot-only joint tracking effort estimate.
  3. Robot URDF / cuRobo arm-only kinematics (`X5Kinematics` + RoboDojo `CuroboPlanner`) and
     live RGB-D horizontal support-plane estimation (`support_plane_valid` fails closed).
- ZERO sim-state oracle access inside the policy/control loop:
  - NEVER reads ground-truth object poses/names/bounding boxes, simulator contact body names,
    non-robot object/articulation states, or task success/reward flags during `get_observation()`,
    `gateway_preview()`, `check_ik_reachable()`, `interpolate_40hz()`, or `step_controller()`.
  - `get_scene_entities()` raises `PermissionError` whenever `allow_sim_oracle=False`.
  - Official RoboDojo task success (`check_success()`) and process/final score (`get_task_score()`)
    are evaluated STRICTLY EXTERNALLY by the benchmark runner after `run_episode()` completes.
- Unified Skydive-RUA `robot_base` Coordinate Frame (tabletop `z = 0.000m`):
  - For symmetric dual-arm tabletop mounting (e.g. `dual_x5` at `world_x = ±0.30, world_y = -0.45`
    facing `+Y_world`): `frame_origin = [0.0, -0.45, z_table_rgbd]`, `+X` forward across table,
    `+Y` left (`left_arm` at `y = +0.30`), `+Z` up from calibrated tabletop.
  - Fingertip TCP orientation `[roll, pitch, yaw]` (scipy `"xyz"` Euler) matches Skydive-RUA's
    universal parallel-jaw convention: nominal top-down `[pi, 0, 0]` has `+Z_tcp` pointing down
    (`[0, 0, -1]`) and `+Y_tcp` along finger opening (`±Y`), mapped via exact URDF orthogonal
    transform `R_link6 = R_tcp @ Ry(+pi/2)` (`+X_link6 = +Z_tcp` approach, `+Y_link6 = +Y_tcp` jaw).
- Honest Real-Robot Safety Boundary:
  - `RoboDojoHarnessEnv` enforces (i) calibrated live RGB-D tabletop support-plane floor clearance
    (`z >= live_support_z + unc + clearance`, fitted from depth with robot-FK self-masking,
    atomically revoked and revalidated on live depth frames, failing closed when uncalibrated),
    (ii) calibrated URDF symmetric reach envelope + joint-limited IK, and (iii) proprioceptive
    contact-force / joint-tracking safety stops (`force_exceeded=True`). Upstream 3D grasp and
    obstacle-free approach geometry is planned by `VisualRGBDPerception` + VLM (not by ad-hoc
    single-viewpoint ray-penetration heuristics inside the controller).
"""

from __future__ import annotations

import copy
import importlib
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation as R

# ---------------------------------------------------------------------------
# Calibrated Universal Robot / Coordinate Constants (Zero Task/Object Constants)
# ---------------------------------------------------------------------------
COORDINATE_FRAME_NAME = "robot_base"
DEFAULT_TOP_DOWN_RPY = (math.pi, 0.0, 0.0)
Z_TABLE_SAFE = 0.015
EMPTY_GRASP_WIDTH = 0.0012  # Verified ARX X5 encoder calibration: air-close=0.0000m, thin rims=0.0021-0.0030m
DEFAULT_X5_GRIPPER_BIAS_M = 0.145
DEFAULT_X5_GRIPPER_SCALE = (-0.01, 0.044)
DEFAULT_X5_MAX_GRIPPER_WIDTH_M = 0.088
DEFAULT_CONTROL_DT_S = 0.04  # 25 Hz RoboDojo policy control rate (10 * 0.004s physics)

# Exact URDF frame transform from Skydive-RUA TCP (+Z approach, +Y finger open, +X jaw normal)
# to ARX X5 `link6` (+X approach, +Y finger open, +Z camera-mount normal): Ry(+pi/2).
R_TCP_TO_LINK6_X5 = np.array(
    [
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
R_LINK6_TO_TCP_X5 = R_TCP_TO_LINK6_X5.T.copy()

# USD/OpenGL camera axes (+X right, +Y up, -Z forward) -> OpenCV/ROS (+X right, +Y down, +Z forward)
T_USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

# Exact ARX X5 URDF joint transforms from X5A.urdf: (origin_xyz, origin_rpy, axis_xyz, qmin, qmax)
_X5_URDF_JOINTS: Tuple[
    Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float, float], ...
] = (
    ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.9, 2.9),
    ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -0.15, 3.2),
    ((-0.264, 0.0, 0.0), (math.pi, 0.0, 0.0), (0.0, 1.0, 0.0), -0.15, 3.1),
    ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -1.8, 1.8),
    ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -1.8, 1.8),
    ((0.02895, 0.0, 0.0865), (-math.pi, 0.0, 0.0), (1.0, 0.0, 0.0), -3.14, 3.14),
)

# ARX X5 symmetric single-arm shoulder & exact URDF triangle-inequality outer reach bound
# (strictly >= max legal FK reach for all joint angles; exact rejection is deferred to joint-limited IK)
X5_SHOULDER_HEIGHT_ABOVE_BASE_M = float(_X5_URDF_JOINTS[0][0][2] + _X5_URDF_JOINTS[1][0][2])
X5_SINGLE_ARM_MAX_REACH_M = float(
    sum(math.sqrt(x * x + y * y + z * z) for (x, y, z), *_ in _X5_URDF_JOINTS[1:])
    + DEFAULT_X5_GRIPPER_BIAS_M
)
X5_MIN_BASE_RADIUS_M = 0.07
DEFAULT_MAX_COMBINED_REACH_M = float(0.32 + X5_SINGLE_ARM_MAX_REACH_M)
DEFAULT_WORKSPACE_Z_MAX = float(X5_SHOULDER_HEIGHT_ABOVE_BASE_M + X5_SINGLE_ARM_MAX_REACH_M)

# Exact 180-deg parallel-jaw symmetry rotation about local TCP +Z approach axis (preserves any 3D approach)
_R_TCP_JAW_SYM_180 = np.diag([-1.0, -1.0, 1.0]).astype(np.float64)


def flip_parallel_jaw_180_rpy(target_rpy: Sequence[float]) -> np.ndarray:
    """Return 180-deg symmetric parallel-jaw orientation strictly about local TCP +Z approach axis."""
    R_tgt = R.from_euler("xyz", np.asarray(target_rpy, dtype=np.float64)[:3]).as_matrix()
    return rot_to_euler_xyz_canonical(R_tgt @ _R_TCP_JAW_SYM_180)


@dataclass
class ControllerStepState:
    """Pure hardware-equivalent proprioceptive state returned by `step_controller` on every tick."""

    pos_error: float
    rot_error: float
    force_exceeded: bool
    gripper_width_m: float
    tcp_pose: List[float]
    holding_object_hint: bool
    max_contact_force_n: float = 0.0


@dataclass
class MotionProfile:
    """SI-unit physical motion profile matching Skydive-RUA `fast_controller.py` semantics."""

    axis_speed_mps: float
    l2_speed_mps: float
    rot_speed_radps: float
    min_move_s: float
    settle_s: float


_MOTION_PROFILES: Dict[str, MotionProfile] = {
    "fast": MotionProfile(axis_speed_mps=0.52, l2_speed_mps=0.62, rot_speed_radps=2.6, min_move_s=0.12, settle_s=0.04),
    "normal": MotionProfile(axis_speed_mps=0.34, l2_speed_mps=0.40, rot_speed_radps=1.9, min_move_s=0.16, settle_s=0.08),
    "precise": MotionProfile(axis_speed_mps=0.18, l2_speed_mps=0.22, rot_speed_radps=1.2, min_move_s=0.20, settle_s=0.12),
}


# ---------------------------------------------------------------------------
# Rotation / Pose Helpers
# ---------------------------------------------------------------------------
def quat_wxyz_to_mat(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert scalar-first `(w, x, y, z)` unit quaternion to 3x3 rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)[:4]
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = (q / n).tolist()
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_quat_wxyz(rot_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to scalar-first `(w, x, y, z)` unit quaternion."""
    q_xyzw = R.from_matrix(np.asarray(rot_mat, dtype=np.float64)).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    if q_wxyz[0] < 0.0:
        q_wxyz = -q_wxyz
    return q_wxyz


def rot_to_euler_xyz_canonical(rot_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to canonical scipy `'xyz'` Euler matching Skydive-RUA (`roll ~ +pi`)."""
    euler = R.from_matrix(np.asarray(rot_mat, dtype=np.float64)).as_euler("xyz")
    if euler[0] < -2.8:
        euler[0] += 2.0 * math.pi
    return euler


def link6_to_tcp_pose(
    link6_pos: np.ndarray,
    link6_rot: np.ndarray,
    gripper_bias: float = DEFAULT_X5_GRIPPER_BIAS_M,
    r_tcp_to_link6: np.ndarray = R_TCP_TO_LINK6_X5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map ARX X5 `link6` flange pose `(p_link6, R_link6)` to fingertip TCP `(p_tcp, R_tcp)`."""
    R_l6 = np.asarray(link6_rot, dtype=np.float64).reshape(3, 3)
    p_l6 = np.asarray(link6_pos, dtype=np.float64).reshape(3)
    # Fingertip pinch center lies at +gripper_bias along link6's +X approach axis (verified from X5A.urdf)
    p_tcp = p_l6 + R_l6[:, 0] * float(gripper_bias)
    R_tcp = R_l6 @ np.asarray(r_tcp_to_link6, dtype=np.float64).T
    return p_tcp, R_tcp


def tcp_to_link6_pose(
    tcp_pos: np.ndarray,
    tcp_rot: np.ndarray,
    gripper_bias: float = DEFAULT_X5_GRIPPER_BIAS_M,
    r_tcp_to_link6: np.ndarray = R_TCP_TO_LINK6_X5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map fingertip TCP `(p_tcp, R_tcp)` to ARX X5 `link6` wrist flange `(p_link6, R_link6)`."""
    R_tcp = np.asarray(tcp_rot, dtype=np.float64).reshape(3, 3)
    p_tcp = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
    R_l6 = R_tcp @ np.asarray(r_tcp_to_link6, dtype=np.float64)
    p_l6 = p_tcp - R_l6[:, 0] * float(gripper_bias)
    return p_l6, R_l6


def build_x5_wrist_hand_eye_cv(
    mount_pos: Sequence[float] = (0.0, 0.0, 0.001),
    mount_ori_deg: Sequence[float] = (0.0, -80.0, -90.0),
) -> np.ndarray:
    """Compute rigid hand-eye transform `T_link6_wrist_cam` (OpenCV axes) purely from X5A.urdf + mount calibration.

    Fixed kinematic chain from X5A.urdf:
      - `hand_to_camera_mount` (`link6 -> camera_base`): xyz=[0.057, 0.0, 0.0], rpy=[0.0, 0.0, -pi]
      - `camera_joint` (`camera_base -> camera`): xyz=[-0.0275, 0.0, 0.05], rpy=[0.0, 0.3491, pi]
      - `camera -> optical_sensor_usd`: mounted sensor offset `(mount_pos, mount_ori_deg)`
      - `usd -> opencv`: `T_USD_TO_OPENCV` (`diag(1, -1, -1, 1)`)
    """
    T_l6_cb = np.eye(4, dtype=np.float64)
    T_l6_cb[:3, :3] = R.from_euler("xyz", [0.0, 0.0, -math.pi]).as_matrix()
    T_l6_cb[:3, 3] = np.array([0.057, 0.0, 0.0], dtype=np.float64)

    T_cb_cam = np.eye(4, dtype=np.float64)
    T_cb_cam[:3, :3] = R.from_euler("xyz", [0.0, 0.3491, math.pi]).as_matrix()
    T_cb_cam[:3, 3] = np.array([-0.0275, 0.0, 0.05], dtype=np.float64)

    T_cam_usd = np.eye(4, dtype=np.float64)
    ori_arr = np.asarray(mount_ori_deg, dtype=np.float64).reshape(-1)
    if ori_arr.size == 4:
        T_cam_usd[:3, :3] = quat_wxyz_to_mat(ori_arr)
    else:
        # RoboDojo camera_manager calls euler_angles_to_quat(..., extrinsic=False) -> intrinsic "XYZ"
        T_cam_usd[:3, :3] = R.from_euler("XYZ", ori_arr[:3], degrees=True).as_matrix()
    T_cam_usd[:3, 3] = np.asarray(mount_pos, dtype=np.float64).reshape(3)

    return T_l6_cb @ T_cb_cam @ T_cam_usd @ T_USD_TO_OPENCV


def usd_cam_pose_to_opencv(T_world_cam_usd: np.ndarray) -> np.ndarray:
    """Convert 4x4 USD/OpenGL camera-to-world matrix (`+X right, +Y up, -Z fwd`) to OpenCV (`+X right, +Y down, +Z fwd`)."""
    return np.asarray(T_world_cam_usd, dtype=np.float64) @ T_USD_TO_OPENCV


# ---------------------------------------------------------------------------
# Pure-Numpy ARX X5 URDF Kinematics (FK + Fast Damped-Least-Squares IK)
# ---------------------------------------------------------------------------
class X5Kinematics:
    """Exact 6-DoF ARX X5 robot-only URDF kinematics (`X5A.urdf`: `base_link` -> `link6` -> fingertip TCP).

    Used for fast (<0.3ms) arm-only FK link positions, `check_ik_reachable()`, `gateway_preview()`,
    offline CPU unit tests, and graceful IK fallback when cuRobo misses near-boundary orientations.
    Zero scene state — depends purely on the 6 robot joint angles and robot base mounting pose.
    """

    # Exact joint transforms from X5A.urdf: (origin_xyz, origin_rpy, axis_xyz, qmin, qmax)
    _JOINTS = _X5_URDF_JOINTS

    def __init__(self, gripper_bias: float = DEFAULT_X5_GRIPPER_BIAS_M) -> None:
        self.gripper_bias = float(gripper_bias)
        self.max_reach_from_shoulder_m = float(
            sum(math.sqrt(x * x + y * y + z * z) for (x, y, z), *_ in self._JOINTS[1:])
            + abs(self.gripper_bias)
        )
        self._fixed_T: List[np.ndarray] = []
        self._axes: List[np.ndarray] = []
        self.qmin = np.array([j[3] for j in self._JOINTS], dtype=np.float64)
        self.qmax = np.array([j[4] for j in self._JOINTS], dtype=np.float64)
        for xyz, rpy, axis, _, _ in self._JOINTS:
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R.from_euler("xyz", rpy).as_matrix()
            T[:3, 3] = np.asarray(xyz, dtype=np.float64)
            self._fixed_T.append(T)
            self._axes.append(np.asarray(axis, dtype=np.float64))

    @staticmethod
    def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
        c = math.cos(angle)
        s = math.sin(angle)
        ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
        if abs(az - 1.0) < 1e-9:
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        if abs(ay - 1.0) < 1e-9:
            return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        if abs(ax - 1.0) < 1e-9:
            return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
        return R.from_rotvec(axis * angle).as_matrix()

    def fk_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """Return `(p_link6_base, R_link6_base, link_origins_base)` in robot `base_link` frame."""
        q = np.asarray(qpos, dtype=np.float64).reshape(-1)[:6]
        T = np.eye(4, dtype=np.float64)
        origins: List[np.ndarray] = [np.zeros(3, dtype=np.float64)]
        for i in range(6):
            T = T @ self._fixed_T[i]
            R_j = self._rot_axis(self._axes[i], float(q[i]))
            T[:3, :3] = T[:3, :3] @ R_j
            origins.append(T[:3, 3].copy())
        p_tip = T[:3, 3] + T[:3, 0] * self.gripper_bias
        origins.append(p_tip)
        return T[:3, 3].copy(), T[:3, :3].copy(), origins

    def fk_tcp_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Return fingertip TCP `(p_tcp_base, R_tcp_base)` in `base_link` frame."""
        p_l6, R_l6, _ = self.fk_base(qpos)
        return link6_to_tcp_pose(p_l6, R_l6, gripper_bias=self.gripper_bias)

    def jacobian_link6_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(p_link6, R_link6, J_6x6)` in `base_link` frame."""
        q = np.asarray(qpos, dtype=np.float64).reshape(-1)[:6]
        T = np.eye(4, dtype=np.float64)
        joint_pos: List[np.ndarray] = []
        joint_axis: List[np.ndarray] = []
        for i in range(6):
            T = T @ self._fixed_T[i]
            joint_pos.append(T[:3, 3].copy())
            joint_axis.append((T[:3, :3] @ self._axes[i]).copy())
            T[:3, :3] = T[:3, :3] @ self._rot_axis(self._axes[i], float(q[i]))
        p_ee = T[:3, 3].copy()
        R_ee = T[:3, :3].copy()
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            ax = joint_axis[i]
            J[:3, i] = np.cross(ax, p_ee - joint_pos[i])
            J[3:, i] = ax
        return p_ee, R_ee, J

    def solve_ik_link6_base(
        self,
        target_p_l6: np.ndarray,
        target_R_l6: np.ndarray,
        seed_qpos: Optional[Sequence[float]] = None,
        max_iters: int = 24,
        rot_weight: float = 0.45,
        pos_tol: float = 0.015,
        rot_tol: float = 0.16,
    ) -> Tuple[bool, float, np.ndarray]:
        """Fast damped-least-squares URDF IK in `base_link` frame (returns `(ok, pos_err, qpos)`)."""
        tgt_p = np.asarray(target_p_l6, dtype=np.float64).reshape(3)
        tgt_R = np.asarray(target_R_l6, dtype=np.float64).reshape(3, 3)

        seeds: List[np.ndarray] = []
        if seed_qpos is not None:
            seeds.append(np.asarray(seed_qpos, dtype=np.float64).reshape(-1)[:6].copy())
        # Geometric base-azimuth seeds from target XY in base_link frame (zero heuristics)
        q0_az = float(np.clip(math.atan2(float(tgt_p[1]), float(tgt_p[0])), self.qmin[0], self.qmax[0]))
        seeds.append(np.array([q0_az, 0.9, 1.1, 0.5, 0.0, 0.0], dtype=np.float64))
        seeds.append(np.array([q0_az, 1.2, 1.4, -0.3, 0.0, 0.0], dtype=np.float64))
        seeds.append(np.array([q0_az, 0.6, 0.8, 0.8, 0.0, 0.0], dtype=np.float64))

        best_ok = False
        best_err = 999.0
        best_q = seeds[0].copy()
        lam2 = 0.04 * 0.04
        eye6 = np.eye(6, dtype=np.float64)

        for q0 in seeds:
            q = np.clip(q0.copy(), self.qmin, self.qmax)
            pos_err = 999.0
            rot_err = 999.0
            for _ in range(max_iters):
                cur_p, cur_R, J = self.jacobian_link6_base(q)
                dp = tgt_p - cur_p
                drot = R.from_matrix(tgt_R @ cur_R.T).as_rotvec()
                pos_err = float(np.linalg.norm(dp))
                rot_err = float(np.linalg.norm(drot))
                if pos_err < pos_tol and rot_err < rot_tol:
                    return True, pos_err, q
                err = np.concatenate([dp, rot_weight * drot])
                A = J @ J.T + lam2 * eye6
                dq = J.T @ np.linalg.solve(A, err)
                dq = np.clip(dq, -0.45, 0.45)
                q = np.clip(q + dq, self.qmin, self.qmax)
            cur_p, cur_R, _ = self.jacobian_link6_base(q)
            pos_err = float(np.linalg.norm(tgt_p - cur_p))
            rot_err = float(np.linalg.norm(R.from_matrix(tgt_R @ cur_R.T).as_rotvec()))
            ok = bool(pos_err < max(pos_tol * 2.0, 0.032) and rot_err < max(rot_tol * 2.0, 0.35))
            if ok:
                return True, pos_err, q
            if pos_err < best_err:
                best_err = pos_err
                best_q = q.copy()
                best_ok = ok
        return best_ok, best_err, best_q


# ---------------------------------------------------------------------------
# RoboDojo Runtime Path & Process-Singleton IsaacSim AppLauncher Management
# ---------------------------------------------------------------------------
_SIM_APP_LOCK = threading.Lock()
_SIM_APP_SINGLETON: Any = None
_SIM_APP_DEVICE_ID: Optional[int] = None


def resolve_robodojo_repo(robodojo_repo: Optional[str] = None) -> Path:
    """Resolve RoboDojo repository directory purely from CLI argument or environment variable."""
    raw = (
        robodojo_repo
        or os.environ.get("ROBODOJO_REPO", "").strip()
        or os.environ.get("ROBODOJO_REPO_DIR", "").strip()
    )
    if not raw:
        raise RuntimeError(
            "ROBODOJO_REPO / ROBODOJO_REPO_DIR is not set. Pass --robodojo-repo or export "
            "ROBODOJO_REPO=/path/to/RoboDojo (or configure it in untracked .env.local)."
        )
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"ROBODOJO_REPO directory does not exist: {path}")
    return path


def apply_robodojo_assets_override(assets_dir: Optional[str] = None) -> Optional[Path]:
    """Patch `env.global_configs.{ASSETS_PATH,OBJECTS_PATH,ROBOTS_PATH}` when `ROBODOJO_ASSETS_DIR` is set.

    Allows keeping the upstream RoboDojo checkout strictly read-only while pointing asset loads
    at a separate persistent storage volume without modifying upstream files.
    """
    raw = (assets_dir or os.environ.get("ROBODOJO_ASSETS_DIR", "")).strip()
    if not raw:
        return None
    apath = Path(raw).expanduser().resolve()
    if not apath.is_dir():
        raise FileNotFoundError(f"ROBODOJO_ASSETS_DIR directory does not exist: {apath}")
    import env.global_configs as gc

    gc.ASSETS_PATH = str(apath)
    gc.OBJECTS_PATH = str(apath / "Object" / str(gc.BENCHMARK))
    gc.ROBOTS_PATH = str(apath / "Robots")
    # Also propagate to any RoboDojo helper modules already imported via `from env.global_configs import *`
    for mod_name in (
        "utils.pipeline_utils",
        "env.seed_manager.seed_manager",
        "env.robot_manager.robot_config.x5",
        "env.robot_manager.robot_config.franka",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            if hasattr(mod, "ASSETS_PATH"):
                setattr(mod, "ASSETS_PATH", gc.ASSETS_PATH)
            if hasattr(mod, "OBJECTS_PATH"):
                setattr(mod, "OBJECTS_PATH", gc.OBJECTS_PATH)
            if hasattr(mod, "ROBOTS_PATH"):
                setattr(mod, "ROBOTS_PATH", gc.ROBOTS_PATH)
    return apath


def ensure_robodojo_sys_path(repo_dir: Path) -> None:
    """Prepend RoboDojo and its bundled IsaacLab / cuRobo packages to sys.path.

    Also defends against IsaacSim extensions caching a different `utils` module in `sys.modules`
    during `AppLauncher` startup, which would otherwise shadow RoboDojo's `utils.load_file` and
    `utils.pipeline_utils`.
    """
    # Keep explicit runtime site-packages (e.g. SKYDIVE_EXTRA_SITE / repo/.runtime/skydive-site)
    # ahead of IsaacSim's bundled pip_prebundle so native wheels like rtree (libspatialindex) load cleanly.
    extra_sites: List[Path] = []
    for raw_site in os.environ.get("SKYDIVE_EXTRA_SITE", "").split(os.pathsep):
        raw_site = raw_site.strip()
        if raw_site:
            extra_sites.append(Path(raw_site))
    for default_site in (repo_dir / ".runtime" / "skydive-site", repo_dir / ".runtime" / "site"):
        if default_site.is_dir():
            extra_sites.append(default_site)

    candidates = [
        repo_dir,
        *extra_sites,
        repo_dir / "XPolicyLab",
        repo_dir / "third_party" / "IsaacLab" / "source" / "isaaclab",
        repo_dir / "third_party" / "IsaacLab" / "source" / "isaaclab_assets",
        repo_dir / "third_party" / "IsaacLab" / "source" / "isaaclab_tasks",
        repo_dir / "third_party" / "curobo",
    ]
    for p in reversed(candidates):
        sp = str(p)
        if p.is_dir():
            if sp in sys.path:
                sys.path.remove(sp)
            sys.path.insert(0, sp)

    # Evict pre-cached pip_prebundle rtree and point SPATIALINDEX_C_LIBRARY at bundled wheel .so if present
    for s in extra_sites:
        rt_libs = s / "rtree.libs"
        if rt_libs.is_dir() and not os.environ.get("SPATIALINDEX_C_LIBRARY"):
            so_files = sorted(rt_libs.glob("libspatialindex*.so*"))
            if so_files:
                os.environ["SPATIALINDEX_C_LIBRARY"] = str(so_files[0])
                break
    if any((s / "rtree").is_dir() for s in extra_sites):
        for k in list(sys.modules.keys()):
            if k == "rtree" or k.startswith("rtree."):
                mf = str(getattr(sys.modules.get(k), "__file__", "") or "")
                if "pip_prebundle" in mf:
                    sys.modules.pop(k, None)
    importlib.invalidate_caches()

    # Ensure `utils.*` resolves to RoboDojo's `repo_dir/utils` first even if IsaacSim or another
    # site-package ships a regular `utils/__init__.py` that would otherwise shadow a namespace `utils/`.
    rd_utils = str((repo_dir / "utils").resolve())
    if os.path.isdir(rd_utils):
        import types

        old_mod = sys.modules.get("utils")
        old_paths = list(getattr(old_mod, "__path__", []) or []) if old_mod is not None else []
        if not old_paths or old_paths[0] != rd_utils:
            if old_mod is not None and isinstance(getattr(old_mod, "__path__", None), list):
                pkg = old_mod
            else:
                pkg = types.ModuleType("utils")
                if old_mod is not None:
                    for k, v in vars(old_mod).items():
                        if k not in ("__path__", "__spec__", "__file__"):
                            setattr(pkg, k, v)
            pkg.__path__ = [rd_utils] + [p for p in old_paths if p != rd_utils]  # type: ignore[attr-defined]
            pkg.__package__ = "utils"
            init_py = os.path.join(rd_utils, "__init__.py")
            if os.path.isfile(init_py):
                pkg.__file__ = init_py
            sys.modules["utils"] = pkg


def ensure_simulation_app(
    *,
    robodojo_repo: Optional[str] = None,
    headless: bool = True,
    enable_cameras: bool = True,
    device_id: int = 0,
    kit_args: str = "--/renderer/multiGpu/autoEnable=false",
    experience_kit: Optional[str] = None,
) -> Any:
    """Launch IsaacSim `SimulationApp` once per process using RoboDojo's zero-delay camera settings."""
    global _SIM_APP_SINGLETON, _SIM_APP_DEVICE_ID
    with _SIM_APP_LOCK:
        if _SIM_APP_SINGLETON is not None:
            return _SIM_APP_SINGLETON

        repo_dir = resolve_robodojo_repo(robodojo_repo)
        ensure_robodojo_sys_path(repo_dir)
        apply_robodojo_assets_override()

        import argparse

        from isaaclab.app import AppLauncher
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

        parser = argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(parser)
        argv: List[str] = []
        if headless:
            argv.append("--headless")
        if enable_cameras:
            argv.append("--enable_cameras")
        argv.extend(["--device", f"cuda:{int(device_id)}"])
        exp_kit = (experience_kit or os.environ.get("ROBODOJO_EXPERIENCE_KIT", "")).strip()
        if exp_kit:
            argv.extend(["--experience", exp_kit])

        # Route Omniverse Kit writable token directories (cache/data/logs) to writable runtime cache
        # so read-only shared IsaacSim vendor trees never fail on startup.
        kit_arg_tokens = kit_args.strip() if kit_args else ""
        cache_base = (
            os.environ.get("ROBODOJO_CACHE_ROOT", "").strip()
            or os.environ.get("OMNI_CACHE_DIR", "").strip()
            or os.environ.get("XDG_CACHE_HOME", "").strip()
            or os.environ.get("TMPDIR", "").strip()
        )
        if cache_base:
            kit_root = Path(cache_base) / "kit_tokens"
            extra_kit: List[str] = []
            for tok in ("cache", "data", "logs"):
                flag = f"--/app/tokens/{tok}="
                if flag not in kit_arg_tokens:
                    tok_dir = kit_root / tok
                    tok_dir.mkdir(parents=True, exist_ok=True)
                    extra_kit.append(f"{flag}{tok_dir}")
            if extra_kit:
                kit_arg_tokens = (kit_arg_tokens + " " + " ".join(extra_kit)).strip()
        if kit_arg_tokens:
            argv.append(f"--kit_args={kit_arg_tokens}")
        args_cli, _ = parser.parse_known_args(argv)
        add_zero_delay_kit_args(args_cli)

        # Hide outer CLI flags (such as eval_robodojo.py --verbose) from Omniverse Kit startup
        saved_argv = list(sys.argv)
        try:
            sys.argv = [saved_argv[0]] if saved_argv else ["robodojo"]
            app_launcher = AppLauncher(args_cli)
        finally:
            sys.argv = saved_argv
        _SIM_APP_SINGLETON = app_launcher.app
        _SIM_APP_DEVICE_ID = int(device_id)
        return _SIM_APP_SINGLETON


def close_simulation_app() -> None:
    """Cleanly close the process-level IsaacSim `SimulationApp` singleton if active."""
    global _SIM_APP_SINGLETON
    with _SIM_APP_LOCK:
        if _SIM_APP_SINGLETON is not None:
            try:
                _SIM_APP_SINGLETON.close()
            except Exception:
                pass
            _SIM_APP_SINGLETON = None


def list_robodojo_tasks(
    robodojo_repo: Optional[str] = None,
    dimension: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List official runnable RoboDojo tasks without importing IsaacSim."""
    repo_dir = resolve_robodojo_repo(robodojo_repo)
    inv_path = repo_dir / "scripts" / "internal" / "task_inventory.py"
    if not inv_path.is_file():
        raise FileNotFoundError(f"RoboDojo task_inventory.py not found at {inv_path}")

    ensure_robodojo_sys_path(repo_dir)
    spec = importlib.util.spec_from_file_location("_robodojo_task_inventory", str(inv_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {inv_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    inventory = mod.build_inventory()
    tasks = [t for t in inventory.get("tasks", []) if t.get("runnable")]
    if dimension and dimension.strip().lower() not in ("all", "*"):
        dims = mod._parse_dimensions([dimension])
        tasks = [t for t in tasks if t.get("dimension") in dims]
    return tasks


# ---------------------------------------------------------------------------
# Live IsaacSim RoboDojo Backend Wrapper
# ---------------------------------------------------------------------------
class _LiveRoboDojoBackend:
    """Direct in-process wrapper around a RoboDojo `TaskEnv` subclass (`num_envs=1`).

    Configures RoboDojo's official `process_config`, `process_randomization`, `SeedManager`,
    `ObsManager` (strictly disabling `world_ee_state` and simulator extrinsics/intrinsics; raw RGB
    and metric `distance_to_image_plane` depth are pulled directly from `capture_manager`), and
    `RewardManager` (strictly write-only stepping when external evaluator enables it; NEVER read
    during policy execution).
    """

    def __init__(
        self,
        *,
        task_name: str,
        env_cfg_type: str = "arx_x5",
        eval_seed: int = 0,
        device_id: int = 0,
        robodojo_repo: Optional[str] = None,
        headless: bool = True,
        kit_args: str = "--/renderer/multiGpu/autoEnable=false",
        use_fabric: bool = False,
    ) -> None:
        self.repo_dir = resolve_robodojo_repo(robodojo_repo)
        ensure_robodojo_sys_path(self.repo_dir)
        apply_robodojo_assets_override()
        self.app = ensure_simulation_app(
            robodojo_repo=str(self.repo_dir),
            headless=headless,
            enable_cameras=True,
            device_id=device_id,
            kit_args=kit_args,
        )

        # Ensure RoboDojo relative asset paths & `utils.*` resolve cleanly after AppLauncher startup
        self._prev_cwd = os.getcwd()
        os.chdir(str(self.repo_dir))
        ensure_robodojo_sys_path(self.repo_dir)

        from omegaconf import OmegaConf
        apply_robodojo_assets_override()
        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
        from env.observation_manager.obs_manager import ObsManager
        from env.seed_manager.seed_manager import SeedManager
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization

        task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
        canonical_task_name, task_class = task_registry.load_task_class(task_name)
        self.task_name = canonical_task_name
        self.env_cfg_type = env_cfg_type
        self.eval_seed = int(eval_seed)

        eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, f"{env_cfg_type}.yml"))
        eval_cfg["task_name"] = canonical_task_name
        eval_cfg["seed"] = self.eval_seed
        eval_cfg["num_envs"] = 1

        # Acquire ONLY real-robot calibrated RGB-D pixel streams (strictly disable world_ee_state & sim extrinsics)
        eval_cfg.setdefault("observation", {})
        eval_cfg["observation"].setdefault("vision", {})
        eval_cfg["observation"]["vision"]["depth"] = True
        eval_cfg["observation"]["vision"]["approximate_depth"] = False
        eval_cfg["observation"]["vision"]["intrinsic_matrix"] = False
        eval_cfg["observation"]["vision"]["extrinsic_matrix"] = False
        eval_cfg["observation"]["vision"]["shape"] = True
        eval_cfg["observation"].setdefault("robot", {})
        eval_cfg["observation"]["robot"]["joint_states"] = True
        eval_cfg["observation"]["robot"]["world_ee_state"] = False

        benchmark_path = os.path.join(ROOT_DIR, "task", BENCHMARK)
        task_env_cfg_path = task_registry.task_config_path(
            os.path.join(benchmark_path, "config"), canonical_task_name
        )
        task_env_cfg = load_yaml(task_env_cfg_path)

        sim_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", f"{eval_cfg['config']['sim']}.yml"))
        scene_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", f"{eval_cfg['config']['scene']}.yml"))
        robot_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", f"{eval_cfg['config']['robot']}.yml"))
        camera_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", f"{eval_cfg['config']['camera']}.yml"))

        env_cfg = OmegaConf.create(
            {
                "eval_cfg": eval_cfg,
                "task_env": task_env_cfg,
                "sim": sim_cfg,
                "scene": scene_cfg,
                "robot": robot_cfg,
                "camera": camera_cfg,
            }
        )
        OmegaConf.set_struct(env_cfg, False)
        # Match RoboDojo official base_env.py & eval_client/main.py: keep PhysX on CPU and
        # use_fabric=False so func_parser numpy checks and garment tasks never hit CUDA tensor errors,
        # while AppLauncher still uses cuda:{device_id} for Vulkan/RTX rendering & cuRobo.
        env_cfg.sim.device = os.environ.get("ROBODOJO_SIM_DEVICE", "cpu")
        env_cfg.sim.use_fabric = bool(use_fabric)
        env_cfg.sim.scene.num_envs = 1
        env_cfg.sim.seed = [0]

        env_cfg = process_randomization(env_cfg)
        env_cfg, native_eval_num = process_config(env_cfg, task_name=canonical_task_name)
        self.native_eval_num = int(native_eval_num)

        # Ensure depth annotator (`distance_to_image_plane`) is enabled on head & wrist cameras
        OmegaConf.set_struct(env_cfg.camera, False)
        if "annotator" not in env_cfg.camera or env_cfg.camera.annotator is None:
            env_cfg.camera.annotator = {}
        for cam_key in ("common", "cam_head", "cam_left_wrist", "cam_right_wrist"):
            if cam_key not in env_cfg.camera.annotator or env_cfg.camera.annotator[cam_key] is None:
                env_cfg.camera.annotator[cam_key] = {
                    "enabled": True,
                    "rgb_capture": {"type": "rgb", "device": "cpu"},
                }
            env_cfg.camera.annotator[cam_key]["distance_to_image_plane_capture"] = {
                "type": "distance_to_image_plane",
                "device": "cpu",
            }
        env_cfg.camera.default_frequency = int(eval_cfg["observation"].get("collect_freq", 25))

        class _SingleTaskEnv(task_class):  # type: ignore[valid-type, misc]
            def __init__(self, cfg, app_handle):
                super().__init__(cfg, app_handle)
                self.success = [True] * self.num_envs
                self.end_flag = [False] * self.num_envs
                self.obs_manager = ObsManager(
                    obs_config=copy.deepcopy(cfg.eval_cfg.get("observation", {})),
                    num_envs=self.num_envs,
                    dt=self.dt,
                    task_name=canonical_task_name,
                    description_cfg=cfg.eval_cfg.get("description", {}),
                    seeds_per_env=self.env_seed_list,
                )
                self.scene_manager.layout_manager.replay = True
                self.seed_manager = SeedManager(cfg.eval_cfg)
                self.seed_manager.init_eval()

            def _post_setup_scene(self, sim):
                super()._post_setup_scene(sim)
                self.obs_manager.initialize(self)

            def reset_layout(self, layout_id: int) -> None:
                self.success = [True] * self.num_envs
                self.end_flag = [False] * self.num_envs
                layout_info = self.seed_manager.get_seed_scene_info(int(layout_id))
                self.scene_manager.layout_manager.set_saved_layout(0, layout_info)
                super().reset(seed=[int(layout_id)])
                self.obs_manager.reset()
                self.scene_manager.apply_saved_poses(env_idx_list=[0])
                for _ in range(10):
                    self.render()
                for idx in range(200):
                    self.sim_step(render=False)
                    if idx % 20 == 0:
                        self.obs_manager.render_for_capture()
                        if getattr(self, "capture_manager", None) is not None:
                            self.capture_manager.step(env_ids=[0])
                self.robot_manager.set_origin_endpose()
                self.robot_manager.set_robot_init_state()
                self.reward_manager.init_state()
                # Register official task reward & score checkers (never read until external check!)
                if hasattr(self, "run_reward"):
                    self.run_reward()
                if hasattr(self, "get_score"):
                    self.get_score()

        self.task_env = _SingleTaskEnv(env_cfg, self.app)
        self.dt = float(self.task_env.dt)
        self.collect_interval = max(1, int(round(self.task_env.obs_manager.collect_interval)))
        self.control_dt = self.dt * float(self.collect_interval)
        self.step_lim = int(getattr(self.task_env, "step_lim", 800))
        self._static_camera_calib: Dict[str, Dict[str, Any]] = {}
        self._owned_target_robots: List[Any] = []

    @property
    def available_layout_ids(self) -> List[int]:
        return list(getattr(self.task_env.seed_manager, "seed_list", [0]))

    def _build_static_camera_calibration(self) -> None:
        """Compute static pinhole intrinsics `K` and fixed workcell head-camera pose ONCE from config.

        Moving wrist cameras are NEVER queried via simulator world poses; their poses are computed
        downstream every frame strictly via URDF encoder FK + rigid `T_link6_wrist_cam` hand-eye.
        """
        cm = self.task_env.camera_manager
        self._static_camera_calib = {}
        if cm is None or not cm.camera_names:
            return
        cam_names = list(cm.camera_names[0])
        for cam_id, cam_name in enumerate(cam_names):
            # Static pinhole intrinsics K purely from calibrated sensor config (USD square pixels: fy == fx)
            if cam_name not in cm.camera_config:
                raise ValueError(f"Camera '{cam_name}' missing calibration entry in camera_config.")
            cfg_entry = cm.camera_config[cam_name]
            cam_cfg = getattr(cfg_entry, "camera", None)
            if cam_cfg is None:
                raise ValueError(f"Camera '{cam_name}' missing '.camera' calibration block.")

            from env.camera_manager.camera_manager import REAL_MAP

            spec = REAL_MAP.get(getattr(cam_cfg, "type", None))
            if spec is not None and "focal_length" in spec and "horizontal_aperture" in spec:
                w_px, h_px = int(spec["resolution"][0]), int(spec["resolution"][1])
                fx = float(w_px) * float(spec["focal_length"]) / float(spec["horizontal_aperture"])
                K = np.array([[fx, 0.0, w_px / 2.0], [0.0, fx, h_px / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            else:
                K = np.asarray(cm.get_camera_intrinsics(cam_id, 0), dtype=np.float64).reshape(3, 3)
            if not np.all(np.isfinite(K)) or float(K[0, 0]) <= 0.0 or float(K[1, 1]) <= 0.0:
                raise ValueError(f"Invalid non-finite or non-positive pinhole intrinsics K for camera '{cam_name}'.")

            entry: Dict[str, Any] = {"camera_name": cam_name, "K": K}
            # Static workcell camera (e.g. cam_head, not mounted on a moving robot link):
            # strictly require calibrated workcell mount (pos, ori) — NEVER fabricate defaults.
            mount_link = getattr(cam_cfg, "mount_link", None)
            if not mount_link:
                raw_pos = getattr(cam_cfg, "pos", None)
                raw_ori = getattr(cam_cfg, "ori", None)
                if raw_pos is None or raw_ori is None:
                    raise ValueError(
                        f"Static workcell camera '{cam_name}' missing required calibrated pos/ori in camera_config."
                    )
                pos = np.asarray(raw_pos, dtype=np.float64).reshape(-1)
                ori = np.asarray(raw_ori, dtype=np.float64).reshape(-1)
                if pos.size != 3 or not np.all(np.isfinite(pos)):
                    raise ValueError(f"Static camera '{cam_name}' has invalid pos={raw_pos!r}.")
                if ori.size not in (3, 4) or not np.all(np.isfinite(ori)):
                    raise ValueError(f"Static camera '{cam_name}' has invalid ori={raw_ori!r}.")
                T_usd = np.eye(4, dtype=np.float64)
                if ori.size == 4:
                    if float(np.linalg.norm(ori)) < 1e-8:
                        raise ValueError(f"Static camera '{cam_name}' has zero-norm quaternion ori={raw_ori!r}.")
                    T_usd[:3, :3] = quat_wxyz_to_mat(ori)
                else:
                    # RoboDojo camera_manager calls euler_angles_to_quat(..., extrinsic=False) -> intrinsic "XYZ"
                    T_usd[:3, :3] = R.from_euler("XYZ", ori[:3], degrees=True).as_matrix()
                T_usd[:3, 3] = pos
                entry["T_world_cam"] = usd_cam_pose_to_opencv(T_usd)
                entry["is_static"] = True
            else:
                entry["is_static"] = False
            self._static_camera_calib[cam_name] = entry

    def reset(self, layout_id: int = 0) -> Dict[str, Any]:
        os.chdir(str(self.repo_dir))
        self.task_env.reset_layout(int(layout_id))
        self._build_static_camera_calibration()
        inst = ""
        detailed = ""
        try:
            inst = str(self.task_env.obs_manager.instruction[0] or "").strip()
        except Exception:
            inst = ""
        try:
            d = self.task_env.obs_manager.detailed_instruction[0]
            if d:
                detailed = str(d).strip()
        except Exception:
            detailed = ""
        if not inst:
            raise ValueError(
                f"RoboDojo task '{self.task_name}' (layout {layout_id}) returned an empty task instruction; "
                "refusing to synthesize an instruction from internal task ID."
            )
        return {
            "task_instruction": inst,
            "detailed_instruction": detailed,
            "layout_id": int(layout_id),
        }

    def get_target_arms(self) -> List[Dict[str, Any]]:
        """Return robot-only metadata for all target arms from calibrated mount config & joint encoders.

        Strictly avoids simulator body-pose telemetry (`body_link_pose_w` / `get_real_endpose`).
        """
        rm = self.task_env.robot_manager
        arms: List[Dict[str, Any]] = []
        owned_targets: List[Any] = []
        for robot in rm.robot_list:
            if getattr(robot, "type", "target") != "target":
                continue
            owned_targets.append(robot)
            raw_root_pos = getattr(robot, "default_root_pos", None)
            raw_root_rot = getattr(robot, "default_root_rot", None)
            if raw_root_pos is None or raw_root_rot is None:
                raise ValueError(
                    f"Target robot '{getattr(robot, 'arm_name', robot)}' missing required calibrated "
                    "default_root_pos / default_root_rot mount transform."
                )
            root_pos = np.asarray(raw_root_pos, dtype=np.float64).reshape(-1)
            root_quat = np.asarray(raw_root_rot, dtype=np.float64).reshape(-1)
            if root_pos.size != 3 or not np.all(np.isfinite(root_pos)):
                raise ValueError(f"Target robot '{robot.arm_name}' has invalid default_root_pos={raw_root_pos!r}.")
            if root_quat.size != 4 or not np.all(np.isfinite(root_quat)) or float(np.linalg.norm(root_quat)) < 1e-8:
                raise ValueError(f"Target robot '{robot.arm_name}' has invalid default_root_rot={raw_root_rot!r}.")
            init_qpos = np.asarray(rm.get_joint(robot, env_idx_list=[0])[0], dtype=np.float64)
            init_grip = np.asarray(rm.get_end_effector_real_val(robot, env_idx_list=[0])[0], dtype=np.float64)
            wrist_hand_eye = build_x5_wrist_hand_eye_cv()
            cam_list = getattr(robot, "camera", None) or []
            if isinstance(cam_list, (list, tuple)) and cam_list:
                c0 = cam_list[0]
                if isinstance(c0, Mapping):
                    c_pos = c0.get("pos")
                    c_ori = c0.get("ori")
                    if c_pos is None or c_ori is None:
                        raise ValueError(
                            f"Robot '{robot.arm_name}' wrist camera calibration missing explicit pos/ori."
                        )
                    wrist_hand_eye = build_x5_wrist_hand_eye_cv(
                        mount_pos=c_pos,
                        mount_ori_deg=c_ori,
                    )
            arms.append(
                {
                    "robot": robot,
                    "arm_name": str(robot.arm_name),
                    "gripper_name": str(robot.gripper_name),
                    "robot_name": str(robot.robot_name),
                    "base_pos_w": root_pos.copy(),
                    "base_quat_wxyz": root_quat.copy(),
                    "base_rot_w": quat_wxyz_to_mat(root_quat),
                    "gripper_bias": float(getattr(robot, "gripper_bias", DEFAULT_X5_GRIPPER_BIAS_M)),
                    "gripper_scale": tuple(float(v) for v in getattr(robot, "gripper_scale", DEFAULT_X5_GRIPPER_SCALE)),
                    "gripper_sign": float(getattr(robot, "gripper_move", {}).get("sign", 1.0)),
                    "gripper_mimic": tuple(float(v) for v in getattr(robot, "gripper_move", {}).get("mimic", [0, 1.0, 0.0])[1:3]),
                    "wrist_hand_eye_cv": wrist_hand_eye,
                    "init_qpos": init_qpos.copy(),
                    "init_gripper": init_grip.copy(),
                }
            )
        self._owned_target_robots = owned_targets
        return arms

    def get_arm_state(self, robot: Any) -> Dict[str, Any]:
        """Read ONLY robot joint encoders (arm joint positions & gripper finger encoders).

        Strictly zero simulator body-pose (`body_link_pose_w` / `get_real_endpose`) reads:
        all link and TCP poses are computed downstream purely via URDF forward kinematics.
        """
        rm = self.task_env.robot_manager
        qpos = np.asarray(rm.get_joint(robot, env_idx_list=[0])[0], dtype=np.float64)
        grip = np.asarray(rm.get_end_effector_real_val(robot, env_idx_list=[0])[0], dtype=np.float64)
        return {
            "qpos": qpos,
            "gripper_joints": grip,
        }

    def solve_curobo_ik(self, robot: Any, link6_pos_w: np.ndarray, link6_quat_wxyz: np.ndarray) -> Optional[np.ndarray]:
        """Invoke RoboDojo's robot-only URDF/cuRobo IK solver (zero scene objects)."""
        rm = self.task_env.robot_manager
        target_pose = np.concatenate([np.asarray(link6_pos_w, dtype=np.float64)[:3], np.asarray(link6_quat_wxyz, dtype=np.float64)[:4]]).tolist()
        try:
            res = rm.solve_ik(target_pose=target_pose, env_idx=0, robot=robot, trans="world")
            if isinstance(res, dict) and res.get("status") == "Success" and res.get("joint_value") is not None:
                return np.asarray(res["joint_value"], dtype=np.float64).reshape(-1)
        except Exception:
            pass
        return None

    def apply_joint_targets(
        self,
        arm_targets: Dict[str, Tuple[np.ndarray, np.ndarray]],
        *,
        interpolation_steps: Optional[int] = None,
        tick_reward_tracker: bool = False,
    ) -> None:
        """Interpolate joint + gripper targets strictly for owned `target` robots and advance physics.

        Never reads encoders of or issues commands to non-target robots in the scene.
        """
        from env.robot_manager.control_manager import MetaControl

        rm = self.task_env.robot_manager
        target_robots = list(self._owned_target_robots)
        if not target_robots:
            target_robots = [r for r in rm.robot_list if getattr(r, "type", "target") == "target"]
            self._owned_target_robots = list(target_robots)
        n_steps = max(1, int(self.collect_interval if interpolation_steps is None else interpolation_steps))
        interp_n = max(1, int(n_steps * 0.8))

        cur_arms: Dict[str, np.ndarray] = {}
        cur_grips: Dict[str, np.ndarray] = {}
        for robot in target_robots:
            aname = str(robot.arm_name)
            cur_arms[aname] = np.asarray(rm.get_joint(robot, env_idx_list=[0])[0], dtype=np.float64)
            cur_grips[aname] = np.asarray(rm.get_end_effector_real_val(robot, env_idx_list=[0])[0], dtype=np.float64)

        for step_i in range(n_steps):
            alpha = 1.0 if step_i >= interp_n else float(step_i + 1) / float(interp_n)
            ctrl_dict: Dict[str, Any] = {}
            for robot in target_robots:
                aname = str(robot.arm_name)
                gname = str(robot.gripper_name)
                if aname in arm_targets:
                    tgt_q, tgt_g = arm_targets[aname]
                    q_cmd = cur_arms[aname] + alpha * (np.asarray(tgt_q, dtype=np.float64) - cur_arms[aname])
                    g_cmd = cur_grips[aname] + alpha * (np.asarray(tgt_g, dtype=np.float64) - cur_grips[aname])
                else:
                    q_cmd = cur_arms[aname]
                    g_cmd = cur_grips[aname]
                ctrl_dict[rm.process_name(aname)] = {
                    "position": q_cmd.tolist(),
                    "velocity": [0.0] * int(q_cmd.size),
                }
                ctrl_dict[rm.process_name(gname)] = {
                    "position": g_cmd.tolist(),
                    "velocity": [0.0] * int(g_cmd.size),
                }
            meta = MetaControl(ctrl_dict)
            self.task_env.step([meta])
            self.task_env.sim_step(render=False)

        if tick_reward_tracker:
            # Write-only benchmark transition tracker (matching official eval_env.py:L458);
            # return value is None and reward state is NEVER read during policy execution.
            try:
                self.task_env.reward_manager.step(env_idx_list=[0])
            except Exception:
                pass

    def capture_cameras(self) -> Dict[str, Dict[str, Any]]:
        """Capture ONLY allowlisted RGB pixels, metric depth, and static pinhole intrinsics `K`.

        Strictly ZERO per-frame simulator camera world-pose reads (`get_world_pose` / `get_camera_extrinsics`)
        and ZERO `ObsManager.get_obs()` world_ee_state fetches. Static head-camera extrinsics come from
        one-time workcell mount calibration; moving wrist-camera extrinsics are computed in
        `RoboDojoHarnessEnv` purely from URDF joint-encoder FK * rigid hand-eye calibration.
        """
        self.task_env.obs_manager.render_for_capture()
        cm = self.task_env.camera_manager
        cap = self.task_env.capture_manager
        if cm is None or cap is None:
            raise RuntimeError("Camera/Capture manager unavailable in RoboDojo backend.")

        raw_data = cap.step(env_ids=[0])
        cam_names = list(cm.camera_names[0])
        out: Dict[str, Dict[str, Any]] = {}
        for cam_id, cam_name in enumerate(cam_names):
            cam_ann = raw_data[cam_id]
            rgb_entry = cam_ann.get("rgb") or cam_ann.get("rgba")
            if not rgb_entry:
                continue
            rgb_raw = rgb_entry[0]["data"]
            rgb = np.ascontiguousarray(rgb_raw[:, :, :3], dtype=np.uint8)
            h, w = int(rgb.shape[0]), int(rgb.shape[1])

            depth = None
            depth_entry = cam_ann.get("distance_to_image_plane") or cam_ann.get("depth")
            if depth_entry:
                d_raw = np.asarray(depth_entry[0]["data"], dtype=np.float32)
                if d_raw.ndim == 3 and d_raw.shape[-1] == 1:
                    d_raw = d_raw[:, :, 0]
                depth = np.ascontiguousarray(d_raw, dtype=np.float32)

            if cam_name not in self._static_camera_calib:
                raise ValueError(f"Camera '{cam_name}' missing static pinhole calibration entry.")
            calib = self._static_camera_calib[cam_name]
            K = np.asarray(calib["K"], dtype=np.float64).copy()
            cam_dict: Dict[str, Any] = {
                "camera_name": cam_name,
                "width": w,
                "height": h,
                "rgb": rgb,
                "depth": depth,
                "K": K,
            }
            if calib.get("is_static"):
                if "T_world_cam" not in calib:
                    raise ValueError(f"Static workcell camera '{cam_name}' missing calibrated T_world_cam.")
                cam_dict["T_world_cam"] = np.asarray(calib["T_world_cam"], dtype=np.float64).copy()
            out[cam_name] = cam_dict
        return out

    def evaluate_external_outcome(self) -> Dict[str, Any]:
        """Strictly external post-episode RoboDojo evaluation (`reward_manager.get_reward` + `get_score`)."""
        rm = self.task_env.reward_manager
        try:
            rm.step(env_idx_list=[0])
        except Exception:
            pass
        reward_lst = rm.get_reward(final_check=True)
        reward = float(reward_lst[0]) if reward_lst else 0.0
        score_lst = rm.get_score(reward_lst=reward_lst)
        score = float(score_lst[0]) if score_lst else (100.0 if reward >= 1.0 else 0.0)
        return {
            "success": bool(reward >= 1.0),
            "reward": reward,
            "score": score,
        }

    def close(self) -> None:
        try:
            self.task_env.close()
        except Exception:
            pass
        try:
            os.chdir(self._prev_cwd)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Unified Duck-Typed RoboDojoHarnessEnv (100% Skydive-RUA Core Compatible)
# ---------------------------------------------------------------------------
class RoboDojoHarnessEnv:
    """Unified RoboDojo environment adapter for Skydive-RUA (`allow_sim_oracle=False` mandatory default).

    Exposes the exact duck-typed contract expected by:
    - `VisualRGBDPerception` (`get_observation`, `check_ik_reachable`, `project_3d_to_agentview`)
    - `run_episode` & `run_episode_async_3clock` (`get_observation`, `step_controller`,
      `gateway_preview`, `interpolate_40hz`, `get_tcp_pose`, `tcp_pose`, `get_gripper_width`,
      `_get_tcp_pos_and_mat`, `get_safety_envelope`)
    - `SmoothHotSwapOTG` (`SafetyEnvelope` synced with `shoulder_pos_frame`, `workspace_bounds`, `z_table_safe`)
    - External evaluator `eval_robodojo.py` (`park_arms_home`, `check_success`, `get_task_score`,
      `evaluate_task_outcome`) — NEVER called inside the policy/control loop!
    """

    def __init__(
        self,
        task_name: str = "stack_bowls",
        *,
        layout_id: int = 0,
        env_cfg_type: str = "arx_x5",
        seed: int = 0,
        device_id: int = 0,
        robodojo_repo: Optional[str] = None,
        headless: bool = True,
        kit_args: str = "--/renderer/multiGpu/autoEnable=false",
        z_table_safe: float = Z_TABLE_SAFE,
        empty_grasp_width: float = EMPTY_GRASP_WIDTH,
        allow_sim_oracle: bool = False,
        enable_reward_tracker: bool = False,
        workspace_bounds: Optional[Mapping[str, Sequence[float]]] = None,
        task_instruction: Optional[str] = None,
        max_joint_step_rad: float = 0.25,
        backend: Optional[Any] = None,
    ) -> None:
        if allow_sim_oracle:
            raise ValueError(
                "RoboDojoHarnessEnv strictly enforces allow_sim_oracle=False (pure calibrated RGB-D + "
                "robot proprioception only; zero simulator object/state oracle allowed)."
            )
        self.task_name = str(task_name)
        self.layout_id = int(layout_id)
        self.env_cfg_type = str(env_cfg_type)
        self.seed = int(seed)
        self.device_id = int(device_id)
        self.robodojo_repo = robodojo_repo
        self.allow_sim_oracle: bool = False
        self._enable_reward_tracker: bool = bool(enable_reward_tracker)
        self._base_z_table_safe: float = float(z_table_safe)
        self.empty_grasp_width: float = float(empty_grasp_width)
        self.max_joint_step_rad: float = float(max(0.05, max_joint_step_rad))
        self.coordinate_frame: str = COORDINATE_FRAME_NAME
        self.frame_id: str = COORDINATE_FRAME_NAME
        self._explicit_task_instruction: Optional[str] = (
            str(task_instruction).strip() if task_instruction and str(task_instruction).strip() else None
        )

        self._user_workspace_bounds: Dict[str, Tuple[float, float]] = {}
        if isinstance(workspace_bounds, Mapping):
            for ax in ("x", "y"):
                if ax in workspace_bounds and len(workspace_bounds[ax]) == 2:
                    lo, hi = float(workspace_bounds[ax][0]), float(workspace_bounds[ax][1])
                    if lo < hi:
                        self._user_workspace_bounds[ax] = (lo, hi)

        self.workspace_x_bounds: Tuple[float, float] = self._user_workspace_bounds.get(
            "x", (-DEFAULT_MAX_COMBINED_REACH_M, DEFAULT_MAX_COMBINED_REACH_M)
        )
        self.workspace_y_bounds: Tuple[float, float] = self._user_workspace_bounds.get(
            "y", (-DEFAULT_MAX_COMBINED_REACH_M, DEFAULT_MAX_COMBINED_REACH_M)
        )
        self.workspace_z_max: float = DEFAULT_WORKSPACE_Z_MAX
        self.max_arm_reach_m: float = DEFAULT_MAX_COMBINED_REACH_M
        self.min_base_radius_m: float = X5_MIN_BASE_RADIUS_M

        if backend is not None:
            self._backend = backend
        else:
            self._backend = _LiveRoboDojoBackend(
                task_name=self.task_name,
                env_cfg_type=self.env_cfg_type,
                eval_seed=self.seed,
                device_id=self.device_id,
                robodojo_repo=self.robodojo_repo,
                headless=headless,
                kit_args=kit_args,
            )

        self.control_dt: float = float(getattr(self._backend, "control_dt", DEFAULT_CONTROL_DT_S))
        self.step_lim: int = int(getattr(self._backend, "step_lim", 800))

        # Calibrated frame & kinematics state (populated on reset)
        self.frame_origin = np.zeros(3, dtype=np.float64)
        self.frame_rot = np.eye(3, dtype=np.float64)
        self.shoulder_pos_frame = np.array([0.0, 0.0, X5_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
        self.table_z_world: float = 0.0
        self.support_plane_confidence: float = 0.0
        self.support_plane_residual_std: float = 0.0
        self.support_plane_uncertainty_m: float = 1.0
        self.support_plane_xy_extent_m: Tuple[float, float] = (0.0, 0.0)
        self.support_plane_xy_bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
        self.support_plane_normal: Tuple[float, float, float] = (0.0, 0.0, 1.0)
        self._support_patches: List[Dict[str, Any]] = []
        self._primary_support_cells: frozenset[Tuple[int, int]] = frozenset()
        self._primary_z_frame: float = 0.0
        self._primary_unc_m: float = 0.0
        self._last_depth_map: Optional[np.ndarray] = None
        self._last_robot_fk_pts_w: Optional[np.ndarray] = None
        self._support_plane_last_validated_step: int = -1
        self._support_plane_last_validated_mono: float = -1.0
        # Freshness budget depends strictly on physics/sensor control rate (never coupled to task step_lim)
        self.max_depth_validation_age_steps: int = max(40, int(round(8.0 / max(self.control_dt, 1e-3))))
        self.max_depth_validation_age_s: float = 60.0
        self.support_plane_valid: bool = False
        self._support_plane_valid: bool = False

        # Arm metadata & URDF kinematics
        self._arms: Dict[str, Dict[str, Any]] = {}
        self._arm_order: List[str] = []
        self._kinematics: Dict[str, X5Kinematics] = {}
        self._active_arm: str = "right"
        self._last_gripper_cmd: Dict[str, float] = {}
        self._last_target_qpos: Dict[str, np.ndarray] = {}
        self._arm_parking: Dict[str, bool] = {}

        # Cached camera calibration for head (`agentview`) camera
        self.agentview_w: int = 640
        self.agentview_h: int = 480
        self._K_av: Optional[np.ndarray] = None
        self._T_w_c_av: Optional[np.ndarray] = None
        self._T_f_c_av: Optional[np.ndarray] = None
        self._T_c_f_av: Optional[np.ndarray] = None

        self.task_instruction: str = self._explicit_task_instruction or ""
        self.language_instruction: str = self.task_instruction
        self.detailed_instruction: str = ""

        self._sim_steps_total: int = 0
        self._is_reset: bool = False
        self._ik_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Properties & Coordinate Frame Transforms (`world` <-> `robot_base`)
    # ------------------------------------------------------------------
    @property
    def active_arm(self) -> str:
        return self._active_arm

    @property
    def z_table_safe(self) -> float:
        """Exact live calibrated minimum safe tabletop height in `robot_base` frame."""
        return float(self._primary_z_frame + self._primary_unc_m + self._base_z_table_safe)

    @property
    def tcp_pose(self) -> List[float]:
        return self.get_tcp_pose()

    @property
    def control_freq(self) -> float:
        return 1.0 / max(float(self.control_dt), 1e-3)

    def world_to_frame(self, pts_world: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_world, dtype=np.float64)
        if arr.ndim == 1:
            return self.frame_rot.T @ (arr - self.frame_origin)
        return (arr - self.frame_origin[None, :]) @ self.frame_rot

    def frame_to_world(self, pts_frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_frame, dtype=np.float64)
        if arr.ndim == 1:
            return self.frame_rot @ arr + self.frame_origin
        return arr @ self.frame_rot.T + self.frame_origin[None, :]

    def _world_cam_to_frame_cam(self, T_w_c: np.ndarray) -> np.ndarray:
        T_f_c = np.eye(4, dtype=np.float64)
        T_f_c[:3, :3] = self.frame_rot.T @ T_w_c[:3, :3]
        T_f_c[:3, 3] = self.world_to_frame(T_w_c[:3, 3])
        return T_f_c

    def _arm_key_from_name(self, arm_name: str, idx: int) -> str:
        low = arm_name.lower()
        if "left" in low:
            return "left"
        if "right" in low:
            return "right"
        return "arm" if idx == 0 else f"arm_{idx}"

    # ------------------------------------------------------------------
    # Pure RGB-D Multi-Patch Horizontal Support Calibration (Zero Oracle)
    # ------------------------------------------------------------------
    @staticmethod
    def _grid_connected_components(
        xy: np.ndarray, cell_size: float = 0.03, min_cells: int = 4, min_pts: int = 16
    ) -> List[Tuple[np.ndarray, frozenset[Tuple[int, int]]]]:
        """Return ALL 8-connected 2D XY grid components meeting minimal tool-footprint support."""
        if xy.shape[0] < min_pts:
            return []
        ix = np.floor(xy[:, 0] / float(cell_size)).astype(np.int64)
        iy = np.floor(xy[:, 1] / float(cell_size)).astype(np.int64)
        cell_to_pts: Dict[Tuple[int, int], List[int]] = {}
        for idx in range(xy.shape[0]):
            cell = (int(ix[idx]), int(iy[idx]))
            cell_to_pts.setdefault(cell, []).append(idx)

        visited: set[Tuple[int, int]] = set()
        comps: List[Tuple[np.ndarray, frozenset[Tuple[int, int]]]] = []
        neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        for start in cell_to_pts:
            if start in visited:
                continue
            stack = [start]
            visited.add(start)
            comp_cells: List[Tuple[int, int]] = []
            comp_pts: List[int] = []
            while stack:
                cx, cy = stack.pop()
                comp_cells.append((cx, cy))
                comp_pts.extend(cell_to_pts[(cx, cy)])
                for dx, dy in neighbors:
                    nb = (cx + dx, cy + dy)
                    if nb in cell_to_pts and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            if len(comp_cells) >= min_cells and len(comp_pts) >= min_pts:
                comps.append((np.asarray(comp_pts, dtype=np.int64), frozenset(comp_cells)))
        return comps

    def _estimate_support_plane_z_from_rgbd(
        self,
        base_pos_w: np.ndarray,
        base_rot_w: np.ndarray,
        K_av: np.ndarray,
        T_w_c_av: np.ndarray,
        depth_up: Optional[np.ndarray],
        arm_mounts_w: Optional[List[Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]]] = None,
    ) -> Tuple[
        float,
        float,
        float,
        float,
        Tuple[float, float],
        Tuple[Tuple[float, float], Tuple[float, float]],
        Tuple[float, float, float],
        List[Dict[str, Any]],
        bool,
    ]:
        """Detect ALL valid connected horizontal support patches across the full URDF 3D reach volume.

        Pure real-robot RGB-D geometry (zero arbitrary vertical cutoffs or table-size assumptions):
        1. Filters 3D depth points strictly to the union of per-arm calibrated URDF 3D reach
           spheres minus per-mount base cylinders and initial FK robot link keepout spheres.
        2. Clusters candidate height slices across the FULL reachable Z range into 8-connected 2D
           grid patches (minimal tool-footprint support), verifying local PCA normal (`|n_z|>=0.98`)
           and held-out plane residual (`std<=6mm`, `unc<=4mm`).
        3. Retains ALL valid patches for exact per-(x,y) local clearance enforcement (`local_safe_z`)
           and selects the central reachable patch (purely by kinematic workspace proximity) as the
           frame-origin height reference; fails closed if zero valid horizontal patches exist.
        """
        fail_ret = (
            float(base_pos_w[2]),
            0.0,
            1.0,
            1.0,
            (0.0, 0.0),
            ((0.0, 0.0), (0.0, 0.0)),
            (0.0, 0.0, 1.0),
            [],
            False,
        )
        if depth_up is None:
            return fail_ret

        step = 4
        ds = np.asarray(depth_up, dtype=np.float64)[::step, ::step]
        h_s, w_s = ds.shape
        us = (np.arange(w_s, dtype=np.float64) * step)[None, :]
        vs = (np.arange(h_s, dtype=np.float64) * step)[:, None]
        valid = np.isfinite(ds) & (ds > 0.15) & (ds < 5.0)
        if int(np.count_nonzero(valid)) < 20:
            return fail_ret

        fx, fy = float(K_av[0, 0]), float(K_av[1, 1])
        cx, cy = float(K_av[0, 2]), float(K_av[1, 2])
        z_c = ds[valid]
        x_c = (us.repeat(h_s, axis=0)[valid] - cx) * z_c / fx
        y_c = (vs.repeat(w_s, axis=1)[valid] - cy) * z_c / fy
        pts_c = np.stack([x_c, y_c, z_c], axis=-1)
        pts_w = pts_c @ T_w_c_av[:3, :3].T + T_w_c_av[:3, 3][None, :]
        pts_b = (pts_w - base_pos_w[None, :]) @ base_rot_w

        # Filter strictly to union of per-arm calibrated URDF 3D reach spheres minus robot keepouts
        if arm_mounts_w:
            in_reach = np.zeros(pts_w.shape[0], dtype=bool)
            keepout = np.zeros(pts_w.shape[0], dtype=bool)
            reach_vals: List[float] = []
            for bpos_i, sh_w_i, reach_i, fk_pts_i in arm_mounts_w:
                reach_vals.append(float(reach_i))
                in_reach |= np.linalg.norm(pts_w - sh_w_i[None, :], axis=1) <= float(reach_i)
                keepout |= np.hypot(pts_w[:, 0] - bpos_i[0], pts_w[:, 1] - bpos_i[1]) < self.min_base_radius_m
                for lp in fk_pts_i:
                    keepout |= np.linalg.norm(pts_w - lp[None, :], axis=1) < 0.075
            ws_mask = in_reach & (~keepout)
            ref_reach = float(max(reach_vals))
        else:
            sh_b = np.array([0.0, 0.0, X5_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
            sh_dist = np.linalg.norm(pts_b - sh_b[None, :], axis=1)
            xy_rad = np.hypot(pts_b[:, 0], pts_b[:, 1])
            ws_mask = (xy_rad >= self.min_base_radius_m) & (sh_dist <= X5_SINGLE_ARM_MAX_REACH_M)
            ref_reach = float(X5_SINGLE_ARM_MAX_REACH_M)

        if "x" in self._user_workspace_bounds:
            ux = self._user_workspace_bounds["x"]
            ws_mask &= (pts_b[:, 0] >= ux[0]) & (pts_b[:, 0] <= ux[1])
        if "y" in self._user_workspace_bounds:
            uy = self._user_workspace_bounds["y"]
            ws_mask &= (pts_b[:, 1] >= uy[0]) & (pts_b[:, 1] <= uy[1])

        pts_w_ws = pts_w[ws_mask]
        pts_b_ws = pts_b[ws_mask]
        z_ws = pts_w_ws[:, 2]
        if z_ws.size < 20:
            return fail_ret

        # Scan candidate horizontal slices across the FULL reachable Z range (no vertical cutoff!)
        quantiles = np.linspace(2.0, 98.0, 60)
        raw_zs = np.percentile(z_ws, quantiles)
        cand_zs: List[float] = []
        for zv in raw_zs:
            if not cand_zs or abs(float(zv) - cand_zs[-1]) >= 0.008:
                cand_zs.append(float(zv))

        tol = 0.006
        cell_size = 0.03
        n_tot = float(z_ws.size)
        raw_patches: List[Dict[str, Any]] = []

        for z0 in cand_zs:
            slice_idx = np.flatnonzero(np.abs(z_ws - z0) <= tol)
            if slice_idx.size < 16:
                continue
            comps = self._grid_connected_components(
                pts_b_ws[slice_idx, :2], cell_size=cell_size, min_cells=4, min_pts=16
            )
            for local_idx, cells in comps:
                comp_idx = slice_idx[local_idx]
                p_comp_w = pts_w_ws[comp_idx]
                p_comp_b = pts_b_ws[comp_idx]
                p_fit = p_comp_w[0::2]
                p_hold = p_comp_w[1::2]
                if p_fit.shape[0] < 8 or p_hold.shape[0] < 8:
                    continue

                mu_fit = np.mean(p_fit, axis=0)
                _, _, vt = np.linalg.svd(p_fit - mu_fit[None, :], full_matrices=False)
                normal = vt[-1].astype(np.float64)
                if normal[2] < 0.0:
                    normal = -normal
                if float(normal[2]) < 0.98:
                    continue

                r_hold = (p_hold - mu_fit[None, :]) @ normal
                resid_std = float(np.std(r_hold))
                height_unc = float(1.96 * resid_std / math.sqrt(float(p_hold.shape[0])) + 0.5 * resid_std)
                if resid_std > 0.006 or height_unc > 0.004:
                    continue

                z_med = float(np.median(p_comp_w[:, 2]))
                span_x = float(np.percentile(p_comp_b[:, 0], 95) - np.percentile(p_comp_b[:, 0], 5))
                span_y = float(np.percentile(p_comp_b[:, 1], 95) - np.percentile(p_comp_b[:, 1], 5))
                xy_bounds = (
                    (round(float(np.min(p_comp_b[:, 0])), 3), round(float(np.max(p_comp_b[:, 0])), 3)),
                    (round(float(np.min(p_comp_b[:, 1])), 3), round(float(np.max(p_comp_b[:, 1])), 3)),
                )
                raw_patches.append(
                    {
                        "z_world": z_med,
                        "n_comp": int(comp_idx.size),
                        "inlier_ratio": float(comp_idx.size) / n_tot,
                        "cell_size": cell_size,
                        "grid_cells": cells,
                        "area_m2": float(len(cells)) * (cell_size * cell_size),
                        "resid_std": resid_std,
                        "height_unc": height_unc,
                        "xy_span": (round(span_x, 3), round(span_y, 3)),
                        "xy_bounds": xy_bounds,
                        "normal": (round(float(normal[0]), 5), round(float(normal[1]), 5), round(float(normal[2]), 5)),
                    }
                )

        if not raw_patches:
            return fail_ret

        # Deduplicate patches belonging to the same elevation & overlapping XY footprint
        # Conservatively preserve max(z_a, z_b) + merge elevation spread so ledges never erode clearance
        raw_patches.sort(key=lambda d: (d["area_m2"], d["n_comp"]), reverse=True)
        patches: List[Dict[str, Any]] = []
        for cand in raw_patches:
            merged = False
            for ex in patches:
                if abs(cand["z_world"] - ex["z_world"]) <= 0.015 and not cand["grid_cells"].isdisjoint(ex["grid_cells"]):
                    dz_merge = abs(float(cand["z_world"]) - float(ex["z_world"]))
                    ex["z_world"] = max(float(ex["z_world"]), float(cand["z_world"]))
                    ex["grid_cells"] = ex["grid_cells"] | cand["grid_cells"]
                    ex["area_m2"] = float(len(ex["grid_cells"])) * (cell_size * cell_size)
                    ex["height_unc"] = max(float(ex["height_unc"]), float(cand["height_unc"])) + 0.5 * dz_merge
                    ex["resid_std"] = max(float(ex["resid_std"]), float(cand["resid_std"]))
                    merged = True
                    break
            if not merged:
                patches.append(dict(cand))

        # Select frame-origin reference patch purely by 3D proximity-weighted cell density around
        # the calibrated arms' own URDF encoder-FK centroid (ZERO magic forward-offset or height bias!)
        if arm_mounts_w:
            fk_tip_pts_w = [fk_pts[-1] for _, _, _, fk_pts in arm_mounts_w if fk_pts]
            fk_centroid_w = (
                np.mean(np.stack(fk_tip_pts_w, axis=0), axis=0)
                if fk_tip_pts_w
                else np.mean(np.stack([sh for _, sh, _, _ in arm_mounts_w], axis=0), axis=0)
            )
            fk_centroid_b = (fk_centroid_w - base_pos_w) @ base_rot_w
        else:
            fk_centroid_b = np.array([0.0, 0.0, X5_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
            fk_centroid_w = base_pos_w + base_rot_w @ fk_centroid_b
        sigma2 = max(0.04, (0.30 * ref_reach) ** 2)

        def _central_score(patch: Dict[str, Any]) -> float:
            cs = float(patch["cell_size"])
            dz = float(patch["z_world"]) - float(fk_centroid_w[2])
            total = 0.0
            for gx, gy in patch["grid_cells"]:
                cx_m = (gx + 0.5) * cs
                cy_m = (gy + 0.5) * cs
                d2 = (cx_m - float(fk_centroid_b[0])) ** 2 + (cy_m - float(fk_centroid_b[1])) ** 2 + dz * dz
                total += math.exp(-d2 / (2.0 * sigma2))
            return total

        primary = max(patches, key=_central_score)
        z_origin = float(primary["z_world"])
        for p in patches:
            p["z_frame"] = float(p["z_world"]) - z_origin
            p["uncertainty_m"] = float(p["height_unc"])
            p["is_primary"] = p is primary

        return (
            z_origin,
            round(float(primary["inlier_ratio"]), 3),
            round(float(primary["resid_std"]), 5),
            round(float(primary["height_unc"]), 5),
            primary["xy_span"],
            primary["xy_bounds"],
            primary["normal"],
            patches,
            True,
        )

    def _build_current_arm_mounts_w(self, *, use_init_qpos: bool = False) -> List[Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]]:
        """Build per-arm calibrated URDF reach envelopes and live FK robot-body keepout spheres.

        Includes all URDF link origins, inter-link segment midpoints, fingertip TCP, and the rigid
        wrist-camera housing (`link6 -> camera_joint`) strictly from joint encoders + URDF FK so the
        robot's own arm/wrist housing never creates spurious obstacles or self-occlusions in `D(u,v)`.
        """
        arm_mounts_w: List[Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]] = []
        all_fk_pts: List[np.ndarray] = []
        for key in self._arm_order:
            info = self._arms[key]
            bpos_i = np.asarray(info["base_pos_w"], dtype=np.float64)
            brot_i = np.asarray(info["base_rot_w"], dtype=np.float64)
            sh_w_i = bpos_i + brot_i @ np.array([0.0, 0.0, X5_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
            if use_init_qpos:
                q_curr = info["init_qpos"]
            else:
                q_curr = self._backend.get_arm_state(info["robot"])["qpos"]
            p_l6_b, R_l6_b, origins_b = self._kinematics[key].fk_base(q_curr)
            link_pts_w = [brot_i @ p_b + bpos_i for p_b in origins_b]
            fk_pts_w: List[np.ndarray] = list(link_pts_w)
            # Add inter-link segment midpoints to cover continuous arm tubes
            for a, b in zip(link_pts_w[:-1], link_pts_w[1:]):
                fk_pts_w.append(0.5 * (a + b))
            # Add URDF wrist camera housing (`camera_joint`: [0.0845, 0.0, 0.05] in link6 frame)
            p_cam_b = p_l6_b + R_l6_b @ np.array([0.0845, 0.0, 0.05], dtype=np.float64)
            fk_pts_w.append(brot_i @ p_cam_b + bpos_i)
            # Append fingertip TCP last so `fk_pts[-1]` remains the exact calibrated TCP for FK centroid
            fk_pts_w.append(link_pts_w[-1])
            all_fk_pts.extend(fk_pts_w)
            arm_mounts_w.append((bpos_i, sh_w_i, float(self._kinematics[key].max_reach_from_shoulder_m), fk_pts_w))
        self._last_robot_fk_pts_w = np.stack(all_fk_pts, axis=0) if all_fk_pts else None
        return arm_mounts_w

    def _revoke_support_calibration(self) -> None:
        """Atomically revoke support-plane authorization before any reset/capture/revalidation."""
        self.support_plane_valid = False
        self._support_plane_valid = False
        self._support_patches = []
        self._last_depth_map = None

    def _refresh_support_patches_from_live_depth(self, depth_up: Optional[np.ndarray]) -> None:
        """Atomically revoke and revalidate calibrated support by XY footprint correspondence.

        Keeps the initial coordinate-frame origin stable while tracking the live measured elevation
        of the XY-matched primary support patch (`_primary_z_frame`). Always revokes authorization
        FIRST so any capture/fit exception or lost XY correspondence strictly fails closed.
        """
        self._revoke_support_calibration()
        if depth_up is None or self._K_av is None or self._T_w_c_av is None or not self._primary_support_cells:
            return

        mean_base_w = np.array([self.frame_origin[0], self.frame_origin[1], self.table_z_world], dtype=np.float64)
        arm_mounts_w = self._build_current_arm_mounts_w(use_init_qpos=False)
        (
            _z_now,
            conf,
            resid,
            unc,
            xy_ext,
            xy_bounds,
            plane_normal,
            patches_now,
            valid_now,
        ) = self._estimate_support_plane_z_from_rgbd(
            mean_base_w,
            self.frame_rot,
            self._K_av,
            self._T_w_c_av,
            depth_up,
            arm_mounts_w=arm_mounts_w,
        )
        if not valid_now or not patches_now:
            return

        # Match live primary patch strictly by XY footprint overlap (never blind Z-window matching!)
        best_match: Optional[Dict[str, Any]] = None
        best_overlap = 0
        min_ref_cells = max(4, int(math.ceil(0.20 * len(self._primary_support_cells))))
        for p in patches_now:
            ov = len(p["grid_cells"] & self._primary_support_cells)
            if ov >= min_ref_cells and ov > best_overlap:
                best_overlap = ov
                best_match = p

        if best_match is None:
            return

        live_z_frame = float(best_match["z_world"]) - self.table_z_world
        # Large abrupt vertical shift (> 5cm) invalidates the calibrated table-relative frame -> fail closed
        if abs(live_z_frame) > 0.05:
            return

        for p in patches_now:
            p["z_frame"] = float(p["z_world"]) - self.table_z_world
            p["uncertainty_m"] = float(p["height_unc"])
            p["is_primary"] = p is best_match

        self._primary_z_frame = live_z_frame
        self._primary_unc_m = float(best_match["uncertainty_m"])
        self.support_plane_confidence = float(conf)
        self.support_plane_residual_std = float(resid)
        self.support_plane_uncertainty_m = float(unc)
        self.support_plane_xy_extent_m = (float(xy_ext[0]), float(xy_ext[1]))
        self.support_plane_xy_bounds = xy_bounds
        self.support_plane_normal = plane_normal
        self._support_patches = patches_now
        self._last_depth_map = np.asarray(depth_up, dtype=np.float32).copy()
        self._support_plane_last_validated_step = int(self._sim_steps_total)
        self._support_plane_last_validated_mono = float(time.monotonic())
        self.support_plane_valid = True
        self._support_plane_valid = True

    def _try_auto_refresh_stale_depth(self) -> bool:
        """Auto-reacquire a fresh live head depth frame when bounded validation age expires mid-macro."""
        self._revoke_support_calibration()
        try:
            cams = self._backend.capture_cameras()
            head_raw = self._pick_head_camera(cams)
            cam_av = self._build_camera_meta(head_raw)
            self._K_av = cam_av["K"].copy()
            self._T_w_c_av = cam_av["T_world_cam"].copy()
            self._T_f_c_av = cam_av["T_frame_cam"].copy()
            self._T_c_f_av = cam_av["T_cam_frame"].copy()
            self._refresh_support_patches_from_live_depth(head_raw.get("depth"))
            return bool(self._support_plane_valid)
        except Exception:
            self._revoke_support_calibration()
            return False

    def _check_fresh_support_calibration_error(self, *, allow_auto_refresh: bool = True) -> Optional[str]:
        if not self._support_plane_valid:
            return (
                "support_plane_uncalibrated: RGB-D support plane validation failed "
                "(missing/corrupted depth or lost XY support correspondence); refusing actuation."
            )
        age = int(self._sim_steps_total) - int(self._support_plane_last_validated_step)
        age_s = (
            float(time.monotonic()) - float(self._support_plane_last_validated_mono)
            if self._support_plane_last_validated_mono >= 0.0
            else float("inf")
        )
        if (
            self._support_plane_last_validated_step < 0
            or age > int(self.max_depth_validation_age_steps)
            or age_s > float(self.max_depth_validation_age_s)
        ):
            if allow_auto_refresh and self._try_auto_refresh_stale_depth():
                return None
            self._revoke_support_calibration()
            return (
                f"support_plane_stale: depth validation age {age} steps / {age_s:.1f}s exceeded "
                f"budget ({int(self.max_depth_validation_age_steps)} steps / {float(self.max_depth_validation_age_s):.1f}s) "
                "and live RGB-D revalidation failed; refusing actuation."
            )
        return None

    def _ensure_fresh_support_calibration(self, *, allow_auto_refresh: bool = True) -> None:
        err = self._check_fresh_support_calibration_error(allow_auto_refresh=allow_auto_refresh)
        if err is not None:
            raise RuntimeError(err)

    @staticmethod
    def _patch_covers_xy(patch: Dict[str, Any], x: float, y: float, pad_r: float) -> bool:
        cs = float(patch["cell_size"])
        rad = max(1, int(math.ceil(pad_r / cs)))
        gx = int(math.floor(float(x) / cs))
        gy = int(math.floor(float(y) / cs))
        cells = patch["grid_cells"]
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                if (gx + dx, gy + dy) in cells:
                    return True
        return False

    def check_local_clearance(
        self,
        x: float,
        y: float,
        z: float,
        z_min_override: Optional[float] = None,
    ) -> Optional[str]:
        """Enforce calibrated live RGB-D support-plane floor clearance (`z >= live_floor_z`).

        Honest real-robot safety boundary:
        - Over the calibrated primary support surface (or any covering calibrated lower support
          patch), enforces `z >= live_support_z + unc + base_clearance`, synchronized to the
          millimeter with `self.z_table_safe`, `obs["z_table_safe"]`, and `get_safety_envelope()`.
        - Does NOT apply ad-hoc single-viewpoint ray-penetration thresholds inside the controller
          (which falsely reject valid oblique grasps/pushes on rigid objects); 3D grasp and
          obstacle-free approach geometry is planned upstream by `VisualRGBDPerception` + VLM,
          while hardware-equivalent joint-tracking effort stops (`force_exceeded`) guard contacts.
        """
        margin = float(self._base_z_table_safe)
        eps = 1e-6
        live_primary_z = float(self._primary_z_frame)
        live_primary_unc = float(self._primary_unc_m)
        pad_r = 0.5 * DEFAULT_X5_MAX_GRIPPER_WIDTH_M

        covering_primary = False
        covering_lower: List[Dict[str, Any]] = []
        for p in self._support_patches:
            if not self._patch_covers_xy(p, x, y, pad_r):
                continue
            zf = float(p["z_frame"])
            if p.get("is_primary") or abs(zf - live_primary_z) <= 0.015:
                covering_primary = True
            elif zf < (live_primary_z - 0.015):
                covering_lower.append(p)

        if covering_primary or not covering_lower:
            floor_z = live_primary_z + live_primary_unc + margin
        else:
            floor_z = max(float(p["z_frame"]) + float(p["uncertainty_m"]) for p in covering_lower) + margin

        if z_min_override is not None:
            floor_z = max(floor_z, float(z_min_override))

        if float(z) < (floor_z - eps):
            return (
                f"z={z:.4f}m violates tabletop safety floor z_min={floor_z:.4f}m "
                f"at (x={x:.3f}, y={y:.3f})."
            )
        return None

    def _calibrate_frame_and_kinematics(self, cams: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        """Calibrate unified `robot_base` frame from robot mounting poses + head RGB-D support plane."""
        arm_list = self._backend.get_target_arms()
        if not arm_list:
            raise RuntimeError("RoboDojo backend returned zero target robot arms.")

        self._arms.clear()
        self._arm_order.clear()
        self._kinematics.clear()
        self._last_gripper_cmd.clear()
        self._last_target_qpos.clear()
        self._arm_parking.clear()

        base_positions: List[np.ndarray] = []
        yaw_sins: List[float] = []
        yaw_coss: List[float] = []
        for idx, info in enumerate(arm_list):
            key = self._arm_key_from_name(str(info["arm_name"]), idx)
            self._arms[key] = dict(info)
            self._arm_order.append(key)
            self._kinematics[key] = X5Kinematics(
                gripper_bias=float(info.get("gripper_bias", DEFAULT_X5_GRIPPER_BIAS_M))
            )
            self._last_gripper_cmd[key] = 1.0  # start open
            self._last_target_qpos[key] = np.asarray(info["init_qpos"], dtype=np.float64).copy()
            self._arm_parking[key] = False

            if "base_pos_w" not in info or "base_rot_w" not in info:
                raise ValueError(f"Arm '{key}' missing required calibrated base_pos_w / base_rot_w transform.")
            bpos = np.asarray(info["base_pos_w"], dtype=np.float64).reshape(-1)
            brot = np.asarray(info["base_rot_w"], dtype=np.float64)
            if bpos.size != 3 or not np.all(np.isfinite(bpos)):
                raise ValueError(f"Arm '{key}' has non-finite or invalid base_pos_w={info['base_pos_w']!r}.")
            if brot.shape != (3, 3) or not np.all(np.isfinite(brot)) or not np.allclose(brot.T @ brot, np.eye(3), atol=1e-3):
                raise ValueError(f"Arm '{key}' has invalid non-orthonormal base_rot_w.")
            base_positions.append(bpos)
            # Extract planar heading of robot base +X in world XY
            yaw = math.atan2(float(brot[1, 0]), float(brot[0, 0]))
            yaw_sins.append(math.sin(yaw))
            yaw_coss.append(math.cos(yaw))

        self._active_arm = "right" if "right" in self._arms else self._arm_order[0]

        mean_base_w = np.mean(np.stack(base_positions, axis=0), axis=0)
        mean_yaw = math.atan2(float(np.mean(yaw_sins)), float(np.mean(yaw_coss)))
        self.frame_rot = R.from_euler("z", mean_yaw).as_matrix()

        if cams is None:
            cams = self._backend.capture_cameras()
        head_cam = self._pick_head_camera(cams)
        if "K" not in head_cam or "T_world_cam" not in head_cam or head_cam["T_world_cam"] is None:
            raise ValueError(
                f"Head camera '{head_cam.get('camera_name')}' missing required calibrated K or T_world_cam."
            )
        self.agentview_w = int(head_cam["width"])
        self.agentview_h = int(head_cam["height"])
        self._K_av = np.asarray(head_cam["K"], dtype=np.float64).copy()
        self._T_w_c_av = np.asarray(head_cam["T_world_cam"], dtype=np.float64).copy()
        if (
            self._K_av.shape != (3, 3)
            or not np.all(np.isfinite(self._K_av))
            or float(self._K_av[0, 0]) <= 0.0
            or float(self._K_av[1, 1]) <= 0.0
        ):
            raise ValueError("Head camera pinhole intrinsics K is invalid or non-finite.")
        if (
            self._T_w_c_av.shape != (4, 4)
            or not np.all(np.isfinite(self._T_w_c_av))
            or not np.allclose(self._T_w_c_av[:3, :3].T @ self._T_w_c_av[:3, :3], np.eye(3), atol=1e-3)
            or not np.allclose(self._T_w_c_av[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
        ):
            raise ValueError("Head camera calibrated extrinsics T_world_cam is not a valid finite SE(3) transform.")

        # Build per-arm calibrated reach envelopes & initial FK keepout points in world frame
        arm_mounts_w = self._build_current_arm_mounts_w(use_init_qpos=True)

        # Strictly require live calibrated RGB-D connected horizontal support-plane estimation (never bypass!)
        (
            z_plane,
            conf,
            resid,
            unc,
            xy_ext,
            xy_bounds,
            plane_normal,
            patches,
            valid,
        ) = self._estimate_support_plane_z_from_rgbd(
            mean_base_w,
            self.frame_rot,
            self._K_av,
            self._T_w_c_av,
            head_cam.get("depth"),
            arm_mounts_w=arm_mounts_w,
        )
        self.table_z_world = float(z_plane)
        self.support_plane_confidence = float(conf)
        self.support_plane_residual_std = float(resid)
        self.support_plane_uncertainty_m = float(unc)
        self.support_plane_xy_extent_m = (float(xy_ext[0]), float(xy_ext[1]))
        self.support_plane_xy_bounds = xy_bounds
        self.support_plane_normal = plane_normal
        self._support_patches = patches
        primary_list = [p for p in patches if p.get("is_primary")]
        self._primary_support_cells = primary_list[0]["grid_cells"] if primary_list else frozenset()
        self._primary_z_frame = 0.0
        self._primary_unc_m = float(primary_list[0]["uncertainty_m"]) if primary_list else float(unc)
        head_depth = head_cam.get("depth")
        self._last_depth_map = (
            np.asarray(head_depth, dtype=np.float32).copy() if (valid and head_depth is not None) else None
        )
        self._support_plane_last_validated_step = 0 if valid else -1
        self._support_plane_last_validated_mono = float(time.monotonic()) if valid else -1.0
        self.support_plane_valid = bool(valid)
        self._support_plane_valid = bool(valid)

        self.frame_origin = np.array(
            [float(mean_base_w[0]), float(mean_base_w[1]), float(self.table_z_world)],
            dtype=np.float64,
        )

        # Compute each arm's shoulder position in unified `robot_base` frame and derive symmetric reach bounds
        shoulder_pts: List[np.ndarray] = []
        for key in self._arm_order:
            info = self._arms[key]
            sh_w = np.asarray(info["base_pos_w"], dtype=np.float64) + np.asarray(
                info["base_rot_w"], dtype=np.float64
            ) @ np.array([0.0, 0.0, X5_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
            sh_f = self.world_to_frame(sh_w)
            info["shoulder_pos_frame"] = sh_f
            info["base_pos_frame"] = self.world_to_frame(info["base_pos_w"])
            shoulder_pts.append(sh_f)
        sh_arr = np.stack(shoulder_pts, axis=0)
        self.shoulder_pos_frame = np.mean(sh_arr, axis=0)

        # Symmetric kinematic workspace bounds strictly from calibrated shoulder mounts + exact URDF reach bound
        # (intersected with explicit user-supplied workspace_bounds only when provided)
        max_single_reach = float(
            max(self._kinematics[k].max_reach_from_shoulder_m for k in self._arm_order)
        )
        kin_x = (
            float(np.min(sh_arr[:, 0]) - max_single_reach),
            float(np.max(sh_arr[:, 0]) + max_single_reach),
        )
        kin_y = (
            float(np.min(sh_arr[:, 1]) - max_single_reach),
            float(np.max(sh_arr[:, 1]) + max_single_reach),
        )
        if "x" in self._user_workspace_bounds:
            ux = self._user_workspace_bounds["x"]
            self.workspace_x_bounds = (max(kin_x[0], ux[0]), min(kin_x[1], ux[1]))
        else:
            self.workspace_x_bounds = kin_x
        if "y" in self._user_workspace_bounds:
            uy = self._user_workspace_bounds["y"]
            self.workspace_y_bounds = (max(kin_y[0], uy[0]), min(kin_y[1], uy[1]))
        else:
            self.workspace_y_bounds = kin_y
        max_sh_offset = float(np.max(np.linalg.norm(sh_arr - self.shoulder_pos_frame[None, :], axis=1)))
        self.max_arm_reach_m = float(max_sh_offset + max_single_reach)
        self.workspace_z_max = float(np.max(sh_arr[:, 2]) + max_single_reach)

        self._T_f_c_av = self._world_cam_to_frame_cam(self._T_w_c_av)
        self._T_c_f_av = np.linalg.inv(self._T_f_c_av)

    def _pick_head_camera(self, cams: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        for name in ("cam_head", "agentview", "third_person", "head"):
            if name in cams:
                return cams[name]
        if not cams:
            raise RuntimeError("No cameras returned by RoboDojo backend.")
        return next(iter(cams.values()))

    def _pick_wrist_camera(self, cams: Dict[str, Dict[str, Any]], arm_key: str) -> Optional[Dict[str, Any]]:
        if arm_key == "left":
            for name in ("cam_left_wrist", "left_wrist", "cam_wrist", "wrist"):
                if name in cams:
                    return cams[name]
        elif arm_key == "right":
            for name in ("cam_right_wrist", "right_wrist", "cam_wrist", "wrist"):
                if name in cams:
                    return cams[name]
        for name in ("cam_wrist", "wrist", "cam_right_wrist", "cam_left_wrist"):
            if name in cams:
                return cams[name]
        return None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def reset(self, layout_id: Optional[int] = None, init_state_id: Optional[int] = None) -> Dict[str, Any]:
        """Reset RoboDojo scene to official eval layout and calibrate cameras + support plane."""
        # Atomically revoke previous calibration FIRST so any exception during reset/capture fails closed
        self._revoke_support_calibration()
        self._primary_support_cells = frozenset()
        self._primary_z_frame = 0.0
        self._primary_unc_m = 0.0
        self._support_plane_last_validated_step = -1
        self._support_plane_last_validated_mono = -1.0
        self._is_reset = False

        lid = self.layout_id
        if layout_id is not None:
            lid = int(layout_id)
        elif init_state_id is not None:
            lid = int(init_state_id)
        self.layout_id = lid

        meta = self._backend.reset(layout_id=lid)
        raw_inst = str(meta.get("task_instruction") or "").strip() or (self._explicit_task_instruction or "")
        if not raw_inst:
            raise ValueError(
                f"Missing non-empty task instruction after resetting task '{self.task_name}' (layout {lid}); "
                "refusing to synthesize instruction text from internal task ID."
            )
        self.task_instruction = raw_inst
        self.language_instruction = self.task_instruction
        self.detailed_instruction = str(meta.get("detailed_instruction") or "").strip()

        cams = self._backend.capture_cameras()
        self._calibrate_frame_and_kinematics(cams=cams)
        self._sim_steps_total = 0
        self._is_reset = True
        return self.get_observation(render_depth=True, render_wrist=True)

    def close(self) -> None:
        try:
            self._backend.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Robot Proprioception (Pure Robot-Only Encoders & FK)
    # ------------------------------------------------------------------
    def _get_arm_tcp_pos_and_mat(self, arm_key: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Compute fingertip TCP `(pos_f, R_f)` strictly via URDF encoder FK + calibrated mount transform."""
        key = self._active_arm if arm_key is None else arm_key
        info = self._arms[key]
        st = self._backend.get_arm_state(info["robot"])
        p_l6_b, R_l6_b, _ = self._kinematics[key].fk_base(st["qpos"])
        bpos = np.asarray(info["base_pos_w"], dtype=np.float64)
        brot = np.asarray(info["base_rot_w"], dtype=np.float64)
        p_l6_w = brot @ p_l6_b + bpos
        R_l6_w = brot @ R_l6_b
        p_tcp_w, R_tcp_w = link6_to_tcp_pose(
            p_l6_w,
            R_l6_w,
            gripper_bias=float(info["gripper_bias"]),
        )
        p_tcp_f = self.world_to_frame(p_tcp_w)
        R_tcp_f = self.frame_rot.T @ R_tcp_w
        return p_tcp_f, R_tcp_f

    def _get_tcp_pos_and_mat(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._get_arm_tcp_pos_and_mat(self._active_arm)

    def get_tcp_pose(self, arm_key: Optional[str] = None) -> List[float]:
        pos_f, R_f = self._get_arm_tcp_pos_and_mat(arm_key)
        euler = rot_to_euler_xyz_canonical(R_f)
        return [
            round(float(pos_f[0]), 5),
            round(float(pos_f[1]), 5),
            round(float(pos_f[2]), 5),
            round(float(euler[0]), 5),
            round(float(euler[1]), 5),
            round(float(euler[2]), 5),
        ]

    def get_robot_qpos(self, arm_key: Optional[str] = None) -> List[float]:
        key = self._active_arm if arm_key is None else arm_key
        st = self._backend.get_arm_state(self._arms[key]["robot"])
        return [float(x) for x in np.asarray(st["qpos"], dtype=np.float64).reshape(-1)]

    def _gripper_width_for_arm(self, arm_key: str) -> float:
        info = self._arms[arm_key]
        st = self._backend.get_arm_state(info["robot"])
        joints = np.asarray(st["gripper_joints"], dtype=np.float64).reshape(-1)
        if joints.size >= 2:
            # ARX X5 joint7/joint8 each travel [0, 0.044m] symmetrically -> sum = total jaw opening width
            return float(max(0.0, joints[0]) + max(0.0, joints[1]))
        if joints.size == 1:
            return float(max(0.0, 2.0 * joints[0]))
        return 0.0

    def get_gripper_width(self) -> float:
        return self._gripper_width_for_arm(self._active_arm)

    def _max_gripper_width_for_arm(self, arm_key: str) -> float:
        scale = self._arms[arm_key].get("gripper_scale", DEFAULT_X5_GRIPPER_SCALE)
        return float(max(0.02, 2.0 * max(0.0, float(scale[1]))))

    def _is_arm_holding(self, arm_key: str) -> bool:
        cmd = float(self._last_gripper_cmd.get(arm_key, 1.0))
        if cmd >= 0.5:
            return False
        gw = self._gripper_width_for_arm(arm_key)
        max_w = self._max_gripper_width_for_arm(arm_key)
        return bool(self.empty_grasp_width <= gw < (max_w - 0.004))

    def get_robot_link_positions(self) -> List[List[float]]:
        """Return 3D positions of ALL target robot URDF links in `robot_base` strictly via encoder FK."""
        pts: List[List[float]] = []
        for key in self._arm_order:
            info = self._arms[key]
            st = self._backend.get_arm_state(info["robot"])
            _, _, origins_b = self._kinematics[key].fk_base(st["qpos"])
            bpos = np.asarray(info["base_pos_w"], dtype=np.float64)
            brot = np.asarray(info["base_rot_w"], dtype=np.float64)
            for p_b in origins_b:
                pts.append(self.world_to_frame(brot @ p_b + bpos).tolist())
            p_tcp_f, _ = self._get_arm_tcp_pos_and_mat(key)
            pts.append(p_tcp_f.tolist())
        return pts

    # ------------------------------------------------------------------
    # Safety Envelope & Observation (Pure Real-Robot Modalities)
    # ------------------------------------------------------------------
    def get_safety_envelope(self) -> Any:
        """Build calibrated `SafetyEnvelope` synced with RoboDojo's frame, shoulder, and workspace."""
        try:
            from streaming_otg import SafetyEnvelope
        except ImportError:
            try:
                from src.streaming_otg import SafetyEnvelope
            except ImportError:
                return None
        live_z_min = float(self.z_table_safe)
        return SafetyEnvelope(
            frame_id=self.coordinate_frame,
            shoulder_pos=tuple(float(x) for x in self.shoulder_pos_frame[:3]),
            z_min=live_z_min,
            z_max=float(self.workspace_z_max),
            x_bounds=(float(self.workspace_x_bounds[0]), float(self.workspace_x_bounds[1])),
            y_bounds=(float(self.workspace_y_bounds[0]), float(self.workspace_y_bounds[1])),
            max_reach_m=float(self.max_arm_reach_m),
            min_base_radius_m=float(self.min_base_radius_m),
            support_plane_valid=bool(self._support_plane_valid),
        )

    def _compute_wrist_camera_world_pose_fk(self, arm_key: str) -> np.ndarray:
        """Compute moving wrist camera `T_world_cam` (OpenCV) strictly via URDF encoder FK * hand-eye."""
        info = self._arms[arm_key]
        st = self._backend.get_arm_state(info["robot"])
        p_l6_b, R_l6_b, _ = self._kinematics[arm_key].fk_base(st["qpos"])
        T_w_b = np.eye(4, dtype=np.float64)
        T_w_b[:3, :3] = np.asarray(info["base_rot_w"], dtype=np.float64)
        T_w_b[:3, 3] = np.asarray(info["base_pos_w"], dtype=np.float64)
        T_b_l6 = np.eye(4, dtype=np.float64)
        T_b_l6[:3, :3] = R_l6_b
        T_b_l6[:3, 3] = p_l6_b
        T_l6_cam = np.asarray(
            info.get("wrist_hand_eye_cv", build_x5_wrist_hand_eye_cv()),
            dtype=np.float64,
        )
        return T_w_b @ T_b_l6 @ T_l6_cam

    def _resolve_camera_arm_key(self, cam_name: str) -> Optional[str]:
        low = cam_name.lower()
        if "left" in low and "left" in self._arms:
            return "left"
        if "right" in low and "right" in self._arms:
            return "right"
        if "wrist" in low and self._arms:
            return self._active_arm
        return None

    def _build_camera_meta(self, cam_raw: Dict[str, Any]) -> Dict[str, Any]:
        cam_name = str(cam_raw["camera_name"])
        arm_key = self._resolve_camera_arm_key(cam_name)
        if arm_key is not None:
            # Moving wrist camera: compute extrinsics strictly from encoder FK * static hand-eye calibration
            T_w_c = self._compute_wrist_camera_world_pose_fk(arm_key)
        elif "T_world_cam" in cam_raw and cam_raw["T_world_cam"] is not None:
            T_w_c = np.asarray(cam_raw["T_world_cam"], dtype=np.float64)
            if (
                T_w_c.shape != (4, 4)
                or not np.all(np.isfinite(T_w_c))
                or not np.allclose(T_w_c[:3, :3].T @ T_w_c[:3, :3], np.eye(3), atol=1e-3)
            ):
                raise ValueError(f"Static camera '{cam_name}' has invalid non-SE(3) T_world_cam.")
        else:
            raise ValueError(f"Static camera calibration missing for camera '{cam_name}'.")
        T_f_c = self._world_cam_to_frame_cam(T_w_c)
        return {
            "camera_name": cam_name,
            "width": int(cam_raw["width"]),
            "height": int(cam_raw["height"]),
            "K": np.asarray(cam_raw["K"], dtype=np.float64).copy(),
            "T_world_cam": T_w_c.copy(),
            "T_frame_cam": T_f_c,
            "T_cam_frame": np.linalg.inv(T_f_c),
        }

    def get_camera_matrices(self, camera_id: str) -> Dict[str, Any]:
        cams = self._backend.capture_cameras()
        if camera_id in ("third_person", "agentview", "cam_head"):
            return self._build_camera_meta(self._pick_head_camera(cams))
        if camera_id in ("wrist", "robot0_eye_in_hand", "eye_in_hand"):
            wcam = self._pick_wrist_camera(cams, self._active_arm)
            if wcam is not None:
                return self._build_camera_meta(wcam)
        if camera_id in cams:
            return self._build_camera_meta(cams[camera_id])
        raise ValueError(f"Unknown camera_id: {camera_id}")

    def get_observation(
        self, render_depth: bool = True, render_wrist: bool = True
    ) -> Dict[str, Any]:
        """Return ONLY calibrated RGB-D camera streams + robot proprioception (zero sim oracle)."""
        if render_depth:
            # Atomically revoke BEFORE capture so any camera/fit exception strictly leaves calibration invalid
            self._revoke_support_calibration()
        cams = self._backend.capture_cameras()
        head_raw = self._pick_head_camera(cams)
        av_rgb = np.ascontiguousarray(head_raw["rgb"], dtype=np.uint8)
        av_depth = head_raw.get("depth") if render_depth else None
        cam_av = self._build_camera_meta(head_raw)

        # Refresh cached head camera calibration and revalidate live RGB-D support patches
        self.agentview_w = cam_av["width"]
        self.agentview_h = cam_av["height"]
        self._K_av = cam_av["K"].copy()
        self._T_w_c_av = cam_av["T_world_cam"].copy()
        self._T_f_c_av = cam_av["T_frame_cam"].copy()
        self._T_c_f_av = cam_av["T_cam_frame"].copy()
        if render_depth:
            self._refresh_support_patches_from_live_depth(av_depth)

        wr_raw = self._pick_wrist_camera(cams, self._active_arm)
        if render_wrist and wr_raw is not None:
            wr_rgb = np.ascontiguousarray(wr_raw["rgb"], dtype=np.uint8)
            wr_depth = wr_raw.get("depth") if render_depth else None
            cam_wr = self._build_camera_meta(wr_raw)
        elif wr_raw is not None:
            wr_rgb = None
            wr_depth = None
            cam_wr = self._build_camera_meta(wr_raw)
        else:
            wr_rgb = None
            wr_depth = None
            cam_wr = copy.deepcopy(cam_av)

        cameras_dict: Dict[str, Any] = {
            "third_person": cam_av,
            "agentview": cam_av,
            "wrist": cam_wr,
            "robot0_eye_in_hand": cam_wr,
            "eye_in_hand": cam_wr,
        }
        for cname, craw in cams.items():
            cameras_dict[cname] = self._build_camera_meta(craw)

        tcp = self.get_tcp_pose()
        gw = self.get_gripper_width()
        dual_qpos = {k: self.get_robot_qpos(k) for k in self._arm_order}
        # Pure URDF encoder-FK ready TCP pose per arm (computed from initial encoder pose; zero oracle)
        ready_pose_tcp: Dict[str, List[float]] = {}
        for k in self._arm_order:
            info_k = self._arms[k]
            p_l6_b, R_l6_b, _ = self._kinematics[k].fk_base(info_k["init_qpos"])
            bpos_k = np.asarray(info_k["base_pos_w"], dtype=np.float64)
            brot_k = np.asarray(info_k["base_rot_w"], dtype=np.float64)
            p_tcp_w, R_tcp_w = link6_to_tcp_pose(
                brot_k @ p_l6_b + bpos_k,
                brot_k @ R_l6_b,
                gripper_bias=float(info_k["gripper_bias"]),
            )
            p_tcp_f = self.world_to_frame(p_tcp_w)
            eul_f = rot_to_euler_xyz_canonical(self.frame_rot.T @ R_tcp_w)
            ready_pose_tcp[k] = [round(float(v), 5) for v in (*p_tcp_f.tolist(), *eul_f.tolist())]

        return {
            "agentview_rgb": av_rgb,
            "agentview_image": av_rgb,
            "third_person_rgb": av_rgb,
            "agentview_depth": av_depth,
            "third_person_depth": av_depth,
            "wrist_rgb": wr_rgb,
            "eye_in_hand_rgb": wr_rgb,
            "robot0_eye_in_hand_image": wr_rgb,
            "wrist_depth": wr_depth,
            "eye_in_hand_depth": wr_depth,
            "robot0_eye_in_hand_depth": wr_depth,
            "camera_intrinsics": {
                "agentview": cam_av["K"].copy(),
                "eye_in_hand": cam_wr["K"].copy(),
            },
            "camera_extrinsics": {
                "agentview": cam_av["T_frame_cam"].copy(),
                "eye_in_hand": cam_wr["T_frame_cam"].copy(),
            },
            "cameras": cameras_dict,
            "robot_tcp": tcp,
            "robot_tcp_pose": tcp,
            "robot_qpos": self.get_robot_qpos(),
            "dual_arm_qpos": dual_qpos,
            "ready_pose_tcp": ready_pose_tcp,
            "robot_link_positions": self.get_robot_link_positions(),
            "gripper_width_m": gw,
            "active_arm": self._active_arm,
            "coordinate_frame": self.coordinate_frame,
            "frame_id": self.coordinate_frame,
            "frame_origin": self.frame_origin.tolist(),
            "shoulder_pos_frame": self.shoulder_pos_frame.tolist(),
            "z_table_safe": float(self.z_table_safe),
            "support_plane_z": float(self._primary_z_frame),
            "support_plane_confidence": self.support_plane_confidence,
            "support_plane_residual_std": self.support_plane_residual_std,
            "support_plane_uncertainty_m": self.support_plane_uncertainty_m,
            "support_plane_xy_extent_m": list(self.support_plane_xy_extent_m),
            "support_plane_valid": self.support_plane_valid,
            "workspace_bounds": {
                "x": list(self.workspace_x_bounds),
                "y": list(self.workspace_y_bounds),
                "z_min": float(self.z_table_safe),
                "z_max": self.workspace_z_max,
                "max_arm_reach_m": self.max_arm_reach_m,
                "min_base_radius_m": self.min_base_radius_m,
            },
        }

    def project_3d_to_agentview(
        self, pts_3d: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project 3D points in `robot_base` frame into `agentview` (`cam_head`) pixel coordinates."""
        arr = np.asarray(pts_3d, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :3]
        else:
            arr = arr[:, :3]

        if self._K_av is None or self._T_c_f_av is None:
            self._calibrate_frame_and_kinematics()

        assert self._K_av is not None and self._T_c_f_av is not None
        pts_c = (arr @ self._T_c_f_av[:3, :3].T) + self._T_c_f_av[:3, 3][None, :]
        z = pts_c[:, 2]
        safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
        uv_h = (pts_c @ self._K_av.T) / safe_z[:, None]
        uv = uv_h[:, :2]
        valid = (
            (z > 0.05)
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] < float(self.agentview_w))
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] < float(self.agentview_h))
        )
        return uv, valid

    # ------------------------------------------------------------------
    # Pure Kinematic Arm Selection & Arm-Only URDF IK
    # ------------------------------------------------------------------
    def _tcp_frame_to_arm_base_link6(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert fingertip TCP `(pos_f, rpy)` in `robot_base` -> `(p_l6_world, R_l6_world, p_l6_base, R_l6_base)`."""
        info = self._arms[arm_key]
        p_tcp_w = self.frame_to_world(target_pos_f)
        R_tcp_f = R.from_euler("xyz", target_rpy).as_matrix()
        R_tcp_w = self.frame_rot @ R_tcp_f
        p_l6_w, R_l6_w = tcp_to_link6_pose(
            p_tcp_w, R_tcp_w, gripper_bias=float(info["gripper_bias"])
        )
        bpos = np.asarray(info["base_pos_w"], dtype=np.float64)
        brot = np.asarray(info["base_rot_w"], dtype=np.float64)
        p_l6_b = brot.T @ (p_l6_w - bpos)
        R_l6_b = brot.T @ R_l6_w
        return p_l6_w, R_l6_w, p_l6_b, R_l6_b

    def _check_arm_ik_reachable(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
        allow_jaw_symmetry: bool = False,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        info = self._arms[arm_key]
        sh_f = np.asarray(info["shoulder_pos_frame"], dtype=np.float64)
        dist = float(np.linalg.norm(target_pos_f - sh_f))
        outer_reach = float(self._kinematics[arm_key].max_reach_from_shoulder_m)
        if dist > outer_reach:
            return False, dist - outer_reach, None

        _, _, p_l6_b, R_l6_b = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, target_rpy)
        seed = seed_qpos if seed_qpos is not None else self._last_target_qpos.get(arm_key)
        with self._ik_lock:
            ok, err, q_out = self._kinematics[arm_key].solve_ik_link6_base(
                p_l6_b, R_l6_b, seed_qpos=seed, max_iters=28, rot_weight=0.40
            )
        if not ok and allow_jaw_symmetry:
            alt_rpy = flip_parallel_jaw_180_rpy(target_rpy)
            _, _, p_l6_b2, R_l6_b2 = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, alt_rpy)
            with self._ik_lock:
                ok2, err2, q_out2 = self._kinematics[arm_key].solve_ik_link6_base(
                    p_l6_b2, R_l6_b2, seed_qpos=seed, max_iters=28, rot_weight=0.40
                )
            if ok2 or err2 < err:
                return ok2, err2, q_out2
        return ok, err, q_out

    def select_arm_for_target(
        self,
        target_pos_f: Sequence[float],
        target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY,
        *,
        gripper: Optional[float] = None,
    ) -> str:
        """Choose left vs right arm purely by URDF reachability + true physical grasp ownership."""
        if len(self._arm_order) <= 1:
            return self._arm_order[0]

        cur = self._active_arm
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]

        # Strict physical grasp-ownership lock: never switch away from an arm whose encoders show
        # a held object (avoids dragging an unloaded closed arm across the table during OTG!)
        if self._is_arm_holding(cur):
            return cur

        allow_sym = bool(gripper is None or float(gripper) >= 0.5)
        best_arm = cur
        best_cost = float("inf")
        for key in self._arm_order:
            sh_f = np.asarray(self._arms[key]["shoulder_pos_frame"], dtype=np.float64)
            dist = float(np.linalg.norm(p - sh_f))
            ok, err, _ = self._check_arm_ik_reachable(key, p, rpy, allow_jaw_symmetry=allow_sym)
            # Small 2cm hysteresis favors active arm near workspace midline to prevent switching chatter
            hysteresis = -0.02 if (key == cur and ok) else 0.0
            penalty = 0.0 if ok else (1.5 + err)
            cost = dist + penalty + hysteresis
            if cost < best_cost:
                best_cost = cost
                best_arm = key
        return best_arm

    def check_ik_reachable(
        self, target_pos_f: Sequence[float], target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY
    ) -> Tuple[bool, float]:
        """Fast robot-only URDF IK reachability probe across available target arms (~0.4ms)."""
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        if float(np.linalg.norm(p - self.shoulder_pos_frame)) > self.max_arm_reach_m:
            return False, 0.5

        best_err = 999.0
        for key in self._arm_order:
            ok, err, _ = self._check_arm_ik_reachable(key, p, rpy, allow_jaw_symmetry=True)
            if ok:
                return True, float(err)
            if err < best_err:
                best_err = float(err)
        return False, best_err

    # ------------------------------------------------------------------
    # Gateway Preview (<= 15ms, Pure Robot URDF Kinematics & Safety Floor)
    # ------------------------------------------------------------------
    def gateway_preview(
        self,
        phases: Sequence[Dict[str, Any]],
        z_min: Optional[float] = None,
        max_phases: int = 16,
    ) -> Optional[str]:
        """Validate 1..16 planned phases using pure robot URDF kinematics & calibrated workspace safety."""
        fresh_err = self._check_fresh_support_calibration_error()
        if fresh_err is not None:
            return fresh_err
        if not isinstance(phases, (list, tuple)) or len(phases) == 0:
            return "Empty phases list: expected 1 to 16 trajectory phases."
        if len(phases) > int(max_phases):
            return f"Too many phases ({len(phases)} > {int(max_phases)})."

        ik_seeds: Dict[str, Optional[np.ndarray]] = {k: None for k in self._arm_order}
        sim_active_arm = self._active_arm
        sim_holding = self._is_arm_holding(sim_active_arm)

        for idx, ph in enumerate(phases):
            pname = str(ph.get("name", f"phase_{idx}"))
            pose = ph.get("tcp_pose")
            if not isinstance(pose, (list, tuple, np.ndarray)) or len(pose) != 6:
                return f"Phase {idx} ({pname}): tcp_pose must have 6 finite floats [x,y,z,r,p,y]."
            arr = np.asarray(pose, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                return f"Phase {idx} ({pname}): non-finite tcp_pose {pose}."

            gripper = ph.get("gripper", 1.0)
            try:
                gval = float(gripper)
            except Exception:
                return f"Phase {idx} ({pname}): invalid gripper value {gripper!r}."
            if not (0.0 <= gval <= 1.0):
                return f"Phase {idx} ({pname}): gripper={gval:.3f} out of normalized [0.0, 1.0] range."

            x, y, z, roll, pitch, yaw = arr.tolist()
            clearance_err = self.check_local_clearance(x, y, z, z_min_override=z_min)
            if clearance_err is not None:
                return f"Phase {idx} ({pname}): {clearance_err}"
            if not (self.workspace_x_bounds[0] <= x <= self.workspace_x_bounds[1]):
                return (
                    f"Phase {idx} ({pname}): x={x:.3f}m outside workcell bounds "
                    f"[{self.workspace_x_bounds[0]:.2f}, {self.workspace_x_bounds[1]:.2f}]m."
                )
            if not (self.workspace_y_bounds[0] <= y <= self.workspace_y_bounds[1]):
                return (
                    f"Phase {idx} ({pname}): y={y:.3f}m outside workcell bounds "
                    f"[{self.workspace_y_bounds[0]:.2f}, {self.workspace_y_bounds[1]:.2f}]m."
                )
            if z > self.workspace_z_max:
                return f"Phase {idx} ({pname}): z={z:.3f}m exceeds max height {self.workspace_z_max:.2f}m."

            pos_f = arr[:3]
            rpy = arr[3:6]
            allow_sym = bool(gval >= 0.5 and not sim_holding)

            # Choose arm respecting grasp continuity across phases
            if not sim_holding and len(self._arm_order) > 1:
                chosen_arm = self.select_arm_for_target(pos_f, rpy, gripper=gval)
            else:
                chosen_arm = sim_active_arm

            ok, err, q_out = self._check_arm_ik_reachable(
                chosen_arm, pos_f, rpy, seed_qpos=ik_seeds.get(chosen_arm), allow_jaw_symmetry=allow_sym
            )
            if not ok and not sim_holding and len(self._arm_order) > 1:
                for alt_arm in self._arm_order:
                    if alt_arm == chosen_arm:
                        continue
                    ok2, err2, q_out2 = self._check_arm_ik_reachable(
                        alt_arm, pos_f, rpy, seed_qpos=ik_seeds.get(alt_arm), allow_jaw_symmetry=allow_sym
                    )
                    if ok2:
                        chosen_arm, ok, err, q_out = alt_arm, ok2, err2, q_out2
                        break
            if not ok:
                return (
                    f"Phase {idx} ({pname}): IK unreachable for target [{x:.3f},{y:.3f},{z:.3f}] "
                    f"(min_pos_err={err:.3f}m)."
                )
            sim_active_arm = chosen_arm
            ik_seeds[chosen_arm] = q_out
            if gval < 0.5:
                sim_holding = True
            elif gval >= 0.5:
                sim_holding = False

        return None

    # ------------------------------------------------------------------
    # Time-Parameterized Cartesian Waypoint Interpolation & Closed-Loop Stepping
    # ------------------------------------------------------------------
    def _wrap_topdown_yaw_symmetry(
        self,
        target_pose: Sequence[float],
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> np.ndarray:
        """Apply exact pi-symmetry of an unloaded open parallel-jaw gripper about local TCP +Z approach axis."""
        tgt = np.asarray(target_pose, dtype=np.float64).copy()
        if allow_jaw_symmetry is False:
            return tgt
        if allow_jaw_symmetry is None:
            if gripper is None or float(gripper) < 0.5:
                return tgt
            if self._is_arm_holding(self._active_arm):
                return tgt
        _, R_cur = self._get_tcp_pos_and_mat()
        R_tgt = R.from_euler("xyz", tgt[3:6]).as_matrix()
        R_alt = R_tgt @ _R_TCP_JAW_SYM_180
        d_orig = float(np.linalg.norm(R.from_matrix(R_tgt @ R_cur.T).as_rotvec()))
        d_alt = float(np.linalg.norm(R.from_matrix(R_alt @ R_cur.T).as_rotvec()))
        if d_alt + 0.05 < d_orig:
            tgt[3:6] = rot_to_euler_xyz_canonical(R_alt)
        return tgt

    def interpolate_40hz(
        self,
        target_pose: Sequence[float],
        speed: str = "normal",
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> List[np.ndarray]:
        """Generate SI-unit time-parameterized Cartesian TCP waypoints from physical speeds & control dt."""
        tgt_raw = np.asarray(target_pose, dtype=np.float64).copy()
        # Select best arm before interpolating from that arm's current TCP pose
        desired_arm = self.select_arm_for_target(tgt_raw[:3], tgt_raw[3:6], gripper=gripper)
        if desired_arm != self._active_arm:
            self._switch_active_arm(desired_arm)

        tgt = self._wrap_topdown_yaw_symmetry(
            tgt_raw, gripper=gripper, allow_jaw_symmetry=allow_jaw_symmetry
        )
        cur_pos, R_cur = self._get_tcp_pos_and_mat()
        tgt_pos = tgt[:3]
        R_tgt = R.from_euler("xyz", tgt[3:6]).as_matrix()
        dt = max(1e-3, float(self.control_dt))

        dp = tgt_pos - cur_pos
        pos_dist = float(np.linalg.norm(dp))
        rel_rotvec = R.from_matrix(R_tgt @ R_cur.T).as_rotvec()
        rot_dist = float(np.linalg.norm(rel_rotvec))

        if pos_dist < 0.025 and rot_dist < 0.15:
            dwell_s = 0.24 if (gripper is not None and float(gripper) >= 0.5) else 0.36
            n_dwell = max(1, int(math.ceil(dwell_s / dt)))
            return [tgt.copy() for _ in range(n_dwell)]

        prof = _MOTION_PROFILES.get(str(speed).lower(), _MOTION_PROFILES["normal"])
        linf_dist = float(np.max(np.abs(dp)))
        dur_s = max(
            prof.min_move_s,
            linf_dist / max(prof.axis_speed_mps, 1e-6),
            pos_dist / max(prof.l2_speed_mps, 1e-6),
            rot_dist / max(prof.rot_speed_radps, 1e-6),
        )
        n_move = max(1, int(math.ceil(dur_s / dt)))
        settle_n = max(0, int(round(prof.settle_s / dt)))

        waypoints: List[np.ndarray] = []
        inv_n = 1.0 / float(n_move)
        for i in range(1, n_move + 1):
            alpha = i * inv_n
            p_i = cur_pos + alpha * dp
            R_i = R.from_rotvec(alpha * rel_rotvec).as_matrix() @ R_cur
            euler_i = rot_to_euler_xyz_canonical(R_i)
            waypoints.append(np.concatenate([p_i, euler_i]))

        for _ in range(settle_n):
            waypoints.append(tgt.copy())
        return waypoints

    def _switch_active_arm(self, new_arm: str) -> None:
        if new_arm == self._active_arm or new_arm not in self._arms:
            return
        prev_arm = self._active_arm
        if not self._is_arm_holding(prev_arm):
            self._arm_parking[prev_arm] = True
        self._arm_parking[new_arm] = False
        self._active_arm = new_arm

    def _normalized_gripper_to_joints(self, arm_key: str, g_norm: float) -> np.ndarray:
        info = self._arms[arm_key]
        g = float(np.clip(g_norm, 0.0, 1.0))
        lo, hi = info["gripper_scale"]
        sign = float(info.get("gripper_sign", 1.0))
        val = (g * (hi - lo) + lo) if sign >= 0.0 else ((1.0 - g) * (hi - lo) + lo)
        m_scale, m_bias = info.get("gripper_mimic", (1.0, 0.0))
        return np.array([val, val * m_scale + m_bias], dtype=np.float64)

    def _solve_arm_ik_for_step(
        self, arm_key: str, target_pos_f: np.ndarray, target_rpy: np.ndarray, gripper_norm: float
    ) -> Tuple[np.ndarray, bool]:
        """Solve robot-only IK for `arm_key` (prefers RoboDojo cuRobo IK, falls back to URDF DLS IK)."""
        info = self._arms[arm_key]
        cur_state = self._backend.get_arm_state(info["robot"])
        cur_q = np.asarray(cur_state["qpos"], dtype=np.float64)

        p_l6_w, R_l6_w, p_l6_b, R_l6_b = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, target_rpy)
        q_l6_w = mat_to_quat_wxyz(R_l6_w)

        q_sol = self._backend.solve_curobo_ik(info["robot"], p_l6_w, q_l6_w)
        if q_sol is not None and q_sol.size >= 6 and np.all(np.isfinite(q_sol[:6])):
            return q_sol[:6].copy(), True

        # Fallback: pure robot URDF damped-least-squares IK (handles near-singular wrist poses cleanly)
        with self._ik_lock:
            ok, _, q_dls = self._kinematics[arm_key].solve_ik_link6_base(
                p_l6_b, R_l6_b, seed_qpos=cur_q, max_iters=22, rot_weight=0.45
            )
        if ok and np.all(np.isfinite(q_dls)):
            return q_dls.copy(), True

        # Try exact 180-deg parallel-jaw symmetry about local TCP +Z approach axis ONLY when open & unloaded
        if gripper_norm >= 0.5 and not self._is_arm_holding(arm_key):
            alt_rpy = flip_parallel_jaw_180_rpy(target_rpy)
            p_l6_w2, R_l6_w2, p_l6_b2, R_l6_b2 = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, alt_rpy)
            q_sol2 = self._backend.solve_curobo_ik(info["robot"], p_l6_w2, mat_to_quat_wxyz(R_l6_w2))
            if q_sol2 is not None and q_sol2.size >= 6 and np.all(np.isfinite(q_sol2[:6])):
                return q_sol2[:6].copy(), True
            with self._ik_lock:
                ok2, _, q_dls2 = self._kinematics[arm_key].solve_ik_link6_base(
                    p_l6_b2, R_l6_b2, seed_qpos=cur_q, max_iters=22, rot_weight=0.40
                )
            if ok2 and np.all(np.isfinite(q_dls2)):
                return q_dls2.copy(), True

        return cur_q.copy(), False

    def step_controller(
        self, target_pose: Sequence[float], gripper: float
    ) -> ControllerStepState:
        """Execute one closed-loop robot-only control tick toward `target_pose` + normalized `gripper`."""
        self._ensure_fresh_support_calibration()
        tgt = np.asarray(target_pose, dtype=np.float64).reshape(-1)
        if tgt.size < 6 or not np.all(np.isfinite(tgt[:6])):
            raise ValueError(f"step_controller requires 6 finite pose floats, got {target_pose!r}.")
        tgt = tgt[:6]
        tgt_pos = tgt[:3]
        tgt_rpy = tgt[3:6]
        if not np.isfinite(float(gripper)) or not (0.0 <= float(gripper) <= 1.0):
            raise ValueError(f"step_controller gripper={gripper!r} outside normalized [0.0, 1.0].")
        eps = 1e-6
        clearance_err = self.check_local_clearance(
            float(tgt_pos[0]), float(tgt_pos[1]), float(tgt_pos[2])
        )
        if clearance_err is not None:
            raise ValueError(f"step_controller target rejected: {clearance_err}")
        if not ((self.workspace_x_bounds[0] - eps) <= float(tgt_pos[0]) <= (self.workspace_x_bounds[1] + eps)) or not (
            (self.workspace_y_bounds[0] - eps) <= float(tgt_pos[1]) <= (self.workspace_y_bounds[1] + eps)
        ) or float(tgt_pos[2]) > (self.workspace_z_max + eps):
            raise ValueError(
                f"step_controller target [{tgt_pos[0]:.3f},{tgt_pos[1]:.3f},{tgt_pos[2]:.3f}] "
                "outside calibrated kinematic workspace envelope."
            )
        g_norm = float(gripper)

        desired_arm = self.select_arm_for_target(tgt_pos, tgt_rpy, gripper=g_norm)
        if desired_arm != self._active_arm:
            self._switch_active_arm(desired_arm)

        active = self._active_arm
        self._last_gripper_cmd[active] = g_norm

        arm_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        # Active arm IK + velocity-clamped joint target (hold safe current pose if IK fails)
        info_act = self._arms[active]
        cur_q_act = np.asarray(self._backend.get_arm_state(info_act["robot"])["qpos"], dtype=np.float64)
        q_des, ik_ok = self._solve_arm_ik_for_step(active, tgt_pos, tgt_rpy, g_norm)
        if ik_ok:
            dq = np.clip(q_des - cur_q_act, -self.max_joint_step_rad, self.max_joint_step_rad)
            q_cmd = cur_q_act + dq
        else:
            q_cmd = cur_q_act.copy()
        g_cmd = self._normalized_gripper_to_joints(active, g_norm)
        self._last_target_qpos[active] = q_cmd.copy()
        arm_targets[str(info_act["arm_name"])] = (q_cmd, g_cmd)

        # Smoothly park any idle arm that was previously moved away from home (updating _last_target_qpos!)
        for key in self._arm_order:
            if key == active:
                continue
            info_other = self._arms[key]
            st_other = self._backend.get_arm_state(info_other["robot"])
            cur_q_o = np.asarray(st_other["qpos"], dtype=np.float64)
            if self._arm_parking.get(key, False) and not self._is_arm_holding(key):
                home_q = np.asarray(info_other["init_qpos"], dtype=np.float64)
                dq_o = np.clip(home_q - cur_q_o, -self.max_joint_step_rad, self.max_joint_step_rad)
                q_o_cmd = cur_q_o + dq_o
                g_o_cmd = self._normalized_gripper_to_joints(key, 1.0)
                self._last_gripper_cmd[key] = 1.0
                self._last_target_qpos[key] = q_o_cmd.copy()
                if float(np.max(np.abs(home_q - q_o_cmd))) < 0.02:
                    self._arm_parking[key] = False
            else:
                q_o_cmd = self._last_target_qpos.get(key, cur_q_o)
                g_o_cmd = self._normalized_gripper_to_joints(key, self._last_gripper_cmd.get(key, 1.0))
            arm_targets[str(info_other["arm_name"])] = (q_o_cmd, g_o_cmd)

        self._backend.apply_joint_targets(
            arm_targets,
            tick_reward_tracker=self._enable_reward_tracker,
        )
        self._sim_steps_total += 1

        # Read post-step robot proprioception ONLY
        new_pos, new_R = self._get_arm_tcp_pos_and_mat(active)
        R_des = R.from_euler("xyz", tgt_rpy).as_matrix()
        pos_error = float(np.linalg.norm(tgt_pos - new_pos))
        rot_error = float(np.linalg.norm(R.from_matrix(R_des @ new_R.T).as_rotvec()))
        gw = self._gripper_width_for_arm(active)
        max_w = self._max_gripper_width_for_arm(active)

        # Pure robot-only proprioceptive joint-tracking resistance proxy (zero simulator contact oracle)
        post_q_act = np.asarray(self._backend.get_arm_state(info_act["robot"])["qpos"], dtype=np.float64)
        track_err_rad = float(np.linalg.norm(q_cmd - post_q_act))
        # Scaled joint-tracking effort proxy (nominal unobstructed tracking err < 0.05 rad -> < 20 N)
        est_force_n = float(track_err_rad * 400.0)
        force_exceeded = bool((not ik_ok) or (est_force_n > 350.0 and pos_error > 0.025) or est_force_n > 600.0)
        holding_hint = bool(g_norm < 0.5 and self.empty_grasp_width <= gw < (max_w - 0.004))

        euler_new = rot_to_euler_xyz_canonical(new_R)
        tcp_list = [
            round(float(new_pos[0]), 5),
            round(float(new_pos[1]), 5),
            round(float(new_pos[2]), 5),
            round(float(euler_new[0]), 5),
            round(float(euler_new[1]), 5),
            round(float(euler_new[2]), 5),
        ]

        return ControllerStepState(
            pos_error=pos_error,
            rot_error=rot_error,
            force_exceeded=force_exceeded,
            gripper_width_m=gw,
            tcp_pose=tcp_list,
            holding_object_hint=holding_hint,
            max_contact_force_n=est_force_n,
        )

    # ------------------------------------------------------------------
    # Real-Robot Post-Task Safe Home Park & Strictly External Evaluation
    # ------------------------------------------------------------------
    def park_arms_home(self, max_steps: int = 35, open_unloaded_grippers: bool = True) -> int:
        """Optional post-grading physical cleanup homing all arms back to their initial encoder pose.

        Strictly for physical reset/cleanup AFTER external benchmark grading has already frozen
        the policy-terminal outcome (NEVER called before `evaluate_task_outcome()`). Pure
        robot-only joint homing (zero sim oracle), guarded by the same fail-closed calibration
        and freshness interlock as `step_controller`.
        """
        self._ensure_fresh_support_calibration()
        steps_run = 0
        for _ in range(max(1, int(max_steps))):
            arm_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            max_err = 0.0
            for key in self._arm_order:
                info = self._arms[key]
                st = self._backend.get_arm_state(info["robot"])
                cur_q = np.asarray(st["qpos"], dtype=np.float64)
                home_q = np.asarray(info["init_qpos"], dtype=np.float64)
                diff = home_q - cur_q
                max_err = max(max_err, float(np.max(np.abs(diff))))
                q_cmd = cur_q + np.clip(diff, -self.max_joint_step_rad, self.max_joint_step_rad)
                if open_unloaded_grippers and not self._is_arm_holding(key):
                    g_cmd = self._normalized_gripper_to_joints(key, 1.0)
                    self._last_gripper_cmd[key] = 1.0
                else:
                    g_cmd = self._normalized_gripper_to_joints(key, self._last_gripper_cmd.get(key, 1.0))
                self._last_target_qpos[key] = q_cmd.copy()
                arm_targets[str(info["arm_name"])] = (q_cmd, g_cmd)
            self._backend.apply_joint_targets(
                arm_targets,
                tick_reward_tracker=self._enable_reward_tracker,
            )
            self._sim_steps_total += 1
            steps_run += 1
            if max_err < 0.015:
                break
        return steps_run

    def evaluate_task_outcome(self) -> Dict[str, Any]:
        """Strictly external benchmark evaluator hook (NEVER called inside policy/control/perception)."""
        return dict(self._backend.evaluate_external_outcome())

    def check_success(self) -> bool:
        """Strictly external RoboDojo binary success predicate (NEVER called by policy/controller)."""
        try:
            return bool(self.evaluate_task_outcome().get("success", False))
        except Exception:
            return False

    def get_task_score(self) -> float:
        """Strictly external RoboDojo process/final score in [0, 100] (NEVER called by policy/controller)."""
        try:
            return float(self.evaluate_task_outcome().get("score", 0.0))
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Forbidden Oracle Guard
    # ------------------------------------------------------------------
    def get_scene_entities(self) -> List[Dict[str, Any]]:
        """Always forbidden: RoboDojoHarnessEnv runs strictly with `allow_sim_oracle=False`."""
        raise PermissionError(
            "RoboDojoHarnessEnv.get_scene_entities() is FORBIDDEN (allow_sim_oracle=False). "
            "Use VisualRGBDPerception over calibrated RGB-D cameras instead."
        )

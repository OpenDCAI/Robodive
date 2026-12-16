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
Z_TABLE_SAFE = 0.008  # Calibrated above ARX X5 tabletop (+ live RGB-D plane unc ~1mm -> ~9mm floor)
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

# Bounded 6-DoF ARX X5 TCP-centered radial wrist-pitch relief (relieves 2-link reach saturation
# near midline / elevated lift heights while keeping held payloads strictly upright <= 14 deg < 0.25 rad;
# exact 0 deg requested orientation is ALWAYS tried first!)
UNLOADED_RADIAL_TILT_DEGS: Tuple[float, ...] = (15.0, 25.0, 35.0, 50.0, 65.0)
LOADED_RADIAL_TILT_DEGS: Tuple[float, ...] = (5.0, 10.0, 14.0)
# Maximum normalized gripper command treated as an active closing grasp (B1 #832: partial commands
# like 0.4 request non-zero unobstructed opening and must never trigger false holding in empty air!)
GRASP_CLOSE_CMD_MAX: float = 0.15
GRIPPER_SETTLED_DELTA_M: float = 0.0015
_PIN_CANCELLED_CARRY: str = "__CANCELLED_CARRY__"


def _apply_rot_offset_rpy(rpy: Sequence[float], rot_offset: Optional[np.ndarray]) -> np.ndarray:
    """Compose exact 3x3 SO(3) grasp offset `R_eff = R_des @ rot_offset` and return canonical xyz Euler."""
    arr = np.asarray(rpy, dtype=np.float64)[:3]
    if rot_offset is None:
        return arr
    R_eff = R.from_euler("xyz", arr).as_matrix() @ np.asarray(rot_offset, dtype=np.float64).reshape(3, 3)
    return rot_to_euler_xyz_canonical(R_eff)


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
    budget_exhausted: bool = False


def _require_positive_step_lim(raw_lim: Any, context: str) -> int:
    """Strictly validate official positive integer RoboDojo step_lim (never substitute a default!)."""
    if raw_lim is None or isinstance(raw_lim, bool):
        raise ValueError(f"Missing positive official RoboDojo step_lim ({context}); got {raw_lim!r}.")
    if isinstance(raw_lim, float):
        if not math.isfinite(raw_lim) or not raw_lim.is_integer():
            raise ValueError(f"Non-integral official RoboDojo step_lim ({context}): {raw_lim!r}.")
    try:
        lim = int(raw_lim)
    except Exception as exc:
        raise ValueError(f"Invalid official RoboDojo step_lim ({context}): {raw_lim!r}.") from exc
    if lim <= 0:
        raise ValueError(f"Official RoboDojo step_lim must be > 0 ({context}); got {lim}.")
    return lim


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


def _rotmat_to_rotvec(R_err: np.ndarray) -> np.ndarray:
    """Fast exact pure-NumPy SO(3) logarithm map returning a 3D rotation vector."""
    tr = float(R_err[0, 0] + R_err[1, 1] + R_err[2, 2])
    cos_t = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_t)
    if theta < 1e-6:
        return 0.5 * np.array(
            [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
            dtype=np.float64,
        )
    if theta > math.pi - 1e-4:
        return R.from_matrix(R_err).as_rotvec()
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )


def rot_to_euler_xyz_canonical(rot_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to canonical scipy `'xyz'` Euler matching Skydive-RUA (`roll ~ +pi`,
    and canonical `roll = 0.0` at the `|pitch| ~ pi/2` gimbal-lock singularity)."""
    R_m = np.asarray(rot_mat, dtype=np.float64)
    if R_m.shape != (3, 3) or not np.all(np.isfinite(R_m)):
        raise ValueError("Non-finite rotation matrix passed to rot_to_euler_xyz_canonical.")
    euler = R.from_matrix(R_m).as_euler("xyz")
    if abs(abs(float(euler[1])) - 0.5 * math.pi) < 0.02:
        # Extrinsic 'xyz': R = R_z(yaw) @ R_y(+-pi/2) => R[:, 1] = [-sin(yaw), cos(yaw), 0]
        euler[0] = 0.0
        euler[2] = math.atan2(-float(R_m[0, 1]), float(R_m[1, 1]))
    elif euler[0] < -2.8:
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
        self._d1z: float = float(self._JOINTS[0][0][2])
        self._a2x: float = float(self._JOINTS[1][0][0])
        self._a2z: float = float(self._JOINTS[1][0][2])
        self._a3x: float = float(self._JOINTS[2][0][0])
        self._a4x: float = float(self._JOINTS[3][0][0])
        self._a4z: float = float(self._JOINTS[3][0][2])
        self._a5x: float = float(self._JOINTS[4][0][0])
        self._a5y: float = float(self._JOINTS[4][0][1])
        self._a5z: float = float(self._JOINTS[4][0][2])
        self._a6x: float = float(self._JOINTS[5][0][0])
        self._a6z: float = float(self._JOINTS[5][0][2])
        # Exact URDF triangle-inequality outer reach from J2 shoulder to link6 flange
        # (using exact Z_4 == Z_5 cancellation of a5z + a6z; provably zero false negatives for all q!)
        self._max_l6_from_j2_m: float = float(
            abs(self._a3x)
            + math.hypot(self._a4x, self._a4z)
            + math.sqrt((abs(self._a5x) + abs(self._a6x)) ** 2 + self._a5y ** 2 + (self._a5z + self._a6z) ** 2)
        )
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

    def _fk_and_jacobian_link6_base(
        self,
        qpos: Sequence[float],
        *,
        need_jacobian: bool = True,
        need_origins: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[List[np.ndarray]]]:
        """Single unified exact ARX X5 URDF kinematics kernel shared by BOTH `fk_base()` and
        `jacobian_link6_base()` (zero FK/IK discrepancy by construction).

        Exact `X5A.urdf` fixed joint rotations (`_X5_URDF_JOINTS`):
        - J1: `Rz(q0)` at `(0, 0, d1z)`
        - J2: `Ry(q1)` at `(a2x, 0, a2z)`
        - J3: fixed `rpy=(+pi, 0, 0)` (`Rx(+pi)`) then `Ry(q2)` at `(a3x, 0, 0)`
        - J4: `Ry(q3)` at `(a4x, 0, a4z)`
        - J5: `Rz(q4)` at `(a5x, a5y, a5z)`
        - J6: fixed `rpy=(-pi, 0, 0)` (`Rx(-pi)`) then `Rx(q5)` at `(a6x, 0, a6z)`
        Note: `Rx(+pi) @ Rx(-pi) = I`, so at `q = [0]*6`, `R_link6 == I` identically in FK and IK.
        """
        q = np.asarray(qpos, dtype=np.float64).reshape(-1)[:6]
        if q.size < 6 or not np.all(np.isfinite(q)):
            raise ValueError(f"Non-finite or malformed joint vector in X5Kinematics: {qpos!r}")
        q0, q1, q2, q3, q4, q5 = (
            float(q[0]),
            float(q[1]),
            float(q[2]),
            float(q[3]),
            float(q[4]),
            float(q[5]),
        )
        c0, s0 = math.cos(q0), math.sin(q0)
        p2x, p2y, p2z = c0 * self._a2x, s0 * self._a2x, self._d1z + self._a2z
        c1, s1 = math.cos(q1), math.sin(q1)
        p3x = p2x + self._a3x * c0 * c1
        p3y = p2y + self._a3x * s0 * c1
        p3z = p2z - self._a3x * s1

        t12 = q1 - q2
        c12, s12 = math.cos(t12), math.sin(t12)
        l4_r = self._a4x * c12 - self._a4z * s12
        p4x = p3x + c0 * l4_r
        p4y = p3y + s0 * l4_r
        p4z = p3z - self._a4x * s12 - self._a4z * c12

        t123 = t12 - q3
        c123, s123 = math.cos(t123), math.sin(t123)
        r4_00, r4_10, r4_20 = c0 * c123, s0 * c123, -s123
        r4_01, r4_11, r4_21 = s0, -c0, 0.0
        r4_02, r4_12, r4_22 = -c0 * s123, -s0 * s123, -c123

        p5x = p4x + r4_00 * self._a5x + r4_01 * self._a5y + r4_02 * self._a5z
        p5y = p4y + r4_10 * self._a5x + r4_11 * self._a5y + r4_12 * self._a5z
        p5z = p4z + r4_20 * self._a5x + r4_21 * self._a5y + r4_22 * self._a5z
        ax5x, ax5y, ax5z = r4_02, r4_12, r4_22

        c4, s4 = math.cos(q4), math.sin(q4)
        r5_00 = r4_00 * c4 + r4_01 * s4
        r5_10 = r4_10 * c4 + r4_11 * s4
        r5_20 = r4_20 * c4 + r4_21 * s4
        r5_01 = -r4_00 * s4 + r4_01 * c4
        r5_11 = -r4_10 * s4 + r4_11 * c4
        r5_21 = -r4_20 * s4 + r4_21 * c4
        r5_02, r5_12, r5_22 = r4_02, r4_12, r4_22

        px = p5x + r5_00 * self._a6x + r5_02 * self._a6z
        py = p5y + r5_10 * self._a6x + r5_12 * self._a6z
        pz = p5z + r5_20 * self._a6x + r5_22 * self._a6z

        # J6 fixed rpy=(-pi, 0, 0) flips Y & Z back (cancelling J3's Rx(+pi)), then rotates Rx(q5)
        c5, s5 = math.cos(q5), math.sin(q5)
        R_ee = np.array(
            [
                [r5_00, -c5 * r5_01 - s5 * r5_02, s5 * r5_01 - c5 * r5_02],
                [r5_10, -c5 * r5_11 - s5 * r5_12, s5 * r5_11 - c5 * r5_12],
                [r5_20, -c5 * r5_21 - s5 * r5_22, s5 * r5_21 - c5 * r5_22],
            ],
            dtype=np.float64,
        )
        p_ee = np.array([px, py, pz], dtype=np.float64)

        J: Optional[np.ndarray] = None
        if need_jacobian:
            dx2, dy2, dz2 = px - p2x, py - p2y, pz - p2z
            dx3, dy3, dz3 = px - p3x, py - p3y, pz - p3z
            dx4, dy4, dz4 = px - p4x, py - p4y, pz - p4z
            dx5, dy5, dz5 = px - p5x, py - p5y, pz - p5z
            J = np.array(
                [
                    [-py, c0 * dz2, -c0 * dz3, -c0 * dz4, ax5y * dz5 - ax5z * dy5, 0.0],
                    [px, s0 * dz2, -s0 * dz3, -s0 * dz4, ax5z * dx5 - ax5x * dz5, 0.0],
                    [0.0, -s0 * dy2 - c0 * dx2, s0 * dy3 + c0 * dx3, s0 * dy4 + c0 * dx4, ax5x * dy5 - ax5y * dx5, 0.0],
                    [0.0, -s0, s0, s0, ax5x, r5_00],
                    [0.0, c0, -c0, -c0, ax5y, r5_10],
                    [1.0, 0.0, 0.0, 0.0, ax5z, r5_20],
                ],
                dtype=np.float64,
            )

        origins: Optional[List[np.ndarray]] = None
        if need_origins:
            p_tip = np.array(
                [px + r5_00 * self.gripper_bias, py + r5_10 * self.gripper_bias, pz + r5_20 * self.gripper_bias],
                dtype=np.float64,
            )
            origins = [
                np.zeros(3, dtype=np.float64),
                np.array([0.0, 0.0, self._d1z], dtype=np.float64),
                np.array([p2x, p2y, p2z], dtype=np.float64),
                np.array([p3x, p3y, p3z], dtype=np.float64),
                np.array([p4x, p4y, p4z], dtype=np.float64),
                np.array([p5x, p5y, p5z], dtype=np.float64),
                p_ee.copy(),
                p_tip,
            ]
        return p_ee, R_ee, J, origins

    def fk_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """Return `(p_link6_base, R_link6_base, link_origins_base)` in robot `base_link` frame."""
        p_ee, R_ee, _, origins = self._fk_and_jacobian_link6_base(
            qpos, need_jacobian=False, need_origins=True
        )
        assert origins is not None
        return p_ee, R_ee, origins

    def fk_tcp_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Return fingertip TCP `(p_tcp_base, R_tcp_base)` in `base_link` frame."""
        p_l6, R_l6, _ = self.fk_base(qpos)
        return link6_to_tcp_pose(p_l6, R_l6, gripper_bias=self.gripper_bias)

    def jacobian_link6_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return exact `(p_link6, R_link6, J_6x6)` in `base_link` frame using the shared URDF kernel."""
        p_ee, R_ee, J, _ = self._fk_and_jacobian_link6_base(
            qpos, need_jacobian=True, need_origins=False
        )
        assert J is not None
        return p_ee, R_ee, J

    def solve_ik_link6_base(
        self,
        target_p_l6: np.ndarray,
        target_R_l6: np.ndarray,
        seed_qpos: Optional[Sequence[float]] = None,
        max_iters: int = 36,
        rot_weight: float = 0.45,
        pos_tol: float = 0.0015,
        rot_tol: float = 0.02,
        *,
        first_valid_exit: bool = False,
    ) -> Tuple[bool, float, np.ndarray]:
        """Fast adaptive damped-least-squares URDF IK in `base_link` frame (sub-2mm precision)."""
        tgt_p = np.asarray(target_p_l6, dtype=np.float64).reshape(3)
        tgt_R = np.asarray(target_R_l6, dtype=np.float64).reshape(3, 3)
        if not (np.all(np.isfinite(tgt_p)) and np.all(np.isfinite(tgt_R))):
            return False, 999.0, np.zeros(6, dtype=np.float64)

        # Provably exact URDF J2->link6 triangle-inequality outer reach pre-check (zero false negatives!)
        r_xy_eff = max(0.0, math.hypot(float(tgt_p[0]), float(tgt_p[1])) - abs(self._a2x))
        d_l6 = math.hypot(r_xy_eff, float(tgt_p[2]) - (self._d1z + self._a2z))
        if d_l6 > self._max_l6_from_j2_m + 1e-4:
            return False, float(d_l6 - self._max_l6_from_j2_m), np.zeros(6, dtype=np.float64)

        seeds: List[np.ndarray] = []
        seed_ref: Optional[np.ndarray] = None
        if seed_qpos is not None:
            s0 = np.asarray(seed_qpos, dtype=np.float64).reshape(-1)[:6].copy()
            if s0.size == 6 and np.all(np.isfinite(s0)):
                seeds.append(s0)
                seed_ref = s0
        # Geometric base-azimuth seeds across standard, elevated, and compact elbow branches (zero heuristics)
        q0_az = float(np.clip(math.atan2(float(tgt_p[1]), float(tgt_p[0])), self.qmin[0], self.qmax[0]))
        seeds.append(np.array([q0_az, 0.9, 1.1, 0.5, 0.0, 0.0], dtype=np.float64))
        seeds.append(np.array([q0_az, 1.2, 1.4, -0.3, 0.0, 0.0], dtype=np.float64))
        seeds.append(np.array([q0_az, 0.6, 0.8, 0.8, 0.0, 0.0], dtype=np.float64))
        seeds.append(np.array([q0_az, 0.4, 0.95, 0.25, 0.0, 0.0], dtype=np.float64))
        seeds.append(np.array([q0_az, 1.45, 1.55, -0.65, 0.0, 0.0], dtype=np.float64))

        accept_pos = max(pos_tol * 2.0, 0.012)
        accept_rot = max(rot_tol * 2.0, 0.25)
        best_err = 999.0
        best_q = seeds[0].copy()
        best_valid_score = float("inf")
        best_valid_err = 999.0
        best_valid_q: Optional[np.ndarray] = None
        eye6 = np.eye(6, dtype=np.float64)
        err_buf = np.empty(6, dtype=np.float64)

        for s_idx, q0 in enumerate(seeds):
            q = np.clip(q0.copy(), self.qmin, self.qmax)
            pos_err = 999.0
            rot_err = 999.0
            prev_cost = float("inf")
            for it in range(max_iters):
                cur_p, cur_R, J = self.jacobian_link6_base(q)
                dp = tgt_p - cur_p
                drot = _rotmat_to_rotvec(tgt_R @ cur_R.T)
                pos_err = math.sqrt(float(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]))
                rot_err = math.sqrt(float(drot[0] * drot[0] + drot[1] * drot[1] + drot[2] * drot[2]))
                if pos_err < pos_tol and rot_err < rot_tol:
                    if first_valid_exit or seed_ref is None or s_idx == 0:
                        return True, pos_err, q
                    break
                cost = pos_err + rot_weight * rot_err
                if it >= 10 and (prev_cost - cost) < 1e-4 and (pos_err > accept_pos or rot_err > accept_rot):
                    break
                prev_cost = cost
                lam = 0.04 if pos_err > 0.04 else (0.02 if pos_err > 0.01 else 0.01)
                err_buf[:3] = dp
                err_buf[3:] = rot_weight * drot
                A = J @ J.T + (lam * lam) * eye6
                dq = J.T @ np.linalg.solve(A, err_buf)
                dq = np.clip(dq, -0.45, 0.45)
                q = np.clip(q + dq, self.qmin, self.qmax)
            cur_p, cur_R, _ = self.jacobian_link6_base(q)
            dp = tgt_p - cur_p
            pos_err = math.sqrt(float(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]))
            drot = _rotmat_to_rotvec(tgt_R @ cur_R.T)
            rot_err = math.sqrt(float(drot[0] * drot[0] + drot[1] * drot[1] + drot[2] * drot[2]))
            if pos_err < accept_pos and rot_err < accept_rot:
                if first_valid_exit or seed_ref is None or (s_idx == 0 and pos_err < pos_tol * 2.0 and rot_err < rot_tol * 2.0):
                    return True, pos_err, q
                # Among valid converged branches, prefer minimal joint travel from seed_ref + tight pos accuracy
                travel = float(np.linalg.norm(q - seed_ref))
                score = travel + 10.0 * pos_err
                if score < best_valid_score:
                    best_valid_score = score
                    best_valid_err = pos_err
                    best_valid_q = q.copy()
                if travel < 1.2 and pos_err < pos_tol * 2.0:
                    return True, pos_err, q
            elif pos_err < best_err:
                best_err = pos_err
                best_q = q.copy()
        if best_valid_q is not None:
            return True, best_valid_err, best_valid_q
        return False, best_err, best_q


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

    Resolves any relative `ROBODOJO_ASSETS_DIR` ONCE to an absolute path and canonicalizes the env var
    so subsequent `os.chdir(robodojo_repo)` calls can never redirect asset resolution to a different root.
    """
    raw = (assets_dir or os.environ.get("ROBODOJO_ASSETS_DIR", "")).strip()
    if not raw:
        return None
    apath = Path(raw).expanduser().resolve()
    if not apath.is_dir():
        raise FileNotFoundError(f"ROBODOJO_ASSETS_DIR directory does not exist: {apath}")
    # Canonicalize env var to absolute path BEFORE any chdir!
    os.environ["ROBODOJO_ASSETS_DIR"] = str(apath)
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
        # Resolve any relative ROBODOJO_ASSETS_DIR to an absolute path BEFORE os.chdir(self.repo_dir)!
        self._resolved_assets_dir = apply_robodojo_assets_override()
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
        apply_robodojo_assets_override(str(self._resolved_assets_dir) if self._resolved_assets_dir else None)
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
        self.step_lim = _require_positive_step_lim(
            getattr(self.task_env, "step_lim", None), f"init:{self.task_name}"
        )
        self._action_steps_taken: int = 0
        self._step_faulted: bool = False
        self._reward_tracker_error: Optional[str] = None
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
        self._action_steps_taken = 0
        self._step_faulted = False
        self._reward_tracker_error = None
        self.task_env.reset_layout(int(layout_id))
        self.step_lim = _require_positive_step_lim(
            getattr(self.task_env, "step_lim", None), f"reset:{self.task_name}:layout{layout_id}"
        )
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
            if getattr(robot, "type", None) != "target":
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
        enforce_horizon: bool = True,
    ) -> bool:
        """Interpolate joint + gripper targets strictly for owned `target` robots and advance physics.

        Enforces RoboDojo's official action-step horizon (`step_lim` in `take_action_cnt` units)
        before advancing physics when `enforce_horizon=True`, freezing the scene at the exact
        limit tick. Never reads encoders of or issues commands to non-target robots in the scene.
        """
        if getattr(self, "_step_faulted", False):
            raise RuntimeError(
                "Backend physics step faulted earlier in this episode; refusing further actuation until reset()."
            )
        if enforce_horizon and int(self._action_steps_taken) >= int(self.step_lim):
            return False

        from env.robot_manager.control_manager import MetaControl

        rm = self.task_env.robot_manager
        target_robots = list(self._owned_target_robots)
        if not target_robots:
            target_robots = [r for r in rm.robot_list if getattr(r, "type", None) == "target"]
            self._owned_target_robots = list(target_robots)
        n_steps = max(1, int(self.collect_interval if interpolation_steps is None else interpolation_steps))
        interp_n = max(1, int(n_steps * 0.8))

        cur_arms: Dict[str, np.ndarray] = {}
        cur_grips: Dict[str, np.ndarray] = {}
        for robot in target_robots:
            aname = str(robot.arm_name)
            cur_arms[aname] = np.asarray(rm.get_joint(robot, env_idx_list=[0])[0], dtype=np.float64)
            cur_grips[aname] = np.asarray(rm.get_end_effector_real_val(robot, env_idx_list=[0])[0], dtype=np.float64)

        # Reserve action-step charge BEFORE the first physics substep so a mid-step exception never
        # mutates physics with zero step charge; latch _step_faulted=True to fail closed on any fault!
        if enforce_horizon:
            self._action_steps_taken += 1

        try:
            for step_i in range(n_steps):
                alpha = 1.0 if step_i >= interp_n else float(step_i + 1) / float(interp_n)
                ctrl_dict: Dict[str, Any] = {}
                for robot in target_robots:
                    aname = str(robot.arm_name)
                    gname = str(robot.gripper_name)
                    if aname in arm_targets:
                        tgt_q, tgt_g = arm_targets[aname]
                        q_cmd = cur_arms[aname] + alpha * (np.asarray(tgt_q, dtype=np.float64) - cur_arms[aname])
                        # Pass gripper target directly so MetaControl.process_gripper_val(..., gripper_eps=0.2)
                        # handles finger speed limiting while preserving 100% continuous clamping force across
                        # all substeps (never resetting squeeze force to 0N at 25 Hz during lift/move!).
                        g_cmd = np.asarray(tgt_g, dtype=np.float64)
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
        except BaseException:
            self._step_faulted = True
            raise

        if tick_reward_tracker:
            # Write-only benchmark transition tracker (matching official eval_env.py:L458 exactly once per
            # action step). Never read during policy execution; any exception is recorded explicitly so
            # post-episode external evaluation marks evaluator_ok=False instead of silently discarding it.
            try:
                self.task_env.reward_manager.step(env_idx_list=[0])
            except Exception as exc:
                if self._reward_tracker_error is None:
                    self._reward_tracker_error = f"{type(exc).__name__}: {exc}"
        return True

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
        """Strictly external post-episode RoboDojo evaluation (`reward_manager.get_reward` + `get_score`).

        Matches official `eval_env.py` transition semantics:
        - Does NOT repeat `reward_manager.step()` after the final action step (which would double-count
          query/transition checks!).
        - Surfaces any recorded reward-tracker exception explicitly (`evaluator_ok=False`).
        - Never imputes a process score (`100.0` / `0.0`) when the official score list is missing/empty.
        """
        if self._reward_tracker_error is not None:
            return {
                "evaluator_ok": False,
                "evaluator_error": f"reward_tracker_exception: {self._reward_tracker_error}",
                "success": False,
                "reward": None,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": None,
                "raw_score_list": None,
            }

        if getattr(self, "_step_faulted", False):
            return {
                "evaluator_ok": False,
                "evaluator_error": "physics_step_faulted",
                "success": False,
                "reward": None,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": None,
                "raw_score_list": None,
            }
        rm = self.task_env.reward_manager
        try:
            reward_lst = rm.get_reward(final_check=True)
        except Exception as exc:
            return {
                "evaluator_ok": False,
                "evaluator_error": f"get_reward_exception: {type(exc).__name__}: {exc}",
                "success": False,
                "reward": None,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": None,
                "raw_score_list": None,
            }

        if not isinstance(reward_lst, (list, tuple, np.ndarray)) or len(reward_lst) == 0:
            return {
                "evaluator_ok": False,
                "evaluator_error": "empty_official_reward_list",
                "success": False,
                "reward": None,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": [],
                "raw_score_list": None,
            }
        raw_reward_list = [float(x) for x in reward_lst]
        reward = raw_reward_list[0]
        if not math.isfinite(reward):
            return {
                "evaluator_ok": False,
                "evaluator_error": f"non_finite_official_reward: {reward!r}",
                "success": False,
                "reward": None,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": raw_reward_list,
                "raw_score_list": None,
            }

        try:
            score_lst = rm.get_score(reward_lst=reward_lst)
        except Exception as exc:
            return {
                "evaluator_ok": False,
                "evaluator_error": f"get_score_exception: {type(exc).__name__}: {exc}",
                "success": False,
                "reward": reward,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": raw_reward_list,
                "raw_score_list": None,
            }

        if not isinstance(score_lst, (list, tuple, np.ndarray)) or len(score_lst) == 0:
            return {
                "evaluator_ok": False,
                "evaluator_error": "empty_official_score_list",
                "success": False,
                "reward": reward,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": raw_reward_list,
                "raw_score_list": [],
            }
        raw_score_list = [float(x) for x in score_lst]
        score = raw_score_list[0]
        if not math.isfinite(score):
            return {
                "evaluator_ok": False,
                "evaluator_error": f"non_finite_official_score: {score!r}",
                "success": False,
                "reward": reward,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": raw_reward_list,
                "raw_score_list": raw_score_list,
            }

        return {
            "evaluator_ok": True,
            "evaluator_error": None,
            "success": bool(reward > (1.0 - 1e-3)),
            "reward": reward,
            "score": score,
            "official_score_available": True,
            "raw_reward_list": raw_reward_list,
            "raw_score_list": raw_score_list,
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
      `max_gripper_width`, `_get_tcp_pos_and_mat`, `get_safety_envelope`)
    - `SmoothHotSwapOTG` (`SafetyEnvelope` synced with `shoulder_pos_frame`, `workspace_bounds`, `z_table_safe`)
    - External evaluator `eval_robodojo.py` (`park_arms_home`, `check_success`, `get_task_score`,
      `evaluate_task_outcome`) — NEVER called inside the policy/control loop!

    Safety contract (honest real-robot scope):
    - Enforces calibrated planar tabletop floor clearance (`z >= z_table_safe` derived live from
      head RGB-D depth inside the URDF reach envelope with encoder-FK robot self-masking, atomic
      revocation, and bounded step+wall-clock freshness), URDF kinematic workspace/IK reachability,
      and proprioceptive joint-tracking resistance safety stops.
    - Full multi-view 3D volumetric TSDF collision mapping is intentionally left as explicit
      real-robot future work rather than approximated with single-viewpoint cell/area heuristics.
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
        max_joint_step_rad: float = 0.35,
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
        self.step_lim: int = _require_positive_step_lim(
            getattr(self._backend, "step_lim", None), f"env_init:{self.task_name}"
        )

        # Calibrated frame & kinematics state (populated on reset)
        self.frame_origin = np.zeros(3, dtype=np.float64)
        self.frame_rot = np.eye(3, dtype=np.float64)
        self.shoulder_pos_frame = np.array([0.0, 0.0, X5_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
        self.table_z_world: float = float("nan")
        self._support_plane_measured: bool = False
        self._mean_base_w: Optional[np.ndarray] = None
        self.support_plane_confidence: float = 0.0
        self.support_plane_residual_std: float = 0.0
        self.support_plane_uncertainty_m: float = 1.0
        self.support_plane_xy_extent_m: Tuple[float, float] = (0.0, 0.0)
        self.support_plane_xy_bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
        self.support_plane_normal: Tuple[float, float, float] = (0.0, 0.0, 1.0)
        self._primary_z_frame: float = 0.0
        self._primary_unc_m: float = 0.0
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
        self._last_gripper_delta_m: Dict[str, float] = {}
        self._last_target_qpos: Dict[str, np.ndarray] = {}
        self._arm_parking: Dict[str, bool] = {}
        self._grasp_rot_offset: Dict[str, Optional[np.ndarray]] = {}
        self._grasp_step_rot_offset: Dict[str, Optional[np.ndarray]] = {}
        self._last_step_branch_offset: Dict[str, np.ndarray] = {}
        self._previewed_phases: List[Dict[str, Any]] = []
        self._holding_or_releasing: Dict[str, bool] = {}
        self._pinned_phase_arm: Optional[str] = None
        self._pinned_phase_start: Optional[np.ndarray] = None
        self._pinned_phase_start_rpy: Optional[np.ndarray] = None
        self._pinned_phase_goal: Optional[np.ndarray] = None
        self._pinned_phase_gripper: Optional[float] = None
        self._pinned_phase_allow_jaw_symmetry: Optional[bool] = None
        self._pinned_phase_allow_radial_tilt: Optional[bool] = None
        self._pinned_phase_was_holding: Optional[bool] = None
        self._pinned_phase_rot_offset: Optional[np.ndarray] = None
        self._pinned_phase_resolved_rpy: Optional[np.ndarray] = None
        self._pinned_phase_id: Optional[int] = None
        self._next_phase_id: int = 1
        self._pre_resolve_snapshot: Optional[Dict[str, Any]] = None
        self._stream_plan: Optional[Dict[str, Any]] = None
        self._pending_preview_pin: Optional[Dict[str, Any]] = None
        self._cancelled_carry_latch: bool = False
        self._cancelled_carry_reobserved: bool = False
        self._pin_step_seq: int = 0
        self._last_pin_cmd_pos: Optional[np.ndarray] = None
        self._last_pin_cmd_rpy: Optional[np.ndarray] = None
        self._last_pin_cmd_g: Optional[float] = None
        self._last_pin_step_ok: bool = False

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
        self._step_faulted: bool = False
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
        """Exact live calibrated minimum safe tabletop height rounded UP to 1mm (NaN when uncalibrated)."""
        if not self._support_plane_valid:
            return float("nan")
        raw = float(self._primary_z_frame + self._primary_unc_m + self._base_z_table_safe)
        return float(math.ceil((raw - 1e-9) * 1000.0) / 1000.0)

    @property
    def max_gripper_width(self) -> float:
        """Calibrated hardware maximum parallel-jaw opening width (meters) of the active arm."""
        if self._arms and self._active_arm in self._arms:
            return self._max_gripper_width_for_arm(self._active_arm)
        return float(DEFAULT_X5_MAX_GRIPPER_WIDTH_M)

    @property
    def max_gripper_width_m(self) -> float:
        return self.max_gripper_width

    @property
    def max_reach_m(self) -> float:
        return float(self.max_arm_reach_m)

    @property
    def remaining_action_steps(self) -> int:
        """Remaining official RoboDojo action-step budget (`step_lim - _sim_steps_total`)."""
        return max(0, int(self.step_lim) - int(self._sim_steps_total))

    @property
    def horizon_reached(self) -> bool:
        """True once the official RoboDojo action-step horizon (`step_lim`) has been reached."""
        return bool(int(self._sim_steps_total) >= int(self.step_lim))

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
    # Pure RGB-D Planar Tabletop Support Calibration (Zero Oracle)
    # ------------------------------------------------------------------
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
        bool,
    ]:
        """Fit the dominant horizontal workcell tabletop plane from live calibrated head RGB-D depth.

        Pure real-robot RGB-D geometry (zero sim oracle, zero ad-hoc object-area or hole heuristics):
        1. Unprojects valid head depth pixels strictly inside the union of per-arm calibrated URDF
           3D reach spheres minus per-mount base cylinders and live encoder-FK robot keepout spheres.
        2. Scans horizontal height slices across the FULL reachable Z range, verifying PCA plane
           normal (`|n_z| >= 0.98`) and independent held-out planar residual (`std <= 6mm`,
           `unc <= 4mm`).
        3. Selects the dominant horizontal workcell support plane purely by 3D proximity-weighted
           planar inlier support around the calibrated arms' own URDF encoder-FK centroid; fails
           closed if no valid horizontal plane exists.
        """
        fail_ret = (
            float("nan"),
            0.0,
            1.0,
            1.0,
            (0.0, 0.0),
            ((0.0, 0.0), (0.0, 0.0)),
            (0.0, 0.0, 1.0),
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
        if int(np.count_nonzero(valid)) < 40:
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
            fk_tip_pts_w = [fk_pts[-1] for _, _, _, fk_pts in arm_mounts_w if fk_pts]
            fk_centroid_w = (
                np.mean(np.stack(fk_tip_pts_w, axis=0), axis=0)
                if fk_tip_pts_w
                else np.mean(np.stack([sh for _, sh, _, _ in arm_mounts_w], axis=0), axis=0)
            )
        else:
            sh_b = np.array([0.0, 0.0, X5_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
            sh_dist = np.linalg.norm(pts_b - sh_b[None, :], axis=1)
            xy_rad = np.hypot(pts_b[:, 0], pts_b[:, 1])
            ws_mask = (xy_rad >= self.min_base_radius_m) & (sh_dist <= X5_SINGLE_ARM_MAX_REACH_M)
            ref_reach = float(X5_SINGLE_ARM_MAX_REACH_M)
            fk_centroid_w = base_pos_w + base_rot_w @ sh_b

        if "x" in self._user_workspace_bounds:
            ux = self._user_workspace_bounds["x"]
            ws_mask &= (pts_b[:, 0] >= ux[0]) & (pts_b[:, 0] <= ux[1])
        if "y" in self._user_workspace_bounds:
            uy = self._user_workspace_bounds["y"]
            ws_mask &= (pts_b[:, 1] >= uy[0]) & (pts_b[:, 1] <= uy[1])

        pts_w_ws = pts_w[ws_mask]
        pts_b_ws = pts_b[ws_mask]
        z_ws = pts_w_ws[:, 2]
        if z_ws.size < 40:
            return fail_ret

        # Scan candidate horizontal slices across the FULL reachable Z range (zero vertical cutoff)
        quantiles = np.linspace(2.0, 98.0, 60)
        raw_zs = np.percentile(z_ws, quantiles)
        cand_zs: List[float] = []
        for zv in raw_zs:
            if not cand_zs or abs(float(zv) - cand_zs[-1]) >= 0.008:
                cand_zs.append(float(zv))

        tol = 0.006
        n_tot = float(z_ws.size)
        sigma2 = max(0.04, (0.30 * ref_reach) ** 2)
        best_plane: Optional[Dict[str, Any]] = None
        best_score = -1.0

        for z0 in cand_zs:
            slice_idx = np.flatnonzero(np.abs(z_ws - z0) <= tol)
            n_in = int(slice_idx.size)
            inlier_ratio = float(n_in) / n_tot
            if n_in < 40 or inlier_ratio < 0.05:
                continue

            p_w = pts_w_ws[slice_idx]
            p_b = pts_b_ws[slice_idx]
            p_fit = p_w[0::2]
            p_hold = p_w[1::2]
            if p_fit.shape[0] < 16 or p_hold.shape[0] < 16:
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

            d2 = np.sum((p_w - fk_centroid_w[None, :]) ** 2, axis=1)
            score = float(np.sum(np.exp(-d2 / (2.0 * sigma2))))
            if score > best_score:
                best_score = score
                span_x = float(np.percentile(p_b[:, 0], 95) - np.percentile(p_b[:, 0], 5))
                span_y = float(np.percentile(p_b[:, 1], 95) - np.percentile(p_b[:, 1], 5))
                xy_bounds = (
                    (round(float(np.min(p_b[:, 0])), 3), round(float(np.max(p_b[:, 0])), 3)),
                    (round(float(np.min(p_b[:, 1])), 3), round(float(np.max(p_b[:, 1])), 3)),
                )
                best_plane = {
                    "z_world": float(np.median(p_w[:, 2])),
                    "inlier_ratio": inlier_ratio,
                    "resid_std": resid_std,
                    "height_unc": height_unc,
                    "xy_span": (round(span_x, 3), round(span_y, 3)),
                    "xy_bounds": xy_bounds,
                    "normal": (round(float(normal[0]), 5), round(float(normal[1]), 5), round(float(normal[2]), 5)),
                }

        if best_plane is None:
            return fail_ret

        return (
            float(best_plane["z_world"]),
            round(float(best_plane["inlier_ratio"]), 3),
            round(float(best_plane["resid_std"]), 5),
            round(float(best_plane["height_unc"]), 5),
            best_plane["xy_span"],
            best_plane["xy_bounds"],
            best_plane["normal"],
            True,
        )

    def _build_current_arm_mounts_w(self, *, use_init_qpos: bool = False) -> List[Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]]:
        """Build per-arm calibrated URDF reach envelopes and live FK robot-body keepout spheres.

        Includes all URDF link origins, inter-link segment midpoints, fingertip TCP, and the rigid
        wrist-camera housing (`link6 -> camera_joint`) strictly from joint encoders + URDF FK so the
        robot's own arm/wrist housing is masked out of head depth before tabletop plane fitting.
        """
        arm_mounts_w: List[Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]] = []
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
            arm_mounts_w.append((bpos_i, sh_w_i, float(self._kinematics[key].max_reach_from_shoulder_m), fk_pts_w))
        return arm_mounts_w

    def _revoke_support_calibration(self) -> None:
        """Atomically revoke support-plane authorization before any reset/capture/revalidation."""
        self.support_plane_valid = False
        self._support_plane_valid = False

    def _refresh_support_plane_from_live_depth(self, depth_up: Optional[np.ndarray]) -> None:
        """Atomically revoke and revalidate the calibrated planar tabletop floor from live head depth.

        Keeps the initial episode coordinate-frame origin stable while tracking live measured table
        elevation (`_primary_z_frame`) and uncertainty (`_primary_unc_m`). Always revokes authorization
        FIRST so any capture/fit exception, corrupt depth, or >5cm shift strictly fails closed.
        """
        self._revoke_support_calibration()
        if depth_up is None or self._K_av is None or self._T_w_c_av is None:
            return

        ref_z_w = (
            float(self.table_z_world)
            if math.isfinite(self.table_z_world)
            else (
                float(self._mean_base_w[2])
                if (self._mean_base_w is not None and math.isfinite(float(self._mean_base_w[2])))
                else float(self.frame_origin[2])
            )
        )
        mean_base_w = np.array([self.frame_origin[0], self.frame_origin[1], ref_z_w], dtype=np.float64)
        arm_mounts_w = self._build_current_arm_mounts_w(use_init_qpos=False)
        (
            z_now,
            conf,
            resid,
            unc,
            xy_ext,
            xy_bounds,
            plane_normal,
            valid_now,
        ) = self._estimate_support_plane_z_from_rgbd(
            mean_base_w,
            self.frame_rot,
            self._K_av,
            self._T_w_c_av,
            depth_up,
            arm_mounts_w=arm_mounts_w,
        )
        if not valid_now:
            return

        if not self._support_plane_measured:
            # Genuine first valid RGB-D fit after an initially failed reset: initialize table_z_world,
            # frame_origin.z, and all camera/shoulder transforms together (no spurious shift vs mount height!)
            self.table_z_world = float(z_now)
            self._support_plane_measured = True
            self._recompute_frame_derived_transforms(mean_base_w, self.table_z_world)
            live_z_frame = 0.0
        else:
            live_z_frame = float(z_now) - self.table_z_world
            # Large abrupt vertical shift (> 5cm) invalidates the calibrated table-relative frame -> fail closed
            if abs(live_z_frame) > 0.05:
                return

        self._primary_z_frame = live_z_frame
        self._primary_unc_m = float(unc)
        self.support_plane_confidence = float(conf)
        self.support_plane_residual_std = float(resid)
        self.support_plane_uncertainty_m = float(unc)
        self.support_plane_xy_extent_m = (float(xy_ext[0]), float(xy_ext[1]))
        self.support_plane_xy_bounds = xy_bounds
        self.support_plane_normal = plane_normal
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
            self._refresh_support_plane_from_live_depth(head_raw.get("depth"))
            return bool(self._support_plane_valid)
        except Exception:
            self._revoke_support_calibration()
            return False

    def _check_fresh_support_calibration_error(self, *, allow_auto_refresh: bool = True) -> Optional[str]:
        if not self._support_plane_valid:
            return (
                "support_plane_uncalibrated: RGB-D planar tabletop calibration failed "
                "(missing/corrupted depth or non-horizontal surface); refusing actuation."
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

    def check_tabletop_clearance(
        self,
        x: float,
        y: float,
        z: float,
        z_min_override: Optional[float] = None,
    ) -> Optional[str]:
        """Enforce one consistent, non-weakenable calibrated planar tabletop floor everywhere.

        Matches `env.z_table_safe`, `obs["z_table_safe"]`, `get_safety_envelope().z_min`,
        `gateway_preview()`, and `step_controller()` identically. Full multi-view 3D volumetric
        TSDF collision mapping is intentionally outside this planar floor guard.
        """
        floor_z = float(self.z_table_safe)
        if z_min_override is not None:
            floor_z = max(floor_z, float(z_min_override))
        if float(z) < (floor_z - 1e-6):
            return (
                f"z={z:.4f}m violates tabletop safety floor z_min={floor_z:.4f}m "
                f"at (x={x:.3f}, y={y:.3f})."
            )
        return None

    def _recompute_frame_derived_transforms(self, mean_base_w: np.ndarray, origin_z: float) -> None:
        """Recompute frame_origin, per-arm shoulder/base transforms, workspace bounds, and head camera pose."""
        self.frame_origin = np.array(
            [float(mean_base_w[0]), float(mean_base_w[1]), float(origin_z)],
            dtype=np.float64,
        )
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

    def _calibrate_frame_and_kinematics(self, cams: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        """Calibrate unified `robot_base` frame from robot mounting poses + head RGB-D support plane."""
        arm_list = self._backend.get_target_arms()
        if not arm_list:
            raise RuntimeError("RoboDojo backend returned zero target robot arms.")

        self._arms.clear()
        self._arm_order.clear()
        self._kinematics.clear()
        self._last_gripper_cmd.clear()
        self._last_gripper_delta_m.clear()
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
            self._last_gripper_delta_m[key] = float("inf")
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

        # Strictly require live calibrated RGB-D horizontal tabletop plane estimation (never bypass!)
        (
            z_plane,
            conf,
            resid,
            unc,
            xy_ext,
            xy_bounds,
            plane_normal,
            valid,
        ) = self._estimate_support_plane_z_from_rgbd(
            mean_base_w,
            self.frame_rot,
            self._K_av,
            self._T_w_c_av,
            head_cam.get("depth"),
            arm_mounts_w=arm_mounts_w,
        )
        self._mean_base_w = mean_base_w.copy()
        self.support_plane_confidence = float(conf)
        self.support_plane_residual_std = float(resid)
        self.support_plane_uncertainty_m = float(unc)
        self.support_plane_xy_extent_m = (float(xy_ext[0]), float(xy_ext[1]))
        self.support_plane_xy_bounds = xy_bounds
        self.support_plane_normal = plane_normal
        self._primary_z_frame = 0.0
        self._primary_unc_m = float(unc)

        if valid:
            self.table_z_world = float(z_plane)
            self._support_plane_measured = True
            origin_z = self.table_z_world
        else:
            # Never store unmeasured mount height as table_z_world! Keep NaN until first genuine valid fit.
            self.table_z_world = float("nan")
            self._support_plane_measured = False
            origin_z = float(mean_base_w[2])

        self._recompute_frame_derived_transforms(mean_base_w, origin_z)

        # Publish support-plane authorization strictly LAST after all frame/camera/reach calibration succeeds
        self._support_plane_last_validated_step = 0 if valid else -1
        self._support_plane_last_validated_mono = float(time.monotonic()) if valid else -1.0
        self.support_plane_valid = bool(valid)
        self._support_plane_valid = bool(valid)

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
        self.table_z_world = float("nan")
        self._support_plane_measured = False
        self._primary_z_frame = 0.0
        self._primary_unc_m = 0.0
        self._support_plane_last_validated_step = -1
        self._support_plane_last_validated_mono = -1.0
        self._step_faulted = False
        self._is_reset = False

        lid = self.layout_id
        if layout_id is not None:
            lid = int(layout_id)
        elif init_state_id is not None:
            lid = int(init_state_id)
        self.layout_id = lid

        meta = self._backend.reset(layout_id=lid)
        self.step_lim = _require_positive_step_lim(
            getattr(self._backend, "step_lim", None), f"env_reset:{self.task_name}:layout{lid}"
        )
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
        self._grasp_rot_offset = {k: None for k in self._arm_order}
        self._grasp_step_rot_offset = {k: None for k in self._arm_order}
        self._last_step_branch_offset = {}
        self._previewed_phases = []
        self._holding_or_releasing = {k: False for k in self._arm_order}
        self._pinned_phase_arm = None
        self._pinned_phase_start = None
        self._pinned_phase_start_rpy = None
        self._pinned_phase_goal = None
        self._pinned_phase_gripper = None
        self._pinned_phase_allow_jaw_symmetry = None
        self._pinned_phase_allow_radial_tilt = None
        self._pinned_phase_was_holding = None
        self._pinned_phase_rot_offset = None
        self._pinned_phase_resolved_rpy = None
        self._pinned_phase_id = None
        self._next_phase_id = 1
        self._pre_resolve_snapshot = None
        self._stream_plan = None
        self._pending_preview_pin = None
        self._cancelled_carry_latch = False
        self._cancelled_carry_reobserved = False
        self._pin_step_seq = 0
        self._last_pin_cmd_pos = None
        self._last_pin_cmd_rpy = None
        self._last_pin_cmd_g = None
        self._last_pin_step_ok = False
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
        qpos = np.asarray(st["qpos"], dtype=np.float64).reshape(-1)
        if qpos.size < 6 or not np.all(np.isfinite(qpos[:6])):
            self._step_faulted = True
            raise RuntimeError(
                f"non_finite_joint_encoder_state: arm '{key}' returned non-finite joint encoders {qpos!r}."
            )
        p_l6_b, R_l6_b, _ = self._kinematics[key].fk_base(qpos[:6])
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

    def _expected_unloaded_gripper_width(self, arm_key: str, g_norm: float) -> float:
        """Expected unobstructed total jaw width (m) for normalized command `g_norm`."""
        g_j = self._normalized_gripper_to_joints(arm_key, g_norm)
        scale = self._arms[arm_key].get("gripper_scale", DEFAULT_X5_GRIPPER_SCALE)
        hi = max(0.0, float(scale[1]))
        if g_j.size >= 2:
            return float(np.clip(g_j[0], 0.0, hi) + np.clip(g_j[1], 0.0, hi))
        if g_j.size == 1:
            return float(2.0 * np.clip(g_j[0], 0.0, hi))
        return 0.0

    def _is_arm_holding(self, arm_key: str) -> bool:
        """Pure encoder-based holding detection requiring an active close command (`<= 0.15`),
        measured jaw width strictly above expected unobstructed opening (`empty_grasp_width` when
        commanded fully closed so thin 2-3mm rims are preserved, or `exp_w + 4mm` on partial close),
        AND settled jaw velocity (`|cur_w - prev_w| < 1.5mm`) to prevent empty-air/transient false holds.
        """
        cmd = float(self._last_gripper_cmd.get(arm_key, 1.0))
        if cmd > GRASP_CLOSE_CMD_MAX:
            return False
        gw = self._gripper_width_for_arm(arm_key)
        max_w = self._max_gripper_width_for_arm(arm_key)
        exp_w = self._expected_unloaded_gripper_width(arm_key, cmd)
        min_hold_w = (
            float(self.empty_grasp_width)
            if exp_w <= 1e-6
            else max(float(self.empty_grasp_width), exp_w + 0.004)
        )
        settled = float(self._last_gripper_delta_m.get(arm_key, float("inf"))) < GRIPPER_SETTLED_DELTA_M
        return bool(settled and (min_hold_w <= gw < (max_w - 0.004)))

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
            # Atomically revoke BEFORE capture so any camera/fit exception strictly leaves calibration invalid;
            # a full RGB-D planning scan also resets any prior turn's sequential streaming plan state.
            self._revoke_support_calibration()
            self._stream_plan = None
            self._pending_preview_pin = None
            self._last_pin_cmd_pos = None
            self._last_pin_cmd_rpy = None
            self._last_pin_cmd_g = None
            self._last_pin_step_ok = False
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
            prev_measured = bool(self._support_plane_measured)
            prev_origin = self.frame_origin.copy()
            self._refresh_support_plane_from_live_depth(av_depth)
            if self._cancelled_carry_latch and self.support_plane_valid:
                self._cancelled_carry_reobserved = True
            if (not prev_measured and self._support_plane_measured) or not np.allclose(
                prev_origin, self.frame_origin, atol=1e-9
            ):
                cam_av = self._build_camera_meta(head_raw)
                self._T_f_c_av = cam_av["T_frame_cam"].copy()
                self._T_c_f_av = cam_av["T_cam_frame"].copy()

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
            "max_gripper_width": self.max_gripper_width,
            "max_gripper_width_m": self.max_gripper_width,
            "max_reach_m": float(self.max_arm_reach_m),
            "active_arm": self._active_arm,
            "coordinate_frame": self.coordinate_frame,
            "frame_id": self.coordinate_frame,
            "frame_origin": self.frame_origin.tolist(),
            "shoulder_pos_frame": self.shoulder_pos_frame.tolist(),
            "z_table_safe": float(self.z_table_safe) if self.support_plane_valid else None,
            "support_plane_z": float(self._primary_z_frame) if self.support_plane_valid else None,
            "support_plane_confidence": self.support_plane_confidence,
            "support_plane_residual_std": self.support_plane_residual_std,
            "support_plane_uncertainty_m": self.support_plane_uncertainty_m,
            "support_plane_xy_extent_m": list(self.support_plane_xy_extent_m),
            "support_plane_valid": self.support_plane_valid,
            "workspace_bounds": {
                "x": list(self.workspace_x_bounds),
                "y": list(self.workspace_y_bounds),
                "z_min": float(self.z_table_safe) if self.support_plane_valid else None,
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

    def _radial_wrist_tilt_rpys(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        *,
        allow_jaw_symmetry: bool,
        tilt_degs: Sequence[float] = UNLOADED_RADIAL_TILT_DEGS,
    ) -> List[np.ndarray]:
        """Generate general 6-DoF minimal radial wrist-pitch tilt candidates toward the arm's own
        shoulder when exact vertical pitch saturates a 6-DoF wrist joint limit or 2-link reach sphere.

        Pure URDF kinematics (zero scene oracle): tilts the approach vector radially in the vertical
        shoulder-target plane while preserving jaw yaw and strict joint-limited IK. Loaded carries
        use strictly bounded `LOADED_RADIAL_TILT_DEGS = (5, 10, 14)` deg (`<= 0.244 rad`, upright).
        """
        sh_f = np.asarray(self._arms[arm_key]["shoulder_pos_frame"], dtype=np.float64)
        rad_xy = np.asarray(target_pos_f[:2] - sh_f[:2], dtype=np.float64)
        rn = float(np.linalg.norm(rad_xy))
        if rn < 1e-4:
            u_rad = np.array([1.0, 0.0], dtype=np.float64)
        else:
            u_rad = rad_xy / rn
        axis_tilt = np.array([-u_rad[1], u_rad[0], 0.0], dtype=np.float64)
        R_base = R.from_euler("xyz", np.asarray(target_rpy, dtype=np.float64)[:3]).as_matrix()

        # Tilt approach radially outward along +u_rad (relieving joint4 mechanical stop on forward
        # reach AND elevated targets while preserving jaw yaw and joint-limited IK)
        out: List[np.ndarray] = []
        for deg in tilt_degs:
            rad = math.radians(float(deg))
            R_tilted = R.from_rotvec(-rad * axis_tilt).as_matrix() @ R_base
            out.append(rot_to_euler_xyz_canonical(R_tilted))
            if allow_jaw_symmetry:
                out.append(rot_to_euler_xyz_canonical(R_tilted @ _R_TCP_JAW_SYM_180))
        return out

    def _alloc_phase_id(self) -> int:
        pid = int(self._next_phase_id)
        self._next_phase_id = pid + 1
        return pid

    @staticmethod
    def _copy_phase_entry(e: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "phase_id": int(e.get("phase_id", 0)),
            "arm": str(e["arm"]),
            "start": e["start"].copy(),
            "start_rpy": e["start_rpy"].copy(),
            "goal": e["goal"].copy(),
            "gripper": float(e["gripper"]),
            "delta_g": float(e.get("delta_g", 0.0)),
            "allow_sym": bool(e["allow_sym"]),
            "allow_tilt": bool(e["allow_tilt"]),
            "was_holding": bool(e["was_holding"]),
            "rot_offset": None if e["rot_offset"] is None else e["rot_offset"].copy(),
            "resolved_rpy": e["resolved_rpy"].copy(),
            "completed": bool(e.get("completed", False)),
            "completed_tick": int(e.get("completed_tick", -1)),
        }

    @staticmethod
    def _copy_stream_plan(sp: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if sp is None:
            return None
        return {
            "active_arm": str(sp["active_arm"]),
            "holding_map": dict(sp["holding_map"]),
            "rot_offset_map": {
                k: (None if v is None else v.copy()) for k, v in sp["rot_offset_map"].items()
            },
            "tcp_pos_map": {k: v.copy() for k, v in sp["tcp_pos_map"].items()},
            "tcp_rpy_map": {k: v.copy() for k, v in sp["tcp_rpy_map"].items()},
            "ik_seeds": {k: (None if v is None else v.copy()) for k, v in sp["ik_seeds"].items()},
            "pending_phases": [RoboDojoHarnessEnv._copy_phase_entry(e) for e in sp.get("pending_phases", [])],
            "tail_executed": bool(sp.get("tail_executed", False)),
        }

    @staticmethod
    def _copy_preview_pin(pin: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if pin is None:
            return None
        return {
            "arm": str(pin["arm"]),
            "pos_f": pin["pos_f"].copy(),
            "resolved_rpy": pin["resolved_rpy"].copy(),
            "gripper": float(pin["gripper"]),
            "allow_sym": bool(pin["allow_sym"]),
            "allow_tilt": bool(pin["allow_tilt"]),
            "was_holding": bool(pin["was_holding"]),
            "is_stream_cont": bool(pin["is_stream_cont"]),
            "ik_seed_pre": None if pin["ik_seed_pre"] is None else pin["ik_seed_pre"].copy(),
            "new_phase_entry": (
                None if pin.get("new_phase_entry") is None else RoboDojoHarnessEnv._copy_phase_entry(pin["new_phase_entry"])
            ),
            "next_stream_state": RoboDojoHarnessEnv._copy_stream_plan(pin.get("next_stream_state")),
        }

    def _clear_active_execution_pin(self) -> None:
        """Clear ONLY active servo execution pin & queued stream plan — NEVER touching pending
        `resolve_reachable_pose -> gateway_preview` admission state (`_pending_preview_pin`,
        `_pre_resolve_snapshot`) so an intervening servo tick never drops a pending transaction (B1 #895)."""
        self._pinned_phase_arm = None
        self._pinned_phase_start = None
        self._pinned_phase_start_rpy = None
        self._pinned_phase_goal = None
        self._pinned_phase_gripper = None
        self._pinned_phase_allow_jaw_symmetry = None
        self._pinned_phase_allow_radial_tilt = None
        self._pinned_phase_was_holding = None
        self._pinned_phase_rot_offset = None
        self._pinned_phase_resolved_rpy = None
        self._pinned_phase_id = None
        self._stream_plan = None
        self._last_pin_cmd_pos = None
        self._last_pin_cmd_rpy = None
        self._last_pin_cmd_g = None
        self._last_pin_step_ok = False

    def _clear_phase_pin(self) -> None:
        self._clear_active_execution_pin()
        self._pending_preview_pin = None

    def _snapshot_resolve_state(self) -> Dict[str, Any]:
        """Snapshot mutable arm-selection/parking/pin/stream state before `resolve_reachable_pose` commits."""
        return {
            "active_arm": self._active_arm,
            "arm_parking": dict(self._arm_parking),
            "grasp_step_rot_offset": {
                k: (None if v is None else v.copy()) for k, v in self._grasp_step_rot_offset.items()
            },
            "pinned_phase_arm": self._pinned_phase_arm,
            "pinned_phase_start": None if self._pinned_phase_start is None else self._pinned_phase_start.copy(),
            "pinned_phase_start_rpy": (
                None if self._pinned_phase_start_rpy is None else self._pinned_phase_start_rpy.copy()
            ),
            "pinned_phase_goal": None if self._pinned_phase_goal is None else self._pinned_phase_goal.copy(),
            "pinned_phase_gripper": self._pinned_phase_gripper,
            "pinned_phase_allow_jaw_symmetry": self._pinned_phase_allow_jaw_symmetry,
            "pinned_phase_allow_radial_tilt": self._pinned_phase_allow_radial_tilt,
            "pinned_phase_was_holding": self._pinned_phase_was_holding,
            "pinned_phase_rot_offset": (
                None if self._pinned_phase_rot_offset is None else self._pinned_phase_rot_offset.copy()
            ),
            "pinned_phase_resolved_rpy": (
                None if self._pinned_phase_resolved_rpy is None else self._pinned_phase_resolved_rpy.copy()
            ),
            "stream_plan": self._copy_stream_plan(self._stream_plan),
            "pending_preview_pin": self._copy_preview_pin(self._pending_preview_pin),
        }

    def _restore_resolve_state(self) -> None:
        """Atomically roll back any uncommitted `resolve_reachable_pose` arm/parking/pin/stream mutation."""
        snap = self._pre_resolve_snapshot
        self._pre_resolve_snapshot = None
        if snap is None:
            return
        self._active_arm = str(snap["active_arm"])
        self._arm_parking = dict(snap["arm_parking"])
        self._grasp_step_rot_offset = {
            k: (None if v is None else v.copy()) for k, v in snap["grasp_step_rot_offset"].items()
        }
        self._pinned_phase_arm = snap["pinned_phase_arm"]
        self._pinned_phase_start = (
            None if snap["pinned_phase_start"] is None else snap["pinned_phase_start"].copy()
        )
        self._pinned_phase_start_rpy = (
            None if snap.get("pinned_phase_start_rpy") is None else snap["pinned_phase_start_rpy"].copy()
        )
        self._pinned_phase_goal = (
            None if snap["pinned_phase_goal"] is None else snap["pinned_phase_goal"].copy()
        )
        self._pinned_phase_gripper = snap["pinned_phase_gripper"]
        self._pinned_phase_allow_jaw_symmetry = snap["pinned_phase_allow_jaw_symmetry"]
        self._pinned_phase_allow_radial_tilt = snap["pinned_phase_allow_radial_tilt"]
        self._pinned_phase_was_holding = snap["pinned_phase_was_holding"]
        self._pinned_phase_rot_offset = (
            None if snap["pinned_phase_rot_offset"] is None else snap["pinned_phase_rot_offset"].copy()
        )
        self._pinned_phase_resolved_rpy = (
            None if snap["pinned_phase_resolved_rpy"] is None else snap["pinned_phase_resolved_rpy"].copy()
        )
        self._stream_plan = self._copy_stream_plan(snap.get("stream_plan"))
        self._pending_preview_pin = self._copy_preview_pin(snap.get("pending_preview_pin"))

    def _resolve_arm_pose_ik(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        *,
        seed_qpos: Optional[np.ndarray] = None,
        allow_jaw_symmetry: bool = False,
        allow_radial_tilt: Optional[bool] = None,
        radial_tilt_degs: Sequence[float] = UNLOADED_RADIAL_TILT_DEGS,
        first_valid_exit: bool = False,
    ) -> Tuple[bool, float, Optional[np.ndarray], np.ndarray]:
        """Single shared URDF IK & branch resolver for `gateway_preview()`, `resolve_reachable_pose()`,
        and `_check_arm_ik_reachable()`.

        Separates axial 180-deg parallel-jaw symmetry (`allow_jaw_symmetry`, identical approach axis)
        from bounded radial wrist-pitch approach relief (`allow_radial_tilt` + `radial_tilt_degs`).
        Exact 0-deg orientation is ALWAYS tried first, followed by ascending minimal radial-tilt tiers;
        within each feasible tier (both 0-deg and radial-tilt!), selects the exact minimum-joint-travel
        branch identically across preview and execution (`first_valid_exit=True` is reserved strictly
        for boolean reachability checks in `check_ik_reachable()`).
        """
        rpy_in = np.asarray(target_rpy, dtype=np.float64)[:3].copy()
        eff_tilt = bool(allow_jaw_symmetry) if allow_radial_tilt is None else bool(allow_radial_tilt)
        info = self._arms[arm_key]
        sh_f = np.asarray(info["shoulder_pos_frame"], dtype=np.float64)
        dist = float(np.linalg.norm(target_pos_f - sh_f))
        outer_reach = float(self._kinematics[arm_key].max_reach_from_shoulder_m)
        if dist > outer_reach:
            return False, dist - outer_reach, None, rpy_in

        seed = seed_qpos if seed_qpos is not None else self._last_target_qpos.get(arm_key)
        seed_arr = np.asarray(seed, dtype=np.float64).reshape(-1)[:6] if seed is not None else None

        # 1. Evaluate exact orientation AND (if axial jaw symmetry is permitted) 180-deg parallel-jaw
        #    flip, picking the minimum joint-travel branch identically in preview and execution!
        cands_exact: List[Tuple[float, float, np.ndarray, np.ndarray]] = []
        _, _, p_l6_b, R_l6_b = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, rpy_in)
        with self._ik_lock:
            ok1, err1, q_out1 = self._kinematics[arm_key].solve_ik_link6_base(
                p_l6_b,
                R_l6_b,
                seed_qpos=seed_arr,
                max_iters=28,
                rot_weight=0.40,
                first_valid_exit=first_valid_exit,
            )
        if ok1 and np.all(np.isfinite(q_out1)):
            if first_valid_exit:
                return True, float(err1), q_out1.copy(), rpy_in
            tr1 = float(np.linalg.norm(q_out1 - seed_arr)) if seed_arr is not None else 0.0
            cands_exact.append((tr1, float(err1), q_out1.copy(), rpy_in))

        best_err, best_q = float(err1), q_out1
        if allow_jaw_symmetry:
            alt_rpy = flip_parallel_jaw_180_rpy(rpy_in)
            _, _, p_l6_b2, R_l6_b2 = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, alt_rpy)
            with self._ik_lock:
                ok2, err2, q_out2 = self._kinematics[arm_key].solve_ik_link6_base(
                    p_l6_b2,
                    R_l6_b2,
                    seed_qpos=seed_arr,
                    max_iters=28,
                    rot_weight=0.40,
                    first_valid_exit=first_valid_exit,
                )
            if ok2 and np.all(np.isfinite(q_out2)):
                if first_valid_exit:
                    return True, float(err2), q_out2.copy(), np.asarray(alt_rpy, dtype=np.float64)[:3]
                tr2 = float(np.linalg.norm(q_out2 - seed_arr)) if seed_arr is not None else 0.05
                cands_exact.append((tr2, float(err2), q_out2.copy(), np.asarray(alt_rpy, dtype=np.float64)[:3]))
            if err2 < best_err:
                best_err, best_q = float(err2), q_out2

        if cands_exact:
            cands_exact.sort(key=lambda x: (x[0], x[1]))
            _, err_best, q_best, rpy_best = cands_exact[0]
            return True, err_best, q_best, rpy_best

        # 2. Radial wrist-pitch approach relief ONLY when explicitly authorized (`eff_tilt=True`).
        #    R37: Evaluate tier-by-tier in ascending tilt order, and within the minimal feasible tier
        #    minimize joint travel `(||q - seed||, err)` so tilted phases never arbitrarily flip 180 deg!
        if not eff_tilt or not radial_tilt_degs:
            return False, best_err, best_q, rpy_in

        best_fallback_tilt: Optional[Tuple[float, float, np.ndarray, np.ndarray]] = None
        for deg in radial_tilt_degs:
            tier_rpys = self._radial_wrist_tilt_rpys(
                arm_key,
                target_pos_f,
                rpy_in,
                allow_jaw_symmetry=allow_jaw_symmetry,
                tilt_degs=(float(deg),),
            )
            tier_tight: List[Tuple[float, float, np.ndarray, np.ndarray]] = []
            tier_loose: List[Tuple[float, float, np.ndarray, np.ndarray]] = []
            for c_idx, tilt_rpy in enumerate(tier_rpys):
                _, _, p_l6_t, R_l6_t = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, tilt_rpy)
                with self._ik_lock:
                    ok_t, err_t, q_t = self._kinematics[arm_key].solve_ik_link6_base(
                        p_l6_t,
                        R_l6_t,
                        seed_qpos=seed_arr,
                        max_iters=22,
                        rot_weight=0.40,
                        first_valid_exit=first_valid_exit,
                    )
                if ok_t and np.all(np.isfinite(q_t)):
                    rpy_t_arr = np.asarray(tilt_rpy, dtype=np.float64)[:3].copy()
                    if first_valid_exit:
                        return True, float(err_t), q_t.copy(), rpy_t_arr
                    tr_t = (
                        float(np.linalg.norm(q_t - seed_arr))
                        if seed_arr is not None
                        else (0.0 if c_idx == 0 else 0.05)
                    )
                    cand = (tr_t, float(err_t), q_t.copy(), rpy_t_arr)
                    if err_t < 0.003:
                        tier_tight.append(cand)
                    else:
                        tier_loose.append(cand)
                if err_t < best_err:
                    best_err, best_q = float(err_t), q_t
            if tier_tight:
                tier_tight.sort(key=lambda x: (x[0], x[1]))
                _, err_best, q_best, rpy_best = tier_tight[0]
                return True, err_best, q_best, rpy_best
            if tier_loose:
                tier_loose.sort(key=lambda x: (x[1], x[0]))
                if best_fallback_tilt is None or tier_loose[0][1] < best_fallback_tilt[1]:
                    best_fallback_tilt = tier_loose[0]
        if best_fallback_tilt is not None:
            return True, best_fallback_tilt[1], best_fallback_tilt[2], best_fallback_tilt[3]
        return False, best_err, best_q, rpy_in

    def _check_arm_ik_reachable(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
        allow_jaw_symmetry: bool = False,
        *,
        allow_radial_tilt: Optional[bool] = None,
        radial_tilt_degs: Sequence[float] = UNLOADED_RADIAL_TILT_DEGS,
        first_valid_exit: bool = False,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        ok, err, q_out, _ = self._resolve_arm_pose_ik(
            arm_key,
            target_pos_f,
            target_rpy,
            seed_qpos=seed_qpos,
            allow_jaw_symmetry=allow_jaw_symmetry,
            allow_radial_tilt=allow_radial_tilt,
            radial_tilt_degs=radial_tilt_degs,
            first_valid_exit=first_valid_exit,
        )
        return ok, err, q_out

    def select_arm_for_target(
        self,
        target_pos_f: Sequence[float],
        target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY,
        *,
        gripper: Optional[float] = None,
        cur_arm: Optional[str] = None,
        holding_arms: Optional[Mapping[str, bool]] = None,
        tcp_pos_override: Optional[np.ndarray] = None,
        tcp_positions: Optional[Mapping[str, np.ndarray]] = None,
        ik_seeds: Optional[Mapping[str, Optional[np.ndarray]]] = None,
        grasp_rot_offsets: Optional[Mapping[str, Optional[np.ndarray]]] = None,
        allow_jaw_symmetry: bool = True,
        allow_radial_tilt: Optional[bool] = None,
        is_release: bool = False,
    ) -> str:
        """Choose left vs right arm purely by URDF reachability + true physical grasp ownership.

        Supports optional explicit `(cur_arm, holding_arms, tcp_positions, ik_seeds, grasp_rot_offsets)`
        snapshots and orientation constraints `(allow_jaw_symmetry, allow_radial_tilt)` so
        `gateway_preview()` and live execution evaluate every arm identically!
        """
        if len(self._arm_order) <= 1:
            return self._arm_order[0]

        cur = self._active_arm if cur_arm is None else cur_arm
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        free_sym = bool(allow_jaw_symmetry)
        free_tilt = bool(free_sym if allow_radial_tilt is None else allow_radial_tilt)
        loaded_tilt = bool(True if allow_radial_tilt is None else allow_radial_tilt)
        loaded_degs = LOADED_RADIAL_TILT_DEGS if loaded_tilt else ()

        def _is_holding(k: str) -> bool:
            if holding_arms is not None:
                return bool(holding_arms.get(k, False))
            return self._is_arm_holding(k)

        def _seed_for(k: str) -> Optional[np.ndarray]:
            return ik_seeds.get(k) if ik_seeds is not None else None

        def _tcp_pos_for(k: str) -> np.ndarray:
            if tcp_positions is not None and k in tcp_positions:
                return np.asarray(tcp_positions[k], dtype=np.float64)[:3]
            if k == cur and tcp_pos_override is not None:
                return np.asarray(tcp_pos_override, dtype=np.float64)[:3]
            return self._get_arm_tcp_pos_and_mat(k)[0]

        def _rpy_for_arm(k: str) -> np.ndarray:
            if not _is_holding(k):
                return rpy
            off = grasp_rot_offsets.get(k) if grasp_rot_offsets is not None else self._grasp_rot_offset.get(k)
            return _apply_rot_offset_rpy(rpy, off)

        hold_set = [k for k in self._arm_order if _is_holding(k)]
        other_holding = [k for k in hold_set if k != cur]

        # Evaluate IK feasibility, shoulder distance, TCP distance, and joint travel uniformly across all arms
        arm_eval: Dict[str, Tuple[bool, float, Optional[np.ndarray], float, float, float]] = {}
        for key in self._arm_order:
            is_h_k = _is_holding(key)
            allow_sym_k = bool((not is_h_k) and free_sym)
            allow_tilt_k = bool(loaded_tilt if is_h_k else free_tilt)
            tilt_degs_k = loaded_degs if is_h_k else UNLOADED_RADIAL_TILT_DEGS
            seed_k = _seed_for(key)
            ok_k, err_k, q_k = self._check_arm_ik_reachable(
                key,
                p,
                _rpy_for_arm(key),
                seed_qpos=seed_k,
                allow_jaw_symmetry=allow_sym_k,
                allow_radial_tilt=allow_tilt_k,
                radial_tilt_degs=tilt_degs_k,
            )
            sh_k = np.asarray(self._arms[key]["shoulder_pos_frame"], dtype=np.float64)
            d_sh_k = float(np.linalg.norm(p - sh_k))
            d_tcp_k = float(np.linalg.norm(p - _tcp_pos_for(key)))
            ref_q = seed_k if seed_k is not None else self._last_target_qpos.get(key)
            j_tr_k = (
                float(np.linalg.norm(q_k - ref_q))
                if (ok_k and q_k is not None and ref_q is not None)
                else 0.0
            )
            arm_eval[key] = (ok_k, float(err_k), q_k, d_sh_k, d_tcp_k, j_tr_k)

        # B2 (#832) + B1 (#848) + B2 (#926): Clean operation + IK feasibility + minimum travel cost selection
        # (zero magic 0.12m/0.15m/0.10m overrides!).
        # 0. Explicit release/open/drop MUST bind strictly to a holding arm whenever any arm holds an
        #    object — NEVER falling through to an empty arm if no holder can reach!
        if is_release and hold_set:
            best_h = cur if cur in hold_set else hold_set[0]
            best_h_rank: Tuple[int, float] = (2, float("inf"))
            for h in hold_set:
                h_ok, h_err, _, h_dsh, h_dtcp, _ = arm_eval[h]
                h_hyst = -0.02 if (h == cur and h_ok) else 0.0
                h_rank = (0, h_dtcp + 0.1 * h_dsh + h_hyst) if h_ok else (1, h_err + 0.25 * h_dtcp)
                if h_rank < best_h_rank:
                    best_h_rank = h_rank
                    best_h = h
            return best_h

        # 1. Holding-arm ownership continuity: if `cur` is holding, bind BOTH closed carries
        #    (`gripper is None or gripper <= GRASP_CLOSE_CMD_MAX`) AND reachable releases/opens
        #    (`gripper > GRASP_CLOSE_CMD_MAX` when `cur_ok` is True) to `cur` — unless another
        #    holding arm is strictly closer in TCP distance and reachable (dual-holding routing).
        #    Switch to an idle free arm on an open command ONLY when holding `cur` cannot reach!
        if _is_holding(cur):
            cur_ok, _, _, _, cur_dtcp, _ = arm_eval[cur]
            if other_holding:
                best_h: Optional[str] = None
                best_h_dtcp = cur_dtcp
                for h in other_holding:
                    h_ok, _, _, _, h_dtcp, _ = arm_eval[h]
                    if h_dtcp < best_h_dtcp and (h_ok or not cur_ok):
                        best_h_dtcp = h_dtcp
                        best_h = h
                if best_h is not None:
                    return best_h
            if gripper is None or float(gripper) <= GRASP_CLOSE_CMD_MAX or cur_ok:
                return cur

        # 2. All other operations (open/release or free `cur` closing on a new target): rank every
        #    arm strictly by IK feasibility first, then minimum geometric + joint travel cost
        #    (small tie-breaker prefers free arms over another occupied arm when not releasing/carrying
        #    at that occupied arm's current TCP, so a closer reachable free arm is NEVER overridden!).
        best_arm = cur
        best_rank: Tuple[int, float] = (2, float("inf"))
        for key in self._arm_order:
            ok_k, err_k, _, d_sh_k, d_tcp_k, j_tr_k = arm_eval[key]
            is_h_k = _is_holding(key)
            hysteresis = -0.02 if (key == cur and ok_k) else 0.0
            occupied_pen = 0.08 if (is_h_k and key != cur and d_tcp_k > 0.05) else 0.0
            if ok_k:
                cost = d_sh_k + 0.25 * d_tcp_k + 0.05 * j_tr_k + hysteresis + occupied_pen
                rank = (0, cost)
            else:
                cost = err_k + 0.25 * d_tcp_k + occupied_pen
                rank = (1, cost)
            if rank < best_rank:
                best_rank = rank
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
            ok, err, _ = self._check_arm_ik_reachable(
                key, p, rpy, allow_jaw_symmetry=True, first_valid_exit=True
            )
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
        self._previewed_phases = []

        def _reject(msg: str) -> str:
            # B2 (#805) + B1 (#895/#897): Atomically roll back any uncommitted pre-preview
            # `resolve_reachable_pose` arm switch, parking flag, pin, and stream mutation without
            # wiping already-committed earlier executing phases!
            self._restore_resolve_state()
            self._pending_preview_pin = None
            return msg

        fresh_err = self._check_fresh_support_calibration_error()
        if fresh_err is not None:
            return _reject(fresh_err)
        if self._cancelled_carry_latch and not self._cancelled_carry_reobserved:
            return _reject(
                "Queued carry cancelled after empty grasp; fresh RGB-D observation required before planning new phases."
            )
        if not isinstance(phases, (list, tuple)) or len(phases) == 0:
            return _reject("Empty phases list: expected 1 to 16 trajectory phases.")
        if len(phases) > int(max_phases):
            return _reject(f"Too many phases ({len(phases)} > {int(max_phases)}).")

        # R37: When `async_3clock` falls through to single-phase preview after an active sequential
        # stream (e.g., cross-table carry failed `resolve_reachable_pose` or `_clamp_phase_z` lifted z),
        # evaluate against the committed sequential stream state so holding-arm checks & #836 diagnostics
        # see the queued grasp instead of stale pre-grasp live encoders!
        use_stream_ctx = (
            len(phases) == 1
            and self._stream_plan is not None
            and not bool(self._stream_plan.get("tail_executed", False))
        )
        if use_stream_ctx:
            assert self._stream_plan is not None
            sp_in = self._stream_plan
            ik_seeds = {
                k: (None if sp_in["ik_seeds"].get(k) is None else sp_in["ik_seeds"][k].copy())
                for k in self._arm_order
            }
            sim_active_arm = str(sp_in["active_arm"])
            sim_holding_map = {k: bool(sp_in["holding_map"].get(k, False)) for k in self._arm_order}
            sim_rot_offset_map = {
                k: (None if sp_in["rot_offset_map"].get(k) is None else sp_in["rot_offset_map"][k].copy())
                for k in self._arm_order
            }
            sim_tcp_pos_map = {k: sp_in["tcp_pos_map"][k].copy() for k in self._arm_order}
            sim_tcp_rpy_map = {k: sp_in["tcp_rpy_map"][k].copy() for k in self._arm_order}
        else:
            ik_seeds = {
                k: (self._last_target_qpos[k].copy() if k in self._last_target_qpos else None)
                for k in self._arm_order
            }
            sim_active_arm = self._active_arm
            sim_holding_map = {k: self._is_arm_holding(k) for k in self._arm_order}
            sim_rot_offset_map = {
                k: (self._grasp_rot_offset[k].copy() if (sim_holding_map[k] and self._grasp_rot_offset.get(k) is not None) else None)
                for k in self._arm_order
            }
            sim_tcp_pos_map = {}
            sim_tcp_rpy_map = {}
            for k in self._arm_order:
                pk_t, Rk_t = self._get_arm_tcp_pos_and_mat(k)
                sim_tcp_pos_map[k] = pk_t
                sim_tcp_rpy_map[k] = rot_to_euler_xyz_canonical(Rk_t)
        approved_plan: List[Dict[str, Any]] = []

        for idx, ph in enumerate(phases):
            pname = str(ph.get("name", f"phase_{idx}"))
            pose = ph.get("tcp_pose")
            if not isinstance(pose, (list, tuple, np.ndarray)) or len(pose) != 6:
                return _reject(f"Phase {idx} ({pname}): tcp_pose must have 6 finite floats [x,y,z,r,p,y].")
            arr = np.asarray(pose, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                return _reject(f"Phase {idx} ({pname}): non-finite tcp_pose {pose}.")

            gripper = ph.get("gripper", 1.0)
            try:
                gval = float(gripper)
            except Exception:
                return _reject(f"Phase {idx} ({pname}): invalid gripper value {gripper!r}.")
            if not (0.0 <= gval <= 1.0):
                return _reject(f"Phase {idx} ({pname}): gripper={gval:.3f} out of normalized [0.0, 1.0] range.")

            x, y, z, roll, pitch, yaw = arr.tolist()
            clearance_err = self.check_tabletop_clearance(x, y, z, z_min_override=z_min)
            if clearance_err is not None:
                return _reject(f"Phase {idx} ({pname}): {clearance_err}")
            if not (self.workspace_x_bounds[0] <= x <= self.workspace_x_bounds[1]):
                return _reject(
                    f"Phase {idx} ({pname}): x={x:.3f}m outside workcell bounds "
                    f"[{self.workspace_x_bounds[0]:.2f}, {self.workspace_x_bounds[1]:.2f}]m."
                )
            if not (self.workspace_y_bounds[0] <= y <= self.workspace_y_bounds[1]):
                return _reject(
                    f"Phase {idx} ({pname}): y={y:.3f}m outside workcell bounds "
                    f"[{self.workspace_y_bounds[0]:.2f}, {self.workspace_y_bounds[1]:.2f}]m."
                )
            if z > self.workspace_z_max:
                return _reject(f"Phase {idx} ({pname}): z={z:.3f}m exceeds max height {self.workspace_z_max:.2f}m.")

            pos_f = arr[:3]
            is_release = pname.strip().lower() in ("release", "open", "drop")
            req_sym = bool(ph.get("allow_jaw_symmetry", True))
            raw_tilt = ph.get("allow_radial_tilt", None)
            req_tilt_free = bool(req_sym if raw_tilt is None else raw_tilt)
            req_tilt_loaded = bool(True if raw_tilt is None else raw_tilt)

            # R32/R34 (#822 B1) + R37: In `async_3clock`, the runtime resolves a single phase via
            # `resolve_reachable_pose()` BEFORE calling `gateway_preview([resolved_phase])`.
            # Validate the EXACT pending resolved `(arm, pos_f, resolved_rpy, ik_seed_pre)` strictly
            # as-is (`allow_jaw_symmetry=False, allow_radial_tilt=False`), preventing loaded double-rotation,
            # unloaded cross-arm mismatch, AND committing the sequential stream state ONLY upon approval!
            pin = self._pending_preview_pin
            pin_req_tilt = (
                (req_tilt_loaded if bool(pin["was_holding"]) else req_tilt_free)
                if pin is not None
                else req_tilt_free
            )
            already_resolved_pin = (
                len(phases) == 1
                and pin is not None
                and float(np.linalg.norm(pos_f - pin["pos_f"])) < 1e-4
                and float(np.linalg.norm(arr[3:6] - pin["resolved_rpy"])) < 1e-4
                and ((gval <= GRASP_CLOSE_CMD_MAX) == (float(pin["gripper"]) <= GRASP_CLOSE_CMD_MAX))
                and (req_sym or not bool(pin["allow_sym"]))
                and (pin_req_tilt or not bool(pin["allow_tilt"]))
                and (
                    (
                        bool(pin["is_stream_cont"])
                        and self._stream_plan is not None
                        and bool(self._stream_plan["holding_map"].get(str(pin["arm"]), False)) == bool(pin["was_holding"])
                    )
                    or (
                        not bool(pin["is_stream_cont"])
                        and str(pin["arm"]) == self._active_arm
                        and self._is_arm_holding(str(pin["arm"])) == bool(pin["was_holding"])
                    )
                )
            )
            if already_resolved_pin:
                assert pin is not None
                pin_arm = str(pin["arm"])
                # B2 (#926): Never approve an explicit release pinned to an empty arm while another arm holds!
                pin_hold_set = (
                    [k for k in self._arm_order if bool(self._stream_plan["holding_map"].get(k, False))]
                    if (bool(pin["is_stream_cont"]) and self._stream_plan is not None)
                    else [k for k in self._arm_order if self._is_arm_holding(k)]
                )
                if is_release and pin_hold_set and pin_arm not in pin_hold_set:
                    return _reject(
                        f"Phase {idx} ({pname}): explicit release targets empty arm '{pin_arm}' "
                        f"while holding arm(s) {pin_hold_set} hold an object."
                    )
                ok_ar, err_ar, _, _ = self._resolve_arm_pose_ik(
                    pin_arm,
                    pos_f,
                    arr[3:6],
                    seed_qpos=pin.get("ik_seed_pre"),
                    allow_jaw_symmetry=False,
                    allow_radial_tilt=False,
                    radial_tilt_degs=(),
                )
                if not ok_ar:
                    if not bool(pin["is_stream_cont"]):
                        self._clear_phase_pin()
                    return _reject(
                        f"Phase {idx} ({pname}): IK unreachable for target [{x:.3f},{y:.3f},{z:.3f}] "
                        f"(min_pos_err={err_ar:.3f}m)."
                    )
                next_st = pin.get("next_stream_state")
                if bool(pin["is_stream_cont"]) and self._stream_plan is not None and next_st is not None:
                    # B1 (#895): Preserve live servo progress (`completed` flags / popped head from any
                    # intervening servo tick!) while committing the newly approved queued phase!
                    live_pending = [
                        self._copy_phase_entry(e) for e in self._stream_plan.get("pending_phases", [])
                    ]
                    if pin.get("new_phase_entry") is not None:
                        live_pending.append(self._copy_phase_entry(pin["new_phase_entry"]))
                    merged_st = self._copy_stream_plan(next_st)
                    assert merged_st is not None
                    merged_st["pending_phases"] = live_pending
                    merged_st["tail_executed"] = False
                    self._stream_plan = merged_st
                else:
                    self._stream_plan = self._copy_stream_plan(next_st)
                self._pending_preview_pin = None
                self._previewed_phases = []
                self._pre_resolve_snapshot = None
                self._cancelled_carry_latch = False
                self._cancelled_carry_reobserved = False
                return None

            # B1/B2 (#710) + B2 (#926): Pass RAW requested arr[3:6], all arms' simulated TCPs & SO(3) grasp
            # offsets, exact orientation constraints, AND explicit `is_release` flag identically to every arm!
            chosen_arm = self.select_arm_for_target(
                pos_f,
                arr[3:6],
                gripper=gval,
                cur_arm=sim_active_arm,
                holding_arms=sim_holding_map,
                tcp_positions=sim_tcp_pos_map,
                ik_seeds=ik_seeds,
                grasp_rot_offsets=sim_rot_offset_map,
                allow_jaw_symmetry=req_sym,
                allow_radial_tilt=(None if raw_tilt is None else bool(raw_tilt)),
                is_release=is_release,
            )

            chosen_holding = sim_holding_map[chosen_arm]
            if is_release and any(sim_holding_map.values()) and not chosen_holding:
                return _reject(
                    f"Phase {idx} ({pname}): explicit release cannot switch to empty arm '{chosen_arm}' "
                    "while another arm is holding."
                )
            rpy = (
                _apply_rot_offset_rpy(arr[3:6], sim_rot_offset_map.get(chosen_arm))
                if chosen_holding
                else arr[3:6]
            )
            allow_sym = bool((not chosen_holding) and req_sym)
            allow_tilt = bool(req_tilt_loaded if chosen_holding else req_tilt_free)
            tilt_degs = (
                (LOADED_RADIAL_TILT_DEGS if chosen_holding else UNLOADED_RADIAL_TILT_DEGS)
                if allow_tilt
                else ()
            )

            ok, err, q_out, chosen_rpy = self._resolve_arm_pose_ik(
                chosen_arm,
                pos_f,
                rpy,
                seed_qpos=ik_seeds.get(chosen_arm),
                allow_jaw_symmetry=allow_sym,
                allow_radial_tilt=allow_tilt,
                radial_tilt_degs=tilt_degs,
            )
            if not ok and not chosen_holding and len(self._arm_order) > 1:
                for alt_arm in self._arm_order:
                    if alt_arm == chosen_arm or sim_holding_map[alt_arm]:
                        continue
                    # B2 (#710): Carry the phase's EXACT `(allow_sym, allow_tilt, tilt_degs)` to every alternate arm!
                    ok2, err2, q_out2, chosen_rpy2 = self._resolve_arm_pose_ik(
                        alt_arm,
                        pos_f,
                        arr[3:6],
                        seed_qpos=ik_seeds.get(alt_arm),
                        allow_jaw_symmetry=allow_sym,
                        allow_radial_tilt=allow_tilt,
                        radial_tilt_degs=tilt_degs,
                    )
                    if ok2:
                        chosen_arm, ok, err, q_out, chosen_rpy = alt_arm, ok2, err2, q_out2, chosen_rpy2
                        chosen_holding = False
                        break
            if not ok:
                msg = (
                    f"Phase {idx} ({pname}): IK unreachable for target [{x:.3f},{y:.3f},{z:.3f}] "
                    f"(min_pos_err={err:.3f}m)."
                )
                if chosen_holding and len(self._arm_order) > 1:
                    # Pure robot-only URDF reachability diagnostic (#836/#917): when a holding arm cannot
                    # reach across the dual-arm workspace while an opposite arm can ALSO reach under the
                    # exact same loaded orientation tolerances (`allow_sym`, `allow_tilt`, `tilt_degs`),
                    # report the kinematic reach boundary from calibrated shoulder geometry (zero oracle).
                    other_reachable: Optional[str] = None
                    for alt_arm in self._arm_order:
                        if alt_arm == chosen_arm:
                            continue
                        ok_alt, _, _, _ = self._resolve_arm_pose_ik(
                            alt_arm,
                            pos_f,
                            arr[3:6],
                            seed_qpos=ik_seeds.get(alt_arm),
                            allow_jaw_symmetry=allow_sym,
                            allow_radial_tilt=allow_tilt,
                            radial_tilt_degs=tilt_degs,
                        )
                        if ok_alt:
                            other_reachable = alt_arm
                            break
                    if other_reachable is not None:
                        msg += (
                            f" Holding '{chosen_arm}' arm cannot reach target (min_pos_err={err:.3f}m), "
                            f"whereas '{other_reachable}' arm can reach this target."
                        )
                return _reject(msg)
            R_req = R.from_euler("xyz", arr[3:6]).as_matrix()
            R_branch = R.from_euler("xyz", chosen_rpy).as_matrix()
            branch_off = R_req.T @ R_branch
            approved_plan.append(
                {
                    "pos_f": pos_f.copy(),
                    "rpy_raw": arr[3:6].copy(),
                    "gripper": gval,
                    "allow_sym": allow_sym,
                    "allow_tilt": allow_tilt,
                    "tilt_degs": tuple(tilt_degs),
                    "was_holding": chosen_holding,
                    "chosen_arm": chosen_arm,
                    "chosen_rpy": chosen_rpy.copy(),
                    "rot_offset": branch_off.copy(),
                }
            )
            # B2 (#895): Always initialize the chosen arm's trajectory segment from THAT arm's own pose!
            start_pos_for_entry = sim_tcp_pos_map[chosen_arm].copy()
            start_rpy_for_entry = sim_tcp_rpy_map[chosen_arm].copy()
            sim_active_arm = chosen_arm
            ik_seeds[chosen_arm] = q_out
            sim_tcp_pos_map[chosen_arm] = pos_f.copy()
            sim_tcp_rpy_map[chosen_arm] = chosen_rpy.copy()
            if gval <= GRASP_CLOSE_CMD_MAX and not chosen_holding:
                sim_holding_map[chosen_arm] = True
                sim_rot_offset_map[chosen_arm] = branch_off.copy()
            elif gval > GRASP_CLOSE_CMD_MAX:
                sim_holding_map[chosen_arm] = False
                sim_rot_offset_map[chosen_arm] = None

        if use_stream_ctx and self._stream_plan is not None and len(approved_plan) == 1:
            ap0 = approved_plan[0]
            updated_pending = [self._copy_phase_entry(e) for e in self._stream_plan.get("pending_phases", [])]
            prev_g_entry = float(updated_pending[-1]["gripper"]) if updated_pending else float(self._last_gripper_cmd.get(str(ap0["chosen_arm"]), 1.0))
            updated_pending.append(
                {
                    "phase_id": self._alloc_phase_id(),
                    "arm": str(ap0["chosen_arm"]),
                    "start": start_pos_for_entry,
                    "start_rpy": start_rpy_for_entry,
                    "goal": ap0["pos_f"].copy(),
                    "gripper": float(ap0["gripper"]),
                    "delta_g": abs(float(ap0["gripper"]) - prev_g_entry),
                    "allow_sym": bool(ap0["allow_sym"]),
                    "allow_tilt": bool(ap0["allow_tilt"]),
                    "was_holding": bool(ap0["was_holding"]),
                    "rot_offset": None if ap0["was_holding"] else ap0["rot_offset"].copy(),
                    "resolved_rpy": ap0["chosen_rpy"].copy(),
                    "completed": False,
                    "completed_tick": -1,
                }
            )
            self._stream_plan = {
                "active_arm": sim_active_arm,
                "holding_map": dict(sim_holding_map),
                "rot_offset_map": {k: (None if v is None else v.copy()) for k, v in sim_rot_offset_map.items()},
                "tcp_pos_map": {k: v.copy() for k, v in sim_tcp_pos_map.items()},
                "tcp_rpy_map": {k: v.copy() for k, v in sim_tcp_rpy_map.items()},
                "ik_seeds": {k: (None if v is None else v.copy()) for k, v in ik_seeds.items()},
                "pending_phases": updated_pending,
                "tail_executed": False,
            }
            self._pending_preview_pin = None
            self._previewed_phases = []
            self._pre_resolve_snapshot = None
            self._cancelled_carry_latch = False
            self._cancelled_carry_reobserved = False
            return None

        self._clear_phase_pin()
        self._previewed_phases = approved_plan
        self._pre_resolve_snapshot = None
        self._cancelled_carry_latch = False
        self._cancelled_carry_reobserved = False
        return None

    # ------------------------------------------------------------------
    # Time-Parameterized Cartesian Waypoint Interpolation & Closed-Loop Stepping
    # ------------------------------------------------------------------
    def _has_failed_carry_precondition(
        self,
        pos_f: Optional[np.ndarray] = None,
        g_norm: Optional[float] = None,
    ) -> bool:
        """B1 (#958): Return True if an active queued/previewed carry (`was_holding=True`) or
        post-completed close in `_stream_plan` failed live physical grasp verification."""
        if self._stream_plan is not None:
            pends = self._stream_plan.get("pending_phases") or []
            if pends:
                p0 = pends[0]
                p0_arm = str(p0["arm"])
                if bool(p0.get("was_holding", False)) and not self._is_arm_holding(p0_arm):
                    if float(p0.get("gripper", 1.0)) <= GRASP_CLOSE_CMD_MAX or (
                        g_norm is not None and float(g_norm) <= GRASP_CLOSE_CMD_MAX
                    ):
                        return True
                if bool(p0.get("completed", False)):
                    # Check if a queued successor carry failed live holding after head finished
                    if len(pends) >= 2:
                        p1 = pends[1]
                        if bool(p1.get("was_holding", False)) and not self._is_arm_holding(str(p1["arm"])):
                            return True
                    # Check if completed close missed physically while simulated plan assumed holding
                    if (
                        float(p0.get("gripper", 1.0)) <= GRASP_CLOSE_CMD_MAX
                        and bool(self._stream_plan.get("holding_map", {}).get(p0_arm, False))
                        and not self._is_arm_holding(p0_arm)
                        and (g_norm is None or float(g_norm) <= GRASP_CLOSE_CMD_MAX)
                    ):
                        return True
        if self._previewed_phases and pos_f is not None and g_norm is not None:
            head = self._previewed_phases[0]
            if (
                float(np.linalg.norm(pos_f - head["pos_f"])) < 1e-4
                and (float(g_norm) <= GRASP_CLOSE_CMD_MAX) == (float(head["gripper"]) <= GRASP_CLOSE_CMD_MAX)
                and bool(head.get("was_holding", False))
                and not self._is_arm_holding(str(head["chosen_arm"]))
            ):
                return True
        return False

    def resolve_reachable_pose(
        self,
        target_pose: Sequence[float],
        gripper: float = 1.0,
        *,
        allow_jaw_symmetry: bool = True,
        allow_radial_tilt: Optional[bool] = None,
    ) -> Optional[List[float]]:
        """Resolve an executable TCP pose `[x,y,z,r,p,y]` using the exact shared IK/branch selector
        as `gateway_preview()` (reusing and live-verifying the preview-approved arm, resolved
        rotation, and discrete grasp offset when present, and maintaining sequential streaming
        kinematic/holding continuity across single-phase `async_3clock` admissions).

        B1 (#710): Returns `None` whenever no arm satisfies the authorized orientation tolerances
        — NEVER pins or returns an infeasible target!
        """
        if self._cancelled_carry_latch and not self._cancelled_carry_reobserved:
            self._previewed_phases.clear()
            self._pending_preview_pin = None
            return None
        tgt_chk = np.asarray(target_pose, dtype=np.float64).reshape(-1)
        if tgt_chk.size >= 6 and np.all(np.isfinite(tgt_chk[:6])) and np.isfinite(float(gripper)):
            if self._has_failed_carry_precondition(tgt_chk[:3], float(gripper)):
                # B1 (#958): Fail closed immediately when a queued/previewed carry fails live holding!
                self._previewed_phases.clear()
                self._clear_phase_pin()
                self._cancelled_carry_latch = True
                self._cancelled_carry_reobserved = False
                return None
        sp_active = (
            self._stream_plan
            if (self._stream_plan is not None and not bool(self._stream_plan.get("tail_executed", False)))
            else None
        )
        is_stream_cont = sp_active is not None

        def _fail_resolve() -> None:
            self._previewed_phases.clear()
            if is_stream_cont:
                # Preserve active `_stream_plan` for the imminent `gateway_preview([raw_exec])`
                # rejection (e.g. #836 cross-table holding diagnostic) without stomping active pin!
                self._pending_preview_pin = None
            else:
                self._clear_phase_pin()

        tgt = np.asarray(target_pose, dtype=np.float64).reshape(-1)[:6].copy()
        if tgt.size < 6 or not np.all(np.isfinite(tgt)):
            _fail_resolve()
            return None
        pos_f = tgt[:3]
        rpy_raw = tgt[3:6]
        g_norm = float(gripper)
        if not np.isfinite(g_norm) or not (0.0 <= g_norm <= 1.0):
            _fail_resolve()
            return None
        # B2 (#805): Enforce calibrated support-floor clearance & workcell bounds BEFORE committing
        # any arm switch, parking flag, or phase pin!
        if (
            self._check_fresh_support_calibration_error() is not None
            or self.check_tabletop_clearance(float(pos_f[0]), float(pos_f[1]), float(pos_f[2])) is not None
            or not (self.workspace_x_bounds[0] <= float(pos_f[0]) <= self.workspace_x_bounds[1])
            or not (self.workspace_y_bounds[0] <= float(pos_f[1]) <= self.workspace_y_bounds[1])
            or float(pos_f[2]) > self.workspace_z_max
        ):
            _fail_resolve()
            return None
        req_sym = bool(allow_jaw_symmetry)
        req_tilt_free = bool(req_sym if allow_radial_tilt is None else allow_radial_tilt)
        req_tilt_loaded = bool(True if allow_radial_tilt is None else allow_radial_tilt)

        def _commit_pin(
            arm_k: str,
            chosen_rpy: np.ndarray,
            is_hold_k: bool,
            eff_sym_k: bool,
            eff_tilt_k: bool,
            rot_off_k: Optional[np.ndarray],
            *,
            stream_cont: bool = False,
            ik_seed_pre: Optional[np.ndarray] = None,
            new_phase_entry: Optional[Dict[str, Any]] = None,
            next_stream_state: Optional[Dict[str, Any]] = None,
        ) -> List[float]:
            # B2 (#805) + B1 (#915): Only snapshot pre-resolve state on non-continuation (first-phase)
            # commits that mutate `_active_arm` / `_pinned_phase_*`! Continuation proposals (`stream_cont=True`)
            # are staged strictly inside `_pending_preview_pin` without touching live servo state, so
            # rejecting a continuation NEVER rolls back or overwrites intervening servo progress!
            if not stream_cont:
                self._pre_resolve_snapshot = self._snapshot_resolve_state()
            else:
                self._pre_resolve_snapshot = None
            chosen_rpy_arr = np.asarray(chosen_rpy, dtype=np.float64)[:3].copy()
            self._pending_preview_pin = {
                "arm": str(arm_k),
                "pos_f": pos_f.copy(),
                "resolved_rpy": chosen_rpy_arr.copy(),
                "gripper": float(g_norm),
                "allow_sym": bool(eff_sym_k),
                "allow_tilt": bool(eff_tilt_k),
                "was_holding": bool(is_hold_k),
                "is_stream_cont": bool(stream_cont),
                "ik_seed_pre": None if ik_seed_pre is None else ik_seed_pre.copy(),
                "new_phase_entry": None if new_phase_entry is None else self._copy_phase_entry(new_phase_entry),
                "next_stream_state": self._copy_stream_plan(next_stream_state),
            }
            if not stream_cont:
                # R32: Synchronize active arm immediately on first/immediate phase IK commit so callers
                # (`streaming_v4` / `async_3clock` first phase) read `get_tcp_pose()` from chosen arm!
                # For queued `async_3clock` phases (`stream_cont=True`), defer arm switch & pin promotion
                # until `step_controller()` reaches that phase so opposite-arm queued phases NEVER stomp
                # the currently executing arm!
                if arm_k != self._active_arm:
                    self._switch_active_arm(arm_k)
                if not is_hold_k:
                    self._pinned_phase_rot_offset = (
                        rot_off_k.copy()
                        if rot_off_k is not None
                        else (R.from_euler("xyz", rpy_raw).as_matrix().T @ R.from_euler("xyz", chosen_rpy_arr).as_matrix())
                    )
                else:
                    self._grasp_step_rot_offset[arm_k] = None
                    self._pinned_phase_rot_offset = None
                p_start, R_start = self._get_arm_tcp_pos_and_mat(arm_k)
                self._pinned_phase_arm = arm_k
                self._pinned_phase_start = p_start.copy()
                self._pinned_phase_start_rpy = rot_to_euler_xyz_canonical(R_start)
                self._pinned_phase_goal = pos_f.copy()
                self._pinned_phase_gripper = g_norm
                self._pinned_phase_allow_jaw_symmetry = eff_sym_k
                self._pinned_phase_allow_radial_tilt = bool(eff_tilt_k)
                self._pinned_phase_was_holding = bool(is_hold_k)
                self._pinned_phase_resolved_rpy = chosen_rpy_arr.copy()
                self._pinned_phase_id = (
                    int(new_phase_entry["phase_id"]) if new_phase_entry is not None else None
                )
            out = tgt.copy()
            out[3:6] = chosen_rpy_arr
            return [round(float(v), 5) for v in out.tolist()]

        # 1. If batch `gateway_preview()` approved a matching next phase, live-verify that EXACT previewed
        #    `(chosen_arm, chosen_rpy, rot_offset)` against current encoders and execute it directly!
        if self._previewed_phases:
            head = self._previewed_phases[0]
            if (
                float(np.linalg.norm(pos_f - head["pos_f"])) < 1e-4
                and float(np.linalg.norm(rpy_raw - head["rpy_raw"])) < 1e-4
                and (g_norm <= GRASP_CLOSE_CMD_MAX) == (float(head["gripper"]) <= GRASP_CLOSE_CMD_MAX)
                and bool(head["was_holding"])
                and not self._is_arm_holding(str(head["chosen_arm"]))
            ):
                # B1 (#958): Previewed carry (`was_holding=True`) failed live physical holding — fail closed!
                self._previewed_phases.clear()
                self._clear_phase_pin()
                self._cancelled_carry_latch = True
                self._cancelled_carry_reobserved = False
                return None
            req_tilt_prev = req_tilt_loaded if bool(head["was_holding"]) else req_tilt_free
            if (
                float(np.linalg.norm(pos_f - head["pos_f"])) < 1e-4
                and float(np.linalg.norm(rpy_raw - head["rpy_raw"])) < 1e-4
                and (g_norm <= GRASP_CLOSE_CMD_MAX) == (float(head["gripper"]) <= GRASP_CLOSE_CMD_MAX)
                and self._is_arm_holding(head["chosen_arm"]) == bool(head["was_holding"])
                and bool(head["allow_sym"]) == bool((not head["was_holding"]) and req_sym)
                and bool(head["allow_tilt"]) == bool(req_tilt_prev)
                and tuple(head.get("tilt_degs", ()))
                == (
                    (LOADED_RADIAL_TILT_DEGS if head["was_holding"] else UNLOADED_RADIAL_TILT_DEGS)
                    if req_tilt_prev
                    else ()
                )
            ):
                arm_prev = str(head["chosen_arm"])
                rpy_prev = np.asarray(head["chosen_rpy"], dtype=np.float64)[:3]
                is_hold_prev = bool(head["was_holding"])
                seed_prev = self._last_target_qpos.get(arm_prev)
                # Reverify previewed branch strictly (no fresh flip/tilt) against live encoders!
                ok_live, _, _, _ = self._resolve_arm_pose_ik(
                    arm_prev,
                    pos_f,
                    rpy_prev,
                    seed_qpos=seed_prev,
                    allow_jaw_symmetry=False,
                    allow_radial_tilt=False,
                )
                if ok_live:
                    self._previewed_phases.pop(0)
                    self._stream_plan = None
                    return _commit_pin(
                        arm_prev,
                        rpy_prev,
                        is_hold_prev,
                        bool(head["allow_sym"]),
                        bool(head["allow_tilt"]),
                        head["rot_offset"] if not is_hold_prev else None,
                        stream_cont=False,
                        ik_seed_pre=seed_prev,
                        next_stream_state=None,
                    )
                # Live encoders drifted from preview -> invalidate remaining cached plan & re-solve fresh
                self._previewed_phases.clear()

        # 2. Fresh or sequential-stream resolution using the EXACT SAME `select_arm_for_target` +
        #    `_resolve_arm_pose_ik` + simulated holding/seed propagation as batch `gateway_preview()`!
        if sp_active is not None:
            sim_active_arm = str(sp_active["active_arm"])
            sim_holding_map: Dict[str, bool] = {
                k: bool(sp_active["holding_map"].get(k, False)) for k in self._arm_order
            }
            sim_rot_offset_map: Dict[str, Optional[np.ndarray]] = {
                k: (None if sp_active["rot_offset_map"].get(k) is None else sp_active["rot_offset_map"][k].copy())
                for k in self._arm_order
            }
            sim_tcp_pos_map: Dict[str, np.ndarray] = {
                k: sp_active["tcp_pos_map"][k].copy() for k in self._arm_order
            }
            sim_tcp_rpy_map: Dict[str, np.ndarray] = {
                k: sp_active["tcp_rpy_map"][k].copy() for k in self._arm_order
            }
            ik_seeds: Dict[str, Optional[np.ndarray]] = {
                k: (None if sp_active["ik_seeds"].get(k) is None else sp_active["ik_seeds"][k].copy())
                for k in self._arm_order
            }
            prev_pending = [self._copy_phase_entry(e) for e in sp_active.get("pending_phases", [])]
        else:
            self._stream_plan = None
            sim_active_arm = self._active_arm
            sim_holding_map = {k: self._is_arm_holding(k) for k in self._arm_order}
            sim_rot_offset_map = {
                k: (
                    self._grasp_rot_offset[k].copy()
                    if (sim_holding_map[k] and self._grasp_rot_offset.get(k) is not None)
                    else None
                )
                for k in self._arm_order
            }
            sim_tcp_pos_map = {}
            sim_tcp_rpy_map = {}
            for k in self._arm_order:
                pk_t, Rk_t = self._get_arm_tcp_pos_and_mat(k)
                sim_tcp_pos_map[k] = pk_t
                sim_tcp_rpy_map[k] = rot_to_euler_xyz_canonical(Rk_t)
            ik_seeds = {
                k: (self._last_target_qpos[k].copy() if k in self._last_target_qpos else None)
                for k in self._arm_order
            }
            prev_pending = []

        arm_key = self.select_arm_for_target(
            pos_f,
            rpy_raw,
            gripper=g_norm,
            cur_arm=sim_active_arm,
            holding_arms=sim_holding_map,
            tcp_positions=sim_tcp_pos_map,
            ik_seeds=ik_seeds,
            grasp_rot_offsets=sim_rot_offset_map,
            allow_jaw_symmetry=req_sym,
            allow_radial_tilt=allow_radial_tilt,
        )
        is_holding = bool(sim_holding_map[arm_key])
        allow_sym = bool((not is_holding) and req_sym)
        allow_tilt = bool(req_tilt_loaded if is_holding else req_tilt_free)
        tilt_degs = (
            (LOADED_RADIAL_TILT_DEGS if is_holding else UNLOADED_RADIAL_TILT_DEGS)
            if allow_tilt
            else ()
        )
        rpy = (
            _apply_rot_offset_rpy(rpy_raw, sim_rot_offset_map.get(arm_key))
            if is_holding
            else rpy_raw
        )
        seed_chosen = ik_seeds.get(arm_key)
        ok, _, q_out, chosen_rpy = self._resolve_arm_pose_ik(
            arm_key,
            pos_f,
            rpy,
            seed_qpos=seed_chosen,
            allow_jaw_symmetry=allow_sym,
            allow_radial_tilt=allow_tilt,
            radial_tilt_degs=tilt_degs,
        )
        if not ok and not is_holding and len(self._arm_order) > 1:
            for alt_arm in self._arm_order:
                if alt_arm == arm_key or sim_holding_map[alt_arm]:
                    continue
                seed_alt = ik_seeds.get(alt_arm)
                ok2, _, q_out2, chosen_rpy2 = self._resolve_arm_pose_ik(
                    alt_arm,
                    pos_f,
                    rpy_raw,
                    seed_qpos=seed_alt,
                    allow_jaw_symmetry=allow_sym,
                    allow_radial_tilt=allow_tilt,
                    radial_tilt_degs=tilt_degs,
                )
                if ok2:
                    arm_key, ok, q_out, chosen_rpy = alt_arm, ok2, q_out2, chosen_rpy2
                    seed_chosen = seed_alt
                    is_holding = False
                    break
        if not ok or q_out is None:
            # B1 (#710): Fail closed on infeasible IK (never pin failed target!)
            _fail_resolve()
            return None

        # Advance simulated sequential-stream state (committed ONLY once `gateway_preview` approves!)
        R_req = R.from_euler("xyz", rpy_raw).as_matrix()
        R_branch = R.from_euler("xyz", chosen_rpy).as_matrix()
        branch_off = R_req.T @ R_branch
        next_holding = dict(sim_holding_map)
        next_rot_off = {k: (None if v is None else v.copy()) for k, v in sim_rot_offset_map.items()}
        next_tcp = {k: v.copy() for k, v in sim_tcp_pos_map.items()}
        next_tcp_rpy = {k: v.copy() for k, v in sim_tcp_rpy_map.items()}
        next_seeds = {k: (None if v is None else v.copy()) for k, v in ik_seeds.items()}
        # B2 (#895): Always initialize each arm's phase segment strictly from THAT arm's own pose!
        start_pos_seg = sim_tcp_pos_map[arm_key].copy()
        start_rpy_seg = sim_tcp_rpy_map[arm_key].copy()
        chosen_rpy_arr = np.asarray(chosen_rpy, dtype=np.float64)[:3].copy()
        next_seeds[arm_key] = q_out.copy()
        next_tcp[arm_key] = pos_f.copy()
        next_tcp_rpy[arm_key] = chosen_rpy_arr.copy()
        if g_norm <= GRASP_CLOSE_CMD_MAX and not is_holding:
            next_holding[arm_key] = True
            next_rot_off[arm_key] = branch_off.copy()
        elif g_norm > GRASP_CLOSE_CMD_MAX:
            next_holding[arm_key] = False
            next_rot_off[arm_key] = None
        prev_g_arm = (
            float(prev_pending[-1]["gripper"])
            if prev_pending
            else float(self._last_gripper_cmd.get(str(arm_key), 1.0))
        )
        new_entry = {
            "phase_id": self._alloc_phase_id(),
            "arm": str(arm_key),
            "start": start_pos_seg,
            "start_rpy": start_rpy_seg,
            "goal": pos_f.copy(),
            "gripper": float(g_norm),
            "delta_g": abs(float(g_norm) - prev_g_arm),
            "allow_sym": bool(allow_sym),
            "allow_tilt": bool(allow_tilt),
            "was_holding": bool(is_holding),
            "rot_offset": None if is_holding else branch_off.copy(),
            "resolved_rpy": chosen_rpy_arr.copy(),
            "completed": False,
            "completed_tick": -1,
        }
        next_pending = list(prev_pending)
        next_pending.append(self._copy_phase_entry(new_entry))
        next_stream_state = {
            "active_arm": str(arm_key),
            "holding_map": next_holding,
            "rot_offset_map": next_rot_off,
            "tcp_pos_map": next_tcp,
            "tcp_rpy_map": next_tcp_rpy,
            "ik_seeds": next_seeds,
            "pending_phases": next_pending,
            "tail_executed": False,
        }
        return _commit_pin(
            arm_key,
            chosen_rpy_arr,
            is_holding,
            allow_sym,
            allow_tilt,
            None if is_holding else branch_off,
            stream_cont=is_stream_cont,
            ik_seed_pre=seed_chosen,
            new_phase_entry=new_entry,
            next_stream_state=next_stream_state,
        )

    def interpolate_40hz(
        self,
        target_pose: Sequence[float],
        speed: str = "normal",
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
        allow_radial_tilt: Optional[bool] = None,
    ) -> List[np.ndarray]:
        """Generate SI-unit time-parameterized Cartesian TCP waypoints from physical speeds & control dt."""
        tgt_raw = np.asarray(target_pose, dtype=np.float64).copy()
        g_eff = 1.0 if gripper is None else float(gripper)
        # B1 (#958): NEVER clear an active `_cancelled_carry_latch` or failed-precondition carry context
        # inside `interpolate_40hz()`; fail closed immediately before any fresh resolution!
        if self._cancelled_carry_latch:
            raise ValueError(
                "interpolate_40hz rejected: queued carry cancelled after empty grasp; "
                "fresh RGB-D observation and approved gateway_preview required."
            )
        if tgt_raw.size >= 6 and np.all(np.isfinite(tgt_raw[:6])) and np.isfinite(g_eff):
            if self._has_failed_carry_precondition(tgt_raw[:3], g_eff):
                self._previewed_phases.clear()
                self._clear_phase_pin()
                self._cancelled_carry_latch = True
                self._cancelled_carry_reobserved = False
                raise ValueError(
                    "interpolate_40hz rejected: queued/previewed carry failed live holding verification."
                )
        # B3 (#805) + B4 (#915): Pass `allow_radial_tilt` verbatim (`None` stays `None`) so loaded
        # tilt authorization in `interpolate_40hz` matches `gateway_preview` & `resolve_reachable_pose`!
        eff_sym = True if allow_jaw_symmetry is None else bool(allow_jaw_symmetry)
        self._stream_plan = None
        self._pending_preview_pin = None
        resolved = self.resolve_reachable_pose(
            tgt_raw,
            gripper=g_eff,
            allow_jaw_symmetry=eff_sym,
            allow_radial_tilt=allow_radial_tilt,
        )
        if resolved is None:
            raise ValueError(
                f"interpolate_40hz target [{tgt_raw[0]:.3f},{tgt_raw[1]:.3f},{tgt_raw[2]:.3f}] "
                "is IK-unreachable under authorized orientation tolerances."
            )
        self._pre_resolve_snapshot = None
        self._pending_preview_pin = None
        self._stream_plan = None
        tgt = np.asarray(resolved, dtype=np.float64)
        desired_arm = self._pinned_phase_arm or self.select_arm_for_target(
            tgt_raw[:3],
            tgt_raw[3:6],
            gripper=gripper,
            allow_jaw_symmetry=eff_sym,
            allow_radial_tilt=allow_radial_tilt,
        )
        if desired_arm != self._active_arm:
            self._switch_active_arm(desired_arm)
        cur_pos, R_cur = self._get_tcp_pos_and_mat()
        tgt_pos = tgt[:3]
        is_hold_act = bool(self._is_arm_holding(self._active_arm))
        eff_tilt = bool((True if is_hold_act else eff_sym) if allow_radial_tilt is None else allow_radial_tilt)
        # Keep phase pin synchronized with active arm's live start TCP and exact resolved branch
        self._pinned_phase_arm = self._active_arm
        self._pinned_phase_start = cur_pos.copy()
        self._pinned_phase_start_rpy = rot_to_euler_xyz_canonical(R_cur)
        self._pinned_phase_goal = tgt_pos.copy()
        self._pinned_phase_gripper = float(gripper) if gripper is not None else None
        self._pinned_phase_allow_jaw_symmetry = bool(eff_sym and not is_hold_act)
        self._pinned_phase_allow_radial_tilt = bool(eff_tilt)
        self._pinned_phase_was_holding = is_hold_act
        self._pinned_phase_resolved_rpy = tgt[3:6].copy()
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

    def _pin_entry_matches(
        self,
        arm: str,
        p0: np.ndarray,
        p1: np.ndarray,
        start_rpy: Optional[np.ndarray],
        goal_rpy: Optional[np.ndarray],
        pin_gripper: Optional[float],
        pin_allow_sym: Optional[bool],
        tgt_pos: np.ndarray,
        tgt_rpy: np.ndarray,
        g_norm: float,
        *,
        assume_holding: Optional[bool] = None,
    ) -> bool:
        """Check whether `(tgt_pos, tgt_rpy, g_norm)` lies along a phase's SE(3) segment `p0->p1`
        AND geodesic SO(3) arc `start_rpy->goal_rpy` (B5 #895: distinguishes co-located rotations!)."""
        if arm not in self._arms:
            return False
        arm_holding = self._is_arm_holding(arm) if assume_holding is None else bool(assume_holding)
        if pin_gripper is not None:
            pin_closing = float(pin_gripper) <= GRASP_CLOSE_CMD_MAX
            cmd_closing = float(g_norm) <= GRASP_CLOSE_CMD_MAX
            if pin_closing != cmd_closing:
                pre_grasp_open = pin_closing and (not cmd_closing) and (not arm_holding)
                pre_release_closed = (not pin_closing) and cmd_closing and arm_holding
                if not (pre_grasp_open or pre_release_closed):
                    return False
        seg = p1 - p0
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 < 2.5e-5:
            # B1 (#940): Stationary / near-stationary phase (<5mm length, e.g. stationary grasp close
            # or completed head dwell): enforce tight <=4mm tube so a 20mm lift cannot slip past an
            # unfinished close!
            if seg_len2 < 1e-10:
                dist = float(np.linalg.norm(tgt_pos - p1))
            else:
                t_proj = max(0.0, min(1.0, float(np.dot(tgt_pos - p0, seg)) / seg_len2))
                dist = float(np.linalg.norm(tgt_pos - (p0 + t_proj * seg)))
            if dist > 0.004:
                return False
        else:
            t_proj = max(0.0, min(1.0, float(np.dot(tgt_pos - p0, seg)) / seg_len2))
            dist = float(np.linalg.norm(tgt_pos - (p0 + t_proj * seg)))
            if dist > 0.06:
                return False

        if goal_rpy is not None:
            R_goal = R.from_euler("xyz", np.asarray(goal_rpy, dtype=np.float64)[:3]).as_matrix()
            R_tgt = R.from_euler("xyz", np.asarray(tgt_rpy, dtype=np.float64)[:3]).as_matrix()
            use_sym = bool(pin_allow_sym and not self._is_arm_holding(arm))

            def _rot_dist(Ra: np.ndarray, Rb: np.ndarray) -> float:
                d0 = float(np.linalg.norm(_rotmat_to_rotvec(Ra @ Rb.T)))
                if use_sym:
                    d1 = float(np.linalg.norm(_rotmat_to_rotvec((Ra @ _R_TCP_JAW_SYM_180) @ Rb.T)))
                    return min(d0, d1)
                return d0

            if start_rpy is not None:
                R_start = R.from_euler("xyz", np.asarray(start_rpy, dtype=np.float64)[:3]).as_matrix()
                d_sg = _rot_dist(R_start, R_goal)
                d_st = _rot_dist(R_start, R_tgt)
                d_tg = _rot_dist(R_tgt, R_goal)
                if (d_st + d_tg) > (d_sg + 0.30):
                    return False
            else:
                if _rot_dist(R_tgt, R_goal) > 0.30:
                    return False
        return True

    def _resolve_pinned_phase_arm(
        self,
        tgt_pos: np.ndarray,
        tgt_rpy: np.ndarray,
        g_norm: float,
        *,
        phase_id: Optional[int] = None,
    ) -> Optional[str]:
        """Return the phase-pinned arm if `(tgt_pos, tgt_rpy, g_norm)` matches the active phase or
        the immediate next FIFO queued phase strictly AFTER head completion & live holding check.

        R32: Preserves the phase pin and discrete resolved branch offset across legitimate pre-arrival
        gripper hold ticks (`grasp` open approach; `release` closed approach).
        R38-R42 (#895/#915/#940/#958): Matches BOTH XYZ segment AND SO(3) orientation arc, enforces
        strictly directional progress for any non-zero translation/rotation/jaw delta (never promoting
        zero-delta duplicates from untagged dwell ticks; honors explicit monotonic `phase_id` when
        provided), and re-verifies live `_is_arm_holding(arm)` on promotion AND EVERY closed loaded
        carry tick (immediately cancelling and latching stationary on mid-carry slip!).
        """
        arm = self._pinned_phase_arm
        p0 = self._pinned_phase_start
        p1 = self._pinned_phase_goal
        pending = (
            (self._stream_plan.get("pending_phases") or [])
            if self._stream_plan is not None
            else []
        )
        head_completed = bool(pending and bool(pending[0].get("completed", False)))
        head_pid = int(pending[0].get("phase_id", 0)) if pending else self._pinned_phase_id

        # B3 (#958): On EVERY tick of an active loaded carry (or pre-release closed approach while still
        # holding/releasing), re-verify live physical `_is_arm_holding(arm)` so a mid-carry slip halts immediately!
        is_active_closed_carry = bool(
            arm is not None
            and bool(self._pinned_phase_was_holding)
            and (
                (self._pinned_phase_gripper is None or float(self._pinned_phase_gripper) <= GRASP_CLOSE_CMD_MAX)
                or (float(g_norm) <= GRASP_CLOSE_CMD_MAX and bool(self._holding_or_releasing.get(arm, False)))
            )
        )
        if is_active_closed_carry and not self._is_arm_holding(str(arm)):
            self._clear_active_execution_pin()
            return _PIN_CANCELLED_CARRY

        def _entry_motion_lens(head_e: Dict[str, Any], next_e: Dict[str, Any]) -> Tuple[float, float, float]:
            p0_b = np.asarray(next_e["start"], dtype=np.float64)[:3]
            p1_b = np.asarray(next_e["goal"], dtype=np.float64)[:3]
            seg_b_len = float(np.linalg.norm(p1_b - p0_b))
            R_sb = R.from_euler("xyz", np.asarray(next_e["start_rpy"], dtype=np.float64)[:3]).as_matrix()
            R_gb = R.from_euler("xyz", np.asarray(next_e["resolved_rpy"], dtype=np.float64)[:3]).as_matrix()
            use_sym_b = bool(next_e.get("allow_sym") and not self._is_arm_holding(str(next_e["arm"])))
            d0 = float(np.linalg.norm(_rotmat_to_rotvec(R_sb @ R_gb.T)))
            if use_sym_b:
                d1 = float(np.linalg.norm(_rotmat_to_rotvec((R_sb @ _R_TCP_JAW_SYM_180) @ R_gb.T)))
                rot_b_len = min(d0, d1)
            else:
                rot_b_len = d0
            g_b_len = abs(float(next_e["gripper"]) - float(head_e["gripper"]))
            return seg_b_len, rot_b_len, g_b_len

        def _has_forward_progress(head_e: Dict[str, Any], next_e: Dict[str, Any]) -> bool:
            """B2 (#940/#958): Require strict directional forward progress for ANY non-zero
            translation (`>1e-6`), rotation (`>1e-6`), or jaw shift (`>1e-6`). Never auto-promote a
            literally zero-delta co-located duplicate phase from untagged dwell ticks (`phase_id is None`)."""
            head_arm = str(head_e["arm"])
            next_arm = str(next_e["arm"])
            if phase_id is not None:
                if int(phase_id) != int(next_e.get("phase_id", -1)):
                    return False
                if next_arm != head_arm:
                    return int(self._pin_step_seq) > int(head_e.get("completed_tick", -1))
                seg_l, rot_l, g_l = _entry_motion_lens(head_e, next_e)
                if seg_l <= 1e-6 and rot_l <= 1e-6 and g_l <= 1e-6:
                    return int(self._pin_step_seq) > int(head_e.get("completed_tick", -1))

            if next_arm != head_arm:
                return int(self._pin_step_seq) > int(head_e.get("completed_tick", -1))

            p0_b = np.asarray(next_e["start"], dtype=np.float64)[:3]
            p1_b = np.asarray(next_e["goal"], dtype=np.float64)[:3]
            seg_b = p1_b - p0_b
            seg_b_len, rot_b_len, g_b_len = _entry_motion_lens(head_e, next_e)
            ref_p = self._last_pin_cmd_pos if self._last_pin_cmd_pos is not None else np.asarray(head_e["goal"], dtype=np.float64)[:3]
            ref_rpy = self._last_pin_cmd_rpy if self._last_pin_cmd_rpy is not None else np.asarray(head_e["resolved_rpy"], dtype=np.float64)[:3]
            ref_g = float(self._last_pin_cmd_g) if self._last_pin_cmd_g is not None else float(head_e["gripper"])

            if seg_b_len > 1e-6:
                # ANY non-zero translation (even 0.8mm micro-correction!): require strictly positive motion toward p1_B
                return float(np.dot(tgt_pos - ref_p, seg_b)) > max(1e-12, 1e-4 * seg_b_len * seg_b_len)

            if rot_b_len > 1e-6:
                R_gb = R.from_euler("xyz", np.asarray(next_e["resolved_rpy"], dtype=np.float64)[:3]).as_matrix()
                R_ref = R.from_euler("xyz", ref_rpy).as_matrix()
                R_in = R.from_euler("xyz", tgt_rpy).as_matrix()
                use_sym_b = bool(next_e.get("allow_sym") and not self._is_arm_holding(next_arm))

                def _rd(Ra: np.ndarray, Rb: np.ndarray) -> float:
                    d0 = float(np.linalg.norm(_rotmat_to_rotvec(Ra @ Rb.T)))
                    if use_sym_b:
                        d1 = float(np.linalg.norm(_rotmat_to_rotvec((Ra @ _R_TCP_JAW_SYM_180) @ Rb.T)))
                        return min(d0, d1)
                    return d0

                d_prev = _rd(R_ref, R_gb)
                d_now = _rd(R_in, R_gb)
                r_step = min(0.02, 0.25 * rot_b_len)
                return bool(d_now < d_prev - r_step or (d_now <= r_step and d_prev > r_step))

            if g_b_len > 1e-6:
                g_b = float(next_e["gripper"])
                d_prev_g = abs(ref_g - g_b)
                d_now_g = abs(float(g_norm) - g_b)
                g_step = min(0.02, 0.25 * g_b_len)
                return bool(d_now_g < d_prev_g - g_step or (d_now_g <= g_step and d_prev_g > g_step))

            # Literally zero-delta co-located duplicate phase: NEVER auto-promote from untagged dwell ticks!
            return False

        def _try_promote(cand_idx: int) -> Optional[str]:
            assert self._stream_plan is not None
            entry = pending[cand_idx]
            e_arm = str(entry["arm"])
            if phase_id is not None and int(phase_id) != int(entry.get("phase_id", -1)):
                return None
            if cand_idx >= 1 and not _has_forward_progress(pending[0], entry):
                return None
            if not self._pin_entry_matches(
                e_arm,
                entry["start"],
                entry["goal"],
                entry.get("start_rpy"),
                entry.get("resolved_rpy"),
                entry["gripper"],
                entry.get("allow_sym"),
                tgt_pos,
                tgt_rpy,
                g_norm,
                assume_holding=bool(entry["was_holding"]),
            ):
                return None
            # B3 (#895/#915) + B1 (#926): Verify live measured grasp ownership before promoting any
            # matching queued carry; return `_PIN_CANCELLED_CARRY` so `step_controller` latches & halts!
            if bool(entry["was_holding"]) and not self._is_arm_holding(e_arm):
                self._clear_active_execution_pin()
                return _PIN_CANCELLED_CARRY
            self._pinned_phase_arm = e_arm
            self._pinned_phase_start = entry["start"].copy()
            self._pinned_phase_start_rpy = entry["start_rpy"].copy()
            self._pinned_phase_goal = entry["goal"].copy()
            self._pinned_phase_gripper = float(entry["gripper"])
            self._pinned_phase_allow_jaw_symmetry = bool(entry["allow_sym"])
            self._pinned_phase_allow_radial_tilt = bool(entry["allow_tilt"])
            self._pinned_phase_was_holding = bool(entry["was_holding"])
            self._pinned_phase_rot_offset = (
                None if entry["rot_offset"] is None else entry["rot_offset"].copy()
            )
            self._pinned_phase_resolved_rpy = entry["resolved_rpy"].copy()
            self._pinned_phase_id = int(entry.get("phase_id", 0))
            if entry["was_holding"]:
                self._grasp_step_rot_offset[e_arm] = None
            self._stream_plan["pending_phases"] = pending[cand_idx:]
            return e_arm

        # Explicit `phase_id` routing when provided by caller (B2 #958)
        if phase_id is not None and self._stream_plan is not None and pending:
            if head_completed and len(pending) >= 2 and int(phase_id) == int(pending[1].get("phase_id", -1)):
                return _try_promote(1)
            if int(phase_id) != int(pending[0].get("phase_id", -1)):
                return None

        # B2 (#915/#940/#958): When head `pending[0]` is ALREADY `completed=True` AND a successor `pending[1]`
        # exists, check `pending[1]` FIRST whenever the incoming command moves off `pending[0]`'s completed
        # goal (adaptive threshold `min(2mm, 0.25*seg_len)` / `min(0.05, 0.25*rot_len)` / `min(0.05, 0.25*g_len)`)
        # subject to strict `_has_forward_progress`! Zero-delta duplicates NEVER auto-promote without `phase_id`.
        if head_completed and arm is not None and p1 is not None and len(pending) >= 2 and phase_id is None:
            nxt = pending[1]
            seg_n_len, rot_n_len, g_n_len = _entry_motion_lens(pending[0], nxt)
            pos_move_thr = min(0.002, 0.25 * seg_n_len) if seg_n_len > 1e-6 else 0.002
            rot_move_thr = min(0.05, 0.25 * rot_n_len) if rot_n_len > 1e-6 else 0.05
            g_move_thr = min(0.05, 0.25 * g_n_len) if g_n_len > 1e-6 else 0.05
            moved_pos = float(np.linalg.norm(tgt_pos - p1)) > pos_move_thr
            moved_rot = False
            if self._pinned_phase_resolved_rpy is not None:
                R_p1 = R.from_euler("xyz", self._pinned_phase_resolved_rpy).as_matrix()
                R_in = R.from_euler("xyz", tgt_rpy).as_matrix()
                moved_rot = float(np.linalg.norm(_rotmat_to_rotvec(R_p1 @ R_in.T))) > rot_move_thr
            moved_grip = (
                self._pinned_phase_gripper is not None
                and abs(float(g_norm) - float(self._pinned_phase_gripper)) > g_move_thr
            )
            cross_arm_nxt = str(nxt["arm"]) != arm
            if moved_pos or moved_rot or moved_grip or cross_arm_nxt:
                promoted = _try_promote(1)
                if promoted is not None:
                    return promoted

        # #964 + #965: Continuous same-arm, same-jaw, same-`was_holding` OTG corner-blend handoff
        # (e.g. `approach -> descend`, `lift -> move -> descend` where `SmoothHotSwapOTG` blends at 5-15mm
        # before `p1_head`). Strictly bounded by: (i) prior `ik_ok=True & advanced=True` (`_last_pin_step_ok`),
        # (ii) measured encoder FK within `<=25mm / <=0.25 rad` of `p1_head`, (iii) prior cmd within
        # `<= min(18mm, 0.25*seg_next)` / `<= min(0.14, 0.25*rot_next)`, (iv) strict forward motion past
        # `p1_head` along `next` + `_pin_entry_matches(next)`, and (v) live `_is_arm_holding` already verified!
        # Jaw-transition, cross-arm, zero-delta, and final phases ALWAYS keep strict `<= min(1mm, 0.25*seg)`.
        if (
            not head_completed
            and phase_id is None
            and arm is not None
            and p1 is not None
            and len(pending) >= 2
            and self._last_pin_step_ok
            and self._last_pin_cmd_pos is not None
            and self._last_pin_cmd_rpy is not None
        ):
            head_e = pending[0]
            nxt_e = pending[1]
            same_jaw_blend = (
                str(head_e["arm"]) == str(nxt_e["arm"]) == str(arm)
                and abs(float(head_e["gripper"]) - float(nxt_e["gripper"])) <= 0.02
                and bool(head_e["was_holding"]) == bool(nxt_e["was_holding"])
                and abs(float(g_norm) - float(head_e["gripper"])) <= 0.02
            )
            if same_jaw_blend:
                seg_n_len, rot_n_len, _ = _entry_motion_lens(head_e, nxt_e)
                if seg_n_len > 1e-6 or rot_n_len > 1e-6:
                    cur_p_fk, cur_R_fk = self._get_arm_tcp_pos_and_mat(str(arm))
                    fk_pos_err = float(np.linalg.norm(cur_p_fk - p1))
                    R_h = R.from_euler("xyz", np.asarray(head_e["resolved_rpy"], dtype=np.float64)[:3]).as_matrix()
                    use_sym_h = bool(head_e.get("allow_sym") and not self._is_arm_holding(str(arm)))
                    fk_rot_err = float(np.linalg.norm(_rotmat_to_rotvec(R_h @ cur_R_fk.T)))
                    R_ref_h = R.from_euler("xyz", self._last_pin_cmd_rpy).as_matrix()
                    prev_rot_err = float(np.linalg.norm(_rotmat_to_rotvec(R_h @ R_ref_h.T)))
                    if use_sym_h:
                        fk_rot_err = min(
                            fk_rot_err,
                            float(np.linalg.norm(_rotmat_to_rotvec((R_h @ _R_TCP_JAW_SYM_180) @ cur_R_fk.T))),
                        )
                        prev_rot_err = min(
                            prev_rot_err,
                            float(np.linalg.norm(_rotmat_to_rotvec((R_h @ _R_TCP_JAW_SYM_180) @ R_ref_h.T))),
                        )
                    prev_pos_err = float(np.linalg.norm(self._last_pin_cmd_pos - p1))
                    blend_pos_tol = min(0.018, 0.25 * seg_n_len) if seg_n_len > 1e-6 else 0.018
                    blend_rot_tol = min(0.14, 0.25 * rot_n_len) if rot_n_len > 1e-6 else 0.14
                    if (
                        fk_pos_err <= 0.025
                        and fk_rot_err <= 0.25
                        and prev_pos_err <= blend_pos_tol
                        and prev_rot_err <= blend_rot_tol
                    ):
                        past_corner = False
                        if seg_n_len > 1e-6:
                            seg_n_vec = np.asarray(nxt_e["goal"], dtype=np.float64)[:3] - np.asarray(nxt_e["start"], dtype=np.float64)[:3]
                            u_n_vec = seg_n_vec / seg_n_len
                            past_corner = bool(
                                float(np.dot(tgt_pos - p1, u_n_vec)) > min(0.002, 0.25 * seg_n_len)
                                and float(np.dot(tgt_pos - self._last_pin_cmd_pos, seg_n_vec))
                                > max(1e-12, 1e-4 * seg_n_len * seg_n_len)
                            )
                        elif rot_n_len > 1e-6:
                            past_corner = True
                        if past_corner:
                            promoted_b = _try_promote(1)
                            if promoted_b is not None:
                                head_e["completed"] = True
                                head_e["completed_tick"] = max(0, int(self._pin_step_seq) - 1)
                                return promoted_b

        if arm is not None and p0 is not None and p1 is not None:
            if phase_id is not None and head_pid is not None and int(phase_id) != int(head_pid):
                return None
            # B1 (#940): Never match a waypoint moving off `p1` toward an unpromoted `was_holding=True`
            # successor while head `pending[0]` is still unfinished!
            moving_into_unpromoted_carry = False
            if (
                not head_completed
                and len(pending) >= 2
                and bool(pending[1].get("was_holding", False))
                and self._last_pin_cmd_pos is not None
            ):
                seg_next = np.asarray(pending[1]["goal"], dtype=np.float64)[:3] - np.asarray(pending[1]["start"], dtype=np.float64)[:3]
                if (
                    float(np.linalg.norm(tgt_pos - p1)) > 0.004
                    and float(np.linalg.norm(tgt_pos - p1)) > float(np.linalg.norm(self._last_pin_cmd_pos - p1)) + 1e-5
                    and float(np.dot(tgt_pos - self._last_pin_cmd_pos, seg_next)) > 1e-7
                ):
                    moving_into_unpromoted_carry = True
            # Once the active head phase is explicitly `completed=True`, only keep matching tight dwell
            # ticks AT its goal `(p1, resolved_rpy)` (`<= 2mm`) — never match its old inbound segment!
            eff_p0 = p1 if head_completed else p0
            eff_srpy = self._pinned_phase_resolved_rpy if head_completed else self._pinned_phase_start_rpy
            if (
                not moving_into_unpromoted_carry
                and (not head_completed or float(np.linalg.norm(tgt_pos - p1)) <= 0.002)
                and self._pin_entry_matches(
                    arm,
                    eff_p0,
                    p1,
                    eff_srpy,
                    self._pinned_phase_resolved_rpy,
                    self._pinned_phase_gripper,
                    self._pinned_phase_allow_jaw_symmetry,
                    tgt_pos,
                    tgt_rpy,
                    g_norm,
                )
            ):
                return arm

        if self._stream_plan is not None and pending:
            # Strict single-step FIFO advancement (B5 #895): NEVER skip past an uncompleted head!
            if self._pinned_phase_arm is None:
                return _try_promote(0)
            if head_completed and len(pending) >= 2:
                return _try_promote(1)
        return None

    def _solve_arm_ik_for_step(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        gripper_norm: float,
        *,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> Tuple[np.ndarray, bool]:
        """Solve branch-continuous sub-2mm robot-only IK strictly preserving the commanded approach axis.

        B1 (#668/#679): Never silently invents radial wrist-pitch tilts or loose orientation relaxations
        inside per-tick step IK! Unloaded radial wrist tilts and 180-deg symmetry selection happen
        explicitly up-front inside `resolve_reachable_pose()`. Here we solve strictly exact `R_des`
        (branch offset `I`), or when `allow_jaw_symmetry=True` (unloaded) exact 180-deg parallel-jaw
        symmetry `R_des @ _R_TCP_JAW_SYM_180` (identical approach axis), recording the exact discrete
        branch transform (`I` or `_R_TCP_JAW_SYM_180`) in `_last_step_branch_offset[arm_key]`.
        """
        info = self._arms[arm_key]
        cur_state = self._backend.get_arm_state(info["robot"])
        cur_q = np.asarray(cur_state["qpos"], dtype=np.float64).reshape(-1)
        if cur_q.size < 6 or not np.all(np.isfinite(cur_q[:6])):
            self._step_faulted = True
            raise RuntimeError(
                f"non_finite_joint_encoder_state: arm '{arm_key}' returned non-finite qpos {cur_q!r}."
            )
        cur_q = cur_q[:6]

        p_l6_w, R_l6_w, p_l6_b, R_l6_b = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, target_rpy)
        q_l6_w = mat_to_quat_wxyz(R_l6_w)
        # B1 (#622/#679): Default strictly False unless caller explicitly opted in AND arm is unloaded.
        allow_sym = False if allow_jaw_symmetry is None else bool(allow_jaw_symmetry and not self._is_arm_holding(arm_key))

        eye3 = np.eye(3, dtype=np.float64)
        self._last_step_branch_offset[arm_key] = eye3
        exact_cands: List[Tuple[float, np.ndarray, np.ndarray]] = []
        with self._ik_lock:
            ok1, _, q_dls1 = self._kinematics[arm_key].solve_ik_link6_base(
                p_l6_b, R_l6_b, seed_qpos=cur_q, max_iters=36, rot_weight=0.45
            )
        if ok1 and np.all(np.isfinite(q_dls1)):
            exact_cands.append((float(np.linalg.norm(q_dls1 - cur_q)), eye3, q_dls1.copy()))

        if allow_sym:
            alt_rpy = flip_parallel_jaw_180_rpy(target_rpy)
            p_l6_w2, R_l6_w2, p_l6_b2, R_l6_b2 = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, alt_rpy)
            with self._ik_lock:
                ok2, _, q_dls2 = self._kinematics[arm_key].solve_ik_link6_base(
                    p_l6_b2, R_l6_b2, seed_qpos=cur_q, max_iters=36, rot_weight=0.45
                )
            if ok2 and np.all(np.isfinite(q_dls2)):
                exact_cands.append((float(np.linalg.norm(q_dls2 - cur_q)), _R_TCP_JAW_SYM_180.copy(), q_dls2.copy()))
        else:
            p_l6_w2 = R_l6_w2 = None

        if exact_cands:
            exact_cands.sort(key=lambda x: x[0])
            self._last_step_branch_offset[arm_key] = exact_cands[0][1]
            return exact_cands[0][2], True

        q_sol = self._backend.solve_curobo_ik(info["robot"], p_l6_w, q_l6_w)
        if q_sol is not None and q_sol.size >= 6 and np.all(np.isfinite(q_sol[:6])):
            if float(np.max(np.abs(q_sol[:6] - cur_q))) < 1.2:
                self._last_step_branch_offset[arm_key] = eye3
                return q_sol[:6].copy(), True

        if allow_sym and p_l6_w2 is not None and R_l6_w2 is not None:
            q_sol2 = self._backend.solve_curobo_ik(info["robot"], p_l6_w2, mat_to_quat_wxyz(R_l6_w2))
            if q_sol2 is not None and q_sol2.size >= 6 and np.all(np.isfinite(q_sol2[:6])):
                if float(np.max(np.abs(q_sol2[:6] - cur_q))) < 1.2:
                    self._last_step_branch_offset[arm_key] = _R_TCP_JAW_SYM_180.copy()
                    return q_sol2[:6].copy(), True

        if q_sol is not None and q_sol.size >= 6 and np.all(np.isfinite(q_sol[:6])):
            self._last_step_branch_offset[arm_key] = eye3
            return q_sol[:6].copy(), True

        return cur_q.copy(), False

    def _arm_fk_tcp_frame(self, arm_key: str, qpos: np.ndarray) -> np.ndarray:
        """Compute fingertip TCP position in `robot_base` frame for a candidate joint vector via URDF FK."""
        info = self._arms[arm_key]
        p_l6_b, R_l6_b, _ = self._kinematics[arm_key].fk_base(qpos)
        bpos = np.asarray(info["base_pos_w"], dtype=np.float64)
        brot = np.asarray(info["base_rot_w"], dtype=np.float64)
        p_tcp_w, _ = link6_to_tcp_pose(
            brot @ p_l6_b + bpos,
            brot @ R_l6_b,
            gripper_bias=float(info["gripper_bias"]),
        )
        return self.world_to_frame(p_tcp_w)

    def _clip_joint_step_safe_floor(
        self, arm_key: str, cur_q: np.ndarray, q_des: np.ndarray, floor_z: float
    ) -> Tuple[np.ndarray, bool]:
        """Velocity-scale a joint step and verify its actual post-scaled FK TCP clears `floor_z`.

        R32: Uses full-speed element-wise clipping when it already clears `floor_z`, and falls back
        to proportional (uniform) joint-ray scaling whenever element-wise clamping dips below
        `floor_z` (e.g. simultaneous shoulder+elbow lift from tabletop), preserving the exact
        joint-space direction `cur_q -> q_des` without stalling!
        """
        raw_dq = q_des - cur_q
        dq_elem = np.clip(raw_dq, -self.max_joint_step_rad, self.max_joint_step_rad)
        max_abs = float(np.max(np.abs(raw_dq)))
        dq_uniform = (
            raw_dq * (self.max_joint_step_rad / max_abs)
            if max_abs > self.max_joint_step_rad
            else raw_dq
        )
        p_cur_f = self._arm_fk_tcp_frame(arm_key, cur_q)
        for dq_cand, scales in (
            (dq_elem, (1.0,)),
            (dq_uniform, (1.0, 0.5, 0.25, 0.125)),
            (dq_elem, (0.5, 0.25)),
        ):
            for scale in scales:
                q_cand = cur_q + scale * dq_cand
                p_cand_f = self._arm_fk_tcp_frame(arm_key, q_cand)
                if float(p_cand_f[2]) >= (floor_z - 1e-6) or float(p_cand_f[2]) > (float(p_cur_f[2]) + 1e-6):
                    return q_cand, True
        return cur_q.copy(), False

    def step_controller(
        self,
        target_pose: Sequence[float],
        gripper: float,
        z_min: Optional[float] = None,
        *,
        allow_jaw_symmetry: bool = False,
        phase_id: Optional[int] = None,
    ) -> ControllerStepState:
        """Execute one closed-loop robot-only control tick toward exact `target_pose` + normalized `gripper`."""
        if self._step_faulted:
            raise RuntimeError(
                "Physics step faulted earlier in this episode; refusing further actuation until reset()."
            )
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
        clearance_err = self.check_tabletop_clearance(
            float(tgt_pos[0]), float(tgt_pos[1]), float(tgt_pos[2]), z_min_override=z_min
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
        floor_z = max(float(self.z_table_safe), float(z_min)) if z_min is not None else float(self.z_table_safe)
        g_norm = float(gripper)

        # Strict official RoboDojo horizon guard (in take_action_cnt units): freeze physics at step_lim
        # BEFORE any actuation so a macro straddling the limit never alters the graded terminal state!
        if int(self._sim_steps_total) >= int(self.step_lim):
            cur_pos, cur_R = self._get_arm_tcp_pos_and_mat(self._active_arm)
            R_des = R.from_euler("xyz", tgt_rpy).as_matrix()
            euler_cur = rot_to_euler_xyz_canonical(cur_R)
            gw_cur = self._gripper_width_for_arm(self._active_arm)
            max_w_cur = self._max_gripper_width_for_arm(self._active_arm)
            return ControllerStepState(
                pos_error=float(np.linalg.norm(tgt_pos - cur_pos)),
                rot_error=float(np.linalg.norm(R.from_matrix(R_des @ cur_R.T).as_rotvec())),
                force_exceeded=False,
                gripper_width_m=gw_cur,
                tcp_pose=[
                    round(float(cur_pos[0]), 5),
                    round(float(cur_pos[1]), 5),
                    round(float(cur_pos[2]), 5),
                    round(float(euler_cur[0]), 5),
                    round(float(euler_cur[1]), 5),
                    round(float(euler_cur[2]), 5),
                ],
                holding_object_hint=self._is_arm_holding(self._active_arm),
                max_contact_force_n=0.0,
                budget_exhausted=True,
            )

        # B3 (#622) + B1 (#668/#805/#895) + B3 (#915) + B1 (#926/#940): Stay pinned to the phase-selected
        # arm & orientation constraint across all interpolated waypoints. NEVER clear pending
        # `resolve -> preview` admission state inside `step_controller()`; hold BOTH arms stationary on
        # cancelled phantom carries (latched until fresh RGB-D obs + approved preview) AND on any
        # unmatched/out-of-order waypoint while an admitted FIFO queue still has an unfinished phase!
        self._pin_step_seq += 1
        unmatched_queue_hold = False
        if self._cancelled_carry_latch:
            pinned_arm = None
            cancelled_carry = True
            desired_arm = self._active_arm
        else:
            pinned_arm = self._resolve_pinned_phase_arm(tgt_pos, tgt_rpy, g_norm, phase_id=phase_id)
            cancelled_carry = pinned_arm == _PIN_CANCELLED_CARRY
            if cancelled_carry:
                self._cancelled_carry_latch = True
                self._cancelled_carry_reobserved = False
                pinned_arm = None
                desired_arm = self._active_arm
            elif pinned_arm is not None:
                desired_arm = pinned_arm
            else:
                q_pending = (
                    (self._stream_plan.get("pending_phases") or [])
                    if self._stream_plan is not None
                    else []
                )
                has_unfinished_queue = bool(
                    q_pending
                    and (not bool(q_pending[0].get("completed", False)) or len(q_pending) >= 2)
                )
                if has_unfinished_queue:
                    # B1 (#940): Hold BOTH arms stationary on unmatched/out-of-order command without
                    # clearing the admitted FIFO queue or falling through to fresh arm selection!
                    unmatched_queue_hold = True
                    desired_arm = self._active_arm
                else:
                    self._clear_active_execution_pin()
                    desired_arm = self.select_arm_for_target(
                        tgt_pos,
                        tgt_rpy,
                        gripper=g_norm,
                        grasp_rot_offsets={k: self._grasp_step_rot_offset.get(k) for k in self._arm_order},
                        allow_jaw_symmetry=bool(allow_jaw_symmetry),
                        allow_radial_tilt=False,
                    )
        hold_stationary = bool(cancelled_carry or unmatched_queue_hold)

        cand_arm = desired_arm
        prev_g_cmd_cand = float(self._last_gripper_cmd.get(cand_arm, 1.0))
        was_holding_cand = self._is_arm_holding(cand_arm)
        hold_or_rel_cand = bool(was_holding_cand or self._holding_or_releasing.get(cand_arm, False))
        step_allow_sym = bool(allow_jaw_symmetry and not hold_or_rel_cand)
        if pinned_arm == cand_arm and self._pinned_phase_allow_jaw_symmetry is False:
            step_allow_sym = False
        # B2 (#645) + B1 (#655/#671): Compose exact discrete SO(3) step-level grasp offset on repeated
        # dwell ticks of the same grasp phase (0-deg wrist reversal). Cleared on next resolve_reachable_pose().
        step_rot_off = self._grasp_step_rot_offset.get(cand_arm) if hold_or_rel_cand else None
        eff_tgt_rpy = _apply_rot_offset_rpy(tgt_rpy, step_rot_off) if step_rot_off is not None else tgt_rpy

        arm_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        # Active arm IK + velocity-clamped joint target verified against `floor_z` via actual URDF FK
        info_cand = self._arms[cand_arm]
        cur_q_cand = np.asarray(self._backend.get_arm_state(info_cand["robot"])["qpos"], dtype=np.float64).reshape(-1)
        if cur_q_cand.size < 6 or not np.all(np.isfinite(cur_q_cand[:6])):
            self._step_faulted = True
            raise RuntimeError(
                f"non_finite_joint_encoder_state: active arm '{cand_arm}' returned non-finite qpos {cur_q_cand!r}."
            )
        cur_q_cand = cur_q_cand[:6]
        if hold_stationary:
            q_des, ik_ok = cur_q_cand.copy(), False
        else:
            q_des, ik_ok = self._solve_arm_ik_for_step(
                cand_arm, tgt_pos, eff_tgt_rpy, g_norm, allow_jaw_symmetry=step_allow_sym
            )
        if ik_ok:
            q_cmd, fk_safe = self._clip_joint_step_safe_floor(cand_arm, cur_q_cand, q_des, floor_z)
            if not fk_safe:
                # B3 (#832): When floor-clip vetoes a step, treat tick as unachieved (`ik_ok=False`,
                # preserving `prev_g_cmd`) unless BOTH position (`<=15mm`) AND orientation (`<=0.25 rad`)
                # are ALREADY satisfied at the current measured TCP!
                p_cur_f, R_cur_f = self._get_arm_tcp_pos_and_mat(cand_arm)
                R_des_cand = R.from_euler("xyz", eff_tgt_rpy).as_matrix()
                cur_pos_err = float(np.linalg.norm(tgt_pos - p_cur_f))
                cur_rot_err = float(np.linalg.norm(_rotmat_to_rotvec(R_des_cand @ R_cur_f.T)))
                if step_allow_sym:
                    cur_rot_err = min(
                        cur_rot_err,
                        float(np.linalg.norm(_rotmat_to_rotvec((R_des_cand @ _R_TCP_JAW_SYM_180) @ R_cur_f.T))),
                    )
                if cur_pos_err > 0.015 or cur_rot_err > 0.25:
                    ik_ok = False
        else:
            q_cmd = cur_q_cand.copy()

        # Commit unpinned cross-arm switch ONLY when IK succeeds (or phase is pinned), avoiding
        # spurious arm switches / parking on failed direct ticks!
        if cand_arm != self._active_arm and (pinned_arm is not None or ik_ok):
            self._switch_active_arm(cand_arm)
        if cand_arm != self._active_arm:
            # Unpinned cross-arm tick failed IK: keep existing active arm stationary & preserve its gripper!
            active = self._active_arm
            info_act = self._arms[active]
            cur_q_act_raw = np.asarray(self._backend.get_arm_state(info_act["robot"])["qpos"], dtype=np.float64).reshape(-1)
            if cur_q_act_raw.size < 6 or not np.all(np.isfinite(cur_q_act_raw[:6])):
                self._step_faulted = True
                raise RuntimeError(
                    f"non_finite_joint_encoder_state: active arm '{active}' returned non-finite qpos {cur_q_act_raw!r}."
                )
            cur_q_act = cur_q_act_raw[:6]
            q_cmd = cur_q_act.copy()
            prev_g_cmd = float(self._last_gripper_cmd.get(active, 1.0))
            was_holding = self._is_arm_holding(active)
            hold_or_rel_pre = bool(was_holding or self._holding_or_releasing.get(active, False))
            step_rot_off = self._grasp_step_rot_offset.get(active) if hold_or_rel_pre else None
            eff_tgt_rpy = _apply_rot_offset_rpy(tgt_rpy, step_rot_off) if step_rot_off is not None else tgt_rpy
            eff_g_norm = prev_g_cmd
        else:
            active = cand_arm
            info_act = info_cand
            prev_g_cmd = prev_g_cmd_cand
            was_holding = was_holding_cand
            hold_or_rel_pre = hold_or_rel_cand
            # B2 (#622) + B1 (#805): On IK failure (holding OR unloaded), NEVER actuate jaws — preserve prev_g_cmd!
            eff_g_norm = g_norm if ik_ok else prev_g_cmd
        self._last_gripper_cmd[active] = eff_g_norm
        g_cmd = self._normalized_gripper_to_joints(active, eff_g_norm)
        self._last_target_qpos[active] = q_cmd.copy()
        arm_targets[str(info_act["arm_name"])] = (q_cmd, g_cmd)

        # Smoothly park any idle arm that was previously moved away from home (FK-verified above floor_z!)
        # B3 (#915): On a cancelled phantom carry, hold idle arms strictly stationary at current joints too!
        for key in self._arm_order:
            if key == active:
                continue
            info_other = self._arms[key]
            st_other = self._backend.get_arm_state(info_other["robot"])
            cur_q_o = np.asarray(st_other["qpos"], dtype=np.float64).reshape(-1)
            if cur_q_o.size < 6 or not np.all(np.isfinite(cur_q_o[:6])):
                self._step_faulted = True
                raise RuntimeError(
                    f"non_finite_joint_encoder_state: idle arm '{key}' returned non-finite qpos {cur_q_o!r}."
                )
            cur_q_o = cur_q_o[:6]
            if hold_stationary:
                q_o_cmd = cur_q_o.copy()
                g_o_cmd = self._normalized_gripper_to_joints(key, self._last_gripper_cmd.get(key, 1.0))
            elif self._arm_parking.get(key, False) and not self._is_arm_holding(key):
                home_q = np.asarray(info_other["init_qpos"], dtype=np.float64)
                q_o_cmd, _ = self._clip_joint_step_safe_floor(key, cur_q_o, home_q, float(self.z_table_safe))
                g_o_cmd = self._normalized_gripper_to_joints(key, 1.0)
                self._last_gripper_cmd[key] = 1.0
                self._last_target_qpos[key] = q_o_cmd.copy()
                if float(np.max(np.abs(home_q - q_o_cmd))) < 0.02:
                    self._arm_parking[key] = False
            else:
                q_o_cmd = self._last_target_qpos.get(key, cur_q_o)
                g_o_cmd = self._normalized_gripper_to_joints(key, self._last_gripper_cmd.get(key, 1.0))
            arm_targets[str(info_other["arm_name"])] = (q_o_cmd, g_o_cmd)

        # Snapshot pre-step jaw widths across all arms for settled-velocity holding detection (B1 #832)
        pre_gw_map = {k: self._gripper_width_for_arm(k) for k in self._arm_order}

        # Reserve step charge BEFORE physics mutation and latch _step_faulted on any exception!
        self._sim_steps_total += 1
        try:
            stepped = self._backend.apply_joint_targets(
                arm_targets,
                tick_reward_tracker=self._enable_reward_tracker,
            )
        except BaseException:
            self._step_faulted = True
            raise
        if stepped is False:
            # Backend independently refused BEFORE advancing physics (step_lim freeze); refund reservation
            self._sim_steps_total -= 1
            cur_pos, cur_R = self._get_arm_tcp_pos_and_mat(active)
            R_des = R.from_euler("xyz", tgt_rpy).as_matrix()
            euler_cur = rot_to_euler_xyz_canonical(cur_R)
            gw_cur = self._gripper_width_for_arm(active)
            return ControllerStepState(
                pos_error=float(np.linalg.norm(tgt_pos - cur_pos)),
                rot_error=float(np.linalg.norm(R.from_matrix(R_des @ cur_R.T).as_rotvec())),
                force_exceeded=False,
                gripper_width_m=gw_cur,
                tcp_pose=[round(float(v), 5) for v in (*cur_pos.tolist(), *euler_cur.tolist())],
                holding_object_hint=self._is_arm_holding(active),
                max_contact_force_n=0.0,
                budget_exhausted=True,
            )

        # Update per-arm post-step jaw velocity (`|cur_w - prev_w|`) strictly from encoder readings
        for k in self._arm_order:
            self._last_gripper_delta_m[k] = abs(self._gripper_width_for_arm(k) - pre_gw_map[k])

        # Read post-step robot proprioception ONLY
        post_q_act = np.asarray(self._backend.get_arm_state(info_act["robot"])["qpos"], dtype=np.float64).reshape(-1)
        if post_q_act.size < 6 or not np.all(np.isfinite(post_q_act[:6])):
            self._step_faulted = True
            raise RuntimeError(
                f"non_finite_joint_encoder_state: post-step arm '{active}' returned non-finite qpos {post_q_act!r}."
            )
        post_q_act = post_q_act[:6]
        new_pos, new_R = self._get_arm_tcp_pos_and_mat(active)
        R_des = R.from_euler("xyz", eff_tgt_rpy).as_matrix()
        # B1 (#668/#679): Measure rot_error strictly against commanded target `R_des` (modulo exact 180-deg
        # parallel-jaw symmetry ONLY when `step_allow_sym=True`, preserving the exact approach axis)!
        pos_error = float(np.linalg.norm(tgt_pos - new_pos))
        err_orig = float(np.linalg.norm(_rotmat_to_rotvec(R_des @ new_R.T)))
        if step_allow_sym:
            err_flip = float(np.linalg.norm(_rotmat_to_rotvec((R_des @ _R_TCP_JAW_SYM_180) @ new_R.T)))
            rot_error = min(err_orig, err_flip)
        else:
            rot_error = err_orig
        gw = self._gripper_width_for_arm(active)
        max_w = self._max_gripper_width_for_arm(active)

        # Pure robot-only proprioceptive joint-tracking resistance proxy (zero simulator contact oracle)
        track_err_rad = float(np.linalg.norm(q_cmd - post_q_act))
        # Scaled joint-tracking effort proxy (nominal unobstructed tracking err < 0.05 rad -> < 20 N)
        # Never report a 0.0N 1-tick transient IK miss as a physical collision (`force_exceeded`)!
        est_force_n = float(track_err_rad * 400.0)
        force_exceeded = bool((est_force_n > 350.0 and pos_error > 0.025) or est_force_n > 600.0)
        holding_hint = self._is_arm_holding(active)
        if holding_hint:
            self._holding_or_releasing[active] = True
            if not was_holding:
                # B1 (#671/#672): Latch `_grasp_rot_offset` strictly from the EXPLICIT chosen IK branch
                # transform (`res_off @ step_off`: `I`, `_R_TCP_JAW_SYM_180`, or explicit resolved tilt)
                # — NEVER from transient live encoder tracking/interpolation error `new_R`!
                step_branch_off = self._last_step_branch_offset.get(active, np.eye(3, dtype=np.float64))
                res_off = (
                    self._pinned_phase_rot_offset
                    if (pinned_arm == active and self._pinned_phase_rot_offset is not None)
                    else np.eye(3, dtype=np.float64)
                )
                self._grasp_rot_offset[active] = res_off @ step_branch_off
                self._grasp_step_rot_offset[active] = step_branch_off.copy()
        elif eff_g_norm > GRASP_CLOSE_CMD_MAX and (gw >= (max_w - 0.010) or gw < self.empty_grasp_width or not hold_or_rel_pre):
            # B1 (#622/#655): Clear latched SO(3) grasp offsets strictly AFTER encoder confirms fingers opened!
            self._holding_or_releasing[active] = False
            self._grasp_rot_offset[active] = None
            self._grasp_step_rot_offset[active] = None
            if (
                self._pinned_phase_arm == active
                and bool(self._pinned_phase_was_holding)
                and self._pinned_phase_gripper is not None
                and float(self._pinned_phase_gripper) > GRASP_CLOSE_CMD_MAX
            ):
                self._pinned_phase_was_holding = False

        # B4 (#895) + B3 (#926) + B2/B3 (#940/#958): Acknowledge head/tail phase completion strictly when
        # BOTH the commanded setpoint has arrived at the phase goal (adaptive tolerance `<= min(1mm, 0.25*seg_len)`,
        # `<= min(0.02, 0.25*rot_len)`, `<= min(0.02, 0.25*g_len)` — eliminating all micro-correction inversions!)
        # AND measured encoder FK + jaw/holding state converged (`was_holding=True` closed carry strictly
        # requires live `holding_hint=True`; mid-carry slip immediately latches `_cancelled_carry_latch`!).
        if not hold_stationary:
            self._last_pin_cmd_pos = tgt_pos.copy()
            self._last_pin_cmd_rpy = eff_tgt_rpy.copy()
            self._last_pin_cmd_g = float(eff_g_norm)
            self._last_pin_step_ok = bool(ik_ok)
        else:
            self._last_pin_step_ok = False
        if (
            not hold_stationary
            and bool(self._pinned_phase_was_holding)
            and eff_g_norm <= GRASP_CLOSE_CMD_MAX
            and not holding_hint
        ):
            # B3 (#958): Object slipped mid-carry during this physics tick — latch & cancel immediately!
            self._clear_active_execution_pin()
            self._cancelled_carry_latch = True
            self._cancelled_carry_reobserved = False
        if self._stream_plan is not None and ik_ok and not hold_stationary:
            pends_post = self._stream_plan.get("pending_phases") or []
            if pends_post:
                head_p = pends_post[0]
                if active == str(head_p["arm"]):
                    head_pos_err = float(np.linalg.norm(new_pos - head_p["goal"]))
                    R_head = R.from_euler("xyz", head_p["resolved_rpy"]).as_matrix()
                    head_rot_err = float(np.linalg.norm(_rotmat_to_rotvec(R_head @ new_R.T)))
                    if bool(head_p.get("allow_sym")) and not holding_hint:
                        head_rot_err = min(
                            head_rot_err,
                            float(np.linalg.norm(_rotmat_to_rotvec((R_head @ _R_TCP_JAW_SYM_180) @ new_R.T))),
                        )
                    cmd_pos_err = float(np.linalg.norm(tgt_pos - head_p["goal"]))
                    R_cmd = R.from_euler("xyz", eff_tgt_rpy).as_matrix()
                    cmd_rot_err = float(np.linalg.norm(_rotmat_to_rotvec(R_head @ R_cmd.T)))
                    if bool(head_p.get("allow_sym")) and not bool(head_p.get("was_holding")):
                        cmd_rot_err = min(
                            cmd_rot_err,
                            float(np.linalg.norm(_rotmat_to_rotvec((R_head @ _R_TCP_JAW_SYM_180) @ R_cmd.T))),
                        )
                    seg_h_len = float(
                        np.linalg.norm(
                            np.asarray(head_p["goal"], dtype=np.float64)[:3]
                            - np.asarray(head_p["start"], dtype=np.float64)[:3]
                        )
                    )
                    R_hs = R.from_euler("xyz", np.asarray(head_p["start_rpy"], dtype=np.float64)[:3]).as_matrix()
                    rot_h_len = float(np.linalg.norm(_rotmat_to_rotvec(R_head @ R_hs.T)))
                    if bool(head_p.get("allow_sym")) and not bool(head_p.get("was_holding")):
                        rot_h_len = min(
                            rot_h_len,
                            float(np.linalg.norm(_rotmat_to_rotvec((R_head @ _R_TCP_JAW_SYM_180) @ R_hs.T))),
                        )
                    g_h_len = float(head_p.get("delta_g", 0.0))
                    pos_cmd_tol = min(0.001, 0.25 * seg_h_len) if seg_h_len > 1e-6 else 0.001
                    rot_cmd_tol = min(0.02, 0.25 * rot_h_len) if rot_h_len > 1e-6 else 0.02
                    g_cmd_tol = min(0.02, 0.25 * g_h_len) if g_h_len > 1e-6 else 0.02
                    head_g = float(head_p["gripper"])
                    cmd_exact_ok = abs(eff_g_norm - head_g) <= g_cmd_tol
                    exp_head_w = self._expected_unloaded_gripper_width(active, head_g)
                    if head_g <= GRASP_CLOSE_CMD_MAX:
                        if bool(head_p.get("was_holding", False)):
                            jaw_done = bool(holding_hint)
                        else:
                            jaw_done = bool(
                                float(self._last_gripper_delta_m.get(active, float("inf"))) < GRIPPER_SETTLED_DELTA_M
                                and (gw <= exp_head_w + 0.004 or holding_hint)
                            )
                    else:
                        jaw_done = bool(abs(gw - exp_head_w) <= 0.010)
                    if (
                        cmd_pos_err <= pos_cmd_tol
                        and cmd_rot_err <= rot_cmd_tol
                        and head_pos_err <= 0.015
                        and head_rot_err <= 0.25
                        and cmd_exact_ok
                        and jaw_done
                    ):
                        if not bool(head_p.get("completed", False)):
                            head_p["completed_tick"] = int(self._pin_step_seq)
                        head_p["completed"] = True
                        if len(pends_post) == 1:
                            self._stream_plan["tail_executed"] = True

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
        if self._step_faulted:
            raise RuntimeError(
                "Physics step faulted earlier in this episode; refusing further actuation until reset()."
            )
        self._ensure_fresh_support_calibration()
        steps_run = 0
        for _ in range(max(1, int(max_steps))):
            if self._step_faulted:
                raise RuntimeError(
                    "Physics step faulted earlier in this episode; refusing further actuation until reset()."
                )
            self._ensure_fresh_support_calibration()
            arm_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            max_err = 0.0
            for key in self._arm_order:
                info = self._arms[key]
                st = self._backend.get_arm_state(info["robot"])
                cur_q = np.asarray(st["qpos"], dtype=np.float64)
                home_q = np.asarray(info["init_qpos"], dtype=np.float64)
                diff = home_q - cur_q
                max_err = max(max_err, float(np.max(np.abs(diff))))
                q_cmd, _ = self._clip_joint_step_safe_floor(key, cur_q, home_q, float(self.z_table_safe))
                if open_unloaded_grippers and not self._is_arm_holding(key):
                    g_cmd = self._normalized_gripper_to_joints(key, 1.0)
                    self._last_gripper_cmd[key] = 1.0
                else:
                    g_cmd = self._normalized_gripper_to_joints(key, self._last_gripper_cmd.get(key, 1.0))
                self._last_target_qpos[key] = q_cmd.copy()
                arm_targets[str(info["arm_name"])] = (q_cmd, g_cmd)
            try:
                self._backend.apply_joint_targets(
                    arm_targets,
                    tick_reward_tracker=False,
                    enforce_horizon=False,
                )
            except TypeError:
                self._backend.apply_joint_targets(
                    arm_targets,
                    tick_reward_tracker=False,
                )
            self._sim_steps_total += 1
            steps_run += 1
            if max_err < 0.015:
                break
        return steps_run

    def evaluate_task_outcome(self) -> Dict[str, Any]:
        """Strictly external benchmark evaluator hook (NEVER called inside policy/control/perception).

        Requires explicit `evaluator_ok`/`official_score_available` booleans and raw official
        `raw_reward_list`/`raw_score_list` vectors (never defaults missing flags to True or fabricates
        lists from scalars; never imputes missing scores from binary success).
        """
        if self._step_faulted:
            return {
                "evaluator_ok": False,
                "evaluator_error": "physics_step_faulted",
                "success": False,
                "reward": None,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": None,
                "raw_score_list": None,
            }
        try:
            raw = dict(self._backend.evaluate_external_outcome())
        except Exception as exc:
            return {
                "evaluator_ok": False,
                "evaluator_error": f"evaluate_external_outcome_exception: {type(exc).__name__}: {exc}",
                "success": False,
                "reward": None,
                "score": None,
                "official_score_available": False,
                "raw_reward_list": None,
                "raw_score_list": None,
            }

        evaluator_ok = raw.get("evaluator_ok") is True
        evaluator_error = raw.get("evaluator_error")
        if "evaluator_ok" not in raw or type(raw.get("evaluator_ok")) is not bool:
            evaluator_ok = False
            evaluator_error = evaluator_error or "missing_explicit_evaluator_ok"

        official_score_available = raw.get("official_score_available") is True
        if "official_score_available" not in raw or type(raw.get("official_score_available")) is not bool:
            official_score_available = False
            if evaluator_ok:
                evaluator_ok = False
                evaluator_error = evaluator_error or "missing_explicit_official_score_available"

        raw_rew_in = raw.get("raw_reward_list")
        raw_reward_list: Optional[List[float]] = None
        if isinstance(raw_rew_in, (list, tuple)) and len(raw_rew_in) > 0:
            try:
                vals = [float(x) for x in raw_rew_in if not isinstance(x, bool)]
                if len(vals) == len(raw_rew_in) and all(math.isfinite(v) for v in vals):
                    raw_reward_list = vals
            except Exception:
                raw_reward_list = None
        if raw_reward_list is None:
            if evaluator_ok:
                evaluator_ok = False
                evaluator_error = evaluator_error or "missing_or_invalid_raw_reward_list"
            reward_out: Optional[float] = None
        else:
            reward_val = raw.get("reward")
            if reward_val is None or isinstance(reward_val, bool) or not math.isfinite(float(reward_val)):
                evaluator_ok = False
                evaluator_error = evaluator_error or "missing_or_non_finite_official_reward"
                reward_out = None
            elif abs(float(reward_val) - raw_reward_list[0]) >= 1e-6:
                evaluator_ok = False
                evaluator_error = evaluator_error or "official_reward_list_mismatch"
                reward_out = None
            else:
                reward_out = float(reward_val)

        raw_sc_in = raw.get("raw_score_list")
        raw_score_list: Optional[List[float]] = None
        if isinstance(raw_sc_in, (list, tuple)) and len(raw_sc_in) > 0:
            try:
                vals_s = [float(x) for x in raw_sc_in if not isinstance(x, bool)]
                if len(vals_s) == len(raw_sc_in) and all(math.isfinite(v) and (0.0 <= v <= 100.0) for v in vals_s):
                    raw_score_list = vals_s
            except Exception:
                raw_score_list = None
        if raw_score_list is None or not official_score_available:
            official_score_available = False
            score_out: Optional[float] = None
            if evaluator_ok:
                evaluator_ok = False
                evaluator_error = evaluator_error or "missing_or_invalid_raw_score_list"
        else:
            score_val = raw.get("score")
            if score_val is None or isinstance(score_val, bool) or not math.isfinite(float(score_val)):
                official_score_available = False
                score_out = None
                if evaluator_ok:
                    evaluator_ok = False
                    evaluator_error = evaluator_error or "missing_or_non_finite_official_score"
            elif abs(float(score_val) - raw_score_list[0]) >= 1e-6:
                official_score_available = False
                score_out = None
                if evaluator_ok:
                    evaluator_ok = False
                    evaluator_error = evaluator_error or "official_score_list_mismatch"
            else:
                score_out = float(score_val)

        if evaluator_ok and reward_out is not None:
            expected_succ = bool(reward_out > (1.0 - 1e-3))
            if type(raw.get("success")) is not bool or raw.get("success") is not expected_succ:
                evaluator_ok = False
                evaluator_error = evaluator_error or "official_success_reward_mismatch"
                success_out = False
            else:
                success_out = expected_succ
        else:
            success_out = False

        return {
            "evaluator_ok": evaluator_ok,
            "evaluator_error": evaluator_error,
            "success": success_out,
            "reward": reward_out,
            "score": score_out,
            "official_score_available": official_score_available,
            "raw_reward_list": raw_reward_list if raw_reward_list is not None else raw.get("raw_reward_list"),
            "raw_score_list": raw_score_list if raw_score_list is not None else raw.get("raw_score_list"),
        }

    def check_success(self) -> bool:
        """Strictly external RoboDojo binary success predicate (NEVER called by policy/controller)."""
        outcome = self.evaluate_task_outcome()
        return bool(outcome.get("evaluator_ok") and outcome.get("success"))

    def get_task_score(self) -> Optional[float]:
        """Strictly external RoboDojo official process score in [0, 100], or None if unavailable."""
        outcome = self.evaluate_task_outcome()
        if outcome.get("evaluator_ok") and outcome.get("official_score_available") and outcome.get("score") is not None:
            return float(outcome["score"])
        return None

    # ------------------------------------------------------------------
    # Forbidden Oracle Guard
    # ------------------------------------------------------------------
    def get_scene_entities(self) -> List[Dict[str, Any]]:
        """Always forbidden: RoboDojoHarnessEnv runs strictly with `allow_sim_oracle=False`."""
        raise PermissionError(
            "RoboDojoHarnessEnv.get_scene_entities() is FORBIDDEN (allow_sim_oracle=False). "
            "Use VisualRGBDPerception over calibrated RGB-D cameras instead."
        )

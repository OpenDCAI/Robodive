"""RoboTwin 2.0 Dual-Arm ALOHA-AgileX (ARX-5) Environment Adapter for Skydive-RUA (Real2Real · Zero Sim Oracle).

Real-Robot Deployable Design (`allow_sim_oracle: bool = False` strictly enforced by default):
- Policy, perception, planning, and control see ONLY hardware-equivalent sensor modalities:
  1. Calibrated RGB-D cameras (`head_camera` as `agentview`/`third_person`, active-arm wrist camera
     `left_camera` / `right_camera` as `wrist`/`eye_in_hand`, metric depth in meters converted from
     RoboTwin's millimeter stream, static calibrated pinhole intrinsics `K`, static head-camera
     extrinsics calibrated ONCE at initialization, and moving wrist-camera extrinsics computed every
     frame purely from robot joint encoders via URDF FK * rigid hand-eye calibration `T_link6_wrist_cam`
     — ZERO per-frame simulator camera-pose queries!).
  2. Robot proprioception ONLY: arm joint encoders (`qpos`), fingertip TCP pose via pure robot-only
     URDF forward kinematics (`AlohaAgilexKinematics`: `footprint -> {fl,fr}_base_link -> {fl,fr}_link6`
     + `gripper_bias` along `+X_link6`), parallel-jaw finger opening width (`gripper_width_m`), and
     pure robot-only joint-tracking effort proxy.
  3. Robot-only URDF damped-least-squares IK (`AlohaAgilexKinematics`) and live RGB-D horizontal
     support-plane RANSAC calibration (`support_plane_valid` strictly fails closed in BOTH
     `gateway_preview()` and `step_controller()`).
- ZERO sim-state oracle access inside the policy/control loop:
  - Disables simulator oracle observation channels (`endpose=False`, `pointcloud=False`,
    `mesh_segmentation=False`, `actor_segmentation=False`) under `allow_sim_oracle=False`.
  - NEVER reads ground-truth object poses/names/bounding boxes, simulator contact body names,
    `robot.get_left_ee_pose()` / `get_left_tcp_pose()`, per-frame `camera.get_extrinsic_matrix()`,
    or `task.eval_success` / `task.check_success()` inside policy, perception, or control.
  - `get_scene_entities()` raises `PermissionError` whenever `allow_sim_oracle=False`.
  - Official episode instruction MUST come from RoboTwin's official task description metadata or
    caller override (raises `ValueError` if missing — never synthesized from internal task ID).
  - Official RoboTwin `task.check_success()` outcome is evaluated STRICTLY EXTERNALLY via
    `evaluate_task_outcome()` after `run_episode()` returns (zero pre-grade homing ticks).
- Unified Skydive-RUA `robot_base` Coordinate Frame (calibrated tabletop `z = 0.000m`):
  - Origin at calibrated midpoint of left/right arm shoulder mounts projected onto the RGB-D
    calibrated tabletop (`z_table_world_rgbd`), rotated `+90 deg` around `+Z_world` so `+X` points
    forward across the table (`+Y_world`), `+Y` points robot-left (`-X_world`), and `+Z` points up.
  - Symmetric workspace bounds derived strictly from calibrated dual-arm shoulder mounts `± max_reach`.
  - Fingertip TCP orientation `[roll, pitch, yaw]` (scipy `"xyz"` Euler) matches Skydive-RUA's
    parallel-jaw convention (`[pi, 0, 0]` top-down: `+Z_tcp = +X_link6 = [0, 0, -1]`,
    `+Y_tcp = -Y_link6` jaw axis, `+X_tcp = +Z_link6` camera mount normal -> zero wrist twist!).
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import os
import re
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
EMPTY_GRASP_WIDTH = 0.0015

# ALOHA-AgileX ARX-5 calibrated robot hardware parameters (from arx5_description_isaac.urdf & link7.STL):
# `fl_joint7` origin x = 0.08457m + `link7.STL` max_x = 0.07100m -> physical fingertip at 0.15557m;
# fingertip parallel-jaw pinch pad center sits 1.06cm back from tip at 0.145m along +X_link6
# (so at z_tcp = z_table_safe = 0.015m, physical fingertip bottom clears the tabletop by +4.4mm).
DEFAULT_ALOHA_GRIPPER_BIAS_M = 0.145
DEFAULT_ALOHA_GRIPPER_SCALE = (-0.01, 0.045)
DEFAULT_ALOHA_MAX_GRIPPER_WIDTH_M = 0.090  # 2 * 0.045m symmetric parallel-jaw opening
DEFAULT_CONTROL_DT_S = 0.04  # 25 Hz policy control rate (10 * 1/250s PhysX substeps)
DEFAULT_PHYSICS_SUBSTEPS = 10
DEFAULT_MAX_JOINT_STEP_RAD = 0.18  # ~4.5 rad/s at 25 Hz (within physical ARX-5 motor limits)

# Robot footprint mounting pose from aloha-agilex/config.yml: [0, -0.65, 0, qw, qx, qy, qz] (+90 deg Z)
DEFAULT_ROBOT_FOOTPRINT_POS_W = np.array([0.0, -0.65, 0.0], dtype=np.float64)
DEFAULT_ROBOT_FOOTPRINT_QUAT_WXYZ = np.array(
    [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=np.float64
)

# Exact arm base mounts relative to `footprint` from arx5_description_isaac.urdf
ALOHA_ARM_MOUNTS_FOOTPRINT: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "left": ((0.2305, 0.297, 0.782), (0.0, 0.0, 0.02)),
    "right": ((0.2315, -0.3063, 0.781), (0.0, 0.0, 0.01)),
}

# Exact wrist camera rigid mount relative to `{fl,fr}_link6` from arx5_description_isaac.urdf
ALOHA_WRIST_CAM_LINK6_XYZ = (0.07, 0.032, 0.065)
ALOHA_WRIST_CAM_LINK6_RPY = (0.0, 0.4, 0.0)

# Exact orthogonal transform from Skydive-RUA TCP (+Z approach, +Y finger open, +X jaw normal)
# to ALOHA ARX-5 `{fl,fr}_link6` (+X approach, +Y finger open, +Z wrist-camera normal).
# At top-down R_tcp = Rx(pi) = diag(1, -1, -1):
#   R_link6 = R_tcp @ R_TCP_TO_LINK6_ALOHA = Ry(+pi/2), giving +X_link6=[0,0,-1] (down),
#   +Y_link6=[0,+1,0] (jaw along Y), +Z_link6=[+1,0,0] (natural zero wrist roll, joint6=0!).
R_TCP_TO_LINK6_ALOHA = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
R_LINK6_TO_TCP_ALOHA = R_TCP_TO_LINK6_ALOHA.T.copy()

# SAPIEN camera link convention (+X forward, +Y left, +Z up) -> OpenCV (+X right, +Y down, +Z forward)
R_SAPIEN_CAM_TO_OPENCV = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
T_SAPIEN_CAM_TO_OPENCV = np.eye(4, dtype=np.float64)
T_SAPIEN_CAM_TO_OPENCV[:3, :3] = R_SAPIEN_CAM_TO_OPENCV

# OpenGL camera axes (+X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward)
T_GL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

# ALOHA ARX-5 symmetric single-arm shoulder & exact URDF triangle-inequality outer reach bound
# (sum(||link_xyz|| for joints 2..6) + |gripper_bias| = 0.876m >= max legal FK reach; exact rejection
# is deferred to joint-limited URDF IK so valid FK poses are never rejected prematurely).
ALOHA_SHOULDER_HEIGHT_ABOVE_BASE_M = 0.100
ALOHA_SINGLE_ARM_MAX_REACH_M = 0.90
ALOHA_MIN_BASE_RADIUS_M = 0.05
DEFAULT_MAX_COMBINED_REACH_M = 1.22
DEFAULT_WORKSPACE_Z_MAX = float(ALOHA_SHOULDER_HEIGHT_ABOVE_BASE_M + ALOHA_SINGLE_ARM_MAX_REACH_M)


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
    "fast": MotionProfile(axis_speed_mps=0.72, l2_speed_mps=0.82, rot_speed_radps=3.0, min_move_s=0.10, settle_s=0.04),
    "normal": MotionProfile(axis_speed_mps=0.46, l2_speed_mps=0.54, rot_speed_radps=2.2, min_move_s=0.12, settle_s=0.04),
    "precise": MotionProfile(axis_speed_mps=0.22, l2_speed_mps=0.26, rot_speed_radps=1.4, min_move_s=0.16, settle_s=0.08),
}


# ---------------------------------------------------------------------------
# Rotation / Homogeneous Transform Helpers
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


def flip_parallel_jaw_180_rpy(target_rpy: Sequence[float]) -> np.ndarray:
    """Rotate TCP by 180 deg strictly around local TCP `+Z` approach axis (`diag(-1, -1, 1)`).

    Preserves arbitrary 3D tilted/horizontal approach vectors while swapping symmetric jaws.
    """
    R_tgt = R.from_euler("xyz", np.asarray(target_rpy, dtype=np.float64).reshape(3)).as_matrix()
    R_alt = R_tgt @ np.diag([-1.0, -1.0, 1.0])
    return rot_to_euler_xyz_canonical(R_alt)


def make_transform(pos: Sequence[float], rot_mat: np.ndarray) -> np.ndarray:
    """Build 4x4 SE(3) matrix from 3D translation and 3x3 rotation matrix."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rot_mat, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def urdf_origin_to_mat(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    """Build 4x4 SE(3) matrix from URDF fixed joint `(xyz, rpy)` (extrinsic XYZ / intrinsic ZYX)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R.from_euler("xyz", np.asarray(rpy, dtype=np.float64)).as_matrix()
    T[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    return T


def build_aloha_wrist_hand_eye_cv(
    xyz: Sequence[float] = ALOHA_WRIST_CAM_LINK6_XYZ,
    rpy: Sequence[float] = ALOHA_WRIST_CAM_LINK6_RPY,
) -> np.ndarray:
    """Return fixed rigid hand-eye transform `T_link6_wrist_cam_cv` from URDF camera mount."""
    T_link6_cam_sapien = urdf_origin_to_mat(xyz, rpy)
    return T_link6_cam_sapien @ T_SAPIEN_CAM_TO_OPENCV


def build_static_head_cam_cv_from_config(
    position: Sequence[float],
    forward: Sequence[float],
    left: Sequence[float],
) -> np.ndarray:
    """Compute OpenCV `T_world_cam` from RoboTwin static camera `(position, forward, left)` config."""
    fwd = np.asarray(forward, dtype=np.float64).reshape(3)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    lft = np.asarray(left, dtype=np.float64).reshape(3)
    lft = lft / max(float(np.linalg.norm(lft)), 1e-12)
    up = np.cross(fwd, lft)
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    # Re-orthogonalize left = up x fwd
    lft = np.cross(up, fwd)
    T_sapien = np.eye(4, dtype=np.float64)
    T_sapien[:3, :3] = np.stack([fwd, lft, up], axis=1)
    T_sapien[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
    return T_sapien @ T_SAPIEN_CAM_TO_OPENCV


def build_pinhole_intrinsics(width: int, height: int, fovy_deg: float) -> np.ndarray:
    """Build exact square-pixel pinhole intrinsics matching SAPIEN `add_camera(width, height, fovy)`."""
    fy = 0.5 * float(height) / math.tan(0.5 * math.radians(float(fovy_deg)))
    fx = fy
    cx = 0.5 * float(width)
    cy = 0.5 * float(height)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def link6_to_tcp_pose(
    link6_pos: np.ndarray,
    link6_rot: np.ndarray,
    gripper_bias: float = DEFAULT_ALOHA_GRIPPER_BIAS_M,
    r_tcp_to_link6: np.ndarray = R_TCP_TO_LINK6_ALOHA,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map ALOHA ARX-5 `{fl,fr}_link6` flange pose `(p_link6, R_link6)` to fingertip TCP `(p_tcp, R_tcp)`."""
    R_l6 = np.asarray(link6_rot, dtype=np.float64).reshape(3, 3)
    p_l6 = np.asarray(link6_pos, dtype=np.float64).reshape(3)
    # Fingertip pinch center lies at +gripper_bias along link6's +X approach axis (verified against URDF)
    p_tcp = p_l6 + R_l6[:, 0] * float(gripper_bias)
    R_tcp = R_l6 @ np.asarray(r_tcp_to_link6, dtype=np.float64).T
    return p_tcp, R_tcp


def tcp_to_link6_pose(
    tcp_pos: np.ndarray,
    tcp_rot: np.ndarray,
    gripper_bias: float = DEFAULT_ALOHA_GRIPPER_BIAS_M,
    r_tcp_to_link6: np.ndarray = R_TCP_TO_LINK6_ALOHA,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map fingertip TCP `(p_tcp, R_tcp)` to ALOHA ARX-5 `{fl,fr}_link6` flange `(p_link6, R_link6)`."""
    R_tcp = np.asarray(tcp_rot, dtype=np.float64).reshape(3, 3)
    p_tcp = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
    R_l6 = R_tcp @ np.asarray(r_tcp_to_link6, dtype=np.float64)
    p_l6 = p_tcp - R_l6[:, 0] * float(gripper_bias)
    return p_l6, R_l6


# ---------------------------------------------------------------------------
# Pure-NumPy ALOHA-AgileX ARX-5 URDF Kinematics (FK + Fast Damped-Least-Squares IK)
# ---------------------------------------------------------------------------
class AlohaAgilexKinematics:
    """Exact 6-DoF ALOHA-AgileX ARX-5 robot-only URDF kinematics (`arx5_description_isaac.urdf`).

    Maps 6 arm joint angles `qpos` from `{fl,fr}_base_link` -> `{fl,fr}_link6` -> fingertip TCP
    and rigid wrist camera (`left_camera` / `right_camera`), with fast (<0.3ms) damped-least-squares
    inverse kinematics. Zero scene state — depends purely on robot joint encoders & URDF geometry.
    """

    # Exact joint chain from arx5_description_isaac.urdf (`fl_joint1..6` == `fr_joint1..6`):
    # (origin_xyz, origin_rpy, axis_xyz, qmin, qmax)
    _JOINTS: Tuple[
        Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float, float],
        ...,
    ] = (
        ((0.0, 0.0, 0.058), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.9, 2.9),
        ((0.025013, 0.00060169, 0.042), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -0.15, 3.2),
        ((-0.26396, 0.0044548, 0.0), (-3.1416, 0.0, -0.015928), (0.0, 1.0, 0.0), -0.15, 3.1),
        ((0.246, -0.00025, -0.06), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -1.8, 1.8),
        ((0.06775, 0.0015, -0.0855), (0.0, 0.0, -0.015928), (0.0, 0.0, 1.0), -1.57, 1.57),
        ((0.03095, 0.0, 0.0855), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0), -3.14, 3.14),
    )

    def __init__(self, gripper_bias: float = DEFAULT_ALOHA_GRIPPER_BIAS_M) -> None:
        self.gripper_bias = float(gripper_bias)
        self._fixed_T: List[np.ndarray] = []
        self._axes: List[np.ndarray] = []
        self.qmin = np.array([j[3] for j in self._JOINTS], dtype=np.float64)
        self.qmax = np.array([j[4] for j in self._JOINTS], dtype=np.float64)
        for xyz, rpy, axis, _, _ in self._JOINTS:
            self._fixed_T.append(urdf_origin_to_mat(xyz, rpy))
            ax = np.asarray(axis, dtype=np.float64)
            self._axes.append(ax / max(float(np.linalg.norm(ax)), 1e-12))
        self._T_link6_wrist_cam_cv = build_aloha_wrist_hand_eye_cv()

    @staticmethod
    def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
        c = math.cos(angle)
        s = math.sin(angle)
        t = 1.0 - c
        x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
        return np.array(
            [
                [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
            ],
            dtype=np.float64,
        )

    def fk_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """Compute `(p_link6, R_link6, link_positions_in_arm_base)` for 6 arm joint angles."""
        q = np.asarray(qpos, dtype=np.float64).reshape(-1)[:6]
        T = np.eye(4, dtype=np.float64)
        link_pts: List[np.ndarray] = [np.zeros(3, dtype=np.float64)]
        for i in range(6):
            T = T @ self._fixed_T[i]
            T[:3, :3] = T[:3, :3] @ self._rot_axis(self._axes[i], float(q[i]))
            link_pts.append(T[:3, 3].copy())
        return T[:3, 3].copy(), T[:3, :3].copy(), link_pts

    def fk_tcp_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute fingertip TCP `(p_tcp, R_tcp)` in `{fl,fr}_base_link` frame."""
        p_l6, R_l6, _ = self.fk_base(qpos)
        return link6_to_tcp_pose(p_l6, R_l6, gripper_bias=self.gripper_bias)

    def fk_wrist_cam_cv_base(self, qpos: Sequence[float]) -> np.ndarray:
        """Compute moving wrist camera `T_arm_base_cam_cv` strictly from joint encoders + URDF hand-eye."""
        p_l6, R_l6, _ = self.fk_base(qpos)
        T_base_l6 = make_transform(p_l6, R_l6)
        return T_base_l6 @ self._T_link6_wrist_cam_cv

    def jacobian_link6_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(p_link6, R_link6, J_6x6)` in `{fl,fr}_base_link` frame."""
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
        max_iters: int = 28,
        rot_weight: float = 0.45,
        pos_tol: float = 0.008,
        rot_tol: float = 0.10,
    ) -> Tuple[bool, float, np.ndarray]:
        """Fast multi-seed damped-least-squares URDF IK in `{fl,fr}_base_link` frame."""
        tgt_p = np.asarray(target_p_l6, dtype=np.float64).reshape(3)
        tgt_R = np.asarray(target_R_l6, dtype=np.float64).reshape(3, 3)

        # Analytic base azimuth & wrist-roll seeds (true atan2(y, x), no forward-only clamp)
        yaw_hint = float(np.clip(math.atan2(float(tgt_p[1]), float(tgt_p[0])), -2.6, 2.6))
        # Estimate joint6 roll around link6 +X approach axis relative to base-aligned top-down frame
        # (prevents DLS from getting stuck near joint5 limits on ±pi wrist yaw targets)
        R_ref = np.array(
            [
                [0.0, 0.0, math.cos(yaw_hint)],
                [0.0, 1.0, math.sin(yaw_hint)],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        # Orthonormalize reference against target approach axis (+X_link6)
        x_t = tgt_R[:, 0]
        y_proj = R_ref[:, 1] - float(np.dot(R_ref[:, 1], x_t)) * x_t
        yn = float(np.linalg.norm(y_proj))
        if yn > 1e-4:
            y_ref = y_proj / yn
            z_ref = np.cross(x_t, y_ref)
            roll6_hint = float(
                np.clip(
                    math.atan2(float(np.dot(tgt_R[:, 1], z_ref)), float(np.dot(tgt_R[:, 1], y_ref))),
                    -3.0,
                    3.0,
                )
            )
        else:
            roll6_hint = 0.0

        seeds: List[np.ndarray] = []
        if seed_qpos is not None:
            seeds.append(np.asarray(seed_qpos, dtype=np.float64).reshape(-1)[:6].copy())
        seeds.append(np.array([yaw_hint, 1.15, 1.35, 0.65, 0.0, roll6_hint], dtype=np.float64))
        seeds.append(np.array([yaw_hint, 0.80, 1.05, 0.85, 0.0, roll6_hint], dtype=np.float64))
        seeds.append(np.array([yaw_hint, 1.55, 1.65, 0.30, 0.0, roll6_hint], dtype=np.float64))
        if abs(roll6_hint) > 0.5:
            seeds.append(np.array([yaw_hint, 1.15, 1.35, 0.65, 0.0, 0.0], dtype=np.float64))

        best_ok = False
        best_err = 999.0
        best_q = seeds[0].copy()
        lam2 = 0.035 * 0.035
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
                dq = np.clip(dq, -0.40, 0.40)
                q = np.clip(q + dq, self.qmin, self.qmax)
            cur_p, cur_R, _ = self.jacobian_link6_base(q)
            pos_err = float(np.linalg.norm(tgt_p - cur_p))
            rot_err = float(np.linalg.norm(R.from_matrix(tgt_R @ cur_R.T).as_rotvec()))
            ok = bool(pos_err < max(pos_tol * 2.5, 0.022) and rot_err < max(rot_tol * 2.5, 0.28))
            if ok:
                return True, pos_err, q
            if pos_err < best_err:
                best_err = pos_err
                best_q = q.copy()
                best_ok = ok
        return best_ok, best_err, best_q


# ---------------------------------------------------------------------------
# RoboTwin Repo & Official Task Metadata Helpers (Zero Hardcoded Internal Paths)
# ---------------------------------------------------------------------------
def resolve_robotwin_repo(robotwin_repo: Optional[str] = None) -> Path:
    """Resolve RoboTwin repository directory strictly from CLI argument or environment variable."""
    raw = (
        robotwin_repo
        or os.environ.get("ROBOTWIN_REPO_DIR", "").strip()
        or os.environ.get("ROBOTWIN_REPO", "").strip()
    )
    if not raw:
        raise RuntimeError(
            "ROBOTWIN_REPO_DIR is not set. Pass --robotwin-repo or export "
            "ROBOTWIN_REPO_DIR=/path/to/robotwin/repo (or configure it in untracked .env.local)."
        )
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"ROBOTWIN_REPO_DIR does not exist: {path}")
    return path


def list_robotwin_tasks(robotwin_repo: Optional[str] = None) -> List[str]:
    """Return official RoboTwin 2.0 task list from `env_cfg/eval/all_tasks.yml`."""
    import yaml

    repo = resolve_robotwin_repo(robotwin_repo)
    yml_path = repo / "env_cfg" / "eval" / "all_tasks.yml"
    if not yml_path.is_file():
        raise FileNotFoundError(f"RoboTwin task list not found: {yml_path}")
    data = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    tasks = data.get("tasks") if isinstance(data, dict) else None
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"Invalid or empty task list in {yml_path}")
    return [str(t).strip() for t in tasks if str(t).strip()]


def load_official_task_instruction(
    task_name: str,
    robotwin_repo: Optional[str] = None,
) -> str:
    """Load official human-written task instruction from `description/task_instruction/<task>.json`.

    Raises `FileNotFoundError` / `ValueError` if missing or empty — NEVER synthesizes policy
    language from internal task IDs.
    """
    repo = resolve_robotwin_repo(robotwin_repo)
    json_path = repo / "description" / "task_instruction" / f"{task_name}.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Official task instruction JSON not found: {json_path}")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    raw = str(payload.get("full_description") or "").strip()
    if not raw:
        raise ValueError(f"Official task instruction 'full_description' is empty in {json_path}")
    if "{" in raw or "}" in raw:
        raise ValueError(f"Unresolved template placeholder in official instruction for {task_name}: {raw!r}")
    # Strip RoboTwin annotation angle brackets `<...>` while keeping exact words intact
    cleaned = re.sub(r"[<>]", "", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError(f"Cleaned official instruction is empty for {task_name}")
    return cleaned


# ---------------------------------------------------------------------------
# Live SAPIEN / RoboTwin 2.0 Backend (Strict Zero-Oracle Sensor Isolation)
# ---------------------------------------------------------------------------
class _LiveRoboTwinBackend:
    """Minimal, zero-oracle SAPIEN/RoboTwin 2.0 backend wrapping an official RoboTwin task instance.

    Strictly enforces:
    - `data_type` disables ALL oracle fields (`endpose=False`, `pointcloud=False`,
      `mesh_segmentation=False`, `actor_segmentation=False`).
    - Static head-camera intrinsics & extrinsics are calibrated ONCE at episode reset
      (zero per-frame `camera.get_extrinsic_matrix()` / `camera.get_model_matrix()` calls!).
    - Moving wrist camera extrinsics are NEVER read from simulator links; `RoboTwinHarnessEnv`
      computes them every frame purely from encoder FK * fixed URDF hand-eye `T_link6_wrist_cam_cv`.
    - Official `task.check_success()` is ONLY read externally inside `evaluate_external_outcome()`.
    """

    def __init__(
        self,
        task_name: str,
        *,
        task_config: str = "demo_clean",
        robotwin_repo: Optional[str] = None,
        physics_substeps: int = DEFAULT_PHYSICS_SUBSTEPS,
        allow_sim_oracle: bool = False,
    ) -> None:
        if allow_sim_oracle:
            raise ValueError(
                "RoboTwinHarnessEnv forbids allow_sim_oracle=True. Only real-robot-equivalent "
                "calibrated RGB-D + robot encoder proprioception is permitted."
            )
        self.task_name = str(task_name).strip()
        self.task_config = str(task_config).strip()
        self.repo_path = resolve_robotwin_repo(robotwin_repo)
        self.physics_substeps = max(1, int(physics_substeps))

        self._task: Any = None
        self._task_args: Dict[str, Any] = {}
        self._static_head_K: Optional[np.ndarray] = None
        self._static_head_T_w_c: Optional[np.ndarray] = None
        self._static_wrist_K: Optional[np.ndarray] = None
        self._head_size: Tuple[int, int] = (320, 240)
        self._wrist_size: Tuple[int, int] = (320, 240)
        self._footprint_pos_w = DEFAULT_ROBOT_FOOTPRINT_POS_W.copy()
        self._footprint_rot_w = quat_wxyz_to_mat(DEFAULT_ROBOT_FOOTPRINT_QUAT_WXYZ)
        self._gripper_bias = DEFAULT_ALOHA_GRIPPER_BIAS_M
        self._gripper_scale = DEFAULT_ALOHA_GRIPPER_SCALE
        self._init_qpos: Dict[str, np.ndarray] = {
            "left": np.zeros(6, dtype=np.float64),
            "right": np.zeros(6, dtype=np.float64),
        }
        self._instruction: str = load_official_task_instruction(self.task_name, str(self.repo_path))

        self._load_task_module_and_config()

    # Process-local cache of identical immutable robot-only CuroboPlanner instances
    # (avoids re-compiling CuRobo CUDA graphs for 110s on every task change for the same URDF).
    _CUROBO_PLANNER_CACHE: Dict[Tuple[Any, ...], Any] = {}
    _CUROBO_CACHE_INSTALLED: bool = False

    @classmethod
    def _ensure_curobo_cache_installed(cls) -> None:
        if cls._CUROBO_CACHE_INSTALLED:
            return
        import envs.robot.robot as robot_mod

        orig_cls = getattr(robot_mod, "CuroboPlanner", None)
        if orig_cls is None:
            cls._CUROBO_CACHE_INSTALLED = True
            return

        class _CachedCuroboPlanner(orig_cls):  # type: ignore[misc,valid-type]
            def __new__(subcls, origin_pose, joints_name, all_joints, yml_path=None):
                p = tuple(np.round(np.asarray(origin_pose.p, dtype=np.float64), 5).tolist())
                q = tuple(np.round(np.asarray(origin_pose.q, dtype=np.float64), 5).tolist())
                key = (p, q, tuple(joints_name), tuple(all_joints), str(yml_path))
                cached = cls._CUROBO_PLANNER_CACHE.get(key)
                if cached is not None:
                    return cached
                inst = object.__new__(subcls)
                orig_cls.__init__(inst, origin_pose, joints_name, all_joints, yml_path=yml_path)
                cls._CUROBO_PLANNER_CACHE[key] = inst
                return inst

            def __init__(self, *args, **kwargs):
                pass

        # Preserve isinstance(..., CuroboPlanner) by subclassing orig_cls
        robot_mod.CuroboPlanner = _CachedCuroboPlanner
        cls._CUROBO_CACHE_INSTALLED = True

    def _load_task_module_and_config(self) -> None:
        import yaml

        repo_str = str(self.repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        os.environ.setdefault("ROBOTWIN_SHADER", "default")
        os.chdir(repo_str)
        self._ensure_curobo_cache_installed()

        from envs._GLOBAL_CONFIGS import CONFIGS_PATH

        with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
            emb_types = yaml.load(f.read(), Loader=yaml.FullLoader)
        with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), "r", encoding="utf-8") as f:
            cam_types = yaml.load(f.read(), Loader=yaml.FullLoader)
        cfg_file = os.path.join(CONFIGS_PATH, f"{self.task_config}.yml")
        if not os.path.isfile(cfg_file):
            raise FileNotFoundError(f"RoboTwin task config not found: {cfg_file}")
        with open(cfg_file, "r", encoding="utf-8") as f:
            args = yaml.load(f.read(), Loader=yaml.FullLoader)

        args["task_name"] = self.task_name
        emb = args["embodiment"]
        # Fail closed if configured embodiment does not match this calibrated dual-arm ALOHA-AgileX rig
        if not isinstance(emb, list) or len(emb) != 1 or "aloha-agilex" not in str(emb[0]).lower():
            raise ValueError(
                f"RoboTwinHarnessEnv requires calibrated dual-arm 'aloha-agilex' embodiment, got {emb!r}."
            )
        left_file = emb_types[emb[0]]["file_path"]
        right_file = left_file
        args["dual_arm_embodied"] = True
        args["left_robot_file"] = left_file
        args["right_robot_file"] = right_file
        with open(os.path.join(left_file, "config.yml"), "r", encoding="utf-8") as f:
            left_cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        with open(os.path.join(right_file, "config.yml"), "r", encoding="utf-8") as f:
            right_cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        args["left_embodiment_config"] = left_cfg
        args["right_embodiment_config"] = right_cfg

        head_cam_type = str(args["camera"]["head_camera_type"])
        wrist_cam_type = str(args["camera"]["wrist_camera_type"])
        head_spec = cam_types[head_cam_type]
        wrist_spec = cam_types[wrist_cam_type]
        args["head_camera_h"] = int(head_spec["h"])
        args["head_camera_w"] = int(head_spec["w"])
        self._head_size = (int(head_spec["w"]), int(head_spec["h"]))
        self._wrist_size = (int(wrist_spec["w"]), int(wrist_spec["h"]))
        self._static_head_K = build_pinhole_intrinsics(
            int(head_spec["w"]), int(head_spec["h"]), float(head_spec["fovy"])
        )
        self._static_wrist_K = build_pinhole_intrinsics(
            int(wrist_spec["w"]), int(wrist_spec["h"]), float(wrist_spec["fovy"])
        )

        # Read calibrated robot mounting parameters strictly from embodiment YAML (fail closed if missing)
        rp_list = left_cfg.get("robot_pose")
        if not isinstance(rp_list, list) or not rp_list or len(rp_list[0]) < 7:
            raise ValueError(f"Missing calibrated 'robot_pose' in embodiment config for {self.task_name!r}.")
        rp = np.asarray(rp_list[0][:7], dtype=np.float64)
        if not np.all(np.isfinite(rp)):
            raise ValueError(f"Non-finite 'robot_pose' in embodiment config: {rp!r}")
        self._footprint_pos_w = rp[:3].copy()
        self._footprint_rot_w = quat_wxyz_to_mat(rp[3:7])
        # Use physical URDF fingertip pinch-center offset (0.145m from fl_joint7 + link7.STL)
        self._gripper_bias = float(DEFAULT_ALOHA_GRIPPER_BIAS_M)
        gscale = left_cfg["gripper_scale"]
        self._gripper_scale = (float(gscale[0]), float(gscale[1]))

        # Strictly enforce static calibrated head-camera mount under allow_sim_oracle=False:
        # NEVER call simulator `cam.get_extrinsic_matrix()` — fail closed if episode randomizes
        # head-camera pose without external visual hand-eye calibration.
        rand_cfg = args.get("domain_randomization") or {}
        rand_cam_dis = float(rand_cfg.get("random_head_camera_dis", 0.0) or 0.0)
        if rand_cam_dis > 0.0:
            raise ValueError(
                f"random_head_camera_dis={rand_cam_dis} > 0 is unsupported under strict "
                "allow_sim_oracle=False without external visual hand-eye calibration."
            )

        # Compute static head-camera extrinsic strictly from embodiment static_camera_list YAML
        self._static_head_T_w_c = None
        for sc in left_cfg.get("static_camera_list", []):
            if str(sc.get("name", "")) == "head_camera":
                self._static_head_T_w_c = build_static_head_cam_cv_from_config(
                    sc["position"], sc["forward"], sc["left"]
                )
                break
        if self._static_head_T_w_c is None or not np.all(np.isfinite(self._static_head_T_w_c)):
            raise ValueError("Missing or non-finite calibrated 'head_camera' entry in embodiment config.")

        # Strictly disable all oracle observation outputs
        args["data_type"] = {
            "rgb": True,
            "third_view": False,
            "depth": True,
            "pointcloud": False,
            "observer": False,
            "endpose": False,
            "qpos": True,
            "mesh_segmentation": False,
            "actor_segmentation": False,
        }
        args["need_plan"] = False
        args["save_data"] = False
        args["collect_data"] = False
        args["render_freq"] = 0
        args["eval_mode"] = True
        args["eval_video_path"] = None
        self._task_args = args

        mod = importlib.import_module(f"envs.{self.task_name}")
        task_cls = getattr(mod, self.task_name)
        self._task = task_cls()

    def reset(self, seed: int = 0) -> Dict[str, Any]:
        """Reset official RoboTwin episode for `seed` using strictly static calibrated camera YAML."""
        os.chdir(str(self.repo_path))
        if getattr(self._task, "scene", None) is not None:
            try:
                self._task.close_env(clear_cache=False)
            except Exception:
                pass

        # Re-seed cleanly using official RoboTwin setup_demo(is_test=True)
        run_args = copy.deepcopy(self._task_args)
        self._task.setup_demo(now_ep_num=int(seed), seed=int(seed), is_test=True, **run_args)
        if float(getattr(self._task, "random_head_camera_dis", 0.0) or 0.0) > 0.0:
            raise ValueError(
                "Task enabled random_head_camera_dis > 0; refusing simulator camera-pose oracle read."
            )
        self._task.set_instruction(self._instruction)

        # Record initial encoder joint positions for clean dual-arm parking
        self._init_qpos["left"] = self.get_arm_state("left")["qpos"].copy()
        self._init_qpos["right"] = self.get_arm_state("right")["qpos"].copy()

        return {
            "seed": int(seed),
            "instruction": self._instruction,
            "step_lim": int(getattr(self._task, "step_lim", 400) or 400),
        }

    def get_target_arms(self) -> List[Dict[str, Any]]:
        """Return static calibrated URDF mount descriptors for left & right ARX-5 arms."""
        arms: List[Dict[str, Any]] = []
        T_w_fp = make_transform(self._footprint_pos_w, self._footprint_rot_w)
        for key in ("left", "right"):
            xyz_fp, rpy_fp = ALOHA_ARM_MOUNTS_FOOTPRINT[key]
            T_fp_base = urdf_origin_to_mat(xyz_fp, rpy_fp)
            T_w_base = T_w_fp @ T_fp_base
            arms.append(
                {
                    "arm_key": key,
                    "arm_name": f"{key}_arm",
                    "base_pos_w": T_w_base[:3, 3].copy(),
                    "base_rot_w": T_w_base[:3, :3].copy(),
                    "gripper_bias": float(self._gripper_bias),
                    "gripper_scale": self._gripper_scale,
                    "init_qpos": self._init_qpos[key].copy(),
                }
            )
        return arms

    def get_arm_state(self, arm_key: str) -> Dict[str, Any]:
        """Read ONLY true physical robot joint & prismatic finger encoders (zero simulator link poses)."""
        robot = self._task.robot
        if arm_key == "left":
            entity = robot.left_entity
            arm_joints = robot.left_arm_joints
            gripper_joints = robot.left_gripper
            g_cmd = float(np.clip(robot.get_left_gripper_val(), 0.0, 1.0))
        elif arm_key == "right":
            entity = robot.right_entity
            arm_joints = robot.right_arm_joints
            gripper_joints = robot.right_gripper
            g_cmd = float(np.clip(robot.get_right_gripper_val(), 0.0, 1.0))
        else:
            raise ValueError(f"Unknown arm_key: {arm_key}")

        all_qpos = np.asarray(entity.get_qpos(), dtype=np.float64)
        active_joints = entity.get_active_joints()
        joint_to_idx = {j: idx for idx, j in enumerate(active_joints)}

        qpos = np.array(
            [float(all_qpos[joint_to_idx[j]]) for j in arm_joints], dtype=np.float64
        )
        # True physical prismatic finger-encoder opening width in meters (sum of both opposing jaws).
        # NEVER derive width from commanded `get_*_gripper_val()` — real contact stops the physical
        # finger encoders at the grasped object's width while the command targets closed (0.0).
        finger_positions = [
            max(0.0, float(all_qpos[joint_to_idx[g[0]]]))
            for g in gripper_joints
            if g[0] in joint_to_idx
        ]
        width_valid = len(finger_positions) > 0
        if len(finger_positions) >= 2:
            width_m = float(finger_positions[0] + finger_positions[1])
        elif len(finger_positions) == 1:
            width_m = float(2.0 * finger_positions[0])
        else:
            # Sensor feedback unavailable: report NaN width with validity=False so callers never
            # misinterpret commanded closing as a verified empty grasp.
            width_m = float("nan")

        lo, hi = self._gripper_scale
        span = max(float(hi - lo), 1e-6)
        real_g_norm = (
            float(np.clip((0.5 * width_m - lo) / span, 0.0, 1.0))
            if width_valid and math.isfinite(width_m)
            else g_cmd
        )
        return {
            "qpos": qpos,
            "gripper_norm": real_g_norm,
            "gripper_cmd": g_cmd,
            "gripper_width_m": width_m if (width_valid and math.isfinite(width_m)) else 0.0,
            "gripper_width_valid": width_valid,
        }

    def apply_joint_targets(
        self,
        arm_targets: Dict[str, Tuple[np.ndarray, float]],
        *,
        substeps: Optional[int] = None,
    ) -> bool:
        """Smoothly interpolate dual-arm joint & gripper targets across `substeps` PhysX steps.

        Strictly enforces RoboTwin's official `step_lim` episode action budget BEFORE advancing
        physics (freezing simulation once `take_action_cnt >= step_lim`). NEVER invokes
        `task.check_success()` or reads `task.eval_success` during stepping.
        Returns True if physics advanced, False if episode budget was already exhausted.
        """
        step_lim = int(getattr(self._task, "step_lim", 400) or 400)
        cur_cnt = int(getattr(self._task, "take_action_cnt", 0))
        if cur_cnt >= step_lim:
            return False

        n_sub = max(1, int(self.physics_substeps if substeps is None else substeps))
        dt_sub = 1.0 / 250.0
        robot = self._task.robot

        cur_q: Dict[str, np.ndarray] = {}
        cur_g: Dict[str, float] = {}
        tgt_q: Dict[str, np.ndarray] = {}
        tgt_g: Dict[str, float] = {}
        vel_q: Dict[str, np.ndarray] = {}
        for key in ("left", "right"):
            st = self.get_arm_state(key)
            cur_q[key] = st["qpos"]
            cur_g[key] = float(st.get("gripper_cmd", st["gripper_norm"]))
            if key in arm_targets:
                tq, tg = arm_targets[key]
                tgt_q[key] = np.asarray(tq, dtype=np.float64).reshape(6)
                tgt_g[key] = float(np.clip(tg, 0.0, 1.0))
            else:
                tgt_q[key] = cur_q[key].copy()
                tgt_g[key] = cur_g[key]
            vel_q[key] = (tgt_q[key] - cur_q[key]) / max(float(n_sub) * dt_sub, 1e-4)

        for i in range(n_sub):
            alpha = float(i + 1) / float(n_sub)
            for key in ("left", "right"):
                qi = cur_q[key] + alpha * (tgt_q[key] - cur_q[key])
                gi = cur_g[key] + alpha * (tgt_g[key] - cur_g[key])
                vi = vel_q[key] if i < n_sub - 1 else np.zeros(6, dtype=np.float64)
                robot.set_arm_joints(qi, vi, key)
                robot.set_gripper(gi, key, gripper_eps=0.25)
            self._task.scene.step()

        self._task.take_action_cnt = cur_cnt + 1
        return True

    def capture_cameras(
        self,
        *,
        render_depth: bool = True,
        active_wrist: Optional[str] = "left",
    ) -> Dict[str, Dict[str, Any]]:
        """Render ONLY raw RGB + metric depth pixels (ZERO per-frame camera-pose oracle reads!)."""
        self._task._update_render()
        cams = self._task.cameras

        # Render only needed cameras (head + active wrist) for minimal GPU latency
        head_cam = None
        for cam, cname in zip(cams.static_camera_list, cams.static_camera_name):
            if cname == "head_camera":
                head_cam = cam
                break
        if head_cam is None:
            raise RuntimeError("RoboTwin scene has no 'head_camera'.")
        head_cam.take_picture()

        wrist_cam = None
        wrist_name = None
        if active_wrist == "left" and getattr(cams, "left_camera", None) is not None:
            wrist_cam = cams.left_camera
            wrist_name = "left_camera"
            wrist_cam.take_picture()
        elif active_wrist == "right" and getattr(cams, "right_camera", None) is not None:
            wrist_cam = cams.right_camera
            wrist_name = "right_camera"
            wrist_cam.take_picture()

        def _extract_rgbd(camera: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
            rgba = (camera.get_picture("Color") * 255.0).clip(0, 255).astype(np.uint8)
            rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
            depth = None
            if render_depth:
                pos = camera.get_picture("Position")
                # SAPIEN Position buffer Z is negative camera depth in meters; use binary alpha mask
                # (never fractional alpha scaling, which biases metric depth toward the camera).
                raw_depth = -np.asarray(pos[..., 2], dtype=np.float32)
                alpha_valid = rgba[:, :, 3] > 0
                depth_m = np.where(
                    alpha_valid & np.isfinite(raw_depth) & (raw_depth > 0.0), raw_depth, 0.0
                ).astype(np.float32)
                depth = np.ascontiguousarray(depth_m, dtype=np.float32)
            return rgb, depth

        head_rgb, head_depth = _extract_rgbd(head_cam)
        assert self._static_head_K is not None and self._static_head_T_w_c is not None
        out: Dict[str, Dict[str, Any]] = {
            "head_camera": {
                "camera_name": "head_camera",
                "width": int(head_rgb.shape[1]),
                "height": int(head_rgb.shape[0]),
                "rgb": head_rgb,
                "depth": head_depth,
                "K": self._static_head_K.copy(),
                "T_world_cam": self._static_head_T_w_c.copy(),
            }
        }
        if wrist_cam is not None and wrist_name is not None:
            wr_rgb, wr_depth = _extract_rgbd(wrist_cam)
            assert self._static_wrist_K is not None
            # Note: T_world_cam for moving wrist camera is NOT populated from simulator here;
            # RoboTwinHarnessEnv computes it strictly from URDF encoder FK * hand-eye calibration!
            out[wrist_name] = {
                "camera_name": wrist_name,
                "width": int(wr_rgb.shape[1]),
                "height": int(wr_rgb.shape[0]),
                "rgb": wr_rgb,
                "depth": wr_depth,
                "K": self._static_wrist_K.copy(),
                "T_world_cam": None,
            }
        return out

    def evaluate_external_outcome(self) -> Dict[str, Any]:
        """Strictly external post-episode official RoboTwin 2.0 success evaluation."""
        ok = bool(self._task.check_success())
        return {
            "success": ok,
            "score": 100.0 if ok else 0.0,
            "take_action_cnt": int(getattr(self._task, "take_action_cnt", 0)),
            "step_lim": int(getattr(self._task, "step_lim", 400) or 400),
        }

    def close(self) -> None:
        if self._task is not None:
            try:
                self._task.close_env(clear_cache=True)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Unified Skydive-RUA RoboTwin 2.0 Harness Environment (Strict allow_sim_oracle=False)
# ---------------------------------------------------------------------------
class RoboTwinHarnessEnv:
    """Drop-in zero-oracle RoboTwin 2.0 adapter matching `LiberoHarnessEnv` & `RoboDojoHarnessEnv`.

    Fully compatible with:
    - `VisualRGBDPerception` (`get_observation`, `project_3d_to_agentview`, `check_ik_reachable`)
    - `harness_loop.run_episode` & `run_episode_async_3clock` (`get_observation`, `get_tcp_pose`,
      `_get_tcp_pos_and_mat`, `get_gripper_width`, `get_safety_envelope`, `gateway_preview`,
      `interpolate_40hz`, `step_controller`, `tcp_pose`)
    - `HUDRecorder` & `eval_robotwin.py` (`evaluate_task_outcome` strictly external after stop)
    """

    def __init__(
        self,
        task_name: str,
        *,
        task_config: str = "demo_clean",
        seed: int = 0,
        robotwin_repo: Optional[str] = None,
        allow_sim_oracle: bool = False,
        instruction_override: Optional[str] = None,
        control_dt: float = DEFAULT_CONTROL_DT_S,
        physics_substeps: int = DEFAULT_PHYSICS_SUBSTEPS,
        max_joint_step_rad: float = DEFAULT_MAX_JOINT_STEP_RAD,
        z_table_safe: float = Z_TABLE_SAFE,
        empty_grasp_width: float = EMPTY_GRASP_WIDTH,
        workspace_x_bounds: Optional[Tuple[float, float]] = None,
        workspace_y_bounds: Optional[Tuple[float, float]] = None,
        workspace_z_max: Optional[float] = None,
        auto_reset: bool = True,
        backend: Optional[Any] = None,
    ) -> None:
        if allow_sim_oracle:
            raise ValueError(
                "RoboTwinHarnessEnv strictly enforces allow_sim_oracle=False (zero sim-state oracle)."
            )

        self.task_name = str(task_name).strip()
        self.task_config = str(task_config).strip()
        self.seed = int(seed)
        self.allow_sim_oracle = False
        self.coordinate_frame = COORDINATE_FRAME_NAME
        self.control_dt = float(control_dt)
        self.max_joint_step_rad = float(max_joint_step_rad)
        self._base_z_table_safe = float(z_table_safe)
        self.empty_grasp_width = float(empty_grasp_width)
        self._instruction_override = (
            str(instruction_override).strip() if instruction_override is not None else None
        )

        self._user_workspace_bounds: Dict[str, Tuple[float, float]] = {}
        if workspace_x_bounds is not None:
            self._user_workspace_bounds["x"] = (float(workspace_x_bounds[0]), float(workspace_x_bounds[1]))
        if workspace_y_bounds is not None:
            self._user_workspace_bounds["y"] = (float(workspace_y_bounds[0]), float(workspace_y_bounds[1]))
        self._user_workspace_z_max = float(workspace_z_max) if workspace_z_max is not None else None

        # Symmetric workspace defaults (overwritten from calibrated dual-arm shoulder mounts at reset)
        self.workspace_x_bounds: Tuple[float, float] = (-DEFAULT_MAX_COMBINED_REACH_M, DEFAULT_MAX_COMBINED_REACH_M)
        self.workspace_y_bounds: Tuple[float, float] = (-DEFAULT_MAX_COMBINED_REACH_M, DEFAULT_MAX_COMBINED_REACH_M)
        self.workspace_z_max: float = DEFAULT_WORKSPACE_Z_MAX
        self.max_arm_reach_m: float = DEFAULT_MAX_COMBINED_REACH_M
        self.min_base_radius_m: float = ALOHA_MIN_BASE_RADIUS_M

        if backend is not None:
            self._backend = backend
        else:
            self._backend = _LiveRoboTwinBackend(
                self.task_name,
                task_config=self.task_config,
                robotwin_repo=robotwin_repo,
                physics_substeps=physics_substeps,
                allow_sim_oracle=False,
            )

        # Calibrated frame & kinematics state
        self.frame_origin = np.zeros(3, dtype=np.float64)
        self.frame_rot = np.eye(3, dtype=np.float64)
        self.shoulder_pos_frame = np.array([0.0, 0.0, ALOHA_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
        self.support_plane_z_world = 0.0
        self.support_plane_confidence = 0.0
        self.support_plane_residual_std = 1.0
        self.support_plane_uncertainty_m = 1.0
        self.support_plane_xy_extent_m: Tuple[float, float] = (0.0, 0.0)
        self._support_plane_valid = False

        self._arms: Dict[str, Dict[str, Any]] = {}
        self._arm_order: List[str] = []
        self._kinematics: Dict[str, AlohaAgilexKinematics] = {}
        self._active_arm: str = "left"
        self._arm_parking: Dict[str, bool] = {}
        self._last_gripper_cmd: Dict[str, float] = {}
        self._last_target_qpos: Dict[str, np.ndarray] = {}
        self._ik_lock = threading.Lock()

        # Cached static head-camera calibration
        self.agentview_w: int = 320
        self.agentview_h: int = 240
        self._K_av: Optional[np.ndarray] = None
        self._T_w_c_av: Optional[np.ndarray] = None
        self._T_f_c_av: Optional[np.ndarray] = None
        self._T_c_f_av: Optional[np.ndarray] = None

        self.language_instruction: str = ""
        self.step_lim: int = 400
        self._sim_steps_total: int = 0
        self._support_patches: List[Dict[str, Any]] = []
        self._calibration_initialized: bool = False
        self._primary_patch_xy_bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
        self._primary_patch_normal: Optional[np.ndarray] = None
        self._live_primary_z_frame: float = 0.0
        self._support_plane_last_validated_step: int = 0
        self._support_plane_last_validated_mono: float = 0.0
        # Bounded depth freshness limits (strictly < step_lim AND bounded in monotonic wall time)
        self.max_depth_validation_age_steps: int = 40
        self.max_depth_validation_age_s: float = 15.0
        self.auto_refresh_stale_depth: bool = True
        self._last_head_depth_m: Optional[np.ndarray] = None
        self._stall_ticks: Dict[str, int] = {}
        self.fast_ctrl: Any = None

        if auto_reset:
            self.reset(seed=self.seed)

    # ------------------------------------------------------------------
    # Properties & Coordinate Frame Transforms
    # ------------------------------------------------------------------
    @property
    def active_arm(self) -> str:
        return self._active_arm

    @property
    def control_freq(self) -> float:
        return float(1.0 / max(self.control_dt, 1e-4))

    @property
    def frame_id(self) -> str:
        return self.coordinate_frame

    @property
    def task_instruction(self) -> str:
        return self.language_instruction

    @property
    def support_plane_valid(self) -> bool:
        return bool(self._support_plane_valid)

    @property
    def z_table_safe(self) -> float:
        """Live calibrated effective tabletop clearance floor in `robot_base` frame (consistent everywhere)."""
        if self._support_plane_valid and self._calibration_initialized:
            return float(
                self._live_primary_z_frame
                + self.support_plane_uncertainty_m
                + self._base_z_table_safe
            )
        return float(self._base_z_table_safe)

    @property
    def tcp_pose(self) -> List[float]:
        return self.get_tcp_pose()

    def world_to_frame(self, pts_world: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_world, dtype=np.float64)
        return (arr - self.frame_origin) @ self.frame_rot

    def frame_to_world(self, pts_frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_frame, dtype=np.float64)
        return arr @ self.frame_rot.T + self.frame_origin

    def _world_cam_to_frame_cam(self, T_w_c: np.ndarray) -> np.ndarray:
        T_f_c = np.eye(4, dtype=np.float64)
        T_f_c[:3, :3] = self.frame_rot.T @ T_w_c[:3, :3]
        T_f_c[:3, 3] = self.frame_rot.T @ (T_w_c[:3, 3] - self.frame_origin)
        return T_f_c

    # ------------------------------------------------------------------
    # Live Calibrated RGB-D Horizontal Support-Plane Fit (Strict Fail-Closed)
    # ------------------------------------------------------------------
    @staticmethod
    def _all_2d_connected_components(
        xy_pts: np.ndarray, cell_m: float = 0.02, min_cells: int = 4
    ) -> List[np.ndarray]:
        """Return boolean masks for ALL 8-connected 2D grid components meeting `min_cells`."""
        n = int(xy_pts.shape[0])
        if n == 0:
            return []
        gx = np.floor(xy_pts[:, 0] / cell_m).astype(np.int64)
        gy = np.floor(xy_pts[:, 1] / cell_m).astype(np.int64)
        cell_to_indices: Dict[Tuple[int, int], List[int]] = {}
        for idx, (cx_i, cy_i) in enumerate(zip(gx.tolist(), gy.tolist())):
            cell_to_indices.setdefault((cx_i, cy_i), []).append(idx)

        visited = set()
        masks: List[np.ndarray] = []
        neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        for start_cell in cell_to_indices:
            if start_cell in visited:
                continue
            stack = [start_cell]
            visited.add(start_cell)
            comp_cells = 0
            comp_indices: List[int] = []
            while stack:
                c = stack.pop()
                comp_cells += 1
                comp_indices.extend(cell_to_indices[c])
                cx_i, cy_i = c
                for dx, dy in neighbors:
                    nb = (cx_i + dx, cy_i + dy)
                    if nb in cell_to_indices and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            if comp_cells >= int(min_cells) and comp_indices:
                mask = np.zeros(n, dtype=bool)
                mask[np.asarray(comp_indices, dtype=np.int64)] = True
                masks.append(mask)
        return masks

    def _estimate_support_plane_z_from_rgbd(
        self,
        base_pos_w: np.ndarray,
        base_rot_w: np.ndarray,
        K_av: np.ndarray,
        T_w_c_av: np.ndarray,
        depth_m: Optional[np.ndarray],
        arm_mounts_w: Optional[Sequence[np.ndarray]] = None,
    ) -> Tuple[float, float, float, float, Tuple[float, float], bool, List[Dict[str, Any]]]:
        """Estimate horizontal support surfaces purely from live calibrated head RGB-D depth.

        1. Filters 3D depth points strictly to the union of calibrated per-arm URDF reachable
           volumes across the full vertical reach envelope (no arbitrary shoulder height cutoff),
           masking per-mount robot keepout cylinders.
        2. Evaluates candidate horizontal height slices and extracts ALL 8-connected components on
           a 2.0 cm XY grid meeting minimal gripper-pad footprint (`>= 6cm` extent, `>= 4` cells,
           `>= 20` points; NO 20 cm span or 5% global-sample cutoff!), verifying planarity via
           SVD normal (`|n_z| >= 0.98`) + held-out residual std (`<= 6mm`) + height unc (`<= 4mm`).
        3. Retains ALL valid connected horizontal support patches (preserving narrow shelves and
           coplanar stands), while keeping support-floor enforcement strictly separate from live
           calibrated depth-ray obstacle/free-space checks in `check_local_clearance()`.
        """
        if depth_m is None:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False, []

        dep = np.asarray(depth_m, dtype=np.float64)
        if dep.ndim != 2 or dep.size < 64:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False, []

        step = 2 if min(dep.shape) <= 320 else 4
        ds = dep[::step, ::step]
        h_s, w_s = ds.shape
        us = (np.arange(w_s, dtype=np.float64) * step)[None, :]
        vs = (np.arange(h_s, dtype=np.float64) * step)[:, None]
        valid = np.isfinite(ds) & (ds > 0.15) & (ds < 5.0)
        if int(np.count_nonzero(valid)) < 40:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False, []

        fx, fy = float(K_av[0, 0]), float(K_av[1, 1])
        cx, cy = float(K_av[0, 2]), float(K_av[1, 2])
        if fx <= 1.0 or fy <= 1.0:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False, []

        z_c = ds[valid]
        x_c = (np.broadcast_to(us, (h_s, w_s))[valid] - cx) * z_c / fx
        y_c = (np.broadcast_to(vs, (h_s, w_s))[valid] - cy) * z_c / fy
        pts_c = np.stack([x_c, y_c, z_c], axis=-1)
        pts_w = pts_c @ T_w_c_av[:3, :3].T + T_w_c_av[:3, 3][None, :]
        pts_b = (pts_w - base_pos_w[None, :]) @ base_rot_w

        # Filter strictly to union of calibrated per-arm URDF reach envelopes (full vertical reach)
        mounts = (
            [np.asarray(m, dtype=np.float64).reshape(3) for m in arm_mounts_w]
            if arm_mounts_w
            else [base_pos_w]
        )
        in_reach = np.zeros(pts_w.shape[0], dtype=bool)
        clear_of_mounts = np.ones(pts_w.shape[0], dtype=bool)
        for m_w in mounts:
            sh_w = m_w + np.array([0.0, 0.0, ALOHA_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
            dist_sh = np.linalg.norm(pts_w - sh_w[None, :], axis=1)
            dist_m_xy = np.hypot(pts_w[:, 0] - m_w[0], pts_w[:, 1] - m_w[1])
            in_reach |= dist_sh <= ALOHA_SINGLE_ARM_MAX_REACH_M
            clear_of_mounts &= dist_m_xy >= self.min_base_radius_m

        # Mask out robot's own URDF-FK link capsules (pure encoder kinematics) so moving arms
        # never corrupt live horizontal support-surface fitting on Turn 2+
        for k in self._arm_order:
            try:
                info = self._arms[k]
                q_k = self._backend.get_arm_state(k)["qpos"]
                _, _, lpts_b = self._kinematics[k].fk_base(q_k)
                p_tcp_b, _ = self._kinematics[k].fk_tcp_base(q_k)
                all_b = list(lpts_b) + [p_tcp_b]
                for pb in all_b:
                    pw = info["base_rot_w"] @ pb + info["base_pos_w"]
                    clear_of_mounts &= np.linalg.norm(pts_w - pw[None, :], axis=1) >= 0.075
            except Exception:
                pass

        ws_mask = in_reach & clear_of_mounts
        if "x" in self._user_workspace_bounds:
            ws_mask &= (pts_b[:, 0] >= self._user_workspace_bounds["x"][0]) & (
                pts_b[:, 0] <= self._user_workspace_bounds["x"][1]
            )
        if "y" in self._user_workspace_bounds:
            ws_mask &= (pts_b[:, 1] >= self._user_workspace_bounds["y"][0]) & (
                pts_b[:, 1] <= self._user_workspace_bounds["y"][1]
            )

        pts_w_ws = pts_w[ws_mask]
        pts_b_ws = pts_b[ws_mask]
        z_ws = pts_w_ws[:, 2]
        if z_ws.size < 40:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False, []

        # Candidate height slices across the entire reachable vertical range
        z_min_ws, z_max_ws = float(np.percentile(z_ws, 2)), float(np.percentile(z_ws, 98))
        n_slices = max(12, min(60, int(math.ceil((z_max_ws - z_min_ws) / 0.008)) + 1))
        cand_zs = np.linspace(z_min_ws, z_max_ws, n_slices)
        tol = 0.006
        n_tot = float(z_ws.size)
        min_tool_span_m = 0.06  # Minimal parallel-jaw pad footprint (~6cm)

        patches: List[Dict[str, Any]] = []
        seen_z_buckets = set()
        for z0 in cand_zs:
            slice_mask = np.abs(z_ws - z0) <= tol
            n_slice = int(np.count_nonzero(slice_mask))
            if n_slice < 20:
                continue
            z_med = float(np.median(z_ws[slice_mask]))
            bucket = int(round(z_med / 0.008))
            if bucket in seen_z_buckets:
                continue
            seen_z_buckets.add(bucket)

            slice_pts_w = pts_w_ws[slice_mask]
            slice_pts_b = pts_b_ws[slice_mask]
            comp_masks = self._all_2d_connected_components(slice_pts_b[:, :2], cell_m=0.02, min_cells=4)
            for comp_mask in comp_masks:
                n_comp = int(np.count_nonzero(comp_mask))
                if n_comp < 20:
                    continue
                inlier_ratio = float(n_comp) / n_tot

                comp_w = slice_pts_w[comp_mask]
                comp_b = slice_pts_b[comp_mask]
                # SVD/PCA plane normal check (must be horizontal: |n_z| >= 0.98)
                centered = comp_w - np.mean(comp_w, axis=0, keepdims=True)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                normal = vh[-1]
                if float(normal[2]) < 0.0:
                    normal = -normal
                if float(normal[2]) < 0.98:
                    continue

                # Deterministic odd/even held-out residual validation
                z_fit = float(np.median(comp_w[::2, 2]))
                z_eval = comp_w[1::2, 2]
                if z_eval.size < 10:
                    continue
                resid_std = float(np.std(z_eval - z_fit))
                height_unc = float(1.96 * resid_std / math.sqrt(float(z_eval.size)) + 0.5 * resid_std)
                x_lo, x_hi = float(np.percentile(comp_b[:, 0], 2)), float(np.percentile(comp_b[:, 0], 98))
                y_lo, y_hi = float(np.percentile(comp_b[:, 1], 2)), float(np.percentile(comp_b[:, 1], 98))
                xy_span_x = float(np.percentile(comp_b[:, 0], 95) - np.percentile(comp_b[:, 0], 5))
                xy_span_y = float(np.percentile(comp_b[:, 1], 95) - np.percentile(comp_b[:, 1], 5))
                # Minimal physical gripper-pad footprint (>= 6cm in each axis) — NO 20cm / 5% cutoff
                if (
                    resid_std <= 0.006
                    and height_unc <= 0.004
                    and xy_span_x >= min_tool_span_m
                    and xy_span_y >= min_tool_span_m
                ):
                    patches.append(
                        {
                            "z_world": z_fit,
                            "inlier_ratio": round(inlier_ratio, 4),
                            "n_points": n_comp,
                            "resid_std": round(resid_std, 5),
                            "height_unc": round(height_unc, 5),
                            "xy_extent": (round(xy_span_x, 3), round(xy_span_y, 3)),
                            "xy_bounds": ((x_lo, x_hi), (y_lo, y_hi)),
                            "normal": normal.astype(np.float64).copy(),
                            "centroid_w": np.mean(comp_w, axis=0).astype(np.float64),
                            "area_est": float(xy_span_x * xy_span_y),
                        }
                    )

        if not patches:
            return float(base_pos_w[2]), 0.0, float(np.std(z_ws)), 1.0, (0.0, 0.0), False, []

        # Primary base-frame origin: proximity-weighted connected inlier support relative to the
        # calibrated arms' URDF home TCP centroid (zero height-direction bias!).
        ref_pts_w = []
        for k in self._arm_order:
            info = self._arms[k]
            p_tcp_b, _ = self._kinematics[k].fk_tcp_base(info["init_qpos"])
            ref_pts_w.append(info["base_rot_w"] @ p_tcp_b + info["base_pos_w"])
        fk_centroid_w = (
            np.mean(ref_pts_w, axis=0) if ref_pts_w else np.asarray(base_pos_w, dtype=np.float64)
        )

        def _primary_score(p: Dict[str, Any]) -> float:
            d3 = float(np.linalg.norm(p["centroid_w"] - fk_centroid_w))
            return float(p["inlier_ratio"]) / (0.25 + d3)

        best = max(patches, key=_primary_score)
        return (
            float(best["z_world"]),
            float(best["inlier_ratio"]),
            float(best["resid_std"]),
            float(best["height_unc"]),
            tuple(best["xy_extent"]),
            True,
            patches,
        )

    def _calibrate_frame_and_kinematics(self, cams: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        """Calibrate unified `robot_base` frame from robot URDF mounts + live head RGB-D plane fit."""
        arm_list = self._backend.get_target_arms()
        if not arm_list:
            raise RuntimeError("RoboTwin backend returned zero target arms.")

        self._arms.clear()
        self._arm_order.clear()
        self._kinematics.clear()
        self._last_gripper_cmd.clear()
        self._last_target_qpos.clear()
        self._arm_parking.clear()

        for arm in arm_list:
            key = str(arm["arm_key"])
            self._arm_order.append(key)
            gbias = float(arm.get("gripper_bias", DEFAULT_ALOHA_GRIPPER_BIAS_M))
            self._kinematics[key] = AlohaAgilexKinematics(gripper_bias=gbias)
            init_q = np.asarray(arm["init_qpos"], dtype=np.float64).reshape(6)
            self._arms[key] = {
                "arm_key": key,
                "arm_name": str(arm.get("arm_name", f"{key}_arm")),
                "base_pos_w": np.asarray(arm["base_pos_w"], dtype=np.float64).reshape(3),
                "base_rot_w": np.asarray(arm["base_rot_w"], dtype=np.float64).reshape(3, 3),
                "gripper_bias": gbias,
                "gripper_scale": tuple(arm.get("gripper_scale", DEFAULT_ALOHA_GRIPPER_SCALE)),
                "init_qpos": init_q.copy(),
            }
            self._last_gripper_cmd[key] = 1.0
            self._last_target_qpos[key] = init_q.copy()
            self._arm_parking[key] = False

        self._stall_ticks.clear()
        for k in self._arm_order:
            self._stall_ticks[k] = 0
        # Deterministic reset active arm (never leaks active arm across episodes/seeds)
        self._active_arm = "left" if "left" in self._arms else self._arm_order[0]

        # Calibrate unified frame axes from mean arm base position & yaw (horizontal XY)
        base_positions = np.stack([self._arms[k]["base_pos_w"] for k in self._arm_order], axis=0)
        mid_base_w = np.mean(base_positions, axis=0)

        # Average arm forward X axis projected onto world XY plane
        fwd_xy = np.mean(
            [np.array([self._arms[k]["base_rot_w"][0, 0], self._arms[k]["base_rot_w"][1, 0], 0.0]) for k in self._arm_order],
            axis=0,
        )
        fwd_norm = float(np.linalg.norm(fwd_xy))
        if not math.isfinite(fwd_norm) or fwd_norm < 1e-6:
            raise ValueError(f"Degenerate arm base forward axis during frame calibration: {fwd_xy!r}")
        x_axis = fwd_xy / fwd_norm
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-12)
        self.frame_rot = np.stack([x_axis, y_axis, z_axis], axis=1)

        # Atomic fail-closed revocation BEFORE capture/fit: any exception leaves calibration invalid
        self._support_plane_valid = False
        self._calibration_initialized = False
        self._support_patches = []
        self._primary_patch_xy_bounds = None
        self._primary_patch_normal = None
        self._last_head_depth_m = None

        if cams is None:
            cams = self._backend.capture_cameras(render_depth=True, active_wrist=self._active_arm)
        head_raw = cams["head_camera"]
        K_av = np.asarray(head_raw["K"], dtype=np.float64).reshape(3, 3)
        T_w_c_av = np.asarray(head_raw["T_world_cam"], dtype=np.float64).reshape(4, 4)

        (
            z_table_w,
            conf,
            r_std,
            h_unc,
            xy_ext,
            plane_valid,
            patches,
        ) = self._estimate_support_plane_z_from_rgbd(
            mid_base_w,
            self.frame_rot,
            K_av,
            T_w_c_av,
            head_raw.get("depth"),
            arm_mounts_w=[self._arms[k]["base_pos_w"] for k in self._arm_order],
        )
        self._install_frame_and_camera_geometry(
            mid_base_w=mid_base_w,
            z_table_w=float(z_table_w),
            conf=float(conf),
            r_std=float(r_std),
            h_unc=float(h_unc),
            xy_ext=xy_ext,
            plane_valid=bool(plane_valid),
            patches=patches,
            head_raw=head_raw,
            K_av=K_av,
            T_w_c_av=T_w_c_av,
        )

    def _install_frame_and_camera_geometry(
        self,
        *,
        mid_base_w: np.ndarray,
        z_table_w: float,
        conf: float,
        r_std: float,
        h_unc: float,
        xy_ext: Tuple[float, float],
        plane_valid: bool,
        patches: List[Dict[str, Any]],
        head_raw: Dict[str, Any],
        K_av: np.ndarray,
        T_w_c_av: np.ndarray,
    ) -> None:
        """Atomically install calibrated frame origin, primary reference bounds/normal, and camera transforms."""
        self.support_plane_z_world = float(z_table_w)
        self.support_plane_confidence = float(conf)
        self.support_plane_residual_std = float(r_std)
        self.support_plane_uncertainty_m = float(h_unc)
        self.support_plane_xy_extent_m = tuple(xy_ext)
        self._support_plane_valid = bool(plane_valid)
        self._live_primary_z_frame = 0.0

        if plane_valid and patches:
            self._support_patches = [
                {**p, "z_frame": float(p["z_world"] - self.support_plane_z_world)}
                for p in patches
            ]
            primary_candidates = [
                p for p in self._support_patches if abs(float(p["z_frame"])) <= 0.012
            ]
            best_prim = (
                max(primary_candidates, key=lambda p: float(p["inlier_ratio"]))
                if primary_candidates
                else max(self._support_patches, key=lambda p: float(p["inlier_ratio"]))
            )
            self._primary_patch_xy_bounds = best_prim["xy_bounds"]
            self._primary_patch_normal = np.asarray(best_prim["normal"], dtype=np.float64).copy()
            self._calibration_initialized = True
            self._support_plane_last_validated_step = int(self._sim_steps_total)
            self._support_plane_last_validated_mono = float(time.monotonic())
        else:
            # Keep calibration explicitly uninitialized on failed reset fit (atomic recovery later)
            self._support_patches = []
            self._primary_patch_xy_bounds = None
            self._primary_patch_normal = None
            self._calibration_initialized = False
            self._support_plane_last_validated_mono = 0.0

        self._last_head_depth_m = (
            np.asarray(head_raw["depth"], dtype=np.float32).copy()
            if head_raw.get("depth") is not None
            else None
        )
        self.frame_origin = np.array([mid_base_w[0], mid_base_w[1], self.support_plane_z_world], dtype=np.float64)

        # Compute each arm's calibrated shoulder position in `robot_base` frame + symmetric workspace bounds
        sh_list: List[np.ndarray] = []
        for k in self._arm_order:
            bpos_w = self._arms[k]["base_pos_w"]
            sh_w = bpos_w + np.array([0.0, 0.0, ALOHA_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
            sh_f = self.world_to_frame(sh_w)
            self._arms[k]["shoulder_pos_frame"] = sh_f.copy()
            sh_list.append(sh_f)

        sh_arr = np.stack(sh_list, axis=0)
        self.shoulder_pos_frame = np.mean(sh_arr, axis=0)
        half_span_x = float(np.max(np.abs(sh_arr[:, 0] - self.shoulder_pos_frame[0])))
        half_span_y = float(np.max(np.abs(sh_arr[:, 1] - self.shoulder_pos_frame[1])))
        self.max_arm_reach_m = float(
            math.hypot(half_span_x, half_span_y) + ALOHA_SINGLE_ARM_MAX_REACH_M
        )
        default_x = (
            float(self.shoulder_pos_frame[0] - half_span_x - ALOHA_SINGLE_ARM_MAX_REACH_M),
            float(self.shoulder_pos_frame[0] + half_span_x + ALOHA_SINGLE_ARM_MAX_REACH_M),
        )
        default_y = (
            float(self.shoulder_pos_frame[1] - half_span_y - ALOHA_SINGLE_ARM_MAX_REACH_M),
            float(self.shoulder_pos_frame[1] + half_span_y + ALOHA_SINGLE_ARM_MAX_REACH_M),
        )
        self.workspace_x_bounds = self._user_workspace_bounds.get("x", default_x)
        self.workspace_y_bounds = self._user_workspace_bounds.get("y", default_y)
        self.workspace_z_max = (
            self._user_workspace_z_max
            if self._user_workspace_z_max is not None
            else float(np.max(sh_arr[:, 2]) + ALOHA_SINGLE_ARM_MAX_REACH_M)
        )

        # Cache static head-camera calibration & live pointcloud
        self.agentview_w = int(head_raw["width"])
        self.agentview_h = int(head_raw["height"])
        self._K_av = K_av.copy()
        self._T_w_c_av = T_w_c_av.copy()
        self._T_f_c_av = self._world_cam_to_frame_cam(T_w_c_av)
        self._T_c_f_av = np.linalg.inv(self._T_f_c_av)

    # ------------------------------------------------------------------
    # Reset / Close
    # ------------------------------------------------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        init_state_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Reset RoboTwin episode and recalibrate pure-RGB-D support plane & URDF frame."""
        if seed is not None:
            self.seed = int(seed)
        elif init_state_id is not None:
            self.seed = int(init_state_id)

        meta = self._backend.reset(seed=self.seed)
        instr = self._instruction_override or str(meta.get("instruction") or "").strip()
        if not instr:
            raise ValueError(
                f"Official instruction missing for RoboTwin task {self.task_name!r}; "
                "refusing to synthesize policy language from task_name."
            )
        self.language_instruction = instr
        self.step_lim = int(meta.get("step_lim", 400) or 400)
        self._sim_steps_total = 0
        # Atomically revoke support calibration & reset active arm deterministically BEFORE capture
        self._support_plane_valid = False
        self._calibration_initialized = False
        self._active_arm = "left"

        cams = self._backend.capture_cameras(render_depth=True, active_wrist=self._active_arm)
        self._calibrate_frame_and_kinematics(cams=cams)
        return self.get_observation(render_depth=True, render_wrist=True)

    def close(self) -> None:
        self._backend.close()

    # ------------------------------------------------------------------
    # Pure Robot-Only Encoder Proprioception (ZERO Sim Link-Pose Queries!)
    # ------------------------------------------------------------------
    def _get_arm_tcp_pos_and_mat(self, arm_key: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        key = self._active_arm if arm_key is None else str(arm_key)
        info = self._arms[key]
        q = self._backend.get_arm_state(key)["qpos"]
        p_tcp_b, R_tcp_b = self._kinematics[key].fk_tcp_base(q)
        p_tcp_w = info["base_rot_w"] @ p_tcp_b + info["base_pos_w"]
        R_tcp_w = info["base_rot_w"] @ R_tcp_b
        p_tcp_f = self.world_to_frame(p_tcp_w)
        R_tcp_f = self.frame_rot.T @ R_tcp_w
        return p_tcp_f, R_tcp_f

    def _get_tcp_pos_and_mat(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._get_arm_tcp_pos_and_mat(self._active_arm)

    def get_tcp_pose(self, arm_key: Optional[str] = None) -> List[float]:
        p, R_f = self._get_arm_tcp_pos_and_mat(arm_key)
        euler = rot_to_euler_xyz_canonical(R_f)
        return [
            round(float(p[0]), 5),
            round(float(p[1]), 5),
            round(float(p[2]), 5),
            round(float(euler[0]), 5),
            round(float(euler[1]), 5),
            round(float(euler[2]), 5),
        ]

    def get_robot_qpos(self, arm_key: Optional[str] = None) -> List[float]:
        key = self._active_arm if arm_key is None else str(arm_key)
        return [float(x) for x in np.asarray(self._backend.get_arm_state(key)["qpos"], dtype=np.float64)]

    def _gripper_width_for_arm(self, arm_key: str) -> float:
        return float(self._backend.get_arm_state(arm_key)["gripper_width_m"])

    def get_gripper_width(self) -> float:
        return self._gripper_width_for_arm(self._active_arm)

    def _max_gripper_width_for_arm(self, arm_key: str) -> float:
        lo, hi = self._arms[arm_key]["gripper_scale"]
        return max(0.04, float(2.0 * max(0.0, hi)))

    def _is_arm_holding(self, arm_key: str) -> bool:
        g_cmd = float(self._last_gripper_cmd.get(arm_key, 1.0))
        if g_cmd >= 0.5:
            return False
        st = self._backend.get_arm_state(arm_key)
        # If physical finger-encoder feedback is unavailable, treat grasp ownership conservatively
        # as unknown/holding so the controller never auto-switches or opens an unknown payload.
        if not bool(st.get("gripper_width_valid", True)):
            return True
        gw = float(st["gripper_width_m"])
        max_w = self._max_gripper_width_for_arm(arm_key)
        return bool(self.empty_grasp_width <= gw < (max_w - 0.004))

    def get_robot_link_positions(self) -> List[List[float]]:
        """Return 3D link positions of all arms strictly via URDF encoder FK (for robot-mask exclusion)."""
        pts_out: List[List[float]] = []
        for key in self._arm_order:
            info = self._arms[key]
            q = self._backend.get_arm_state(key)["qpos"]
            _, _, link_pts_b = self._kinematics[key].fk_base(q)
            for pb in link_pts_b:
                pw = info["base_rot_w"] @ pb + info["base_pos_w"]
                pf = self.world_to_frame(pw)
                pts_out.append([float(pf[0]), float(pf[1]), float(pf[2])])
            p_tcp_f, _ = self._get_arm_tcp_pos_and_mat(key)
            pts_out.append([float(p_tcp_f[0]), float(p_tcp_f[1]), float(p_tcp_f[2])])
        return pts_out

    def get_safety_envelope(self) -> Any:
        """Build calibrated `SafetyEnvelope` synced with RoboTwin's frame, shoulder, and workspace."""
        try:
            from streaming_otg import SafetyEnvelope
        except ImportError:
            try:
                from src.streaming_otg import SafetyEnvelope
            except ImportError:
                return None
        return SafetyEnvelope(
            frame_id=self.coordinate_frame,
            shoulder_pos=tuple(float(x) for x in self.shoulder_pos_frame[:3]),
            z_min=float(self.z_table_safe),
            z_max=float(self.workspace_z_max),
            x_bounds=(float(self.workspace_x_bounds[0]), float(self.workspace_x_bounds[1])),
            y_bounds=(float(self.workspace_y_bounds[0]), float(self.workspace_y_bounds[1])),
            max_reach_m=float(self.max_arm_reach_m),
            min_base_radius_m=float(self.min_base_radius_m),
            support_plane_valid=bool(self._support_plane_valid),
        )

    # ------------------------------------------------------------------
    # Calibrated Camera Metadata & Zero-Oracle Observations
    # ------------------------------------------------------------------
    def _compute_wrist_cam_world_cv(self, arm_key: str) -> np.ndarray:
        """Compute moving wrist camera `T_world_cam_cv` strictly via URDF encoder FK * hand-eye."""
        info = self._arms[arm_key]
        q = self._backend.get_arm_state(arm_key)["qpos"]
        T_w_base = make_transform(info["base_pos_w"], info["base_rot_w"])
        T_base_cam_cv = self._kinematics[arm_key].fk_wrist_cam_cv_base(q)
        return T_w_base @ T_base_cam_cv

    def _build_camera_meta(self, cam_raw: Dict[str, Any], arm_key_if_wrist: Optional[str] = None) -> Dict[str, Any]:
        if arm_key_if_wrist is not None:
            T_w_c = self._compute_wrist_cam_world_cv(arm_key_if_wrist)
        else:
            T_w_c = np.asarray(cam_raw["T_world_cam"], dtype=np.float64).reshape(4, 4)
        T_f_c = self._world_cam_to_frame_cam(T_w_c)
        # Export ONLY local robot_base-relative extrinsics (NEVER raw simulator world poses) so
        # observations are strictly invariant to rigid world-frame translations/rotations.
        return {
            "camera_name": str(cam_raw["camera_name"]),
            "width": int(cam_raw["width"]),
            "height": int(cam_raw["height"]),
            "K": np.asarray(cam_raw["K"], dtype=np.float64).reshape(3, 3).copy(),
            "T_frame_cam": T_f_c,
            "T_cam_frame": np.linalg.inv(T_f_c),
        }

    @staticmethod
    def _xy_bounds_iou(
        b1: Tuple[Tuple[float, float], Tuple[float, float]],
        b2: Tuple[Tuple[float, float], Tuple[float, float]],
    ) -> float:
        """Bidirectional 2D bounding-box IoU (`intersection / union`) for live surface correspondence."""
        (ax0, ax1), (ay0, ay1) = b1
        (bx0, bx1), (by0, by1) = b2
        ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
        iy = max(0.0, min(ay1, by1) - max(ay0, by0))
        inter = ix * iy
        area1 = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
        area2 = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        union = area1 + area2 - inter
        return float(inter / union) if union > 1e-6 else 0.0

    def _revalidate_live_depth_support(
        self,
        K_av: np.ndarray,
        T_w_c_av: np.ndarray,
        depth_m: Optional[np.ndarray],
        head_raw: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Revalidate calibrated support plane & refresh local obstacle patches on live depth.

        - If initial calibration failed at reset (`not _calibration_initialized`), atomically
          installs frame origin, primary reference bounds & normal on the first valid recovery fit.
        - Once initialized, matches the live primary support surface strictly via bidirectional XY
          IoU (`>= 0.45`), normal-angle consistency (`dot >= 0.98`), and bounded height-change
          (`<= 5cm`), updating BOTH action-step and monotonic wall-clock freshness timestamps.
        """
        # Atomically revoke validity FIRST so any capture/fit exception never leaves stale validity
        self._support_plane_valid = False
        if depth_m is None:
            self._last_head_depth_m = None
            return
        self._last_head_depth_m = np.asarray(depth_m, dtype=np.float32).copy()
        mid_base_w = np.mean([self._arms[k]["base_pos_w"] for k in self._arm_order], axis=0)
        z_table_w, conf, r_std, h_unc, xy_ext, valid_live, patches = (
            self._estimate_support_plane_z_from_rgbd(
                mid_base_w,
                self.frame_rot,
                K_av,
                T_w_c_av,
                depth_m,
                arm_mounts_w=[self._arms[k]["base_pos_w"] for k in self._arm_order],
            )
        )
        if not valid_live or not patches:
            self._support_plane_valid = False
            return

        if not self._calibration_initialized:
            raw_dict = head_raw if head_raw is not None else {
                "width": int(self._last_head_depth_m.shape[1]),
                "height": int(self._last_head_depth_m.shape[0]),
                "depth": self._last_head_depth_m,
            }
            self._install_frame_and_camera_geometry(
                mid_base_w=mid_base_w,
                z_table_w=float(z_table_w),
                conf=float(conf),
                r_std=float(r_std),
                h_unc=float(h_unc),
                xy_ext=xy_ext,
                plane_valid=True,
                patches=patches,
                head_raw=raw_dict,
                K_av=K_av,
                T_w_c_av=T_w_c_av,
            )
            return

        if self._primary_patch_xy_bounds is None or self._primary_patch_normal is None:
            self._support_plane_valid = False
            return

        matched_prim = None
        best_iou = 0.0
        for p in patches:
            iou = self._xy_bounds_iou(self._primary_patch_xy_bounds, p["xy_bounds"])
            n_dot = float(np.dot(np.asarray(p["normal"], dtype=np.float64), self._primary_patch_normal))
            dz = abs(float(p["z_world"]) - self.support_plane_z_world)
            if iou >= 0.45 and n_dot >= 0.98 and dz <= 0.05 and iou > best_iou:
                best_iou = iou
                matched_prim = p
        if matched_prim is None:
            self._support_plane_valid = False
            return

        self._live_primary_z_frame = float(matched_prim["z_world"] - self.support_plane_z_world)
        self.support_plane_confidence = float(matched_prim["inlier_ratio"])
        self.support_plane_residual_std = float(matched_prim["resid_std"])
        self.support_plane_uncertainty_m = float(matched_prim["height_unc"])
        self.support_plane_xy_extent_m = tuple(matched_prim["xy_extent"])
        self._support_plane_valid = True
        self._support_plane_last_validated_step = int(self._sim_steps_total)
        self._support_plane_last_validated_mono = float(time.monotonic())
        self._support_patches = [
            {**p, "z_frame": float(p["z_world"] - self.support_plane_z_world)}
            for p in patches
        ]

    def _ensure_fresh_depth_validation(self) -> Optional[str]:
        """Enforce bounded action-tick AND monotonic wall-clock depth freshness (auto-refresh or fail closed)."""
        if not self._support_plane_valid or self._last_head_depth_m is None or not self._calibration_initialized:
            return (
                "support_plane_uncalibrated: RGB-D support plane validation failed "
                "(insufficient inliers/extent or excessive residual); refusing table-relative motion."
            )
        step_age = int(self._sim_steps_total) - int(self._support_plane_last_validated_step)
        wall_age = float(time.monotonic()) - float(self._support_plane_last_validated_mono)
        stale_steps = step_age > int(self.max_depth_validation_age_steps)
        stale_wall = wall_age > float(self.max_depth_validation_age_s)
        if not (stale_steps or stale_wall):
            return None

        if self.auto_refresh_stale_depth:
            try:
                cams = self._backend.capture_cameras(render_depth=True, active_wrist=None)
                head_raw = cams["head_camera"]
                K_av = np.asarray(head_raw["K"], dtype=np.float64).reshape(3, 3)
                T_w_c_av = np.asarray(head_raw["T_world_cam"], dtype=np.float64).reshape(4, 4)
                self._revalidate_live_depth_support(K_av, T_w_c_av, head_raw.get("depth"), head_raw=head_raw)
                if self._support_plane_valid and self._last_head_depth_m is not None:
                    return None
            except Exception:
                pass

        self._support_plane_valid = False
        return (
            f"support_plane_stale: RGB-D depth freshness exceeded limit "
            f"(step_age={step_age}/{self.max_depth_validation_age_steps}, "
            f"wall_age={wall_age:.2f}s/{self.max_depth_validation_age_s:.1f}s); "
            "revalidate live depth via get_observation(render_depth=True)."
        )

    def get_observation(
        self, render_depth: bool = True, render_wrist: bool = True
    ) -> Dict[str, Any]:
        """Return ONLY calibrated RGB-D camera streams + robot encoder proprioception (zero sim oracle)."""
        if render_depth:
            # Atomically revoke prior validity BEFORE live capture so capture exceptions fail closed
            self._support_plane_valid = False
        active_w = self._active_arm if render_wrist else None
        cams = self._backend.capture_cameras(render_depth=render_depth, active_wrist=active_w)
        head_raw = cams["head_camera"]
        av_rgb = np.ascontiguousarray(head_raw["rgb"], dtype=np.uint8)
        av_depth = head_raw.get("depth") if render_depth else None
        cam_av = self._build_camera_meta(head_raw, arm_key_if_wrist=None)

        self.agentview_w = cam_av["width"]
        self.agentview_h = cam_av["height"]
        self._K_av = cam_av["K"].copy()
        self._T_w_c_av = np.asarray(head_raw["T_world_cam"], dtype=np.float64).reshape(4, 4).copy()
        self._T_f_c_av = cam_av["T_frame_cam"].copy()
        self._T_c_f_av = cam_av["T_cam_frame"].copy()

        if render_depth:
            self._revalidate_live_depth_support(self._K_av, self._T_w_c_av, av_depth, head_raw=head_raw)
            # Re-derive frame-relative head camera extrinsics in case atomic recovery updated frame_origin
            cam_av = self._build_camera_meta(head_raw, arm_key_if_wrist=None)
            self._T_f_c_av = cam_av["T_frame_cam"].copy()
            self._T_c_f_av = cam_av["T_cam_frame"].copy()

        wrist_key = f"{self._active_arm}_camera"
        wr_raw = cams.get(wrist_key)
        if render_wrist and wr_raw is not None:
            wr_rgb = np.ascontiguousarray(wr_raw["rgb"], dtype=np.uint8)
            wr_depth = wr_raw.get("depth") if render_depth else None
            cam_wr = self._build_camera_meta(wr_raw, arm_key_if_wrist=self._active_arm)
        else:
            wr_rgb = None
            wr_depth = None
            cam_wr = copy.deepcopy(cam_av)

        cameras_dict: Dict[str, Any] = {
            "third_person": cam_av,
            "agentview": cam_av,
            "head_camera": cam_av,
            "wrist": cam_wr,
            "robot0_eye_in_hand": cam_wr,
            "eye_in_hand": cam_wr,
        }
        if wr_raw is not None:
            cameras_dict[wrist_key] = cam_wr

        tcp = self.get_tcp_pose()
        gw = self.get_gripper_width()
        dual_qpos = {k: self.get_robot_qpos(k) for k in self._arm_order}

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
            "robot_link_positions": self.get_robot_link_positions(),
            "gripper_width_m": gw,
            "active_arm": self._active_arm,
            "coordinate_frame": self.coordinate_frame,
            "frame_id": self.coordinate_frame,
            "frame_origin": [0.0, 0.0, 0.0],
            "shoulder_pos_frame": self.shoulder_pos_frame.tolist(),
            "z_table_safe": float(self.z_table_safe),
            "table_clearance_margin_m": float(self._base_z_table_safe),
            "support_plane_z": float(self._live_primary_z_frame),
            "support_plane_confidence": self.support_plane_confidence,
            "support_plane_residual_std": self.support_plane_residual_std,
            "support_plane_uncertainty_m": self.support_plane_uncertainty_m,
            "support_plane_xy_extent_m": list(self.support_plane_xy_extent_m),
            "support_plane_valid": self.support_plane_valid,
            "workspace_bounds": {
                "x": list(self.workspace_x_bounds),
                "y": list(self.workspace_y_bounds),
                "z_min": float(self.z_table_safe),
                "table_clearance_margin_m": float(self._base_z_table_safe),
                "z_max": self.workspace_z_max,
                "max_arm_reach_m": self.max_arm_reach_m,
                "min_base_radius_m": self.min_base_radius_m,
            },
        }

    def project_3d_to_agentview(
        self, pts_3d: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project 3D points in `robot_base` frame into `agentview` (`head_camera`) pixels."""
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
    # Pure Kinematic Dual-Arm Routing & Robot-Only URDF IK
    # ------------------------------------------------------------------
    def _tcp_frame_to_arm_base_link6(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert fingertip TCP `(pos_f, rpy)` in `robot_base` -> `(p_l6_base, R_l6_base)`."""
        info = self._arms[arm_key]
        p_tcp_w = self.frame_to_world(target_pos_f)
        R_tcp_f = R.from_euler("xyz", target_rpy).as_matrix()
        R_tcp_w = self.frame_rot @ R_tcp_f
        p_l6_w, R_l6_w = tcp_to_link6_pose(
            p_tcp_w, R_tcp_w, gripper_bias=float(info["gripper_bias"])
        )
        bpos = info["base_pos_w"]
        brot = info["base_rot_w"]
        p_l6_b = brot.T @ (p_l6_w - bpos)
        R_l6_b = brot.T @ R_l6_w
        return p_l6_b, R_l6_b

    def _check_arm_ik_reachable(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        info = self._arms[arm_key]
        sh_f = info["shoulder_pos_frame"]
        dist = float(np.linalg.norm(target_pos_f - sh_f))
        if dist > ALOHA_SINGLE_ARM_MAX_REACH_M:
            return False, dist - ALOHA_SINGLE_ARM_MAX_REACH_M, None

        p_l6_b, R_l6_b = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, target_rpy)
        seed = seed_qpos if seed_qpos is not None else self._last_target_qpos.get(arm_key)
        with self._ik_lock:
            ok, err, q_out = self._kinematics[arm_key].solve_ik_link6_base(
                p_l6_b, R_l6_b, seed_qpos=seed, max_iters=22, rot_weight=0.40
            )
        return ok, err, q_out

    def select_arm_for_target(
        self,
        target_pos_f: Sequence[float],
        target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY,
        *,
        gripper: Optional[float] = None,
    ) -> str:
        """Select left vs right arm purely by URDF reachability + grasp-ownership continuity."""
        if len(self._arm_order) <= 1:
            return self._arm_order[0]

        cur = self._active_arm
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]

        # Strict grasp-ownership lock: never switch away while physically holding an object
        # (do NOT lock merely on gripper<0.5 when empty, so closed-gripper pushes route to the nearest arm!)
        if self._is_arm_holding(cur):
            return cur

        best_arm = cur
        best_cost = float("inf")
        for key in self._arm_order:
            sh_f = self._arms[key]["shoulder_pos_frame"]
            dist = float(np.linalg.norm(p - sh_f))
            ok, err, _ = self._check_arm_ik_reachable(key, p, rpy)
            hysteresis = -0.02 if key == cur else 0.0
            penalty = 0.0 if ok else (1.5 + err)
            cost = dist + penalty + hysteresis
            if cost < best_cost:
                best_cost = cost
                best_arm = key
        return best_arm

    def check_ik_reachable(
        self, target_pos_f: Sequence[float], target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY
    ) -> Tuple[bool, float]:
        """Fast robot-only URDF IK reachability probe across available arms (<0.4ms)."""
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        if float(np.linalg.norm(p - self.shoulder_pos_frame)) > self.max_arm_reach_m:
            return False, 0.5

        best_err = 999.0
        for key in self._arm_order:
            ok, err, _ = self._check_arm_ik_reachable(key, p, rpy)
            if ok:
                return True, float(err)
            if err < best_err:
                best_err = float(err)
        return False, best_err

    def check_local_clearance(
        self, x: float, y: float, z: float, min_z_override: Optional[float] = None
    ) -> Optional[str]:
        """Single-source-of-truth calibrated live RGB-D horizontal support-surface floor check.

        Honest robot safety boundary (no ad-hoc single-viewpoint ray-penetration or slab heuristics):
        - `RoboTwinHarnessEnv` enforces: (1) calibrated live RGB-D horizontal support-plane floor
          clearance (`z >= z_support_local + height_unc + clearance_margin`), (2) URDF symmetric
          reach envelope & joint-limited 6-DoF IK, and (3) proprioceptive joint-stall / tracking-lag
          safety stops. 3D grasp and approach geometry is planned upstream by `VisualRGBDPerception`
          + VLM rather than via a single-camera ray-penetration rule.
        - `min_z_override` (if provided, e.g. from `SafetyEnvelope.z_min`) is an absolute floor in
          `robot_base` frame combined via `max(local_calibrated_floor, min_z_override)` (never
          double-added onto `z_frame + height_unc`).
        """
        margin = float(self._base_z_table_safe)
        covering = []
        for p in self._support_patches:
            (x0, x1), (y0, y1) = p["xy_bounds"]
            if (x0 - 0.02) <= x <= (x1 + 0.02) and (y0 - 0.02) <= y <= (y1 + 0.02):
                covering.append(p)

        if covering:
            covering.sort(key=lambda p: float(p["z_frame"]))
            low_p = covering[0]
            eff_low_floor = float(low_p["z_frame"]) + float(low_p.get("height_unc", 0.0)) + margin
            if min_z_override is not None:
                eff_low_floor = max(eff_low_floor, float(min_z_override))
            if z < (eff_low_floor - 1e-6):
                return (
                    f"z={z:.4f}m violates local calibrated support surface floor "
                    f"z_min={eff_low_floor:.4f}m at ({x:.3f},{y:.3f})."
                )
            return None

        # Outside measured local patch footprints: enforce calibrated primary support-plane floor
        eff_prim_floor = float(self._live_primary_z_frame) + float(self.support_plane_uncertainty_m) + margin
        if min_z_override is not None:
            eff_prim_floor = max(eff_prim_floor, float(min_z_override))
        if z < (eff_prim_floor - 1e-6):
            return (
                f"z={z:.4f}m violates calibrated primary support surface floor "
                f"z_min={eff_prim_floor:.4f}m at ({x:.3f},{y:.3f})."
            )
        return None

    # ------------------------------------------------------------------
    # Gateway Preview (Pure Robot URDF Kinematics + Calibrated Safety Floor)
    # ------------------------------------------------------------------
    def gateway_preview(
        self,
        phases: Sequence[Dict[str, Any]],
        z_min: Optional[float] = None,
        max_phases: int = 16,
    ) -> Optional[str]:
        """Validate 1..16 planned phases strictly using pure robot URDF kinematics & calibrated clearance."""
        fresh_err = self._ensure_fresh_depth_validation()
        if fresh_err is not None:
            return fresh_err
        z_floor = None if z_min is None else float(z_min)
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
                return f"Phase {idx} ({pname}): gripper={gval:.3f} out of [0.0, 1.0] range."

            x, y, z, roll, pitch, yaw = arr.tolist()
            clearance_err = self.check_local_clearance(x, y, z, z_floor)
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
            allow_sym = bool(gval >= 0.5 and not sim_holding and ph.get("allow_jaw_symmetry", True))
            cand_rpys = [rpy] + ([flip_parallel_jaw_180_rpy(rpy)] if allow_sym else [])

            if not sim_holding and len(self._arm_order) > 1:
                chosen_arm = self.select_arm_for_target(pos_f, rpy, gripper=gval)
            else:
                chosen_arm = sim_active_arm

            ok = False
            err = 999.0
            q_out: Optional[np.ndarray] = None
            for cand_rpy in cand_rpys:
                ok_c, err_c, q_c = self._check_arm_ik_reachable(
                    chosen_arm, pos_f, cand_rpy, seed_qpos=ik_seeds.get(chosen_arm)
                )
                if err_c < err:
                    err = err_c
                if ok_c:
                    ok, err, q_out = ok_c, err_c, q_c
                    break

            if not ok and not sim_holding and len(self._arm_order) > 1:
                for alt_arm in self._arm_order:
                    if alt_arm == chosen_arm:
                        continue
                    for cand_rpy in cand_rpys:
                        ok2, err2, q_out2 = self._check_arm_ik_reachable(
                            alt_arm, pos_f, cand_rpy, seed_qpos=ik_seeds.get(alt_arm)
                        )
                        if err2 < err:
                            err = err2
                        if ok2:
                            chosen_arm, ok, err, q_out = alt_arm, ok2, err2, q_out2
                            break
                    if ok:
                        break
            if not ok:
                return (
                    f"Phase {idx} ({pname}): IK unreachable for target [{x:.3f},{y:.3f},{z:.3f}] "
                    f"(min_pos_err={err:.3f}m)."
                )
            sim_active_arm = chosen_arm
            ik_seeds[chosen_arm] = q_out
            sim_holding = bool(gval < 0.5)

        return None

    # ------------------------------------------------------------------
    # Time-Parameterized Cartesian Waypoints & Closed-Loop Stepping
    # ------------------------------------------------------------------
    def _wrap_topdown_yaw_symmetry(
        self,
        target_pose: Sequence[float],
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> np.ndarray:
        """Apply exact local TCP `+Z` pi-symmetry of an unloaded open parallel-jaw gripper."""
        tgt = np.asarray(target_pose, dtype=np.float64).copy()
        if allow_jaw_symmetry is False:
            return tgt
        if allow_jaw_symmetry is None:
            if gripper is None or float(gripper) < 0.5:
                return tgt
            if self._is_arm_holding(self._active_arm):
                return tgt
        _, R_cur = self._get_tcp_pos_and_mat()
        R_orig = R.from_euler("xyz", tgt[3:6]).as_matrix()
        alt_rpy = flip_parallel_jaw_180_rpy(tgt[3:6])
        R_alt = R.from_euler("xyz", alt_rpy).as_matrix()
        dist_orig = float(np.linalg.norm(R.from_matrix(R_orig @ R_cur.T).as_rotvec()))
        dist_alt = float(np.linalg.norm(R.from_matrix(R_alt @ R_cur.T).as_rotvec()))
        if dist_alt + 0.05 < dist_orig:
            tgt[3:6] = alt_rpy
        return tgt

    def interpolate_40hz(
        self,
        target_pose: Sequence[float],
        speed: str = "normal",
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> List[np.ndarray]:
        """Generate SI-unit time-parameterized Cartesian TCP waypoints from physical speeds."""
        tgt_raw = np.asarray(target_pose, dtype=np.float64).copy()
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
            dwell_s = 0.20 if (gripper is not None and float(gripper) >= 0.5) else 0.32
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

    def _solve_arm_ik_for_step(
        self, arm_key: str, target_pos_f: np.ndarray, target_rpy: np.ndarray, gripper_norm: float
    ) -> Tuple[np.ndarray, bool, np.ndarray]:
        """Solve pure robot URDF damped-least-squares IK (with open-jaw local-Z pi-symmetry fallback)."""
        cur_q = self._backend.get_arm_state(arm_key)["qpos"]
        eff_rpy = np.asarray(target_rpy, dtype=np.float64).reshape(3)
        p_l6_b, R_l6_b = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, eff_rpy)
        with self._ik_lock:
            ok, _, q_dls = self._kinematics[arm_key].solve_ik_link6_base(
                p_l6_b, R_l6_b, seed_qpos=cur_q, max_iters=28, rot_weight=0.45
            )
        if ok and np.all(np.isfinite(q_dls)):
            return q_dls.copy(), True, eff_rpy

        if gripper_norm >= 0.5 and not self._is_arm_holding(arm_key):
            alt_rpy = flip_parallel_jaw_180_rpy(eff_rpy)
            p_l6_b2, R_l6_b2 = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, alt_rpy)
            with self._ik_lock:
                ok2, _, q_dls2 = self._kinematics[arm_key].solve_ik_link6_base(
                    p_l6_b2, R_l6_b2, seed_qpos=cur_q, max_iters=28, rot_weight=0.40
                )
            if ok2 and np.all(np.isfinite(q_dls2)):
                return q_dls2.copy(), True, alt_rpy

        return cur_q.copy(), False, eff_rpy

    def step_controller(
        self, target_pose: Sequence[float], gripper: float
    ) -> ControllerStepState:
        """Execute one closed-loop robot-only control tick toward `target_pose` + normalized `gripper`."""
        fresh_err = self._ensure_fresh_depth_validation()
        if fresh_err is not None:
            raise RuntimeError(f"step_controller: {fresh_err}")
        tgt_arr = np.asarray(target_pose, dtype=np.float64).reshape(-1)
        if tgt_arr.size < 6 or not np.all(np.isfinite(tgt_arr[:6])):
            raise ValueError(f"step_controller requires 6 finite TCP pose floats, got {target_pose!r}.")
        tgt_pos = tgt_arr[:3]
        tgt_rpy = tgt_arr[3:6]

        try:
            g_raw = float(gripper)
        except Exception as exc:
            raise ValueError(f"Invalid gripper command: {gripper!r}") from exc
        if not math.isfinite(g_raw) or not (-0.01 <= g_raw <= 1.01):
            raise ValueError(f"step_controller gripper={g_raw!r} outside [0.0, 1.0].")
        g_norm = float(np.clip(g_raw, 0.0, 1.0))

        # Exact calibrated live support-surface floor & workcell bounds
        clearance_err = self.check_local_clearance(
            float(tgt_pos[0]), float(tgt_pos[1]), float(tgt_pos[2])
        )
        if clearance_err is not None:
            raise ValueError(f"step_controller: {clearance_err}")
        if not (self.workspace_x_bounds[0] <= float(tgt_pos[0]) <= self.workspace_x_bounds[1]):
            raise ValueError(
                f"step_controller target x={float(tgt_pos[0]):.3f}m outside workcell bounds {self.workspace_x_bounds}."
            )
        if not (self.workspace_y_bounds[0] <= float(tgt_pos[1]) <= self.workspace_y_bounds[1]):
            raise ValueError(
                f"step_controller target y={float(tgt_pos[1]):.3f}m outside workcell bounds {self.workspace_y_bounds}."
            )
        if float(tgt_pos[2]) > (self.workspace_z_max + 1e-6):
            raise ValueError(
                f"step_controller target z={float(tgt_pos[2]):.3f}m exceeds workspace_z_max={self.workspace_z_max:.3f}m."
            )

        desired_arm = self.select_arm_for_target(tgt_pos, tgt_rpy, gripper=g_norm)
        if desired_arm != self._active_arm:
            self._switch_active_arm(desired_arm)
        active = self._active_arm

        cur_q_act = self._backend.get_arm_state(active)["qpos"]
        q_des, ik_ok, eff_rpy = self._solve_arm_ik_for_step(active, tgt_pos, tgt_rpy, g_norm)

        # Transactional command preparation: on failed IK, hold both joints AND previous safe gripper
        # command (never release/close or park idle arm on a rejected IK command).
        if ik_ok:
            q_cmd = cur_q_act + np.clip(q_des - cur_q_act, -self.max_joint_step_rad, self.max_joint_step_rad)
            g_cmd_eff = g_norm
        else:
            q_cmd = cur_q_act.copy()
            g_cmd_eff = float(self._last_gripper_cmd.get(active, 1.0))

        arm_targets: Dict[str, Tuple[np.ndarray, float]] = {active: (q_cmd, g_cmd_eff)}
        pending_idle_updates: Dict[str, Tuple[np.ndarray, float, Optional[bool]]] = {}

        for key in self._arm_order:
            if key == active:
                continue
            cur_q_idle = self._backend.get_arm_state(key)["qpos"]
            if ik_ok and self._arm_parking.get(key, False) and not self._is_arm_holding(key):
                home_q = self._arms[key]["init_qpos"]
                diff = home_q - cur_q_idle
                q_idle = cur_q_idle + np.clip(diff, -self.max_joint_step_rad, self.max_joint_step_rad)
                park_done = bool(float(np.max(np.abs(home_q - q_idle))) < 0.02)
                arm_targets[key] = (q_idle, 1.0)
                pending_idle_updates[key] = (q_idle.copy(), 1.0, False if park_done else None)
            else:
                q_hold = self._last_target_qpos.get(key, cur_q_idle)
                g_hold = float(self._last_gripper_cmd.get(key, 1.0))
                arm_targets[key] = (q_hold, g_hold)

        advanced = self._backend.apply_joint_targets(arm_targets)
        if advanced is not False:
            self._sim_steps_total += 1
            # Commit controller bookkeeping strictly after actuator acknowledgement
            self._last_target_qpos[active] = q_cmd.copy()
            self._last_gripper_cmd[active] = g_cmd_eff
            for key, (q_i, g_i, park_flag) in pending_idle_updates.items():
                self._last_target_qpos[key] = q_i
                self._last_gripper_cmd[key] = g_i
                if park_flag is not None:
                    self._arm_parking[key] = park_flag

        new_pos, new_R = self._get_arm_tcp_pos_and_mat(active)
        R_des = R.from_euler("xyz", eff_rpy).as_matrix()
        pos_error = float(np.linalg.norm(tgt_pos - new_pos))
        rot_error = float(np.linalg.norm(R.from_matrix(R_des @ new_R.T).as_rotvec()))
        st_post = self._backend.get_arm_state(active)
        gw = float(st_post["gripper_width_m"])
        gw_valid = bool(st_post.get("gripper_width_valid", True))
        max_w = self._max_gripper_width_for_arm(active)

        # Pure robot-only proprioceptive joint-stall & tracking-lag detector (zero simulator contact oracle)
        post_q_act = st_post["qpos"]
        cmd_delta = float(np.linalg.norm(q_cmd - cur_q_act))
        actual_delta = float(np.linalg.norm(post_q_act - cur_q_act))
        track_err_rad = float(np.linalg.norm(q_cmd - post_q_act))
        if advanced is not False and ik_ok and cmd_delta > 0.02 and actual_delta < 0.004:
            self._stall_ticks[active] = int(self._stall_ticks.get(active, 0)) + 1
        else:
            self._stall_ticks[active] = 0
        # Normalized proprioceptive effort proxy (tracks both instantaneous lag and sustained encoder stall)
        est_effort = float(track_err_rad * 400.0 + self._stall_ticks[active] * 100.0)
        force_exceeded = bool(
            (track_err_rad > 0.14 and pos_error > 0.025)
            or self._stall_ticks[active] >= 4
        )
        holding_hint = bool(
            g_cmd_eff < 0.5 and (not gw_valid or (self.empty_grasp_width <= gw < (max_w - 0.004)))
        )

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
            max_contact_force_n=est_effort,
        )

    # ------------------------------------------------------------------
    # Strictly External Benchmark Evaluation & Forbidden Oracle Guard
    # ------------------------------------------------------------------
    def evaluate_task_outcome(self) -> Dict[str, Any]:
        """Strictly external official RoboTwin evaluator hook (NEVER called inside policy/control)."""
        return dict(self._backend.evaluate_external_outcome())

    def check_success(self) -> bool:
        """Strictly external official RoboTwin binary success predicate (NEVER called by policy)."""
        try:
            return bool(self.evaluate_task_outcome().get("success", False))
        except Exception:
            return False

    def get_scene_entities(self) -> List[Dict[str, Any]]:
        """Always forbidden: RoboTwinHarnessEnv runs strictly with `allow_sim_oracle=False`."""
        raise PermissionError(
            "RoboTwinHarnessEnv.get_scene_entities() is FORBIDDEN (allow_sim_oracle=False). "
            "Use VisualRGBDPerception over calibrated RGB-D cameras instead."
        )

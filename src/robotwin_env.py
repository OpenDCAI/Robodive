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
Z_TABLE_SAFE = 0.014
EMPTY_GRASP_WIDTH = 0.0015

# ALOHA-AgileX ARX-5 calibrated robot hardware parameters (from arx5_description_isaac.urdf & link7.STL):
# `fl_joint7` origin x = 0.08457m + `link7.STL` max_x = 0.07100m -> physical fingertip end at 0.15557m;
# geometric midpoint of the 27mm rubber parallel-jaw finger pad sits 13.57mm back from tip at 0.142m
# along +X_link6 (so at live calibrated z_tcp ~ 0.015m, physical fingertip bottom clears tabletop by
# +1.43mm while cleanly pinching thin flat objects, engaging top-button clicks, and maximizing ARX-5 reach).
DEFAULT_ALOHA_GRIPPER_BIAS_M = 0.142
DEFAULT_ALOHA_GRIPPER_SCALE = (-0.01, 0.045)
DEFAULT_ALOHA_MAX_GRIPPER_WIDTH_M = 0.090  # 2 * 0.045m symmetric parallel-jaw opening


def expected_unloaded_gripper_width_m(
    g_cmd: float,
    gripper_scale: Tuple[float, float] = DEFAULT_ALOHA_GRIPPER_SCALE,
    max_width_m: Optional[float] = None,
) -> float:
    """Single-source-of-truth affine parallel-jaw opening width in meters for unobstructed command `g_cmd`.

    Exact inverse of ALOHA-AgileX encoder feedback `(lo, hi)` scaling:
    `width = 2 * max(0, lo + clip(g_cmd, 0, 1) * (hi - lo))` clamped to `[0, max_w]`.
    """
    lo, hi = float(gripper_scale[0]), float(gripper_scale[1])
    g_c = float(np.clip(float(g_cmd), 0.0, 1.0))
    max_w = max(0.04, 2.0 * max(0.0, hi)) if max_width_m is None else float(max_width_m)
    raw_w = 2.0 * max(0.0, lo + g_c * (hi - lo))
    return float(np.clip(raw_w, 0.0, max_w))
DEFAULT_CONTROL_DT_S = 0.04  # 25 Hz policy control rate (10 * 1/250s PhysX substeps)
DEFAULT_PHYSICS_SUBSTEPS = 10
DEFAULT_MAX_JOINT_STEP_RAD = 0.28  # ~7.0 rad/s at 25 Hz (within physical ARX-5 motor limits)
# Bounded 6-DoF ARX-5 TCP-centered radial wrist-pitch relief (relieves L1+L2=0.517m reach saturation
# near midline while keeping held payloads strictly upright <= 14 deg < 0.25 rad; exact 0 deg tried first!).
UNLOADED_RADIAL_TILT_DEGS: Tuple[float, ...] = (5.0, 12.0, 22.0, 35.0, 48.0)
LOADED_RADIAL_TILT_DEGS: Tuple[float, ...] = (5.0, 10.0, 14.0)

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
    advanced: bool = True
    ik_ok: bool = True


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
    """Convert 3x3 rotation matrix to canonical scipy `'xyz'` Euler matching Skydive-RUA (`roll ~ +pi`).

    Handles `|pitch| ~ pi/2` gimbal lock analytically (`roll = 0.0, yaw = atan2(-R[0,1], R[1,1])`)
    without `scipy` gimbal-lock warnings or discontinuous `(roll, yaw)` flips on horizontal approaches.
    """
    Rm = np.asarray(rot_mat, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(Rm)):
        raise RuntimeError("non_finite_joint_encoder_state: non-finite rotation matrix in rot_to_euler_xyz_canonical.")
    sin_p = float(np.clip(-Rm[2, 0], -1.0, 1.0))
    pitch = math.asin(sin_p)
    if abs(abs(pitch) - 0.5 * math.pi) < 0.02:
        yaw = math.atan2(-float(Rm[0, 1]), float(Rm[1, 1]))
        return np.array([0.0, pitch, yaw], dtype=np.float64)
    euler = R.from_matrix(Rm).as_euler("xyz")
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


def apply_local_rot_offset_rpy(
    target_rpy: Sequence[float], rot_offset: Optional[np.ndarray]
) -> np.ndarray:
    """Compose requested TCP orientation with latched local SO(3) grasp offset (`R_eff = R_des @ R_off`)."""
    arr = np.asarray(target_rpy, dtype=np.float64).reshape(3)
    if rot_offset is None:
        return arr
    R_eff = R.from_euler("xyz", arr).as_matrix() @ np.asarray(rot_offset, dtype=np.float64).reshape(3, 3)
    return rot_to_euler_xyz_canonical(R_eff)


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


def _rotmat_to_rotvec_fast(M: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy SO(3) matrix logarithm (~20x faster than scipy Rotation inside IK loops)."""
    tr = float(M[0, 0] + M[1, 1] + M[2, 2])
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_th)
    wx = float(M[2, 1] - M[1, 2])
    wy = float(M[0, 2] - M[2, 0])
    wz = float(M[1, 0] - M[0, 1])
    if theta < 1e-6:
        return np.array([0.5 * wx, 0.5 * wy, 0.5 * wz], dtype=np.float64)
    if theta > math.pi - 1e-4:
        return R.from_matrix(M).as_rotvec()
    scale = 0.5 * theta / math.sin(theta)
    return np.array([scale * wx, scale * wy, scale * wz], dtype=np.float64)


def _require_positive_step_lim(raw_val: Any, context: str = "step_lim") -> int:
    """Strictly require a positive integer official RoboTwin `step_lim > 0` (zero fallback!)."""
    if raw_val is None or isinstance(raw_val, bool):
        raise ValueError(f"Missing or invalid official RoboTwin {context}: {raw_val!r}")
    if isinstance(raw_val, (int, np.integer)):
        iv = int(raw_val)
    elif isinstance(raw_val, float) and math.isfinite(raw_val) and raw_val.is_integer():
        iv = int(raw_val)
    else:
        raise ValueError(f"Non-integer official RoboTwin {context}: {raw_val!r}")
    if iv <= 0:
        raise ValueError(f"Official RoboTwin {context} must be > 0, got {iv}")
    return iv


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
        self._fixed_p: List[np.ndarray] = []
        self._fixed_R: List[np.ndarray] = []
        self._axes: List[np.ndarray] = []
        self._axis_idx: List[int] = []
        self.qmin = np.array([j[3] for j in self._JOINTS], dtype=np.float64)
        self.qmax = np.array([j[4] for j in self._JOINTS], dtype=np.float64)
        for xyz, rpy, axis, _, _ in self._JOINTS:
            Tm = urdf_origin_to_mat(xyz, rpy)
            self._fixed_T.append(Tm)
            self._fixed_p.append(Tm[:3, 3].copy())
            self._fixed_R.append(Tm[:3, :3].copy())
            ax = np.asarray(axis, dtype=np.float64)
            ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
            self._axes.append(ax)
            # Detect cardinal axis (0=X, 1=Y, 2=Z) for fast inline rotation
            if abs(ax[0] - 1.0) < 1e-9:
                self._axis_idx.append(0)
            elif abs(ax[1] - 1.0) < 1e-9:
                self._axis_idx.append(1)
            elif abs(ax[2] - 1.0) < 1e-9:
                self._axis_idx.append(2)
            else:
                self._axis_idx.append(-1)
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

    @staticmethod
    def _post_rot_cardinal(R_in: np.ndarray, axis_idx: int, angle: float) -> np.ndarray:
        """Fast right-multiplication `R_in @ Rot(cardinal_axis, angle)` without building 3x3 matrix."""
        c = math.cos(angle)
        s = math.sin(angle)
        R_out = R_in.copy()
        if axis_idx == 2:  # Z: cols 0, 1
            c0 = R_in[:, 0]
            c1 = R_in[:, 1]
            R_out[:, 0] = c * c0 + s * c1
            R_out[:, 1] = -s * c0 + c * c1
        elif axis_idx == 1:  # Y: cols 0, 2
            c0 = R_in[:, 0]
            c2 = R_in[:, 2]
            R_out[:, 0] = c * c0 - s * c2
            R_out[:, 2] = s * c0 + c * c2
        else:  # X: cols 1, 2
            c1 = R_in[:, 1]
            c2 = R_in[:, 2]
            R_out[:, 1] = c * c1 + s * c2
            R_out[:, 2] = -s * c1 + c * c2
        return R_out

    def fk_base(self, qpos: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """Compute `(p_link6, R_link6, link_positions_in_arm_base)` for 6 arm joint angles."""
        q = np.asarray(qpos, dtype=np.float64).reshape(-1)[:6]
        if q.size < 6 or not np.all(np.isfinite(q)):
            raise RuntimeError(f"non_finite_joint_encoder_state: invalid qpos in fk_base ({q!r}).")
        p = np.zeros(3, dtype=np.float64)
        Rm = np.eye(3, dtype=np.float64)
        link_pts: List[np.ndarray] = [p.copy()]
        for i in range(6):
            p = p + Rm @ self._fixed_p[i]
            Rm = Rm @ self._fixed_R[i]
            aidx = self._axis_idx[i]
            if aidx >= 0:
                Rm = self._post_rot_cardinal(Rm, aidx, float(q[i]))
            else:
                Rm = Rm @ self._rot_axis(self._axes[i], float(q[i]))
            link_pts.append(p.copy())
        return p, Rm, link_pts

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
        if q.size < 6 or not np.all(np.isfinite(q)):
            raise RuntimeError(f"non_finite_joint_encoder_state: invalid qpos in jacobian_link6_base ({q!r}).")
        p = np.zeros(3, dtype=np.float64)
        Rm = np.eye(3, dtype=np.float64)
        jpos = np.empty((6, 3), dtype=np.float64)
        jaxis = np.empty((6, 3), dtype=np.float64)
        for i in range(6):
            p = p + Rm @ self._fixed_p[i]
            Rm = Rm @ self._fixed_R[i]
            jpos[i] = p
            aidx = self._axis_idx[i]
            if aidx >= 0:
                jaxis[i] = Rm[:, aidx]
                Rm = self._post_rot_cardinal(Rm, aidx, float(q[i]))
            else:
                jaxis[i] = Rm @ self._axes[i]
                Rm = Rm @ self._rot_axis(self._axes[i], float(q[i]))
        J = np.empty((6, 6), dtype=np.float64)
        dp_all = p[None, :] - jpos
        J[:3, :] = np.cross(jaxis, dp_all).T
        J[3:, :] = jaxis.T
        return p, Rm, J

    def solve_ik_link6_base(
        self,
        target_p_l6: np.ndarray,
        target_R_l6: np.ndarray,
        seed_qpos: Optional[Sequence[float]] = None,
        max_iters: int = 28,
        rot_weight: float = 0.45,
        pos_tol: float = 0.0012,
        rot_tol: float = 0.018,
    ) -> Tuple[bool, float, np.ndarray]:
        """Fast multi-seed damped-least-squares URDF IK in `{fl,fr}_base_link` frame."""
        tgt_p = np.asarray(target_p_l6, dtype=np.float64).reshape(3)
        tgt_R = np.asarray(target_R_l6, dtype=np.float64).reshape(3, 3)

        # Analytic base azimuth & wrist-roll seeds (true atan2(y, x), no forward-only clamp)
        yaw_hint = float(np.clip(math.atan2(float(tgt_p[1]), float(tgt_p[0])), -2.6, 2.6))
        R_ref = np.array(
            [
                [0.0, 0.0, math.cos(yaw_hint)],
                [0.0, 1.0, math.sin(yaw_hint)],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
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
        lam2_far = 0.035 * 0.035
        lam2_near = 0.012 * 0.012
        eye6 = np.eye(6, dtype=np.float64)
        err_vec = np.empty(6, dtype=np.float64)
        accept_pos = max(pos_tol * 6.0, 0.012)
        accept_rot = max(rot_tol * 6.0, 0.22)

        for q0 in seeds:
            q = np.clip(q0.copy(), self.qmin, self.qmax)
            pos_err = 999.0
            rot_err = 999.0
            for _ in range(max_iters):
                cur_p, cur_R, J = self.jacobian_link6_base(q)
                dp = tgt_p - cur_p
                drot = _rotmat_to_rotvec_fast(tgt_R @ cur_R.T)
                pos_err = float(math.sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]))
                rot_err = float(math.sqrt(drot[0] * drot[0] + drot[1] * drot[1] + drot[2] * drot[2]))
                if pos_err < pos_tol and rot_err < rot_tol:
                    return True, pos_err, q
                err_vec[:3] = dp
                err_vec[3:] = rot_weight * drot
                lam2 = lam2_near if pos_err < 0.025 else lam2_far
                A = J @ J.T + lam2 * eye6
                dq = J.T @ np.linalg.solve(A, err_vec)
                dq = np.clip(dq, -0.40, 0.40)
                q = np.clip(q + dq, self.qmin, self.qmax)
            cur_p, cur_R, _ = self.jacobian_link6_base(q)
            dp = tgt_p - cur_p
            drot = _rotmat_to_rotvec_fast(tgt_R @ cur_R.T)
            pos_err = float(math.sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]))
            rot_err = float(math.sqrt(drot[0] * drot[0] + drot[1] * drot[1] + drot[2] * drot[2]))
            ok = bool(pos_err < accept_pos and rot_err < accept_rot)
            if ok and pos_err < 0.003:
                return True, pos_err, q
            if ok and (not best_ok or pos_err < best_err):
                best_ok = True
                best_err = pos_err
                best_q = q.copy()
            elif (not best_ok) and pos_err < best_err:
                best_err = pos_err
                best_q = q.copy()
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


def _clean_instruction_text(raw: Any) -> str:
    """Clean official RoboTwin instruction text while preserving exact words and rejecting placeholders."""
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    if "{" in text or "}" in text:
        raise ValueError(f"Unresolved template placeholder in official instruction: {text!r}")
    cleaned = re.sub(r"[<>]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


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
    cleaned = _clean_instruction_text(raw)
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
        self._step_faulted: bool = False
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
        self._step_faulted = True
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
        # Preserve any episode-specific instruction installed by setup_demo(seed=...) (#600 B2);
        # only fall back to the official task full_description when get_instruction() is empty/None.
        existing_raw = None
        if callable(getattr(self._task, "get_instruction", None)):
            existing_raw = self._task.get_instruction()
        elif hasattr(self._task, "instruction"):
            existing_raw = getattr(self._task, "instruction", None)
        existing_clean = _clean_instruction_text(existing_raw) if existing_raw else ""
        if existing_clean:
            active_instruction = existing_clean
            instruction_source = "episode_setup_demo"
        else:
            active_instruction = self._instruction
            instruction_source = "official_task_full_description"
            self._task.set_instruction(active_instruction)

        # Record initial encoder joint positions for clean dual-arm parking
        self._init_qpos["left"] = self.get_arm_state("left")["qpos"].copy()
        self._init_qpos["right"] = self.get_arm_state("right")["qpos"].copy()

        step_lim = _require_positive_step_lim(getattr(self._task, "step_lim", None), "task.step_lim")
        self._step_faulted = False
        return {
            "seed": int(seed),
            "instruction": active_instruction,
            "instruction_source": instruction_source,
            "step_lim": step_lim,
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
        physics (freezing simulation once `take_action_cnt >= step_lim`), reserves `take_action_cnt`
        BEFORE the first `scene.step()`, and latches `_step_faulted = True` on any mid-step exception
        so partially stepped physics can never proceed or be graded uncounted. NEVER invokes
        `task.check_success()` or reads `task.eval_success` during stepping.
        Returns True if physics advanced, False if episode budget was already exhausted.
        """
        if self._step_faulted:
            raise RuntimeError("backend_step_faulted: refusing actuation after mid-step physics fault.")
        step_lim = _require_positive_step_lim(getattr(self._task, "step_lim", None), "task.step_lim")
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
            if not np.all(np.isfinite(cur_q[key])):
                self._step_faulted = True
                raise RuntimeError(f"non_finite_joint_encoder_state: {key}_arm encoder qpos={cur_q[key]!r}.")
            cur_g[key] = float(st.get("gripper_cmd", st["gripper_norm"]))
            if key in arm_targets:
                tq, tg = arm_targets[key]
                tgt_q[key] = np.asarray(tq, dtype=np.float64).reshape(6)
                if not np.all(np.isfinite(tgt_q[key])):
                    raise ValueError(f"Non-finite joint target for {key}_arm: {tgt_q[key]!r}")
                tgt_g[key] = float(np.clip(tg, 0.0, 1.0))
            else:
                tgt_q[key] = cur_q[key].copy()
                tgt_g[key] = cur_g[key]
            vel_q[key] = (tgt_q[key] - cur_q[key]) / max(float(n_sub) * dt_sub, 1e-4)

        # Reserve action count strictly BEFORE the first physics substep so even a mid-step
        # exception never produces uncounted physics motion (Audit R16 #615).
        self._task.take_action_cnt = cur_cnt + 1
        try:
            for i in range(n_sub):
                alpha = float(i + 1) / float(n_sub)
                for key in ("left", "right"):
                    qi = cur_q[key] + alpha * (tgt_q[key] - cur_q[key])
                    gi = cur_g[key] + alpha * (tgt_g[key] - cur_g[key])
                    vi = vel_q[key] if i < n_sub - 1 else np.zeros(6, dtype=np.float64)
                    robot.set_arm_joints(qi, vi, key)
                    robot.set_gripper(gi, key, gripper_eps=0.25)
                self._task.scene.step()
        except BaseException:
            self._step_faulted = True
            raise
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
        if self._step_faulted:
            raise RuntimeError("backend_step_faulted: refusing external outcome grading after mid-step physics fault.")
        step_lim = _require_positive_step_lim(getattr(self._task, "step_lim", None), "task.step_lim")
        ok = bool(self._task.check_success())
        return {
            "success": ok,
            "score": 100.0 if ok else 0.0,
            "take_action_cnt": int(getattr(self._task, "take_action_cnt", 0)),
            "step_lim": step_lim,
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
        self.max_gripper_width = float(DEFAULT_ALOHA_MAX_GRIPPER_WIDTH_M)
        self.max_gripper_width_m = float(DEFAULT_ALOHA_MAX_GRIPPER_WIDTH_M)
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
        self.instruction_source: str = "official_task_full_description"
        self.step_lim: int = 0
        self._sim_steps_total: int = 0
        self._step_faulted: bool = False
        self._calibration_initialized: bool = False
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
        self._lag_ticks: Dict[str, int] = {}
        self._grasp_rot_offset: Dict[str, Optional[np.ndarray]] = {}
        self._grasp_step_rot_offset: Dict[str, Optional[np.ndarray]] = {}
        self._last_unloaded_resolved_off: Dict[str, Optional[np.ndarray]] = {}
        self._holding_or_releasing: Dict[str, bool] = {}
        self._last_gripper_delta_m: Dict[str, float] = {}
        self._last_exec_jaw_flipped: Dict[str, bool] = {}
        self._pinned_phase_queue: List[Dict[str, Any]] = []
        self._plan_id_counter: int = 0
        self._active_plan_id: int = 0
        self._phase_id_counter: int = 0
        self._last_step_cmd_pos: Optional[np.ndarray] = None
        self._previewed_phases: List[Dict[str, Any]] = []
        self._last_resolved_loaded_pose: Optional[
            Tuple[str, np.ndarray, np.ndarray, float, bool, bool, bool, int, int]
        ] = None
        self._pending_closed_chain_arm: Optional[str] = None
        self._pending_closed_chain_off: Optional[np.ndarray] = None
        self._pre_resolve_arm_snapshot: Optional[
            Tuple[
                str,
                Dict[str, bool],
                List[Dict[str, Any]],
                Optional[str],
                Optional[np.ndarray],
                Dict[str, Optional[np.ndarray]],
                Dict[str, Optional[np.ndarray]],
                List[Dict[str, Any]],
                int,
                int,
                int,
            ]
        ] = None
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
    def max_reach_m(self) -> float:
        return float(self.max_arm_reach_m)

    @property
    def step_budget_remaining(self) -> int:
        return max(0, int(self.step_lim) - int(self._sim_steps_total))

    @property
    def support_plane_valid(self) -> bool:
        return bool(self._support_plane_valid)

    @property
    def z_table_safe(self) -> float:
        """Live calibrated effective tabletop clearance floor in `robot_base` frame (rounded up to 1mm).

        Returns `NaN` when the live RGB-D support plane is uncalibrated (fail-closed; never fabricates
        a default fallback floor).
        """
        if self._support_plane_valid and self._calibration_initialized:
            raw = float(
                self._live_primary_z_frame
                + self.support_plane_uncertainty_m
                + self._base_z_table_safe
            )
            return float(math.ceil(raw * 1000.0 - 1e-9) / 1000.0)
        return float("nan")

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
        xy_pts: np.ndarray, cell_m: float = 0.025, min_cells: int = 4
    ) -> List[Tuple[np.ndarray, frozenset]]:
        """Return `(point_mask, grid_cells)` for ALL 8-connected 2D grid components meeting `min_cells`."""
        n = int(xy_pts.shape[0])
        if n == 0:
            return []
        gx = np.floor(xy_pts[:, 0] / cell_m).astype(np.int64)
        gy = np.floor(xy_pts[:, 1] / cell_m).astype(np.int64)
        cell_to_indices: Dict[Tuple[int, int], List[int]] = {}
        for idx, (cx_i, cy_i) in enumerate(zip(gx.tolist(), gy.tolist())):
            cell_to_indices.setdefault((cx_i, cy_i), []).append(idx)

        visited = set()
        results: List[Tuple[np.ndarray, frozenset]] = []
        neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        for start_cell in cell_to_indices:
            if start_cell in visited:
                continue
            stack = [start_cell]
            visited.add(start_cell)
            comp_cells: List[Tuple[int, int]] = []
            comp_indices: List[int] = []
            while stack:
                c = stack.pop()
                comp_cells.append(c)
                comp_indices.extend(cell_to_indices[c])
                cx_i, cy_i = c
                for dx, dy in neighbors:
                    nb = (cx_i + dx, cy_i + dy)
                    if nb in cell_to_indices and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            if len(comp_cells) >= int(min_cells) and comp_indices:
                mask = np.zeros(n, dtype=bool)
                mask[np.asarray(comp_indices, dtype=np.int64)] = True
                results.append((mask, frozenset(comp_cells)))
        return results

    def _estimate_support_plane_z_from_rgbd(
        self,
        base_pos_w: np.ndarray,
        base_rot_w: np.ndarray,
        K_av: np.ndarray,
        T_w_c_av: np.ndarray,
        depth_m: Optional[np.ndarray],
        arm_mounts_w: Optional[Sequence[np.ndarray]] = None,
    ) -> Tuple[float, float, float, float, Tuple[float, float], Optional[np.ndarray], bool]:
        """Fit ONE calibrated planar tabletop support surface purely from live head RGB-D depth.

        1. Filters 3D depth points strictly to the union of calibrated per-arm URDF reachable
           volumes across the full vertical reach envelope, masking robot mount cylinders and
           pure encoder URDF-FK link capsules (joint origins, segment midpoints, and TCP — never
           swallowing encoder/FK errors).
        2. Evaluates candidate horizontal height slices and extracts 8-connected components on
           a 2.5 cm XY grid, verifying planarity via SVD normal (`|n_z| >= 0.98`) + held-out
           odd/even residual std (`<= 6mm`) + height uncertainty (`<= 4mm`).
        3. Selects the dominant calibrated planar workcell tabletop purely by proximity-weighted
           connected planar support relative to the calibrated arms' URDF home TCP centroid.
        """
        if depth_m is None:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), None, False

        dep = np.asarray(depth_m, dtype=np.float64)
        if dep.ndim != 2 or dep.size < 64:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), None, False

        step = 2 if min(dep.shape) <= 320 else 4
        ds = dep[::step, ::step]
        h_s, w_s = ds.shape
        us = (np.arange(w_s, dtype=np.float64) * step)[None, :]
        vs = (np.arange(h_s, dtype=np.float64) * step)[:, None]
        valid = np.isfinite(ds) & (ds > 0.15) & (ds < 5.0)
        if int(np.count_nonzero(valid)) < 40:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), None, False

        fx, fy = float(K_av[0, 0]), float(K_av[1, 1])
        cx, cy = float(K_av[0, 2]), float(K_av[1, 2])
        if fx <= 1.0 or fy <= 1.0:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), None, False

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

        # Mask out robot's own URDF-FK link capsules (joint origins + link segment midpoints + TCP;
        # strictly fail closed without swallowing encoder/FK exceptions!)
        for k in self._arm_order:
            info = self._arms[k]
            q_k = self._backend.get_arm_state(k)["qpos"]
            _, _, lpts_b = self._kinematics[k].fk_base(q_k)
            p_tcp_b, _ = self._kinematics[k].fk_tcp_base(q_k)
            chain_b = list(lpts_b) + [p_tcp_b]
            sample_pts_b: List[np.ndarray] = []
            for idx_p, pb in enumerate(chain_b):
                sample_pts_b.append(pb)
                if idx_p + 1 < len(chain_b):
                    sample_pts_b.append(0.5 * (pb + chain_b[idx_p + 1]))
            for pb in sample_pts_b:
                pw = info["base_rot_w"] @ pb + info["base_pos_w"]
                clear_of_mounts &= np.linalg.norm(pts_w - pw[None, :], axis=1) >= 0.075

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
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), None, False

        # Candidate height slices across the entire reachable vertical range
        z_min_ws, z_max_ws = float(np.percentile(z_ws, 2)), float(np.percentile(z_ws, 98))
        n_slices = max(12, min(60, int(math.ceil((z_max_ws - z_min_ws) / 0.008)) + 1))
        cand_zs = np.linspace(z_min_ws, z_max_ws, n_slices)
        tol = 0.006
        n_tot = float(z_ws.size)

        candidates: List[Dict[str, Any]] = []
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
            comp_list = self._all_2d_connected_components(slice_pts_b[:, :2], cell_m=0.025, min_cells=4)
            for comp_mask, comp_cells in comp_list:
                n_comp = int(np.count_nonzero(comp_mask))
                if n_comp < 20:
                    continue
                inlier_ratio = float(n_comp) / n_tot

                comp_w = slice_pts_w[comp_mask]
                comp_b = slice_pts_b[comp_mask]
                centered = comp_w - np.mean(comp_w, axis=0, keepdims=True)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                normal = vh[-1]
                if float(normal[2]) < 0.0:
                    normal = -normal
                if float(normal[2]) < 0.98:
                    continue

                z_fit = float(np.median(comp_w[::2, 2]))
                z_eval = comp_w[1::2, 2]
                if z_eval.size < 10:
                    continue
                resid_std = float(np.std(z_eval - z_fit))
                height_unc = float(1.96 * resid_std / math.sqrt(float(z_eval.size)) + 0.5 * resid_std)
                xy_span_x = float(np.percentile(comp_b[:, 0], 95) - np.percentile(comp_b[:, 0], 5))
                xy_span_y = float(np.percentile(comp_b[:, 1], 95) - np.percentile(comp_b[:, 1], 5))
                if resid_std <= 0.006 and height_unc <= 0.004:
                    candidates.append(
                        {
                            "z_world": z_fit,
                            "inlier_ratio": round(inlier_ratio, 4),
                            "resid_std": round(resid_std, 5),
                            "height_unc": round(height_unc, 5),
                            "xy_extent": (round(xy_span_x, 3), round(xy_span_y, 3)),
                            "normal": normal.astype(np.float64).copy(),
                            "centroid_w": np.mean(comp_w, axis=0).astype(np.float64),
                        }
                    )

        if not candidates:
            return float(base_pos_w[2]), 0.0, float(np.std(z_ws)), 1.0, (0.0, 0.0), None, False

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

        best = max(candidates, key=_primary_score)
        return (
            float(best["z_world"]),
            float(best["inlier_ratio"]),
            float(best["resid_std"]),
            float(best["height_unc"]),
            tuple(best["xy_extent"]),
            np.asarray(best["normal"], dtype=np.float64).copy(),
            True,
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
        self._lag_ticks.clear()
        self._grasp_rot_offset.clear()
        self._grasp_step_rot_offset.clear()
        self._last_unloaded_resolved_off.clear()
        self._holding_or_releasing.clear()
        self._last_exec_jaw_flipped.clear()
        self._pinned_phase_arm = None
        for k in self._arm_order:
            self._stall_ticks[k] = 0
            self._lag_ticks[k] = 0
            self._grasp_rot_offset[k] = None
            self._grasp_step_rot_offset[k] = None
            self._last_unloaded_resolved_off[k] = None
            self._holding_or_releasing[k] = False
            self._last_exec_jaw_flipped[k] = False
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
            normal,
            plane_valid,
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
            normal=normal,
            plane_valid=bool(plane_valid),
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
        normal: Optional[np.ndarray],
        plane_valid: bool,
        head_raw: Dict[str, Any],
        K_av: np.ndarray,
        T_w_c_av: np.ndarray,
    ) -> None:
        """Atomically install frame origin, workspace bounds, and camera transforms (valid published LAST)."""
        # Keep calibration revoked while preparing every derived frame & camera matrix in locals
        self._support_plane_valid = False
        self._calibration_initialized = False

        new_origin = np.array([mid_base_w[0], mid_base_w[1], float(z_table_w)], dtype=np.float64)
        new_T_f_c = np.eye(4, dtype=np.float64)
        new_T_f_c[:3, :3] = self.frame_rot.T @ T_w_c_av[:3, :3]
        new_T_f_c[:3, 3] = self.frame_rot.T @ (T_w_c_av[:3, 3] - new_origin)
        new_T_c_f = np.linalg.inv(new_T_f_c)

        sh_by_arm: Dict[str, np.ndarray] = {}
        sh_list: List[np.ndarray] = []
        for k in self._arm_order:
            bpos_w = self._arms[k]["base_pos_w"]
            sh_w = bpos_w + np.array([0.0, 0.0, ALOHA_SHOULDER_HEIGHT_ABOVE_BASE_M], dtype=np.float64)
            sh_f = (sh_w - new_origin) @ self.frame_rot
            sh_by_arm[k] = sh_f.copy()
            sh_list.append(sh_f)

        sh_arr = np.stack(sh_list, axis=0)
        new_shoulder = np.mean(sh_arr, axis=0)
        half_span_x = float(np.max(np.abs(sh_arr[:, 0] - new_shoulder[0])))
        half_span_y = float(np.max(np.abs(sh_arr[:, 1] - new_shoulder[1])))
        new_max_reach = float(math.hypot(half_span_x, half_span_y) + ALOHA_SINGLE_ARM_MAX_REACH_M)
        default_x = (
            float(new_shoulder[0] - half_span_x - ALOHA_SINGLE_ARM_MAX_REACH_M),
            float(new_shoulder[0] + half_span_x + ALOHA_SINGLE_ARM_MAX_REACH_M),
        )
        default_y = (
            float(new_shoulder[1] - half_span_y - ALOHA_SINGLE_ARM_MAX_REACH_M),
            float(new_shoulder[1] + half_span_y + ALOHA_SINGLE_ARM_MAX_REACH_M),
        )
        new_ws_x = self._user_workspace_bounds.get("x", default_x)
        new_ws_y = self._user_workspace_bounds.get("y", default_y)
        new_ws_z_max = (
            self._user_workspace_z_max
            if self._user_workspace_z_max is not None
            else float(np.max(sh_arr[:, 2]) + ALOHA_SINGLE_ARM_MAX_REACH_M)
        )
        new_depth = (
            np.asarray(head_raw["depth"], dtype=np.float32).copy()
            if head_raw.get("depth") is not None
            else None
        )
        new_w = int(head_raw["width"])
        new_h = int(head_raw["height"])
        new_K = K_av.copy()
        new_T_w_c = T_w_c_av.copy()

        # Commit all state atomically before publishing validity
        self.support_plane_z_world = float(z_table_w)
        self.support_plane_confidence = float(conf)
        self.support_plane_residual_std = float(r_std)
        self.support_plane_uncertainty_m = float(h_unc)
        self.support_plane_xy_extent_m = tuple(xy_ext)
        self._live_primary_z_frame = 0.0
        self._last_head_depth_m = new_depth
        self.frame_origin = new_origin
        for k, sh_f in sh_by_arm.items():
            self._arms[k]["shoulder_pos_frame"] = sh_f
        self.shoulder_pos_frame = new_shoulder
        self.max_arm_reach_m = new_max_reach
        self.workspace_x_bounds = new_ws_x
        self.workspace_y_bounds = new_ws_y
        self.workspace_z_max = new_ws_z_max
        self.agentview_w = new_w
        self.agentview_h = new_h
        self._K_av = new_K
        self._T_w_c_av = new_T_w_c
        self._T_f_c_av = new_T_f_c
        self._T_c_f_av = new_T_c_f

        if plane_valid and normal is not None and new_depth is not None:
            self._primary_patch_normal = np.asarray(normal, dtype=np.float64).copy()
            self._support_plane_last_validated_step = int(self._sim_steps_total)
            self._support_plane_last_validated_mono = float(time.monotonic())
            self._calibration_initialized = True
            # Publish validity strictly LAST after every derived transform succeeded!
            self._support_plane_valid = True
        else:
            self._primary_patch_normal = None
            self._support_plane_last_validated_mono = 0.0
            self._calibration_initialized = False
            self._support_plane_valid = False

    # ------------------------------------------------------------------
    # Reset / Close
    # ------------------------------------------------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        init_state_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Reset RoboTwin episode and recalibrate pure-RGB-D support plane & URDF frame."""
        # Atomically revoke prior calibration FIRST (BEFORE calling backend.reset()!) so any
        # reset/capture/instruction exception leaves calibration strictly fail-closed.
        self._step_faulted = True
        self._support_plane_valid = False
        self._calibration_initialized = False
        self._primary_patch_normal = None
        self._last_head_depth_m = None
        self._pinned_phase_queue = []
        self._plan_id_counter += 1
        self._active_plan_id = self._plan_id_counter
        self._last_step_cmd_pos = None
        self._last_gripper_delta_m = {}
        self._previewed_phases = []
        self._last_resolved_loaded_pose = None
        self._pending_closed_chain_arm = None
        self._pending_closed_chain_off = None
        self._pre_resolve_arm_snapshot = None

        if seed is not None:
            self.seed = int(seed)
        elif init_state_id is not None:
            self.seed = int(init_state_id)

        meta = self._backend.reset(seed=self.seed)
        if self._instruction_override:
            instr = self._instruction_override
            self.instruction_source = "override"
        else:
            instr = str(meta.get("instruction") or "").strip()
            self.instruction_source = str(meta.get("instruction_source") or "official_task_full_description")
        if not instr:
            raise ValueError(
                f"Official instruction missing for RoboTwin task {self.task_name!r}; "
                "refusing to synthesize policy language from task_name."
            )
        self.language_instruction = instr
        self.step_lim = _require_positive_step_lim(meta.get("step_lim"), "reset meta step_lim")
        self._sim_steps_total = 0
        # Deterministic reset active arm BEFORE initial camera capture
        self._active_arm = "left"

        cams = self._backend.capture_cameras(render_depth=True, active_wrist=self._active_arm)
        self._calibrate_frame_and_kinematics(cams=cams)
        self._step_faulted = False
        return self.get_observation(render_depth=True, render_wrist=True)

    def close(self) -> None:
        self._backend.close()

    # ------------------------------------------------------------------
    # Pure Robot-Only Encoder Proprioception (ZERO Sim Link-Pose Queries!)
    # ------------------------------------------------------------------
    def _get_arm_tcp_pos_and_mat(self, arm_key: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        key = self._active_arm if arm_key is None else str(arm_key)
        info = self._arms[key]
        q = np.asarray(self._backend.get_arm_state(key)["qpos"], dtype=np.float64)
        if q.size < 6 or not np.all(np.isfinite(q[:6])):
            self._step_faulted = True
            raise RuntimeError(f"non_finite_joint_encoder_state: {key}_arm qpos={q!r}.")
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

    def _expected_unloaded_gripper_width(
        self,
        arm_or_g: Union[str, float],
        g_cmd: Optional[float] = None,
    ) -> float:
        """Calibrated unloaded parallel-jaw width in meters from exact affine `(lo, hi)` scale (Audit R30 #943 B4).

        Accepts either `(arm_key, g_cmd)` or single-argument `(g_cmd,)` (using `self._active_arm`).
        """
        if g_cmd is None:
            arm_key = self._active_arm
            g_val = float(arm_or_g)
        else:
            arm_key = str(arm_or_g)
            g_val = float(g_cmd)
        scale = (
            self._arms[arm_key]["gripper_scale"]
            if arm_key in self._arms
            else DEFAULT_ALOHA_GRIPPER_SCALE
        )
        max_w = (
            self._max_gripper_width_for_arm(arm_key)
            if arm_key in self._arms
            else float(self.max_gripper_width)
        )
        return expected_unloaded_gripper_width_m(g_val, gripper_scale=scale, max_width_m=max_w)

    def _is_arm_holding(self, arm_key: str) -> bool:
        """Pure encoder-based holding detection using exact affine `(lo, hi)` jaw calibration,
        requiring close command (`<= 0.15`), measured jaw width strictly above calibrated unloaded
        aperture (`empty_grasp_width` when `exp_w <= 1e-6`, else `max(empty_grasp_width, exp_w + 4mm)`),
        and settled jaw velocity (`|dw| < 1.5mm`) (Audit R29 #924 B1 / R30 #943 B4).
        """
        g_cmd = float(self._last_gripper_cmd.get(arm_key, 1.0))
        if g_cmd > 0.15:
            return False
        st = self._backend.get_arm_state(arm_key)
        # If physical finger-encoder feedback is unavailable, treat grasp ownership conservatively
        # as unknown/holding so the controller never auto-switches or opens an unknown payload.
        if not bool(st.get("gripper_width_valid", True)):
            return True
        gw = float(st["gripper_width_m"])
        max_w = self._max_gripper_width_for_arm(arm_key)
        exp_w = self._expected_unloaded_gripper_width(arm_key, g_cmd)
        min_hold_w = (
            float(self.empty_grasp_width)
            if exp_w <= 1e-6
            else max(float(self.empty_grasp_width), exp_w + 0.004)
        )
        settled = float(self._last_gripper_delta_m.get(arm_key, float("inf"))) < 0.0015
        return bool(settled and (min_hold_w <= gw < (max_w - 0.004)))

    def _is_arm_holding_strict(self, arm_key: str) -> bool:
        """Fail-closed live holding verification strictly requiring `gripper_width_valid == True` (Audit R31 B4).

        Used to gate `loaded_carry` (`requires_holding=True`) preconditions and completion: unlike
        conservative anti-drop `_is_arm_holding()`, invalid finger-encoder feedback NEVER satisfies
        a carry precondition or jaw settlement.
        """
        g_cmd = float(self._last_gripper_cmd.get(arm_key, 1.0))
        if g_cmd > 0.15:
            return False
        st = self._backend.get_arm_state(arm_key)
        if not bool(st.get("gripper_width_valid", True)):
            return False
        gw = float(st["gripper_width_m"])
        if not math.isfinite(gw):
            return False
        max_w = self._max_gripper_width_for_arm(arm_key)
        exp_w = self._expected_unloaded_gripper_width(arm_key, g_cmd)
        min_hold_w = (
            float(self.empty_grasp_width)
            if exp_w <= 1e-6
            else max(float(self.empty_grasp_width), exp_w + 0.004)
        )
        settled = float(self._last_gripper_delta_m.get(arm_key, float("inf"))) < 0.0015
        return bool(settled and (min_hold_w <= gw < (max_w - 0.004)))

    def _is_arm_carrying_payload(self, arm_key: str) -> bool:
        """Conservative payload-lock predicate forbidding open-gripper parking until measured release."""
        if self._is_arm_holding(arm_key) or bool(self._holding_or_releasing.get(arm_key, False)):
            return True
        if arm_key == self._pending_closed_chain_arm:
            return True
        g_cmd = float(self._last_gripper_cmd.get(arm_key, 1.0))
        if g_cmd <= 0.15:
            st = self._backend.get_arm_state(arm_key)
            if not bool(st.get("gripper_width_valid", True)):
                return True
            gw = float(st["gripper_width_m"])
            max_w = self._max_gripper_width_for_arm(arm_key)
            exp_w = self._expected_unloaded_gripper_width(arm_key, g_cmd)
            min_hold_w = (
                float(self.empty_grasp_width)
                if exp_w <= 1e-6
                else max(float(self.empty_grasp_width), exp_w + 0.004)
            )
            if min_hold_w <= gw < (max_w - 0.004):
                return True
        return False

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

    def _revalidate_live_depth_support(
        self,
        K_av: np.ndarray,
        T_w_c_av: np.ndarray,
        depth_m: Optional[np.ndarray],
        head_raw: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Revalidate the calibrated planar tabletop support surface on live RGB-D depth.

        Atomically revokes `_support_plane_valid = False` FIRST before fitting. If initial
        calibration failed at reset, installs frame/camera/plane geometry atomically on first
        valid recovery fit. Once calibrated, validates live horizontal normal alignment
        (`dot >= 0.98`) and bounded plane-height drift (`<= 0.05m`) and publishes validity LAST.
        """
        self._support_plane_valid = False
        if depth_m is None:
            self._last_head_depth_m = None
            return
        depth_copy = np.asarray(depth_m, dtype=np.float32).copy()
        mid_base_w = np.mean([self._arms[k]["base_pos_w"] for k in self._arm_order], axis=0)
        z_table_w, conf, r_std, h_unc, xy_ext, normal, valid_live = (
            self._estimate_support_plane_z_from_rgbd(
                mid_base_w,
                self.frame_rot,
                K_av,
                T_w_c_av,
                depth_copy,
                arm_mounts_w=[self._arms[k]["base_pos_w"] for k in self._arm_order],
            )
        )
        if not valid_live or normal is None:
            self._last_head_depth_m = depth_copy
            return

        if not self._calibration_initialized:
            raw_dict = head_raw if head_raw is not None else {
                "width": int(depth_copy.shape[1]),
                "height": int(depth_copy.shape[0]),
                "depth": depth_copy,
            }
            self._install_frame_and_camera_geometry(
                mid_base_w=mid_base_w,
                z_table_w=float(z_table_w),
                conf=float(conf),
                r_std=float(r_std),
                h_unc=float(h_unc),
                xy_ext=xy_ext,
                normal=normal,
                plane_valid=True,
                head_raw=raw_dict,
                K_av=K_av,
                T_w_c_av=T_w_c_av,
            )
            return

        if self._primary_patch_normal is None:
            return
        n_dot = float(np.dot(np.asarray(normal, dtype=np.float64), self._primary_patch_normal))
        dz = abs(float(z_table_w) - self.support_plane_z_world)
        if n_dot < 0.98 or dz > 0.05:
            return

        self._last_head_depth_m = depth_copy
        self._live_primary_z_frame = float(z_table_w - self.support_plane_z_world)
        self.support_plane_confidence = float(conf)
        self.support_plane_residual_std = float(r_std)
        self.support_plane_uncertainty_m = float(h_unc)
        self.support_plane_xy_extent_m = tuple(xy_ext)
        self._support_plane_last_validated_step = int(self._sim_steps_total)
        self._support_plane_last_validated_mono = float(time.monotonic())
        # Publish validity strictly LAST
        self._support_plane_valid = True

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
            "max_gripper_width": float(self.max_gripper_width),
            "max_gripper_width_m": float(self.max_gripper_width_m),
            "max_reach_m": float(self.max_arm_reach_m),
            "min_base_radius_m": float(self.min_base_radius_m),
            "active_arm": self._active_arm,
            "coordinate_frame": self.coordinate_frame,
            "frame_id": self.coordinate_frame,
            "frame_origin": [0.0, 0.0, 0.0],
            "shoulder_pos_frame": self.shoulder_pos_frame.tolist(),
            "z_table_safe": float(self.z_table_safe) if self._support_plane_valid else None,
            "table_clearance_margin_m": float(self._base_z_table_safe),
            "support_plane_z": float(self._live_primary_z_frame) if self._support_plane_valid else None,
            "support_plane_confidence": self.support_plane_confidence,
            "support_plane_residual_std": self.support_plane_residual_std,
            "support_plane_uncertainty_m": self.support_plane_uncertainty_m,
            "support_plane_xy_extent_m": list(self.support_plane_xy_extent_m),
            "support_plane_valid": self.support_plane_valid,
            "workspace_bounds": {
                "x": list(self.workspace_x_bounds),
                "y": list(self.workspace_y_bounds),
                "z_min": float(self.z_table_safe) if self._support_plane_valid else None,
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

    def _radial_wrist_tilt_candidates_rpy(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        tilt_degs: Tuple[float, ...] = (5.0, 10.0, 18.0, 28.0),
    ) -> List[np.ndarray]:
        """Generate minimal radial wrist-pitch tilt orientations relieving 6-DoF ARX-5 joint4 saturation.

        Pure robot kinematics (zero scene oracle): rotates the TCP approach vector gently in the
        vertical plane containing the arm's own calibrated shoulder and the target, preserving jaw
        alignment while staying strictly within joint limits.
        """
        sh_f = self._arms[arm_key]["shoulder_pos_frame"]
        rad_xy = np.array([float(target_pos_f[0] - sh_f[0]), float(target_pos_f[1] - sh_f[1]), 0.0], dtype=np.float64)
        rn = float(np.linalg.norm(rad_xy))
        if rn < 1e-4:
            return []
        u_rad = rad_xy / rn
        # Horizontal axis perpendicular to shoulder->target radial plane (tilts +Z_tcp outward away from shoulder)
        tilt_axis = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), u_rad)
        tn = float(np.linalg.norm(tilt_axis))
        if tn < 1e-6:
            return []
        tilt_axis = tilt_axis / tn
        R_orig = R.from_euler("xyz", np.asarray(target_rpy, dtype=np.float64).reshape(3)).as_matrix()
        out: List[np.ndarray] = []
        for deg in tilt_degs:
            R_t = R.from_rotvec(-math.radians(float(deg)) * tilt_axis).as_matrix() @ R_orig
            out.append(rot_to_euler_xyz_canonical(R_t))
        return out

    def _check_arm_ik_reachable_with_rpy(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
        allow_radial_tilt: bool = True,
        radial_tilt_degs: Tuple[float, ...] = UNLOADED_RADIAL_TILT_DEGS,
    ) -> Tuple[bool, float, Optional[np.ndarray], np.ndarray]:
        info = self._arms[arm_key]
        sh_f = info["shoulder_pos_frame"]
        rpy_arr = np.asarray(target_rpy, dtype=np.float64).reshape(3)
        dist = float(np.linalg.norm(target_pos_f - sh_f))
        if dist > ALOHA_SINGLE_ARM_MAX_REACH_M:
            return False, dist - ALOHA_SINGLE_ARM_MAX_REACH_M, None, rpy_arr

        p_l6_b, R_l6_b = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, rpy_arr)
        seed = seed_qpos if seed_qpos is not None else self._last_target_qpos.get(arm_key)
        with self._ik_lock:
            ok, err, q_out = self._kinematics[arm_key].solve_ik_link6_base(
                p_l6_b, R_l6_b, seed_qpos=seed, max_iters=28, rot_weight=0.40
            )
        if ok and err <= 0.008:
            return True, err, q_out, rpy_arr

        best_ok = bool(ok)
        best_err = err
        best_q = q_out
        best_rpy = rpy_arr
        if allow_radial_tilt and radial_tilt_degs:
            for tilt_rpy in self._radial_wrist_tilt_candidates_rpy(
                arm_key, target_pos_f, rpy_arr, tilt_degs=radial_tilt_degs
            ):
                p_t, R_t = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, tilt_rpy)
                with self._ik_lock:
                    ok_t, err_t, q_t = self._kinematics[arm_key].solve_ik_link6_base(
                        p_t, R_t, seed_qpos=seed, max_iters=28, rot_weight=0.40
                    )
                if ok_t and err_t <= 0.008:
                    return True, err_t, q_t, tilt_rpy
                if ok_t and err_t < 0.012 and (not best_ok or err_t < best_err):
                    best_ok, best_err, best_q, best_rpy = True, err_t, q_t, tilt_rpy
                elif not best_ok and err_t < best_err:
                    best_err, best_q, best_rpy = err_t, q_t, tilt_rpy
        return best_ok, best_err, best_q, best_rpy

    def _check_arm_ik_reachable(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
        allow_radial_tilt: bool = True,
        radial_tilt_degs: Tuple[float, ...] = UNLOADED_RADIAL_TILT_DEGS,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        ok, err, q_out, _ = self._check_arm_ik_reachable_with_rpy(
            arm_key,
            target_pos_f,
            target_rpy,
            seed_qpos=seed_qpos,
            allow_radial_tilt=allow_radial_tilt,
            radial_tilt_degs=radial_tilt_degs,
        )
        return ok, err, q_out

    def select_arm_for_target(
        self,
        target_pos_f: Sequence[float],
        target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY,
        *,
        gripper: Optional[float] = None,
        cur_arm: Optional[str] = None,
        holding_arms: Optional[Sequence[str]] = None,
        grasp_rot_offsets: Optional[Mapping[str, Optional[np.ndarray]]] = None,
        tcp_pos_override: Optional[Mapping[str, np.ndarray]] = None,
        ik_seeds: Optional[Mapping[str, Optional[np.ndarray]]] = None,
        allow_jaw_symmetry: Optional[bool] = None,
        allow_radial_tilt: Optional[bool] = None,
        is_release: Optional[bool] = None,
    ) -> str:
        """Select left vs right arm purely by URDF reachability + typed/structural grasp-ownership continuity."""
        if len(self._arm_order) <= 1:
            return self._arm_order[0]

        cur = self._active_arm if cur_arm is None else str(cur_arm)
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        unloaded_allow_sym = True if allow_jaw_symmetry is None else bool(allow_jaw_symmetry)
        unloaded_allow_tilt = unloaded_allow_sym if allow_radial_tilt is None else bool(allow_radial_tilt)
        loaded_allow_tilt = True if allow_radial_tilt is None else bool(allow_radial_tilt)
        # Unloaded motion (including closing jaws onto a resting tabletop object before lifting)
        # uses `UNLOADED_RADIAL_TILT_DEGS` identically across select/preview/resolve (0 deg first,
        # latching realized grasp offset for post-closure loaded carries <= 14 deg; #928 §1).
        unloaded_tilt_degs = UNLOADED_RADIAL_TILT_DEGS if unloaded_allow_tilt else ()
        cand_rpys_unloaded = [rpy] + ([flip_parallel_jaw_180_rpy(rpy)] if unloaded_allow_sym else [])
        hold_set = (
            set(holding_arms)
            if holding_arms is not None
            else {
                k
                for k in self._arm_order
                if self._is_arm_holding(k) or self._holding_or_releasing.get(k, False)
            }
        )
        rot_offsets = self._grasp_rot_offset if grasp_rot_offsets is None else grasp_rot_offsets

        # Typed/structural release ownership + HARD payload-preservation routing constraint (Audit R31 B1):
        # 1. When `is_release` is omitted while an arm is holding (`hold_set` non-empty) and `gripper >= 0.5`,
        #    fail-closed to `eff_is_release=True` (bound strictly to the holding arm).
        # 2. Whenever `(not eff_is_release)` and `gripper >= 0.5`, ANY currently holding arm is STRICTLY
        #    FORBIDDEN from being assigned an open-gripper command regardless of proximity or reachability —
        #    route strictly to a feasible idle arm (or fail closed if none exists / reaches)!
        eff_is_release = (
            bool(hold_set and gripper is not None and float(gripper) >= 0.5)
            if is_release is None
            else bool(is_release)
        )
        forbid_holding_arms = bool((not eff_is_release) and gripper is not None and float(gripper) >= 0.5)

        if cur in hold_set:
            if eff_is_release:
                return cur
            if forbid_holding_arms:
                # Hard payload-preservation constraint: NEVER assign a non-release open command to `cur`
                # while `cur` holds a payload! Route strictly to a feasible idle arm (if any).
                idle_arms = [k for k in self._arm_order if k not in hold_set]
                if not idle_arms:
                    return cur
                best_idle_arm = idle_arms[0]
                best_idle_cost = float("inf")
                for key in idle_arms:
                    dist_k = float(np.linalg.norm(p - self._arms[key]["shoulder_pos_frame"]))
                    k_seed = ik_seeds.get(key) if ik_seeds is not None else None
                    arm_ok = False
                    arm_err = 999.0
                    for c_rpy in cand_rpys_unloaded:
                        ok_k, err_k, _ = self._check_arm_ik_reachable(
                            key,
                            p,
                            c_rpy,
                            seed_qpos=k_seed,
                            allow_radial_tilt=unloaded_allow_tilt,
                            radial_tilt_degs=unloaded_tilt_degs,
                        )
                        if err_k < arm_err:
                            arm_err = err_k
                        if ok_k:
                            arm_ok = True
                            break
                    cost_k = dist_k if arm_ok else (dist_k + 1.5 + arm_err)
                    if cost_k < best_idle_cost:
                        best_idle_cost = cost_k
                        best_idle_arm = key
                return best_idle_arm
            return cur

        # When `eff_is_release` is active while another arm holds a payload, bind strictly to the holding
        # arm so an unreachable release can never silently open an empty hand (Audit R27 #908 B1 / R30 #943 B1).
        if eff_is_release and hold_set:
            best_h = None
            best_hd = float("inf")
            for h_arm in self._arm_order:
                if h_arm not in hold_set:
                    continue
                if tcp_pos_override is not None and h_arm in tcp_pos_override:
                    h_tcp = np.asarray(tcp_pos_override[h_arm], dtype=np.float64)[:3]
                else:
                    h_tcp, _ = self._get_arm_tcp_pos_and_mat(h_arm)
                hd = float(np.linalg.norm(p - h_tcp))
                if hd < best_hd:
                    best_hd = hd
                    best_h = h_arm
            if best_h is not None:
                return best_h

        # When cur is unloaded while another arm `h` is holding a payload, allow cleanly returning
        # control to `h` near `h`'s TCP ONLY when NOT a non-release open command (hard payload preservation!).
        if not forbid_holding_arms:
            for h_arm in self._arm_order:
                if h_arm == cur or h_arm not in hold_set:
                    continue
                if tcp_pos_override is not None and h_arm in tcp_pos_override:
                    h_tcp = np.asarray(tcp_pos_override[h_arm], dtype=np.float64)[:3]
                else:
                    h_tcp, _ = self._get_arm_tcp_pos_and_mat(h_arm)
                if float(np.linalg.norm(p - h_tcp)) <= 0.15:
                    return h_arm

        # Order available non-holding arms by calibrated shoulder distance + active-arm hysteresis
        # (never steal another arm that is currently holding a payload for unrelated unloaded motion).
        avail_arms = [k for k in self._arm_order if k not in hold_set] or list(self._arm_order)
        ranked: List[Tuple[float, str]] = []
        for key in avail_arms:
            sh_f = self._arms[key]["shoulder_pos_frame"]
            dist = float(np.linalg.norm(p - sh_f))
            hysteresis = -0.02 if key == cur else 0.0
            ranked.append((dist + hysteresis, key))
        ranked.sort(key=lambda x: x[0])

        best_arm = ranked[0][1]
        best_cost = float("inf")
        for base_cost, key in ranked:
            arm_ok = False
            arm_err = 999.0
            k_seed = ik_seeds.get(key) if ik_seeds is not None else None
            for c_rpy in cand_rpys_unloaded:
                ok_c, err_c, _ = self._check_arm_ik_reachable(
                    key,
                    p,
                    c_rpy,
                    seed_qpos=k_seed,
                    allow_radial_tilt=unloaded_allow_tilt,
                    radial_tilt_degs=unloaded_tilt_degs,
                )
                if err_c < arm_err:
                    arm_err = err_c
                if ok_c:
                    arm_ok = True
                    break
            if arm_ok:
                return key
            cost = base_cost + 1.5 + arm_err
            if cost < best_cost:
                best_cost = cost
                best_arm = key
        # Fallback if no unloaded arm can reach: allow a holding arm ONLY when NOT a non-release open command!
        if not forbid_holding_arms:
            for h_arm in self._arm_order:
                if h_arm not in hold_set:
                    continue
                h_seed = ik_seeds.get(h_arm) if ik_seeds is not None else None
                h_rpy = apply_local_rot_offset_rpy(rpy, rot_offsets.get(h_arm))
                ok_h, _, _ = self._check_arm_ik_reachable(
                    h_arm,
                    p,
                    h_rpy,
                    seed_qpos=h_seed,
                    allow_radial_tilt=loaded_allow_tilt,
                    radial_tilt_degs=LOADED_RADIAL_TILT_DEGS,
                )
                if ok_h:
                    return h_arm
        return best_arm

    @property
    def _pinned_phase_arm(self) -> Optional[Tuple[str, np.ndarray, np.ndarray]]:
        if not self._pinned_phase_queue:
            return None
        head = self._pinned_phase_queue[0]
        return (str(head["arm"]), head["p0"], head["p1"])

    @_pinned_phase_arm.setter
    def _pinned_phase_arm(self, value: Optional[Tuple[str, np.ndarray, np.ndarray]]) -> None:
        if value is None:
            self._pinned_phase_queue = []
        else:
            arm_key, p0, p1 = value
            self._pinned_phase_queue = [
                {
                    "arm": str(arm_key),
                    "p0": np.asarray(p0, dtype=np.float64)[:3].copy(),
                    "p1": np.asarray(p1, dtype=np.float64)[:3].copy(),
                    "start_rpy": None,
                    "rpy": None,
                    "gripper": None,
                    "rot_offset": None,
                    "active": False,
                    "reached": False,
                }
            ]

    @staticmethod
    def _is_contact_barrier_phase(pname: str, p0: np.ndarray, p1: np.ndarray) -> bool:
        """Default contact, descent, press, grasp, release, alignment, and dwell waypoints to exact-stop barriers."""
        nl = str(pname or "").strip().lower()
        if nl in (
            "descend",
            "push",
            "press",
            "touch",
            "click",
            "grasp",
            "close",
            "release",
            "open",
            "drop",
            "place",
            "insert",
            "align",
            "verify",
            "dwell",
            "stop",
        ):
            return True
        if float(p1[2] - p0[2]) < -0.005:
            return True
        return False

    @staticmethod
    def _compute_pair_allow_blend(cur_e: Mapping[str, Any], nxt_e: Mapping[str, Any]) -> bool:
        """Compute explicit blend permission for `cur_e -> nxt_e` (Audit R31 B2 / #976).

        `allow_blend` is True ONLY on free-space non-contact same-arm same-aperture non-reversal
        transits (`op_type in ("free_move", "loaded_carry")`); NEVER on jaw-change, contact/descend/
        push/press/grasp/release, reversal, cross-arm, or mismatched holding preconditions!
        """
        explicit = cur_e.get("explicit_allow_blend")
        if explicit is False:
            return False
        cur_op = str(cur_e.get("op_type", "free_move"))
        if cur_op not in ("free_move", "loaded_carry"):
            return False
        cur_arm = str(cur_e.get("arm", cur_e.get("chosen_arm", "")))
        nxt_arm = str(nxt_e.get("arm", nxt_e.get("chosen_arm", "")))
        if not cur_arm or cur_arm != nxt_arm:
            return False
        sg = cur_e.get("start_gripper")
        cg = cur_e.get("gripper")
        ng = nxt_e.get("gripper")
        if sg is None or cg is None or ng is None:
            return False
        if abs(float(sg) - float(cg)) > 1e-3 or abs(float(cg) - float(ng)) > 1e-3:
            return False
        if bool(cur_e.get("requires_holding", False)) != bool(nxt_e.get("requires_holding", False)):
            return False
        if explicit is True:
            return True
        if bool(cur_e.get("is_contact_barrier", True)):
            return False
        p0 = np.asarray(cur_e.get("p0", cur_e.get("start_pos")), dtype=np.float64)[:3]
        p1 = np.asarray(cur_e.get("p1", cur_e.get("pos")), dtype=np.float64)[:3]
        p2 = np.asarray(nxt_e.get("p1", nxt_e.get("pos")), dtype=np.float64)[:3]
        seg_cur = p1 - p0
        seg_nxt = p2 - p1
        if float(np.linalg.norm(seg_cur)) > 1e-4 and float(np.linalg.norm(seg_nxt)) > 1e-4:
            if float(np.dot(seg_cur, seg_nxt)) < -1e-6:
                return False
        return True

    def _pin_phase_arm(
        self,
        arm_key: str,
        start_pos_f: np.ndarray,
        goal_pos_f: np.ndarray,
        *,
        start_rpy: Optional[Sequence[float]] = None,
        resolved_rpy: Optional[Sequence[float]] = None,
        start_gripper: Optional[float] = None,
        gripper: Optional[float] = None,
        rot_offset: Optional[np.ndarray] = None,
        was_holding: bool = False,
        planned_loaded: bool = False,
        plan_id: Optional[int] = None,
        phase_id: Optional[int] = None,
        op_type: str = "free_move",
        requires_holding: bool = False,
        allow_blend: bool = False,
        is_release: bool = False,
        is_contact_barrier: bool = True,
        explicit_allow_blend: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Append explicit `(plan_id, phase_id)`-stamped phase entry onto FIFO `_pinned_phase_queue` (Audit R31 B2/B3/B4)."""
        if plan_id is None:
            if self._pinned_phase_queue and self._pinned_phase_queue[-1].get("plan_id") is not None:
                eff_plan_id = int(self._pinned_phase_queue[-1]["plan_id"])
            else:
                self._plan_id_counter += 1
                eff_plan_id = int(self._plan_id_counter)
        else:
            eff_plan_id = int(plan_id)
        if phase_id is None:
            self._phase_id_counter += 1
            eff_phase_id = int(self._phase_id_counter)
        else:
            eff_phase_id = int(phase_id)
            if eff_phase_id > self._phase_id_counter:
                self._phase_id_counter = eff_phase_id
        if not self._pinned_phase_queue:
            self._active_plan_id = eff_plan_id
        entry: Dict[str, Any] = {
            "plan_id": eff_plan_id,
            "phase_id": eff_phase_id,
            "arm": str(arm_key),
            "p0": np.asarray(start_pos_f, dtype=np.float64)[:3].copy(),
            "p1": np.asarray(goal_pos_f, dtype=np.float64)[:3].copy(),
            "start_rpy": (
                np.asarray(start_rpy, dtype=np.float64)[:3].copy()
                if start_rpy is not None
                else None
            ),
            "rpy": (
                np.asarray(resolved_rpy, dtype=np.float64)[:3].copy()
                if resolved_rpy is not None
                else None
            ),
            "start_gripper": None if start_gripper is None else float(start_gripper),
            "gripper": None if gripper is None else float(gripper),
            "rot_offset": rot_offset.copy() if rot_offset is not None else None,
            "was_holding": bool(was_holding),
            "planned_loaded": bool(planned_loaded or was_holding or requires_holding),
            "op_type": str(op_type),
            "requires_holding": bool(requires_holding),
            "allow_blend": bool(allow_blend),
            "is_release": bool(is_release),
            "is_contact_barrier": bool(is_contact_barrier),
            "explicit_allow_blend": explicit_allow_blend,
            "active": False,
            "reached": False,
            "blend_ready": False,
        }
        self._pinned_phase_queue.append(entry)
        if len(self._pinned_phase_queue) > 32:
            self._pinned_phase_queue = self._pinned_phase_queue[-32:]
        return entry

    def _authorize_pinned_phase_step(
        self,
        *,
        plan_id: Optional[int],
        phase_id: Optional[int],
        gripper: float,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Explicit `(plan_id, phase_id)` servo authorization — ZERO waypoint-proximity guessing (Audit R31 B2/B3/B4, #976).

        Returns `("direct", None)` when no plan queue is active and no stale ID was supplied,
        `("ok", active_entry)` when authorized to actuate `queue[0]` (or promote `queue[1]`),
        or `("blocked", None)` when missing/mismatched/unauthorized/unheld (caller MUST hold
        BOTH arms stationary with `advanced=False, ik_ok=False` and ZERO step consumption!).
        """
        if not self._pinned_phase_queue:
            if plan_id is not None and int(plan_id) != int(self._active_plan_id):
                return "blocked", None
            if phase_id is not None:
                return "blocked", None
            return "direct", None

        # While an admitted plan queue is active, NEVER guess phase identity from waypoint proximity!
        if plan_id is None or phase_id is None:
            return "blocked", None

        req_plan = int(plan_id)
        req_phase = int(phase_id)
        head = self._pinned_phase_queue[0]
        head_plan = head.get("plan_id")
        head_phase = head.get("phase_id")
        if head_plan is None or head_phase is None:
            return "blocked", None

        def _entry_step_permitted(e: Dict[str, Any]) -> bool:
            arm_k = str(e.get("arm", ""))
            if arm_k not in self._arms:
                return False
            eg = e.get("gripper")
            if eg is not None and abs(float(gripper) - float(eg)) > 0.15:
                return False
            # Hard payload preservation (B1): non-release open command forbidden on carrying arm
            if (not bool(e.get("is_release", False))) and float(gripper) >= 0.5 and self._is_arm_carrying_payload(arm_k):
                return False
            # Hard loaded-carry precondition (B4): strictly requires live verified holding (`gripper_width_valid==True`)
            if (
                str(e.get("op_type", "")) == "loaded_carry" or bool(e.get("requires_holding", False))
            ) and not self._is_arm_holding_strict(arm_k):
                return False
            return True

        # 1. Explicit match on queue head: stay strictly on `head` (dwell ticks NEVER promote `queue[1]`)!
        if req_plan == int(head_plan) and req_phase == int(head_phase):
            if not _entry_step_permitted(head):
                return "blocked", None
            head["active"] = True
            return "ok", head

        # 2. Explicit match on immediate successor `queue[1]`: promote ONLY if `head` completed exact stop
        #    OR (within the same plan) qualified for an explicitly authorized free-space non-contact
        #    same-jaw corner blend!
        if len(self._pinned_phase_queue) >= 2:
            nxt = self._pinned_phase_queue[1]
            nxt_plan = nxt.get("plan_id", head_plan)
            nxt_phase = nxt.get("phase_id")
            if nxt_phase is not None and req_phase == int(nxt_phase) and req_plan == int(nxt_plan):
                same_plan = bool(int(nxt_plan) == int(head_plan))
                exact_done = bool(head.get("reached", False)) and (
                    same_plan or int(nxt_plan) > int(head_plan)
                )
                blend_done = (
                    same_plan
                    and bool(head.get("allow_blend", False))
                    and bool(head.get("blend_ready", False))
                    and str(head.get("arm", "")) == str(nxt.get("arm", ""))
                    and head.get("gripper") is not None
                    and nxt.get("gripper") is not None
                    and abs(float(head["gripper"]) - float(nxt["gripper"])) <= 1e-3
                    and bool(head.get("requires_holding", False)) == bool(nxt.get("requires_holding", False))
                    and (
                        not bool(head.get("requires_holding", False))
                        or self._is_arm_holding_strict(str(head["arm"]))
                    )
                )
                if not (exact_done or blend_done):
                    return "blocked", None
                if not _entry_step_permitted(nxt):
                    return "blocked", None
                self._pinned_phase_queue.pop(0)
                self._active_plan_id = int(nxt_plan)
                nxt["active"] = True
                return "ok", nxt

        # Any other phase_id (skipped phase / stale plan / unknown ID): strictly blocked with ZERO mutation!
        return "blocked", None

    def check_ik_reachable(
        self, target_pos_f: Sequence[float], target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY
    ) -> Tuple[bool, float]:
        """Fast robot-only URDF IK reachability probe across available arms (<0.5ms, parallel-jaw symmetric)."""
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        if float(np.linalg.norm(p - self.shoulder_pos_frame)) > self.max_arm_reach_m:
            return False, 0.5

        cand_rpys = [rpy, flip_parallel_jaw_180_rpy(rpy)]
        best_err = 999.0
        for key in self._arm_order:
            for c_rpy in cand_rpys:
                ok, err, _ = self._check_arm_ik_reachable(key, p, c_rpy)
                if ok:
                    return True, float(err)
                if err < best_err:
                    best_err = float(err)
        return False, best_err

    def _fk_tcp_pos_frame(self, arm_key: str, qpos: Sequence[float]) -> np.ndarray:
        """Compute exact URDF FK fingertip TCP position in `robot_base` frame for candidate `qpos`."""
        info = self._arms[arm_key]
        p_tcp_b, _ = self._kinematics[arm_key].fk_tcp_base(qpos)
        p_tcp_w = info["base_rot_w"] @ p_tcp_b + info["base_pos_w"]
        return self.world_to_frame(p_tcp_w)

    def check_local_clearance(
        self,
        x: float,
        y: float,
        z: float,
        min_z_override: Optional[float] = None,
    ) -> Optional[str]:
        """Single-source-of-truth calibrated planar tabletop floor safety check.

        Honest real-robot safety contract:
        - `RoboTwinHarnessEnv` enforces: (1) calibrated live RGB-D planar tabletop support floor
          `z >= max(caller_z_min, live_table_z + live_table_unc + base_clearance)` (identical
          across `env.z_table_safe`, `obs["z_table_safe"]`, `SafetyEnvelope.z_min`,
          `gateway_preview()`, and `step_controller()` — both requested target and post-clipped
          actual FK TCP), (2) URDF symmetric reach envelope & joint-limited 6-DoF IK, and
          (3) proprioceptive joint-stall / tracking-lag safety stops.
        - Full multi-view 3D volumetric TSDF obstacle collision checking is explicitly outside
          this single-camera planar tabletop adapter scope and is planned upstream by
          `VisualRGBDPerception` + VLM (no ad-hoc single-viewpoint ray-penetration or slab heuristics).
        """
        if not (self._support_plane_valid and self._calibration_initialized):
            return (
                "support_plane_uncalibrated: calibrated planar tabletop floor unavailable; "
                "refusing table-relative motion."
            )
        eff_floor = float(self.z_table_safe)
        if not math.isfinite(eff_floor):
            return "support_plane_uncalibrated: non-finite calibrated tabletop floor."
        if min_z_override is not None:
            ov = float(min_z_override)
            if not math.isfinite(ov):
                return f"non-finite z_min override ({min_z_override!r})."
            eff_floor = max(eff_floor, ov)
        if z < (eff_floor - 1e-6):
            return (
                f"z={z:.4f}m violates calibrated planar tabletop floor "
                f"z_min={eff_floor:.4f}m at ({x:.3f},{y:.3f})."
            )
        return None

    # ------------------------------------------------------------------
    # Gateway Preview (Pure Robot URDF Kinematics + Calibrated Safety Floor)
    # ------------------------------------------------------------------
    def cancel_active_plan(self) -> int:
        """Invalidate all state from the previous plan generation while preserving measured payload ownership (Cat-C #6 / #976)."""
        self._plan_id_counter += 1
        self._active_plan_id = int(self._plan_id_counter)
        self._pinned_phase_queue = []
        self._previewed_phases = []
        self._pending_closed_chain_arm = None
        self._pending_closed_chain_off = None
        self._last_resolved_loaded_pose = None
        self._pre_resolve_arm_snapshot = None
        self._last_step_cmd_pos = None
        return int(self._active_plan_id)

    reset_active_phase_queue = cancel_active_plan

    def gateway_preview(
        self,
        phases: Sequence[Dict[str, Any]],
        z_min: Optional[float] = None,
        max_phases: int = 16,
    ) -> Optional[str]:
        """Validate 1..16 planned phases strictly using pure robot URDF kinematics & calibrated clearance."""
        last_res_single = self._last_resolved_loaded_pose
        self._last_resolved_loaded_pose = None
        pre_snap = self._pre_resolve_arm_snapshot
        self._pre_resolve_arm_snapshot = None

        def _reject(msg: str) -> str:
            if pre_snap is not None:
                (
                    self._active_arm,
                    prev_park,
                    prev_queue,
                    self._pending_closed_chain_arm,
                    prev_chain_off,
                    prev_unloaded_off,
                    prev_step_off,
                    prev_previewed,
                    self._active_plan_id,
                    self._plan_id_counter,
                    self._phase_id_counter,
                ) = pre_snap
                self._arm_parking = dict(prev_park)
                self._pinned_phase_queue = list(prev_queue)
                self._pending_closed_chain_off = prev_chain_off.copy() if prev_chain_off is not None else None
                self._last_unloaded_resolved_off = {
                    k: (v.copy() if v is not None else None) for k, v in prev_unloaded_off.items()
                }
                self._grasp_step_rot_offset = {
                    k: (v.copy() if v is not None else None) for k, v in prev_step_off.items()
                }
                self._previewed_phases = list(prev_previewed)
            return msg

        fresh_err = self._ensure_fresh_depth_validation()
        if fresh_err is not None:
            return _reject(fresh_err)
        z_floor = None if z_min is None else float(z_min)
        if not isinstance(phases, (list, tuple)) or len(phases) == 0:
            return _reject("Empty phases list: expected 1 to 16 trajectory phases.")
        if len(phases) > int(max_phases):
            return _reject(f"Too many phases ({len(phases)} > {int(max_phases)}).")

        ik_seeds: Dict[str, Optional[np.ndarray]] = {k: None for k in self._arm_order}
        sim_active_arm = self._active_arm
        sim_holding_arms = {
            k
            for k in self._arm_order
            if self._is_arm_holding(k) or self._holding_or_releasing.get(k, False)
        }
        sim_strict_holding_arms = {
            k for k in self._arm_order if self._is_arm_holding_strict(k)
        }
        sim_rot_offsets: Dict[str, Optional[np.ndarray]] = {
            k: (self._grasp_rot_offset[k].copy() if self._grasp_rot_offset.get(k) is not None else None)
            for k in self._arm_order
        }
        sim_arm_tcp: Dict[str, np.ndarray] = {
            k: self._get_arm_tcp_pos_and_mat(k)[0].copy() for k in self._arm_order
        }
        sim_arm_grip: Dict[str, float] = {
            k: float(self._last_gripper_cmd.get(k, 1.0)) for k in self._arm_order
        }
        pending_previewed: List[Dict[str, Any]] = []
        approved_already_resolved_single = False
        lr_match_plan_id: Optional[int] = None
        lr_match_phase_id: Optional[int] = None

        def _infer_phase_is_release(
            ph_idx: int,
            ph_dict: Mapping[str, Any],
            pos_vec: np.ndarray,
            rpy_vec: np.ndarray,
            g_val: float,
            hold_arms: set,
            already_res_arm: Optional[str] = None,
        ) -> bool:
            """Typed/structural release classification (ZERO string-name matching; Audit R30 #943 B1)."""
            if ph_dict.get("is_release") is not None:
                return bool(ph_dict["is_release"])
            if str(ph_dict.get("op", "")).strip().lower() == "release":
                return True
            if not hold_arms or g_val < 0.5:
                return False
            # Structural pre-grasp exemption: an open phase while another arm holds is treated as
            # a release (`True`) UNLESS structurally followed in this macro by a closing grasp (`g < 0.5`)
            # reachable by the same idle arm (preserving dual-arm pickup/handover while rejecting any
            # unreachable release regardless of display name!).
            found_close_pos: Optional[np.ndarray] = None
            found_close_rpy: Optional[np.ndarray] = None
            for nxt_ph in phases[ph_idx + 1 :]:
                if (
                    nxt_ph.get("is_release") is True
                    or str(nxt_ph.get("op", "")).strip().lower() == "release"
                ):
                    break
                nxt_pose = nxt_ph.get("tcp_pose")
                if not isinstance(nxt_pose, (list, tuple, np.ndarray)) or len(nxt_pose) != 6:
                    break
                nxt_arr = np.asarray(nxt_pose, dtype=np.float64)
                if not np.all(np.isfinite(nxt_arr)):
                    break
                try:
                    nxt_g = float(nxt_ph.get("gripper", 1.0))
                except Exception:
                    break
                if not (0.0 <= nxt_g <= 1.0):
                    break
                if nxt_g < 0.5:
                    found_close_pos = nxt_arr[:3]
                    found_close_rpy = nxt_arr[3:6]
                    break
                if float(np.linalg.norm(nxt_arr[:2] - pos_vec[:2])) > 0.25:
                    break
            if found_close_pos is not None and found_close_rpy is not None:
                for idle_arm in self._arm_order:
                    if idle_arm in hold_arms:
                        continue
                    ok_cur_i, _, _ = self._check_arm_ik_reachable(
                        idle_arm,
                        pos_vec,
                        rpy_vec,
                        allow_radial_tilt=True,
                        radial_tilt_degs=UNLOADED_RADIAL_TILT_DEGS,
                    )
                    if not ok_cur_i:
                        continue
                    ok_cls_i, _, _ = self._check_arm_ik_reachable(
                        idle_arm,
                        found_close_pos,
                        found_close_rpy,
                        allow_radial_tilt=True,
                        radial_tilt_degs=UNLOADED_RADIAL_TILT_DEGS,
                    )
                    if ok_cls_i:
                        return False
            # For an `already_resolved_single` re-preview of a phase popped from an earlier multi-phase
            # preview, verify whether the remaining validated `_previewed_phases` tail structurally
            # continues immediately to a closing grasp (`g < 0.5`) on `already_res_arm`.
            if (
                already_res_arm is not None
                and already_res_arm not in hold_arms
                and self._previewed_phases
            ):
                for tail_e in self._previewed_phases:
                    if bool(tail_e.get("from_already_resolved_single", False)):
                        continue
                    if str(tail_e.get("chosen_arm", "")) != already_res_arm:
                        break
                    if bool(tail_e.get("is_release", False)):
                        break
                    if float(tail_e.get("gripper", 1.0)) < 0.5:
                        return False
                    if float(np.linalg.norm(tail_e["pos"][:2] - pos_vec[:2])) > 0.25:
                        break
            return True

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
                return _reject(f"Phase {idx} ({pname}): gripper={gval:.3f} out of [0.0, 1.0] range.")

            x, y, z, roll, pitch, yaw = arr.tolist()
            clearance_err = self.check_local_clearance(x, y, z, z_floor)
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
            rpy = arr[3:6]
            ph_allow_sym = bool(ph.get("allow_jaw_symmetry", True))
            ph_allow_tilt_raw = ph.get("allow_radial_tilt", None)
            ph_allow_tilt_opt: Optional[bool] = None if ph_allow_tilt_raw is None else bool(ph_allow_tilt_raw)

            already_resolved_single = False
            lr_match_arm: Optional[str] = None
            if len(phases) == 1 and idx == 0 and last_res_single is not None:
                lr_arm, lr_pos, lr_rpy, lr_g, lr_used_sym, lr_used_tilt, _, lr_pid, lr_phid = last_res_single
                if (
                    lr_arm in self._arms
                    and float(np.linalg.norm(pos_f - lr_pos)) <= 0.005
                    and abs(float(gval) - lr_g) <= 0.15
                    and (ph_allow_sym or not lr_used_sym)
                    and (ph_allow_tilt_opt is not False or not lr_used_tilt)
                ):
                    R_in_lr = R.from_euler("xyz", rpy).as_matrix()
                    R_lr = R.from_euler("xyz", lr_rpy).as_matrix()
                    if float(np.linalg.norm(_rotmat_to_rotvec_fast(R_in_lr @ R_lr.T))) <= 1e-2:
                        already_resolved_single = True
                        lr_match_arm = lr_arm
                        lr_match_plan_id = int(lr_pid)
                        lr_match_phase_id = int(lr_phid)

            rel_hold_arms = set(sim_holding_arms)
            if len(phases) == 1 and self._pending_closed_chain_arm in self._arms:
                rel_hold_arms.add(str(self._pending_closed_chain_arm))
            is_release_ph = _infer_phase_is_release(
                idx,
                ph,
                pos_f,
                rpy,
                gval,
                rel_hold_arms if already_resolved_single else sim_holding_arms,
                already_res_arm=lr_match_arm if already_resolved_single else None,
            )
            if already_resolved_single and lr_match_arm is not None:
                approved_already_resolved_single = True
                chosen_arm = lr_match_arm
                if is_release_ph and rel_hold_arms and chosen_arm not in rel_hold_arms:
                    # Reject empty-arm pre-resolved release & roll back `_pre_resolve_arm_snapshot` (Audit R28 #918 B1 / R30 #943 B1).
                    return _reject(
                        f"Phase {idx} ({pname}): cannot assign release to empty arm '{chosen_arm}' "
                        f"while holding arm(s) {sorted(rel_hold_arms)} remain closed."
                    )
                if (not is_release_ph) and gval >= 0.5 and chosen_arm in rel_hold_arms:
                    # Hard payload preservation (Audit R31 B1): non-release open command forbidden on holding arm!
                    return _reject(
                        f"Phase {idx} ({pname}): payload preservation forbids non-release open command "
                        f"(g={gval:.2f}) on holding arm '{chosen_arm}'; use an idle arm or explicit release."
                    )
            elif len(self._arm_order) > 1:
                chosen_arm = self.select_arm_for_target(
                    pos_f,
                    rpy,
                    gripper=gval,
                    cur_arm=sim_active_arm,
                    holding_arms=sim_holding_arms,
                    grasp_rot_offsets=sim_rot_offsets,
                    tcp_pos_override=sim_arm_tcp,
                    ik_seeds=ik_seeds,
                    allow_jaw_symmetry=ph_allow_sym,
                    allow_radial_tilt=ph_allow_tilt_opt,
                    is_release=is_release_ph,
                )
            else:
                chosen_arm = sim_active_arm

            # Hard payload-preservation routing invariant (Audit R31 B1):
            # whenever `not is_release_ph` and `gval >= 0.5`, a holding arm MUST NEVER be commanded open!
            if (not is_release_ph) and gval >= 0.5 and chosen_arm in sim_holding_arms:
                return _reject(
                    f"Phase {idx} ({pname}): payload preservation forbids non-release open command "
                    f"(g={gval:.2f}) on holding arm '{chosen_arm}'; assign an idle arm or issue an explicit release."
                )

            is_arm_loaded = bool(chosen_arm in sim_holding_arms)
            # Unloaded parallel-jaw symmetry is disabled once holding; bounded <=14-deg TCP-centered
            # ergonomic wrist-pitch relief (LOADED_RADIAL_TILT_DEGS) relieves 6-DoF ARX-5 reach saturation
            # on midline carries while preserving exact 0-deg upright placement on the table.
            allow_sym = bool((not is_arm_loaded) and ph_allow_sym)
            if already_resolved_single:
                # Single post-resolve phase from `resolve_reachable_pose()` (loaded or unloaded)
                # already carries its exact pinned arm & resolved orientation; validate strictly
                # as-is on that exact arm with zero double-rotation, zero stacked tilt, and zero arm swap!
                req_rpy = rpy
                cand_rpys = [req_rpy]
                allow_tilt = False
                tilt_degs = ()
            elif is_arm_loaded:
                req_rpy = apply_local_rot_offset_rpy(rpy, sim_rot_offsets.get(chosen_arm))
                cand_rpys = [req_rpy]
                allow_tilt = True if ph_allow_tilt_opt is None else bool(ph_allow_tilt_opt)
                tilt_degs = LOADED_RADIAL_TILT_DEGS if allow_tilt else ()
            else:
                cand_rpys = [rpy] + ([flip_parallel_jaw_180_rpy(rpy)] if allow_sym else [])
                allow_tilt = bool(allow_sym) if ph_allow_tilt_opt is None else bool(ph_allow_tilt_opt)
                # Unloaded motion (including pre-lift closing grasp onto a table-supported object)
                # uses `UNLOADED_RADIAL_TILT_DEGS` identically in preview & resolve (0 deg first; #928 §1);
                # post-closure held carries enforce strict `LOADED_RADIAL_TILT_DEGS` (<=14 deg).
                tilt_degs = UNLOADED_RADIAL_TILT_DEGS if allow_tilt else ()

            ok = False
            err = 999.0
            q_out: Optional[np.ndarray] = None
            achieved_rpy = cand_rpys[0]
            for cand_rpy in cand_rpys:
                ok_c, err_c, q_c, ach_c = self._check_arm_ik_reachable_with_rpy(
                    chosen_arm,
                    pos_f,
                    cand_rpy,
                    seed_qpos=ik_seeds.get(chosen_arm),
                    allow_radial_tilt=allow_tilt,
                    radial_tilt_degs=tilt_degs,
                )
                if err_c < err:
                    err = err_c
                if ok_c:
                    ok, err, q_out, achieved_rpy = ok_c, err_c, q_c, ach_c
                    break

            if (
                not ok
                and not is_arm_loaded
                and not is_release_ph
                and not already_resolved_single
                and len(self._arm_order) > 1
            ):
                for alt_arm in self._arm_order:
                    if alt_arm == chosen_arm or alt_arm in sim_holding_arms:
                        continue
                    for cand_rpy in cand_rpys:
                        ok2, err2, q_out2, ach2 = self._check_arm_ik_reachable_with_rpy(
                            alt_arm,
                            pos_f,
                            cand_rpy,
                            seed_qpos=ik_seeds.get(alt_arm),
                            allow_radial_tilt=allow_tilt,
                            radial_tilt_degs=tilt_degs,
                        )
                        if err2 < err:
                            err = err2
                        if ok2:
                            chosen_arm, ok, err, q_out, achieved_rpy = alt_arm, ok2, err2, q_out2, ach2
                            break
                    if ok:
                        break
            if not ok:
                handoff_hint = ""
                if is_arm_loaded and len(self._arm_order) > 1:
                    for alt_arm in self._arm_order:
                        if alt_arm == chosen_arm or alt_arm in sim_holding_arms:
                            continue
                        ok_alt, _, _ = self._check_arm_ik_reachable(
                            alt_arm,
                            pos_f,
                            rpy,
                            allow_radial_tilt=True,
                            radial_tilt_degs=LOADED_RADIAL_TILT_DEGS,
                        )
                        if ok_alt:
                            handoff_hint = (
                                f" (holding arm '{chosen_arm}' cannot reach target; "
                                f"target is within kinematic reach of '{alt_arm}')"
                            )
                            break
                return _reject(
                    f"Phase {idx} ({pname}): IK unreachable for target [{x:.3f},{y:.3f},{z:.3f}] "
                    f"(min_pos_err={err:.3f}m){handoff_hint}."
                )
            # Typed operation classification (`free_move` | `grasp_close` | `loaded_carry` | `release`; Audit R31 B4)
            eff_loaded_for_op = bool(
                is_arm_loaded
                or (already_resolved_single and chosen_arm in rel_hold_arms)
            )
            start_pos_cur = sim_arm_tcp[chosen_arm].copy()
            start_g_cur = float(sim_arm_grip.get(chosen_arm, 1.0))
            pname_l = pname.strip().lower()
            explicit_op_type = ph.get("op_type")
            explicit_req_hold = ph.get("requires_holding")
            explicit_exp_hold = ph.get("expect_holding")
            if explicit_op_type is not None:
                ph_op_type = str(explicit_op_type).strip().lower()
                ph_requires_holding = (
                    bool(explicit_req_hold)
                    if explicit_req_hold is not None
                    else bool(ph_op_type == "loaded_carry")
                )
            elif is_release_ph:
                ph_op_type = "release"
                ph_requires_holding = bool(explicit_req_hold) if explicit_req_hold is not None else False
            elif gval <= 0.15:
                if explicit_exp_hold is False or explicit_req_hold is False:
                    ph_op_type = "free_move"
                    ph_requires_holding = False
                elif eff_loaded_for_op:
                    ph_op_type = "loaded_carry"
                    ph_requires_holding = True
                elif (
                    explicit_exp_hold is True
                    or pname_l in ("grasp", "close", "pick", "grip")
                    or (
                        start_g_cur >= 0.5
                        and pname_l not in ("approach", "press", "push", "click", "touch", "poke", "retreat")
                    )
                ):
                    ph_op_type = "grasp_close"
                    ph_requires_holding = bool(explicit_req_hold) if explicit_req_hold is not None else False
                else:
                    ph_op_type = "free_move"
                    ph_requires_holding = bool(explicit_req_hold) if explicit_req_hold is not None else False
            else:
                ph_op_type = "free_move"
                ph_requires_holding = bool(explicit_req_hold) if explicit_req_hold is not None else False

            # Hard loaded-carry precondition check (Audit R31 B4): `loaded_carry` / `requires_holding=True`
            # strictly requires verified valid-encoder holding (or an earlier `grasp_close` in the same
            # batch / pending close chain in `async_3clock`) — NEVER satisfied by invalid finger width or empty jaws!
            if ph_op_type == "loaded_carry" or ph_requires_holding:
                strict_ready = bool(
                    chosen_arm in sim_strict_holding_arms
                    or (already_resolved_single and chosen_arm == self._pending_closed_chain_arm)
                )
                if not strict_ready:
                    return _reject(
                        f"Phase {idx} ({pname}): loaded_carry/requires_holding rejected on arm '{chosen_arm}' "
                        f"without verified valid-encoder grasp (gripper_width_valid=True required)."
                    )

            is_contact_bar = self._is_contact_barrier_phase(pname, start_pos_cur, pos_f)
            explicit_ab_raw = ph.get("allow_blend", None)
            explicit_ab_opt: Optional[bool] = None if explicit_ab_raw is None else bool(explicit_ab_raw)

            pending_previewed.append(
                {
                    "pos": pos_f.copy(),
                    "start_pos": start_pos_cur,
                    "rpy": rpy.copy(),
                    "start_gripper": start_g_cur,
                    "gripper": float(gval),
                    "allow_sym": bool(ph_allow_sym),
                    "allow_tilt": bool(allow_tilt),
                    "max_tilt_deg": float(max(tilt_degs) if (allow_tilt and tilt_degs) else 0.0),
                    "chosen_arm": str(chosen_arm),
                    "achieved_rpy": np.asarray(achieved_rpy, dtype=np.float64)[:3].copy(),
                    "loaded": bool(eff_loaded_for_op),
                    "is_release": bool(is_release_ph),
                    "op_type": ph_op_type,
                    "requires_holding": bool(ph_requires_holding),
                    "is_contact_barrier": bool(is_contact_bar),
                    "explicit_allow_blend": explicit_ab_opt,
                    "allow_blend": False,
                }
            )
            sim_active_arm = chosen_arm
            ik_seeds[chosen_arm] = q_out
            sim_arm_tcp[chosen_arm] = pos_f.copy()
            sim_arm_grip[chosen_arm] = float(gval)
            # Synchronize closing-grasp threshold (`<= 0.15`) with `resolve_reachable_pose()` (Audit R26 #897 B5).
            if gval <= 0.15 and ph_op_type in ("grasp_close", "loaded_carry"):
                if chosen_arm not in sim_holding_arms:
                    R_req_g = R.from_euler("xyz", rpy).as_matrix()
                    R_ach_g = R.from_euler("xyz", achieved_rpy).as_matrix()
                    R_off = R_req_g.T @ R_ach_g
                    off_ang = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_off)))
                    sim_rot_offsets[chosen_arm] = R_off if off_ang > 0.05 else None
                sim_holding_arms.add(chosen_arm)
                sim_strict_holding_arms.add(chosen_arm)
            elif gval >= 0.5 and is_release_ph:
                # Only discard simulated holding ownership on an authorized release (Audit R31 B1)!
                sim_holding_arms.discard(chosen_arm)
                sim_strict_holding_arms.discard(chosen_arm)
                sim_rot_offsets[chosen_arm] = None

        # Separate candidate preview staging from committed `_pinned_phase_queue` & pending grasp chain;
        # stamp explicit `(plan_id, phase_id)` + typed `allow_blend` strictly after ALL phases pass (#976).
        if approved_already_resolved_single and last_res_single is not None:
            self._last_resolved_loaded_pose = last_res_single
            head_e = dict(pending_previewed[0])
            head_e["plan_id"] = int(lr_match_plan_id) if lr_match_plan_id is not None else int(self._active_plan_id)
            head_e["phase_id"] = int(lr_match_phase_id) if lr_match_phase_id is not None else int(self._phase_id_counter)
            head_e["from_already_resolved_single"] = True
            # Stamp caller's single phase dict with the exact pinned `(plan_id, phase_id)`!
            if isinstance(phases[0], dict):
                phases[0]["_plan_id"] = int(head_e["plan_id"])
                phases[0]["_phase_id"] = int(head_e["phase_id"])
            # Update matching pinned queue entry's typed semantics (`op_type`, `requires_holding`,
            # `is_contact_barrier`, `explicit_allow_blend`) and recompute predecessor's `allow_blend`!
            for q_idx, qe in enumerate(self._pinned_phase_queue):
                if (
                    qe.get("plan_id") == head_e["plan_id"]
                    and qe.get("phase_id") == head_e["phase_id"]
                ):
                    qe["op_type"] = head_e["op_type"]
                    qe["requires_holding"] = bool(head_e["requires_holding"])
                    qe["is_release"] = bool(head_e["is_release"])
                    qe["is_contact_barrier"] = bool(head_e["is_contact_barrier"])
                    qe["explicit_allow_blend"] = head_e["explicit_allow_blend"]
                    qe["allow_blend"] = False
                    if q_idx > 0:
                        prev_qe = self._pinned_phase_queue[q_idx - 1]
                        prev_qe["allow_blend"] = self._compute_pair_allow_blend(prev_qe, qe)
                    break
            lr_popped_preview = bool(last_res_single[6])
            if (not lr_popped_preview) and self._previewed_phases:
                e0 = self._previewed_phases[0]
                if (
                    float(np.linalg.norm(e0["pos"] - head_e["pos"])) <= 0.005
                    and abs(float(e0["gripper"]) - float(head_e["gripper"])) <= 0.15
                ):
                    self._previewed_phases = [head_e] + self._previewed_phases[1:]
                else:
                    self._previewed_phases = [head_e] + list(self._previewed_phases)
            else:
                self._previewed_phases = [head_e] + list(self._previewed_phases)
        else:
            # Transactional allocation of monotonic `(plan_id, phase_id)` & explicit per-pair `allow_blend`
            self._plan_id_counter += 1
            new_plan_id = int(self._plan_id_counter)
            for i_e, pe in enumerate(pending_previewed):
                self._phase_id_counter += 1
                pe["plan_id"] = new_plan_id
                pe["phase_id"] = int(self._phase_id_counter)
                if i_e + 1 < len(pending_previewed):
                    pe["allow_blend"] = self._compute_pair_allow_blend(pe, pending_previewed[i_e + 1])
                else:
                    pe["allow_blend"] = False
                if isinstance(phases[i_e], dict):
                    phases[i_e]["_plan_id"] = int(pe["plan_id"])
                    phases[i_e]["_phase_id"] = int(pe["phase_id"])
            self._previewed_phases = pending_previewed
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
        allow_radial_tilt: Optional[bool] = None,
        *,
        is_release: Optional[bool] = None,
        plan_id: Optional[int] = None,
        phase_id: Optional[int] = None,
    ) -> List[np.ndarray]:
        """Generate SI-unit time-parameterized Cartesian TCP waypoints from physical speeds."""
        tgt_raw = np.asarray(target_pose, dtype=np.float64).copy()
        g_eff = 1.0 if gripper is None else float(np.clip(float(gripper), 0.0, 1.0))

        # Consume single-shot immediately-preceding resolve_reachable_pose() result explicitly inside
        # interpolate_40hz so non-OTG `resolve_reachable_pose() -> interpolate_40hz()` never double-composes
        # grasp offset, while direct external `resolve_reachable_pose(raw_pose)` calls NEVER skip offset
        # composition via pose-equality guessing (Audit R26 #897 B3 / R27 #908 B5).
        already_res_interp = False
        lr_prev = self._last_resolved_loaded_pose
        eff_pid = plan_id
        eff_phid = phase_id
        if lr_prev is not None and tgt_raw.size >= 6 and np.all(np.isfinite(tgt_raw[:6])):
            lr_arm, lr_pos, lr_rpy, lr_g, _, _, _, lr_pid, lr_phid = lr_prev
            if (
                lr_arm in self._arms
                and float(np.linalg.norm(tgt_raw[:3] - lr_pos)) <= 0.005
                and abs(g_eff - float(lr_g)) <= 0.15
            ):
                R_in_i = R.from_euler("xyz", tgt_raw[3:6]).as_matrix()
                R_lr_i = R.from_euler("xyz", lr_rpy).as_matrix()
                if float(np.linalg.norm(_rotmat_to_rotvec_fast(R_in_i @ R_lr_i.T))) <= 1e-2:
                    already_res_interp = True
                    if eff_pid is None:
                        eff_pid = int(lr_pid)
                    if eff_phid is None:
                        eff_phid = int(lr_phid)
                    self._last_resolved_loaded_pose = None

        existing_pin_meta: Optional[Dict[str, Any]] = None
        if already_res_interp and eff_pid is not None and eff_phid is not None:
            for qe_m in reversed(self._pinned_phase_queue):
                if qe_m.get("plan_id") == int(eff_pid) and qe_m.get("phase_id") == int(eff_phid):
                    existing_pin_meta = dict(qe_m)
                    break

        resolved = self.resolve_reachable_pose(
            tgt_raw,
            gripper=g_eff,
            allow_jaw_symmetry=allow_jaw_symmetry,
            allow_radial_tilt=allow_radial_tilt,
            is_release=(
                is_release
                if is_release is not None
                else (bool(existing_pin_meta["is_release"]) if existing_pin_meta is not None else None)
            ),
            plan_id=eff_pid,
            phase_id=eff_phid,
            op_type=(str(existing_pin_meta["op_type"]) if existing_pin_meta is not None else None),
            requires_holding=(
                bool(existing_pin_meta["requires_holding"]) if existing_pin_meta is not None else None
            ),
            allow_blend=(bool(existing_pin_meta["allow_blend"]) if existing_pin_meta is not None else None),
            _already_resolved=already_res_interp,
        )
        if resolved is None:
            raise ValueError(
                f"interpolate_40hz: target pose {tgt_raw.tolist()!r} is kinematically unreachable "
                f"(allow_jaw_symmetry={allow_jaw_symmetry!r}, allow_radial_tilt={allow_radial_tilt!r})."
            )
        if self._pinned_phase_queue:
            latest_pin = dict(self._pinned_phase_queue[-1])
            if existing_pin_meta is not None:
                latest_pin["is_contact_barrier"] = bool(existing_pin_meta.get("is_contact_barrier", True))
                latest_pin["explicit_allow_blend"] = existing_pin_meta.get("explicit_allow_blend")
            owner = str(latest_pin["arm"])
        else:
            latest_pin = None
            owner = self._active_arm
        # Synchronous interpolate_40hz commits directly without a subsequent gateway_preview;
        # clear pre-resolve rollback snapshot so a later unrelated preview rejection never rolls back past it.
        self._pre_resolve_arm_snapshot = None
        if owner != self._active_arm:
            self._switch_active_arm(owner)
        tgt = np.asarray(resolved, dtype=np.float64).copy()
        cur_pos, R_cur = self._get_arm_tcp_pos_and_mat(owner)
        if latest_pin is not None:
            # Anchor retained synchronous pin to the owner's LIVE measured start TCP (Audit R28 #918 B2)
            # so a re-resolved interpolate_40hz call never leaves a zero-length pin `p0 == p1`!
            latest_pin["p0"] = cur_pos.copy()
            latest_pin["start_rpy"] = np.asarray(rot_to_euler_xyz_canonical(R_cur), dtype=np.float64)
            latest_pin["active"] = False
            latest_pin["reached"] = False
            latest_pin["blend_ready"] = False
            self._pinned_phase_queue = [latest_pin]
            if latest_pin.get("plan_id") is not None:
                self._active_plan_id = int(latest_pin["plan_id"])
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
        if not self._is_arm_carrying_payload(prev_arm):
            self._arm_parking[prev_arm] = True
        else:
            self._arm_parking[prev_arm] = False
        self._arm_parking[new_arm] = False
        self._active_arm = new_arm

    def _solve_arm_ik_for_step(
        self,
        arm_key: str,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        gripper_norm: float,
        *,
        allow_jaw_symmetry: Optional[bool] = None,
        allow_radial_tilt: bool = False,
        radial_tilt_degs: Tuple[float, ...] = UNLOADED_RADIAL_TILT_DEGS,
    ) -> Tuple[np.ndarray, bool, np.ndarray, bool]:
        """Solve pure robot URDF damped-least-squares IK (unloaded pi-symmetry; radial tilt opt-in for resolver only)."""
        cur_q = self._backend.get_arm_state(arm_key)["qpos"]
        eff_rpy = np.asarray(target_rpy, dtype=np.float64).reshape(3)
        allow_sym = (
            bool(not (self._is_arm_holding(arm_key) or self._holding_or_releasing.get(arm_key, False)))
            if allow_jaw_symmetry is None
            else bool(allow_jaw_symmetry)
        )
        # Keep radial wrist-pitch tilts strictly opt-in (resolve_reachable_pose only — exact 0 deg
        # always tried first; step_controller NEVER independently tilts the requested approach axis!).
        use_tilt = bool(allow_radial_tilt and radial_tilt_degs)

        # 1. Exact requested orientation (and symmetric 180-deg parallel-jaw branch ONLY when unloaded):
        # evaluate exact-pitch candidates and pick minimum joint-space travel solution.
        cand_entries: List[Tuple[np.ndarray, bool]] = [(eff_rpy, False)]
        if allow_sym:
            cand_entries.append((flip_parallel_jaw_180_rpy(eff_rpy), True))
        best_ok = False
        best_err = 999.0
        best_q = cur_q.copy()
        best_rpy = eff_rpy
        best_flipped = False
        best_cost = float("inf")
        for idx_c, (cand_rpy, is_flip) in enumerate(cand_entries):
            p_l6_b, R_l6_b = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, cand_rpy)
            with self._ik_lock:
                ok, err_c, q_dls = self._kinematics[arm_key].solve_ik_link6_base(
                    p_l6_b, R_l6_b, seed_qpos=cur_q, max_iters=28, rot_weight=0.40
                )
            if ok and np.all(np.isfinite(q_dls)):
                dq_norm = float(np.linalg.norm(q_dls - cur_q))
                # Small 0.15 rad tie-break favors exact requested branch when joint travel is comparable
                cost = dq_norm + (0.15 if idx_c > 0 else 0.0) + 25.0 * err_c
                if (not best_ok) or (cost < best_cost):
                    best_ok, best_err, best_q, best_rpy, best_flipped, best_cost = (
                        True,
                        err_c,
                        q_dls.copy(),
                        cand_rpy,
                        is_flip,
                        cost,
                    )
        if best_ok and best_err <= 0.008:
            self._last_exec_jaw_flipped[arm_key] = bool(best_flipped)
            return best_q, True, best_rpy, bool(best_flipped)

        # 2. General 6-DoF minimal radial wrist-pitch tilt fallback (opt-in resolver only; relieves reach/joint4 saturation).
        # Score ALL parallel-jaw branches at each tilt tier by minimum joint travel `||q_t - cur_q||`
        # so consecutive phases never experience 180-deg wrist whiplash across tilt tiers (#878)!
        if use_tilt:
            for deg in radial_tilt_degs:
                tier_ok = False
                tier_err = 999.0
                tier_q = cur_q.copy()
                tier_rpy = eff_rpy
                tier_flipped = False
                tier_cost = float("inf")
                for idx_c, (base_rpy, is_flip) in enumerate(cand_entries):
                    for tilt_rpy in self._radial_wrist_tilt_candidates_rpy(
                        arm_key, target_pos_f, base_rpy, tilt_degs=(float(deg),)
                    ):
                        p_t, R_t = self._tcp_frame_to_arm_base_link6(arm_key, target_pos_f, tilt_rpy)
                        with self._ik_lock:
                            ok_t, err_t, q_t = self._kinematics[arm_key].solve_ik_link6_base(
                                p_t, R_t, seed_qpos=cur_q, max_iters=28, rot_weight=0.40
                            )
                        if ok_t and err_t < 0.012 and np.all(np.isfinite(q_t)):
                            dq_t = float(np.linalg.norm(q_t - cur_q))
                            cost_t = dq_t + (0.15 if idx_c > 0 else 0.0) + 25.0 * err_t
                            if (not tier_ok) or (cost_t < tier_cost):
                                tier_ok, tier_err, tier_q, tier_rpy, tier_flipped, tier_cost = (
                                    True,
                                    err_t,
                                    q_t.copy(),
                                    tilt_rpy,
                                    is_flip,
                                    cost_t,
                                )
                            if (not best_ok) or (cost_t < best_cost):
                                best_ok, best_err, best_q, best_rpy, best_flipped, best_cost = (
                                    True,
                                    err_t,
                                    q_t.copy(),
                                    tilt_rpy,
                                    is_flip,
                                    cost_t,
                                )
                if tier_ok and tier_err <= 0.008:
                    self._last_exec_jaw_flipped[arm_key] = bool(tier_flipped)
                    return tier_q, True, tier_rpy, bool(tier_flipped)

        self._last_exec_jaw_flipped[arm_key] = bool(best_flipped)
        return best_q, best_ok, best_rpy, bool(best_flipped)

    def _find_matching_previewed_phase(
        self,
        pos_f: np.ndarray,
        rpy: np.ndarray,
        g_norm: float,
        req_allow_sym: bool,
        req_allow_tilt: Optional[bool] = None,
        *,
        allow_already_resolved: bool = False,
        plan_id: Optional[int] = None,
        phase_id: Optional[int] = None,
    ) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
        """Locate the earliest preview-approved phase assignment without consuming it (Audit R27 #908 B3 / R31 #976)."""
        if not self._previewed_phases:
            return None, None
        if plan_id is not None and phase_id is not None:
            for idx, entry in enumerate(self._previewed_phases):
                if (not allow_already_resolved) and bool(entry.get("from_already_resolved_single", False)):
                    continue
                if entry.get("plan_id") == int(plan_id) and entry.get("phase_id") == int(phase_id):
                    if (not req_allow_sym) and bool(entry.get("allow_sym", True)):
                        continue
                    if req_allow_tilt is False and bool(entry.get("allow_tilt", True)):
                        continue
                    return idx, entry
        R_in = R.from_euler("xyz", rpy).as_matrix()
        for idx, entry in enumerate(self._previewed_phases):
            if (not allow_already_resolved) and bool(entry.get("from_already_resolved_single", False)):
                continue
            if float(np.linalg.norm(entry["pos"] - pos_f)) > 1e-3:
                continue
            if abs(float(entry["gripper"]) - g_norm) > 0.15:
                continue
            if (not req_allow_sym) and bool(entry.get("allow_sym", True)):
                continue
            if req_allow_tilt is False and bool(entry.get("allow_tilt", True)):
                continue
            R_e = R.from_euler("xyz", entry["rpy"]).as_matrix()
            R_a = R.from_euler("xyz", entry["achieved_rpy"]).as_matrix()
            ang_e = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_in @ R_e.T)))
            ang_a = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_in @ R_a.T)))
            if min(ang_e, ang_a) <= 1e-2:
                return idx, entry
        return None, None

    def resolve_reachable_pose(
        self,
        target_pose: Sequence[float],
        gripper: float = 1.0,
        allow_jaw_symmetry: Optional[bool] = None,
        allow_radial_tilt: Optional[bool] = None,
        *,
        is_release: Optional[bool] = None,
        _already_resolved: bool = False,
        plan_id: Optional[int] = None,
        phase_id: Optional[int] = None,
        op_type: Optional[str] = None,
        requires_holding: Optional[bool] = None,
        allow_blend: Optional[bool] = None,
    ) -> Optional[List[float]]:
        """Resolve closest kinematically achievable TCP pose (pure URDF IK + grasp jaw-parity preservation).

        Zero scene oracle: enforces calibrated floor & workcell bounds before any arm-ownership
        mutation, enforces hard payload preservation (`not is_release and g >= 0.5` forbids holding arms)
        and strict valid-encoder `loaded_carry`/`requires_holding` gating, verifies live URDF IK under
        exact independent `(allow_jaw_symmetry, allow_radial_tilt)` constraints (reusing preview-approved
        `(plan_id, phase_id, arm, achieved_rpy, op_type, allow_blend, is_release)` when live-feasible),
        snapshots prior arm + plan + `_previewed_phases` state BEFORE any pop/slice for atomic
        `gateway_preview` rollback, and fails closed (`None`) if no authorized arm can reach the target.
        """
        arr = np.asarray(target_pose, dtype=np.float64).reshape(-1)
        if arr.size < 6 or not np.all(np.isfinite(arr[:6])):
            # Preserve any existing valid queued phases & pending chain on candidate rejection (Audit R26 #897 B1).
            self._last_resolved_loaded_pose = None
            self._pre_resolve_arm_snapshot = None
            return None
        pos_f = arr[:3]
        rpy = arr[3:6]
        x_r, y_r, z_r = float(pos_f[0]), float(pos_f[1]), float(pos_f[2])
        if (
            self.check_local_clearance(x_r, y_r, z_r) is not None
            or not (self.workspace_x_bounds[0] <= x_r <= self.workspace_x_bounds[1])
            or not (self.workspace_y_bounds[0] <= y_r <= self.workspace_y_bounds[1])
            or z_r > (self.workspace_z_max + 1e-6)
        ):
            self._last_resolved_loaded_pose = None
            self._pre_resolve_arm_snapshot = None
            return None

        g_norm = float(np.clip(float(gripper), 0.0, 1.0))
        req_allow_sym = True if allow_jaw_symmetry is None else bool(allow_jaw_symmetry)
        req_allow_tilt_opt: Optional[bool] = None if allow_radial_tilt is None else bool(allow_radial_tilt)

        live_holding = {
            k
            for k in self._arm_order
            if self._is_arm_holding(k) or self._holding_or_releasing.get(k, False)
        }
        # In `async_3clock`, queued carry/release phases (`lift`/`move`/`descend`/`release`) are
        # pre-resolved right after `grasp` (`g<=0.15`) BEFORE physical finger closure finishes:
        # include `_pending_closed_chain_arm` in effective holding so pre-enqueued carry/release
        # phases preserve the exact same arm, 0-deg jaw parity, and <=14-deg loaded tilt cap (#878)!
        pending_arm = self._pending_closed_chain_arm if self._pending_closed_chain_arm in self._arms else None
        effective_holding = set(live_holding)
        effective_rot_offsets: Dict[str, Optional[np.ndarray]] = {
            k: self._grasp_rot_offset.get(k) for k in self._arm_order
        }
        if pending_arm is not None and pending_arm not in effective_holding:
            effective_holding.add(pending_arm)
            effective_rot_offsets[pending_arm] = self._pending_closed_chain_off

        preview_idx, preview_entry = self._find_matching_previewed_phase(
            pos_f,
            rpy,
            g_norm,
            req_allow_sym,
            req_allow_tilt=req_allow_tilt_opt,
            allow_already_resolved=bool(_already_resolved),
            plan_id=plan_id,
            phase_id=phase_id,
        )
        if preview_entry is not None:
            if allow_jaw_symmetry is None:
                req_allow_sym = bool(preview_entry.get("allow_sym", True))
            if allow_radial_tilt is None and "allow_tilt" in preview_entry:
                req_allow_tilt_opt = bool(preview_entry["allow_tilt"])
        eff_unloaded_tilt = req_allow_sym if req_allow_tilt_opt is None else bool(req_allow_tilt_opt)
        eff_loaded_tilt = True if req_allow_tilt_opt is None else bool(req_allow_tilt_opt)

        # Typed/structural release ownership parity (Audit R30 #943 B1 / R31 B1):
        # honor explicit `is_release`, else inherit validated `preview_entry["is_release"]`,
        # else fail-closed to `True` whenever any arm is holding and `g_norm >= 0.5`.
        if is_release is not None:
            eff_is_release = bool(is_release)
        elif preview_entry is not None and "is_release" in preview_entry:
            eff_is_release = bool(preview_entry["is_release"])
        elif effective_holding and g_norm >= 0.5:
            eff_is_release = True
        else:
            eff_is_release = False

        # Hard payload-preservation constraint (Audit R31 B1): non-release open command strictly forbids holding arms!
        forbid_holding_arms = bool((not eff_is_release) and g_norm >= 0.5)

        proj_cur_arm = (
            str(self._pinned_phase_queue[-1]["arm"]) if self._pinned_phase_queue else self._active_arm
        )
        proj_tcp_override: Optional[Dict[str, np.ndarray]] = None
        proj_rpy_override: Optional[Dict[str, np.ndarray]] = None
        if self._pinned_phase_queue:
            proj_tcp_override = {}
            proj_rpy_override = {}
            for k in self._arm_order:
                p_k, R_k = self._get_arm_tcp_pos_and_mat(k)
                proj_tcp_override[k] = p_k.copy()
                proj_rpy_override[k] = np.asarray(rot_to_euler_xyz_canonical(R_k), dtype=np.float64)
            for qe in self._pinned_phase_queue:
                q_arm = str(qe["arm"])
                if q_arm in proj_tcp_override:
                    proj_tcp_override[q_arm] = qe["p1"].copy()
                    if qe.get("rpy") is not None:
                        proj_rpy_override[q_arm] = np.asarray(qe["rpy"], dtype=np.float64)[:3].copy()

        preview_arm: Optional[str] = None
        if preview_entry is not None:
            cand_p_arm = str(preview_entry.get("chosen_arm", ""))
            if cand_p_arm in self._arms:
                # Never allow a stale preview entry to steal a holding arm on closed/release phases
                # OR command a holding arm open on a non-release phase (Audit R31 B1)!
                if not (
                    (self._active_arm in effective_holding and cand_p_arm != self._active_arm and g_norm < 0.5)
                    or (proj_cur_arm in effective_holding and cand_p_arm != proj_cur_arm and g_norm < 0.5)
                    or (eff_is_release and effective_holding and cand_p_arm not in effective_holding)
                    or (forbid_holding_arms and cand_p_arm in effective_holding)
                ):
                    preview_arm = cand_p_arm

        primary_arm = self.select_arm_for_target(
            pos_f,
            rpy,
            gripper=g_norm,
            cur_arm=proj_cur_arm,
            holding_arms=effective_holding,
            grasp_rot_offsets=effective_rot_offsets,
            tcp_pos_override=proj_tcp_override,
            allow_jaw_symmetry=req_allow_sym,
            allow_radial_tilt=req_allow_tilt_opt,
            is_release=eff_is_release,
        )
        primary_loaded = bool(primary_arm in effective_holding)

        candidate_arms: List[str] = []
        if (
            preview_arm is not None
            and (not primary_loaded or preview_arm == primary_arm)
            and (not (eff_is_release and effective_holding) or preview_arm in effective_holding)
            and (not (forbid_holding_arms and preview_arm in effective_holding))
        ):
            candidate_arms.append(preview_arm)
        if primary_arm not in candidate_arms and not (forbid_holding_arms and primary_arm in effective_holding):
            candidate_arms.append(primary_arm)
        if not primary_loaded and not (eff_is_release and effective_holding) and len(self._arm_order) > 1:
            for alt_arm in self._arm_order:
                if alt_arm not in candidate_arms and alt_arm not in effective_holding:
                    candidate_arms.append(alt_arm)

        if not candidate_arms:
            self._last_resolved_loaded_pose = None
            self._pre_resolve_arm_snapshot = None
            return None

        eff_plan_id: Optional[int] = (
            int(plan_id)
            if plan_id is not None
            else (
                int(preview_entry["plan_id"])
                if (preview_entry is not None and preview_entry.get("plan_id") is not None)
                else None
            )
        )
        eff_phase_id: Optional[int] = (
            int(phase_id)
            if phase_id is not None
            else (
                int(preview_entry["phase_id"])
                if (preview_entry is not None and preview_entry.get("phase_id") is not None)
                else None
            )
        )
        base_allow_blend = (
            bool(allow_blend)
            if allow_blend is not None
            else bool(preview_entry.get("allow_blend", False)) if preview_entry is not None else False
        )
        base_contact_barrier = (
            bool(preview_entry.get("is_contact_barrier", True)) if preview_entry is not None else True
        )
        base_explicit_ab: Optional[bool] = (
            bool(allow_blend)
            if allow_blend is not None
            else (preview_entry.get("explicit_allow_blend") if preview_entry is not None else None)
        )

        def _clone_entries(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out_list: List[Dict[str, Any]] = []
            for it in items:
                d_it = {}
                for kk, vv in it.items():
                    d_it[kk] = vv.copy() if isinstance(vv, np.ndarray) else vv
                out_list.append(d_it)
            return out_list

        def _make_pre_resolve_snapshot() -> Tuple[
            str,
            Dict[str, bool],
            List[Dict[str, Any]],
            Optional[str],
            Optional[np.ndarray],
            Dict[str, Optional[np.ndarray]],
            Dict[str, Optional[np.ndarray]],
            List[Dict[str, Any]],
            int,
            int,
            int,
        ]:
            return (
                self._active_arm,
                dict(self._arm_parking),
                _clone_entries(self._pinned_phase_queue),
                self._pending_closed_chain_arm,
                self._pending_closed_chain_off.copy()
                if self._pending_closed_chain_off is not None
                else None,
                {k: (v.copy() if v is not None else None) for k, v in self._last_unloaded_resolved_off.items()},
                {k: (v.copy() if v is not None else None) for k, v in self._grasp_step_rot_offset.items()},
                _clone_entries(self._previewed_phases),
                int(self._active_plan_id),
                int(self._plan_id_counter),
                int(self._phase_id_counter),
            )

        for cand_arm in candidate_arms:
            hold_or_rel = bool(cand_arm in effective_holding)
            already_res_cand = bool(_already_resolved)
            if op_type is not None:
                cand_op_type = str(op_type).strip().lower()
            elif preview_entry is not None and preview_entry.get("op_type") is not None:
                cand_op_type = str(preview_entry["op_type"]).strip().lower()
            elif eff_is_release:
                cand_op_type = "release"
            elif hold_or_rel and g_norm <= 0.15:
                cand_op_type = "loaded_carry"
            elif g_norm <= 0.15:
                cand_op_type = "grasp_close"
            else:
                cand_op_type = "free_move"

            if requires_holding is not None:
                cand_req_hold = bool(requires_holding)
            elif preview_entry is not None and "requires_holding" in preview_entry:
                cand_req_hold = bool(preview_entry["requires_holding"])
            else:
                cand_req_hold = bool(cand_op_type == "loaded_carry")

            # Hard loaded-carry precondition gate (Audit R31 B4): fail closed if arm does not have
            # verified valid-encoder live holding (or pending close in the active plan chain)!
            if cand_op_type == "loaded_carry" or cand_req_hold:
                if cand_arm != pending_arm and not self._is_arm_holding_strict(cand_arm):
                    continue

            if hold_or_rel:
                if already_res_cand:
                    # Explicit internal pass from `interpolate_40hz` on an already-resolved pose:
                    # validate strictly as-is with zero double-composition (`R @ F @ F`) (Audit R27 #908 B5).
                    req_rpy = rpy
                    _, ik_ok, eff_rpy, _ = self._solve_arm_ik_for_step(
                        cand_arm,
                        pos_f,
                        req_rpy,
                        g_norm,
                        allow_jaw_symmetry=False,
                        allow_radial_tilt=False,
                        radial_tilt_degs=(),
                    )
                else:
                    req_rpy = apply_local_rot_offset_rpy(rpy, effective_rot_offsets.get(cand_arm))
                    _, ik_ok, eff_rpy, _ = self._solve_arm_ik_for_step(
                        cand_arm,
                        pos_f,
                        req_rpy,
                        g_norm,
                        allow_jaw_symmetry=False,
                        allow_radial_tilt=eff_loaded_tilt,
                        radial_tilt_degs=LOADED_RADIAL_TILT_DEGS if eff_loaded_tilt else (),
                    )
                if (
                    not ik_ok
                    and (not already_res_cand)
                    and eff_loaded_tilt
                    and preview_entry is not None
                    and cand_arm == preview_arm
                    and bool(preview_entry.get("loaded", False))
                ):
                    p_rpy = preview_entry["achieved_rpy"]
                    R_req_l = R.from_euler("xyz", req_rpy).as_matrix()
                    R_pre_l = R.from_euler("xyz", p_rpy).as_matrix()
                    tilt_ang = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_req_l.T @ R_pre_l)))
                    if tilt_ang <= math.radians(max(LOADED_RADIAL_TILT_DEGS) + 0.5):
                        _, ik_ok, eff_rpy, _ = self._solve_arm_ik_for_step(
                            cand_arm,
                            pos_f,
                            p_rpy,
                            g_norm,
                            allow_jaw_symmetry=False,
                            allow_radial_tilt=False,
                        )
                if ik_ok:
                    # Snapshot state strictly BEFORE popping `_previewed_phases` so any preview rejection
                    # atomically restores `_previewed_phases` + plan counters alongside arm/queue state (Audit R30 #943 B3).
                    self._pre_resolve_arm_snapshot = _make_pre_resolve_snapshot()
                    popped_preview = False
                    if preview_idx is not None and preview_idx < len(self._previewed_phases):
                        self._previewed_phases = self._previewed_phases[preview_idx + 1 :]
                        popped_preview = True
                    if proj_tcp_override is not None and cand_arm in proj_tcp_override:
                        cur_arm_pos = proj_tcp_override[cand_arm].copy()
                        cur_arm_rpy = proj_rpy_override[cand_arm].copy() if proj_rpy_override is not None else None
                    else:
                        cur_arm_pos, cur_arm_R = self._get_arm_tcp_pos_and_mat(cand_arm)
                        cur_arm_rpy = np.asarray(rot_to_euler_xyz_canonical(cur_arm_R), dtype=np.float64)
                    pinned_e = self._pin_phase_arm(
                        cand_arm,
                        cur_arm_pos,
                        pos_f,
                        start_rpy=cur_arm_rpy,
                        resolved_rpy=eff_rpy,
                        start_gripper=float(
                            preview_entry.get("start_gripper", self._last_gripper_cmd.get(cand_arm, 1.0))
                            if preview_entry is not None
                            else self._last_gripper_cmd.get(cand_arm, 1.0)
                        ),
                        gripper=g_norm,
                        rot_offset=effective_rot_offsets.get(cand_arm),
                        was_holding=bool(cand_arm in live_holding),
                        planned_loaded=bool(cand_arm in effective_holding),
                        plan_id=eff_plan_id,
                        phase_id=eff_phase_id,
                        op_type=cand_op_type,
                        requires_holding=cand_req_hold,
                        allow_blend=base_allow_blend,
                        is_release=eff_is_release,
                        is_contact_barrier=base_contact_barrier,
                        explicit_allow_blend=base_explicit_ab,
                    )
                    if len(self._pinned_phase_queue) == 1:
                        # Single/head phase: safe to clear direct-step repeat offset & activate owner.
                        self._grasp_step_rot_offset[cand_arm] = None
                        if cand_arm != self._active_arm:
                            self._switch_active_arm(cand_arm)
                    if g_norm >= 0.5 and cand_arm == self._pending_closed_chain_arm:
                        self._pending_closed_chain_arm = None
                        self._pending_closed_chain_off = None
                    self._last_resolved_loaded_pose = (
                        cand_arm,
                        pos_f.copy(),
                        np.asarray(eff_rpy, dtype=np.float64)[:3].copy(),
                        float(g_norm),
                        False,
                        bool(eff_loaded_tilt),
                        popped_preview,
                        int(pinned_e["plan_id"]),
                        int(pinned_e["phase_id"]),
                    )
                    return [
                        float(pos_f[0]),
                        float(pos_f[1]),
                        float(pos_f[2]),
                        float(eff_rpy[0]),
                        float(eff_rpy[1]),
                        float(eff_rpy[2]),
                    ]
                continue

            # Unloaded closing grasp (`not holding`, `g<=0.15`) uses `UNLOADED_RADIAL_TILT_DEGS`
            # (0 deg tried first; ergonomic reach on far-edge x=0.53-0.72m objects, 100% parity with
            # gateway_preview; #928 §1) and latches realized `off_mat` onto `_pending_closed_chain_*`
            # so all subsequent carried phases enforce `<=14 deg` `LOADED_RADIAL_TILT_DEGS`!
            is_initial_close = bool(g_norm <= 0.15 and cand_op_type == "grasp_close")
            unloaded_degs = UNLOADED_RADIAL_TILT_DEGS if eff_unloaded_tilt else ()
            if already_res_cand:
                _, ik_ok, eff_rpy, _ = self._solve_arm_ik_for_step(
                    cand_arm,
                    pos_f,
                    rpy,
                    g_norm,
                    allow_jaw_symmetry=False,
                    allow_radial_tilt=False,
                    radial_tilt_degs=(),
                )
            else:
                _, ik_ok, eff_rpy, _ = self._solve_arm_ik_for_step(
                    cand_arm,
                    pos_f,
                    rpy,
                    g_norm,
                    allow_jaw_symmetry=req_allow_sym,
                    allow_radial_tilt=eff_unloaded_tilt,
                    radial_tilt_degs=unloaded_degs,
                )
            if (
                not ik_ok
                and (not already_res_cand)
                and preview_entry is not None
                and cand_arm == preview_arm
                and (not bool(preview_entry.get("loaded", False)))
                and (bool(preview_entry.get("allow_sym", True)) == req_allow_sym)
                and (bool(preview_entry.get("allow_tilt", True)) == eff_unloaded_tilt)
            ):
                p_rpy = preview_entry["achieved_rpy"]
                max_auth_deg = float(max(unloaded_degs)) if (eff_unloaded_tilt and unloaded_degs) else 0.0
                max_auth_rad = math.radians(max_auth_deg + 0.5)
                R_req_u0 = R.from_euler("xyz", rpy).as_matrix()
                R_pre_u0 = R.from_euler("xyz", p_rpy).as_matrix()
                axis_cos = float(np.clip(np.dot(R_req_u0[:, 2], R_pre_u0[:, 2]), -1.0, 1.0))
                axis_tilt = float(math.acos(axis_cos))
                so3_tilt = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_req_u0.T @ R_pre_u0)))
                if req_allow_sym:
                    R_req_u1 = R.from_euler("xyz", flip_parallel_jaw_180_rpy(rpy)).as_matrix()
                    so3_tilt = min(
                        so3_tilt,
                        float(np.linalg.norm(_rotmat_to_rotvec_fast(R_req_u1.T @ R_pre_u0))),
                    )
                if (
                    float(preview_entry.get("max_tilt_deg", max_auth_deg)) <= (max_auth_deg + 1e-6)
                    and axis_tilt <= max_auth_rad
                    and so3_tilt <= max_auth_rad
                ):
                    _, ik_ok, eff_rpy, _ = self._solve_arm_ik_for_step(
                        cand_arm,
                        pos_f,
                        p_rpy,
                        g_norm,
                        allow_jaw_symmetry=False,
                        allow_radial_tilt=False,
                    )
            if ik_ok:
                # Snapshot state strictly BEFORE popping `_previewed_phases` so any preview rejection
                # atomically restores `_previewed_phases` + plan counters alongside arm/queue state (Audit R30 #943 B3).
                self._pre_resolve_arm_snapshot = _make_pre_resolve_snapshot()
                popped_preview = False
                if preview_idx is not None and preview_idx < len(self._previewed_phases):
                    self._previewed_phases = self._previewed_phases[preview_idx + 1 :]
                    popped_preview = True
                # Record ONLY the explicit chosen IK branch transform `R_req.T @ R_eff` directly on the
                # queued phase entry so speculative tail resolutions never overwrite an earlier phase's
                # offset before physical closure (Audit R26 #897 B4).
                R_req_u = R.from_euler("xyz", rpy).as_matrix()
                R_eff_u = R.from_euler("xyz", eff_rpy).as_matrix()
                R_off_u = R_req_u.T @ R_eff_u
                ang_u = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_off_u)))
                off_mat = R_off_u if ang_u > 1e-4 else None
                if proj_tcp_override is not None and cand_arm in proj_tcp_override:
                    cur_arm_pos = proj_tcp_override[cand_arm].copy()
                    cur_arm_rpy = proj_rpy_override[cand_arm].copy() if proj_rpy_override is not None else None
                else:
                    cur_arm_pos, cur_arm_R = self._get_arm_tcp_pos_and_mat(cand_arm)
                    cur_arm_rpy = np.asarray(rot_to_euler_xyz_canonical(cur_arm_R), dtype=np.float64)
                pinned_e = self._pin_phase_arm(
                    cand_arm,
                    cur_arm_pos,
                    pos_f,
                    start_rpy=cur_arm_rpy,
                    resolved_rpy=eff_rpy,
                    start_gripper=float(
                        preview_entry.get("start_gripper", self._last_gripper_cmd.get(cand_arm, 1.0))
                        if preview_entry is not None
                        else self._last_gripper_cmd.get(cand_arm, 1.0)
                    ),
                    gripper=g_norm,
                    rot_offset=off_mat,
                    was_holding=False,
                    planned_loaded=False,
                    plan_id=eff_plan_id,
                    phase_id=eff_phase_id,
                    op_type=cand_op_type,
                    requires_holding=cand_req_hold,
                    allow_blend=base_allow_blend,
                    is_release=eff_is_release,
                    is_contact_barrier=base_contact_barrier,
                    explicit_allow_blend=base_explicit_ab,
                )
                if len(self._pinned_phase_queue) == 1:
                    self._last_unloaded_resolved_off[cand_arm] = off_mat
                    if cand_arm != self._active_arm:
                        self._switch_active_arm(cand_arm)
                if is_initial_close:
                    self._pending_closed_chain_arm = cand_arm
                    self._pending_closed_chain_off = off_mat.copy() if off_mat is not None else None
                self._last_resolved_loaded_pose = (
                    cand_arm,
                    pos_f.copy(),
                    np.asarray(eff_rpy, dtype=np.float64)[:3].copy(),
                    float(g_norm),
                    bool(req_allow_sym),
                    bool(eff_unloaded_tilt),
                    popped_preview,
                    int(pinned_e["plan_id"]),
                    int(pinned_e["phase_id"]),
                )
                return [
                    float(pos_f[0]),
                    float(pos_f[1]),
                    float(pos_f[2]),
                    float(eff_rpy[0]),
                    float(eff_rpy[1]),
                    float(eff_rpy[2]),
                ]

        # Candidate failed IK: leave existing `_pinned_phase_queue`, `_pending_closed_chain_*`,
        # and per-arm offsets intact (Audit R26 #897 B1).
        self._last_resolved_loaded_pose = None
        self._pre_resolve_arm_snapshot = None
        return None

    def _make_blocked_step_state(
        self, tgt_pos: np.ndarray, tgt_rpy: np.ndarray
    ) -> ControllerStepState:
        """Fail-closed stationary receipt (`advanced=False, ik_ok=False`, ZERO physics step & ZERO state mutation)."""
        active = self._active_arm
        cur_pos_b, cur_R_b = self._get_arm_tcp_pos_and_mat(active)
        R_tgt_b = R.from_euler("xyz", tgt_rpy).as_matrix()
        pos_err_b = float(np.linalg.norm(tgt_pos - cur_pos_b))
        rot_err_b = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_tgt_b @ cur_R_b.T)))
        st_b = self._backend.get_arm_state(active)
        gw_b = float(st_b["gripper_width_m"])
        gw_valid_b = bool(st_b.get("gripper_width_valid", True))
        max_w_b = self._max_gripper_width_for_arm(active)
        prev_g_b = float(self._last_gripper_cmd.get(active, 1.0))
        exp_w_b = self._expected_unloaded_gripper_width(active, prev_g_b)
        min_hold_w_b = (
            float(self.empty_grasp_width)
            if exp_w_b <= 1e-6
            else max(float(self.empty_grasp_width), exp_w_b + 0.004)
        )
        hold_hint_b = bool(
            prev_g_b <= 0.15 and gw_valid_b and (min_hold_w_b <= gw_b < (max_w_b - 0.004))
        )
        euler_b = rot_to_euler_xyz_canonical(cur_R_b)
        return ControllerStepState(
            pos_error=pos_err_b,
            rot_error=rot_err_b,
            force_exceeded=False,
            gripper_width_m=gw_b,
            tcp_pose=[
                round(float(cur_pos_b[0]), 5),
                round(float(cur_pos_b[1]), 5),
                round(float(cur_pos_b[2]), 5),
                round(float(euler_b[0]), 5),
                round(float(euler_b[1]), 5),
                round(float(euler_b[2]), 5),
            ],
            holding_object_hint=hold_hint_b,
            max_contact_force_n=0.0,
            advanced=False,
            ik_ok=False,
        )

    def step_controller(
        self,
        target_pose: Sequence[float],
        gripper: float,
        z_min: Optional[float] = None,
        allow_jaw_symmetry: bool = False,
        *,
        is_release: Optional[bool] = None,
        plan_id: Optional[int] = None,
        phase_id: Optional[int] = None,
    ) -> ControllerStepState:
        """Execute one closed-loop robot-only control tick toward `target_pose` + normalized `gripper`.

        Tracks the exact commanded `target_pose` orientation by default (`allow_jaw_symmetry=False`;
        `resolve_reachable_pose()` / `interpolate_40hz()` already resolve optimal unloaded symmetry
        once per phase when permitted, so `step_controller()` never silently flips a forbidden
        `allow_jaw_symmetry=False` orientation). While an admitted plan queue is active, requires
        explicit authorized `(plan_id, phase_id)` — missing/mismatched/unreached/unheld commands
        return a stationary blocked receipt (`advanced=False, ik_ok=False`) with ZERO step consumption
        and ZERO routing mutation (Audit R31 B1–B4 / #976).
        """
        if self._step_faulted:
            raise RuntimeError("env_step_faulted: refusing control tick after mid-step physics/encoder fault.")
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
        z_override = None if z_min is None else float(z_min)

        # Exact calibrated planar tabletop floor & workcell bounds on requested target
        clearance_err = self.check_local_clearance(
            float(tgt_pos[0]), float(tgt_pos[1]), float(tgt_pos[2]), min_z_override=z_override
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

        # Check episode step budget FIRST before mutating any pin queue, active-arm routing,
        # parking flags, or grasp ownership state (Audit R30 #943 B2).
        if int(self._sim_steps_total) >= int(self.step_lim):
            return self._make_blocked_step_state(tgt_pos, tgt_rpy)

        # Snapshot pre-step routing/pin queue so a backend budget rejection (`advanced is False`)
        # leaves ZERO pin/routing mutations behind (Audit R30 #943 B2).
        pre_step_active_arm = self._active_arm
        pre_step_active_plan_id = int(self._active_plan_id)
        pre_step_parking = dict(self._arm_parking)
        pre_step_queue = [
            {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in e.items()}
            for e in self._pinned_phase_queue
        ]

        auth_status, active_pin_entry = self._authorize_pinned_phase_step(
            plan_id=plan_id,
            phase_id=phase_id,
            gripper=g_norm,
        )
        if auth_status == "blocked":
            self._active_arm = pre_step_active_arm
            self._active_plan_id = pre_step_active_plan_id
            self._arm_parking = pre_step_parking
            self._pinned_phase_queue = pre_step_queue
            return self._make_blocked_step_state(tgt_pos, tgt_rpy)
        if auth_status == "ok" and active_pin_entry is not None:
            desired_arm = str(active_pin_entry["arm"])
        else:
            desired_arm = self.select_arm_for_target(
                tgt_pos,
                tgt_rpy,
                gripper=g_norm,
                allow_jaw_symmetry=bool(allow_jaw_symmetry),
                allow_radial_tilt=False,
                is_release=is_release,
            )
            # Hard payload preservation on direct unqueued steps (Audit R31 B1)
            if (is_release is False) and g_norm >= 0.5 and self._is_arm_carrying_payload(desired_arm):
                return self._make_blocked_step_state(tgt_pos, tgt_rpy)
        if desired_arm != self._active_arm:
            self._switch_active_arm(desired_arm)
        active = self._active_arm

        # Snapshot pre-step grasp/release ownership BEFORE mutating _last_gripper_cmd (prevents
        # 180-deg or tilt twist on grasp tick-2 and release tick-1!).
        prev_g_cmd = float(self._last_gripper_cmd.get(active, 1.0))
        was_holding = self._is_arm_holding(active)
        hold_or_rel_pre = bool(was_holding or self._holding_or_releasing.get(active, False))
        # When executing an already-resolved pinned phase entry, `tgt_rpy` already includes its
        # resolved carry orientation (never double-compose `_grasp_step_rot_offset`).
        pin_carries_resolved_rpy = False
        if active_pin_entry is not None and active_pin_entry.get("rpy") is not None:
            R_in_st = R.from_euler("xyz", tgt_rpy).as_matrix()
            R_pin_st = R.from_euler("xyz", active_pin_entry["rpy"]).as_matrix()
            if float(np.linalg.norm(_rotmat_to_rotvec_fast(R_in_st @ R_pin_st.T))) <= 0.12:
                pin_carries_resolved_rpy = True
        eff_in_rpy = (
            apply_local_rot_offset_rpy(tgt_rpy, self._grasp_step_rot_offset.get(active))
            if (hold_or_rel_pre and not pin_carries_resolved_rpy)
            else tgt_rpy
        )

        cur_q_act = np.asarray(self._backend.get_arm_state(active)["qpos"], dtype=np.float64)
        if cur_q_act.size < 6 or not np.all(np.isfinite(cur_q_act[:6])):
            self._step_faulted = True
            raise RuntimeError(f"non_finite_joint_encoder_state: {active}_arm qpos={cur_q_act!r}.")

        step_allow_sym = bool(allow_jaw_symmetry and not hold_or_rel_pre)
        q_des, ik_ok, eff_rpy, chosen_flipped = self._solve_arm_ik_for_step(
            active,
            tgt_pos,
            eff_in_rpy,
            g_norm,
            allow_jaw_symmetry=step_allow_sym,
            allow_radial_tilt=False,
        )

        # Transactional command preparation + post-clipped actual FK TCP floor verification:
        # if a curved joint-space arc dips slightly below z_floor while tgt_pos itself is legal,
        # re-project cleanly along a half-step or +2.5mm-lifted IK target (STILL strictly verifying
        # check_local_clearance on the exact committed FK TCP before accepting!).
        if ik_ok:
            q_cand = cur_q_act + np.clip(q_des - cur_q_act, -self.max_joint_step_rad, self.max_joint_step_rad)
            p_cmd_f = self._fk_tcp_pos_frame(active, q_cand)
            if self.check_local_clearance(
                float(p_cmd_f[0]), float(p_cmd_f[1]), float(p_cmd_f[2]), min_z_override=z_override
            ) is None:
                q_cmd = q_cand
                g_cmd_eff = g_norm
            else:
                accepted_reproj = False
                eff_floor_z = float(self.z_table_safe)
                if z_override is not None and math.isfinite(z_override):
                    eff_floor_z = max(eff_floor_z, z_override)
                for cand_try in (
                    cur_q_act + 0.5 * np.clip(q_des - cur_q_act, -self.max_joint_step_rad, self.max_joint_step_rad),
                ):
                    p_try = self._fk_tcp_pos_frame(active, cand_try)
                    if self.check_local_clearance(
                        float(p_try[0]), float(p_try[1]), float(p_try[2]), min_z_override=z_override
                    ) is None:
                        q_cmd = cand_try
                        g_cmd_eff = g_norm
                        accepted_reproj = True
                        break
                if not accepted_reproj and float(tgt_pos[2]) < eff_floor_z + 0.004:
                    lifted_pos = np.array([float(tgt_pos[0]), float(tgt_pos[1]), eff_floor_z + 0.0025], dtype=np.float64)
                    q_lift, ok_lift, eff_lift_rpy, lift_flipped = self._solve_arm_ik_for_step(
                        active,
                        lifted_pos,
                        eff_in_rpy,
                        g_norm,
                        allow_jaw_symmetry=step_allow_sym,
                        allow_radial_tilt=False,
                    )
                    if ok_lift:
                        q_try2 = cur_q_act + np.clip(q_lift - cur_q_act, -self.max_joint_step_rad, self.max_joint_step_rad)
                        p_try2 = self._fk_tcp_pos_frame(active, q_try2)
                        if self.check_local_clearance(
                            float(p_try2[0]), float(p_try2[1]), float(p_try2[2]), min_z_override=z_override
                        ) is None:
                            q_cmd = q_try2
                            eff_rpy = eff_lift_rpy
                            chosen_flipped = lift_flipped
                            g_cmd_eff = g_norm
                            accepted_reproj = True
                if not accepted_reproj:
                    ik_ok = False
                    q_cmd = cur_q_act.copy()
                    # Hold previous gripper command on IK failure (never drop held object mid-air!).
                    g_cmd_eff = prev_g_cmd
        else:
            q_cmd = cur_q_act.copy()
            g_cmd_eff = prev_g_cmd

        arm_targets: Dict[str, Tuple[np.ndarray, float]] = {active: (q_cmd, g_cmd_eff)}
        pending_idle_updates: Dict[str, Tuple[np.ndarray, float, Optional[bool]]] = {}

        for key in self._arm_order:
            if key == active:
                continue
            cur_q_idle = np.asarray(self._backend.get_arm_state(key)["qpos"], dtype=np.float64)
            if cur_q_idle.size < 6 or not np.all(np.isfinite(cur_q_idle[:6])):
                self._step_faulted = True
                raise RuntimeError(f"non_finite_joint_encoder_state: {key}_arm qpos={cur_q_idle!r}.")
            if ik_ok and self._arm_parking.get(key, False) and not self._is_arm_carrying_payload(key):
                home_q = self._arms[key]["init_qpos"]
                diff = home_q - cur_q_idle
                q_idle = cur_q_idle + np.clip(diff, -self.max_joint_step_rad, self.max_joint_step_rad)
                p_idle_f = self._fk_tcp_pos_frame(key, q_idle)
                if self.check_local_clearance(
                    float(p_idle_f[0]), float(p_idle_f[1]), float(p_idle_f[2]), min_z_override=z_override
                ) is None:
                    park_done = bool(float(np.max(np.abs(home_q - q_idle))) < 0.02)
                    arm_targets[key] = (q_idle, 1.0)
                    pending_idle_updates[key] = (q_idle.copy(), 1.0, False if park_done else None)
                else:
                    q_hold = self._last_target_qpos.get(key, cur_q_idle)
                    g_hold = float(self._last_gripper_cmd.get(key, 1.0))
                    arm_targets[key] = (q_hold, g_hold)
            else:
                if self._is_arm_carrying_payload(key):
                    self._arm_parking[key] = False
                q_hold = self._last_target_qpos.get(key, cur_q_idle)
                g_hold = float(self._last_gripper_cmd.get(key, 1.0))
                arm_targets[key] = (q_hold, g_hold)

        # Pre-step reservation BEFORE physics invocation so mid-step faults never leave uncounted
        # physics steps or desync `_sim_steps_total` from `take_action_cnt` (Audit R16 #615).
        gw_pre_by_arm: Dict[str, float] = {
            k: float(self._backend.get_arm_state(k)["gripper_width_m"]) for k in self._arm_order
        }
        self._sim_steps_total += 1
        try:
            advanced_raw = self._backend.apply_joint_targets(arm_targets)
        except BaseException:
            self._step_faulted = True
            raise
        advanced = bool(advanced_raw is not False)
        if not advanced:
            self._sim_steps_total -= 1
            self._active_arm = pre_step_active_arm
            self._active_plan_id = pre_step_active_plan_id
            self._arm_parking = pre_step_parking
            self._pinned_phase_queue = pre_step_queue
            active_pin_entry = None
            active = self._active_arm

        if advanced:
            # Commit controller bookkeeping strictly after actuator acknowledgement
            self._last_target_qpos[active] = q_cmd.copy()
            self._last_gripper_cmd[active] = g_cmd_eff
            for key, (q_i, g_i, park_flag) in pending_idle_updates.items():
                self._last_target_qpos[key] = q_i
                self._last_gripper_cmd[key] = g_i
                if park_flag is not None:
                    self._arm_parking[key] = park_flag
            # Clear `_last_resolved_loaded_pose` once this OTG step actually executes that resolved pose.
            if self._last_resolved_loaded_pose is not None:
                lr_a, lr_p, _, lr_g, _, _, _, _, _ = self._last_resolved_loaded_pose
                if (
                    lr_a == active
                    and float(np.linalg.norm(tgt_pos - lr_p)) <= 0.005
                    and abs(g_norm - float(lr_g)) <= 0.15
                ):
                    self._last_resolved_loaded_pose = None

        new_pos, new_R = self._get_arm_tcp_pos_and_mat(active)
        R_des = R.from_euler("xyz", eff_rpy).as_matrix()
        pos_error = float(np.linalg.norm(tgt_pos - new_pos))
        rot_error = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_des @ new_R.T)))
        st_post = self._backend.get_arm_state(active)
        gw = float(st_post["gripper_width_m"])
        gw_valid = bool(st_post.get("gripper_width_valid", True))
        max_w = self._max_gripper_width_for_arm(active)
        if advanced:
            self._last_gripper_delta_m[active] = abs(gw - gw_pre_by_arm.get(active, gw))
            for key in self._arm_order:
                if key == active:
                    continue
                gw_k = float(self._backend.get_arm_state(key)["gripper_width_m"])
                self._last_gripper_delta_m[key] = abs(gw_k - gw_pre_by_arm.get(key, gw_k))
        exp_w_act = self._expected_unloaded_gripper_width(active, g_cmd_eff)
        min_hold_w_act = (
            float(self.empty_grasp_width)
            if exp_w_act <= 1e-6
            else max(float(self.empty_grasp_width), exp_w_act + 0.004)
        )
        holding_hint = bool(
            g_cmd_eff <= 0.15 and gw_valid and (min_hold_w_act <= gw < (max_w - 0.004))
        )

        # Latch exact SO(3) grasp offset strictly from the EXPLICIT CHOSEN IK BRANCH TRANSFORM
        # (exact I when unflipped/untilted, diag(-1,-1,1) when 180-deg flipped, or resolver's explicit
        # tilt transform — NEVER from transient servo/interpolation tracking error `new_R`!).
        if advanced:
            if g_cmd_eff <= 0.15:
                jaw_settled_now = bool(
                    gw_valid
                    and (
                        float(self._last_gripper_delta_m.get(active, float("inf"))) < 0.0015
                        or gw < min_hold_w_act
                    )
                )
                if active == self._pending_closed_chain_arm and jaw_settled_now:
                    # Physical grip settled (either verified holding or empty): hand over ownership cleanly.
                    self._pending_closed_chain_arm = None
                    self._pending_closed_chain_off = None
                if gw_valid and gw < min_hold_w_act:
                    # Verified empty closed jaws (push/click pose, no held payload): clear payload locks.
                    self._holding_or_releasing[active] = False
                    self._grasp_rot_offset[active] = None
                    self._grasp_step_rot_offset[active] = None
                elif (not hold_or_rel_pre) and (
                    holding_hint or (prev_g_cmd >= 0.5 and (not gw_valid or gw >= min_hold_w_act))
                ):
                    step_branch_off = np.diag([-1.0, -1.0, 1.0]) if (ik_ok and chosen_flipped) else None
                    # Latch strictly from the active closing phase's own queued entry when pinned
                    # so speculative tail resolutions can never overwrite this grasp's offset (Audit R26 #897 B4).
                    if active_pin_entry is not None and str(active_pin_entry["arm"]) == active:
                        base_res_off = active_pin_entry.get("rot_offset")
                    else:
                        base_res_off = self._last_unloaded_resolved_off.get(active)
                    if base_res_off is not None and step_branch_off is not None:
                        R_comp = base_res_off @ step_branch_off
                        comp_ang = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_comp)))
                        self._grasp_rot_offset[active] = R_comp if comp_ang > 1e-4 else None
                    elif base_res_off is not None:
                        self._grasp_rot_offset[active] = base_res_off.copy()
                    else:
                        self._grasp_rot_offset[active] = step_branch_off.copy() if step_branch_off is not None else None
                    self._grasp_step_rot_offset[active] = (
                        step_branch_off.copy() if step_branch_off is not None else None
                    )
                    self._holding_or_releasing[active] = True
            elif g_cmd_eff >= 0.5:
                # Release transition: keep orientation & payload lock until physical finger encoders confirm
                # the jaws reached calibrated open aperture (or empty-closed), preventing twist-on-release
                # or premature open-gripper parking!
                exp_open_w = self._expected_unloaded_gripper_width(active, g_cmd_eff)
                fingers_released = bool(
                    (
                        gw_valid
                        and (
                            gw >= (max_w - 0.010)
                            or abs(gw - exp_open_w) <= 0.010
                            or gw < self.empty_grasp_width
                        )
                    )
                    or ((not gw_valid) and prev_g_cmd >= 0.5)
                )
                if fingers_released:
                    self._holding_or_releasing[active] = False
                    self._grasp_rot_offset[active] = None
                    self._grasp_step_rot_offset[active] = None
                    self._last_unloaded_resolved_off[active] = None
                    if active == self._pending_closed_chain_arm:
                        # Do NOT clear `_pending_closed_chain_*` on a preceding open `approach` tick while a
                        # queued closing phase (`gripper <= 0.15`) is still pending in `_pinned_phase_queue` (Audit R27 #908 B4)!
                        has_pending_close = any(
                            str(qe["arm"]) == active
                            and qe.get("gripper") is not None
                            and float(qe["gripper"]) <= 0.15
                            for qe in self._pinned_phase_queue
                        )
                        if not has_pending_close:
                            self._pending_closed_chain_arm = None
                            self._pending_closed_chain_off = None

        # Mark pinned head phase `reached=True` STRICTLY POST-ACTUATION, requiring BOTH `advanced`
        # AND `ik_ok` AND commanded setpoint arrival (`<=1mm / 0.02 rad / 0.02 grip`) AND measured
        # encoder FK convergence (`<=15mm / 0.25 rad`) AND calibrated jaw settlement (Audit R30 #943 B2).
        if (
            advanced
            and ik_ok
            and active_pin_entry is not None
            and self._pinned_phase_queue
            and self._pinned_phase_queue[0] is active_pin_entry
            and str(active_pin_entry["arm"]) == active
        ):
            # If this planned-loaded phase started with a live held payload, require live holding until completion!
            if (
                bool(active_pin_entry.get("planned_loaded", False))
                and g_cmd_eff <= 0.15
                and was_holding
            ):
                active_pin_entry["live_holding_required"] = True
            cmd_pos_err = float(np.linalg.norm(tgt_pos - active_pin_entry["p1"]))
            seg_len_h = float(np.linalg.norm(active_pin_entry["p1"] - active_pin_entry["p0"]))
            pos_tol_h = min(0.001, 0.25 * seg_len_h) if seg_len_h > 1e-6 else 0.001
            pin_rpy = active_pin_entry.get("rpy")
            pin_start_rpy = active_pin_entry.get("start_rpy")
            if pin_rpy is not None:
                R_tgt_pin = R.from_euler("xyz", tgt_rpy).as_matrix()
                R_pin_goal = R.from_euler("xyz", pin_rpy).as_matrix()
                cmd_rot_err = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_tgt_pin @ R_pin_goal.T)))
                fk_rot_err = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_pin_goal @ new_R.T)))
                if pin_start_rpy is not None:
                    R_pin_start = R.from_euler("xyz", pin_start_rpy).as_matrix()
                    rot_span_h = float(np.linalg.norm(_rotmat_to_rotvec_fast(R_pin_start @ R_pin_goal.T)))
                else:
                    rot_span_h = 0.0
            else:
                cmd_rot_err = 0.0
                fk_rot_err = rot_error
                rot_span_h = 0.0
            rot_tol_h = min(0.02, 0.25 * rot_span_h) if rot_span_h > 1e-6 else 0.02
            pin_g = active_pin_entry.get("gripper")
            pin_sg = active_pin_entry.get("start_gripper")
            cmd_grip_err = 0.0 if pin_g is None else abs(float(g_cmd_eff) - float(pin_g))
            g_span_h = abs(float(pin_g) - float(pin_sg)) if (pin_g is not None and pin_sg is not None) else 0.0
            grip_tol_h = min(0.02, 0.25 * g_span_h) if g_span_h > 1e-6 else 0.02
            fk_pos_err = float(np.linalg.norm(active_pin_entry["p1"] - new_pos))
            exp_pin_w = self._expected_unloaded_gripper_width(active, g_cmd_eff)
            jaw_dw = float(self._last_gripper_delta_m.get(active, float("inf")))
            need_live_hold = bool(
                str(active_pin_entry.get("op_type", "")) == "loaded_carry"
                or active_pin_entry.get("requires_holding", False)
                or active_pin_entry.get("was_holding", False)
                or active_pin_entry.get("live_holding_required", False)
            )
            # Fail-closed finger-encoder settlement (Audit R31 B4): invalid width NEVER satisfies
            # jaw settlement or carry completion!
            if not gw_valid:
                jaw_settled = False
            elif g_cmd_eff <= 0.15:
                if need_live_hold:
                    jaw_settled = bool(self._is_arm_holding_strict(active))
                else:
                    jaw_settled = bool(
                        jaw_dw < 0.0015 or (exp_pin_w <= 1e-6 and gw <= self.empty_grasp_width)
                    )
            elif g_cmd_eff >= 0.85:
                jaw_settled = bool(gw >= max(self.empty_grasp_width, exp_pin_w - 0.010))
            else:
                jaw_settled = bool(
                    abs(gw - exp_pin_w) <= 0.008 or (jaw_dw < 0.0015 and g_cmd_eff < prev_g_cmd)
                )
            if (
                cmd_pos_err <= pos_tol_h
                and cmd_rot_err <= rot_tol_h
                and cmd_grip_err <= grip_tol_h
                and fk_pos_err <= 0.015
                and fk_rot_err <= 0.25
                and jaw_settled
            ):
                active_pin_entry["reached"] = True
            # Explicit free-space non-contact corner-blend readiness (Audit R31 B2 / #976):
            # allowed STRICTLY when `allow_blend=True`, valid settled jaws, constant start-to-target-to-next
            # aperture, identical `requires_holding` (with live strict holding verified when carrying),
            # same plan & arm, and measured FK within `<=25mm / 0.25 rad` of head goal!
            if (
                bool(active_pin_entry.get("allow_blend", False))
                and len(self._pinned_phase_queue) >= 2
                and gw_valid
                and jaw_settled
            ):
                nxt_p = self._pinned_phase_queue[1]
                same_plan = active_pin_entry.get("plan_id") == nxt_p.get("plan_id")
                same_arm = str(nxt_p.get("arm", "")) == active
                ng = nxt_p.get("gripper")
                const_jaw = (
                    pin_sg is not None
                    and pin_g is not None
                    and ng is not None
                    and abs(float(pin_sg) - float(pin_g)) <= 1e-3
                    and abs(float(pin_g) - float(ng)) <= 1e-3
                    and bool(active_pin_entry.get("requires_holding", False))
                    == bool(nxt_p.get("requires_holding", False))
                )
                hold_ok = (
                    not bool(active_pin_entry.get("requires_holding", False))
                    or self._is_arm_holding_strict(active)
                )
                if same_plan and same_arm and const_jaw and hold_ok:
                    n_seg = float(np.linalg.norm(nxt_p["p1"] - nxt_p["p0"]))
                    n_sr, n_er = nxt_p.get("start_rpy"), nxt_p.get("rpy")
                    if n_sr is not None and n_er is not None:
                        n_rot = float(
                            np.linalg.norm(
                                _rotmat_to_rotvec_fast(
                                    R.from_euler("xyz", n_sr).as_matrix()
                                    @ R.from_euler("xyz", n_er).as_matrix().T
                                )
                            )
                        )
                    else:
                        n_rot = 0.0
                    blend_pos_tol = min(0.018, 0.25 * n_seg) if n_seg > 1e-6 else pos_tol_h
                    blend_rot_tol = min(0.14, 0.25 * n_rot) if n_rot > 1e-6 else rot_tol_h
                    if (
                        cmd_pos_err <= blend_pos_tol
                        and cmd_rot_err <= blend_rot_tol
                        and cmd_grip_err <= grip_tol_h
                        and fk_pos_err <= 0.025
                        and fk_rot_err <= 0.25
                    ):
                        active_pin_entry["blend_ready"] = True
        if advanced and ik_ok:
            self._last_step_cmd_pos = tgt_pos.copy()

        # Pure robot-only proprioceptive joint-stall & scaled tracking-lag detector (zero contact oracle)
        post_q_act = np.asarray(st_post["qpos"], dtype=np.float64)
        if post_q_act.size < 6 or not np.all(np.isfinite(post_q_act[:6])):
            self._step_faulted = True
            raise RuntimeError(f"non_finite_joint_encoder_state: post-step {active}_arm qpos={post_q_act!r}.")
        cmd_delta = float(np.linalg.norm(q_cmd - cur_q_act))
        actual_delta = float(np.linalg.norm(post_q_act - cur_q_act))
        track_err_rad = float(np.linalg.norm(q_cmd - post_q_act))
        if advanced and ik_ok and cmd_delta > 0.02 and actual_delta < 0.004:
            self._stall_ticks[active] = int(self._stall_ticks.get(active, 0)) + 1
        else:
            self._stall_ticks[active] = 0
        lag_thresh_rad = max(0.22, 0.90 * float(self.max_joint_step_rad))
        if advanced and ik_ok and track_err_rad > lag_thresh_rad and pos_error > 0.030:
            self._lag_ticks[active] = int(self._lag_ticks.get(active, 0)) + 1
        else:
            self._lag_ticks[active] = 0
        # Physically scaled ALOHA ARX-5 proprioceptive effort proxy (~75 N/rad effective Cartesian
        # stiffness: free-space PD lag stays <12N, gentle stall ticks 1..3 report sub-limit
        # contact in [12, 40)N, and hard stall>=4 or sustained lag>=2 exceeds 40N with force_exceeded=True).
        est_effort = float(
            track_err_rad * 75.0
            + self._stall_ticks[active] * 9.0
            + self._lag_ticks[active] * 15.0
        )
        force_exceeded = bool(
            self._lag_ticks[active] >= 2
            or self._stall_ticks[active] >= 4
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
            advanced=bool(advanced),
            ik_ok=bool(ik_ok),
        )

    # ------------------------------------------------------------------
    # Strictly External Benchmark Evaluation & Forbidden Oracle Guard
    # ------------------------------------------------------------------
    def evaluate_task_outcome(self) -> Dict[str, Any]:
        """Strictly external official RoboTwin evaluator hook (NEVER called inside policy/control)."""
        if self._step_faulted:
            raise RuntimeError(
                "env_step_faulted: refusing external outcome evaluation after mid-step physics/encoder fault."
            )
        return dict(self._backend.evaluate_external_outcome())

    def check_success(self) -> bool:
        """Strictly external official RoboTwin binary success predicate (NEVER called by policy)."""
        return bool(self.evaluate_task_outcome()["success"])

    def get_scene_entities(self) -> List[Dict[str, Any]]:
        """Always forbidden: RoboTwinHarnessEnv runs strictly with `allow_sim_oracle=False`."""
        raise PermissionError(
            "RoboTwinHarnessEnv.get_scene_entities() is FORBIDDEN (allow_sim_oracle=False). "
            "Use VisualRGBDPerception over calibrated RGB-D cameras instead."
        )

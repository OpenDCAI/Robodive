"""RoboCasa Kitchen Manipulation Environment Adapter & Admission Gateway (Skydive-RUA · Real2Real).

Real-Robot Deployable Design (`allow_sim_oracle: bool = False`, strictly enforced):
- `allow_sim_oracle=True` is forbidden (`PermissionError`); `get_scene_entities()` unconditionally
  raises `PermissionError`.
- Uses ONLY real-robot sensors & robot URDF self-kinematics:
  1. Calibrated rigidly mounted RGB-D cameras (`robot0_agentview_left`, `robot0_agentview_right`,
     `robot0_eye_in_hand`), verified `mjCAMLIGHT_FIXED` and mounted on robot/static bodies ONLY,
     with intrinsics `K` and robot-encoder-FK extrinsics `T_frame_cam` strictly in the local
     `t=0` robot odometry frame (`robot_base`). Simulator world coordinates are kept strictly
     private inside `_LiveRoboCasaBackend` and NEVER published in observations.
  2. Pure robot proprioception ONLY: arm joint encoders (`qpos`, `qvel`, measured `qfrc_actuator`),
     torso encoder, gripper finger encoders, and pure wheel-drive dead-reckoning base odometry
     (integrated strictly from commanded drive velocity; NEVER reading simulator chassis world-slide
     `qpos` as localization).
  3. Isolated robot-only scratch `MjData` URDF kinematics (all scene & chassis-world `qpos`
     zeroed): computes relative base-to-{shoulder, EEF, links, cameras} transforms, 6-DoF DLS-IK
     with both position and orientation convergence checks, and arm-only inverse-dynamics (`mj_rne`)
     external contact wrench estimation with ZERO reads of live simulator body/site/camera world
     buffers, contacts, or constraint forces.
- Honest Calibrated Live RGB-D Support-Plane Floor & Kinematics Safety Layer (Fail-Closed):
  - Detects all 8-connected non-graspable horizontal patches (both horizontal extents exceeding
    the gripper's physical `FRANKA_MAX_GRIPPER_WIDTH_M` jaw opening) inside the calibrated URDF
    arm reach sphere (rejecting non-finite/out-of-range depth, masking robot self-links via URDF
    FK geom bounding spheres, SVD normal `|n_z| >= 0.98`, deterministic fit/held-out residual
    validation) with zero vertical cutoff and zero lower-surface bias.
  - Atomically revokes `support_plane_valid = False` BEFORE any reset or live depth capture/fit
    under `_step_lock`, re-authorizing ONLY after a fresh timestamped RGB-D snapshot validates
    via bidirectional XY grid-cell IoU (`>= 0.15`) and normal/height consistency. Enforces
    bounded step-age and monotonic wall-clock freshness (auto-reacquiring fresh live depth on
    age expiry and failing closed if capture/fit fails).
  - Enforces calibrated live RGB-D support-plane floor clearance (`z >= live_support_z + unc + margin`,
    or calibrated lower patch floor over recessed basins), joint-limited 6-DoF URDF IK, and
    inverse-dynamics contact-wrench safety stop. 3D grasp/approach/obstacle geometry is planned
    by `VisualRGBDPerception` + VLM (zero ad-hoc single-ray penetration heuristics).
- Stationary Current-Stance Manipulation (No Blind Unmapped Mobile Driving):
  - Without a calibrated base-height traversability/LiDAR sensor, keeps the mobile base locked
    (`base_mode = -1.0`, zero unsolicited base travel) and reports arm-IK reachability honestly
    from the current FK shoulder rather than driving through unmapped floor.
- External-Only Grading & Official Horizon Enforcement:
  - Enforces official RoboCasa episode `horizon` strictly BEFORE advancing physics (`budget_exhausted=True`,
    distinct from `force_exceeded`). `check_success()` is strictly external and NEVER called
    during perception, planning, preview, or closed-loop control.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation as R

# Optional user-configured local repo paths (loaded from environment / untracked `.env.local`)
for _repo_env_key in ("ROBOSUITE_REPO", "ROBOCASA_REPO"):
    _repo_path = os.getenv(_repo_env_key, "").strip()
    if _repo_path and os.path.isdir(_repo_path) and _repo_path not in sys.path:
        sys.path.insert(0, _repo_path)

try:
    import mujoco  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - allows CPU unit tests without MuJoCo
    mujoco = None  # type: ignore[assignment]

try:
    from fast_controller import DEFAULT_MOTION_CONFIG, optimize_offscreen_render
except Exception:
    try:
        from src.fast_controller import DEFAULT_MOTION_CONFIG, optimize_offscreen_render
    except Exception:
        DEFAULT_MOTION_CONFIG = None  # type: ignore[assignment]
        optimize_offscreen_render = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Calibrated Hardware Constants (Franka Panda + Omron LD-60 Mobile Base)
# ---------------------------------------------------------------------------
COORDINATE_FRAME_NAME = "robot_base"
DEFAULT_TOP_DOWN_RPY = (math.pi, 0.0, 0.0)
Z_TABLE_SAFE = 0.015
EMPTY_GRASP_WIDTH = 0.0030
FRANKA_MAX_GRIPPER_WIDTH_M = 0.0800
GRIPPER_HALF_WIDTH_M = 0.042

DEFAULT_PRIMARY_CAMERA = "robot0_agentview_left"
DEFAULT_SECONDARY_CAMERA = "robot0_agentview_right"
DEFAULT_WRIST_CAMERA = "robot0_eye_in_hand"

# Franka Panda URDF arm kinematic outer bound around shoulder (>= max legal FK sum of link lengths ~0.94m)
SHOULDER_FALLBACK_OFFSET_BASE = np.array([0.0, 0.0, 0.333], dtype=np.float64)
MAX_ARM_REACH_M = 1.00
MIN_BASE_RADIUS_M = 0.10

# Calibrated depth-freshness & safety parameters (base remains locked without traversability sensor)
MOBILE_BASE_FRESHNESS_RADIUS_M = 0.18
MAX_DEPTH_VALIDATION_AGE_STEPS = 240
MAX_DEPTH_VALIDATION_AGE_S = 60.0

# Protective external contact wrench thresholds (calibrated to Franka Panda rated 87N/140N limits)
ARM_FORCE_WARN_N = 95.0
ARM_FORCE_HARD_STOP_N = 160.0

_RZ_P90 = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)
_OPENGL_TO_OPENCV_CAM = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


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


@dataclass
class SupportPatch:
    """Spatially bounded horizontal surface patch detected from calibrated live RGB-D."""

    z_frame: float
    uncertainty_m: float
    residual_std: float
    inlier_ratio: float
    xy_bounds: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
    grid_cells: frozenset[Tuple[int, int]]
    cell_size_m: float
    n_points: int
    normal_z: float
    is_primary: bool = False


def rot_to_euler_xyz_canonical(R_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to canonical scipy 'xyz' Euler angles with roll in (-2.8, pi+0.35]."""
    euler = R.from_matrix(np.asarray(R_mat, dtype=np.float64)).as_euler("xyz")
    if euler[0] < -2.8:
        euler[0] += 2.0 * math.pi
    return euler.astype(np.float64)


def pinhole_intrinsics_from_fovy(fovy_deg: float, width: int, height: int) -> np.ndarray:
    """Compute exact 3x3 OpenCV pinhole intrinsic matrix K from vertical FOV (degrees)."""
    fovy_rad = math.radians(max(1.0, float(fovy_deg)))
    f = 0.5 * float(height) / math.tan(0.5 * fovy_rad)
    return np.array(
        [[f, 0.0, 0.5 * float(width)], [0.0, f, 0.5 * float(height)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def opengl_cam_pose_to_opencv(cam_pos: np.ndarray, cam_rot_gl: np.ndarray) -> np.ndarray:
    """Convert MuJoCo/OpenGL camera pose (+X right, +Y up, -Z forward) to OpenCV (+X right, +Y down, +Z forward)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(cam_rot_gl, dtype=np.float64).reshape(3, 3) @ _OPENGL_TO_OPENCV_CAM
    T[:3, 3] = np.asarray(cam_pos, dtype=np.float64)[:3]
    return T


def se2_to_transform(odom_pose: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Convert planar SE(2) odometry `[x, y, yaw]` to `(pos_3d, rot_3x3)` in `odom0` frame."""
    x, y, yaw = float(odom_pose[0]), float(odom_pose[1]), float(odom_pose[2])
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pos = np.array([x, y, 0.0], dtype=np.float64)
    return pos, rot


def list_robocasa_tasks(split: str = "atomic") -> List[str]:
    """Dynamically enumerate registered RoboCasa tasks from the official dataset registry."""
    try:
        from robocasa.utils.dataset_registry import (  # type: ignore[import-not-found]
            ATOMIC_TASK_DATASETS,
            COMPOSITE_TASK_DATASETS,
        )
    except Exception:
        return []

    key = str(split).strip().lower()
    if key in ("atomic", "single_stage", "all_atomic"):
        return list(ATOMIC_TASK_DATASETS.keys())
    if key in ("atomic_target", "target"):
        return [name for name, meta in ATOMIC_TASK_DATASETS.items() if "target" in meta]
    if key == "composite":
        return list(COMPOSITE_TASK_DATASETS.keys())
    if key == "all":
        return list(ATOMIC_TASK_DATASETS.keys()) + list(COMPOSITE_TASK_DATASETS.keys())
    raise ValueError(f"Unknown RoboCasa task split '{split}'. Use atomic, atomic_target, composite, or all.")


# ---------------------------------------------------------------------------
# Live RoboCasa MuJoCo Backend (Private World Frame · Pure Encoder/Dead-Reckoning FK)
# ---------------------------------------------------------------------------
class _LiveRoboCasaBackend:
    """Live RoboCasa MuJoCo backend strictly enforcing local encoder-only FK & dead-reckoning odometry.

    Simulator world placement is kept strictly private inside this backend:
    - NEVER reads live `sim.data.xpos`, `sim.data.xmat`, `sim.data.site_xpos`, `sim.data.cam_xpos`,
      `sim.data.contact`, `sim.data.qfrc_constraint`, or simulator chassis world-slide `qpos`.
    - ALL kinematics (shoulder, EEF, robot links, rigidly mounted cameras, DLS-IK, and `mj_rne`
      arm contact torque residual) are computed on an isolated scratch `MjData` with all scene AND
      chassis-world `qpos` zeroed, populated strictly with `[torso_qpos, arm_qpos, finger_qpos]`,
      expressed relative to the moving platform base body and composed with pure wheel-drive
      dead-reckoning SE(2) odometry `self._odom_pose`.
    - Consequently, translating or rotating the entire kitchen + robot together in simulator world
      coordinates leaves every exported observation bit-for-bit invariant, and externally displacing
      the simulated chassis without wheel-drive actuation does not silently update odometry.
    """

    def __init__(
        self,
        env_name: str,
        robots: str = "PandaOmron",
        split: Optional[str] = "pretrain",
        seed: int = 0,
        layout_ids: Optional[Any] = None,
        style_ids: Optional[Any] = None,
        layout_and_style_ids: Optional[Any] = None,
        obj_registries: Tuple[str, ...] = ("objaverse", "lightwheel"),
        generative_textures: Optional[str] = None,
        camera_names: Sequence[str] = (
            DEFAULT_PRIMARY_CAMERA,
            DEFAULT_SECONDARY_CAMERA,
            DEFAULT_WRIST_CAMERA,
        ),
        agentview_w: int = 640,
        agentview_h: int = 480,
        wrist_w: int = 512,
        wrist_h: int = 512,
        optimize_render: bool = True,
        render_gpu_device_id: int = -1,
    ) -> None:
        if mujoco is None:
            raise RuntimeError("mujoco Python package is required for live RoboCasa simulation.")
        import robosuite  # type: ignore[import-not-found]
        from robosuite.controllers import load_composite_controller_config  # type: ignore[import-not-found]
        import robocasa  # noqa: F401  # registers RoboCasa environments

        self.env_name = str(env_name)
        self.robots = str(robots)
        self.seed_val = int(seed)
        self.camera_names = tuple(str(c) for c in camera_names)
        self.agentview_w = int(agentview_w)
        self.agentview_h = int(agentview_h)
        self.wrist_w = int(wrist_w)
        self.wrist_h = int(wrist_h)
        self.optimize_render = bool(optimize_render)

        gpu_dev = int(render_gpu_device_id)
        if gpu_dev < 0:
            egl_env = os.environ.get("MUJOCO_EGL_DEVICE_ID", "").strip()
            if egl_env.lstrip("-").isdigit():
                gpu_dev = int(egl_env)

        controller_config = load_composite_controller_config(
            controller=None,
            robot=self.robots,
        )
        obj_instance_split: Optional[str] = None
        if split == "target":
            obj_instance_split = "target"
            if layout_and_style_ids is None and layout_ids is None and style_ids is None:
                layout_and_style_ids = list(zip(range(1, 11), range(1, 11)))
        elif split == "pretrain":
            obj_instance_split = "pretrain"
            if layout_ids is None:
                layout_ids = -2
            if style_ids is None:
                style_ids = -2
        elif split == "all":
            if layout_ids is None:
                layout_ids = -3
            if style_ids is None:
                style_ids = -3
        elif split is not None:
            raise ValueError(f"Unsupported RoboCasa split '{split}'. Use None, 'pretrain', 'target', or 'all'.")

        env_kwargs: Dict[str, Any] = dict(
            env_name=self.env_name,
            robots=self.robots,
            controller_configs=controller_config,
            camera_names=list(self.camera_names),
            camera_widths=64,  # real RGB-D rendered on demand at full resolution
            camera_heights=64,
            has_renderer=False,
            has_offscreen_renderer=True,
            ignore_done=True,
            use_object_obs=False,
            use_camera_obs=False,
            camera_depths=False,
            seed=self.seed_val,
            obj_instance_split=obj_instance_split,
            generative_textures=generative_textures,
            obj_registries=tuple(obj_registries),
            layout_and_style_ids=layout_and_style_ids,
            layout_ids=layout_ids,
            style_ids=style_ids,
            translucent_robot=False,
            render_gpu_device_id=gpu_dev,
        )
        self._env = robosuite.make(**env_kwargs)
        self._fk_lock = threading.Lock()
        self._fk_data: Any = None
        self._prev_arm_qvel: Optional[np.ndarray] = None
        self._prev_arm_time: float = 0.0

        # Pure dead-reckoning SE(2) odometry [x, y, yaw] in local t=0 base frame (ZERO chassis qpos reads!)
        self._odom_pose = np.zeros(3, dtype=np.float64)

        # Discovered robot-only URDF indices
        self._arm_name: str = "right"
        self._torso_qpos_idx = np.zeros(0, dtype=np.int32)
        self._torso_dof_idx = np.zeros(0, dtype=np.int32)
        self._arm_qpos_idx = np.zeros(0, dtype=np.int32)
        self._arm_dof_idx = np.zeros(0, dtype=np.int32)
        self._finger_qpos_idx = np.zeros(0, dtype=np.int32)
        self._finger_dof_idx = np.zeros(0, dtype=np.int32)
        self._arm_qmin = np.zeros(7, dtype=np.float64)
        self._arm_qmax = np.zeros(7, dtype=np.float64)
        self._home_arm_qpos = np.zeros(7, dtype=np.float64)
        self._base_body_id: int = 0
        self._shoulder_body_id: int = 0
        self._eef_site_id: int = 0
        self._robot_link_body_ids: List[int] = []
        self._robot_geom_ids: List[int] = []
        self._robot_geom_rbounds: np.ndarray = np.zeros(0, dtype=np.float64)
        self._cam_ids: Dict[str, int] = {}
        self._eef_align_mat: np.ndarray = _RZ_P90.copy()

        # Explicit drive capability verified from base joint types/axes & composite controller
        self._is_hybrid_mobile: bool = False
        self._has_holonomic_drive: bool = False
        self._base_vel_scale: np.ndarray = np.array(
            [MOBILE_DRIVE_MAX_LIN_MPS, MOBILE_DRIVE_MAX_LIN_MPS, MOBILE_DRIVE_MAX_YAW_RADPS],
            dtype=np.float64,
        )
        self._arm_input_ref_frame: str = "base"
        self._arm_pos_scale: np.ndarray = np.array([0.05, 0.05, 0.05], dtype=np.float64)
        self._arm_rot_scale: np.ndarray = np.array([0.50, 0.50, 0.50], dtype=np.float64)
        self._control_freq: float = float(getattr(self._env, "control_freq", None) or 20.0)
        self._control_dt: float = float(
            getattr(self._env, "control_timestep", None) or (1.0 / max(self._control_freq, 1.0))
        )

    @property
    def control_freq(self) -> float:
        return self._control_freq

    @property
    def control_dt(self) -> float:
        return self._control_dt

    @property
    def has_mobile_base(self) -> bool:
        return bool(self._is_hybrid_mobile and self._has_holonomic_drive)

    @property
    def home_arm_qpos(self) -> np.ndarray:
        return self._home_arm_qpos.copy()

    def _disable_per_step_observables(self) -> None:
        obs_dict = getattr(self._env, "_observables", None)
        if not isinstance(obs_dict, dict):
            return
        for obs_name, observable in obs_dict.items():
            if any(tok in obs_name for tok in ("image", "depth", "segmentation")):
                try:
                    observable.set_enabled(False)
                except Exception:
                    pass

    def _discover_robot_urdf_indices(self) -> None:
        """Discover strictly robot-owned URDF joints, bodies, sites, drive axes, and fixed cameras."""
        sim = self._env.sim
        model = sim.model
        mj_model = model._model
        robot = self._env.robots[0]

        arms = list(getattr(robot, "arms", ["right"]))
        self._arm_name = "right" if "right" in arms else str(arms[0])

        # 7-DoF arm joint encoder indices & URDF limits
        arm_q = getattr(robot, "_ref_joint_pos_indexes", None)
        arm_v = getattr(robot, "_ref_joint_vel_indexes", None)
        if isinstance(arm_q, dict):
            arm_q = arm_q[self._arm_name]
        if isinstance(arm_v, dict):
            arm_v = arm_v[self._arm_name]
        self._arm_qpos_idx = np.asarray(arm_q, dtype=np.int32)
        self._arm_dof_idx = np.asarray(arm_v, dtype=np.int32)
        if self._arm_qpos_idx.size != 7:
            raise ValueError(f"Expected 7-DoF arm joint encoders, found {self._arm_qpos_idx.size}.")

        qmin_list, qmax_list = [], []
        for qadr in self._arm_qpos_idx:
            jid = -1
            for cand_j in range(int(mj_model.njnt)):
                if int(mj_model.jnt_qposadr[cand_j]) == int(qadr):
                    jid = cand_j
                    break
            if jid < 0:
                raise ValueError(f"Unable to resolve URDF joint limit for arm qpos addr {qadr}.")
            lo, hi = model.jnt_range[jid]
            qmin_list.append(float(lo))
            qmax_list.append(float(hi))
        self._arm_qmin = np.asarray(qmin_list, dtype=np.float64)
        self._arm_qmax = np.asarray(qmax_list, dtype=np.float64)

        # Gripper finger encoder indices (require both parallel jaws)
        gripper = robot.gripper[self._arm_name] if isinstance(robot.gripper, dict) else robot.gripper
        finger_q, finger_v = [], []
        for fn in getattr(gripper, "joints", []):
            try:
                finger_q.append(int(model.get_joint_qpos_addr(fn)))
                finger_v.append(int(model.get_joint_qvel_addr(fn)))
            except Exception:
                pass
        self._finger_qpos_idx = np.asarray(finger_q, dtype=np.int32)
        self._finger_dof_idx = np.asarray(finger_v, dtype=np.int32)

        # Inspect base model explicitly for torso encoder & verified 3-axis planar holonomic drive
        torso_q, torso_v = [], []
        has_slide_x = False
        has_slide_y = False
        has_hinge_z = False
        base_model = getattr(robot.robot_model, "base", None)
        base_joints = list(getattr(base_model, "joints", [])) if base_model is not None else []
        for jn in base_joints:
            try:
                jid = int(model.joint_name2id(jn))
                qa = int(model.get_joint_qpos_addr(jn))
                va = int(model.get_joint_qvel_addr(jn))
            except Exception:
                continue
            jtype = int(mj_model.jnt_type[jid])
            jaxis = np.asarray(mj_model.jnt_axis[jid], dtype=np.float64)
            if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE) and abs(jaxis[2]) > 0.9:
                torso_q.append(qa)
                torso_v.append(va)
            elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE) and abs(jaxis[0]) > 0.9:
                has_slide_x = True
            elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE) and abs(jaxis[1]) > 0.9:
                has_slide_y = True
            elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE) and abs(jaxis[2]) > 0.9:
                has_hinge_z = True
        self._torso_qpos_idx = np.asarray(torso_q, dtype=np.int32)
        self._torso_dof_idx = np.asarray(torso_v, dtype=np.int32)
        self._has_holonomic_drive = bool(has_slide_x and has_slide_y and has_hinge_z)

        # Robot URDF moving platform body (after mobile joints) & shoulder/EEF bodies
        root_bname = getattr(robot.robot_model, "root_body", None) or "robot0_base"
        root_tree_bid = int(model.body_name2id(root_bname))
        moving_base_bid = root_tree_bid
        for cand in ("robot0_link0", "robot0_right_link0", "mobilebase0_support", "robot0_base", root_bname):
            try:
                moving_base_bid = int(model.body_name2id(cand))
                break
            except Exception:
                pass
        self._base_body_id = moving_base_bid

        shoulder_bid = self._base_body_id
        for cand in ("robot0_link1", "robot0_right_link1", "robot0_link0", "robot0_base"):
            try:
                shoulder_bid = int(model.body_name2id(cand))
                break
            except Exception:
                pass
        self._shoulder_body_id = shoulder_bid

        grip_site_name = gripper.important_sites.get("grip_site", "gripper0_right_grip_site")
        self._eef_site_id = int(model.site_name2id(grip_site_name))

        # Enumerate ONLY kinematic descendants of moving platform & robot root (zero scene bodies!)
        robot_bodies: List[int] = []
        root_ids = {root_tree_bid, self._base_body_id}
        if base_model is not None:
            bm_root = getattr(base_model, "root_body", None)
            if bm_root:
                try:
                    root_ids.add(int(model.body_name2id(bm_root)))
                except Exception:
                    pass
        for bid in range(1, int(mj_model.nbody)):
            p = bid
            while p > 0:
                if p in root_ids:
                    robot_bodies.append(bid)
                    break
                p = int(mj_model.body_parentid[p])
        self._robot_link_body_ids = robot_bodies

        # Enumerate ONLY robot-owned URDF link geoms & static URDF bounding radii for exact self-masking
        robot_body_set = set(robot_bodies)
        r_gids: List[int] = []
        r_rads: List[float] = []
        for gid in range(int(mj_model.ngeom)):
            if int(mj_model.geom_bodyid[gid]) in robot_body_set:
                rb = float(mj_model.geom_rbound[gid])
                if rb > 1e-4:
                    r_gids.append(gid)
                    r_rads.append(rb)
        self._robot_geom_ids = r_gids
        self._robot_geom_rbounds = np.asarray(r_rads, dtype=np.float64)

        # Verify ALL cameras are rigidly mounted (`mjCAMLIGHT_FIXED`) on robot-owned bodies ONLY!
        allowed_cam_bodies = set(self._robot_link_body_ids)
        self._cam_ids = {}
        fixed_mode = int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED)
        for cname in set(self.camera_names) | {
            DEFAULT_PRIMARY_CAMERA,
            DEFAULT_SECONDARY_CAMERA,
            DEFAULT_WRIST_CAMERA,
        }:
            try:
                cid = int(model.camera_name2id(cname))
            except Exception:
                continue
            parent_bid = int(mj_model.cam_bodyid[cid])
            cam_mode = int(mj_model.cam_mode[cid])
            if parent_bid not in allowed_cam_bodies:
                raise ValueError(
                    f"Camera '{cname}' attached to non-robot body id {parent_bid}; "
                    "refusing scene-attached camera."
                )
            if cam_mode != fixed_mode:
                raise ValueError(
                    f"Camera '{cname}' uses non-rigid MuJoCo cam_mode={cam_mode}; "
                    "only rigidly mounted fixed cameras are permitted."
                )
            self._cam_ids[cname] = cid
        for req_cam in self.camera_names:
            if req_cam not in self._cam_ids:
                raise ValueError(f"Required calibrated camera '{req_cam}' missing from robot URDF model.")

        # Controller capability introspection
        cc = getattr(robot, "composite_controller", None)
        self._is_hybrid_mobile = cc is not None and getattr(cc, "name", "") == "HYBRID_MOBILE_BASE"
        if cc is not None and hasattr(cc, "part_controllers"):
            if self._arm_name in cc.part_controllers:
                arm_ctrl = cc.part_controllers[self._arm_name]
                self._arm_input_ref_frame = str(getattr(arm_ctrl, "input_ref_frame", "base")).lower()
                out_max = getattr(arm_ctrl, "output_max", None)
                if out_max is not None and len(out_max) >= 6:
                    self._arm_pos_scale = np.maximum(np.abs(np.asarray(out_max[:3], dtype=np.float64)), 1e-4)
                    self._arm_rot_scale = np.maximum(np.abs(np.asarray(out_max[3:6], dtype=np.float64)), 1e-4)
            if "base" in cc.part_controllers:
                base_ctrl = cc.part_controllers["base"]
                b_out = getattr(base_ctrl, "output_max", None)
                if b_out is not None and len(b_out) >= 3:
                    self._base_vel_scale = np.maximum(np.abs(np.asarray(b_out[:3], dtype=np.float64)), 1e-3)

        self._fk_data = mujoco.MjData(mj_model)
        enc = self.read_robot_encoders()
        self._home_arm_qpos = enc["arm_qpos"].copy()
        self._prev_arm_qvel = enc["arm_qvel"].copy()
        self._prev_arm_time = enc["cur_time"]
        self._calibrate_eef_align_from_urdf(enc)

    def _calibrate_eef_align_from_urdf(self, enc: Mapping[str, Any]) -> None:
        """Align EEF frame strictly from gripper URDF finger-slide axis so top-down is [pi, 0, 0]."""
        if self._finger_qpos_idx.size < 2 or self._fk_data is None:
            self._eef_align_mat = _RZ_P90.copy()
            return
        mj_model = self._env.sim.model._model
        with self._fk_lock:
            d = self._fk_data
            self._write_robot_only_qpos(d, enc)
            mujoco.mj_kinematics(mj_model, d)
            R_site = d.site_xmat[self._eef_site_id].reshape(3, 3).copy()
            f_qadr = int(self._finger_qpos_idx[0])
            f_jid = -1
            for jid in range(int(mj_model.njnt)):
                if int(mj_model.jnt_qposadr[jid]) == f_qadr:
                    f_jid = jid
                    break
            if f_jid < 0:
                self._eef_align_mat = _RZ_P90.copy()
                return
            f_bid = int(mj_model.jnt_bodyid[f_jid])
            axis_local = np.asarray(mj_model.jnt_axis[f_jid], dtype=np.float64)
            axis_site = R_site.T @ (d.xmat[f_bid].reshape(3, 3) @ axis_local)
            axis_xy = np.array([axis_site[0], axis_site[1]], dtype=np.float64)
            if float(np.linalg.norm(axis_xy)) < 1e-4:
                self._eef_align_mat = _RZ_P90.copy()
                return
            self._eef_align_mat = _RZ_P90.copy() if abs(axis_xy[0]) > abs(axis_xy[1]) else np.eye(3, dtype=np.float64)

    def _write_robot_only_qpos(self, d: Any, enc: Mapping[str, Any]) -> None:
        """Populate scratch MjData STRICTLY with torso/arm/finger encoders (ALL scene & base-world qpos zeroed!)."""
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        if self._torso_qpos_idx.size > 0 and enc["torso_qpos"].size == self._torso_qpos_idx.size:
            d.qpos[self._torso_qpos_idx] = enc["torso_qpos"]
        if self._arm_qpos_idx.size > 0 and enc["arm_qpos"].size == self._arm_qpos_idx.size:
            d.qpos[self._arm_qpos_idx] = enc["arm_qpos"]
        if self._finger_qpos_idx.size > 0 and enc["finger_qpos"].size == self._finger_qpos_idx.size:
            d.qpos[self._finger_qpos_idx] = enc["finger_qpos"]

    def reset(self, seed: Optional[int] = None, settle_steps: int = 5) -> Dict[str, Any]:
        if seed is not None:
            self.seed_val = int(seed)
            np.random.seed(self.seed_val)
            try:
                self._env.rng = np.random.default_rng(self.seed_val)
            except Exception:
                pass
        self._env.reset()
        self._disable_per_step_observables()
        if self.optimize_render and optimize_offscreen_render is not None:
            try:
                optimize_offscreen_render(self._env.sim, offsamples=0)
            except Exception:
                pass
        self._discover_robot_urdf_indices()
        self._control_freq = float(getattr(self._env, "control_freq", None) or 20.0)
        self._control_dt = float(
            getattr(self._env, "control_timestep", None) or (1.0 / max(self._control_freq, 1.0))
        )

        # Reset pure wheel-drive dead-reckoning odometry strictly to local origin [0, 0, 0]
        self._odom_pose = np.zeros(3, dtype=np.float64)

        # Simulator physics settle with zero base/arm command
        for _ in range(max(0, int(settle_steps))):
            self.step_action(
                arm_delta=np.zeros(6, dtype=np.float64),
                gripper_cmd=-1.0,
                base_vel=np.zeros(3, dtype=np.float64),
                base_mode=-1.0,
            )

        enc = self.read_robot_encoders()
        self._home_arm_qpos = enc["arm_qpos"].copy()
        self._prev_arm_qvel = enc["arm_qvel"].copy()
        self._prev_arm_time = enc["cur_time"]

        ep_meta = {}
        try:
            ep_meta = self._env.get_ep_meta() or {}
        except Exception:
            ep_meta = {}
        lang = str(ep_meta.get("lang", "")).strip()
        if not lang:
            raise ValueError(
                "RoboCasa environment did not provide a non-empty natural-language instruction "
                "in get_ep_meta()['lang']; refusing to synthesize instruction from task ID."
            )
        return {"task_instruction": lang}

    def read_robot_encoders(self) -> Dict[str, Any]:
        """Read ONLY torso/arm/finger joint encoders + dead-reckoning odometry (ZERO chassis world qpos!)."""
        mj_data = self._env.sim.data._data
        torso_q = (
            np.asarray(mj_data.qpos[self._torso_qpos_idx], dtype=np.float64).copy()
            if self._torso_qpos_idx.size > 0
            else np.zeros(0, dtype=np.float64)
        )
        arm_q = np.asarray(mj_data.qpos[self._arm_qpos_idx], dtype=np.float64).copy()
        arm_v = np.asarray(mj_data.qvel[self._arm_dof_idx], dtype=np.float64).copy()
        arm_tau = np.asarray(mj_data.qfrc_actuator[self._arm_dof_idx], dtype=np.float64).copy()
        finger_q = (
            np.asarray(mj_data.qpos[self._finger_qpos_idx], dtype=np.float64).copy()
            if self._finger_qpos_idx.size > 0
            else np.zeros(0, dtype=np.float64)
        )
        finger_v = (
            np.asarray(mj_data.qvel[self._finger_dof_idx], dtype=np.float64).copy()
            if self._finger_dof_idx.size > 0
            else np.zeros(0, dtype=np.float64)
        )
        return {
            "odom_pose": self._odom_pose.copy(),
            "torso_qpos": torso_q,
            "arm_qpos": arm_q,
            "arm_qvel": arm_v,
            "arm_qfrc_actuator": arm_tau,
            "finger_qpos": finger_q,
            "finger_qvel": finger_v,
            "cur_time": float(getattr(self._env, "cur_time", 0.0)),
            "timestep": int(getattr(self._env, "timestep", 0)),
        }

    def compute_robot_fk(
        self,
        enc: Optional[Mapping[str, Any]] = None,
        odom_pose_override: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Compute all robot link/EEF/camera poses STRICTLY in local `odom0` frame (world-frame invariant!)."""
        e = enc if enc is not None else self.read_robot_encoders()
        odom = self._odom_pose if odom_pose_override is None else np.asarray(odom_pose_override, dtype=np.float64)
        odom_p, odom_R = se2_to_transform(odom)
        mj_model = self._env.sim.model._model

        with self._fk_lock:
            d = self._fk_data
            self._write_robot_only_qpos(d, e)
            mujoco.mj_kinematics(mj_model, d)
            mujoco.mj_camlight(mj_model, d)

            # Express ALL quantities relative to moving platform body -> cancels simulator world placement!
            b0_p = d.xpos[self._base_body_id].copy()
            b0_R = d.xmat[self._base_body_id].reshape(3, 3).copy()

            def _to_odom_pos(p_raw: np.ndarray) -> np.ndarray:
                p_b = b0_R.T @ (p_raw - b0_p)
                return odom_R @ p_b + odom_p

            def _to_odom_rot(R_raw: np.ndarray) -> np.ndarray:
                return odom_R @ (b0_R.T @ R_raw)

            shoulder_p = _to_odom_pos(d.xpos[self._shoulder_body_id])
            eef_p = _to_odom_pos(d.site_xpos[self._eef_site_id])
            eef_R = _to_odom_rot(d.site_xmat[self._eef_site_id].reshape(3, 3) @ self._eef_align_mat)
            links_odom = [_to_odom_pos(d.xpos[bid]) for bid in self._robot_link_body_ids]
            links_odom.append(eef_p.copy())
            if self._robot_geom_ids:
                geom_centers_odom = np.asarray(
                    [_to_odom_pos(d.geom_xpos[gid]) for gid in self._robot_geom_ids], dtype=np.float64
                )
                geom_radii = self._robot_geom_rbounds.copy()
            else:
                geom_centers_odom = np.asarray(links_odom, dtype=np.float64)
                geom_radii = np.full(len(links_odom), 0.11, dtype=np.float64)

            cams_odom: Dict[str, Dict[str, Any]] = {}
            for cname, cid in self._cam_ids.items():
                T_raw_cv = opengl_cam_pose_to_opencv(d.cam_xpos[cid], d.cam_xmat[cid])
                T_odom_c = np.eye(4, dtype=np.float64)
                T_odom_c[:3, :3] = _to_odom_rot(T_raw_cv[:3, :3])
                T_odom_c[:3, 3] = _to_odom_pos(T_raw_cv[:3, 3])
                cams_odom[cname] = {
                    "T_odom_cam": T_odom_c,
                    "fovy_deg": float(mj_model.cam_fovy[cid]),
                }

        return {
            "base_pos_odom": odom_p,
            "base_rot_odom": odom_R,
            "shoulder_pos_odom": shoulder_p,
            "eef_pos_odom": eef_p,
            "eef_rot_odom": eef_R,
            "link_positions_odom": links_odom,
            "robot_geom_centers_odom": geom_centers_odom,
            "robot_geom_radii": geom_radii,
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
        """Arm-only DLS-IK in local `odom0` frame requiring BOTH pos & rot convergence on EVERY exit."""
        mj_model = self._env.sim.model._model
        enc = dict(self.read_robot_encoders())
        enc["arm_qpos"] = np.asarray(init_arm_qpos, dtype=np.float64)[: self._arm_qpos_idx.size]

        odom = self._odom_pose if odom_pose_override is None else np.asarray(odom_pose_override, dtype=np.float64)
        odom_p, odom_R = se2_to_transform(odom)
        # Target in current moving base frame
        tgt_p_b = odom_R.T @ (np.asarray(target_pos_odom, dtype=np.float64) - odom_p)
        R_des_site_b = odom_R.T @ np.asarray(R_des_eef_odom, dtype=np.float64) @ self._eef_align_mat.T

        arm_q = self._arm_qpos_idx
        arm_v = self._arm_dof_idx
        nv = int(mj_model.nv)
        jacp = np.zeros((3, nv), dtype=np.float64)
        jacr = np.zeros((3, nv), dtype=np.float64)
        lam = 0.04
        eye6 = np.eye(6, dtype=np.float64)

        with self._fk_lock:
            d = self._fk_data
            self._write_robot_only_qpos(d, enc)
            mujoco.mj_kinematics(mj_model, d)
            b0_p = d.xpos[self._base_body_id].copy()
            b0_R = d.xmat[self._base_body_id].reshape(3, 3).copy()
            # Transform desired base-frame target into scratch-MjData kinematic frame
            tgt_p_s = b0_R @ tgt_p_b + b0_p
            R_des_site_s = b0_R @ R_des_site_b

            pos_err = 999.0
            rot_err = 999.0
            for _ in range(max_iters):
                mujoco.mj_kinematics(mj_model, d)
                mujoco.mj_comPos(mj_model, d)
                cur_p = d.site_xpos[self._eef_site_id]
                cur_R = d.site_xmat[self._eef_site_id].reshape(3, 3)
                dp = tgt_p_s - cur_p
                pos_err = float(np.linalg.norm(dp))
                drot = R.from_matrix(R_des_site_s @ cur_R.T).as_rotvec()
                rot_err = float(np.linalg.norm(drot))
                if pos_err < 0.012 and rot_err < 0.14:
                    return True, pos_err, rot_err, d.qpos[arm_q].copy()

                mujoco.mj_jacSite(mj_model, d, jacp, jacr, self._eef_site_id)
                J = np.vstack([jacp[:, arm_v], jacr[:, arm_v]])
                err = np.concatenate([dp, rot_weight * drot])
                A = J @ J.T + (lam * lam) * eye6
                dq = J.T @ np.linalg.solve(A, err)
                dq = np.clip(dq, -0.5, 0.5)
                d.qpos[arm_q] = np.clip(d.qpos[arm_q] + dq, self._arm_qmin, self._arm_qmax)

            mujoco.mj_kinematics(mj_model, d)
            cur_p = d.site_xpos[self._eef_site_id]
            cur_R = d.site_xmat[self._eef_site_id].reshape(3, 3)
            pos_err = float(np.linalg.norm(tgt_p_s - cur_p))
            rot_err = float(np.linalg.norm(R.from_matrix(R_des_site_s @ cur_R.T).as_rotvec()))
            ok = bool(pos_err < pos_tol_m and rot_err < rot_tol_rad)
            return ok, pos_err, rot_err, d.qpos[arm_q].copy()

    def compute_arm_external_force(self, enc: Optional[Mapping[str, Any]] = None) -> float:
        """Pure robot-only inverse-dynamics contact wrench observer (`mj_rne`, zero contact oracle)."""
        mj_model = self._env.sim.model._model
        e = enc if enc is not None else self.read_robot_encoders()
        q_arm = e["arm_qpos"]
        dq_arm = e["arm_qvel"]
        tau_act = e["arm_qfrc_actuator"]
        cur_time = float(e["cur_time"])

        if self._prev_arm_qvel is not None and (cur_time - self._prev_arm_time) > 1e-6:
            ddq_arm = (dq_arm - self._prev_arm_qvel) / (cur_time - self._prev_arm_time)
        else:
            ddq_arm = np.zeros_like(dq_arm)
        self._prev_arm_qvel = dq_arm.copy()
        self._prev_arm_time = cur_time

        arm_v = self._arm_dof_idx
        nv = int(mj_model.nv)
        tau_rne = np.zeros(nv, dtype=np.float64)
        jacp = np.zeros((3, nv), dtype=np.float64)
        jacr = np.zeros((3, nv), dtype=np.float64)

        with self._fk_lock:
            d = self._fk_data
            self._write_robot_only_qpos(d, e)
            d.qvel[arm_v] = dq_arm
            d.qacc[:] = 0.0
            d.qacc[arm_v] = ddq_arm
            if self._finger_dof_idx.size > 0 and e["finger_qvel"].size == self._finger_dof_idx.size:
                d.qvel[self._finger_dof_idx] = e["finger_qvel"]
            mujoco.mj_kinematics(mj_model, d)
            mujoco.mj_comPos(mj_model, d)
            mujoco.mj_crb(mj_model, d)
            mujoco.mj_comVel(mj_model, d)
            mujoco.mj_rne(mj_model, d, 1, tau_rne)
            mujoco.mj_jacSite(mj_model, d, jacp, jacr, self._eef_site_id)

        tau_id = (
            tau_rne[arm_v]
            + np.asarray(mj_model.dof_armature[arm_v], dtype=np.float64) * ddq_arm
            + np.asarray(mj_model.dof_damping[arm_v], dtype=np.float64) * dq_arm
        )
        tau_ext = tau_id - tau_act
        if float(np.linalg.norm(tau_ext)) < 1e-4:
            return 0.0

        J_arm = np.vstack([jacp[:, arm_v], jacr[:, arm_v]])
        lam = 0.18
        A = J_arm @ J_arm.T + (lam * lam) * np.eye(6, dtype=np.float64)
        wrench = np.linalg.solve(A, J_arm @ tau_ext)
        return float(np.linalg.norm(wrench[:3]))

    def render_camera_rgbd(
        self, camera_name: str, width: int, height: int, render_depth: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Render upright RGB (uint8) and optional metric depth (float32, meters) on demand."""
        sim = self._env.sim
        if render_depth:
            rgb_raw, depth_raw = sim.render(
                width=int(width), height=int(height), camera_name=str(camera_name), depth=True
            )
            mj_model = sim.model._model
            extent = float(mj_model.stat.extent)
            near = float(mj_model.vis.map.znear) * extent
            far = float(mj_model.vis.map.zfar) * extent
            denom = np.maximum(1.0 - np.asarray(depth_raw, dtype=np.float64) * (1.0 - near / far), 1e-6)
            depth_m = (near / denom).astype(np.float32)
            rgb_up = np.ascontiguousarray(rgb_raw[::-1, :, :3], dtype=np.uint8)
            depth_up = np.ascontiguousarray(depth_m[::-1, :], dtype=np.float32)
            if depth_up.ndim == 3:
                depth_up = depth_up[:, :, 0]
            return rgb_up, depth_up

        rgb_raw = sim.render(
            width=int(width), height=int(height), camera_name=str(camera_name), depth=False
        )
        return np.ascontiguousarray(rgb_raw[::-1, :, :3], dtype=np.uint8), None

    @property
    def horizon_reached(self) -> bool:
        """True once the official RoboCasa episode horizon is reached (forbids post-horizon stepping)."""
        h = getattr(self._env, "horizon", None)
        t = getattr(self._env, "timestep", 0)
        return bool(getattr(self._env, "done", False) or (h is not None and int(t) >= int(h)))

    def step_action(
        self,
        arm_delta: np.ndarray,
        gripper_cmd: float,
        base_vel: Optional[np.ndarray] = None,
        base_mode: float = -1.0,
    ) -> None:
        """Send one composite control command and integrate pure wheel-drive dead-reckoning odometry."""
        if self.horizon_reached:
            return
        robot = self._env.robots[0]
        cc = getattr(robot, "composite_controller", None)
        arm_vec = np.clip(np.asarray(arm_delta, dtype=np.float64)[:6], -1.0, 1.0)
        grip_vec = np.array([float(np.clip(gripper_cmd, -1.0, 1.0))], dtype=np.float64)
        bv_cmd = np.zeros(3, dtype=np.float64)
        if base_vel is not None:
            src = np.asarray(base_vel, dtype=np.float64).ravel()
            bv_cmd[: min(3, src.size)] = np.clip(src[: min(3, src.size)], -1.0, 1.0)

        if cc is not None and hasattr(cc, "create_action_vector"):
            action_dict: Dict[str, Any] = {
                self._arm_name: arm_vec,
                f"{self._arm_name}_gripper": grip_vec,
            }
            if "base" in getattr(cc, "_action_split_indexes", {}):
                s, e = cc._action_split_indexes["base"]
                bdim = max(0, int(e - s))
                if bdim > 0:
                    bv_out = np.zeros(bdim, dtype=np.float64)
                    if float(base_mode) > 0.0:
                        bv_out[: min(bdim, 3)] = bv_cmd[: min(bdim, 3)]
                    action_dict["base"] = bv_out
            if "torso" in getattr(cc, "_action_split_indexes", {}):
                s, e = cc._action_split_indexes["torso"]
                tdim = max(0, int(e - s))
                if tdim > 0:
                    action_dict["torso"] = np.zeros(tdim, dtype=np.float64)
            if self._is_hybrid_mobile:
                action_dict["base_mode"] = float(base_mode)
            full_action = cc.create_action_vector(action_dict)
        else:
            full_action = np.concatenate([arm_vec, grip_vec]).astype(np.float64)

        self._env.step(full_action)

        # Pure wheel-drive dead-reckoning integration (strictly zero when base_mode <= 0!)
        if self.has_mobile_base and float(base_mode) > 0.0:
            vx_mps = float(bv_cmd[0] * self._base_vel_scale[0])
            vy_mps = float(bv_cmd[1] * self._base_vel_scale[1])
            vyaw_radps = float(bv_cmd[2] * self._base_vel_scale[2])
            yaw = float(self._odom_pose[2])
            c, s = math.cos(yaw), math.sin(yaw)
            dt = float(self._control_dt)
            self._odom_pose[0] += (vx_mps * c - vy_mps * s) * dt
            self._odom_pose[1] += (vx_mps * s + vy_mps * c) * dt
            self._odom_pose[2] = (yaw + vyaw_radps * dt + math.pi) % (2.0 * math.pi) - math.pi

    def evaluate_external_success(self) -> bool:
        """Evaluator-only benchmark predicate (STRICTLY external to policy loop; raises on broken grader)."""
        return bool(self._env._check_success())

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Unified Skydive-RUA RoboCasa Environment Adapter (Zero Sim-State Oracle)
# ---------------------------------------------------------------------------
class RoboCasaHarnessEnv:
    """Zero-oracle Skydive-RUA adapter for RoboCasa kitchen manipulation benchmarks."""

    def __init__(
        self,
        env_name: str = "PickPlaceCounterToCabinet",
        robots: str = "PandaOmron",
        split: Optional[str] = "pretrain",
        seed: int = 0,
        layout_ids: Optional[Any] = None,
        style_ids: Optional[Any] = None,
        layout_and_style_ids: Optional[Any] = None,
        obj_registries: Tuple[str, ...] = ("objaverse", "lightwheel"),
        generative_textures: Optional[str] = None,
        primary_camera: str = DEFAULT_PRIMARY_CAMERA,
        secondary_camera: str = DEFAULT_SECONDARY_CAMERA,
        wrist_camera: str = DEFAULT_WRIST_CAMERA,
        agentview_w: int = 640,
        agentview_h: int = 480,
        wrist_w: int = 512,
        wrist_h: int = 512,
        allow_sim_oracle: bool = False,
        z_table_safe: float = Z_TABLE_SAFE,
        enable_mobile_base: bool = False,
        settle_steps: int = 5,
        optimize_render: bool = True,
        render_gpu_device_id: int = -1,
        workspace_x_bounds: Optional[Tuple[float, float]] = None,
        workspace_y_bounds: Optional[Tuple[float, float]] = None,
        workspace_z_max: Optional[float] = None,
        max_depth_validation_age_steps: int = MAX_DEPTH_VALIDATION_AGE_STEPS,
        max_depth_validation_age_s: float = MAX_DEPTH_VALIDATION_AGE_S,
        backend: Optional[Any] = None,
    ) -> None:
        if bool(allow_sim_oracle):
            raise PermissionError(
                "RoboCasaHarnessEnv forbids simulator oracle mode (`allow_sim_oracle=True`). "
                "Use calibrated RGB-D + robot encoder/odometry FK (`allow_sim_oracle=False`)."
            )

        self.env_name = str(env_name)
        self.robots = str(robots)
        self.split = split
        self.seed_val = int(seed)
        self.allow_sim_oracle = False
        self.primary_camera = str(primary_camera)
        self.secondary_camera = str(secondary_camera)
        self.wrist_camera = str(wrist_camera)
        self.agentview_w = int(agentview_w)
        self.agentview_h = int(agentview_h)
        self.wrist_w = int(wrist_w)
        self.wrist_h = int(wrist_h)
        self.settle_steps = int(settle_steps)
        # Mobile base stays locked unless a calibrated base-height traversability sensor is provided
        self.enable_mobile_base = False
        self._z_table_safe_nominal = float(z_table_safe)
        self._step_lock = threading.Lock()

        if backend is not None:
            self._backend = backend
        else:
            cam_list = [self.primary_camera]
            if self.secondary_camera and self.secondary_camera not in cam_list:
                cam_list.append(self.secondary_camera)
            if self.wrist_camera and self.wrist_camera not in cam_list:
                cam_list.append(self.wrist_camera)
            self._backend = _LiveRoboCasaBackend(
                env_name=self.env_name,
                robots=self.robots,
                split=self.split,
                seed=self.seed_val,
                layout_ids=layout_ids,
                style_ids=style_ids,
                layout_and_style_ids=layout_and_style_ids,
                obj_registries=tuple(obj_registries),
                generative_textures=generative_textures,
                camera_names=cam_list,
                agentview_w=self.agentview_w,
                agentview_h=self.agentview_h,
                wrist_w=self.wrist_w,
                wrist_h=self.wrist_h,
                optimize_render=optimize_render,
                render_gpu_device_id=render_gpu_device_id,
            )

        # Pure local episode-odometry frame (`robot_base`): origin strictly [0, 0, 0] (ZERO world anchor!)
        self.coordinate_frame = COORDINATE_FRAME_NAME
        self.frame_id = COORDINATE_FRAME_NAME
        self._table_z_odom: float = 0.0
        self.z_table_safe: float = float(z_table_safe)
        self.empty_grasp_width: float = EMPTY_GRASP_WIDTH
        self.shoulder_pos_frame: np.ndarray = SHOULDER_FALLBACK_OFFSET_BASE.copy()
        self.max_arm_reach_m: float = MAX_ARM_REACH_M
        self.min_base_radius_m: float = MIN_BASE_RADIUS_M

        self._user_workspace_bounds: set[str] = set()
        if workspace_x_bounds is not None:
            self._user_workspace_bounds.add("x")
            self.workspace_x_bounds = (float(workspace_x_bounds[0]), float(workspace_x_bounds[1]))
        else:
            self.workspace_x_bounds = (-MAX_ARM_REACH_M, MAX_ARM_REACH_M)
        if workspace_y_bounds is not None:
            self._user_workspace_bounds.add("y")
            self.workspace_y_bounds = (float(workspace_y_bounds[0]), float(workspace_y_bounds[1]))
        else:
            self.workspace_y_bounds = (-MAX_ARM_REACH_M, MAX_ARM_REACH_M)
        if workspace_z_max is not None:
            self._user_workspace_bounds.add("z_max")
            self.workspace_z_max = float(workspace_z_max)
        else:
            self.workspace_z_max = float(SHOULDER_FALLBACK_OFFSET_BASE[2] + MAX_ARM_REACH_M)

        # Live spatially bounded RGB-D support patches, live depth-ray views & bounded freshness state
        self._support_patches: List[SupportPatch] = []
        self._live_depth_views: List[Dict[str, Any]] = []
        self._primary_patch_cells: frozenset[Tuple[int, int]] = frozenset()
        self._primary_patch_z_frame: float = 0.0
        self._primary_patch_uncertainty_m: float = 1.0
        self._calibration_odom_pose: np.ndarray = np.zeros(3, dtype=np.float64)
        self.max_depth_validation_age_steps: int = max(1, int(max_depth_validation_age_steps))
        self.max_depth_validation_age_s: float = max(0.5, float(max_depth_validation_age_s))
        self._support_plane_last_validated_step: int = -(10**9)
        self._support_plane_last_validated_mono: float = -1e9
        self.support_plane_confidence: float = 0.0
        self.support_plane_residual_std: float = 1.0
        self.support_plane_uncertainty_m: float = 1.0
        self.support_plane_xy_extent_m: Tuple[float, float] = (0.0, 0.0)
        self.support_plane_valid: bool = False
        self._support_plane_valid: bool = False
        self._protective_stop_latched: bool = False

        self._last_gripper_cmd: float = -1.0
        self._sim_steps_total: int = 0
        self._is_reset: bool = False
        self.task_instruction: str = ""

    @property
    def control_freq(self) -> float:
        return float(getattr(self._backend, "control_freq", 20.0))

    @property
    def control_dt(self) -> float:
        return float(getattr(self._backend, "control_dt", 1.0 / max(self.control_freq, 1.0)))

    @property
    def mobile_base_active(self) -> bool:
        return False

    @property
    def effective_reach_m(self) -> float:
        return MAX_ARM_REACH_M

    @property
    def support_plane_z(self) -> float:
        return float(self._primary_patch_z_frame)

    @property
    def tcp_pose(self) -> List[float]:
        return self.get_tcp_pose()

    # ------------------------------------------------------------------
    # Pure Local Odometry <-> `robot_base` Vertical Offset (Zero World Anchor)
    # ------------------------------------------------------------------
    def _odom_to_frame(self, pts_odom: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_odom, dtype=np.float64)
        offset = np.array([0.0, 0.0, self._table_z_odom], dtype=np.float64)
        if arr.ndim == 1:
            return arr - offset
        return arr - offset[None, :]

    def _frame_to_odom(self, pts_frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_frame, dtype=np.float64)
        offset = np.array([0.0, 0.0, self._table_z_odom], dtype=np.float64)
        if arr.ndim == 1:
            return arr + offset
        return arr + offset[None, :]

    def _odom_cam_to_frame_cam(self, T_odom_c: np.ndarray) -> np.ndarray:
        T_f_c = np.asarray(T_odom_c, dtype=np.float64).copy()
        T_f_c[2, 3] -= self._table_z_odom
        return T_f_c

    # ------------------------------------------------------------------
    # Spatially Bounded Live RGB-D Support & Depth-Ray Visibility
    # ------------------------------------------------------------------
    def _detect_support_patches_from_rgbd(
        self,
        fk: Mapping[str, Any],
        depth_maps: Optional[Mapping[str, Optional[np.ndarray]]] = None,
    ) -> Tuple[List[SupportPatch], Optional[SupportPatch], List[Dict[str, Any]]]:
        """Detect all valid 8-connected non-graspable horizontal patches inside URDF arm reach sphere.

        Pure local-frame RGB-D geometry: zero vertical cutoff, zero lower-surface bias, zero arbitrary
        forward work-center constant. Returns `(all_valid_patches, primary_patch_or_none, depth_views)`.
        """
        cam_candidates = [self.primary_camera]
        if self.secondary_camera and self.secondary_camera not in cam_candidates:
            cam_candidates.append(self.secondary_camera)

        sh_odom = np.asarray(fk["shoulder_pos_odom"], dtype=np.float64)
        eef_odom = np.asarray(fk["eef_pos_odom"], dtype=np.float64)
        links_odom = np.asarray(fk["link_positions_odom"], dtype=np.float64)
        if "robot_geom_centers_odom" in fk and "robot_geom_radii" in fk:
            geom_centers_odom = np.asarray(fk["robot_geom_centers_odom"], dtype=np.float64)
            geom_radii = np.asarray(fk["robot_geom_radii"], dtype=np.float64)
        else:
            geom_centers_odom = links_odom
            geom_radii = np.full(links_odom.shape[0], 0.11, dtype=np.float64)
        cameras_odom = fk["cameras_odom"]

        pts_chunks: List[np.ndarray] = []
        depth_views: List[Dict[str, Any]] = []
        step = 4
        for cname in cam_candidates:
            cinfo = cameras_odom.get(cname)
            if cinfo is None:
                continue
            if depth_maps is not None and cname in depth_maps:
                depth_up = depth_maps[cname]
            else:
                _, depth_up = self._backend.render_camera_rgbd(
                    cname, self.agentview_w, self.agentview_h, render_depth=True
                )
            if depth_up is None:
                continue

            depth_arr = np.asarray(depth_up, dtype=np.float32)
            if depth_arr.ndim != 2 or depth_arr.size == 0:
                continue
            h_img, w_img = int(depth_arr.shape[0]), int(depth_arr.shape[1])

            K = (
                np.asarray(cinfo["K"], dtype=np.float64)
                if "K" in cinfo
                else pinhole_intrinsics_from_fovy(float(cinfo["fovy_deg"]), w_img, h_img)
            )
            T_odom_c = np.asarray(cinfo["T_odom_cam"], dtype=np.float64)

            ds = np.asarray(depth_arr, dtype=np.float64)[::step, ::step]
            h_s, w_s = ds.shape
            us = (np.arange(w_s, dtype=np.float64) * step)[None, :]
            vs = (np.arange(h_s, dtype=np.float64) * step)[:, None]
            valid = np.isfinite(ds) & (ds > 0.15) & (ds < 4.5)
            if int(np.count_nonzero(valid)) < 20:
                continue

            depth_views.append(
                {
                    "camera_name": cname,
                    "depth": depth_arr,
                    "K": K.copy(),
                    "T_odom_cam": T_odom_c.copy(),
                    "geom_centers_odom": geom_centers_odom.copy(),
                    "geom_radii": geom_radii.copy(),
                    "width": w_img,
                    "height": h_img,
                }
            )

            fx, fy = float(K[0, 0]), float(K[1, 1])
            cx, cy = float(K[0, 2]), float(K[1, 2])
            z_c = ds[valid]
            x_c = (us.repeat(h_s, axis=0)[valid] - cx) * z_c / fx
            y_c = (vs.repeat(w_s, axis=1)[valid] - cy) * z_c / fy
            pts_c = np.stack([x_c, y_c, z_c], axis=-1)
            pts_odom = pts_c @ T_odom_c[:3, :3].T + T_odom_c[:3, 3][None, :]

            # Full symmetric URDF arm reach sphere around current shoulder (zero vertical/directional cutoff!)
            sh_dist = np.linalg.norm(pts_odom - sh_odom[None, :], axis=1)
            ws_mask = sh_dist <= (MAX_ARM_REACH_M + 0.15)
            if int(np.count_nonzero(ws_mask)) < 16:
                continue

            p_cand = pts_odom[ws_mask]
            # Mask robot self-links via exact URDF FK geom bounding spheres
            if geom_centers_odom.shape[0] > 0:
                d_geoms = np.linalg.norm(p_cand[:, None, :] - geom_centers_odom[None, :, :], axis=2)
                clear_geoms = d_geoms - (geom_radii[None, :] + 0.025)
                p_cand = p_cand[np.min(clear_geoms, axis=1) > 0.0]
            if p_cand.shape[0] >= 16:
                pts_chunks.append(p_cand)

        if not pts_chunks or not depth_views:
            return [], None, []

        pts_all = np.concatenate(pts_chunks, axis=0)
        if pts_all.shape[0] < 24:
            return [], None, []

        z_all = pts_all[:, 2]
        # Deterministic 1.5cm Z-bin candidates (finds small elevated shelves & recessed sinks too!)
        bin_w = 0.015
        z_bins = np.floor(z_all / bin_w).astype(np.int32)
        uniq_bins, bin_counts = np.unique(z_bins, return_counts=True)
        cand_order = np.argsort(-bin_counts)
        cand_zs = [
            float(np.median(z_all[z_bins == int(uniq_bins[idx])]))
            for idx in cand_order
            if int(bin_counts[idx]) >= 20
        ]
        tol = 0.0065
        cell_m = 0.03
        min_cells = 4  # minimal connected footprint
        n_tot = float(z_all.size)

        raw_patches: List[SupportPatch] = []
        seen_z_bins: List[float] = []
        for z0 in cand_zs:
            if any(abs(float(z0) - zprev) < 0.014 for zprev in seen_z_bins):
                continue
            in_idx = np.flatnonzero(np.abs(z_all - z0) <= tol)
            if in_idx.size < 20:
                continue

            xy_in = pts_all[in_idx, :2]
            gx = np.floor(xy_in[:, 0] / cell_m).astype(np.int32)
            gy = np.floor(xy_in[:, 1] / cell_m).astype(np.int32)
            cell_map: Dict[Tuple[int, int], List[int]] = {}
            for k in range(in_idx.size):
                cell_map.setdefault((int(gx[k]), int(gy[k])), []).append(int(in_idx[k]))

            # Extract ALL 8-connected components exceeding gripper jaw width on both axes
            visited: set[Tuple[int, int]] = set()
            for cell in cell_map:
                if cell in visited:
                    continue
                stack = [cell]
                visited.add(cell)
                comp_cells: List[Tuple[int, int]] = []
                comp_pts_idx: List[int] = []
                while stack:
                    cx_i, cy_i = stack.pop()
                    comp_cells.append((cx_i, cy_i))
                    comp_pts_idx.extend(cell_map[(cx_i, cy_i)])
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nb = (cx_i + dx, cy_i + dy)
                            if nb in cell_map and nb not in visited:
                                visited.add(nb)
                                stack.append(nb)

                if len(comp_cells) < min_cells or len(comp_pts_idx) < 20:
                    continue

                comp_pts = pts_all[np.asarray(comp_pts_idx, dtype=np.int32)]
                xmin, xmax = float(np.min(comp_pts[:, 0])), float(np.max(comp_pts[:, 0]))
                ymin, ymax = float(np.min(comp_pts[:, 1])), float(np.max(comp_pts[:, 1]))
                # Support/obstacle surface must exceed physical parallel-jaw max opening on both axes
                if (xmax - xmin) <= FRANKA_MAX_GRIPPER_WIDTH_M or (ymax - ymin) <= FRANKA_MAX_GRIPPER_WIDTH_M:
                    continue

                train_pts = comp_pts[::2]
                val_pts = comp_pts[1::2]
                if train_pts.shape[0] < 8 or val_pts.shape[0] < 8:
                    continue
                mean_p = np.mean(train_pts, axis=0)
                _, _, vh = np.linalg.svd(train_pts - mean_p, full_matrices=False)
                normal = vh[-1]
                nz = abs(float(normal[2]))
                if nz < 0.98:
                    continue

                val_resid = np.abs((val_pts - mean_p) @ normal)
                resid_std = float(np.std(val_resid))
                n_in = int(comp_pts.shape[0])
                height_unc = float(1.96 * resid_std / math.sqrt(float(n_in)) + 0.5 * resid_std)
                if resid_std > 0.008 or height_unc > 0.005:
                    continue

                z_med = float(np.median(comp_pts[:, 2]))
                seen_z_bins.append(z_med)
                raw_patches.append(
                    SupportPatch(
                        z_frame=z_med,  # temporarily in odom0 Z; shifted to frame Z after primary selection
                        uncertainty_m=round(height_unc, 5),
                        residual_std=round(resid_std, 5),
                        inlier_ratio=round(float(n_in) / n_tot, 4),
                        xy_bounds=(xmin, xmax, ymin, ymax),
                        grid_cells=frozenset(comp_cells),
                        cell_size_m=cell_m,
                        n_points=n_in,
                        normal_z=round(nz, 4),
                        is_primary=False,
                    )
                )

        if not raw_patches:
            return [], None, []

        # Pick primary support patch purely by 3D proximity-weighted cell support around calibrated FK arm midpoint
        ws_centroid_odom = 0.5 * (sh_odom + eef_odom)
        best_idx = 0
        best_score = -1.0
        for i, p in enumerate(raw_patches):
            px = 0.5 * (p.xy_bounds[0] + p.xy_bounds[1])
            py = 0.5 * (p.xy_bounds[2] + p.xy_bounds[3])
            dist3 = float(np.linalg.norm(np.array([px, py, p.z_frame]) - ws_centroid_odom))
            score = float(len(p.grid_cells)) / max(dist3, MIN_BASE_RADIUS_M)
            if score > best_score:
                best_score = score
                best_idx = i

        raw_patches[best_idx].is_primary = True
        return raw_patches, raw_patches[best_idx], depth_views

    @staticmethod
    def _grid_iou(
        cells_a: frozenset[Tuple[int, int]], cells_b: frozenset[Tuple[int, int]]
    ) -> float:
        """Bidirectional XY grid-cell IoU (prevents small interior patches from hijacking correspondence)."""
        if not cells_a or not cells_b:
            return 0.0
        inter = len(cells_a & cells_b)
        union = len(cells_a | cells_b)
        if inter > 0 and union > 0:
            return float(inter) / float(union)
        # 1-cell neighborhood fallback when robot arm partially occludes exact boundary cells
        dil_a: set[Tuple[int, int]] = set()
        for cx, cy in cells_a:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    dil_a.add((cx + dx, cy + dy))
        dil_b: set[Tuple[int, int]] = set()
        for cx, cy in cells_b:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    dil_b.add((cx + dx, cy + dy))
        d_inter = len(dil_a & dil_b)
        d_union = len(dil_a | dil_b)
        return (float(d_inter) / float(d_union)) * 0.5 if d_union > 0 else 0.0

    def _invalidate_support_plane(self) -> None:
        self._support_patches = []
        self._live_depth_views = []
        self._primary_patch_z_frame = 0.0
        self._primary_patch_uncertainty_m = 1.0
        self._support_plane_last_validated_step = -(10**9)
        self._support_plane_last_validated_mono = -1e9
        self.support_plane_valid = False
        self._support_plane_valid = False
        self.support_plane_confidence = 0.0
        self.support_plane_residual_std = 1.0
        self.support_plane_uncertainty_m = 1.0
        self.support_plane_xy_extent_m = (0.0, 0.0)

    def _apply_detected_patches(
        self,
        raw_patches: List[SupportPatch],
        primary: Optional[SupportPatch],
        depth_views: List[Dict[str, Any]],
        cur_odom: np.ndarray,
        reanchor_origin: bool,
    ) -> None:
        if primary is None or not raw_patches or not depth_views:
            self._invalidate_support_plane()
            return

        chosen_idx = -1
        if reanchor_origin:
            for i, p in enumerate(raw_patches):
                if p.is_primary:
                    chosen_idx = i
                    break
            if chosen_idx < 0:
                self._invalidate_support_plane()
                return
            chosen = raw_patches[chosen_idx]
            self._table_z_odom = float(chosen.z_frame)
            self._primary_patch_cells = chosen.grid_cells
        else:
            # Match live primary patch strictly by XY footprint overlap at the same workstation!
            dp = np.asarray(cur_odom[:2], dtype=np.float64) - self._calibration_odom_pose[:2]
            dyaw = abs(
                (float(cur_odom[2]) - float(self._calibration_odom_pose[2]) + math.pi) % (2.0 * math.pi)
                - math.pi
            )
            same_station = bool(
                len(self._primary_patch_cells) > 0
                and float(np.linalg.norm(dp)) <= MOBILE_BASE_FRESHNESS_RADIUS_M
                and dyaw <= 0.35
            )
            if same_station:
                best_iou = 0.0
                for i, p in enumerate(raw_patches):
                    if p.normal_z < 0.98:
                        continue
                    dz = abs((p.z_frame - self._table_z_odom) - self._primary_patch_z_frame)
                    if dz > 0.15:
                        continue
                    iou = self._grid_iou(p.grid_cells, self._primary_patch_cells)
                    if iou > best_iou:
                        best_iou = iou
                        chosen_idx = i
                if chosen_idx < 0 or best_iou < 0.15:
                    # Bidirectional XY IoU correspondence lost without base motion -> fail closed!
                    self._invalidate_support_plane()
                    return
                chosen = raw_patches[chosen_idx]
            else:
                for i, p in enumerate(raw_patches):
                    if p.is_primary:
                        chosen_idx = i
                        break
                if chosen_idx < 0:
                    self._invalidate_support_plane()
                    return
                chosen = raw_patches[chosen_idx]
                self._primary_patch_cells = chosen.grid_cells

        # Shift patch heights & live camera views into episode `robot_base` frame (`z_frame = z_odom - _table_z_odom`)
        shifted: List[SupportPatch] = []
        for i, p in enumerate(raw_patches):
            shifted.append(
                SupportPatch(
                    z_frame=float(p.z_frame - self._table_z_odom),
                    uncertainty_m=p.uncertainty_m,
                    residual_std=p.residual_std,
                    inlier_ratio=p.inlier_ratio,
                    xy_bounds=p.xy_bounds,
                    grid_cells=p.grid_cells,
                    cell_size_m=p.cell_size_m,
                    n_points=p.n_points,
                    normal_z=p.normal_z,
                    is_primary=(i == chosen_idx),
                )
            )
        live_primary = shifted[chosen_idx]

        frame_views: List[Dict[str, Any]] = []
        for dv in depth_views:
            T_f_c = self._odom_cam_to_frame_cam(dv["T_odom_cam"])
            gc_o = dv.get("geom_centers_odom")
            gc_f = self._odom_to_frame(gc_o) if (gc_o is not None and len(gc_o) > 0) else np.zeros((0, 3))
            gr = dv.get("geom_radii")
            gr_arr = np.asarray(gr, dtype=np.float64) if gr is not None else np.zeros(0, dtype=np.float64)
            frame_views.append(
                {
                    "camera_name": dv["camera_name"],
                    "depth": dv["depth"],
                    "K": dv["K"],
                    "T_frame_cam": T_f_c,
                    "T_cam_frame": np.linalg.inv(T_f_c),
                    "geom_centers_frame": gc_f,
                    "geom_radii": gr_arr,
                    "width": dv["width"],
                    "height": dv["height"],
                }
            )

        self._support_patches = shifted
        self._live_depth_views = frame_views
        self._primary_patch_z_frame = float(live_primary.z_frame)
        self._primary_patch_uncertainty_m = float(live_primary.uncertainty_m)
        self.z_table_safe = float(
            self._primary_patch_z_frame + self._primary_patch_uncertainty_m + self._z_table_safe_nominal
        )
        self._calibration_odom_pose = np.asarray(cur_odom, dtype=np.float64).copy()
        self._support_plane_last_validated_step = int(self._sim_steps_total)
        self._support_plane_last_validated_mono = float(time.monotonic())
        self.support_plane_confidence = float(live_primary.inlier_ratio)
        self.support_plane_residual_std = float(live_primary.residual_std)
        self.support_plane_uncertainty_m = float(live_primary.uncertainty_m)
        self.support_plane_xy_extent_m = (
            round(live_primary.xy_bounds[1] - live_primary.xy_bounds[0], 3),
            round(live_primary.xy_bounds[3] - live_primary.xy_bounds[2], 3),
        )
        self.support_plane_valid = True
        self._support_plane_valid = True

    def _calibrate_frame_and_kinematics(self) -> None:
        """Calibrate episode local frame & spatially bounded RGB-D support patches (fail-closed)."""
        enc = self._backend.read_robot_encoders()
        fk = self._backend.compute_robot_fk(enc)

        raw_patches, primary, depth_views = self._detect_support_patches_from_rgbd(fk)
        self._apply_detected_patches(
            raw_patches, primary, depth_views, enc["odom_pose"], reanchor_origin=True
        )
        if not self._support_plane_valid:
            self.z_table_safe = self._z_table_safe_nominal
        self.shoulder_pos_frame = self._odom_to_frame(fk["shoulder_pos_odom"])

        reach_xy = self.effective_reach_m
        if "x" not in self._user_workspace_bounds:
            self.workspace_x_bounds = (-reach_xy, reach_xy)
        if "y" not in self._user_workspace_bounds:
            self.workspace_y_bounds = (-reach_xy, reach_xy)
        if "z_max" not in self._user_workspace_bounds:
            self.workspace_z_max = float(self.shoulder_pos_frame[2] + MAX_ARM_REACH_M)

    def _is_support_fresh(self, cur_odom: np.ndarray) -> bool:
        if not self._support_plane_valid or not self._support_patches or not self._live_depth_views:
            return False
        age_steps = int(self._sim_steps_total - self._support_plane_last_validated_step)
        if age_steps < 0 or age_steps >= self.max_depth_validation_age_steps:
            return False
        age_s = float(time.monotonic() - self._support_plane_last_validated_mono)
        if age_s < 0.0 or age_s > self.max_depth_validation_age_s:
            return False
        dp = np.asarray(cur_odom[:2], dtype=np.float64) - self._calibration_odom_pose[:2]
        dyaw = abs(
            (float(cur_odom[2]) - float(self._calibration_odom_pose[2]) + math.pi) % (2.0 * math.pi)
            - math.pi
        )
        return bool(float(np.linalg.norm(dp)) <= MOBILE_BASE_FRESHNESS_RADIUS_M and dyaw <= 0.35)

    def _refresh_live_support_unlocked(
        self,
        enc: Mapping[str, Any],
        fk: Optional[Mapping[str, Any]] = None,
        depth_maps: Optional[Mapping[str, Optional[np.ndarray]]] = None,
    ) -> None:
        """Atomically revoke support validity BEFORE capturing/fitting fresh live RGB-D depth."""
        self._invalidate_support_plane()
        fk_cur = fk if fk is not None else self._backend.compute_robot_fk(enc)
        raw_patches, primary, depth_views = self._detect_support_patches_from_rgbd(
            fk_cur, depth_maps=depth_maps
        )
        self._apply_detected_patches(
            raw_patches, primary, depth_views, enc["odom_pose"], reanchor_origin=False
        )

    def _ensure_fresh_support_calibration(
        self, enc: Mapping[str, Any], allow_auto_refresh: bool = True
    ) -> Optional[str]:
        """Verify live calibrated RGB-D support plane; auto-reacquire on bounded age expiry (fail closed!)."""
        cur_odom = enc["odom_pose"]
        if not self._support_plane_valid or not self._support_patches or not self._live_depth_views:
            return (
                "support_plane_uncalibrated: live RGB-D support plane validation failed; "
                "refusing work-surface motion."
            )
        dp = np.asarray(cur_odom[:2], dtype=np.float64) - self._calibration_odom_pose[:2]
        dyaw = abs(
            (float(cur_odom[2]) - float(self._calibration_odom_pose[2]) + math.pi) % (2.0 * math.pi)
            - math.pi
        )
        if float(np.linalg.norm(dp)) > MOBILE_BASE_FRESHNESS_RADIUS_M or dyaw > 0.35:
            return (
                "support_plane_stale: mobile base moved beyond depth freshness radius; "
                "re-acquire live RGB-D observation before actuating."
            )
        age_steps = int(self._sim_steps_total - self._support_plane_last_validated_step)
        age_s = float(time.monotonic() - self._support_plane_last_validated_mono)
        if age_steps < 0 or age_steps >= self.max_depth_validation_age_steps or age_s < 0.0 or age_s > self.max_depth_validation_age_s:
            if not allow_auto_refresh:
                return (
                    "support_plane_stale: live RGB-D validation expired (step or wall-clock age exceeded); "
                    "re-acquire live RGB-D observation before actuating."
                )
            try:
                self._refresh_live_support_unlocked(enc)
            except Exception:
                self._invalidate_support_plane()
                return (
                    "support_plane_uncalibrated: live RGB-D auto-reacquisition raised an exception; "
                    "failing closed."
                )
            if not self._is_support_fresh(cur_odom):
                return (
                    "support_plane_uncalibrated: live RGB-D auto-reacquisition failed validation; "
                    "failing closed."
                )
        return None

    def _patch_covers_xy(self, patch: SupportPatch, x: float, y: float, pad_m: float = GRIPPER_HALF_WIDTH_M) -> bool:
        xmin, xmax, ymin, ymax = patch.xy_bounds
        if x < xmin - pad_m or x > xmax + pad_m or y < ymin - pad_m or y > ymax + pad_m:
            return False
        cm = patch.cell_size_m
        gx = int(math.floor(x / cm))
        gy = int(math.floor(y / cm))
        rad = max(1, int(math.ceil(pad_m / cm)))
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                if (gx + dx, gy + dy) in patch.grid_cells:
                    return True
        return False

    def _check_local_support_clearance(
        self,
        x: float,
        y: float,
        z: float,
        enc: Mapping[str, Any],
        requested_z_min: Optional[float] = None,
        allow_auto_refresh: bool = True,
    ) -> Optional[str]:
        """Validate target `(x, y, z)` against calibrated live RGB-D support-plane floor clearance."""
        fresh_err = self._ensure_fresh_support_calibration(enc, allow_auto_refresh=allow_auto_refresh)
        if fresh_err is not None:
            return fresh_err

        # Non-weakenable hardware safety clearance floor anchored to CURRENT measured primary height!
        # Matches `self.z_table_safe` / `obs["z_table_safe"]` identically to zero millimeter discrepancy!
        base_margin = float(self._z_table_safe_nominal)
        primary_z = float(self._primary_patch_z_frame)
        primary_floor = float(self.z_table_safe)
        if requested_z_min is not None:
            primary_floor = max(primary_floor, float(requested_z_min))

        covering_primary: List[SupportPatch] = []
        covering_lower: List[SupportPatch] = []
        for patch in self._support_patches:
            if not self._patch_covers_xy(patch, x, y, pad_m=GRIPPER_HALF_WIDTH_M):
                continue
            if patch.is_primary:
                covering_primary.append(patch)
            elif patch.z_frame < primary_z - 0.015:
                covering_lower.append(patch)

        # Over a calibrated lower support basin (e.g., recessed sink/drawer floor not covered by primary):
        if (not covering_primary) and covering_lower:
            lp = max(covering_lower, key=lambda p: p.z_frame)
            lower_margin = max(base_margin, float(requested_z_min) - primary_z) if requested_z_min is not None else base_margin
            lower_floor = lp.z_frame + lp.uncertainty_m + lower_margin
            if z < lower_floor:
                return (
                    f"target z={z:.4f}m violates observed lower support floor "
                    f"z_min={lower_floor:.4f}m at xy=({x:.3f}, {y:.3f})."
                )
            return None

        # Primary calibrated work-surface floor (uses CURRENT live measured primary_z, NEVER hardcoded 0.0!)
        if z < primary_floor:
            return (
                f"target z={z:.4f}m violates live primary support floor "
                f"z_min={primary_floor:.4f}m (live z={primary_z:.4f}m) at xy=({x:.3f}, {y:.3f})."
            )
        return None

    # ------------------------------------------------------------------
    # Reset / Close / Pure Proprioceptive Queries
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        with self._step_lock:
            # Invalidate prior calibration atomically at reset entry BEFORE any calibration!
            self._invalidate_support_plane()
            self._primary_patch_cells = frozenset()
            self._protective_stop_latched = False
            self._is_reset = False

            meta = self._backend.reset(seed=seed, settle_steps=self.settle_steps)
            self.task_instruction = str(meta.get("task_instruction", "")).strip()
            if not self.task_instruction:
                raise ValueError("Missing non-empty natural-language instruction from RoboCasa reset.")
            self._last_gripper_cmd = -1.0
            self._sim_steps_total = 0
            self._calibrate_frame_and_kinematics()
            self._is_reset = True

        return self.get_observation()

    def close(self) -> None:
        self._backend.close()

    def get_robot_qpos(self) -> List[float]:
        """Return 7-DoF Franka Panda arm joint encoder angles (rad)."""
        return [float(x) for x in self._backend.read_robot_encoders()["arm_qpos"]]

    def get_base_odometry(self) -> List[float]:
        """Return pure wheel-drive dead-reckoning planar odometry `[dx, dy, dyaw]` in `robot_base`."""
        odom = self._backend.read_robot_encoders()["odom_pose"]
        return [float(odom[0]), float(odom[1]), float(odom[2])]

    def _get_tcp_pos_and_mat(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(tcp_pos_frame, R_eef_frame)` computed strictly via local encoder/odometry FK."""
        fk = self._backend.compute_robot_fk()
        return self._odom_to_frame(fk["eef_pos_odom"]), np.asarray(fk["eef_rot_odom"], dtype=np.float64)

    def get_tcp_pose(self) -> List[float]:
        pos_f, R_eef_f = self._get_tcp_pos_and_mat()
        euler = rot_to_euler_xyz_canonical(R_eef_f)
        return [round(float(v), 5) for v in (*pos_f.tolist(), *euler.tolist())]

    def _gripper_width_from_enc(self, enc: Mapping[str, Any]) -> float:
        fq = np.asarray(enc["finger_qpos"], dtype=np.float64)
        if fq.size >= 2 and np.all(np.isfinite(fq[:2])):
            return float(abs(float(fq[0]) - float(fq[1])))
        if fq.size == 1 and np.isfinite(fq[0]):
            return float(abs(float(fq[0])) * 2.0)
        raise RuntimeError("Missing finite gripper finger encoder readings; refusing synthetic width.")

    def get_gripper_width(self) -> float:
        """Return gripper jaw opening distance in meters strictly from finger joint encoders."""
        return self._gripper_width_from_enc(self._backend.read_robot_encoders())

    def get_robot_link_positions(self) -> List[List[float]]:
        """Return 3D positions of robot URDF links in `robot_base` frame via pure encoder FK."""
        fk = self._backend.compute_robot_fk()
        return [self._odom_to_frame(p).tolist() for p in fk["link_positions_odom"]]

    def get_safety_envelope(self) -> Any:
        """Build calibrated `SafetyEnvelope` synced with current shoulder and live support status."""
        try:
            from streaming_otg import SafetyEnvelope
        except ImportError:
            try:
                from src.streaming_otg import SafetyEnvelope
            except ImportError:
                return None
        enc = self._backend.read_robot_encoders()
        fk = self._backend.compute_robot_fk(enc)
        cur_sh_f = self._odom_to_frame(fk["shoulder_pos_odom"])
        return SafetyEnvelope(
            frame_id=self.coordinate_frame,
            shoulder_pos=tuple(float(x) for x in cur_sh_f[:3]),
            z_min=float(self.z_table_safe),
            z_max=float(self.workspace_z_max),
            x_bounds=(float(self.workspace_x_bounds[0]), float(self.workspace_x_bounds[1])),
            y_bounds=(float(self.workspace_y_bounds[0]), float(self.workspace_y_bounds[1])),
            max_reach_m=float(self.effective_reach_m),
            min_base_radius_m=float(self.min_base_radius_m),
            support_plane_valid=bool(self._is_support_fresh(enc["odom_pose"])),
        )

    # ------------------------------------------------------------------
    # Calibrated RGB-D Camera Matrices, Atomic Observations & Projection
    # ------------------------------------------------------------------
    def _resolve_camera_spec(self, camera_id: str) -> Tuple[str, int, int]:
        if camera_id in ("third_person", "agentview", "left", self.primary_camera):
            return self.primary_camera, self.agentview_w, self.agentview_h
        if camera_id in ("third_person_right", "agentview_right", "right", self.secondary_camera):
            return self.secondary_camera, self.agentview_w, self.agentview_h
        if camera_id in ("wrist", "eye_in_hand", DEFAULT_WRIST_CAMERA, self.wrist_camera):
            return self.wrist_camera, self.wrist_w, self.wrist_h
        raise ValueError(f"Unknown camera_id: {camera_id}")

    def get_camera_matrices(
        self, camera_id: str, _fk: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Any]:
        """Return calibrated intrinsics K and local `robot_base` extrinsics ONLY (ZERO world anchor!)."""
        cname, width, height = self._resolve_camera_spec(camera_id)
        fk = _fk if _fk is not None else self._backend.compute_robot_fk()
        cinfo = fk["cameras_odom"].get(cname)
        if cinfo is None:
            raise ValueError(f"Camera '{cname}' is unavailable in robot URDF model.")
        K = (
            np.asarray(cinfo["K"], dtype=np.float64).copy()
            if "K" in cinfo
            else pinhole_intrinsics_from_fovy(float(cinfo["fovy_deg"]), width, height)
        )
        T_f_c = self._odom_cam_to_frame_cam(cinfo["T_odom_cam"])
        return {
            "camera_name": cname,
            "width": width,
            "height": height,
            "K": K,
            "T_frame_cam": T_f_c,
            "T_cam_frame": np.linalg.inv(T_f_c),
        }

    def get_observation(
        self,
        render_depth: bool = True,
        render_wrist: bool = True,
        render_secondary: bool = False,
    ) -> Dict[str, Any]:
        """Atomic sensor snapshot: synchronized encoders + calibrated RGB-D + live support revalidation."""
        with self._step_lock:
            # Atomically revoke prior support validity BEFORE live depth capture so exceptions fail closed!
            if render_depth and self._is_reset:
                self._invalidate_support_plane()

            enc = self._backend.read_robot_encoders()
            fk = self._backend.compute_robot_fk(enc)
            timestamp_s = float(enc["cur_time"])

            av_rgb, av_depth = self._backend.render_camera_rgbd(
                self.primary_camera, self.agentview_w, self.agentview_h, render_depth=render_depth
            )
            if render_wrist:
                wr_rgb, wr_depth = self._backend.render_camera_rgbd(
                    self.wrist_camera, self.wrist_w, self.wrist_h, render_depth=render_depth
                )
            else:
                wr_rgb, wr_depth = None, None

            sec_rgb, sec_depth = None, None
            if (render_secondary or render_depth) and self.secondary_camera in fk["cameras_odom"]:
                if render_secondary:
                    sec_rgb, sec_depth = self._backend.render_camera_rgbd(
                        self.secondary_camera, self.agentview_w, self.agentview_h, render_depth=render_depth
                    )
                elif render_depth:
                    _, sec_depth = self._backend.render_camera_rgbd(
                        self.secondary_camera, self.agentview_w, self.agentview_h, render_depth=True
                    )

            # Re-authorize support plane ONLY after the fresh RGB-D snapshot validates cleanly
            if render_depth and self._is_reset:
                depth_cache = {self.primary_camera: av_depth}
                if sec_depth is not None:
                    depth_cache[self.secondary_camera] = sec_depth
                raw_patches, primary, depth_views = self._detect_support_patches_from_rgbd(
                    fk, depth_maps=depth_cache
                )
                self._apply_detected_patches(
                    raw_patches, primary, depth_views, enc["odom_pose"], reanchor_origin=False
                )

            cam_av = self.get_camera_matrices("third_person", _fk=fk)
            cam_wr = self.get_camera_matrices("wrist", _fk=fk)
            cams_dict: Dict[str, Any] = {
                "third_person": cam_av,
                "agentview": cam_av,
                self.primary_camera: cam_av,
                "wrist": cam_wr,
                "robot0_eye_in_hand": cam_wr,
            }
            if self.secondary_camera in fk["cameras_odom"]:
                cam_sec = self.get_camera_matrices("third_person_right", _fk=fk)
                cams_dict["third_person_right"] = cam_sec
                cams_dict[self.secondary_camera] = cam_sec

            pos_f = self._odom_to_frame(fk["eef_pos_odom"])
            R_eef_f = np.asarray(fk["eef_rot_odom"], dtype=np.float64)
            euler = rot_to_euler_xyz_canonical(R_eef_f)
            tcp = [round(float(v), 5) for v in (*pos_f.tolist(), *euler.tolist())]
            cur_sh_f = self._odom_to_frame(fk["shoulder_pos_odom"])
            links_f = [self._odom_to_frame(p).tolist() for p in fk["link_positions_odom"]]
            gw = self._gripper_width_from_enc(enc)
            base_odom = [float(x) for x in enc["odom_pose"]]
            fresh_valid = bool(self._is_support_fresh(enc["odom_pose"]))

        obs: Dict[str, Any] = {
            "timestamp_s": timestamp_s,
            "agentview_rgb": av_rgb,
            "agentview_image": av_rgb,
            "third_person_rgb": av_rgb,
            "agentview_depth": av_depth,
            "third_person_depth": av_depth,
            "wrist_rgb": wr_rgb,
            "robot0_eye_in_hand_image": wr_rgb,
            "wrist_depth": wr_depth,
            "robot0_eye_in_hand_depth": wr_depth,
            "robot_tcp": tcp,
            "robot_qpos": [float(x) for x in enc["arm_qpos"]],
            "robot_base_odometry": base_odom,
            "robot_link_positions": links_f,
            "gripper_width_m": gw,
            "cameras": cams_dict,
            "coordinate_frame": self.coordinate_frame,
            "frame_origin": [0.0, 0.0, 0.0],  # strictly local robot_base frame (ZERO world anchor!)
            "shoulder_pos_frame": cur_sh_f.tolist(),
            "z_table_safe": float(self.z_table_safe),
            "support_plane_z": float(self._primary_patch_z_frame),
            "support_plane_confidence": self.support_plane_confidence,
            "support_plane_residual_std": self.support_plane_residual_std,
            "support_plane_uncertainty_m": self.support_plane_uncertainty_m,
            "support_plane_xy_extent_m": list(self.support_plane_xy_extent_m),
            "support_plane_valid": fresh_valid,
            "n_support_patches": len(self._support_patches),
            "workspace_bounds": {
                "x": list(self.workspace_x_bounds),
                "y": list(self.workspace_y_bounds),
                "z_min": self.z_table_safe,
                "z_max": self.workspace_z_max,
                "max_arm_reach_m": self.effective_reach_m,
                "min_base_radius_m": self.min_base_radius_m,
            },
        }
        if sec_rgb is not None:
            obs["agentview_right_rgb"] = sec_rgb
            obs["agentview_right_depth"] = sec_depth
        return obs

    def project_3d_to_agentview(
        self, pts_3d: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(pts_3d, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :3]
        else:
            arr = arr[:, :3]

        cam = self.get_camera_matrices("third_person")
        K = cam["K"]
        T_c_f = cam["T_cam_frame"]
        pts_c = (arr @ T_c_f[:3, :3].T) + T_c_f[:3, 3][None, :]
        z = pts_c[:, 2]
        safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
        uv_h = (pts_c @ K.T) / safe_z[:, None]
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
    # Stationary Current-Stance URDF Arm IK & Admission Gateway
    # ------------------------------------------------------------------
    def _check_ik_reachable(
        self,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        """Validate 6-DoF joint-limited arm IK strictly from the current stance (no blind base motion)."""
        tgt_odom = self._frame_to_odom(target_pos_f)
        R_des_eef_odom = R.from_euler("xyz", target_rpy).as_matrix()

        enc = self._backend.read_robot_encoders()
        fk = self._backend.compute_robot_fk(enc)
        cur_sh_f = self._odom_to_frame(fk["shoulder_pos_odom"])
        first_seed = enc["arm_qpos"] if seed_qpos is None else np.asarray(seed_qpos, dtype=np.float64)
        home_seed = self._backend.home_arm_qpos

        sh_dist = float(np.linalg.norm(target_pos_f - cur_sh_f))
        if sh_dist > MAX_ARM_REACH_M:
            return False, sh_dist - MAX_ARM_REACH_M, first_seed

        ok, pos_err, _, q_out = self._backend.solve_arm_dls_ik(
            tgt_odom, R_des_eef_odom, first_seed, max_iters=14, rot_weight=0.45
        )
        if ok:
            return True, pos_err, q_out
        ok2, pos_err2, _, q_out2 = self._backend.solve_arm_dls_ik(
            tgt_odom, R_des_eef_odom, home_seed, max_iters=18, rot_weight=0.35
        )
        if ok2:
            return True, pos_err2, q_out2
        best_err, best_q = (pos_err2, q_out2) if pos_err2 < pos_err else (pos_err, q_out)
        return False, best_err, best_q

    def check_ik_reachable(
        self, target_pos_f: Sequence[float], target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY
    ) -> Tuple[bool, float]:
        """Fast robot-only URDF IK reachability probe about current FK shoulder."""
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        ok, err, _ = self._check_ik_reachable(p, rpy)
        return ok, err

    def gateway_preview(
        self,
        phases: Sequence[Dict[str, Any]],
        z_min: Optional[float] = None,
        max_phases: int = 16,
    ) -> Optional[str]:
        """Validate 1..16 planned phases using pure robot URDF kinematics & calibrated support floor."""
        with self._step_lock:
            enc = self._backend.read_robot_encoders()
            fresh_err = self._ensure_fresh_support_calibration(enc, allow_auto_refresh=True)
            if fresh_err is not None:
                return fresh_err
            if not isinstance(phases, (list, tuple)) or len(phases) == 0:
                return "Empty phases list: expected 1 to 16 trajectory phases."
            if len(phases) > int(max_phases):
                return f"Too many phases ({len(phases)} > {int(max_phases)})."

            fk = self._backend.compute_robot_fk(enc)
            cur_sh_f = self._odom_to_frame(fk["shoulder_pos_odom"])
            ik_seed: Optional[np.ndarray] = None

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
                if not np.isfinite(gval) or not (0.0 <= gval <= 1.0):
                    return f"Phase {idx} ({pname}): gripper={gval:.3f} out of normalized [0.0, 1.0] range."

                x, y, z = float(arr[0]), float(arr[1]), float(arr[2])
                if not (self.workspace_x_bounds[0] <= x <= self.workspace_x_bounds[1]):
                    return (
                        f"Phase {idx} ({pname}): x={x:.3f}m outside calibrated geofence "
                        f"[{self.workspace_x_bounds[0]:.2f}, {self.workspace_x_bounds[1]:.2f}]m."
                    )
                if not (self.workspace_y_bounds[0] <= y <= self.workspace_y_bounds[1]):
                    return (
                        f"Phase {idx} ({pname}): y={y:.3f}m outside calibrated geofence "
                        f"[{self.workspace_y_bounds[0]:.2f}, {self.workspace_y_bounds[1]:.2f}]m."
                    )
                if z > self.workspace_z_max:
                    return (
                        f"Phase {idx} ({pname}): z={z:.3f}m exceeds shoulder-derived max height "
                        f"{self.workspace_z_max:.2f}m."
                    )

                clr_err = self._check_local_support_clearance(
                    x, y, z, enc, requested_z_min=z_min, allow_auto_refresh=False
                )
                if clr_err is not None:
                    return f"Phase {idx} ({pname}): {clr_err}"

                cur_sh_dist = float(np.linalg.norm(arr[:3] - cur_sh_f))
                if cur_sh_dist > MAX_ARM_REACH_M:
                    return (
                        f"Phase {idx} ({pname}): target {np.round(arr[:3], 3).tolist()} exceeds "
                        f"Franka Panda URDF reach ({cur_sh_dist:.3f}m > {MAX_ARM_REACH_M:.2f}m)."
                    )

                reachable, ik_err, ik_seed = self._check_ik_reachable(
                    arr[:3], arr[3:6], seed_qpos=ik_seed
                )
                if not reachable:
                    return (
                        f"Phase {idx} ({pname}): IK unreachable at {np.round(arr[:3], 3).tolist()} "
                        f"(residual={ik_err:.3f}m)."
                    )
        return None

    # ------------------------------------------------------------------
    # Hardware-Parametric Trajectory Interpolation & Closed-Loop Servo
    # ------------------------------------------------------------------
    def _wrap_topdown_yaw_symmetry(
        self,
        target_pose: Sequence[float],
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> np.ndarray:
        """Apply exact 180-deg parallel-jaw symmetry about local TCP +Z ONLY when verified open & unloaded."""
        tgt = np.asarray(target_pose, dtype=np.float64).copy()
        if allow_jaw_symmetry is False:
            return tgt
        # Require verified open & unloaded gripper even if caller explicitly requests symmetry
        if gripper is None or float(gripper) < 0.5:
            return tgt
        if self._last_gripper_cmd > 0.0 or self.get_gripper_width() < 0.055:
            return tgt

        _, R_cur = self._get_tcp_pos_and_mat()
        R_tgt = R.from_euler("xyz", tgt[3:6]).as_matrix()
        R_alt = R_tgt @ np.diag([-1.0, -1.0, 1.0])
        ang_orig = float(np.linalg.norm(R.from_matrix(R_tgt @ R_cur.T).as_rotvec()))
        ang_alt = float(np.linalg.norm(R.from_matrix(R_alt @ R_cur.T).as_rotvec()))
        if ang_alt + 1e-3 < ang_orig:
            tgt[3:6] = rot_to_euler_xyz_canonical(R_alt)
        return tgt

    def interpolate_40hz(
        self,
        target_pose: Sequence[float],
        speed: str = "normal",
        gripper: Optional[float] = None,
        allow_jaw_symmetry: Optional[bool] = None,
    ) -> List[np.ndarray]:
        """Generate SI-unit time-parameterized TCP waypoints derived dynamically from `control_dt`."""
        tgt = self._wrap_topdown_yaw_symmetry(
            target_pose, gripper=gripper, allow_jaw_symmetry=allow_jaw_symmetry
        )
        cur_pos, R_cur = self._get_tcp_pos_and_mat()
        tgt_pos = tgt[:3]
        R_tgt = R.from_euler("xyz", tgt[3:6]).as_matrix()
        dt = max(1e-4, float(self.control_dt))

        dp = tgt_pos - cur_pos
        pos_dist = float(np.linalg.norm(dp))
        rel_rotvec = R.from_matrix(R_tgt @ R_cur.T).as_rotvec()
        rot_dist = float(np.linalg.norm(rel_rotvec))

        if pos_dist < 0.025 and rot_dist < 0.15:
            if DEFAULT_MOTION_CONFIG is not None:
                dwell_s = (
                    DEFAULT_MOTION_CONFIG.release_max_s
                    if (gripper is not None and float(gripper) >= 0.5)
                    else DEFAULT_MOTION_CONFIG.grasp_max_s
                )
            else:
                dwell_s = 0.45 if (gripper is not None and float(gripper) >= 0.5) else 0.65
            n_dwell = max(1, int(math.ceil(dwell_s / dt)))
            return [tgt.copy() for _ in range(n_dwell)]

        if DEFAULT_MOTION_CONFIG is not None:
            prof = DEFAULT_MOTION_CONFIG.get_profile(speed)
            min_move_s, axis_v, l2_v, rot_v, settle_s = (
                prof.min_move_s,
                prof.axis_speed_mps,
                prof.l2_speed_mps,
                prof.rot_speed_radps,
                prof.settle_s,
            )
        else:
            speed_map = {
                "fast": (0.15, 0.52, 0.72, 2.8, 0.05),
                "normal": (0.20, 0.34, 0.48, 2.0, 0.10),
                "precise": (0.25, 0.18, 0.25, 1.4, 0.20),
            }
            min_move_s, axis_v, l2_v, rot_v, settle_s = speed_map.get(str(speed), speed_map["normal"])

        linf_dist = float(np.max(np.abs(dp)))
        dur_s = max(
            min_move_s,
            linf_dist / max(axis_v, 1e-6),
            pos_dist / max(l2_v, 1e-6),
            rot_dist / max(rot_v, 1e-6),
        )
        n_move = max(1, int(math.ceil(dur_s / dt)))
        settle_n = max(0, int(round(settle_s / dt)))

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

    def step_controller(
        self, target_pose: Sequence[float], gripper: float
    ) -> ControllerStepState:
        """Run one closed-loop current-stance OSC_POSE servo step (mobile base locked, fail-closed)."""
        with self._step_lock:
            enc = self._backend.read_robot_encoders()

            tgt = np.asarray(target_pose, dtype=np.float64)
            if tgt.shape != (6,) or not np.all(np.isfinite(tgt)):
                raise ValueError(f"step_controller requires 6 finite floats [x,y,z,r,p,y], got {target_pose!r}.")
            if not np.isfinite(float(gripper)) or not (0.0 <= float(gripper) <= 1.0):
                raise ValueError(f"step_controller requires gripper in [0.0, 1.0], got {gripper!r}.")
            if not (self.workspace_x_bounds[0] <= float(tgt[0]) <= self.workspace_x_bounds[1]) or not (
                self.workspace_y_bounds[0] <= float(tgt[1]) <= self.workspace_y_bounds[1]
            ) or float(tgt[2]) > float(self.workspace_z_max):
                raise ValueError(
                    f"step_controller target {np.round(tgt[:3], 3).tolist()} outside calibrated geofence."
                )

            clr_err = self._check_local_support_clearance(
                float(tgt[0]), float(tgt[1]), float(tgt[2]), enc, allow_auto_refresh=True
            )
            if clr_err is not None:
                if "support_plane_uncalibrated" in clr_err or "support_plane_stale" in clr_err:
                    raise RuntimeError(clr_err)
                raise ValueError(clr_err)

            # Enforce official episode horizon strictly BEFORE advancing physics (distinct from force_exceeded!)
            if bool(getattr(self._backend, "horizon_reached", False)):
                fk_h = self._backend.compute_robot_fk(enc)
                pos_h = self._odom_to_frame(fk_h["eef_pos_odom"])
                R_h = np.asarray(fk_h["eef_rot_odom"], dtype=np.float64)
                euler_h = rot_to_euler_xyz_canonical(R_h)
                gw_h = self._gripper_width_from_enc(enc)
                return ControllerStepState(
                    pos_error=float(np.linalg.norm(tgt[:3] - pos_h)),
                    rot_error=float(
                        np.linalg.norm(R.from_matrix(R.from_euler("xyz", tgt[3:6]).as_matrix() @ R_h.T).as_rotvec())
                    ),
                    force_exceeded=False,
                    gripper_width_m=gw_h,
                    tcp_pose=[round(float(v), 5) for v in (*pos_h.tolist(), *euler_h.tolist())],
                    holding_object_hint=bool(self._last_gripper_cmd > 0.0 and gw_h >= self.empty_grasp_width and gw_h < 0.078),
                    max_contact_force_n=0.0,
                    budget_exhausted=True,
                )

            tgt_pos = tgt[:3]
            R_des = R.from_euler("xyz", tgt[3:6]).as_matrix()
            g_norm = float(np.clip(gripper, 0.0, 1.0))
            grip_cmd = 1.0 if g_norm < 0.5 else -1.0
            self._last_gripper_cmd = grip_cmd

            fk = self._backend.compute_robot_fk(enc)
            cur_pos = self._odom_to_frame(fk["eef_pos_odom"])
            R_cur = np.asarray(fk["eef_rot_odom"], dtype=np.float64)
            R_cur_base = np.asarray(fk["base_rot_odom"], dtype=np.float64)
            cur_sh_f = self._odom_to_frame(fk["shoulder_pos_odom"])

            sh_dist = float(np.linalg.norm(tgt_pos - cur_sh_f))
            if sh_dist > MAX_ARM_REACH_M:
                raise ValueError(
                    f"step_controller target {np.round(tgt_pos, 3).tolist()} exceeds "
                    f"Franka Panda URDF reach ({sh_dist:.3f}m > {MAX_ARM_REACH_M:.2f}m)."
                )

            dp_f = tgt_pos - cur_pos
            drot_f = R.from_matrix(R_des @ R_cur.T).as_rotvec()
            dp_cmd = R_cur_base.T @ dp_f
            drot_cmd = R_cur_base.T @ drot_f

            pos_scale = getattr(self._backend, "_arm_pos_scale", np.array([0.05, 0.05, 0.05]))
            rot_scale = getattr(self._backend, "_arm_rot_scale", np.array([0.50, 0.50, 0.50]))
            a_pos = np.clip((dp_cmd / pos_scale) * 4.5, -1.0, 1.0)
            a_rot = np.clip((drot_cmd / rot_scale) * 2.8, -1.0, 1.0)

            self._backend.step_action(
                arm_delta=np.concatenate([a_pos, a_rot]),
                gripper_cmd=grip_cmd,
                base_vel=np.zeros(3, dtype=np.float64),
                base_mode=-1.0,
            )

            self._sim_steps_total += 1

            post_enc = self._backend.read_robot_encoders()
            post_fk = self._backend.compute_robot_fk(post_enc)
            new_pos = self._odom_to_frame(post_fk["eef_pos_odom"])
            new_R = np.asarray(post_fk["eef_rot_odom"], dtype=np.float64)
            pos_error = float(np.linalg.norm(tgt_pos - new_pos))
            rot_error = float(np.linalg.norm(R.from_matrix(R_des @ new_R.T).as_rotvec()))
            gw = self._gripper_width_from_enc(post_enc)
            max_f = float(self._backend.compute_arm_external_force(post_enc))
            force_exceeded = bool(
                (max_f > ARM_FORCE_WARN_N and pos_error > 0.020) or max_f > ARM_FORCE_HARD_STOP_N
            )
            if force_exceeded:
                self._protective_stop_latched = True
            holding_hint = bool(grip_cmd > 0.0 and gw >= self.empty_grasp_width and gw < 0.078)
            euler_new = rot_to_euler_xyz_canonical(new_R)
            tcp_list = [round(float(v), 5) for v in (*new_pos.tolist(), *euler_new.tolist())]

        return ControllerStepState(
            pos_error=pos_error,
            rot_error=rot_error,
            force_exceeded=force_exceeded,
            gripper_width_m=gw,
            tcp_pose=tcp_list,
            holding_object_hint=holding_hint,
            max_contact_force_n=max_f,
            budget_exhausted=False,
        )

    # ------------------------------------------------------------------
    # External Evaluator-Only Grading & Strict Oracle Ban
    # ------------------------------------------------------------------
    def check_success(self) -> bool:
        """Evaluator-only benchmark success predicate (NEVER called by policy/controller/perception)."""
        return bool(self._backend.evaluate_external_success())

    def get_scene_entities(self) -> List[Dict[str, Any]]:
        """Unconditionally forbidden in RoboCasaHarnessEnv (strict zero-oracle policy)."""
        raise PermissionError(
            "RoboCasaHarnessEnv.get_scene_entities() is FORBIDDEN (strict zero sim-state oracle). "
            "Use VisualRGBDPerception with calibrated RGB-D cameras instead."
        )

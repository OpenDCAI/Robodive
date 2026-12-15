"""RoboCasa Kitchen Manipulation Environment Adapter & Admission Gateway (Skydive-RUA 路 Real2Real).

Real-Robot Deployable Design (`allow_sim_oracle: bool = False`, strictly enforced):
- `allow_sim_oracle=True` is forbidden (`PermissionError`); `get_scene_entities()` unconditionally
  raises `PermissionError`.
- Uses ONLY real-robot sensors & robot URDF self-kinematics:
  1. Calibrated RGB-D cameras (`robot0_agentview_left`, `robot0_agentview_right`,
     `robot0_eye_in_hand`), intrinsics `K`, and robot-encoder-FK extrinsics `T_frame_cam`.
  2. Robot proprioception ONLY: mobile-base planar wheel odometry encoders, torso lift encoder,
     7-DoF Franka Panda arm joint encoders (`qpos`, `qvel`, measured `qfrc_actuator`), and 2-DoF
     parallel-jaw gripper finger encoders.
  3. Isolated robot-only scratch `MjData` URDF kinematics (all non-robot scene `qpos` zeroed):
     computes TCP pose, robot link positions, mounted camera extrinsics, damped least-squares IK
     reachability preview, and arm-only inverse-dynamics external contact force estimation with
     ZERO reads of live simulator body/site/camera world buffers, contacts, or constraint forces.
- Unified Coordinate Frame (`robot_base`, episode odometry frame with RGB-D calibrated support
  plane `z = 0.000m`):
  - Origin at initial robot base XY and RGB-D calibrated work-surface Z, aligned with initial
    robot heading so multi-phase VLM plans stay consistent even when the mobile base repositions.
  - Orientation `[roll, pitch, yaw]` (rad): scipy `"xyz"` Euler of `R_eef = R_site @ _RZ_P90`,
    matching the unified Skydive nominal top-down pose `[pi, 0.0, 0.0]` (fingers open along `+Y`
    at `yaw = 0`, along `+X` at `yaw = pi/2`).
  - Normalized gripper: `1.0` = open (`~0.080m`), `0.0` = closed (`EMPTY_GRASP_WIDTH = 0.0030m`).
- Strictly fail-closed support-plane calibration: if live RGB-D support-plane validation fails
  (and no explicit `calibrated_table_z_world` was provided), BOTH `gateway_preview()` AND
  `step_controller()` refuse execution.
- External-only success grading: `check_success()` wraps `env._check_success()` strictly for
  post-episode external evaluators and is NEVER invoked during perception, planning, preview,
  or closed-loop control.
"""
from __future__ import annotations

import math
import os
import sys
import threading
from dataclasses import dataclass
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

DEFAULT_PRIMARY_CAMERA = "robot0_agentview_left"
DEFAULT_SECONDARY_CAMERA = "robot0_agentview_right"
DEFAULT_WRIST_CAMERA = "robot0_eye_in_hand"

# Franka Panda URDF arm kinematic outer bound around shoulder (>= max legal FK sum of link lengths ~0.94m)
SHOULDER_FALLBACK_OFFSET_BASE = np.array([0.0, 0.0, 0.333], dtype=np.float64)
MAX_ARM_REACH_M = 1.00
COMFORTABLE_ARM_REACH_M = 0.78
MOBILE_BASE_REPOSITION_STOP_M = 0.68
MOBILE_BASE_TARGET_STANDOFF_X_M = 0.50
MAX_MOBILE_REACH_M = 2.00
MIN_BASE_RADIUS_M = 0.14
MOBILE_MAX_LIN_SPEED_CMD = 0.65
MOBILE_MAX_YAW_SPEED_CMD = 0.55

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


def opengl_cam_pose_to_opencv(cam_pos_w: np.ndarray, cam_rot_gl_w: np.ndarray) -> np.ndarray:
    """Convert MuJoCo/OpenGL camera pose (+X right, +Y up, -Z forward) to OpenCV (+X right, +Y down, +Z forward)."""
    T_w_c = np.eye(4, dtype=np.float64)
    T_w_c[:3, :3] = np.asarray(cam_rot_gl_w, dtype=np.float64).reshape(3, 3) @ _OPENGL_TO_OPENCV_CAM
    T_w_c[:3, 3] = np.asarray(cam_pos_w, dtype=np.float64)[:3]
    return T_w_c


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
# Live RoboCasa MuJoCo Backend (Pure Encoder/Odometry FK & Calibrated RGB-D)
# ---------------------------------------------------------------------------
class _LiveRoboCasaBackend:
    """Live RoboCasa MuJoCo simulation backend strictly enforcing the encoder-only FK boundary.

    This backend NEVER reads live `sim.data.xpos`, `sim.data.xmat`, `sim.data.site_xpos`,
    `sim.data.site_xmat`, `sim.data.cam_xpos`, `sim.data.cam_xmat`, `sim.data.contact`,
    `sim.data.qfrc_constraint`, or non-robot scene/object/fixture `qpos`. All robot geometry,
    TCP poses, mounted camera extrinsics, IK previews, and arm contact force estimates are
    reconstructed exclusively from robot joint encoders via an isolated scratch `MjData`.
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

        # Resolve EGL device from environment if caller passed default -1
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

        # Discovered robot-only URDF indices (populated on reset)
        self._arm_name: str = "right"
        self._base_qpos_idx = np.zeros(0, dtype=np.int32)
        self._base_dof_idx = np.zeros(0, dtype=np.int32)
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
        self._cam_ids: Dict[str, int] = {}
        self._eef_align_mat: np.ndarray = _RZ_P90.copy()
        self._is_hybrid_mobile: bool = False
        self._arm_input_ref_frame: str = "base"
        self._arm_pos_scale: np.ndarray = np.array([0.05, 0.05, 0.05], dtype=np.float64)
        self._arm_rot_scale: np.ndarray = np.array([0.50, 0.50, 0.50], dtype=np.float64)
        self._torso_init_qpos: np.ndarray = np.zeros(0, dtype=np.float64)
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
        return bool(self._is_hybrid_mobile and self._base_qpos_idx.size >= 3)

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
        """Discover strictly robot-owned joint, body, site, and camera indices from static MJCF model."""
        sim = self._env.sim
        model = sim.model
        mj_model = model._model
        robot = self._env.robots[0]

        # Arm name (PandaOmron uses single arm keyed "right")
        arms = list(getattr(robot, "arms", ["right"]))
        self._arm_name = "right" if "right" in arms else str(arms[0])

        # Arm joint encoder indices & URDF joint limits
        arm_q = getattr(robot, "_ref_joint_pos_indexes", None)
        arm_v = getattr(robot, "_ref_joint_vel_indexes", None)
        if isinstance(arm_q, dict):
            arm_q = arm_q[self._arm_name]
        if isinstance(arm_v, dict):
            arm_v = arm_v[self._arm_name]
        self._arm_qpos_idx = np.asarray(arm_q, dtype=np.int32)
        self._arm_dof_idx = np.asarray(arm_v, dtype=np.int32)

        qmin_list, qmax_list = [], []
        arm_joint_names = list(getattr(robot, "robot_joints", []))
        if len(arm_joint_names) != self._arm_qpos_idx.size:
            # Resolve joint names directly from qpos address
            arm_joint_names = []
            for qadr in self._arm_qpos_idx:
                for jid in range(int(mj_model.njnt)):
                    if int(mj_model.jnt_qposadr[jid]) == int(qadr):
                        jname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                        if jname:
                            arm_joint_names.append(str(jname))
                        break
        for jname in arm_joint_names:
            jid = int(model.joint_name2id(jname))
            lo, hi = model.jnt_range[jid]
            qmin_list.append(float(lo))
            qmax_list.append(float(hi))
        self._arm_qmin = np.asarray(qmin_list, dtype=np.float64)
        self._arm_qmax = np.asarray(qmax_list, dtype=np.float64)

        # Gripper finger encoder indices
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

        # Mobile base & torso joint encoder indices (from robot_model.base ONLY)
        base_q, base_v, torso_q, torso_v = [], [], [], []
        base_model = getattr(robot.robot_model, "base", None)
        base_joints = list(getattr(base_model, "joints", [])) if base_model is not None else []
        for jn in base_joints:
            try:
                qa = int(model.get_joint_qpos_addr(jn))
                va = int(model.get_joint_qvel_addr(jn))
            except Exception:
                continue
            jlow = str(jn).lower()
            if "torso" in jlow:
                torso_q.append(qa)
                torso_v.append(va)
            elif any(tok in jlow for tok in ("mobile", "base", "wheel", "forward", "side", "yaw")):
                base_q.append(qa)
                base_v.append(va)
        self._base_qpos_idx = np.asarray(base_q, dtype=np.int32)
        self._base_dof_idx = np.asarray(base_v, dtype=np.int32)
        self._torso_qpos_idx = np.asarray(torso_q, dtype=np.int32)
        self._torso_dof_idx = np.asarray(torso_v, dtype=np.int32)

        # Robot URDF root base body, shoulder body, EEF grip site, and robot link bodies ONLY
        root_bname = getattr(robot.robot_model, "root_body", None) or "robot0_base"
        self._base_body_id = int(model.body_name2id(root_bname))

        # Locate arm link1 (shoulder) body for exact URDF shoulder position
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

        # Enumerate ONLY kinematic descendants of robot_model.root_body (zero scene/object bodies!)
        robot_bodies: List[int] = []
        root_ids = {self._base_body_id}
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

        # Calibrated camera IDs (verify each camera is statically world-mounted or robot-mounted ONLY)
        allowed_cam_bodies = {0} | set(self._robot_link_body_ids)
        self._cam_ids = {}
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
            if parent_bid not in allowed_cam_bodies:
                raise ValueError(
                    f"Camera '{cname}' is attached to non-robot body id {parent_bid}; "
                    "refusing uncalibrated scene-attached camera."
                )
            self._cam_ids[cname] = cid
        for req_cam in self.camera_names:
            if req_cam not in self._cam_ids:
                raise ValueError(f"Required calibrated camera '{req_cam}' missing from robot MJCF model.")

        # Inspect composite controller config (pure controller parameter introspection)
        cc = getattr(robot, "composite_controller", None)
        self._is_hybrid_mobile = cc is not None and getattr(cc, "name", "") == "HYBRID_MOBILE_BASE"
        if cc is not None and hasattr(cc, "part_controllers") and self._arm_name in cc.part_controllers:
            arm_ctrl = cc.part_controllers[self._arm_name]
            self._arm_input_ref_frame = str(getattr(arm_ctrl, "input_ref_frame", "base")).lower()
            out_max = getattr(arm_ctrl, "output_max", None)
            if out_max is not None and len(out_max) >= 6:
                self._arm_pos_scale = np.maximum(np.abs(np.asarray(out_max[:3], dtype=np.float64)), 1e-4)
                self._arm_rot_scale = np.maximum(np.abs(np.asarray(out_max[3:6], dtype=np.float64)), 1e-4)

        # Create isolated scratch MjData (NEVER shares live scene qpos!)
        self._fk_data = mujoco.MjData(mj_model)

        # Record robot-only home arm & torso encoders at reset
        enc = self.read_robot_encoders()
        self._home_arm_qpos = enc["arm_qpos"].copy()
        self._torso_init_qpos = enc["torso_qpos"].copy()
        self._prev_arm_qvel = enc["arm_qvel"].copy()
        self._prev_arm_time = enc["cur_time"]

        # Verify finger-opening axis in grip_site frame from pure URDF FK so yaw=0 opens along +Y_eef
        self._calibrate_eef_align_from_urdf(enc)

    def _calibrate_eef_align_from_urdf(self, enc: Dict[str, Any]) -> None:
        """Align EEF frame from pure gripper URDF finger-slide geometry so top-down is [pi, 0, 0]."""
        if self._finger_qpos_idx.size < 2 or self._fk_data is None:
            self._eef_align_mat = _RZ_P90.copy()
            return
        mj_model = self._env.sim.model._model
        # Determine how finger_joint1 slides in grip_site frame using pure static URDF kinematics
        with self._fk_lock:
            d = self._fk_data
            self._write_robot_only_qpos(d, enc)
            mujoco.mj_kinematics(mj_model, d)
            R_site = d.site_xmat[self._eef_site_id].reshape(3, 3).copy()
            # Find finger1 joint body & slide axis in site frame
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
            axis_w = d.xmat[f_bid].reshape(3, 3) @ axis_local
            axis_site = R_site.T @ axis_w
            # In nominal EEF frame, finger opening axis should align with +Y_eef while preserving +Z_eef
            axis_xy = np.array([axis_site[0], axis_site[1]], dtype=np.float64)
            n = float(np.linalg.norm(axis_xy))
            if n < 1e-4:
                self._eef_align_mat = _RZ_P90.copy()
                return
            # Choose canonical 90-deg multiple aligning finger opening with +/-Y_eef
            if abs(axis_xy[0]) > abs(axis_xy[1]):
                self._eef_align_mat = _RZ_P90.copy()
            else:
                self._eef_align_mat = np.eye(3, dtype=np.float64)

    def _write_robot_only_qpos(self, d: Any, enc: Mapping[str, Any]) -> None:
        """Populate isolated scratch MjData STRICTLY with robot joint encoders (all scene qpos zeroed)."""
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        if self._base_qpos_idx.size > 0 and enc["base_qpos"].size == self._base_qpos_idx.size:
            d.qpos[self._base_qpos_idx] = enc["base_qpos"]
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

        # Neutral settle with open gripper (zero arm/base motion)
        for _ in range(max(0, int(settle_steps))):
            self.step_action(
                arm_delta=np.zeros(6, dtype=np.float64),
                gripper_cmd=-1.0,
                base_vel=np.zeros(3, dtype=np.float64),
                base_mode=-1.0,
            )

        # Refresh robot home encoders after neutral settle
        enc = self.read_robot_encoders()
        self._home_arm_qpos = enc["arm_qpos"].copy()
        self._torso_init_qpos = enc["torso_qpos"].copy()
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
        return {
            "task_instruction": lang,
            "env_name": self.env_name,
        }

    def read_robot_encoders(self) -> Dict[str, Any]:
        """Read ONLY robot joint encoder positions, velocities, and measured arm actuator torques."""
        mj_data = self._env.sim.data._data
        base_q = (
            np.asarray(mj_data.qpos[self._base_qpos_idx], dtype=np.float64).copy()
            if self._base_qpos_idx.size > 0
            else np.zeros(0, dtype=np.float64)
        )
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
            "base_qpos": base_q,
            "torso_qpos": torso_q,
            "arm_qpos": arm_q,
            "arm_qvel": arm_v,
            "arm_qfrc_actuator": arm_tau,
            "finger_qpos": finger_q,
            "finger_qvel": finger_v,
            "cur_time": float(getattr(self._env, "cur_time", 0.0)),
            "timestep": int(getattr(self._env, "timestep", 0)),
        }

    def compute_robot_fk(self, enc: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Compute base, shoulder, EEF, robot links, and mounted camera poses strictly via encoder FK."""
        e = enc if enc is not None else self.read_robot_encoders()
        mj_model = self._env.sim.model._model
        with self._fk_lock:
            d = self._fk_data
            self._write_robot_only_qpos(d, e)
            mujoco.mj_kinematics(mj_model, d)
            mujoco.mj_camlight(mj_model, d)

            base_pos_w = d.xpos[self._base_body_id].copy()
            base_rot_w = d.xmat[self._base_body_id].reshape(3, 3).copy()
            shoulder_pos_w = d.xpos[self._shoulder_body_id].copy()
            eef_pos_w = d.site_xpos[self._eef_site_id].copy()
            eef_rot_w = d.site_xmat[self._eef_site_id].reshape(3, 3) @ self._eef_align_mat
            links_w = [d.xpos[bid].copy() for bid in self._robot_link_body_ids]
            links_w.append(eef_pos_w.copy())

            cams_w: Dict[str, Dict[str, Any]] = {}
            for cname, cid in self._cam_ids.items():
                T_w_c = opengl_cam_pose_to_opencv(d.cam_xpos[cid], d.cam_xmat[cid])
                fovy = float(mj_model.cam_fovy[cid])
                cams_w[cname] = {"T_world_cam": T_w_c, "fovy_deg": fovy}

        return {
            "base_pos_w": base_pos_w,
            "base_rot_w": base_rot_w,
            "shoulder_pos_w": shoulder_pos_w,
            "eef_pos_w": eef_pos_w,
            "eef_rot_w": eef_rot_w,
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
        """Arm-only damped least-squares IK on isolated scratch MjData (zero scene state)."""
        mj_model = self._env.sim.model._model
        enc = self.read_robot_encoders()
        if base_qpos_override is not None and self._base_qpos_idx.size == base_qpos_override.size:
            enc = dict(enc)
            enc["base_qpos"] = np.asarray(base_qpos_override, dtype=np.float64)
        enc = dict(enc)
        enc["arm_qpos"] = np.asarray(init_arm_qpos, dtype=np.float64)[: self._arm_qpos_idx.size]

        R_des_site_w = np.asarray(R_des_eef_w, dtype=np.float64) @ self._eef_align_mat.T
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
            pos_err = 999.0
            for _ in range(max_iters):
                mujoco.mj_kinematics(mj_model, d)
                mujoco.mj_comPos(mj_model, d)
                cur_p = d.site_xpos[self._eef_site_id]
                cur_R = d.site_xmat[self._eef_site_id].reshape(3, 3)
                dp = target_pos_w - cur_p
                pos_err = float(np.linalg.norm(dp))
                drot = R.from_matrix(R_des_site_w @ cur_R.T).as_rotvec()
                if pos_err < 0.014 and float(np.linalg.norm(drot)) < 0.16:
                    return True, pos_err, d.qpos[arm_q].copy()

                mujoco.mj_jacSite(mj_model, d, jacp, jacr, self._eef_site_id)
                J = np.vstack([jacp[:, arm_v], jacr[:, arm_v]])
                err = np.concatenate([dp, rot_weight * drot])
                A = J @ J.T + (lam * lam) * eye6
                dq = J.T @ np.linalg.solve(A, err)
                dq = np.clip(dq, -0.5, 0.5)
                d.qpos[arm_q] = np.clip(d.qpos[arm_q] + dq, self._arm_qmin, self._arm_qmax)

            mujoco.mj_kinematics(mj_model, d)
            pos_err = float(np.linalg.norm(target_pos_w - d.site_xpos[self._eef_site_id]))
            return pos_err < 0.035, pos_err, d.qpos[arm_q].copy()

    def compute_arm_external_force(self) -> float:
        """Pure robot-only inverse-dynamics contact wrench observer (`mj_rne`, zero contact oracle)."""
        mj_model = self._env.sim.model._model
        enc = self.read_robot_encoders()
        q_arm = enc["arm_qpos"]
        dq_arm = enc["arm_qvel"]
        tau_act = enc["arm_qfrc_actuator"]
        cur_time = float(enc["cur_time"])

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
            self._write_robot_only_qpos(d, enc)
            d.qvel[arm_v] = dq_arm
            d.qacc[:] = 0.0
            d.qacc[arm_v] = ddq_arm
            if self._finger_dof_idx.size > 0 and enc["finger_qvel"].size == self._finger_dof_idx.size:
                d.qvel[self._finger_dof_idx] = enc["finger_qvel"]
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
        near_limit = (q_arm <= self._arm_qmin + 0.08) | (q_arm >= self._arm_qmax - 0.08)
        tau_ext[near_limit] = 0.0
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

    def step_action(
        self,
        arm_delta: np.ndarray,
        gripper_cmd: float,
        base_vel: Optional[np.ndarray] = None,
        base_mode: float = -1.0,
    ) -> None:
        """Send one composite control command to the RoboCasa robot."""
        robot = self._env.robots[0]
        cc = getattr(robot, "composite_controller", None)
        arm_vec = np.clip(np.asarray(arm_delta, dtype=np.float64)[:6], -1.0, 1.0)
        grip_vec = np.array([float(np.clip(gripper_cmd, -1.0, 1.0))], dtype=np.float64)

        if cc is not None and hasattr(cc, "create_action_vector"):
            action_dict: Dict[str, Any] = {
                self._arm_name: arm_vec,
                f"{self._arm_name}_gripper": grip_vec,
            }
            if "base" in getattr(cc, "_action_split_indexes", {}):
                s, e = cc._action_split_indexes["base"]
                bdim = max(0, int(e - s))
                if bdim > 0:
                    bv = np.zeros(bdim, dtype=np.float64)
                    if base_vel is not None:
                        src = np.asarray(base_vel, dtype=np.float64).ravel()
                        bv[: min(bdim, src.size)] = np.clip(src[: min(bdim, src.size)], -1.0, 1.0)
                    action_dict["base"] = bv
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

    def evaluate_external_success(self) -> bool:
        """Evaluator-only benchmark predicate (STRICTLY external to policy loop)."""
        try:
            return bool(self._env._check_success())
        except Exception:
            return False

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
        enable_mobile_base: bool = True,
        settle_steps: int = 5,
        optimize_render: bool = True,
        render_gpu_device_id: int = -1,
        workspace_x_bounds: Optional[Tuple[float, float]] = None,
        workspace_y_bounds: Optional[Tuple[float, float]] = None,
        workspace_z_max: Optional[float] = None,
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
        self.enable_mobile_base = bool(enable_mobile_base)
        self._z_table_safe_nominal = float(z_table_safe)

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

        # Unified coordinate frame metadata (calibrated on reset)
        self.coordinate_frame = COORDINATE_FRAME_NAME
        self.frame_id = COORDINATE_FRAME_NAME
        self.frame_origin = np.zeros(3, dtype=np.float64)
        self.frame_rot = np.eye(3, dtype=np.float64)
        self.table_z_world = 0.0
        self.z_table_safe = float(z_table_safe)
        self.empty_grasp_width = EMPTY_GRASP_WIDTH
        self.shoulder_pos_frame = SHOULDER_FALLBACK_OFFSET_BASE.copy()
        self.max_arm_reach_m = MAX_ARM_REACH_M
        self.min_base_radius_m = MIN_BASE_RADIUS_M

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

        self.support_plane_confidence = 0.0
        self.support_plane_residual_std = 1.0
        self.support_plane_uncertainty_m = 1.0
        self.support_plane_xy_extent_m = (0.0, 0.0)
        self.support_plane_valid = False
        self._support_plane_valid = False

        self._init_base_qpos = np.zeros(0, dtype=np.float64)
        self._last_gripper_cmd = -1.0
        self._sim_steps_total = 0
        self._is_reset = False
        self.task_instruction = ""

    @property
    def control_freq(self) -> float:
        return float(getattr(self._backend, "control_freq", 20.0))

    @property
    def control_dt(self) -> float:
        return float(getattr(self._backend, "control_dt", 1.0 / max(self.control_freq, 1.0)))

    @property
    def mobile_base_active(self) -> bool:
        return bool(self.enable_mobile_base and getattr(self._backend, "has_mobile_base", False))

    @property
    def effective_reach_m(self) -> float:
        return MAX_MOBILE_REACH_M if self.mobile_base_active else MAX_ARM_REACH_M

    @property
    def tcp_pose(self) -> List[float]:
        return self.get_tcp_pose()

    # ------------------------------------------------------------------
    # Frame Transforms (`world` <-> `robot_base` episode odometry frame)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Calibrated Stereo RGB-D Support-Plane Calibration (Fail-Closed)
    # ------------------------------------------------------------------
    def _estimate_support_plane_z_from_rgbd(
        self,
        base_pos_w: np.ndarray,
        base_rot_w: np.ndarray,
        shoulder_pos_w: np.ndarray,
        link_positions_w: Sequence[np.ndarray],
        cameras_w: Mapping[str, Mapping[str, Any]],
    ) -> Tuple[float, float, float, float, Tuple[float, float], bool]:
        """Estimate horizontal work-surface Z from calibrated RGB-D inside the arm's reachable volume.

        Fuses calibrated depth from `primary_camera` and optional `secondary_camera` (`agentview_left`
        + `agentview_right`) using ONLY robot-encoder-FK camera extrinsics, masks robot self-links via
        FK keepout spheres, clusters candidate height slices into connected 2D XY components, verifies
        local plane horizontality via SVD (`|n_z| >= 0.98`) + held-out residual, and picks the primary
        connected horizontal support patch inside the arm's reachable footprint (zero downward floor
        bias). Fails closed whenever support is absent, tilted, or disconnected.
        """
        cam_candidates = [self.primary_camera]
        if self.secondary_camera and self.secondary_camera not in cam_candidates:
            cam_candidates.append(self.secondary_camera)

        shoulder_b = base_rot_w.T @ (shoulder_pos_w - base_pos_w)
        links_b = (
            np.asarray([(base_rot_w.T @ (np.asarray(p, dtype=np.float64) - base_pos_w)) for p in link_positions_w], dtype=np.float64)
            if link_positions_w
            else np.zeros((0, 3), dtype=np.float64)
        )
        pts_b_chunks: List[np.ndarray] = []
        z_w_chunks: List[np.ndarray] = []

        step = 4
        for cname in cam_candidates:
            cinfo = cameras_w.get(cname)
            if cinfo is None:
                continue
            _, depth_up = self._backend.render_camera_rgbd(
                cname, self.agentview_w, self.agentview_h, render_depth=True
            )
            if depth_up is None:
                continue

            K = (
                np.asarray(cinfo["K"], dtype=np.float64)
                if "K" in cinfo
                else pinhole_intrinsics_from_fovy(float(cinfo["fovy_deg"]), self.agentview_w, self.agentview_h)
            )
            T_w_c = np.asarray(cinfo["T_world_cam"], dtype=np.float64)

            ds = np.asarray(depth_up, dtype=np.float64)[::step, ::step]
            h_s, w_s = ds.shape
            us = (np.arange(w_s, dtype=np.float64) * step)[None, :]
            vs = (np.arange(h_s, dtype=np.float64) * step)[:, None]
            valid = np.isfinite(ds) & (ds > 0.15) & (ds < 4.5)
            if int(np.count_nonzero(valid)) < 30:
                continue

            fx, fy = float(K[0, 0]), float(K[1, 1])
            cx, cy = float(K[0, 2]), float(K[1, 2])
            z_c = ds[valid]
            x_c = (us.repeat(h_s, axis=0)[valid] - cx) * z_c / fx
            y_c = (vs.repeat(w_s, axis=1)[valid] - cy) * z_c / fy
            pts_c = np.stack([x_c, y_c, z_c], axis=-1)
            pts_w = pts_c @ T_w_c[:3, :3].T + T_w_c[:3, 3][None, :]
            pts_b = (pts_w - base_pos_w[None, :]) @ base_rot_w

            # Restrict strictly to calibrated URDF arm reachable sphere below shoulder (zero floor bias!)
            sh_dist = np.linalg.norm(pts_b - shoulder_b[None, :], axis=1)
            xy_rad = np.hypot(pts_b[:, 0], pts_b[:, 1])
            ws_mask = (
                (xy_rad >= MIN_BASE_RADIUS_M)
                & (sh_dist <= MAX_ARM_REACH_M + 0.15)
                & (pts_b[:, 2] < float(shoulder_b[2]) + 0.10)
            )
            if "x" in self._user_workspace_bounds:
                ws_mask &= (pts_b[:, 0] >= self.workspace_x_bounds[0]) & (
                    pts_b[:, 0] <= self.workspace_x_bounds[1]
                )
            if "y" in self._user_workspace_bounds:
                ws_mask &= (pts_b[:, 1] >= self.workspace_y_bounds[0]) & (
                    pts_b[:, 1] <= self.workspace_y_bounds[1]
                )
            if int(np.count_nonzero(ws_mask)) < 20:
                continue

            p_cand = pts_b[ws_mask]
            z_cand = pts_w[ws_mask, 2]
            # Mask robot self-body via FK link keepout spheres (radius 0.10m)
            if links_b.shape[0] > 0:
                d_links = np.linalg.norm(p_cand[:, None, :] - links_b[None, :, :], axis=2)
                keep = np.min(d_links, axis=1) > 0.10
                p_cand = p_cand[keep]
                z_cand = z_cand[keep]
            if p_cand.shape[0] >= 20:
                pts_b_chunks.append(p_cand)
                z_w_chunks.append(z_cand)

        if not pts_b_chunks:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False

        pts_b_ws = np.concatenate(pts_b_chunks, axis=0)
        z_ws = np.concatenate(z_w_chunks, axis=0)
        if z_ws.size < 40:
            return float(base_pos_w[2]), 0.0, 1.0, 1.0, (0.0, 0.0), False

        # Evaluate candidate horizontal height slices via 2D connected components + SVD plane normal
        quantiles = np.linspace(5.0, 95.0, 31)
        cand_zs = np.unique(np.round(np.percentile(z_ws, quantiles), 3))
        tol = 0.006
        cell_m = 0.03
        n_tot = float(z_ws.size)

        best_patch: Optional[Tuple[float, float, float, float, Tuple[float, float], int]] = None
        for z0 in cand_zs:
            in_idx = np.flatnonzero(np.abs(z_ws - z0) <= tol)
            if in_idx.size < 30:
                continue
            xy_in = pts_b_ws[in_idx, :2]
            gx = np.floor(xy_in[:, 0] / cell_m).astype(np.int32)
            gy = np.floor(xy_in[:, 1] / cell_m).astype(np.int32)
            cell_map: Dict[Tuple[int, int], List[int]] = {}
            for k in range(in_idx.size):
                cell_map.setdefault((int(gx[k]), int(gy[k])), []).append(int(in_idx[k]))

            # Find largest 8-connected horizontal component on the 2D XY grid
            visited: set[Tuple[int, int]] = set()
            largest_comp: List[int] = []
            for cell in cell_map:
                if cell in visited:
                    continue
                stack = [cell]
                visited.add(cell)
                comp_pts: List[int] = []
                while stack:
                    cx_i, cy_i = stack.pop()
                    comp_pts.extend(cell_map[(cx_i, cy_i)])
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nb = (cx_i + dx, cy_i + dy)
                            if nb in cell_map and nb not in visited:
                                visited.add(nb)
                                stack.append(nb)
                if len(comp_pts) > len(largest_comp):
                    largest_comp = comp_pts

            if len(largest_comp) < 25:
                continue

            comp_arr = np.asarray(largest_comp, dtype=np.int32)
            comp_pts_b = pts_b_ws[comp_arr]
            comp_z_w = z_ws[comp_arr]

            # Fit plane via SVD on train half and verify normal horizontality & held-out residual
            train_pts = comp_pts_b[::2]
            val_pts = comp_pts_b[1::2]
            if train_pts.shape[0] < 10 or val_pts.shape[0] < 10:
                continue
            mean_p = np.mean(train_pts, axis=0)
            _, _, vh = np.linalg.svd(train_pts - mean_p, full_matrices=False)
            normal = vh[-1]
            if abs(float(normal[2])) < 0.98:
                continue
            val_resid = np.abs((val_pts - mean_p) @ normal)
            resid_std = float(np.std(val_resid))
            n_in = int(comp_arr.size)
            inlier_ratio = float(n_in) / n_tot
            height_unc = float(1.96 * resid_std / math.sqrt(float(n_in)) + 0.5 * resid_std)
            span_x = float(np.percentile(comp_pts_b[:, 0], 95) - np.percentile(comp_pts_b[:, 0], 5))
            span_y = float(np.percentile(comp_pts_b[:, 1], 95) - np.percentile(comp_pts_b[:, 1], 5))
            if (
                inlier_ratio >= 0.08
                and resid_std <= 0.008
                and height_unc <= 0.005
                and span_x >= 0.20
                and span_y >= 0.20
            ):
                z_med = float(np.median(comp_z_w))
                # Select primary connected horizontal work surface by largest connected point support
                if best_patch is None or n_in > best_patch[5]:
                    best_patch = (
                        z_med,
                        round(inlier_ratio, 3),
                        round(resid_std, 5),
                        round(height_unc, 5),
                        (round(span_x, 3), round(span_y, 3)),
                        n_in,
                    )

        if best_patch is None:
            return float(base_pos_w[2]), 0.0, float(np.std(z_ws)), 1.0, (0.0, 0.0), False

        return (
            best_patch[0],
            best_patch[1],
            best_patch[2],
            best_patch[3],
            best_patch[4],
            True,
        )

    def _calibrate_frame_and_kinematics(self) -> None:
        """Calibrate episode odometry frame & support plane strictly via encoder FK + RGB-D."""
        enc = self._backend.read_robot_encoders()
        self._init_base_qpos = enc["base_qpos"].copy()
        fk = self._backend.compute_robot_fk(enc)

        base_pos_w = np.asarray(fk["base_pos_w"], dtype=np.float64)
        base_rot_w = np.asarray(fk["base_rot_w"], dtype=np.float64).reshape(3, 3)
        shoulder_pos_w = np.asarray(fk["shoulder_pos_w"], dtype=np.float64)
        self.frame_rot = base_rot_w.copy()

        table_z, inlier_ratio, resid_std, height_unc, xy_ext, plane_valid = (
            self._estimate_support_plane_z_from_rgbd(
                base_pos_w, base_rot_w, shoulder_pos_w, fk["link_positions_w"], fk["cameras_w"]
            )
        )
        self.table_z_world = table_z
        self.support_plane_confidence = inlier_ratio
        self.support_plane_residual_std = resid_std
        self.support_plane_uncertainty_m = height_unc
        self.support_plane_xy_extent_m = xy_ext
        self.support_plane_valid = plane_valid

        self._support_plane_valid = bool(self.support_plane_valid)
        self.z_table_safe = self._z_table_safe_nominal
        self.frame_origin = np.array([base_pos_w[0], base_pos_w[1], self.table_z_world], dtype=np.float64)
        self.shoulder_pos_frame = self.world_to_frame(shoulder_pos_w)

        reach_xy = self.effective_reach_m
        if "x" not in self._user_workspace_bounds:
            self.workspace_x_bounds = (-reach_xy, reach_xy)
        if "y" not in self._user_workspace_bounds:
            self.workspace_y_bounds = (-reach_xy, reach_xy)
        if "z_max" not in self._user_workspace_bounds:
            self.workspace_z_max = float(self.shoulder_pos_frame[2] + MAX_ARM_REACH_M)

    # ------------------------------------------------------------------
    # Reset / Close / Pure Proprioceptive Queries
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        meta = self._backend.reset(seed=seed, settle_steps=self.settle_steps)
        self.task_instruction = str(meta.get("task_instruction", "")).strip()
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
        """Return mobile-base planar odometry `[dx, dy, dyaw]` in `robot_base` frame (pure encoders)."""
        fk = self._backend.compute_robot_fk()
        p_f = self.world_to_frame(fk["base_pos_w"])
        R_rel = self.frame_rot.T @ fk["base_rot_w"]
        yaw = float(math.atan2(R_rel[1, 0], R_rel[0, 0]))
        return [float(p_f[0]), float(p_f[1]), yaw]

    def _get_tcp_pos_and_mat(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(tcp_pos_frame, R_eef_frame)` computed strictly via robot-encoder FK."""
        fk = self._backend.compute_robot_fk()
        pos_f = self.world_to_frame(fk["eef_pos_w"])
        R_eef_f = self.frame_rot.T @ fk["eef_rot_w"]
        return pos_f, R_eef_f

    def get_tcp_pose(self) -> List[float]:
        pos_f, R_eef_f = self._get_tcp_pos_and_mat()
        euler = rot_to_euler_xyz_canonical(R_eef_f)
        return [
            round(float(pos_f[0]), 5),
            round(float(pos_f[1]), 5),
            round(float(pos_f[2]), 5),
            round(float(euler[0]), 5),
            round(float(euler[1]), 5),
            round(float(euler[2]), 5),
        ]

    def get_gripper_width(self) -> float:
        """Return gripper jaw opening distance in meters from pure finger joint encoders."""
        fq = self._backend.read_robot_encoders()["finger_qpos"]
        if fq.size >= 2:
            return float(abs(float(fq[0]) - float(fq[1])))
        if fq.size == 1:
            return float(abs(float(fq[0])) * 2.0)
        return 0.0 if self._last_gripper_cmd > 0.0 else FRANKA_MAX_GRIPPER_WIDTH_M

    def get_robot_link_positions(self) -> List[List[float]]:
        """Return 3D positions of robot URDF links in `robot_base` frame via pure encoder FK."""
        fk = self._backend.compute_robot_fk()
        return [self.world_to_frame(p).tolist() for p in fk["link_positions_w"]]

    def get_safety_envelope(self) -> Any:
        """Build calibrated `SafetyEnvelope` synced with RoboCasa frame, shoulder, and workspace."""
        try:
            from streaming_otg import SafetyEnvelope
        except ImportError:
            try:
                from src.streaming_otg import SafetyEnvelope
            except ImportError:
                return None
        fk = self._backend.compute_robot_fk()
        cur_sh_f = self.world_to_frame(fk["shoulder_pos_w"])
        return SafetyEnvelope(
            frame_id=self.coordinate_frame,
            shoulder_pos=tuple(float(x) for x in cur_sh_f[:3]),
            z_min=float(self.z_table_safe),
            z_max=float(self.workspace_z_max),
            x_bounds=(float(self.workspace_x_bounds[0]), float(self.workspace_x_bounds[1])),
            y_bounds=(float(self.workspace_y_bounds[0]), float(self.workspace_y_bounds[1])),
            max_reach_m=float(self.effective_reach_m),
            min_base_radius_m=float(self.min_base_radius_m),
            support_plane_valid=bool(self._support_plane_valid),
        )

    # ------------------------------------------------------------------
    # Calibrated RGB-D Camera Matrices, Observations & 3D Projection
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
        """Return calibrated intrinsics K and encoder-FK extrinsics `T_frame_cam` / `T_cam_frame`."""
        cname, width, height = self._resolve_camera_spec(camera_id)
        fk = _fk if _fk is not None else self._backend.compute_robot_fk()
        cinfo = fk["cameras_w"].get(cname)
        if cinfo is None:
            raise ValueError(f"Camera '{cname}' is unavailable in robot URDF model.")
        K = (
            np.asarray(cinfo["K"], dtype=np.float64).copy()
            if "K" in cinfo
            else pinhole_intrinsics_from_fovy(float(cinfo["fovy_deg"]), width, height)
        )
        T_w_c = np.asarray(cinfo["T_world_cam"], dtype=np.float64).copy()
        T_f_c = self._world_cam_to_frame_cam(T_w_c)
        return {
            "camera_name": cname,
            "width": width,
            "height": height,
            "K": K,
            "T_world_cam": T_w_c,
            "T_frame_cam": T_f_c,
            "T_cam_frame": np.linalg.inv(T_f_c),
        }

    def get_observation(
        self,
        render_depth: bool = True,
        render_wrist: bool = True,
        render_secondary: bool = False,
    ) -> Dict[str, Any]:
        """Return ONLY real-robot sensor modalities (calibrated RGB-D + robot proprioception)."""
        enc = self._backend.read_robot_encoders()
        fk = self._backend.compute_robot_fk(enc)

        av_rgb, av_depth = self._backend.render_camera_rgbd(
            self.primary_camera, self.agentview_w, self.agentview_h, render_depth=render_depth
        )
        if render_wrist:
            wr_rgb, wr_depth = self._backend.render_camera_rgbd(
                self.wrist_camera, self.wrist_w, self.wrist_h, render_depth=render_depth
            )
        else:
            wr_rgb, wr_depth = None, None

        if render_secondary and self.secondary_camera in fk["cameras_w"]:
            sec_rgb, sec_depth = self._backend.render_camera_rgbd(
                self.secondary_camera, self.agentview_w, self.agentview_h, render_depth=render_depth
            )
        else:
            sec_rgb, sec_depth = None, None

        cam_av = self.get_camera_matrices("third_person", _fk=fk)
        cam_wr = self.get_camera_matrices("wrist", _fk=fk)
        cams_dict: Dict[str, Any] = {
            "third_person": cam_av,
            "agentview": cam_av,
            self.primary_camera: cam_av,
            "wrist": cam_wr,
            "robot0_eye_in_hand": cam_wr,
        }
        if self.secondary_camera in fk["cameras_w"]:
            cam_sec = self.get_camera_matrices("third_person_right", _fk=fk)
            cams_dict["third_person_right"] = cam_sec
            cams_dict[self.secondary_camera] = cam_sec

        pos_f = self.world_to_frame(fk["eef_pos_w"])
        R_eef_f = self.frame_rot.T @ fk["eef_rot_w"]
        euler = rot_to_euler_xyz_canonical(R_eef_f)
        tcp = [round(float(v), 5) for v in (*pos_f.tolist(), *euler.tolist())]
        cur_sh_f = self.world_to_frame(fk["shoulder_pos_w"])
        links_f = [self.world_to_frame(p).tolist() for p in fk["link_positions_w"]]

        base_p_f = self.world_to_frame(fk["base_pos_w"])
        R_base_rel = self.frame_rot.T @ fk["base_rot_w"]
        base_odom = [
            float(base_p_f[0]),
            float(base_p_f[1]),
            float(math.atan2(R_base_rel[1, 0], R_base_rel[0, 0])),
        ]

        obs: Dict[str, Any] = {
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
            "gripper_width_m": self.get_gripper_width(),
            "cameras": cams_dict,
            "coordinate_frame": self.coordinate_frame,
            "frame_origin": self.frame_origin.tolist(),
            "shoulder_pos_frame": cur_sh_f.tolist(),
            "z_table_safe": self.z_table_safe,
            "support_plane_z": 0.0,
            "support_plane_confidence": self.support_plane_confidence,
            "support_plane_residual_std": self.support_plane_residual_std,
            "support_plane_uncertainty_m": self.support_plane_uncertainty_m,
            "support_plane_xy_extent_m": list(self.support_plane_xy_extent_m),
            "support_plane_valid": self.support_plane_valid,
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
    # Gateway Preview (Arm-Only + Mobile-Base Shifted URDF IK, Fail-Closed)
    # ------------------------------------------------------------------
    def _candidate_mobile_base_qpos(
        self, target_pos_f: np.ndarray, cur_enc: Mapping[str, Any], cur_fk: Mapping[str, Any]
    ) -> Optional[np.ndarray]:
        """Compute feasible planar mobile-base shift bringing `target_pos_f` into arm sweet spot."""
        if not self.mobile_base_active:
            return None
        base_q = cur_enc["base_qpos"]
        if base_q.size < 3:
            return None
        cur_base_f = self.world_to_frame(cur_fk["base_pos_w"])
        des_base_x = float(target_pos_f[0] - MOBILE_BASE_TARGET_STANDOFF_X_M)
        des_base_y = float(target_pos_f[1])
        shift_x = des_base_x - float(cur_base_f[0])
        shift_y = des_base_y - float(cur_base_f[1])
        # Omron mobile base joint ordering: [forward, side, yaw] in initial base frame
        shifted = base_q.copy()
        shifted[0] += shift_x
        shifted[1] += shift_y
        return shifted

    def _check_ik_reachable(
        self,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        target_pos_w = self.frame_to_world(target_pos_f)
        R_des_eef_w = self.frame_rot @ R.from_euler("xyz", target_rpy).as_matrix()

        enc = self._backend.read_robot_encoders()
        fk = self._backend.compute_robot_fk(enc)
        cur_sh_f = self.world_to_frame(fk["shoulder_pos_w"])

        first_seed = enc["arm_qpos"] if seed_qpos is None else np.asarray(seed_qpos, dtype=np.float64)
        home_seed = self._backend.home_arm_qpos

        # 1) Try static-base arm IK at current base odometry pose
        if float(np.linalg.norm(target_pos_f - cur_sh_f)) <= MAX_ARM_REACH_M:
            ok, err, q_out = self._backend.solve_arm_dls_ik(
                target_pos_w, R_des_eef_w, first_seed, max_iters=14, rot_weight=0.45
            )
            if ok:
                return True, err, q_out
            ok2, err2, q_out2 = self._backend.solve_arm_dls_ik(
                target_pos_w, R_des_eef_w, home_seed, max_iters=18, rot_weight=0.35
            )
            if ok2:
                return True, err2, q_out2
            best_err, best_q = (err2, q_out2) if err2 < err else (err, q_out)
        else:
            best_err, best_q = 0.5, first_seed

        # 2) If mobile base enabled, validate reachability after planar base repositioning
        cand_base_q = self._candidate_mobile_base_qpos(target_pos_f, enc, fk)
        if cand_base_q is not None:
            ok_m, err_m, q_m = self._backend.solve_arm_dls_ik(
                target_pos_w,
                R_des_eef_w,
                home_seed,
                base_qpos_override=cand_base_q,
                max_iters=18,
                rot_weight=0.35,
            )
            if ok_m or err_m < best_err:
                return ok_m, err_m, q_m

        return False, best_err, best_q

    def check_ik_reachable(
        self, target_pos_f: Sequence[float], target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY
    ) -> Tuple[bool, float]:
        """Fast robot-only URDF IK reachability probe (~0.4ms)."""
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        if float(np.linalg.norm(p - self.shoulder_pos_frame)) > self.effective_reach_m:
            return False, 0.5
        ok, err, _ = self._check_ik_reachable(p, rpy)
        return ok, err

    def gateway_preview(
        self,
        phases: Sequence[Dict[str, Any]],
        z_min: Optional[float] = None,
        max_phases: int = 16,
    ) -> Optional[str]:
        """Validate 1..16 planned phases using pure robot URDF kinematics & fail-closed safety."""
        if not self._support_plane_valid:
            return (
                "support_plane_uncalibrated: RGB-D support plane validation failed "
                "(insufficient inliers/extent or excessive residual); refusing work-surface motion."
            )
        z_floor = float(self.z_table_safe if z_min is None else z_min)
        if not isinstance(phases, (list, tuple)) or len(phases) == 0:
            return "Empty phases list: expected 1 to 16 trajectory phases."
        if len(phases) > int(max_phases):
            return f"Too many phases ({len(phases)} > {int(max_phases)})."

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
            if not (0.0 <= gval <= 1.0):
                return f"Phase {idx} ({pname}): gripper={gval:.3f} out of normalized [0.0, 1.0] range."

            x, y, z, roll, pitch, yaw = arr.tolist()
            if z < z_floor:
                return (
                    f"Phase {idx} ({pname}): z={z:.4f}m violates support-surface safety floor "
                    f"z_min={z_floor:.4f}m."
                )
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
                return (
                    f"Phase {idx} ({pname}): z={z:.3f}m exceeds shoulder-derived max height "
                    f"{self.workspace_z_max:.2f}m."
                )

            shoulder_dist = float(np.linalg.norm(arr[:3] - self.shoulder_pos_frame))
            if shoulder_dist > self.effective_reach_m:
                return (
                    f"Phase {idx} ({pname}): target {np.round(arr[:3], 3).tolist()} exceeds "
                    f"robot reach ({shoulder_dist:.3f}m > {self.effective_reach_m:.2f}m)."
                )
            xy_rad = math.hypot(x, y)
            if (not self.mobile_base_active) and xy_rad < self.min_base_radius_m:
                return f"Phase {idx} ({pname}): xy radius {xy_rad:.3f}m too close to robot base."

            reachable, ik_err, ik_seed = self._check_ik_reachable(arr[:3], arr[3:6], seed_qpos=ik_seed)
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
        """Apply pi-symmetry ONLY for an unloaded, open parallel-jaw gripper to avoid wrist wrap."""
        tgt = np.asarray(target_pose, dtype=np.float64).copy()
        if allow_jaw_symmetry is False:
            return tgt
        if allow_jaw_symmetry is None:
            if gripper is None or float(gripper) < 0.5:
                return tgt
            if self._last_gripper_cmd > 0.0 or self.get_gripper_width() < 0.055:
                return tgt
        cur_pos, R_cur = self._get_tcp_pos_and_mat()
        R_tgt = R.from_euler("xyz", tgt[3:6]).as_matrix()
        # Rotate 180 deg strictly around the local TCP approach axis (+Z_eef), preserving exact approach vector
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
            min_move_s = prof.min_move_s
            axis_v = prof.axis_speed_mps
            l2_v = prof.l2_speed_mps
            rot_v = prof.rot_speed_radps
            settle_s = prof.settle_s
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
        """Run one closed-loop OSC_POSE (plus odometry mobile-base) servo step.

        Strictly fails closed if RGB-D support-plane calibration is invalid (matching `gateway_preview`).
        """
        if not self._support_plane_valid:
            raise RuntimeError(
                "support_plane_uncalibrated: RGB-D support plane validation failed; "
                "refusing robot actuation."
            )

        tgt = np.asarray(target_pose, dtype=np.float64)
        if tgt.shape != (6,) or not np.all(np.isfinite(tgt)):
            raise ValueError(f"step_controller requires 6 finite floats [x,y,z,r,p,y], got {target_pose!r}.")
        if not np.isfinite(float(gripper)) or not (0.0 <= float(gripper) <= 1.0):
            raise ValueError(f"step_controller requires gripper in [0.0, 1.0], got {gripper!r}.")
        if float(tgt[2]) < float(self.z_table_safe):
            raise ValueError(
                f"step_controller target z={float(tgt[2]):.4f}m violates safety floor "
                f"z_min={float(self.z_table_safe):.4f}m."
            )
        if not (self.workspace_x_bounds[0] <= float(tgt[0]) <= self.workspace_x_bounds[1]) or not (
            self.workspace_y_bounds[0] <= float(tgt[1]) <= self.workspace_y_bounds[1]
        ) or float(tgt[2]) > float(self.workspace_z_max):
            raise ValueError(
                f"step_controller target {np.round(tgt[:3], 3).tolist()} outside calibrated workspace bounds."
            )
        tgt_pos = tgt[:3]
        R_des = R.from_euler("xyz", tgt[3:6]).as_matrix()

        g_norm = float(np.clip(gripper, 0.0, 1.0))
        grip_cmd = 1.0 if g_norm < 0.5 else -1.0
        self._last_gripper_cmd = grip_cmd

        fk = self._backend.compute_robot_fk()
        cur_pos = self.world_to_frame(fk["eef_pos_w"])
        R_cur = self.frame_rot.T @ fk["eef_rot_w"]
        cur_base_f = self.world_to_frame(fk["base_pos_w"])
        R_cur_base_f = self.frame_rot.T @ fk["base_rot_w"]
        cur_sh_f = self.world_to_frame(fk["shoulder_pos_w"])

        rel_tgt_b = R_cur_base_f.T @ (tgt_pos - cur_base_f)
        sh_dist = float(np.linalg.norm(tgt_pos - cur_sh_f))

        # Automatic odometry-guided mobile-base approach when target lies outside comfortable arm reach
        need_base_move = bool(
            self.mobile_base_active
            and (
                sh_dist > COMFORTABLE_ARM_REACH_M
                or abs(float(rel_tgt_b[1])) > 0.52
                or float(rel_tgt_b[0]) < MIN_BASE_RADIUS_M
            )
        )

        if need_base_move:
            err_bx = float(rel_tgt_b[0]) - MOBILE_BASE_TARGET_STANDOFF_X_M
            err_by = float(rel_tgt_b[1])
            vx = float(np.clip(2.2 * err_bx, -MOBILE_MAX_LIN_SPEED_CMD, MOBILE_MAX_LIN_SPEED_CMD))
            vy = float(np.clip(2.2 * err_by, -MOBILE_MAX_LIN_SPEED_CMD, MOBILE_MAX_LIN_SPEED_CMD))
            # Align mobile base heading smoothly back toward episode forward axis
            cur_yaw = float(math.atan2(R_cur_base_f[1, 0], R_cur_base_f[0, 0]))
            vyaw = float(np.clip(-1.5 * cur_yaw, -MOBILE_MAX_YAW_SPEED_CMD, MOBILE_MAX_YAW_SPEED_CMD))
            self._backend.step_action(
                arm_delta=np.zeros(6, dtype=np.float64),
                gripper_cmd=grip_cmd,
                base_vel=np.array([vx, vy, vyaw], dtype=np.float64),
                base_mode=1.0,
            )
        else:
            dp_f = tgt_pos - cur_pos
            drot_f = R.from_matrix(R_des @ R_cur.T).as_rotvec()

            ref_frame = str(getattr(self._backend, "_arm_input_ref_frame", "base")).lower()
            if ref_frame == "world":
                dp_cmd = self.frame_rot @ dp_f
                drot_cmd = self.frame_rot @ drot_f
            else:
                # Default PandaOmron OSC_POSE takes deltas in current robot base frame
                dp_cmd = R_cur_base_f.T @ dp_f
                drot_cmd = R_cur_base_f.T @ drot_f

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

        new_pos, new_R = self._get_tcp_pos_and_mat()
        pos_error = float(np.linalg.norm(tgt_pos - new_pos))
        rot_error = float(np.linalg.norm(R.from_matrix(R_des @ new_R.T).as_rotvec()))
        gw = self.get_gripper_width()
        max_f = float(self._backend.compute_arm_external_force())
        force_exceeded = bool((max_f > 350.0 and pos_error > 0.015) or max_f > 600.0)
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

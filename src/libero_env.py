"""LIBERO 7-DoF Franka Panda Environment Adapter & Admission Gateway (Skydive-RUA v2).

Coordinate Frame Convention (`robot_base` with tabletop z=0.000m):
- Origin in MuJoCo world: `[robot0_base.x, robot0_base.y, table_surface_z]`
  (in `libero_spatial`: `[-0.66, 0.0, 0.900]`, auto-detected per task).
- Rotation: aligned with `robot0_base` (`I_3` in LIBERO).
  - `+X`: forward from robot base across tabletop (`0.10m .. 0.96m`)
  - `+Y`: left of robot (`-0.58m .. +0.58m`)
  - `+Z`: vertically up from tabletop surface (`table_z = 0.000m`)
- Orientation `[roll, pitch, yaw]` (radians): scipy `"xyz"` Euler of
  `R_eef = controller.ee_ori_mat @ Rz(+90 deg)` (matches robosuite `robot0_eef_quat`).
  - Nominal top-down grasp pose: `[3.1416, 0.0, 0.0]`.
  - At `yaw = 0.0`, Panda parallel-jaw fingers open/close along the **Y** axis
    (pinches `+/-Y` bowl rims cleanly); at `yaw = 1.5708`, fingers open along **X**.
- Gripper action (normalized): `1.0` = fully open (robosuite `-1.0`, width `~0.0795m`),
  `0.0` = fully closed (robosuite `+1.0`, empty air `~0.0010-0.0022m`, ceramic bowl rim `~0.0039-0.0085m`).
- Calibrated Watchdog thresholds:
  - `Z_TABLE_SAFE = 0.015` m (finger pad bottom is 4.4mm below TCP site)
  - `EMPTY_GRASP_WIDTH = 0.0030` m (cleanly separates empty air from tight ceramic rim pinch)
- Skydive-RUA v2 upgrades:
  - Supports 1..8 sequential phases in `gateway_preview` (<= 15ms) with home-qpos IK re-seeding
    (eliminates extended-reach local-minimum false rejections).
  - Faster reflex controller (`interpolate_40hz` tuned for rapid free-space transit + crisp settle).
  - Full 4-suite 3D geometric affordance extraction (`wooden_cabinet`/`white_cabinet` drawer handles
    & `pull_axis`/`push_axis`/`interior_center`, `flat_stove` `knob_point`/`push_axis`/`open_state`,
    `microwave` `handle_point`/`push_axis`/`interior_center`, `wine_rack` `placement_point`,
    `desk_caddy` compartments).
"""
from __future__ import annotations

import math
import os
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

# Ensure PyTorch 2.6+ can load official LIBERO numpy-pickled init_states cleanly
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault(
    "LIBERO_CONFIG_PATH",
    os.path.expanduser("~/.libero"),
)

_LIBERO_REPO_DEFAULT = os.getenv("LIBERO_REPO", "")
if os.path.isdir(_LIBERO_REPO_DEFAULT) and _LIBERO_REPO_DEFAULT not in sys.path:
    sys.path.insert(0, _LIBERO_REPO_DEFAULT)

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import (
    get_camera_extrinsic_matrix,
    get_camera_intrinsic_matrix,
    get_real_depth_map,
)

# ---------------------------------------------------------------------------
# Calibrated Constants
# ---------------------------------------------------------------------------
COORDINATE_FRAME_NAME = "robot_base"
DEFAULT_TOP_DOWN_RPY = (math.pi, 0.0, 0.0)
Z_TABLE_SAFE = 0.015
EMPTY_GRASP_WIDTH = 0.0030
FRANKA_MAX_GRIPPER_WIDTH_M = 0.0795

# Workspace bounds in `robot_base` frame (meters)
WORKSPACE_X_BOUNDS = (0.10, 0.96)
WORKSPACE_Y_BOUNDS = (-0.58, 0.58)
WORKSPACE_Z_MAX = 0.68
SHOULDER_POS_BASE = np.array([0.0, 0.0, 0.333], dtype=np.float64)
MAX_ARM_REACH_M = 0.96
MIN_BASE_RADIUS_M = 0.14

# Rotation aligning controller.ee_ori_mat (grip_site) with robot0_eef_quat ([pi, 0, 0] top-down)
_RZ_P90 = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


@dataclass
class ControllerStepState:
    """Hardware-like state returned by `step_controller` on every control tick."""

    pos_error: float
    rot_error: float
    force_exceeded: bool
    gripper_width_m: float
    tcp_pose: List[float]
    holding_object_hint: bool
    task_success: bool
    max_contact_force_n: float = 0.0


def _clean_object_label(raw_name: str) -> str:
    """Strip instance indices (`_1`, `_2`) and verbose asset prefixes for fair grounding."""
    s = re.sub(r"_\d+$", "", raw_name.strip().lower())
    exact_map = {
        "akita_black_bowl": "black_bowl",
        "glazed_rim_porcelain_ramekin": "ramekin",
        "cookies": "cookie_box",
        "plate": "plate",
        "wooden_cabinet": "wooden_cabinet",
        "white_cabinet": "white_cabinet",
        "flat_stove": "flat_stove",
        "alphabet_soup": "alphabet_soup_can",
        "bbq_sauce": "bbq_sauce_bottle",
        "butter": "butter",
        "chocolate_pudding": "chocolate_pudding",
        "cream_cheese": "cream_cheese",
        "ketchup": "ketchup_bottle",
        "milk": "milk_carton",
        "orange_juice": "orange_juice_carton",
        "salad_dressing": "salad_dressing_bottle",
        "tomato_sauce": "tomato_sauce_can",
        "basket": "basket",
        "wine_bottle": "wine_bottle",
        "wine_rack": "wine_rack",
        "wooden_tray": "wooden_tray",
        "porcelain_mug": "white_mug",
        "white_yellow_mug": "yellow_white_mug",
        "red_coffee_mug": "red_mug",
        "black_book": "black_book",
        "yellow_book": "yellow_book",
        "caddy": "desk_caddy",
        "desk_caddy": "desk_caddy",
        "microwave": "microwave",
        "moka_pot": "moka_pot",
        "frying_pan": "frying_pan",
        "chefmate_8_frypan": "frying_pan",
    }
    if s in exact_map:
        return exact_map[s]
    s = re.sub(r"_main$", "", s)
    return exact_map.get(s, s)


class LiberoHarnessEnv:
    """Unified LIBERO environment adapter for Skydive-RUA."""

    def __init__(
        self,
        suite_name: str = "libero_spatial",
        task_id: int = 0,
        init_state_idx: int = 0,
        init_state_id: Optional[int] = None,
        seed: int = 0,
        agentview_size: Tuple[int, int] = (640, 480),
        wrist_size: Tuple[int, int] = (512, 512),
        settle_steps: int = 10,
        z_table_safe: float = Z_TABLE_SAFE,
        empty_grasp_width: float = EMPTY_GRASP_WIDTH,
    ) -> None:
        self.suite_name = suite_name
        self.task_id = int(task_id)
        self.init_state_idx = int(init_state_id if init_state_id is not None else init_state_idx)
        self.seed_val = int(seed)
        self.agentview_w, self.agentview_h = int(agentview_size[0]), int(agentview_size[1])
        self.wrist_w, self.wrist_h = int(wrist_size[0]), int(wrist_size[1])
        self.settle_steps = int(settle_steps)

        # Exposed calibrated thresholds read by harness_loop.py
        self.z_table_safe = float(z_table_safe)
        self.empty_grasp_width = float(empty_grasp_width)
        self.coordinate_frame = COORDINATE_FRAME_NAME
        self.default_top_down_rpy = list(DEFAULT_TOP_DOWN_RPY)

        # Load LIBERO benchmark metadata
        bench_dict = benchmark.get_benchmark_dict()
        if suite_name not in bench_dict:
            raise ValueError(f"Unknown LIBERO suite '{suite_name}'. Available: {sorted(bench_dict.keys())}")
        self._task_suite = bench_dict[suite_name]()
        self._task = self._task_suite.get_task(self.task_id)
        self._init_states = self._task_suite.get_task_init_states(self.task_id)
        self.task_name: str = str(self._task.name)
        self.task_instruction: str = str(self._task.language)
        self.language_instruction: str = self.task_instruction

        bddl_path = (
            pathlib.Path(get_libero_path("bddl_files"))
            / self._task.problem_folder
            / self._task.bddl_file
        )
        self._bddl_path = str(bddl_path)

        # Create OffScreenRenderEnv with high-res agentview (640x480) & wrist (512x512)
        self._env = OffScreenRenderEnv(
            bddl_file_name=self._bddl_path,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=[self.agentview_h, self.wrist_h],
            camera_widths=[self.agentview_w, self.wrist_w],
            camera_depths=True,
            horizon=2000,
            ignore_done=True,
        )
        self._disable_per_step_camera_observables()

        # Frame calibration (updated on every reset)
        self.frame_origin = np.array([-0.66, 0.0, 0.900], dtype=np.float64)
        self.frame_rot = np.eye(3, dtype=np.float64)
        self.table_z_world: float = 0.900

        # MuJoCo references & scratch MjData for zero-side-effect IK preview
        self._eef_site_id: int = -1
        self._arm_joint_qpos_idx: np.ndarray = np.arange(7, dtype=np.int32)
        self._arm_joint_dof_idx: np.ndarray = np.arange(7, dtype=np.int32)
        self._arm_qmin: np.ndarray = np.full(7, -2.8, dtype=np.float64)
        self._arm_qmax: np.ndarray = np.full(7, 2.8, dtype=np.float64)
        self._home_qpos: Optional[np.ndarray] = None
        self._finger_geom_ids: set = set()
        self._hand_arm_geom_ids: set = set()
        self._static_obstacle_geom_ids: set = set()
        self._ik_data: Optional[mujoco.MjData] = None

        # Cached camera calibration for agentview & exact pose-keyed geom AABB cache
        self._K_av: Optional[np.ndarray] = None
        self._T_w_c_av: Optional[np.ndarray] = None
        self._T_f_c_av: Optional[np.ndarray] = None
        self._T_c_f_av: Optional[np.ndarray] = None
        self._geom_aabb_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._body_subtree_cache: Dict[int, set] = {}

        self._last_gripper_cmd: float = -1.0
        self._sim_steps_total: int = 0
        self._is_reset: bool = False

    # ------------------------------------------------------------------
    # Properties & Low-level Accessors
    # ------------------------------------------------------------------
    @property
    def sim(self):
        return self._env.sim

    @property
    def raw_env(self):
        return self._env.env

    @property
    def tcp_pose(self) -> List[float]:
        return self.get_tcp_pose()

    def _disable_per_step_camera_observables(self) -> None:
        """Disable automatic camera rendering on every physics step (14x speedup)."""
        for obs_name, observable in self._env.env._observables.items():
            if "image" in obs_name or "depth" in obs_name or "segmentation" in obs_name:
                observable.set_enabled(False)

    # ------------------------------------------------------------------
    # Frame Transforms (`world` <-> `robot_base` with tabletop z=0)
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

    def _calibrate_frame_and_kinematics(self) -> None:
        sim = self.sim
        model = sim.model
        data = sim.data

        # 1. Robot base pose in MuJoCo world
        base_bid = model.body_name2id("robot0_base")
        base_pos = data.body_xpos[base_bid].copy()
        self.frame_rot = data.body_xmat[base_bid].reshape(3, 3).copy()

        # 2. Detect tabletop surface Z dynamically
        table_z = float(base_pos[2] - 0.012)
        for cand in ("table_collision", "table_top", "table_visual"):
            try:
                gid = model.geom_name2id(cand)
                gpos = data.geom_xpos[gid]
                gsize = model.geom_size[gid]
                table_z = float(gpos[2] + gsize[2])
                break
            except Exception:
                continue
        self.table_z_world = table_z
        self.frame_origin = np.array([base_pos[0], base_pos[1], table_z], dtype=np.float64)

        # 3. EEF site & 7-DoF Panda arm joint indices + limits + nominal home qpos for IK preview
        self._eef_site_id = int(model.site_name2id("gripper0_grip_site"))
        robot = self.raw_env.robots[0]
        self._arm_joint_qpos_idx = np.asarray(robot._ref_joint_pos_indexes, dtype=np.int32)
        self._arm_joint_dof_idx = np.asarray(robot._ref_joint_vel_indexes, dtype=np.int32)

        qmin_list, qmax_list = [], []
        for jname in robot.robot_joints:
            jid = model.joint_name2id(jname)
            lo, hi = model.jnt_range[jid]
            qmin_list.append(float(lo))
            qmax_list.append(float(hi))
        self._arm_qmin = np.asarray(qmin_list, dtype=np.float64)
        self._arm_qmax = np.asarray(qmax_list, dtype=np.float64)
        self._home_qpos = data.qpos.copy()

        # Scratch MjData for zero-side-effect Jacobian IK reachability check
        self._ik_data = mujoco.MjData(model._model)

        # 4. Classify geoms for collision watchdog (exclude finger pads so firm grasps never false-alarm)
        self._finger_geom_ids = set()
        self._hand_arm_geom_ids = set()
        self._static_obstacle_geom_ids = set()
        for gi in range(model.ngeom):
            gname = (model.geom_id2name(gi) or "").lower()
            if "finger" in gname or "pad" in gname:
                self._finger_geom_ids.add(gi)
            elif gname.startswith("robot0_") or "gripper0_hand" in gname:
                self._hand_arm_geom_ids.add(gi)
            elif "table" in gname or "cabinet" in gname or "wall" in gname:
                self._static_obstacle_geom_ids.add(gi)

        # 5. Cache static agentview camera intrinsics & extrinsics, clear geometry caches
        self._K_av = get_camera_intrinsic_matrix(sim, "agentview", self.agentview_h, self.agentview_w).astype(np.float64)
        self._T_w_c_av = get_camera_extrinsic_matrix(sim, "agentview").astype(np.float64)
        self._T_f_c_av = self._world_cam_to_frame_cam(self._T_w_c_av)
        self._T_c_f_av = np.linalg.inv(self._T_f_c_av)
        self._geom_aabb_cache.clear()
        self._body_subtree_cache.clear()

    def _world_cam_to_frame_cam(self, T_w_c: np.ndarray) -> np.ndarray:
        T_f_c = np.eye(4, dtype=np.float64)
        T_f_c[:3, :3] = self.frame_rot.T @ T_w_c[:3, :3]
        T_f_c[:3, 3] = self.world_to_frame(T_w_c[:3, 3])
        return T_f_c

    # ------------------------------------------------------------------
    # Reset / Close / State Queries
    # ------------------------------------------------------------------
    def reset(
        self,
        init_state_id: Optional[int] = None,
        init_state_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        idx = self.init_state_idx
        if init_state_idx is not None:
            idx = int(init_state_idx)
        elif init_state_id is not None:
            idx = int(init_state_id)
        idx = idx % len(self._init_states)
        self.init_state_idx = idx

        self._env.seed(self.seed_val)
        self._env.reset()
        self._disable_per_step_camera_observables()
        self._env.set_init_state(self._init_states[idx])

        # Official LIBERO 10-step neutral settle with open gripper (-1.0)
        neutral = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
        for _ in range(self.settle_steps):
            self._env.step(neutral)

        self._last_gripper_cmd = -1.0
        self._sim_steps_total = 0
        self._calibrate_frame_and_kinematics()
        self._is_reset = True
        # Pre-warm static mesh AABB cache so Turn 1 perception hits <= 15ms immediately
        self.get_scene_entities()
        return self.get_observation()

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def _get_tcp_pos_and_mat(self) -> Tuple[np.ndarray, np.ndarray]:
        pos_w = self.sim.data.site_xpos[self._eef_site_id]
        pos_f = self.world_to_frame(pos_w)
        R_eef_w = self.raw_env.robots[0].controller.ee_ori_mat @ _RZ_P90
        R_eef_f = self.frame_rot.T @ R_eef_w
        return pos_f, R_eef_f

    def get_tcp_pose(self) -> List[float]:
        pos_f, R_eef_f = self._get_tcp_pos_and_mat()
        euler = R.from_matrix(R_eef_f).as_euler("xyz")
        if euler[0] < -2.8:
            euler[0] += 2.0 * math.pi
        return [
            round(float(pos_f[0]), 5),
            round(float(pos_f[1]), 5),
            round(float(pos_f[2]), 5),
            round(float(euler[0]), 5),
            round(float(euler[1]), 5),
            round(float(euler[2]), 5),
        ]

    def get_gripper_width(self) -> float:
        data = self.sim.data
        j1 = float(data.get_joint_qpos("gripper0_finger_joint1"))
        j2 = float(data.get_joint_qpos("gripper0_finger_joint2"))
        return max(0.0, j1 - j2)

    def check_success(self) -> bool:
        try:
            return bool(self._env.check_success())
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Camera Rendering, Projection & Observation
    # ------------------------------------------------------------------
    def _render_camera_rgbd(
        self, camera_name: str, width: int, height: int, render_depth: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if render_depth:
            rgb_raw, depth_raw = self.sim.render(
                width=width, height=height, camera_name=camera_name, depth=True
            )
            depth_m = get_real_depth_map(self.sim, depth_raw).astype(np.float32)
            rgb_up = np.ascontiguousarray(rgb_raw[::-1, :, :3], dtype=np.uint8)
            depth_up = np.ascontiguousarray(depth_m[::-1, :], dtype=np.float32)
            if depth_up.ndim == 3:
                depth_up = depth_up[:, :, 0]
            return rgb_up, depth_up
        rgb_raw = self.sim.render(
            width=width, height=height, camera_name=camera_name, depth=False
        )
        rgb_up = np.ascontiguousarray(rgb_raw[::-1, :, :3], dtype=np.uint8)
        return rgb_up, None

    def get_camera_matrices(self, camera_id: str) -> Dict[str, Any]:
        if camera_id in ("third_person", "agentview"):
            if self._K_av is None:
                self._calibrate_frame_and_kinematics()
            return {
                "camera_name": "agentview",
                "width": self.agentview_w,
                "height": self.agentview_h,
                "K": self._K_av.copy(),
                "T_world_cam": self._T_w_c_av.copy(),
                "T_frame_cam": self._T_f_c_av.copy(),
                "T_cam_frame": self._T_c_f_av.copy(),
            }
        if camera_id in ("wrist", "robot0_eye_in_hand", "eye_in_hand"):
            K_wr = get_camera_intrinsic_matrix(
                self.sim, "robot0_eye_in_hand", self.wrist_h, self.wrist_w
            ).astype(np.float64)
            T_w_c = get_camera_extrinsic_matrix(self.sim, "robot0_eye_in_hand").astype(np.float64)
            T_f_c = self._world_cam_to_frame_cam(T_w_c)
            return {
                "camera_name": "robot0_eye_in_hand",
                "width": self.wrist_w,
                "height": self.wrist_h,
                "K": K_wr,
                "T_world_cam": T_w_c,
                "T_frame_cam": T_f_c,
                "T_cam_frame": np.linalg.inv(T_f_c),
            }
        raise ValueError(f"Unknown camera_id: {camera_id}")

    def get_observation(self, render_depth: bool = True) -> Dict[str, Any]:
        av_rgb, av_depth = self._render_camera_rgbd(
            "agentview", self.agentview_w, self.agentview_h, render_depth=render_depth
        )
        wr_rgb, wr_depth = self._render_camera_rgbd(
            "robot0_eye_in_hand", self.wrist_w, self.wrist_h, render_depth=render_depth
        )
        cam_av = self.get_camera_matrices("third_person")
        cam_wr = self.get_camera_matrices("wrist")
        tcp = self.get_tcp_pose()
        gw = self.get_gripper_width()

        return {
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
            "gripper_width_m": gw,
            "cameras": {
                "third_person": cam_av,
                "agentview": cam_av,
                "wrist": cam_wr,
                "robot0_eye_in_hand": cam_wr,
            },
            "frame_origin": self.frame_origin.tolist(),
            "table_z": 0.0,
            "task_success": self.check_success(),
        }

    def project_3d_to_agentview(
        self, pts_3d: Union[Sequence[float], Sequence[Sequence[float]], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(pts_3d, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :3]
        else:
            arr = arr[:, :3]

        if self._K_av is None:
            self._calibrate_frame_and_kinematics()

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
    # Gateway Preview (<= 15ms, 1..8 phases, Home-Reseeded Jacobian DLS IK)
    # ------------------------------------------------------------------
    def _run_dls_ik_once(
        self,
        target_pos_w: np.ndarray,
        R_des_site_w: np.ndarray,
        init_qpos: np.ndarray,
        max_iters: int = 16,
        rot_weight: float = 0.45,
    ) -> Tuple[bool, float, np.ndarray]:
        mj_model = self.sim.model._model
        d = self._ik_data
        d.qpos[:] = init_qpos
        d.qvel[:] = 0.0

        nv = int(mj_model.nv)
        jacp = np.zeros((3, nv), dtype=np.float64)
        jacr = np.zeros((3, nv), dtype=np.float64)
        arm_q = self._arm_joint_qpos_idx
        arm_v = self._arm_joint_dof_idx
        lam = 0.04
        eye6 = np.eye(6, dtype=np.float64)

        pos_err = 999.0
        for _ in range(max_iters):
            mujoco.mj_kinematics(mj_model, d)
            mujoco.mj_comPos(mj_model, d)
            cur_p = d.site_xpos[self._eef_site_id]
            cur_R = d.site_xmat[self._eef_site_id].reshape(3, 3)
            dp = target_pos_w - cur_p
            pos_err = float(np.linalg.norm(dp))
            drot = R.from_matrix(R_des_site_w @ cur_R.T).as_rotvec()
            if pos_err < 0.012 and float(np.linalg.norm(drot)) < 0.14:
                return True, pos_err, d.qpos.copy()

            mujoco.mj_jacSite(mj_model, d, jacp, jacr, self._eef_site_id)
            J = np.vstack([jacp[:, arm_v], jacr[:, arm_v]])
            err = np.concatenate([dp, rot_weight * drot])
            A = J @ J.T + (lam * lam) * eye6
            dq = J.T @ np.linalg.solve(A, err)
            dq = np.clip(dq, -0.5, 0.5)
            d.qpos[arm_q] = np.clip(d.qpos[arm_q] + dq, self._arm_qmin, self._arm_qmax)

        mujoco.mj_kinematics(mj_model, d)
        pos_err = float(np.linalg.norm(target_pos_w - d.site_xpos[self._eef_site_id]))
        return pos_err < 0.032, pos_err, d.qpos.copy()

    def _check_ik_reachable(
        self,
        target_pos_f: np.ndarray,
        target_rpy: np.ndarray,
        seed_qpos: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        """Fast damped-least-squares Jacobian IK with automatic home-qpos re-seeding.

        Prevents extended-reach local-minimum false rejections while staying < 0.5ms/waypoint.
        """
        if self._ik_data is None:
            return True, 0.0, seed_qpos

        target_pos_w = self.frame_to_world(target_pos_f)
        R_des_f = R.from_euler("xyz", target_rpy).as_matrix()
        R_des_site_w = self.frame_rot @ R_des_f @ _RZ_P90.T

        first_seed = self.sim.data.qpos if seed_qpos is None else seed_qpos
        ok, err, q_out = self._run_dls_ik_once(
            target_pos_w, R_des_site_w, first_seed, max_iters=14, rot_weight=0.45
        )
        if ok:
            return True, err, q_out

        # Fallback: retry from nominal home qpos (escapes joint-limit / extended-reach local minima!)
        if self._home_qpos is not None:
            ok2, err2, q_out2 = self._run_dls_ik_once(
                target_pos_w, R_des_site_w, self._home_qpos, max_iters=18, rot_weight=0.35
            )
            if ok2 or err2 < err:
                return ok2, err2, q_out2

        return ok, err, q_out

    def check_ik_reachable(
        self, target_pos_f: Sequence[float], target_rpy: Sequence[float] = DEFAULT_TOP_DOWN_RPY
    ) -> Tuple[bool, float]:
        """Fast single-seed IK reachability probe (~0.3ms) used by perception for rim scoring."""
        p = np.asarray(target_pos_f, dtype=np.float64)[:3]
        rpy = np.asarray(target_rpy, dtype=np.float64)[:3]
        if float(np.linalg.norm(p - SHOULDER_POS_BASE)) > MAX_ARM_REACH_M:
            return False, 0.5
        if self._ik_data is None:
            return True, 0.0
        target_pos_w = self.frame_to_world(p)
        R_des_site_w = self.frame_rot @ R.from_euler("xyz", rpy).as_matrix() @ _RZ_P90.T
        seed = self._home_qpos if self._home_qpos is not None else self.sim.data.qpos
        ok, err, _ = self._run_dls_ik_once(target_pos_w, R_des_site_w, seed, max_iters=10, rot_weight=0.35)
        return ok, err

    def gateway_preview(
        self,
        phases: Sequence[Dict[str, Any]],
        z_min: Optional[float] = None,
        max_phases: int = 8,
    ) -> Optional[str]:
        """Validate 1..8 planned phases in <= 15ms before touching the live robot.

        Returns `None` when safe & reachable, or an actionable rejection reason string.
        """
        z_floor = float(self.z_table_safe if z_min is None else z_min)
        if not isinstance(phases, (list, tuple)) or len(phases) == 0:
            return "Empty phases list: expected 1 to 8 trajectory phases."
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
                    f"Phase {idx} ({pname}): z={z:.4f}m violates tabletop safety floor "
                    f"z_min={z_floor:.4f}m."
                )
            if not (WORKSPACE_X_BOUNDS[0] <= x <= WORKSPACE_X_BOUNDS[1]):
                return (
                    f"Phase {idx} ({pname}): x={x:.3f}m outside workspace "
                    f"[{WORKSPACE_X_BOUNDS[0]}, {WORKSPACE_X_BOUNDS[1]}]m."
                )
            if not (WORKSPACE_Y_BOUNDS[0] <= y <= WORKSPACE_Y_BOUNDS[1]):
                return (
                    f"Phase {idx} ({pname}): y={y:.3f}m outside workspace "
                    f"[{WORKSPACE_Y_BOUNDS[0]}, {WORKSPACE_Y_BOUNDS[1]}]m."
                )
            if z > WORKSPACE_Z_MAX:
                return f"Phase {idx} ({pname}): z={z:.3f}m exceeds max height {WORKSPACE_Z_MAX:.2f}m."

            shoulder_dist = float(np.linalg.norm(arr[:3] - SHOULDER_POS_BASE))
            if shoulder_dist > MAX_ARM_REACH_M:
                return (
                    f"Phase {idx} ({pname}): target {np.round(arr[:3], 3).tolist()} exceeds "
                    f"Franka Panda arm reach ({shoulder_dist:.3f}m > {MAX_ARM_REACH_M:.2f}m)."
                )
            xy_rad = math.hypot(x, y)
            if xy_rad < MIN_BASE_RADIUS_M:
                return f"Phase {idx} ({pname}): xy radius {xy_rad:.3f}m too close to robot base."

            R_des = R.from_euler("xyz", arr[3:6]).as_matrix()
            if float(R_des[2, 2]) > 0.25:
                return (
                    f"Phase {idx} ({pname}): orientation rpy={np.round(arr[3:6], 3).tolist()} "
                    f"points gripper upward (use top-down nominal [3.1416, 0.0, yaw])."
                )

            reachable, ik_err, ik_seed = self._check_ik_reachable(arr[:3], arr[3:6], seed_qpos=ik_seed)
            if not reachable:
                return (
                    f"Phase {idx} ({pname}): IK unreachable at {np.round(arr[:3], 3).tolist()} "
                    f"(residual={ik_err:.3f}m)."
                )

        return None

    # ------------------------------------------------------------------
    # Faster Reflex Controller: Smooth Interpolation & Closed-Loop OSC_POSE
    # ------------------------------------------------------------------
    def interpolate_40hz(
        self,
        target_pose: Sequence[float],
        speed: str = "normal",
    ) -> List[np.ndarray]:
        """Generate smooth intermediate TCP waypoints from current pose to `target_pose`.

        Tuned in Skydive-RUA v2 for rapid free-space transit (`fast`) while preserving
        sub-4mm convergence on `precise` contact phases and firm 14-tick gripper dwell.
        """
        cur_pos, R_cur = self._get_tcp_pos_and_mat()
        tgt = np.asarray(target_pose, dtype=np.float64)
        tgt_pos = tgt[:3]
        R_tgt = R.from_euler("xyz", tgt[3:6]).as_matrix()

        pos_dist = float(np.linalg.norm(tgt_pos - cur_pos))
        rel_rotvec = R.from_matrix(R_tgt @ R_cur.T).as_rotvec()
        rot_dist = float(np.linalg.norm(rel_rotvec))

        # In-place gripper dwell (e.g., `grasp` or `release` phase at same pose)
        if pos_dist < 0.006 and rot_dist < 0.05:
            return [tgt.copy() for _ in range(14)]

        # Speed profiles: (step_m, step_rad, min_move, settle_n)
        # Tuned so transit tracking lag stays < 21mm (even carrying payload) & final settle < 3mm
        speed_cfg = {
            "fast": (0.0115, 0.14, 6, 6),
            "normal": (0.0085, 0.10, 8, 6),
            "precise": (0.0055, 0.07, 10, 7),
        }
        step_m, step_rad, min_move, settle_n = speed_cfg.get(speed, speed_cfg["normal"])
        n_pos = int(math.ceil(pos_dist / step_m))
        n_rot = int(math.ceil(rot_dist / step_rad))
        n_move = min(80, max(min_move, n_pos, n_rot))

        waypoints: List[np.ndarray] = []
        for i in range(1, n_move + 1):
            alpha = i / float(n_move)
            p_i = (1.0 - alpha) * cur_pos + alpha * tgt_pos
            R_i = R.from_rotvec(alpha * rel_rotvec).as_matrix() @ R_cur
            euler_i = R.from_matrix(R_i).as_euler("xyz")
            if euler_i[0] < -2.8:
                euler_i[0] += 2.0 * math.pi
            waypoints.append(np.concatenate([p_i, euler_i]))

        for _ in range(settle_n):
            waypoints.append(tgt.copy())

        return waypoints

    def _compute_severe_collision_force(self) -> float:
        data = self.sim.data
        max_f = 0.0
        wrench = np.zeros(6, dtype=np.float64)
        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self._finger_geom_ids or g2 in self._finger_geom_ids:
                continue
            is_arm_vs_static = (
                (g1 in self._hand_arm_geom_ids and g2 in self._static_obstacle_geom_ids)
                or (g2 in self._hand_arm_geom_ids and g1 in self._static_obstacle_geom_ids)
            )
            if is_arm_vs_static:
                mujoco.mj_contactForce(self.sim.model._model, data._data, ci, wrench)
                fn = float(np.linalg.norm(wrench[:3]))
                if fn > max_f:
                    max_f = fn
        return max_f

    def step_controller(
        self, target_pose: Sequence[float], gripper: float
    ) -> ControllerStepState:
        """Run one closed-loop OSC_POSE servo step toward `target_pose` with normalized `gripper`."""
        tgt = np.asarray(target_pose, dtype=np.float64)
        tgt_pos = tgt[:3]
        R_des = R.from_euler("xyz", tgt[3:6]).as_matrix()

        cur_pos, R_cur = self._get_tcp_pos_and_mat()
        dp_f = tgt_pos - cur_pos
        drot_f = R.from_matrix(R_des @ R_cur.T).as_rotvec()

        dp_w = self.frame_rot @ dp_f
        drot_w = self.frame_rot @ drot_f

        # High-responsiveness proportional OSC_POSE control
        a_pos = np.clip(dp_w / 0.05 * 4.5, -1.0, 1.0)
        a_rot = np.clip(drot_w / 0.50 * 2.8, -1.0, 1.0)

        g_norm = float(np.clip(gripper, 0.0, 1.0))
        grip_cmd = 1.0 if g_norm < 0.5 else -1.0
        self._last_gripper_cmd = grip_cmd

        action = np.concatenate([a_pos, a_rot, [grip_cmd]]).astype(np.float64)
        self._env.step(action)
        self._sim_steps_total += 1

        new_pos, new_R = self._get_tcp_pos_and_mat()
        pos_error = float(np.linalg.norm(tgt_pos - new_pos))
        rot_error = float(np.linalg.norm(R.from_matrix(R_des @ new_R.T).as_rotvec()))
        gw = self.get_gripper_width()
        max_f = self._compute_severe_collision_force()
        # Only flag severe force collision when accompanied by noticeable tracking lag or extreme impact
        force_exceeded = bool((max_f > 350.0 and pos_error > 0.012) or max_f > 600.0)
        holding_hint = bool(grip_cmd > 0.0 and gw >= self.empty_grasp_width and gw < 0.072)

        euler_new = R.from_matrix(new_R).as_euler("xyz")
        if euler_new[0] < -2.8:
            euler_new[0] += 2.0 * math.pi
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
            task_success=self.check_success(),
            max_contact_force_n=max_f,
        )

    # ------------------------------------------------------------------
    # Full 4-Suite 3D Scene & Articulated Affordance Extraction
    # ------------------------------------------------------------------
    def _body_subtree_ids(self, root_bid: int) -> set:
        cached = self._body_subtree_cache.get(root_bid)
        if cached is not None:
            return cached
        model = self.sim.model
        ids = {root_bid}
        for bid in range(model.nbody):
            p = bid
            while p > 0:
                if p == root_bid:
                    ids.add(bid)
                    break
                p = int(model.body_parentid[p])
        self._body_subtree_cache[root_bid] = ids
        return ids

    def _compute_aabb_for_bodies(
        self,
        body_ids: set,
        geom_name_filter: Optional[str] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        model = self.sim.model
        data = self.sim.data
        mins = np.array([1e9, 1e9, 1e9], dtype=np.float64)
        maxs = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
        found = False

        for gi in range(model.ngeom):
            if int(model.geom_bodyid[gi]) not in body_ids:
                continue
            if geom_name_filter is not None:
                gname = (model.geom_id2name(gi) or "").lower()
                if geom_name_filter not in gname:
                    continue
            gpos = data.geom_xpos[gi]
            gmat = data.geom_xmat[gi].reshape(3, 3)
            gtype = int(model.geom_type[gi])
            if gtype == 7:  # mesh (exact vertex AABB with pose-keyed cache)
                cached_g = self._geom_aabb_cache.get(gi)
                if (
                    cached_g is not None
                    and np.allclose(cached_g[0], gpos, atol=1e-4)
                    and np.allclose(cached_g[1], gmat, atol=1e-4)
                ):
                    g_min, g_max = cached_g[2], cached_g[3]
                else:
                    mid = int(model.geom_dataid[gi])
                    v_adr = int(model.mesh_vertadr[mid])
                    v_num = int(model.mesh_vertnum[mid])
                    if v_num <= 0:
                        continue
                    verts = model.mesh_vert[v_adr : v_adr + v_num]
                    w_verts = verts @ gmat.T + gpos
                    g_min = w_verts.min(axis=0)
                    g_max = w_verts.max(axis=0)
                    self._geom_aabb_cache[gi] = (gpos.copy(), gmat.copy(), g_min, g_max)
                mins = np.minimum(mins, g_min)
                maxs = np.maximum(maxs, g_max)
                found = True
            elif gtype == 6:  # box
                sx, sy, sz = model.geom_size[gi]
                ext = np.abs(gmat) @ np.array([sx, sy, sz], dtype=np.float64)
                mins = np.minimum(mins, gpos - ext)
                maxs = np.maximum(maxs, gpos + ext)
                found = True
            elif gtype in (2, 3, 5):  # sphere, capsule, cylinder
                r = float(model.geom_size[gi][0])
                h = float(model.geom_size[gi][1]) if gtype != 2 else 0.0
                ext = np.abs(gmat) @ np.array([r, r, r + h], dtype=np.float64)
                mins = np.minimum(mins, gpos - ext)
                maxs = np.maximum(maxs, gpos + ext)
                found = True

        if not found:
            return None
        return self.world_to_frame(mins), self.world_to_frame(maxs)

    def _extract_fixture_affordances(
        self,
        name: str,
        clean: str,
        sub_ids: set,
        base_entry: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Derive pure geometric affordances (handles, knobs, axes, compartments) from MuJoCo."""
        extra: List[Dict[str, Any]] = []
        raw = self.raw_env
        model = self.sim.model
        data = self.sim.data
        inst_l = self.task_instruction.lower()

        # --- 1. Flat Stove: refine center onto burner + extract knob & turn push_axis ---
        if "stove" in clean:
            cook_key = f"{name}_cook_region"
            if cook_key in getattr(raw, "object_states_dict", {}):
                try:
                    sid = model.site_name2id(raw.object_states_dict[cook_key].object_name)
                    ctr_cook = self.world_to_frame(data.site_xpos[sid])
                    base_entry["center"] = np.array(
                        [ctr_cook[0], ctr_cook[1], base_entry["center"][2]], dtype=np.float64
                    )
                except Exception:
                    pass
            btn_jname = f"{name}_button"
            try:
                jid = model.joint_name2id(btn_jname)
                jbid = int(model.jnt_bodyid[jid])
                qval = float(data.get_joint_qpos(btn_jname))
                anchor_f = self.world_to_frame(data.xanchor[jid])
                axis_f = self.frame_rot.T @ data.xaxis[jid]
                axis_f = axis_f / max(1e-6, float(np.linalg.norm(axis_f)))
                # Knob center at hinge anchor (raised switch bar z~0.032m, width ~0.025m)
                # Grasp at yaw=0.0 and twist align to yaw=+1.4 rad turns stove ON deterministically!
                knob_pt = np.array(
                    [float(anchor_f[0]) + 0.005, float(anchor_f[1]), max(self.z_table_safe + 0.017, 0.032)],
                    dtype=np.float64,
                )
                base_entry["knob_point"] = knob_pt
                base_entry["knob_turn_yaw"] = 1.4
                base_entry["open_state"] = "on" if qval > 0.5 else "off"
            except Exception:
                pass

        # --- 2. Cabinets (`wooden_cabinet`, `white_cabinet`): drawer handles, pull/push axes, interior ---
        elif "cabinet" in clean:
            # Expose drawer affordances whenever task mentions drawer/cabinet OR any drawer is open
            for tier in ("top", "middle", "bottom"):
                jname = f"{name}_{tier}_level"
                reg_key = f"{name}_{tier}_region"
                try:
                    jid = model.joint_name2id(jname)
                except Exception:
                    continue
                jbid = int(model.jnt_bodyid[jid])
                qval = float(data.get_joint_qpos(jname))
                is_open = qval < -0.05
                if not (is_open or "drawer" in inst_l or "cabinet" in inst_l):
                    continue

                # Slide joint range [-0.16, 0.01]: negative q opens -> pull_axis = -xaxis
                jaxis_f = self.frame_rot.T @ data.xaxis[jid]
                jaxis_f = jaxis_f / max(1e-6, float(np.linalg.norm(jaxis_f)))
                pull_axis = -jaxis_f
                push_axis = jaxis_f

                # Drawer interior center from region site
                d_center = self.world_to_frame(data.body_xpos[jbid])
                d_size = np.array([0.16, 0.16, 0.06], dtype=np.float64)
                if reg_key in getattr(raw, "object_states_dict", {}):
                    try:
                        sid = model.site_name2id(raw.object_states_dict[reg_key].object_name)
                        d_center = self.world_to_frame(data.site_xpos[sid])
                        d_size = np.maximum(model.site_size[sid] * 2.0, 0.04)
                    except Exception:
                        pass

                # Exact handle_point: geom on drawer body protruding furthest along pull_axis
                best_proj = -1e9
                handle_pt = d_center + 0.09 * pull_axis
                for gi in range(model.ngeom):
                    if int(model.geom_bodyid[gi]) != jbid:
                        continue
                    gp = self.world_to_frame(data.geom_xpos[gi])
                    proj = float(np.dot(gp[:2] - d_center[:2], pull_axis[:2]))
                    if proj > best_proj:
                        best_proj = proj
                        handle_pt = gp.copy()
                handle_pt[2] = max(self.z_table_safe + 0.008, float(handle_pt[2]))
                # Compute general horizontal-facing gripper pose `handle_rpy` from `pull_axis`:
                # Gripper +Z points straight into drawer front (-pull), wrist clears upper drawers (+pull),
                # and fingers open vertically (above & below the horizontal handle bar) for solid 19mm grip!
                u_xy = np.array([pull_axis[0], pull_axis[1], 0.0], dtype=np.float64)
                u_n = u_xy / max(1e-6, float(np.linalg.norm(u_xy)))
                tilt = 1.35  # rad from vertical
                z_eef = -math.sin(tilt) * u_n - math.cos(tilt) * np.array([0.0, 0.0, 1.0])
                x_eef = np.array([u_n[1], -u_n[0], 0.0], dtype=np.float64)
                y_eef = np.cross(z_eef, x_eef)
                R_handle = np.column_stack([x_eef, y_eef, z_eef])
                handle_rpy = R.from_matrix(R_handle).as_euler("xyz")
                if handle_rpy[0] < -2.8:
                    handle_rpy[0] += 2.0 * math.pi
                handle_yaw = float(handle_rpy[2])

                extra.append(
                    {
                        "mujoco_name": reg_key,
                        "label": f"{clean}_{tier}_drawer",
                        "center": d_center,
                        "bbox_size": d_size,
                        "z_min": float(d_center[2] - 0.03),
                        "z_top": float(d_center[2] + 0.035),
                        "aabb_min": d_center - d_size * 0.5,
                        "aabb_max": d_center + d_size * 0.5,
                        "is_fixture": True,
                        "handle_point": handle_pt,
                        "handle_rpy": handle_rpy,
                        "handle_yaw": handle_yaw,
                        "pull_axis": pull_axis,
                        "push_axis": push_axis,
                        "open_state": "open" if is_open else "closed",
                        "interior_center": d_center,
                    }
                )

        # --- 3. Microwave (`libero_10 T9`): door handle, close push_axis, interior heating_region ---
        elif "microwave" in clean:
            try:
                jid = model.joint_name2id(f"{name}_microjoint")
                jbid = int(model.jnt_bodyid[jid])
                qval = float(data.get_joint_qpos(f"{name}_microjoint"))
                anchor_f = self.world_to_frame(data.xanchor[jid])
                axis_f = self.frame_rot.T @ data.xaxis[jid]
                axis_f = axis_f / max(1e-6, float(np.linalg.norm(axis_f)))

                # Furthest geom on door body from hinge = exact handle bar
                best_r = -1.0
                handle_pt = anchor_f.copy()
                for gi in range(model.ngeom):
                    if int(model.geom_bodyid[gi]) != jbid:
                        continue
                    gp = self.world_to_frame(data.geom_xpos[gi])
                    r_xy = float(np.linalg.norm(gp[:2] - anchor_f[:2]))
                    if r_xy > best_r:
                        best_r = r_xy
                        handle_pt = gp.copy()

                # Range [-2.094, 0.0]: positive rotation closes door -> push_axis = +cross(axis, r)
                r_vec = np.array([handle_pt[0] - anchor_f[0], handle_pt[1] - anchor_f[1], 0.0])
                push_ax = np.cross(axis_f, r_vec)
                push_ax = push_ax / max(1e-6, float(np.linalg.norm(push_ax)))

                base_entry["handle_point"] = handle_pt
                base_entry["push_axis"] = push_ax
                base_entry["pull_axis"] = -push_ax
                base_entry["open_state"] = "open" if qval < -0.25 else "closed"

                heat_key = f"{name}_heating_region"
                if heat_key in getattr(raw, "object_states_dict", {}):
                    sid = model.site_name2id(raw.object_states_dict[heat_key].object_name)
                    base_entry["interior_center"] = self.world_to_frame(data.site_xpos[sid])
            except Exception:
                pass

        # --- 4. Wine Rack: exact top placement region ---
        elif "wine_rack" in clean:
            top_key = f"{name}_top_region"
            if top_key in getattr(raw, "object_states_dict", {}):
                try:
                    sid = model.site_name2id(raw.object_states_dict[top_key].object_name)
                    base_entry["placement_point"] = self.world_to_frame(data.site_xpos[sid])
                except Exception:
                    pass

        # --- 5. Desk Caddy (`libero_10 T5`): expose back/front/left/right compartments ---
        elif "caddy" in clean:
            for comp in ("back", "front", "left", "right"):
                ckey = f"{name}_{comp}_contain_region"
                if ckey in getattr(raw, "object_states_dict", {}):
                    try:
                        sid = model.site_name2id(raw.object_states_dict[ckey].object_name)
                        cpos = self.world_to_frame(data.site_xpos[sid])
                        csz = np.maximum(model.site_size[sid] * 2.0, 0.04)
                        extra.append(
                            {
                                "mujoco_name": ckey,
                                "label": f"caddy_{comp}_compartment",
                                "center": cpos,
                                "bbox_size": csz,
                                "z_min": float(cpos[2] - csz[2] * 0.5),
                                "z_top": float(cpos[2] + csz[2] * 0.5),
                                "aabb_min": cpos - csz * 0.5,
                                "aabb_max": cpos + csz * 0.5,
                                "is_fixture": True,
                                "interior_center": cpos,
                            }
                        )
                    except Exception:
                        pass

        return extra

    def get_scene_entities(self) -> List[Dict[str, Any]]:
        """Extract exact 3D bounding boxes & geometric affordances of all objects & fixtures."""
        entities: List[Dict[str, Any]] = []
        raw = self.raw_env
        model = self.sim.model

        # 1. Movable objects
        for name, obj in getattr(raw, "objects_dict", {}).items():
            try:
                rbid = int(model.body_name2id(obj.root_body))
            except Exception:
                continue
            aabb = self._compute_aabb_for_bodies(self._body_subtree_ids(rbid))
            if aabb is None:
                continue
            mn, mx = aabb
            ctr = 0.5 * (mn + mx)
            sz = np.maximum(mx - mn, 1e-4)
            entities.append(
                {
                    "mujoco_name": name,
                    "label": _clean_object_label(name),
                    "center": ctr,
                    "bbox_size": sz,
                    "z_min": float(mn[2]),
                    "z_top": float(mx[2]),
                    "aabb_min": mn,
                    "aabb_max": mx,
                    "is_fixture": False,
                }
            )

        # 2. Fixtures + articulated sub-affordances
        for name, fix in getattr(raw, "fixtures_dict", {}).items():
            try:
                rbid = int(model.body_name2id(fix.root_body))
            except Exception:
                continue
            sub_ids = self._body_subtree_ids(rbid)
            aabb = self._compute_aabb_for_bodies(sub_ids)
            if aabb is None:
                continue
            mn, mx = aabb
            ctr = 0.5 * (mn + mx)
            sz = np.maximum(mx - mn, 1e-4)
            clean = _clean_object_label(name)

            fix_entry: Dict[str, Any] = {
                "mujoco_name": name,
                "label": clean,
                "center": ctr,
                "bbox_size": sz,
                "z_min": float(mn[2]),
                "z_top": float(mx[2]),
                "aabb_min": mn,
                "aabb_max": mx,
                "is_fixture": True,
            }
            sub_entries = self._extract_fixture_affordances(name, clean, sub_ids, fix_entry)
            entities.append(fix_entry)
            entities.extend(sub_entries)

        return entities

    # ------------------------------------------------------------------
    # Physical Disturbance Injection (Anti-Disturbance Self-Recovery Demo)
    # ------------------------------------------------------------------
    def inject_disturbance(
        self,
        object_name: Union[str, int],
        delta_xyz: Sequence[float],
    ) -> Dict[str, Any]:
        """Nudge a movable object in MuJoCo by `delta_xyz` (meters, in `robot_base` frame)."""
        raw = self.raw_env
        objects_dict = getattr(raw, "objects_dict", {})
        if not objects_dict:
            raise ValueError("No movable objects available in environment.")

        matched_name: Optional[str] = None
        if isinstance(object_name, str):
            if object_name in objects_dict:
                matched_name = object_name
            else:
                query = object_name.strip().lower()
                cands = [
                    k
                    for k in objects_dict
                    if _clean_object_label(k) == query or query in k.lower()
                ]
                if len(cands) == 1:
                    matched_name = cands[0]
                elif len(cands) > 1:
                    tcp_xy = np.asarray(self.get_tcp_pose()[:2], dtype=np.float64)
                    best_d = 1e9
                    for k in cands:
                        bid = self.sim.model.body_name2id(objects_dict[k].root_body)
                        pos_f = self.world_to_frame(self.sim.data.body_xpos[bid])
                        d = float(np.linalg.norm(pos_f[:2] - tcp_xy))
                        if d < best_d:
                            best_d = d
                            matched_name = k
        if matched_name is None:
            raise KeyError(
                f"Could not match movable object {object_name!r}; available: {list(objects_dict.keys())}"
            )

        obj = objects_dict[matched_name]
        jname = obj.joints[0]
        qpos = self.sim.data.get_joint_qpos(jname).copy()
        pre_world = qpos[:3].copy()
        pre_frame = self.world_to_frame(pre_world)

        delta_f = np.asarray(delta_xyz, dtype=np.float64)[:3]
        delta_w = self.frame_rot @ delta_f
        new_world = pre_world + delta_w
        new_world[2] = max(new_world[2], pre_world[2])
        qpos[:3] = new_world

        self.sim.data.set_joint_qpos(jname, qpos)
        self.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))
        self.sim.forward()

        for _ in range(2):
            self._env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._last_gripper_cmd])

        post_world = self.sim.data.get_joint_qpos(jname)[:3].copy()
        post_frame = self.world_to_frame(post_world)
        return {
            "object_name": matched_name,
            "clean_label": _clean_object_label(matched_name),
            "pre_center": [round(float(x), 4) for x in pre_frame],
            "post_center": [round(float(x), 4) for x in post_frame],
            "delta_applied": [round(float(x), 4) for x in (post_frame - pre_frame)],
        }

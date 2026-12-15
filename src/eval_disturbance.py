"""Standalone Evaluator-Only Physical Disturbance Bench (NEVER imported by policy/perception/controller).

Used strictly by external evaluation / demo scripts (`disturbance_demo.py`, `midflight_chase_demo.py`)
to simulate a human nudging an object on the tabletop during closed-loop execution.
Zero ground-truth object poses or simulator object lists are ever returned or leaked in errors.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np


def _clean_label(raw_name: str) -> str:
    s = re.sub(r"(_\d+|_main)+$", "", raw_name.strip().lower())
    return s or raw_name.strip().lower()


class EvaluatorDisturbanceHandle:
    """External evaluator-only handle for applying physical tabletop nudges during closed-loop demos."""

    def __init__(self, env: Any) -> None:
        self._env = env

    def inject_disturbance(
        self,
        object_name: Union[str, int],
        delta_xyz: Sequence[float],
    ) -> Dict[str, Any]:
        """Apply a horizontal tabletop nudge `delta_xyz` (in `robot_base` frame) to a movable object."""
        raw = self._env.raw_env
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
                    if _clean_label(k) == query or query in k.lower()
                ]
                if len(cands) == 1:
                    matched_name = cands[0]
                elif len(cands) > 1:
                    tcp_xy = np.asarray(self._env.get_tcp_pose()[:2], dtype=np.float64)
                    best_d = 1e9
                    for k in cands:
                        bid = self._env.sim.model.body_name2id(objects_dict[k].root_body)
                        pos_f = self._env.world_to_frame(self._env.sim.data.body_xpos[bid])
                        d = float(np.linalg.norm(pos_f[:2] - tcp_xy))
                        if d < best_d:
                            best_d = d
                            matched_name = k
        if matched_name is None:
            # Never leak internal simulator object names in exception strings
            raise KeyError(f"Could not resolve target object {object_name!r} for external disturbance.")

        obj = objects_dict[matched_name]
        jname = obj.joints[0]
        qpos = self._env.sim.data.get_joint_qpos(jname).copy()
        pre_world = qpos[:3].copy()

        delta_f = np.asarray(delta_xyz, dtype=np.float64)[:3]
        delta_w = self._env.frame_rot @ delta_f
        new_world = pre_world + delta_w
        new_world[2] = max(new_world[2], pre_world[2])
        qpos[:3] = new_world

        self._env.sim.data.set_joint_qpos(jname, qpos)
        self._env.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))
        self._env.sim.forward()

        last_grip = float(getattr(self._env, "_last_gripper_cmd", -1.0))
        for _ in range(2):
            self._env._env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_grip])

        return {
            "applied": True,
            "delta_xyz": [round(float(x), 4) for x in delta_f],
        }

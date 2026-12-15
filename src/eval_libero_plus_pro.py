#!/usr/bin/env python3
"""Unified Zero-Oracle Evaluator for LIBERO-Plus (7 Perturbation Categories) & LIBERO-Pro (4 Perturbation Axes).

Reuses Skydive-RUA's audited core (`LiberoHarnessEnv`, `VisualRGBDPerception`,
`AstraVLMClient`, `run_episode` / `run_episode_async_3clock`) under strict
`allow_sim_oracle=False`. Official task success (`env.check_success()`) is
evaluated strictly EXTERNALLY after the policy loop terminates.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

LIBERO_SUITES: Tuple[str, ...] = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)

LIBERO_PLUS_CATEGORIES: Tuple[str, ...] = (
    "Background Textures",
    "Robot Initial States",
    "Camera Viewpoints",
    "Language Instructions",
    "Sensor Noise",
    "Objects Layout",
    "Light Conditions",
)

LIBERO_PRO_PERTURBATIONS: Tuple[str, ...] = (
    "lan",
    "object",
    "swap",
    "task",
)


@dataclass(frozen=True)
class EvalTaskSpec:
    """One self-contained LIBERO-Plus or LIBERO-Pro evaluation task."""

    benchmark: str  # "libero_plus" | "libero_pro"
    suite_name: str  # e.g. "libero_spatial" or "libero_spatial_swap"
    base_suite: str  # e.g. "libero_spatial"
    category: str  # LIBERO-Plus 7-category name OR LIBERO-Pro perturbation ("lan","object","swap","task")
    task_id: int  # suite index for libero_plus, or sorted bddl index for libero_pro
    task_name: str
    init_state_idx: int = 0
    difficulty_level: Optional[int] = None
    bddl_path: str = ""
    init_path: str = ""
    language_override: str = ""

    @property
    def episode_slug(self) -> str:
        safe_cat = re.sub(r"[^a-zA-Z0-9]+", "_", self.category).strip("_").lower()
        safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", self.task_name).strip("_")[:64]
        return f"{self.benchmark}__{self.suite_name}__{safe_cat}__t{self.task_id:04d}__{safe_name}"


def resolve_bddl_path_for_language(bddl_path: str) -> pathlib.Path:
    """Resolve virtual LIBERO-Plus `_view_...` / `_initstate_...` paths to the underlying on-disk `.bddl`."""
    p = pathlib.Path(bddl_path)
    if p.exists():
        return p
    raw = str(bddl_path)
    for marker in ("_view_", "_initstate_"):
        if marker in raw:
            cand = pathlib.Path(raw.split(marker, 1)[0] + ".bddl")
            if cand.exists():
                return cand
    return p


def parse_bddl_language(bddl_path: str, fallback: str = "") -> str:
    """Extract the clean official `(:language ...)` instruction from a BDDL file.

    Preserves authentic `Language Instructions` / `LIBERO-Pro` `_lan`/`_task`
    rephrasings while stripping filename metadata tokens (`view ... initstate ...`).
    """
    resolved = resolve_bddl_path_for_language(bddl_path)
    if resolved.exists():
        try:
            text = resolved.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"\(:language\s+([^)]+)\)", text, flags=re.IGNORECASE | re.DOTALL)
            if m:
                cleaned = " ".join(m.group(1).strip().split())
                if cleaned:
                    return cleaned
        except Exception:
            pass
    # Fallback cleanup ONLY when an official task.language string was supplied
    fb = str(fallback or "").strip()
    fb = re.sub(
        r"\s+(?:view(?:\s+-?\d+)+|initstate\s+\d+).*$",
        "",
        fb,
        flags=re.IGNORECASE,
    ).strip()
    if not fb:
        raise ValueError(f"Missing official (:language ...) instruction in BDDL file: {bddl_path}")
    return fb


def _clean_slug_id(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_")


def build_libero_plus_tasks(
    classification_json: pathlib.Path,
    *,
    suites: Sequence[str] = LIBERO_SUITES,
    categories: Sequence[str] = LIBERO_PLUS_CATEGORIES,
    per_category: int = 4,
    seed: int = 0,
    suite_task_name_maps: Optional[Mapping[str, Mapping[str, int]]] = None,
) -> List[EvalTaskSpec]:
    """Build a deterministic stratified LIBERO-Plus task list across all requested categories & suites."""
    raw = json.loads(classification_json.read_text(encoding="utf-8"))
    rng = random.Random(int(seed))
    cat_set = {c.strip() for c in categories if c.strip()}
    suite_list = [s for s in suites if s in raw]
    if not suite_list:
        raise ValueError(f"None of requested suites {list(suites)} found in {classification_json}")

    # Organize entries by (category, suite)
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for suite_name in suite_list:
        name_map = (suite_task_name_maps or {}).get(suite_name)
        for idx_in_json, item in enumerate(raw[suite_name]):
            if not isinstance(item, dict):
                continue
            cat = str(item.get("category", "")).strip()
            if cat_set and cat not in cat_set:
                continue
            tname = str(item.get("name", "")).strip()
            if name_map is not None:
                if tname in name_map:
                    tid = int(name_map[tname])
                else:
                    continue
            else:
                raw_id = item.get("id")
                tid = int(raw_id) - 1 if isinstance(raw_id, int) and raw_id >= 1 else idx_in_json
            entry = dict(item)
            entry["_resolved_task_id"] = tid
            buckets.setdefault((cat, suite_name), []).append(entry)

    selected: List[EvalTaskSpec] = []
    seen_keys = set()
    ordered_cats = [c for c in LIBERO_PLUS_CATEGORIES if not cat_set or c in cat_set]
    for extra_cat in sorted({k[0] for k in buckets} - set(ordered_cats)):
        ordered_cats.append(extra_cat)

    for cat in ordered_cats:
        # Round-robin across suites so every category evenly spans all requested suites
        per_suite_lists: List[Tuple[str, List[Dict[str, Any]]]] = []
        for s_idx, suite_name in enumerate(suite_list):
            items = list(buckets.get((cat, suite_name), []))
            cat_hash = zlib.crc32(cat.encode("utf-8")) & 0xFFFFFFFF
            sub_rng = random.Random(int(seed) * 997 + len(ordered_cats) * 31 + s_idx + (cat_hash % 10000))
            sub_rng.shuffle(items)
            per_suite_lists.append((suite_name, items))

        picked_for_cat = 0
        cursor = 0
        while picked_for_cat < int(per_category):
            made_progress = False
            for suite_name, items in per_suite_lists:
                if picked_for_cat >= int(per_category):
                    break
                if cursor < len(items):
                    it = items[cursor]
                    tid = int(it["_resolved_task_id"])
                    key = (suite_name, tid)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        selected.append(
                            EvalTaskSpec(
                                benchmark="libero_plus",
                                suite_name=suite_name,
                                base_suite=suite_name,
                                category=cat,
                                task_id=tid,
                                task_name=str(it.get("name", f"{suite_name}_t{tid}")),
                                init_state_idx=0,
                                difficulty_level=it.get("difficulty_level"),
                            )
                        )
                        picked_for_cat += 1
                    made_progress = True
            if not made_progress:
                break
            cursor += 1
    return selected


def build_libero_pro_tasks(
    dataset_root: pathlib.Path,
    *,
    suites: Sequence[str] = LIBERO_SUITES,
    perturbations: Sequence[str] = LIBERO_PRO_PERTURBATIONS,
    per_suite_pert: int = 10,
    seed: int = 0,
) -> List[EvalTaskSpec]:
    """Discover & pair LIBERO-Pro `.bddl` and `.pruned_init` files across suites x perturbations."""
    bddl_root = dataset_root / "bddl_files"
    init_root = dataset_root / "init_files"
    if not bddl_root.is_dir():
        raise FileNotFoundError(f"LIBERO-Pro bddl_files directory not found: {bddl_root}")

    selected: List[EvalTaskSpec] = []
    for base_suite in suites:
        for pert in perturbations:
            sub_name = f"{base_suite}_{pert}"
            sub_bddl_dir = bddl_root / sub_name
            sub_init_dir = init_root / sub_name
            if not sub_bddl_dir.is_dir():
                continue
            bddl_files = sorted(sub_bddl_dir.glob("*.bddl"))
            if not bddl_files:
                continue
            indices = list(range(len(bddl_files)))
            if int(per_suite_pert) < len(indices):
                sub_hash = zlib.crc32(sub_name.encode("utf-8")) & 0xFFFFFFFF
                rng = random.Random(int(seed) * 1009 + (sub_hash % 10000))
                rng.shuffle(indices)
                indices = sorted(indices[: int(per_suite_pert)])
            for idx in indices:
                bp = bddl_files[idx]
                ip = sub_init_dir / f"{bp.stem}.pruned_init"
                if not ip.exists():
                    # Fallback to base suite init_files if perturbation shares init states
                    ip_base = init_root / base_suite / f"{bp.stem}.pruned_init"
                    if ip_base.exists():
                        ip = ip_base
                    else:
                        alt = sorted(sub_init_dir.glob(f"{bp.stem}*")) if sub_init_dir.is_dir() else []
                        if not alt:
                            continue
                        ip = alt[0]
                lang = parse_bddl_language(str(bp))
                selected.append(
                    EvalTaskSpec(
                        benchmark="libero_pro",
                        suite_name=sub_name,
                        base_suite=base_suite,
                        category=pert,
                        task_id=idx,
                        task_name=bp.stem,
                        init_state_idx=0,
                        bddl_path=str(bp),
                        init_path=str(ip),
                        language_override=lang,
                    )
                )
    return selected


def _apply_official_libero_plus_noise(img_array: Any, noise_level: int) -> Any:
    """Apply the exact official LIBERO-Plus sensor noise corruption to an uint8 RGB array."""
    import numpy as np
    from PIL import Image
    from libero.libero.envs import env_wrapper as lpew

    arr = np.asarray(img_array)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    pil_image = Image.fromarray(arr)
    lvl = int(noise_level)
    if lvl <= 10:
        out = lpew.motion_blur(pil_image, severity=lvl)
    elif lvl <= 20:
        out = lpew.gaussian_blur(pil_image, severity=lvl - 10)
    elif lvl <= 30:
        out = lpew.zoom_blur(pil_image, severity=lvl - 20)
    elif lvl <= 40:
        out = lpew.fog(pil_image, severity=lvl - 30)
    elif lvl <= 50:
        out = lpew.glass_blur(pil_image, severity=lvl - 40)
    else:
        return arr
    return np.asarray(out, dtype=np.uint8)


def _attach_libero_plus_sensor_noise_guard(env: Any) -> None:
    """Keep official LIBERO-Plus Sensor Noise active on rendered frames while preventing
    KeyError('agentview_image') during fast no-render physics stepping.
    """
    wrapper = getattr(env, "_env", None)
    noise_level = int(getattr(wrapper, "noise", 0) or 0)
    if wrapper is None or noise_level == 0:
        return

    # 1. Guard wrapper.step() so disabled per-step camera observables do not KeyError
    raw_inner_env = wrapper.env

    def _safe_step(action: Any) -> Any:
        obs_tuple = raw_inner_env.step(action)
        if isinstance(obs_tuple, tuple) and len(obs_tuple) >= 1 and isinstance(obs_tuple[0], dict):
            if "agentview_image" in obs_tuple[0]:
                obs_tuple[0]["agentview_image"] = _apply_official_libero_plus_noise(
                    obs_tuple[0]["agentview_image"], noise_level
                )
        return obs_tuple

    wrapper.step = _safe_step

    # 2. Apply the EXACT official LIBERO-Plus Sensor Noise on every rendered observation
    orig_get_obs = env.get_observation

    def _noisy_get_observation(render_depth: bool = True, render_wrist: bool = True) -> Dict[str, Any]:
        obs = orig_get_obs(render_depth=render_depth, render_wrist=render_wrist)
        av = obs.get("agentview_rgb")
        if av is not None:
            noisy = _apply_official_libero_plus_noise(av, noise_level)
            obs["agentview_rgb"] = noisy
            obs["agentview_image"] = noisy
            obs["third_person_rgb"] = noisy
        return obs

    env.get_observation = _noisy_get_observation


def _build_custom_bddl_env(spec: EvalTaskSpec, *, seed: int = 0, allow_sim_oracle: bool = False) -> Any:
    """Instantiate a strict zero-oracle LiberoHarnessEnv for LIBERO-Plus or LIBERO-Pro."""
    if allow_sim_oracle:
        raise ValueError("eval_libero_plus_pro strictly enforces allow_sim_oracle=False")

    # Inside Mesa llvmpipe EGL workers, EGL device index is always 0; keep "0" in CUDA_VISIBLE_DEVICES for robosuite
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd and "0" not in [x.strip() for x in cvd.split(",")]:
        os.environ["CUDA_VISIBLE_DEVICES"] = f"0,{cvd}"

    import numpy as np
    import torch
    import libero_env as le

    if spec.benchmark == "libero_plus":
        env = le.LiberoHarnessEnv(
            suite_name=spec.suite_name,
            task_id=spec.task_id,
            init_state_idx=spec.init_state_idx,
            seed=seed,
            allow_sim_oracle=False,
        )
        # Clean official (:language ...) instruction (strips `_view_..._initstate_...` filename tokens)
        clean_lang = parse_bddl_language(env._bddl_path, fallback=env.task_instruction)
        if clean_lang:
            env.task_instruction = clean_lang
            env.language_instruction = clean_lang
        _attach_libero_plus_sensor_noise_guard(env)
        return env

    # LIBERO-Pro: clean subclass reusing 100% of LiberoHarnessEnv's audited zero-oracle mechanics
    from libero.libero.envs import OffScreenRenderEnv

    class LiberoProHarnessEnv(le.LiberoHarnessEnv):
        def __init__(self) -> None:
            self.suite_name = spec.suite_name
            self.task_id = int(spec.task_id)
            self.init_state_idx = int(spec.init_state_idx)
            self.seed_val = int(seed)
            self.agentview_w, self.agentview_h = 640, 480
            self.wrist_w, self.wrist_h = 512, 512
            self.settle_steps = 10
            self.allow_sim_oracle = False
            self._calibrated_table_z_world = None
            self._user_workspace_bounds = {}
            self.workspace_x_bounds = (-le.MAX_ARM_REACH_M, le.MAX_ARM_REACH_M)
            self.workspace_y_bounds = (-le.MAX_ARM_REACH_M, le.MAX_ARM_REACH_M)
            self.workspace_z_max = float(le.SHOULDER_POS_BASE[2] + le.MAX_ARM_REACH_M)

            self._z_table_safe_nominal = float(le.Z_TABLE_SAFE)
            self.z_table_safe = float(le.Z_TABLE_SAFE)
            self.empty_grasp_width = float(le.EMPTY_GRASP_WIDTH)
            self.coordinate_frame = le.COORDINATE_FRAME_NAME
            self.default_top_down_rpy = list(le.DEFAULT_TOP_DOWN_RPY)

            self._task_suite = None
            self._task = None
            loaded_init = torch.load(spec.init_path, weights_only=False)
            if hasattr(loaded_init, "ndim") and int(loaded_init.ndim) == 1:
                self._init_states = [loaded_init]
            else:
                self._init_states = loaded_init
            self.task_name = str(spec.task_name)
            clean_lang = spec.language_override or parse_bddl_language(spec.bddl_path)
            self.task_instruction = clean_lang
            self.language_instruction = clean_lang
            self._bddl_path = str(spec.bddl_path)

            self._env = OffScreenRenderEnv(
                bddl_file_name=self._bddl_path,
                camera_names=["agentview", "robot0_eye_in_hand"],
                camera_heights=[self.agentview_h, self.wrist_h],
                camera_widths=[self.agentview_w, self.wrist_w],
                camera_depths=True,
                render_gpu_device_id=0,
                horizon=2000,
                ignore_done=True,
            )
            self._disable_per_step_camera_observables()
            self.optimize_render = True
            if self.optimize_render and le.optimize_offscreen_render is not None:
                le.optimize_offscreen_render(self.sim, offsamples=0)
            self.enable_fast_controller = True
            self._fast_ctrl = (
                le.FastReflexController(self) if le.FastReflexController is not None else None
            )
            self.fast_ctrl = self._fast_ctrl

            self.frame_origin = np.zeros(3, dtype=np.float64)
            self.frame_rot = np.eye(3, dtype=np.float64)
            self.shoulder_pos_frame = le.SHOULDER_POS_BASE.copy()
            self.table_z_world = 0.0
            self.support_plane_confidence = 0.0
            self.support_plane_residual_std = 0.0
            self.support_plane_uncertainty_m = 1.0
            self.support_plane_xy_extent_m = (0.0, 0.0)
            self.support_plane_valid = False
            self._support_plane_valid = False

            self._eef_site_id = -1
            self._arm_joint_qpos_idx = np.arange(7, dtype=np.int32)
            self._arm_joint_dof_idx = np.arange(7, dtype=np.int32)
            self._finger_qpos_idx = np.array([], dtype=np.int32)
            self._finger_dof_idx = np.array([], dtype=np.int32)
            self._arm_qmin = np.full(7, -2.8, dtype=np.float64)
            self._arm_qmax = np.full(7, 2.8, dtype=np.float64)
            self._home_arm_qpos = None
            self._prev_arm_qvel = None
            self._prev_arm_time = -1.0
            self._robot_link_body_ids = []
            self._ik_data = None
            self._ik_lock = threading.Lock()

            self._K_av = None
            self._T_w_c_av = None
            self._T_f_c_av = None
            self._T_c_f_av = None

            self._geom_aabb_cache = {}
            self._body_subtree_cache = {}
            self._last_gripper_cmd = -1.0
            self._sim_steps_total = 0
            self._is_reset = False

    return LiberoProHarnessEnv()


async def _run_single_episode(
    spec: EvalTaskSpec,
    *,
    vision_url: str,
    model: str,
    loop_mode: str,
    max_turns: int,
    max_episode_s: float,
    seed: int,
) -> Dict[str, Any]:
    """Execute one zero-oracle episode and grade strictly EXTERNALLY after stop."""
    from harness_loop import HarnessConfig, run_episode, run_episode_async_3clock
    from visual_perception import VisualRGBDPerception
    from vlm_client import AstraVLMClient

    t_wall0 = time.perf_counter()
    env = None
    client = None
    try:
        env = _build_custom_bddl_env(spec, seed=seed, allow_sim_oracle=False)
        env.reset()
        perception = VisualRGBDPerception(
            env,
            vision_server_url=vision_url,
            task_instruction=env.task_instruction,
        )
        client = AstraVLMClient(model=model)
        use_3clock = loop_mode == "async_3clock"
        cfg = HarnessConfig(
            enable_async_3clock=use_3clock,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            max_turns=int(max_turns),
            async_max_vlm_calls=int(max_turns),
            async_max_episode_s=float(max_episode_s),
        )
        if use_3clock:
            res = await run_episode_async_3clock(
                env=env,
                perception=perception,
                vlm_client=client,
                task_instruction=env.task_instruction,
                config=cfg,
            )
        else:
            res = await run_episode(
                task_instruction=env.task_instruction,
                env=env,
                perception=perception,
                vlm_client=client,
                config=cfg,
            )
        # Strictly EXTERNAL success verification AFTER policy terminates!
        env_success = bool(env.check_success())
        strict_finish_success = bool(env_success and res.agent_declared_success)
        payload = res.to_dict()
        payload.update(
            benchmark=spec.benchmark,
            suite=spec.suite_name,
            base_suite=spec.base_suite,
            category=spec.category,
            task_id=spec.task_id,
            task_name=spec.task_name,
            difficulty_level=spec.difficulty_level,
            task_instruction=env.task_instruction,
            loop_mode=loop_mode,
            model=model,
            allow_sim_oracle=False,
            env_success=env_success,
            strict_finish_success=strict_finish_success,
            episode_slug=spec.episode_slug,
            error=None,
        )
        return payload
    except Exception as exc:
        return {
            "benchmark": spec.benchmark,
            "suite": spec.suite_name,
            "base_suite": spec.base_suite,
            "category": spec.category,
            "task_id": spec.task_id,
            "task_name": spec.task_name,
            "difficulty_level": spec.difficulty_level,
            "task_instruction": spec.language_override or "",
            "loop_mode": loop_mode,
            "model": model,
            "allow_sim_oracle": False,
            "env_success": False,
            "strict_finish_success": False,
            "finish_status": "error",
            "finish_reason": f"{type(exc).__name__}: {exc}",
            "total_turns": 0,
            "total_sim_steps": 0,
            "total_wall_s": round(time.perf_counter() - t_wall0, 3),
            "policy_wall_s": round(time.perf_counter() - t_wall0, 3),
            "prompt_cache_hit_ratio": 0.0,
            "preview_rejections": 0,
            "watchdog_empty_grasp_count": 0,
            "watchdog_collision_count": 0,
            "fast_hz_avg": 0.0,
            "episode_slug": spec.episode_slug,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def _summarize_group(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "successes": 0, "cr": 0.0}
    succ_rows = [r for r in rows if bool(r.get("env_success"))]
    walls = [float(r.get("total_wall_s", 0.0) or 0.0) for r in rows]
    succ_walls = [float(r.get("total_wall_s", 0.0) or 0.0) for r in succ_rows]
    turns = [int(r.get("total_turns", 0) or 0) for r in rows]
    caches = [float(r.get("prompt_cache_hit_ratio", 0.0) or 0.0) for r in rows if int(r.get("total_prompt_tokens", 0) or 0) > 0]
    fast_hzs = [float(r.get("fast_hz_avg", 0.0) or 0.0) for r in rows if float(r.get("fast_hz_avg", 0.0) or 0.0) > 0]
    return {
        "n": n,
        "successes": len(succ_rows),
        "cr": round(len(succ_rows) / n, 4),
        "cr_pct": round(100.0 * len(succ_rows) / n, 1),
        "avg_wall_s": round(sum(walls) / n, 2),
        "p50_wall_s": round(statistics.median(walls), 2),
        "succ_avg_wall_s": round(sum(succ_walls) / len(succ_walls), 2) if succ_walls else 0.0,
        "avg_turns": round(sum(turns) / n, 2),
        "avg_cache_hit": round(sum(caches) / len(caches), 4) if caches else 0.0,
        "avg_fast_hz": round(sum(fast_hzs) / len(fast_hzs), 1) if fast_hzs else 0.0,
        "preview_rejections": sum(int(r.get("preview_rejections", 0) or 0) for r in rows),
        "watchdog_empty": sum(int(r.get("watchdog_empty_grasp_count", 0) or 0) for r in rows),
        "watchdog_collision": sum(int(r.get("watchdog_collision_count", 0) or 0) for r in rows),
        "errors": sum(1 for r in rows if r.get("error")),
    }


def aggregate_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    benchmark: str,
    model: str,
    loop_mode: str,
) -> Tuple[Dict[str, Any], str]:
    """Compute overall, per-category/perturbation, and per-suite metrics + Markdown report."""
    overall = _summarize_group(rows)
    by_cat: Dict[str, List[Mapping[str, Any]]] = {}
    by_suite: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(str(r.get("category", "unknown")), []).append(r)
        by_suite.setdefault(str(r.get("base_suite") or r.get("suite") or "unknown"), []).append(r)

    cat_summary = {k: _summarize_group(v) for k, v in sorted(by_cat.items())}
    suite_summary = {k: _summarize_group(v) for k, v in sorted(by_suite.items())}
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": benchmark,
        "model": model,
        "loop_mode": loop_mode,
        "allow_sim_oracle": False,
        "overall": overall,
        "by_category": cat_summary,
        "by_suite": suite_summary,
        "episodes_count": len(rows),
    }

    lines = [
        f"# Skydive-RUA {benchmark.upper()} Evaluation Report",
        "",
        f"- **Model**: `{model}` | **Loop Mode**: `{loop_mode}` | **Sim Oracle**: `False` (Pure Visual RGB-D + SAM 3)",
        f"- **Overall**: **{overall.get('successes', 0)}/{overall.get('n', 0)} ({overall.get('cr_pct', 0.0):.1f}%)** | "
        f"Avg **{overall.get('avg_wall_s', 0.0):.2f}s** (p50 **{overall.get('p50_wall_s', 0.0):.2f}s**, "
        f"Succ **{overall.get('succ_avg_wall_s', 0.0):.2f}s**) | Turns **{overall.get('avg_turns', 0.0):.2f}** | "
        f"Cache **{overall.get('avg_cache_hit', 0.0)*100:.1f}%**",
        "",
        "## Per-Category / Perturbation Breakdown",
        "| Category | Pass / N | CR (%) | Avg Time (s) | p50 (s) | Succ Avg (s) | Turns | Prev Rej | WD (E/C) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, st in cat_summary.items():
        lines.append(
            f"| {k} | {st['successes']}/{st['n']} | {st['cr_pct']:.1f}% | {st['avg_wall_s']:.2f} | "
            f"{st['p50_wall_s']:.2f} | {st['succ_avg_wall_s']:.2f} | {st['avg_turns']:.2f} | "
            f"{st['preview_rejections']} | {st['watchdog_empty']}/{st['watchdog_collision']} |"
        )
    lines += [
        "",
        "## Per-Base-Suite Breakdown",
        "| Suite | Pass / N | CR (%) | Avg Time (s) | p50 (s) | Turns |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, st in suite_summary.items():
        lines.append(
            f"| {k} | {st['successes']}/{st['n']} | {st['cr_pct']:.1f}% | {st['avg_wall_s']:.2f} | "
            f"{st['p50_wall_s']:.2f} | {st['avg_turns']:.2f} |"
        )
    return summary, "\n".join(lines) + "\n"


def _resolve_libero_plus_name_maps(suites: Sequence[str]) -> Dict[str, Dict[str, int]]:
    """Map exact task name -> suite index directly from the active LIBERO-Plus benchmark registry."""
    from libero.libero import benchmark

    bd = benchmark.get_benchmark_dict()
    out: Dict[str, Dict[str, int]] = {}
    for s in suites:
        if s in bd:
            b = bd[s]()
            out[s] = {str(t.name): idx for idx, t in enumerate(b.tasks)}
    return out


def _run_worker(args: argparse.Namespace) -> None:
    manifest_path = pathlib.Path(args.worker_manifest)
    specs = [EvalTaskSpec(**item) for item in json.loads(manifest_path.read_text(encoding="utf-8"))]
    ep_dir = pathlib.Path(args.output_dir) / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    vision_url = args.vision_url or os.getenv("SKYDIVE_VISION_URL") or f"http://127.0.0.1:{args.vision_base_port}"

    for idx, spec in enumerate(specs, 1):
        out_file = ep_dir / f"{spec.episode_slug}.json"
        if args.resume and out_file.exists():
            continue
        res = asyncio.run(
            _run_single_episode(
                spec,
                vision_url=vision_url,
                model=args.model,
                loop_mode=args.loop_mode,
                max_turns=args.max_turns,
                max_episode_s=args.max_episode_s,
                seed=args.seed,
            )
        )
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"[GPU {args.worker_gpu} {idx}/{len(specs)}] {spec.benchmark}:{spec.suite_name} "
            f"[{spec.category}] T{spec.task_id} -> success={res.get('env_success')} "
            f"wall={res.get('total_wall_s', 0):.2f}s turns={res.get('total_turns', 0)} "
            f"status={res.get('finish_status')}",
            flush=True,
        )


def _run_coordinator(args: argparse.Namespace) -> int:
    output_dir = pathlib.Path(args.output_dir)
    ep_dir = output_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    if args.benchmark == "libero_plus":
        lp_repo = pathlib.Path(args.libero_plus_repo or os.getenv("LIBERO_PLUS_REPO") or os.getenv("LIBERO_REPO", ""))
        tc_path = pathlib.Path(
            args.classification_json
            or str(lp_repo / "libero" / "libero" / "benchmark" / "task_classification.json")
        )
        if not tc_path.exists():
            raise FileNotFoundError(f"LIBERO-Plus task_classification.json not found: {tc_path}")
        cats = (
            LIBERO_PLUS_CATEGORIES
            if args.categories.strip().lower() == "all"
            else [c.strip() for c in args.categories.split(",") if c.strip()]
        )
        name_maps = _resolve_libero_plus_name_maps(suites)
        specs = build_libero_plus_tasks(
            tc_path,
            suites=suites,
            categories=cats,
            per_category=args.per_category,
            seed=args.seed,
            suite_task_name_maps=name_maps,
        )
    else:
        pro_dir = pathlib.Path(args.libero_pro_dir or os.getenv("LIBERO_PRO_DATASET_DIR", ""))
        if not pro_dir.is_dir():
            raise FileNotFoundError(f"LIBERO-Pro dataset dir not found (set --libero-pro-dir or LIBERO_PRO_DATASET_DIR): {pro_dir}")
        perts = (
            LIBERO_PRO_PERTURBATIONS
            if args.perturbations.strip().lower() == "all"
            else [p.strip() for p in args.perturbations.split(",") if p.strip()]
        )
        specs = build_libero_pro_tasks(
            pro_dir,
            suites=suites,
            perturbations=perts,
            per_suite_pert=args.per_suite_pert,
            seed=args.seed,
        )

    if args.limit > 0:
        specs = specs[: int(args.limit)]
    if not specs:
        raise RuntimeError("No tasks matched the requested benchmark/suite/category filters.")

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        gpus = [0]

    print(
        f"[eval_libero_plus_pro] benchmark={args.benchmark} tasks={len(specs)} gpus={gpus} "
        f"model={args.model} loop_mode={args.loop_mode} output={output_dir}",
        flush=True,
    )

    if len(gpus) == 1 and not args.force_subprocesses:
        manifest_path = output_dir / "manifest_gpu0.json"
        manifest_path.write_text(json.dumps([asdict(s) for s in specs], indent=2), encoding="utf-8")
        args.worker_manifest = str(manifest_path)
        args.worker_gpu = gpus[0]
        args.vision_url = args.vision_url or f"http://127.0.0.1:{args.vision_base_port + gpus[0]}"
        _run_worker(args)
    else:
        shards: Dict[int, List[EvalTaskSpec]] = {g: [] for g in gpus}
        for i, spec in enumerate(specs):
            shards[gpus[i % len(gpus)]].append(spec)
        procs: List[Tuple[int, subprocess.Popen]] = []
        for g in gpus:
            shard = shards[g]
            if not shard:
                continue
            mpath = output_dir / f"manifest_gpu{g}.json"
            mpath.write_text(json.dumps([asdict(s) for s in shard], indent=2), encoding="utf-8")
            env_w = os.environ.copy()
            # MuJoCo Mesa llvmpipe EGL exposes device 0; GPU sharding routes to SAM-3 port (vision_base_port + g)
            env_w["CUDA_VISIBLE_DEVICES"] = "0"
            env_w["MUJOCO_EGL_DEVICE_ID"] = "0"
            env_w["SKYDIVE_VISION_URL"] = args.vision_url or f"http://127.0.0.1:{args.vision_base_port + g}"
            cmd = [
                sys.executable,
                str(pathlib.Path(__file__).resolve()),
                "--benchmark", args.benchmark,
                "--output-dir", str(output_dir),
                "--model", args.model,
                "--loop-mode", args.loop_mode,
                "--max-turns", str(args.max_turns),
                "--max-episode-s", str(args.max_episode_s),
                "--seed", str(args.seed),
                "--vision-base-port", str(args.vision_base_port),
                "--worker-manifest", str(mpath),
                "--worker-gpu", str(g),
            ]
            if args.vision_url:
                cmd += ["--vision-url", args.vision_url]
            if args.resume:
                cmd.append("--resume")
            procs.append((g, subprocess.Popen(cmd, env=env_w)))

        failures = []
        for g, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failures.append((g, rc))
        if failures:
            print(f"[eval_libero_plus_pro] WARNING: worker return codes: {failures}", flush=True)

    # Aggregate all episode JSONs matching specs
    rows: List[Dict[str, Any]] = []
    for spec in specs:
        f = ep_dir / f"{spec.episode_slug}.json"
        if f.exists():
            rows.append(json.loads(f.read_text(encoding="utf-8")))

    summary, md = aggregate_results(
        rows,
        benchmark=args.benchmark,
        model=args.model,
        loop_mode=args.loop_mode,
    )
    summary["scheduled_count"] = len(specs)
    summary["missing_count"] = max(0, len(specs) - len(rows))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 1 if len(rows) < len(specs) else 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Skydive-RUA Zero-Oracle LIBERO-Plus / LIBERO-Pro Evaluator")
    p.add_argument("--benchmark", choices=("libero_plus", "libero_pro"), required=True)
    p.add_argument("--suites", default=",".join(LIBERO_SUITES))
    p.add_argument("--categories", default="all", help="LIBERO-Plus categories (comma-separated or 'all')")
    p.add_argument("--per-category", type=int, default=4, help="Stratified tasks per LIBERO-Plus category (default: 4 -> 28 tasks)")
    p.add_argument("--perturbations", default="all", help="LIBERO-Pro perturbations: lan,object,swap,task or 'all'")
    p.add_argument("--per-suite-pert", type=int, default=2, help="Tasks per (suite, perturbation) in LIBERO-Pro (default: 2 -> 32 tasks; set 10 for all 160)")
    p.add_argument("--limit", type=int, default=0, help="Optional hard cap on total episodes (0 = no cap)")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--vision-base-port", type=int, default=18900)
    p.add_argument("--vision-url", default="")
    p.add_argument("--model", default="openai/gpt-6.2-astra")
    p.add_argument("--loop-mode", choices=("streaming_v4", "async_3clock"), default="streaming_v4")
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-episode-s", type=float, default=45.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="outputs/libero_plus")
    p.add_argument("--libero-plus-repo", default="")
    p.add_argument("--classification-json", default="")
    p.add_argument("--libero-pro-dir", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force-subprocesses", action="store_true")
    p.add_argument("--worker-manifest", default="")
    p.add_argument("--worker-gpu", type=int, default=0)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker_manifest:
        _run_worker(args)
        return
    raise SystemExit(_run_coordinator(args))


if __name__ == "__main__":
    main()

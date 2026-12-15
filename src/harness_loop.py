"""Skydive Asynchronous Main Loop: Gateway Preview -> Execute -> Verify + Watchdog + 75% Lookahead Prefetch.

Implements the full closed-loop embodied harness from harness.md §4 with configurable
ablation flags for controlled benchmarking, true concurrent async wall-clock overlap for
75% lookahead VLM prefetch, rich per-turn telemetry JSON, and optional real-time HUD recording.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hud_renderer import HUDRecorder, HUDState

# Defaults aligned with harness.md §4 and env-3d v2 fast reflex controller (overridable via HarnessConfig or env metadata)
DEFAULT_MAX_TURNS = 25
DEFAULT_Z_TABLE_SAFE = 0.015
DEFAULT_EMPTY_GRASP_WIDTH = 0.003
DEFAULT_TRACKING_ERR_MAX = 0.060


@dataclass
class HarnessConfig:
    """Configuration & ablation switches for run_episode()."""

    max_turns: int = DEFAULT_MAX_TURNS
    enable_preview: bool = True
    enable_watchdog: bool = True
    enable_escalation: bool = True
    enable_lookahead: bool = True
    enable_active_3d: bool = True
    max_phases_per_turn: int = 16

    # Safety & watchdog thresholds (synced with env calibration when available)
    z_table_safe: Optional[float] = None
    empty_grasp_width: Optional[float] = None
    tracking_err_max: float = DEFAULT_TRACKING_ERR_MAX

    # 75% Lookahead async prefetch trigger criteria (+ 15% early trigger on verified post-grasp lift)
    lookahead_min_steps: int = 40
    lookahead_min_dist_m: float = 0.15
    lookahead_trigger_frac: float = 0.75
    lookahead_lift_trigger_frac: float = 0.15

    # VLM settings (950 tokens prevents truncation on 10-16 phase multi-object Skydive-RUA macros)
    max_tokens: int = 950
    force_effort: Optional[str] = None  # optional override ("low" or "high")

    # Termination & HUD
    stop_on_env_success: bool = True
    hud_stride: int = 2
    hud_hold_key_frames: int = 10  # hold frames on major events (watchdog/disturbance/success) for crisp demo pacing
    verbose: bool = False


@dataclass
class TurnTelemetry:
    """Per-turn structured telemetry record."""

    turn: int
    reasoning_effort: str = "low"
    tool: str = ""
    subgoal_summary: str = ""
    num_phases_planned: int = 0

    perception_ms: float = 0.0
    preview_ms: float = 0.0
    vlm_wall_ms: float = 0.0
    vlm_ttft_ms: float = 0.0
    exec_wall_ms: float = 0.0

    lookahead_triggered: bool = False
    lookahead_used: bool = False
    lookahead_cancelled: bool = False
    lookahead_motion_tail_ms: float = 0.0
    lookahead_hidden_ms: float = 0.0
    visible_pause_ms: float = 0.0

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0

    receipt_status: str = ""
    completed_phases: List[str] = field(default_factory=list)
    aborted_phase: Optional[str] = None
    receipt_reason: str = ""
    sim_steps: int = 0
    task_success: bool = False
    belief: str = ""
    phases: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    """Complete episode outcome, aggregate latency metrics, and per-turn telemetry."""

    task_instruction: str
    env_success: bool
    strict_finish_success: bool
    finish_status: str
    finish_reason: str
    total_turns: int
    total_sim_steps: int
    total_wall_s: float

    avg_perception_ms: float
    avg_preview_ms: float
    avg_vlm_wall_ms: float
    avg_vlm_ttft_ms: float
    avg_lookahead_hidden_ms: float
    avg_visible_pause_ms: float
    total_lookahead_hidden_ms: float

    total_prompt_tokens: int
    total_cached_tokens: int
    prompt_cache_hit_ratio: float

    low_tier_turns: int
    high_tier_turns: int
    preview_rejections: int
    watchdog_empty_grasp_count: int
    watchdog_collision_count: int
    lookahead_triggers: int
    lookahead_hits: int
    lookahead_cancels: int

    minimal_tier_turns: int = 0
    perception_mode: str = "visual_rgbd"
    sim_oracle_allowed: bool = False
    config: Dict[str, Any] = field(default_factory=dict)
    turns: List[Dict[str, Any]] = field(default_factory=list)
    hud_info: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class _PrefetchHandle:
    task: asyncio.Task[Any]
    dispatch_ts: float
    motion_end_ts: float
    perception_ms: float
    effort: str
    trigger_turn: int
    trigger_phase: str


def default_select_reasoning_effort(
    turn: int,
    consecutive_failures: int,
    receipt: Dict[str, Any],
) -> str:
    """Default Dual-Tier routing rule matching harness.md §4."""
    if consecutive_failures >= 2:
        return "high"
    if receipt.get("status") in {"EARLY_STOP_COLLISION", "EARLY_STOP_ALIGNMENT"}:
        return "high"
    return "low"


def _get_robot_tcp(obs: Any, env: Any) -> List[float]:
    if isinstance(obs, dict):
        for key in ("robot_tcp", "tcp_pose", "eef_pose"):
            if key in obs and obs[key] is not None:
                return [float(x) for x in obs[key]]
    if hasattr(env, "get_tcp_pose"):
        return [float(x) for x in env.get_tcp_pose()]
    if hasattr(env, "tcp_pose"):
        return [float(x) for x in env.tcp_pose]
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _get_gripper_width(obs: Any, env: Any) -> float:
    if hasattr(env, "get_gripper_width"):
        try:
            return float(env.get_gripper_width())
        except Exception:
            pass
    if isinstance(obs, dict):
        for key in ("gripper_width_m", "gripper_width"):
            if key in obs and obs[key] is not None:
                return float(obs[key])
    return 0.08


def _check_env_success(env: Any) -> bool:
    if hasattr(env, "check_success"):
        try:
            return bool(env.check_success())
        except Exception:
            return False
    return False


def _get_planning_obs(env: Any, *, render_wrist: bool = True) -> Any:
    """Fetch RGB-D observation for planning, optionally skipping unused wrist render (-100ms on Turn 1)."""
    fn = env.get_observation
    try:
        sig = inspect.signature(fn)
        if "render_wrist" in sig.parameters:
            return fn(render_wrist=render_wrist)
    except Exception:
        pass
    return fn()


def _get_fast_hud_obs(env: Any) -> Any:
    """Fetch RGB observation for HUD frames without unnecessary depth rendering."""
    fn = env.get_observation
    try:
        sig = inspect.signature(fn)
        if "render_depth" in sig.parameters:
            return fn(render_depth=False)
    except Exception:
        pass
    return fn()


def _render_hud_views(obs: Any, perception: Any = None, annotated_imgs: Any = None) -> Tuple[Any, Any]:
    """Return (agentview_with_som_and_sam3, wrist) for crisp live HUD rendering."""
    ag_img, wr_img = _extract_camera_views(obs, annotated_imgs)
    if (
        annotated_imgs is None
        and ag_img is not None
        and isinstance(ag_img, np.ndarray)
        and perception is not None
        and getattr(perception, "last_scene_3d", None)
    ):
        try:
            if hasattr(perception, "_render_som_and_contours"):
                ag_img = perception._render_som_and_contours(
                    ag_img,
                    perception.last_scene_3d,
                    getattr(perception, "last_masks", None) or [],
                )
            elif hasattr(perception, "_render_som_overlay"):
                ag_img = perception._render_som_overlay(ag_img, perception.last_scene_3d)
        except Exception:
            pass
    return ag_img, wr_img


def _extract_camera_views(obs: Any, annotated_imgs: Any = None) -> Tuple[Any, Any]:
    """Extract (agentview, wrist) visual frames for HUD display, preferring SoM-annotated third_person."""
    agent_img = None
    wrist_img = None

    if isinstance(annotated_imgs, dict):
        for k in ("third_person_rgb", "agentview_rgb", "third_person", "agentview"):
            if k in annotated_imgs and annotated_imgs[k] is not None:
                agent_img = annotated_imgs[k]
                break
        for k in ("wrist_rgb", "eye_in_hand_rgb", "wrist", "robot0_eye_in_hand"):
            if k in annotated_imgs and annotated_imgs[k] is not None:
                wrist_img = annotated_imgs[k]
                break

    if isinstance(obs, dict):
        if agent_img is None:
            for k in ("agentview_rgb", "agentview_image", "third_person_rgb", "third_person", "agentview"):
                if k in obs and obs[k] is not None:
                    agent_img = obs[k]
                    break
        if wrist_img is None:
            for k in ("wrist_rgb", "robot0_eye_in_hand_image", "eye_in_hand_rgb", "wrist", "robot0_eye_in_hand"):
                if k in obs and obs[k] is not None:
                    wrist_img = obs[k]
                    break

    return agent_img, wrist_img


def _strip_som_for_ablation(obs: Any, annotated_imgs: Any) -> Dict[str, Any]:
    """When enable_active_3d=False, build clean non-SoM images dict for VLM ablation."""
    import io
    from PIL import Image

    def _encode_jpeg(img: Any, size: Tuple[int, int]) -> bytes:
        if isinstance(img, (bytes, bytearray)):
            return bytes(img)
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.0 else np.clip(arr, 0, 255).astype(np.uint8)
        pil = Image.fromarray(arr[:, :, :3], mode="RGB")
        if pil.size != size:
            pil = pil.resize(size, Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    if isinstance(obs, dict):
        raw_tp = None
        raw_wr = None
        for k in ("agentview_rgb", "agentview_image", "third_person_rgb", "third_person"):
            if k in obs and obs[k] is not None:
                raw_tp = obs[k]
                break
        for k in ("wrist_rgb", "robot0_eye_in_hand_image", "eye_in_hand_rgb", "wrist"):
            if k in obs and obs[k] is not None:
                raw_wr = obs[k]
                break
        if raw_tp is not None and raw_wr is not None:
            return {
                "third_person": _encode_jpeg(raw_tp, (640, 480)),
                "wrist": _encode_jpeg(raw_wr, (512, 512)),
            }
    return annotated_imgs


def _extract_affordance_vectors(scene_3d: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract pure-visual 3D affordance vectors (e.g. RGB-D drawer pull_axis) for Canopy HUD."""
    vecs: List[Dict[str, Any]] = []
    for obj in scene_3d:
        if not isinstance(obj, dict):
            continue
        hp = obj.get("handle_point")
        pa = obj.get("pull_axis")
        if hp is not None and pa is not None and len(hp) >= 3 and len(pa) >= 3:
            vecs.append({
                "origin_3d": [float(hp[0]), float(hp[1]), float(hp[2])],
                "dir_3d": [float(pa[0]), float(pa[1]), float(pa[2])],
                "label": f"PULL AXIS #{obj.get('id', '')}".strip(),
                "color": (34, 211, 238),
                "length_m": 0.14,
            })
    return vecs


def _run_perception(
    perception: Any,
    obs: Any,
    enable_active_3d: bool,
    task_instruction: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Any, float]:
    """Run local 3D perception & SoM rendering, returning (scene_3d, images, elapsed_ms)."""
    t0 = time.perf_counter()
    fn = perception.extract_3d_and_som
    kwargs: Dict[str, Any] = {}
    if task_instruction is not None:
        try:
            sig = inspect.signature(fn)
            if "task_instruction" in sig.parameters:
                kwargs["task_instruction"] = task_instruction
        except Exception:
            pass

    if enable_active_3d:
        res = fn(obs, **kwargs)
        scene_3d, imgs = res[0], res[1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return list(scene_3d), imgs, elapsed_ms

    # Baseline ablation without active 3D scene table / SoM overlay
    res = fn(obs, **kwargs)
    _, imgs = res[0], res[1]
    clean_imgs = _strip_som_for_ablation(obs, imgs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return [], clean_imgs, elapsed_ms


def _run_gateway_preview(
    env: Any,
    phases: List[Dict[str, Any]],
    z_min: float,
    max_phases: int = 8,
) -> Tuple[Optional[str], float]:
    """Invoke env.gateway_preview and normalize return convention to (err_str_or_none, elapsed_ms)."""
    t0 = time.perf_counter()
    sig = inspect.signature(env.gateway_preview)
    kwargs: Dict[str, Any] = {}
    if "z_min" in sig.parameters:
        kwargs["z_min"] = z_min
    if "max_phases" in sig.parameters:
        kwargs["max_phases"] = max_phases
    res = env.gateway_preview(phases, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if res is None or res is True or res == "":
        return None, elapsed_ms
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool):
        ok, msg = res
        return (None if ok else (str(msg) or "PREVIEW_REJECTED")), elapsed_ms
    if isinstance(res, dict):
        if res.get("ok", False):
            return None, elapsed_ms
        return str(res.get("reason") or res.get("error") or res), elapsed_ms
    return str(res), elapsed_ms


async def _invoke_vlm(
    vlm_client: Any,
    *,
    system_prompt: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    belief: str,
    receipt: Dict[str, Any],
    scene_3d: List[Dict[str, Any]],
    robot_tcp: Sequence[float],
    gripper_width_m: float,
    step: int,
    task_instruction: str,
    images: Any,
    reasoning_effort: str,
    max_tokens: int,
    prev_key_image: Any = None,
    turn: int = 0,
) -> Any:
    """Call vlm_client.call_with_cache while adapting gracefully to optional keyword args."""
    candidate_kwargs: Dict[str, Any] = {
        "system_prompt": system_prompt,
        "tools": tools,
        "belief": belief,
        "receipt": receipt,
        "scene_3d": scene_3d,
        "robot_tcp": list(robot_tcp),
        "gripper_width_m": float(gripper_width_m),
        "step": int(step),
        "turn": int(turn),
        "task_instruction": task_instruction,
        "images": images,
        "reasoning_effort": reasoning_effort,
        "max_tokens": int(max_tokens),
        "prev_key_image": prev_key_image,
    }

    fn = vlm_client.call_with_cache
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        filtered = {k: v for k, v in candidate_kwargs.items() if v is not None or k in ("prev_key_image",)}
    else:
        filtered = {}
        for k, v in candidate_kwargs.items():
            if k in sig.parameters:
                if v is None and sig.parameters[k].default is not inspect.Parameter.empty:
                    continue
                filtered[k] = v

    res = fn(**filtered)
    if inspect.isawaitable(res):
        return await res
    return res


def _get_step_attr(state: Any, name: str, default: Any) -> Any:
    if isinstance(state, dict):
        return state.get(name, default)
    return getattr(state, name, default)


def _interpolate_phase(env: Any, phase: Dict[str, Any]) -> List[Any]:
    fn = env.interpolate_40hz
    sig = inspect.signature(fn)
    kwargs: Dict[str, Any] = {}
    if "speed" in sig.parameters:
        kwargs["speed"] = phase.get("speed", "normal")
    if "gripper" in sig.parameters and "gripper" in phase:
        kwargs["gripper"] = float(phase["gripper"])
    traj = fn(phase["tcp_pose"], **kwargs)
    return list(traj)


async def execute_with_watchdog_and_prefetch(
    *,
    env: Any,
    phases: List[Dict[str, Any]],
    perception: Any,
    vlm_client: Any,
    belief: str,
    task_instruction: str,
    turn: int,
    step_counter: List[int],
    config: HarnessConfig,
    system_prompt: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    select_effort_fn: Optional[Callable[[int, int, Dict[str, Any]], str]],
    hud: Optional[HUDRecorder],
    hud_state: HUDState,
    ep_start_ts: float,
    step_hook: Optional[Callable[..., Any]] = None,
    events: Optional[List[Dict[str, Any]]] = None,
    hud_overhead_ref: Optional[List[float]] = None,
) -> Tuple[Dict[str, Any], Optional[_PrefetchHandle], int]:
    """Execute 1..4 sequential phases with 40Hz servoing, Watchdog early-stop, and 75% lookahead prefetch.

    Crucially yields to the asyncio event loop (`await asyncio.sleep(...)`) once prefetch is
    dispatched so the async HTTP request overlaps concurrently with MuJoCo simulation steps!
    """
    completed: List[str] = []
    prefetch_handle: Optional[_PrefetchHandle] = None
    turn_sim_steps = 0

    project_fn = getattr(env, "project_3d_to_agentview", None)
    empty_grasp_w = (
        config.empty_grasp_width
        if config.empty_grasp_width is not None
        else float(getattr(env, "empty_grasp_width", DEFAULT_EMPTY_GRASP_WIDTH))
    )

    for idx, phase in enumerate(phases):
        pname = str(phase.get("name", "move"))
        start_tcp = _get_robot_tcp(None, env)
        target_pose = phase["tcp_pose"]
        move_dist_m = float(np.linalg.norm(np.asarray(target_pose[:3]) - np.asarray(start_tcp[:3])))

        traj = _interpolate_phase(env, phase)
        n_steps = len(traj)
        is_last_phase = idx == len(phases) - 1

        # Decide whether this final phase qualifies for async Lookahead prefetch:
        # - Never waste a speculative call on a terminal `release` phase of a single-stage macro.
        # - Post-grasp `lift` (after grasp watchdog passed!): trigger early (15%) to hide ~1.0-1.5s!
        # - Post-release `lift`: trigger early (15%) with a neutral scene-inspection prompt
        #   (100% real-robot valid — never reads simulator ground-truth success to gate control!).
        # - Long final `move`/`approach`/other phase (>15cm or >=40 steps): trigger at 75%!
        pname_l = pname.lower()
        prev_name_l = str(phases[idx - 1].get("name", "")).lower() if idx > 0 else ""
        prev_was_verified_grasp = idx > 0 and prev_name_l == "grasp" and "grasp" in completed
        prev_was_release = idx > 0 and prev_name_l == "release" and "release" in completed
        is_post_grasp_lift = is_last_phase and pname_l == "lift" and prev_was_verified_grasp
        is_post_release_lift = is_last_phase and pname_l == "lift" and prev_was_release
        should_prefetch = (
            config.enable_lookahead
            and is_last_phase
            and pname_l != "release"
            and n_steps >= 8
            and (
                is_post_grasp_lift
                or is_post_release_lift
                or n_steps >= config.lookahead_min_steps
                or move_dist_m >= config.lookahead_min_dist_m
            )
        )
        eff_trigger_frac = (
            0.0
            if is_post_release_lift
            else (config.lookahead_lift_trigger_frac if is_post_grasp_lift else config.lookahead_trigger_frac)
        )
        trigger_step = (
            0
            if is_post_release_lift
            else max(1, min(n_steps - 2, int(n_steps * eff_trigger_frac)))
        )

        hud_state.active_phase_idx = idx
        hud_state.active_phase_progress = 0.0
        hud_state.aborted_phase = None
        if not hud_state.lookahead_active:
            hud_state.gateway_status = f"EXECUTING · PHASE {idx + 1}/{len(phases)} ({pname})"
            hud_state.gateway_detail = f"dist={move_dist_m*100:.1f}cm, steps={n_steps}, speed={phase.get('speed', 'normal')}"
            hud_state.gateway_level = "info"

        fast_ctrl = getattr(env, "fast_ctrl", None)
        conv_tracker = (
            fast_ctrl.create_convergence_tracker(phase)
            if (fast_ctrl is not None and hasattr(fast_ctrl, "create_convergence_tracker"))
            else None
        )
        consec_stall_ticks = 0
        prev_tcp_pos: Optional[np.ndarray] = None
        for step_i, target in enumerate(traj):
            # Optional user/demo hook (e.g. disturbance injection right before grasp!)
            if step_hook is not None:
                hook_res = step_hook(
                    turn=turn,
                    phase_idx=idx,
                    phase=phase,
                    step_i=step_i,
                    n_steps=n_steps,
                    env=env,
                    hud=hud,
                    hud_state=hud_state,
                )
                if inspect.isawaitable(hook_res):
                    await hook_res

            state = env.step_controller(target, float(phase.get("gripper", 1.0)))
            step_counter[0] += 1
            turn_sim_steps += 1

            pos_error = float(_get_step_attr(state, "pos_error", 0.0))
            force_exceeded = bool(_get_step_attr(state, "force_exceeded", False))
            cur_tcp = _get_step_attr(state, "tcp_pose", None)
            if cur_tcp is None:
                cur_tcp = _get_robot_tcp(None, env)
            cur_gw = float(_get_step_attr(state, "gripper_width_m", _get_gripper_width(None, env)))

            # Distinguish real physical stall (|delta_tcp| < 2.5mm while pos_error > tracking_err_max)
            # from smooth free-space fast-transit tracking lag!
            cur_tcp_xyz = np.asarray(cur_tcp[:3], dtype=np.float64)
            step_disp = float(np.linalg.norm(cur_tcp_xyz - prev_tcp_pos)) if prev_tcp_pos is not None else 1.0
            prev_tcp_pos = cur_tcp_xyz
            if pos_error > config.tracking_err_max and step_disp < 0.0025:
                consec_stall_ticks += 1
            else:
                consec_stall_ticks = 0

            # Update HUD periodically or on key steps (exclude offline video render time from policy stopwatch)
            if hud is not None and (
                step_i == 0
                or step_i == n_steps - 1
                or (step_i % max(1, config.hud_stride) == 0)
            ):
                _h0 = time.perf_counter()
                obs_hud = _get_fast_hud_obs(env)
                ag_img, wr_img = _render_hud_views(obs_hud, perception=perception)
                hud_state.sim_step = step_counter[0]
                _ov = hud_overhead_ref[0] if hud_overhead_ref is not None else 0.0
                hud_state.elapsed_wall_s = max(0.0, _h0 - ep_start_ts - _ov)
                hud_state.active_phase_progress = (step_i + 1) / max(n_steps, 1)
                hud_state.robot_tcp = list(cur_tcp)
                hud_state.gripper_width_m = cur_gw
                hud_state.pos_error_m = pos_error
                hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn)
                if hud_overhead_ref is not None:
                    hud_overhead_ref[0] += time.perf_counter() - _h0

            # 1) Hardware-level Watchdog Early-Stop:
            #    - Instant 1-tick abort on severe force spike (`force_exceeded=True`)
            #    - 5-tick physical stall abort (`pos_error > tracking_err_max` AND `step_disp < 2.5mm`)
            tracking_abort = consec_stall_ticks >= 5
            if config.enable_watchdog and (force_exceeded or tracking_abort):
                reason = f"pos_err={pos_error:.3f}m, stall_ticks={consec_stall_ticks}, force_spike={force_exceeded}"
                hud_state.aborted_phase = pname
                hud_state.gateway_status = "WATCHDOG: EARLY_STOP_COLLISION"
                hud_state.gateway_detail = reason
                hud_state.gateway_level = "alert"
                hud_state.watchdog_saves += 1
                hud_state.episode_status = "RECOVERY"
                if hud is not None:
                    _h0 = time.perf_counter()
                    obs_hud = _get_fast_hud_obs(env)
                    ag_img, wr_img = _render_hud_views(obs_hud, perception=perception)
                    hud_state.alert_banner = f"WATCHDOG EARLY_STOP_COLLISION ({pname})"
                    hud_state.alert_banner_level = "alert"
                    hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=config.hud_hold_key_frames)
                    hud_state.alert_banner = ""
                    if hud_overhead_ref is not None:
                        hud_overhead_ref[0] += time.perf_counter() - _h0
                if events is not None:
                    events.append({
                        "event": "EARLY_STOP_COLLISION",
                        "turn": turn,
                        "phase": pname,
                        "step": step_counter[0],
                        "wall_s": round(time.perf_counter() - ep_start_ts, 4),
                        "reason": reason,
                    })
                return (
                    {
                        "status": "EARLY_STOP_COLLISION",
                        "completed_phases": completed,
                        "aborted_phase": pname,
                        "reason": reason,
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

            # 2) Async Lookahead Prefetch (15% on post-grasp/post-release lift; 75% on long final moves)
            if should_prefetch and step_i == trigger_step and prefetch_handle is None:
                obs_mid = env.get_observation()
                scene_3d_mid, imgs_mid, perc_ms_mid = _run_perception(
                    perception,
                    obs_mid,
                    enable_active_3d=config.enable_active_3d,
                    task_instruction=task_instruction,
                )
                mid_tcp = _get_robot_tcp(obs_mid, env)
                mid_gw = _get_gripper_width(obs_mid, env)
                prefetch_receipt: Dict[str, Any] = {
                    "status": "IN_FLIGHT_PREFETCH",
                    "completed_phases": list(completed),
                    "in_flight_phase": pname,
                    "target_tcp": list(target_pose),
                }
                if is_post_grasp_lift:
                    prefetch_receipt["note"] = (
                        "Grasp verified; lifting object to target_tcp. Plan next transport & placement from target_tcp."
                    )
                elif is_post_release_lift:
                    prefetch_receipt["note"] = (
                        "Object released; lifting clear to target_tcp. Inspect scene: call finish_task if all task goals are satisfied, otherwise plan the next subgoal from target_tcp."
                    )
                if config.force_effort in ("minimal", "none", "low", "high"):
                    prefetch_effort = config.force_effort
                elif select_effort_fn is not None:
                    prefetch_effort = select_effort_fn(turn, 0, prefetch_receipt)
                else:
                    prefetch_effort = "low"
                dispatch_ts = time.perf_counter()
                prefetch_task = asyncio.create_task(
                    _invoke_vlm(
                        vlm_client,
                        system_prompt=system_prompt,
                        tools=tools,
                        belief=belief,
                        receipt=prefetch_receipt,
                        scene_3d=scene_3d_mid,
                        robot_tcp=mid_tcp,
                        gripper_width_m=mid_gw,
                        step=step_counter[0],
                        turn=turn,
                        task_instruction=task_instruction,
                        images=imgs_mid,
                        reasoning_effort=prefetch_effort,
                        max_tokens=config.max_tokens,
                    )
                )
                prefetch_handle = _PrefetchHandle(
                    task=prefetch_task,
                    dispatch_ts=dispatch_ts,
                    motion_end_ts=dispatch_ts,
                    perception_ms=perc_ms_mid,
                    effort=prefetch_effort,
                    trigger_turn=turn,
                    trigger_phase=pname,
                )
                hud_state.lookahead_active = True
                pct_lbl = int(round(eff_trigger_frac * 100))
                hud_state.gateway_status = f"LOOKAHEAD PREFETCH ACTIVE ({pct_lbl}% {pname.upper()})"
                hud_state.gateway_detail = f"Async Astra-{prefetch_effort} overlapping final {n_steps - step_i} steps"
                hud_state.gateway_level = "prefetch"
                if events is not None:
                    events.append({
                        "event": "LOOKAHEAD_DISPATCH",
                        "turn": turn,
                        "phase": pname,
                        "step_i": step_i,
                        "n_steps": n_steps,
                        "move_dist_m": round(move_dist_m, 4),
                        "wall_s": round(dispatch_ts - ep_start_ts, 4),
                    })
                # Yield immediately so the async HTTP request starts sending right now!
                await asyncio.sleep(0.002)

            # While prefetch is in-flight, yield every step so socket/executor I/O overlaps MuJoCo!
            if prefetch_handle is not None:
                await asyncio.sleep(0)

            # Fast completion exit during terminal placement/articulation steps (saves dwell wall-time)
            if (
                config.stop_on_env_success
                and pname_l in ("release", "descend", "push", "align", "lift", "move")
                and (step_i % 2 == 1 or step_i == n_steps - 1)
                and _check_env_success(env)
            ):
                completed.append(pname)
                hud_state.completed_phases = list(completed)
                hud_state.active_phase_idx = idx + 1
                if prefetch_handle is not None:
                    prefetch_handle.motion_end_ts = time.perf_counter()
                return (
                    {
                        "status": "OK",
                        "completed_phases": completed,
                        "env_success": True,
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

            # FastReflexController closed-loop convergence early-exit (pure robot proprioception FK)
            if (
                conv_tracker is not None
                and (not should_prefetch or prefetch_handle is not None)
                and hasattr(env, "_get_tcp_pos_and_mat")
            ):
                try:
                    p_now, R_now = env._get_tcp_pos_and_mat()
                    if conv_tracker.check_converged(p_now, R_now, cur_gw, step_i):
                        break
                except Exception:
                    pass

        # End-of-phase hard verification: Empty-Grasp / Slip Watchdog!
        cur_gw = _get_gripper_width(None, env)
        if config.enable_watchdog and bool(phase.get("expect_holding", False)) and cur_gw < empty_grasp_w:
            aborted_name = (
                str(phases[idx + 1].get("name", "lift"))
                if (pname == "grasp" and idx + 1 < len(phases))
                else pname
            )
            if pname == "grasp":
                completed.append(pname)
            reason = (
                f"expect_holding=true but gripper closed to {cur_gw:.4f}m "
                f"(< {empty_grasp_w:.4f}m threshold)"
            )
            hud_state.completed_phases = list(completed)
            hud_state.aborted_phase = aborted_name
            hud_state.gripper_width_m = cur_gw
            hud_state.gateway_status = "PARACHUTE WATCHDOG: EARLY_STOP_EMPTY_GRASP"
            hud_state.gateway_detail = f"Aborted '{aborted_name}' ({cur_gw*1000:.1f}mm < {empty_grasp_w*1000:.1f}mm)"
            hud_state.gateway_level = "alert"
            hud_state.watchdog_saves += 1
            hud_state.episode_status = "RECOVERY"
            if hud is not None:
                _h0 = time.perf_counter()
                obs_hud = _get_fast_hud_obs(env)
                ag_img, wr_img = _render_hud_views(obs_hud, perception=perception)
                hud_state.alert_banner = f"PARACHUTE WATCHDOG: EARLY_STOP_EMPTY_GRASP -> ABORTED '{aborted_name.upper()}'"
                hud_state.alert_banner_level = "alert"
                hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=config.hud_hold_key_frames)
                hud.save_snapshot(f"watchdog_empty_grasp_t{turn:02d}")
                hud_state.alert_banner = ""
                if hud_overhead_ref is not None:
                    hud_overhead_ref[0] += time.perf_counter() - _h0
            if events is not None:
                events.append({
                    "event": "EARLY_STOP_EMPTY_GRASP",
                    "turn": turn,
                    "phase": pname,
                    "aborted_phase": aborted_name,
                    "gripper_width_m": round(cur_gw, 5),
                    "threshold_m": empty_grasp_w,
                    "step": step_counter[0],
                    "wall_s": round(time.perf_counter() - ep_start_ts, 4),
                })
            return (
                {
                    "status": "EARLY_STOP_EMPTY_GRASP",
                    "completed_phases": completed,
                    "aborted_phase": aborted_name,
                    "reason": reason,
                },
                prefetch_handle,
                turn_sim_steps,
            )

        completed.append(pname)
        hud_state.completed_phases = list(completed)

        # Early exit on task completion right at phase boundary!
        if config.stop_on_env_success and _check_env_success(env):
            if prefetch_handle is not None:
                prefetch_handle.motion_end_ts = time.perf_counter()
            return (
                {
                    "status": "OK",
                    "completed_phases": completed,
                    "env_success": True,
                },
                prefetch_handle,
                turn_sim_steps,
            )

    if prefetch_handle is not None:
        prefetch_handle.motion_end_ts = time.perf_counter()

    return (
        {
            "status": "OK",
            "completed_phases": completed,
        },
        prefetch_handle,
        turn_sim_steps,
    )


async def run_episode(
    task_instruction: str,
    env: Any,
    perception: Any,
    vlm_client: Any,
    *,
    config: Optional[HarnessConfig] = None,
    system_prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    select_effort_fn: Optional[Callable[[int, int, Dict[str, Any]], str]] = None,
    hud: Optional[HUDRecorder] = None,
    step_hook: Optional[Callable[..., Any]] = None,
) -> EpisodeResult:
    """Run one complete Skydive closed-loop episode and return rich EpisodeResult telemetry."""
    cfg = config or HarnessConfig()
    effort_selector = select_effort_fn or default_select_reasoning_effort

    z_min = (
        cfg.z_table_safe
        if cfg.z_table_safe is not None
        else float(getattr(env, "z_table_safe", DEFAULT_Z_TABLE_SAFE))
    )
    empty_grasp_w = (
        cfg.empty_grasp_width
        if cfg.empty_grasp_width is not None
        else float(getattr(env, "empty_grasp_width", DEFAULT_EMPTY_GRASP_WIDTH))
    )
    project_fn = getattr(env, "project_3d_to_agentview", None)

    belief = f"Task: {task_instruction}. No steps completed yet."
    consecutive_failures = 0
    last_receipt: Dict[str, Any] = {"status": "INIT"}
    prefetched: Optional[_PrefetchHandle] = None
    prev_key_image: Any = None

    step_counter = [0]
    hud_overhead_ref = [0.0]
    ep_start_ts = time.perf_counter()
    turn_records: List[TurnTelemetry] = []
    events: List[Dict[str, Any]] = []

    preview_rejections = 0
    watchdog_empty_grasp_count = 0
    watchdog_collision_count = 0
    lookahead_triggers = 0
    lookahead_hits = 0
    lookahead_cancels = 0
    minimal_tier_turns = 0
    low_tier_turns = 0
    high_tier_turns = 0

    sim_oracle_allowed = bool(getattr(env, "allow_sim_oracle", False))
    perception_mode = str(
        getattr(perception, "perception_mode", "oracle" if sim_oracle_allowed else "visual_rgbd")
    )

    env_success = _check_env_success(env)
    strict_finish_success = False
    finish_status = "max_turns_reached"
    finish_reason = "Reached max_turns without finish_task or env_success."

    hud_state = HUDState(
        task_instruction=task_instruction,
        perception_mode=perception_mode,
        sim_oracle_allowed=sim_oracle_allowed,
        empty_grasp_threshold_m=empty_grasp_w,
        belief=belief,
    )

    try:
        for turn in range(cfg.max_turns):
            hud_state.turn = turn + 1
            hud_state.sim_step = step_counter[0]
            hud_state.elapsed_wall_s = max(0.0, time.perf_counter() - ep_start_ts - hud_overhead_ref[0])
            hud_state.consecutive_failures = consecutive_failures
            hud_state.last_receipt_status = str(last_receipt.get("status", "INIT"))
            hud_state.last_receipt_reason = str(last_receipt.get("reason", ""))

            # Check if task already succeeded before spending another VLM call
            if cfg.stop_on_env_success and _check_env_success(env):
                env_success = True
                finish_status = "env_success"
                finish_reason = "LIBERO env.check_success() returned True."
                break

            t_rec = TurnTelemetry(turn=turn + 1)
            annotated_imgs_for_hud: Any = None
            obs_cur: Any = None

            # --------------------------------------------------------------
            # 1. Obtain VLM Plan (either zero-wait Lookahead Prefetch or synchronous)
            # --------------------------------------------------------------
            if prefetched is not None:
                await_start_ts = time.perf_counter()
                motion_tail_ms = max(0.0, (await_start_ts - prefetched.dispatch_ts) * 1000.0)
                plan = await prefetched.task
                await_wait_ms = (time.perf_counter() - await_start_ts) * 1000.0

                vlm_wall_ms = float(getattr(plan, "latency_ms", 0.0) or ((time.perf_counter() - prefetched.dispatch_ts) * 1000.0))
                vlm_ttft_ms = float(getattr(plan, "ttft_ms", 0.0) or 0.0)
                hidden_ms = max(0.0, vlm_wall_ms - await_wait_ms)

                effort = str(getattr(plan, "effort", prefetched.effort) or prefetched.effort)
                t_rec.perception_ms = round(prefetched.perception_ms, 2)
                t_rec.vlm_wall_ms = round(vlm_wall_ms, 2)
                t_rec.vlm_ttft_ms = round(vlm_ttft_ms, 2)
                t_rec.lookahead_used = True
                t_rec.lookahead_motion_tail_ms = round(motion_tail_ms, 2)
                t_rec.lookahead_hidden_ms = round(hidden_ms, 2)
                base_pause_ms = await_wait_ms

                lookahead_hits += 1
                hud_state.lookahead_hits = lookahead_hits
                hud_state.lookahead_active = False
                hud_state.lookahead_used = True
                hud_state.gateway_status = f"PREFETCH HIT · SAVED {hidden_ms:.0f}ms"
                hud_state.gateway_detail = f"VLM {vlm_wall_ms:.0f}ms total -> {await_wait_ms:.0f}ms visible wait"
                hud_state.gateway_level = "prefetch"

                events.append({
                    "event": "LOOKAHEAD_HIT",
                    "turn": turn + 1,
                    "vlm_wall_ms": round(vlm_wall_ms, 2),
                    "motion_tail_ms": round(motion_tail_ms, 2),
                    "await_wait_ms": round(await_wait_ms, 2),
                    "lookahead_hidden_ms": round(hidden_ms, 2),
                })
                prefetched = None
                obs_cur = env.get_observation()
            else:
                want_wrist = (turn > 0) or (hud is not None) or (last_receipt.get("status", "INIT") != "INIT")
                obs_cur = _get_planning_obs(env, render_wrist=want_wrist)
                scene_3d, annotated_imgs, perc_ms = _run_perception(
                    perception,
                    obs_cur,
                    enable_active_3d=cfg.enable_active_3d,
                    task_instruction=task_instruction,
                )
                annotated_imgs_for_hud = annotated_imgs
                hud_state.sam_masks = (
                    None
                    if hasattr(perception, "_render_som_and_contours")
                    else (getattr(perception, "last_masks", None) or getattr(perception, "last_sam_masks", None))
                )
                hud_state.affordance_vectors = _extract_affordance_vectors(scene_3d)

                if cfg.force_effort in ("minimal", "none", "low", "high"):
                    effort = cfg.force_effort
                elif cfg.enable_escalation:
                    effort = effort_selector(turn, consecutive_failures, last_receipt)
                else:
                    effort = effort_selector(turn, 0, {"status": "INIT"})

                hud_state.reasoning_effort = effort
                hud_state.perception_ms = perc_ms
                hud_state.lookahead_used = False

                vlm_t0 = time.perf_counter()
                plan = await _invoke_vlm(
                    vlm_client,
                    system_prompt=system_prompt,
                    tools=tools,
                    belief=belief,
                    receipt=last_receipt,
                    scene_3d=scene_3d,
                    robot_tcp=_get_robot_tcp(obs_cur, env),
                    gripper_width_m=_get_gripper_width(obs_cur, env),
                    step=step_counter[0],
                    turn=turn,
                    task_instruction=task_instruction,
                    images=annotated_imgs,
                    reasoning_effort=effort,
                    max_tokens=cfg.max_tokens,
                    prev_key_image=prev_key_image,
                )
                measured_vlm_ms = (time.perf_counter() - vlm_t0) * 1000.0
                vlm_wall_ms = float(getattr(plan, "latency_ms", 0.0) or measured_vlm_ms)
                vlm_ttft_ms = float(getattr(plan, "ttft_ms", 0.0) or 0.0)

                t_rec.perception_ms = round(perc_ms, 2)
                t_rec.vlm_wall_ms = round(vlm_wall_ms, 2)
                t_rec.vlm_ttft_ms = round(vlm_ttft_ms, 2)
                t_rec.lookahead_hidden_ms = 0.0
                base_pause_ms = perc_ms + vlm_wall_ms

                # Keep most recent third_person keyframe if client supports 1-frame visual delta
                if isinstance(annotated_imgs, dict) and "third_person" in annotated_imgs:
                    prev_key_image = annotated_imgs["third_person"]

            # Populate VLM usage & routing stats
            t_rec.reasoning_effort = effort
            if effort == "high":
                high_tier_turns += 1
            elif effort in ("minimal", "none"):
                minimal_tier_turns += 1
            else:
                low_tier_turns += 1

            t_rec.prompt_tokens = int(getattr(plan, "prompt_tokens", 0) or 0)
            t_rec.cached_tokens = int(getattr(plan, "cached_tokens", 0) or 0)
            t_rec.completion_tokens = int(getattr(plan, "completion_tokens", 0) or 0)
            t_rec.tool = str(getattr(plan, "tool", "") or "")

            hud_state.reasoning_effort = effort
            hud_state.perception_ms = t_rec.perception_ms
            hud_state.vlm_wall_ms = t_rec.vlm_wall_ms
            hud_state.vlm_ttft_ms = t_rec.vlm_ttft_ms
            hud_state.lookahead_hidden_ms = t_rec.lookahead_hidden_ms
            hud_state.prompt_tokens = t_rec.prompt_tokens
            hud_state.cached_tokens = t_rec.cached_tokens

            parse_ok = bool(getattr(plan, "parse_ok", True))
            plan_args = getattr(plan, "args", None) or {}

            if not parse_ok or not t_rec.tool:
                consecutive_failures += 1
                last_receipt = {
                    "status": "PARSE_ERROR",
                    "reason": str(plan_args.get("error", "Model returned invalid or empty tool call.")),
                }
                t_rec.visible_pause_ms = round(base_pause_ms, 2)
                t_rec.receipt_status = "PARSE_ERROR"
                t_rec.receipt_reason = last_receipt["reason"]
                turn_records.append(t_rec)
                continue

            # --------------------------------------------------------------
            # 2. Handle finish_task and query_3d_point tools
            # --------------------------------------------------------------
            if t_rec.tool == "finish_task":
                t_rec.visible_pause_ms = round(base_pause_ms, 2)
                t_rec.receipt_status = "FINISH_TASK"
                t_rec.receipt_reason = str(plan_args.get("reason", ""))
                env_success = _check_env_success(env)
                strict_finish_success = env_success and (plan_args.get("status") == "success")
                t_rec.task_success = env_success
                turn_records.append(t_rec)

                finish_status = str(plan_args.get("status", "success"))
                finish_reason = str(plan_args.get("reason", ""))
                break

            if t_rec.tool == "query_3d_point":
                q_t0 = time.perf_counter()
                try:
                    sig_q = inspect.signature(perception.unproject_pixel)
                    if len(sig_q.parameters) == 1:
                        pt_3d = perception.unproject_pixel(plan_args)
                    else:
                        pt_3d = perception.unproject_pixel(
                            plan_args.get("camera_id", "third_person"),
                            int(plan_args["u"]),
                            int(plan_args["v"]),
                        )
                    last_receipt = {
                        "status": "QUERY_OK",
                        "camera_id": plan_args.get("camera_id", "third_person"),
                        "u": plan_args.get("u"),
                        "v": plan_args.get("v"),
                        "point_3d": [round(float(x), 4) for x in pt_3d] if pt_3d is not None else None,
                    }
                except Exception as exc:
                    last_receipt = {"status": "QUERY_ERROR", "reason": str(exc)}
                q_ms = (time.perf_counter() - q_t0) * 1000.0
                t_rec.visible_pause_ms = round(base_pause_ms + q_ms, 2)
                t_rec.receipt_status = last_receipt["status"]
                t_rec.receipt_reason = str(last_receipt.get("reason", ""))
                turn_records.append(t_rec)
                continue

            # --------------------------------------------------------------
            # 3. execute_trajectory: Gateway Preview (<= 15ms)
            # --------------------------------------------------------------
            raw_phases = list(plan_args.get("phases") or [])
            if not raw_phases:
                consecutive_failures += 1
                last_receipt = {"status": "PREVIEW_REJECTED", "reason": "Empty phases list."}
                t_rec.visible_pause_ms = round(base_pause_ms, 2)
                t_rec.receipt_status = "PREVIEW_REJECTED"
                t_rec.receipt_reason = last_receipt["reason"]
                turn_records.append(t_rec)
                continue

            phases = raw_phases[: max(1, int(cfg.max_phases_per_turn))]
            subgoal = str(plan_args.get("subgoal_summary", "") or "")
            new_belief = str(plan_args.get("updated_belief", "") or "").strip()
            if new_belief:
                belief = new_belief

            t_rec.subgoal_summary = subgoal
            t_rec.num_phases_planned = len(phases)
            t_rec.belief = belief
            t_rec.phases = phases

            hud_state.subgoal_summary = subgoal
            hud_state.phases = phases
            hud_state.completed_phases = []
            hud_state.aborted_phase = None
            hud_state.belief = belief

            preview_err: Optional[str] = None
            preview_ms = 0.0
            if cfg.enable_preview and hasattr(env, "gateway_preview"):
                preview_err, preview_ms = _run_gateway_preview(
                    env, phases, z_min=z_min, max_phases=cfg.max_phases_per_turn
                )

            t_rec.preview_ms = round(preview_ms, 2)
            t_rec.visible_pause_ms = round(base_pause_ms + preview_ms, 2)
            hud_state.preview_ms = t_rec.preview_ms
            hud_state.visible_pause_ms = t_rec.visible_pause_ms

            if preview_err:
                consecutive_failures += 1
                preview_rejections += 1
                last_receipt = {"status": "PREVIEW_REJECTED", "reason": preview_err}
                t_rec.receipt_status = "PREVIEW_REJECTED"
                t_rec.receipt_reason = preview_err
                turn_records.append(t_rec)

                hud_state.preview_rejects = preview_rejections
                hud_state.gateway_status = f"PREVIEW REJECTED ({preview_ms:.1f}ms)"
                hud_state.gateway_detail = preview_err
                hud_state.gateway_level = "alert"
                if hud is not None:
                    ag_img, wr_img = _extract_camera_views(obs_cur, annotated_imgs_for_hud)
                    hud_state.robot_tcp = _get_robot_tcp(obs_cur, env)
                    hud_state.gripper_width_m = _get_gripper_width(obs_cur, env)
                    hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=6)
                continue

            # Preview passed!
            if not t_rec.lookahead_used:
                hud_state.gateway_status = f"PREVIEW OK ({preview_ms:.1f}ms)"
                hud_state.gateway_detail = f"Admitted {len(phases)} phase(s) -> 40Hz servo"
                hud_state.gateway_level = "ok"
            if hud is not None:
                _h0 = time.perf_counter()
                ag_img, wr_img = _extract_camera_views(obs_cur, annotated_imgs_for_hud)
                hud_state.robot_tcp = _get_robot_tcp(obs_cur, env)
                hud_state.gripper_width_m = _get_gripper_width(obs_cur, env)
                hud_state.active_phase_idx = 0
                hud_state.active_phase_progress = 0.0
                hud_state.elapsed_wall_s = max(0.0, _h0 - ep_start_ts - hud_overhead_ref[0])
                hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=2)
                if turn == 0:
                    hud.save_snapshot("01_initial_plan")
                hud_overhead_ref[0] += time.perf_counter() - _h0

            # --------------------------------------------------------------
            # 4. Gateway Execute + Watchdog Early-Stop + 75% Lookahead Prefetch
            # --------------------------------------------------------------
            exec_t0 = time.perf_counter()
            hud_ov_before_exec = hud_overhead_ref[0]
            receipt, next_prefetch, turn_steps = await execute_with_watchdog_and_prefetch(
                env=env,
                phases=phases,
                perception=perception,
                vlm_client=vlm_client,
                belief=belief,
                task_instruction=task_instruction,
                turn=turn + 1,
                step_counter=step_counter,
                config=cfg,
                system_prompt=system_prompt,
                tools=tools,
                select_effort_fn=effort_selector if cfg.enable_escalation else None,
                hud=hud,
                hud_state=hud_state,
                ep_start_ts=ep_start_ts,
                step_hook=step_hook,
                events=events,
                hud_overhead_ref=hud_overhead_ref,
            )
            exec_hud_ov = hud_overhead_ref[0] - hud_ov_before_exec
            t_rec.exec_wall_ms = round(max(0.0, (time.perf_counter() - exec_t0 - exec_hud_ov) * 1000.0), 2)
            t_rec.sim_steps = turn_steps
            t_rec.receipt_status = str(receipt.get("status", "OK"))
            t_rec.completed_phases = list(receipt.get("completed_phases") or [])
            t_rec.aborted_phase = receipt.get("aborted_phase")
            t_rec.receipt_reason = str(receipt.get("reason", ""))

            if next_prefetch is not None:
                t_rec.lookahead_triggered = True
                lookahead_triggers += 1

            # --------------------------------------------------------------
            # 5. Update failure counter & cancel stale prefetch on early-stop
            # --------------------------------------------------------------
            if receipt.get("status") == "OK":
                consecutive_failures = 0
                hud_state.episode_status = "RUNNING"
                prefetched = next_prefetch
            else:
                consecutive_failures += 1
                if receipt.get("status") == "EARLY_STOP_EMPTY_GRASP":
                    watchdog_empty_grasp_count += 1
                elif receipt.get("status") == "EARLY_STOP_COLLISION":
                    watchdog_collision_count += 1

                if next_prefetch is not None:
                    next_prefetch.task.cancel()
                    try:
                        await next_prefetch.task
                    except (asyncio.CancelledError, Exception):
                        pass
                    t_rec.lookahead_cancelled = True
                    lookahead_cancels += 1
                    hud_state.lookahead_active = False
                prefetched = None

            last_receipt = receipt
            env_success = _check_env_success(env)
            t_rec.task_success = env_success
            turn_records.append(t_rec)

            if cfg.stop_on_env_success and env_success:
                finish_status = "env_success"
                finish_reason = f"LIBERO env.check_success() became True on turn {turn + 1}."
                break

    finally:
        # Always cancel any lingering background prefetch task cleanly
        if prefetched is not None and not prefetched.task.done():
            prefetched.task.cancel()
            try:
                await prefetched.task
            except (asyncio.CancelledError, Exception):
                pass
            lookahead_cancels += 1

    # Final HUD celebration / closing frames (policy wall time excludes offline HUD rendering overhead)
    total_wall_s = max(0.0, time.perf_counter() - ep_start_ts - hud_overhead_ref[0])
    hud_info: Optional[Dict[str, Any]] = None
    if hud is not None:
        obs_end = _get_fast_hud_obs(env)
        ag_img, wr_img = _render_hud_views(obs_end, perception=perception)
        hud_state.env_success = env_success
        hud_state.strict_finish_success = strict_finish_success
        hud_state.elapsed_wall_s = total_wall_s
        hud_state.sim_step = step_counter[0]
        hud_state.robot_tcp = _get_robot_tcp(obs_end, env)
        hud_state.gripper_width_m = _get_gripper_width(obs_end, env)
        if env_success:
            hud_state.episode_status = "SUCCESS"
            hud_state.gateway_status = "TASK SOLVED · LIBERO SUCCESS"
            hud_state.gateway_detail = finish_reason
            hud_state.gateway_level = "ok"
            hud_state.alert_banner = "TASK COMPLETED · LIBERO CHECK_SUCCESS = TRUE"
            hud_state.alert_banner_level = "ok"
        else:
            hud_state.episode_status = "FAILED"
            hud_state.gateway_status = f"EPISODE ENDED ({finish_status})"
            hud_state.gateway_detail = finish_reason
            hud_state.gateway_level = "warn"
        hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=max(15, hud.fps))
        hud.save_snapshot("final_episode_state")
        hud_info = hud.close()
        hud_info["hud_render_overhead_s"] = round(hud_overhead_ref[0], 3)

    # Compute aggregate metrics
    n_t = max(len(turn_records), 1)
    total_prompt_tokens = sum(t.prompt_tokens for t in turn_records)
    total_cached_tokens = sum(t.cached_tokens for t in turn_records)
    cache_ratio = (total_cached_tokens / total_prompt_tokens) if total_prompt_tokens > 0 else 0.0
    total_hidden = sum(t.lookahead_hidden_ms for t in turn_records)

    return EpisodeResult(
        task_instruction=task_instruction,
        env_success=env_success,
        strict_finish_success=strict_finish_success,
        finish_status=finish_status,
        finish_reason=finish_reason,
        total_turns=len(turn_records),
        total_sim_steps=step_counter[0],
        total_wall_s=round(total_wall_s, 3),
        avg_perception_ms=round(sum(t.perception_ms for t in turn_records) / n_t, 2),
        avg_preview_ms=round(sum(t.preview_ms for t in turn_records) / n_t, 2),
        avg_vlm_wall_ms=round(sum(t.vlm_wall_ms for t in turn_records) / n_t, 2),
        avg_vlm_ttft_ms=round(sum(t.vlm_ttft_ms for t in turn_records) / n_t, 2),
        avg_lookahead_hidden_ms=round(total_hidden / max(lookahead_hits, 1), 2) if lookahead_hits else 0.0,
        avg_visible_pause_ms=round(sum(t.visible_pause_ms for t in turn_records) / n_t, 2),
        total_lookahead_hidden_ms=round(total_hidden, 2),
        total_prompt_tokens=total_prompt_tokens,
        total_cached_tokens=total_cached_tokens,
        prompt_cache_hit_ratio=round(cache_ratio, 4),
        low_tier_turns=low_tier_turns,
        high_tier_turns=high_tier_turns,
        minimal_tier_turns=minimal_tier_turns,
        perception_mode=perception_mode,
        sim_oracle_allowed=sim_oracle_allowed,
        preview_rejections=preview_rejections,
        watchdog_empty_grasp_count=watchdog_empty_grasp_count,
        watchdog_collision_count=watchdog_collision_count,
        lookahead_triggers=lookahead_triggers,
        lookahead_hits=lookahead_hits,
        lookahead_cancels=lookahead_cancels,
        config=asdict(cfg),
        turns=[t.to_dict() for t in turn_records],
        hud_info=hud_info,
        events=events,
    )

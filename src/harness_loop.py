"""Skydive-RUA v5 Asynchronous Streaming Main Loop.

Zero-oracle closed-loop embodied execution engine implementing:
1. SSE First-Phase Streaming Liftoff (`vlm_client.stream_phases()`): robot starts executing
   Phase 0 immediately after first-phase arrival (~200ms post-TTFT) while Phases 1..N continue
   decoding concurrently; cooperative `handle.abort()` cancels remaining decode on Watchdog abort.
2. Persistent C2 SmoothHotSwapOTG Servo (`streaming_otg.py`): velocity- and acceleration-continuous
   trajectory generation consuming `SharedControlState` revisions across phases without hard stops.
3. Live Mid-Flight RGB-D Target Hot-Swap (`perception.track_target_midflight()`): asynchronous
   visual re-tracking during approach flights that redirects `SharedControlState` mid-air after
   Gateway Preview verification, shifting downstream grasp phases in the same VLM turn.
4. Parachute Watchdog (pure proprioceptive force/stall + gripper-width verification) & Lookahead
   Async Prefetch for multi-turn horizons.

Strictly ZERO simulator success-oracle calls anywhere in this module:
the policy terminates solely on `finish_task`, clean `end_after_macro` completion, `max_turns`,
or safety abort; external evaluators assess task success strictly AFTER `run_episode()` returns.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hud_renderer import HUDRecorder, HUDState

try:
    from streaming_otg import OTGConfig, SafetyEnvelope, SharedControlState, SmoothHotSwapOTG
except Exception:  # pragma: no cover - optional fallback if module unavailable
    OTGConfig = None  # type: ignore[assignment]
    SafetyEnvelope = None  # type: ignore[assignment]
    SharedControlState = None  # type: ignore[assignment]
    SmoothHotSwapOTG = None  # type: ignore[assignment]

_GENERIC_DISCOVERY_LABELS = frozenset({
    "object",
    "container",
    "box",
    "bottle",
    "can",
    "carton",
    "jar",
    "package",
    "block",
    "cylinder",
    "tool",
})

DEFAULT_MAX_TURNS = 25
DEFAULT_Z_TABLE_SAFE = 0.015
DEFAULT_EMPTY_GRASP_WIDTH = 0.003
DEFAULT_TRACKING_ERR_MAX = 0.060
SHORT_STOP_THRESHOLD_M = 0.025


@dataclass
class HarnessConfig:
    """Configuration & ablation switches for run_episode() (zero sim-oracle flags)."""

    max_turns: int = DEFAULT_MAX_TURNS
    enable_preview: bool = True
    enable_watchdog: bool = True
    enable_escalation: bool = True
    enable_lookahead: bool = True
    enable_active_3d: bool = True
    enable_streaming_liftoff: bool = True
    enable_otg_servo: bool = True
    enable_midflight_hotswap: bool = True
    max_phases_per_turn: int = 16

    # Safety & watchdog thresholds (synced with env calibration when available)
    z_table_safe: Optional[float] = None
    empty_grasp_width: Optional[float] = None
    tracking_err_max: float = DEFAULT_TRACKING_ERR_MAX

    # OTG & Mid-Flight Hot-Swap SI-unit physical limits & timeouts (zero hardcoded tick counts)
    otg_dt: float = 0.05
    otg_v_max: float = 0.40
    otg_a_max: float = 2.40
    otg_j_max: float = 35.0
    otg_max_plant_lead_m: float = 0.040
    otg_phase_timeout_s: float = 4.5
    gripper_timeout_s: float = 1.50
    gripper_min_settle_s: float = 0.25
    gripper_stall_vel_mps: float = 0.020
    gripper_stall_confirm_s: float = 0.15
    gripper_open_width_m: float = 0.078
    gripper_open_tol_m: float = 0.010
    stall_confirm_s: float = 1.00
    touchdown_confirm_s: float = 0.25
    touchdown_max_rem_m: float = 0.065
    hotswap_shift_threshold_m: float = 0.025
    hotswap_check_interval_ticks: int = 8

    # Async Lookahead prefetch trigger criteria (for multi-turn horizons)
    lookahead_min_steps: int = 40
    lookahead_min_dist_m: float = 0.15
    lookahead_trigger_frac: float = 0.75
    lookahead_lift_trigger_frac: float = 0.25

    # VLM settings
    max_tokens: int = 950
    force_effort: Optional[str] = None  # optional override ("minimal", "low", "high")

    # HUD & Diagnostics
    hud_stride: int = 2
    hud_hold_key_frames: int = 10
    close_hud: bool = True
    verbose: bool = False

    enable_async_3clock: bool = False
    enable_before_after_diff: bool = False
    async_medium_hz: float = 15.0
    async_sam_refresh_s: float = 0.20
    async_slow_min_horizon_s: float = 1.5
    async_commit_guard_s: float = 0.25
    async_max_episode_s: float = 45.0
    async_max_vlm_calls: int = 12
    async_enable_medium_roi: bool = True
    async_enable_cruise_prefetch: bool = True
    async_cruise_max_tokens: int = 640


@dataclass
class TurnTelemetry:
    """Per-turn structured telemetry record with monotonic milestone timestamps (ms from ep start)."""

    turn: int
    reasoning_effort: str = "low"
    tool: str = ""
    subgoal_summary: str = ""
    num_phases_planned: int = 0

    perception_ms: float = 0.0
    preview_ms: float = 0.0
    vlm_wall_ms: float = 0.0
    vlm_client_ms: float = 0.0
    vlm_ttft_ms: float = 0.0
    ttfa_ms: Optional[float] = None
    exec_wall_ms: float = 0.0

    # Monotonic episode-relative milestone timestamps (ms)
    t_obs_ms: float = 0.0
    t_vlm_req_ms: float = 0.0
    t_first_phase_ms: float = 0.0
    t_first_cmd_ms: Optional[float] = None
    t_vlm_done_ms: float = 0.0
    t_turn_end_ms: float = 0.0

    # Streaming Liftoff & Mid-Flight Hot-Swap metrics
    streaming_liftoff_used: bool = False
    streaming_decode_hidden_ms: float = 0.0
    streaming_queue_wait_ms: float = 0.0
    stream_aborted: bool = False
    otg_servo_used: bool = False
    midflight_hotswaps: int = 0
    midflight_reaction_ms: float = 0.0

    # Next-turn Lookahead Prefetch metrics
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
    belief: str = ""
    phases: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def elapsed_s(self) -> float:
        return self.total_wall_s

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    """Complete episode outcome, honest monotonic latency metrics, and per-turn telemetry.

    NOTE: `env_success` and `strict_finish_success` are intentionally left `None` by
    `run_episode()`. An external evaluator MUST compute them strictly AFTER the policy stops.
    """

    task_instruction: str
    agent_declared_success: bool
    finish_status: str
    finish_reason: str
    total_turns: int
    total_sim_steps: int
    total_wall_s: float  # raw unadjusted monotonic wall time
    policy_wall_s: float  # raw monotonic wall time minus synchronous HUD overhead
    hud_overhead_s: float
    sim_motion_s: float

    avg_perception_ms: float
    avg_preview_ms: float
    avg_vlm_wall_ms: float
    avg_vlm_ttft_ms: float
    avg_ttfa_ms: float
    avg_lookahead_hidden_ms: float
    avg_visible_pause_ms: float
    total_lookahead_hidden_ms: float
    total_streaming_decode_hidden_ms: float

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

    streaming_liftoff_turns: int = 0
    stream_abort_count: int = 0
    total_midflight_hotswaps: int = 0
    minimal_tier_turns: int = 0
    perception_mode: str = "visual_rgbd"
    sim_oracle_allowed: bool = False
    env_success: Optional[bool] = None
    strict_finish_success: Optional[bool] = None
    config: Dict[str, Any] = field(default_factory=dict)
    turns: List[Dict[str, Any]] = field(default_factory=list)
    hud_info: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)

    async_3clock_mode: bool = False
    fast_hz_avg: float = 0.0
    medium_hz_avg: float = 0.0
    slow_calls: int = 0
    queue_revisions: int = 0
    roi_anchor_updates: int = 0
    commit_guard_activations: int = 0
    intent_overrides: int = 0
    stream_abort_ms_list: List[float] = field(default_factory=list)
    inter_turn_pause_ms_total: float = 0.0
    min_turn_speed_mps: Optional[float] = None
    vlm_http_protocol: str = ""
    three_clock_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


EpisodeTelemetry = EpisodeResult


@dataclass
class _PrefetchHandle:
    task: asyncio.Task[Any]
    dispatch_ts: float
    dispatch_hud_ov_s: float
    motion_end_ts: float
    motion_end_hud_ov_s: float
    perception_ms: float
    effort: str
    trigger_turn: int
    trigger_phase: str


@dataclass
class _HotSwapContext:
    """Tracks a visual object across a single turn so mid-flight shifts update downstream phases."""

    concept: str
    obj_id: int
    center: np.ndarray
    rim_offset_xy: np.ndarray
    grasp_point: Optional[np.ndarray] = None
    grasp_yaw: Optional[float] = None
    delta_xyz: Optional[np.ndarray] = None
    rim_delta_xy: Optional[np.ndarray] = None
    shifted: bool = False
    passed_grasp_stage: bool = False
    passed_lift_stage: bool = False


def default_select_reasoning_effort(
    turn: int,
    consecutive_failures: int,
    receipt: Dict[str, Any],
) -> str:
    """Bounded Dual-Tier routing (`low` on Turn 1-2 & nominal turns, `medium` cap on >=2 consecutive failures/escalations)."""
    if turn <= 1 and consecutive_failures < 2:
        return "low"
    if consecutive_failures >= 2:
        return "medium"
    if receipt.get("status") in {"EARLY_STOP_COLLISION", "EARLY_STOP_ALIGNMENT", "EARLY_STOP_TIMEOUT"} and turn >= 2:
        return "medium"
    return "low"


def _get_robot_tcp(obs: Any, env: Any) -> List[float]:
    """Read validated 6-DoF robot TCP proprioception; raise if absent or non-finite."""
    raw: Any = None
    if isinstance(obs, dict):
        for key in ("robot_tcp", "tcp_pose", "eef_pose"):
            if key in obs and obs[key] is not None:
                raw = obs[key]
                break
    if raw is None and hasattr(env, "get_tcp_pose"):
        raw = env.get_tcp_pose()
    if raw is None and hasattr(env, "tcp_pose"):
        raw = env.tcp_pose
    if raw is None:
        raise RuntimeError("Missing robot TCP proprioception from both observation and env.")
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size < 6 or not np.all(np.isfinite(arr[:6])):
        raise RuntimeError(f"Invalid or non-finite robot TCP proprioception: {raw!r}")
    return [float(x) for x in arr[:6]]


def _get_gripper_width(obs: Any, env: Any) -> float:
    """Read validated gripper aperture proprioception (meters); raise if absent or non-finite."""
    val: Optional[float] = None
    if hasattr(env, "get_gripper_width"):
        res = env.get_gripper_width()
        if res is not None:
            val = float(res)
    if val is None and isinstance(obs, dict):
        for key in ("gripper_width_m", "gripper_width"):
            if key in obs and obs[key] is not None:
                val = float(obs[key])
                break
    if val is None or not np.isfinite(val) or val < -0.01:
        raise RuntimeError(f"Missing or non-finite robot gripper width proprioception: {val!r}")
    return float(max(0.0, val))


def _get_planning_obs(env: Any, *, render_wrist: bool = True, render_depth: bool = True) -> Any:
    """Fetch RGB-D observation for planning with deterministic camera flags (independent of HUD)."""
    fn = env.get_observation
    try:
        sig = inspect.signature(fn)
        kwargs: Dict[str, Any] = {}
        if "render_wrist" in sig.parameters:
            kwargs["render_wrist"] = render_wrist
        if "render_depth" in sig.parameters:
            kwargs["render_depth"] = render_depth
        return fn(**kwargs)
    except Exception:
        return fn()


def _get_fast_hud_obs(env: Any) -> Any:
    """Fetch RGB observation strictly for offline HUD rendering (never alters policy inputs)."""
    fn = env.get_observation
    try:
        sig = inspect.signature(fn)
        if "render_depth" in sig.parameters:
            return fn(render_depth=False)
    except Exception:
        pass
    return fn()


def _extract_camera_views(obs: Any, annotated_imgs: Any = None) -> Tuple[Any, Any]:
    """Extract (agentview, wrist) visual frames for HUD display."""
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


def _build_raw_images_for_ablation(obs: Any) -> Dict[str, bytes]:
    """Construct clean non-SoM images exclusively from raw camera arrays in `obs`.

    Never invokes perception or falls back to SoM-annotated frames, even when wrist is omitted.
    """
    import io
    from PIL import Image

    def _encode_jpeg(img: Any, size: Tuple[int, int]) -> bytes:
        if isinstance(img, (bytes, bytearray)):
            return bytes(img)
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            arr = (
                (np.clip(arr, 0, 1) * 255).astype(np.uint8)
                if arr.max() <= 1.0
                else np.clip(arr, 0, 255).astype(np.uint8)
            )
        pil = Image.fromarray(arr[:, :, :3], mode="RGB")
        if pil.size != size:
            pil = pil.resize(size, Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    if not isinstance(obs, dict):
        raise RuntimeError("Observation must be a dict with raw camera arrays for no-active-3D ablation.")

    out: Dict[str, bytes] = {}
    for k in ("agentview_rgb", "agentview_image", "third_person_rgb", "third_person"):
        if k in obs and obs[k] is not None:
            out["third_person"] = _encode_jpeg(obs[k], (640, 480))
            break
    for k in ("wrist_rgb", "robot0_eye_in_hand_image", "eye_in_hand_rgb", "wrist"):
        if k in obs and obs[k] is not None:
            out["wrist"] = _encode_jpeg(obs[k], (512, 512))
            break
    if "third_person" not in out:
        raise RuntimeError("Missing raw third-person camera image in observation for no-active-3D ablation.")
    return out


def _extract_affordance_vectors(scene_3d: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract pure-visual 3D affordance vectors (e.g. RGB-D drawer pull_axis) for HUD."""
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
    """Run local 3D perception & SoM rendering, or build pure raw-camera images when ablated."""
    t0 = time.perf_counter()
    if not enable_active_3d:
        # Strict ablation: do NOT run active 3D perception or SoM overlays at all.
        clean_imgs = _build_raw_images_for_ablation(obs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return [], clean_imgs, elapsed_ms

    fn = perception.extract_3d_and_som
    kwargs: Dict[str, Any] = {}
    if task_instruction is not None:
        try:
            sig = inspect.signature(fn)
            if "task_instruction" in sig.parameters:
                kwargs["task_instruction"] = task_instruction
        except Exception:
            pass

    res = fn(obs, **kwargs)
    scene_3d, imgs = res[0], res[1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return list(scene_3d), imgs, elapsed_ms


def _clamp_phase_z(phase: Dict[str, Any], floor: float) -> None:
    """Correct small floor undershoots and leave deeper requests for preview to reject."""
    pose = phase["tcp_pose"]
    if floor - 0.008 <= float(pose[2]) < floor:
        if isinstance(pose, tuple):
            phase["tcp_pose"] = pose = list(pose)
        pose[2] = floor


def _run_gateway_preview(
    env: Any,
    phases: List[Dict[str, Any]],
    z_min: Optional[float] = None,
    max_phases: int = 16,
) -> Tuple[Optional[str], float]:
    """Invoke env.gateway_preview and normalize return convention to (err_str_or_none, elapsed_ms)."""
    t0 = time.perf_counter()
    sig = inspect.signature(env.gateway_preview)
    kwargs: Dict[str, Any] = {}
    if z_min is not None and "z_min" in sig.parameters:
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


def _filter_vlm_kwargs(fn: Any, candidate_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return {k: v for k, v in candidate_kwargs.items() if v is not None or k in ("prev_key_image",)}
    filtered: Dict[str, Any] = {}
    for k, v in candidate_kwargs.items():
        if k in sig.parameters:
            if v is None and sig.parameters[k].default is not inspect.Parameter.empty:
                continue
            filtered[k] = v
    return filtered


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
    filtered = _filter_vlm_kwargs(fn, candidate_kwargs)
    res = fn(**filtered)
    if inspect.isawaitable(res):
        return await res
    return res


def _start_vlm_stream(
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
    """Launch vlm_client.stream_phases(...) returning a StreamingPlanHandle."""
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
    fn = vlm_client.stream_phases
    filtered = _filter_vlm_kwargs(fn, candidate_kwargs)
    return fn(**filtered)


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


def _ctrl_snapshot(ctrl_state: Any) -> Tuple[List[float], float, float, int]:
    """Read (target_tcp, target_gripper, speed_scale, revision) coherently from SharedControlState."""
    if hasattr(ctrl_state, "snapshot"):
        snap = ctrl_state.snapshot()
        return (
            list(snap.target_tcp),
            float(snap.target_gripper),
            float(snap.speed_scale),
            int(snap.revision),
        )
    return (
        list(ctrl_state.target_tcp),
        float(ctrl_state.target_gripper),
        float(ctrl_state.speed_scale),
        int(ctrl_state.revision),
    )


def _build_safety_envelope(obs: Any, env: Any, z_min: float) -> Any:
    """Build a calibrated SafetyEnvelope synced with env/observation frame_id, shoulder_pos, and z_min."""
    if hasattr(env, "get_safety_envelope"):
        try:
            env_saf = env.get_safety_envelope()
            if env_saf is not None:
                return env_saf
        except Exception:
            pass
    if SafetyEnvelope is None:
        return None
    obs_dict: Dict[str, Any] = dict(obs) if isinstance(obs, dict) else {}
    obs_dict.setdefault("z_table_safe", float(z_min))
    if "shoulder_pos_frame" not in obs_dict and hasattr(env, "shoulder_pos_frame"):
        sp = getattr(env, "shoulder_pos_frame", None)
        if sp is not None:
            obs_dict["shoulder_pos_frame"] = [float(x) for x in np.asarray(sp, dtype=np.float64).reshape(-1)[:3]]
    if "frame_id" not in obs_dict and hasattr(env, "frame_id"):
        obs_dict["frame_id"] = str(getattr(env, "frame_id", "robot_base"))

    if hasattr(SafetyEnvelope, "from_observation"):
        try:
            return SafetyEnvelope.from_observation(obs_dict)
        except Exception:
            pass

    kwargs: Dict[str, Any] = {"z_min": float(z_min)}
    try:
        sig = inspect.signature(SafetyEnvelope)
        if "shoulder_pos" in sig.parameters and "shoulder_pos_frame" in obs_dict:
            sp = obs_dict["shoulder_pos_frame"]
            kwargs["shoulder_pos"] = (float(sp[0]), float(sp[1]), float(sp[2]))
        if "frame_id" in sig.parameters and "frame_id" in obs_dict:
            kwargs["frame_id"] = str(obs_dict["frame_id"])
    except Exception:
        pass
    return SafetyEnvelope(**kwargs)


def _sync_otg_safety_envelope(otg: Any, obs: Any, env: Any, z_min: float) -> None:
    """Sync live calibrated SafetyEnvelope (frame_id, shoulder_pos_frame, z_table_safe) onto OTG."""
    if otg is None:
        return
    saf = _build_safety_envelope(obs, env, z_min)
    if saf is None:
        return
    if hasattr(otg, "update_safety_envelope"):
        otg.update_safety_envelope(saf)
    elif hasattr(otg, "config") and hasattr(otg.config, "safety"):
        otg.config.safety = saf


def _compute_scene_deltas(
    prev_scene_3d: Sequence[Dict[str, Any]],
    cur_scene_3d: Sequence[Dict[str, Any]],
    *,
    min_move_m: float = 0.015,
    max_match_m: float = 0.45,
) -> List[Dict[str, Any]]:
    """Compute pure RGB-D 3D object displacement deltas between consecutive visual scans (0% sim oracle)."""
    if not prev_scene_3d or not cur_scene_3d:
        return []
    prev_valid = [
        (idx, o, np.asarray(o["center"], dtype=np.float64)[:3])
        for idx, o in enumerate(prev_scene_3d)
        if isinstance(o, dict) and o.get("center") is not None and len(o["center"]) >= 3
    ]
    if not prev_valid:
        return []

    used_prev: set[int] = set()
    deltas: List[Dict[str, Any]] = []
    for cur in cur_scene_3d:
        if not isinstance(cur, dict) or cur.get("center") is None or len(cur["center"]) < 3:
            continue
        cur_c = np.asarray(cur["center"], dtype=np.float64)[:3]
        cur_lbl = str(cur.get("label", "")).strip().lower()
        cur_col = str(cur.get("color", "")).strip().lower()

        best_p: Optional[Tuple[int, Dict[str, Any], np.ndarray]] = None
        best_score = float("inf")
        for p_idx, po, p_c in prev_valid:
            if p_idx in used_prev:
                continue
            d = float(np.linalg.norm(cur_c - p_c))
            if d > max_match_m:
                continue
            p_lbl = str(po.get("label", "")).strip().lower()
            p_col = str(po.get("color", "")).strip().lower()
            # Prefer exact label+color match, then label match, then fallback nearest
            penalty = 0.0
            if cur_lbl != p_lbl:
                penalty += 0.15
            elif cur_col and p_col and cur_col != p_col:
                penalty += 0.05
            sc = d + penalty
            if sc < best_score:
                best_score = sc
                best_p = (p_idx, po, p_c)

        if best_p is None:
            continue
        used_prev.add(best_p[0])
        diff = cur_c - best_p[2]
        moved = float(np.linalg.norm(diff))
        if moved >= min_move_m:
            deltas.append({
                "id": cur.get("id"),
                "label": cur.get("label", ""),
                "moved_m": round(moved, 3),
                "delta_xyz": [round(float(diff[0]), 3), round(float(diff[1]), 3), round(float(diff[2]), 3)],
            })

    deltas.sort(key=lambda x: float(x["moved_m"]), reverse=True)
    return deltas[:6]


def _ensure_candidate_crops(
    annotated_imgs: Any,
    obs: Any,
    scene_3d: Sequence[Dict[str, Any]],
    perception: Any,
) -> Any:
    """Attach zoomed candidate_crops whenever >=2 tabletop objects or generic discovery labels appear."""
    if not isinstance(annotated_imgs, dict) or annotated_imgs.get("candidate_crops") is not None:
        return annotated_imgs
    non_fixtures = [o for o in scene_3d if isinstance(o, dict) and not o.get("is_fixture", False)]
    has_generic = any(
        str(o.get("label", "")).strip().lower() in _GENERIC_DISCOVERY_LABELS for o in non_fixtures
    )
    if len(non_fixtures) < 2 and not has_generic:
        return annotated_imgs
    render_fn = getattr(perception, "_render_candidate_crops", None)
    if render_fn is None or not isinstance(obs, dict):
        return annotated_imgs
    ag_rgb = None
    for k in ("agentview_rgb", "agentview_image", "third_person_rgb", "third_person"):
        if k in obs and obs[k] is not None:
            ag_rgb = obs[k]
            break
    if ag_rgb is None:
        return annotated_imgs
    try:
        masks_meta = getattr(perception, "last_masks", None) or []
        crop_img = render_fn(ag_rgb, list(scene_3d), masks_meta)
        if crop_img is not None:
            out = dict(annotated_imgs)
            out["candidate_crops"] = crop_img
            return out
    except Exception:
        pass
    return annotated_imgs


def _nearest_visual_object(scene_3d: Sequence[Dict[str, Any]], target_xy: Sequence[float]) -> Optional[Dict[str, Any]]:
    """Match an approach/grasp XY pose to the nearest observed visual non-fixture object."""
    txy = np.asarray(target_xy[:2], dtype=np.float64)
    best_obj: Optional[Dict[str, Any]] = None
    best_d = 0.14  # within 14cm match gate
    for obj in scene_3d:
        if not isinstance(obj, dict) or obj.get("is_fixture", False):
            continue
        c = obj.get("center")
        gp = obj.get("grasp_point") if obj.get("grasp_point") is not None else c
        if c is None or gp is None:
            continue
        d = min(
            float(np.linalg.norm(np.asarray(c[:2], dtype=np.float64) - txy)),
            float(np.linalg.norm(np.asarray(gp[:2], dtype=np.float64) - txy)),
        )
        if d < best_d:
            best_d = d
            best_obj = obj
    return best_obj


def _match_visual_target(scene_3d: Sequence[Dict[str, Any]], target_xy: Sequence[float]) -> Optional[_HotSwapContext]:
    best_obj = _nearest_visual_object(scene_3d, target_xy)
    if best_obj is None:
        return None
    label = str(best_obj.get("label") or "").strip()
    if not label:
        return None
    rim_off = best_obj.get("rim_offset_xy") or [0.0, 0.0]
    return _HotSwapContext(
        concept=label,
        obj_id=int(best_obj.get("id", -1)),
        center=np.asarray(best_obj["center"], dtype=np.float64)[:3],
        rim_offset_xy=np.asarray(rim_off, dtype=np.float64)[:2],
    )


def _apply_hotswap_to_downstream_phase(phase: Dict[str, Any], hs_ctx: Optional[_HotSwapContext]) -> Dict[str, Any]:
    """Propagate an active mid-flight visual target shift into downstream phases of the same turn."""
    if hs_ctx is None or not hs_ctx.shifted or hs_ctx.grasp_point is None:
        return phase
    out = dict(phase)
    pose = [float(x) for x in out["tcp_pose"]]
    pname = str(out.get("name", "move")).lower()
    if not hs_ctx.passed_lift_stage and pname in ("approach", "descend", "grasp", "lift"):
        pose[0] = float(hs_ctx.grasp_point[0])
        pose[1] = float(hs_ctx.grasp_point[1])
        if pname in ("descend", "grasp"):
            pose[2] = float(hs_ctx.grasp_point[2])
        if hs_ctx.grasp_yaw is not None:
            pose[5] = float(hs_ctx.grasp_yaw)
        out["tcp_pose"] = pose
        if pname == "lift":
            hs_ctx.passed_lift_stage = True
    elif hs_ctx.passed_lift_stage and hs_ctx.rim_delta_xy is not None and pname in ("move", "descend", "release", "lift"):
        pose[0] = round(pose[0] + float(hs_ctx.rim_delta_xy[0]), 4)
        pose[1] = round(pose[1] + float(hs_ctx.rim_delta_xy[1]), 4)
        if hs_ctx.grasp_yaw is not None:
            pose[5] = float(hs_ctx.grasp_yaw)
        out["tcp_pose"] = pose
    return out


async def _execute_single_phase(
    *,
    env: Any,
    phase: Dict[str, Any],
    phase_idx: int,
    total_phases_hint: int,
    completed: List[str],
    next_phase_name_hint: Optional[str],
    is_final_phase_fn: Callable[[], bool],
    can_prefetch_fn: Callable[[], bool],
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
    z_min: float,
    empty_grasp_w: float,
    otg: Any = None,
    ctrl_state: Any = None,
    hs_ctx: Optional[_HotSwapContext] = None,
    step_hook: Optional[Callable[..., Any]] = None,
    events: Optional[List[Dict[str, Any]]] = None,
    hud_overhead_ref: Optional[List[float]] = None,
    first_cmd_ts_ref: Optional[List[Optional[float]]] = None,
    hotswap_stats_ref: Optional[Dict[str, float]] = None,
    holding_state: Optional[Dict[str, Any]] = None,
    on_tick_yield: Optional[Callable[[], None]] = None,
    prev_scene_3d: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[_PrefetchHandle], int]:
    """Execute one validated phase with either persistent SmoothHotSwapOTG or interpolate_40hz.

    Returns (abort_receipt_or_none, prefetch_handle_or_none, sim_steps_executed).
    """
    pname = str(phase.get("name", "move"))
    pname_l = pname.lower()
    target_pose = [float(x) for x in phase["tcp_pose"]]
    grip_cmd = float(phase.get("gripper", 1.0))
    speed_lbl = str(phase.get("speed", "normal"))

    start_tcp = _get_robot_tcp(None, env)
    move_dist_m = float(np.linalg.norm(np.asarray(target_pose[:3]) - np.asarray(start_tcp[:3])))
    project_fn = getattr(env, "project_3d_to_agentview", None)

    use_otg = bool(config.enable_otg_servo and otg is not None and ctrl_state is not None)
    dt_s = max(float(config.otg_dt), 1e-3)
    traj: List[Any] = []
    if use_otg:
        is_gripper_phase = pname_l in ("grasp", "release") or (
            move_dist_m < 0.012 and pname_l not in ("approach", "move", "lift", "descend")
        )
        speed_scale_est = 1.0 if speed_lbl == "fast" else (0.35 if speed_lbl == "precise" else 0.65)
        transit_est_s = move_dist_m / max(config.otg_v_max * speed_scale_est, 0.05) + 0.35
        phase_est_s = (transit_est_s + config.gripper_timeout_s) if is_gripper_phase else transit_est_s
        phase_timeout_s = max(
            config.otg_phase_timeout_s,
            (transit_est_s + config.gripper_timeout_s + 0.5) if is_gripper_phase else (transit_est_s + 1.0),
        )
        est_steps = max(1, int(math.ceil(min(phase_est_s, phase_timeout_s) / dt_s)))
        max_ticks = max(1, int(math.ceil(phase_timeout_s / dt_s)))
        ctrl_state.hot_swap(
            target_pose,
            target_gripper=grip_cmd,
            speed_label=speed_lbl,
            phase_name=pname,
        )
    else:
        traj = _interpolate_phase(env, phase)
        est_steps = max(len(traj), 1)
        max_ticks = len(traj)
        is_gripper_phase = pname_l in ("grasp", "release")

    # Determine Lookahead Prefetch eligibility (checked dynamically so streaming mode knows EOF!)
    prev_name_l = str(completed[-1]).lower() if completed else ""
    prev_was_verified_grasp = prev_name_l == "grasp"
    prev_was_release = prev_name_l == "release"
    is_post_grasp_lift = pname_l == "lift" and prev_was_verified_grasp
    is_post_release_lift = pname_l in ("lift", "retract") and (prev_was_release or grip_cmd > 0.5)

    def _should_trigger_prefetch(step_i: int, n_est: int) -> bool:
        if not config.enable_lookahead or not is_final_phase_fn() or not can_prefetch_fn():
            return False
        if pname_l == "release" or n_est < 5:
            return False
        qualifies = (
            is_post_grasp_lift
            or is_post_release_lift
            or n_est >= config.lookahead_min_steps
            or move_dist_m >= config.lookahead_min_dist_m
        )
        if not qualifies:
            return False
        if is_post_release_lift:
            # Overlap post-action RGB-D capture + perception during final non-contact retract settling
            trig = max(2, min(n_est - 2, int(n_est * max(0.35, config.lookahead_lift_trigger_frac))))
        elif is_post_grasp_lift:
            trig = max(1, min(n_est - 2, int(n_est * config.lookahead_lift_trigger_frac)))
        else:
            trig = max(1, min(n_est - 2, int(n_est * config.lookahead_trigger_frac)))
        return step_i >= trig

    hud_state.active_phase_idx = phase_idx
    hud_state.active_phase_progress = 0.0
    hud_state.aborted_phase = None
    if not hud_state.lookahead_active:
        hud_state.gateway_status = f"EXECUTING · PHASE {phase_idx + 1}/{max(total_phases_hint, phase_idx + 1)} ({pname})"
        hud_state.gateway_detail = (
            f"dist={move_dist_m*100:.1f}cm, servo={'C2-OTG' if use_otg else '40Hz'}, speed={speed_lbl}"
        )
        hud_state.gateway_level = "info"

    fast_ctrl = getattr(env, "fast_ctrl", None)
    conv_tracker = (
        fast_ctrl.create_convergence_tracker(phase)
        if (fast_ctrl is not None and hasattr(fast_ctrl, "create_convergence_tracker"))
        else None
    )

    prefetch_handle: Optional[_PrefetchHandle] = None
    track_task: Optional[asyncio.Task[Any]] = None
    track_dispatch_ts = 0.0
    turn_sim_steps = 0
    stall_s = 0.0
    touchdown_s = 0.0
    mech_stop_s = 0.0
    grip_stable_s = 0.0
    grip_actuate_s = 0.0
    tcp_arrived = False
    phase_converged = not use_otg
    drop_s = 0.0
    prev_tcp_pos: Optional[np.ndarray] = None
    prev_gw: Optional[float] = None
    last_force = 0.0

    # Pure differential proprioceptive holding-state tracking across phases of the turn
    if holding_state is not None and grip_cmd > 0.5:
        holding_state["verified"] = False
        holding_state["gw_at_grasp"] = 0.0
    explicit_expect_hold = phase.get("expect_holding")
    gw_at_grasp = float(holding_state.get("gw_at_grasp", 0.0)) if holding_state is not None else 0.0
    monitor_midtransit_drop = (
        config.enable_watchdog
        and grip_cmd < 0.3
        and pname_l not in ("grasp", "pull", "push", "rotate")
        and (explicit_expect_hold is not False)
        and (
            (bool(holding_state is not None and holding_state.get("verified", False)) and gw_at_grasp >= 0.006)
            or (bool(explicit_expect_hold) and (gw_at_grasp == 0.0 or gw_at_grasp >= 0.006))
        )
    )

    try:
        for step_i in range(max_ticks):
            if on_tick_yield is not None:
                on_tick_yield()

            # Optional external demo/test hook (e.g. external disturbance injection)
            if step_hook is not None:
                hook_res = step_hook(
                    turn=turn,
                    phase_idx=phase_idx,
                    phase=phase,
                    step_i=step_i,
                    n_steps=est_steps,
                    env=env,
                    hud=hud,
                    hud_state=hud_state,
                )
                if inspect.isawaitable(hook_res):
                    await hook_res

            # Check asynchronous mid-flight visual tracker completion (ZERO blocking pause!)
            if track_task is not None and track_task.done():
                try:
                    track_res = track_task.result()
                except Exception:
                    track_res = None
                track_task = None
                if (
                    isinstance(track_res, dict)
                    and track_res.get("found")
                    and track_res.get("grasp_point") is not None
                    and track_res.get("center") is not None
                    and hs_ctx is not None
                    and float(track_res.get("shift_m", 0.0)) >= config.hotswap_shift_threshold_m
                ):
                    t_sw0 = time.perf_counter()
                    new_gp = np.asarray(track_res["grasp_point"], dtype=np.float64)[:3]
                    new_yaw = float(track_res.get("grasp_yaw", target_pose[5]))
                    new_ctr = np.asarray(track_res["center"], dtype=np.float64)[:3]
                    new_rim = np.asarray(track_res.get("rim_offset_xy") or [0.0, 0.0], dtype=np.float64)[:2]
                    z_top = float(track_res.get("z_top", new_gp[2]))
                    new_target = [
                        float(new_gp[0]),
                        float(new_gp[1]),
                        max(float(target_pose[2]), z_top + 0.11) if pname_l == "approach" else float(new_gp[2]),
                        float(target_pose[3]),
                        float(target_pose[4]),
                        new_yaw,
                    ]
                    preview_ok = True
                    if config.enable_preview and hasattr(env, "gateway_preview"):
                        p_err, _ = _run_gateway_preview(
                            env,
                            [{"name": pname, "tcp_pose": new_target, "gripper": grip_cmd, "speed": speed_lbl}],
                            z_min=config.z_table_safe,
                            max_phases=1,
                        )
                        preview_ok = p_err is None
                    if preview_ok and use_otg and ctrl_state is not None:
                        old_ctr = hs_ctx.center.copy()
                        ctrl_state.hot_swap(
                            new_target,
                            target_gripper=grip_cmd,
                            speed_label=speed_lbl,
                            phase_name=f"{pname}_chase",
                        )
                        target_pose = list(new_target)
                        phase["tcp_pose"] = list(new_target)
                        hs_ctx.rim_delta_xy = new_rim - hs_ctx.rim_offset_xy
                        hs_ctx.delta_xyz = new_ctr - old_ctr
                        hs_ctx.center = new_ctr
                        hs_ctx.grasp_point = new_gp
                        hs_ctx.grasp_yaw = new_yaw
                        hs_ctx.shifted = True

                        react_ms = (time.perf_counter() - track_dispatch_ts) * 1000.0
                        sw_ms = (time.perf_counter() - t_sw0) * 1000.0
                        if hotswap_stats_ref is not None:
                            hotswap_stats_ref["count"] = hotswap_stats_ref.get("count", 0.0) + 1.0
                            hotswap_stats_ref["reaction_ms"] = react_ms
                        _, _, sp_sc, rev = _ctrl_snapshot(ctrl_state)
                        shift_cm = float(track_res["shift_m"]) * 100.0
                        hud_state.hotswap_count += 1
                        hud_state.hotswap_old_pt_3d = old_ctr.tolist()
                        hud_state.hotswap_new_pt_3d = new_ctr.tolist()
                        hud_state.hotswap_label = f"HOT-SWAP +{shift_cm:.1f}cm ({react_ms:.0f}ms)"
                        hud_state.gateway_status = f"C2 OTG MID-FLIGHT HOT-SWAP (+{shift_cm:.1f}cm)"
                        hud_state.gateway_detail = f"rev={rev} | track+admit={react_ms:.0f}ms (swap={sw_ms:.2f}ms)"
                        hud_state.gateway_level = "prefetch"
                        if hasattr(otg, "preview_arc"):
                            hud_state.otg_arc_3d = [
                                [float(x) for x in p[:3]]
                                for p in otg.preview_arc(target_pose, n_points=12, dt=config.otg_dt, speed_scale=sp_sc)
                            ]
                        if events is not None:
                            events.append({
                                "event": "MIDFLIGHT_HOTSWAP",
                                "turn": turn,
                                "phase": pname,
                                "step": step_counter[0],
                                "target_revision": rev,
                                "shift_m": round(float(track_res["shift_m"]), 4),
                                "reaction_ms": round(react_ms, 2),
                                "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                            })

            # Launch asynchronous mid-flight visual target tracker during approach/move flights
            if (
                use_otg
                and config.enable_midflight_hotswap
                and hs_ctx is not None
                and not hs_ctx.passed_grasp_stage
                and pname_l in ("approach", "move")
                and hasattr(perception, "track_target_midflight")
                and track_task is None
                and step_i > 0
                and (step_i % max(1, config.hotswap_check_interval_ticks) == 0)
            ):
                cur_now = _get_robot_tcp(None, env)
                rem_d = float(np.linalg.norm(np.asarray(cur_now[:3]) - np.asarray(target_pose[:3])))
                if rem_d > 0.055:
                    obs_tr = _get_planning_obs(env, render_wrist=False, render_depth=True)
                    track_dispatch_ts = time.perf_counter()
                    track_task = asyncio.create_task(
                        asyncio.to_thread(
                            perception.track_target_midflight,
                            obs_tr,
                            hs_ctx.concept,
                            hs_ctx.center.tolist(),
                        )
                    )

            # Compute next actuator command (C2 OTG persistent servo or pre-interpolated 40Hz)
            if first_cmd_ts_ref is not None and first_cmd_ts_ref[0] is None:
                first_cmd_ts_ref[0] = time.perf_counter()

            if use_otg:
                cur_tcp_before = _get_robot_tcp(None, env)
                nxt_tcp, nxt_grip = otg.step_shared_state(
                    ctrl_state,
                    current_tcp=cur_tcp_before,
                    cur_force_n=last_force,
                    z_min=z_min,
                    dt=config.otg_dt,
                )
                state = env.step_controller(nxt_tcp, float(nxt_grip))
            else:
                state = env.step_controller(traj[step_i], grip_cmd)

            step_counter[0] += 1
            turn_sim_steps += 1

            pos_error = float(_get_step_attr(state, "pos_error", 0.0))
            force_exceeded = bool(_get_step_attr(state, "force_exceeded", False))
            last_force = float(_get_step_attr(state, "max_contact_force_n", 0.0))
            otg_overloaded = bool(
                use_otg and (getattr(otg, "safety_latched", False) or getattr(otg, "overload_latched", False))
            )

            cur_tcp_raw = _get_step_attr(state, "tcp_pose", None)
            cur_tcp = (
                [float(x) for x in np.asarray(cur_tcp_raw, dtype=np.float64).reshape(-1)[:6]]
                if cur_tcp_raw is not None
                else _get_robot_tcp(None, env)
            )
            cur_gw_raw = _get_step_attr(state, "gripper_width_m", None)
            cur_gw = float(cur_gw_raw) if cur_gw_raw is not None else _get_gripper_width(None, env)

            # Physical progress-stall & compliant loaded-descend touch-down detection (0% sim oracle!)
            cur_tcp_xyz = np.asarray(cur_tcp[:3], dtype=np.float64)
            tgt_xyz = np.asarray(target_pose[:3], dtype=np.float64)
            rem_dist_now = float(np.linalg.norm(cur_tcp_xyz - tgt_xyz))
            xy_err_now = float(np.linalg.norm(cur_tcp_xyz[:2] - tgt_xyz[:2]))
            step_disp = float(np.linalg.norm(cur_tcp_xyz - prev_tcp_pos)) if prev_tcp_pos is not None else 1.0
            prev_tcp_pos = cur_tcp_xyz

            is_loaded_descend = (pname_l == "descend") and (grip_cmd <= 0.5)
            is_vertical_touchdown = (
                is_loaded_descend
                and (not force_exceeded)
                and (not otg_overloaded)
                and rem_dist_now <= config.touchdown_max_rem_m
                and xy_err_now <= 0.030
            )
            if is_vertical_touchdown and step_disp < 0.0020:
                touchdown_s += dt_s
            else:
                touchdown_s = 0.0

            # Compliant mechanical end-stop arrival for guarded push/slide/articulated actuation
            is_mech_actuate = (
                pname_l in ("push", "slide", "close", "pull", "actuate")
                or (pname_l == "move" and grip_cmd <= 0.5 and (not monitor_midtransit_drop))
            )
            is_mech_stop_candidate = (
                is_mech_actuate
                and (not force_exceeded)
                and (not otg_overloaded)
                and last_force >= 12.0
                and rem_dist_now <= 0.080
            )
            if is_mech_stop_candidate and step_disp < 0.0020:
                mech_stop_s += dt_s
            else:
                mech_stop_s = 0.0

            if (not is_gripper_phase) and (not is_vertical_touchdown) and (not is_mech_stop_candidate) and (
                (pos_error > config.tracking_err_max or rem_dist_now > config.tracking_err_max) and step_disp < 0.0020
            ):
                stall_s += dt_s
            else:
                stall_s = 0.0

            if prev_gw is not None and (abs(cur_gw - prev_gw) / dt_s) < config.gripper_stall_vel_mps:
                grip_stable_s += dt_s
            else:
                grip_stable_s = 0.0
            prev_gw = cur_gw

            drop_delta_ok = (gw_at_grasp <= 0.0) or ((gw_at_grasp - cur_gw) >= 0.004)
            if monitor_midtransit_drop and cur_gw < empty_grasp_w and drop_delta_ok:
                drop_s += dt_s
            else:
                drop_s = 0.0

            # Periodic HUD recording (strictly tracked in hud_overhead_ref; never alters policy inputs)
            if hud is not None and (
                step_i == 0 or step_i == max_ticks - 1 or (step_i % max(1, config.hud_stride) == 0)
            ):
                _h0 = time.perf_counter()
                obs_hud = _get_fast_hud_obs(env)
                ag_img, wr_img = _render_hud_views(obs_hud, perception=perception)
                hud_state.sim_step = step_counter[0]
                _ov = hud_overhead_ref[0] if hud_overhead_ref is not None else 0.0
                hud_state.elapsed_wall_s = max(0.0, _h0 - ep_start_ts - _ov)
                hud_state.active_phase_progress = min(0.99, (step_i + 1) / max(est_steps, 1))
                hud_state.robot_tcp = list(cur_tcp)
                hud_state.gripper_width_m = cur_gw
                hud_state.pos_error_m = pos_error
                if use_otg and hud_state.hotswap_count > 0 and hasattr(otg, "preview_arc"):
                    _, _, sp_sc, _ = _ctrl_snapshot(ctrl_state)
                    hud_state.otg_arc_3d = [
                        [float(x) for x in p[:3]]
                        for p in otg.preview_arc(target_pose, n_points=10, dt=config.otg_dt, speed_scale=sp_sc)
                    ]
                hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn)
                if hud_overhead_ref is not None:
                    hud_overhead_ref[0] += time.perf_counter() - _h0

            # 1) Hardware-level Watchdog Early-Stop (force spike, OTG overload latch, or sustained contact stall)
            tracking_abort = stall_s >= config.stall_confirm_s
            if config.enable_watchdog and tracking_abort and (not force_exceeded) and (not otg_overloaded) and last_force < 15.0:
                # Zero-force kinematic settle/limit is NEVER a collision!
                if rem_dist_now <= 0.080:
                    if holding_state is not None and rem_dist_now > SHORT_STOP_THRESHOLD_M:
                        holding_state["had_short_stop_settle"] = True
                    phase_converged = True
                    break
                reason = (
                    f"Zero-contact kinematic limit: pos_err={pos_error:.3f}m, rem_dist={rem_dist_now:.3f}m, "
                    f"stall_s={stall_s:.2f}s, force={last_force:.1f}N (<15N)"
                )
                hud_state.aborted_phase = pname
                hud_state.gateway_status = "WATCHDOG: EARLY_STOP_KINEMATIC_LIMIT"
                hud_state.gateway_detail = reason
                hud_state.gateway_level = "alert"
                hud_state.episode_status = "RECOVERY"
                if events is not None:
                    events.append({
                        "event": "EARLY_STOP_KINEMATIC_LIMIT",
                        "turn": turn,
                        "phase": pname,
                        "step": step_counter[0],
                        "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                        "reason": reason,
                    })
                return (
                    {
                        "status": "EARLY_STOP_KINEMATIC_LIMIT",
                        "completed_phases": list(completed),
                        "aborted_phase": pname,
                        "reason": reason,
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

            if config.enable_watchdog and (force_exceeded or otg_overloaded or (tracking_abort and last_force >= 15.0)):
                reason = (
                    f"pos_err={pos_error:.3f}m, rem_dist={rem_dist_now:.3f}m, stall_s={stall_s:.2f}s, "
                    f"force={last_force:.1f}N, force_spike={force_exceeded}, otg_overload={otg_overloaded}"
                )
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
                        "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                        "reason": reason,
                    })
                return (
                    {
                        "status": "EARLY_STOP_COLLISION",
                        "completed_phases": list(completed),
                        "aborted_phase": pname,
                        "reason": reason,
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

            # 1b) Pure-Proprioceptive Mid-Transit Slip / Drop Watchdog (0% sim oracle!)
            if monitor_midtransit_drop and drop_s >= 0.15:
                reason = (
                    f"Mid-transit slip/drop during '{pname}': gripper closed to {cur_gw:.4f}m "
                    f"(< {empty_grasp_w:.4f}m threshold) while commanded closed"
                )
                if holding_state is not None:
                    holding_state["verified"] = False
                    holding_state["gw_at_grasp"] = 0.0
                hud_state.aborted_phase = pname
                hud_state.gripper_width_m = cur_gw
                hud_state.gateway_status = "PARACHUTE WATCHDOG: EARLY_STOP_OBJECT_DROPPED"
                hud_state.gateway_detail = reason
                hud_state.gateway_level = "alert"
                hud_state.watchdog_saves += 1
                hud_state.episode_status = "RECOVERY"
                if events is not None:
                    events.append({
                        "event": "EARLY_STOP_OBJECT_DROPPED",
                        "turn": turn,
                        "phase": pname,
                        "gripper_width_m": round(cur_gw, 5),
                        "threshold_m": empty_grasp_w,
                        "step": step_counter[0],
                        "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                    })
                return (
                    {
                        "status": "EARLY_STOP_OBJECT_DROPPED",
                        "completed_phases": list(completed),
                        "aborted_phase": pname,
                        "reason": reason,
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

            # 2) Async Lookahead Prefetch (only on verified final phase of multi-turn horizons)
            if prefetch_handle is None and _should_trigger_prefetch(step_i, est_steps):
                obs_mid = _get_planning_obs(env, render_wrist=True, render_depth=True)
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
                if prev_scene_3d and scene_3d_mid:
                    pf_deltas = _compute_scene_deltas(prev_scene_3d, scene_3d_mid)
                    if pf_deltas:
                        prefetch_receipt["scene_deltas"] = pf_deltas
                if is_post_grasp_lift:
                    prefetch_receipt["note"] = (
                        "Grasp verified; lifting object to target_tcp. Plan next transport and placement from target_tcp."
                    )
                elif is_post_release_lift:
                    prefetch_receipt["note"] = (
                        "Object released and lifting clear to target_tcp. Inspect scene: call finish_task if all goals are met, otherwise plan the next subgoal."
                    )
                if config.force_effort in ("minimal", "none", "low", "medium", "high"):
                    prefetch_effort = config.force_effort
                elif select_effort_fn is not None:
                    prefetch_effort = select_effort_fn(turn, 0, prefetch_receipt)
                else:
                    prefetch_effort = "low"
                dispatch_ts = time.perf_counter()
                dispatch_ov = hud_overhead_ref[0] if hud_overhead_ref is not None else 0.0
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
                    dispatch_hud_ov_s=dispatch_ov,
                    motion_end_ts=dispatch_ts,
                    motion_end_hud_ov_s=dispatch_ov,
                    perception_ms=perc_ms_mid,
                    effort=prefetch_effort,
                    trigger_turn=turn,
                    trigger_phase=pname,
                )
                hud_state.lookahead_active = True
                hud_state.gateway_status = f"LOOKAHEAD PREFETCH ACTIVE ({pname.upper()})"
                hud_state.gateway_detail = f"Async Astra-{prefetch_effort} overlapping remaining motion"
                hud_state.gateway_level = "prefetch"
                if events is not None:
                    events.append({
                        "event": "LOOKAHEAD_DISPATCH",
                        "turn": turn,
                        "phase": pname,
                        "step_i": step_i,
                        "move_dist_m": round(move_dist_m, 4),
                        "wall_ms": round((dispatch_ts - ep_start_ts) * 1000.0, 2),
                    })
                await asyncio.sleep(0.002)

            # Yield every tick so concurrent SSE streaming, prefetch HTTP, and async tracker make progress!
            await asyncio.sleep(0)

            # 3) Kinematic & Proprioceptive Phase Convergence Check (SI-unit time/velocity, ZERO sim oracle!)
            if use_otg:
                if is_gripper_phase:
                    if not tcp_arrived:
                        g_pos_tol = config.touchdown_max_rem_m if grip_cmd > 0.5 else 0.025
                        g_rot_tol = 0.25 if grip_cmd > 0.5 else 0.20
                        g_vel_tol = 0.25 if grip_cmd > 0.5 else 0.20
                        tcp_arrived = bool(
                            otg.is_at_target(
                                target_pose,
                                pos_tol_m=g_pos_tol,
                                rot_tol_rad=g_rot_tol,
                                vel_tol_mps=g_vel_tol,
                                measured_tcp=cur_tcp,
                            )
                        )
                    if tcp_arrived:
                        grip_actuate_s += dt_s
                        open_reached = (grip_cmd > 0.5) and (
                            cur_gw >= (config.gripper_open_width_m - config.gripper_open_tol_m)
                        )
                        stalled = grip_stable_s >= config.gripper_stall_confirm_s
                        if grip_actuate_s >= config.gripper_min_settle_s and (open_reached or stalled):
                            phase_converged = True
                            break
                        if grip_actuate_s >= config.gripper_timeout_s:
                            break
                else:
                    if is_loaded_descend and touchdown_s >= config.touchdown_confirm_s:
                        # Compliant placement touch-down: held object settled gently onto support surface!
                        phase_converged = True
                        break
                    if is_mech_stop_candidate and mech_stop_s >= 0.35:
                        # Guarded push/slide/articulated motion reached physical mechanical end-stop!
                        phase_converged = True
                        if holding_state is not None:
                            holding_state["mechanical_stop"] = True
                            if rem_dist_now > SHORT_STOP_THRESHOLD_M:
                                holding_state["had_short_stop_settle"] = True
                        break
                    pos_tol = 0.015 if speed_lbl == "fast" else (0.008 if speed_lbl == "precise" else 0.012)
                    rot_tol = 0.14 if speed_lbl == "fast" else 0.09
                    vel_tol = 0.18 if speed_lbl == "fast" else 0.10
                    if ((step_i + 1) * dt_s) >= (2.0 * dt_s) and otg.is_at_target(
                        target_pose,
                        pos_tol_m=pos_tol,
                        rot_tol_rad=rot_tol,
                        vel_tol_mps=vel_tol,
                        measured_tcp=cur_tcp,
                    ):
                        phase_converged = True
                        break
            elif conv_tracker is not None and hasattr(env, "_get_tcp_pos_and_mat"):
                if prefetch_handle is not None or not _should_trigger_prefetch(est_steps - 1, est_steps):
                    try:
                        p_now, R_now = env._get_tcp_pos_and_mat()
                        if conv_tracker.check_converged(p_now, R_now, cur_gw, step_i):
                            break
                    except Exception:
                        pass

        # End-of-phase convergence verification (non-converged OTG timeout is NOT silent completion!)
        hud_state.otg_arc_3d = None
        if use_otg and not phase_converged and config.enable_watchdog:
            final_tcp = _get_robot_tcp(None, env)
            rem_dist = float(np.linalg.norm(np.asarray(final_tcp[:3]) - np.asarray(target_pose[:3])))
            if is_gripper_phase or rem_dist > 0.050:
                reason = (
                    f"Phase '{pname}' timed out without convergence "
                    f"(tcp_arrived={tcp_arrived}, rem_dist={rem_dist:.3f}m, "
                    f"grip_actuate_s={grip_actuate_s:.2f}s, grip_stable_s={grip_stable_s:.2f}s)"
                )
                hud_state.aborted_phase = pname
                hud_state.gateway_status = "WATCHDOG: EARLY_STOP_TIMEOUT"
                hud_state.gateway_detail = reason
                hud_state.gateway_level = "alert"
                hud_state.watchdog_saves += 1
                hud_state.episode_status = "RECOVERY"
                if events is not None:
                    events.append({
                        "event": "EARLY_STOP_TIMEOUT",
                        "turn": turn,
                        "phase": pname,
                        "tcp_arrived": tcp_arrived,
                        "rem_dist_m": round(rem_dist, 4),
                        "step": step_counter[0],
                        "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                    })
                return (
                    {
                        "status": "EARLY_STOP_TIMEOUT",
                        "completed_phases": list(completed),
                        "aborted_phase": pname,
                        "reason": reason,
                    },
                    prefetch_handle,
                    turn_sim_steps,
                )

        # End-of-phase hard proprioceptive verification: Empty-Grasp / Slip Watchdog!
        cur_gw = _get_gripper_width(None, env)
        expect_hold_now = bool(phase.get("expect_holding", False)) or monitor_midtransit_drop
        if config.enable_watchdog and expect_hold_now and cur_gw < empty_grasp_w:
            if holding_state is not None:
                holding_state["verified"] = False
            aborted_name = (
                next_phase_name_hint
                if (pname_l == "grasp" and next_phase_name_hint)
                else ("lift" if pname_l == "grasp" else pname)
            )
            comp_out = list(completed)
            if pname_l == "grasp":
                comp_out.append(pname)
            reason = (
                f"expect_holding=true but gripper closed to {cur_gw:.4f}m "
                f"(< {empty_grasp_w:.4f}m threshold)"
            )
            hud_state.completed_phases = list(comp_out)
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
                    "wall_ms": round((time.perf_counter() - ep_start_ts) * 1000.0, 2),
                })
            return (
                {
                    "status": "EARLY_STOP_EMPTY_GRASP",
                    "completed_phases": comp_out,
                    "aborted_phase": aborted_name,
                    "reason": reason,
                },
                prefetch_handle,
                turn_sim_steps,
            )

        if holding_state is not None:
            if pname_l == "grasp" and grip_cmd < 0.3 and bool(phase.get("expect_holding", False)) and cur_gw >= 0.006:
                holding_state["verified"] = True
                holding_state["gw_at_grasp"] = float(cur_gw)
            elif grip_cmd > 0.5:
                holding_state["verified"] = False
                holding_state["gw_at_grasp"] = 0.0

        if prefetch_handle is not None:
            prefetch_handle.motion_end_ts = time.perf_counter()
            prefetch_handle.motion_end_hud_ov_s = hud_overhead_ref[0] if hud_overhead_ref is not None else 0.0

        return None, prefetch_handle, turn_sim_steps
    finally:
        if track_task is not None and not track_task.done():
            track_task.cancel()
            try:
                await track_task
            except (asyncio.CancelledError, Exception):
                pass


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
    z_min: float = DEFAULT_Z_TABLE_SAFE,
    otg: Any = None,
    ctrl_state: Any = None,
    scene_3d: Optional[Sequence[Dict[str, Any]]] = None,
    step_hook: Optional[Callable[..., Any]] = None,
    events: Optional[List[Dict[str, Any]]] = None,
    hud_overhead_ref: Optional[List[float]] = None,
    first_cmd_ts_ref: Optional[List[Optional[float]]] = None,
    hotswap_stats_ref: Optional[Dict[str, float]] = None,
    allow_prefetch: bool = True,
) -> Tuple[Dict[str, Any], Optional[_PrefetchHandle], int]:
    """Execute a pre-validated list of phases sequentially with Watchdog, C2 OTG, and Lookahead Prefetch."""
    completed: List[str] = []
    prefetch_handle: Optional[_PrefetchHandle] = None
    turn_sim_steps = 0
    empty_grasp_w = (
        config.empty_grasp_width
        if config.empty_grasp_width is not None
        else float(getattr(env, "empty_grasp_width", DEFAULT_EMPTY_GRASP_WIDTH))
    )

    # Identify visual target object for mid-flight hot-swap tracking
    hs_ctx: Optional[_HotSwapContext] = None
    holding_state: Dict[str, Any] = {"verified": False, "gw_at_grasp": 0.0}
    init_gw_turn = _get_gripper_width(None, env)
    if 0.006 <= init_gw_turn < 0.072:
        holding_state["verified"] = True
        holding_state["gw_at_grasp"] = float(init_gw_turn)
    if config.enable_midflight_hotswap and scene_3d:
        ref_phase = next(
            (p for p in phases if str(p.get("name", "")).lower() in ("grasp", "approach")),
            phases[0] if phases else None,
        )
        if ref_phase is not None and "tcp_pose" in ref_phase:
            hs_ctx = _match_visual_target(scene_3d, ref_phase["tcp_pose"])

    for idx, raw_phase in enumerate(phases):
        phase = _apply_hotswap_to_downstream_phase(raw_phase, hs_ctx)
        phases[idx] = phase
        next_hint = str(phases[idx + 1].get("name", "")) if idx + 1 < len(phases) else None
        is_last = idx == len(phases) - 1

        abort_receipt, pf, p_steps = await _execute_single_phase(
            env=env,
            phase=phase,
            phase_idx=idx,
            total_phases_hint=len(phases),
            completed=completed,
            next_phase_name_hint=next_hint,
            is_final_phase_fn=(lambda _last=is_last: _last),
            can_prefetch_fn=(lambda: allow_prefetch),
            perception=perception,
            vlm_client=vlm_client,
            belief=belief,
            task_instruction=task_instruction,
            turn=turn,
            step_counter=step_counter,
            config=config,
            system_prompt=system_prompt,
            tools=tools,
            select_effort_fn=select_effort_fn,
            hud=hud,
            hud_state=hud_state,
            ep_start_ts=ep_start_ts,
            z_min=z_min,
            empty_grasp_w=empty_grasp_w,
            otg=otg,
            ctrl_state=ctrl_state,
            hs_ctx=hs_ctx,
            step_hook=step_hook,
            events=events,
            hud_overhead_ref=hud_overhead_ref,
            first_cmd_ts_ref=first_cmd_ts_ref,
            hotswap_stats_ref=hotswap_stats_ref,
            holding_state=holding_state,
            prev_scene_3d=list(scene_3d) if scene_3d else None,
        )
        turn_sim_steps += p_steps
        if pf is not None:
            prefetch_handle = pf
        if abort_receipt is not None:
            if holding_state.get("had_short_stop_settle"):
                abort_receipt["had_short_stop_settle"] = True
            return abort_receipt, prefetch_handle, turn_sim_steps

        completed.append(str(phase.get("name", "move")))
        if hs_ctx is not None and str(phase.get("name", "")).lower() == "grasp":
            hs_ctx.passed_grasp_stage = True
        hud_state.completed_phases = list(completed)

    ok_receipt: Dict[str, Any] = {
        "status": "OK",
        "completed_phases": completed,
    }
    if holding_state.get("mechanical_stop"):
        ok_receipt["mechanical_stop"] = True
    if holding_state.get("had_short_stop_settle"):
        ok_receipt["had_short_stop_settle"] = True
    return ok_receipt, prefetch_handle, turn_sim_steps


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
    disturbance_callback: Optional[Callable[..., Any]] = None,
    intent_override_channel: Optional[Any] = None,
    intent_override_callback: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
) -> EpisodeResult:
    """Run one complete zero-oracle Skydive-RUA v4 streaming episode and return telemetry."""
    cfg = config or HarnessConfig()
    if cfg.enable_async_3clock:
        return await run_episode_async_3clock(
            env, perception, vlm_client, task_instruction, cfg, hud, tools=tools,
            disturbance_callback=disturbance_callback or step_hook,
            intent_override_channel=intent_override_channel,
            intent_override_callback=intent_override_callback,
        )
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
    control_hz = float(getattr(env, "control_freq", 1.0 / max(cfg.otg_dt, 1e-3)))
    project_fn = getattr(env, "project_3d_to_agentview", None)

    # Initialize persistent C2 SmoothHotSwapOTG servo once with calibrated SafetyEnvelope
    otg: Any = None
    ctrl_state: Any = None
    if cfg.enable_otg_servo and SmoothHotSwapOTG is not None and SharedControlState is not None:
        init_obs_cal = _get_planning_obs(env, render_wrist=False, render_depth=False)
        init_tcp = _get_robot_tcp(init_obs_cal, env)
        init_gw = _get_gripper_width(init_obs_cal, env)
        safety_env = _build_safety_envelope(init_obs_cal, env, z_min)
        otg_cfg_kwargs: Dict[str, Any] = {
            "v_max": cfg.otg_v_max,
            "a_max": cfg.otg_a_max,
            "j_max": cfg.otg_j_max,
            "max_plant_lead_m": cfg.otg_max_plant_lead_m,
        }
        if safety_env is not None and "safety" in inspect.signature(OTGConfig).parameters:
            otg_cfg_kwargs["safety"] = safety_env
        otg = SmoothHotSwapOTG(OTGConfig(**otg_cfg_kwargs))
        otg.reset(init_tcp)
        ctrl_state = SharedControlState(
            target_tcp=list(init_tcp),
            target_gripper=1.0 if init_gw > 0.04 else -1.0,
            speed_scale=1.0,
            phase_name="init",
        )

    belief = f"Task: {task_instruction}. No steps completed yet."
    consecutive_failures = 0
    consec_query_turns = 0
    queried_points_buf: List[Dict[str, Any]] = []
    prev_scene_3d: List[Dict[str, Any]] = []
    last_receipt: Dict[str, Any] = {"status": "INIT"}
    prefetched: Optional[_PrefetchHandle] = None
    prev_key_image: Any = None

    step_counter = [0]
    hud_overhead_ref = [0.0]
    ep_start_ts = time.perf_counter()
    turn_records: List[TurnTelemetry] = []
    init_av_rgb_v4: Optional[np.ndarray] = None
    last_target_xyz_v4: Optional[List[float]] = None
    events: List[Dict[str, Any]] = []

    preview_rejections = 0
    watchdog_empty_grasp_count = 0
    watchdog_collision_count = 0
    lookahead_triggers = 0
    lookahead_hits = 0
    lookahead_cancels = 0
    streaming_liftoff_turns = 0
    stream_abort_count = 0
    total_midflight_hotswaps = 0
    minimal_tier_turns = 0
    low_tier_turns = 0
    high_tier_turns = 0

    sim_oracle_allowed = bool(getattr(env, "allow_sim_oracle", False))
    perception_mode = str(
        getattr(perception, "perception_mode", "oracle" if sim_oracle_allowed else "visual_rgbd")
    )

    agent_declared_success = False
    finish_status = "max_turns_reached"
    finish_reason = "Reached max_turns without finish_task or end_after_macro."

    hud_state = HUDState(
        task_instruction=task_instruction,
        perception_mode=perception_mode,
        sim_oracle_allowed=sim_oracle_allowed,
        empty_grasp_threshold_m=empty_grasp_w,
        belief=belief,
    )

    def _rel_ms(ts: float) -> float:
        return round((ts - ep_start_ts) * 1000.0, 2)

    try:
        for turn in range(cfg.max_turns):
            turn_start_ts = time.perf_counter()
            hud_state.turn = turn + 1
            hud_state.sim_step = step_counter[0]
            hud_state.elapsed_wall_s = max(0.0, turn_start_ts - ep_start_ts - hud_overhead_ref[0])
            hud_state.consecutive_failures = consecutive_failures
            hud_state.last_receipt_status = str(last_receipt.get("status", "INIT"))
            hud_state.last_receipt_reason = str(last_receipt.get("reason", ""))

            t_rec = TurnTelemetry(turn=turn + 1, t_obs_ms=_rel_ms(turn_start_ts))
            annotated_imgs_for_hud: Any = None
            obs_cur: Any = None
            scene_3d: List[Dict[str, Any]] = []
            plan: Any = None
            effort = "low"
            base_pause_ms = 0.0
            streamed_executed = False
            receipt: Dict[str, Any] = {"status": "OK", "completed_phases": []}
            next_prefetch: Optional[_PrefetchHandle] = None
            turn_steps = 0
            proposed_belief = ""

            # Prevent infinite query_3d_point loops: after 3 consecutive queries, omit query_3d_point for this turn
            turn_tools = tools
            if tools is not None and consec_query_turns >= 3:
                filtered_tools = [t for t in tools if isinstance(t, dict) and t.get("name") != "query_3d_point"]
                if filtered_tools:
                    turn_tools = filtered_tools

            # ==============================================================
            # PATH A: SSE First-Phase Streaming Liftoff (`vlm_client.stream_phases`)
            # ==============================================================
            can_stream = (
                cfg.enable_streaming_liftoff
                and prefetched is None
                and hasattr(vlm_client, "stream_phases")
            )
            if can_stream:
                want_wrist = (turn > 0) or (last_receipt.get("status", "INIT") != "INIT")
                obs_cur = _get_planning_obs(env, render_wrist=want_wrist, render_depth=True)
                _sync_otg_safety_envelope(otg, obs_cur, env, z_min)
                scene_3d, annotated_imgs, perc_ms = _run_perception(
                    perception,
                    obs_cur,
                    enable_active_3d=cfg.enable_active_3d,
                    task_instruction=task_instruction,
                )
                if cfg.enable_active_3d:
                    annotated_imgs = _ensure_candidate_crops(annotated_imgs, obs_cur, scene_3d, perception)
                annotated_imgs_for_hud = annotated_imgs
                hud_state.sam_masks = (
                    None
                    if hasattr(perception, "_render_som_and_contours")
                    else (getattr(perception, "last_masks", None) or getattr(perception, "last_sam_masks", None))
                )
                hud_state.affordance_vectors = _extract_affordance_vectors(scene_3d)

                if cfg.force_effort in ("minimal", "none", "low", "medium", "high"):
                    effort = cfg.force_effort
                elif cfg.enable_escalation:
                    effort = effort_selector(turn, consecutive_failures, last_receipt)
                else:
                    effort = effort_selector(turn, 0, {"status": "INIT"})

                hud_state.reasoning_effort = effort
                hud_state.perception_ms = perc_ms
                hud_state.lookahead_used = False

                vlm_req_ts = time.perf_counter()
                t_rec.t_vlm_req_ms = _rel_ms(vlm_req_ts)
                t_rec.perception_ms = round(perc_ms, 2)

                _cur_av = obs_cur.get("agentview_rgb") if isinstance(obs_cur, dict) else None
                if init_av_rgb_v4 is None and _cur_av is not None and hasattr(_cur_av, "copy"):
                    init_av_rgb_v4 = _cur_av.copy()
                _diff_img_v4 = prev_key_image
                if cfg.enable_before_after_diff and turn >= 2 and init_av_rgb_v4 is not None and _cur_av is not None:
                    try:
                        from visual_perception import build_before_after_diff_crop
                        _focus_v4 = last_target_xyz_v4
                        if _focus_v4 is None and turn_records and turn_records[-1].phases:
                            _focus_v4 = turn_records[-1].phases[-1].get("tcp_pose", [0, 0, 0])[:3]
                        _cam_v4 = (obs_cur.get("cameras") or {}).get("third_person") if isinstance(obs_cur, dict) else None
                        _tile_v4 = build_before_after_diff_crop(init_av_rgb_v4, _cur_av, focus_xyz=_focus_v4, cam_meta=_cam_v4)
                        if _tile_v4 is not None:
                            _diff_img_v4 = _tile_v4
                    except Exception:
                        pass
                turn_receipt = dict(last_receipt)
                if prev_scene_3d and scene_3d and last_receipt.get("status", "INIT") != "INIT":
                    s_deltas = _compute_scene_deltas(prev_scene_3d, scene_3d)
                    if s_deltas:
                        turn_receipt["scene_deltas"] = s_deltas
                if scene_3d:
                    prev_scene_3d = list(scene_3d)

                stream_handle = _start_vlm_stream(
                    vlm_client,
                    system_prompt=system_prompt,
                    tools=turn_tools,
                    belief=belief,
                    receipt=turn_receipt,
                    scene_3d=scene_3d,
                    robot_tcp=_get_robot_tcp(obs_cur, env),
                    gripper_width_m=_get_gripper_width(obs_cur, env),
                    step=step_counter[0],
                    turn=turn,
                    task_instruction=task_instruction,
                    images=annotated_imgs,
                    reasoning_effort=effort,
                    max_tokens=cfg.max_tokens,
                    prev_key_image=_diff_img_v4,
                )

                if isinstance(annotated_imgs, dict) and "third_person" in annotated_imgs:
                    prev_key_image = annotated_imgs["third_person"]

                # Await Phase 0 arrival (or None if tool is finish_task / query_3d_point / error)
                first_ev = await stream_handle.phase_queue.get()
                if first_ev is not None:
                    streamed_executed = True
                    streaming_liftoff_turns += 1
                    t_rec.streaming_liftoff_used = True
                    t_rec.otg_servo_used = bool(otg is not None)

                    first_phase_ts = time.perf_counter()
                    t_rec.t_first_phase_ms = _rel_ms(first_phase_ts)
                    events.append({
                        "event": "STREAM_PHASE0_ARRIVED",
                        "turn": turn + 1,
                        "arrival_ms": round((first_phase_ts - vlm_req_ts) * 1000.0, 2),
                        "wall_ms": _rel_ms(first_phase_ts),
                    })

                    streamed_phases: List[Dict[str, Any]] = []
                    completed_stream: List[str] = []
                    total_preview_ms = 0.0
                    total_queue_wait_ms = 0.0
                    stream_aborted = False
                    stream_eof = False
                    pending_ev: Any = None
                    has_pending = False
                    first_cmd_ts_ref: List[Optional[float]] = [None]
                    hotswap_stats: Dict[str, float] = {"count": 0.0, "reaction_ms": 0.0}
                    stream_holding_state: Dict[str, Any] = {"verified": False, "gw_at_grasp": 0.0}
                    cur_gw_init = _get_gripper_width(obs_cur, env)
                    if 0.006 <= cur_gw_init < 0.072:
                        stream_holding_state["verified"] = True
                        stream_holding_state["gw_at_grasp"] = float(cur_gw_init)
                    hs_ctx = (
                        _match_visual_target(scene_3d, first_ev.phase["tcp_pose"])
                        if (cfg.enable_midflight_hotswap and scene_3d and "tcp_pose" in first_ev.phase)
                        else None
                    )

                    def _peek_queue_nonblocking() -> None:
                        nonlocal stream_eof, pending_ev, has_pending
                        if stream_eof or has_pending:
                            return
                        try:
                            nxt = stream_handle.phase_queue.get_nowait()
                            if nxt is None:
                                stream_eof = True
                            else:
                                pending_ev = nxt
                                has_pending = True
                        except asyncio.QueueEmpty:
                            pass

                    exec_t0 = time.perf_counter()
                    hud_ov_stream_start = hud_overhead_ref[0]
                    cur_ev: Any = first_ev

                    try:
                        while cur_ev is not None:
                            if len(streamed_phases) >= max(1, int(cfg.max_phases_per_turn)):
                                stream_handle.abort()
                                stream_aborted = True
                                break

                            phase_dict = _apply_hotswap_to_downstream_phase(dict(cur_ev.phase), hs_ctx)
                            # Refine hs_ctx if Phase 0 was distant and a later grasp phase reveals exact target
                            if (
                                hs_ctx is None
                                and cfg.enable_midflight_hotswap
                                and scene_3d
                                and str(phase_dict.get("name", "")).lower() in ("approach", "grasp")
                                and "tcp_pose" in phase_dict
                            ):
                                hs_ctx = _match_visual_target(scene_3d, phase_dict["tcp_pose"])

                            # Incremental Gateway Preview (<= 1ms per phase)
                            p_err: Optional[str] = None
                            p_ms = 0.0
                            if cfg.enable_preview and hasattr(env, "gateway_preview"):
                                p_err, p_ms = _run_gateway_preview(
                                    env, [phase_dict], z_min=cfg.z_table_safe, max_phases=cfg.max_phases_per_turn
                                )
                            total_preview_ms += p_ms
                            if p_err:
                                stream_handle.abort()
                                stream_aborted = True
                                preview_rejections += 1
                                receipt = {
                                    "status": "PREVIEW_REJECTED",
                                    "completed_phases": list(completed_stream),
                                    "aborted_phase": str(phase_dict.get("name", "move")),
                                    "reason": p_err,
                                }
                                hud_state.preview_rejects = preview_rejections
                                hud_state.gateway_status = f"STREAM PREVIEW REJECTED ({p_ms:.1f}ms)"
                                hud_state.gateway_detail = p_err
                                hud_state.gateway_level = "alert"
                                break

                            streamed_phases.append(phase_dict)
                            hud_state.phases = list(streamed_phases)
                            hud_state.completed_phases = list(completed_stream)
                            if len(streamed_phases) == 1:
                                # Sync OTG to current resting pose (and clear any prior safety latch) on fresh admitted turn
                                if otg is not None:
                                    if getattr(otg, "safety_latched", False) and hasattr(otg, "reset_safety_latch"):
                                        otg.reset_safety_latch()
                                    otg.reset(_get_robot_tcp(None, env))
                                hud_state.gateway_status = f"STREAM LIFTOFF ({(first_phase_ts - vlm_req_ts)*1000:.0f}ms)"
                                hud_state.gateway_detail = "Phase 0 flying while Phases 1..N decode in-flight!"
                                hud_state.gateway_level = "prefetch"

                            def _can_stream_prefetch() -> bool:
                                if not cfg.enable_lookahead or (turn + 1) >= cfg.max_turns:
                                    return False
                                if not (stream_eof and not has_pending and stream_handle.final_plan.done()):
                                    return False
                                try:
                                    fp = stream_handle.final_plan.result()
                                    f_args = getattr(fp, "args", None) or {}
                                    if bool(f_args.get("end_after_macro", False) or f_args.get("finish_if_clean", False)):
                                        return False
                                except Exception:
                                    return False
                                return True

                            # Execute phase immediately while remaining phases decode in background!
                            abort_rec, pf, p_steps = await _execute_single_phase(
                                env=env,
                                phase=phase_dict,
                                phase_idx=len(streamed_phases) - 1,
                                total_phases_hint=len(streamed_phases) + (0 if stream_eof else 1),
                                completed=completed_stream,
                                next_phase_name_hint=(
                                    str(pending_ev.phase.get("name", "")) if (has_pending and pending_ev is not None) else None
                                ),
                                is_final_phase_fn=(lambda: stream_eof and not has_pending),
                                can_prefetch_fn=_can_stream_prefetch,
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
                                z_min=z_min,
                                empty_grasp_w=empty_grasp_w,
                                otg=otg,
                                ctrl_state=ctrl_state,
                                hs_ctx=hs_ctx,
                                step_hook=step_hook,
                                events=events,
                                hud_overhead_ref=hud_overhead_ref,
                                first_cmd_ts_ref=first_cmd_ts_ref,
                                hotswap_stats_ref=hotswap_stats,
                                holding_state=stream_holding_state,
                                on_tick_yield=_peek_queue_nonblocking,
                                prev_scene_3d=prev_scene_3d,
                            )
                            turn_steps += p_steps
                            if pf is not None:
                                next_prefetch = pf
                            if abort_rec is not None:
                                # Cooperative SSE abort right when Watchdog fires!
                                if not stream_eof:
                                    stream_handle.abort()
                                    stream_aborted = True
                                    events.append({
                                        "event": "STREAM_ABORTED_BY_WATCHDOG",
                                        "turn": turn + 1,
                                        "status": abort_rec.get("status"),
                                        "wall_ms": _rel_ms(time.perf_counter()),
                                    })
                                receipt = abort_rec
                                break

                            completed_stream.append(str(phase_dict.get("name", "move")))
                            if hs_ctx is not None and str(phase_dict.get("name", "")).lower() == "grasp":
                                hs_ctx.passed_grasp_stage = True
                            hud_state.completed_phases = list(completed_stream)

                            # Fetch next streamed phase (either already buffered or await arrival)
                            if has_pending:
                                cur_ev = pending_ev
                                pending_ev = None
                                has_pending = False
                            elif stream_eof:
                                cur_ev = None
                            else:
                                q_t0 = time.perf_counter()
                                cur_ev = await stream_handle.phase_queue.get()
                                total_queue_wait_ms += (time.perf_counter() - q_t0) * 1000.0
                                if cur_ev is None:
                                    stream_eof = True

                        if receipt.get("status") == "OK":
                            receipt = {
                                "status": "OK",
                                "completed_phases": completed_stream,
                            }
                            if stream_holding_state.get("mechanical_stop"):
                                receipt["mechanical_stop"] = True
                        if stream_holding_state.get("had_short_stop_settle"):
                            receipt["had_short_stop_settle"] = True
                    finally:
                        if not stream_eof and not stream_handle.final_plan.done():
                            # Ensure aborted stream cleans up cleanly if an exception occurred
                            if receipt.get("status") != "OK":
                                stream_handle.abort()
                                stream_aborted = True

                    exec_end_ts = time.perf_counter()
                    # Await final_plan for full usage, subgoal, updated_belief, and end_after_macro
                    plan = await stream_handle.final_plan
                    await_done_ts = time.perf_counter()
                    exec_hud_ov = hud_overhead_ref[0] - hud_ov_stream_start

                    # Cat-C14: Use true producer-side decode completion timestamp (never inflated by motion tail!)
                    prod_done_raw = getattr(stream_handle, "decode_done_monotonic", None)
                    if prod_done_raw is None:
                        prod_done_raw = getattr(plan, "decode_done_monotonic", None)
                    if prod_done_raw is not None and float(prod_done_raw) >= vlm_req_ts:
                        vlm_done_producer_ts = float(prod_done_raw)
                    else:
                        client_lat_s = max(0.0, float(getattr(plan, "latency_ms", 0.0) or 0.0)) / 1000.0
                        vlm_done_producer_ts = (
                            min(await_done_ts, vlm_req_ts + client_lat_s) if client_lat_s > 0.0 else await_done_ts
                        )

                    t_rec.t_vlm_done_ms = _rel_ms(vlm_done_producer_ts)
                    t_rec.vlm_wall_ms = round(max(0.0, (vlm_done_producer_ts - vlm_req_ts) * 1000.0), 2)
                    t_rec.vlm_client_ms = round(float(getattr(plan, "latency_ms", 0.0) or 0.0), 2)
                    t_rec.vlm_ttft_ms = round(float(getattr(plan, "ttft_ms", 0.0) or 0.0), 2)
                    t_rec.preview_ms = round(total_preview_ms, 2)
                    t_rec.streaming_queue_wait_ms = round(total_queue_wait_ms, 2)

                    if first_cmd_ts_ref[0] is not None:
                        t_rec.t_first_cmd_ms = _rel_ms(first_cmd_ts_ref[0])
                        t_rec.ttfa_ms = round((first_cmd_ts_ref[0] - vlm_req_ts) * 1000.0, 2)
                        ov_start = max(first_cmd_ts_ref[0], first_phase_ts)
                        ov_end = min(exec_end_ts, vlm_done_producer_ts)
                        raw_ov_ms = max(0.0, (ov_end - ov_start) * 1000.0)
                        t_rec.streaming_decode_hidden_ms = round(
                            max(0.0, raw_ov_ms - total_queue_wait_ms - exec_hud_ov * 1000.0),
                            2,
                        )
                        t_rec.visible_pause_ms = round(perc_ms + t_rec.ttfa_ms + total_queue_wait_ms, 2)
                    else:
                        # Phase 0 was rejected before any actuator command was sent
                        t_rec.t_first_cmd_ms = None
                        t_rec.ttfa_ms = None
                        t_rec.streaming_decode_hidden_ms = 0.0
                        t_rec.visible_pause_ms = round(perc_ms + (await_done_ts - vlm_req_ts) * 1000.0 + total_preview_ms, 2)

                    t_rec.exec_wall_ms = round(max(0.0, (exec_end_ts - exec_t0 - exec_hud_ov) * 1000.0), 2)
                    t_rec.stream_aborted = bool(stream_aborted or getattr(plan, "aborted", False))
                    if t_rec.stream_aborted:
                        stream_abort_count += 1
                    t_rec.midflight_hotswaps = int(hotswap_stats["count"])
                    t_rec.midflight_reaction_ms = round(float(hotswap_stats["reaction_ms"]), 2)
                    total_midflight_hotswaps += t_rec.midflight_hotswaps

                    plan_args = getattr(plan, "args", None) or {}
                    t_rec.tool = str(getattr(plan, "tool", "execute_trajectory") or "execute_trajectory")
                    t_rec.subgoal_summary = str(plan_args.get("subgoal_summary", "") or "")
                    t_rec.num_phases_planned = len(streamed_phases)
                    t_rec.phases = streamed_phases
                    proposed_belief = str(plan_args.get("updated_belief", "") or "").strip()
                    hud_state.subgoal_summary = t_rec.subgoal_summary
                    if not bool(getattr(plan, "parse_ok", True)) and not t_rec.stream_aborted and receipt.get("status") == "OK":
                        receipt = {
                            "status": "PARSE_ERROR",
                            "completed_phases": list(completed_stream),
                            "reason": str(plan_args.get("error", "Streamed plan failed final validation.")),
                        }
                else:
                    # Stream produced no phases (finish_task, query_3d_point, or parse error)
                    plan = await stream_handle.final_plan
                    vlm_done_ts = time.perf_counter()
                    t_rec.t_vlm_done_ms = _rel_ms(vlm_done_ts)
                    t_rec.vlm_wall_ms = round((vlm_done_ts - vlm_req_ts) * 1000.0, 2)
                    t_rec.vlm_client_ms = round(float(getattr(plan, "latency_ms", 0.0) or 0.0), 2)
                    t_rec.vlm_ttft_ms = round(float(getattr(plan, "ttft_ms", 0.0) or 0.0), 2)
                    base_pause_ms = perc_ms + t_rec.vlm_wall_ms

            # ==============================================================
            # PATH B: Prefetched or Synchronous Batch VLM Plan
            # ==============================================================
            elif prefetched is not None:
                await_start_ts = time.perf_counter()
                await_ov = hud_overhead_ref[0]
                motion_tail_ms = max(
                    0.0,
                    ((await_start_ts - prefetched.dispatch_ts) - (await_ov - prefetched.dispatch_hud_ov_s)) * 1000.0,
                )
                plan = await prefetched.task
                vlm_done_ts = time.perf_counter()
                await_wait_ms = (vlm_done_ts - await_start_ts) * 1000.0
                vlm_wall_ms = (vlm_done_ts - prefetched.dispatch_ts) * 1000.0
                vlm_client_ms = float(getattr(plan, "latency_ms", 0.0) or 0.0)
                vlm_ttft_ms = float(getattr(plan, "ttft_ms", 0.0) or 0.0)
                hidden_ms = max(0.0, min(motion_tail_ms, vlm_wall_ms - await_wait_ms))

                effort = str(getattr(plan, "effort", prefetched.effort) or prefetched.effort)
                t_rec.t_vlm_req_ms = _rel_ms(prefetched.dispatch_ts)
                t_rec.t_vlm_done_ms = _rel_ms(vlm_done_ts)
                t_rec.perception_ms = round(prefetched.perception_ms, 2)
                t_rec.vlm_wall_ms = round(vlm_wall_ms, 2)
                t_rec.vlm_client_ms = round(vlm_client_ms, 2)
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
                obs_cur = _get_planning_obs(env, render_wrist=True, render_depth=False)
            else:
                want_wrist = (turn > 0) or (last_receipt.get("status", "INIT") != "INIT")
                obs_cur = _get_planning_obs(env, render_wrist=want_wrist, render_depth=True)
                _sync_otg_safety_envelope(otg, obs_cur, env, z_min)
                scene_3d, annotated_imgs, perc_ms = _run_perception(
                    perception,
                    obs_cur,
                    enable_active_3d=cfg.enable_active_3d,
                    task_instruction=task_instruction,
                )
                if cfg.enable_active_3d:
                    annotated_imgs = _ensure_candidate_crops(annotated_imgs, obs_cur, scene_3d, perception)
                annotated_imgs_for_hud = annotated_imgs
                hud_state.sam_masks = (
                    None
                    if hasattr(perception, "_render_som_and_contours")
                    else (getattr(perception, "last_masks", None) or getattr(perception, "last_sam_masks", None))
                )
                hud_state.affordance_vectors = _extract_affordance_vectors(scene_3d)

                if cfg.force_effort in ("minimal", "none", "low", "medium", "high"):
                    effort = cfg.force_effort
                elif cfg.enable_escalation:
                    effort = effort_selector(turn, consecutive_failures, last_receipt)
                else:
                    effort = effort_selector(turn, 0, {"status": "INIT"})

                hud_state.reasoning_effort = effort
                hud_state.perception_ms = perc_ms
                hud_state.lookahead_used = False

                vlm_req_ts = time.perf_counter()
                t_rec.t_vlm_req_ms = _rel_ms(vlm_req_ts)
                turn_receipt = dict(last_receipt)
                if prev_scene_3d and scene_3d and last_receipt.get("status", "INIT") != "INIT":
                    s_deltas = _compute_scene_deltas(prev_scene_3d, scene_3d)
                    if s_deltas:
                        turn_receipt["scene_deltas"] = s_deltas
                if scene_3d:
                    prev_scene_3d = list(scene_3d)
                plan = await _invoke_vlm(
                    vlm_client,
                    system_prompt=system_prompt,
                    tools=turn_tools,
                    belief=belief,
                    receipt=turn_receipt,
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
                vlm_done_ts = time.perf_counter()
                t_rec.t_vlm_done_ms = _rel_ms(vlm_done_ts)
                vlm_wall_ms = (vlm_done_ts - vlm_req_ts) * 1000.0
                vlm_client_ms = float(getattr(plan, "latency_ms", 0.0) or 0.0)
                vlm_ttft_ms = float(getattr(plan, "ttft_ms", 0.0) or 0.0)

                t_rec.perception_ms = round(perc_ms, 2)
                t_rec.vlm_wall_ms = round(vlm_wall_ms, 2)
                t_rec.vlm_client_ms = round(vlm_client_ms, 2)
                t_rec.vlm_ttft_ms = round(vlm_ttft_ms, 2)
                t_rec.lookahead_hidden_ms = 0.0
                base_pause_ms = perc_ms + vlm_wall_ms

                if isinstance(annotated_imgs, dict) and "third_person" in annotated_imgs:
                    prev_key_image = annotated_imgs["third_person"]

            # Populate VLM usage & routing stats
            t_rec.reasoning_effort = effort
            if effort in ("medium", "high"):
                high_tier_turns += 1
            elif effort in ("minimal", "none"):
                minimal_tier_turns += 1
            else:
                low_tier_turns += 1

            t_rec.prompt_tokens = int(getattr(plan, "prompt_tokens", 0) or 0)
            t_rec.cached_tokens = int(getattr(plan, "cached_tokens", 0) or 0)
            t_rec.completion_tokens = int(getattr(plan, "completion_tokens", 0) or 0)
            if not streamed_executed:
                t_rec.tool = str(getattr(plan, "tool", "") or "")

            hud_state.reasoning_effort = effort
            hud_state.perception_ms = t_rec.perception_ms
            hud_state.vlm_wall_ms = t_rec.vlm_wall_ms
            hud_state.vlm_ttft_ms = t_rec.vlm_ttft_ms
            hud_state.ttfa_ms = float(t_rec.ttfa_ms or 0.0)
            hud_state.lookahead_hidden_ms = t_rec.lookahead_hidden_ms + t_rec.streaming_decode_hidden_ms
            hud_state.prompt_tokens = t_rec.prompt_tokens
            hud_state.cached_tokens = t_rec.cached_tokens

            plan_args = getattr(plan, "args", None) or {}
            parse_ok = bool(getattr(plan, "parse_ok", True))

            if not streamed_executed:
                if not parse_ok or not t_rec.tool:
                    consecutive_failures += 1
                    last_receipt = {
                        "status": "PARSE_ERROR",
                        "reason": str(plan_args.get("error", "Model returned invalid or empty tool call.")),
                    }
                    t_rec.visible_pause_ms = round(base_pause_ms, 2)
                    t_rec.receipt_status = "PARSE_ERROR"
                    t_rec.receipt_reason = last_receipt["reason"]
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)
                    continue

                # ----------------------------------------------------------
                # Handle finish_task and query_3d_point tools
                # ----------------------------------------------------------
                if t_rec.tool == "finish_task":
                    st_val = str(plan_args.get("status", "")).strip().lower()
                    if st_val not in ("success", "failure", "unrecoverable"):
                        consecutive_failures += 1
                        last_receipt = {
                            "status": "PARSE_ERROR",
                            "reason": f"Invalid finish_task status: {plan_args.get('status')!r}",
                        }
                        t_rec.visible_pause_ms = round(base_pause_ms, 2)
                        t_rec.receipt_status = "PARSE_ERROR"
                        t_rec.receipt_reason = last_receipt["reason"]
                        t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                        turn_records.append(t_rec)
                        continue

                    t_rec.visible_pause_ms = round(base_pause_ms, 2)
                    t_rec.receipt_status = "FINISH_TASK"
                    t_rec.receipt_reason = str(plan_args.get("reason", ""))
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)

                    finish_status = st_val
                    finish_reason = str(plan_args.get("reason", ""))
                    agent_declared_success = (st_val == "success")
                    break

                if t_rec.tool == "query_3d_point":
                    q_t0 = time.perf_counter()
                    consec_query_turns += 1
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
                        pt_list = [round(float(x), 4) for x in pt_3d] if pt_3d is not None else None
                        q_entry = {
                            "camera_id": plan_args.get("camera_id", "third_person"),
                            "u": plan_args.get("u"),
                            "v": plan_args.get("v"),
                            "point_3d": pt_list,
                        }
                        queried_points_buf.append(q_entry)
                        if len(queried_points_buf) > 6:
                            queried_points_buf = queried_points_buf[-6:]
                        last_receipt = {
                            "status": "QUERY_OK",
                            **q_entry,
                            "safe_z_min": round(z_min, 4),
                            "consecutive_queries": consec_query_turns,
                            "queried_points": list(queried_points_buf),
                        }
                        if consec_query_turns >= 2:
                            last_receipt["note"] = (
                                "Multiple point queries completed; all recent queried_points are attached above. "
                                "Proceed directly to execute_trajectory."
                            )
                    except Exception as exc:
                        last_receipt = {
                            "status": "QUERY_ERROR",
                            "reason": str(exc),
                            "consecutive_queries": consec_query_turns,
                            "queried_points": list(queried_points_buf),
                        }
                    q_ms = (time.perf_counter() - q_t0) * 1000.0
                    t_rec.visible_pause_ms = round(base_pause_ms + q_ms, 2)
                    t_rec.receipt_status = last_receipt["status"]
                    t_rec.receipt_reason = str(last_receipt.get("reason", ""))
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)
                    continue

                # ----------------------------------------------------------
                # Batch execute_trajectory: Gateway Preview -> Execute
                # ----------------------------------------------------------
                raw_phases = list(plan_args.get("phases") or [])
                if not raw_phases:
                    consecutive_failures += 1
                    last_receipt = {"status": "PREVIEW_REJECTED", "reason": "Empty phases list."}
                    t_rec.visible_pause_ms = round(base_pause_ms, 2)
                    t_rec.receipt_status = "PREVIEW_REJECTED"
                    t_rec.receipt_reason = last_receipt["reason"]
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)
                    continue

                phases = [dict(p) for p in raw_phases[: max(1, int(cfg.max_phases_per_turn))]]
                subgoal = str(plan_args.get("subgoal_summary", "") or "")
                proposed_belief = str(plan_args.get("updated_belief", "") or "").strip()

                t_rec.subgoal_summary = subgoal
                t_rec.num_phases_planned = len(phases)
                t_rec.phases = phases
                t_rec.otg_servo_used = bool(otg is not None)

                hud_state.subgoal_summary = subgoal
                hud_state.phases = phases
                hud_state.completed_phases = []
                hud_state.aborted_phase = None

                preview_err: Optional[str] = None
                preview_ms = 0.0
                if cfg.enable_preview and hasattr(env, "gateway_preview"):
                    preview_err, preview_ms = _run_gateway_preview(
                        env, phases, z_min=cfg.z_table_safe, max_phases=cfg.max_phases_per_turn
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
                    t_rec.belief = belief
                    t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
                    turn_records.append(t_rec)

                    hud_state.preview_rejects = preview_rejections
                    hud_state.gateway_status = f"PREVIEW REJECTED ({preview_ms:.1f}ms)"
                    hud_state.gateway_detail = preview_err
                    hud_state.gateway_level = "alert"
                    if hud is not None:
                        _h0 = time.perf_counter()
                        obs_hud = _get_fast_hud_obs(env)
                        ag_img, wr_img = _render_hud_views(obs_hud, perception=perception, annotated_imgs=annotated_imgs_for_hud)
                        hud_state.robot_tcp = _get_robot_tcp(obs_hud, env)
                        hud_state.gripper_width_m = _get_gripper_width(obs_hud, env)
                        hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=6)
                        hud_overhead_ref[0] += time.perf_counter() - _h0
                    continue

                if not t_rec.lookahead_used:
                    hud_state.gateway_status = f"PREVIEW OK ({preview_ms:.1f}ms)"
                    hud_state.gateway_detail = f"Admitted {len(phases)} phase(s) -> {'C2-OTG' if otg is not None else '40Hz'}"
                    hud_state.gateway_level = "ok"
                if hud is not None:
                    _h0 = time.perf_counter()
                    obs_hud = _get_fast_hud_obs(env)
                    ag_img, wr_img = _render_hud_views(obs_hud, perception=perception, annotated_imgs=annotated_imgs_for_hud)
                    hud_state.robot_tcp = _get_robot_tcp(obs_hud, env)
                    hud_state.gripper_width_m = _get_gripper_width(obs_hud, env)
                    hud_state.active_phase_idx = 0
                    hud_state.active_phase_progress = 0.0
                    hud_state.elapsed_wall_s = max(0.0, _h0 - ep_start_ts - hud_overhead_ref[0])
                    hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=2)
                    if turn == 0:
                        hud.save_snapshot("01_initial_plan")
                    hud_overhead_ref[0] += time.perf_counter() - _h0

                # Sync OTG to current resting pose (and clear any prior safety latch) on fresh admitted turn
                if otg is not None:
                    if getattr(otg, "safety_latched", False) and hasattr(otg, "reset_safety_latch"):
                        otg.reset_safety_latch()
                    otg.reset(_get_robot_tcp(None, env))

                will_end_after_macro = bool(
                    plan_args.get("end_after_macro", False) or plan_args.get("finish_if_clean", False)
                )
                first_cmd_ts_ref = [None]
                hotswap_stats = {"count": 0.0, "reaction_ms": 0.0}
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
                    z_min=z_min,
                    otg=otg,
                    ctrl_state=ctrl_state,
                    scene_3d=scene_3d,
                    step_hook=step_hook,
                    events=events,
                    hud_overhead_ref=hud_overhead_ref,
                    first_cmd_ts_ref=first_cmd_ts_ref,
                    hotswap_stats_ref=hotswap_stats,
                    allow_prefetch=(not will_end_after_macro),
                )
                exec_hud_ov = hud_overhead_ref[0] - hud_ov_before_exec
                t_rec.exec_wall_ms = round(max(0.0, (time.perf_counter() - exec_t0 - exec_hud_ov) * 1000.0), 2)
                if first_cmd_ts_ref[0] is not None:
                    t_rec.t_first_cmd_ms = _rel_ms(first_cmd_ts_ref[0])
                    t_rec.ttfa_ms = round(max(0.0, t_rec.t_first_cmd_ms - t_rec.t_vlm_req_ms), 2)
                t_rec.midflight_hotswaps = int(hotswap_stats["count"])
                t_rec.midflight_reaction_ms = round(float(hotswap_stats["reaction_ms"]), 2)
                total_midflight_hotswaps += t_rec.midflight_hotswaps

            # ==============================================================
            # Post-Execution Receipt Processing (Deferred Belief Commit + end_after_macro)
            # ==============================================================
            consec_query_turns = 0
            queried_points_buf.clear()
            t_rec.sim_steps = turn_steps
            t_rec.receipt_status = str(receipt.get("status", "OK"))
            t_rec.completed_phases = list(receipt.get("completed_phases") or [])
            t_rec.aborted_phase = receipt.get("aborted_phase")
            t_rec.receipt_reason = str(receipt.get("reason", ""))

            if next_prefetch is not None:
                t_rec.lookahead_triggered = True
                lookahead_triggers += 1

            if receipt.get("status") == "OK":
                consecutive_failures = 0
                if proposed_belief:
                    belief = proposed_belief
                    hud_state.belief = belief
                hud_state.episode_status = "RUNNING"
            else:
                consecutive_failures += 1
                if receipt.get("status") in ("EARLY_STOP_EMPTY_GRASP", "EARLY_STOP_OBJECT_DROPPED"):
                    watchdog_empty_grasp_count += 1
                elif receipt.get("status") == "EARLY_STOP_COLLISION":
                    watchdog_collision_count += 1

            # An in-flight observation cannot confirm a short stop.
            clean_macro = receipt.get("status") == "OK" and not receipt.get("had_short_stop_settle")
            if clean_macro:
                prefetched = next_prefetch
            else:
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

            t_rec.belief = belief
            t_rec.t_turn_end_ms = _rel_ms(time.perf_counter())
            last_receipt = receipt
            turn_records.append(t_rec)

            # Real-robot fast termination: clean watchdog-verified end_after_macro (ZERO oracle!)
            end_after_macro = bool(
                plan_args.get("end_after_macro", False) or plan_args.get("finish_if_clean", False)
            )
            if end_after_macro and clean_macro:
                agent_declared_success = True
                if t_rec.completed_phases and str(t_rec.completed_phases[-1]).lower() == "release":
                    dt_settle = 1.0 / float(getattr(env, "control_freq", 1.0 / max(cfg.otg_dt, 1e-3)))
                    extra_s = _run_post_release_gravity_settle(env, _get_robot_tcp(None, env), dt_settle)
                    t_rec.sim_steps += extra_s
                finish_status = "end_after_macro"
                finish_reason = (
                    f"All {len(t_rec.completed_phases)} planned phases completed cleanly with end_after_macro=True."
                )
                break

    finally:
        if prefetched is not None and not prefetched.task.done():
            prefetched.task.cancel()
            try:
                await prefetched.task
            except (asyncio.CancelledError, Exception):
                pass
            lookahead_cancels += 1

    raw_wall_s = time.perf_counter() - ep_start_ts
    hud_ov_s = hud_overhead_ref[0]
    policy_wall_s = max(0.0, raw_wall_s - hud_ov_s)
    sim_motion_s = step_counter[0] / max(control_hz, 1.0)

    hud_info: Optional[Dict[str, Any]] = None
    if hud is not None and cfg.close_hud:
        obs_end = _get_fast_hud_obs(env)
        ag_img, wr_img = _render_hud_views(obs_end, perception=perception)
        hud_state.elapsed_wall_s = policy_wall_s
        hud_state.sim_step = step_counter[0]
        hud_state.robot_tcp = _get_robot_tcp(obs_end, env)
        hud_state.gripper_width_m = _get_gripper_width(obs_end, env)
        if agent_declared_success:
            hud_state.episode_status = "COMPLETE"
            hud_state.gateway_status = f"AGENT COMPLETE ({finish_status})"
            hud_state.gateway_detail = finish_reason
            hud_state.gateway_level = "ok"
        else:
            hud_state.episode_status = "ENDED"
            hud_state.gateway_status = f"EPISODE ENDED ({finish_status})"
            hud_state.gateway_detail = finish_reason
            hud_state.gateway_level = "warn"
        hud.add_frame(ag_img, wr_img, hud_state, project_fn=project_fn, repeat=max(12, hud.fps // 2))
        hud.save_snapshot("final_episode_state")
        hud_info = hud.close()
        hud_info["hud_render_overhead_s"] = round(hud_ov_s, 3)

    return EpisodeResult(
        task_instruction=task_instruction,
        agent_declared_success=agent_declared_success,
        finish_status=finish_status,
        finish_reason=finish_reason,
        total_turns=len(turn_records),
        total_sim_steps=step_counter[0],
        total_wall_s=round(raw_wall_s, 3),
        policy_wall_s=round(policy_wall_s, 3),
        hud_overhead_s=round(hud_ov_s, 3),
        sim_motion_s=round(sim_motion_s, 3),
        low_tier_turns=low_tier_turns,
        high_tier_turns=high_tier_turns,
        minimal_tier_turns=minimal_tier_turns,
        preview_rejections=preview_rejections,
        watchdog_empty_grasp_count=watchdog_empty_grasp_count,
        watchdog_collision_count=watchdog_collision_count,
        lookahead_triggers=lookahead_triggers,
        lookahead_hits=lookahead_hits,
        lookahead_cancels=lookahead_cancels,
        streaming_liftoff_turns=streaming_liftoff_turns,
        stream_abort_count=stream_abort_count,
        total_midflight_hotswaps=total_midflight_hotswaps,
        perception_mode=perception_mode,
        sim_oracle_allowed=sim_oracle_allowed,
        env_success=None,
        strict_finish_success=None,
        config=asdict(cfg),
        turns=[t.to_dict() for t in turn_records],
        hud_info=hud_info,
        events=events,
        **_turn_stats(turn_records, lookahead_hits),
    )


def _turn_stats(turn_records: List[TurnTelemetry], lookahead_hits: int) -> Dict[str, Any]:
    # Preserve cancelled calls in the event history without averaging empty requests.
    measured = [t for t in turn_records if not (
        (t.lookahead_cancelled or (t.lookahead_triggered and t.stream_aborted))
        and not (t.prompt_tokens or t.completion_tokens)
    )]
    if len(measured) != len(turn_records):
        lookahead_hits = sum(t.lookahead_used for t in measured)
    turn_records = measured
    n_t = max(len(turn_records), 1)
    total_prompt_tokens = sum(t.prompt_tokens for t in turn_records)
    total_cached_tokens = sum(t.cached_tokens for t in turn_records)
    cache_ratio = (total_cached_tokens / total_prompt_tokens) if total_prompt_tokens > 0 else 0.0
    total_la_hidden = sum(t.lookahead_hidden_ms for t in turn_records)
    total_stream_hidden = sum(t.streaming_decode_hidden_ms for t in turn_records)
    ttfa_turns = [t.ttfa_ms for t in turn_records if t.ttfa_ms is not None and t.ttfa_ms > 0.0]

    return dict(
        avg_perception_ms=round(sum(t.perception_ms for t in turn_records) / n_t, 2),
        avg_preview_ms=round(sum(t.preview_ms for t in turn_records) / n_t, 2),
        avg_vlm_wall_ms=round(sum(t.vlm_wall_ms for t in turn_records) / n_t, 2),
        avg_vlm_ttft_ms=round(sum(t.vlm_ttft_ms for t in turn_records) / n_t, 2),
        avg_ttfa_ms=round(sum(ttfa_turns) / len(ttfa_turns), 2) if ttfa_turns else 0.0,
        avg_lookahead_hidden_ms=round(total_la_hidden / max(lookahead_hits, 1), 2) if lookahead_hits else 0.0,
        avg_visible_pause_ms=round(sum(t.visible_pause_ms for t in turn_records) / n_t, 2),
        total_lookahead_hidden_ms=round(total_la_hidden, 2),
        total_streaming_decode_hidden_ms=round(total_stream_hidden, 2),
        total_prompt_tokens=total_prompt_tokens,
        total_cached_tokens=total_cached_tokens,
        prompt_cache_hit_ratio=round(cache_ratio, 4),
    )


@dataclass
class _SlowCall:
    record: TurnTelemetry
    handle: Any = None
    scene: List[Dict[str, Any]] = field(default_factory=list)
    task: Optional[asyncio.Task] = None
    decoded_at: float = 0.0
    snapshot_gripper_epoch: int = 0
    is_override: bool = False

    async def produce(self, client: Any, perception: Any, frame: Any, cfg: HarnessConfig,
                      kwargs: Dict[str, Any], start: float) -> Any:
        rec = self.record
        self.scene, images, rec.perception_ms = await asyncio.to_thread(
            _run_perception, perception, frame.obs, cfg.enable_active_3d, kwargs["task_instruction"]
        )
        kwargs.update(scene_3d=self.scene, images=images, robot_tcp=list(frame.tcp_pose),
                      gripper_width_m=frame.gripper_width_m)
        stream = getattr(client, "plan_stream", None) or getattr(client, "stream_phases", None)
        fn = stream or getattr(client, "plan", None) or client.call_with_cache
        args = _filter_vlm_kwargs(fn, kwargs)
        rec.t_vlm_req_ms = (time.perf_counter() - start) * 1000
        try:
            # Stream factories bind their queue/future to the running event loop.
            if stream or inspect.iscoroutinefunction(fn):
                result = fn(**args)
            else:
                result = await asyncio.to_thread(fn, **args)
            if inspect.isawaitable(result):
                result = await result
            if stream:
                self.handle = result
                rec.streaming_liftoff_used = True
                return await asyncio.shield(result.final_plan)
            return result
        finally:
            self.decoded_at = time.perf_counter()

    def finish_timing(self, start: float) -> None:
        rec = self.record
        done = getattr(self.handle, "decode_done_monotonic", None) or self.decoded_at or time.perf_counter()
        rec.t_vlm_done_ms = (done - start) * 1000
        if rec.t_vlm_req_ms:
            rec.vlm_client_ms = max(0., rec.t_vlm_done_ms - rec.t_vlm_req_ms)
            rec.vlm_wall_ms = rec.vlm_client_ms
        rec.t_turn_end_ms = max(rec.t_turn_end_ms, rec.t_vlm_done_ms)
        if rec.t_first_cmd_ms is not None and self.handle is not None:
            rec.streaming_decode_hidden_ms = max(0., min(
                rec.t_vlm_done_ms - rec.t_first_cmd_ms, rec.exec_wall_ms
            ))


def _bound_phase(raw, scene, phase_id, previous, speed):
    from async_clocks import AnchorBinding, QueuedPhase, ROI_PHASES

    name = raw["name"].lower()
    data = dict(raw, commit_lock=name in ("grasp", "release") or bool(raw.get("commit_lock")),
                phase_id=phase_id)
    if data["commit_lock"] or name not in ROI_PHASES:
        data.pop("anchor_binding", None)
        return QueuedPhase.from_mapping(data, prev_xyz=previous, v_nom_mps=speed)
    pose = raw["tcp_pose"]
    key = raw.get("anchor_id")
    obj = None
    if key is not None:
        obj = next((o for o in scene if str(key) in
                    (str(o.get("id")), str(o.get("anchor_id")), o.get("label"))), None)
    else:
        obj = _nearest_visual_object(scene, pose)
        if obj:
            key = obj.get("anchor_id", obj.get("id", obj.get("label")))
    if key is not None:
        obj = obj or {}
        center = tuple(map(float, obj.get("center", pose)[:3]))
        data["anchor_binding"] = AnchorBinding(
            str(key), str(obj.get("label", key)), center,
            tuple(float(x) - y for x, y in zip(pose, center)), tuple(pose[3:6]),
            bbox_size=tuple(obj.get("bbox_size", (0.06,) * 3)),
            z_top=float(obj.get("z_top", center[2])),
        )
    return QueuedPhase.from_mapping(data, prev_xyz=previous, v_nom_mps=speed)


@dataclass
class _PhaseProgress:
    phase_id: int = -1
    elapsed: float = 0.
    jaw_s: float = 0.
    stable_s: float = 0.
    stall_s: float = 0.
    touch_s: float = 0.
    mechanical_s: float = 0.
    short_stop: bool = False
    drop_s: float = 0.
    pos_settle_s: float = 0.
    unloaded_touch_s: float = 0.

    def observe(self, cfg, dt, otg, snap, state, tcp, speed, width, prev_width,
                gw_at_grasp, empty_width, force):
        """Return a receipt status or None while motion is still in progress."""
        self.elapsed += dt
        ph = snap.active_phase
        name = ph.name.lower()
        delta = np.asarray(tcp[:3]) - snap.target_tcp[:3]
        remaining = np.linalg.norm(delta)
        slow = speed < 0.04
        closed = ph.gripper < 0.5
        # Controller feedback is derived from joint torque residuals (mj_rne).
        if (otg.safety_latched or not math.isfinite(force) or force > otg.config.safety.force_limit_n
                or _get_step_attr(state, "force_exceeded", False)):
            return "EARLY_STOP_COLLISION"
        carrying = closed and name not in ("grasp", "push", "pull", "rotate") and gw_at_grasp >= 0.006
        slip = carrying and width < empty_width and (not gw_at_grasp or gw_at_grasp - width >= 0.004)
        self.drop_s = self.drop_s + dt if slip else 0.
        if cfg.enable_watchdog and self.drop_s >= 0.15:
            return "EARLY_STOP_OBJECT_DROPPED"

        if ph.commit_lock and snap.commit_guard_active:
            self.jaw_s += dt
            stable = abs(width - prev_width) / dt < cfg.gripper_stall_vel_mps
            self.stable_s = self.stable_s + dt if stable else 0.
            opened = not closed and width >= cfg.gripper_open_width_m - cfg.gripper_open_tol_m
            settled = opened or self.stable_s >= cfg.gripper_stall_confirm_s
            if self.jaw_s >= cfg.gripper_min_settle_s and settled:
                if cfg.enable_watchdog and closed and ph.expect_holding is not False and width < empty_width:
                    return "EARLY_STOP_EMPTY_GRASP"
                return "OK"
            if self.jaw_s >= cfg.gripper_timeout_s:
                return "EARLY_STOP_TIMEOUT"
        elif not ph.commit_lock:
            touch = (name == "descend" and closed and remaining <= cfg.touchdown_max_rem_m
                     and np.linalg.norm(delta[:2]) <= 0.03)
            mech = (name in ("push", "slide", "close", "pull", "actuate")
                    or (name == "move" and closed and not carrying)) and force >= 12 and remaining <= 0.08
            self.touch_s = self.touch_s + dt if touch and speed * dt < 0.002 else 0.
            self.mechanical_s = self.mechanical_s + dt if mech and slow else 0.
            if self.mechanical_s >= 0.35:
                self.short_stop = bool(remaining > SHORT_STOP_THRESHOLD_M)
                return "MECHANICAL_STOP"
            pos_tol = 0.015 if ph.speed == "fast" else (0.008 if ph.speed == "precise" else 0.012)
            rot_tol = 0.14 if ph.speed == "fast" else 0.09
            vel_tol = 0.18 if ph.speed == "fast" else 0.10
            is_rot_phase = name in ("align", "rotate")
            try:
                from streaming_otg import euler_xyz_to_mat, rotmat_to_rotvec
                _r_cur = euler_xyz_to_mat(tcp[3:6])
                _r_tgt = euler_xyz_to_mat(snap.target_tcp[3:6])
                rot_err = float(np.linalg.norm(rotmat_to_rotvec(_r_cur.T @ _r_tgt)))
            except Exception:
                rot_err = 0.0
            unloaded_descend = (
                name == "descend" and (not closed)
                and remaining <= cfg.touchdown_max_rem_m
                and np.linalg.norm(delta[:2]) <= 0.030
                and force < 15.0
            )
            self.unloaded_touch_s = (
                self.unloaded_touch_s + dt if (unloaded_descend and slow and speed * dt < 0.002) else 0.
            )
            if self.unloaded_touch_s >= 0.35:
                self.short_stop = bool(remaining > SHORT_STOP_THRESHOLD_M)
                return "OK"
            settled_close = (
                (not is_rot_phase) and remaining <= 0.025
                and slow and speed * dt < 0.002
            )
            self.pos_settle_s = self.pos_settle_s + dt if settled_close else 0.
            if (touch and self.touch_s >= cfg.touchdown_confirm_s) or (
                    self.pos_settle_s >= 0.35) or (
                    self.elapsed >= 2 * dt and otg.is_at_target(
                        snap.target_tcp, measured_tcp=tcp, pos_tol_m=pos_tol,
                        rot_tol_rad=rot_tol, vel_tol_mps=vel_tol)):
                return "OK"
        stuck = (slow and not self.jaw_s and not self.touch_s
                 and max(remaining, _get_step_attr(state, "pos_error", 0.)) > cfg.tracking_err_max)
        self.stall_s = self.stall_s + dt if stuck else 0.
        if cfg.enable_watchdog and self.stall_s >= cfg.stall_confirm_s:
            if force >= 15:
                return "EARLY_STOP_COLLISION"
            if remaining <= 0.08 and not ph.commit_lock:
                self.short_stop = bool(remaining > SHORT_STOP_THRESHOLD_M)
                return "OK"
            return "EARLY_STOP_KINEMATIC_LIMIT"
        if self.elapsed >= cfg.otg_phase_timeout_s:
            if not ph.commit_lock and name not in ("align", "rotate") and remaining <= 0.065 and force < 15.0:
                self.short_stop = bool(remaining > SHORT_STOP_THRESHOLD_M)
                return "OK"
            return "EARLY_STOP_TIMEOUT"
        return None


def _run_post_release_gravity_settle(
    env: Any,
    cur_tcp: Sequence[float],
    dt_s: float,
    *,
    settle_s: float = 0.35,
    clear_z_m: float = 0.03,
) -> int:
    """Allow a newly released payload to finish gravity free-fall & bounce damping (0.35s) with +3cm open clearance."""
    step_fn = getattr(env, "step_controller", None)
    if not callable(step_fn):
        return 0
    dt = max(float(dt_s), 1e-3)
    n_steps = max(1, int(round(max(0.05, float(settle_s)) / dt)))
    base = [float(v) for v in cur_tcp[:6]]
    while len(base) < 6:
        base.append(0.0)
    steps_done = 0
    for i in range(1, n_steps + 1):
        frac = min(1.0, i / float(n_steps))
        cmd = list(base)
        cmd[2] = base[2] + float(clear_z_m) * frac
        step_fn(cmd, 1.0)
        steps_done += 1
    return steps_done


class _ThreeClockEpisode:
    """The event loop owns phase transitions. Producers only publish frames, phases and ROI updates."""

    max_consecutive_queries = 3

    def __init__(self, env, perception, client, instruction, cfg, hud, channel, tools=None):
        from async_clocks import ThreeClockRuntime

        self.start = time.perf_counter()
        self.env, self.perception, self.client = env, perception, client
        self.original = self.instruction = instruction
        self.cfg, self.hud = cfg, hud
        self.dt = 1. / float(getattr(env, "control_freq", 1. / cfg.otg_dt))
        self.floor = cfg.z_table_safe if cfg.z_table_safe is not None else getattr(
            env, "z_table_safe", DEFAULT_Z_TABLE_SAFE)
        self.empty = cfg.empty_grasp_width if cfg.empty_grasp_width is not None else getattr(
            env, "empty_grasp_width", DEFAULT_EMPTY_GRASP_WIDTH)
        obs = _get_planning_obs(env, render_wrist=False, render_depth=cfg.enable_active_3d)
        self.tcp = _get_robot_tcp(obs, env)
        self.width = _get_gripper_width(obs, env)
        self.grip = float(self.width > 0.04)
        self.gw_at_grasp = self.width if not self.grip and self.width >= 0.006 else 0.
        self.otg = SmoothHotSwapOTG(OTGConfig(
            v_max=cfg.otg_v_max, a_max=cfg.otg_a_max, j_max=cfg.otg_j_max,
            max_plant_lead_m=cfg.otg_max_plant_lead_m,
            safety=_build_safety_envelope(obs, env, self.floor)))
        self.otg.reset(self.tcp, initial_gripper=self.grip)
        roi = cfg.enable_active_3d and cfg.async_enable_medium_roi and callable(
            getattr(perception, "track_anchor_roi", None))
        self.rt = ThreeClockRuntime(
            self.tcp, otg=self.otg, perception=perception if roi else None,
            medium_hz=cfg.async_medium_hz, sam_refresh_interval_s=cfg.async_sam_refresh_s,
            slow_min_horizon_s=cfg.async_slow_min_horizon_s)
        if channel is not None:
            self.rt.override_channel = self.rt.slow_coord.override_channel = channel
        self.rt.ring_buffer.publish(obs, self.tcp, self.width)
        _av0 = obs.get("agentview_rgb") if isinstance(obs, dict) else None
        self.init_av_rgb = _av0.copy() if _av0 is not None and hasattr(_av0, "copy") else None
        self.last_target_xyz = None
        self.ctrl = self.rt.ctrl_state
        self.calls: List[_SlowCall] = []
        self.tools = tools
        self.consecutive_queries = 0
        self.call_limit = (min(cfg.async_max_vlm_calls, cfg.max_turns)
                           if cfg.max_turns > 0 else cfg.async_max_vlm_calls)
        self.regular_calls = 0
        self.last_completed: Optional[TurnTelemetry] = None
        self.active: Optional[_SlowCall] = None
        self.owners: Dict[int, TurnTelemetry] = {}
        self.events: List[Dict[str, Any]] = []
        self.abort_times: List[float] = []
        self.progress = _PhaseProgress()
        self.pending_finish = None
        self.superseded_jaw = None
        self.receipt = {"status": "INIT"}
        self.needs_confirmation = False
        self.had_any_watchdog = False
        self.consec_failures = 0
        self.last_phase_sig = ()
        self.repeat_sig_count = 0
        self.override = self.belief = ""
        self.speed = self.force = self.pause_ms = self.hud_s = 0.
        self.wait_since = self.min_speed = self.curve_until = None
        self.ghost_arc = self.ghost_target = self.hud_info = None
        self.guards = self.overrides = self.steps = 0
        self.gripper_epoch = 0
        self.servo_active_s = 0.0

    def ms(self):
        return (time.perf_counter() - self.start) * 1000

    def horizon(self):
        # SharedControlState caches the horizon at queue mutations. Account for
        # travel since the last mutation without creating synthetic revisions.
        snap = self.ctrl.snapshot()
        return self.ctrl._compute_horizon_s(
            snap.active_phase, snap.phase_queue, self.tcp, self.cfg.otg_v_max)

    def _select_effort(self, cruise: bool = False, override: Any = None) -> str:
        return str(self.cfg.force_effort) if self.cfg.force_effort else "low"

    def launch(self, cruise=False, override=None):
        if not override:
            if self.regular_calls >= self.call_limit:
                return
            self.regular_calls += 1
        cfg = self.cfg
        rec = TurnTelemetry(len(self.calls) + 1, reasoning_effort=self._select_effort(cruise=cruise, override=override),
                            t_obs_ms=self.ms(), lookahead_triggered=cruise and not override)
        self.active = call = _SlowCall(rec, snapshot_gripper_epoch=self.gripper_epoch, is_override=bool(override))
        self.calls.append(call)
        limit = cfg.async_cruise_max_tokens if cruise else cfg.max_tokens
        kwargs = dict(task_instruction=self.instruction, turn=rec.turn, step=self.steps,
                      belief=self.belief, receipt=dict(self.receipt), reasoning_effort=rec.reasoning_effort,
                      max_tokens=limit, max_tokens_override=limit if cruise else None,
                      cruise_mode=cruise, in_flight_cruise=cruise, user_intent_override=override,
                      tcp_velocity_mps=self.speed, queue_horizon_s=self.horizon())
        tools = self.tools
        if self.consecutive_queries >= self.max_consecutive_queries:
            from prompts import build_tools
            tools = [t for t in (tools or build_tools(cfg.max_phases_per_turn))
                     if t.get("function", t).get("name") != "query_3d_point"]
        if tools is not None:
            kwargs["tools"] = tools
        kwargs["receipt"].update(
            holding_object=bool(self.gw_at_grasp >= 0.006 and self.width >= self.empty),
            gripper_width_m=round(float(self.width), 4))
        if self.needs_confirmation:
            kwargs["receipt"]["had_short_stop_settle"] = True
            if not self.ctrl.active_phase:
                self.needs_confirmation = False
        obs = _get_planning_obs(self.env, render_wrist=cfg.enable_active_3d,
                                render_depth=cfg.enable_active_3d)
        frame = self.rt.ring_buffer.publish(obs, self.tcp, self.width)
        if cfg.enable_before_after_diff and rec.turn >= 2 and self.init_av_rgb is not None and isinstance(obs, dict) and obs.get("agentview_rgb") is not None:
            try:
                from visual_perception import build_before_after_diff_crop
                _focus = self.last_target_xyz
                if _focus is None and self.calls and len(self.calls) >= 2:
                    _prev_ph = self.calls[-2].record.phases
                    if _prev_ph:
                        _focus = _prev_ph[-1].get("tcp_pose", [0, 0, 0])[:3]
                _cam_meta = (obs.get("cameras") or {}).get("third_person")
                _diff_tile = build_before_after_diff_crop(
                    self.init_av_rgb, obs["agentview_rgb"], focus_xyz=_focus, cam_meta=_cam_meta
                )
                if _diff_tile is not None:
                    kwargs["prev_key_image"] = _diff_tile
            except Exception:
                pass
        call.task = asyncio.create_task(call.produce(
            self.client, self.perception, frame, cfg, kwargs, self.start))

    def abort(self, reason):
        call, self.active = self.active, None
        if call is None:
            return
        rec = call.record
        if not call.task.done():
            latency = self.rt.slow_coord.abort_stream_now(call.handle)
            if call.handle is not None:
                self.abort_times.append(latency)
                rec.stream_aborted = True
            cancel = getattr(self.client, "abort_active_streams", None)
            if cancel:
                cancel()
            call.task.cancel()
        rec.receipt_status = reason
        rec.lookahead_cancelled = rec.lookahead_triggered
        call.finish_timing(self.start)

    def redirect(self, instruction):
        snap = self.ctrl.snapshot()
        self.ghost_target = list(snap.target_tcp[:3])
        self.ghost_arc = self.otg.preview_arc(snap.target_tcp, dt=self.dt, speed_scale=snap.speed_scale)
        self.abort("INTENT_OVERRIDE")
        self.override = self.instruction = instruction
        setter = getattr(self.perception, 'set_task_instruction', None)
        if callable(setter):
            setter(instruction)
        elif hasattr(self.perception, 'task_instruction'):
            self.perception.task_instruction = instruction
        self.overrides += 1
        self.pending_finish = None
        self.receipt = {"status": "INTENT_OVERRIDE"}
        # While awaiting the splice, keep flying but never start an obsolete jaw action.
        if snap.active_phase and snap.active_phase.commit_lock and not self.progress.jaw_s:
            self.superseded_jaw = snap.active_phase.phase_id
            self.ctrl.exit_contact_commit()
        if snap.phase_queue:
            keep = [] if self.ctrl.is_contact_commit_active() else [snap.active_phase]
            self.ctrl.overwrite_plan(keep, current_tcp=self.tcp)
            if snap.active_phase.phase_id == self.superseded_jaw:
                self.ctrl.exit_contact_commit()
        if snap.active_phase and self.speed > 0 and not self.ctrl.is_contact_commit_active():
            self.curve_until = math.inf
        self.launch(True, instruction)

    def accept(self, raw):
        call = self.active
        if call is None:
            return
        if (not call.is_override) and (self.gripper_epoch > call.snapshot_gripper_epoch):
            self.abort("STALE_GRIPPER_EPOCH")
            return
        rec = call.record
        first = not rec.phases
        if first:
            rec.t_first_phase_ms = self.ms()
        rec.num_phases_planned += 1
        if first:
            self.consecutive_queries = 0
        _clamp_phase_z(raw, self.floor)
        error = None
        if rec.num_phases_planned > self.cfg.max_phases_per_turn:
            error = "Phase limit exceeded"
        elif self.cfg.enable_preview:
            error, cost = _run_gateway_preview(self.env, [raw], self.floor, self.cfg.max_phases_per_turn)
            rec.preview_ms += cost
        if error:
            rec.receipt_reason = error
            self.had_any_watchdog = True
            self.consec_failures += 1
            self.receipt = {"status": "PREVIEW_REJECTED", "reason": error}
            self.abort("PREVIEW_REJECTED")
            if not first:
                self.ctrl.overwrite_plan([], current_tcp=self.tcp)
            return
        snap = self.ctrl.snapshot()
        prev = (snap.phase_queue[-1].tcp_pose if snap.phase_queue else snap.target_tcp)
        ph = _bound_phase(raw, call.scene, len(self.owners), self.tcp if first else prev,
                          self.cfg.otg_v_max)
        self.owners[ph.phase_id] = rec
        rec.phases.append(dict(raw))
        rec.receipt_status = ""
        rec.tool = "execute_trajectory"
        opts = dict(current_tcp=self.tcp, v_nom_mps=self.cfg.otg_v_max,
                    commit_duration_s=self.cfg.async_commit_guard_s)
        if first:
            if self.otg.safety_latched:
                self.otg.reset_safety_latch(self.tcp)
            _, frozen = self.ctrl.overwrite_plan([ph], **opts)
            rec.lookahead_used = rec.lookahead_triggered and snap.active_phase is not None
            if rec.lookahead_used:
                rec.lookahead_motion_tail_ms = self.ms() - rec.t_obs_ms
                rec.lookahead_hidden_ms = max(0., rec.t_first_phase_ms - rec.t_vlm_req_ms)
            if not snap.active_phase:
                self.curve_until = None
            if snap.active_phase and not frozen:
                old = self.owners[snap.active_phase.phase_id]
                old.receipt_status = old.receipt_status or "SUPERSEDED"
                old.t_turn_end_ms = self.ms()
                rec.midflight_hotswaps += 1
                rec.midflight_reaction_ms = self.ms() - rec.t_obs_ms
                if self.speed > 0:
                    self.curve_until = self.ms() + 1000 * self.cfg.otg_a_max / self.cfg.otg_j_max
            if frozen:
                self.events.append(dict(event="COMMIT_DEFERRED", turn=rec.turn, phase=snap.phase_name))
        else:
            self.ctrl.append_phase(ph, **opts)

    def drain(self):
        call = self.active
        if not call:
            return
        rec = call.record
        if call.handle is not None:
            queue = call.handle.phase_queue
            while not queue.empty():
                event = queue.get_nowait()
                if event is None:
                    break
                self.accept(getattr(event, "phase", event))
                if not self.active:
                    return
        if not call.task.done():
            return
        self.rt.slow_coord.record_stream_complete()
        call.finish_timing(self.start)
        try:
            plan = call.task.result()
        except Exception as exc:
            rec.receipt_reason = str(exc)
            plan = None
        if (not call.is_override) and (self.gripper_epoch > call.snapshot_gripper_epoch):
            self.abort("STALE_GRIPPER_EPOCH")
            return
        if plan is None or not getattr(plan, "parse_ok", True) or getattr(plan, "aborted", False):
            if getattr(plan, "aborted", False):
                rec.stream_aborted = True
                rec.lookahead_cancelled = rec.lookahead_triggered
            err_msg = rec.receipt_reason or (str(getattr(plan, "args", {}).get("error", "")) if plan is not None else "no_plan")
            rec.receipt_reason = err_msg
            rec.receipt_status = "PARSE_ERROR"
            self.receipt = {"status": rec.receipt_status, "reason": err_msg}
            self.active = None
            return
        rec.tool = plan.tool
        args = plan.args
        rec.vlm_ttft_ms = getattr(plan, "ttft_ms", 0.)
        for attr in ("prompt_tokens", "cached_tokens", "completion_tokens"):
            setattr(rec, attr, getattr(plan, attr, 0))
        self.last_completed = rec
        rec.subgoal_summary = args.get("subgoal_summary", "")
        rec.belief = args.get("updated_belief", "")
        for raw in args.get("phases", [])[len(rec.phases):]:
            self.accept(raw)
            if not self.active:
                return
        self.active = None
        if rec.phases and len(rec.completed_phases) == len(rec.phases):
            self.belief = rec.belief or self.belief
        if rec.tool == "finish_task":
            status = str(args.get("status", "")).lower()
            if status in ("success", "failure", "unrecoverable"):
                self.pending_finish = status, args.get("reason", "")
                rec.receipt_status = "FINISH_TASK"
                return
        if rec.tool == "query_3d_point":
            self.consecutive_queries += 1
            u = float(args.get("u", 0.5))
            v = float(args.get("v", 0.5))
            q_fn = getattr(self.perception, "query_3d_point", None)
            frame_q = self.rt.ring_buffer.latest()
            q_res = q_fn(frame_q.obs, u, v) if callable(q_fn) and frame_q is not None else {"error": "query_3d_point_unavailable"}
            rec.receipt_status = "QUERY_3D_OK"
            self.receipt = {"status": "QUERY_3D_OK", "query_result": q_res}
            return
        if not rec.phases:
            rec.receipt_status = "PARSE_ERROR"
            self.receipt = {"status": rec.receipt_status}
        elif (args.get("end_after_macro") or args.get("finish_if_clean")) and not self.had_any_watchdog:
            self.pending_finish = "end_after_macro", "Final macro completed cleanly."

    def update_guard(self):
        ph = self.ctrl.active_phase
        if not ph:
            return
        if self.progress.phase_id != ph.phase_id:
            self.progress = _PhaseProgress(ph.phase_id)
        if not ph.commit_lock:
            return
        # Queue activation arms a provisional lock. Keep the previous grip
        # during travel, then freeze the contact prefix until measured settle.
        g_pos_tol = self.cfg.touchdown_max_rem_m if ph.gripper > 0.5 else 0.025
        g_rot_tol = 0.25 if ph.gripper > 0.5 else 0.20
        g_vel_tol = 0.25 if ph.gripper > 0.5 else 0.20
        arrived = self.otg.is_at_target(self.ctrl.target_tcp, measured_tcp=self.tcp,
                                        pos_tol_m=g_pos_tol, rot_tol_rad=g_rot_tol, vel_tol_mps=g_vel_tol)
        if ph.phase_id == self.superseded_jaw or (not arrived and not self.progress.jaw_s):
            if self.ctrl.snapshot().commit_guard_active:
                self.ctrl.exit_contact_commit()
        elif (not self.progress.jaw_s or
              self.ctrl.snapshot().commit_guard_until_s <= time.perf_counter() + self.dt):
            self.ctrl.enter_contact_commit(duration_s=self.cfg.async_commit_guard_s)
            if not self.progress.jaw_s:
                self.guards += 1

    def finish_phase(self, rec, ph, status):
        if ph.commit_lock:
            self.ctrl.exit_contact_commit()
        rec.t_turn_end_ms = self.ms()
        if status in ("OK", "MECHANICAL_STOP"):
            self.needs_confirmation |= self.progress.short_stop
            rec.completed_phases.append(ph.name)
            if ph.commit_lock:
                self.gw_at_grasp = self.width if ph.gripper < 0.5 else 0.
                self.gripper_epoch += 1
                if self.active is not None:
                    if rec is self.active.record:
                        self.active.snapshot_gripper_epoch = self.gripper_epoch
                    elif (not self.active.is_override) and (self.active.snapshot_gripper_epoch < self.gripper_epoch):
                        self.abort("STALE_GRIPPER_EPOCH")
            self.receipt = dict(status="OK", completed_phases=list(rec.completed_phases))
            if status == "MECHANICAL_STOP":
                self.receipt["mechanical_stop"] = True
            self.ctrl.pop_next_phase(current_tcp=self.tcp, v_nom_mps=self.cfg.otg_v_max,
                                     commit_duration_s=self.cfg.async_commit_guard_s)
            if len(rec.completed_phases) == len(rec.phases) and not rec.receipt_status:
                rec.receipt_status = "OK"
                self.belief = rec.belief or self.belief
                self.consec_failures = 0
                sig = tuple(rec.completed_phases)
                if sig and sig == self.last_phase_sig:
                    self.repeat_sig_count += 1
                else:
                    self.last_phase_sig = sig
                    self.repeat_sig_count = 0
            return
        self.pending_finish = self.curve_until = None
        self.had_any_watchdog = True
        self.consec_failures += 1
        self.abort("WATCHDOG_ABORT")
        rec.aborted_phase = ph.name
        rec.receipt_status = status
        self.receipt = dict(
            status=status, aborted_phase=ph.name,
            completed_phases=list(rec.completed_phases),
            tcp_pose_at_abort=[round(float(v), 4) for v in self.tcp],
            failed_target_tcp=[round(float(v), 4) for v in ph.tcp_pose],
            peak_force_n=round(float(self.force), 2),
        )
        self.events.append(dict(event=status, turn=rec.turn, phase=ph.name, wall_ms=self.ms()))
        self.ctrl.overwrite_plan([], force_preempt_commit=True)
        self.otg.reset(self.tcp, initial_gripper=self.grip)
        self.force = self.gw_at_grasp = 0.
        self.launch()

    def render(self, obs, snap, rec, hud_state):
        t = time.perf_counter()
        metrics = self.rt.telemetry_snapshot()
        anchor = snap.active_anchor
        # Streaming phases can start before the call reports latency and usage.
        timing = rec if rec.vlm_wall_ms else (self.last_completed or rec)
        usage = rec if rec.prompt_tokens else (self.last_completed or rec)
        hud_state.__dict__.update(
            perception_ms=rec.perception_ms, preview_ms=rec.preview_ms,
            vlm_wall_ms=timing.vlm_wall_ms, vlm_ttft_ms=timing.vlm_ttft_ms,
            lookahead_hidden_ms=rec.lookahead_hidden_ms, visible_pause_ms=rec.visible_pause_ms,
            prompt_tokens=usage.prompt_tokens, cached_tokens=usage.cached_tokens,
            subgoal_summary=rec.subgoal_summary or self.instruction,
            belief_board=self.belief or rec.belief, last_receipt=dict(self.receipt),
            reasoning_effort=rec.reasoning_effort, gateway_level="ok",
            gateway_detail=f"Rev #{snap.revision} | {len(rec.completed_phases)}/{max(1, len(rec.phases))} phases",
            async_3clock_mode=True, fast_hz=metrics.fast_hz, medium_hz=metrics.medium_hz,
            slow_hz=metrics.slow_hz, slow_status="STREAMING" if self.active else "IDLE",
            vlm_thinking=bool(self.active), queue_revision=snap.revision,
            queue_horizon_s=self.horizon(), v_tcp_mps=self.speed, min_turn_speed_mps=self.min_speed,
            commit_guard_active=metrics.commit_guard_active, active_anchor_id=anchor.anchor_id if anchor else "",
            anchor_locked=bool(anchor), anchor_roi_ms=metrics.roi_track_ms,
            intent_override_text=self.override, intent_override_active=bool(self.override),
            stream_abort_ms=metrics.stream_abort_ms, inter_turn_pause_ms=self.pause_ms,
            ghost_arc_3d=self.ghost_arc, ghost_target_3d=self.ghost_target,
            locked_target_3d=list(snap.target_tcp[:3]), robot_tcp=self.tcp,
            gripper_width_m=self.width, phases=rec.phases, completed_phases=list(rec.completed_phases),
            otg_arc_3d=self.otg.preview_arc(snap.target_tcp, dt=self.dt, speed_scale=snap.speed_scale),
            sim_step=self.steps, elapsed_wall_s=max(0.0, (t - self.start) - self.hud_s), gateway_status=snap.phase_name)
        self.hud.add_frame(*_extract_camera_views(obs), hud_state,
                           project_fn=getattr(self.env, "project_3d_to_agentview", None))
        self.hud_s += time.perf_counter() - t

    async def step(self, callback):
        t_servo_0 = time.perf_counter()
        hud_before = self.hud_s
        snap = self.ctrl.snapshot()
        ph = snap.active_phase
        rec = self.owners[ph.phase_id]
        progress = self.progress
        hud_state = HUDState(task_instruction=self.instruction, turn=rec.turn,
                             active_phase_idx=len(rec.completed_phases))
        if callback:
            args = dict(env=self.env, phase=rec.phases[len(rec.completed_phases)],
                        phase_idx=len(rec.completed_phases), step_i=round(progress.elapsed/self.dt),
                        n_steps=math.ceil(ph.estimated_duration_s/self.dt), turn=rec.turn,
                        hud=self.hud, hud_state=hud_state, sim_step=self.steps)
            result = callback(**_filter_vlm_kwargs(callback, args))
            if inspect.isawaitable(result):
                await result
        cmd, grip = self.otg.step_shared_state(self.ctrl, current_tcp=self.tcp, dt=self.dt,
                                               cur_force_n=self.force, z_min=self.floor)
        if ph.phase_id != self.superseded_jaw and (not ph.commit_lock or snap.commit_guard_active):
            self.grip = grip
        if rec.t_first_cmd_ms is None:
            rec.t_first_cmd_ms = self.ms()
            rec.ttfa_ms = max(0., rec.t_first_cmd_ms - rec.t_vlm_req_ms)
            rec.otg_servo_used = True
        state = self.env.step_controller(cmd, self.grip)
        self.steps += 1
        rec.sim_steps += 1
        self.force = float(_get_step_attr(state, "max_contact_force_n", 0.))
        prev, prev_w = self.tcp, self.width
        pose = _get_step_attr(state, "tcp_pose", None)
        width = _get_step_attr(state, "gripper_width_m", None)
        self.tcp = _get_robot_tcp({"robot_tcp": pose}, self.env)
        self.width = float(width) if width is not None else _get_gripper_width(None, self.env)
        self.speed = float(np.linalg.norm(np.subtract(self.tcp[:3], prev[:3]))) / self.dt
        roi_stride = max(8, int(round((1.0 / self.dt) / min(max(self.cfg.async_medium_hz, 1.0), 3.0))))
        need_roi = bool(self.cfg.enable_active_3d and self.cfg.async_enable_medium_roi
                        and snap.active_anchor is not None
                        and ph.name in ("approach", "move", "transit", "carry")
                        and (self.steps % roi_stride == 0 or self.steps <= 2))
        hud_stride = max(1, int(getattr(self.cfg, "hud_record_stride", 1)))
        need_hud = bool(self.hud is not None and (self.steps % hud_stride == 0 or self.steps <= 2))
        if need_roi:
            obs = _get_planning_obs(self.env, render_wrist=need_hud, render_depth=True)
        elif need_hud:
            t_hud_obs = time.perf_counter()
            obs = _get_fast_hud_obs(self.env)
            self.hud_s += time.perf_counter() - t_hud_obs
        else:
            obs = None
        self.rt.record_fast_tick(self.tcp, self.width, obs=obs, dt_s=self.dt)
        rec.exec_wall_ms = self.ms() - rec.t_first_cmd_ms
        if self.curve_until is not None and not snap.commit_guard_active:
            self.min_speed = self.speed if self.min_speed is None else min(self.min_speed, self.speed)
            if self.ms() >= self.curve_until:
                self.curve_until = None
        status = progress.observe(self.cfg, self.dt, self.otg, snap, state, self.tcp, self.speed,
                                  self.width, prev_w, self.gw_at_grasp, self.empty, self.force)
        if need_hud:
            self.render(obs, snap, rec, hud_state)
        if status:
            self.finish_phase(rec, ph, status)
        elif ph.phase_id == self.superseded_jaw and self.otg.is_at_target(snap.target_tcp, measured_tcp=self.tcp):
            # An override arrived during approach. Never initiate obsolete contact.
            self.ctrl.pop_next_phase(current_tcp=self.tcp)
            rec.t_turn_end_ms = self.ms()
            rec.receipt_status = rec.receipt_status or "SUPERSEDED"
        self.servo_active_s += max(0.0, (time.perf_counter() - t_servo_0) - (self.hud_s - hud_before))
        await asyncio.sleep(0)

    def poll_override(self, callback):
        if callback and self.ctrl.active_phase:
            info = self.rt.telemetry_snapshot().to_dict()
            info.update(tcp_pose=self.tcp.copy(), robot_tcp=self.tcp.copy(), sim_step=self.steps,
                        turn=self.owners[self.ctrl.active_phase.phase_id].turn,
                        target_tcp=self.ctrl.target_tcp, dt_s=self.dt, step_count=self.steps,
                        step=self.steps, elapsed_s=self.ms()/1000, phase_name=self.ctrl.phase_name,
                        gripper_width_m=self.width, queue_horizon_s=self.horizon(),
                        stream_active=bool(self.active), active_instruction=self.instruction,
                        intent_overrides=self.overrides,
                        holding=bool(self.gw_at_grasp >= 0.006 and self.width >= self.empty),
                        tcp_pos=[float(v) for v in self.tcp[:3]],
                        completed_phases=sum(len(c.record.completed_phases) for c in self.calls))
            text = callback(info)
            if text:
                self.rt.override_channel.inject_override(text)
        event = self.rt.override_channel.poll_latest()
        if event and event.instruction:
            self.redirect(event.instruction)

    def account_wait(self):
        if self.wait_since is not None:
            delay = self.ms() - self.wait_since
            rec = self.calls[-1].record
            if rec.sim_steps:
                rec.streaming_queue_wait_ms += delay
            else:
                if len(self.calls) >= 2:
                    self.pause_ms += delay
                rec.visible_pause_ms += delay
            self.wait_since = None

    def _maybe_gravity_settle(self, pending):
        if pending and pending[0] == "end_after_macro":
            last_phase = ""
            for c in reversed(self.calls):
                if c.record.completed_phases:
                    last_phase = str(c.record.completed_phases[-1]).lower()
                    break
            if last_phase == "release":
                extra = _run_post_release_gravity_settle(self.env, self.tcp, self.dt)
                self.steps += extra
                if self.calls:
                    self.calls[-1].record.sim_steps += extra
                self.tcp = _get_robot_tcp(None, self.env)
        return pending

    async def run(self, disturbance, override):
        cfg = self.cfg
        try:
            self.rt.start_medium_clock()
            self.launch()
            while (self.ms() / 1000.0 - self.hud_s) < cfg.async_max_episode_s:
                self.update_guard()
                self.poll_override(override)
                # Discard speculative phases before drain can splice them into a finished plan.
                if (not self.ctrl.active_phase and self.pending_finish and not self.needs_confirmation
                        and not self.rt.override_channel.has_pending()
                        and (not self.active or not self.active.is_override)):
                    if self.active:
                        self.abort("MACRO_COMPLETE")
                    return self._maybe_gravity_settle(self.pending_finish)
                self.drain()
                if not self.ctrl.active_phase:
                    if not self.active:
                        if self.rt.override_channel.has_pending():
                            continue
                        if self.pending_finish:
                            if (not self.needs_confirmation and not self.had_any_watchdog) or self.pending_finish[0] in ("success", "failure", "unrecoverable"):
                                return self._maybe_gravity_settle(self.pending_finish)
                            self.pending_finish = None
                        if self.regular_calls >= self.call_limit:
                            return "max_vlm_calls", "Slow clock call budget reached."
                        self.launch()
                    if self.steps and self.wait_since is None:
                        self.wait_since = self.ms()
                    await asyncio.sleep(min(0.002, self.dt))
                    continue
                self.account_wait()
                if self.progress.phase_id != self.ctrl.active_phase.phase_id:
                    self.update_guard()
                snap_cur = self.ctrl.snapshot()
                has_pending_commit = bool(
                    (snap_cur.active_phase and snap_cur.active_phase.commit_lock)
                    or any(qp.commit_lock for qp in snap_cur.phase_queue)
                )
                # drain keeps the call active until decoding finishes and publishes
                # pending_finish before another plan can be requested.
                last_rec = self.calls[-1].record if self.calls else None
                last_failed = bool(last_rec and last_rec.receipt_status in ("PARSE_ERROR", "PREVIEW_REJECTED"))
                replenish_ready = (not last_failed) or ((self.ms() - last_rec.t_obs_ms) >= 1500.0)
                if (not self.active and not self.pending_finish and not self.needs_confirmation
                        and cfg.async_enable_cruise_prefetch
                        and not has_pending_commit
                        and replenish_ready
                        and self.owners[self.ctrl.active_phase.phase_id].sim_steps
                        and (self.rt.slow_coord.should_replenish()
                             or self.horizon() < self.rt.slow_coord.min_horizon_s)):
                    self.launch(True)
                await self.step(disturbance)
            return "timeout", "Episode wall time limit reached."
        finally:
            self.account_wait()
            self.abort("EPISODE_ENDED")
            await self.rt.stop()
            await asyncio.gather(*(c.task for c in self.calls), return_exceptions=True)
            if self.hud is not None and cfg.close_hud:
                t = time.perf_counter()
                self.hud_info = self.hud.close()
                self.hud_s += time.perf_counter() - t

    def result(self, status, reason):
        wall = self.ms()/1000
        records = [c.record for c in self.calls]
        for c in self.calls:
            c.finish_timing(self.start)
        med = self.rt.medium_servo
        summary = self.rt.telemetry_snapshot().to_dict()
        summary["queue_horizon_s"] = self.horizon()
        hits = sum(r.lookahead_used for r in records)
        return EpisodeResult(
            task_instruction=self.original, config=asdict(self.cfg), turns=[r.to_dict() for r in records],
            events=self.events, agent_declared_success=status in ("success", "end_after_macro"),
            finish_status=status, finish_reason=reason, total_sim_steps=self.steps, total_turns=len(records),
            total_wall_s=wall, policy_wall_s=wall-self.hud_s, hud_overhead_s=self.hud_s,
            sim_motion_s=self.steps*self.dt, hud_info=self.hud_info,
            perception_mode="visual_rgbd" if self.cfg.enable_active_3d else "raw_rgb",
            **_turn_stats(records, hits),
            low_tier_turns=sum(r.reasoning_effort == "low" for r in records),
            high_tier_turns=sum(r.reasoning_effort in ("medium", "high") for r in records),
            minimal_tier_turns=sum(r.reasoning_effort == "minimal" for r in records),
            preview_rejections=sum(r.receipt_status == "PREVIEW_REJECTED" for r in records),
            watchdog_empty_grasp_count=sum(r.receipt_status in (
                "EARLY_STOP_EMPTY_GRASP", "EARLY_STOP_OBJECT_DROPPED") for r in records),
            watchdog_collision_count=sum(r.receipt_status == "EARLY_STOP_COLLISION" for r in records),
            lookahead_triggers=sum(r.lookahead_triggered for r in records),
            lookahead_hits=hits,
            lookahead_cancels=sum(r.lookahead_cancelled for r in records),
            streaming_liftoff_turns=sum(r.streaming_liftoff_used for r in records),
            stream_abort_count=len(self.abort_times),
            total_midflight_hotswaps=sum(r.midflight_hotswaps for r in records),
            async_3clock_mode=True, fast_hz_avg=round(self.steps / max(self.servo_active_s, 1e-6), 2),
            medium_hz_avg=med.rate_meter.total_ticks/wall if med else 0.,
            slow_calls=len(records), queue_revisions=self.ctrl.revision,
            roi_anchor_updates=med.updates_applied if med else 0,
            commit_guard_activations=self.guards, intent_overrides=self.overrides,
            stream_abort_ms_list=self.abort_times, inter_turn_pause_ms_total=self.pause_ms,
            min_turn_speed_mps=self.min_speed, vlm_http_protocol=getattr(self.client, "http_protocol", ""),
            three_clock_summary=summary)


async def run_episode_async_3clock(
    env: Any,
    perception: Any,
    vlm_client: Any,
    task_instruction: str,
    config: Optional[HarnessConfig] = None,
    hud: Optional[Any] = None,
    *,
    disturbance_callback: Optional[Callable[..., Any]] = None,
    intent_override_channel: Optional[Any] = None,
    intent_override_callback: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> EpisodeTelemetry:
    """Run concurrent ROI tracking and planning against one persistent motion controller."""
    episode = _ThreeClockEpisode(env, perception, vlm_client, task_instruction,
                                 config or HarnessConfig(enable_async_3clock=True), hud,
                                 intent_override_channel, tools)
    status, reason = await episode.run(disturbance_callback, intent_override_callback)
    return episode.result(status, reason)

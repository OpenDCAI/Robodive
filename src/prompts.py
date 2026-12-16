"""Frozen robot instructions, tool schemas and dynamic RGB-D observations."""
from __future__ import annotations

import base64
import copy
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore


# ---------------------------------------------------------------------------
# General Robot Hardware Constants (Franka Panda 7-DoF kinematics)
# ---------------------------------------------------------------------------
COORDINATE_FRAME_NAME = "robot_base"
DEFAULT_TOP_DOWN_RPY = (3.1416, 0.0, 0.0)
FRANKA_MAX_GRIPPER_WIDTH_M = 0.0795
DEFAULT_MAX_PHASES = 16


# ---------------------------------------------------------------------------
# English concept extraction
# ---------------------------------------------------------------------------
_ACTION_AND_RELATION_SPLIT = re.compile(
    r"\b(?:"
    r"use\s+(?:the\s+)?(?:robot(?:ic)?\s+arm|one\s+arm|either\s+arm|both\s+arms|left\s+arm|right\s+arm)\s+to|"
    r"pick\s+up|pick|put\s+both|put|place|move|push|pull|open|close|turn\s+on|turn\s+off|turn|"
    r"grab|grasp|take\s+out|take|drop|set|stack|slide|insert|lift|pour|press|click|tap|flip|"
    r"align|cover|swap|hang|build|fill|pack|sort|organize|fold|store|arrange|bring|use|"
    r"and\s+then|then|and|into|inside\s+of|inside|onto|upon|on\s+top\s+of|on\s+the\s+top\s+of|"
    r"on\s+the\s+left\s+of|on\s+the\s+right\s+of|in\s+front\s+of|at\s+the\s+back\s+of|"
    r"next\s+to|between|behind|beside|near|under|above|over|around|through|across|from|to|in|on|at|with|by|using"
    r")\b",
    flags=re.IGNORECASE,
)

_LEADING_FILLER = re.compile(
    r"^(?:the|a|an|this|that|these|those|both|all|each|every|some|several|multiple|"
    r"it|them|its|one|two|three|four|five|six|of|for)\b\s*",
    flags=re.IGNORECASE,
)

_POSITION_QUALIFIERS = re.compile(
    r"^(?:top|middle|bottom|upper|lower|left|right|front|back|rear|center|central|"
    r"side|open|closed|first|second|third|nearest|farthest)\s+(?:side\s+of\s+)?",
    flags=re.IGNORECASE,
)

_TRAILING_FILLER = re.compile(
    r"\s+\b(?:of|the|a|an|it|them|there|here|together|apart|upright|neatly|cleanly|"
    r"properly|back|out|away|down|up|compartment|region|area|side|surface)\b$",
    flags=re.IGNORECASE,
)

_STOP_CONCEPTS = frozenset(
    {
        "",
        "it",
        "them",
        "top",
        "middle",
        "bottom",
        "left",
        "right",
        "front",
        "back",
        "center",
        "side",
        "inside",
        "both",
        "all",
        "one",
        "two",
        "thing",
        "item",
    }
)


def _clean_noun_phrase(chunk: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9\s-]", " ", chunk).strip().lower()
    text = re.sub(r"\s+", " ", text)
    prev = None
    while prev != text:
        prev = text
        text = _LEADING_FILLER.sub("", text).strip()
        text = _TRAILING_FILLER.sub("", text).strip()
    if text in _STOP_CONCEPTS:
        return ""
    return text


def extract_scene_concepts(task_instruction: str, *, max_concepts: int = 8) -> List[str]:
    """Extract open-vocabulary visual concepts directly from ANY natural-language command.

    Pure English noun-phrase parsing + universal mechanical affordance parts (handles/knobs).
    """
    raw = str(task_instruction or "").strip()
    if not raw:
        return ["item"]

    protected = re.sub(
        r"\b(red|blue|green|yellow|black|white|brown|orange|pink|gray|grey|silver)\s+and\s+"
        r"(red|blue|green|yellow|black|white|brown|orange|pink|gray|grey|silver)\b",
        r"\1_and_\2",
        raw,
        flags=re.IGNORECASE,
    )

    concepts: List[str] = []
    seen: set[str] = set()

    def _add(phrase: str) -> None:
        p = phrase.replace("_", " ").strip().lower()
        p = re.sub(r"\s+", " ", p)
        if not p or p in _STOP_CONCEPTS or len(p) < 2:
            return
        if p not in seen:
            seen.add(p)
            concepts.append(p)

    for seg in _ACTION_AND_RELATION_SPLIT.split(protected):
        for sub in re.split(r"\bof\b", seg, flags=re.IGNORECASE):
            cleaned = _clean_noun_phrase(sub)
            if not cleaned:
                continue
            base = _POSITION_QUALIFIERS.sub("", cleaned).strip()
            base = _clean_noun_phrase(base) if base else ""
            chosen = base or cleaned
            if chosen.endswith("ies") and len(chosen) > 4:
                chosen = chosen[:-3] + "y"
            elif chosen.endswith(("xes", "ches", "shes")) and len(chosen) > 4:
                chosen = chosen[:-2]
            elif chosen.endswith("s") and not chosen.endswith(("ss", "us", "is", "as", "os")) and len(chosen) > 3:
                chosen = chosen[:-1]
            _add(chosen)

    return concepts[: max(1, int(max_concepts))]


STATIC_SYSTEM_PROMPT: str = """Control a calibrated parallel-jaw robot. Emit one tool call per observation and no prose.

Grounding
Use robot_base meters (+X forward, +Y left, +Z up) and right-handed roll, pitch, yaw in radians. Top-down roll is pi, pitch zero. At zero yaw the jaws open along Y. Choose the nearest reachable symmetric orientation consistent with grasp_yaw or handle_rpy; on unloaded top-down motion select the symmetric yaw branch (yaw vs yaw +/- pi) closest to current robot_tcp yaw to avoid unnecessary 180-degree wrist windup. Normalize gripper commands from 0 closed to 1 open. Width is measured in meters.
Match visible IDs in third_person and candidate_crops to scene_objects_3d by shape, color and position. Resolve viewer directions from image landmarks and their measured coordinates. Labels can be ambiguous. Use query_3d_point only for missing locations. After QUERY_OK use point_3d directly.

Contact and clearance
Check reach, joint limits and swept volume including fingers and payload. Respect safe_z_min and z_table_safe. Clear nearby geometry before lateral travel. Preserve requested target heights; when meeting a minimum lift/clearance requirement (at least ...) or clearing an obstacle, compute clearance from the held object's lowest point (accounting for TCP-to-object-bottom offset) and include a small vertical safety margin above the nominal target to compensate for actuator compliance sag while respecting any observed overhead clearance. Slow down near contact.
If the main body fits the gripper aperture, grasp solid opposing faces near its center of mass while keeping top-down gripper palm clearance above z_top (on a tall upright body, never descend deeper than z_top minus finger-cavity clearance; grasp the upper graspable section below z_top or approach laterally). Avoid tiny top protrusions that slip under acceleration. For a low-profile or flat body, align grasp z with the observed 3D body centroid while preserving support-surface clearance. After EARLY_STOP_EMPTY_GRASP reopen, inspect the new 3D altitude and correct downward toward solid material within safe limits. Never repeat the failed height blindly.
For an overwide body choose a stable pinchable edge. Add rim_offset_xy to the destination center when keeping orientation, rotating the offset with any yaw change. Account for the distance from TCP to the payload bottom. On flat support lower gently until just clear before releasing. When the instruction or measured target footprint constrains placement orientation (e.g. fitting an elongated payload cleanly within a bounded support footprint or requested pose), match the object's observed obb_yaw to the feasible target orientation via place_yaw = grasp_yaw + (target_obb_yaw - obj_obb_yaw); otherwise preserve current feasible orientation. Clear the container rim during lateral transport; compare the container's free interior opening against the held payload and open-finger swept clearance, descending below z_top only when interior walls leave clean finger clearance and otherwise releasing at an observed collision-free height centered over the interior opening derived from rim and payload geometry. When placing onto a multi-part or open-frame support structure, target observed load-bearing contact surfaces supporting the payload footprint and center of mass. When a target or placement region lies inside an enclosure, verify its observed 3D depth and vertical extent against the surrounding structure before contact. Keep holding if requested.
Infer translation or rotation from observed constraints. Approach along the measured normal, follow the axis or arc in guarded increments and verify travel visually. Actuate hinged, sliding, or rotary mechanisms along the observed constraint axis to the task-requested state (e.g., clear interior access or the requested setting), confirming visually before finishing. On a bimanual robot, if the holding arm cannot reach a destination that the other arm can reach, place and release the object on a reachable support surface in the shared workspace overlap first, then pick and place it with the other arm. On collision unload contact and reassess clearance. After PREVIEW_REJECTED correct the reported constraint.

Continuous motion
During in_flight_cruise or user_intent_override in free space, splice a smooth direct continuation from the current robot_tcp pose and velocity toward the latest requested target. Avoid unnecessary stops or mid-task retractions; when the task instruction or declared workcell safety protocol (provided identically across conditions via ready_pose_tcp telemetry) requires clearing the workspace and retracting or opening is compatible with the requested terminal state (never releasing a held object or breaking contact if asked to hold or maintain contact), finish with a collision-free retract to ready_pose_tcp (position and orientation) before calling finish_task. Preserve grip and clearance. For IN_FLIGHT_PREFETCH account for target_tcp.
If the receipt indicates holding_object=true, keep g=0 (closed) throughout all transit/move/descend phases and only command g=1 (open) at the final release phase over the new destination.
Emit execute_trajectory phases first within the schema limit. Motion may begin immediately. Prefer compact CSV c,x,y,z,yaw,g,s or c,x,y,z,roll,pitch,yaw,g,s. Use a approach, d descend, g grasp, l lift, m move, r release, p push, x align. Use f fast, n normal or p precise. Append ,h while expecting a hold (phases must be a JSON array; omit trailing commas and never insert extra numeric hold flags). For local ROI visual servoing optionally use a phase mapping with name, tcp_pose, gripper, speed, expect_holding and anchor_id matching a visible scene ID.
Keep subgoal_summary and updated_belief brief. For a single direct pick-and-place or actuation macro whose final phase cleanly achieves every requested condition with unobstructed clearance, you may set end_after_macro=true; leave end_after_macro false whenever tight clearance, occlusion, or multi-step alignment requires post-action visual verification; for multi-stage goals, articulated travel, or uncertain seating, leave end_after_macro=false and verify visually on the next observation. Only call finish_task when fresh visual evidence confirms completion.
"""


def build_system_prompt(max_phases: int = DEFAULT_MAX_PHASES) -> str:
    """Phase limits live in the schema so the developer prefix stays fixed."""
    return STATIC_SYSTEM_PROMPT


# Load the wire schema once. Only the trajectory limit varies with configuration.
_TOOL_SCHEMA = json.loads(Path(__file__).with_name("vlm_tools.json").read_text(encoding="utf-8"))


def _make_tool_definitions(max_phases: int = DEFAULT_MAX_PHASES) -> List[Dict[str, Any]]:
    cap = max(1, min(16, int(max_phases)))
    definitions = copy.deepcopy(_TOOL_SCHEMA)
    trajectory = definitions[0]
    trajectory["description"] = trajectory["description"].format(cap=cap)
    trajectory["parameters"]["properties"]["phases"]["maxItems"] = cap
    return definitions


STATIC_TOOL_DEFINITIONS: List[Dict[str, Any]] = _make_tool_definitions(DEFAULT_MAX_PHASES)

STATIC_TOOLS: List[Dict[str, Any]] = [
    {"type": "function", "function": copy.deepcopy(tool_def)} for tool_def in STATIC_TOOL_DEFINITIONS
]

RESPONSES_API_TOOLS: List[Dict[str, Any]] = [
    {"type": "function", **copy.deepcopy(tool_def)} for tool_def in STATIC_TOOL_DEFINITIONS
]


def build_tools(max_phases: int = DEFAULT_MAX_PHASES) -> List[Dict[str, Any]]:
    """Build standard OpenAI tool list with specified `maxItems` (1, 4, 8, or 16 for ablations)."""
    if max_phases == DEFAULT_MAX_PHASES:
        return STATIC_TOOLS
    return [{"type": "function", "function": td} for td in _make_tool_definitions(max_phases)]


def to_responses_tools(tools: Optional[Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    """Normalize tools (raw, Chat-Completions, or Responses format) to Responses API format."""
    if not tools:
        return list(RESPONSES_API_TOOLS)
    out: List[Dict[str, Any]] = []
    for item in tools:
        if "function" in item and isinstance(item["function"], Mapping):
            fn = item["function"]
            out.append(
                {
                    "type": "function",
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": fn["parameters"],
                }
            )
        elif "name" in item and "parameters" in item:
            out.append(
                {
                    "type": "function",
                    "name": item["name"],
                    "description": item.get("description", ""),
                    "parameters": item["parameters"],
                }
            )
        else:
            out.append(dict(item))
    return out


# ---------------------------------------------------------------------------
# Image Encoding & Structured Observation Builder
# ---------------------------------------------------------------------------
def encode_image_to_jpeg_b64(
    img: Any, *, quality: int = 75, max_side: Optional[int] = None,
    image_size: Optional[tuple[int, int]] = None,
) -> str:
    """Fit a frame inside the requested bounds without stretching or upscaling."""
    if isinstance(img, str):
        encoded = img.split(",", 1)[-1] if img.startswith("data:image/") else img
        if Image is None or (max_side is None and image_size is None):
            return encoded
        img = base64.b64decode(encoded)
    if isinstance(img, bytes):
        if Image is None or (max_side is None and image_size is None and img.startswith(b"\xff\xd8")):
            return base64.b64encode(img).decode("ascii")
        with Image.open(io.BytesIO(img)) as frame:
            rgb = frame.convert("RGB")
    elif Image is not None and isinstance(img, Image.Image):
        rgb = img.convert("RGB")
    elif np is not None and isinstance(img, np.ndarray):
        if Image is None:
            raise RuntimeError("PIL is required to encode numpy images to JPEG")
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        rgb = Image.fromarray(img).convert("RGB")
    else:
        raise TypeError(f"Unsupported image type for VLM encoding: {type(img).__name__}")
    bounds = image_size or ((max_side, max_side) if max_side else None)
    if bounds:
        rgb.thumbnail(bounds, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _round_nested(obj: Any, ndigits: int = 3) -> Any:
    """Round floats recursively for compact, deterministic observation JSON."""
    if isinstance(obj, float):
        return round(obj, ndigits)
    if np is not None and isinstance(obj, np.floating):
        return round(float(obj), ndigits)
    if np is not None and isinstance(obj, np.integer):
        return int(obj)
    if np is not None and isinstance(obj, np.ndarray):
        return [_round_nested(x, ndigits) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_round_nested(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _round_nested(v, ndigits) for k, v in obj.items()}
    return obj


def _compact_scene_object(obj: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip None / default-false diagnostic clutter from scene_objects_3d to save uncached tokens."""
    out: Dict[str, Any] = {}
    for k, v in obj.items():
        if str(k).startswith("_") or v is None:
            continue
        if k in ("is_fixture", "is_articulated_part") and v is False:
            continue
        if k == "attachment" and v == "unknown":
            continue
        out[str(k)] = v
    return out


def _motion_context(
    user_intent_override: Optional[str] = None,
    in_flight_cruise: bool = False,
    tcp_velocity_mps: Optional[float] = None,
    queue_horizon_s: Optional[float] = None,
) -> Dict[str, Any]:
    values = {
        "user_intent_override": user_intent_override,
        "in_flight_cruise": in_flight_cruise or None,
        "tcp_velocity_mps": tcp_velocity_mps,
        "queue_horizon_s": queue_horizon_s,
    }
    return {key: value for key, value in values.items() if value is not None}


def build_observation_json(
    *,
    step: int,
    task_instruction: str,
    robot_tcp: Sequence[float],
    gripper_width_m: float,
    last_execution_receipt: Optional[Mapping[str, Any]],
    scene_objects_3d: Optional[Sequence[Mapping[str, Any]]],
    task_belief: str,
    user_intent_override: Optional[str] = None,
    in_flight_cruise: bool = False,
    tcp_velocity_mps: Optional[float] = None,
    queue_horizon_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Assemble the compact structured observation JSON."""
    return {
        **_motion_context(user_intent_override, in_flight_cruise, tcp_velocity_mps, queue_horizon_s),
        "step": int(step),
        "task": str(task_instruction),
        "robot_tcp": _round_nested(list(robot_tcp), ndigits=3),
        "gripper_width_m": round(float(gripper_width_m), 4),
        "last_execution_receipt": _round_nested(dict(last_execution_receipt or {"status": "INIT"}), ndigits=3),
        "scene_objects_3d": _round_nested(
            [_compact_scene_object(o) for o in (scene_objects_3d or [])], ndigits=3
        ),
        "task_belief": str(task_belief or "")[:400],
    }


def build_user_content(
    obs_json: Mapping[str, Any],
    images: Mapping[str, Any],
    *,
    prev_key_image: Any = None,
    api_format: str = "responses",
    image_detail: str = "auto",
    jpeg_quality: int = 75,
    third_person_max_side: Optional[int] = 512,
    wrist_max_side: Optional[int] = 320,
    crops_max_side: Optional[int] = 512,
    include_wrist: bool = True,
    include_crops: bool = True,
    image_size: Optional[tuple[int, int]] = None,
    image_max_dim: Optional[int] = None,
    user_intent_override: Optional[str] = None,
    in_flight_cruise: bool = False,
    tcp_velocity_mps: Optional[float] = None,
    queue_horizon_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Build multimodal user content parts (compact JSON + third_person SoM + optional candidate_crops/wrist)."""
    turn = dict(obs_json)
    turn.update(_motion_context(user_intent_override, in_flight_cruise, tcp_velocity_mps, queue_horizon_s))
    text_str = json.dumps(_round_nested(turn, ndigits=3), separators=(",", ":"), ensure_ascii=False)

    def _text_part(txt: str) -> Dict[str, Any]:
        if api_format == "responses":
            return {"type": "input_text", "text": txt}
        return {"type": "text", "text": txt}

    def _image_part(b64_jpeg: str) -> Dict[str, Any]:
        url = f"data:image/jpeg;base64,{b64_jpeg}"
        if api_format == "responses":
            return {"type": "input_image", "image_url": url, "detail": image_detail}
        return {"type": "image_url", "image_url": {"url": url, "detail": image_detail}}

    parts: List[Dict[str, Any]] = [_text_part(text_str)]

    ordered_keys: List[str] = []
    for preferred in ("third_person", "agentview", "candidate_crops", "wrist", "eye_in_hand"):
        if preferred in images and images[preferred] is not None and preferred not in ordered_keys:
            ordered_keys.append(preferred)
    for k in images:
        if k not in ordered_keys and images[k] is not None:
            ordered_keys.append(k)

    for cam_key in ordered_keys:
        is_wrist = cam_key in ("wrist", "eye_in_hand")
        is_crops = cam_key == "candidate_crops"
        if is_wrist and not include_wrist:
            continue
        if is_crops and not include_crops:
            continue
        is_tp = cam_key in ("third_person", "agentview")
        if is_wrist:
            cap = wrist_max_side
            label = "wrist"
        elif is_crops:
            cap = crops_max_side
            label = "candidate_crops: zoomed #ID views (verify labels & colors)"
        elif is_tp:
            cap = third_person_max_side
            label = "third_person"
        else:
            cap = None
            label = str(cam_key)
        bounds = None
        if is_tp:
            cap = image_max_dim or cap
            bounds = image_size or ((512, 384) if image_max_dim is None and cap == 512 else None)
        eff_q = max(int(jpeg_quality), 88) if is_crops else int(jpeg_quality)
        b64 = encode_image_to_jpeg_b64(images[cam_key], quality=eff_q, max_side=cap, image_size=bounds)
        parts.append(_text_part(f"[{label}]"))
        parts.append(_image_part(b64))

    if prev_key_image is not None:
        b64_prev = encode_image_to_jpeg_b64(prev_key_image, quality=jpeg_quality, max_side=320)
        parts.append(_text_part("[prev_third_person]"))
        parts.append(_image_part(b64_prev))

    return parts

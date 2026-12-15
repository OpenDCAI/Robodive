"""Static system prompt, streaming-first 3-tool schema (1–16 phase Skydive-RUA v4),
domain-agnostic English concept extractor (`extract_scene_concepts`), and multimodal
user-content builder for Real2Real Pure Visual RGB-D + SSE Streaming Liftoff.

ZERO SIMULATOR HACKS & ZERO BENCHMARK OVERFITTING:
- Assumes ONLY real-robot sensors (calibrated RGB-D cameras, open-vocabulary visual
  segmentation + point-cloud geometry, proprioception, and Franka Panda URDF kinematics).
- `extract_scene_concepts` uses general English noun-phrase parsing + universal household
  mechanical part-whole triggers (drawer->handle, stove->knob/switch, door->handle).
- `execute_trajectory` places `"phases"` FIRST in parameter order so SSE streaming yields
  `phases[0]` immediately after TTFT, hiding decode latency inside robot takeoff.
- `STATIC_SYSTEM_PROMPT` and `STATIC_TOOLS` are immutable across turns for Prompt Cache hits.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import re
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
# Domain-Agnostic English Linguistic Concept Extractor (ZERO Benchmark Dicts)
# ---------------------------------------------------------------------------
_ACTION_AND_RELATION_SPLIT = re.compile(
    r"\b(?:"
    r"pick\s+up|put\s+both|put|place|move|push|pull|open|close|turn\s+on|turn\s+off|turn|"
    r"grab|take\s+out|take|drop|set|stack|slide|insert|lift|pour|press|flip|"
    r"and\s+then|then|and|into|inside\s+of|inside|onto|on\s+top\s+of|on\s+the\s+top\s+of|"
    r"on\s+the\s+left\s+of|on\s+the\s+right\s+of|in\s+front\s+of|at\s+the\s+back\s+of|"
    r"next\s+to|between|behind|beside|near|under|above|over|from|to|in|on|at|with|by"
    r")\b",
    flags=re.IGNORECASE,
)

_LEADING_FILLER = re.compile(
    r"^(?:the|a|an|this|that|both|all|it|them|its|one|two|of|for)\b\s*",
    flags=re.IGNORECASE,
)

_SPATIAL_QUALIFIERS = re.compile(
    r"^(?:top|middle|bottom|upper|lower|left|right|front|back|rear|center|central|"
    r"side|open|closed|first|second|nearest|farthest)\s+(?:side\s+of\s+)?",
    flags=re.IGNORECASE,
)

_TRAILING_FILLER = re.compile(
    r"\s+\b(?:of|the|a|an|it|them|there|here|compartment|region|area|side|surface)\b$",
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
        "object",
        "objects",
        "thing",
        "item",
        "table",
        "tabletop",
        "table center",
        "compartment",
        "back compartment",
        "front compartment",
        "left compartment",
        "right compartment",
    }
)

# Universal household mechanical part-whole triggers (zero brand/benchmark lookups)
_UNIVERSAL_MECHANICAL_PARTS: Sequence[tuple[re.Pattern[str], Sequence[str]]] = (
    (re.compile(r"\b(?:drawer|cabinet)\b", re.IGNORECASE), ("cabinet", "drawer handle")),
    (re.compile(r"\b(?:stove|burner)\b", re.IGNORECASE), ("stove knob", "switch")),
    (re.compile(r"\b(?:microwave|fridge|refrigerator|oven|door)\b", re.IGNORECASE), ("door handle",)),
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
    Zero benchmark-specific brand dictionaries or task-ID rules.
    """
    raw = str(task_instruction or "").strip()
    if not raw:
        return ["object"]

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
            base = _SPATIAL_QUALIFIERS.sub("", cleaned).strip()
            base = _clean_noun_phrase(base) if base else ""
            chosen = base or cleaned
            if chosen.endswith("ies") and len(chosen) > 4:
                chosen = chosen[:-3] + "y"
            elif chosen.endswith(("xes", "ches", "shes")) and len(chosen) > 4:
                chosen = chosen[:-2]
            elif chosen.endswith("s") and not chosen.endswith(("ss", "us", "is", "as", "os")) and len(chosen) > 3:
                chosen = chosen[:-1]
            _add(chosen)

    for pattern, extras in _UNIVERSAL_MECHANICAL_PARTS:
        if pattern.search(raw):
            for ex in extras:
                _add(ex)

    return concepts[: max(1, int(max_concepts))]


# ---------------------------------------------------------------------------
# Immutable Skydive-RUA v4 System Prompt (100% Domain-Agnostic Real2Real)
# ---------------------------------------------------------------------------
STATIC_SYSTEM_PROMPT: str = """You are a precision 7-DoF Franka Panda tabletop manipulation controller inside the Skydive-RUA Real2Real Streaming Harness.
Emit ONE valid function tool call per turn (`execute_trajectory`, `query_3d_point`, or `finish_task`).
Never output explanatory prose outside the tool call.

## 1. Calibrated Robot Base Frame & Gripper Conventions (`robot_base`)
- Positions `[x, y, z]` are in meters and orientations `[roll, pitch, yaw]` are in radians in the calibrated `robot_base` frame (`+X` forward from robot base, `+Y` robot-left, `+Z` up above the detected support plane).
- **Camera-grounded spatial relations**: When interpreting viewer-relative directions (`"left of"`, `"right of"`, `"in front of"`, `"behind"`), cross-reference the `third_person` image against the 3D `[x, y, z]` coordinates of labeled landmarks in `scene_objects_3d` so your target vector matches the observed camera perspective.
- **Top-down parallel-jaw orientation**: Nominal top-down pose is `[roll=3.1416, pitch=0, yaw]`. At `yaw=0`, jaws open along `Y`; at `yaw=1.571`, jaws open along `X`. Use an object's provided `grasp_yaw` (or `handle_rpy` for angled handles). Because parallel jaws are 180°-symmetric, keep top-down `yaw` within `[-1.571, +1.571]` and within `1.57 rad` of current `robot_tcp[5]` (wrapping by `±3.142` as needed to respect wrist joint limits).
- **6-DoF Tilt Sign (Right-Hand Rule)**: Relative to top-down `[roll=3.1416, pitch=0, yaw]`, rolling past `±3.1416` into negative `roll` (e.g., `-2.0` to `-1.6 rad`) tilts the tool Z-axis toward `+Y`, whereas positive `roll` (`+1.6` to `+2.5 rad`) tilts it toward `-Y`; if `PREVIEW_REJECTED` reports an IK joint-limit failure on a tilted pose, flip the tilt sign or reduce tilt angle toward a reachable posture.
- **NORMALIZED GRIPPER**: `gripper` is strictly normalized: `1` = fully open, `0` = fully closed. NEVER copy `gripper_width_m` (meters) into `gripper`.
- **Safe Clearance**: NEVER command any waypoint below the calibrated support-plane safety floor (`z_table_safe` / `safe_z_min`) — never subtract below a provided `grasp_point[2]` on low or flat objects — and stay within the robot's comfortable reach envelope. Before translating laterally across a workspace with nearby objects or fixtures, lift to clear surrounding obstacles (`z_transit >= max_nearby_z_top + 0.08m`, clamped within safe reach) before descending vertically to the target.

## 2. Active RGB-D Perception & Fallback `query_3d_point`
- `scene_objects_3d` is produced purely from calibrated RGB-D cameras and open-vocabulary visual segmentation, matching numbered Set-of-Mark (SoM) IDs on `third_person`.
- Standard geometric fields: `{id, label, color, center, bbox_size, z_top, grasp_point, grasp_yaw, rim_offset_xy, is_fixture}`.
- Visually detected articulated parts may also expose geometric affordances: `handle_point`, `handle_rpy`, `surface_normal`, `normal_confidence`, `pull_axis`, `push_axis`, `knob_point`, `control_point`, `open_state`, `interior_center`.
- **Visual Verification & Zoomed Crops**:
  - Detector labels in `scene_objects_3d` may be coarse, generic (e.g., `object`, `container`, `package`, `box`, `mug`), or duplicated across visually distinct items. ALWAYS inspect `third_person` and `[candidate_crops]` (zoomed `#ID` panels + `color` hints) to match each target by its actual visual appearance, packaging, shape, and spatial layout — NEVER discard an existing `#ID` merely because its text label is coarse or approximate.
- **Strict Fallback `query_3d_point(camera_id, u, v)`**: Call `query_3d_point("third_person"|"wrist", u, v)` ONLY when a required target location, sub-compartment, or unsegmented object has NO corresponding `#ID` in `scene_objects_3d`. Once `QUERY_OK` returns `point_3d`, immediately execute using that `point_3d` (or the closest visible `#ID`) — NEVER call `query_3d_point` repeatedly in consecutive turns.

## 3. General Physical Grasp & Placement Geometry
- **Aperture & Rim-Offset Compensation**: The parallel-jaw gripper has finite maximum aperture (`~0.08 m`). Wide or hollow objects exceed jaw width and are grasped on a pinchable rim using their provided `grasp_point` and `grasp_yaw`. Since `grasp_point[:2] = center[:2] + rim_offset_xy`, place a rim-grasped object centered at target `[tx, ty]` (keeping `grasp_yaw`) by commanding **`px = tx + rim_offset_xy[0], py = ty + rim_offset_xy[1]`**.
- **Support-Surface Placement**: Let `h_below = max(0, src.grasp_point[2] - (src.center[2] - 0.5 * src.bbox_size[2]))` be the vertical distance from the gripper TCP to the bottom of the held object. On an open flat support surface, shelf, or rack, descend smoothly so the held object's base settles gently just above the target support height (`z_release ≈ support_z + h_below + 0.01m`) before opening the gripper — avoid high mid-air drops where objects bounce, roll, or tip, and avoid forceful downward pressing.
- **Walled Containers & Organizers (Rigid-Body Rim Clearance)**: To carry a held object over a walled container without colliding with or shoving the container wall, transit at **`z_transit >= tgt.z_top + src.bbox_size[2]`** (clamped within safe arm reach) so the entire held object clears the container's upper rim. Align strictly inside the container's horizontal interior footprint (away from outer walls and dividers, using `center` and `bbox_size`). Before lowering below `tgt.z_top`, confirm the interior opening cleanly exceeds `held_width + 2 * finger_clearance` and is clear of walls, dividers, and existing contents; whenever opening clearance is tight or the held object is bulky relative to the cavity, release at or above **`tgt.z_top + h_below`** so the object enters cleanly without wedging or shoving the container. When placing multiple objects into the same container, separate their target XY coordinates inside the interior footprint so objects do not collide or bounce out.
- **Thin Flat Objects**: Use the object's observed pinchable rim `grasp_point` (never commanding `z` below `grasp_point[2]` or `z_table_safe`), or a smooth closed-gripper lateral push at the object's observed midpoint height (`>= z_table_safe`) along the support surface if grasping is infeasible.

## 4. Streaming-First Compact CSV Phases (1–16 Phases — EMIT `phases` FIRST!)
Our Streaming Liftoff engine begins moving the robot as soon as `phases[0]` finishes streaming while remaining phases decode concurrently. Batch a complete pick-and-place sub-skill (or chained multi-object sub-skills when all targets are already visible) into ONE `execute_trajectory` call (up to 16 phases). The hardware Watchdog monitors every `grasp` and `lift` phase and aborts early on slip or stall.

Each entry in `phases` MUST be a compact CSV string using 1-char phase and speed codes:
- **Top-down (`roll=3.1416, pitch=0`)**: `"c,x,y,z,yaw,g,s"` (append `,h` when `expect_holding=true`)
- **Full 6-DoF (handles/angled wrist)**: `"c,x,y,z,r,p,y,g,s"` (append `,h` when `expect_holding=true`)
- Codes: `c` in `{a=approach, d=descend, g=grasp, l=lift, m=move, r=release, p=push, x=align}`; `g` is `0` (closed) or `1` (open); `s` in `{f=fast, n=normal, p=precise}`; `,h` enables holding watchdog.

**General Macro Patterns** (`[gx,gy,gz]=src.grasp_point`, `yaw=src.grasp_yaw`, `[px,py]=[tx+dx,ty+dy]`):
- **Placement / deposit goals**: `["a,gx,gy,z_approach,yaw,1,f","d,gx,gy,gz,yaw,1,p","g,gx,gy,gz,yaw,0,p,h","l,gx,gy,z_transit,yaw,0,n,h","m,px,py,z_transit,yaw,0,f,h","d,px,py,z_release,yaw,0,p,h","r,px,py,z_release,yaw,1,n","l,px,py,z_clear,yaw,1,f"]`
- **Lift-and-hold / maintained-contact goals**: Omit `release` and open-gripper `retract` phases — keep `g=0` with `,h` at the requested holding/inspection pose so the terminal state matches the instruction.

**General Articulated Mechanism Interaction (Closed-Loop)**:
- **Handles, prismatic sliders, and hinged panels**: Treat `surface_normal` and `handle_rpy` strictly as approach cues (`motion_axis_verified=false` until motion is observed). Distinguish prismatic sliders (translating along a rail) from hinged doors or lids (pivoting along an arc around their hinge axis — never assume a hinged panel translates linearly). Actuate in guarded increments along the inferred rail or hinge arc, monitoring contact resistance and successive visual frames to stop exactly at the requested end state (and never close a door or drawer unless explicitly requested). For prismatic surface pushes or closing a flat sliding face when an angled wrist posture is kinematically constrained near the support surface, use a collision-free vertical closed gripper (`g=0`) behind the contact face along the sliding direction, then visually verify completion on the next turn before calling `finish_task`.
- **Controls, knobs, and switches**: Infer the actuation mode (rotary shaft, toggle throw, or linear press), axis, and target setting from visible geometry and markings at `control_point`/`knob_point`. Actuate in controlled, torque-limited increments with no fixed minimum angle or stroke, and visually verify the resulting state or indicator change on the next turn before calling `finish_task`.
- **Enclosures and cavities**: Open closed enclosures first so the interior is visually observed; when placing an object inside a cavity or front-opening enclosure, align the approach path and 6-DoF wrist orientation to clear the bezel/frame cleanly before releasing and retracting.

## 5. Watchdog Receipts & Closed-Loop Recovery
- `EARLY_STOP_EMPTY_GRASP`: Gripper closed without holding an object (missed or displaced). Read the fresh `scene_objects_3d` and images, open the gripper (`1`), and re-plan at the updated grasp point. Never repeat identical failed coordinates twice — vary grasp height, switch between rim and center, or rotate yaw by `±1.571` if a grasp repeatedly slips.
- `EARLY_STOP_COLLISION`: Force overload or physical stall detected. Lift to clear obstacles, shift laterally away from contact, and retry with `p` (precise).
- `PREVIEW_REJECTED`: Local kinematics/safety preview rejected a waypoint (safety floor or reachability). Adjust the rejected waypoint per `reason` and re-submit.
- `IN_FLIGHT_PREFETCH`: Robot is completing arrival at `target_tcp`; plan the next sub-skill seamlessly from `target_tcp`.
- `QUERY_OK`: Use the returned `point_3d` directly in your next `execute_trajectory`.
- `scene_deltas` (when present in `last_execution_receipt`): RGB-D observed 3D displacements (`moved_m`, `delta_xyz`) since the previous turn — inspect `scene_deltas` alongside the fresh image to verify that manipulated objects or panels actually moved to the intended state (and that no container was inadvertently shoved) before declaring `finish_task`.

## 6. Ultra-Terse Output & Instruction-Matched Termination
- Always emit `phases` FIRST, then `subgoal_summary` (**<= 4 words**) and `updated_belief` (**<= 6 words**); round coordinates to **3 decimals**.
- **Instruction-Matched Terminal State**: Match the final gripper and arm pose to the task instruction — for placement/deposit goals, open the gripper and lift clear of manipulated objects; for lifting, holding, or maintained-contact goals, keep the gripper closed (`g=0`) at the requested target pose without releasing.
- **Single-Pass Fast Termination (`end_after_macro`)**: Set `"end_after_macro": true` on `execute_trajectory` ONLY for single-object non-articulated tabletop pick-and-place or lift-and-hold macros where every target coordinate is already observed in `scene_objects_3d` and the macro brings the scene to the instruction's complete terminal state. If all phases complete cleanly with zero watchdog aborts (`status == "OK"`), the controller terminates immediately without an extra VLM verification round-trip; if any watchdog triggers early, the loop automatically returns to you for closed-loop recovery. **NEVER set `end_after_macro` to `true` on multi-object chained macros (`>= 2` objects), articulated mechanisms (drawers, doors, knobs, switches), pushing/sliding actions, or enclosures** — always visually verify the resulting state and `scene_deltas` on the next turn before calling `finish_task`.
- Call `finish_task(status="success", reason=...)` when a prior turn already completed the task and BOTH visual evidence and `scene_deltas` confirm ALL goal conditions in the instruction are satisfied (gripper open and clear for placement/deposit goals, or holding/contacting as requested for hold/contact goals).
"""


def build_system_prompt(max_phases: int = DEFAULT_MAX_PHASES) -> str:
    """Return the immutable static system prompt, optionally constrained for ablations (1, 4, 8, or 16)."""
    if max_phases >= 16:
        return STATIC_SYSTEM_PROMPT
    if max_phases == 8:
        return (
            STATIC_SYSTEM_PROMPT
            + "\n\n## ABLATION CONSTRAINT\n"
            + "- Emit at most **8 phases** per `execute_trajectory` call (1 complete sub-skill per turn).\n"
        )
    if max_phases == 4:
        return (
            STATIC_SYSTEM_PROMPT
            + "\n\n## ABLATION CONSTRAINT\n"
            + "- Emit at most **4 phases** per `execute_trajectory` call.\n"
        )
    return (
        STATIC_SYSTEM_PROMPT
        + f"\n\n## ABLATION CONSTRAINT\n"
        + f"- Emit at most **{max(1, int(max_phases))} phase(s)** per `execute_trajectory` call.\n"
    )


# ---------------------------------------------------------------------------
# Streaming-First 3-Tool Schema (`phases` FIRST for immediate SSE liftoff)
# ---------------------------------------------------------------------------
def _make_tool_definitions(max_phases: int = DEFAULT_MAX_PHASES) -> List[Dict[str, Any]]:
    cap = max(1, min(16, int(max_phases)))
    return [
        {
            "name": "execute_trajectory",
            "description": (
                f"Execute 1 to {cap} sequential TCP waypoints in robot_base frame (m, rad). "
                "Emit `phases` FIRST for streaming liftoff. Each phase is a compact CSV string: "
                "'c,x,y,z,yaw,g,s[,h]' (top-down roll=3.1416,pitch=0) OR 'c,x,y,z,r,p,y,g,s[,h]' (6-DoF). "
                "c: a=approach,d=descend,g=grasp,l=lift,m=move,r=release,p=push,x=align; "
                "g: 0(close)|1(open); s: f=fast,n=normal,p=precise; optional ',h' if expect_holding."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "phases": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": cap,
                        "items": {"type": "string"},
                        "description": "Compact CSV phases emitted FIRST: 'c,x,y,z,yaw,g,s[,h]' or 6-DoF 'c,x,y,z,r,p,y,g,s[,h]'.",
                    },
                    "subgoal_summary": {
                        "type": "string",
                        "description": "Ultra-short label for current subgoal, <= 4 words.",
                    },
                    "updated_belief": {
                        "type": "string",
                        "description": "Ultra-terse task state, <= 6 words.",
                    },
                    "end_after_macro": {
                        "type": "boolean",
                        "description": (
                            "Optional. Set true ONLY for single-object non-articulated tabletop pick-and-place "
                            "or lift-and-hold macros that reach the instruction's complete terminal state "
                            "(NEVER set true on multi-object chained macros, drawers, doors, knobs, switches, "
                            "pushes, or enclosures — always visually verify those); terminates on clean OK receipt."
                        ),
                    },
                },
                "required": ["phases", "subgoal_summary", "updated_belief"],
            },
        },
        {
            "name": "query_3d_point",
            "description": (
                "Fallback tool when an unlabeled point/part/compartment needs exact 3D base coordinates "
                "from pixel (u, v) on camera_id (native camera image pixel coordinates)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "camera_id": {"type": "string", "enum": ["third_person", "wrist"]},
                    "u": {"type": "integer"},
                    "v": {"type": "integer"},
                },
                "required": ["camera_id", "u", "v"],
            },
        },
        {
            "name": "finish_task",
            "description": "Call only when visual evidence confirms all task conditions are satisfied.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["success", "unrecoverable"]},
                    "reason": {"type": "string"},
                },
                "required": ["status", "reason"],
            },
        },
    ]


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
def encode_image_to_jpeg_b64(img: Any, *, quality: int = 85, max_side: Optional[int] = None) -> str:
    """Convert raw JPEG bytes, base64/data-URL str, PIL Image, or RGB numpy array to base64 JPEG."""
    if isinstance(img, bytes):
        if max_side is None and len(img) >= 2 and img[0] == 0xFF and img[1] == 0xD8:
            return base64.b64encode(img).decode("ascii")
        if Image is not None:
            with Image.open(io.BytesIO(img)) as pil_img:
                rgb = pil_img.convert("RGB")
                if max_side is not None and max(rgb.size) > max_side:
                    rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=quality)
                return base64.b64encode(buf.getvalue()).decode("ascii")
        return base64.b64encode(img).decode("ascii")

    if isinstance(img, str):
        if img.startswith("data:image/"):
            comma = img.find(",")
            return img[comma + 1 :] if comma != -1 else img
        return img

    if Image is not None and isinstance(img, Image.Image):
        rgb = img.convert("RGB")
        if max_side is not None and max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    if np is not None and isinstance(img, np.ndarray):
        if Image is None:
            raise RuntimeError("PIL is required to encode numpy images to JPEG")
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        rgb = Image.fromarray(arr).convert("RGB")
        if max_side is not None and max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    raise TypeError(f"Unsupported image type for VLM encoding: {type(img).__name__}")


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


def build_observation_json(
    *,
    step: int,
    task_instruction: str,
    robot_tcp: Sequence[float],
    gripper_width_m: float,
    last_execution_receipt: Optional[Mapping[str, Any]],
    scene_objects_3d: Optional[Sequence[Mapping[str, Any]]],
    task_belief: str,
) -> Dict[str, Any]:
    """Assemble the compact structured observation JSON."""
    return {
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
    jpeg_quality: int = 85,
    third_person_max_side: Optional[int] = 512,
    wrist_max_side: Optional[int] = 320,
    crops_max_side: Optional[int] = 384,
    include_wrist: bool = True,
    include_crops: bool = True,
) -> List[Dict[str, Any]]:
    """Build multimodal user content parts (compact JSON + third_person SoM + optional candidate_crops/wrist)."""
    text_str = json.dumps(_round_nested(dict(obs_json), ndigits=3), separators=(",", ":"), ensure_ascii=False)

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
        b64 = encode_image_to_jpeg_b64(images[cam_key], quality=jpeg_quality, max_side=cap)
        parts.append(_text_part(f"[{label}]"))
        parts.append(_image_part(b64))

    if prev_key_image is not None:
        b64_prev = encode_image_to_jpeg_b64(prev_key_image, quality=jpeg_quality, max_side=320)
        parts.append(_text_part("[prev_third_person]"))
        parts.append(_image_part(b64_prev))

    return parts

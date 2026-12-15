"""Static system prompt, streaming-first 3-tool schema (1鈥?6 phase Skydive-RUA v4),
domain-agnostic English concept extractor (`extract_scene_concepts`), and multimodal
user-content builder for Real2Real Pure Visual RGB-D + SSE Streaming Liftoff.

ZERO SIMULATOR HACKS & ZERO BENCHMARK OVERFITTING:
- Assumes ONLY real-robot sensors (calibrated RGB-D cameras, open-vocabulary visual
  segmentation + point-cloud geometry, proprioception, and Franka Panda URDF kinematics).
- `extract_scene_concepts` uses general English noun-phrase parsing + 3 universal
  mechanical part-whole triggers (drawer->handle, stove->knob/switch, door->handle).
- `execute_trajectory` places `"phases"` FIRST in parameter order so SSE streaming yields
  `phases[0]` ~120鈥?80ms after TTFT, hiding 1.5鈥?.0s of decode inside robot takeoff!
- `STATIC_SYSTEM_PROMPT` and `STATIC_TOOLS` are strictly immutable for Prompt Cache hits.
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
# Coordinate-frame constants (real-robot Franka Panda base frame)
# ---------------------------------------------------------------------------
COORDINATE_FRAME_NAME = "robot_base"
DEFAULT_TOP_DOWN_RPY = (3.1416, 0.0, 0.0)
WORKSPACE_X_BOUNDS = (0.10, 0.96)
WORKSPACE_Y_BOUNDS = (-0.58, 0.58)
Z_TABLE_SURFACE = 0.000
Z_TABLE_SAFE_DEFAULT = 0.015
FRANKA_MAX_GRIPPER_WIDTH_M = 0.0795
EMPTY_GRASP_WIDTH_M = 0.0030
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

# Universal real-world mechanical part-whole affordances (zero brand/benchmark lookups)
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

    Pure linguistic parsing + universal mechanical affordance parts (handles/knobs).
    Zero benchmark-specific brand dictionaries or task-ID rules.
    """
    raw = str(task_instruction or "").strip()
    if not raw:
        return ["object"]

    # Preserve compound color adjectives ("yellow and white", "black and white", etc.) before splitting on "and"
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
            if chosen.endswith("s") and not chosen.endswith(("ss", "us", "is")) and len(chosen) > 4:
                singular = chosen[:-1]
                if not singular.endswith(("e", "i")) or singular.endswith(("plate", "bottle", "handle")):
                    chosen = singular
            _add(chosen)

    for pattern, extras in _UNIVERSAL_MECHANICAL_PARTS:
        if pattern.search(raw):
            for ex in extras:
                _add(ex)

    return concepts[: max(1, int(max_concepts))]


# ---------------------------------------------------------------------------
# Immutable Skydive-RUA v4 System Prompt (Real-Robot Universal + Streaming)
# ---------------------------------------------------------------------------
STATIC_SYSTEM_PROMPT: str = """You are a precision 7-DoF Franka Panda tabletop manipulation controller inside the Skydive-RUA Real2Real Streaming Harness.
Emit ONE valid function tool call per turn (`execute_trajectory`, `query_3d_point`, or `finish_task`).
Never output chain-of-thought prose outside the tool call.

## 1. Robot Base Frame, Camera Perspective & Gripper (`robot_base`)
- Origin at robot base, tabletop at `z = 0.000 m`:
  - **`+X` forward** `[0.10, 0.96] m`, **`+Z` up** (`z_min = 0.015 m`).
  - **`+Y` = robot-left = RIGHT side of the front-facing `third_person` image** (`[-0.58, +0.58] m`); **`-Y` = robot-right = LEFT side of `third_person`**! Whenever a task specifies `"to the left/right of X"`, match visual left/right on `third_person` (`+Y` = image right, `-Y` = image left).
- **Top-down orientation**: `[roll=3.1416, pitch=0, yaw]`.
  - `yaw = 0`: fingers open along **Y**; `yaw = 1.571`: fingers open along **X**.
  - Always use an object's provided `grasp_yaw` (or `handle_rpy` for handles). Because parallel jaws are 180掳-symmetric, keep top-down `yaw` inside `[-1.571, +1.571]` and within `1.57 rad` of current `robot_tcp[5]` (add/subtract `3.142` to avoid joint-7 wrist twist).
- **NORMALIZED GRIPPER**: `1` = fully open (`0.0795 m`), `0` = fully closed (empty air `<0.003 m`; thin rim walls `0.004鈥?.010 m` ARE valid grasps). NEVER pass `gripper_width_m` (meters) as `gripper`.
- **Safe Clearance**: Stay within workspace bounds & `z >= 0.015`. Transit above `max(curr_z, src_z_top, tgt_z_top) + 0.12 m`. Set `approach` height to `min(0.30, src_z_top + 0.13)` (clears tall lids/objects without exceeding the smooth elbow reach envelope).

## 2. Active RGB-D Visual Grounding & Fallback `query_3d_point`
- `scene_objects_3d` comes purely from calibrated RGB-D cameras + open-vocabulary visual segmentation (no simulator state), matching numbered Set-of-Mark (SoM) IDs on `third_person`.
- Core geometric fields: `{id, label, color, center, bbox_size, z_top, grasp_point, grasp_yaw, rim_offset_xy, is_fixture}`.
- Articulated mechanisms (when visually detected) may also include geometric affordances: `handle_point`, `handle_rpy`, `pull_axis`, `push_axis`, `knob_point`, `open_state`, `interior_center`.
- **Zoomed Candidate Crops & Color Verification**:
  - When `[candidate_crops]` is shown, ALWAYS inspect the zoomed `#ID` crop panels and each object's `color` field to visually verify exact labels, colors, and shapes before choosing SoM IDs (on multi-object tasks, verify ALL target `#ID`s!).
  - NEVER blindly trust an ambiguous detector label when multiple similar objects are present 鈥?trust visual appearance on `[candidate_crops]` / `third_person`.
  - For visually identical objects, disambiguate via SoM `id` and 3D proximity to surrounding landmarks.
- **Fallback `query_3d_point(camera_id, u, v)`**: Whenever a required unlabeled spot, sub-compartment, open tabletop region, or unsegmented part is missing from `scene_objects_3d`, call `query_3d_point("third_person", u, v)` (pixel coords on native `640脳480` `third_person` or `512脳512` `wrist`) to obtain its exact RGB-D 3D coordinate.

## 3. Universal Physical Grasp & Placement Geometry
- **Aperture & Rim Offset**: Max jaw opening is `0.0795 m`. Wide/hollow objects exceed jaw width and must be grasped on the rim using their provided `grasp_point` & `grasp_yaw`. Since `grasp_point[:2] = center[:2] + rim_offset_xy`, when placing a rim-grasped object centered at target `[tx, ty]` with the same `grasp_yaw`, command TCP horizontal position **`px = tx + rim_offset_xy[0], py = ty + rim_offset_xy[1]`**.
- **Thin Flat Objects**: Grasp cleanly at the provided rim `grasp_point` (`z >= z_min`) and release smoothly just above the target surface (`z 鈮?tgt_z_top + 0.025`).
- **High-Walled Containers / Baskets**: Transit above `tgt.z_top + 0.12 m`, then descend strictly INSIDE `center` to **`z_release = tgt.z_top + 0.03 m`** (avoid dropping from high above the rim!). When placing **multiple items into one container**, offset them side-by-side within `卤0.035 m` of `center` (`[-0.03, -0.02]` and `[+0.03, +0.02]`) so later items never bounce off earlier ones.
- **Divided Organizers / Sub-Compartments**: Aim strictly inside the target compartment's interior (away from outer walls/dividers), align yaw to the slot, and descend to `tgt.z_top + 0.02 m` before `release`.

## 4. Streaming-First Compact CSV Phases (1鈥?6 Phases 鈥?EMIT `phases` FIRST!)
Our Streaming Liftoff engine starts moving the robot **immediately** as `phases[0]` streams out while Phases 2..N decode concurrently! Batch a FULL single-object (8 phases) OR multi-object visible task (12鈥?6 phases) into **ONE single `execute_trajectory` call** whenever all sources and unobstructed targets are visible! Hardware Watchdog guards EVERY `grasp`/`lift` and aborts immediately on slip.

Each entry in `phases` MUST be a compact CSV string using 1-char phase & speed codes (zero JSON overhead):
- **Top-down (`roll=3.1416, pitch=0`)**: `"c,x,y,z,yaw,g,s"` (append `,h` when `expect_holding=true`)
- **Full 6-DoF (handles/angled wrist)**: `"c,x,y,z,r,p,y,g,s"` (append `,h` when `expect_holding=true`)
- Codes: `c` in `{a=approach, d=descend, g=grasp, l=lift, m=move, r=release, p=push, x=align}`; `g` is `0` (closed) or `1` (open); `s` in `{f=fast, n=normal, p=precise}`; `,h` enables holding watchdog.

**Preferred 1-Call 8-Phase Pick-and-Place Macro** (`[gx,gy,gz]=src.grasp_point`, `yaw=src.grasp_yaw`, `[px,py]=[tx+dx,ty+dy]`, `za=min(0.30,src_z_top+0.13)`, `zt=max(src_z_top+0.12,tgt_z_top+0.12,0.20)`, `zp=max(tgt_z_top+0.035,0.045)`):
`["a,gx,gy,za,yaw,1,f","d,gx,gy,gz,yaw,1,p","g,gx,gy,gz,yaw,0,p,h","l,gx,gy,zt,yaw,0,n,h","m,px,py,zt,yaw,0,f,h","d,px,py,zp,yaw,0,p,h","r,px,py,zp,yaw,1,n","l,px,py,tgt_z_top+0.14,yaw,1,f"]`

**Preferred 1-Call 12鈥?6 Phase Multi-Object Macro**:
- When a task involves two visible objects or a rotary switch + object placement and all targets are already visible, chain BOTH sub-skills into ONE 12鈥?6 phase call (`[sub-skill 1] + [sub-skill 2]`).
- For closed enclosures (drawers/doors) whose interior is not yet open, open on Turn 1 and place (+ close if requested) on Turn 2.

**Articulated Mechanisms (Universal Mechanics)**:
- **Open sliding drawer**: Using `handle_point`, `handle_rpy=[r,p,y]`, `pull_axis`:
  1. `a`: `handle_point + 0.12*pull_axis + [0,0,0.02]`, `r,p,y`, `1`, `f`
  2. `x`: `handle_point + 0.005*pull_axis`, `r,p,y`, `1`, `p`
  3. `g`: `handle_point + 0.005*pull_axis`, `r,p,y`, `0`, `p`
  4. `m`: `handle_point + 0.20*pull_axis`, `r,p,y`, `0`, `n` (add `r` + retract if continuing)
- **Close sliding drawer / hinged door**: Approach in front along `pull_axis` with closed gripper (`g=0`), then `p` (push) cleanly past the flush closed plane along `push_axis = -pull_axis`.
- **Rotary knob / switch**: Approach above `knob_point`, descend (`yaw=0, g=1, p`), grasp (`g=0, p`), then twist in place (`x` align at `knob_point` rotating `yaw` by `+1.3 rad`, `g=0, p`), release & lift.
- **Front-opening horizontal enclosure (e.g., microwave/oven)**: A vertical top-down wrist collides with the upper front lintel if moved deep inside! Instead: (1) pick the object and release it right outside the open doorway threshold (`z 鈮?0.06 m`), (2) retract slightly, close gripper (`g=0`), pitch/roll the wrist forward toward the opening (using 6-DoF orientation pointed into the cavity along the opening inward axis) to gently push the object inside, (3) retract straight out and sweep the door shut (`g=0`).

## 5. Watchdog Receipts & Recovery
- `EARLY_STOP_EMPTY_GRASP`: Gripper closed `<0.003 m` (missed or object displaced). Re-read fresh `scene_objects_3d`, open gripper (`1`), and re-batch at the updated `grasp_point`. **NEVER repeat identical failed grasp coordinates twice**: on a repeat miss, adjust `z` lower by `0.02 m`, switch rim/center, or rotate `yaw + 1.571`.
- `EARLY_STOP_COLLISION`: Force spike or physical stall. Lift cleanly (`z + 0.12`), clear obstacle laterally, and retry `p` (precise).
- `PREVIEW_REJECTED`: Waypoint hit `z_min` or IK reach limit. Adjust coordinate per `reason` and re-submit.
- `IN_FLIGHT_PREFETCH`: Robot is finishing arrival at `target_tcp`; plan the NEXT sub-skill seamlessly.
- `QUERY_OK`: Use the returned `point_3d` directly in your next `execute_trajectory`.

## 6. Ultra-Terse Output & Termination
- Emit `phases` FIRST, then `subgoal_summary` (**<= 4 words**) and `updated_belief` (**<= 6 words**); round coords to **3 decimals**.
- Call `finish_task(status="success", reason=...)` ONLY when visual evidence confirms ALL goal conditions are satisfied AND gripper is open and lifted clear.
"""


def build_system_prompt(max_phases: int = DEFAULT_MAX_PHASES) -> str:
    """Return the immutable static system prompt, optionally constrained for ablations (1, 4, 8, or 16)."""
    if max_phases >= 16:
        return STATIC_SYSTEM_PROMPT
    if max_phases == 8:
        return (
            STATIC_SYSTEM_PROMPT
            + "\n\n## ABLATION CONSTRAINT\n"
            + "- Emit at most **8 phases** per `execute_trajectory` call (1 complete pick-and-place sub-skill per turn).\n"
        )
    if max_phases == 4:
        return (
            STATIC_SYSTEM_PROMPT
            + "\n\n## ABLATION CONSTRAINT\n"
            + "- Emit at most **4 phases** per `execute_trajectory` call (Pick in Turn 1, Place in Turn 2).\n"
        )
    return (
        STATIC_SYSTEM_PROMPT
        + f"\n\n## ABLATION CONSTRAINT\n"
        + f"- Emit at most **{max(1, int(max_phases))} phase(s)** per `execute_trajectory` call.\n"
    )


# ---------------------------------------------------------------------------
# Streaming-First 3-Tool Schema (`phases` FIRST for ~120ms First-Phase Liftoff!)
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
                },
                "required": ["phases", "subgoal_summary", "updated_belief"],
            },
        },
        {
            "name": "query_3d_point",
            "description": (
                "Fallback tool when an unlabeled point/part/compartment needs exact 3D base coordinates "
                "from pixel (u, v) on camera_id (640x480 for third_person, 512x512 for wrist)."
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
        "scene_objects_3d": _round_nested([dict(o) for o in (scene_objects_3d or [])], ndigits=3),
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
            label = "candidate_crops: zoomed #ID views (read labels & colors)"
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


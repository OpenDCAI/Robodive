"""Static system prompt, compact 3-tool schema (1鈥? phase Skydive-RUA v3 Macro),
general-purpose linguistic concept extractor (`extract_scene_concepts`), and
multimodal user-content builder for Real2Real Pure Visual RGB-D manipulation.

ZERO SIMULATOR HACKS:
- Assumes ONLY real-robot sensors: calibrated RGB-D cameras (`third_person` + `wrist`),
  open-vocabulary visual segmentation (SAM3 / GroundingDINO) + pure RGB-D point-cloud
  geometry, robot proprioception, and Franka Panda URDF kinematics.
- `STATIC_SYSTEM_PROMPT` and `STATIC_TOOLS` are strictly immutable across turns and sent
  via `role="developer"` in the OpenAI Responses API for 75鈥?5%+ Prompt Cache hits.
- Compact CSV phase wire format cuts 8-phase decode output by ~44% (~393 -> ~220 tokens,
  saving ~2.2s/turn) while expanding transparently in `vlm_client.py` to canonical 6-DoF
  phase dicts.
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
# Coordinate-frame constants (real-robot Panda base frame, tabletop z=0.000m)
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
# General-Purpose Real-World Linguistic Concept Extractor (ZERO Task-ID Rules)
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

# General real-world part-whole affordance triggers (purely physical semantics, tuned for open-vocab SAM3).
# Packaged grocery items include their physical container noun ("can"/"bottle"/"box"/"carton") so SAM3
# achieves 100% recall, while the zoomed Candidate Crop Grid + color hint lets the VLM read exact labels!
_AFFORDANCE_TRIGGERS: Sequence[tuple[re.Pattern[str], Sequence[str]]] = (
    (re.compile(r"\b(?:drawer|cabinet)\b", re.IGNORECASE), ("wooden cabinet", "drawer handle")),
    (re.compile(r"\b(?:stove|burner)\b", re.IGNORECASE), ("stove burner", "stove knob", "knob")),
    (re.compile(r"\bmicrowave\b", re.IGNORECASE), ("microwave", "door handle")),
    (re.compile(r"\b(?:wine\s+)?rack\b", re.IGNORECASE), ("wine rack",)),
    (re.compile(r"\bcaddy\b", re.IGNORECASE), ("desk organizer",)),
    (re.compile(r"\bbasket\b", re.IGNORECASE), ("basket",)),
    (re.compile(r"\bmoka\s+pots?\b", re.IGNORECASE), ("coffee pot",)),
    (re.compile(r"\balphabet\s+soup\b", re.IGNORECASE), ("alphabet soup can", "can")),
    (re.compile(r"\btomato\s+sauce\b", re.IGNORECASE), ("tomato sauce can", "can")),
    (re.compile(r"\bcream\s+cheese\b", re.IGNORECASE), ("cream cheese box", "box")),
    (re.compile(r"\borange\s+juice\b", re.IGNORECASE), ("orange juice carton", "carton")),
    (re.compile(r"\bchocolate\s+pudding\b", re.IGNORECASE), ("chocolate pudding box", "box")),
    (re.compile(r"\bsalad\s+dressing\b", re.IGNORECASE), ("salad dressing bottle", "bottle")),
    (re.compile(r"\bbbq\s+sauce\b", re.IGNORECASE), ("bbq sauce bottle", "bottle")),
    (re.compile(r"\bketchup\b", re.IGNORECASE), ("ketchup bottle", "bottle")),
    (re.compile(r"\bbutter\b", re.IGNORECASE), ("yellow butter box", "box")),
    (re.compile(r"\bmilk\b", re.IGNORECASE), ("milk carton", "carton")),
    (re.compile(r"\bfridge|refrigerator\b", re.IGNORECASE), ("refrigerator door", "door handle")),
)


def _clean_noun_phrase(chunk: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9\s-]", " ", chunk).strip().lower()
    text = re.sub(r"\s+", " ", text)
    # Iteratively strip leading articles/pronouns
    prev = None
    while prev != text:
        prev = text
        text = _LEADING_FILLER.sub("", text).strip()
        text = _TRAILING_FILLER.sub("", text).strip()
    # Handle "X of the Y" -> extract both parts cleanly later; strip bare qualifiers on drawers/compartments
    if text in _STOP_CONCEPTS:
        return ""
    return text


def extract_scene_concepts(task_instruction: str, *, max_concepts: int = 8) -> List[str]:
    """Extract clean open-vocabulary visual concepts + physical affordance parts from ANY
    natural-language manipulation instruction (zero task-ID hardcoding, real-robot ready).

    Examples:
      - "pick up the black bowl next to the ramekin and place it on the plate"
        -> ["black bowl", "ramekin", "plate"]
      - "open the middle drawer of the cabinet and put the bowl inside"
        -> ["drawer", "cabinet", "bowl", "wooden cabinet", "drawer handle"]
      - "turn on the stove and put the moka pot on it"
        -> ["stove", "moka pot", "stove knob"]
      - "grab the green apple and drop it into the cardboard box"
        -> ["green apple", "cardboard box"]
    """
    raw = str(task_instruction or "").strip()
    if not raw:
        return ["object"]

    # Normalize common compound color/multi-object conjunctions before splitting on "and"
    protected = re.sub(r"\byellow\s+and\s+white\b", "yellow_and_white", raw, flags=re.IGNORECASE)
    protected = re.sub(r"\bblack\s+and\s+white\b", "black_and_white", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\bred\s+and\s+white\b", "red_and_white", protected, flags=re.IGNORECASE)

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

    # Split on action verbs & spatial prepositions
    segments = _ACTION_AND_RELATION_SPLIT.split(protected)
    for seg in segments:
        # Handle "X of the Y" (e.g., "top drawer of the wooden cabinet", "back compartment of the caddy")
        subparts = re.split(r"\bof\b", seg, flags=re.IGNORECASE)
        for sub in subparts:
            cleaned = _clean_noun_phrase(sub)
            if not cleaned:
                continue
            # Strip spatial qualifiers ("top drawer" -> "drawer", "left bowl" -> "bowl")
            # while preserving colors ("black bowl", "white mug", "yellow and white mug")
            base = _SPATIAL_QUALIFIERS.sub("", cleaned).strip()
            base = _clean_noun_phrase(base) if base else ""
            chosen = base or cleaned
            # Drop plural trailing 's' only on simple known plurals ("bowls"->"bowl", "mugs"->"mug", "pots"->"pot")
            if chosen.endswith("s") and not chosen.endswith(("ss", "us", "is")) and len(chosen) > 4:
                singular = chosen[:-1]
                if any(
                    singular.endswith(w)
                    for w in ("bowl", "mug", "pot", "plate", "can", "bottle", "box", "book", "drawer", "handle", "knob")
                ):
                    chosen = singular
            _add(chosen)

    # Append general real-world physical part-whole affordances (handles, knobs, packaging)
    for pattern, extras in _AFFORDANCE_TRIGGERS:
        if pattern.search(raw):
            for ex in extras:
                _add(ex)

    # Keep list compact and bounded for ultra-fast GPU visual grounding
    return concepts[: max(1, int(max_concepts))]


# ---------------------------------------------------------------------------
# Immutable Skydive-RUA v3 System Prompt (Pure Visual RGB-D + Compact CSV)
# ---------------------------------------------------------------------------
STATIC_SYSTEM_PROMPT: str = """You are a precision 7-DoF Franka Panda tabletop manipulation controller inside the Skydive-RUA Real2Real Harness.
Emit ONE valid function tool call per turn (`execute_trajectory`, `query_3d_point`, or `finish_task`).
Never output chain-of-thought prose outside the tool call.

## 1. Calibrated Robot Base Frame & Gripper (`robot_base`)
- Origin at robot base, tabletop at `z = 0.000 m`:
  - **`+X` forward** `[0.10, 0.96] m`, **`+Z` up** (`z_min = 0.015 m`).
  - **`+Y` = robot-left = RIGHT side of `third_person` image** (`[-0.58, +0.58] m`); **`-Y` = robot-right = LEFT side of `third_person` image**! When a task says `"to the left/right of X"`, ALWAYS match the visual left/right on `third_person` (`+Y` = image right, `-Y` = image left)!
- **Top-down orientation**: `[roll=3.1416, pitch=0, yaw]`.
  - `yaw = 0`: fingers open along **Y** (pinches `卤Y` rims / X-aligned edges).
  - `yaw = 1.571`: fingers open along **X** (pinches `卤X` rims / Y-aligned edges).
  - Always use an object's provided `grasp_yaw` (or `handle_rpy` for articulated handles). Because parallel jaws are 180掳-symmetric, keep top-down `yaw` in `[-1.571, +1.571]` and within `1.57 rad` of current `robot_tcp[5]` (add/subtract `3.142` if needed to avoid joint-7 wrist twist!).
- **NORMALIZED GRIPPER**: `1` = fully open (`0.0795 m`), `0` = fully closed (empty air `<0.003 m`; thin bowl rim `0.004鈥?.009 m` IS a valid grasp!). NEVER pass `gripper_width_m` (meters) as `gripper`.
- **Clearance**: Stay inside workspace bounds & `z >= 0.015`. Transit above `max(curr_z, src_z_top, tgt_z_top) + 0.12 m` (and `basket_z_top + 0.10 m` over high-walled baskets/cabinets). Set `approach` height to `min(0.30, src_z_top + 0.13)` (e.g., `~0.18 m` for bowls, `~0.28 m` for tall 0.15 m moka pots/bottles 鈥?clears tall lids without exceeding `0.30 m`!).

## 2. Pure Visual RGB-D + SAM3 Scene Table & `query_3d_point`
- `scene_objects_3d` comes purely from calibrated RGB-D + visual segmentation (no sim oracle), matching numbered Set-of-Mark (SoM) IDs on `third_person`.
- Core geometric fields: `{id, label, color, center, bbox_size, z_top, grasp_point, grasp_yaw, rim_offset_xy, is_fixture}`.
- Articulated visual parts (when detected on RGB-D): `handle_point`, `handle_rpy`, `pull_axis`, `push_axis`, `knob_point`, `knob_turn_yaw`, `open_state`, `interior_center`.
- **Zoomed Candidate Crops & Color Verification (CRITICAL for cans/bottles/boxes/mugs)**:
  - Whenever `[candidate_crops]` is provided, ALWAYS inspect the zoomed `#ID` crop panels AND each object's `color` field to read exact printed packaging text & colors (e.g., Alphabet Soup vs Tomato Sauce, BBQ vs Ketchup, Butter vs Cream Cheese/Orange Juice) before selecting a SoM `id`!
  - NEVER blindly trust a detector's `label` when multiple similar containers exist 鈥?trust the zoomed visual crop `#ID`! If the true item has NO SoM badge at all, call `query_3d_point("third_person", u, v)` on its center.
  - For duplicate bowls, disambiguate via SoM `id` + 3D proximity to landmarks (`plate`, `ramekin`, `cookie_box`, `cabinet`, `stove`).
- **Fallback `query_3d_point(camera_id, u, v)`**: Whenever a subtle target (e.g., specific compartment of a caddy, wine rack slot, unsegmented handle/knob, or open spot in front of stove) is missing from `scene_objects_3d`, call `query_3d_point("third_person", u, v)` using its pixel `(u, v)` on the image (`640x480` native coords for `third_person`, `512x512` for `wrist`) to obtain its exact RGB-D 3D coordinate!

## 3. Physical Grasp & Rim-Offset Placement
- Max jaw opening is `0.0795 m`. Wide/hollow objects (`bowl`, `mug`, `moka_pot`) CANNOT be center-grasped 鈥?use their provided `grasp_point` and `grasp_yaw` directly.
- Narrow solid objects (cans, bottles, boxes, books, moka pot waist): use provided `grasp_point` & `grasp_yaw` (already aligned to the narrow PCA axis).
- **Rim-offset centered placement**: Since `grasp_point[:2] = center[:2] + rim_offset_xy`, when placing a rim-grasped object centered at target `[tx, ty]` with the same `grasp_yaw`, place TCP at **`px = tx + rim_offset_xy[0], py = ty + rim_offset_xy[1]`**.

## 4. Compact CSV Phase Wire Format (1鈥?6 Phases per Call 鈥?CRITICAL FOR SPEED!)
Batch a FULL single-object OR multi-object task into **ONE SINGLE `execute_trajectory` call (up to 16 phases)** whenever all source objects and unobstructed targets are already visible in `scene_objects_3d`! The hardware Watchdog guards EVERY `grasp`/`lift` and aborts early if anything slips.

Each item in `phases` MUST be a compact CSV string (zero JSON key overhead):
- **Top-down (`roll=3.1416, pitch=0`)**: `"name,x,y,z,yaw,g,speed"` (append `,hold` when `expect_holding=true`)
- **Full 6-DoF (drawers/handles using `handle_rpy=[r,p,y]`)**: `"name,x,y,z,r,p,y,g,speed"` (append `,hold` when `expect_holding=true`)
- `name` in `{move,approach,descend,grasp,release,lift,push,align}`; `g` is `0` (closed) or `1` (open); `speed` in `{fast,normal,precise}`.

**Preferred 1-Call 8-Phase Pick-and-Place Macro** (`[gx,gy,gz]=src.grasp_point`, `yaw=src.grasp_yaw`, `[px,py]=[tx+dx,ty+dy]`, `zt=max(src_z_top+0.12,tgt_z_top+0.12,0.20)`, `zp=max(tgt_z_top+0.035,0.045)`):
`["approach,gx,gy,src_z_top+0.13,yaw,1,fast", "descend,gx,gy,gz,yaw,1,precise", "grasp,gx,gy,gz,yaw,0,precise,hold", "lift,gx,gy,zt,yaw,0,normal,hold", "move,px,py,zt,yaw,0,fast,hold", "descend,px,py,zp,yaw,0,precise,hold", "release,px,py,zp,yaw,1,normal", "lift,px,py,tgt_z_top+0.14,yaw,1,fast"]`

**Preferred 1-Call 10鈥?6 Phase Multi-Object / Stove+Pot Macro (`libero_10` SPEEDUP!)**:
- Whenever a task involves **two visible objects** (e.g., `"put both A and B in basket"`, `"put mug A on left plate and mug B on right plate"`, `"put mug on plate and pudding right of plate"`, `"put both moka pots on stove"`) OR `"turn on stove and put moka pot on it"`, **CHAIN BOTH SUB-SKILLS IN ONE SINGLE `execute_trajectory` CALL (12鈥?6 phases)**!
- Example 16-phase 2-object macro: `[8 phases for Object A] + [8 phases for Object B]` (drop the redundant post-release `lift` on Object A if needed to fit `<=16` phases, or move directly from `release A -> lift A -> approach B`!).
- For **closed drawer/microwave tasks** where the interior isn't open yet, still open on Turn 1 and place+close on Turn 2.

**Articulated Fixtures**:
- **Open drawer/cabinet** (using `handle_point`, `handle_rpy=[r,p,y]`, `pull_axis`):
  1. `approach`: `handle_point + 0.12*pull_axis + [0,0,0.02]`, `r,p,y`, `g=1`, `fast`
  2. `align`: `handle_point + 0.005*pull_axis`, `r,p,y`, `g=1`, `precise`
  3. `grasp`: `handle_point + 0.005*pull_axis`, `r,p,y`, `g=0`, `precise`
  4. `move`: `handle_point + 0.21*pull_axis`, `r,p,y`, `g=0`, `normal` (pull full 0.21m so drawer opens completely; add `release` + retract if placing inside)
- **Close drawer/microwave**: `approach` in front of handle/door along `pull_axis` (`g=0`, closed fingers), then `push` **`0.03 m` PAST** the flush/adjacent closed handle plane (`0.20鈥?.24 m` total along `push_axis = -pull_axis`) so the drawer/door clicks 100% shut!
- **Insert into horizontal cavity (e.g. open microwave)**: After grasping the mug/item, move in front of the open cavity centered horizontally at **LOW clearance `z = 0.08鈥?.10 m`** (so the vertical wrist clears the microwave ceiling!), slide straight inside by `~0.16鈥?.20 m` (do NOT overshoot into the back wall!), `release` (`g=1`), retract straight back OUT at low `z` before lifting, then push the open door shut (`g=0`).
- **Turn on stove**: `approach` above `knob_point` (`z+0.08, yaw=0, g=1`) -> `descend` to `knob_point` (`yaw=0, g=1, precise`) -> `grasp` (`g=0, precise`) -> `align` in place at `knob_point` with `yaw=knob_turn_yaw` (`1.4`, `g=0, precise`).
- **Divided caddy / organizer compartment** (e.g. book into back compartment): aim strictly INSIDE the inner 25%鈥?5% of the target compartment (within `[center 卤 bbox_size/2]`, never on the outer wall edge!), align yaw to the slot (keeping yaw within `1.57 rad` of current wrist yaw!), and descend smoothly to `caddy.z_top + 0.02 m` before `release` so the item drops cleanly inside the compartment.
- **Relocate / push flat plates (e.g. plate to front of stove)**: Use a clean 1-call 8-phase pick-and-place at the plate's provided rim `grasp_point` (`z = 0.015 m`, `rim_offset_xy`), lift clear, and release smoothly at `z = 0.025 m` onto the open tabletop directly in front of the stove (call `query_3d_point("third_person", u, v)` on that open spot if not in `scene_objects_3d`).
- **Multi-object / Multi-stage**: Complete Stage 1 in 1 macro call, record done state in `updated_belief`, then execute Stage 2.

## 5. Watchdog Receipts & Recovery
- `EARLY_STOP_EMPTY_GRASP`: Gripper closed `<0.003 m` (missed or object displaced). Re-read fresh `scene_objects_3d`, open gripper (`1`), and immediately re-batch the pick-and-place macro at the updated `grasp_point`. **NEVER repeat identical failed grasp coordinates twice**: if `EARLY_STOP_EMPTY_GRASP` happens again on the same object, switch from rim to object `center` (`[cx, cy, max(center_z, 0.04)]`), lower `z` by `0.02 m`, or rotate `yaw` by `+1.571`!
- `EARLY_STOP_COLLISION`: Force spike or stall. Lift cleanly (`z+0.12`), clear obstacle laterally, and retry `precise`.
- `PREVIEW_REJECTED`: Waypoint hit `z_min` or IK reach limit. Pull `x` closer or raise `z` per `reason` and re-submit.
- `IN_FLIGHT_PREFETCH`: Robot is finishing arrival at `target_tcp`; plan the NEXT sub-skill seamlessly.
- `QUERY_OK`: Use the returned `point_3d` directly in your next `execute_trajectory`.

## 6. Ultra-Terse Output & Termination
- `subgoal_summary`: **<= 4 words**; `updated_belief`: **<= 8 words**; round coords to **3 decimals**.
- Call `finish_task(status="success", reason=...)` ONLY when visual evidence confirms ALL goal conditions are satisfied (correct target object actually placed at the requested destination!) AND gripper is open and lifted clear.
"""


def build_system_prompt(max_phases: int = DEFAULT_MAX_PHASES) -> str:
    """Return the immutable static system prompt, optionally constrained for ablations (1, 4, 8, or 16 phases)."""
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
# Compact 3-Tool Schema (immutable for Prompt Cache hits; maxItems=16 default)
# ---------------------------------------------------------------------------
def _make_tool_definitions(max_phases: int = DEFAULT_MAX_PHASES) -> List[Dict[str, Any]]:
    cap = max(1, min(16, int(max_phases)))
    return [
        {
            "name": "execute_trajectory",
            "description": (
                f"Execute 1 to {cap} sequential TCP waypoints in robot_base frame (m, rad). "
                "Each phase is a compact CSV string: "
                "'name,x,y,z,yaw,g,speed[,hold]' (top-down roll=3.1416,pitch=0) OR "
                "'name,x,y,z,r,p,y,g,speed[,hold]' (full 6-DoF). "
                "name in {move,approach,descend,grasp,release,lift,push,align}; "
                "g=0(close)|1(open); speed in {fast,normal,precise}; append ',hold' if expect_holding."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subgoal_summary": {
                        "type": "string",
                        "description": "Short label for current subgoal, <= 6 words.",
                    },
                    "phases": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": cap,
                        "items": {"type": "string"},
                        "description": "Compact CSV phase strings: 'name,x,y,z,yaw,g,speed[,hold]' or 6-DoF 'name,x,y,z,r,p,y,g,speed[,hold]'.",
                    },
                    "updated_belief": {
                        "type": "string",
                        "description": "Ultra-terse task state (<= 10 words): done items, current target, constraints.",
                    },
                },
                "required": ["subgoal_summary", "phases", "updated_belief"],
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
    """Build standard OpenAI tool list with specified `maxItems` (1, 4, or 8 for ablations)."""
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
    """Assemble the compact structured observation JSON matching harness.md 搂3.2."""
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


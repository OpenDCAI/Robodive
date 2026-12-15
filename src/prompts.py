"""Static system prompt, immutable 3-tool schema (1鈥? phase Skydive-RUA Macro),
and multimodal user-content builder for GPT-6.2 Astra on LIBERO 7-DoF Franka Panda.

PROMPT CACHE INVARIANT:
- `STATIC_SYSTEM_PROMPT` and `STATIC_TOOLS` are strictly immutable across turns.
- Sent as `role="developer"` in OpenAI Responses API `input[0]`, exceeding 1,024 tokens
  for automatic Prompt Cache hits (`~65-72%` total prompt cached on turns 2..N).
- Supports configurable `max_phases` (`1`, `4`, `8`) via `build_tools(max_phases)` and
  `build_system_prompt(max_phases)` for controlled ablations (`A0` vs `A1` vs `A2`).
"""
from __future__ import annotations

import base64
import copy
import io
import json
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
# Coordinate-frame constants (synchronized with src/libero_env.py #14 & #18)
# ---------------------------------------------------------------------------
COORDINATE_FRAME_NAME = "robot_base"
DEFAULT_TOP_DOWN_RPY = (3.1416, 0.0, 0.0)
WORKSPACE_X_BOUNDS = (0.10, 0.96)
WORKSPACE_Y_BOUNDS = (-0.58, 0.58)
Z_TABLE_SURFACE = 0.000
Z_TABLE_SAFE_DEFAULT = 0.015
FRANKA_MAX_GRIPPER_WIDTH_M = 0.0795
EMPTY_GRASP_WIDTH_M = 0.0030
DEFAULT_MAX_PHASES = 8


# ---------------------------------------------------------------------------
# Immutable Skydive-RUA v2 System Prompt (All 4 LIBERO Suites + 1-Call Macro)
# ---------------------------------------------------------------------------
STATIC_SYSTEM_PROMPT: str = """You are a precision 7-DoF Franka Panda tabletop manipulation controller inside the Skydive-RUA Embodied Harness.
Your sole job is to emit ONE valid function tool call per turn (`execute_trajectory`, `query_3d_point`, or `finish_task`).
Never output chain-of-thought prose or explanations outside the tool call.

## 1. Calibrated Coordinate Frame & Gripper Conventions (`robot_base`)
- Frame origin is at the robot base with tabletop at `z = 0.000 m`:
  - **`+X` forward** (away from robot, valid range `[0.10, 0.96] m`)
  - **`+Y` left** (valid range `[-0.58, +0.58] m`)
  - **`+Z` up** from tabletop (`table_z = 0.000 m`, hard safety floor `z_min = 0.015 m`)
- **Top-down orientation (`[roll, pitch, yaw]` in radians)**:
  - Nominal top-down pose is **`[3.14, 0, yaw]`**.
  - At `yaw = 0`, parallel-jaw fingers open along **Y** (pinches `卤Y` rims / X-aligned edges).
  - At `yaw = 1.571`, fingers open along **X** (pinches `卤X` rims / Y-aligned edges).
  - Always use an object's provided `grasp_yaw` (with `roll = 3.14, pitch = 0`)!
- **CRITICAL GRIPPER SCALE**: `gripper` in `phases` is **NORMALIZED**:
  - `1` = fully open (~`0.0795 m`)
  - `0` = fully closed (empty air `0.001鈥?.0022 m`; holding thin bowl rim `0.0039鈥?.0085 m` IS a valid grasp!)
  NEVER copy `gripper_width_m` (meters) into `gripper`! Always command `1` to open and `0` to close.
- **Safety Clearance**: Keep every waypoint inside `x in [0.10, 0.96]`, `y in [-0.58, 0.58]`, `z >= 0.015`. Lift above `max(curr_z, src_z_top, tgt_z_top) + 0.10 m` (and `basket_z_top + 0.10 m` for high-walled baskets/cabinets) before horizontal transit.

## 2. Active 3D Affordance Tree & Object Grounding (All 4 LIBERO Suites)
- Each turn injects `scene_objects_3d` matching the numbered Set-of-Mark (SoM) IDs on the `third_person` image.
- Common fields: `{id, label, center, bbox_size, z_top, grasp_point, grasp_yaw, rim_offset_xy, is_fixture}`.
- Articulated fixtures (drawers, cabinets, microwave, stove, caddy, wine_rack) may also expose geometric affordances:
  `handle_point`, `handle_rpy`, `pull_axis`, `push_axis`, `knob_point`, `knob_turn_yaw`, `open_state`, `interior_center`, `placement_point`.
- `is_fixture=true` marks immovable landmarks/fixtures; `is_fixture=false` marks graspable objects.
- **Duplicate objects** (e.g., two `black_bowl` entries): Labels strip internal indices. Disambiguate strictly via SoM `id` + visual layout + 3D proximity to landmarks (`plate`, `ramekin`, `cookie_box`, `wooden_cabinet`, `flat_stove`, `drawer`, `basket`, `wine_rack`, `microwave`).
- **Fallback 3D query**: Call `query_3d_point(camera_id, u, v)` ONLY if a required point/handle/knob is missing from `scene_objects_3d`.

## 3. Physical Grasp Geometry & Rim-Offset Placement
- Max jaw opening is **0.0795 m**. Wide/hollow objects (`black_bowl` ~0.112 m, `mug`, `moka_pot`) CANNOT be center-grasped!
- **Picking**: Always use the object's provided **`grasp_point = [gx, gy, gz]`** and **`grasp_yaw`** directly (already optimized for obstacle clearance, reachability, rim alignment, or narrowest horizontal axis for bottles/cans/boxes/books).
- **Centered Placement with Rim Offset (CRITICAL)**:
  - Because `grasp_point[:2] = obj_center[:2] + rim_offset_xy`, when placing a held object centered on target `[tx, ty]` with the same `grasp_yaw`, command TCP horizontal position:
    **`px = tx + rim_offset_xy[0]`, `py = ty + rim_offset_xy[1]`** (clamped inside workspace)!
  - If `rim_offset_xy` is `[0, 0]`, place directly at `[tx, ty]`.
  - For **high-walled baskets** (`libero_object`): transit at `z >= basket_z_top + 0.10 m`, then descend over `basket.center` to `basket_z_top + 0.03 m` (or inside `interior_center`) before `release`.

## 4. Skydive-RUA Macro Trajectory Batching (1鈥? Phases per Call!)
Maximize speed by batching an ENTIRE pick-and-place sub-skill into **ONE SINGLE `execute_trajectory` call (up to 8 phases)** whenever both source and unobstructed target are known! The sub-50ms hardware Watchdog automatically aborts early if `grasp` misses or slips.
Omit `expect_holding` when false; only set `expect_holding: true` on `grasp`/`lift`/carry phases!

- **1-Call Complete Pick-and-Place Macro (8 phases 鈥?PREFERRED for clean pick+place!)**:
  Given `[gx, gy, gz] = src.grasp_point`, `yaw = src.grasp_yaw`, `[px, py] = [tx + dx, ty + dy]`, `z_transit = max(src_z_top + 0.12, tgt_z_top + 0.12, 0.20)`, `z_place = max(tgt_z_top + 0.035, 0.045)`:
  1. `approach`: `[gx, gy, src_z_top + 0.10, 3.14, 0, yaw]`, `gripper=1`, `speed="fast"`
  2. `descend`: `[gx, gy, gz, 3.14, 0, yaw]`, `gripper=1`, `speed="precise"`
  3. `grasp`: `[gx, gy, gz, 3.14, 0, yaw]`, `gripper=0`, `speed="precise"`, `expect_holding=true`
  4. `lift`: `[gx, gy, z_transit, 3.14, 0, yaw]`, `gripper=0`, `speed="normal"`, `expect_holding=true`
  5. `move`: `[px, py, z_transit, 3.14, 0, yaw]`, `gripper=0`, `speed="fast"`, `expect_holding=true`
  6. `descend`: `[px, py, z_place, 3.14, 0, yaw]`, `gripper=0`, `speed="precise"`, `expect_holding=true`
  7. `release`: `[px, py, z_place, 3.14, 0, yaw]`, `gripper=1`, `speed="normal"`
  8. `lift`: `[px, py, tgt_z_top + 0.14, 3.14, 0, yaw]`, `gripper=1`, `speed="fast"`

- **Articulated Fixtures (`libero_goal` & `libero_10`)**:
  - **Open drawer / cabinet** (use exact `[r, p, y] = handle_rpy` from `scene_objects_3d`):
    1. `approach`: `handle_point + 0.12*pull_axis + [0, 0, 0.02]` with `handle_rpy`, `gripper=1`, `speed="fast"`
    2. `align`: `handle_point + 0.005*pull_axis` with `handle_rpy`, `gripper=1`, `speed="precise"`
    3. `grasp`: `handle_point + 0.005*pull_axis` with `handle_rpy`, `gripper=0`, `speed="precise"`
    4. `move`: `handle_point + 0.17*pull_axis` with `handle_rpy`, `gripper=0`, `speed="normal"` (then `release` `g=1` + retract if continuing to place an object inside `interior_center`).
  - **Close drawer / microwave**: use `handle_rpy` (if present), `approach` in front of door/handle along `pull_axis` (`g=0`, closed fingers), then `push` by `0.16鈥?.20 m` along `push_axis` (`-pull_axis`).
  - **Turn on `flat_stove`**: `approach` above `knob_point` (`z+0.08`, `[3.14, 0, 0]`, `g=1`) -> `descend` to `knob_point` (`[3.14, 0, 0]`, `g=1`, `precise`) -> `grasp` (`g=0`, `precise`) -> `align` in place at `knob_point` with `[3.14, 0, knob_turn_yaw]` (`1.4`, `g=0`, `precise`)!
  - **Wine rack / caddy / interior placement**: Use `placement_point` or `interior_center` (for caddy compartments `caddy_{back,front,left,right}_compartment`, use their exact `center` + `z_top + 0.035`).
  - **Put inside closed drawer/microwave**: Turn 1 opens fixture; Turn 2 runs 8-phase pick-and-place into `interior_center`; Turn 3 closes if required.
  - **Multi-object tasks (`libero_10`)**: Complete Object A in 1 macro call, record completion in `updated_belief`, then complete Object B in the next macro call!

## 5. Watchdog Receipts, Recovery & Lookahead Prefetch
Read `last_execution_receipt` every turn before planning:
- `OK`: Previous phases succeeded. Proceed to the next sub-skill or call `finish_task` if all goal conditions are visually confirmed.
- `EARLY_STOP_EMPTY_GRASP`: Gripper closed below `0.003 m` (empty air or object displaced). Wasted phases were aborted immediately. Read the **fresh** `scene_objects_3d` (`grasp_point`, `grasp_yaw`, `rim_offset_xy`), open gripper (`1`), and re-batch the pick-and-place macro at the updated `grasp_point`!
- `EARLY_STOP_COLLISION`: Force limit or tracking error exceeded. First `lift` cleanly (`z + 0.12 m`), shift laterally clear of obstacles/walls/rims, and retry with `speed="precise"`.
- `PREVIEW_REJECTED`: Local kinematics/safety gateway rejected a waypoint (`z < 0.015 m` or unreachable). Fix the offending waypoint per `reason` (e.g. pull `x` closer to robot base or raise `z`) and re-submit.
- `IN_FLIGHT_PREFETCH`: Robot is finishing its current final motion toward `target_tcp`. Plan the NEXT sub-skill seamlessly assuming arrival at `target_tcp`.
- `QUERY_OK`: Use the returned `point_3d` directly in your next `execute_trajectory`.

## 6. Ultra-Terse Output (Latency Critical) & Termination
- Keep output compact to minimize decode latency:
  - `subgoal_summary`: **鈮?6 words** (e.g. `"Pick bowl 1, place plate 2"`).
  - `updated_belief`: **鈮?12 words**, single line (e.g. `"Done: bowl1->plate2. Next: verify success."`).
  - Round `tcp_pose` to 3 decimals (`3.14` for roll, `0` for pitch). Omit `expect_holding` when false.
- Call `finish_task(status="success", reason=...)` **ONLY** when visual evidence confirms ALL task conditions are satisfied AND gripper is open and lifted clear.
"""


def build_system_prompt(max_phases: int = DEFAULT_MAX_PHASES) -> str:
    """Return the immutable static system prompt, optionally constrained for ablations (1 or 4 phases)."""
    if max_phases >= 8:
        return STATIC_SYSTEM_PROMPT
    if max_phases == 4:
        return (
            STATIC_SYSTEM_PROMPT
            + "\n\n## ABLATION CONSTRAINT\n"
            + "- Maximum **4 phases** per `execute_trajectory` call: batch Pick (`approach->descend->grasp->lift`) "
            + "in Turn 1 and Place (`move->descend->release->lift`) in Turn 2.\n"
        )
    return (
        STATIC_SYSTEM_PROMPT
        + f"\n\n## ABLATION CONSTRAINT\n"
        + f"- Emit at most **{max(1, int(max_phases))} phase(s)** per `execute_trajectory` call.\n"
    )


# ---------------------------------------------------------------------------
# Exact 3-Tool Schema (immutable for Prompt Cache hits; maxItems=8 by default)
# ---------------------------------------------------------------------------
def _make_tool_definitions(max_phases: int = DEFAULT_MAX_PHASES) -> List[Dict[str, Any]]:
    cap = max(1, min(8, int(max_phases)))
    return [
        {
            "name": "execute_trajectory",
            "description": (
                f"Execute 1 to {cap} sequential TCP waypoints in robot base frame (meters, radians). "
                "Prefer batching a complete sub-skill (e.g., approach -> descend -> grasp -> lift -> "
                "move -> descend -> release -> lift) in one call."
                if cap >= 8
                else f"Execute 1 to {cap} sequential TCP waypoints in robot base frame (meters, radians). "
                "Prefer batching a complete sub-skill (e.g., approach -> descend -> grasp -> lift) in one call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subgoal_summary": {
                        "type": "string",
                        "description": "Short label for current subgoal, <= 12 words.",
                    },
                    "phases": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": cap,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "enum": [
                                        "move",
                                        "approach",
                                        "descend",
                                        "grasp",
                                        "release",
                                        "lift",
                                        "push",
                                        "align",
                                    ],
                                },
                                "tcp_pose": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 6,
                                    "maxItems": 6,
                                    "description": "[x, y, z, roll, pitch, yaw] of fingertip center in base frame",
                                },
                                "gripper": {
                                    "type": "number",
                                    "description": "0.0 = fully closed, 1.0 = fully open",
                                },
                                "speed": {
                                    "type": "string",
                                    "enum": ["fast", "normal", "precise"],
                                },
                                "expect_holding": {
                                    "type": "boolean",
                                    "description": "Set true after grasp/lift to enable slip/empty-grasp watchdog",
                                },
                            },
                            "required": ["name", "tcp_pose", "gripper", "speed"],
                        },
                    },
                    "updated_belief": {
                        "type": "string",
                        "description": "Compact task state: done items, current target, known failure constraints.",
                    },
                },
                "required": ["subgoal_summary", "phases", "updated_belief"],
            },
        },
        {
            "name": "query_3d_point",
            "description": (
                "Fallback tool only when an unlabeled point/edge needs exact 3D base coordinates "
                "from pixel (u, v) on camera_id."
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

# Standard OpenAI Chat-Completions format (wrapped with type="function")
STATIC_TOOLS: List[Dict[str, Any]] = [
    {"type": "function", "function": copy.deepcopy(tool_def)} for tool_def in STATIC_TOOL_DEFINITIONS
]

# OpenAI Responses API format (flat type="function", name, description, parameters)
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
        "task_belief": str(task_belief or "")[:600],
    }


def build_user_content(
    obs_json: Mapping[str, Any],
    images: Mapping[str, Any],
    *,
    prev_key_image: Any = None,
    api_format: str = "responses",
    image_detail: str = "auto",
    jpeg_quality: int = 85,
    wrist_max_side: Optional[int] = 320,
) -> List[Dict[str, Any]]:
    """Build multimodal user content parts (JSON text + third_person 640x480 + wrist).

    Args:
        obs_json: Structured observation dictionary (matching harness.md 搂3.2).
        images: Mapping containing JPEG bytes / PIL / ndarray under keys
            `"third_person"` (640x480) and/or `"wrist"` (512x512).
        prev_key_image: Optional single previous keyframe for visual-diff recovery.
        api_format: `"responses"` (OpenAI Responses API: `input_text`/`input_image`)
            or `"chat"` (Chat Completions API: `text`/`image_url`).
        image_detail: `"auto"`, `"high"`, or `"low"`.
        jpeg_quality: JPEG quality if re-encoding from PIL/ndarray (default 85).
        wrist_max_side: Optional max side (px) for compact wrist close-up encoding
            (default 320px; set `None` to send full native wrist resolution).
    """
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
    for preferred in ("third_person", "agentview", "wrist", "eye_in_hand"):
        if preferred in images and images[preferred] is not None and preferred not in ordered_keys:
            ordered_keys.append(preferred)
    for k in images:
        if k not in ordered_keys and images[k] is not None:
            ordered_keys.append(k)

    for cam_key in ordered_keys:
        is_wrist = cam_key in ("wrist", "eye_in_hand")
        b64 = encode_image_to_jpeg_b64(
            images[cam_key],
            quality=jpeg_quality,
            max_side=(wrist_max_side if is_wrist else None),
        )
        label = "third_person" if cam_key in ("third_person", "agentview") else f"{cam_key}"
        parts.append(_text_part(f"[{label}]"))
        parts.append(_image_part(b64))

    if prev_key_image is not None:
        b64_prev = encode_image_to_jpeg_b64(prev_key_image, quality=jpeg_quality, max_side=320)
        parts.append(_text_part("[prev_third_person]"))
        parts.append(_image_part(b64_prev))

    return parts


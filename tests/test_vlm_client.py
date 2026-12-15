"""Unit + live SSE Streaming Liftoff test for Skydive-RUA v4 (`prompts.py` + `vlm_client.py`).

Verifies:
1. Domain-agnostic `extract_scene_concepts` (unseen real-world commands + general mechanics).
2. 1-char & full-name CSV phase parser + legacy JSON phase fallback.
3. `_IncrementalPhasesParser` under adversarial 1-char streaming splits.
4. Selective geometric `candidate_crops` clutter gate.
5. LIVE SSE First-Phase Streaming Liftoff (`stream_phases()`) on GPT-6.2 Astra:
   - Exact `ttft_ms`, `first_phase_ms` (TTFA), `wall_ms`, and `decode_overlap_ms`
   - Warm Prompt Cache hit on 16-phase 2-object macro
   - Mid-stream cooperative `handle.abort()` cancellation!
"""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompts import (  # noqa: E402
    STATIC_SYSTEM_PROMPT,
    STATIC_TOOLS,
    build_observation_json,
    build_system_prompt,
    build_tools,
    build_user_content,
    extract_scene_concepts,
    to_responses_tools,
)
from vlm_client import (  # noqa: E402
    AstraVLMClient,
    StreamedPhaseEvent,
    VLMPlan,
    _IncrementalPhasesParser,
    _validate_and_normalize_tool_call,
    select_reasoning_effort,
)


def make_jpeg_bytes(w: int, h: int, bg: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([w // 3, h // 3, 2 * w // 3, 2 * h // 3], fill=(30, 30, 35))
    draw.ellipse([w // 3 + 4, h // 3 + 4, w // 3 + 26, h // 3 + 26], fill=(220, 40, 40))
    draw.text((w // 3 + 11, h // 3 + 9), "1", fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_unit_all() -> None:
    # 1. Dual-tier routing
    assert select_reasoning_effort(0, 0, {"status": "INIT"}) == "low"
    assert select_reasoning_effort(1, 0, {"status": "OK"}) == "low"
    assert select_reasoning_effort(2, 1, {"status": "EARLY_STOP_EMPTY_GRASP"}) == "low"
    assert select_reasoning_effort(3, 2, {"status": "EARLY_STOP_EMPTY_GRASP"}) == "high"
    assert select_reasoning_effort(1, 0, {"status": "EARLY_STOP_COLLISION"}) == "high"

    # 2. Streaming-first parameter ordering ("phases" MUST be first!)
    for cap in (1, 4, 8, 16):
        tools = build_tools(cap)
        props = list(tools[0]["function"]["parameters"]["properties"].keys())
        assert props[0] == "phases", f"phases must be first for SSE liftoff, got {props}"
        assert tools[0]["function"]["parameters"]["properties"]["phases"]["maxItems"] == cap
        assert len(build_system_prompt(cap)) > 2000
    assert [t["name"] for t in to_responses_tools(STATIC_TOOLS)] == [
        "execute_trajectory",
        "query_3d_point",
        "finish_task",
    ]

    # 3. Domain-agnostic concept extraction (unseen real-world tasks + universal mechanics)
    assert extract_scene_concepts("pick up the red stapler and place it in the silver tray") == [
        "red stapler",
        "silver tray",
    ]
    c_fridge = extract_scene_concepts("open the fridge door and take out the soda can")
    assert "door handle" in c_fridge and "soda can" in c_fridge
    c_drawer = extract_scene_concepts("open the middle drawer of the cabinet and put the bowl inside")
    assert "drawer handle" in c_drawer and "bowl" in c_drawer
    c_stove = extract_scene_concepts("turn on the stove and put the kettle on it")
    assert "stove knob" in c_stove and "kettle" in c_stove

    # 4. 1-char + full CSV + 6-DoF + legacy dict parser
    _, args, ok, err = _validate_and_normalize_tool_call(
        "execute_trajectory",
        {
            "phases": [
                "a,0.54,-0.008,0.18,0,1,f",
                "g,0.54,-0.008,0.03,0,0,p,h",
                "x,0.555,0.1,0.12,1.571,0,1.571,1,p",
                "lift,0.46,0.272,0.2,0,0,normal,hold",
                {"name": "release", "tcp_pose": [0.46, 0.272, 0.05, 0.0], "gripper": 1.0, "speed": "n"},
            ],
            "subgoal_summary": "Move bowl",
            "updated_belief": "Done",
        },
    )
    assert ok, err
    assert [p["name"] for p in args["phases"]] == ["approach", "grasp", "align", "lift", "release"]
    assert args["phases"][0]["speed"] == "fast" and args["phases"][1]["expect_holding"] is True
    assert args["phases"][2]["tcp_pose"] == [0.555, 0.1, 0.12, 1.571, 0.0, 1.571]

    # 5. Adversarial 1-character-at-a-time streaming parser test
    stream_json = json.dumps(
        {
            "phases": [
                "a,0.54,-0.008,0.18,0,1,f",
                "d,0.54,-0.008,0.03,0,1,p",
                "g,0.54,-0.008,0.03,0,0,p,h",
            ],
            "subgoal_summary": "Pick bowl",
            "updated_belief": "Start",
        }
    )
    parser = _IncrementalPhasesParser(max_phases=16)
    streamed = []
    for ch in stream_json:
        streamed.extend(parser.feed(ch))
    assert len(streamed) == 3
    assert [p["name"] for p in streamed] == ["approach", "descend", "grasp"]

    # 6. Selective geometric candidate_crops clutter gate
    cl = AstraVLMClient(api_key="dummy-unit-test-token")
    try:
        clean_2same = [
            {"id": 1, "label": "bowl", "color": "black", "is_fixture": False},
            {"id": 2, "label": "bowl", "color": "black", "is_fixture": False},
            {"id": 3, "label": "plate", "color": "white", "is_fixture": True},
        ]
        cluttered_3 = [
            {"id": 1, "label": "can", "color": "red", "is_fixture": False},
            {"id": 2, "label": "bottle", "color": "brown", "is_fixture": False},
            {"id": 3, "label": "box", "color": "yellow", "is_fixture": False},
        ]
        assert cl._should_include_crops(0, {"status": "INIT"}, 0.079, clean_2same) is False
        assert cl._should_include_crops(0, {"status": "INIT"}, 0.079, cluttered_3) is True
        assert cl._should_include_crops(10, {"status": "EARLY_STOP_EMPTY_GRASP"}, 0.002, clean_2same) is True
    finally:
        cl.close()

    print("[UNIT] v4 streaming-first schema, general concepts, 1-char incremental parser, selective crops PASSED", flush=True)


async def test_live_streaming_liftoff() -> None:
    tp_bytes = make_jpeg_bytes(640, 480, (205, 195, 182))
    cr_bytes = make_jpeg_bytes(384, 384, (195, 190, 180))

    scene_single = [
        {"id": 1, "label": "black_bowl", "color": "black", "center": [0.54, -0.06, 0.026], "bbox_size": [0.112, 0.112, 0.052], "z_top": 0.052, "grasp_point": [0.54, -0.008, 0.03], "grasp_yaw": 0.0, "rim_offset_xy": [0.0, 0.052], "is_fixture": False},
        {"id": 2, "label": "plate", "color": "white", "center": [0.46, 0.22, 0.01], "bbox_size": [0.18, 0.18, 0.016], "z_top": 0.018, "grasp_point": [0.46, 0.22, 0.018], "grasp_yaw": 0.0, "rim_offset_xy": [0.0, 0.0], "is_fixture": True},
    ]
    scene_multi = [
        {"id": 1, "label": "red_can", "color": "red", "center": [0.48, -0.15, 0.05], "bbox_size": [0.06, 0.06, 0.10], "z_top": 0.10, "grasp_point": [0.48, -0.15, 0.06], "grasp_yaw": 0.0, "rim_offset_xy": [0.0, 0.0], "is_fixture": False},
        {"id": 2, "label": "blue_box", "color": "blue", "center": [0.52, 0.05, 0.03], "bbox_size": [0.06, 0.09, 0.05], "z_top": 0.055, "grasp_point": [0.52, 0.05, 0.035], "grasp_yaw": 1.571, "rim_offset_xy": [0.0, 0.0], "is_fixture": False},
        {"id": 3, "label": "tray", "color": "brown", "center": [0.62, 0.20, 0.06], "bbox_size": [0.22, 0.22, 0.12], "z_top": 0.12, "grasp_point": [0.62, 0.20, 0.12], "grasp_yaw": 0.0, "rim_offset_xy": [0.0, 0.0], "is_fixture": True},
    ]

    client = AstraVLMClient()
    try:
        # Turn 1: Live SSE First-Phase Liftoff (8-phase single object)
        h1 = client.stream_phases(
            belief="Start",
            receipt={"status": "INIT"},
            scene_3d=scene_single,
            robot_tcp=[0.40, 0.0, 0.25, 3.1416, 0.0, 0.0],
            gripper_width_m=0.0795,
            step=0,
            task_instruction="pick up the black bowl and place it on the plate",
            images={"third_person": tp_bytes, "candidate_crops": cr_bytes},
            reasoning_effort="low",
        )
        evs1: list[StreamedPhaseEvent] = []
        while True:
            ev = await h1.phase_queue.get()
            if ev is None:
                break
            evs1.append(ev)
        p1: VLMPlan = await h1.final_plan
        overlap1 = max(0.0, p1.latency_ms - p1.first_phase_ms)
        print(
            json.dumps(
                {
                    "turn": "t1_stream_8ph",
                    "ok": p1.parse_ok,
                    "tool": p1.tool,
                    "streamed_n": len(evs1),
                    "ttft_ms": p1.ttft_ms,
                    "first_phase_ms": p1.first_phase_ms,
                    "wall_ms": p1.latency_ms,
                    "decode_overlap_ms": round(overlap1, 1),
                    "in": p1.prompt_tokens,
                    "cached": p1.cached_tokens,
                    "out": p1.completion_tokens,
                }
            ),
            flush=True,
        )
        assert p1.parse_ok and len(evs1) >= 6 and p1.first_phase_ms > 0 and overlap1 > 300.0

        # Turn 2: Live SSE First-Phase Liftoff (16-phase 2-object macro, warm cache!)
        h2 = client.stream_phases(
            belief="Start",
            receipt={"status": "INIT"},
            scene_3d=scene_multi,
            robot_tcp=[0.40, 0.0, 0.25, 3.1416, 0.0, 0.0],
            gripper_width_m=0.0795,
            step=0,
            task_instruction="put both the red can and the blue box in the tray",
            images={"third_person": tp_bytes, "candidate_crops": cr_bytes},
            reasoning_effort="low",
        )
        evs2: list[StreamedPhaseEvent] = []
        while True:
            ev = await h2.phase_queue.get()
            if ev is None:
                break
            evs2.append(ev)
        p2: VLMPlan = await h2.final_plan
        overlap2 = max(0.0, p2.latency_ms - p2.first_phase_ms)
        cache_pct2 = round(100.0 * p2.cached_tokens / p2.prompt_tokens, 1) if p2.prompt_tokens else 0.0
        print(
            json.dumps(
                {
                    "turn": "t2_stream_16ph_warm",
                    "ok": p2.parse_ok,
                    "tool": p2.tool,
                    "streamed_n": len(evs2),
                    "ttft_ms": p2.ttft_ms,
                    "first_phase_ms": p2.first_phase_ms,
                    "wall_ms": p2.latency_ms,
                    "decode_overlap_ms": round(overlap2, 1),
                    "in": p2.prompt_tokens,
                    "cached": p2.cached_tokens,
                    "cache_pct": cache_pct2,
                    "out": p2.completion_tokens,
                }
            ),
            flush=True,
        )
        assert p2.parse_ok and len(evs2) >= 12 and p2.cached_tokens > 0 and overlap2 > 1000.0

        # Turn 3: Cooperative Mid-Stream Abort test!
        h3 = client.stream_phases(
            belief="Start",
            receipt={"status": "INIT"},
            scene_3d=scene_multi,
            robot_tcp=[0.40, 0.0, 0.25, 3.1416, 0.0, 0.0],
            gripper_width_m=0.0795,
            step=0,
            task_instruction="put both the red can and the blue box in the tray",
            images={"third_person": tp_bytes, "candidate_crops": cr_bytes},
            reasoning_effort="low",
        )
        first_ev = await h3.phase_queue.get()
        assert isinstance(first_ev, StreamedPhaseEvent) and first_ev.index == 0
        h3.abort()
        p3: VLMPlan = await h3.final_plan
        print(
            json.dumps(
                {
                    "turn": "t3_midstream_abort",
                    "aborted": p3.aborted,
                    "first_phase_ms": p3.first_phase_ms,
                    "wall_ms": p3.latency_ms,
                    "status": p3.finish_status,
                }
            ),
            flush=True,
        )
        assert p3.aborted is True
        print("[LIVE] ALL 3 SSE STREAMING LIFTOFF + ABORT TESTS PASSED!", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    test_unit_all()
    asyncio.run(test_live_streaming_liftoff())


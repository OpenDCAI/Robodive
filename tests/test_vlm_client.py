"""Unit + live smoke test for Skydive-RUA v3 (`prompts.py` + `vlm_client.py`).

Verifies:
1. Dual-tier routing (`select_reasoning_effort`).
2. General-purpose `extract_scene_concepts` across unseen real-world commands & LIBERO instructions.
3. Compact CSV phase wire parser (both top-down 7/8-field & full 6-DoF 9/10-field) AND legacy dict fallback.
4. True asyncio non-blocking overlap + live GPT-6.2 Astra (`low` cold/warm cache + 6-DoF drawer + `high`).
"""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import sys
import time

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
    VLMPlan,
    _validate_and_normalize_tool_call,
    select_reasoning_effort,
)


def make_jpeg_bytes(
    w: int,
    h: int,
    bg: tuple[int, int, int],
    objects: list[tuple[int, int, int, int, tuple[int, int, int], str]],
) -> bytes:
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    for x0, y0, x1, y1, color, tag in objects:
        draw.rectangle([x0, y0, x1, y1], fill=color, outline=(255, 255, 255), width=2)
        draw.ellipse([x0 + 4, y0 + 4, x0 + 28, y0 + 28], fill=(220, 40, 40))
        draw.text((x0 + 11, y0 + 10), tag, fill=(255, 255, 255))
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
    assert select_reasoning_effort(1, 1, {"status": "EARLY_STOP_ALIGNMENT"}) == "high"

    # 2. Ablation schemas & prompt builders
    for cap in (1, 4, 8):
        tools = build_tools(cap)
        assert tools[0]["function"]["parameters"]["properties"]["phases"]["maxItems"] == cap
        assert len(build_system_prompt(cap)) > 2000
    assert [t["name"] for t in to_responses_tools(STATIC_TOOLS)] == [
        "execute_trajectory",
        "query_3d_point",
        "finish_task",
    ]

    # 3. General-purpose concept extraction (LIBERO + unseen real-world commands)
    c1 = extract_scene_concepts("pick up the black bowl between the plate and the ramekin and place it on the plate")
    assert "black bowl" in c1 and "plate" in c1 and "ramekin" in c1
    c2 = extract_scene_concepts("open the middle drawer of the cabinet and put the bowl inside")
    assert "drawer handle" in c2 and "bowl" in c2
    c3 = extract_scene_concepts("turn on the stove and put the moka pot on it")
    assert "stove knob" in c3 and "moka pot" in c3
    c4 = extract_scene_concepts("grab the green apple and drop it into the cardboard box")
    assert "green apple" in c4 and "cardboard box" in c4
    c5 = extract_scene_concepts("put both the cream cheese box and the butter in the basket")
    assert "cream cheese box" in c5 and "butter" in c5 and "basket" in c5

    # 4. Compact CSV phase parser (top-down + 6-DoF + legacy dict)
    _, args_csv, ok, err = _validate_and_normalize_tool_call(
        "execute_trajectory",
        {
            "subgoal_summary": "Pick and open",
            "phases": [
                "approach,0.54,-0.008,0.152,0,1,fast",
                "grasp,0.54,-0.008,0.04,0,0,precise,hold",
                "align,0.555,0.1,0.12,1.571,0,1.571,1,precise",
                {"name": "lift", "tcp_pose": [0.46, 0.272, 0.2, 0.0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
            ],
            "updated_belief": "Done.",
        },
    )
    assert ok, err
    assert args_csv["phases"][0]["tcp_pose"] == [0.54, -0.008, 0.152, 3.1416, 0.0, 0.0]
    assert args_csv["phases"][1]["expect_holding"] is True and args_csv["phases"][1]["gripper"] == 0.0
    assert args_csv["phases"][2]["tcp_pose"] == [0.555, 0.1, 0.12, 1.571, 0.0, 1.571]
    assert args_csv["phases"][3]["tcp_pose"] == [0.46, 0.272, 0.2, 3.1416, 0.0, 0.0]

    # 5. Multimodal JPEG encoding
    obs = build_observation_json(
        step=0,
        task_instruction="pick up the black bowl and place it on the plate",
        robot_tcp=[0.40, 0.0, 0.25, 3.1416, 0.0, 0.0],
        gripper_width_m=0.0795,
        last_execution_receipt={"status": "INIT"},
        scene_objects_3d=[],
        task_belief="Start.",
    )
    tp_bytes = make_jpeg_bytes(640, 480, (195, 185, 175), [(180, 200, 260, 280, (30, 30, 35), "1")])
    wr_arr = np.full((512, 512, 3), 160, dtype=np.uint8)
    parts_no_wr = build_user_content(obs, {"third_person": tp_bytes, "wrist": wr_arr}, include_wrist=False)
    assert len([p for p in parts_no_wr if p.get("type") == "input_image"]) == 1
    parts_both = build_user_content(obs, {"third_person": tp_bytes, "wrist": wr_arr}, include_wrist=True)
    assert len([p for p in parts_both if p.get("type") == "input_image"]) == 2
    print("[UNIT] routing, concepts, CSV+dict parser, and JPEG encoding PASSED", flush=True)


async def test_live_astra_v3() -> None:
    tp_bytes = make_jpeg_bytes(
        640,
        480,
        (205, 195, 182),
        [
            (180, 200, 270, 280, (25, 25, 30), "1"),
            (420, 220, 520, 310, (235, 235, 240), "2"),
        ],
    )
    wr_bytes = make_jpeg_bytes(512, 512, (190, 182, 172), [(190, 190, 320, 320, (25, 25, 30), "1")])

    scene_spatial = [
        {
            "id": 1,
            "label": "black_bowl",
            "center": [0.54, -0.06, 0.026],
            "bbox_size": [0.112, 0.112, 0.052],
            "z_top": 0.052,
            "grasp_point": [0.54, -0.008, 0.04],
            "grasp_yaw": 0.0,
            "rim_offset_xy": [0.0, 0.052],
            "is_fixture": False,
        },
        {
            "id": 2,
            "label": "plate",
            "center": [0.46, 0.22, 0.01],
            "bbox_size": [0.18, 0.18, 0.016],
            "z_top": 0.018,
            "grasp_point": [0.46, 0.22, 0.018],
            "grasp_yaw": 0.0,
            "rim_offset_xy": [0.0, 0.0],
            "is_fixture": True,
        },
    ]
    scene_drawer = [
        {
            "id": 1,
            "label": "drawer_handle",
            "center": [0.56, 0.10, 0.12],
            "bbox_size": [0.03, 0.12, 0.03],
            "z_top": 0.135,
            "handle_point": [0.56, 0.10, 0.12],
            "handle_rpy": [1.571, 0.0, 1.571],
            "pull_axis": [-1.0, 0.0, 0.0],
            "push_axis": [1.0, 0.0, 0.0],
            "open_state": "closed",
            "is_fixture": True,
        }
    ]

    client = AstraVLMClient()
    try:
        cases = [
            ("t1_low_8ph_cold", 0, "low", {"status": "INIT"}, scene_spatial, "pick up the black bowl and place it on the plate", [0.4, 0.0, 0.25, 3.1416, 0.0, 0.0], 0.0795),
            ("t2_low_8ph_warm_recover", 20, "low", {"status": "EARLY_STOP_EMPTY_GRASP", "reason": "gw=0.0018m < 0.0030m"}, scene_spatial, "pick up the black bowl and place it on the plate", [0.54, -0.02, 0.06, 3.1416, 0.0, 0.0], 0.0018),
            ("t3_low_drawer_6dof_warm", 0, "low", {"status": "INIT"}, scene_drawer, "open the middle drawer of the cabinet", [0.4, 0.0, 0.25, 3.1416, 0.0, 0.0], 0.0795),
            ("t4_high_escalate", 35, "high", {"status": "EARLY_STOP_COLLISION", "reason": "force_spike=True"}, scene_spatial, "pick up the black bowl and place it on the plate", [0.46, 0.22, 0.08, 3.1416, 0.0, 0.0], 0.007),
        ]
        for label, step, effort, rcpt, sc, instr, tcp, gw in cases:
            ticks = 0
            stop_tick = asyncio.Event()

            async def _ticker() -> None:
                nonlocal ticks
                while not stop_tick.is_set():
                    ticks += 1
                    await asyncio.sleep(0.02)

            tick_task = asyncio.create_task(_ticker())
            plan: VLMPlan = await client.call_with_cache(
                system_prompt=STATIC_SYSTEM_PROMPT,
                tools=STATIC_TOOLS,
                belief="Start." if step == 0 else "Retry with updated 3D scene.",
                receipt=rcpt,
                scene_3d=sc,
                robot_tcp=tcp,
                gripper_width_m=gw,
                step=step,
                task_instruction=instr,
                images={"third_person": tp_bytes, "wrist": wr_bytes},
                reasoning_effort=effort,
                max_tokens=350,
            )
            stop_tick.set()
            await tick_task

            cache_pct = round(100.0 * plan.cached_tokens / plan.prompt_tokens, 1) if plan.prompt_tokens else 0.0
            print(
                json.dumps(
                    {
                        "label": label,
                        "effort": plan.effort,
                        "ok": plan.parse_ok,
                        "tool": plan.tool,
                        "n_phases": len(plan.args.get("phases", [])) if plan.tool == "execute_trajectory" else 0,
                        "wall_ms": plan.latency_ms,
                        "ttft_ms": plan.ttft_ms,
                        "in": plan.prompt_tokens,
                        "cached": plan.cached_tokens,
                        "cache_pct": cache_pct,
                        "out": plan.completion_tokens,
                        "r_tok": plan.reasoning_tokens,
                        "ticks": ticks,
                        "subgoal": plan.args.get("subgoal_summary", ""),
                    }
                ),
                flush=True,
            )
            assert plan.parse_ok, f"{label} failed: {plan.args}"
            assert plan.tool == "execute_trajectory"
            assert ticks >= 5
            for ph in plan.args["phases"]:
                assert len(ph["tcp_pose"]) == 6
                assert 0.0 <= ph["gripper"] <= 1.0
        print("[LIVE] ALL 4 v3 TURNS PASSED!", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    test_unit_all()
    asyncio.run(test_live_astra_v3())


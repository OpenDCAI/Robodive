"""Live smoke & unit test for prompts.py and vlm_client.py on A800 GPU node.

Verifies:
1. Dual-tier routing logic (`select_reasoning_effort`).
2. Static 3-tool schema & multimodal JPEG q=85 encoding (`bytes` & `ndarray`).
3. True asyncio non-blocking overlap (required for 75% Lookahead Async Prefetch).
4. Live `openai/gpt-6.2-astra` calls over Novita Responses API across 3 consecutive
   `low` turns (measuring wall latency, TTFT, Prompt Cache hits, tool reliability)
   plus 1 `high` escalation turn.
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
    build_user_content,
    to_responses_tools,
)
from vlm_client import AstraVLMClient, VLMPlan, select_reasoning_effort  # noqa: E402


def make_jpeg_bytes(w: int, h: int, bg: tuple[int, int, int], objects: list[tuple[int, int, int, int, tuple[int, int, int], str]]) -> bytes:
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    for x0, y0, x1, y1, color, tag in objects:
        draw.rectangle([x0, y0, x1, y1], fill=color, outline=(255, 255, 255), width=2)
        draw.ellipse([x0 + 4, y0 + 4, x0 + 28, y0 + 28], fill=(220, 40, 40))
        draw.text((x0 + 11, y0 + 10), tag, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_unit_routing_and_schema() -> None:
    assert select_reasoning_effort(0, 0, {"status": "INIT"}) == "low"
    assert select_reasoning_effort(1, 0, {"status": "OK"}) == "low"
    assert select_reasoning_effort(2, 1, {"status": "EARLY_STOP_EMPTY_GRASP"}) == "low"
    assert select_reasoning_effort(3, 2, {"status": "EARLY_STOP_EMPTY_GRASP"}) == "high"
    assert select_reasoning_effort(1, 0, {"status": "EARLY_STOP_COLLISION"}) == "high"
    assert select_reasoning_effort(1, 1, {"status": "EARLY_STOP_ALIGNMENT"}) == "high"

    r_tools = to_responses_tools(STATIC_TOOLS)
    assert [t["name"] for t in r_tools] == ["execute_trajectory", "query_3d_point", "finish_task"]
    assert all(t["type"] == "function" for t in r_tools)

    obs = build_observation_json(
        step=0,
        task_instruction="pick up the black bowl next to the ramekin and place it on the plate",
        robot_tcp=[0.40, 0.0, 0.25, 3.1416, 0.0, 0.0],
        gripper_width_m=0.077,
        last_execution_receipt={"status": "INIT"},
        scene_objects_3d=[
            {"id": 1, "label": "black_bowl", "center": [0.52, -0.08, 0.03], "bbox_size": [0.112, 0.112, 0.052], "z_top": 0.056},
        ],
        task_belief="Task started.",
    )
    tp_bytes = make_jpeg_bytes(640, 480, (195, 185, 175), [(180, 200, 260, 280, (30, 30, 35), "1")])
    wr_arr = np.full((512, 512, 3), 160, dtype=np.uint8)
    parts = build_user_content(obs, {"third_person": tp_bytes, "wrist": wr_arr})
    img_parts = [p for p in parts if p.get("type") == "input_image"]
    assert len(img_parts) == 2
    assert img_parts[0]["image_url"].startswith("data:image/jpeg;base64,")
    assert img_parts[1]["image_url"].startswith("data:image/jpeg;base64,")
    print("[UNIT] routing, tool schema, and JPEG encoding PASSED", flush=True)


async def test_live_astra() -> None:
    tp_bytes = make_jpeg_bytes(
        640,
        480,
        (205, 195, 182),
        [
            (180, 200, 270, 280, (25, 25, 30), "1"),
            (290, 210, 350, 265, (230, 230, 225), "2"),
            (420, 220, 520, 310, (235, 235, 240), "3"),
        ],
    )
    wr_bytes = make_jpeg_bytes(
        512,
        512,
        (190, 182, 172),
        [(190, 190, 320, 320, (25, 25, 30), "1")],
    )

    scene = [
        {
            "id": 1,
            "label": "black_bowl",
            "center": [0.54, -0.06, 0.032],
            "bbox_size": [0.112, 0.112, 0.052],
            "z_top": 0.058,
            "grasp_point": [0.54, -0.010, 0.043],
        },
        {
            "id": 2,
            "label": "ramekin",
            "center": [0.56, 0.08, 0.028],
            "bbox_size": [0.08, 0.08, 0.045],
            "z_top": 0.050,
        },
        {
            "id": 3,
            "label": "plate",
            "center": [0.46, 0.22, 0.014],
            "bbox_size": [0.18, 0.18, 0.016],
            "z_top": 0.022,
        },
    ]

    client = AstraVLMClient()
    try:
        turns = [
            (
                "turn1_low_cold",
                0,
                "low",
                {"status": "INIT"},
                "Task: pick up the black bowl next to the ramekin and place it on the plate. No steps completed yet.",
                [0.40, 0.00, 0.25, 3.1416, 0.0, 0.0],
                0.077,
            ),
            (
                "turn2_low_recovery",
                12,
                "low",
                {
                    "status": "EARLY_STOP_EMPTY_GRASP",
                    "completed_phases": ["approach", "descend", "grasp"],
                    "aborted_phase": "lift",
                    "reason": "gripper_width=0.003m (< 0.010m)",
                },
                "Missed rim grasp on bowl id=1 at y=-0.015. Re-grasp id=1 rim at [0.54, -0.010, 0.043] then place on plate id=3.",
                [0.54, -0.015, 0.043, 3.1416, 0.0, 0.0],
                0.003,
            ),
            (
                "turn3_low_place",
                28,
                "low",
                {"status": "OK", "completed_phases": ["approach", "descend", "grasp", "lift"]},
                "Holding black_bowl id=1 by rim at z=0.20. Next: move over plate id=3 [0.46, 0.22], descend, release, lift.",
                [0.54, -0.010, 0.200, 3.1416, 0.0, 0.0],
                0.014,
            ),
            (
                "turn4_high_escalate",
                36,
                "high",
                {
                    "status": "EARLY_STOP_COLLISION",
                    "completed_phases": ["move"],
                    "aborted_phase": "descend",
                    "reason": "pos_err=0.031m, force_spike=True",
                },
                "Collision during descend over plate id=3. Raise clearance and adjust lateral alignment before releasing bowl id=1.",
                [0.46, 0.22, 0.080, 3.1416, 0.0, 0.0],
                0.014,
            ),
        ]

        results = []
        for idx, (label, step, effort, receipt, belief, tcp, gw) in enumerate(turns):
            # Also verify async non-blocking overlap on turn 1
            ticks = 0
            stop_tick = asyncio.Event()

            async def _ticker() -> None:
                nonlocal ticks
                while not stop_tick.is_set():
                    ticks += 1
                    await asyncio.sleep(0.02)

            tick_task = asyncio.create_task(_ticker())
            t0 = time.perf_counter()
            plan: VLMPlan = await client.call_with_cache(
                system_prompt=STATIC_SYSTEM_PROMPT,
                tools=STATIC_TOOLS,
                belief=belief,
                receipt=receipt,
                scene_3d=scene,
                robot_tcp=tcp,
                gripper_width_m=gw,
                step=step,
                task_instruction="pick up the black bowl next to the ramekin and place it on the plate",
                images={"third_person": tp_bytes, "wrist": wr_bytes},
                reasoning_effort=effort,
                max_tokens=350,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            stop_tick.set()
            await tick_task

            cache_pct = (100.0 * plan.cached_tokens / plan.prompt_tokens) if plan.prompt_tokens else 0.0
            row = {
                "label": label,
                "effort": plan.effort,
                "parse_ok": plan.parse_ok,
                "tool": plan.tool,
                "num_phases": len(plan.args.get("phases", [])) if plan.tool == "execute_trajectory" else 0,
                "latency_ms": plan.latency_ms,
                "ttft_ms": plan.ttft_ms,
                "wall_ms": round(wall_ms, 1),
                "prompt_tokens": plan.prompt_tokens,
                "cached_tokens": plan.cached_tokens,
                "cache_write_tokens": plan.cache_write_tokens,
                "cache_hit_pct": round(cache_pct, 1),
                "completion_tokens": plan.completion_tokens,
                "reasoning_tokens": plan.reasoning_tokens,
                "raw_model": plan.raw_model,
                "async_ticks": ticks,
                "subgoal": plan.args.get("subgoal_summary", ""),
                "phases_summary": [
                    {
                        "name": p["name"],
                        "xyz": [round(x, 3) for x in p["tcp_pose"][:3]],
                        "g": p["gripper"],
                        "hold": p.get("expect_holding", False),
                    }
                    for p in plan.args.get("phases", [])
                ]
                if plan.tool == "execute_trajectory"
                else plan.args,
            }
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

            assert plan.parse_ok, f"{label} parse_ok=False: {plan.args}"
            assert plan.tool == "execute_trajectory", f"{label} unexpected tool={plan.tool}"
            assert ticks >= 5, f"{label} event loop blocked during HTTP call (ticks={ticks})"
            for ph in plan.args["phases"]:
                assert 0.0 <= ph["gripper"] <= 1.0, f"bad gripper value: {ph['gripper']}"

        print("[LIVE] ALL 4 TURNS (3x low + 1x high) PASSED!", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    test_unit_routing_and_schema()
    asyncio.run(test_live_astra())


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
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import os
import threading
import time
import unittest
from unittest.mock import patch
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
    DEFAULT_TOP_DOWN_RPY,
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
    StreamPlanHandle,
    StreamedPhaseEvent,
    VLMPlan,
    _IncrementalPhasesParser,
    _normalize_reasoning_effort,
    _validate_and_normalize_tool_call,
    get_model_profile,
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
    # 1. Dual-tier routing + effective effort normalization
    assert select_reasoning_effort(0, 0, {"status": "INIT"}) == "low"
    assert select_reasoning_effort(1, 0, {"status": "OK"}) == "low"
    assert select_reasoning_effort(1, 1, {"status": "EARLY_STOP_EMPTY_GRASP"}) == "low"
    assert select_reasoning_effort(1, 0, {"status": "EARLY_STOP_COLLISION"}) == "low"
    assert select_reasoning_effort(3, 2, {"status": "EARLY_STOP_EMPTY_GRASP"}) == "medium"
    assert select_reasoning_effort(2, 0, {"status": "EARLY_STOP_COLLISION"}) == "medium"
    assert _normalize_reasoning_effort("none") == "low"
    assert _normalize_reasoning_effort("minimal") == "low"
    assert _normalize_reasoning_effort("medium") == "medium"
    assert _normalize_reasoning_effort("high") == "high"

    # 2. Streaming-first parameter ordering ("phases" MUST be first, optional end_after_macro present!)
    for cap in (1, 4, 8, 16):
        tools = build_tools(cap)
        props = list(tools[0]["function"]["parameters"]["properties"].keys())
        assert props[0] == "phases", f"phases must be first for SSE liftoff, got {props}"
        assert "end_after_macro" in props, f"end_after_macro missing from schema: {props}"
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
    # #874 B3: Pure noun-phrase extraction with zero hardcoded verb->knob/handle injection!
    c_fridge = extract_scene_concepts("open the fridge door and take out the soda can")
    assert "fridge door" in c_fridge and "soda can" in c_fridge and "door handle" not in c_fridge
    c_drawer = extract_scene_concepts("open the middle drawer of the cabinet and put the bowl inside")
    assert "drawer" in c_drawer and "bowl" in c_drawer and "drawer handle" not in c_drawer
    c_stove = extract_scene_concepts("turn on the stove and put the kettle on it")
    assert "stove" in c_stove and "kettle" in c_stove and "stove knob" not in c_stove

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
            "end_after_macro": True,
        },
    )
    assert ok, err
    assert [p["name"] for p in args["phases"]] == ["approach", "grasp", "align", "lift", "release"]
    assert args["phases"][0]["speed"] == "fast" and args["phases"][1]["expect_holding"] is True
    assert args["phases"][2]["tcp_pose"] == [0.555, 0.1, 0.12, 1.571, 0.0, 1.571]
    assert args["end_after_macro"] is True

    # 4b. Strict Cat-C validation: reject malformed tool calls (NO silent coercion!)
    _, _, ok_bad_phase, err_bp = _validate_and_normalize_tool_call(
        "execute_trajectory",
        {"phases": ["teleport,0.5,0.0,0.1,0,1,f"], "subgoal_summary": "x", "updated_belief": "y"},
    )
    assert not ok_bad_phase and err_bp == "bad_phase"
    _, _, ok_bad_flag, _ = _validate_and_normalize_tool_call(
        "execute_trajectory",
        {"phases": ["a,0.5,0.0,0.1,0,1,turbo"], "subgoal_summary": "x", "updated_belief": "y"},
    )
    assert not ok_bad_flag
    _, _, ok_bad_grip, _ = _validate_and_normalize_tool_call(
        "execute_trajectory",
        {"phases": ["a,0.5,0.0,0.1,0,1.8,f"], "subgoal_summary": "x", "updated_belief": "y"},
    )
    assert not ok_bad_grip
    _, _, ok_bad_nan, _ = _validate_and_normalize_tool_call(
        "execute_trajectory",
        {"phases": ["a,nan,0.0,0.1,0,1,f"], "subgoal_summary": "x", "updated_belief": "y"},
    )
    assert not ok_bad_nan
    _, _, ok_bad_end, err_be = _validate_and_normalize_tool_call(
        "execute_trajectory",
        {"phases": ["a,0.5,0.0,0.1,0,1,f"], "subgoal_summary": "x", "updated_belief": "y", "end_after_macro": "yes"},
    )
    assert not ok_bad_end and err_be == "bad_end_after_macro"
    _, _, ok_bad_cam, err_bc = _validate_and_normalize_tool_call(
        "query_3d_point", {"camera_id": "overhead", "u": 100, "v": 100}
    )
    assert not ok_bad_cam and err_bc == "bad_camera_id"
    _, _, ok_bad_fin, err_bf = _validate_and_normalize_tool_call(
        "finish_task", {"status": "done", "reason": "ok"}
    )
    assert not ok_bad_fin and err_bf == "bad_finish_status"

    # 5. Adversarial 1-character-at-a-time streaming parser test:
    # (a) Fault immediately on first invalid phase (NEVER skip or renumber later phases!)
    stream_bad = json.dumps(
        {
            "phases": [
                "a,0.54,-0.008,0.18,0,1,f",
                "teleport,0.54,-0.008,0.18,0,1,f",
                "d,0.54,-0.008,0.03,0,1,p",
                "g,0.54,-0.008,0.03,0,0,p,h",
            ],
            "subgoal_summary": "Pick bowl",
            "updated_belief": "Start",
            "end_after_macro": True,
        }
    )
    parser_bad = _IncrementalPhasesParser(max_phases=16)
    streamed_bad = []
    for ch in stream_bad:
        streamed_bad.extend(parser_bad.feed(ch))
    assert parser_bad.faulted is True
    assert parser_bad.invalid_count == 1
    assert [p["name"] for p in streamed_bad] == ["approach"], f"must stop on fault, got {streamed_bad}"

    # (b) Strictly bind to top-level "phases" array (ignore embedded string/nested "phases")
    stream_nested = json.dumps(
        {
            "subgoal_summary": 'ignore "phases": ["a,0,0,0,0,1,f"]',
            "meta": {"phases": ["m,0,0,0,0,1,f"]},
            "phases": [
                "d,0.54,-0.008,0.03,0,1,p",
                "g,0.54,-0.008,0.03,0,0,p,h",
            ],
            "updated_belief": "Start",
        }
    )
    parser_ok = _IncrementalPhasesParser(max_phases=16)
    streamed_ok = []
    for ch in stream_nested:
        streamed_ok.extend(parser_ok.feed(ch))
    assert parser_ok.faulted is False
    assert [p["name"] for p in streamed_ok] == ["descend", "grasp"]

    # 6. Selective geometric candidate_crops disambiguation gate
    cl = AstraVLMClient(api_key="dummy-unit-test-token")
    try:
        single_specific = [
            {"id": 1, "label": "black_bowl", "color": "black", "is_fixture": False},
        ]
        single_generic = [
            {"id": 1, "label": "package", "color": "red", "is_fixture": False},
        ]
        multi_same = [
            {"id": 1, "label": "white_mug", "color": "white", "is_fixture": False},
            {"id": 2, "label": "white_mug", "color": "white", "is_fixture": False},
        ]
        assert cl._should_include_crops(0, {"status": "INIT"}, 0.079, single_specific) is False
        assert cl._should_include_crops(0, {"status": "INIT"}, 0.079, single_generic) is True
        assert cl._should_include_crops(0, {"status": "INIT"}, 0.079, multi_same) is True
        assert cl._should_include_crops(10, {"status": "EARLY_STOP_EMPTY_GRASP"}, 0.002, single_specific) is True
        assert cl._should_include_crops(10, {"status": "QUERY_OK"}, 0.079, single_specific) is True
    finally:
        cl.close()

    print("[UNIT] v4 streaming-first schema, general concepts, 1-char incremental parser, selective crops PASSED", flush=True)


class BlockingResponse:
    status_code = 200

    def __init__(self):
        self.reading = threading.Event()
        self.closed = threading.Event()
        self.exited = threading.Event()

    def iter_lines(self, **kwargs):
        self.reading.set()
        self.closed.wait(3)
        self.exited.set()
        raise ConnectionError("stream closed")
        yield  # pragma: no cover

    def close(self):
        self.closed.set()


DEEPSEEK = "deepseek/deepseek-v4.1-flash-1214"
ASTRA = "openai/gpt-6.2-astra"


class SSEStream:
    status_code = 200

    def __init__(self, *events):
        self.events = events

    def iter_lines(self, **kwargs):
        for event in self.events:
            yield "data: " + json.dumps(event)
        yield "data: [DONE]"

    def close(self):
        pass


class ModelProfileTests(unittest.TestCase):
    def test_registry(self):
        astra = get_model_profile(ASTRA)
        deepseek = get_model_profile(DEEPSEEK)
        self.assertEqual((astra.name, deepseek.name), ("astra", "deepseek"))
        self.assertIs(get_model_profile("custom/DeepSeek-preview"), deepseek)
        self.assertIs(get_model_profile("unknown"), astra)
        self.assertEqual((deepseek.thinking_effort_min_tokens, deepseek.high_effort_min_tokens), (4096, 4096))
        self.assertEqual((deepseek.thinking_cap, deepseek.default_normal_effort, deepseek.escalation_effort), (4096, "low", "high"))
        self.assertIn("<150 words", deepseek.developer_prompt_suffix)
        self.assertEqual(astra.developer_prompt_suffix, "")
        with self.assertRaises(FrozenInstanceError):
            deepseek.name = "changed"

    def test_payload_policy(self):
        success = {"output": [{"type": "function_call", "name": "finish_task",
                               "arguments": {"status": "success"}}]}
        cases = [
            (ASTRA, "none", 650, False, None, None, 0, "low", "required", 850),
            (ASTRA, "minimal", 650, True, None, None, 0, "low", "required", 640),
            (ASTRA, "high", 650, False, None, None, 0, "high", "required", 2048),
            (ASTRA, "high", 650, True, 777, None, 0, "high", "required", 777),
            (DEEPSEEK, "none", 32, False, None, None, 0, "none", "required", 32),
            (DEEPSEEK, "none", 5000, False, None, None, 0, "none", "required", 1024),
            # All normal planning turns (INIT, OK, QUERY_OK, retries) use thinking effort="low" + 4096 budget
            (DEEPSEEK, "low", 650, False, None, {"status": "INIT"}, 0, "low", "auto", 4096),
            (DEEPSEEK, "low", 650, False, None, None, 0, "low", "auto", 4096),
            (DEEPSEEK, "low", 650, False, None, {"status": "EARLY_STOP_EMPTY_GRASP"}, 20, "low", "auto", 4096),
            (DEEPSEEK, "low", 850, False, None, {"status": "OK"}, 40, "low", "auto", 4096),
            (DEEPSEEK, "low", 850, False, None, {"status": "QUERY_OK"}, 40, "low", "auto", 4096),
            (DEEPSEEK, "low", 650, False, None, None, 40, "low", "auto", 4096),
            # Escalations & medium/high efforts use thinking effort="high" + 4096 budget
            (DEEPSEEK, "low", 650, False, None, {"status": "EARLY_STOP_COLLISION"}, 20, "high", "auto", 4096),
            (DEEPSEEK, "medium", 3020, False, None, {"status": "OK"}, 20, "high", "auto", 4096),
            (DEEPSEEK, "high", 650, False, None, {"status": "OK"}, 20, "high", "auto", 4096),
            (DEEPSEEK, "minimal", 650, False, None, {"status": "OK"}, 20, "minimal", "auto", 4096),
            # Cruise mode still uses fast effort="none", tool_choice="required"
            (DEEPSEEK, "low", 650, True, 777, {"status": "INIT"}, 0, "none", "required", 777),
        ]
        for model, raw, req, cruise, override, receipt, step, effort, choice, budget in cases:
            with self.subTest(model=model, raw=raw, req=req, receipt=receipt, step=step), AstraVLMClient(api_key="test", model=model) as client:
                self.assertIs(client.model_profile, get_model_profile(model))
                with patch.object(client, "_post_sync", return_value=(success, 1, 1, 0, False, {})) as post:
                    plan = client.plan(
                        receipt=receipt, step=step, reasoning_effort=raw, max_tokens=req,
                        cruise_mode=cruise, max_tokens_override=override,
                    )
                post.assert_called_once()
                payload = post.call_args.args[0]
                expected_dev = STATIC_SYSTEM_PROMPT + client.model_profile.developer_prompt_suffix
                self.assertEqual(payload["input"][0], {"role": "developer", "content": expected_dev})
                self.assertEqual(payload["prompt_cache_key"], "skydive-rua-v4-stream")
                self.assertEqual(payload["reasoning"], {"effort": effort})
                self.assertEqual((payload["tool_choice"], payload["max_output_tokens"]), (choice, budget))
                self.assertEqual((plan.effort, plan.attempts, plan.cruise_mode), (effort, 1, cruise))

    def test_csv_shorthand(self):
        # Canonical unambiguous 4-, 5-, and 7-number schemas MUST parse identically across batch & streaming
        raw = {"phases": ["m,1,2,3,1", "g,1,2,3,0,p,h", "a,1,2,3,0.7,1", "l,1,2,3,-0.5,0,f,h", "c,0.5,0.1,0.2,0,p", "x,0.687,-0.147,0.12,3.1416,0.0,0.229,1,p"]}
        _, args, ok, err = _validate_and_normalize_tool_call("execute_trajectory", raw)
        self.assertTrue(ok, err)
        phases = args["phases"]
        self.assertEqual(phases, _IncrementalPhasesParser().feed(json.dumps(raw)))
        self.assertEqual(phases[0]["tcp_pose"], [1, 2, 3, *DEFAULT_TOP_DOWN_RPY])
        self.assertEqual(phases[2]["tcp_pose"], [1, 2, 3, DEFAULT_TOP_DOWN_RPY[0], 0, 0.7])
        self.assertEqual(phases[3]["tcp_pose"][-1], -0.5)
        self.assertEqual(phases[5]["tcp_pose"], [0.687, -0.147, 0.12, 3.1416, 0.0, 0.229])
        for idx, speed in [(1, "precise"), (3, "fast")]:
            self.assertEqual(phases[idx]["speed"], speed)
            self.assertTrue(phases[idx]["expect_holding"])
        # #721 B5: Ambiguous 6-number CSV (especially closed grip=0.0 + dur=0.8!) MUST be rejected, NEVER flipped to open!
        for bad_csv in ("g,0.5,0.0,0.05,0.2,0.0,0.8,p,h", "a,1,2,3,0.7,0,1", "m,1,2,3,0.7,0.2,1", "m,0.45,0.10,0.20,1,,f", "m,0.45,0.10,0.20,0,1,"):
            _, _, ok_bad, _ = _validate_and_normalize_tool_call("execute_trajectory", {"phases": [bad_csv]})
            self.assertFalse(ok_bad, f"Ambiguous 6-num CSV must be rejected: {bad_csv}")
            parser = _IncrementalPhasesParser()
            self.assertEqual(parser.feed(json.dumps({"phases": [bad_csv]})), [])
            self.assertTrue(parser.faulted)

    def test_incomplete_details_without_recovery(self):
        details = {"reason": "max_output_tokens", "extra": "preserved"}
        stream = SSEStream({"type": "response.incomplete", "response": {"incomplete_details": details}})
        with AstraVLMClient(api_key="test", model=DEEPSEEK) as client:
            method = "send" if client.http_protocol == "h2" else "post"
            with patch.object(client._session, method, return_value=stream) as send:
                plan = client.plan_stream(reasoning_effort="none").final_plan.result(timeout=2)
            send.assert_called_once()
            self.assertFalse(plan.parse_ok)
            self.assertEqual(plan.finish_status, "incomplete")
            self.assertEqual(plan.incomplete_details, details)
            self.assertEqual(plan.incomplete_reason, "max_output_tokens")

    def test_sse_direct_fallback_recovery(self):
        def terminal(status, n):
            return {"type": "response." + status, "response": {
                "status": status, "usage": {
                    "input_tokens": 100 * n, "output_tokens": 20 * n,
                    "input_tokens_details": {"cached_tokens": 30 * n, "cache_write_tokens": n},
                    "output_tokens_details": {"reasoning_tokens": 2 * n},
                },
            }}

        added = {"type": "response.output_item.added", "item": {"type": "function_call", "name": "execute_trajectory"}}
        reasoning = {"type": "response.reasoning_content.delta", "delta": "ignore this"}
        # #825 B5: Streaming recovery is only valid when attempt 1 truncated BEFORE emitting any phase!
        # (Post-emit parse failure is strictly rejected without retry in test_825_b5_deepseek_never_retries_after_emitting_streamed_phase.)
        prefix_pre_emit = {"type": "response.function_call_arguments.delta", "delta": '{"phases":["m,1,2'}
        prefix = {"type": "response.function_call_arguments.delta", "delta": '{"phases":["m,1,2,3,1"'}
        suffix = {"type": "response.function_call_arguments.delta", "delta": ',"g,1,2,3,0,p,h"]}'}
        esc_receipt = {"status": "EARLY_STOP_EMPTY_GRASP"}
        for streaming in (False, True):
            streams = [
                SSEStream(added, prefix_pre_emit if streaming else prefix, terminal("incomplete", 1)),
                SSEStream(added, prefix, reasoning, suffix, terminal("completed", 2)),
            ]
            with self.subTest(streaming=streaming), AstraVLMClient(api_key="test", model=DEEPSEEK) as client:
                method = "send" if client.http_protocol == "h2" else "post"
                original = client._post_sync
                durations = iter([11, 22])

                def timed_post(*args, **kwargs):
                    data, _, ttft, first, aborted, ts = original(*args, **kwargs)
                    return data, next(durations), ttft, first, aborted, ts

                with patch.object(client._session, method, side_effect=streams), \
                        patch.object(client, "_post_sync", side_effect=timed_post) as post:
                    if streaming:
                        handle = client.plan_stream(receipt=esc_receipt)
                        plan = handle.final_plan.result(timeout=2)
                        self.assertEqual([handle.pop_phase().index, handle.pop_phase().index], [0, 1])
                        self.assertIsNone(handle.pop_phase())
                    else:
                        plan = client.plan(receipt=esc_receipt)
                payloads = [call.args[0] for call in post.call_args_list]
                self.assertEqual(
                    [(p["reasoning"]["effort"], p["tool_choice"], p["max_output_tokens"]) for p in payloads],
                    [("low", "auto", 4096), ("none", "required", 1024)],
                )
                self.assertTrue(plan.parse_ok, plan.args)
                self.assertEqual((plan.effort, plan.finish_status, plan.attempts), ("none", "completed", 2))
                self.assertEqual((plan.latency_ms, plan.wall_ms), (33, 33))
                self.assertEqual((plan.prompt_tokens, plan.cached_tokens, plan.completion_tokens), (300, 90, 60))
                self.assertEqual((plan.reasoning_tokens, plan.cache_write_tokens), (6, 3))

    def test_recovery_boundaries(self):
        success = {"output": [{"type": "function_call", "name": "finish_task",
                               "arguments": {"status": "success"}}]}
        esc = {"status": "EARLY_STOP_EMPTY_GRASP"}
        for effort, receipt, step, data, aborted, expected in [
            ("low", {"status": "INIT"}, 0, {"incomplete_details": {"reason": "max_output_tokens"}}, False, [4096, 1024]),
            ("low", esc, 20, {"incomplete_details": {"reason": "max_output_tokens"}}, False, [4096, 1024]),
            ("high", {"status": "OK"}, 20, {"status": "incomplete"}, False, [4096, 1024]),
            ("low", esc, 20, {"status": "completed"}, False, [4096, 1024]),
            ("low", esc, 20, {"status": "incomplete", **success}, False, [4096, 1024]),  # #837 B4: incomplete is parse_ok=False
            ("low", esc, 20, {"status": "incomplete"}, True, [4096]),
            ("low", {"status": "OK"}, 20, {"status": "completed", **success}, False, [4096]),
            ("none", {"status": "OK"}, 20, {"status": "completed", **success}, False, [650]),
        ]:
            with self.subTest(effort=effort, receipt=receipt, step=step, data=data), AstraVLMClient(api_key="test", model=DEEPSEEK, stream=False) as client:
                replies = [(data, 7, 1, 0, aborted, {}), (success, 9, 2, 0, False, {})]
                with patch.object(client, "_post_sync", side_effect=replies) as post:
                    plan = client.plan(receipt=receipt, step=step, reasoning_effort=effort)
                self.assertEqual([c.args[0]["max_output_tokens"] for c in post.call_args_list], expected)
                self.assertEqual(plan.attempts, len(expected))
                self.assertTrue(plan.parse_ok)

    def test_recovery_exhaustion_and_astra_legacy_retry(self):
        response = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
        esc = {"status": "EARLY_STOP_EMPTY_GRASP"}
        ok_rcpt = {"status": "OK"}
        for model, streaming, receipt, step, budgets in [
            (DEEPSEEK, False, ok_rcpt, 20, [4096, 1024]),
            (DEEPSEEK, True, ok_rcpt, 20, [4096, 1024]),
            (DEEPSEEK, False, {"status": "INIT"}, 0, [4096, 1024]),
            (DEEPSEEK, True, esc, 20, [4096, 1024]),
            (ASTRA, False, None, 0, [850, 1700]),
            (ASTRA, True, None, 0, [850]),
        ]:
            with self.subTest(model=model, streaming=streaming, receipt=receipt), AstraVLMClient(api_key="test", model=model) as client:
                with patch.object(client, "_post_sync", return_value=(response, 5, 1, 0, False, {})) as post:
                    plan = (
                        client.plan_stream(receipt=receipt, step=step).final_plan.result(timeout=2)
                        if streaming
                        else client.plan(receipt=receipt, step=step)
                    )
                self.assertFalse(plan.parse_ok)
                self.assertEqual(plan.incomplete_reason, "max_output_tokens")
                self.assertEqual([c.args[0]["max_output_tokens"] for c in post.call_args_list], budgets)
                self.assertEqual(plan.latency_ms, len(budgets) * 5)
                self.assertEqual(plan.attempts, len(budgets) if model == DEEPSEEK else 1)

    def test_abort_stops_recovery(self):
        stream = BlockingResponse()
        with AstraVLMClient(api_key="test", model=DEEPSEEK) as client:
            method = "send" if client.http_protocol == "h2" else "post"
            with patch.object(client._session, method, return_value=stream) as send:
                handle = client.plan_stream(receipt={"status": "EARLY_STOP_EMPTY_GRASP"})
                self.assertTrue(stream.reading.wait(1))
                handle.abort()
                self.assertTrue(handle.final_plan.result(timeout=1).aborted)
                self.assertTrue(stream.exited.wait(1))
                send.assert_called_once()


class ClientTests(unittest.TestCase):
    def test_transport(self):
        with AstraVLMClient(api_key="test", proxy="off") as client:
            self.assertIn(client.http_protocol, {"http/1.1", "h2"})
            session = client._session
            with patch.object(session, "close", wraps=session.close) as close:
                client.close()
                client.close()
                close.assert_called_once()
        with patch("vlm_client.httpx", None), AstraVLMClient(api_key="test") as client:
            self.assertEqual(client.http_protocol, "http/1.1")
            adapter = client._session.get_adapter("https://")
            self.assertEqual((adapter._pool_connections, adapter._pool_maxsize), (16, 16))

    def test_abort_blocked_readers(self):
        with AstraVLMClient(api_key="test") as client, ThreadPoolExecutor(2) as consumers:
            streams = [BlockingResponse(), BlockingResponse()]
            method = "send" if client.http_protocol == "h2" else "post"
            with patch.object(client._session, method, side_effect=streams) as send:
                handles = [client.plan_stream(cruise_mode=True) for _ in streams]
                for stream in streams:
                    self.assertTrue(stream.reading.wait(1))
                pop = consumers.submit(handles[0].pop_phase, 2)
                done = consumers.submit(handles[0].wait_until_done, 2)
                start = time.perf_counter()
                latencies = client.abort_active_streams("redirect")
                self.assertLess((time.perf_counter() - start) * 1000, 5)
                self.assertEqual(len(latencies), 2)
                self.assertIsNone(pop.result(timeout=1))
                self.assertTrue(done.result(timeout=1))
                for stream, handle in zip(streams, handles):
                    self.assertTrue(stream.closed.is_set())
                    self.assertTrue(stream.exited.wait(1))
                    self.assertTrue(handle.aborted and handle.is_aborted)
                    self.assertIn(handle.abort_latency_ms, latencies)
                    self.assertLess(handle.abort_latency_ms, 5)
                    self.assertEqual(handle.abort("second"), handle.abort_latency_ms)
                    self.assertEqual(handle.abort_reason, "redirect")
                    plan = handle.final_plan.result(timeout=1)
                    self.assertTrue(plan.aborted and plan.cruise_mode)
                self.assertEqual(client.abort_active_streams(), [])
                self.assertEqual(send.call_count, 2)

    def test_early_abort_and_async_waiters(self):
        handle = StreamPlanHandle()
        latency = handle.abort()
        stream = BlockingResponse()
        handle._bind_response(stream)
        self.assertTrue(stream.closed.is_set())
        self.assertEqual(handle.abort_reason, "intent_override")
        self.assertEqual(handle.abort(), latency)

        async def run():
            with AstraVLMClient(api_key="test") as client:
                response = BlockingResponse()
                method = "send" if client.http_protocol == "h2" else "post"
                with patch.object(client._session, method, return_value=response):
                    handle = client.stream_phases()
                    waiter = asyncio.create_task(handle.phase_queue.get())
                    await asyncio.sleep(0)
                    self.assertTrue(await asyncio.to_thread(response.reading.wait, 1))
                    await asyncio.to_thread(handle.abort)
                    self.assertIsNone(await asyncio.wait_for(waiter, 1))
                    self.assertTrue((await asyncio.wait_for(handle.final_plan, 1)).aborted)
                    self.assertTrue(handle.phase_queue.empty())
        asyncio.run(run())

    def test_cruise_and_cache(self):
        data = {"output": [{"type": "function_call", "name": "finish_task",
                            "arguments": {"status": "success"}}]}
        with AstraVLMClient(api_key="test", stream=False) as client:
            with patch.object(client, "_post_sync", return_value=(data, 1, 1, 1, False, {})) as post:
                normal = asyncio.run(client.call_with_cache())
                cruise = client.plan(cruise_mode=True, user_intent_override="redirect")
                handle = client.plan_stream(cruise_mode=True)
                streamed = handle.final_plan.result(timeout=1)
                handle.abort()
                self.assertFalse(handle.aborted)
                client.plan(cruise_mode=True, max_tokens_override=777, reasoning_effort="medium")
                payloads = [call.args[0] for call in post.call_args_list]
            self.assertFalse(normal.cruise_mode)
            self.assertTrue(cruise.cruise_mode and streamed.cruise_mode)
            self.assertEqual([p["max_output_tokens"] for p in payloads], [850, 640, 640, 777])
            self.assertEqual([p["reasoning"]["effort"] for p in payloads], ["low"] * 3 + ["medium"])
            for payload in payloads:
                self.assertEqual(payload["input"][0]["content"], STATIC_SYSTEM_PROMPT)
                self.assertEqual(payload["tools"], payloads[0]["tools"])
                self.assertNotIn("service_tier", payload)
            self.assertIn("redirect", payloads[1]["input"][1]["content"][0]["text"])

    def test_anchor(self):
        phase = dict(name="move", tcp_pose=[0, 0, 0, 0], gripper=1, target_object_id=9)
        for key in ("anchor_id", "target_id"):
            raw = {"phases": [{**phase, key: 4}]}
            streamed = _IncrementalPhasesParser().feed(json.dumps(raw))[0]
            _, args, ok, _ = _validate_and_normalize_tool_call("execute_trajectory", raw)
            self.assertTrue(ok)
            self.assertEqual(streamed, args["phases"][0])
            self.assertEqual(streamed.anchor_id, "4")
            self.assertEqual(streamed.target_object_id, 9)

    def test_dynamic_context_and_purity(self):
        motion = dict(user_intent_override="change direction", in_flight_cruise=True,
                      tcp_velocity_mps=0.25, queue_horizon_s=0.0)
        self.assertEqual(json.loads(build_user_content({}, {}, **motion)[0]["text"]), motion)
        self.assertEqual(build_user_content({}, {})[0]["text"], "{}")
        obs = build_observation_json(step=0, task_instruction="", robot_tcp=[], gripper_width_m=0,
                                     last_execution_receipt=None, scene_objects_3d=[], task_belief="", **motion)
        self.assertEqual({k: obs[k] for k in motion}, motion)
        for limit in (1, 4, 8, 16):
            self.assertEqual(build_system_prompt(limit), STATIC_SYSTEM_PROMPT)
        banned = r"(?i)\b(libero|robosuite|libero_spatial|libero_object|libero_goal|libero_10)\b"
        self.assertNotRegex(STATIC_SYSTEM_PROMPT, banned)
        for filename in ("prompts.py", "vlm_client.py"):
            source = (SRC_DIR / filename).read_text()
            self.assertNotRegex(source, banned)

    def test_image_bounds_and_quality(self):
        images = {"third_person": make_jpeg_bytes(800, 600, (70, 80, 90))}
        for options, expected in [({}, (512, 384)), ({"image_max_dim": 400}, (400, 300)),
                                  ({"image_size": (640, 480), "jpeg_quality": 91}, (640, 480))]:
            with AstraVLMClient(api_key="test", **options) as client:
                with patch.object(client, "_post_sync", return_value=({}, 1, 1, 1, False, {})) as post:
                    client.plan(images=images)
                part = post.call_args.args[0]["input"][1]["content"][-1]
                raw = base64.b64decode(part["image_url"].split(",")[1])
                with Image.open(io.BytesIO(raw)) as frame:
                    self.assertEqual(frame.size, expected)
                    reference = io.BytesIO()
                    Image.new("RGB", (8, 8)).save(reference, "JPEG", quality=options.get("jpeg_quality", 75))
                    self.assertEqual(frame.quantization, Image.open(reference).quantization)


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
                    "end_after_macro": p1.args.get("end_after_macro"),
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
        assert (
            0.0 < h1.req_start_monotonic <= h1.ttft_monotonic <= h1.first_phase_monotonic <= h1.decode_done_monotonic
        ), "Producer-side monotonic timestamps must be strictly ordered!"
        assert p1.decode_done_monotonic == h1.decode_done_monotonic and evs1[0].arrival_monotonic > 0.0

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
                    "end_after_macro": p2.args.get("end_after_macro"),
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



def test_790_b5_stream_faulted_delta_blocks_prefix_and_marks_handle() -> None:
    """#790 B5: Faulted SSE delta publishes 0 phases and immediately invokes on_fault/handle.faulted."""
    from vlm_client import _IncrementalPhasesParser, StreamingPlanHandle

    p = _IncrementalPhasesParser(max_phases=4)
    out = p.feed('{"phases":["approach,0.4,0.0,0.2,1","corrupt_entry"]}')
    assert out == [], f"expected empty prefix on faulted delta, got {out}"
    assert p.faulted is True
    assert p.emitted_count == 0

    h = StreamingPlanHandle()
    assert h.faulted is False
    h._mark_fault(p.fault_reason)
    assert h.faulted is True
    assert h.fault_reason != ""
    # Publishing after fault is strictly suppressed
    from vlm_client import StreamedPhaseEvent
    h._publish(StreamedPhaseEvent(index=0, phase={"name": "approach"}, arrival_ms=1.0, arrival_monotonic=1.0))
    assert len(h._pending) == 0


def test_825_b5_deepseek_never_retries_after_emitting_streamed_phase() -> None:
    """#825 B5: DeepSeek must fault immediately (no _recover_deepseek retry) if parse fails after emit."""
    import asyncio
    from vlm_client import AstraVLMClient, VLMPlan

    c = AstraVLMClient(api_key="test-key", model="deepseek/deepseek-v4.1-flash-1214", stream=True)
    recover_calls = []

    def fake_post_sync(payload, **kw):
        kw["on_phase"](0, {"name": "approach", "tcp_pose": [0.4, 0.0, 0.2, 3.1416, 0.0, 0.0], "gripper": 1.0, "speed": "normal"}, 10.0, 1.0)
        return ({"output": []}, 20.0, 10.0, 10.0, False, {"req_start": 0.9, "ttft": 1.0, "first_phase": 1.0, "decode_done": 1.02})

    def fake_recover(*a, **kw):
        recover_calls.append(1)
        return VLMPlan(tool="execute_trajectory", args={"phases": []}, effort="low", latency_ms=5.0, parse_ok=True)

    c._post_sync = fake_post_sync
    c._recover_deepseek = fake_recover

    async def _go():
        h = c.stream_phases(system_prompt="sys", belief="b", receipt={"status": "INIT"}, scene_3d=[], robot_tcp=[0.4, 0.0, 0.2, 3.1416, 0.0, 0.0], gripper_width_m=0.08, images={}, step=0)
        plan = await h.final_plan
        assert plan.parse_ok is False
        assert h.faulted is True
        assert len(recover_calls) == 0, "DeepSeek must NOT retry after emitting a streamed phase!"

    try:
        asyncio.run(_go())
    finally:
        c.close()

# Keep the live coroutine callable directly and run it under pytest only by opt-in.
test_live_streaming_liftoff.__test__ = False


@unittest.skipUnless(os.getenv("RUN_LIVE_VLM") == "1", "requires live API access")
def test_live_api():
    asyncio.run(test_live_streaming_liftoff())


if __name__ == "__main__":
    test_unit_all()
    asyncio.run(test_live_streaming_liftoff())

"""Unit tests for Skydive-RUA v4 harness_loop.py and hud_renderer.py.

Verifies:
1. Zero Sim-Oracle Invariance: run_episode() NEVER calls env.check_success() (poisoned check_success
   raises AssertionError if touched), returns env_success=None / strict_finish_success=None, and
   terminates cleanly on `end_after_macro=True` or `finish_task`.
2. SSE First-Phase Streaming Liftoff: robot starts executing Phase 0 while Phases 1..N decode in
   flight (`t_first_cmd_ms < t_vlm_done_ms - 100ms`, `streaming_decode_hidden_ms >= 80ms`), AND
   Parachute Watchdog calls `stream_handle.abort()` mid-stream on `EARLY_STOP_EMPTY_GRASP`.
3. Persistent C2 SmoothHotSwapOTG Servo + Mid-Flight Visual Target Hot-Swap: async
   `perception.track_target_midflight()` redirects `SharedControlState` mid-air without braking
   and updates downstream `grasp` target in the same VLM turn.
4. Cat-C13 No-Active-3D Ablation Hygiene: when `enable_active_3d=False` and `wrist` is omitted,
   `perception.extract_3d_and_som` is called 0 times and VLM receives pure raw JPEG `third_person`.
5. Lookahead Async Prefetch true wall-clock overlap + HUDRecorder 1280x720 H.264 MP4 export.
6. Gateway Preview rejection, Watchdog EARLY_STOP_EMPTY_GRASP, low->high escalation, and
   deferred belief commit (failed/rejected turns never overwrite verified belief).
"""

from __future__ import annotations

import asyncio
import functools
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

def _async_test(fn):
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))
    return _wrapped

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import HarnessConfig, _compute_scene_deltas, run_episode
from hud_renderer import HUDRecorder


@dataclass
class MockPlan:
    tool: str
    args: Dict[str, Any]
    effort: str = "low"
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    first_phase_ms: Optional[float] = None
    prompt_tokens: int = 800
    cached_tokens: int = 600
    completion_tokens: int = 90
    raw_model: str = "mock-astra"
    parse_ok: bool = True
    aborted: bool = False


@dataclass
class MockStreamedEvent:
    index: int
    phase: Dict[str, Any]
    arrival_ms: float


class MockStreamingHandle:
    def __init__(
        self,
        *,
        phase_queue: asyncio.Queue[Any],
        final_plan: asyncio.Future[MockPlan],
        cancel_event: threading.Event,
    ) -> None:
        self.phase_queue = phase_queue
        self.final_plan = final_plan
        self._cancel_event = cancel_event
        self.abort_called = False
        self.decode_done_monotonic: Optional[float] = None

    def abort(self) -> None:
        self.abort_called = True
        self._cancel_event.set()

    def is_aborted(self) -> bool:
        return self.abort_called


@dataclass
class MockStepState:
    pos_error: float = 0.002
    force_exceeded: bool = False
    max_contact_force_n: float = 1.0
    gripper_width_m: float = 0.08
    tcp_pose: List[float] = None  # type: ignore[assignment]


class MockLiberoEnv:
    def __init__(
        self,
        step_sleep_s: float = 0.015,
        fail_first_grasp: bool = False,
        poison_check_success: bool = True,
        force_spike_on_step: Optional[int] = None,
    ) -> None:
        self.step_sleep_s = step_sleep_s
        self.fail_first_grasp = fail_first_grasp
        self.poison_check_success = poison_check_success
        self.force_spike_on_step = force_spike_on_step
        self.support_plane_valid = True
        self.support_plane_z = 0.0
        self.z_table_safe = 0.015
        self.max_episode_steps = 500
        self.empty_grasp_width = 0.004
        self.control_freq = 20.0
        self.tcp = np.array([0.20, 0.0, 0.25, 3.1416, 0.0, 0.0], dtype=np.float64)
        self.gripper_width_m = 0.08
        self.grasp_attempts = 0
        self.holding = False
        self.solved = False
        self.step_count = 0
        self.grasp_positions: List[List[float]] = []

    def get_observation(self, render_wrist: bool = True, render_depth: bool = True) -> Dict[str, Any]:
        h, w = 480, 640
        yy, xx = np.mgrid[0:h, 0:w]
        ag = np.stack([
            ((xx * 255) // w).astype(np.uint8),
            ((yy * 255) // h).astype(np.uint8),
            np.full((h, w), 90, dtype=np.uint8),
        ], axis=-1)
        obs: Dict[str, Any] = {
            "agentview_rgb": ag,
            "robot_tcp": self.tcp.tolist(),
            "gripper_width_m": self.gripper_width_m,
            "support_plane_valid": True,
            "support_plane_z": 0.0,
            "z_table_safe": self.z_table_safe,
        }
        if render_wrist:
            wr = np.full((512, 512, 3), 60, dtype=np.uint8)
            wr[180:330, 180:330] = [40, 180, 140]
            obs["wrist_rgb"] = wr
        return obs

    def get_tcp_pose(self) -> List[float]:
        return self.tcp.tolist()

    def get_gripper_width(self) -> float:
        return self.gripper_width_m

    def check_success(self) -> bool:
        if self.poison_check_success:
            raise AssertionError("SIM ORACLE VIOLATION: run_episode() MUST NEVER call env.check_success()!")
        return self.solved

    def project_3d_to_agentview(self, pts_3d: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
        u = 320.0 + pts[:, 0] * 400.0
        v = 320.0 - pts[:, 2] * 400.0 + pts[:, 1] * 200.0
        return np.stack([u, v], axis=-1)

    def gateway_preview(self, phases: List[Dict[str, Any]], z_min: float = 0.015) -> Optional[str]:
        for ph in phases:
            pose = ph["tcp_pose"]
            if pose[2] < z_min:
                return f"Phase {ph['name']} z={pose[2]:.3f}m < z_min={z_min:.3f}m"
        return None

    def interpolate_40hz(self, tcp_pose: List[float], speed: str = "normal") -> List[List[float]]:
        target = np.asarray(tcp_pose, dtype=np.float64)
        dist = float(np.linalg.norm(target[:3] - self.tcp[:3]))
        n = max(10, min(60, int(dist / 0.005)))
        if dist >= 0.18:
            n = max(n, 44)
        return [
            (self.tcp + (target - self.tcp) * ((i + 1) / n)).tolist()
            for i in range(n)
        ]

    def step_controller(self, target: List[float], gripper: float) -> MockStepState:
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        self.tcp = np.asarray(target, dtype=np.float64)
        self.step_count += 1

        if gripper < 0.5:
            self.grasp_positions.append(self.tcp[:3].tolist())
            if self.fail_first_grasp and self.grasp_attempts == 0:
                self.gripper_width_m = max(0.0012, self.gripper_width_m - 0.025)
                self.holding = False
            else:
                self.gripper_width_m = max(0.0075, self.gripper_width_m - 0.025)
                self.holding = self.gripper_width_m <= 0.015
        else:
            if self.holding and self.tcp[0] > 0.25 and self.tcp[2] < 0.12:
                self.solved = True
            self.gripper_width_m = 0.080
            self.holding = False

        spike_now = (self.force_spike_on_step is not None) and (self.step_count == self.force_spike_on_step)
        return MockStepState(
            pos_error=0.002,
            force_exceeded=False,
            max_contact_force_n=420.0 if spike_now else 1.0,
            gripper_width_m=self.gripper_width_m,
            tcp_pose=self.tcp.tolist(),
        )


class MockPerception:
    def __init__(self, shift_midflight: Optional[List[float]] = None) -> None:
        self.calls = 0
        self.track_calls = 0
        self.shift_midflight = shift_midflight

    def extract_3d_and_som(self, obs: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        self.calls += 1
        scene = [
            {
                "id": 1,
                "label": "black_bowl",
                "center": [0.22, 0.00, 0.05],
                "grasp_point": [0.22, 0.00, 0.06],
                "rim_offset_xy": [0.0, 0.0],
                "bbox_size": [0.09, 0.09, 0.06],
                "is_fixture": False,
            },
            {
                "id": 2,
                "label": "plate",
                "center": [0.32, 0.05, 0.02],
                "bbox_size": [0.18, 0.18, 0.02],
                "is_fixture": True,
            },
        ]
        imgs: Dict[str, Any] = {"third_person": obs["agentview_rgb"]}
        if "wrist_rgb" in obs:
            imgs["wrist"] = obs["wrist_rgb"]
        return scene, imgs

    def track_target_midflight(
        self,
        obs: Dict[str, Any],
        concept: str,
        prev_center: Sequence[float],
        max_jump_m: float = 0.40,
    ) -> Dict[str, Any]:
        self.track_calls += 1
        prev_c = np.asarray(prev_center, dtype=np.float64)[:3]
        if self.shift_midflight is not None and self.track_calls == 1:
            d = np.asarray(self.shift_midflight, dtype=np.float64)
            new_c = prev_c + d
            return {
                "found": True,
                "center": new_c.tolist(),
                "z_top": float(new_c[2] + 0.03),
                "grasp_point": [float(new_c[0]), float(new_c[1]), 0.06],
                "grasp_yaw": 0.0,
                "rim_offset_xy": [0.0, 0.0],
                "delta_xyz": d.tolist(),
                "shift_m": float(np.linalg.norm(d[:2])),
            }
        return {
            "found": True,
            "center": prev_c.tolist(),
            "z_top": float(prev_c[2] + 0.03),
            "grasp_point": [float(prev_c[0]), float(prev_c[1]), 0.06],
            "grasp_yaw": 0.0,
            "rim_offset_xy": [0.0, 0.0],
            "delta_xyz": [0.0, 0.0, 0.0],
            "shift_m": 0.0,
        }

    def unproject_pixel(self, camera_id: str, u: int, v: int) -> List[float]:
        return [0.10, 0.0, 0.05]


class MockAsyncVLM:
    def __init__(self, vlm_delay_s: float = 0.35, script: str = "lookahead") -> None:
        self.vlm_delay_s = vlm_delay_s
        self.script = script
        self.calls: List[Dict[str, Any]] = []

    async def call_with_cache(
        self,
        *,
        belief: str,
        receipt: Dict[str, Any],
        scene_3d: List[Dict[str, Any]],
        images: Any = None,
        reasoning_effort: str = "low",
        **kwargs: Any,
    ) -> MockPlan:
        t0 = time.perf_counter()
        self.calls.append({
            "effort": reasoning_effort,
            "receipt_status": receipt.get("status"),
            "scene_len": len(scene_3d),
            "belief": belief,
            "image_keys": sorted(list(images.keys())) if isinstance(images, dict) else [],
        })
        await asyncio.sleep(self.vlm_delay_s)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        idx = len(self.calls)

        if self.script == "lookahead":
            if idx == 1:
                return MockPlan(
                    tool="execute_trajectory",
                    args={
                        "subgoal_summary": "Move across workspace to target bowl",
                        "phases": [
                            {"name": "approach", "tcp_pose": [0.22, 0.0, 0.25, 3.1416, 0, 0], "gripper": 1.0, "speed": "normal"},
                            {"name": "grasp", "tcp_pose": [0.22, 0.0, 0.06, 3.1416, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                            {"name": "lift", "tcp_pose": [0.22, 0.0, 0.30, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
                        ],
                        "updated_belief": "Grasped bowl and lifted to z=0.30m.",
                    },
                    effort=reasoning_effort,
                    latency_ms=lat_ms,
                    ttft_ms=lat_ms * 0.4,
                )
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "subgoal_summary": "Place bowl on plate",
                    "phases": [
                        {"name": "move", "tcp_pose": [0.32, 0.05, 0.25, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal"},
                        {"name": "descend", "tcp_pose": [0.32, 0.05, 0.08, 3.1416, 0, 0], "gripper": 0.0, "speed": "precise"},
                        {"name": "release", "tcp_pose": [0.32, 0.05, 0.08, 3.1416, 0, 0], "gripper": 1.0, "speed": "precise"},
                        {"name": "lift", "tcp_pose": [0.32, 0.05, 0.20, 3.1416, 0, 0], "gripper": 1.0, "speed": "fast"},
                    ],
                    "end_after_macro": True,
                    "updated_belief": "Placed bowl on plate.",
                },
                effort=reasoning_effort,
                latency_ms=lat_ms,
                ttft_ms=lat_ms * 0.4,
            )

        if idx == 1:
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "subgoal_summary": "Bad low descend",
                    "phases": [
                        {"name": "descend", "tcp_pose": [0.10, 0.0, 0.002, 3.1416, 0, 0], "gripper": 1.0, "speed": "precise"},
                    ],
                    "updated_belief": "SHOULD NOT COMMIT ON PREVIEW REJECT",
                },
                effort=reasoning_effort,
                latency_ms=lat_ms,
            )
        if idx == 2:
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "subgoal_summary": "Grasp bowl attempt 1",
                    "phases": [
                        {"name": "approach", "tcp_pose": [0.20, 0.0, 0.16, 3.1416, 0, 0], "gripper": 1.0, "speed": "normal"},
                        {"name": "grasp", "tcp_pose": [0.20, 0.0, 0.05, 3.1416, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                        {"name": "lift", "tcp_pose": [0.20, 0.0, 0.25, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
                    ],
                    "updated_belief": "SHOULD NOT COMMIT ON EMPTY GRASP",
                },
                effort=reasoning_effort,
                latency_ms=lat_ms,
            )
        return MockPlan(
            tool="execute_trajectory",
            args={
                "subgoal_summary": "Recovered grasp and place on plate",
                "phases": [
                    {"name": "grasp", "tcp_pose": [0.20, 0.0, 0.05, 3.1416, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                    {"name": "lift", "tcp_pose": [0.20, 0.0, 0.24, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
                    {"name": "move", "tcp_pose": [0.32, 0.05, 0.08, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal"},
                    {"name": "release", "tcp_pose": [0.32, 0.05, 0.08, 3.1416, 0, 0], "gripper": 1.0, "speed": "precise"},
                    {"name": "lift", "tcp_pose": [0.32, 0.05, 0.20, 3.1416, 0, 0], "gripper": 1.0, "speed": "fast"},
                ],
                "end_after_macro": True,
                "updated_belief": "Recovered after empty grasp and placed on plate.",
            },
            effort=reasoning_effort,
            latency_ms=lat_ms,
        )


class MockStreamingVLM:
    """Simulates real SSE incremental phase streaming + cooperative abort."""

    def __init__(self, *, phase_interval_s: float = 0.12, fail_abort_case: bool = False) -> None:
        self.phase_interval_s = phase_interval_s
        self.fail_abort_case = fail_abort_case
        self.handles: List[MockStreamingHandle] = []

    def stream_phases(self, **kwargs: Any) -> MockStreamingHandle:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Any] = asyncio.Queue()
        fut: asyncio.Future[MockPlan] = loop.create_future()
        cancel_ev = threading.Event()
        handle = MockStreamingHandle(phase_queue=q, final_plan=fut, cancel_event=cancel_ev)
        self.handles.append(handle)
        call_idx = len(self.handles)

        async def _producer() -> None:
            t0 = time.perf_counter()
            if self.fail_abort_case and call_idx == 1:
                phases = [
                    {"name": "grasp", "tcp_pose": [0.22, 0.0, 0.06, 3.1416, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                    {"name": "lift", "tcp_pose": [0.22, 0.0, 0.28, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
                    {"name": "move", "tcp_pose": [0.32, 0.05, 0.25, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal"},
                ]
            else:
                phases = [
                    {"name": "approach", "tcp_pose": [0.22, 0.0, 0.20, 3.1416, 0, 0], "gripper": 1.0, "speed": "fast"},
                    {"name": "grasp", "tcp_pose": [0.22, 0.0, 0.06, 3.1416, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                    {"name": "lift", "tcp_pose": [0.22, 0.0, 0.25, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
                    {"name": "move", "tcp_pose": [0.32, 0.05, 0.08, 3.1416, 0, 0], "gripper": 0.0, "speed": "fast"},
                    {"name": "release", "tcp_pose": [0.32, 0.05, 0.08, 3.1416, 0, 0], "gripper": 1.0, "speed": "precise"},
                    {"name": "lift", "tcp_pose": [0.32, 0.05, 0.20, 3.1416, 0, 0], "gripper": 1.0, "speed": "fast"},
                ]

            first_ms: Optional[float] = None
            emitted: List[Dict[str, Any]] = []
            for idx, ph in enumerate(phases):
                await asyncio.sleep(0.03 if idx == 0 else self.phase_interval_s)
                if cancel_ev.is_set():
                    break
                arr_ms = (time.perf_counter() - t0) * 1000.0
                if first_ms is None:
                    first_ms = arr_ms
                emitted.append(ph)
                await q.put(MockStreamedEvent(index=idx, phase=ph, arrival_ms=arr_ms))

            await q.put(None)
            handle.decode_done_monotonic = time.perf_counter()
            total_ms = (handle.decode_done_monotonic - t0) * 1000.0
            if not fut.done():
                fut.set_result(
                    MockPlan(
                        tool="execute_trajectory",
                        args={
                            "subgoal_summary": "Streamed pick and place",
                            "phases": emitted,
                            "end_after_macro": not (self.fail_abort_case and call_idx == 1),
                            "updated_belief": "Completed streamed macro.",
                        },
                        effort=str(kwargs.get("reasoning_effort", "low")),
                        latency_ms=total_ms,
                        ttft_ms=(first_ms or total_ms) * 0.6,
                        first_phase_ms=first_ms,
                        aborted=cancel_ev.is_set(),
                    )
                )

        asyncio.create_task(_producer())
        return handle


@_async_test
async def test_sse_streaming_liftoff_and_zero_oracle() -> None:
    env = MockLiberoEnv(step_sleep_s=0.005, fail_first_grasp=False, poison_check_success=True)
    perc = MockPerception()
    vlm = MockStreamingVLM(phase_interval_s=0.10, fail_abort_case=False)

    cfg = HarnessConfig(
        max_turns=3,
        enable_streaming_liftoff=True,
        enable_otg_servo=True,
        enable_midflight_hotswap=False,
        enable_lookahead=False,
    )
    res = await run_episode("stream pick and place bowl", env, perc, vlm, config=cfg)
    assert res.env_success is None, "run_episode must leave env_success=None for external evaluator"
    assert res.strict_finish_success is None
    assert res.agent_declared_success is True
    assert res.finish_status == "end_after_macro"
    assert res.streaming_liftoff_turns == 1
    t1 = res.turns[0]
    assert t1["streaming_liftoff_used"] is True
    assert t1["t_first_cmd_ms"] < t1["t_vlm_done_ms"] - 150.0, f"Robot did not lift off before final decode: {t1}"
    assert t1["streaming_decode_hidden_ms"] >= 150.0, f"Insufficient decode overlap: {t1}"
    # External evaluator verification strictly after run_episode returns
    env.poison_check_success = False
    assert env.check_success() is True
    print(
        f"[PASS] SSE Streaming Liftoff + Zero-Oracle: ttfa={t1['ttfa_ms']:.1f}ms, "
        f"vlm_wall={t1['vlm_wall_ms']:.1f}ms, decode_hidden={t1['streaming_decode_hidden_ms']:.1f}ms"
    )


@_async_test
async def test_streaming_watchdog_midstream_abort() -> None:
    env = MockLiberoEnv(step_sleep_s=0.002, fail_first_grasp=True, poison_check_success=True)
    perc = MockPerception()
    vlm = MockStreamingVLM(phase_interval_s=0.25, fail_abort_case=True)

    def hook(**kwargs: Any) -> None:
        if kwargs["turn"] == 2 and kwargs["step_i"] == 0:
            env.grasp_attempts = 1

    cfg = HarnessConfig(
        max_turns=3,
        enable_streaming_liftoff=True,
        enable_otg_servo=True,
        enable_midflight_hotswap=False,
        enable_watchdog=True,
    )
    res = await run_episode("abort stream on empty grasp", env, perc, vlm, config=cfg, step_hook=hook)
    assert res.watchdog_empty_grasp_count == 1
    assert res.stream_abort_count >= 1
    assert vlm.handles[0].abort_called is True, "stream_handle.abort() was not called on watchdog empty grasp!"
    assert res.turns[0]["stream_aborted"] is True
    assert res.agent_declared_success is True
    print(
        f"[PASS] Streaming Watchdog Mid-Stream Abort: abort_count={res.stream_abort_count}, "
        f"recovered_turns={res.total_turns}"
    )


@_async_test
async def test_midflight_otg_hotswap() -> None:
    env = MockLiberoEnv(step_sleep_s=0.005, fail_first_grasp=False, poison_check_success=True)
    env.tcp = np.array([0.42, 0.15, 0.25, 3.1416, 0.0, 0.0], dtype=np.float64)
    perc = MockPerception(shift_midflight=[0.0, -0.12, 0.0])
    vlm = MockStreamingVLM(phase_interval_s=0.04, fail_abort_case=False)

    cfg = HarnessConfig(
        max_turns=2,
        enable_streaming_liftoff=True,
        enable_otg_servo=True,
        enable_midflight_hotswap=True,
        hotswap_check_interval_ticks=3,
        hotswap_shift_threshold_m=0.025,
    )
    res = await run_episode("chase moving bowl", env, perc, vlm, config=cfg)
    assert res.total_midflight_hotswaps >= 1, f"Expected midflight hot-swap, got {res.to_dict()}"
    assert any(ev["event"] == "MIDFLIGHT_HOTSWAP" for ev in res.events)
    # Verify downstream grasp shifted to y ~ -0.12 in the SAME turn!
    min_grasp_y = min(p[1] for p in env.grasp_positions)
    assert min_grasp_y < -0.09, f"Expected downstream grasp shifted to y~-0.12, got {env.grasp_positions}"
    print(
        f"[PASS] Mid-Flight C2 OTG Hot-Swap: swaps={res.total_midflight_hotswaps}, "
        f"min_grasp_y={min_grasp_y:.3f}m, reaction_ms={res.turns[0]['midflight_reaction_ms']:.1f}ms"
    )


@_async_test
async def test_lookahead_overlap_and_hud() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp4_path = Path(tmp) / "test_hud.mp4"
        snap_dir = Path(tmp) / "snaps"
        env = MockLiberoEnv(step_sleep_s=0.015, fail_first_grasp=False, poison_check_success=True)
        perc = MockPerception()
        vlm = MockAsyncVLM(vlm_delay_s=0.35, script="lookahead")
        hud = HUDRecorder(output_mp4=mp4_path, fps=20, snapshot_dir=snap_dir)

        cfg = HarnessConfig(
            max_turns=6,
            enable_streaming_liftoff=False,
            enable_otg_servo=False,
            enable_midflight_hotswap=False,
            enable_lookahead=True,
            lookahead_min_steps=40,
            lookahead_min_dist_m=0.15,
            hud_stride=3,
            hud_hold_key_frames=4,
        )
        res = await run_episode(
            "pick up the black bowl and place it on the plate",
            env,
            perc,
            vlm,
            config=cfg,
            hud=hud,
        )
        assert res.env_success is None
        assert res.agent_declared_success is True
        assert res.lookahead_triggers >= 1
        assert res.lookahead_hits >= 1

        t2 = res.turns[1]
        assert t2["lookahead_used"] is True
        assert t2["lookahead_hidden_ms"] >= 100.0, f"Overlap too small: {t2}"
        assert t2["visible_pause_ms"] < t2["vlm_wall_ms"] - 80.0, f"Visible pause not reduced: {t2}"

        assert res.hud_info is not None
        assert res.hud_info["frame_count"] > 15
        assert res.hud_info["file_bytes"] > 10000
        env.poison_check_success = False
        assert env.check_success() is True
        print(
            f"[PASS] Lookahead overlap + HUD: hidden={t2['lookahead_hidden_ms']:.1f}ms, "
            f"vlm={t2['vlm_wall_ms']:.1f}ms, visible_pause={t2['visible_pause_ms']:.1f}ms, "
            f"mp4={res.hud_info['file_bytes']}B ({res.hud_info['frame_count']} frames, backend={res.hud_info['backend']})"
        )


@_async_test
async def test_watchdog_preview_escalation_and_deferred_belief() -> None:
    env = MockLiberoEnv(step_sleep_s=0.001, fail_first_grasp=True, poison_check_success=True)
    perc = MockPerception()
    vlm = MockAsyncVLM(vlm_delay_s=0.02, script="watchdog_escalation")

    def hook(**kwargs: Any) -> None:
        if kwargs["turn"] == 3 and kwargs["step_i"] == 0:
            env.grasp_attempts = 1
            env.gripper_width_m = 0.080

    cfg = HarnessConfig(
        max_turns=6,
        enable_preview=True,
        enable_watchdog=True,
        enable_escalation=True,
        enable_lookahead=False,
        enable_streaming_liftoff=False,
        enable_otg_servo=False,
    )
    res = await run_episode(
        "pick up the black bowl and place it on the plate",
        env,
        perc,
        vlm,
        config=cfg,
        step_hook=hook,
    )
    assert res.preview_rejections == 1
    assert res.watchdog_empty_grasp_count == 1
    assert res.turns[1]["aborted_phase"] == "grasp"
    assert vlm.calls[2]["effort"] == "medium"
    assert "SHOULD NOT COMMIT" not in vlm.calls[1]["belief"], "Rejected preview overwrote belief!"
    assert "SHOULD NOT COMMIT" not in vlm.calls[2]["belief"], "Failed grasp overwrote belief!"
    assert res.high_tier_turns == 1
    assert res.agent_declared_success is True
    env.poison_check_success = False
    assert env.check_success() is True
    print(
        f"[PASS] Preview + Watchdog + Escalation + Deferred Belief: preview_rej={res.preview_rejections}, "
        f"empty_grasp={res.watchdog_empty_grasp_count}, high_turns={res.high_tier_turns}"
    )


@_async_test
async def test_c13_ablation_no_som_leak_without_wrist() -> None:
    env = MockLiberoEnv(step_sleep_s=0.0, fail_first_grasp=False, poison_check_success=True)
    perc = MockPerception()
    vlm = MockAsyncVLM(vlm_delay_s=0.01, script="lookahead")

    cfg = HarnessConfig(
        max_turns=1,
        enable_preview=False,
        enable_watchdog=False,
        enable_escalation=False,
        enable_lookahead=False,
        enable_active_3d=False,
        enable_streaming_liftoff=False,
        enable_otg_servo=False,
        max_phases_per_turn=1,
    )
    res = await run_episode("ablation test", env, perc, vlm, config=cfg)
    assert perc.calls == 0, f"extract_3d_and_som must NOT be called when enable_active_3d=False, got {perc.calls}"
    assert res.turns[0]["num_phases_planned"] == 1
    assert res.lookahead_triggers == 0
    assert vlm.calls[0]["scene_len"] == 0
    # Turn 1 omits wrist -> MUST still send raw JPEG third_person (NOT annotated_imgs!)
    assert vlm.calls[0]["image_keys"] == ["third_person"], f"Unexpected image keys: {vlm.calls[0]['image_keys']}"
    print("[PASS] C13 Ablation hygiene (0 perception calls, raw third_person JPEG without wrist, 0 SoM leak)!")


@_async_test
async def test_otg_safety_latch_resets_on_recovery_turn() -> None:
    """Verify latched OTG E-stop aborts Turn 1 and cleanly resets when Turn 2 recovery plan is admitted."""
    env = MockLiberoEnv(step_sleep_s=0.002, fail_first_grasp=False, poison_check_success=True, force_spike_on_step=3)
    perc = MockPerception()
    vlm = MockStreamingVLM(phase_interval_s=0.02, fail_abort_case=False)

    cfg = HarnessConfig(
        max_turns=3,
        enable_streaming_liftoff=True,
        enable_otg_servo=True,
        enable_midflight_hotswap=False,
        enable_watchdog=True,
    )
    res = await run_episode("recover from otg overload latch", env, perc, vlm, config=cfg)
    assert res.watchdog_collision_count == 1, f"Expected exactly 1 collision abort, got {res.watchdog_collision_count}"
    assert res.turns[0]["receipt_status"] == "EARLY_STOP_COLLISION"
    assert res.turns[1]["receipt_status"] == "OK", f"Turn 2 did not reset OTG safety latch: {res.turns[1]}"
    assert res.agent_declared_success is True
    env.poison_check_success = False
    assert env.check_success() is True
    print(
        f"[PASS] OTG Safety Latch Reset on Recovery Turn: collisions={res.watchdog_collision_count}, "
        f"turns={res.total_turns}, t2_status={res.turns[1]['receipt_status']}"
    )


@_async_test
async def test_unrecoverable_finish_status() -> None:
    """Verify finish_task(status='unrecoverable') terminates cleanly without PARSE_ERROR."""
    env = MockLiberoEnv(step_sleep_s=0.0, poison_check_success=True)
    perc = MockPerception()

    class _UnrecVLM:
        async def call_with_cache(self, **kwargs: Any) -> MockPlan:
            return MockPlan(
                tool="finish_task",
                args={"status": "unrecoverable", "reason": "Target fell off workspace."},
                effort="low",
                latency_ms=10.0,
            )

    cfg = HarnessConfig(max_turns=3, enable_streaming_liftoff=False, enable_otg_servo=False)
    res = await run_episode("unrecoverable test", env, perc, _UnrecVLM(), config=cfg)
    assert res.finish_status == "unrecoverable"
    assert res.agent_declared_success is False
    assert res.total_turns == 1
    assert res.turns[0]["receipt_status"] == "FINISH_TASK"
    print("[PASS] finish_task(status='unrecoverable') cleanly accepted!")


@_async_test
async def test_cat_c14_phase0_reject_ttfa_none_and_midtransit_drop_and_query_cap() -> None:
    """Verify Cat-C14 (ttfa_ms=None on Phase 0 reject), mid-transit slip watchdog, and query_3d_point cap."""
    # 1. Phase 0 preview rejection -> ttfa_ms MUST be None and stream aborted!
    env1 = MockLiberoEnv(step_sleep_s=0.0, poison_check_success=True)
    perc1 = MockPerception()

    class _BadPhase0StreamVLM:
        def __init__(self) -> None:
            self.handles: List[MockStreamingHandle] = []

        def stream_phases(self, **kwargs: Any) -> MockStreamingHandle:
            loop = asyncio.get_running_loop()
            q: asyncio.Queue[Any] = asyncio.Queue()
            fut: asyncio.Future[MockPlan] = loop.create_future()
            cev = threading.Event()
            h = MockStreamingHandle(phase_queue=q, final_plan=fut, cancel_event=cev)
            self.handles.append(h)

            async def _prod() -> None:
                t0 = time.perf_counter()
                await asyncio.sleep(0.02)
                if len(self.handles) == 1:
                    bad_ph = {"name": "descend", "tcp_pose": [0.2, 0.0, 0.001, 3.1416, 0, 0], "gripper": 1.0, "speed": "precise"}
                    await q.put(MockStreamedEvent(index=0, phase=bad_ph, arrival_ms=20.0))
                    await asyncio.sleep(0.05)
                    await q.put(None)
                    h.decode_done_monotonic = time.perf_counter()
                    fut.set_result(MockPlan(tool="execute_trajectory", args={"phases": [bad_ph]}, latency_ms=(h.decode_done_monotonic - t0) * 1000.0, aborted=cev.is_set()))
                else:
                    await q.put(None)
                    h.decode_done_monotonic = time.perf_counter()
                    fut.set_result(MockPlan(tool="finish_task", args={"status": "failure", "reason": "done"}, latency_ms=20.0))

            asyncio.create_task(_prod())
            return h

    vlm1 = _BadPhase0StreamVLM()
    res1 = await run_episode(
        "reject phase0",
        env1,
        perc1,
        vlm1,
        config=HarnessConfig(max_turns=3, enable_streaming_liftoff=True, enable_otg_servo=True),
    )
    assert res1.turns[0]["receipt_status"] == "PREVIEW_REJECTED"
    assert res1.turns[0]["ttfa_ms"] is None, f"Expected ttfa_ms=None on rejected Phase 0, got {res1.turns[0]}"
    assert res1.turns[0]["t_first_cmd_ms"] is None
    assert res1.turns[0]["streaming_decode_hidden_ms"] == 0.0
    assert vlm1.handles[0].abort_called is True

    # 2. Pure-proprioceptive mid-transit drop during move (even with expect_holding omitted!)
    env2 = MockLiberoEnv(step_sleep_s=0.001, fail_first_grasp=False, poison_check_success=True)
    perc2 = MockPerception()

    class _DropDuringMoveVLM:
        async def call_with_cache(self, **kwargs: Any) -> MockPlan:
            if kwargs["receipt"].get("status") == "EARLY_STOP_OBJECT_DROPPED":
                return MockPlan(tool="finish_task", args={"status": "failure", "reason": "detected drop"})
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "phases": [
                        {"name": "grasp", "tcp_pose": [0.22, 0.0, 0.06, 3.1416, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                        # Deliberately omit expect_holding on move to verify pure proprioceptive holding_state!
                        {"name": "move", "tcp_pose": [0.35, 0.10, 0.25, 3.1416, 0, 0], "gripper": 0.0, "speed": "normal"},
                    ],
                    "end_after_macro": True,
                },
                latency_ms=10.0,
            )

    def _drop_hook(**kwargs: Any) -> None:
        if kwargs["phase"].get("name") == "move" and kwargs["step_i"] >= 2:
            env2.fail_first_grasp = True
            env2.grasp_attempts = 0  # causes gripper width to collapse to 0.0012m!

    res2 = await run_episode(
        "midtransit drop",
        env2,
        perc2,
        _DropDuringMoveVLM(),
        config=HarnessConfig(max_turns=3, enable_streaming_liftoff=False, enable_otg_servo=True, enable_watchdog=True),
        step_hook=_drop_hook,
    )
    assert res2.turns[0]["receipt_status"] == "EARLY_STOP_OBJECT_DROPPED", f"Expected drop abort, got {res2.turns[0]}"
    assert res2.agent_declared_success is False, "end_after_macro must NOT terminate cleanly after mid-transit drop!"

    # 3. Query loop cap + queried_points accumulation
    env3 = MockLiberoEnv(step_sleep_s=0.0, poison_check_success=True)
    perc3 = MockPerception()
    seen_tool_names: List[List[str]] = []
    seen_qpts_lens: List[int] = []

    class _QueryLoopVLM:
        async def call_with_cache(self, **kwargs: Any) -> MockPlan:
            tlist = [t["name"] for t in (kwargs.get("tools") or [])]
            seen_tool_names.append(tlist)
            seen_qpts_lens.append(len(kwargs["receipt"].get("queried_points") or []))
            if "query_3d_point" in tlist:
                return MockPlan(tool="query_3d_point", args={"camera_id": "third_person", "u": 100, "v": 100})
            return MockPlan(tool="finish_task", args={"status": "success", "reason": "acted after cap"})

    sample_tools = [{"name": "execute_trajectory"}, {"name": "query_3d_point"}, {"name": "finish_task"}]
    res3 = await run_episode(
        "query cap",
        env3,
        perc3,
        _QueryLoopVLM(),
        tools=sample_tools,
        config=HarnessConfig(max_turns=6, enable_streaming_liftoff=False, enable_otg_servo=False),
    )
    assert seen_qpts_lens == [0, 1, 2, 3], f"Expected accumulated queried_points, got {seen_qpts_lens}"
    assert "query_3d_point" not in seen_tool_names[3], f"Expected query_3d_point omitted on turn 4, got {seen_tool_names}"
    assert res3.total_turns == 4

    # 4. B1: Un-converged gripper timeout MUST return EARLY_STOP_TIMEOUT (NOT silent completion!)
    env4 = MockLiberoEnv(step_sleep_s=0.0, poison_check_success=True)
    perc4 = MockPerception()
    osc_step = [0]

    def _osc_hook(**kwargs: Any) -> None:
        # Continuously oscillate gripper width (>12mm/s) so gripper never stalls/converges!
        osc_step[0] += 1
        env4.gripper_width_m = 0.030 if (osc_step[0] % 2 == 0) else 0.050

    orig_step = env4.step_controller

    def _osc_step(target: List[float], gripper: float) -> MockStepState:
        st = orig_step(target, gripper)
        osc_step[0] += 1
        env4.gripper_width_m = 0.030 if (osc_step[0] % 2 == 0) else 0.050
        st.gripper_width_m = env4.gripper_width_m
        return st

    env4.step_controller = _osc_step  # type: ignore[method-assign]

    class _GripTimeoutVLM:
        async def call_with_cache(self, **kwargs: Any) -> MockPlan:
            if kwargs["receipt"].get("status") == "EARLY_STOP_TIMEOUT":
                return MockPlan(tool="finish_task", args={"status": "failure", "reason": "timeout caught"})
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "phases": [{"name": "grasp", "tcp_pose": [0.20, 0.0, 0.25, 3.1416, 0, 0], "gripper": 0.0, "speed": "precise"}],
                    "end_after_macro": True,
                },
            )

    res4 = await run_episode(
        "gripper timeout",
        env4,
        perc4,
        _GripTimeoutVLM(),
        config=HarnessConfig(
            max_turns=3,
            enable_streaming_liftoff=False,
            enable_otg_servo=True,
            enable_watchdog=True,
            gripper_timeout_s=0.35,
            gripper_min_settle_s=0.15,
        ),
    )
    assert res4.turns[0]["receipt_status"] == "EARLY_STOP_TIMEOUT", f"Expected EARLY_STOP_TIMEOUT, got {res4.turns[0]}"
    assert res4.agent_declared_success is False

    # 5. Pure RGB-D Visual State-Diff Receipt (_compute_scene_deltas)
    prev_s = [
        {"id": 1, "label": "drawer_handle", "color": "gray", "center": [0.69, -0.15, 0.12]},
        {"id": 2, "label": "plate", "color": "white", "center": [0.65, 0.15, 0.02]},
    ]
    cur_s = [
        {"id": 1, "label": "drawer_handle", "color": "gray", "center": [0.69, -0.05, 0.12]},
        {"id": 2, "label": "plate", "color": "white", "center": [0.652, 0.151, 0.02]},
    ]
    deltas = _compute_scene_deltas(prev_s, cur_s)
    assert len(deltas) == 1 and deltas[0]["label"] == "drawer_handle" and abs(deltas[0]["moved_m"] - 0.10) < 0.005, deltas

    # 6. v4.7 Zero-Force Kinematic Stall (!= Collision) & Compliant Mechanical End-Stop Arrival
    env5 = MockLiberoEnv(step_sleep_s=0.0, poison_check_success=True)
    perc5 = MockPerception()

    def _stall_step(target: List[float], gripper: float) -> MockStepState:
        # Hold TCP stationary 0.070m short of target with 0.2N force (zero contact!)
        env5.tcp = np.asarray([0.40, 0.0, 0.25, 3.1416, 0.0, 0.0], dtype=np.float64)
        return MockStepState(
            pos_error=0.040,
            force_exceeded=False,
            max_contact_force_n=0.2,
            gripper_width_m=0.08,
            tcp_pose=env5.tcp.tolist(),
        )

    env5.step_controller = _stall_step  # type: ignore[method-assign]

    class _ZeroForceVLM:
        async def call_with_cache(self, **kwargs: Any) -> MockPlan:
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "phases": [{"name": "lift", "tcp_pose": [0.40, 0.0, 0.320, 3.1416, 0, 0], "gripper": 1.0, "speed": "normal"}],
                    "end_after_macro": True,
                },
            )

    res5 = await run_episode(
        "zero-force kinematic settle",
        env5,
        perc5,
        _ZeroForceVLM(),
        config=HarnessConfig(max_turns=2, enable_streaming_liftoff=False, enable_otg_servo=True, enable_watchdog=True),
    )
    # #790 B3: Zero-force kinematic stall beyond pos_tol returns EARLY_STOP_KINEMATIC_LIMIT (never OK, never COLLISION!)
    assert res5.turns[0]["receipt_status"] == "EARLY_STOP_KINEMATIC_LIMIT" and res5.watchdog_collision_count == 0, res5.turns[0]

    # Far zero-force stall (>0.08m, force=0.2N) -> EARLY_STOP_KINEMATIC_LIMIT (NEVER EARLY_STOP_COLLISION!)
    class _ZeroForceFarVLM:
        async def call_with_cache(self, **kwargs: Any) -> MockPlan:
            if kwargs["receipt"].get("status") == "EARLY_STOP_KINEMATIC_LIMIT":
                return MockPlan(tool="finish_task", args={"status": "failure", "reason": "kinematic limit caught"})
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "phases": [{"name": "lift", "tcp_pose": [0.40, 0.0, 0.380, 3.1416, 0, 0], "gripper": 1.0, "speed": "normal"}],
                    "end_after_macro": True,
                },
            )

    res5b = await run_episode(
        "zero-force kinematic limit",
        env5,
        perc5,
        _ZeroForceFarVLM(),
        config=HarnessConfig(max_turns=2, enable_streaming_liftoff=False, enable_otg_servo=True, enable_watchdog=True),
    )
    assert res5b.turns[0]["receipt_status"] == "EARLY_STOP_KINEMATIC_LIMIT" and res5b.watchdog_collision_count == 0, res5b.turns[0]

    # Compliant mechanical stop on guarded push (force=35N, stationary 0.35s within 0.06m -> OK + mechanical_stop=True!)
    env6 = MockLiberoEnv(step_sleep_s=0.0, poison_check_success=True)
    perc6 = MockPerception()

    def _mech_step(target: List[float], gripper: float) -> MockStepState:
        env6.tcp = np.asarray([0.66, 0.15, 0.065, 3.1416, 0.0, -1.57], dtype=np.float64)
        return MockStepState(
            pos_error=0.030,
            force_exceeded=False,
            max_contact_force_n=25.0,
            gripper_width_m=0.080,
            tcp_pose=env6.tcp.tolist(),
        )

    env6.step_controller = _mech_step  # type: ignore[method-assign]
    seen_mech_flag = [False]

    class _MechStopVLM:
        async def call_with_cache(self, **kwargs: Any) -> MockPlan:
            if kwargs["receipt"].get("mechanical_stop"):
                seen_mech_flag[0] = True
                return MockPlan(tool="finish_task", args={"status": "success", "reason": "seated at mechanical stop"})
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "phases": [{"name": "push", "tcp_pose": [0.66, 0.18, 0.065, 3.1416, 0, -1.57], "gripper": 1.0, "speed": "precise"}],
                    "end_after_macro": False,
                },
            )

    res6 = await run_episode(
        "mechanical end-stop push",
        env6,
        perc6,
        _MechStopVLM(),
        config=HarnessConfig(max_turns=3, enable_streaming_liftoff=False, enable_otg_servo=True, enable_watchdog=True),
    )
    assert res6.turns[0]["receipt_status"] == "OK" and seen_mech_flag[0] and res6.watchdog_collision_count == 0
    print("[PASS] Cat-C14 + Mid-Transit Drop + Query Cap + B1 Timeout + RGB-D State-Diff + v4.7 Zero-Force/Mech-Stop verified!")


def main() -> None:
    test_sse_streaming_liftoff_and_zero_oracle()
    test_streaming_watchdog_midstream_abort()
    test_otg_safety_latch_resets_on_recovery_turn()
    test_midflight_otg_hotswap()
    test_lookahead_overlap_and_hud()
    test_watchdog_preview_escalation_and_deferred_belief()
    test_c13_ablation_no_som_leak_without_wrist()
    test_unrecoverable_finish_status()
    test_cat_c14_phase0_reject_ttfa_none_and_midtransit_drop_and_query_cap()
    print("ALL V4 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()


class _ClockClient:
    http_protocol = "h2"

    def __init__(self, *, hold_stream=False, grasp=False):
        self.hold_stream = hold_stream
        self.grasp = grasp
        self.calls = []
        self.handles = []
        self.abort_count = 0
        self.target_b = [0.16, 0.17, 0.25, 3.1416, 0., 0.]

    def abort_active_streams(self):
        self.abort_count += 1

    def plan_stream(self, **kwargs):
        self.calls.append(kwargs)
        first = len(self.calls) == 1
        assert len(self.calls) <= 2
        queue = asyncio.Queue()
        future = asyncio.get_running_loop().create_future()
        handle = MockStreamingHandle(phase_queue=queue, final_plan=future, cancel_event=threading.Event())
        self.handles.append(handle)
        pose = [0.45, 0., 0.25, 3.1416, 0., 0.] if first else self.target_b
        if first and self.grasp:
            pose = kwargs["robot_tcp"]
        phase = dict(name=("grasp" if self.grasp else "approach") if first else "move", tcp_pose=pose,
                     gripper=0. if first and self.grasp else 1., speed="fast", anchor_id="A" if first else "B")
        queue.put_nowait(MockStreamedEvent(0, phase, 0.))
        if not first or not self.hold_stream:
            queue.put_nowait(None)
            handle.decode_done_monotonic = time.perf_counter()
            future.set_result(MockPlan("execute_trajectory", dict(phases=[phase], end_after_macro=not first)))
        return handle


@_async_test
async def test_async_3clock_continuous_replenish_and_zero_oracle() -> None:
    import json
    from unittest.mock import Mock

    class Tracker(MockPerception):
        def track_anchor_roi(self, obs, anchor, **kwargs):
            assert "agentview_rgb" in obs
            if not getattr(self, "_shifted", False):
                self._shifted = True
                x, y, z = anchor.anchor_xyz
                return dict(found=True, center=(x, y + 0.015, z), shift_m=0.015)
            return dict(found=True, center=anchor.anchor_xyz, shift_m=0.)

    env = MockLiberoEnv(step_sleep_s=0.008)
    env.tcp[0] = 0.16  # Start outside the calibrated base exclusion radius.
    env.check_success = Mock(side_effect=AssertionError("Oracle access"))
    client = _ClockClient()
    cfg = HarnessConfig(enable_async_3clock=True, async_enable_medium_roi=True, async_medium_hz=20.0, async_slow_min_horizon_s=0.55, async_max_vlm_calls=2)
    result = await run_episode("continue", env, Tracker(), client, config=cfg)
    env.check_success.assert_not_called()
    assert result.async_3clock_mode and result.agent_declared_success
    assert result.fast_hz_avg > 0 and result.medium_hz_avg > 0
    assert result.roi_anchor_updates >= 1
    assert result.queue_revisions >= 2 and result.slow_calls == 2 and result.lookahead_hits == 1
    assert result.inter_turn_pause_ms_total < 10
    assert client.calls[1]["cruise_mode"] and client.calls[1]["in_flight_cruise"]
    assert 0 < client.calls[1]["queue_horizon_s"] < cfg.async_slow_min_horizon_s
    assert 0 < client.calls[1]["robot_tcp"][0] < 0.45
    assert client.calls[1]["max_tokens_override"] == cfg.async_cruise_max_tokens
    assert result.turns[0]["t_first_cmd_ms"] < result.turns[1]["t_vlm_req_ms"]
    assert result.turns[0]["streaming_decode_hidden_ms"] == 0
    assert json.loads(json.dumps(result.to_dict()))["vlm_http_protocol"] == "h2"
    assert np.linalg.norm(env.tcp[:3] - client.target_b[:3]) <= 0.015


@_async_test
async def test_async_3clock_midflight_intent_override_instant_abort() -> None:
    from harness_loop import run_episode_async_3clock

    class Frames:
        def __init__(self):
            self.states = []

        def add_frame(self, left, right, state, **kwargs):
            self.states.append(state)

    frames = Frames()
    client = _ClockClient(hold_stream=True)
    env = MockLiberoEnv(step_sleep_s=0.)
    env.tcp[0] = 0.16  # Start outside the calibrated base exclusion radius.
    perc = MockPerception()

    def redirect(info):
        if info["active_instruction"] == "A" and info["tcp_pose"][0] > 0.22:
            assert info["stream_active"] and info["v_tcp_mps"] > 0
            return "B"

    result = await run_episode_async_3clock(
        env, perc, client, "A", HarnessConfig(enable_active_3d=False, close_hud=False,
                                             async_max_vlm_calls=2), frames,
        intent_override_callback=redirect)
    assert client.handles[0].abort_called and client.abort_count == 1
    assert result.intent_overrides == 1 and result.queue_revisions >= 2
    assert len(result.stream_abort_ms_list) == 1 and 0 <= result.stream_abort_ms_list[0] < 5
    assert result.min_turn_speed_mps > 0
    assert client.calls[1]["user_intent_override"] == "B" and client.calls[1]["tcp_velocity_mps"] > 0
    assert client.calls[1]["cruise_mode"] and client.calls[1]["task_instruction"] == "B"
    assert perc.calls == 0 and list(client.calls[0]["images"]) == ["third_person"]
    assert client.calls[0]["images"]["third_person"].startswith(b"\xff\xd8")
    assert any(s.async_3clock_mode and s.ghost_arc_3d and s.ghost_target_3d[0] == 0.45
               and s.active_anchor_id == "B" and s.v_tcp_mps > 0 for s in frames.states)
    assert result.finish_status == "end_after_macro"
    assert np.linalg.norm(env.tcp[:3] - client.target_b[:3]) <= 0.015


@_async_test
async def test_async_3clock_commit_guard_freezes_active_grasp() -> None:
    from async_clocks import IntentOverrideChannel

    channel = IntentOverrideChannel()
    client = _ClockClient(hold_stream=True, grasp=True)
    env = MockLiberoEnv(step_sleep_s=0.008)
    env.tcp[0] = 0.16  # Start outside the calibrated base exclusion radius.
    cfg = HarnessConfig(enable_async_3clock=True, async_commit_guard_s=0.10,
                        gripper_min_settle_s=0.35, async_max_vlm_calls=2)

    def redirect(info):
        if info["commit_guard_active"] and not channel.override_count and info["sim_step"]:
            assert info["active_phase"] == "grasp"
            channel.inject_override("B")

    result = await run_episode("A", env, MockPerception(), client, config=cfg,
                               intent_override_channel=channel, intent_override_callback=redirect)
    assert result.commit_guard_activations >= 1 and result.intent_overrides == 1
    assert any(e["event"] == "COMMIT_DEFERRED" for e in result.events)
    assert result.turns[0]["completed_phases"] == ["grasp"]
    assert result.turns[1]["t_first_phase_ms"] < result.turns[0]["t_turn_end_ms"]
    assert result.turns[1]["t_first_cmd_ms"] >= result.turns[0]["t_turn_end_ms"]
    n_settle = int(cfg.gripper_min_settle_s * env.control_freq)
    assert len(env.grasp_positions) >= n_settle
    assert np.allclose(env.grasp_positions[:n_settle], [0.16, 0., 0.25])
    assert result.agent_declared_success and np.linalg.norm(env.tcp[:3] - client.target_b[:3]) <= 0.015


@pytest.fixture
def motion_env():
    env = MockLiberoEnv(step_sleep_s=0.)
    env.tcp[0] = 0.40
    return env


@pytest.mark.parametrize("three_clock", [False, True])
@pytest.mark.parametrize("name, force, remaining, finish_key", [
    ("lift", 0.2, 0.020, "end_after_macro"),
    ("push", 40., 0.030, "end_after_macro"),
])
@_async_test
async def test_short_settle_requires_visual_confirmation(motion_env, three_clock, name, force, remaining, finish_key) -> None:
    env = motion_env
    env.step_controller = lambda target, gripper: MockStepState(
        tcp_pose=env.tcp.tolist(), max_contact_force_n=force)
    calls = []

    class Client:
        def stream_phases(self, **kwargs):
            calls.append(kwargs)
            queue = asyncio.Queue()
            future = asyncio.get_running_loop().create_future()
            if len(calls) == 1:
                # Stop short on phase 0; suffix phase 1 must NOT silently run or trust end_after_macro.
                phases = [dict(name=name, tcp_pose=[0.40, 0., z, 3.1416, 0., 0.],
                               gripper=1., speed="normal") for z in (0.25 + remaining, 0.25)]
                for i, phase in enumerate(phases):
                    queue.put_nowait(MockStreamedEvent(i, phase, 0.))
                future.set_result(MockPlan("execute_trajectory", {"phases": phases, finish_key: True}))
            else:
                future.set_result(MockPlan("finish_task", dict(status="success", reason="Visually confirmed")))
            queue.put_nowait(None)
            return MockStreamingHandle(phase_queue=queue, final_plan=future, cancel_event=threading.Event())

    cfg = HarnessConfig(enable_async_3clock=three_clock, max_turns=2, async_max_vlm_calls=2)
    result = await run_episode("verify motion", env, MockPerception(), Client(), config=cfg)
    assert result.finish_status == "success" and len(calls) == 2
    assert calls[1]["images"]
    if name == "lift":
        # Zero-contact free-space stall fails closed with EARLY_STOP_KINEMATIC_LIMIT (no fake OK settle).
        assert calls[1]["receipt"]["status"] == "EARLY_STOP_KINEMATIC_LIMIT"
        assert calls[1]["receipt"]["completed_phases"] == []
    else:
        # Compliant mechanical-stop short settle invalidates suffix and demands fresh visual confirmation.
        assert calls[1]["receipt"].get("had_short_stop_settle") is True
        assert calls[1]["receipt"]["completed_phases"] == [name]


@pytest.mark.parametrize("z, rejected", [(0.0069, True), (0.007, False), (0.014, False)])
@_async_test
async def test_floor_before_preview_and_binding(motion_env, z, rejected):
    from harness_loop import _ThreeClockEpisode

    cfg = HarnessConfig(max_turns=1)
    phase = dict(name="descend", tcp_pose=[0.4, 0., z, 3.1416, 0., 0.], anchor_id="A")

    class Client:
        async def plan(self, **kwargs):
            return MockPlan("execute_trajectory", dict(phases=[phase], end_after_macro=True))

    episode = _ThreeClockEpisode(motion_env, MockPerception(), Client(), "lower", cfg, None, None)
    episode.launch()
    await episode.active.task
    episode.drain()
    if rejected:
        assert episode.receipt["status"] == "PREVIEW_REJECTED"
        assert episode.ctrl.active_phase is None
    else:
        assert phase["tcp_pose"][2] == episode.ctrl.target_tcp[2] == episode.floor
        # #669 B2: Pre-contact descend phase binds to explicit anchor_id (frozen on commit_guard_active)
        assert episode.ctrl.active_phase.anchor_binding is not None


@_async_test
async def test_query_budget_and_active_commit(motion_env):
    from prompts import build_tools

    calls = []

    class Client:
        async def plan(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 4:
                phase = dict(name="grasp", tcp_pose=kwargs["robot_tcp"], gripper=0.)
                return MockPlan("execute_trajectory", dict(phases=[phase]))
            return MockPlan("query_3d_point", dict(u=4, v=5))

    cfg = HarnessConfig(enable_async_3clock=True, max_turns=5, async_max_vlm_calls=5,
                        async_slow_min_horizon_s=2.)
    result = await run_episode("pick", motion_env, MockPerception(), Client(), config=cfg,
                               tools=build_tools())
    assert result.finish_status == "max_vlm_calls" and len(calls) == 9
    assert ["query_3d_point" in {t["function"]["name"] for t in c["tools"]} for c in calls[:5]] == [
        True, True, True, False, True]
    assert not calls[4]["cruise_mode"]
    assert calls[4]["receipt"]["completed_phases"] == ["grasp"]
    assert calls[-1]["receipt"]["status"] == "QUERY_LIMIT_REACHED"


@pytest.mark.parametrize("finish_key", ["end_after_macro"])
@_async_test
async def test_clean_final_move_never_replenishes(motion_env, finish_key):
    class Client:
        async def plan(self, **kwargs):
            phase = dict(name="move", tcp_pose=[0.5, 0., 0.25, 3.1416, 0., 0.])
            return MockPlan("execute_trajectory", {"phases": [phase], finish_key: True})

    cfg = HarnessConfig(enable_async_3clock=True, async_slow_min_horizon_s=2.)
    result = await run_episode("move", motion_env, MockPerception(), Client(), config=cfg)
    assert result.finish_status == "end_after_macro" and result.slow_calls == 1
    assert result.lookahead_triggers == 0


@_async_test
async def test_cancelled_prefetch_averages():
    from harness_loop import TurnTelemetry, _turn_stats

    completed = TurnTelemetry(1, vlm_wall_ms=80., prompt_tokens=100, cached_tokens=75)
    cancelled = TurnTelemetry(2, vlm_wall_ms=5., lookahead_triggered=True, lookahead_cancelled=True)
    stats = _turn_stats([completed, cancelled], 0)
    assert stats["avg_vlm_wall_ms"] == 80.
    assert stats["prompt_cache_hit_ratio"] == 0.75


@_async_test
async def test_compliant_descent_and_release(motion_env):
    motion_env.gripper_width_m = 0.002

    def _compliant_step(target, grip):
        clamped = list(target)
        hit = float(target[2]) < 0.22
        if hit:
            clamped[2] = 0.22
        motion_env.tcp = np.asarray(clamped, dtype=np.float64)
        return MockStepState(
            tcp_pose=clamped,
            gripper_width_m=0.08 if grip else 0.002,
            max_contact_force_n=(8.0 if hit else 0.5),
        )

    motion_env.step_controller = _compliant_step

    turn_idx = [0]

    class Client:
        async def plan(self, **kwargs):
            turn_idx[0] += 1
            if turn_idx[0] == 1:
                phases = [
                    dict(name="descend", tcp_pose=[0.4, 0., 0.19, 3.1416, 0., 0.], gripper=0.),
                    dict(name="release", tcp_pose=[0.4, 0., 0.25, 3.1416, 0., 0.], gripper=1.),
                    dict(name="lift", tcp_pose=[0.4, 0., 0.30, 3.1416, 0., 0.], gripper=1.),
                ]
                return MockPlan("execute_trajectory", dict(phases=phases, end_after_macro=True))
            # After compliant touchdown short-stop purges stale suffix, visual confirmation releases + lifts.
            assert kwargs["receipt"].get("had_short_stop_settle") is True
            phases = [
                dict(name="release", tcp_pose=[0.4, 0., 0.22, 3.1416, 0., 0.], gripper=1.),
                dict(name="lift", tcp_pose=[0.4, 0., 0.30, 3.1416, 0., 0.], gripper=1.),
            ]
            return MockPlan("execute_trajectory", dict(phases=phases, end_after_macro=True))

    cfg = HarnessConfig(enable_async_3clock=True, max_turns=2)
    result = await run_episode("lower and release", motion_env, MockPerception(), Client(), config=cfg)
    assert result.turns[0]["completed_phases"] == ["descend"]
    assert result.turns[1]["completed_phases"] == ["release", "lift"]
    assert result.commit_guard_activations == 1
    assert result.sim_motion_s >= cfg.touchdown_confirm_s + cfg.gripper_min_settle_s

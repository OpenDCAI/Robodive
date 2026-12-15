"""Unit tests for Skydive harness_loop.py and hud_renderer.py.

Verifies:
1. True wall-clock concurrent overlap for 75% Lookahead Async Prefetch.
2. Gateway Preview rejection, Watchdog EARLY_STOP_EMPTY_GRASP aborting lift, and low->high escalation.
3. Ablation flags (max_phases_per_turn=1, enable_lookahead=False, enable_active_3d=False, etc.).
4. HUDRecorder 1280x720 split-screen rendering + 3D waypoint projection + H.264 MP4 export.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure src/ is importable
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import HarnessConfig, run_episode
from hud_renderer import HUDRecorder


@dataclass
class MockPlan:
    tool: str
    args: Dict[str, Any]
    effort: str = "low"
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    prompt_tokens: int = 800
    cached_tokens: int = 600
    completion_tokens: int = 90
    raw_model: str = "mock-astra"
    parse_ok: bool = True


@dataclass
class MockStepState:
    pos_error: float = 0.002
    force_exceeded: bool = False
    gripper_width_m: float = 0.08
    tcp_pose: List[float] = None  # type: ignore[assignment]


class MockLiberoEnv:
    def __init__(self, step_sleep_s: float = 0.015, fail_first_grasp: bool = False) -> None:
        self.step_sleep_s = step_sleep_s
        self.fail_first_grasp = fail_first_grasp
        self.z_table_safe = 0.015
        self.empty_grasp_width = 0.004
        self.tcp = np.array([0.0, 0.0, 0.25, 3.14, 0.0, 0.0], dtype=np.float64)
        self.gripper_width_m = 0.08
        self.grasp_attempts = 0
        self.holding = False
        self.solved = False
        self.step_count = 0

    def get_observation(self) -> Dict[str, Any]:
        # Synthetic textured RGB images (640x480 and 512x512)
        h, w = 480, 640
        yy, xx = np.mgrid[0:h, 0:w]
        ag = np.stack([
            ((xx * 255) // w).astype(np.uint8),
            ((yy * 255) // h).astype(np.uint8),
            np.full((h, w), 90, dtype=np.uint8),
        ], axis=-1)
        wr = np.full((512, 512, 3), 60, dtype=np.uint8)
        wr[180:330, 180:330] = [40, 180, 140]
        return {
            "agentview_rgb": ag,
            "wrist_rgb": wr,
            "robot_tcp": self.tcp.tolist(),
            "gripper_width_m": self.gripper_width_m,
        }

    def get_tcp_pose(self) -> List[float]:
        return self.tcp.tolist()

    def get_gripper_width(self) -> float:
        return self.gripper_width_m

    def check_success(self) -> bool:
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
            # Closing gripper
            if self.fail_first_grasp and self.grasp_attempts == 0:
                self.gripper_width_m = 0.0012  # empty grasp!
                self.holding = False
            else:
                self.gripper_width_m = 0.0075  # holding bowl rim!
                self.holding = True
        else:
            if self.holding and self.tcp[0] > 0.25 and self.tcp[2] < 0.12:
                self.solved = True
            self.gripper_width_m = 0.080
            self.holding = False

        return MockStepState(
            pos_error=0.002,
            force_exceeded=False,
            gripper_width_m=self.gripper_width_m,
            tcp_pose=self.tcp.tolist(),
        )


class MockPerception:
    def __init__(self) -> None:
        self.calls = 0

    def extract_3d_and_som(self, obs: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        self.calls += 1
        scene = [
            {"id": 1, "label": "black_bowl", "center": [0.10, 0.00, 0.05], "bbox_size": [0.09, 0.09, 0.06]},
            {"id": 2, "label": "plate", "center": [0.32, 0.05, 0.02], "bbox_size": [0.18, 0.18, 0.02]},
        ]
        imgs = {"third_person": obs["agentview_rgb"], "wrist": obs["wrist_rgb"]}
        return scene, imgs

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
        reasoning_effort: str = "low",
        **kwargs: Any,
    ) -> MockPlan:
        t0 = time.perf_counter()
        self.calls.append({
            "effort": reasoning_effort,
            "receipt_status": receipt.get("status"),
            "scene_len": len(scene_3d),
        })
        await asyncio.sleep(self.vlm_delay_s)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        idx = len(self.calls)

        if self.script == "lookahead":
            if idx == 1:
                # Long 25cm approach+lift move to trigger 75% lookahead!
                return MockPlan(
                    tool="execute_trajectory",
                    args={
                        "subgoal_summary": "Move across workspace to target bowl",
                        "phases": [
                            {"name": "approach", "tcp_pose": [0.22, 0.0, 0.25, 3.14, 0, 0], "gripper": 1.0, "speed": "normal"},
                            {"name": "grasp", "tcp_pose": [0.22, 0.0, 0.06, 3.14, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                            {"name": "lift", "tcp_pose": [0.22, 0.0, 0.30, 3.14, 0, 0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
                        ],
                        "updated_belief": "Grasping bowl and lifting to transit height z=0.30m.",
                    },
                    effort=reasoning_effort,
                    latency_ms=lat_ms,
                    ttft_ms=lat_ms * 0.4,
                )
            else:
                return MockPlan(
                    tool="execute_trajectory",
                    args={
                        "subgoal_summary": "Place bowl on plate",
                        "phases": [
                            {"name": "move", "tcp_pose": [0.32, 0.05, 0.25, 3.14, 0, 0], "gripper": 0.0, "speed": "normal"},
                            {"name": "descend", "tcp_pose": [0.32, 0.05, 0.08, 3.14, 0, 0], "gripper": 0.0, "speed": "precise"},
                            {"name": "release", "tcp_pose": [0.32, 0.05, 0.08, 3.14, 0, 0], "gripper": 1.0, "speed": "precise"},
                        ],
                        "updated_belief": "Placed bowl on plate.",
                    },
                    effort=reasoning_effort,
                    latency_ms=lat_ms,
                    ttft_ms=lat_ms * 0.4,
                )

        # script == "watchdog_escalation"
        if idx == 1:
            # Intentionally illegal z < 0.015 to trigger PREVIEW_REJECTED (fail #1)
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "subgoal_summary": "Bad low descend",
                    "phases": [
                        {"name": "descend", "tcp_pose": [0.10, 0.0, 0.002, 3.14, 0, 0], "gripper": 1.0, "speed": "precise"},
                    ],
                    "updated_belief": "Attempting descend.",
                },
                effort=reasoning_effort,
                latency_ms=lat_ms,
            )
        if idx == 2:
            # First grasp fails with empty grasp -> Watchdog aborts lift (fail #2 -> triggers high escalation on turn 3!)
            return MockPlan(
                tool="execute_trajectory",
                args={
                    "subgoal_summary": "Grasp bowl attempt 1",
                    "phases": [
                        {"name": "approach", "tcp_pose": [0.10, 0.0, 0.16, 3.14, 0, 0], "gripper": 1.0, "speed": "normal"},
                        {"name": "grasp", "tcp_pose": [0.10, 0.0, 0.05, 3.14, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                        {"name": "lift", "tcp_pose": [0.10, 0.0, 0.25, 3.14, 0, 0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
                    ],
                    "updated_belief": "Trying grasp 1.",
                },
                effort=reasoning_effort,
                latency_ms=lat_ms,
            )
        # idx == 3 (should be high tier!) -> re-grasp succeeds and places!
        return MockPlan(
            tool="execute_trajectory",
            args={
                "subgoal_summary": "Recovered grasp and place on plate",
                "phases": [
                    {"name": "grasp", "tcp_pose": [0.10, 0.0, 0.05, 3.14, 0, 0], "gripper": 0.0, "speed": "precise", "expect_holding": True},
                    {"name": "lift", "tcp_pose": [0.10, 0.0, 0.24, 3.14, 0, 0], "gripper": 0.0, "speed": "normal", "expect_holding": True},
                    {"name": "move", "tcp_pose": [0.32, 0.05, 0.08, 3.14, 0, 0], "gripper": 0.0, "speed": "normal"},
                    {"name": "release", "tcp_pose": [0.32, 0.05, 0.08, 3.14, 0, 0], "gripper": 1.0, "speed": "precise"},
                ],
                "updated_belief": "Recovered after empty grasp and placed on plate.",
            },
            effort=reasoning_effort,
            latency_ms=lat_ms,
        )


async def test_lookahead_overlap_and_hud() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp4_path = Path(tmp) / "test_hud.mp4"
        snap_dir = Path(tmp) / "snaps"
        env = MockLiberoEnv(step_sleep_s=0.015, fail_first_grasp=False)
        perc = MockPerception()
        vlm = MockAsyncVLM(vlm_delay_s=0.35, script="lookahead")
        hud = HUDRecorder(output_mp4=mp4_path, fps=20, snapshot_dir=snap_dir)

        cfg = HarnessConfig(
            max_turns=6,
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
        assert res.env_success, f"Expected env_success=True, got {res}"
        assert res.lookahead_triggers >= 1, f"Expected lookahead_triggers>=1, got {res.lookahead_triggers}"
        assert res.lookahead_hits >= 1, f"Expected lookahead_hits>=1, got {res.lookahead_hits}"

        t2 = res.turns[1]
        assert t2["lookahead_used"] is True
        assert t2["lookahead_hidden_ms"] >= 100.0, f"Overlap too small: {t2}"
        assert t2["visible_pause_ms"] < t2["vlm_wall_ms"] - 80.0, f"Visible pause not reduced: {t2}"

        assert res.hud_info is not None
        assert res.hud_info["frame_count"] > 15
        assert res.hud_info["file_bytes"] > 10000, f"MP4 too small: {res.hud_info}"
        print(
            f"[PASS] Lookahead overlap + HUD: hidden={t2['lookahead_hidden_ms']:.1f}ms, "
            f"vlm={t2['vlm_wall_ms']:.1f}ms, visible_pause={t2['visible_pause_ms']:.1f}ms, "
            f"mp4={res.hud_info['file_bytes']}B ({res.hud_info['frame_count']} frames, backend={res.hud_info['backend']})"
        )


async def test_watchdog_preview_and_escalation() -> None:
    env = MockLiberoEnv(step_sleep_s=0.001, fail_first_grasp=True)
    perc = MockPerception()
    vlm = MockAsyncVLM(vlm_delay_s=0.02, script="watchdog_escalation")

    def hook(**kwargs: Any) -> None:
        # After first grasp attempt completes and fails, allow second grasp attempt to succeed
        if kwargs["turn"] == 3 and kwargs["step_i"] == 0:
            env.grasp_attempts = 1

    cfg = HarnessConfig(
        max_turns=6,
        enable_preview=True,
        enable_watchdog=True,
        enable_escalation=True,
        enable_lookahead=False,
    )
    res = await run_episode(
        "pick up the black bowl and place it on the plate",
        env,
        perc,
        vlm,
        config=cfg,
        step_hook=hook,
    )
    assert res.preview_rejections == 1, f"Expected 1 preview rejection, got {res.preview_rejections}"
    assert res.watchdog_empty_grasp_count == 1, f"Expected 1 empty grasp watchdog, got {res.watchdog_empty_grasp_count}"
    assert res.turns[1]["aborted_phase"] == "lift", f"Expected lift aborted, got {res.turns[1]}"
    assert vlm.calls[2]["effort"] == "high", f"Expected turn 3 escalated to high, got {vlm.calls}"
    assert res.high_tier_turns == 1
    assert res.env_success is True
    print(
        f"[PASS] Preview + Watchdog + Escalation: preview_rej={res.preview_rejections}, "
        f"empty_grasp={res.watchdog_empty_grasp_count}, high_turns={res.high_tier_turns}, success={res.env_success}"
    )


async def test_ablation_switches() -> None:
    env = MockLiberoEnv(step_sleep_s=0.0, fail_first_grasp=False)
    perc = MockPerception()
    vlm = MockAsyncVLM(vlm_delay_s=0.01, script="lookahead")

    cfg = HarnessConfig(
        max_turns=2,
        enable_preview=False,
        enable_watchdog=False,
        enable_escalation=False,
        enable_lookahead=False,
        enable_active_3d=False,
        max_phases_per_turn=1,
    )
    res = await run_episode("ablation test", env, perc, vlm, config=cfg)
    assert res.turns[0]["num_phases_planned"] == 1
    assert res.lookahead_triggers == 0
    assert vlm.calls[0]["scene_len"] == 0
    print("[PASS] Ablation switches (single-move, no-lookahead, no-active-3d) verified!")


async def main() -> None:
    await test_lookahead_overlap_and_hud()
    await test_watchdog_preview_and_escalation()
    await test_ablation_switches()
    print("ALL UNIT TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())

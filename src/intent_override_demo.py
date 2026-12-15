"""SKYDIVE-RUA v5.0 demo 7: change the placement goal in flight."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import random
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import _extract_camera_views, _get_fast_hud_obs, _get_gripper_width, _get_robot_tcp
from hud_renderer import HUDRecorder, HUDState, export_preview_gif

DEMO = "demo7_midflight_intent_override"
FLIGHT = {"move", "transit", "carry"}


class FlightTrigger:
    """Infer completed grasp/lift phases from the fast clock's counter transitions."""

    def __init__(self, instruction: str):
        self.instruction = instruction
        self.previous_phase = ""
        self.completed = 0
        self.picked = False
        self.flying_since: Optional[float] = None
        self.revision: Optional[int] = None

    def __call__(self, state: Dict[str, Any]) -> Optional[str]:
        if self.revision is not None or state["intent_overrides"]:
            return None
        phase = state["phase_name"].lower()
        completed = state["completed_phases"]
        if completed > self.completed and self.previous_phase in {"grasp", "lift"}:
            self.picked = True
        self.previous_phase, self.completed = phase, completed
        if phase == "release":
            self.picked = False
        speed = state["v_tcp_mps"]
        if not (state["holding"] or self.picked) or phase not in FLIGHT or state["tcp_pos"][2] < 0.13:
            self.flying_since = None
            return None

        now = state["elapsed_s"]
        if self.flying_since is None:
            self.flying_since = now
        if speed >= 0.10 or now - self.flying_since > 0.25:
            self.revision = state["queue_revision"]
            return self.instruction
        return None


class DemoHUD(HUDRecorder):
    """Keep keyframes in memory until control ends to avoid PNG writes on fast ticks."""

    def __init__(self, output: Path, fps: int, initial: str, trigger: FlightTrigger):
        super().__init__(output_mp4=output / f"{DEMO}.mp4", fps=fps, snapshot_dir=output / "snapshots")
        self.trigger = trigger
        self.latest = HUDState(task_instruction=initial, async_3clock_mode=True)
        self.frames: Dict[str, np.ndarray] = {}
        self.pending_trigger = None

    def capture_trigger(self, env: Any, tick: Dict[str, Any]) -> None:
        # Freeze both camera views now, but compose the HUD after the callback returns.
        obs = _get_fast_hud_obs(env)
        views = tuple(img.copy() if hasattr(img, "copy") else img for img in _extract_camera_views(obs))
        state = replace(
            self.latest, elapsed_wall_s=tick["elapsed_s"], robot_tcp=list(tick["tcp_pos"]),
            gripper_width_m=_get_gripper_width(obs, env), v_tcp_mps=tick["v_tcp_mps"],
            queue_revision=tick["queue_revision"], intent_override_active=True,
            intent_override_text=self.trigger.instruction, gateway_status="LIVE INTENT OVERRIDE",
            gateway_detail="Target A -> Target B", gateway_level="prefetch",
            alert_banner="NEW DESTINATION REQUESTED", alert_banner_level="prefetch",
        )
        self.pending_trigger = views, state

    def flush_trigger(self, project_fn):
        if self.pending_trigger is not None:
            views, state = self.pending_trigger
            self.frames["02_override_trigger"] = super().add_frame(*views, state, project_fn)
            self.pending_trigger = None

    def add_frame(self, agentview_img, wrist_img, state, project_fn=None, repeat=1):
        self.flush_trigger(project_fn)
        previous = self.latest
        self.latest = replace(state)
        frame = super().add_frame(agentview_img, wrist_img, state, project_fn, repeat)
        revision = self.trigger.revision
        if state.v_tcp_mps > 0 and state.robot_tcp[2] >= 0.12:
            if revision is None:
                self.frames["01_target_a_flight"] = frame
            elif (state.queue_revision > revision and "03_target_b_c2_curve" not in self.frames
                  and state.intent_override_active and previous.robot_tcp is not None
                  and state.ghost_arc_3d is not None and len(state.ghost_arc_3d) > 1
                  and state.otg_arc_3d is not None and len(state.otg_arc_3d) > 1
                  and state.ghost_target_3d is not None and state.locked_target_3d is not None):
                # Clearing the old queue can advance the revision before the splice.
                target = np.asarray(state.locked_target_3d)
                if (not np.allclose(target, state.ghost_target_3d)
                        and np.linalg.norm(target - state.robot_tcp[:3])
                        < np.linalg.norm(target - previous.robot_tcp[:3])):
                    self.frames["03_target_b_c2_curve"] = frame
        return frame

    def verdict(self, env: Any, solved: bool, telemetry: Any) -> None:
        project = env.project_3d_to_agentview
        self.flush_trigger(project)
        obs = _get_fast_hud_obs(env)
        status = "SUCCESS" if solved else "FAILED"
        state = replace(
            self.latest, env_success=solved, episode_status=status, elapsed_wall_s=telemetry.total_wall_s,
            robot_tcp=_get_robot_tcp(obs, env), gripper_width_m=_get_gripper_width(obs, env),
            gateway_status=f"LIBERO {status}", gateway_detail=f"{telemetry.intent_overrides} intent overrides",
            gateway_level="ok" if solved else "warn", alert_banner=f"FINAL VERDICT | {status}",
            alert_banner_level="ok" if solved else "warn", intent_override_active=False,
            intent_override_text="", ghost_arc_3d=None, otg_arc_3d=None,
        )
        self.frames["04_final_verdict"] = super().add_frame(
            *_extract_camera_views(obs), state, project_fn=project, repeat=self.fps
        )
        for name, frame in sorted(self.frames.items()):
            self.save_snapshot(name, frame)


def _supports(factory, name: str) -> bool:
    params = inspect.signature(factory).parameters
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


async def run_intent_override_demo(args: argparse.Namespace) -> Dict[str, Any]:
    from harness_loop import HarnessConfig, run_episode_async_3clock
    from libero_env import LiberoHarnessEnv
    from visual_perception import VisualRGBDPerception
    from vlm_client import AstraVLMClient

    random.seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output_dir)
    with ExitStack() as resources:
        env = LiberoHarnessEnv(
            suite_name=args.suite, task_id=args.task_id, init_state_idx=0, allow_sim_oracle=False,
            **({"seed": args.seed} if _supports(LiberoHarnessEnv, "seed") else {}),
        )
        resources.callback(env.close)
        env.reset()
        override = args.override_instruction.strip() or getattr(env, "task_description", "") or env.task_instruction
        if not override.strip() or not args.initial_instruction.strip():
            raise ValueError("Both instructions must be non-empty.")
        # The original RGB-D-only constructor delegates oracle control to LiberoHarnessEnv.
        flags = {"allow_sim_oracle": False} if _supports(VisualRGBDPerception, "allow_sim_oracle") else {}
        perception = VisualRGBDPerception(
            env, vision_server_url=args.vision_url, task_instruction=args.initial_instruction, **flags
        )
        client = AstraVLMClient()
        resources.callback(client.close)
        config = HarnessConfig(
            enable_async_3clock=True, enable_preview=True, enable_watchdog=True, enable_escalation=True,
            enable_lookahead=True, enable_active_3d=True, async_medium_hz=15.0, async_sam_refresh_s=0.20,
            async_slow_min_horizon_s=1.5, async_commit_guard_s=0.25, async_max_episode_s=args.max_episode_s,
            async_max_vlm_calls=12, async_enable_medium_roi=True, async_enable_cruise_prefetch=True, close_hud=False,
        )
        trigger = FlightTrigger(override)
        hud = DemoHUD(output, args.fps, args.initial_instruction, trigger)

        def intent_override_callback(state: Dict[str, Any]) -> Optional[str]:
            instruction = trigger(state)
            if instruction:
                hud.capture_trigger(env, state)
            return instruction

        try:
            telemetry = await run_episode_async_3clock(
                env, perception, client, args.initial_instruction, config=config, hud=hud,
                intent_override_callback=intent_override_callback,
            )
            solved = bool(env.check_success())
            hud.verdict(env, solved, telemetry)
        finally:
            video_info = hud.close()

    gif_path = output / f"{DEMO}_preview.gif"
    for width, fps in ((720, 12), (400, 6), (280, 4), (160, 2)):
        gif_info = export_preview_gif(hud.output_mp4, gif_path, width=width, fps=fps, max_mb=7.5)
        if gif_info["ok"] and 0 < gif_path.stat().st_size <= 7_500_000:
            break
    else:
        raise RuntimeError(f"Unable to export preview within 7.5 MB: {gif_info}")

    summary = {
        "suite": args.suite, "task_id": args.task_id, "seed": args.seed,
        "initial_instruction": args.initial_instruction, "override_instruction": override,
        "env_success": solved, "allow_sim_oracle": False,
        "elapsed_s": telemetry.total_wall_s, "fast_hz_avg": telemetry.fast_hz_avg,
        "medium_hz_avg": telemetry.medium_hz_avg, "queue_revisions": telemetry.queue_revisions,
        "intent_overrides": telemetry.intent_overrides, "stream_abort_ms_list": telemetry.stream_abort_ms_list,
        "min_turn_speed_mps": telemetry.min_turn_speed_mps,
        "inter_turn_speed_zero_stop": (telemetry.min_turn_speed_mps or 0) > 0.10,
        "inter_turn_pause_ms_total": telemetry.inter_turn_pause_ms_total,
        "vlm_http_protocol": telemetry.vlm_http_protocol, "video_info": video_info,
        "gif_info": gif_info, "snapshots": video_info["snapshots"],
    }
    (output / "demo7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SKYDIVE-RUA v5.0 mid-flight intent override demo")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--initial-instruction", default=(
        "pick up the black bowl between the plate and the ramekin and place it on the wooden cabinet"
    ))
    parser.add_argument("--override-instruction", default="", help="Defaults to the LIBERO task description")
    parser.add_argument("--output-dir", default="outputs/demos_v5")
    parser.add_argument("--vision-url", default=os.getenv("SKYDIVE_VISION_URL", "http://127.0.0.1:18900"))
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--max-episode-s", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.fps <= 0 or args.max_episode_s <= 0:
        parser.error("--fps and --max-episode-s must be positive")
    print(json.dumps(asyncio.run(run_intent_override_demo(args)), indent=2))


if __name__ == "__main__":
    main()

"""Split-Screen Real-Time 1x Race Video Renderer: Legacy Single-Move RUA vs Skydive-RUA v3.

Runs BOTH policies on the exact same LIBERO task & init state under strict Pure Visual RGB-D + SAM3
(`allow_sim_oracle=False`), captures honest wall-clock timestamped camera+telemetry streams, and
composites a 1280x720 24fps H.264 split-screen 1x real-time race MP4 (`demo5_race_legacy_vs_skydive.mp4`)
plus a lightweight GitHub README preview GIF (`<= 7.5MB`):
- LEFT pane:  Legacy Single-Move RUA (`max_phases=1`, no Lookahead, no Parachute Watchdog) —
              freezes on every turn-by-turn VLM call with a live crimson `VLM FREEZE` indicator.
- RIGHT pane: Skydive-RUA v3 (Ours · Pure RGB-D + SAM3 · 8-Phase Macro + Parachute Watchdog +
              Lookahead) — finishes in ~6-9s and flashes a triumphant emerald `DONE ✓ X.Xs · N.Nx FASTER`
              card while the left pane keeps chugging slowly through its turns!
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import HarnessConfig, _extract_camera_views, _get_fast_hud_obs, run_episode
from hud_renderer import (
    AMBER,
    AMBER_DARK,
    BG_DARK,
    BLUE_DARK,
    CARD_BG,
    CARD_BORDER,
    CARD_BORDER_HI,
    CYAN,
    CYAN_DARK,
    EMERALD,
    EMERALD_DARK,
    HEADER_BG,
    ROSE,
    ROSE_DARK,
    SKY,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _draw_rounded_rect,
    _find_ffmpeg,
    _load_font,
    _to_pil_rgb,
    export_preview_gif,
)


@dataclass
class RaceSample:
    """Single timestamped camera + telemetry sample along an episode's true wall-clock timeline."""

    wall_s: float
    rgb: np.ndarray
    turn: int
    sim_step: int
    phase_label: str
    is_thinking: bool
    done: bool
    success: bool
    vlm_calls: int
    perception_ms: float = 0.0


class _TimedVLMProxy:
    """Transparent async wrapper around AstraVLMClient logging VLM start/liftoff timestamps."""

    def __init__(self, inner: Any, on_vlm_start: Callable[[], None], on_vlm_end: Callable[[], None]) -> None:
        self._inner = inner
        self._on_start = on_vlm_start
        self._on_end = on_vlm_end

    async def call_with_cache(self, *args: Any, **kwargs: Any) -> Any:
        self._on_start()
        try:
            sig = inspect.signature(self._inner.call_with_cache)
            accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            filtered = kwargs if accepts_var else {k: v for k, v in kwargs.items() if k in sig.parameters}
            res = self._inner.call_with_cache(*args, **filtered)
            if inspect.isawaitable(res):
                return await res
            return res
        finally:
            self._on_end()

    def stream_phases(self, *args: Any, **kwargs: Any) -> Any:
        self._on_start()
        sig = inspect.signature(self._inner.stream_phases)
        accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        filtered = kwargs if accepts_var else {k: v for k, v in kwargs.items() if k in sig.parameters}
        handle = self._inner.stream_phases(*args, **filtered)

        # Signal liftoff right when Phase 0 arrives (or stream finishes)
        orig_q = handle.phase_queue
        proxy_q: asyncio.Queue[Any] = asyncio.Queue()
        on_end = self._on_end

        async def _relay() -> None:
            ended = False
            try:
                while True:
                    ev = await orig_q.get()
                    if not ended:
                        ended = True
                        on_end()
                    await proxy_q.put(ev)
                    if ev is None:
                        break
            finally:
                if not ended:
                    on_end()

        asyncio.create_task(_relay())
        handle.phase_queue = proxy_q
        return handle

    def close(self) -> None:
        if hasattr(self._inner, "close"):
            self._inner.close()


async def record_policy_timeline(
    *,
    label: str,
    task_instruction: str,
    env: Any,
    perception: Any,
    vlm_client: Any,
    config: HarnessConfig,
    system_prompt: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    select_effort_fn: Optional[Callable[..., str]] = None,
    sample_stride: int = 4,
    frame_size: Tuple[int, int] = (608, 456),
) -> Tuple[List[RaceSample], Dict[str, Any]]:
    """Run one episode with unmodified `run_episode()` while capturing 1x wall-clock RaceSamples."""
    samples: List[RaceSample] = []
    t0 = time.perf_counter()
    capture_overhead_s = [0.0]
    state_box = {
        "turn": 1,
        "sim_step": 0,
        "phase": "initializing",
        "vlm_calls": 0,
        "last_rgb": None,
    }

    def _policy_now() -> float:
        return max(0.0, time.perf_counter() - t0 - capture_overhead_s[0])

    def _capture_rgb() -> np.ndarray:
        _c0 = time.perf_counter()
        obs = _get_fast_hud_obs(env)
        ag, _ = _extract_camera_views(obs)
        if (
            ag is not None
            and isinstance(ag, np.ndarray)
            and getattr(perception, "last_scene_3d", None)
        ):
            try:
                if hasattr(perception, "_render_som_and_contours"):
                    ag = perception._render_som_and_contours(
                        ag,
                        perception.last_scene_3d,
                        getattr(perception, "last_masks", None) or [],
                    )
                elif hasattr(perception, "_render_som_overlay"):
                    ag = perception._render_som_overlay(ag, perception.last_scene_3d)
            except Exception:
                pass
        pil = _to_pil_rgb(ag, frame_size)
        if pil.size != frame_size:
            pil = pil.resize(frame_size, Image.Resampling.BILINEAR)
        arr = np.asarray(pil, dtype=np.uint8)
        state_box["last_rgb"] = arr
        capture_overhead_s[0] += time.perf_counter() - _c0
        return arr

    # Capture t=0 initial frame
    init_rgb = _capture_rgb()
    samples.append(
        RaceSample(
            wall_s=0.0,
            rgb=init_rgb,
            turn=1,
            sim_step=0,
            phase_label="vlm_plan",
            is_thinking=True,
            done=False,
            success=False,
            vlm_calls=0,
        )
    )

    def _on_vlm_start() -> None:
        state_box["vlm_calls"] += 1
        ts = _policy_now()
        rgb = state_box["last_rgb"] if state_box["last_rgb"] is not None else _capture_rgb()
        samples.append(
            RaceSample(
                wall_s=ts,
                rgb=rgb,
                turn=state_box["vlm_calls"],
                sim_step=state_box["sim_step"],
                phase_label="waiting_vlm",
                is_thinking=True,
                done=False,
                success=False,
                vlm_calls=state_box["vlm_calls"],
            )
        )

    def _on_vlm_end() -> None:
        ts = _policy_now()
        rgb = state_box["last_rgb"] if state_box["last_rgb"] is not None else _capture_rgb()
        samples.append(
            RaceSample(
                wall_s=ts,
                rgb=rgb,
                turn=state_box["vlm_calls"],
                sim_step=state_box["sim_step"],
                phase_label="executing",
                is_thinking=False,
                done=False,
                success=False,
                vlm_calls=state_box["vlm_calls"],
            )
        )

    def _hook(
        *,
        turn: int,
        phase_idx: int,
        phase: Dict[str, Any],
        step_i: int,
        n_steps: int,
        **kwargs: Any,
    ) -> None:
        state_box["turn"] = turn
        state_box["sim_step"] += 1
        state_box["phase"] = str(phase.get("name", "move"))
        if step_i == 0 or step_i == n_steps - 1 or (step_i % max(1, sample_stride) == 0):
            ts = _policy_now()
            rgb = _capture_rgb()
            samples.append(
                RaceSample(
                    wall_s=ts,
                    rgb=rgb,
                    turn=turn,
                    sim_step=state_box["sim_step"],
                    phase_label=f"{phase_idx + 1}:{state_box['phase']}",
                    is_thinking=False,
                    done=False,
                    success=False,
                    vlm_calls=state_box["vlm_calls"],
                )
            )

    proxy_vlm = _TimedVLMProxy(vlm_client, _on_vlm_start, _on_vlm_end)
    res = await run_episode(
        task_instruction,
        env,
        perception,
        proxy_vlm,
        config=config,
        system_prompt=system_prompt,
        tools=tools,
        select_effort_fn=select_effort_fn,
        step_hook=_hook,
    )
    # External evaluator check strictly AFTER policy stops (0% sim oracle during control!)
    env_ok = bool(env.check_success()) if hasattr(env, "check_success") else bool(res.agent_declared_success)
    res.env_success = env_ok
    res.strict_finish_success = bool(env_ok and res.finish_status == "success")
    end_wall = _policy_now()
    final_rgb = _capture_rgb()
    samples.append(
        RaceSample(
            wall_s=end_wall,
            rgb=final_rgb,
            turn=res.total_turns,
            sim_step=res.total_sim_steps,
            phase_label="solved" if env_ok else "stopped",
            is_thinking=False,
            done=True,
            success=env_ok,
            vlm_calls=res.total_turns,
        )
    )
    meta = res.to_dict()
    meta["total_wall_s"] = round(end_wall, 3)
    meta["capture_overhead_s"] = round(capture_overhead_s[0], 3)
    return samples, meta


def _sample_at(samples: List[RaceSample], t_s: float) -> RaceSample:
    """Return latest RaceSample at or before wall time `t_s` (binary search)."""
    lo, hi = 0, len(samples) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if samples[mid].wall_s <= t_s:
            lo = mid
        else:
            hi = mid - 1
    return samples[lo]


def render_race_video(
    *,
    task_instruction: str,
    left_samples: List[RaceSample],
    left_meta: Dict[str, Any],
    right_samples: List[RaceSample],
    right_meta: Dict[str, Any],
    output_mp4: Path,
    fps: int = 24,
    max_duration_s: float = 45.0,
    hold_end_s: float = 2.5,
) -> Dict[str, Any]:
    """Composite two wall-clock timelines side-by-side at true 1x real time into a 1280x720 H.264 MP4."""
    W, H = 1280, 720
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        raise RuntimeError("No ffmpeg executable found; set FFMPEG_BIN or install ffmpeg.")

    f_title = _load_font(17, bold=True)
    f_h2 = _load_font(14, bold=True)
    f_body = _load_font(13, bold=True)
    f_mono = _load_font(13, bold=True, mono=True)
    f_big = _load_font(28, bold=True)
    f_med = _load_font(18, bold=True)
    f_small = _load_font(12, bold=False)

    left_dur = float(left_meta.get("total_wall_s", left_samples[-1].wall_s))
    right_dur = float(right_meta.get("total_wall_s", right_samples[-1].wall_s))
    speedup = left_dur / max(right_dur, 0.1)

    race_end_s = min(max_duration_s, max(left_dur, right_dur))
    total_video_s = race_end_s + hold_end_s
    n_frames = max(1, int(round(total_video_s * fps)))

    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    pane_w, pane_h = 608, 456
    lx0, rx0, py0 = 20, 652, 114

    try:
        for fi in range(n_frames):
            t_s = min(fi / float(fps), race_end_s)
            ls = _sample_at(left_samples, t_s)
            rs = _sample_at(right_samples, t_s)

            canvas = Image.new("RGB", (W, H), BG_DARK)
            draw = ImageDraw.Draw(canvas)

            # Top unified header
            draw.rectangle([0, 0, W, 52], fill=HEADER_BG)
            draw.line([(0, 52), (W, 52)], fill=CARD_BORDER_HI, width=1)
            _draw_rounded_rect(draw, (20, 11, 290, 41), radius=7, fill=BLUE_DARK, outline=CYAN, width=1)
            draw.text((32, 18), "SKYDIVE-RUA v3 | 1x REAL-TIME RACE", font=f_h2, fill=TEXT_PRIMARY)

            t_lbl = task_instruction if len(task_instruction) <= 62 else task_instruction[:59] + "..."
            draw.text((304, 16), f"TASK: {t_lbl}", font=f_title, fill=TEXT_PRIMARY)

            # Master 1x stopwatch
            _draw_rounded_rect(draw, (1096, 11, 1260, 41), radius=7, fill=(15, 23, 42), outline=CYAN, width=2)
            draw.text((1114, 17), f"1x TIME {t_s:05.2f}s", font=f_mono, fill=CYAN)

            # Sub-headers for Left vs Right panes
            _draw_rounded_rect(draw, (lx0, 64, lx0 + pane_w, 104), radius=7, fill=CARD_BG, outline=ROSE, width=2)
            draw.text((lx0 + 14, 71), "LEGACY SINGLE-MOVE RUA (1 Phase / Call)", font=f_h2, fill=ROSE)
            draw.text(
                (lx0 + 14, 88),
                f"Turn {ls.turn:02d}  |  Steps {ls.sim_step:03d}  |  No Lookahead  |  No Parachute Watchdog",
                font=f_small,
                fill=TEXT_SECONDARY,
            )

            _draw_rounded_rect(draw, (rx0, 64, rx0 + pane_w, 104), radius=7, fill=CARD_BG, outline=EMERALD, width=2)
            draw.text((rx0 + 14, 71), "SKYDIVE-RUA v3 (Ours · Pure RGB-D + SAM3 · 0% Sim Oracle)", font=f_h2, fill=EMERALD)
            draw.text(
                (rx0 + 14, 88),
                f"Turn {rs.turn:02d}  |  Steps {rs.sim_step:03d}  |  8-Phase Macro + Parachute + Lookahead",
                font=f_small,
                fill=TEXT_SECONDARY,
            )

            # Paste camera panes
            l_img = _to_pil_rgb(ls.rgb, (pane_w, pane_h))
            if l_img.size != (pane_w, pane_h):
                l_img = l_img.resize((pane_w, pane_h), Image.Resampling.BILINEAR)
            canvas.paste(l_img, (lx0, py0))
            draw.rectangle([lx0 - 1, py0 - 1, lx0 + pane_w + 1, py0 + pane_h + 1], outline=ROSE if ls.is_thinking else CARD_BORDER_HI, width=2)

            r_img = _to_pil_rgb(rs.rgb, (pane_w, pane_h))
            if r_img.size != (pane_w, pane_h):
                r_img = r_img.resize((pane_w, pane_h), Image.Resampling.BILINEAR)
            canvas.paste(r_img, (rx0, py0))
            draw.rectangle([rx0 - 1, py0 - 1, rx0 + pane_w + 1, py0 + pane_h + 1], outline=EMERALD if rs.done and rs.success else CYAN, width=2)

            # Left status overlay (VLM FREEZE vs EXECUTING vs DONE)
            if ls.done:
                b_bg, b_bd = (EMERALD_DARK, EMERALD) if ls.success else (AMBER_DARK, AMBER)
                b_txt = f"FINISHED · {left_dur:.1f}s ({left_meta.get('total_turns', ls.turn)} turns)" if ls.success else f"TIMED OUT · {left_dur:.1f}s"
                _draw_rounded_rect(draw, (lx0 + 16, py0 + pane_h - 54, lx0 + pane_w - 16, py0 + pane_h - 12), radius=8, fill=b_bg, outline=b_bd, width=2)
                draw.text((lx0 + 30, py0 + pane_h - 43), b_txt, font=f_med, fill=TEXT_PRIMARY)
            elif ls.is_thinking:
                dots = "." * ((fi // 6) % 4)
                _draw_rounded_rect(draw, (lx0 + 16, py0 + pane_h - 54, lx0 + pane_w - 16, py0 + pane_h - 12), radius=8, fill=ROSE_DARK, outline=ROSE, width=2)
                draw.text((lx0 + 30, py0 + pane_h - 43), f"ROBOT FROZEN · WAITING ON VLM TURN {ls.turn}{dots}", font=f_med, fill=TEXT_PRIMARY)
            else:
                _draw_rounded_rect(draw, (lx0 + 16, py0 + pane_h - 46, lx0 + 270, py0 + pane_h - 12), radius=6, fill=(15, 23, 42), outline=AMBER, width=1)
                draw.text((lx0 + 26, py0 + pane_h - 37), f"EXEC: {ls.phase_label}", font=f_body, fill=AMBER)

            # Right status overlay (TRIUMPHANT DONE BANNER while left is still running!)
            if rs.done and rs.success:
                _draw_rounded_rect(
                    draw,
                    (rx0 + 44, py0 + pane_h // 2 - 58, rx0 + pane_w - 44, py0 + pane_h // 2 + 58),
                    radius=14,
                    fill=EMERALD_DARK,
                    outline=EMERALD,
                    width=3,
                )
                draw.text((rx0 + 74, py0 + pane_h // 2 - 42), f"SOLVED!  {right_dur:.1f}s", font=f_big, fill=TEXT_PRIMARY)
                draw.text(
                    (rx0 + 74, py0 + pane_h // 2 + 6),
                    f"{speedup:.1f}x FASTER  |  {right_meta.get('total_turns', rs.turn)} VLM TURN(S)  |  0% SIM ORACLE",
                    font=f_h2,
                    fill=(167, 243, 208),
                )
            elif rs.is_thinking:
                dots = "." * ((fi // 6) % 4)
                _draw_rounded_rect(draw, (rx0 + 16, py0 + pane_h - 50, rx0 + 380, py0 + pane_h - 12), radius=7, fill=CYAN_DARK, outline=CYAN, width=2)
                draw.text((rx0 + 28, py0 + pane_h - 40), f"PLANNING 8-PHASE MACRO (T{rs.turn}){dots}", font=f_h2, fill=TEXT_PRIMARY)
            else:
                _draw_rounded_rect(draw, (rx0 + 16, py0 + pane_h - 46, rx0 + 330, py0 + pane_h - 12), radius=6, fill=(15, 23, 42), outline=CYAN, width=1)
                draw.text((rx0 + 26, py0 + pane_h - 37), f"SKYDIVE SERVO · {rs.phase_label}", font=f_body, fill=CYAN)

            # Bottom comparison telemetry strip
            by0, by1 = 584, 704
            _draw_rounded_rect(draw, (lx0, by0, lx0 + pane_w, by1), radius=8, fill=CARD_BG, outline=CARD_BORDER, width=1)
            l_el = min(t_s, left_dur)
            draw.text((lx0 + 16, by0 + 12), f"ELAPSED: {l_el:5.1f}s   |   VLM TURNS: {ls.turn}   |   STATUS: {'SOLVED' if (ls.done and ls.success) else ('FAILED' if ls.done else 'RUNNING')}", font=f_mono, fill=ROSE if not (ls.done and ls.success) else EMERALD)
            # Progress bar
            _draw_rounded_rect(draw, (lx0 + 16, by0 + 44, lx0 + pane_w - 16, by0 + 62), radius=4, fill=(30, 41, 59))
            l_frac = min(1.0, l_el / max(left_dur, 0.1))
            _draw_rounded_rect(draw, (lx0 + 16, by0 + 44, lx0 + 16 + max(4, int((pane_w - 32) * l_frac)), by0 + 62), radius=4, fill=ROSE)
            draw.text((lx0 + 16, by0 + 76), "Turn-by-turn single-move baseline: stops after every phase to re-query VLM.", font=f_small, fill=TEXT_SECONDARY)

            _draw_rounded_rect(draw, (rx0, by0, rx0 + pane_w, by1), radius=8, fill=CARD_BG, outline=EMERALD if rs.done else CARD_BORDER, width=1)
            r_el = min(t_s, right_dur)
            draw.text((rx0 + 16, by0 + 12), f"ELAPSED: {r_el:5.1f}s   |   VLM TURNS: {rs.turn}   |   SPEEDUP: {speedup:.1f}x", font=f_mono, fill=EMERALD)
            _draw_rounded_rect(draw, (rx0 + 16, by0 + 44, rx0 + pane_w - 16, by0 + 62), radius=4, fill=(30, 41, 59))
            r_frac = min(1.0, r_el / max(right_dur, 0.1))
            _draw_rounded_rect(draw, (rx0 + 16, by0 + 44, rx0 + 16 + max(4, int((pane_w - 32) * r_frac)), by0 + 62), radius=4, fill=EMERALD)
            draw.text((rx0 + 16, by0 + 76), "Skydive-RUA v3: Pure RGB-D + SAM3 3D affordances + 8-phase macro + Watchdog.", font=f_small, fill=TEXT_SECONDARY)

            proc.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())
    finally:
        try:
            proc.stdin.flush()
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=120)
        stderr_txt = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""

    return {
        "output_mp4": str(output_mp4),
        "frame_count": n_frames,
        "fps": fps,
        "duration_s": round(total_video_s, 2),
        "file_bytes": output_mp4.stat().st_size if output_mp4.exists() else 0,
        "left_wall_s": round(left_dur, 2),
        "right_wall_s": round(right_dur, 2),
        "speedup_x": round(speedup, 2),
        "left_success": bool(left_meta.get("env_success", False)),
        "right_success": bool(right_meta.get("env_success", False)),
        "left_turns": int(left_meta.get("total_turns", 0)),
        "right_turns": int(right_meta.get("total_turns", 0)),
        "ffmpeg_stderr": stderr_txt.strip(),
    }


async def run_live_race(args: argparse.Namespace) -> Dict[str, Any]:
    """Run live Legacy Single-Move vs Skydive-RUA v3 race on LIBERO and export MP4 + GIF."""
    from libero_env import LiberoHarnessEnv
    import prompts
    from vlm_client import AstraVLMClient, select_reasoning_effort

    if args.perception_mode == "visual_rgbd":
        from visual_perception import VisualRGBDPerception as PerceptionCls
    else:
        from perception import Libero3DPerception as PerceptionCls

    def _build_env() -> Any:
        kw: Dict[str, Any] = {"suite_name": args.suite, "task_id": args.task_id, "init_state_idx": args.init_idx}
        if "allow_sim_oracle" in inspect.signature(LiberoHarnessEnv.__init__).parameters:
            kw["allow_sim_oracle"] = args.perception_mode == "oracle"
        return LiberoHarnessEnv(**kw)

    def _build_perc(env: Any, instr: str) -> Any:
        kw: Dict[str, Any] = {}
        sig = inspect.signature(PerceptionCls.__init__).parameters
        if "vision_server_url" in sig:
            kw["vision_server_url"] = args.vision_url
        elif "vision_url" in sig:
            kw["vision_url"] = args.vision_url
        elif "server_url" in sig:
            kw["server_url"] = args.vision_url
        if "task_instruction" in sig:
            kw["task_instruction"] = instr
        return PerceptionCls(env, **kw)

    # 1) RIGHT: Skydive-RUA v4 (SSE Streaming Liftoff + C2 OTG + 8-phase macro + Watchdog + Lookahead)
    env_r = _build_env()
    vlm_r = AstraVLMClient()
    try:
        env_r.reset()
        instr = getattr(env_r, "task_instruction", f"{args.suite} task {args.task_id}")
        perc_r = _build_perc(env_r, instr)
        sys_r = prompts.build_system_prompt(max_phases=8) if hasattr(prompts, "build_system_prompt") else prompts.STATIC_SYSTEM_PROMPT
        tools_r = prompts.build_tools(max_phases=8) if hasattr(prompts, "build_tools") else prompts.STATIC_TOOLS
        cfg_r = HarnessConfig(
            max_turns=10,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            enable_streaming_liftoff=True,
            enable_otg_servo=True,
            enable_midflight_hotswap=False,
            max_phases_per_turn=8,
        )
        right_samples, right_meta = await record_policy_timeline(
            label="skydive_v4_stream",
            task_instruction=instr,
            env=env_r,
            perception=perc_r,
            vlm_client=vlm_r,
            config=cfg_r,
            system_prompt=sys_r,
            tools=tools_r,
            select_effort_fn=select_reasoning_effort,
        )
    finally:
        vlm_r.close()
        env_r.close()

    # 2) LEFT: Legacy Single-Move RUA (1 phase/call, batch, no lookahead, no watchdog)
    env_l = _build_env()
    vlm_l = AstraVLMClient()
    try:
        env_l.reset()
        perc_l = _build_perc(env_l, instr)
        sys_l = prompts.build_system_prompt(max_phases=1) if hasattr(prompts, "build_system_prompt") else prompts.STATIC_SYSTEM_PROMPT
        tools_l = prompts.build_tools(max_phases=1) if hasattr(prompts, "build_tools") else prompts.STATIC_TOOLS
        cfg_l = HarnessConfig(
            max_turns=args.legacy_max_turns,
            enable_preview=True,
            enable_watchdog=False,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=True,
            enable_streaming_liftoff=False,
            enable_otg_servo=False,
            enable_midflight_hotswap=False,
            max_phases_per_turn=1,
        )
        left_samples, left_meta = await record_policy_timeline(
            label="legacy_single_move",
            task_instruction=instr,
            env=env_l,
            perception=perc_l,
            vlm_client=vlm_l,
            config=cfg_l,
            system_prompt=sys_l,
            tools=tools_l,
            select_effort_fn=select_reasoning_effort,
        )
    finally:
        vlm_l.close()
        env_l.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / args.mp4_name
    race_info = render_race_video(
        task_instruction=instr,
        left_samples=left_samples,
        left_meta=left_meta,
        right_samples=right_samples,
        right_meta=right_meta,
        output_mp4=mp4_path,
        fps=args.fps,
        max_duration_s=args.max_video_s,
    )
    gif_info = None
    if args.export_gif:
        gif_path = out_dir / f"{mp4_path.stem}_preview.gif"
        gif_info = export_preview_gif(mp4_path, gif_path, width=720, fps=12, max_mb=7.5)

    summary = {
        "suite": args.suite,
        "task_id": args.task_id,
        "perception_mode": args.perception_mode,
        "race": race_info,
        "gif": gif_info,
        "left_summary": {k: left_meta[k] for k in ("env_success", "total_turns", "total_wall_s", "avg_visible_pause_ms") if k in left_meta},
        "right_summary": {k: right_meta[k] for k in ("env_success", "total_turns", "total_wall_s", "avg_visible_pause_ms") if k in right_meta},
    }
    (out_dir / f"{mp4_path.stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _run_mock_self_test(out_dir: Path) -> Dict[str, Any]:
    """Fast deterministic self-test verifying 1280x720 H.264 race MP4 + preview GIF export."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = 456, 608
    yy, xx = np.mgrid[0:h, 0:w]
    bg_l = np.stack([((xx * 180) // w).astype(np.uint8), np.full((h, w), 55, np.uint8), ((yy * 180) // h).astype(np.uint8)], axis=-1)
    bg_r = np.stack([np.full((h, w), 35, np.uint8), ((xx * 200) // w).astype(np.uint8), ((yy * 210) // h).astype(np.uint8)], axis=-1)

    left_samples = [
        RaceSample(0.0, bg_l, 1, 0, "waiting_vlm", True, False, False, 1),
        RaceSample(1.8, bg_l, 1, 10, "1:approach", False, False, False, 1),
        RaceSample(2.6, bg_l, 2, 18, "waiting_vlm", True, False, False, 2),
        RaceSample(4.4, bg_l, 2, 30, "1:descend", False, False, False, 2),
        RaceSample(5.5, bg_l, 3, 45, "solved", False, True, True, 3),
    ]
    right_samples = [
        RaceSample(0.0, bg_r, 1, 0, "waiting_vlm", True, False, False, 1),
        RaceSample(0.8, bg_r, 1, 12, "3:grasp", False, False, False, 1),
        RaceSample(1.4, bg_r, 1, 32, "7:release", False, False, False, 1),
        RaceSample(1.6, bg_r, 1, 38, "solved", False, True, True, 1),
    ]
    mp4_path = out_dir / "mock_race_test.mp4"
    race_info = render_race_video(
        task_instruction="pick up the black bowl between the plate and the ramekin and place it on the plate",
        left_samples=left_samples,
        left_meta={"total_wall_s": 5.5, "total_turns": 3, "env_success": True},
        right_samples=right_samples,
        right_meta={"total_wall_s": 1.6, "total_turns": 1, "env_success": True},
        output_mp4=mp4_path,
        fps=24,
        max_duration_s=6.0,
        hold_end_s=1.0,
    )
    gif_info = export_preview_gif(mp4_path, out_dir / "mock_race_test.gif", width=640, fps=12, max_mb=7.5)
    assert race_info["file_bytes"] > 10000, f"Race MP4 too small: {race_info}"
    assert gif_info["ok"] and gif_info["size_mb"] <= 7.5, f"GIF failed: {gif_info}"
    return {"race": race_info, "gif": gif_info}


def main() -> None:
    parser = argparse.ArgumentParser(description="Skydive-RUA v3 Split-Screen 1x Real-Time Race Video Renderer")
    parser.add_argument("--mock", action="store_true", help="Run fast synthetic self-test of race MP4 + GIF export")
    parser.add_argument("--perception-mode", choices=["visual_rgbd", "oracle"], default="visual_rgbd")
    parser.add_argument("--vision-url", default=os.getenv("VISION_SERVER_URL", "http://127.0.0.1:18900"))
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-idx", type=int, default=0)
    parser.add_argument("--out-dir", default="outputs/demos_v3")
    parser.add_argument("--mp4-name", default="demo5_race_legacy_vs_skydive.mp4")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--legacy-max-turns", type=int, default=10)
    parser.add_argument("--max-video-s", type=float, default=45.0)
    parser.add_argument("--export-gif", action="store_true", default=True)
    args = parser.parse_args()

    if args.mock:
        res = _run_mock_self_test(Path(args.out_dir))
    else:
        res = asyncio.run(run_live_race(args))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

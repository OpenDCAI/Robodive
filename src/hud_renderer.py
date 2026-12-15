"""Real-time split-screen telemetry HUD renderer & H.264 MP4 exporter for Skydive Embodied Harness.

Renders publication/demo-grade 1280x720 frames combining:
- Left pane: 640x480 global agentview (with SoM annotations) upscaled cleanly to 704x528,
  reprojected 3D planned multi-phase trajectory waypoints & color-coded vectors,
  wrist-camera Picture-in-Picture inset, and live TCP / gripper / alert footer.
- Right pane: Routing badge (FAST Astra-low vs ESCALATE Astra-high), Gateway status bar
  (PREVIEW OK / REJECTED / WATCHDOG EARLY_STOP / LOOKAHEAD PREFETCH ACTIVE),
  live latency bars (Perception, Preview, VLM, Lookahead Hidden, Visible Pause),
  subgoal + multi-phase progress checklist, compact Belief Board B_t, and task status.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Color palette (sleek dark robotics mission-control theme)
# ---------------------------------------------------------------------------
BG_DARK = (11, 17, 32)          # #0B1120
HEADER_BG = (15, 23, 42)        # #0F172A
CARD_BG = (17, 24, 39)          # #111827
CARD_BORDER = (31, 41, 55)      # #1F2937
CARD_BORDER_HI = (51, 65, 85)   # #334155
TEXT_PRIMARY = (241, 245, 249)  # #F1F5F9
TEXT_SECONDARY = (148, 163, 184)# #94A3B8
TEXT_MUTED = (100, 116, 139)    # #64748B

EMERALD = (16, 185, 129)        # #10B981
EMERALD_DARK = (6, 78, 59)      # #064E3B
AMBER = (245, 158, 11)          # #F59E0B
AMBER_DARK = (120, 53, 15)      # #78350F
CYAN = (34, 211, 238)           # #22D3EE
CYAN_DARK = (22, 78, 99)        # #164E63
BLUE = (59, 130, 246)           # #3B82F6
BLUE_DARK = (30, 58, 138)       # #1E3A8A
ROSE = (244, 63, 94)            # #F43F5E
ROSE_DARK = (136, 19, 55)       # #881337
VIOLET = (168, 85, 247)         # #A855F7
ORANGE = (249, 115, 22)         # #F97316
SKY = (56, 189, 248)            # #38BDF8

PHASE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "move": SKY,
    "approach": SKY,
    "descend": AMBER,
    "align": AMBER,
    "grasp": EMERALD,
    "lift": VIOLET,
    "release": ROSE,
    "push": ORANGE,
}


@dataclass
class HUDState:
    """Snapshot of Skydive-RUA telemetry for rendering a single Canopy HUD frame."""

    task_instruction: str = ""
    turn: int = 0
    sim_step: int = 0
    elapsed_wall_s: float = 0.0

    # Perception provenance & optional real SAM3 segmentation masks / 3D affordance vectors
    perception_mode: str = "visual_rgbd"  # "visual_rgbd" | "oracle"
    sim_oracle_allowed: bool = False
    sam_masks: Optional[List[Dict[str, Any]]] = None
    affordance_vectors: Optional[List[Dict[str, Any]]] = None  # [{origin_3d, dir_3d, label, color}]

    # Routing & Gateway
    reasoning_effort: str = "low"  # "minimal" | "low" | "high"
    vlm_thinking: bool = False
    vlm_thinking_elapsed_s: float = 0.0
    streaming_liftoff_active: bool = False

    # Mid-Flight C2 OTG Hot-Swap AR Overlay
    hotswap_count: int = 0
    hotswap_old_pt_3d: Optional[List[float]] = None
    hotswap_new_pt_3d: Optional[List[float]] = None
    hotswap_label: str = ""
    otg_arc_3d: Optional[List[List[float]]] = None  # live SmoothHotSwapOTG.preview_arc() 3D curve!
    gateway_status: str = "INIT"
    # e.g. "PREVIEW OK (<15ms)", "PREVIEW REJECTED", "EXECUTING",
    # "WATCHDOG: EARLY_STOP_EMPTY_GRASP", "WATCHDOG: EARLY_STOP_COLLISION",
    # "LOOKAHEAD PREFETCH ACTIVE", "PREFETCH HIT · ZERO-WAIT", "TASK SOLVED"
    gateway_detail: str = ""
    gateway_level: str = "info"  # "ok" | "info" | "warn" | "alert" | "prefetch"

    # Latency telemetry (latest turn, milliseconds)
    perception_ms: float = 0.0
    preview_ms: float = 0.0
    vlm_wall_ms: float = 0.0
    vlm_ttft_ms: float = 0.0
    ttfa_ms: float = 0.0
    decode_hidden_ms: float = 0.0
    lookahead_hidden_ms: float = 0.0
    visible_pause_ms: float = 0.0
    lookahead_active: bool = False
    lookahead_used: bool = False

    # Token & cache stats
    prompt_tokens: int = 0
    cached_tokens: int = 0
    consecutive_failures: int = 0

    # Current plan & execution progress
    subgoal_summary: str = "Waiting for initial plan..."
    phases: List[Dict[str, Any]] = field(default_factory=list)
    active_phase_idx: int = -1
    active_phase_progress: float = 0.0  # 0.0 .. 1.0
    completed_phases: List[str] = field(default_factory=list)
    aborted_phase: Optional[str] = None

    # Robot live state
    robot_tcp: Sequence[float] = field(default_factory=lambda: [0.0] * 6)
    gripper_width_m: float = 0.08
    empty_grasp_threshold_m: float = 0.003
    pos_error_m: float = 0.0

    # Belief & receipt
    belief: str = ""
    last_receipt_status: str = "INIT"
    last_receipt_reason: str = ""

    # Episode status & counters
    env_success: bool = False
    strict_finish_success: bool = False
    episode_status: str = "RUNNING"  # "RUNNING" | "RECOVERY" | "SUCCESS" | "FAILED"
    watchdog_saves: int = 0
    lookahead_hits: int = 0
    preview_rejects: int = 0

    # Optional prominent banner overlay on camera pane (e.g. disturbance injection)
    alert_banner: str = ""
    alert_banner_level: str = "alert"  # "alert" | "warn" | "ok" | "prefetch"

    # Optional v5 telemetry, appended to preserve positional v4 construction.
    async_3clock_mode: bool = False
    fast_hz: float = 0.0
    medium_hz: float = 0.0
    slow_hz: float = 0.0
    slow_status: str = ""
    queue_revision: int = 0
    queue_horizon_s: float = 0.0
    v_tcp_mps: float = 0.0
    min_turn_speed_mps: Optional[float] = None
    commit_guard_active: bool = False
    active_anchor_id: str = ""
    anchor_locked: bool = False
    anchor_roi_ms: float = 0.0
    intent_override_text: str = ""
    intent_override_active: bool = False
    stream_abort_ms: Optional[float] = None
    inter_turn_pause_ms: float = 0.0
    ghost_arc_3d: Optional[List[List[float]]] = None
    ghost_target_3d: Optional[List[float]] = None
    locked_target_3d: Optional[List[float]] = None


def _show_clock_strip(state: HUDState) -> bool:
    return state.async_3clock_mode or state.fast_hz > 0 or state.stream_abort_ms is not None


def _fit_text(text: str, font: ImageFont.ImageFont, width: int) -> str:
    """Keep dynamic labels on one line within their pixel budget."""
    text = " ".join(text.splitlines())
    if font.getlength(text) <= width:
        return text
    lo, hi = 0, len(text)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if font.getlength(text[:mid] + "...") <= width:
            lo = mid
        else:
            hi = mid
    return text[:lo] + "..."


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: List[str] = []
    if mono:
        if bold:
            candidates.extend([
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf",
                "C:/Windows/Fonts/consolab.ttf",
            ])
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ])
    else:
        if bold:
            candidates.extend([
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
                "C:/Windows/Fonts/segoeui.ttf",
            ])
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ])

    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _to_pil_rgb(img: Union[np.ndarray, bytes, Image.Image, None], fallback_size: Tuple[int, int]) -> Image.Image:
    if img is None:
        return Image.new("RGB", fallback_size, (20, 27, 45))
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (bytes, bytearray)):
        return Image.open(io.BytesIO(img)).convert("RGB")
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    return Image.fromarray(arr, mode="RGB")


def _find_ffmpeg() -> Optional[str]:
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    for cand in (
        "/usr/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        os.getenv("FFMPEG_BIN", ""),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    radius: int,
    fill: Tuple[int, int, int],
    outline: Optional[Tuple[int, int, int]] = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: Tuple[int, int, int],
    width: int = 2,
    dash_len: float = 8.0,
    gap_len: float = 5.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = float(np.hypot(dx, dy))
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash_len, dist)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=color,
            width=width,
        )
        pos += dash_len + gap_len


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: Tuple[int, int, int],
    width: int = 3,
    head_len: float = 10.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = float(np.hypot(dx, dy))
    if dist < 2.0:
        return
    draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    hlen = min(head_len, dist * 0.45)
    hw = hlen * 0.55
    tip = (x1, y1)
    left = (x1 - ux * hlen + px * hw, y1 - uy * hlen + py * hw)
    right = (x1 - ux * hlen - px * hw, y1 - uy * hlen - py * hw)
    draw.polygon([tip, left, right], fill=color)


class HUDRecorder:
    """Renders 1280x720 split-screen Skydive HUD frames and streams them to an H.264 MP4."""

    WIDTH = 1280
    HEIGHT = 720
    # Left camera viewport geometry
    CAM_X = 16
    CAM_Y = 58
    CAM_W = 704
    CAM_H = 528  # Exact 4:3 aspect ratio matching 640x480!

    def __init__(
        self,
        output_mp4: Optional[Union[str, Path]] = None,
        fps: int = 20,
        snapshot_dir: Optional[Union[str, Path]] = None,
        src_cam_size: Tuple[int, int] = (640, 480),
    ) -> None:
        self.output_mp4 = Path(output_mp4) if output_mp4 else None
        self.fps = int(fps)
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.src_cam_w, self.src_cam_h = src_cam_size

        self.frame_count = 0
        self.last_frame_rgb: Optional[np.ndarray] = None
        self.saved_snapshots: List[str] = []
        self._tcp_trail_3d: List[List[float]] = []

        self._ar_labels: Optional[List[Tuple[int, int, str, Tuple[int, int, int]]]] = None

        # Load fonts once
        self.f_title = _load_font(17, bold=True)
        self.f_h2 = _load_font(13, bold=True)
        self.f_body = _load_font(12, bold=False)
        self.f_body_bold = _load_font(12, bold=True)
        self.f_small = _load_font(11, bold=False)
        self.f_small_bold = _load_font(11, bold=True)
        self.f_mono = _load_font(11, bold=False, mono=True)
        self.f_mono_bold = _load_font(12, bold=True, mono=True)
        self.f_badge = _load_font(14, bold=True)
        self.f_banner = _load_font(16, bold=True)

        self._ffmpeg_proc: Optional[subprocess.Popen[bytes]] = None
        self._imageio_writer: Any = None
        self._cv2_writer: Any = None
        self._writer_backend: str = "none"

        if self.snapshot_dir is not None:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        if self.output_mp4 is not None:
            self.output_mp4.parent.mkdir(parents=True, exist_ok=True)
            self._init_video_writer()

    def _init_video_writer(self) -> None:
        assert self.output_mp4 is not None
        ffmpeg_exe = _find_ffmpeg()
        if ffmpeg_exe:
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
                f"{self.WIDTH}x{self.HEIGHT}",
                "-r",
                str(self.fps),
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
                str(self.output_mp4),
            ]
            try:
                self._ffmpeg_proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self._writer_backend = "ffmpeg:libx264"
                return
            except Exception:
                self._ffmpeg_proc = None

        try:
            import imageio  # type: ignore

            self._imageio_writer = imageio.get_writer(
                str(self.output_mp4),
                fps=self.fps,
                codec="libx264",
                quality=8,
                macro_block_size=16,
            )
            self._writer_backend = "imageio"
            return
        except Exception:
            self._imageio_writer = None

        try:
            import cv2  # type: ignore

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv2_writer = cv2.VideoWriter(
                str(self.output_mp4),
                fourcc,
                float(self.fps),
                (self.WIDTH, self.HEIGHT),
            )
            self._writer_backend = "cv2:mp4v"
        except Exception:
            self._writer_backend = "none"

    def _project_points(
        self,
        pts_3d: Sequence[Sequence[float]],
        project_fn: Optional[Callable[[Any], Any]],
    ) -> List[Optional[Tuple[float, float]]]:
        """Project 3D world/base points to display pixel coords in the left camera pane."""
        if project_fn is None or len(pts_3d) == 0:
            return [None] * len(pts_3d)
        try:
            pts_arr = np.asarray(pts_3d, dtype=np.float64)
            raw = project_fn(pts_arr)
        except Exception:
            # Try point-by-point fallback if project_fn expects single 3D point
            raw = []
            for pt in pts_3d:
                try:
                    raw.append(project_fn(np.asarray(pt, dtype=np.float64)))
                except Exception:
                    raw.append(None)

        out: List[Optional[Tuple[float, float]]] = []
        sx = self.CAM_W / float(self.src_cam_w)
        sy = self.CAM_H / float(self.src_cam_h)

        # Normalize possible return shapes: (N, 2), (N, 3) [u, v, valid/depth], list of tuples, or (uv, valid)
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], (np.ndarray, list)):
            uv_list, valid_list = raw[0], raw[1]
            for uv, ok in zip(uv_list, valid_list):
                if not ok or uv is None or len(uv) < 2:
                    out.append(None)
                else:
                    u, v = float(uv[0]), float(uv[1])
                    if np.isfinite(u) and np.isfinite(v):
                        out.append((self.CAM_X + u * sx, self.CAM_Y + v * sy))
                    else:
                        out.append(None)
            return out

        raw_arr = None
        if isinstance(raw, np.ndarray):
            raw_arr = raw
        elif isinstance(raw, list):
            for item in raw:
                if item is None:
                    out.append(None)
                    continue
                if len(item) >= 3 and isinstance(item[2], (bool, np.bool_)) and not item[2]:
                    out.append(None)
                    continue
                u, v = float(item[0]), float(item[1])
                if np.isfinite(u) and np.isfinite(v):
                    out.append((self.CAM_X + u * sx, self.CAM_Y + v * sy))
                else:
                    out.append(None)
            return out

        if raw_arr is not None:
            if raw_arr.ndim == 1 and raw_arr.shape[0] >= 2:
                raw_arr = raw_arr.reshape(1, -1)
            for row in raw_arr:
                if row.shape[0] >= 3 and row[2] <= 0:
                    out.append(None)
                    continue
                u, v = float(row[0]), float(row[1])
                if np.isfinite(u) and np.isfinite(v):
                    out.append((self.CAM_X + u * sx, self.CAM_Y + v * sy))
                else:
                    out.append(None)
            return out

        return [None] * len(pts_3d)

    def _in_cam_bounds(self, pt: Optional[Tuple[float, float]]) -> bool:
        if pt is None:
            return False
        x, y = pt
        return (
            self.CAM_X - 4 <= x <= self.CAM_X + self.CAM_W + 4
            and self.CAM_Y - 4 <= y <= self.CAM_Y + self.CAM_H + 4
        )

    def render_frame(
        self,
        agentview_img: Union[np.ndarray, bytes, Image.Image, None],
        wrist_img: Union[np.ndarray, bytes, Image.Image, None],
        state: HUDState,
        project_fn: Optional[Callable[[Any], Any]] = None,
    ) -> np.ndarray:
        """Render a single 1280x720 RGB frame as uint8 numpy array."""
        canvas = Image.new("RGB", (self.WIDTH, self.HEIGHT), BG_DARK)
        draw = ImageDraw.Draw(canvas)

        # ------------------------------------------------------------------
        # 1. Top Header Bar (y: 0..46)
        # ------------------------------------------------------------------
        draw.rectangle([0, 0, self.WIDTH, 46], fill=HEADER_BG)
        draw.line([(0, 46), (self.WIDTH, 46)], fill=CARD_BORDER_HI, width=1)

        clocks = state.async_3clock_mode or state.fast_hz > 0
        strip = _show_clock_strip(state)
        override = state.intent_override_active or bool(state.intent_override_text)
        enhanced = (strip or override or state.ghost_arc_3d is not None
                    or state.ghost_target_3d is not None or state.locked_target_3d is not None)

        brand = "SKYDIVE-RUA v5 | 3-CLOCK ASYNC" if clocks else "SKYDIVE-RUA v4 | STREAM"
        brand_end = round(self.f_h2.getlength(brand)) + 36 if clocks else 244
        _draw_rounded_rect(draw, (16, 10, brand_end, 36), radius=6, fill=BLUE_DARK, outline=CYAN, width=1)
        draw.text((25, 16), brand, font=self.f_h2, fill=TEXT_PRIMARY)

        task_txt = state.task_instruction.strip() or "LIBERO 7-DoF Manipulation"
        if len(task_txt) > 60:
            task_txt = task_txt[:57] + "..."
        task_x = brand_end + 12
        title = f"TASK: {task_txt}"
        if enhanced:
            title = _fit_text(title, self.f_title, 898 - task_x)
        draw.text((task_x, 14), title, font=self.f_title, fill=TEXT_PRIMARY)

        # Right-side turn/step/completion timer + status pill
        status_map = {
            "RUNNING": (BLUE_DARK, SKY, "RUNNING"),
            "RECOVERY": (AMBER_DARK, AMBER, "RECOVERY"),
            "SUCCESS": (EMERALD_DARK, EMERALD, "SOLVED"),
            "FAILED": (ROSE_DARK, ROSE, "STOPPED"),
        }
        s_bg, s_fg, s_lbl = status_map.get(state.episode_status, (BLUE_DARK, SKY, state.episode_status))
        _draw_rounded_rect(draw, (1178, 10, 1266, 36), radius=12, fill=s_bg, outline=s_fg, width=2)
        if enhanced:
            draw.text((1222, 23), _fit_text(s_lbl, self.f_h2, 80), anchor="mm", font=self.f_h2, fill=TEXT_PRIMARY)
        else:
            draw.text((1194, 15), s_lbl, font=self.f_h2, fill=TEXT_PRIMARY)

        # Prominent real-time stopwatch & turn/step indicator
        sw_mins = int(state.elapsed_wall_s // 60)
        sw_secs = state.elapsed_wall_s - sw_mins * 60
        meta_str = f"T{state.turn:02d} | STEP {state.sim_step:04d} | {sw_mins:02d}:{sw_secs:05.2f}s"
        _draw_rounded_rect(draw, (910, 10, 1168, 36), radius=6, fill=(15, 23, 42), outline=CARD_BORDER_HI, width=1)
        draw.text((922, 15), meta_str, font=self.f_mono_bold, fill=CYAN)

        # ------------------------------------------------------------------
        # 2. Left Main Pane: Global Camera + 3D Waypoints + Wrist PiP
        # ------------------------------------------------------------------
        cam_pil = _to_pil_rgb(agentview_img, (self.src_cam_w, self.src_cam_h))
        if cam_pil.size != (self.CAM_W, self.CAM_H):
            cam_pil = cam_pil.resize((self.CAM_W, self.CAM_H), Image.Resampling.BILINEAR)
        canvas.paste(cam_pil, (self.CAM_X, self.CAM_Y))

        # Subtle border around main view
        draw.rectangle(
            [self.CAM_X - 1, self.CAM_Y - 1, self.CAM_X + self.CAM_W + 1, self.CAM_Y + self.CAM_H + 1],
            outline=CARD_BORDER_HI,
            width=2,
        )

        # Overlay real SAM3 segmentation mask contours (if supplied separately from camera image)
        self._draw_sam3_masks(canvas, draw, state)

        # In v5 place all camera labels together after drawing the geometry.
        self._ar_labels = [] if enhanced else None
        if enhanced and project_fn is not None:
            self._draw_ghost_path(canvas, state, project_fn)

        # Overlay RGB-D depth-normal affordance vectors (e.g. drawer pull_axis / stove knob)
        self._draw_affordance_vectors(draw, state, project_fn)

        # Overlay Mid-Flight Hot-Swap AR target reticles & live bending C2 OTG arc
        self._draw_otg_arc(canvas, draw, state, project_fn)
        self._draw_hotswap_ar_reticle(canvas, draw, state, project_fn)

        # Overlay glowing 3D planned multi-phase waypoints, vectors & live TCP motion trail
        self._draw_3d_waypoints(canvas, draw, state, project_fn)

        reserved = []
        if enhanced and project_fn is not None:
            reserved = self._draw_targets(canvas, state, project_fn)

        # Top-left camera perception provenance badge
        if not state.sim_oracle_allowed:
            badge_txt = "PURE RGB-D + SAM3 · 0% SIM ORACLE"
            badge_bg, badge_bd, badge_fg = (6, 46, 40), EMERALD, (110, 255, 210)
            badge_w = 308
        else:
            badge_txt = "GLOBAL CAM · ORACLE CEILING + 3D"
            badge_bg, badge_bd, badge_fg = (50, 34, 12), AMBER, AMBER
            badge_w = 298
        badge_y = self.CAM_Y + (66 if override else 10)
        _draw_rounded_rect(
            draw,
            (self.CAM_X + 10, badge_y, self.CAM_X + 10 + badge_w, badge_y + 24),
            radius=5,
            fill=badge_bg,
            outline=badge_bd,
            width=1,
        )
        draw.text(
            (self.CAM_X + 18, badge_y + 6),
            badge_txt,
            font=self.f_small_bold,
            fill=badge_fg,
        )

        # Wrist Camera Picture-in-Picture (top-right corner of global view)
        pip_size = 164
        pip_x = self.CAM_X + self.CAM_W - pip_size - 10
        pip_y = self.CAM_Y + 10
        wrist_pil = _to_pil_rgb(wrist_img, (pip_size, pip_size)).resize(
            (pip_size, pip_size), Image.Resampling.BILINEAR
        )
        draw.rectangle(
            [pip_x - 2, pip_y - 2, pip_x + pip_size + 2, pip_y + pip_size + 20],
            fill=HEADER_BG,
            outline=SKY,
            width=2,
        )
        canvas.paste(wrist_pil, (pip_x, pip_y))
        draw.text((pip_x + 8, pip_y + pip_size + 3), "WRIST CAM (512px)", font=self.f_small_bold, fill=TEXT_PRIMARY)

        if override:
            self._draw_override(canvas, state, pip_x - 10)
        if self._ar_labels is not None:
            self._place_ar_labels(draw, reserved, badge_y + 30, pip_x, pip_y + pip_size + 20, bool(state.alert_banner))
            self._ar_labels = None

        # Prominent alert banner overlay at bottom of camera view if active
        if state.alert_banner:
            b_colors = {
                "alert": (ROSE_DARK, ROSE),
                "warn": (AMBER_DARK, AMBER),
                "ok": (EMERALD_DARK, EMERALD),
                "prefetch": (CYAN_DARK, CYAN),
            }
            bg_c, fg_c = b_colors.get(state.alert_banner_level, (ROSE_DARK, ROSE))
            bx0, by0 = self.CAM_X + 16, self.CAM_Y + self.CAM_H - 48
            bx1, by1 = self.CAM_X + self.CAM_W - 16, self.CAM_Y + self.CAM_H - 10
            _draw_rounded_rect(draw, (bx0, by0, bx1, by1), radius=8, fill=bg_c, outline=fg_c, width=2)
            alert = state.alert_banner[:68]
            if enhanced:
                alert = _fit_text(alert, self.f_banner, bx1 - bx0 - 32)
            draw.text((bx0 + 16, by0 + 10), alert, font=self.f_banner, fill=TEXT_PRIMARY)

        # Left bottom telemetry strip (y: 596..708)
        self._draw_left_footer(draw, state)

        # ------------------------------------------------------------------
        # 3. Right Live Telemetry HUD Pane (x: 736..1266, y: 58..708)
        # ------------------------------------------------------------------
        rx0, rx1 = 736, 1266
        gap = 6 if strip else 10
        y_cursor = 58
        if strip:
            y_cursor = self._draw_clock_strip(canvas, rx0, y_cursor, rx1, state) + gap
        y_cursor = self._draw_routing_gateway_card(draw, rx0, y_cursor, rx1, state)
        y_cursor = self._draw_latency_card(draw, rx0, y_cursor + gap, rx1, state)
        y_cursor = self._draw_phases_card(draw, rx0, y_cursor + gap, rx1, state)
        self._draw_belief_footer_card(draw, rx0, y_cursor + gap, rx1, 708, state)

        arr = np.asarray(canvas, dtype=np.uint8)
        self.last_frame_rgb = arr
        return arr

    def _draw_clock_strip(self, canvas: Image.Image, x: int, y: int, right: int, state: HUDState) -> int:
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rounded_rectangle((x, y, right, y + 58), 8, fill=HEADER_BG + (220,), outline=CARD_BORDER_HI)
        slow = state.slow_status.strip().upper() or "IDLE"
        if state.slow_hz > 0:
            slow += f" {state.slow_hz:g}Hz"
        rates = f"FAST {state.fast_hz:g}Hz | MED ROI {state.medium_hz:g}Hz | SLOW {slow}"
        plan = (f"REV #{state.queue_revision} | HORIZ {state.queue_horizon_s:.1f}s | "
                f"v_tcp {state.v_tcp_mps:.2f} m/s")
        guard = "COMMIT GUARD" if state.commit_guard_active else "FREE FLIGHT"
        guard_color = AMBER if state.commit_guard_active else EMERALD
        abort = f"ABORT {state.stream_abort_ms:.2f}ms" if state.stream_abort_ms is not None else ""
        for top, label, color, chip, accent in (
            (y + 5, rates, CYAN, abort, CYAN),
            (y + 32, plan, TEXT_PRIMARY, guard, guard_color),
        ):
            end = right - 10
            if chip:
                left = end - 134
                draw.rounded_rectangle((left, top, end, top + 21), 6,
                                       fill=accent + (26,), outline=accent)
                if chip == abort:
                    draw.line((left + 6, top + 5, left + 6, top + 16), fill=(247, 87, 184), width=2)
                chip = _fit_text(chip, self.f_mono_bold, 112)
                draw.text((left + 67, top + 11), chip, anchor="mm", font=self.f_mono_bold, fill=accent)
                end = left - 8
            if top == y + 5:
                draw.rounded_rectangle((x + 9, top, end, top + 21), 6, fill=CYAN_DARK + (90,), outline=CYAN_DARK)
            label = _fit_text(label, self.f_mono_bold, end - x - 24)
            draw.text((x + 16, top + 3), label, font=self.f_mono_bold, fill=color)
        return y + 58

    def _draw_override(self, canvas: Image.Image, state: HUDState, right: int) -> None:
        x, y = self.CAM_X + 10, self.CAM_Y + 10
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rounded_rectangle((x, y, right, y + 49), 7, fill=(44, 20, 41, 226), outline=AMBER)
        draw.line((x + 6, y + 8, x + 6, y + 41), fill=(247, 87, 184), width=3)
        title = f"LIVE INTENT OVERRIDE: {state.intent_override_text.strip()}"
        abort = "--" if state.stream_abort_ms is None else f"{state.stream_abort_ms:.2f}"
        detail = f"ABORT {abort}ms | C2 MID-AIR SPLICE | v_tcp={state.v_tcp_mps:.2f} m/s (ZERO STOP)"
        for offset, label, font, color in ((5, title, self.f_badge, AMBER), (27, detail, self.f_mono_bold, TEXT_PRIMARY)):
            draw.text((x + 15, y + offset), _fit_text(label, font, right - x - 24), font=font, fill=color)

    def _draw_ghost_path(self, canvas: Image.Image, state: HUDState, project_fn: Callable) -> None:
        if state.ghost_arc_3d is None or len(state.ghost_arc_3d) < 2:
            return
        points = self._project_points(state.ghost_arc_3d, project_fn)
        camera = canvas.crop((self.CAM_X, self.CAM_Y, self.CAM_X + self.CAM_W, self.CAM_Y + self.CAM_H))
        draw = ImageDraw.Draw(camera, "RGBA")
        # Carry dash phase across sample boundaries, even for subpixel OTG steps.
        phase = 0.0
        visible = []
        for a, b in zip(points, points[1:]):
            if not self._in_cam_bounds(a) or not self._in_cam_bounds(b):
                phase = 0.0
                continue
            assert a is not None and b is not None
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = float(np.hypot(dx, dy))
            if length < 1e-6:
                continue
            visible.append(a)
            pos = -phase
            while pos < length:
                if pos + 9 > 0:
                    t0, t1 = max(0, pos) / length, min(length, pos + 9) / length
                    segment = [(a[0] + dx * t - self.CAM_X, a[1] + dy * t - self.CAM_Y)
                               for t in (t0, t1)]
                    draw.line(segment, fill=CARD_BORDER_HI + (155,), width=5)
                    draw.line(segment, fill=AMBER + (165,), width=2)
                pos += 15
            phase = (phase + length) % 15
        if visible and self._ar_labels is not None:
            canvas.paste(camera, (self.CAM_X, self.CAM_Y))
            x, y = visible[len(visible) // 2]
            self._ar_labels.append((int(x), int(y) - 26, "OLD PATH -> A", AMBER))

    def _draw_targets(
        self, canvas: Image.Image, state: HUDState, project_fn: Callable,
    ) -> List[Tuple[int, int, int, int]]:
        assert self._ar_labels is not None
        reserved = []
        if state.ghost_target_3d is None and state.locked_target_3d is None:
            return reserved
        camera = canvas.crop((self.CAM_X, self.CAM_Y, self.CAM_X + self.CAM_W, self.CAM_Y + self.CAM_H))
        draw = ImageDraw.Draw(camera, "RGBA")
        for live, target in ((False, state.ghost_target_3d), (True, state.locked_target_3d)):
            if target is None or len(target) < 3:
                continue
            points = self._project_points([target[:3]], project_fn)
            if not points or not self._in_cam_bounds(points[0]):
                continue
            px, py = map(round, points[0])
            radius = 24 if live else 19
            reserved.append((px - radius, py - radius, px + radius, py + radius))
            x, y = px - self.CAM_X, py - self.CAM_Y
            if live:
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        corner = [(x + sx * 10, y + sy * 22), (x + sx * 22, y + sy * 22),
                                  (x + sx * 22, y + sy * 10)]
                        draw.line(corner, fill=CYAN_DARK + (150,), width=6)
                        draw.line(corner, fill=CYAN, width=3)
                label = "ROI LOCK" if state.anchor_locked else "ACQUIRING"
                self._ar_labels.insert(0, (px + 28, py - 10, label, CYAN))
            else:
                for angle in range(0, 360, 36):
                    draw.arc((x - 17, y - 17, x + 17, y + 17), angle, angle + 22, fill=AMBER + (185,), width=2)
                self._ar_labels.insert(0, (px + 23, py + 8, "PREV TARGET", AMBER))
        canvas.paste(camera, (self.CAM_X, self.CAM_Y))
        return reserved

    def _place_ar_labels(
        self, draw: ImageDraw.ImageDraw, occupied: List[Tuple[int, int, int, int]],
        top: int, pip_x: int, pip_bottom: int, alert: bool,
    ) -> None:
        """Reserve the wrist inset, banner and alert, then try nearby rows in distance order."""
        assert self._ar_labels is not None
        right = self.CAM_X + self.CAM_W - 6
        bottom = self.CAM_Y + self.CAM_H - (54 if alert else 6)
        occupied.append((pip_x - 2, top, right, pip_bottom))
        for x, y, label, color in self._ar_labels:
            label = _fit_text(label, self.f_small_bold, 185)
            w = round(self.f_small_bold.getlength(label)) + 14
            x = max(self.CAM_X + 6, min(x, right - w))
            y = max(top, min(y, bottom - 20))
            for offset in range(0, bottom - top, 24):
                for row in (y - offset, y + offset):
                    if row < top or row + 20 > bottom:
                        continue
                    if any(x < r + 3 and x + w > l - 3 and row < b + 3 and row + 20 > t - 3
                           for l, t, r, b in occupied):
                        continue
                    box = (x, row, x + w, row + 20)
                    occupied.append(box)
                    _draw_rounded_rect(draw, box, 5, BG_DARK, color)
                    draw.text((x + 7, row + 3), label, font=self.f_small_bold, fill=color)
                    break
                else:
                    continue
                break

    def _draw_sam3_masks(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        state: HUDState,
    ) -> None:
        """Overlay translucent SAM3 mask fills + crisp neon contours on the left camera pane."""
        if not state.sam_masks:
            return
        palette = [CYAN, EMERALD, AMBER, VIOLET, SKY, ORANGE, ROSE]
        sx = self.CAM_W / float(self.src_cam_w)
        sy = self.CAM_H / float(self.src_cam_h)

        try:
            import cv2  # type: ignore
        except Exception:
            cv2 = None

        extracted: List[Tuple[Tuple[int, int, int], List[List[Tuple[float, float]]]]] = []
        for i, m_item in enumerate(state.sam_masks):
            if not isinstance(m_item, dict):
                continue
            obj_id = int(m_item.get("id", i + 1))
            is_fix = bool(m_item.get("is_fixture", False))
            col = SKY if is_fix else palette[(obj_id - 1) % len(palette)]

            polygons: List[List[Tuple[float, float]]] = []
            if m_item.get("contours"):
                for poly in m_item["contours"]:
                    if len(poly) >= 3:
                        polygons.append([(self.CAM_X + float(p[0]) * sx, self.CAM_Y + float(p[1]) * sy) for p in poly])
            elif m_item.get("contour") and len(m_item["contour"]) >= 3:
                polygons.append([
                    (self.CAM_X + float(p[0]) * sx, self.CAM_Y + float(p[1]) * sy)
                    for p in m_item["contour"]
                ])
            elif m_item.get("mask") is not None and cv2 is not None:
                mask_arr = (np.asarray(m_item["mask"]) > 0).astype(np.uint8)
                if mask_arr.ndim == 2 and mask_arr.any():
                    mh, mw = mask_arr.shape
                    msx = self.CAM_W / float(mw)
                    msy = self.CAM_H / float(mh)
                    cnts, _ = cv2.findContours(mask_arr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for cnt in cnts:
                        if cv2.contourArea(cnt) < 25.0:
                            continue
                        pts = cnt.reshape(-1, 2)
                        if len(pts) >= 3:
                            polygons.append([
                                (self.CAM_X + float(p[0]) * msx, self.CAM_Y + float(p[1]) * msy)
                                for p in pts
                            ])
            if polygons:
                extracted.append((col, polygons))

        if not extracted:
            return

        overlay_rgba = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        ov_draw = ImageDraw.Draw(overlay_rgba)
        for col, polygons in extracted:
            fill_rgba = (col[0], col[1], col[2], 36)
            for poly in polygons:
                ov_draw.polygon(poly, fill=fill_rgba)

        blended = Image.alpha_composite(canvas.convert("RGBA"), overlay_rgba).convert("RGB")
        canvas.paste(blended)

        for col, polygons in extracted:
            for poly in polygons:
                draw.line(poly + [poly[0]], fill=col, width=2)

    def _draw_affordance_vectors(
        self,
        draw: ImageDraw.ImageDraw,
        state: HUDState,
        project_fn: Optional[Callable[[Any], Any]],
    ) -> None:
        """Render 3D RGB-D surface-normal pull/push axis arrows on articulated handles."""
        if project_fn is None or not state.affordance_vectors:
            return
        for vec in state.affordance_vectors:
            origin = vec.get("origin_3d")
            direction = vec.get("dir_3d")
            if origin is None or direction is None or len(origin) < 3 or len(direction) < 3:
                continue
            p0 = np.asarray(origin[:3], dtype=np.float64)
            d = np.asarray(direction[:3], dtype=np.float64)
            norm = float(np.linalg.norm(d))
            if norm < 1e-6:
                continue
            scale = float(vec.get("length_m", 0.14))
            p1 = p0 + (d / norm) * scale
            pts_px = self._project_points([p0.tolist(), p1.tolist()], project_fn)
            if self._in_cam_bounds(pts_px[0]) and self._in_cam_bounds(pts_px[1]):
                assert pts_px[0] is not None and pts_px[1] is not None
                col = tuple(vec.get("color", (34, 211, 238)))
                _draw_arrow(draw, pts_px[0], pts_px[1], col, width=4, head_len=13.0)
                lbl = str(vec.get("label", "PULL AXIS"))[:20]
                lx = int(np.clip(pts_px[1][0] + 6, self.CAM_X + 6, self.CAM_X + self.CAM_W - 140))
                ly = int(np.clip(pts_px[1][1] - 12, self.CAM_Y + 38, self.CAM_Y + self.CAM_H - 22))
                if self._ar_labels is not None:
                    self._ar_labels.append((lx, ly, lbl, col))
                else:
                    _draw_rounded_rect(draw, (lx, ly, lx + 128, ly + 18), radius=4, fill=(11, 17, 32), outline=col, width=1)
                    draw.text((lx + 6, ly + 2), lbl, font=self.f_small_bold, fill=col)

    def _draw_otg_arc(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        state: HUDState,
        project_fn: Optional[Callable[[Any], Any]],
    ) -> None:
        """Render the live bending C2 velocity-continuous OTG future curve (`otg.preview_arc`)."""
        if project_fn is None or not state.otg_arc_3d or len(state.otg_arc_3d) < 2:
            return
        pts_3d = [[float(p[0]), float(p[1]), float(p[2])] for p in state.otg_arc_3d if len(p) >= 3]
        if len(pts_3d) < 2:
            return
        proj = self._project_points(pts_3d, project_fn)
        valid_px = [p for p in proj if self._in_cam_bounds(p)]
        if len(valid_px) < 2:
            return

        glow = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        if self._ar_labels is not None:
            # Draw complete layers so dense samples never paint halo over the core.
            gd.line(valid_px, fill=CYAN + (58,), width=11, joint="curve")
            gd.line(valid_px, fill=CYAN + (210,), width=6, joint="curve")
            gd.line(valid_px, fill=(224, 252, 255, 235), width=2, joint="curve")
        else:
            for i in range(len(valid_px) - 1):
                p0, p1 = valid_px[i], valid_px[i + 1]
                assert p0 is not None and p1 is not None
                gd.line([p0, p1], fill=(34, 211, 238, 125), width=8)
                gd.line([p0, p1], fill=(224, 252, 255, 220), width=3)
        blended = Image.alpha_composite(canvas.convert("RGBA"), glow).convert("RGB")
        canvas.paste(blended)
        if len(valid_px) >= 2 and valid_px[-2] is not None and valid_px[-1] is not None:
            _draw_arrow(draw, valid_px[-2], valid_px[-1], CYAN, width=3, head_len=11.0)

    def _draw_hotswap_ar_reticle(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        state: HUDState,
        project_fn: Optional[Callable[[Any], Any]],
    ) -> None:
        """Render Skydive-style Mid-Flight Hot-Swap AR reticles (ghost old target -> glowing cyan lock)."""
        if project_fn is None or (state.hotswap_old_pt_3d is None and state.hotswap_new_pt_3d is None):
            return
        pts: List[List[float]] = []
        idx_old = -1
        idx_new = -1
        if state.hotswap_old_pt_3d is not None and len(state.hotswap_old_pt_3d) >= 3:
            idx_old = len(pts)
            pts.append([float(state.hotswap_old_pt_3d[0]), float(state.hotswap_old_pt_3d[1]), float(state.hotswap_old_pt_3d[2])])
        if state.hotswap_new_pt_3d is not None and len(state.hotswap_new_pt_3d) >= 3:
            idx_new = len(pts)
            pts.append([float(state.hotswap_new_pt_3d[0]), float(state.hotswap_new_pt_3d[1]), float(state.hotswap_new_pt_3d[2])])
        if not pts:
            return

        proj = self._project_points(pts, project_fn)
        p_old = proj[idx_old] if idx_old >= 0 else None
        p_new = proj[idx_new] if idx_new >= 0 else None

        if self._in_cam_bounds(p_old):
            assert p_old is not None
            ox, oy = p_old
            draw.ellipse([ox - 16, oy - 16, ox + 16, oy + 16], outline=AMBER, width=2)
            draw.line([(ox - 8, oy - 8), (ox + 8, oy + 8)], fill=AMBER, width=2)
            draw.line([(ox - 8, oy + 8), (ox + 8, oy - 8)], fill=AMBER, width=2)

        if self._in_cam_bounds(p_old) and self._in_cam_bounds(p_new):
            assert p_old is not None and p_new is not None
            _draw_dashed_line(draw, p_old, p_new, CYAN, width=3, dash_len=7.0, gap_len=4.0)
            _draw_arrow(draw, p_old, p_new, CYAN, width=2, head_len=12.0)

        if self._in_cam_bounds(p_new):
            assert p_new is not None
            nx, ny = p_new
            # Glowing double AR lock ring
            glow = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
            gd = ImageDraw.Draw(glow)
            gd.ellipse([nx - 24, ny - 24, nx + 24, ny + 24], fill=(34, 211, 238, 38), outline=(34, 211, 238, 180), width=3)
            blended = Image.alpha_composite(canvas.convert("RGBA"), glow).convert("RGB")
            canvas.paste(blended)
            draw.ellipse([nx - 17, ny - 17, nx + 17, ny + 17], outline=CYAN, width=2)
            draw.line([(nx - 24, ny), (nx - 10, ny)], fill=TEXT_PRIMARY, width=2)
            draw.line([(nx + 10, ny), (nx + 24, ny)], fill=TEXT_PRIMARY, width=2)
            draw.line([(nx, ny - 24), (nx, ny - 10)], fill=TEXT_PRIMARY, width=2)
            draw.line([(nx, ny + 10), (nx, ny + 24)], fill=TEXT_PRIMARY, width=2)

            if state.hotswap_label:
                lbl = state.hotswap_label[:30]
                lx = int(np.clip(nx + 22, self.CAM_X + 8, self.CAM_X + self.CAM_W - 210))
                ly = int(np.clip(ny - 24, self.CAM_Y + 40, self.CAM_Y + self.CAM_H - 26))
                if self._ar_labels is not None:
                    self._ar_labels.append((lx, ly, lbl, CYAN))
                else:
                    _draw_rounded_rect(draw, (lx, ly, lx + 200, ly + 20), radius=5, fill=CYAN_DARK, outline=CYAN, width=2)
                    draw.text((lx + 7, ly + 3), lbl, font=self.f_small_bold, fill=TEXT_PRIMARY)

    def _draw_3d_waypoints(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        state: HUDState,
        project_fn: Optional[Callable[[Any], Any]],
    ) -> None:
        if project_fn is None:
            return
        pts_3d: List[List[float]] = []
        has_tcp = len(state.robot_tcp) >= 3
        if has_tcp:
            cur_xyz = [float(state.robot_tcp[0]), float(state.robot_tcp[1]), float(state.robot_tcp[2])]
            pts_3d.append(cur_xyz)
            if not self._tcp_trail_3d or float(np.linalg.norm(np.asarray(cur_xyz) - np.asarray(self._tcp_trail_3d[-1]))) > 0.003:
                self._tcp_trail_3d.append(cur_xyz)
                if len(self._tcp_trail_3d) > 48:
                    self._tcp_trail_3d = self._tcp_trail_3d[-48:]

        # Draw luminous fading TCP trail ribbon in 3D space
        if len(self._tcp_trail_3d) >= 2:
            trail_px = self._project_points(self._tcp_trail_3d, project_fn)
            glow_ov = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
            g_draw = ImageDraw.Draw(glow_ov)
            n_tr = len(trail_px)
            for ti in range(n_tr - 1):
                pa, pb = trail_px[ti], trail_px[ti + 1]
                if self._in_cam_bounds(pa) and self._in_cam_bounds(pb):
                    assert pa is not None and pb is not None
                    frac = (ti + 1) / float(n_tr)
                    alpha_outer = int(20 + 90 * frac)
                    alpha_core = int(40 + 185 * frac)
                    g_draw.line([pa, pb], fill=(34, 211, 238, alpha_outer), width=max(2, int(6 * frac)))
                    g_draw.line([pa, pb], fill=(186, 248, 255, alpha_core), width=max(1, int(2 * frac)))
            blended = Image.alpha_composite(canvas.convert("RGBA"), glow_ov).convert("RGB")
            canvas.paste(blended)

        phase_pts_indices: List[int] = []
        for ph in state.phases:
            pose = ph.get("tcp_pose")
            if pose is not None and len(pose) >= 3:
                phase_pts_indices.append(len(pts_3d))
                pts_3d.append([float(pose[0]), float(pose[1]), float(pose[2])])
            else:
                phase_pts_indices.append(-1)

        if not pts_3d:
            return

        projected = self._project_points(pts_3d, project_fn)
        tcp_px = projected[0] if has_tcp else None

        # Draw soft neon glow halo underneath planned trajectory segments
        halo_ov = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (0, 0, 0, 0))
        h_draw = ImageDraw.Draw(halo_ov)
        h_prev = tcp_px
        has_halo = False
        for idx, ph in enumerate(state.phases):
            p_i = phase_pts_indices[idx]
            if p_i < 0:
                continue
            cur_px = projected[p_i]
            if h_prev is not None and self._in_cam_bounds(h_prev) and self._in_cam_bounds(cur_px):
                assert cur_px is not None
                pname = str(ph.get("name", "move")).lower()
                col = PHASE_COLORS.get(pname, SKY)
                if idx >= state.active_phase_idx:
                    h_draw.line([h_prev, cur_px], fill=(col[0], col[1], col[2], 95), width=7)
                    has_halo = True
            h_prev = cur_px
        if has_halo:
            blended_h = Image.alpha_composite(canvas.convert("RGBA"), halo_ov).convert("RGB")
            canvas.paste(blended_h)

        # Draw live TCP crosshair
        if self._in_cam_bounds(tcp_px):
            assert tcp_px is not None
            tx, ty = tcp_px
            draw.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], outline=TEXT_PRIMARY, width=2)
            draw.line([(tx - 11, ty), (tx + 11, ty)], fill=CYAN, width=2)
            draw.line([(tx, ty - 11), (tx, ty + 11)], fill=CYAN, width=2)

        prev_px = tcp_px
        for idx, ph in enumerate(state.phases):
            p_i = phase_pts_indices[idx]
            if p_i < 0:
                continue
            cur_px = projected[p_i]
            if not self._in_cam_bounds(cur_px):
                prev_px = cur_px
                continue
            assert cur_px is not None
            pname = str(ph.get("name", "move")).lower()
            col = PHASE_COLORS.get(pname, SKY)
            is_done = idx < state.active_phase_idx
            is_active = idx == state.active_phase_idx
            is_aborted = state.aborted_phase is not None and pname == state.aborted_phase and idx == state.active_phase_idx

            if prev_px is not None and self._in_cam_bounds(prev_px):
                if is_active:
                    _draw_arrow(draw, prev_px, cur_px, col, width=3, head_len=11.0)
                elif is_done:
                    _draw_dashed_line(draw, prev_px, cur_px, (120, 140, 165), width=2)
                else:
                    _draw_arrow(draw, prev_px, cur_px, col, width=2, head_len=9.0)

            cx, cy = cur_px
            if is_aborted:
                draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=ROSE_DARK, outline=ROSE, width=3)
            elif is_active:
                # Double glowing ring for active waypoint
                draw.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], outline=TEXT_PRIMARY, width=2)
                draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=col, outline=BG_DARK, width=2)
            elif is_done:
                draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=EMERALD_DARK, outline=EMERALD, width=2)
            else:
                draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=col, outline=BG_DARK, width=2)

            # Label pill slightly offset so overlapping vertical waypoints remain readable
            off_x = 12 if idx % 2 == 0 else -90
            off_y = -18 - (idx % 2) * 14
            lx = int(np.clip(cx + off_x, self.CAM_X + 6, self.CAM_X + self.CAM_W - 96))
            ly = int(np.clip(cy + off_y, self.CAM_Y + 38, self.CAM_Y + self.CAM_H - 24))
            tag = f"{idx + 1}:{pname[:8]}"
            if self._ar_labels is not None:
                self._ar_labels.append((lx, ly, tag, col))
            else:
                _draw_rounded_rect(draw, (lx, ly, lx + 86, ly + 18), radius=4, fill=(11, 17, 32), outline=col, width=1)
                draw.text((lx + 5, ly + 2), tag, font=self.f_small_bold, fill=TEXT_PRIMARY)

            prev_px = cur_px

    def _draw_left_footer(self, draw: ImageDraw.ImageDraw, state: HUDState) -> None:
        x0, y0, x1, y1 = 16, 596, 720, 708
        _draw_rounded_rect(draw, (x0, y0, x1, y1), radius=8, fill=CARD_BG, outline=CARD_BORDER, width=1)

        # Row 1: TCP Pose + Pos Error
        tcp = list(state.robot_tcp) + [0.0] * 6
        tcp_str = (
            f"TCP  x={tcp[0]:+.3f}  y={tcp[1]:+.3f}  z={tcp[2]:+.3f} m   |   "
            f"rpy=[{tcp[3]:+.2f}, {tcp[4]:+.2f}, {tcp[5]:+.2f}] rad   |   err={state.pos_error_m*1000:.1f}mm"
        )
        draw.text((x0 + 12, y0 + 10), tcp_str, font=self.f_mono_bold, fill=TEXT_PRIMARY)

        # Row 2: Gripper width bar with EMPTY_GRASP threshold line
        gx0, gy0, gx1, gy1 = x0 + 12, y0 + 36, x0 + 400, y0 + 54
        draw.text((gx0, gy0 - 1), "GRIPPER", font=self.f_small_bold, fill=TEXT_SECONDARY)
        bar_x0, bar_x1 = gx0 + 66, gx1
        _draw_rounded_rect(draw, (bar_x0, gy0, bar_x1, gy1), radius=4, fill=(30, 41, 59), outline=CARD_BORDER_HI)
        max_w = 0.085
        frac = float(np.clip(state.gripper_width_m / max_w, 0.0, 1.0))
        fill_w = max(2, int((bar_x1 - bar_x0) * frac))
        bar_col = ROSE if state.gripper_width_m < state.empty_grasp_threshold_m else EMERALD
        _draw_rounded_rect(draw, (bar_x0, gy0, bar_x0 + fill_w, gy1), radius=4, fill=bar_col)
        # Red threshold tick
        th_x = bar_x0 + int((bar_x1 - bar_x0) * min(1.0, state.empty_grasp_threshold_m / max_w))
        draw.line([(th_x, gy0 - 3), (th_x, gy1 + 3)], fill=ROSE, width=2)

        draw.text(
            (bar_x1 + 12, gy0 + 1),
            f"{state.gripper_width_m*1000:4.1f} mm  (empty < {state.empty_grasp_threshold_m*1000:.1f}mm)",
            font=self.f_mono,
            fill=TEXT_SECONDARY,
        )

        # Row 3: Phase vector color legend + counters
        legend_items = [
            ("approach", SKY),
            ("descend", AMBER),
            ("grasp", EMERALD),
            ("lift", VIOLET),
            ("release", ROSE),
        ]
        lx = x0 + 12
        ly = y0 + 74
        draw.text((lx, ly), "3D PHASES:", font=self.f_small_bold, fill=TEXT_MUTED)
        lx += 78
        for name, col in legend_items:
            draw.ellipse([lx, ly + 2, lx + 10, ly + 12], fill=col)
            draw.text((lx + 14, ly), name, font=self.f_small, fill=TEXT_SECONDARY)
            lx += 76

        # Counters at bottom-right of footer
        cnt_txt = (
            f"WD Saves: {state.watchdog_saves} | Prefetch: {state.lookahead_hits} "
            f"| HotSwaps: {state.hotswap_count} | Preview Rej: {state.preview_rejects}"
        )
        draw.text((x0 + 12, y0 + 91), cnt_txt, font=self.f_mono, fill=TEXT_MUTED)

    def _draw_routing_gateway_card(
        self,
        draw: ImageDraw.ImageDraw,
        x0: int,
        y0: int,
        x1: int,
        state: HUDState,
    ) -> int:
        h = 122
        y1 = y0 + h
        _draw_rounded_rect(draw, (x0, y0, x1, y1), radius=8, fill=CARD_BG, outline=CARD_BORDER, width=1)
        draw.text((x0 + 12, y0 + 8), "ROUTING & ADMISSION GATEWAY", font=self.f_small_bold, fill=TEXT_MUTED)

        # Routing badge (3-tier: minimal/none -> low -> high)
        eff = str(state.reasoning_effort).lower()
        if eff == "high":
            r_bg, r_fg, r_txt = AMBER_DARK, AMBER, "ESCALATE · Astra-high"
        elif eff in ("minimal", "none"):
            r_bg, r_fg, r_txt = CYAN_DARK, CYAN, f"TURBO · Astra-{eff}"
        else:
            r_bg, r_fg, r_txt = EMERALD_DARK, EMERALD, "FAST · Astra-low"
        _draw_rounded_rect(draw, (x0 + 12, y0 + 28, x0 + 236, y0 + 60), radius=7, fill=r_bg, outline=r_fg, width=2)
        draw.text((x0 + 24, y0 + 36), r_txt, font=self.f_badge, fill=TEXT_PRIMARY)

        # Prompt cache & failure stats next to routing badge
        cache_pct = (100.0 * state.cached_tokens / state.prompt_tokens) if state.prompt_tokens > 0 else 0.0
        draw.text(
            (x0 + 248, y0 + 30),
            f"Cache: {cache_pct:4.0f}% ({state.cached_tokens}/{state.prompt_tokens})",
            font=self.f_mono,
            fill=CYAN if cache_pct >= 50 else TEXT_SECONDARY,
        )
        draw.text(
            (x0 + 248, y0 + 46),
            f"Consec Fails: {state.consecutive_failures}  |  Lookahead: {'ON' if state.lookahead_active else 'IDLE'}",
            font=self.f_mono,
            fill=AMBER if state.consecutive_failures > 0 else TEXT_SECONDARY,
        )

        # Gateway status bar
        gw_styles = {
            "ok": (EMERALD_DARK, EMERALD),
            "info": (BLUE_DARK, SKY),
            "warn": (AMBER_DARK, AMBER),
            "alert": (ROSE_DARK, ROSE),
            "prefetch": (CYAN_DARK, CYAN),
        }
        g_bg, g_fg = gw_styles.get(state.gateway_level, (BLUE_DARK, SKY))
        pulse_w = 3 if state.gateway_level in ("alert", "prefetch") else 2
        _draw_rounded_rect(draw, (x0 + 12, y0 + 68, x1 - 12, y0 + 110), radius=6, fill=g_bg, outline=g_fg, width=pulse_w)
        gw_main = state.gateway_status[:48]
        draw.text((x0 + 22, y0 + 74), gw_main, font=self.f_h2, fill=TEXT_PRIMARY)
        if state.gateway_detail:
            draw.text((x0 + 22, y0 + 91), state.gateway_detail[:64], font=self.f_small, fill=TEXT_PRIMARY)

        return y1

    def _draw_latency_card(
        self,
        draw: ImageDraw.ImageDraw,
        x0: int,
        y0: int,
        x1: int,
        state: HUDState,
    ) -> int:
        h = 158
        y1 = y0 + h
        _draw_rounded_rect(draw, (x0, y0, x1, y1), radius=8, fill=CARD_BG, outline=CARD_BORDER, width=1)
        draw.text((x0 + 12, y0 + 8), "LIVE LATENCY BUDGET (ms)", font=self.f_small_bold, fill=TEXT_MUTED)

        # Visible pause highlight chip on top-right of card
        vp_col = EMERALD if state.visible_pause_ms <= 2000 else (AMBER if state.visible_pause_ms <= 3500 else ROSE)
        pause_x = x1 - (204 if _show_clock_strip(state) else 190)
        _draw_rounded_rect(draw, (pause_x, y0 + 5, x1 - 12, y0 + 26), radius=5, fill=(15, 23, 42), outline=vp_col, width=1)
        draw.text(
            (pause_x + 8, y0 + 9),
            f"VISIBLE PAUSE: {state.visible_pause_ms:6.0f} ms",
            font=self.f_mono_bold,
            fill=vp_col,
        )

        total_overlap_ms = state.lookahead_hidden_ms + state.decode_hidden_ms
        overlap_lbl = "Stream+LA Saved" if state.decode_hidden_ms > 0 else "Lookahead Saved"
        vlm_lbl = f"{state.vlm_wall_ms:5.0f} ms  (TTFA {state.ttfa_ms:.0f})" if state.ttfa_ms > 0 else f"{state.vlm_wall_ms:5.0f} ms  (TTFT {state.vlm_ttft_ms:.0f})"
        rows = [
            ("Perception 3D", state.perception_ms, 350.0, SKY, f"{state.perception_ms:5.1f} ms"),
            ("GW Preview", state.preview_ms, 25.0, EMERALD, f"{state.preview_ms:5.1f} ms  (<=15)"),
            ("VLM Wall", state.vlm_wall_ms, 5000.0, BLUE, vlm_lbl),
            (overlap_lbl, total_overlap_ms, 2500.0, CYAN, f"-{total_overlap_ms:4.0f} ms  overlap"),
            ("Visible Pause", state.visible_pause_ms, 4000.0, vp_col, f"{state.visible_pause_ms:5.0f} ms  net"),
        ]

        ry = y0 + 34
        bar_x0 = x0 + 126
        bar_x1 = x1 - 142
        for label, val, vmax, col, readout in rows:
            draw.text((x0 + 12, ry + 2), label, font=self.f_small_bold, fill=TEXT_SECONDARY)
            _draw_rounded_rect(draw, (bar_x0, ry + 2, bar_x1, ry + 16), radius=3, fill=(30, 41, 59))
            frac = float(np.clip(val / max(vmax, 1.0), 0.0, 1.0))
            bw = int((bar_x1 - bar_x0) * frac)
            if bw > 2:
                _draw_rounded_rect(draw, (bar_x0, ry + 2, bar_x0 + bw, ry + 16), radius=3, fill=col)
            draw.text((bar_x1 + 8, ry + 2), readout, font=self.f_mono, fill=TEXT_PRIMARY)
            ry += 24

        return y1

    def _draw_phases_card(
        self,
        draw: ImageDraw.ImageDraw,
        x0: int,
        y0: int,
        x1: int,
        state: HUDState,
    ) -> int:
        h = 166
        y1 = y0 + h
        _draw_rounded_rect(draw, (x0, y0, x1, y1), radius=8, fill=CARD_BG, outline=CARD_BORDER, width=1)
        draw.text((x0 + 12, y0 + 8), "SUBGOAL & MULTI-PHASE TRAJECTORY", font=self.f_small_bold, fill=TEXT_MUTED)

        sg = state.subgoal_summary.strip() or "(idle)"
        if len(sg) > 64:
            sg = sg[:61] + "..."
        if _show_clock_strip(state):
            sg = _fit_text(sg, self.f_body_bold, x1 - x0 - 24)
        draw.text((x0 + 12, y0 + 26), sg, font=self.f_body_bold, fill=TEXT_PRIMARY)

        py = y0 + 50
        if not state.phases:
            draw.text((x0 + 16, py + 8), "No active trajectory phases.", font=self.f_small, fill=TEXT_MUTED)
        elif len(state.phases) <= 4:
            for idx, ph in enumerate(state.phases[:4]):
                pname = str(ph.get("name", "move"))
                pose = ph.get("tcp_pose", [0.0] * 6)
                grip = float(ph.get("gripper", 1.0))
                expect_h = bool(ph.get("expect_holding", False))
                col = PHASE_COLORS.get(pname.lower(), SKY)

                is_aborted = state.aborted_phase is not None and idx == state.active_phase_idx
                is_skipped = state.aborted_phase is not None and idx > state.active_phase_idx
                is_done = idx < state.active_phase_idx
                is_active = idx == state.active_phase_idx and not is_aborted

                if is_aborted:
                    badge_txt, badge_col = "ABORT", ROSE
                elif is_skipped:
                    badge_txt, badge_col = "SKIP ", (180, 90, 110)
                elif is_done:
                    badge_txt, badge_col = "DONE ", EMERALD
                elif is_active:
                    badge_txt, badge_col = f"{int(state.active_phase_progress * 100):3d}% ", CYAN
                else:
                    badge_txt, badge_col = "WAIT ", TEXT_MUTED

                row_bg = (23, 33, 52) if is_active else (15, 23, 42)
                row_outline = col if is_active else (ROSE if is_aborted else CARD_BORDER)
                _draw_rounded_rect(draw, (x0 + 12, py, x1 - 12, py + 24), radius=4, fill=row_bg, outline=row_outline, width=1)

                draw.text((x0 + 18, py + 5), badge_txt, font=self.f_mono_bold, fill=badge_col)
                draw.ellipse([x0 + 66, py + 7, x0 + 76, py + 17], fill=col)
                if _show_clock_strip(state):
                    pname = _fit_text(pname, self.f_mono_bold, 74)
                draw.text((x0 + 82, py + 5), f"{idx + 1}.{pname:<8s}", font=self.f_mono_bold, fill=TEXT_PRIMARY)

                pose_str = f"({pose[0]:+.2f},{pose[1]:+.2f},{pose[2]:+.2f})" if len(pose) >= 3 else ""
                g_str = "CLOSE" if grip < 0.5 else "OPEN "
                wd_str = " [WD]" if expect_h else ""
                draw.text((x0 + 178, py + 5), f"{pose_str}  G:{g_str}{wd_str}", font=self.f_mono, fill=TEXT_SECONDARY)
                py += 28
        else:
            # Compact 2-column x 4-row grid (shows active 8-phase window for 9..16 phase multi-object macros!)
            col_w = (x1 - x0 - 30) // 2
            n_tot = len(state.phases)
            win_start = 0
            if n_tot > 8 and state.active_phase_idx >= 8:
                win_start = min(n_tot - 8, (state.active_phase_idx // 8) * 8)
            visible_slice = state.phases[win_start : win_start + 8]
            for local_i, ph in enumerate(visible_slice):
                idx = win_start + local_i
                c_i = local_i // 4
                r_i = local_i % 4
                cx0 = x0 + 12 + c_i * (col_w + 6)
                cx1 = cx0 + col_w
                ry = y0 + 50 + r_i * 28

                pname = str(ph.get("name", "move"))
                grip = float(ph.get("gripper", 1.0))
                expect_h = bool(ph.get("expect_holding", False))
                col = PHASE_COLORS.get(pname.lower(), SKY)

                is_aborted = state.aborted_phase is not None and idx == state.active_phase_idx
                is_skipped = state.aborted_phase is not None and idx > state.active_phase_idx
                is_done = idx < state.active_phase_idx
                is_active = idx == state.active_phase_idx and not is_aborted

                if is_aborted:
                    badge_txt, badge_col = "ABRT", ROSE
                elif is_skipped:
                    badge_txt, badge_col = "SKIP", (180, 90, 110)
                elif is_done:
                    badge_txt, badge_col = "DONE", EMERALD
                elif is_active:
                    badge_txt, badge_col = f"{int(state.active_phase_progress * 100):3d}%", CYAN
                else:
                    badge_txt, badge_col = "WAIT", TEXT_MUTED

                row_bg = (23, 33, 52) if is_active else (15, 23, 42)
                row_outline = col if is_active else (ROSE if is_aborted else CARD_BORDER)
                _draw_rounded_rect(draw, (cx0, ry, cx1, ry + 24), radius=4, fill=row_bg, outline=row_outline, width=1)
                draw.text((cx0 + 6, ry + 5), badge_txt, font=self.f_mono_bold, fill=badge_col)
                draw.ellipse([cx0 + 42, ry + 7, cx0 + 50, ry + 15], fill=col)
                g_ch = "C" if grip < 0.5 else "O"
                wd_ch = "*" if expect_h else ""
                draw.text((cx0 + 56, ry + 5), f"{idx + 1}.{pname[:8]:<8s} [{g_ch}{wd_ch}]", font=self.f_mono_bold, fill=TEXT_PRIMARY)

        return y1

    def _draw_belief_footer_card(
        self,
        draw: ImageDraw.ImageDraw,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        state: HUDState,
    ) -> None:
        _draw_rounded_rect(draw, (x0, y0, x1, y1), radius=8, fill=CARD_BG, outline=CARD_BORDER, width=1)
        draw.text((x0 + 12, y0 + 8), "BELIEF BOARD (B_t) & EPISODE STATUS", font=self.f_small_bold, fill=TEXT_MUTED)

        # Env success indicator pill on top-right
        if state.env_success:
            _draw_rounded_rect(draw, (x1 - 165, y0 + 5, x1 - 12, y0 + 25), radius=5, fill=EMERALD_DARK, outline=EMERALD, width=1)
            draw.text((x1 - 155, y0 + 9), "LIBERO SUCCESS: YES", font=self.f_small_bold, fill=TEXT_PRIMARY)
        else:
            _draw_rounded_rect(draw, (x1 - 165, y0 + 5, x1 - 12, y0 + 25), radius=5, fill=(30, 41, 59), outline=CARD_BORDER_HI, width=1)
            draw.text((x1 - 155, y0 + 9), "LIBERO SUCCESS: NO", font=self.f_small_bold, fill=TEXT_SECONDARY)

        belief_txt = (state.belief or "(no belief yet)").replace("\n", " ").strip()
        rows = min(5, (y1 - y0 - 54) // 17)
        wrapped = textwrap.wrap(belief_txt, width=68)[:rows]
        by = y0 + 30
        for line in wrapped:
            if rows < 5:
                line = _fit_text(line, self.f_body, x1 - x0 - 24)
            draw.text((x0 + 12, by), line, font=self.f_body, fill=TEXT_PRIMARY)
            by += 17

        # Last receipt line near bottom
        rcpt_y = max(by + 6, y1 - 38)
        if rcpt_y < y1 - 14:
            rcpt_col = ROSE if "EARLY_STOP" in state.last_receipt_status or "REJECT" in state.last_receipt_status else TEXT_SECONDARY
            rcpt_txt = f"Receipt [{state.last_receipt_status}]: {state.last_receipt_reason}" if state.last_receipt_reason else f"Receipt: {state.last_receipt_status}"
            draw.text((x0 + 12, rcpt_y), rcpt_txt[:74], font=self.f_mono, fill=rcpt_col)

    def add_frame(
        self,
        agentview_img: Union[np.ndarray, bytes, Image.Image, None],
        wrist_img: Union[np.ndarray, bytes, Image.Image, None],
        state: HUDState,
        project_fn: Optional[Callable[[Any], Any]] = None,
        repeat: int = 1,
    ) -> np.ndarray:
        """Render frame and write it `repeat` times to the video stream."""
        rgb = self.render_frame(agentview_img, wrist_img, state, project_fn=project_fn)
        for _ in range(max(1, int(repeat))):
            self._write_rgb(rgb)
            self.frame_count += 1
        return rgb

    def _write_rgb(self, rgb: np.ndarray) -> None:
        if self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
            try:
                self._ffmpeg_proc.stdin.write(rgb.tobytes())
                return
            except BrokenPipeError:
                pass
        if self._imageio_writer is not None:
            self._imageio_writer.append_data(rgb)
            return
        if self._cv2_writer is not None:
            import cv2  # type: ignore

            self._cv2_writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def save_snapshot(self, name: str, rgb: Optional[np.ndarray] = None) -> Optional[str]:
        """Save a crisp PNG snapshot of the current (or supplied) HUD frame."""
        frame = rgb if rgb is not None else self.last_frame_rgb
        if frame is None:
            return None
        out_dir = self.snapshot_dir or (self.output_mp4.parent if self.output_mp4 else Path("."))
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = name if name.endswith(".png") else f"{name}.png"
        out_path = out_dir / fname
        Image.fromarray(frame, mode="RGB").save(out_path)
        self.saved_snapshots.append(str(out_path))
        return str(out_path)

    def close(self) -> Dict[str, Any]:
        """Finalize MP4 encoding and return artifact verification info."""
        stderr_txt = ""
        if self._ffmpeg_proc is not None:
            try:
                if self._ffmpeg_proc.stdin is not None:
                    try:
                        self._ffmpeg_proc.stdin.flush()
                    except Exception:
                        pass
                    try:
                        self._ffmpeg_proc.stdin.close()
                    except Exception:
                        pass
                self._ffmpeg_proc.wait(timeout=60)
                if self._ffmpeg_proc.stderr is not None:
                    err = self._ffmpeg_proc.stderr.read()
                    stderr_txt = err.decode("utf-8", errors="ignore") if err else ""
                    self._ffmpeg_proc.stderr.close()
            except Exception as exc:
                stderr_txt = str(exc)
                try:
                    self._ffmpeg_proc.kill()
                except Exception:
                    pass
            self._ffmpeg_proc = None

        if self._imageio_writer is not None:
            try:
                self._imageio_writer.close()
            except Exception:
                pass
            self._imageio_writer = None

        if self._cv2_writer is not None:
            try:
                self._cv2_writer.release()
            except Exception:
                pass
            self._cv2_writer = None

        file_bytes = 0
        if self.output_mp4 and self.output_mp4.exists():
            file_bytes = self.output_mp4.stat().st_size

        return {
            "output_mp4": str(self.output_mp4) if self.output_mp4 else None,
            "backend": self._writer_backend,
            "frame_count": self.frame_count,
            "fps": self.fps,
            "duration_s": round(self.frame_count / max(self.fps, 1), 2),
            "file_bytes": file_bytes,
            "snapshots": list(self.saved_snapshots),
            "ffmpeg_stderr": stderr_txt.strip(),
        }


def export_preview_gif(
    mp4_path: Union[str, Path],
    gif_path: Union[str, Path],
    *,
    width: int = 720,
    fps: int = 12,
    max_mb: float = 7.5,
) -> Dict[str, Any]:
    """Export a high-quality, lightweight (<= max_mb) GitHub README preview GIF via 2-pass ffmpeg."""
    src = Path(mp4_path)
    dst = Path(gif_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe or not src.exists():
        return {"ok": False, "error": "ffmpeg or source MP4 not found", "gif_path": str(dst)}

    # Adaptive downscale/fps loop to guarantee size <= max_mb
    trials = [
        (width, fps, 128),
        (min(width, 640), min(fps, 10), 96),
        (min(width, 540), min(fps, 8), 64),
    ]
    last_err = ""
    for w, f, max_colors in trials:
        vf = (
            f"fps={f},scale={w}:-1:flags=lanczos,"
            f"split[s0][s1];[s0]palettegen=max_colors={max_colors}:stats_mode=diff[p];"
            f"[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        cmd = [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, "-loop", "0", str(dst)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            last_err = proc.stderr.strip()
            continue
        size_mb = dst.stat().st_size / (1024.0 * 1024.0)
        if size_mb <= max_mb:
            return {
                "ok": True,
                "gif_path": str(dst),
                "width": w,
                "fps": f,
                "size_bytes": dst.stat().st_size,
                "size_mb": round(size_mb, 2),
            }
    size_bytes = dst.stat().st_size if dst.exists() else 0
    return {
        "ok": dst.exists() and size_bytes > 0,
        "gif_path": str(dst),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
        "stderr": last_err,
    }

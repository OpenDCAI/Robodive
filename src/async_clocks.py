"""Skydive-RUA v5.0 — True 3-Clock Non-Turn-Bounded Asynchronous Control Core.

Zero simulator / MuJoCo / robosuite dependencies (100% standalone & real-robot deployable).
Coordinates three decoupled clocks through lock-free atomic snapshots:
  1. Fast Clock   (20-50Hz, main control loop): C^2 bounded-jerk SmoothHotSwapOTG + torque watchdog,
                  NEVER blocks on vision or cloud VLM; snapshots RGB-D frames into `RGBDRingBuffer`.
  2. Medium Clock (5-20Hz, local ROI visual servo): tracks `AnchorBinding` targets via fast RGB-D
                  depth-patch centroid (~3-8ms) + periodic `/segment_roi` SAM-3 refresh (15-40ms),
                  continuously updating `target_tcp(t) = p_anchor(t) + local_offset_xyz`.
  3. Slow Clock   (async cloud VLM): continuously pipelines plans whenever queue horizon drops
                  below `min_horizon_s` or a human `IntentOverrideEvent` fires, aborting stale
                  streams in <1ms and atomically overwriting future phases while respecting the
                  RTC Causal Prefix-Freeze / Contact-Commit Guard (`is_contact_commit_active`).
"""
from __future__ import annotations

import asyncio
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Sequence, Tuple, Union

from streaming_otg import (
    AnchorBinding,
    ControlSnapshot,
    OTGConfig,
    QueuedPhase,
    SafetyEnvelope,
    SharedControlState,
    SmoothHotSwapOTG,
)

__all__ = [
    "AnchorBinding",
    "ClockRateMeter",
    "ControlSnapshot",
    "IntentOverrideChannel",
    "IntentOverrideEvent",
    "MediumClockROIServo",
    "QueuedPhase",
    "RGBDFrameSnapshot",
    "RGBDRingBuffer",
    "SafetyEnvelope",
    "SharedControlState",
    "SlowClockCoordinator",
    "SmoothHotSwapOTG",
    "ThreeClockRuntime",
    "ThreeClockTelemetry",
]


# ---------------------------------------------------------------------------
# Sliding-Window Real-Time Clock Rate Meter & Lock-Free 3-Clock Telemetry
# ---------------------------------------------------------------------------
class ClockRateMeter:
    """Thread-safe sliding-window tick frequency estimator (Hz)."""

    def __init__(self, window_s: float = 1.5, maxlen: int = 128) -> None:
        self._window_s = max(0.1, float(window_s))
        self._stamps: Deque[float] = deque(maxlen=max(4, int(maxlen)))
        self._lock = threading.Lock()
        self._total_ticks: int = 0

    def tick(self, now: Optional[float] = None) -> None:
        t = time.perf_counter() if now is None else float(now)
        with self._lock:
            self._stamps.append(t)
            self._total_ticks += 1

    @property
    def total_ticks(self) -> int:
        return self._total_ticks

    def hz(self, now: Optional[float] = None) -> float:
        t = time.perf_counter() if now is None else float(now)
        cutoff = t - self._window_s
        with self._lock:
            while len(self._stamps) > 2 and self._stamps[0] < cutoff:
                self._stamps.popleft()
            n = len(self._stamps)
            if n < 2:
                return 0.0
            span = max(self._stamps[-1] - self._stamps[0], 1e-4)
            # Decay smoothly to 0 if stalled > window_s
            if (t - self._stamps[-1]) > self._window_s:
                return 0.0
            return round((n - 1) / span, 2)


@dataclass(frozen=True)
class ThreeClockTelemetry:
    """Immutable lock-free telemetry snapshot for HUD overlay and structured episode logs."""

    fast_hz: float
    medium_hz: float
    slow_hz: float
    queue_revision: int
    queue_horizon_s: float
    active_anchor: Optional[str]
    commit_guard_active: bool
    v_tcp_mps: float
    stream_abort_ms: float
    active_phase: str = ""
    queued_phases: int = 0
    override_count: int = 0
    roi_track_ms: float = 0.0
    timestamp_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fast_hz": round(float(self.fast_hz), 2),
            "medium_hz": round(float(self.medium_hz), 2),
            "slow_hz": round(float(self.slow_hz), 2),
            "queue_revision": int(self.queue_revision),
            "queue_horizon_s": round(float(self.queue_horizon_s), 3),
            "active_anchor": self.active_anchor,
            "commit_guard_active": bool(self.commit_guard_active),
            "v_tcp_mps": round(float(self.v_tcp_mps), 4),
            "stream_abort_ms": round(float(self.stream_abort_ms), 3),
            "active_phase": self.active_phase,
            "queued_phases": int(self.queued_phases),
            "override_count": int(self.override_count),
            "roi_track_ms": round(float(self.roi_track_ms), 2),
            "timestamp_s": round(float(self.timestamp_s), 4),
        }


# ---------------------------------------------------------------------------
# Lock-Free Latest-Frame RGB-D Ring Buffer (Fast Clock -> Medium & Slow Clocks)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RGBDFrameSnapshot:
    """Immutable calibrated RGB-D + proprioception snapshot published by Fast Clock."""

    frame_id: int
    timestamp_s: float
    tcp_pose: Tuple[float, float, float, float, float, float]
    gripper_width_m: float
    obs: Mapping[str, Any]


class RGBDRingBuffer:
    """Bounded ring buffer with lock-free latest snapshot pointer for zero-wait consumers."""

    def __init__(self, maxlen: int = 4) -> None:
        self._buf: Deque[RGBDFrameSnapshot] = deque(maxlen=max(1, int(maxlen)))
        self._lock = threading.Lock()
        self._latest: Optional[RGBDFrameSnapshot] = None
        self._next_id: int = 0

    def publish(
        self,
        obs: Mapping[str, Any],
        tcp_pose: Sequence[float],
        gripper_width_m: float,
        timestamp_s: Optional[float] = None,
    ) -> RGBDFrameSnapshot:
        t = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        tcp_t = tuple(float(x) for x in tcp_pose[:6])
        with self._lock:
            self._next_id += 1
            snap = RGBDFrameSnapshot(
                frame_id=self._next_id,
                timestamp_s=t,
                tcp_pose=tcp_t,  # type: ignore[arg-type]
                gripper_width_m=float(gripper_width_m),
                obs=obs,
            )
            self._buf.append(snap)
            self._latest = snap
            return snap

    def latest(self) -> Optional[RGBDFrameSnapshot]:
        """Lock-free atomic read of the newest RGB-D frame snapshot."""
        return self._latest

    def history(self) -> Tuple[RGBDFrameSnapshot, ...]:
        with self._lock:
            return tuple(self._buf)


# ---------------------------------------------------------------------------
# Live Mid-Flight Human Intent Override Channel
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IntentOverrideEvent:
    """Live mid-flight human intent override injected asynchronously while arm is moving."""

    override_id: int
    instruction: str
    target_hint: Optional[str] = None
    timestamp_s: float = 0.0
    metadata: Tuple[Tuple[str, Any], ...] = ()


class IntentOverrideChannel:
    """Thread- & asyncio-safe live intent override mailbox waking Slow Clock immediately."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Optional[IntentOverrideEvent] = None
        self._consumed_id: int = 0
        self._next_id: int = 0
        self._last_abort_ms: float = 0.0
        self._wake_event: Optional[asyncio.Event] = None
        self._wake_loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_asyncio_event(
        self,
        ev: asyncio.Event,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        with self._lock:
            self._wake_event = ev
            self._wake_loop = loop or asyncio.get_running_loop()

    def inject_override(
        self,
        instruction: str,
        *,
        target_hint: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        timestamp_s: Optional[float] = None,
    ) -> IntentOverrideEvent:
        t = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        meta_t = tuple(sorted((str(k), v) for k, v in (metadata or {}).items()))
        with self._lock:
            self._next_id += 1
            evt = IntentOverrideEvent(
                override_id=self._next_id,
                instruction=str(instruction).strip(),
                target_hint=None if target_hint is None else str(target_hint).strip(),
                timestamp_s=t,
                metadata=meta_t,
            )
            self._latest = evt
            ev = self._wake_event
            lp = self._wake_loop
        if ev is not None and lp is not None:
            try:
                lp.call_soon_threadsafe(ev.set)
            except Exception:
                pass
        return evt

    def has_pending(self) -> bool:
        evt = self._latest
        return evt is not None and evt.override_id > self._consumed_id

    def poll_latest(self) -> Optional[IntentOverrideEvent]:
        with self._lock:
            evt = self._latest
            if evt is None or evt.override_id <= self._consumed_id:
                return None
            self._consumed_id = evt.override_id
            return evt

    def record_abort_latency_ms(self, abort_ms: float) -> None:
        self._last_abort_ms = max(0.0, float(abort_ms))

    @property
    def last_abort_ms(self) -> float:
        return self._last_abort_ms

    @property
    def override_count(self) -> int:
        return self._next_id


# ---------------------------------------------------------------------------
# Medium Clock (5-20Hz Local ROI Visual Servo)
# ---------------------------------------------------------------------------
ROI_PHASES = ("approach", "move", "transit", "carry")


def _roi_allowed(snap: ControlSnapshot, frame: RGBDFrameSnapshot) -> bool:
    ph = snap.active_phase
    if snap.done or snap.commit_guard_active or ph is None or ph.commit_lock:
        return False
    name = ph.name.lower()
    if name == "approach":
        tcp, target = frame.tcp_pose, snap.target_tcp
        if abs(tcp[2] - target[2]) < 0.08 and math.dist(tcp[:2], target[:2]) < 0.06:
            return False
    if name not in ROI_PHASES:
        return False
    anchor = snap.active_anchor
    if anchor is not None and len(frame.tcp_pose) >= 3:
        if math.dist(frame.tcp_pose[:3], anchor.anchor_xyz[:3]) < 0.14:
            return False
    return True


class MediumClockROIServo:
    """Decoupled 5-20Hz local ROI visual tracker updating `SharedControlState` anchors.

    Runs pure RGB-D depth-patch tracking (~3-8ms) on every medium tick and refreshes
    with GPU `/segment_roi` SAM-3 (15-40ms) every `sam_refresh_interval_s` seconds.
    Never blocks the Fast Clock!
    """

    def __init__(
        self,
        ctrl_state: SharedControlState,
        ring_buffer: RGBDRingBuffer,
        perception: Any,
        *,
        target_hz: float = 15.0,
        sam_refresh_interval_s: float = 0.20,
        min_shift_m: float = 0.012,
        min_update_shift_m: Optional[float] = None,
        vision_server_url: Optional[str] = None,
        roi_size: int = 160,
    ) -> None:
        self.ctrl_state = ctrl_state
        self.ring_buffer = ring_buffer
        self.perception = perception
        self.target_hz = max(1.0, min(50.0, float(target_hz)))
        self.sam_refresh_interval_s = max(0.05, float(sam_refresh_interval_s))
        if min_update_shift_m is not None:
            min_shift_m = min_update_shift_m
        self.min_shift_m = max(0.001, float(min_shift_m))
        self.vision_server_url = vision_server_url
        self.roi_size = int(max(64, roi_size))

        self.rate_meter = ClockRateMeter(window_s=1.5)
        self._last_sam_ts: float = 0.0
        self._last_frame_id: int = -1
        self._last_track_ms: float = 0.0
        self._updates_applied: int = 0
        self._stop_flag = False
        self._task: Optional[asyncio.Task[Any]] = None

    @property
    def last_track_ms(self) -> float:
        return self._last_track_ms

    @property
    def updates_applied(self) -> int:
        return self._updates_applied

    def step_once_sync(self) -> Optional[Dict[str, Any]]:
        """Execute one Medium-Clock ROI tracking iteration synchronously (thread-safe)."""
        snap = self.ctrl_state.snapshot()
        anchor = snap.active_anchor
        if anchor is None or snap.done:
            return None
        frame = self.ring_buffer.latest()
        if frame is None or frame.frame_id == self._last_frame_id or not _roi_allowed(snap, frame):
            return None
        self._last_frame_id = frame.frame_id

        now = time.perf_counter()
        use_sam = (now - self._last_sam_ts) >= self.sam_refresh_interval_s
        if self.vision_server_url and not use_sam:
            return None
        track_fn = getattr(self.perception, "track_anchor_roi", None)
        if track_fn is None:
            return None

        t0 = time.perf_counter()
        res = track_fn(
            frame.obs,
            anchor,
            vision_server_url=self.vision_server_url,
            roi_size=self.roi_size,
            use_sam3_roi=use_sam,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_track_ms = elapsed_ms
        self.rate_meter.tick()
        if use_sam and isinstance(res, Mapping) and res.get("method") == "sam3_roi":
            self._last_sam_ts = time.perf_counter()

        method_ok = (not self.vision_server_url) or (
            isinstance(res, Mapping) and res.get("method") in ("sam3_roi", None)
        )
        if (
            method_ok
            and isinstance(res, Mapping)
            and res.get("found")
            and res.get("center") is not None
            and float(res.get("shift_m", 0.0)) >= self.min_shift_m
        ):
            # Tracking may span a phase transition or the final approach.
            current = self.ctrl_state.snapshot()
            latest = self.ring_buffer.latest()
            if (current.active_phase is not snap.active_phase or latest is None
                    or not _roi_allowed(current, latest)):
                return None
            rev, applied_shift = self.ctrl_state.update_anchor(
                anchor.anchor_id,
                res["center"],
                confidence=float(res.get("score", 1.0)),
            )
            if applied_shift >= self.min_shift_m:
                self._updates_applied += 1
            return {
                "found": True,
                "anchor_id": anchor.anchor_id,
                "revision": rev,
                "shift_m": applied_shift,
                "method": res.get("method", "depth_patch"),
                "elapsed_ms": round(elapsed_ms, 2),
            }
        return {
            "found": bool(isinstance(res, Mapping) and res.get("found")),
            "anchor_id": anchor.anchor_id,
            "revision": snap.revision,
            "shift_m": float(res.get("shift_m", 0.0)) if isinstance(res, Mapping) else 0.0,
            "method": res.get("method", "depth_patch") if isinstance(res, Mapping) else "none",
            "elapsed_ms": round(elapsed_ms, 2),
        }

    async def run_loop(self) -> None:
        """Async 5-20Hz Medium-Clock loop running off the Fast Clock via `asyncio.to_thread`."""
        self._stop_flag = False
        period_s = 1.0 / self.target_hz
        while not self._stop_flag:
            t0 = time.perf_counter()
            try:
                await asyncio.to_thread(self.step_once_sync)
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            sleep_s = period_s - (time.perf_counter() - t0)
            if sleep_s > 0.001:
                await asyncio.sleep(sleep_s)
            else:
                await asyncio.sleep(0)

    def start(self) -> asyncio.Task[Any]:
        if self._task is None or self._task.done():
            self._stop_flag = False
            self._task = asyncio.create_task(self.run_loop())
        return self._task

    async def stop(self) -> None:
        self._stop_flag = True
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None


# ---------------------------------------------------------------------------
# Slow Clock Coordinator (<1ms Instant Stream Abort & Horizon Replenishment)
# ---------------------------------------------------------------------------
class SlowClockCoordinator:
    """Coordinates continuous async cloud VLM replanning & <1ms stream aborts."""

    def __init__(
        self,
        ctrl_state: SharedControlState,
        override_channel: IntentOverrideChannel,
        *,
        min_horizon_s: float = 1.5,
    ) -> None:
        self.ctrl_state = ctrl_state
        self.override_channel = override_channel
        self.min_horizon_s = max(0.25, float(min_horizon_s))
        self.rate_meter = ClockRateMeter(window_s=6.0)
        self._last_abort_ms: float = 0.0
        self._abort_count: int = 0

    def should_replenish(self) -> bool:
        """Return True whenever human override arrived OR remaining queue horizon < min_horizon_s."""
        if self.override_channel.has_pending():
            return True
        snap = self.ctrl_state.snapshot()
        if snap.done:
            return False
        return snap.queue_horizon_s < self.min_horizon_s

    def record_stream_complete(self) -> None:
        self.rate_meter.tick()

    def abort_stream_now(self, stream_handle: Any) -> float:
        """Immediately abort an in-flight VLM stream handle and return measured abort latency (ms)."""
        t0 = time.perf_counter()
        if stream_handle is not None:
            abort_fn = getattr(stream_handle, "abort", None)
            cancel_fn = getattr(stream_handle, "cancel", None)
            close_fn = getattr(stream_handle, "close", None)
            if callable(abort_fn):
                abort_fn()
            elif callable(cancel_fn):
                cancel_fn()
            elif callable(close_fn):
                close_fn()
        abort_ms = (time.perf_counter() - t0) * 1000.0
        self._last_abort_ms = abort_ms
        self._abort_count += 1
        self.override_channel.record_abort_latency_ms(abort_ms)
        return abort_ms

    @property
    def last_abort_ms(self) -> float:
        return self._last_abort_ms

    @property
    def abort_count(self) -> int:
        return self._abort_count


# ---------------------------------------------------------------------------
# Unified ThreeClockRuntime Facade (Zero-Boilerplate Integration for harness_loop & HUD)
# ---------------------------------------------------------------------------

_PHASE_SHORT_CODES: Dict[str, str] = {
    "approach": "a", "descend": "d", "grasp": "g", "lift": "l",
    "move": "m", "release": "r", "push": "p", "align": "x",
}


@dataclass(frozen=True)
class ProprioSample:
    """Strictly proprioceptive robot telemetry sample (zero sim oracle)."""

    t_s: float
    tcp_xyz: Tuple[float, float, float]
    speed_mps: float
    grip_mm: float
    effort_n: float
    phase: str


class ProprioTelemetryRingBuffer:
    """Thread-safe 50Hz -> ~5-8Hz decimated ring buffer for continuous proprioceptive feed."""

    def __init__(self, window_s: float = 2.0, maxlen: int = 160) -> None:
        self._window_s = max(0.5, float(window_s))
        self._samples: Deque[ProprioSample] = deque(maxlen=max(16, int(maxlen)))
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()

    def record(
        self,
        *,
        t_s: Optional[float] = None,
        tcp_xyz: Sequence[float],
        speed_mps: float,
        grip_mm: float,
        effort_n: float = 0.0,
        phase: str = "",
    ) -> None:
        now = time.perf_counter() if t_s is None else float(t_s)
        sample = ProprioSample(
            t_s=now,
            tcp_xyz=(float(tcp_xyz[0]), float(tcp_xyz[1]), float(tcp_xyz[2])),
            speed_mps=float(speed_mps),
            grip_mm=float(grip_mm),
            effort_n=float(effort_n),
            phase=str(phase or ""),
        )
        with self._lock:
            self._samples.append(sample)
            cutoff = now - self._window_s - 0.25
            while len(self._samples) > 1 and self._samples[0].t_s < cutoff:
                self._samples.popleft()

    def export_compact(self, max_samples: int = 7, window_s: float = 1.8) -> List[List[Any]]:
        """Decimate recent window into 6-8 compact time-ordered rows for dynamic user turn."""
        with self._lock:
            if not self._samples:
                return []
            latest_t = self._samples[-1].t_s
            cutoff = latest_t - max(0.2, float(window_s))
            win = [s for s in self._samples if s.t_s >= cutoff]
            if not win:
                win = [self._samples[-1]]

        k = max(2, min(int(max_samples), len(win)))
        if len(win) <= k:
            picked = win
        else:
            idxs = [int(round(i * (len(win) - 1) / (k - 1))) for i in range(k)]
            picked = [win[i] for i in idxs]

        rows: List[List[Any]] = []
        for s in picked:
            dt_ms = int(round((s.t_s - latest_t) * 1000.0))
            pcode = _PHASE_SHORT_CODES.get(s.phase.lower(), s.phase[:1].lower() or "i")
            rows.append([
                dt_ms,
                [round(s.tcp_xyz[0], 3), round(s.tcp_xyz[1], 3), round(s.tcp_xyz[2], 3)],
                round(s.speed_mps, 2),
                int(round(s.grip_mm)),
                round(s.effort_n, 1),
                pcode,
            ])
        return rows


class InferenceDelayEstimator:
    """Rolling EWMA estimator for slow-clock VLM TTFA / handover delay (RTC-style)."""

    def __init__(
        self,
        initial_s: float = 1.2,
        *,
        alpha: float = 0.35,
        min_s: float = 0.15,
        max_s: float = 4.0,
    ) -> None:
        self._min_s = float(min_s)
        self._max_s = float(max_s)
        self._alpha = max(0.05, min(1.0, float(alpha)))
        self._delay_s = max(self._min_s, min(self._max_s, float(initial_s)))
        self._count = 0
        self._lock = threading.Lock()

    @property
    def delay_s(self) -> float:
        with self._lock:
            return self._delay_s

    def update(self, observed_s: float) -> float:
        val = float(observed_s)
        if not math.isfinite(val) or val <= 0.0:
            return self.delay_s
        clamped = max(self._min_s, min(self._max_s, val))
        with self._lock:
            if self._count == 0:
                self._delay_s = 0.5 * self._delay_s + 0.5 * clamped
            else:
                self._delay_s = (1.0 - self._alpha) * self._delay_s + self._alpha * clamped
            self._count += 1
            return self._delay_s


class ThreeClockRuntime:
    """Unified 3-Clock async runtime bundling Fast/Medium/Slow clocks & lock-free telemetry."""

    def __init__(
        self,
        initial_tcp: Sequence[float],
        *,
        perception: Any = None,
        safety: Optional[SafetyEnvelope] = None,
        otg: Optional[SmoothHotSwapOTG] = None,
        medium_hz: float = 15.0,
        sam_refresh_interval_s: float = 0.20,
        slow_min_horizon_s: float = 1.5,
        vision_server_url: Optional[str] = None,
    ) -> None:
        self.ctrl_state = SharedControlState(initial_tcp)
        if otg is not None:
            self.otg = otg
        else:
            cfg = OTGConfig(safety=safety) if safety is not None else OTGConfig()
            self.otg = SmoothHotSwapOTG(cfg)
            self.otg.reset(initial_tcp)
        self.ring_buffer = RGBDRingBuffer(maxlen=4)
        self.proprio_buffer = ProprioTelemetryRingBuffer(window_s=2.0, maxlen=160)
        self.delay_estimator = InferenceDelayEstimator(initial_s=1.2)
        self.override_channel = IntentOverrideChannel()
        self.fast_rate = ClockRateMeter(window_s=1.5)
        self.medium_servo = (
            MediumClockROIServo(
                self.ctrl_state,
                self.ring_buffer,
                perception,
                target_hz=medium_hz,
                sam_refresh_interval_s=sam_refresh_interval_s,
                vision_server_url=vision_server_url,
            )
            if perception is not None
            else None
        )
        self.slow_coord = SlowClockCoordinator(
            self.ctrl_state,
            self.override_channel,
            min_horizon_s=slow_min_horizon_s,
        )
        self._prev_tcp_xyz: Optional[Tuple[float, float, float]] = (
            float(initial_tcp[0]),
            float(initial_tcp[1]),
            float(initial_tcp[2]),
        )
        self._prev_tcp_ts: float = time.perf_counter()
        self._v_tcp_mps: float = 0.0

    def record_fast_tick(
        self,
        tcp_pose: Sequence[float],
        gripper_width_m: float,
        *,
        obs: Optional[Mapping[str, Any]] = None,
        dt_s: Optional[float] = None,
        force_n: float = 0.0,
        phase_name: str = "",
    ) -> None:
        """Record one Fast-Clock step (and optionally snapshot RGB-D into ring buffer)."""
        now = time.perf_counter()
        self.fast_rate.tick(now)
        cx, cy, cz = float(tcp_pose[0]), float(tcp_pose[1]), float(tcp_pose[2])
        if self._prev_tcp_xyz is not None:
            dt = float(dt_s) if (dt_s is not None and dt_s > 1e-5) else max(now - self._prev_tcp_ts, 1e-4)
            disp = math.sqrt(
                (cx - self._prev_tcp_xyz[0]) ** 2
                + (cy - self._prev_tcp_xyz[1]) ** 2
                + (cz - self._prev_tcp_xyz[2]) ** 2
            )
            self._v_tcp_mps = disp / dt
        self._prev_tcp_xyz = (cx, cy, cz)
        self._prev_tcp_ts = now
        self.proprio_buffer.record(
            t_s=now,
            tcp_xyz=(cx, cy, cz),
            speed_mps=self._v_tcp_mps,
            grip_mm=float(gripper_width_m) * 1000.0,
            effort_n=float(force_n),
            phase=phase_name,
        )
        if obs is not None:
            self.ring_buffer.publish(obs, tcp_pose, gripper_width_m, timestamp_s=now)

    def telemetry_snapshot(self) -> ThreeClockTelemetry:
        """Lock-free 3-clock telemetry snapshot for HUD overlay and episode metrics."""
        now = time.perf_counter()
        snap = self.ctrl_state.snapshot()
        med_hz = self.medium_servo.rate_meter.hz(now) if self.medium_servo is not None else 0.0
        roi_ms = self.medium_servo.last_track_ms if self.medium_servo is not None else 0.0
        anchor_lbl = (
            f"{snap.active_anchor.anchor_id}:{snap.active_anchor.concept}"
            if snap.active_anchor is not None
            else None
        )
        return ThreeClockTelemetry(
            fast_hz=self.fast_rate.hz(now),
            medium_hz=med_hz,
            slow_hz=self.slow_coord.rate_meter.hz(now),
            queue_revision=snap.revision,
            queue_horizon_s=snap.queue_horizon_s,
            active_anchor=anchor_lbl,
            commit_guard_active=self.ctrl_state.is_contact_commit_active(now),
            v_tcp_mps=round(self._v_tcp_mps, 4),
            stream_abort_ms=round(self.slow_coord.last_abort_ms, 3),
            active_phase=snap.phase_name,
            queued_phases=len(snap.phase_queue),
            override_count=self.override_channel.override_count,
            roi_track_ms=round(roi_ms, 2),
            timestamp_s=now,
        )

    def start_medium_clock(self) -> Optional[asyncio.Task[Any]]:
        if self.medium_servo is not None:
            return self.medium_servo.start()
        return None

    async def stop(self) -> None:
        if self.medium_servo is not None:
            await self.medium_servo.stop()

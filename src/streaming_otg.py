"""Jerk-Limited Online Trajectory Generator & Immutable Shared Control State (Skydive-RUA v4).

100% Standalone & Real-Robot Deployable (NumPy + Python stdlib only — zero simulator imports):
- Zero dependency on MuJoCo, robosuite, or any benchmark/task module (`sys.modules` remains
  completely free of simulator libraries when importing this module).
- Strict Piecewise-Constant Bounded-Jerk Trajectory Generation (C2 position, C1 velocity,
  C0 Lipschitz acceleration with strictly bounded jerk `||j|| <= j_max`) on R^3 x SO(3):
  - No post-integration velocity rescaling, no acceleration-clamp jerk spikes, no
    discontinuous terminal snapping, and no discontinuous plant-lag state overwrites.
  - Handles mid-flight hot-swaps, 180-deg reversals, sudden `speed_scale` reductions,
    and heavy plant lag smoothly while preserving strict derivative continuity on the
    actual emitted command stream.
- Coherent Immutable Command Snapshots (`ControlSnapshot` + `SharedControlState`):
  Publishes immutable, time-stamped frozen snapshots via atomic reference replacement so
  concurrent servo, vision, and streaming VLM loops never observe torn writes.
- Independent Local Safety Layer & Latched Overload Stop (`clamp_safety_envelope`):
  Enforces workspace AABB, base exclusion cylinder, shoulder reach sphere, and vertical
  tabletop floor with braking-distance margin on BOTH the target and the emitted command.
  Latches an active zero-velocity braking stop (and freezes gripper actuation) upon force
  overload, non-finite inputs, or missing/stale safety telemetry when required.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Standalone Pure-NumPy SO(3) Kinematics (Zero Simulator Dependencies)
# ---------------------------------------------------------------------------
_EPS = 1e-12


def euler_xyz_to_mat(rpy: Sequence[float]) -> np.ndarray:
    """Convert extrinsic 'xyz' Euler angles [roll, pitch, yaw] (rad) to 3x3 rotation matrix."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def mat_to_euler_xyz(R_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to extrinsic 'xyz' Euler angles [roll, pitch, yaw] (rad)."""
    sy = -float(R_mat[2, 0])
    if sy >= 1.0 - 1e-9:
        p = 0.5 * math.pi
        r = math.atan2(float(R_mat[0, 1]), float(R_mat[1, 1]))
        y = 0.0
    elif sy <= -1.0 + 1e-9:
        p = -0.5 * math.pi
        r = math.atan2(-float(R_mat[0, 1]), float(R_mat[1, 1]))
        y = 0.0
    else:
        p = math.asin(sy)
        r = math.atan2(float(R_mat[2, 1]), float(R_mat[2, 2]))
        y = math.atan2(float(R_mat[1, 0]), float(R_mat[0, 0]))
    if r < -2.8:
        r += 2.0 * math.pi
    return np.array([r, p, y], dtype=np.float64)


def rotmat_to_rotvec(R_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to axis-angle rotation vector (rad)."""
    tr = float(R_mat[0, 0] + R_mat[1, 1] + R_mat[2, 2])
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    th = math.acos(cos_th)
    if th < 1e-7:
        return 0.5 * np.array(
            [
                R_mat[2, 1] - R_mat[1, 2],
                R_mat[0, 2] - R_mat[2, 0],
                R_mat[1, 0] - R_mat[0, 1],
            ],
            dtype=np.float64,
        )
    if math.pi - th < 1e-4:
        diag = np.maximum(0.5 * (np.diag(R_mat) + 1.0), 0.0)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for j in range(3):
            if j != idx and R_mat[idx, j] + R_mat[j, idx] < 0.0:
                axis[j] = -axis[j]
        n = float(np.linalg.norm(axis))
        if n > _EPS:
            axis /= n
        return th * axis
    scale = 0.5 * th / math.sin(th)
    return scale * np.array(
        [
            R_mat[2, 1] - R_mat[1, 2],
            R_mat[0, 2] - R_mat[2, 0],
            R_mat[1, 0] - R_mat[0, 1],
        ],
        dtype=np.float64,
    )


def rotvec_to_rotmat(rv: np.ndarray) -> np.ndarray:
    """Rodrigues formula: convert axis-angle rotation vector to 3x3 rotation matrix."""
    x, y, z = float(rv[0]), float(rv[1]), float(rv[2])
    th2 = x * x + y * y + z * z
    if th2 < 1e-14:
        return np.array([[1.0, -z, y], [z, 1.0, -x], [-y, x, 1.0]], dtype=np.float64)
    th = math.sqrt(th2)
    ux, uy, uz = x / th, y / th, z / th
    c = math.cos(th)
    s = math.sin(th)
    omc = 1.0 - c
    return np.array(
        [
            [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
            [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
            [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
        ],
        dtype=np.float64,
    )


def _norm3(v: np.ndarray) -> float:
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


# ---------------------------------------------------------------------------
# Real-Robot Franka Panda URDF Kinematic Defaults (Zero Scene-Layout Assumptions)
# ---------------------------------------------------------------------------
DEFAULT_SHOULDER_POS = np.array([0.0, 0.0, 0.333], dtype=np.float64)
DEFAULT_MAX_ARM_REACH_M = 0.96
DEFAULT_MIN_BASE_RADIUS_M = 0.14
# Symmetric URDF reach-sphere bounding box centered on shoulder_pos (zero frontal box assumption!)
DEFAULT_WORKSPACE_X = (-DEFAULT_MAX_ARM_REACH_M, DEFAULT_MAX_ARM_REACH_M)
DEFAULT_WORKSPACE_Y = (-DEFAULT_MAX_ARM_REACH_M, DEFAULT_MAX_ARM_REACH_M)
DEFAULT_WORKSPACE_Z_MAX = float(DEFAULT_SHOULDER_POS[2] + DEFAULT_MAX_ARM_REACH_M)

SPEED_LABEL_TO_SCALE: Dict[str, float] = {
    "fast": 1.0,
    "normal": 0.78,
    "precise": 0.58,
}


# ---------------------------------------------------------------------------
# Coherent Immutable Control Snapshot, Anchor Binding & Contact-Commit Guard
# ---------------------------------------------------------------------------
_COMMIT_PHASE_NAMES = frozenset({"grasp", "release"})


@dataclass(frozen=True)
class AnchorBinding:
    """Visual 3D object anchor driving Medium-Clock (5-20Hz) closed-loop target updates.

    Fast/Medium clocks continuously evaluate `target_tcp(t) = anchor_xyz(t) + local_offset_xyz`
    so the arm tracks moving/perturbed objects without waiting on cloud VLM round-trips.
    """

    anchor_id: str
    concept: str
    anchor_xyz: Tuple[float, float, float]
    local_offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_rpy: Tuple[float, float, float] = (math.pi, 0.0, 0.0)
    bbox_size: Tuple[float, float, float] = (0.06, 0.06, 0.06)
    z_top: float = 0.05
    confidence: float = 1.0
    updated_ts: float = 0.0

    def resolve_target_tcp(
        self, anchor_xyz_override: Optional[Sequence[float]] = None
    ) -> Tuple[float, float, float, float, float, float]:
        ax, ay, az = (
            (float(anchor_xyz_override[0]), float(anchor_xyz_override[1]), float(anchor_xyz_override[2]))
            if anchor_xyz_override is not None
            else self.anchor_xyz
        )
        return (
            ax + self.local_offset_xyz[0],
            ay + self.local_offset_xyz[1],
            az + self.local_offset_xyz[2],
            self.local_rpy[0],
            self.local_rpy[1],
            self.local_rpy[2],
        )

    def with_anchor_xyz(
        self,
        new_xyz: Sequence[float],
        *,
        confidence: Optional[float] = None,
        updated_ts: Optional[float] = None,
    ) -> "AnchorBinding":
        return AnchorBinding(
            anchor_id=self.anchor_id,
            concept=self.concept,
            anchor_xyz=(float(new_xyz[0]), float(new_xyz[1]), float(new_xyz[2])),
            local_offset_xyz=self.local_offset_xyz,
            local_rpy=self.local_rpy,
            bbox_size=self.bbox_size,
            z_top=self.z_top,
            confidence=self.confidence if confidence is None else float(confidence),
            updated_ts=self.updated_ts if updated_ts is None else float(updated_ts),
        )


@dataclass(frozen=True)
class QueuedPhase:
    """Immutable queued trajectory phase with optional AnchorBinding & RTC contact-commit lock."""

    name: str
    tcp_pose: Tuple[float, float, float, float, float, float]
    gripper: float = 1.0
    speed: str = "normal"
    expect_holding: Optional[bool] = None
    anchor_binding: Optional[AnchorBinding] = None
    commit_lock: bool = False
    estimated_duration_s: float = 0.45
    phase_id: int = 0
    plan_id: Optional[Any] = None
    adapter_phase_id: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "tcp_pose": list(self.tcp_pose),
            "gripper": self.gripper,
            "speed": self.speed,
            "commit_lock": self.commit_lock,
            "estimated_duration_s": self.estimated_duration_s,
            "phase_id": self.phase_id,
        }
        if self.expect_holding is not None:
            out["expect_holding"] = self.expect_holding
        if self.anchor_binding is not None:
            out["anchor_id"] = self.anchor_binding.anchor_id
            out["anchor_concept"] = self.anchor_binding.concept
        if self.plan_id is not None:
            out["_plan_id"] = self.plan_id
        if self.adapter_phase_id is not None:
            out["_phase_id"] = self.adapter_phase_id
        return out

    @classmethod
    def from_mapping(
        cls,
        raw: Union["QueuedPhase", Mapping[str, Any]],
        *,
        phase_id: int = 0,
        prev_xyz: Optional[Sequence[float]] = None,
        v_nom_mps: float = 0.30,
    ) -> "QueuedPhase":
        if isinstance(raw, QueuedPhase):
            return raw
        name = str(raw.get("name", "move"))
        pose_seq = raw["tcp_pose"]
        pose_t = tuple(float(x) for x in pose_seq[:6])
        if len(pose_t) != 6 or not all(math.isfinite(x) for x in pose_t):
            raise ValueError(f"Invalid QueuedPhase tcp_pose: {pose_seq!r}")
        grip = float(max(0.0, min(1.0, float(raw.get("gripper", 1.0)))))
        speed = str(raw.get("speed", "normal")).strip().lower()
        ab = raw.get("anchor_binding")
        if ab is not None and not isinstance(ab, AnchorBinding):
            ab = None
        is_commit = bool(raw.get("commit_lock", name.strip().lower() in _COMMIT_PHASE_NAMES))
        est_s = raw.get("estimated_duration_s")
        if est_s is None:
            if is_commit:
                est_s = 0.45 if grip < 0.5 else 0.30
            elif prev_xyz is not None:
                dist = math.sqrt(
                    (pose_t[0] - float(prev_xyz[0])) ** 2
                    + (pose_t[1] - float(prev_xyz[1])) ** 2
                    + (pose_t[2] - float(prev_xyz[2])) ** 2
                )
                sc = float(SPEED_LABEL_TO_SCALE.get(speed, 0.78))
                est_s = max(0.20, dist / max(0.05, float(v_nom_mps) * sc) + 0.15)
            else:
                est_s = 0.45
        return cls(
            name=name,
            tcp_pose=pose_t,  # type: ignore[arg-type]
            gripper=grip,
            speed=speed,
            expect_holding=raw.get("expect_holding"),
            anchor_binding=ab,
            commit_lock=is_commit,
            estimated_duration_s=float(max(0.05, float(est_s))),
            phase_id=int(raw.get("phase_id", phase_id)),
            plan_id=raw.get("_plan_id"),
            adapter_phase_id=raw.get("_phase_id"),
        )


@dataclass(frozen=True)
class ControlSnapshot:
    """Immutable, time-stamped command snapshot published atomically to the fast servo."""

    target_tcp: Tuple[float, float, float, float, float, float]
    target_gripper: float
    speed_scale: float
    revision: int
    phase_name: str
    timestamp_s: float
    last_hotswap_ts: float
    live_voice_cmd: Optional[str] = None
    ar_overlays: Tuple[Dict[str, Any], ...] = ()
    done: bool = False
    phase_queue: Tuple[QueuedPhase, ...] = ()
    active_phase: Optional[QueuedPhase] = None
    active_anchor: Optional[AnchorBinding] = None
    commit_guard_active: bool = False
    commit_guard_until_s: float = 0.0
    queue_horizon_s: float = 0.0


class SharedControlState:
    """Thread/async-safe shared control state publishing coherent immutable snapshots.

    Readers call `snap = state.snapshot()` lock-free and see a consistent
    `(target_tcp, target_gripper, speed_scale, revision, ar_overlays, done)` tuple
    from a single atomic pointer read — zero torn multi-field reads.
    """

    def __init__(
        self,
        target_tcp: Sequence[float],
        target_gripper: float = 1.0,
        speed_scale: float = 1.0,
        revision: int = 0,
        phase_name: str = "",
        live_voice_cmd: Optional[str] = None,
        ar_overlays: Optional[Sequence[Dict[str, Any]]] = None,
        done: bool = False,
    ) -> None:
        pose_t = self._validate_pose(target_tcp)
        now = time.perf_counter()
        self._lock = threading.Lock()
        self._snapshot = ControlSnapshot(
            target_tcp=pose_t,
            target_gripper=float(max(0.0, min(1.0, float(target_gripper)))),
            speed_scale=float(max(0.15, min(1.5, float(speed_scale)))),
            revision=int(revision),
            phase_name=str(phase_name),
            timestamp_s=now,
            last_hotswap_ts=0.0,
            live_voice_cmd=live_voice_cmd,
            ar_overlays=tuple(dict(o) for o in (ar_overlays or ())),
            done=bool(done),
        )

    @staticmethod
    def _validate_pose(pose: Sequence[float]) -> Tuple[float, float, float, float, float, float]:
        vals = [float(x) for x in pose[:6]]
        if len(vals) != 6 or not all(math.isfinite(x) for x in vals):
            raise ValueError(f"Invalid 6-DoF target_tcp: {pose!r}")
        return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])

    def snapshot(self) -> ControlSnapshot:
        """Return the latest immutable command snapshot via a single atomic reference read."""
        return self._snapshot

    # Backward-compatible read-only properties backed by the atomic snapshot
    @property
    def target_tcp(self) -> List[float]:
        return list(self._snapshot.target_tcp)

    @property
    def target_gripper(self) -> float:
        return self._snapshot.target_gripper

    @property
    def speed_scale(self) -> float:
        return self._snapshot.speed_scale

    @property
    def revision(self) -> int:
        return self._snapshot.revision

    @property
    def phase_name(self) -> str:
        return self._snapshot.phase_name

    @property
    def ar_overlays(self) -> List[Dict[str, Any]]:
        return [dict(o) for o in self._snapshot.ar_overlays]

    @property
    def last_progress_ts(self) -> float:
        return self._snapshot.timestamp_s

    @property
    def last_hotswap_ts(self) -> float:
        return self._snapshot.last_hotswap_ts

    @property
    def done(self) -> bool:
        return self._snapshot.done

    @property
    def phase_queue(self) -> Tuple[QueuedPhase, ...]:
        return self._snapshot.phase_queue

    @property
    def active_phase(self) -> Optional[QueuedPhase]:
        return self._snapshot.active_phase

    @property
    def active_anchor(self) -> Optional[AnchorBinding]:
        return self._snapshot.active_anchor

    @property
    def commit_guard_active(self) -> bool:
        return self.is_contact_commit_active()

    @property
    def queue_horizon_s(self) -> float:
        return float(self._snapshot.queue_horizon_s)

    def is_contact_commit_active(self, now: Optional[float] = None) -> bool:
        """Lock-free RTC Causal Prefix-Freeze / Contact-Commit Guard check."""
        snap = self._snapshot
        if not snap.commit_guard_active:
            return False
        t_now = time.perf_counter() if now is None else float(now)
        return t_now < snap.commit_guard_until_s

    @staticmethod
    def _compute_horizon_s(
        active_phase: Optional[QueuedPhase],
        queue: Tuple[QueuedPhase, ...],
        current_tcp: Optional[Sequence[float]] = None,
        v_nom_mps: float = 0.30,
    ) -> float:
        total = 0.0
        if active_phase is not None:
            if current_tcp is not None and not active_phase.commit_lock:
                dist = math.sqrt(
                    (active_phase.tcp_pose[0] - float(current_tcp[0])) ** 2
                    + (active_phase.tcp_pose[1] - float(current_tcp[1])) ** 2
                    + (active_phase.tcp_pose[2] - float(current_tcp[2])) ** 2
                )
                sc = float(SPEED_LABEL_TO_SCALE.get(active_phase.speed, 0.78))
                total += max(0.05, dist / max(0.05, float(v_nom_mps) * sc))
            else:
                total += float(active_phase.estimated_duration_s)
        for ph in queue:
            total += float(ph.estimated_duration_s)
        return round(total, 4)

    @done.setter
    def done(self, flag: bool) -> None:
        with self._lock:
            cur = self._snapshot
            self._snapshot = ControlSnapshot(
                target_tcp=cur.target_tcp,
                target_gripper=cur.target_gripper,
                speed_scale=cur.speed_scale,
                revision=cur.revision,
                phase_name=cur.phase_name,
                timestamp_s=time.perf_counter(),
                last_hotswap_ts=cur.last_hotswap_ts,
                live_voice_cmd=cur.live_voice_cmd,
                ar_overlays=cur.ar_overlays,
                done=bool(flag),
                phase_queue=cur.phase_queue,
                active_phase=cur.active_phase,
                active_anchor=cur.active_anchor,
                commit_guard_active=cur.commit_guard_active,
                commit_guard_until_s=cur.commit_guard_until_s,
                queue_horizon_s=cur.queue_horizon_s,
            )

    def enter_contact_commit(
        self,
        duration_s: float = 0.25,
        *,
        phase_name: Optional[str] = None,
    ) -> int:
        """Freeze active jaw/contact commit window so concurrent plan overwrites defer cleanly."""
        dur = max(0.02, float(duration_s))
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            rev_new = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=cur.target_tcp,
                target_gripper=cur.target_gripper,
                speed_scale=cur.speed_scale,
                revision=rev_new,
                phase_name=cur.phase_name if phase_name is None else str(phase_name),
                timestamp_s=now,
                last_hotswap_ts=cur.last_hotswap_ts,
                live_voice_cmd=cur.live_voice_cmd,
                ar_overlays=cur.ar_overlays,
                done=cur.done,
                phase_queue=cur.phase_queue,
                active_phase=cur.active_phase,
                active_anchor=cur.active_anchor,
                commit_guard_active=True,
                commit_guard_until_s=now + dur,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev_new

    def exit_contact_commit(self) -> int:
        """Release active contact-commit guard early once jaw actuation completes."""
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            if not cur.commit_guard_active:
                return cur.revision
            rev_new = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=cur.target_tcp,
                target_gripper=cur.target_gripper,
                speed_scale=cur.speed_scale,
                revision=rev_new,
                phase_name=cur.phase_name,
                timestamp_s=now,
                last_hotswap_ts=cur.last_hotswap_ts,
                live_voice_cmd=cur.live_voice_cmd,
                ar_overlays=cur.ar_overlays,
                done=cur.done,
                phase_queue=cur.phase_queue,
                active_phase=cur.active_phase,
                active_anchor=cur.active_anchor,
                commit_guard_active=False,
                commit_guard_until_s=0.0,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev_new

    def overwrite_plan(
        self,
        phases: Sequence[Union[QueuedPhase, Mapping[str, Any]]],
        *,
        current_tcp: Optional[Sequence[float]] = None,
        v_nom_mps: float = 0.30,
        live_voice_cmd: Optional[str] = None,
        ar_overlays: Optional[Sequence[Dict[str, Any]]] = None,
        force_preempt_commit: bool = False,
        commit_duration_s: float = 0.25,
    ) -> Tuple[int, bool]:
        """Atomically overwrite the motion queue (`revision += 1`) with RTC Contact-Commit Guard.

        - If an irreversible jaw/contact commit is active (`is_contact_commit_active()`) and
          `force_preempt_commit` is False: FREEZES the active jaw target (`target_tcp`,
          `target_gripper`, `active_phase`) and atomically replaces ONLY post-commit `phase_queue`.
          Returns `(new_revision, True)`.
        - Otherwise (mid-air transit or idle): IMMEDIATELY activates `phases[0]` so
          `SmoothHotSwapOTG` splices a C^2 bounded-jerk arc with ZERO stop, and queues `phases[1:]`.
          Returns `(new_revision, False)`.
        """
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            prev_xyz: Optional[Sequence[float]] = (
                current_tcp[:3] if current_tcp is not None else cur.target_tcp[:3]
            )
            norm_phases: List[QueuedPhase] = []
            for idx, raw_p in enumerate(phases):
                qp = QueuedPhase.from_mapping(
                    raw_p, phase_id=idx, prev_xyz=prev_xyz, v_nom_mps=v_nom_mps
                )
                norm_phases.append(qp)
                prev_xyz = qp.tcp_pose[:3]

            rev_new = cur.revision + 1
            ar_new = (
                cur.ar_overlays
                if ar_overlays is None
                else tuple(dict(o) for o in ar_overlays)
            )
            vc_new = cur.live_voice_cmd if live_voice_cmd is None else live_voice_cmd
            in_commit = cur.commit_guard_active and (now < cur.commit_guard_until_s)

            if in_commit and not force_preempt_commit:
                new_q = tuple(norm_phases)
                hz_s = self._compute_horizon_s(cur.active_phase, new_q, current_tcp, v_nom_mps)
                self._snapshot = ControlSnapshot(
                    target_tcp=cur.target_tcp,
                    target_gripper=cur.target_gripper,
                    speed_scale=cur.speed_scale,
                    revision=rev_new,
                    phase_name=cur.phase_name,
                    timestamp_s=now,
                    last_hotswap_ts=cur.last_hotswap_ts,
                    live_voice_cmd=vc_new,
                    ar_overlays=ar_new,
                    done=False,
                    phase_queue=new_q,
                    active_phase=cur.active_phase,
                    active_anchor=cur.active_anchor,
                    commit_guard_active=True,
                    commit_guard_until_s=cur.commit_guard_until_s,
                    queue_horizon_s=hz_s,
                )
                return rev_new, True

            if not norm_phases:
                self._snapshot = ControlSnapshot(
                    target_tcp=cur.target_tcp,
                    target_gripper=cur.target_gripper,
                    speed_scale=cur.speed_scale,
                    revision=rev_new,
                    phase_name=cur.phase_name,
                    timestamp_s=now,
                    last_hotswap_ts=now,
                    live_voice_cmd=vc_new,
                    ar_overlays=ar_new,
                    done=cur.done,
                    phase_queue=(),
                    active_phase=None,
                    active_anchor=None,
                    commit_guard_active=False,
                    commit_guard_until_s=0.0,
                    queue_horizon_s=0.0,
                )
                return rev_new, False

            head = norm_phases[0]
            tail = tuple(norm_phases[1:])
            tgt_pose = (
                head.anchor_binding.resolve_target_tcp()
                if head.anchor_binding is not None
                else head.tcp_pose
            )
            sc_new = float(SPEED_LABEL_TO_SCALE.get(head.speed, 0.78))
            arm_commit = bool(head.commit_lock)
            hz_s = self._compute_horizon_s(head, tail, current_tcp, v_nom_mps)
            self._snapshot = ControlSnapshot(
                target_tcp=tgt_pose,
                target_gripper=head.gripper,
                speed_scale=sc_new,
                revision=rev_new,
                phase_name=head.name,
                timestamp_s=now,
                last_hotswap_ts=now,
                live_voice_cmd=vc_new,
                ar_overlays=ar_new,
                done=False,
                phase_queue=tail,
                active_phase=head,
                active_anchor=head.anchor_binding,
                commit_guard_active=arm_commit,
                commit_guard_until_s=(now + max(0.05, float(commit_duration_s))) if arm_commit else 0.0,
                queue_horizon_s=hz_s,
            )
            return rev_new, False

    def append_phase(
        self,
        phase: Union[QueuedPhase, Mapping[str, Any]],
        *,
        activate_if_idle: bool = True,
        current_tcp: Optional[Sequence[float]] = None,
        v_nom_mps: float = 0.30,
        commit_duration_s: float = 0.25,
    ) -> int:
        """Append one streamed phase to the queue (activating immediately if idle)."""
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            if cur.phase_queue:
                prev_xyz: Sequence[float] = cur.phase_queue[-1].tcp_pose[:3]
            elif cur.active_phase is not None:
                prev_xyz = cur.active_phase.tcp_pose[:3]
            else:
                prev_xyz = current_tcp[:3] if current_tcp is not None else cur.target_tcp[:3]
            qp = QueuedPhase.from_mapping(
                phase,
                phase_id=len(cur.phase_queue) + (1 if cur.active_phase is not None else 0),
                prev_xyz=prev_xyz,
                v_nom_mps=v_nom_mps,
            )
            rev_new = cur.revision + 1
            if activate_if_idle and cur.active_phase is None:
                tgt_pose = (
                    qp.anchor_binding.resolve_target_tcp()
                    if qp.anchor_binding is not None
                    else qp.tcp_pose
                )
                sc_new = float(SPEED_LABEL_TO_SCALE.get(qp.speed, 0.78))
                arm_commit = bool(qp.commit_lock)
                hz_s = self._compute_horizon_s(qp, (), current_tcp, v_nom_mps)
                self._snapshot = ControlSnapshot(
                    target_tcp=tgt_pose,
                    target_gripper=qp.gripper,
                    speed_scale=sc_new,
                    revision=rev_new,
                    phase_name=qp.name,
                    timestamp_s=now,
                    last_hotswap_ts=now,
                    live_voice_cmd=cur.live_voice_cmd,
                    ar_overlays=cur.ar_overlays,
                    done=False,
                    phase_queue=(),
                    active_phase=qp,
                    active_anchor=qp.anchor_binding,
                    commit_guard_active=arm_commit,
                    commit_guard_until_s=(now + max(0.05, float(commit_duration_s))) if arm_commit else 0.0,
                    queue_horizon_s=hz_s,
                )
                return rev_new

            new_q = cur.phase_queue + (qp,)
            hz_s = self._compute_horizon_s(cur.active_phase, new_q, current_tcp, v_nom_mps)
            self._snapshot = ControlSnapshot(
                target_tcp=cur.target_tcp,
                target_gripper=cur.target_gripper,
                speed_scale=cur.speed_scale,
                revision=rev_new,
                phase_name=cur.phase_name,
                timestamp_s=now,
                last_hotswap_ts=cur.last_hotswap_ts,
                live_voice_cmd=cur.live_voice_cmd,
                ar_overlays=cur.ar_overlays,
                done=False,
                phase_queue=new_q,
                active_phase=cur.active_phase,
                active_anchor=cur.active_anchor,
                commit_guard_active=cur.commit_guard_active,
                commit_guard_until_s=cur.commit_guard_until_s,
                queue_horizon_s=hz_s,
            )
            return rev_new

    def pop_next_phase(
        self,
        *,
        current_tcp: Optional[Sequence[float]] = None,
        v_nom_mps: float = 0.30,
        commit_duration_s: float = 0.25,
    ) -> Optional[QueuedPhase]:
        """Advance the Fast Clock to the next queued phase (clearing any completed commit lock)."""
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            rev_new = cur.revision + 1
            if not cur.phase_queue:
                self._snapshot = ControlSnapshot(
                    target_tcp=cur.target_tcp,
                    target_gripper=cur.target_gripper,
                    speed_scale=cur.speed_scale,
                    revision=rev_new,
                    phase_name=cur.phase_name,
                    timestamp_s=now,
                    last_hotswap_ts=cur.last_hotswap_ts,
                    live_voice_cmd=cur.live_voice_cmd,
                    ar_overlays=cur.ar_overlays,
                    done=cur.done,
                    phase_queue=(),
                    active_phase=None,
                    active_anchor=None,
                    commit_guard_active=False,
                    commit_guard_until_s=0.0,
                    queue_horizon_s=0.0,
                )
                return None

            nxt = cur.phase_queue[0]
            rest = cur.phase_queue[1:]
            tgt_pose = (
                nxt.anchor_binding.resolve_target_tcp()
                if nxt.anchor_binding is not None
                else nxt.tcp_pose
            )
            sc_new = float(SPEED_LABEL_TO_SCALE.get(nxt.speed, 0.78))
            arm_commit = bool(nxt.commit_lock)
            hz_s = self._compute_horizon_s(nxt, rest, current_tcp, v_nom_mps)
            self._snapshot = ControlSnapshot(
                target_tcp=tgt_pose,
                target_gripper=nxt.gripper,
                speed_scale=sc_new,
                revision=rev_new,
                phase_name=nxt.name,
                timestamp_s=now,
                last_hotswap_ts=now,
                live_voice_cmd=cur.live_voice_cmd,
                ar_overlays=cur.ar_overlays,
                done=False,
                phase_queue=rest,
                active_phase=nxt,
                active_anchor=nxt.anchor_binding,
                commit_guard_active=arm_commit,
                commit_guard_until_s=(now + max(0.05, float(commit_duration_s))) if arm_commit else 0.0,
                queue_horizon_s=hz_s,
            )
            return nxt

    def update_anchor(
        self,
        anchor_id: str,
        new_anchor_xyz: Sequence[float],
        *,
        confidence: float = 1.0,
        timestamp_s: Optional[float] = None,
    ) -> Tuple[int, float]:
        """Medium-Clock (5-20Hz) closed-loop anchor update: `target_tcp(t) = p_anchor(t) + offset`.

        Respects RTC Contact-Commit Guard: while a jaw commit is locked, updates ONLY queued
        post-commit phases so active contact closure never twitches. Returns `(revision, shift_m)`.
        """
        ax, ay, az = float(new_anchor_xyz[0]), float(new_anchor_xyz[1]), float(new_anchor_xyz[2])
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
            raise ValueError(f"Non-finite anchor_xyz: {new_anchor_xyz!r}")
        now = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        with self._lock:
            cur = self._snapshot
            in_commit = cur.commit_guard_active and (now < cur.commit_guard_until_s)
            shift_m = 0.0
            changed = False

            new_active_phase = cur.active_phase
            new_active_anchor = cur.active_anchor
            new_target_tcp = cur.target_tcp
            new_hotswap_ts = cur.last_hotswap_ts

            if (
                not in_commit
                and cur.active_anchor is not None
                and cur.active_anchor.anchor_id == anchor_id
            ):
                old_a = cur.active_anchor.anchor_xyz
                shift_m = math.sqrt((ax - old_a[0]) ** 2 + (ay - old_a[1]) ** 2 + (az - old_a[2]) ** 2)
                upd_a = cur.active_anchor.with_anchor_xyz(
                    (ax, ay, az), confidence=confidence, updated_ts=now
                )
                new_active_anchor = upd_a
                new_target_tcp = upd_a.resolve_target_tcp()
                if cur.active_phase is not None:
                    new_active_phase = QueuedPhase(
                        name=cur.active_phase.name,
                        tcp_pose=new_target_tcp,
                        gripper=cur.active_phase.gripper,
                        speed=cur.active_phase.speed,
                        expect_holding=cur.active_phase.expect_holding,
                        anchor_binding=upd_a,
                        commit_lock=cur.active_phase.commit_lock,
                        estimated_duration_s=cur.active_phase.estimated_duration_s,
                        phase_id=cur.active_phase.phase_id,
                        plan_id=cur.active_phase.plan_id,
                        adapter_phase_id=cur.active_phase.adapter_phase_id,
                    )
                new_hotswap_ts = now
                changed = True

            updated_q: List[QueuedPhase] = []
            for qp in cur.phase_queue:
                if qp.anchor_binding is not None and qp.anchor_binding.anchor_id == anchor_id:
                    old_q = qp.anchor_binding.anchor_xyz
                    q_sh = math.sqrt((ax - old_q[0]) ** 2 + (ay - old_q[1]) ** 2 + (az - old_q[2]) ** 2)
                    shift_m = max(shift_m, q_sh)
                    upd_qa = qp.anchor_binding.with_anchor_xyz(
                        (ax, ay, az), confidence=confidence, updated_ts=now
                    )
                    updated_q.append(
                        QueuedPhase(
                            name=qp.name,
                            tcp_pose=upd_qa.resolve_target_tcp(),
                            gripper=qp.gripper,
                            speed=qp.speed,
                            expect_holding=qp.expect_holding,
                            anchor_binding=upd_qa,
                            commit_lock=qp.commit_lock,
                            estimated_duration_s=qp.estimated_duration_s,
                            phase_id=qp.phase_id,
                            plan_id=qp.plan_id,
                            adapter_phase_id=qp.adapter_phase_id,
                        )
                    )
                    changed = True
                else:
                    updated_q.append(qp)

            if not changed:
                return cur.revision, 0.0

            rev_new = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=new_target_tcp,
                target_gripper=cur.target_gripper,
                speed_scale=cur.speed_scale,
                revision=rev_new,
                phase_name=cur.phase_name,
                timestamp_s=now,
                last_hotswap_ts=new_hotswap_ts,
                live_voice_cmd=cur.live_voice_cmd,
                ar_overlays=cur.ar_overlays,
                done=cur.done,
                phase_queue=tuple(updated_q),
                active_phase=new_active_phase,
                active_anchor=new_active_anchor,
                commit_guard_active=cur.commit_guard_active,
                commit_guard_until_s=cur.commit_guard_until_s,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev_new, float(shift_m)

    def hot_swap(
        self,
        target_tcp: Sequence[float],
        *,
        target_gripper: Optional[float] = None,
        speed_scale: Optional[float] = None,
        speed_label: Optional[str] = None,
        phase_name: Optional[str] = None,
        ar_overlays: Optional[Sequence[Dict[str, Any]]] = None,
        live_voice_cmd: Optional[str] = None,
        anchor_binding: Optional[AnchorBinding] = None,
    ) -> int:
        """Atomically publish a new immutable target snapshot mid-flight."""
        pose_t = self._validate_pose(target_tcp)
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            g_new = (
                cur.target_gripper
                if target_gripper is None
                else float(max(0.0, min(1.0, float(target_gripper))))
            )
            if speed_label is not None:
                sc_new = float(SPEED_LABEL_TO_SCALE.get(str(speed_label).lower(), 0.78))
            elif speed_scale is not None:
                sc_new = float(max(0.15, min(1.5, float(speed_scale))))
            else:
                sc_new = cur.speed_scale

            pn_new = cur.phase_name if phase_name is None else str(phase_name)
            ar_new = (
                cur.ar_overlays
                if ar_overlays is None
                else tuple(dict(o) for o in ar_overlays)
            )
            vc_new = cur.live_voice_cmd if live_voice_cmd is None else live_voice_cmd
            ab_new = cur.active_anchor if anchor_binding is None else anchor_binding
            rev_new = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=pose_t,
                target_gripper=g_new,
                speed_scale=sc_new,
                revision=rev_new,
                phase_name=pn_new,
                timestamp_s=now,
                last_hotswap_ts=now,
                live_voice_cmd=vc_new,
                ar_overlays=ar_new,
                done=cur.done,
                phase_queue=cur.phase_queue,
                active_phase=cur.active_phase,
                active_anchor=ab_new,
                commit_guard_active=cur.commit_guard_active,
                commit_guard_until_s=cur.commit_guard_until_s,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev_new

    def update_gripper(self, width_norm: float) -> int:
        """Atomically update normalized gripper target (1.0=open, 0.0=closed)."""
        g_new = float(max(0.0, min(1.0, float(width_norm))))
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            rev_new = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=cur.target_tcp,
                target_gripper=g_new,
                speed_scale=cur.speed_scale,
                revision=rev_new,
                phase_name=cur.phase_name,
                timestamp_s=now,
                last_hotswap_ts=cur.last_hotswap_ts,
                live_voice_cmd=cur.live_voice_cmd,
                ar_overlays=cur.ar_overlays,
                done=cur.done,
                phase_queue=cur.phase_queue,
                active_phase=cur.active_phase,
                active_anchor=cur.active_anchor,
                commit_guard_active=cur.commit_guard_active,
                commit_guard_until_s=cur.commit_guard_until_s,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev_new


# ---------------------------------------------------------------------------
# Independent Real-Time Local Safety Envelope (< 0.05 ms, Zero VLM Blocking)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetyEnvelope:
    """Calibrated workspace, mounting kinematics, and force limits enforced locally on every tick."""

    frame_id: str = "robot_base"
    shoulder_pos: Tuple[float, float, float] = (0.0, 0.0, 0.333)
    base_xy: Optional[Tuple[float, float]] = None
    z_min: float = float("nan")
    z_max: float = DEFAULT_WORKSPACE_Z_MAX
    x_bounds: Tuple[float, float] = DEFAULT_WORKSPACE_X
    y_bounds: Tuple[float, float] = DEFAULT_WORKSPACE_Y
    max_reach_m: float = DEFAULT_MAX_ARM_REACH_M
    min_base_radius_m: float = DEFAULT_MIN_BASE_RADIUS_M
    force_limit_n: float = 350.0
    force_hard_limit_n: Optional[float] = None
    force_sustain_s: float = 0.0
    max_telemetry_age_s: float = 0.25
    support_plane_valid: bool = False

    @property
    def effective_base_xy(self) -> Tuple[float, float]:
        if self.base_xy is not None:
            return (float(self.base_xy[0]), float(self.base_xy[1]))
        return (float(self.shoulder_pos[0]), float(self.shoulder_pos[1]))

    @classmethod
    def from_observation(
        cls,
        obs: Optional[Mapping[str, Any]],
        *,
        env: Optional[Any] = None,
        require_valid_workcell: bool = False,
        **overrides: Any,
    ) -> "SafetyEnvelope":
        """Build a frame-consistent `SafetyEnvelope` from calibrated observation/adapter metadata.

        Reads mounting-dependent `shoulder_pos_frame`, `z_table_safe`, `coordinate_frame`/`frame_id`,
        `support_plane_valid`, and `workspace_bounds` directly from `obs` (falling back to symmetric
        URDF reach-sphere bounds centered on `shoulder_pos` — never an asymmetric frontal box!).
        """
        obs_d: Mapping[str, Any] = obs if isinstance(obs, Mapping) else {}
        wb = obs_d.get("workspace_bounds") if isinstance(obs_d.get("workspace_bounds"), Mapping) else {}
        plane_valid_raw = obs_d.get("support_plane_valid")
        if plane_valid_raw is None and env is not None:
            plane_valid_raw = getattr(env, "support_plane_valid", False)
        support_plane_valid = bool(plane_valid_raw is True)

        if require_valid_workcell and (not support_plane_valid or not wb):
            raise ValueError(
                f"Workcell calibration invalid or missing workspace_bounds "
                f"(support_plane_valid={support_plane_valid}, has_workspace_bounds={bool(wb)})"
            )

        frame_id = str(
            obs_d.get("frame_id")
            or obs_d.get("coordinate_frame")
            or getattr(env, "coordinate_frame", "robot_base")
        )

        raw_sh = (
            obs_d.get("shoulder_pos_frame")
            if obs_d.get("shoulder_pos_frame") is not None
            else obs_d.get("shoulder_pos")
        )
        if raw_sh is None and env is not None:
            raw_sh = getattr(env, "shoulder_pos_frame", None)
        if raw_sh is not None:
            sh_arr = np.asarray(raw_sh, dtype=np.float64).reshape(-1)
            if sh_arr.size >= 3 and np.all(np.isfinite(sh_arr[:3])):
                shoulder_pos = (float(sh_arr[0]), float(sh_arr[1]), float(sh_arr[2]))
            else:
                shoulder_pos = (
                    float(DEFAULT_SHOULDER_POS[0]),
                    float(DEFAULT_SHOULDER_POS[1]),
                    float(DEFAULT_SHOULDER_POS[2]),
                )
        else:
            shoulder_pos = (
                float(DEFAULT_SHOULDER_POS[0]),
                float(DEFAULT_SHOULDER_POS[1]),
                float(DEFAULT_SHOULDER_POS[2]),
            )

        raw_bxy = obs_d.get("base_xy")
        if raw_bxy is not None:
            b_arr = np.asarray(raw_bxy, dtype=np.float64).reshape(-1)
            base_xy: Tuple[float, float] = (
                (float(b_arr[0]), float(b_arr[1]))
                if (b_arr.size >= 2 and np.all(np.isfinite(b_arr[:2])))
                else (shoulder_pos[0], shoulder_pos[1])
            )
        else:
            base_xy = (shoulder_pos[0], shoulder_pos[1])

        raw_reach = (
            wb.get("max_arm_reach_m")
            if wb.get("max_arm_reach_m") is not None
            else (wb.get("max_reach_m") if wb.get("max_reach_m") is not None else obs_d.get("max_reach_m"))
        )
        max_reach_m = (
            float(raw_reach)
            if (raw_reach is not None and math.isfinite(float(raw_reach)) and float(raw_reach) > 0.1)
            else DEFAULT_MAX_ARM_REACH_M
        )

        raw_z_min = obs_d.get("z_table_safe")
        if raw_z_min is None:
            raw_z_min = wb.get("z_min")
        if raw_z_min is None and env is not None:
            raw_z_min = getattr(env, "z_table_safe", None)
        if raw_z_min is not None and math.isfinite(float(raw_z_min)):
            z_min = float(raw_z_min)
        else:
            support_plane_valid = False
            z_min = float("nan")

        raw_z_max = wb.get("z_max") if wb.get("z_max") is not None else obs_d.get("z_max")
        if raw_z_max is not None and math.isfinite(float(raw_z_max)):
            # Strictly honor explicit operator/workcell Z ceiling (never raise it!)
            z_max = max(float(raw_z_max), z_min) if math.isfinite(z_min) else float(raw_z_max)
        else:
            # Default strictly from URDF reach sphere centered on shoulder_pos
            z_max = (
                max(float(shoulder_pos[2]) + max_reach_m, z_min + 0.15)
                if math.isfinite(z_min)
                else float(shoulder_pos[2]) + max_reach_m
            )

        raw_xb = wb.get("x") if wb.get("x") is not None else obs_d.get("x_bounds")
        x_bounds = (
            (float(raw_xb[0]), float(raw_xb[1]))
            if (raw_xb is not None and len(raw_xb) >= 2)
            else (shoulder_pos[0] - max_reach_m, shoulder_pos[0] + max_reach_m)
        )

        raw_yb = wb.get("y") if wb.get("y") is not None else obs_d.get("y_bounds")
        y_bounds = (
            (float(raw_yb[0]), float(raw_yb[1]))
            if (raw_yb is not None and len(raw_yb) >= 2)
            else (shoulder_pos[1] - max_reach_m, shoulder_pos[1] + max_reach_m)
        )

        raw_base_r = (
            wb.get("min_base_radius_m")
            if wb.get("min_base_radius_m") is not None
            else obs_d.get("min_base_radius_m")
        )
        min_base_radius_m = (
            float(raw_base_r)
            if (raw_base_r is not None and math.isfinite(float(raw_base_r)) and float(raw_base_r) >= 0.0)
            else DEFAULT_MIN_BASE_RADIUS_M
        )

        kwargs: Dict[str, Any] = {
            "frame_id": frame_id,
            "shoulder_pos": shoulder_pos,
            "base_xy": base_xy,
            "z_min": z_min,
            "z_max": z_max,
            "x_bounds": x_bounds,
            "y_bounds": y_bounds,
            "max_reach_m": max_reach_m,
            "min_base_radius_m": min_base_radius_m,
            "support_plane_valid": support_plane_valid,
        }
        for k, v in overrides.items():
            if v is not None:
                kwargs[k] = v
        return cls(**kwargs)


DEFAULT_SAFETY_ENVELOPE = SafetyEnvelope()


def clamp_safety_envelope(
    target_tcp: Sequence[float],
    cur_force: Optional[float] = None,
    *,
    cur_tcp: Optional[Sequence[float]] = None,
    envelope: Optional[SafetyEnvelope] = None,
    z_min: Optional[float] = None,
    z_max: float = DEFAULT_WORKSPACE_Z_MAX,
    x_bounds: Tuple[float, float] = DEFAULT_WORKSPACE_X,
    y_bounds: Tuple[float, float] = DEFAULT_WORKSPACE_Y,
    shoulder_pos: Optional[Sequence[float]] = None,
    base_xy: Optional[Sequence[float]] = None,
    max_reach_m: float = DEFAULT_MAX_ARM_REACH_M,
    min_base_radius_m: float = DEFAULT_MIN_BASE_RADIUS_M,
    force_limit_n: float = 350.0,
) -> np.ndarray:
    """Clamp any 6-DoF TCP pose into a calibrated safety envelope; fails closed without a calibrated floor."""
    if envelope is not None:
        if getattr(envelope, "support_plane_valid", False) is not True or not math.isfinite(float(envelope.z_min)):
            raise ValueError("support_plane_uncalibrated: SafetyEnvelope has invalid support plane or non-finite z_min.")
        z_min = float(envelope.z_min)
        z_max = float(envelope.z_max)
        x_bounds = envelope.x_bounds
        y_bounds = envelope.y_bounds
        shoulder_pos = envelope.shoulder_pos if shoulder_pos is None else shoulder_pos
        base_xy = envelope.effective_base_xy if base_xy is None else base_xy
        max_reach_m = float(envelope.max_reach_m)
        min_base_radius_m = float(envelope.min_base_radius_m)
        force_limit_n = float(envelope.force_limit_n)
    elif z_min is None or not math.isfinite(float(z_min)):
        raise ValueError("support_plane_uncalibrated: explicit finite z_min or calibrated SafetyEnvelope is required.")
    else:
        z_min = float(z_min)

    sh_vec = (
        np.asarray(shoulder_pos[:3], dtype=np.float64)
        if shoulder_pos is not None
        else DEFAULT_SHOULDER_POS
    )
    bx, by = (
        (float(base_xy[0]), float(base_xy[1]))
        if base_xy is not None
        else (float(sh_vec[0]), float(sh_vec[1]))
    )

    if cur_force is not None and (not math.isfinite(float(cur_force)) or float(cur_force) > float(force_limit_n)):
        if cur_tcp is not None:
            safe = np.asarray(cur_tcp[:6], dtype=np.float64).copy()
            safe[2] = max(float(z_min), safe[2])
            return safe

    out = np.asarray(target_tcp[:6], dtype=np.float64).copy()
    if not np.all(np.isfinite(out)):
        if cur_tcp is not None:
            safe = np.asarray(cur_tcp[:6], dtype=np.float64).copy()
            safe[2] = max(float(z_min), safe[2])
            return safe
        raise ValueError(f"Non-finite pose passed to clamp_safety_envelope: {target_tcp!r}")

    # 1. Tabletop floor & workspace box
    out[0] = float(np.clip(out[0], x_bounds[0], x_bounds[1]))
    out[1] = float(np.clip(out[1], y_bounds[0], y_bounds[1]))
    out[2] = float(np.clip(out[2], z_min, z_max))

    # 2. Calibrated robot pedestal exclusion cylinder (anchored at mounting base_xy)
    dx_b = out[0] - bx
    dy_b = out[1] - by
    xy_r = math.hypot(dx_b, dy_b)
    if xy_r < min_base_radius_m:
        if xy_r > 1e-6:
            scale = min_base_radius_m / xy_r
            out[0] = bx + dx_b * scale
            out[1] = by + dy_b * scale
        else:
            out[0] = bx + min_base_radius_m
            out[1] = by

    # 3. Calibrated shoulder kinematic reach sphere (mounting-aware in active frame_id)
    rel = out[:3] - sh_vec
    dist = _norm3(rel)
    if dist > max_reach_m and dist > 1e-6:
        out[:3] = sh_vec + rel * (max_reach_m / dist)
        out[2] = max(float(z_min), min(float(z_max), out[2]))

    return out


# ---------------------------------------------------------------------------
# C1 Smooth Linear-Sqrt Braking Profile & Strict Bounded-Jerk Filter
# ---------------------------------------------------------------------------
def _c1_braking_profile(err: np.ndarray, v_lim: float, a_eff: float, k_lin: float) -> np.ndarray:
    """Exact C1-continuous linear-to-sqrt braking velocity reference per axis."""
    a_safe = max(1e-6, float(a_eff))
    k_safe = max(1e-6, float(k_lin))
    e0 = a_safe / (k_safe * k_safe)
    abs_e = np.abs(err)
    sign_e = np.sign(err)

    v_lin = k_safe * abs_e
    v_sqrt = np.sqrt(np.maximum(0.0, 2.0 * a_safe * (abs_e - 0.5 * e0)))
    mag = np.where(abs_e <= e0, v_lin, v_sqrt)
    mag = np.minimum(mag, float(v_lim))
    return sign_e * mag


@dataclass
class OTGConfig:
    """Physical Cartesian & angular kinematic limits (Franka Panda safe defaults)."""

    v_max: float = 0.45           # Hard max Cartesian speed (m/s; Panda max = 1.7 m/s)
    a_max: float = 2.60           # Hard max Cartesian acceleration (m/s^2; Panda max = 13 m/s^2)
    j_max: float = 35.0           # Hard max Cartesian jerk (m/s^3)
    w_max: float = 1.40           # Hard max angular speed (rad/s; Panda max = 2.5 rad/s)
    alpha_max: float = 8.50       # Hard max angular acceleration (rad/s^2)
    j_rot_max: float = 110.0      # Hard max angular jerk (rad/s^3)
    substeps: int = 3             # Internal exact cubic substeps per control tick
    pos_kp: float = 7.5           # Terminal linear convergence gain (1/s)
    vel_kv: float = 22.0          # Velocity-to-acceleration linear gain (1/s)
    rot_kp: float = 7.5           # Rotational terminal gain (1/s)
    rot_kv: float = 20.0          # Angular velocity-to-accel gain (1/s)
    max_plant_lead_m: float = 0.042    # Smooth target-lead bound when plant lags
    max_plant_lead_rad: float = 0.25   # Smooth rotational lead bound when plant lags
    safety: SafetyEnvelope = field(default_factory=SafetyEnvelope)


class SmoothHotSwapOTG:
    """Strict bounded-jerk (C2 position, C1 velocity, C0 acceleration) online trajectory filter.

    Guarantees on the EMITTED trajectory (zero post-integration overwrites or snaps):
    - Strictly bounded jerk `||j|| <= cfg.j_max` and `||j_rot|| <= cfg.j_rot_max` on every
      substep, including 15 cm mid-flight hot-swaps, 180-deg reversals, sudden `speed_scale`
      drops, heavy plant lag, and terminal capture.
    - Enforces `SafetyEnvelope` (including vertical braking-distance floor margin) on BOTH
      the goal and the emitted next command.
    - Latches an active zero-velocity braking stop (and freezes gripper actuation) when
      external force exceeds `force_limit_n`, inputs are non-finite, or required safety
      telemetry is missing/stale.
    """

    def __init__(self, config: Optional[OTGConfig] = None) -> None:
        self.cfg = config if config is not None else OTGConfig()
        self._initialized: bool = False

        # Continuous internal state in robot_base frame
        self.pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self.acc: np.ndarray = np.zeros(3, dtype=np.float64)

        self.rot: np.ndarray = np.eye(3, dtype=np.float64)
        self.omega: np.ndarray = np.zeros(3, dtype=np.float64)
        self.alpha: np.ndarray = np.zeros(3, dtype=np.float64)

        # Diagnostics & latched safety state
        self.last_jerk: np.ndarray = np.zeros(3, dtype=np.float64)
        self.last_rot_jerk: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_target_pos: Optional[np.ndarray] = None
        self.hotswap_count: int = 0

        self.safety_latched: bool = False
        self.safety_latch_reason: str = ""
        self._last_safe_gripper: float = 1.0
        self._force_overload_s: float = 0.0
        self._rtc_blend_from_p: Optional[np.ndarray] = None
        self._rtc_blend_from_R: Optional[np.ndarray] = None
        self._rtc_blend_dur: float = 0.0
        self._rtc_blend_elapsed: float = 0.0

    @property
    def config(self) -> OTGConfig:
        """Read-only alias for `self.cfg`."""
        return self.cfg

    def update_safety_envelope(self, envelope: SafetyEnvelope) -> None:
        """Atomically update the active calibrated `SafetyEnvelope` (e.g., on frame/plane re-sync)."""
        if not isinstance(envelope, SafetyEnvelope):
            raise TypeError(f"Expected SafetyEnvelope, got {type(envelope).__name__}")
        self.cfg.safety = envelope

    def reset(
        self,
        initial_tcp: Sequence[float],
        initial_vel: Optional[Sequence[float]] = None,
        initial_acc: Optional[Sequence[float]] = None,
        initial_gripper: float = 1.0,
    ) -> None:
        """Initialize or reset OTG state cleanly to a measured robot TCP pose."""
        if (
            getattr(self.cfg.safety, "support_plane_valid", False) is True
            and math.isfinite(float(self.cfg.safety.z_min))
        ):
            tcp = clamp_safety_envelope(initial_tcp, envelope=self.cfg.safety)
        else:
            tcp = np.asarray(initial_tcp[:6], dtype=np.float64).copy()
            if tcp.shape[0] < 6 or not np.all(np.isfinite(tcp)):
                raise ValueError(f"Non-finite initial_tcp passed to SmoothHotSwapOTG.reset: {initial_tcp!r}")
        self.pos = tcp[:3].copy()
        self.rot = euler_xyz_to_mat(tcp[3:6])
        if initial_vel is not None:
            v6 = np.asarray(initial_vel, dtype=np.float64)
            self.vel = v6[:3].copy()
            self.omega = v6[3:6].copy() if len(v6) >= 6 else np.zeros(3, dtype=np.float64)
        else:
            self.vel = np.zeros(3, dtype=np.float64)
            self.omega = np.zeros(3, dtype=np.float64)
        if initial_acc is not None:
            a6 = np.asarray(initial_acc, dtype=np.float64)
            self.acc = a6[:3].copy()
            self.alpha = a6[3:6].copy() if len(a6) >= 6 else np.zeros(3, dtype=np.float64)
        else:
            self.acc = np.zeros(3, dtype=np.float64)
            self.alpha = np.zeros(3, dtype=np.float64)
        self.last_jerk = np.zeros(3, dtype=np.float64)
        self.last_rot_jerk = np.zeros(3, dtype=np.float64)
        self._last_target_pos = None
        self._last_safe_gripper = float(max(0.0, min(1.0, float(initial_gripper))))
        self.safety_latched = False
        self.safety_latch_reason = ""
        self._force_overload_s = 0.0
        self._initialized = True

    def start_rtc_blend(
        self, prev_target_tcp: Sequence[float], *, blend_duration_s: float = 0.20
    ) -> None:
        """Start a quintic C^2 minimum-jerk cross-fade from prev_target_tcp onto incoming RTC targets."""
        dur = max(0.0, min(0.5, float(blend_duration_s)))
        if dur <= 1e-4 or len(prev_target_tcp) < 6:
            self._rtc_blend_dur = 0.0
            self._rtc_blend_from_p = None
            self._rtc_blend_from_R = None
            return
        arr = np.asarray(prev_target_tcp[:6], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            return
        self._rtc_blend_from_p = arr[:3].copy()
        self._rtc_blend_from_R = euler_xyz_to_mat(arr[3:6])
        self._rtc_blend_dur = dur
        self._rtc_blend_elapsed = 0.0

    def latch_safety_stop(self, reason: str) -> None:
        """Latch an active jerk-limited braking stop and freeze gripper actuation."""
        if not self.safety_latched:
            self.safety_latched = True
            self.safety_latch_reason = str(reason)

    def reset_safety_latch(self, current_tcp: Optional[Sequence[float]] = None) -> None:
        """Explicitly clear a latched safety stop once the fault condition is cleared."""
        self.safety_latched = False
        self.safety_latch_reason = ""
        self._force_overload_s = 0.0
        if current_tcp is not None:
            self.reset(current_tcp, initial_gripper=self._last_safe_gripper)

    def _integrate_step(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
        rot: np.ndarray,
        omega: np.ndarray,
        alpha: np.ndarray,
        tgt_pos: np.ndarray,
        tgt_rot: np.ndarray,
        speed_scale: float,
        dt: float,
        *,
        z_min: float,
        z_max: float = DEFAULT_WORKSPACE_Z_MAX,
        x_bounds: Tuple[float, float] = DEFAULT_WORKSPACE_X,
        y_bounds: Tuple[float, float] = DEFAULT_WORKSPACE_Y,
        braking_stop: bool = False,
        substeps_override: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance `(p, v, a, R, w, alpha)` with strict `||j|| <= j_max` and ZERO overwrites."""
        cfg = self.cfg
        sc = max(0.15, min(1.5, float(speed_scale)))

        # Hard physical jerk ceiling stays constant so speed_scale drops NEVER spike jerk!
        v_lim = min(cfg.v_max, cfg.v_max * sc)
        a_lim = min(cfg.a_max, cfg.a_max * max(0.50, min(1.0, sc)))
        j_hard = cfg.j_max

        w_lim = min(cfg.w_max, cfg.w_max * sc)
        al_lim = min(cfg.alpha_max, cfg.alpha_max * max(0.50, min(1.0, sc)))
        jr_hard = cfg.j_rot_max

        n_sub = max(1, int(substeps_override if substeps_override is not None else cfg.substeps))
        h = float(dt) / float(n_sub)
        h2_half = 0.5 * h * h
        h3_sixth = (h * h * h) / 6.0

        p = pos.copy()
        v = vel.copy()
        a = acc.copy()
        R_cur = rot.copy()
        w = omega.copy()
        al = alpha.copy()
        j_last = np.zeros(3, dtype=np.float64)
        jr_last = np.zeros(3, dtype=np.float64)

        a_brake = 0.55 * a_lim
        j_brake = 0.75 * j_hard
        al_brake = 0.55 * al_lim
        jr_brake = 0.75 * jr_hard
        tau_j = max(h, 0.012)
        t_ramp_p = 0.5 * a_brake / max(j_brake, 1e-6)
        t_ramp_r = 0.5 * al_brake / max(jr_brake, 1e-6)

        for _ in range(n_sub):
            # --- 1. Cartesian R^3 strict bounded-jerk update ---
            if braking_stop:
                v_des = np.zeros(3, dtype=np.float64)
            else:
                e_p = (tgt_pos - p) - v * t_ramp_p
                v_des = _c1_braking_profile(e_p, v_lim, a_brake, cfg.pos_kp)
                v_des_norm = _norm3(v_des)
                if v_des_norm > v_lim:
                    v_des = v_des * (v_lim / v_des_norm)

                # Swept braking-distance safety across ALL 6 workspace AABB faces so
                # the integrator smoothly brakes before touching any wall/floor/ceiling
                # (zero fence-approach projection kink, internal state matches emitted pose).
                inv_2a = 1.0 / (2.0 * max(a_brake, 1e-6))
                bounds = (
                    (float(x_bounds[0]), float(x_bounds[1])),
                    (float(y_bounds[0]), float(y_bounds[1])),
                    (float(z_min), float(z_max)),
                )
                for ax_i, (lo_b, hi_b) in enumerate(bounds):
                    vi = float(v[ax_i])
                    if vi < 0.0:
                        v_mag = -vi
                        p_stop = float(p[ax_i]) - (v_mag * v_mag) * inv_2a - v_mag * t_ramp_p
                        if p_stop <= lo_b + 0.002 and v_des[ax_i] < 0.0:
                            v_des[ax_i] = 0.0
                    elif vi > 0.0:
                        p_stop = float(p[ax_i]) + (vi * vi) * inv_2a + vi * t_ramp_p
                        if p_stop >= hi_b - 0.002 and v_des[ax_i] > 0.0:
                            v_des[ax_i] = 0.0

            # Velocity-error feedback with acceleration-stopping lookahead; naturally decelerates
            # smoothly if `||v|| > v_lim` after a sudden speed_scale drop (NO velocity rescaling!)
            e_v = (v_des - v) - (a * np.abs(a)) / (2.0 * j_brake)
            a_des = _c1_braking_profile(e_v, a_lim, j_brake, cfg.vel_kv)
            a_des_norm = _norm3(a_des)
            if a_des_norm > a_lim:
                a_des = a_des * (a_lim / a_des_norm)

            # Enforce strict jerk ceiling ||j|| <= j_hard (never violated even on a_lim drops!)
            j = (a_des - a) / tau_j
            j_norm = _norm3(j)
            if j_norm > j_hard:
                j = j * (j_hard / j_norm)

            # Exact cubic integration of constant jerk `j` over `h` — ZERO post-overwrites!
            p = p + v * h + a * h2_half + j * h3_sixth
            v = v + a * h + j * h2_half
            a = a + j * h
            j_last = j

            # --- 2. Orientation SO(3) strict bounded-jerk update (Lie algebra so(3)) ---
            if braking_stop:
                w_des = np.zeros(3, dtype=np.float64)
            else:
                e_r = rotmat_to_rotvec(tgt_rot @ R_cur.T) - w * t_ramp_r
                w_des = _c1_braking_profile(e_r, w_lim, al_brake, cfg.rot_kp)
                wd_n = _norm3(w_des)
                if wd_n > w_lim:
                    w_des = w_des * (w_lim / wd_n)

            e_w = (w_des - w) - (al * np.abs(al)) / (2.0 * jr_brake)
            al_des = _c1_braking_profile(e_w, al_lim, jr_brake, cfg.rot_kv)
            ad_n = _norm3(al_des)
            if ad_n > al_lim:
                al_des = al_des * (al_lim / ad_n)

            jr = (al_des - al) / tau_j
            jr_n = _norm3(jr)
            if jr_n > jr_hard:
                jr = jr * (jr_hard / jr_n)

            dtheta = w * h + al * h2_half + jr * h3_sixth
            R_cur = rotvec_to_rotmat(dtheta) @ R_cur
            w = w + al * h + jr * h2_half
            al = al + jr * h
            jr_last = jr

        return p, v, a, R_cur, w, al, j_last, jr_last

    def update(
        self,
        *,
        target_pos: Sequence[float],
        dt: float = 0.05,
        speed_scale: float = 1.0,
        current_pos: Optional[Sequence[float]] = None,
        current_vel: Optional[Sequence[float]] = None,
        sync_plant_lag: bool = True,
        braking_stop: bool = False,
        z_min: Optional[float] = None,
    ) -> np.ndarray:
        """Advance OTG by `dt` and emit the next safety-verified 6-DoF TCP setpoint.

        Smooth plant-lag compliance operates ONLY on the effective target fed into the
        jerk-limited integrator — never overwriting `(pos, vel, acc, rot, omega, alpha)` —
        preserving strict continuity across hot-swaps, reversals, scale drops, and lag.
        """
        saf = self.cfg.safety
        if (getattr(saf, "support_plane_valid", False) is not True) or (
            not math.isfinite(float(saf.z_min))
        ):
            self.safety_latched = True
            self.safety_reason = "uncalibrated_support_plane"
            hold_src = (
                current_pos
                if current_pos is not None
                else np.concatenate([self.pos, mat_to_euler_xyz(self.rot)])
            )
            hold_cmd = np.asarray(hold_src, dtype=np.float64).reshape(-1)[:6].copy()
            self.pos = hold_cmd[:3].copy()
            self.vel = np.zeros(3, dtype=np.float64)
            self.acc = np.zeros(3, dtype=np.float64)
            self.rot = euler_xyz_to_mat(hold_cmd[3:6])
            self.omega = np.zeros(3, dtype=np.float64)
            self.alpha = np.zeros(3, dtype=np.float64)
            return hold_cmd
        z_floor = float(saf.z_min if z_min is None else max(saf.z_min, float(z_min)))
        tgt = clamp_safety_envelope(
            target_pos,
            cur_tcp=current_pos,
            z_min=z_floor,
            z_max=saf.z_max,
            x_bounds=saf.x_bounds,
            y_bounds=saf.y_bounds,
            shoulder_pos=saf.shoulder_pos,
            base_xy=saf.effective_base_xy,
            max_reach_m=saf.max_reach_m,
            min_base_radius_m=saf.min_base_radius_m,
            force_limit_n=saf.force_limit_n,
        )
        tgt_p = tgt[:3]
        tgt_R = euler_xyz_to_mat(tgt[3:6])
        if (
            self._rtc_blend_dur > 0.0
            and self._rtc_blend_from_p is not None
            and self._rtc_blend_from_R is not None
            and not braking_stop
        ):
            self._rtc_blend_elapsed += max(0.0, float(dt))
            u = min(1.0, self._rtc_blend_elapsed / self._rtc_blend_dur)
            w = (u ** 3) * (10.0 - 15.0 * u + 6.0 * (u ** 2))
            tgt_p = (1.0 - w) * self._rtc_blend_from_p + w * tgt_p
            tgt_p[2] = max(z_floor, float(tgt_p[2]))
            d_rv = rotmat_to_rotvec(tgt_R @ self._rtc_blend_from_R.T)
            tgt_R = rotvec_to_rotmat(w * d_rv) @ self._rtc_blend_from_R
            if u >= 1.0:
                self._rtc_blend_dur = 0.0
                self._rtc_blend_from_p = None
                self._rtc_blend_from_R = None

        if not self._initialized:
            if current_pos is not None:
                self.reset(current_pos, initial_vel=current_vel)
            else:
                self.reset(tgt)

        if self._last_target_pos is not None:
            if _norm3(tgt_p - self._last_target_pos) > 0.005:
                self.hotswap_count += 1
        self._last_target_pos = tgt_p.copy()

        # Smooth target-lead compliance when real plant lags behind virtual OTG state:
        # bounds effective lookahead target relative to plant without touching (p, v, a)!
        eff_tgt_p = tgt_p
        eff_tgt_R = tgt_R
        if sync_plant_lag and current_pos is not None and not braking_stop:
            plant_tcp = np.asarray(current_pos[:6], dtype=np.float64)
            if np.all(np.isfinite(plant_tcp)):
                plant_to_tgt = tgt_p - plant_tcp[:3]
                p2t_norm = _norm3(plant_to_tgt)
                if p2t_norm > self.cfg.max_plant_lead_m and p2t_norm > 1e-6:
                    # Smoothly bound effective target to max_plant_lead_m ahead of measured plant
                    eff_tgt_p = plant_tcp[:3] + plant_to_tgt * (self.cfg.max_plant_lead_m / p2t_norm)
                    eff_tgt_p[2] = max(z_floor, float(eff_tgt_p[2]))

                plant_R = euler_xyz_to_mat(plant_tcp[3:6])
                rot_p2t = rotmat_to_rotvec(tgt_R @ plant_R.T)
                rp2t_n = _norm3(rot_p2t)
                if rp2t_n > self.cfg.max_plant_lead_rad and rp2t_n > 1e-6:
                    eff_tgt_R = rotvec_to_rotmat(rot_p2t * (self.cfg.max_plant_lead_rad / rp2t_n)) @ plant_R

        (
            self.pos,
            self.vel,
            self.acc,
            self.rot,
            self.omega,
            self.alpha,
            self.last_jerk,
            self.last_rot_jerk,
        ) = self._integrate_step(
            self.pos,
            self.vel,
            self.acc,
            self.rot,
            self.omega,
            self.alpha,
            eff_tgt_p,
            eff_tgt_R,
            speed_scale,
            dt,
            z_min=z_floor,
            z_max=saf.z_max,
            x_bounds=saf.x_bounds,
            y_bounds=saf.y_bounds,
            braking_stop=(braking_stop or self.safety_latched),
        )

        euler = mat_to_euler_xyz(self.rot)
        raw_cmd = np.array(
            [self.pos[0], self.pos[1], self.pos[2], euler[0], euler[1], euler[2]],
            dtype=np.float64,
        )
        # Enforce independent local safety fence on the ACTUAL emitted command!
        safe_cmd = clamp_safety_envelope(
            raw_cmd,
            cur_tcp=current_pos,
            z_min=z_floor,
            z_max=saf.z_max,
            x_bounds=saf.x_bounds,
            y_bounds=saf.y_bounds,
            shoulder_pos=saf.shoulder_pos,
            base_xy=saf.effective_base_xy,
            max_reach_m=saf.max_reach_m,
            min_base_radius_m=saf.min_base_radius_m,
            force_limit_n=saf.force_limit_n,
        )
        return safe_cmd

    def step_shared_state(
        self,
        state: SharedControlState,
        *,
        current_tcp: Optional[Sequence[float]] = None,
        current_vel: Optional[Sequence[float]] = None,
        cur_force_n: Optional[float] = None,
        force_timestamp_s: Optional[float] = None,
        require_force_telemetry: bool = False,
        z_min: Optional[float] = None,
        dt: float = 0.05,
    ) -> Tuple[np.ndarray, float]:
        """Read one coherent immutable snapshot, enforce latched safety, and emit `(next_tcp, gripper)`."""
        snap = state.snapshot()
        saf = self.cfg.safety
        z_floor = float(saf.z_min if z_min is None else z_min)
        now = time.perf_counter()

        # 1. Validate workcell calibration & safety telemetry; latch faults immediately
        if not saf.support_plane_valid:
            self.latch_safety_stop("uncalibrated_support_plane")
        elif current_tcp is not None and not np.all(np.isfinite(np.asarray(current_tcp[:6], dtype=np.float64))):
            self.latch_safety_stop("non_finite_current_tcp")
        elif require_force_telemetry and cur_force_n is None:
            self.latch_safety_stop("missing_force_telemetry")
        elif cur_force_n is not None:
            f_val = float(cur_force_n)
            hard_lim = (
                float(saf.force_hard_limit_n)
                if saf.force_hard_limit_n is not None
                else float(saf.force_limit_n * 2.0)
            )
            if not math.isfinite(f_val):
                self.latch_safety_stop("non_finite_force_telemetry")
            elif f_val > hard_lim:
                self.latch_safety_stop(f"force_hard_overload:{f_val:.1f}N>{hard_lim:.1f}N")
            elif f_val > saf.force_limit_n:
                self._force_overload_s += max(0.0, float(dt))
                if self._force_overload_s >= float(saf.force_sustain_s) - 1e-9:
                    self.latch_safety_stop(
                        f"force_overload:{f_val:.1f}N>{saf.force_limit_n:.1f}N"
                    )
            else:
                self._force_overload_s = 0.0
        if force_timestamp_s is not None and (now - float(force_timestamp_s)) > saf.max_telemetry_age_s:
            self.latch_safety_stop(
                f"stale_force_telemetry:{(now - float(force_timestamp_s))*1000.0:.0f}ms"
            )

        # 2. If latched: active zero-velocity braking stop & freeze last safe gripper!
        if self.safety_latched:
            brake_target = current_tcp if current_tcp is not None else snap.target_tcp
            next_tcp = self.update(
                target_pos=brake_target,
                dt=dt,
                speed_scale=1.0,
                current_pos=current_tcp,
                current_vel=current_vel,
                sync_plant_lag=False,
                braking_stop=True,
                z_min=z_floor,
            )
            return next_tcp, self._last_safe_gripper

        # 3. Nominal operation: clamp target & integrate strictly inside dynamic z_floor & AABB
        safe_tgt = clamp_safety_envelope(
            snap.target_tcp,
            cur_force=cur_force_n,
            cur_tcp=current_tcp,
            z_min=z_floor,
            z_max=saf.z_max,
            x_bounds=saf.x_bounds,
            y_bounds=saf.y_bounds,
            shoulder_pos=saf.shoulder_pos,
            base_xy=saf.effective_base_xy,
            max_reach_m=saf.max_reach_m,
            min_base_radius_m=saf.min_base_radius_m,
            force_limit_n=saf.force_limit_n,
        )
        next_tcp = self.update(
            target_pos=safe_tgt,
            dt=dt,
            speed_scale=snap.speed_scale,
            current_pos=current_tcp,
            current_vel=current_vel,
            z_min=z_floor,
        )
        self._last_safe_gripper = float(snap.target_gripper)
        return next_tcp, self._last_safe_gripper

    def preview_arc(
        self,
        target_pos: Sequence[float],
        *,
        n_points: int = 12,
        dt: float = 0.05,
        speed_scale: float = 1.0,
        stop_tol_m: float = 0.005,
    ) -> List[List[float]]:
        """Roll out future curved trajectory without mutating OTG state (for AR HUD)."""
        saf = self.cfg.safety
        tgt = clamp_safety_envelope(
            target_pos,
            envelope=saf,
        )
        tgt_p = tgt[:3]
        tgt_R = euler_xyz_to_mat(tgt[3:6])

        if not self._initialized:
            return [[round(float(x), 4) for x in tgt]]

        p = self.pos.copy()
        v = self.vel.copy()
        a = self.acc.copy()
        R_cur = self.rot.copy()
        w = self.omega.copy()
        al = self.alpha.copy()

        pts: List[List[float]] = []
        for _ in range(max(1, int(n_points))):
            p, v, a, R_cur, w, al, _, _ = self._integrate_step(
                p,
                v,
                a,
                R_cur,
                w,
                al,
                tgt_p,
                tgt_R,
                speed_scale,
                dt,
                z_min=saf.z_min,
                z_max=saf.z_max,
                x_bounds=saf.x_bounds,
                y_bounds=saf.y_bounds,
                braking_stop=self.safety_latched,
                substeps_override=1,
            )
            eu = mat_to_euler_xyz(R_cur)
            pts.append(
                [
                    round(float(p[0]), 4),
                    round(float(p[1]), 4),
                    round(float(p[2]), 4),
                    round(float(eu[0]), 4),
                    round(float(eu[1]), 4),
                    round(float(eu[2]), 4),
                ]
            )
            if _norm3(tgt_p - p) < stop_tol_m and _norm3(v) < 0.02:
                break
        return pts

    def is_at_target(
        self,
        target_pos: Sequence[float],
        pos_tol_m: float = 0.006,
        rot_tol_rad: float = 0.06,
        vel_tol_mps: float = 0.04,
        measured_tcp: Optional[Sequence[float]] = None,
        symmetric_jaw: bool = False,
    ) -> bool:
        """Check whether the trajectory (and optionally measured plant TCP) has converged."""
        tgt = np.asarray(target_pos[:6], dtype=np.float64)
        p_chk = np.asarray(measured_tcp[:3], dtype=np.float64) if measured_tcp is not None else self.pos
        R_chk = euler_xyz_to_mat(measured_tcp[3:6]) if measured_tcp is not None else self.rot
        tgt_R = euler_xyz_to_mat(tgt[3:6])

        pe = _norm3(tgt[:3] - p_chk)
        re = _norm3(rotmat_to_rotvec(tgt_R @ R_chk.T))
        if symmetric_jaw:
            # 180-deg parallel-jaw Z-symmetry (physically identical jaw opening for symmetric open gripper)
            R_z180 = np.diag([-1.0, -1.0, 1.0])
            re = min(re, _norm3(rotmat_to_rotvec((tgt_R @ R_z180) @ R_chk.T)))
        vn = _norm3(self.vel)
        return pe <= pos_tol_m and re <= rot_tol_rad and vn <= vel_tol_mps


_RTC_COMMIT_PHASE_NAMES = frozenset({"grasp", "release", "descend", "push", "align"})


def predict_handover_state(
    active_phase: Optional[QueuedPhase],
    phase_queue: Sequence[QueuedPhase],
    current_tcp: Sequence[float],
    *,
    delay_s: float,
    v_nom_mps: float = 0.40,
) -> Dict[str, Any]:
    """Predict future handover pose x_hat(t_req + d_est) along the committed OTG queue.

    Stops cleanly before any contact/jaw commit_lock phase so it never extrapolates past
    an uncommitted grasp/release transition.
    """
    cur = np.asarray(current_tcp[:3], dtype=np.float64)
    rem_t = max(0.0, float(delay_s))
    v_base = max(0.05, float(v_nom_mps))
    seq: List[QueuedPhase] = []
    if active_phase is not None:
        seq.append(active_phase)
    seq.extend(phase_queue)

    pred_xyz = cur.copy()
    pred_phase = active_phase.name if active_phase is not None else "idle"
    pred_speed = 0.0

    for ph in seq:
        if ph.commit_lock:
            break
        dst = np.asarray(ph.tcp_pose[:3], dtype=np.float64)
        seg = dst - pred_xyz
        dist = float(np.linalg.norm(seg))
        _sp_map = {"fast": 1.0, "normal": 0.75, "precise": 0.45}
        _sp_scale = float(getattr(ph, "speed_scale", _sp_map.get(str(getattr(ph, "speed", "normal")).lower(), 0.75)))
        v_eff = max(0.05, v_base * max(0.2, _sp_scale))
        dur = dist / v_eff if dist > 1e-5 else 0.0
        if rem_t >= dur:
            pred_xyz = dst.copy()
            rem_t -= dur
            pred_phase = ph.name
            pred_speed = 0.0
        else:
            frac = rem_t / max(dur, 1e-6)
            pred_xyz = pred_xyz + frac * seg
            pred_phase = ph.name
            pred_speed = v_eff
            rem_t = 0.0
            break

    return {
        "delay_s": round(float(delay_s), 2),
        "pred_tcp": [round(float(pred_xyz[0]), 4), round(float(pred_xyz[1]), 4), round(float(pred_xyz[2]), 4)],
        "pred_speed_mps": round(float(pred_speed), 3),
        "pred_phase": str(pred_phase),
    }


def can_rtc_prune_phase(
    phase: Mapping[str, Any],
    successor: Optional[Mapping[str, Any]],
    *,
    req_tcp: Sequence[float],
    current_tcp: Sequence[float],
    current_gripper: Optional[float] = None,
    current_speed_mps: Optional[float] = None,
    current_gripper_width_m: Optional[float] = None,
    empty_grasp_width_m: float = 0.004,
    gripper_open_width_m: float = 0.078,
    gripper_open_tol_m: float = 0.010,
    expected_unloaded_width_fn: Optional[Any] = None,
    gripper_epoch_changed: bool = False,
    commit_guard_active: bool = False,
    reach_tol_m: Optional[float] = None,
    rot_tol_rad: Optional[float] = None,
) -> bool:
    """Single shared successor-aware + measured-aperture RTC prune predicate (#971 B4).

    Used identically by BOTH batch `prune_traversed_prefix()` and incremental `_ThreeClockEpisode.accept()`
    so batch and streamed decode orders produce bit-identical pruning decisions.
    """
    if gripper_epoch_changed or commit_guard_active:
        return False
    pname = str(phase.get("name", "")).lower()
    if (
        pname not in {"move", "approach"}
        or pname in _RTC_COMMIT_PHASE_NAMES
        or pname in ("grasp", "release", "open", "close")
        or pname == "rotate"
    ):
        return False
    pose = phase.get("tcp_pose")
    if not pose or len(pose) < 3:
        return False

    req_p = np.asarray(req_tcp[:3], dtype=np.float64)
    cur_p = np.asarray(current_tcp[:3], dtype=np.float64)
    if float(np.linalg.norm(cur_p - req_p)) < 0.015:
        return False

    g0 = float(phase.get("gripper", current_gripper if current_gripper is not None else 1.0))
    # #945 B4: Never prune expect_holding=True phases (preserves drop watchdog), and forbid
    # pruning across ANY gripper setpoint change (> 1e-3) or 0.5 boundary!
    if phase.get("expect_holding") is True:
        return False
    if current_gripper is not None and (
        ((g0 < 0.5) != (float(current_gripper) < 0.5)) or abs(g0 - float(current_gripper)) > 1e-3
    ):
        return False

    # #971 B4: Require live measured encoder aperture convergence matching g0 (fail-closed if None/non-finite)!
    if current_gripper_width_m is None or not math.isfinite(float(current_gripper_width_m)):
        return False
    w_cur = float(current_gripper_width_m)
    open_thresh = max(0.010, float(gripper_open_width_m) - float(gripper_open_tol_m))
    if g0 >= 0.85:
        if w_cur < open_thresh:
            return False
    elif g0 <= 0.15:
        if w_cur < float(empty_grasp_width_m) or w_cur >= open_thresh:
            return False
    else:
        target_w = g0 * float(gripper_open_width_m)
        if callable(expected_unloaded_width_fn):
            try:
                _tw = expected_unloaded_width_fn(g0)
                if _tw is not None and math.isfinite(float(_tw)):
                    target_w = float(_tw)
            except Exception:
                pass
        if abs(w_cur - target_w) > 0.008:
            return False

    # #971 B4: Forbid pruning whenever successor is a named jaw phase OR changes gripper (> 1e-3)!
    if successor is not None:
        sname = str(successor.get("name", "")).lower()
        if sname in ("grasp", "release", "open", "close"):
            return False
        g1 = float(successor.get("gripper", g0))
        if ((g0 < 0.5) != (g1 < 0.5)) or abs(g0 - g1) > 1e-3:
            return False

    # #919 B4: Enforce exact speed-appropriate execution tolerances (pos, rot, vel) before pruning!
    sp_lbl = str(phase.get("speed", "normal") or "normal").lower()
    sp_pos_tol = 0.015 if sp_lbl == "fast" else (0.008 if sp_lbl == "precise" else 0.012)
    sp_rot_tol = 0.14 if sp_lbl == "fast" else 0.09
    sp_vel_tol = 0.18 if sp_lbl == "fast" else 0.10
    eff_pos_tol = sp_pos_tol if reach_tol_m is None else min(float(reach_tol_m), sp_pos_tol)
    eff_rot_tol = sp_rot_tol if rot_tol_rad is None else min(float(rot_tol_rad), sp_rot_tol)
    if current_speed_mps is not None and float(current_speed_mps) > sp_vel_tol:
        return False
    wp = np.asarray(pose[:3], dtype=np.float64)
    if float(np.linalg.norm(wp - cur_p)) > eff_pos_tol:
        return False
    if len(pose) >= 6 and len(current_tcp) >= 6:
        r_cur = euler_xyz_to_mat(current_tcp[3:6])
        r_tgt = euler_xyz_to_mat(pose[3:6])
        if float(np.linalg.norm(rotmat_to_rotvec(r_cur.T @ r_tgt))) > eff_rot_tol:
            return False
    return True


def prune_traversed_prefix(
    phases: Sequence[Mapping[str, Any]],
    *,
    req_tcp: Sequence[float],
    current_tcp: Sequence[float],
    current_gripper: Optional[float] = None,
    current_speed_mps: Optional[float] = None,
    current_gripper_width_m: Optional[float] = None,
    empty_grasp_width_m: float = 0.004,
    gripper_open_width_m: float = 0.078,
    gripper_open_tol_m: float = 0.010,
    expected_unloaded_width_fn: Optional[Any] = None,
    gripper_epoch_changed: bool = False,
    commit_guard_active: bool = False,
    reach_tol_m: Optional[float] = None,
    rot_tol_rad: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Prune leading free-space phases already traversed during inference [t_req, t_arr].

    Strictly honors commit_lock phases (grasp/release/descend/push/align), gripper transitions,
    measured encoder aperture, and gripper_epoch / Contact-Commit Guard 鈥?always preserves >= 1 phase.
    """
    out = [dict(p) for p in phases]
    if len(out) <= 1 or gripper_epoch_changed or commit_guard_active:
        return out, 0

    pruned = 0
    while len(out) > 1:
        if not can_rtc_prune_phase(
            out[0],
            out[1],
            req_tcp=req_tcp,
            current_tcp=current_tcp,
            current_gripper=current_gripper,
            current_speed_mps=current_speed_mps,
            current_gripper_width_m=current_gripper_width_m,
            empty_grasp_width_m=empty_grasp_width_m,
            gripper_open_width_m=gripper_open_width_m,
            gripper_open_tol_m=gripper_open_tol_m,
            expected_unloaded_width_fn=expected_unloaded_width_fn,
            gripper_epoch_changed=gripper_epoch_changed,
            commit_guard_active=commit_guard_active,
            reach_tol_m=reach_tol_m,
            rot_tol_rad=rot_tol_rad,
        ):
            break
        out.pop(0)
        pruned += 1
    return out, pruned

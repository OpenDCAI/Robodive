"""Persistent Responses client with incremental, cancellable trajectory decoding."""
from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import socket
from dataclasses import dataclass
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import requests
from requests.adapters import HTTPAdapter

try:
    import h2
    import httpx
except ImportError:
    httpx = None

_TRANSPORT_ERRORS = (requests.RequestException, TimeoutError)
if httpx is not None:
    _TRANSPORT_ERRORS += (httpx.HTTPError,)

from prompts import (
    DEFAULT_TOP_DOWN_RPY,
    STATIC_SYSTEM_PROMPT,
    STATIC_TOOLS,
    build_observation_json,
    build_user_content,
    to_responses_tools,
)


DEFAULT_RESPONSES_URL = "https://api.novita.ai/openai/v1/responses"
DEFAULT_MODEL = "openai/gpt-6.2-astra"
DEFAULT_PROXY = ""

ESCALATION_RECEIPT_STATUSES = frozenset({"EARLY_STOP_COLLISION", "EARLY_STOP_ALIGNMENT"})
FAILURE_RECEIPT_STATUSES = frozenset(
    {
        "EARLY_STOP_EMPTY_GRASP",
        "EARLY_STOP_OBJECT_DROPPED",
        "EARLY_STOP_COLLISION",
        "EARLY_STOP_ALIGNMENT",
        "EARLY_STOP_TIMEOUT",
        "PREVIEW_REJECTED",
        "PARSE_ERROR",
    }
)
VALID_PHASE_NAMES = frozenset({"move", "approach", "descend", "grasp", "release", "lift", "push", "align"})
PHASE_CODE_MAP: Dict[str, str] = {
    "a": "approach",
    "c": "push",
    "close": "push",
    "d": "descend",
    "g": "grasp",
    "l": "lift",
    "m": "move",
    "r": "release",
    "p": "push",
    "x": "align",
}
VALID_SPEEDS = frozenset({"fast", "normal", "precise"})
SPEED_CODE_MAP: Dict[str, str] = {
    "f": "fast",
    "n": "normal",
    "p": "precise",
}
_HOLD_TOKENS = frozenset({"h", "hold", "true", "1", "yes", "expect_holding"})


@dataclass(frozen=True)
class ModelProfile:
    """Responses API capabilities and output budget policy."""

    name: str
    extra_efforts: Tuple[str, ...] = ()
    thinking_tool_choice: str = "required"
    thinking_effort_min_tokens: int = 850
    high_effort_min_tokens: int = 2048
    thinking_cap: Optional[int] = None
    nonthinking_cap: int = 1024
    default_normal_effort: Optional[str] = None
    escalation_effort: Optional[str] = None
    developer_prompt_suffix: str = ""

    def normalize_effort(self, raw: str) -> str:
        key = str(raw or "low").strip().lower()
        return key if key in self.extra_efforts else _normalize_reasoning_effort(key)

    def resolve_effort(
        self,
        raw: str,
        *,
        receipt: Optional[Mapping[str, Any]] = None,
        step: int = 0,
        cruise_mode: bool = False,
    ) -> str:
        effort = self.normalize_effort(raw)
        if self.default_normal_effort is None:
            return effort
        if cruise_mode or effort == "none":
            return "none"
        if effort == "minimal":
            return "minimal"
        status = str((receipt or {}).get("status", ""))
        if effort in ("medium", "high") or status in ESCALATION_RECEIPT_STATUSES:
            return self.escalation_effort or "high"
        return self.default_normal_effort

    def tool_choice(self, effort: str) -> str:
        return "required" if effort == "none" else self.thinking_tool_choice


MODEL_PROFILES = {
    "astra": ModelProfile("astra"),
    "deepseek": ModelProfile(
        "deepseek",
        extra_efforts=("none", "minimal"),
        thinking_tool_choice="auto",
        thinking_effort_min_tokens=4096,
        high_effort_min_tokens=4096,
        thinking_cap=4096,
        default_normal_effort="low",
        escalation_effort="high",
        developer_prompt_suffix=(
            "\n\nThinking discipline: Keep internal thinking <150 words (<=3 short lines: "
            "1. target #ID + xyz/yaw; 2. destination #ID + xyz; 3. emit tool call). "
            "Use only phase codes a,d,g,l,m,r,p,x."
        ),
    ),
}


def get_model_profile(model: str) -> ModelProfile:
    key = model.lower()
    for marker, profile in MODEL_PROFILES.items():
        if marker != "astra" and marker in key:
            return profile
    return MODEL_PROFILES["astra"]


class AstraApiError(RuntimeError):
    """Sanitized API error (never contains credentials or auth headers)."""


@dataclass
class VLMPlan:
    """Structured VLM decision + latency/cache telemetry returned by AstraVLMClient."""

    tool: str
    args: Dict[str, Any]
    effort: str
    latency_ms: float
    ttft_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    raw_model: str
    parse_ok: bool
    reasoning_tokens: int = 0
    cache_write_tokens: int = 0
    finish_status: str = ""
    first_phase_ms: float = 0.0
    aborted: bool = False
    req_start_monotonic: float = 0.0
    ttft_monotonic: float = 0.0
    first_phase_monotonic: float = 0.0
    decode_done_monotonic: float = 0.0
    cruise_mode: bool = False
    attempts: int = 1
    incomplete_details: Optional[Dict[str, Any]] = None

    @property
    def incomplete_reason(self) -> str:
        return str((self.incomplete_details or {}).get("reason") or "")

    @property
    def wall_ms(self) -> float:
        return self.latency_ms


def _merge_attempt_telemetry(previous: VLMPlan, current: VLMPlan) -> VLMPlan:
    """Keep the latest decision and account for all completed attempts."""
    current.latency_ms = round(previous.latency_ms + current.latency_ms, 2)
    current.attempts += previous.attempts
    current.prompt_tokens += previous.prompt_tokens
    current.cached_tokens += previous.cached_tokens
    current.completion_tokens += previous.completion_tokens
    current.reasoning_tokens += previous.reasoning_tokens
    current.cache_write_tokens += previous.cache_write_tokens
    current.req_start_monotonic = previous.req_start_monotonic
    current.ttft_ms = previous.ttft_ms
    current.ttft_monotonic = previous.ttft_monotonic
    if previous.first_phase_ms:
        current.first_phase_ms = previous.first_phase_ms
        current.first_phase_monotonic = previous.first_phase_monotonic
    elif current.first_phase_ms:
        current.first_phase_ms = round(previous.latency_ms + current.first_phase_ms, 2)
    return current


@dataclass
class StreamedPhaseEvent:
    """Single validated canonical 6-DoF phase yielded incrementally from live SSE deltas."""

    index: int
    phase: Dict[str, Any]
    arrival_ms: float
    arrival_monotonic: float = 0.0


class VLMPhase(dict):
    """Canonical mapping with optional visual tracking metadata."""

    @property
    def anchor_id(self) -> Optional[str]:
        return self.get("anchor_id")

    @property
    def target_object_id(self) -> Any:
        return self.get("target_object_id")


def _interrupt_response(resp: Any) -> None:
    # urllib3's buffered close can wait on a concurrent read. Interrupt the
    # exclusive HTTP/1 socket first. Never shut down a shared HTTP/2 socket.
    sock = None
    if isinstance(resp, requests.Response):
        sock = getattr(getattr(resp.raw, "connection", None), "sock", None)
    elif httpx is not None and isinstance(resp, httpx.Response) and resp.http_version == "HTTP/1.1":
        network = resp.extensions.get("network_stream")
        if network is not None:
            sock = network.get_extra_info("socket")
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    try:
        resp.close()
    except Exception:
        pass


class StreamingPlanHandle:
    """Thread-safe blocking consumers plus the original asyncio queue and future."""

    def __init__(
        self, *, phase_queue: Optional[asyncio.Queue] = None,
        final_plan: Optional[asyncio.Future] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self.phase_queue = phase_queue
        self.final_plan = final_plan if final_plan is not None else Future()
        self._loop = final_plan.get_loop() if final_plan is not None else None
        self.abort_event = self._cancel_event = cancel_event or threading.Event()
        self._condition = threading.Condition()
        self._pending = deque()
        self._closer: Optional[Callable[[], None]] = None
        self._done = False
        self.faulted: bool = False
        self.fault_reason: str = ""
        self._result: Optional[VLMPlan] = None
        self._abort_plan: Optional[Callable[[], VLMPlan]] = None
        self.abort_reason = ""
        self.abort_latency_ms = 0.0
        self.cruise_mode = False
        self.tool_name = ""
        self.first_phase_ms = self.ttft_ms = 0.0
        self.req_start_monotonic = self.ttft_monotonic = 0.0
        self.first_phase_monotonic = self.decode_done_monotonic = 0.0

    def _bind_response(self, resp: Any) -> None:
        self.register_stream_closer(None if resp is None else lambda: _interrupt_response(resp))

    def register_stream_closer(self, closer: Optional[Callable[[], None]]) -> None:
        with self._condition:
            if not self.aborted:
                self._closer = closer
                return
        if closer:
            try:
                closer()
            except Exception:
                pass

    def _mark_fault(self, reason: str = "") -> None:
        with self._condition:
            self.faulted = True
            if reason and not self.fault_reason:
                self.fault_reason = str(reason)
            self._condition.notify_all()

    def _publish(self, event: StreamedPhaseEvent) -> None:
        with self._condition:
            if self._done or self.faulted:
                return
            self._pending.append(event)
            self._condition.notify_all()
            if self._loop:
                self._loop.call_soon_threadsafe(self._deliver, event)

    def _deliver(self, event: StreamedPhaseEvent) -> None:
        if not self.aborted:
            self.phase_queue.put_nowait(event)

    def pop_phase(self, timeout: Optional[float] = None) -> Optional[StreamedPhaseEvent]:
        with self._condition:
            self._condition.wait_for(lambda: self._pending or self._done, timeout)
            return self._pending.popleft() if self._pending else None

    def wait_until_done(self, timeout: Optional[float] = None) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: self._done, timeout)

    def _resolve(self) -> None:
        if self.phase_queue is not None:
            if self.aborted:
                while not self.phase_queue.empty():
                    self.phase_queue.get_nowait()
            self.phase_queue.put_nowait(None)
        if not self.final_plan.done():
            self.final_plan.set_result(self._result)

    def _finish(self, plan: Optional[VLMPlan]) -> None:
        with self._condition:
            if self._done:
                return
            self._done = True
            if plan is not None:
                plan.cruise_mode = self.cruise_mode
            self._abort_plan = None
            self._result = plan
            self._closer = None
            self._condition.notify_all()
        if self._loop is None:
            self._resolve()
        elif not self._loop.is_closed():
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is self._loop:
                self._resolve()
            else:
                self._loop.call_soon_threadsafe(self._resolve)

    def abort(self, reason: str = "intent_override") -> float:
        t0 = time.perf_counter()
        with self._condition:
            if self._done or self.aborted:
                return self.abort_latency_ms
            self.abort_reason = reason
            self.abort_event.set()
            self.decode_done_monotonic = t0
            self._pending.clear()
            closer, self._closer = self._closer, None
            if closer:
                try:
                    closer()
                except Exception:
                    pass
            self._finish(self._abort_plan() if self._abort_plan else None)
            self.abort_latency_ms = (time.perf_counter() - t0) * 1000.0
            return self.abort_latency_ms

    @property
    def aborted(self) -> bool:
        return self.abort_event.is_set()

    is_aborted = aborted


StreamPlanHandle = StreamingPlanHandle


def _normalize_reasoning_effort(raw_effort: str) -> str:
    """Map requested reasoning effort to the actual effective tier supported by the endpoint."""
    key = str(raw_effort or "low").strip().lower()
    if key == "high":
        return "high"
    if key == "medium":
        return "medium"
    # Endpoint rejects "none"/"minimal"; map them explicitly to effective "low".
    return "low"


def select_reasoning_effort(
    turn: int,
    consecutive_failures: int,
    receipt: Optional[Mapping[str, Any]],
) -> str:
    """Bounded Dual-Tier routing (`low` on Turn 1-2 & nominal turns, `medium` cap on >=2 consecutive failures/escalations)."""
    if turn <= 1 and consecutive_failures < 2:
        return "low"
    if consecutive_failures >= 2:
        return "medium"
    status = str((receipt or {}).get("status", ""))
    if status in ESCALATION_RECEIPT_STATUSES and turn >= 2:
        return "medium"
    return "low"


def load_novita_api_key(config_dir: Optional[Path] = None) -> str:
    """Load Novita API key into process memory only. Never logs or writes plaintext."""
    env_key = os.getenv("ASTRA_API_KEY") or os.getenv("NOVITA_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()

    raw_dir = (
        str(config_dir)
        if config_dir is not None
        else (os.getenv("ASTRA_NOVITA_CONFIG_DIR") or os.getenv("NOVITA_CREDENTIAL_DIR") or "")
    ).strip()
    if not raw_dir:
        raise AstraApiError(
            "Missing Novita API credential: set NOVITA_API_KEY/ASTRA_API_KEY "
            "or NOVITA_CREDENTIAL_DIR for an encrypted local store."
        )

    cfg_dir = Path(raw_dir)
    enc_path = cfg_dir / os.getenv("NOVITA_CRED_FILE", "credential.enc")
    wrap_path = cfg_dir / os.getenv("NOVITA_KEY_FILE", "wrapping-key")

    if enc_path.is_file() and wrap_path.is_file():
        res = subprocess.run(
            [
                "openssl",
                "enc",
                "-aes-256-cbc",
                "-pbkdf2",
                "-iter",
                "200000",
                "-salt",
                "-d",
                "-pass",
                f"file:{wrap_path}",
                "-in",
                str(enc_path),
            ],
            capture_output=True,
            check=False,
        )
        if res.returncode != 0:
            raise AstraApiError("Failed to decrypt Novita credential via openssl")
        secret = res.stdout.strip()
        if not re.fullmatch(rb"sk_[A-Za-z0-9_-]{16,}", secret):
            raise AstraApiError("Decrypted Novita credential failed format check")
        return secret.decode("ascii")

    raise AstraApiError(
        "Missing Novita API credential: set NOVITA_API_KEY/ASTRA_API_KEY or provision "
        f"encrypted store under {cfg_dir}"
    )


def _resolve_proxy(proxy: Optional[str]) -> Optional[Dict[str, str]]:
    """Resolve optional HTTP(S) proxy from standard environment variables."""
    raw = proxy if proxy is not None else os.getenv("ASTRA_PROXY")
    if raw is None:
        raw = os.getenv("HTTPS_PROXY") or os.getenv("https_proxy") or DEFAULT_PROXY
    raw = raw.strip()
    if not raw or raw.lower() in {"none", "direct", "off", "false"}:
        return None
    return {"http": raw, "https": raw}


def _resolve_phase_name(raw_name: str) -> Optional[str]:
    key = raw_name.strip().lower()
    if key in PHASE_CODE_MAP:
        return PHASE_CODE_MAP[key]
    if key in VALID_PHASE_NAMES:
        return key
    return None


def _resolve_speed(raw_speed: str) -> Optional[str]:
    key = raw_speed.strip().lower()
    if key in SPEED_CODE_MAP:
        return SPEED_CODE_MAP[key]
    if key in VALID_SPEEDS:
        return key
    return None


def _parse_compact_phase_string(raw: str, idx: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Strictly parse compact CSV phase string (1-char OR full names) into canonical 6-DoF phase dict.

    Rejects unknown phase names, unknown speed/flag tokens, non-finite numbers, or out-of-range
    gripper commands rather than silently coercing malformed model output.
    """
    parts = [p.strip() for p in raw.split(",")]
    if any(p == "" for p in parts):
        return None, f"phase[{idx}] empty CSV field in {raw!r}"
    if len(parts) < 5:
        return None, f"phase[{idx}] CSV too short ({len(parts)} fields): {raw!r}"

    name = _resolve_phase_name(parts[0])
    if name is None:
        return None, f"phase[{idx}] unknown phase name {parts[0]!r}"

    nums: List[float] = []
    pos = 1
    while pos < len(parts):
        try:
            val = float(parts[pos])
        except ValueError:
            break
        if not math.isfinite(val):
            return None, f"phase[{idx}] non-finite numeric value in {raw!r}"
        nums.append(val)
        pos += 1

    tail = [t.lower() for t in parts[pos:]]

    # #721 B5: Accept ONLY unambiguous canonical counts (4, 5, or 7 numbers) 鈥?never delete zeros or guess 6/8-num CSV!
    if len(nums) == 5:
        x, y, z, yaw, grip = nums
        pose = [x, y, z, DEFAULT_TOP_DOWN_RPY[0], DEFAULT_TOP_DOWN_RPY[1], yaw]
    elif len(nums) == 7:
        x, y, z, r, p, yaw, grip = nums
        pose = [x, y, z, r, p, yaw]
    elif len(nums) == 4:
        x, y, z, grip = nums
        pose = [x, y, z, DEFAULT_TOP_DOWN_RPY[0], DEFAULT_TOP_DOWN_RPY[1], DEFAULT_TOP_DOWN_RPY[2]]
    else:
        return None, f"phase[{idx}] unexpected numeric count {len(nums)} in {raw!r}"

    if not (-0.05 <= grip <= 1.05):
        return None, f"phase[{idx}] gripper {grip} out of normalized [0, 1] range"
    grip = max(0.0, min(1.0, grip))

    speed = "normal"
    # #850 B6: Tri-state expect_holding: None when omitted, True on ,h, False ONLY on explicit false/no/0.
    expect_holding: Optional[bool] = None
    for tok in tail:
        sp = _resolve_speed(tok)
        if sp is not None:
            speed = sp
        elif tok in _HOLD_TOKENS:
            expect_holding = True
        elif tok in {"false", "no", "0"}:
            expect_holding = False
        else:
            return None, f"phase[{idx}] unrecognized flag/speed token {tok!r}"

    return (
        VLMPhase({
            "name": name,
            "tcp_pose": pose,
            "gripper": grip,
            "speed": speed,
            "expect_holding": expect_holding,
        }),
        None,
    )


def _normalize_phase_item(ph: Any, idx: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Strictly normalize either a compact CSV string or a dict phase into canonical 6-DoF format."""
    if isinstance(ph, str):
        return _parse_compact_phase_string(ph, idx)

    if not isinstance(ph, dict):
        return None, f"phase[{idx}] must be a compact CSV string or mapping"

    pose = ph.get("tcp_pose")
    if not isinstance(pose, list) or len(pose) not in (4, 6):
        return None, f"phase[{idx}].tcp_pose must have 4 or 6 floats"
    try:
        pose_f = [float(v) for v in pose]
        grip_f = float(ph["gripper"])
    except (KeyError, TypeError, ValueError):
        return None, f"phase[{idx}] missing or non-numeric pose/gripper"

    if not all(math.isfinite(v) for v in pose_f) or not math.isfinite(grip_f):
        return None, f"phase[{idx}] contains non-finite pose/gripper"
    if not (-0.05 <= grip_f <= 1.05):
        return None, f"phase[{idx}] gripper {grip_f} out of normalized [0, 1] range"
    grip_f = max(0.0, min(1.0, grip_f))

    if len(pose_f) == 4:
        pose_f = [
            pose_f[0],
            pose_f[1],
            pose_f[2],
            DEFAULT_TOP_DOWN_RPY[0],
            DEFAULT_TOP_DOWN_RPY[1],
            pose_f[3],
        ]
    raw_name = ph.get("name")
    if not isinstance(raw_name, str):
        return None, f"phase[{idx}].name must be a string"
    name = _resolve_phase_name(raw_name)
    if name is None:
        return None, f"phase[{idx}] unknown phase name {raw_name!r}"

    raw_speed = ph.get("speed", "normal")
    speed = _resolve_speed(str(raw_speed))
    if speed is None:
        return None, f"phase[{idx}] unknown speed {raw_speed!r}"

    metadata = {}
    if "target_object_id" in ph:
        metadata["target_object_id"] = ph["target_object_id"]
    for key in ("anchor_id", "target_id", "target_object_id"):
        value = ph.get(key)
        if type(value) in (str, int) and str(value).strip():
            metadata["anchor_id"] = str(value).strip()
            break
    _raw_eh = ph.get("expect_holding", None)
    _eh_norm: Optional[bool] = None if _raw_eh is None else bool(_raw_eh)
    return (
        VLMPhase({
            **metadata,
            "name": name,
            "tcp_pose": pose_f,
            "gripper": grip_f,
            "speed": speed,
            "expect_holding": _eh_norm,
        }),
        None,
    )


def _validate_and_normalize_tool_call(
    tool_name: str, raw_args: Any, *, max_phases: int = 16
) -> Tuple[str, Dict[str, Any], bool, str]:
    """Strictly parse and validate tool arguments against the 3-tool contract (no silent coercion)."""
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return tool_name, {"error": f"Invalid tool JSON: {exc}"}, False, f"json_decode:{exc}"
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        return tool_name, {"error": f"Unexpected arguments type: {type(raw_args).__name__}"}, False, "bad_type"

    if not isinstance(args, dict):
        return tool_name, {"error": "Tool arguments must be a JSON mapping"}, False, "not_object"

    if tool_name == "execute_trajectory":
        phases = args.get("phases")
        cap = max(1, min(16, int(max_phases)))
        if not isinstance(phases, list) or not (1 <= len(phases) <= cap):
            return tool_name, {"error": f"execute_trajectory requires 1..{cap} phases"}, False, "bad_phases_len"
        norm_phases: List[Dict[str, Any]] = []
        for idx, ph in enumerate(phases):
            norm_ph, err = _normalize_phase_item(ph, idx)
            if err is not None or norm_ph is None:
                return tool_name, {"error": err or "invalid phase"}, False, "bad_phase"
            norm_phases.append(norm_ph)
        if "finish_if_clean" in args:
            return (
                tool_name,
                {"error": "Unexpected key 'finish_if_clean' in execute_trajectory; use strict boolean 'end_after_macro' only."},
                False,
                "unexpected_finish_if_clean",
            )
        raw_end = args.get("end_after_macro", False)
        if not isinstance(raw_end, bool):
            return (
                tool_name,
                {"error": f"execute_trajectory.end_after_macro must be boolean, got {type(raw_end).__name__}"},
                False,
                "bad_end_after_macro",
            )
        validated: Dict[str, Any] = {
            "phases": norm_phases,
            "subgoal_summary": str(args.get("subgoal_summary", "Execute trajectory"))[:160],
            "updated_belief": str(args.get("updated_belief", ""))[:600],
            "end_after_macro": raw_end,
        }
        return tool_name, validated, True, ""

    if tool_name == "query_3d_point":
        cam = args.get("camera_id")
        if cam not in {"third_person", "wrist"}:
            return tool_name, {"error": f"Invalid query_3d_point.camera_id: {cam!r}"}, False, "bad_camera_id"
        try:
            u = int(round(float(args["u"])))
            v = int(round(float(args["v"])))
        except (KeyError, TypeError, ValueError):
            return tool_name, {"error": "query_3d_point requires integer u and v"}, False, "bad_uv"
        return tool_name, {"camera_id": cam, "u": u, "v": v}, True, ""

    if tool_name == "finish_task":
        status = args.get("status")
        if status not in {"success", "unrecoverable"}:
            return tool_name, {"error": f"Invalid finish_task.status: {status!r}"}, False, "bad_finish_status"
        reason = str(args.get("reason", ""))
        return tool_name, {"status": status, "reason": reason}, True, ""

    return tool_name, {"error": f"Unknown tool name: {tool_name!r}"}, False, "unknown_tool"


class _IncrementalPhasesParser:
    """Streaming JSON parser bound strictly to the top-level `"phases": [...]` array.

    - Supports compact CSV strings (`"a,0.5,-0.1,0.2,0,1,f"`) and legacy JSON mappings.
    - Ignores `"phases"` substrings inside string values or nested objects.
    - Faults immediately on the FIRST invalid phase (never skips or renumbers later phases).
    """

    def __init__(self, *, max_phases: int = 16) -> None:
        self.max_phases = max(1, min(16, int(max_phases)))
        self._buf: str = ""
        self._cursor: int = 0
        self._in_array: bool = False
        self._done: bool = False
        self._expect_sep_or_end: bool = False
        self.faulted: bool = False
        self.fault_reason: str = ""
        self.emitted_count: int = 0
        self.invalid_count: int = 0
        self.first_error: str = ""

    def _set_fault(self, reason: str) -> None:
        self.faulted = True
        self.invalid_count += 1
        if not self.fault_reason:
            self.fault_reason = reason
        if not self.first_error:
            self.first_error = reason

    def _seek_top_level_phases_array(self) -> bool:
        """Scan root JSON mapping strictly at depth 1 for top-level `"phases": [`."""
        n = len(self._buf)
        i = 0
        while i < n and self._buf[i] in " \t\r\n":
            i += 1
        if i >= n:
            return False
        if self._buf[i] != "{":
            self._set_fault("tool arguments must start with '{'")
            return False
        i += 1
        depth = 1
        in_str = False
        escaped = False
        expecting_key = True
        last_top_key: Optional[str] = None
        seen_colon_for_key = False
        str_start = -1

        while i < n:
            c = self._buf[i]
            if in_str:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_str = False
                    if depth == 1 and expecting_key and not seen_colon_for_key:
                        try:
                            last_top_key = json.loads(self._buf[str_start : i + 1])
                        except json.JSONDecodeError:
                            last_top_key = None
                i += 1
                continue

            if c == '"':
                in_str = True
                str_start = i
                i += 1
                continue

            if depth == 1:
                if c in " \t\r\n":
                    i += 1
                    continue
                if c == ":" and last_top_key is not None and not seen_colon_for_key:
                    seen_colon_for_key = True
                    expecting_key = False
                    i += 1
                    continue
                if seen_colon_for_key and last_top_key == "phases":
                    if c == "[":
                        self._in_array = True
                        self._cursor = i + 1
                        return True
                    self._set_fault(f"top-level 'phases' must be an array, got {c!r}")
                    return False
                if c == ",":
                    expecting_key = True
                    last_top_key = None
                    seen_colon_for_key = False
                    i += 1
                    continue
                if c == "{":
                    depth += 1
                elif c == "[":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    return False
                i += 1
                continue

            if c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
            i += 1

        return False

    def feed(self, delta: str) -> List[Dict[str, Any]]:
        if self._done or self.faulted or not delta:
            return []
        self._buf += delta
        ready: List[Dict[str, Any]] = []

        if not self._in_array:
            if not self._seek_top_level_phases_array():
                return []

        while self._cursor < len(self._buf) and not self._done and not self.faulted:
            while self._cursor < len(self._buf) and self._buf[self._cursor] in " \t\r\n":
                self._cursor += 1
            if self._cursor >= len(self._buf):
                break
            ch = self._buf[self._cursor]
            if self._expect_sep_or_end:
                if ch == "]":
                    self._done = True
                    self._cursor += 1
                    break
                if ch == ",":
                    self._expect_sep_or_end = False
                    self._cursor += 1
                    continue
                self._set_fault(f"expected ',' or ']' after phase item, got {ch!r}")
                break
            if ch == "]":
                if self.emitted_count > 0:
                    self._set_fault("trailing comma before ']' in phases array")
                    break
                self._done = True
                self._cursor += 1
                break

            if ch == '"':
                i = self._cursor + 1
                escaped = False
                closed_at = -1
                while i < len(self._buf):
                    c = self._buf[i]
                    if escaped:
                        escaped = False
                    elif c == "\\":
                        escaped = True
                    elif c == '"':
                        closed_at = i
                        break
                    i += 1
                if closed_at == -1:
                    break
                raw_json_str = self._buf[self._cursor : closed_at + 1]
                self._cursor = closed_at + 1
                try:
                    val = json.loads(raw_json_str)
                except json.JSONDecodeError as exc:
                    self._set_fault(f"invalid phase string JSON: {exc}")
                    break
                if self.emitted_count >= self.max_phases:
                    self._set_fault(f"phases exceeds max_phases={self.max_phases}")
                    break
                norm_ph, err = _normalize_phase_item(val, self.emitted_count)
                if err is None and norm_ph is not None:
                    self.emitted_count += 1
                    self._expect_sep_or_end = True
                    ready.append(norm_ph)
                else:
                    self._set_fault(err or "invalid phase")
                    break
                continue

            if ch == "{":
                i = self._cursor
                depth = 0
                in_str = False
                escaped = False
                closed_at = -1
                while i < len(self._buf):
                    c = self._buf[i]
                    if in_str:
                        if escaped:
                            escaped = False
                        elif c == "\\":
                            escaped = True
                        elif c == '"':
                            in_str = False
                    else:
                        if c == '"':
                            in_str = True
                        elif c == "{":
                            depth += 1
                        elif c == "}":
                            depth -= 1
                            if depth == 0:
                                closed_at = i
                                break
                    i += 1
                if closed_at == -1:
                    break
                raw_obj = self._buf[self._cursor : closed_at + 1]
                self._cursor = closed_at + 1
                try:
                    val = json.loads(raw_obj)
                except json.JSONDecodeError as exc:
                    self._set_fault(f"invalid phase mapping JSON: {exc}")
                    break
                if self.emitted_count >= self.max_phases:
                    self._set_fault(f"phases exceeds max_phases={self.max_phases}")
                    break
                norm_ph, err = _normalize_phase_item(val, self.emitted_count)
                if err is None and norm_ph is not None:
                    self.emitted_count += 1
                    self._expect_sep_or_end = True
                    ready.append(norm_ph)
                else:
                    self._set_fault(err or "invalid phase")
                    break
                continue

            self._set_fault(f"unexpected token {ch!r} inside phases array")
            break

        if self.faulted:
            # #790 B5: Never publish prefix phases from a delta that faulted the parser.
            self.emitted_count = max(0, self.emitted_count - len(ready))
            return []
        return ready


class AstraVLMClient:
    """Responses client with incremental phase streaming and prompt caching."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        proxy: Optional[str] = None,
        config_dir: Optional[Path] = None,
        stream: bool = True,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        prompt_cache_key: str = "skydive-rua-v4-stream",
        image_detail: str = "auto",
        third_person_max_side: Optional[int] = 512,
        wrist_max_side: Optional[int] = 320,
        crops_max_side: Optional[int] = 512,
        omit_wrist_on_init: bool = True,
        selective_crops: bool = True,
        include_prev_key_image: str = "never",
        low_effort_min_tokens: int = 850,
        high_effort_min_tokens: int = 2048,
        jpeg_quality: int = 75,
        image_max_dim: Optional[int] = None,
        image_size: Optional[tuple[int, int]] = None,
    ) -> None:
        self._api_key = (api_key or "").strip() or load_novita_api_key(config_dir=config_dir)
        self.base_url = (base_url or os.getenv("ASTRA_RESPONSES_URL") or DEFAULT_RESPONSES_URL).strip()
        self.model = (model or os.getenv("ASTRA_MODEL") or DEFAULT_MODEL).strip()
        self.model_profile = get_model_profile(self.model)
        self.proxies = _resolve_proxy(proxy)
        self.stream = bool(stream)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.prompt_cache_key = str(prompt_cache_key)
        self.image_detail = str(image_detail)
        self.third_person_max_side = third_person_max_side
        self.wrist_max_side = wrist_max_side
        self.crops_max_side = crops_max_side
        self.omit_wrist_on_init = bool(omit_wrist_on_init)
        self.selective_crops = bool(selective_crops)
        self.include_prev_key_image = str(include_prev_key_image)
        self.low_effort_min_tokens = int(low_effort_min_tokens)
        self.high_effort_min_tokens = int(high_effort_min_tokens)

        self.jpeg_quality = int(jpeg_quality)
        self.image_max_dim = image_max_dim
        self.image_size = image_size
        self._streams_lock = threading.Lock()
        self._streams: set[StreamPlanHandle] = set()
        self._closed = False
        if httpx is not None:
            self.http_protocol = "h2"
            options = {"proxy": self.proxies["https"]} if self.proxies else {}
            self._session = httpx.Client(
                http2=True, limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
                timeout=self.timeout_s, trust_env=False, **options,
            )
        else:
            self.http_protocol = "http/1.1"
            self._session = requests.Session()
            self._session.trust_env = False
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            self._session.mount("https://", adapter)
            self._session.mount("http://", adapter)
        self._executor = ThreadPoolExecutor(max_workers=16, thread_name_prefix="astra-vlm")

    def __enter__(self) -> AstraVLMClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def abort_active_streams(self, reason: str = "intent_override") -> list[float]:
        with self._streams_lock:
            handles = list(self._streams)
            self._streams.clear()
        return [h.abort(reason) for h in handles if not h.aborted and not h.wait_until_done(0)]

    def close(self) -> None:
        with self._streams_lock:
            if self._closed:
                return
            self._closed = True
        self.abort_active_streams("client_closed")
        try:
            self._session.close()
        finally:
            self._executor.shutdown(wait=False)

    def _redact(self, text: str) -> str:
        if self._api_key and self._api_key in text:
            return text.replace(self._api_key, "[redacted]")
        return text

    def _should_attach_prev_image(self, receipt: Optional[Mapping[str, Any]], prev_key_image: Any) -> bool:
        if prev_key_image is None:
            return False
        if self.include_prev_key_image == "always":
            return True
        if self.include_prev_key_image == "on_failure":
            return str((receipt or {}).get("status", "")) in FAILURE_RECEIPT_STATUSES
        return False

    def _should_include_wrist(
        self,
        step: int,
        receipt: Optional[Mapping[str, Any]],
        robot_tcp: Sequence[float],
    ) -> bool:
        if not self.omit_wrist_on_init:
            return True
        status = str((receipt or {}).get("status", ""))
        tcp_z = float(robot_tcp[2]) if len(robot_tcp) >= 3 else 0.0
        if step == 0 and status == "INIT" and tcp_z >= 0.20:
            return False
        return True

    def _should_include_crops(
        self,
        step: int,
        receipt: Optional[Mapping[str, Any]],
        gripper_width_m: float,
        scene_3d: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> bool:
        """Purely geometric visual-disambiguation gate for zoomed candidate crops."""
        status = str((receipt or {}).get("status", ""))
        if status in FAILURE_RECEIPT_STATUSES or status == "QUERY_OK":
            return True
        if not (step == 0 or status == "INIT" or gripper_width_m > 0.035):
            return False
        if not self.selective_crops or scene_3d is None:
            return True

        non_fixtures = [o for o in scene_3d if not o.get("is_fixture", False)]
        # Single unqualified labels provide less evidence for identification.
        return len(non_fixtures) >= 2 or any(
            len(str(o.get("label", "")).replace("_", " ").split()) < 2 for o in non_fixtures
        )

    def _effective_max_tokens(
        self, effort: str, requested_max_tokens: int, *,
        cruise_mode: bool = False, max_tokens_override: Optional[int] = None,
    ) -> int:
        profile = self.model_profile
        if profile.thinking_cap is not None:
            req = max(1, int(requested_max_tokens if max_tokens_override is None else max_tokens_override))
            if effort == "none":
                return min(req, profile.nonthinking_cap)
            floor = profile.high_effort_min_tokens if effort == "high" else profile.thinking_effort_min_tokens
            return min(max(req, floor), profile.thinking_cap)

        if max_tokens_override is not None:
            return max(1, int(max_tokens_override))
        if cruise_mode:
            return min(640, max(1, int(requested_max_tokens)))
        req = max(64, int(requested_max_tokens))
        if effort == "high":
            return max(req, self.high_effort_min_tokens)
        return max(req, self.low_effort_min_tokens)

    @staticmethod
    def _extract_max_phases(tools: Sequence[Mapping[str, Any]]) -> int:
        for t in tools:
            if t.get("name") == "execute_trajectory":
                props = (t.get("parameters") or {}).get("properties") or {}
                cap = (props.get("phases") or {}).get("maxItems")
                if isinstance(cap, int) and 1 <= cap <= 16:
                    return cap
        return 16

    def _post_sync(
        self,
        payload: Dict[str, Any],
        *,
        max_phases: int = 16,
        on_phase: Optional[Callable[[int, Dict[str, Any], float, float], None]] = None,
        on_fault: Optional[Callable[[str], None]] = None,
        on_tool_name: Optional[Callable[[str], None]] = None,
        on_ttft: Optional[Callable[[float, float], None]] = None,
        on_req_start: Optional[Callable[[float], None]] = None,
        on_decode_done: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        bind_resp: Optional[Callable[[Any], None]] = None,
    ) -> Tuple[Dict[str, Any], float, float, float, bool, Dict[str, float]]:
        """Execute one Responses API call with optional incremental phase streaming & abort."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "curl/8.7.1",
        }
        last_err: Optional[Exception] = None
        use_stream = self.stream or (on_phase is not None)
        if use_stream:
            payload = {**payload, "stream": True}

        for attempt in range(self.max_retries):
            if cancel_event is not None and cancel_event.is_set():
                now_ts = time.perf_counter()
                if on_decode_done is not None:
                    on_decode_done(now_ts)
                return (
                    {"model": self.model, "status": "aborted", "output": [], "usage": {}},
                    0.0,
                    0.0,
                    0.0,
                    True,
                    {"req_start": now_ts, "ttft": 0.0, "first_phase": 0.0, "decode_done": now_ts},
                )

            t0 = time.perf_counter()
            if on_req_start is not None:
                on_req_start(t0)
            ttft_ms: Optional[float] = None
            ttft_ts: float = 0.0
            first_phase_ms: float = 0.0
            first_phase_ts: float = 0.0
            phase_parser = _IncrementalPhasesParser(max_phases=max_phases) if on_phase is not None else None
            emitted_any = False

            try:
                if self.http_protocol == "h2":
                    request = self._session.build_request("POST", self.base_url, json=payload, headers=headers)
                    resp = self._session.send(request, stream=use_stream)
                else:
                    resp = self._session.post(
                        self.base_url, json=payload, headers=headers, proxies=self.proxies,
                        timeout=self.timeout_s, stream=use_stream,
                    )
                if bind_resp is not None:
                    bind_resp(resp)

                if resp.status_code != 200:
                    code = resp.status_code
                    try:
                        if self.http_protocol == "h2":
                            resp.read()
                        snippet = self._redact(resp.text[:300])
                    finally:
                        if bind_resp is not None:
                            bind_resp(None)
                        resp.close()
                    if code in (429, 502, 503, 504) and attempt + 1 < self.max_retries:
                        (cancel_event.wait if cancel_event else time.sleep)(min(4.0, 0.8 * (2**attempt)))
                        continue
                    raise AstraApiError(f"Novita Responses HTTP {code}: {snippet}")

                if not use_stream:
                    try:
                        data = resp.json()
                    finally:
                        resp.close()
                    done_ts = time.perf_counter()
                    wall_ms = (done_ts - t0) * 1000.0
                    if on_decode_done is not None:
                        on_decode_done(done_ts)
                    return (
                        data,
                        wall_ms,
                        wall_ms,
                        wall_ms,
                        False,
                        {"req_start": t0, "ttft": done_ts, "first_phase": done_ts, "decode_done": done_ts},
                    )

                completed_response: Optional[Dict[str, Any]] = None
                stream_fn_name: Optional[str] = None
                stream_arg_chunks: List[str] = []
                pending_phase_deltas: List[str] = []
                aborted = False
                try:
                    lines = iter(resp.iter_lines() if self.http_protocol == "h2" else resp.iter_lines(chunk_size=1))
                    while cancel_event is None or not cancel_event.is_set():
                        raw_line = next(lines, None)
                        if raw_line is None:
                            break
                        if isinstance(raw_line, bytes):
                            raw_line = raw_line.decode("utf-8", errors="replace")
                        if cancel_event is not None and cancel_event.is_set():
                            aborted = True
                            break
                        if not raw_line or not raw_line.startswith("data:"):
                            continue
                        data_str = raw_line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        etype = ev.get("type", "")
                        if ttft_ms is None and etype in (
                            "response.function_call_arguments.delta",
                            "response.output_text.delta",
                            "response.reasoning_content.delta",
                            "response.output_item.added",
                        ):
                            ttft_ts = time.perf_counter()
                            ttft_ms = (ttft_ts - t0) * 1000.0
                            if on_ttft is not None:
                                on_ttft(ttft_ms, ttft_ts)

                        if etype == "response.output_item.added":
                            item = ev.get("item") or {}
                            if item.get("type") == "function_call" and item.get("name"):
                                stream_fn_name = str(item["name"])
                                if on_tool_name is not None:
                                    on_tool_name(stream_fn_name)
                                if (
                                    stream_fn_name == "execute_trajectory"
                                    and pending_phase_deltas
                                    and phase_parser is not None
                                    and on_phase is not None
                                ):
                                    queued = "".join(pending_phase_deltas)
                                    pending_phase_deltas.clear()
                                    new_phases = phase_parser.feed(queued)
                                    if phase_parser.faulted:
                                        if on_fault is not None:
                                            on_fault(phase_parser.fault_reason or phase_parser.first_error)
                                    elif new_phases:
                                        now_ts = time.perf_counter()
                                        now_ms = (now_ts - t0) * 1000.0
                                        base_idx = phase_parser.emitted_count - len(new_phases)
                                        for offset, ph in enumerate(new_phases):
                                            if first_phase_ms == 0.0:
                                                first_phase_ms = now_ms
                                                first_phase_ts = now_ts
                                            emitted_any = True
                                            on_phase(base_idx + offset, ph, now_ms, now_ts)
                                elif stream_fn_name != "execute_trajectory":
                                    pending_phase_deltas.clear()
                        elif etype == "response.function_call_arguments.delta":
                            delta = ev.get("delta")
                            if isinstance(delta, str):
                                stream_arg_chunks.append(delta)
                                if phase_parser is not None and on_phase is not None:
                                    if stream_fn_name is None:
                                        pending_phase_deltas.append(delta)
                                    elif stream_fn_name == "execute_trajectory":
                                        new_phases = phase_parser.feed(delta)
                                        if phase_parser.faulted:
                                            if on_fault is not None:
                                                on_fault(phase_parser.fault_reason or phase_parser.first_error)
                                        elif new_phases:
                                            now_ts = time.perf_counter()
                                            now_ms = (now_ts - t0) * 1000.0
                                            base_idx = phase_parser.emitted_count - len(new_phases)
                                            for offset, ph in enumerate(new_phases):
                                                idx_emitted = base_idx + offset
                                                if first_phase_ms == 0.0:
                                                    first_phase_ms = now_ms
                                                    first_phase_ts = now_ts
                                                emitted_any = True
                                                on_phase(idx_emitted, ph, now_ms, now_ts)
                        elif etype in ("response.completed", "response.incomplete"):
                            completed_response = ev.get("response") or {}
                            if etype == "response.incomplete":
                                completed_response["status"] = "incomplete"
                                if emitted_any and on_fault is not None:
                                    on_fault("response_incomplete")
                        elif etype == "error":
                            err_msg = self._redact(str(ev.get("message") or ev))
                            raise AstraApiError(f"Novita stream error: {err_msg}")
                except Exception:
                    if cancel_event is not None and cancel_event.is_set():
                        aborted = True
                    else:
                        raise
                finally:
                    try:
                        resp.close()
                    except Exception:
                        pass
                    if bind_resp is not None:
                        bind_resp(None)

                done_ts = time.perf_counter()
                wall_ms = (done_ts - t0) * 1000.0
                if on_decode_done is not None:
                    on_decode_done(done_ts)
                ts_info = {
                    "req_start": t0,
                    "ttft": ttft_ts if ttft_ts > 0.0 else done_ts,
                    "first_phase": first_phase_ts,
                    "decode_done": done_ts,
                }
                if aborted or (cancel_event is not None and cancel_event.is_set()):
                    return (
                        {
                            "model": self.model,
                            "status": "aborted",
                            "output": (
                                [
                                    {
                                        "type": "function_call",
                                        "name": stream_fn_name or "execute_trajectory",
                                        "arguments": "".join(stream_arg_chunks),
                                    }
                                ]
                                if stream_arg_chunks
                                else []
                            ),
                            "usage": {},
                        },
                        wall_ms,
                        ttft_ms if ttft_ms is not None else wall_ms,
                        first_phase_ms,
                        True,
                        ts_info,
                    )

                if completed_response is None:
                    raise AstraApiError("Novita stream ended prematurely without a terminal response event")
                if (self.model_profile.name == "deepseek" and stream_fn_name and stream_arg_chunks
                        and completed_response.get("status") != "incomplete"
                        and not completed_response.get("output")):
                    completed_response["output"] = [{
                        "type": "function_call", "name": stream_fn_name, "arguments": "".join(stream_arg_chunks),
                    }]
                return (
                    completed_response,
                    wall_ms,
                    ttft_ms if ttft_ms is not None else wall_ms,
                    first_phase_ms,
                    False,
                    ts_info,
                )

            except AstraApiError:
                raise
            except _TRANSPORT_ERRORS as exc:
                if cancel_event is not None and cancel_event.is_set():
                    done_ts = time.perf_counter()
                    wall_ms = (done_ts - t0) * 1000.0
                    if on_decode_done is not None:
                        on_decode_done(done_ts)
                    return (
                        {"model": self.model, "status": "aborted", "output": [], "usage": {}},
                        wall_ms,
                        ttft_ms or wall_ms,
                        first_phase_ms,
                        True,
                        {
                            "req_start": t0,
                            "ttft": ttft_ts if ttft_ts > 0.0 else done_ts,
                            "first_phase": first_phase_ts,
                            "decode_done": done_ts,
                        },
                    )
                last_err = exc
                # Do not retry if we already streamed live phases to the robot arm!
                if (not emitted_any) and attempt + 1 < self.max_retries:
                    (cancel_event.wait if cancel_event else time.sleep)(min(4.0, 0.8 * (2**attempt)))
                    continue
                raise AstraApiError(
                    f"Novita transport error: {type(exc).__name__}: {self._redact(str(exc))}"
                ) from None

        raise AstraApiError(f"Novita request failed: {self._redact(str(last_err))}")

    def _extract_plan(
        self,
        data: Dict[str, Any],
        effort: str,
        wall_ms: float,
        ttft_ms: float,
        *,
        max_phases: int = 16,
        first_phase_ms: float = 0.0,
        aborted: bool = False,
        ts_info: Optional[Mapping[str, float]] = None,
    ) -> VLMPlan:
        ts = ts_info or {}
        req_start_mono = float(ts.get("req_start", 0.0))
        ttft_mono = float(ts.get("ttft", 0.0))
        first_phase_mono = float(ts.get("first_phase", 0.0))
        decode_done_mono = float(ts.get("decode_done", 0.0))
        usage = data.get("usage") or {}
        in_details = usage.get("input_tokens_details") or {}
        out_details = usage.get("output_tokens_details") or {}
        prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        cached_tokens = int(in_details.get("cached_tokens") or 0)
        cache_write_tokens = int(in_details.get("cache_write_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        reasoning_tokens = int(out_details.get("reasoning_tokens") or 0)
        raw_model = str(data.get("model") or self.model)
        finish_status = str(data.get("status") or ("aborted" if aborted else ""))

        if aborted:
            return VLMPlan(
                tool="execute_trajectory",
                args={"aborted": True},
                effort=effort,
                latency_ms=round(wall_ms, 2),
                ttft_ms=round(ttft_ms, 2),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                raw_model=raw_model,
                parse_ok=True,
                reasoning_tokens=reasoning_tokens,
                cache_write_tokens=cache_write_tokens,
                finish_status="aborted",
                first_phase_ms=round(first_phase_ms, 2),
                aborted=True,
                req_start_monotonic=req_start_mono,
                ttft_monotonic=ttft_mono,
                first_phase_monotonic=first_phase_mono,
                decode_done_monotonic=decode_done_mono,
            )

        output_items = data.get("output") or []
        fn_call = next((o for o in output_items if isinstance(o, dict) and o.get("type") == "function_call"), None)

        _inc_details = data.get("incomplete_details")
        _inc_reason = str(_inc_details.get("reason") or "") if isinstance(_inc_details, Mapping) else ""
        _finish_reason = str(data.get("finish_reason") or "").lower()
        _resp_incomplete = (
            finish_status not in ("", "completed")
            or bool(_inc_details)
            or _finish_reason in ("length", "max_tokens", "incomplete")
        )
        if _resp_incomplete:
            # #837 B4 + #850 B5: Reject ALL incomplete/truncated responses BEFORE both function_call & text-JSON branches!
            return VLMPlan(
                tool=(str(fn_call.get("name") or "") if fn_call is not None else ""),
                args={
                    "error": f"Response incomplete (status={finish_status or 'incomplete'}, reason={_inc_reason or _finish_reason or 'truncated'})"
                },
                effort=effort,
                latency_ms=round(wall_ms, 2),
                ttft_ms=round(ttft_ms, 2),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                raw_model=raw_model,
                parse_ok=False,
                reasoning_tokens=reasoning_tokens,
                cache_write_tokens=cache_write_tokens,
                finish_status=finish_status or "incomplete",
                incomplete_details=data.get("incomplete_details"),
                first_phase_ms=round(first_phase_ms, 2),
                aborted=False,
                req_start_monotonic=req_start_mono,
                ttft_monotonic=ttft_mono,
                first_phase_monotonic=first_phase_mono,
                decode_done_monotonic=decode_done_mono,
            )

        if fn_call is not None:
            tool_name = str(fn_call.get("name") or "")
            _fn_incomplete = str(fn_call.get("status") or "").lower() == "incomplete"
            if _fn_incomplete:
                norm_tool = tool_name or "execute_trajectory"
                norm_args = {"error": f"Function call item incomplete (tool={tool_name})"}
                ok = False
            else:
                norm_tool, norm_args, ok, _ = _validate_and_normalize_tool_call(
                    tool_name, fn_call.get("arguments"), max_phases=max_phases
                )
            return VLMPlan(
                tool=norm_tool,
                args=norm_args,
                effort=effort,
                latency_ms=round(wall_ms, 2),
                ttft_ms=round(ttft_ms, 2),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                raw_model=raw_model,
                parse_ok=ok,
                reasoning_tokens=reasoning_tokens,
                cache_write_tokens=cache_write_tokens,
                finish_status=finish_status,
                incomplete_details=data.get("incomplete_details"),
                first_phase_ms=round(first_phase_ms, 2),
                aborted=False,
                req_start_monotonic=req_start_mono,
                ttft_monotonic=ttft_mono,
                first_phase_monotonic=first_phase_mono,
                decode_done_monotonic=decode_done_mono,
            )

        text_chunks: List[str] = []
        for item in output_items:
            if isinstance(item, dict) and item.get("type") == "message":
                for c in item.get("content") or []:
                    if isinstance(c, dict) and c.get("type") == "output_text" and c.get("text"):
                        text_chunks.append(str(c["text"]))
        raw_text = "".join(text_chunks).strip()
        if raw_text:
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict) and "tool" in parsed and "args" in parsed:
                    norm_tool, norm_args, ok, _ = _validate_and_normalize_tool_call(
                        str(parsed["tool"]), parsed["args"], max_phases=max_phases
                    )
                    return VLMPlan(
                        tool=norm_tool,
                        args=norm_args,
                        effort=effort,
                        latency_ms=round(wall_ms, 2),
                        ttft_ms=round(ttft_ms, 2),
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        completion_tokens=completion_tokens,
                        raw_model=raw_model,
                        parse_ok=ok,
                        reasoning_tokens=reasoning_tokens,
                        cache_write_tokens=cache_write_tokens,
                        finish_status=finish_status,
                        incomplete_details=data.get("incomplete_details"),
                        first_phase_ms=round(first_phase_ms, 2),
                        aborted=False,
                        req_start_monotonic=req_start_mono,
                        ttft_monotonic=ttft_mono,
                        first_phase_monotonic=first_phase_mono,
                        decode_done_monotonic=decode_done_mono,
                    )
            except Exception:
                pass

        incomplete_reason = str((data.get("incomplete_details") or {}).get("reason") or "")
        return VLMPlan(
            tool="",
            args={"error": f"No function_call returned (status={finish_status}, reason={incomplete_reason})"},
            effort=effort,
            latency_ms=round(wall_ms, 2),
            ttft_ms=round(ttft_ms, 2),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            raw_model=raw_model,
            parse_ok=False,
            reasoning_tokens=reasoning_tokens,
            cache_write_tokens=cache_write_tokens,
            finish_status=finish_status,
            incomplete_details=data.get("incomplete_details"),
            first_phase_ms=round(first_phase_ms, 2),
            aborted=False,
            req_start_monotonic=req_start_mono,
            ttft_monotonic=ttft_mono,
            first_phase_monotonic=first_phase_mono,
            decode_done_monotonic=decode_done_mono,
        )

    def _build_payload(
        self,
        *,
        system_prompt: str,
        tools: List[Dict[str, Any]],
        obs_json: Dict[str, Any],
        images: Mapping[str, Any],
        prev_key_image: Any,
        include_wrist: bool,
        include_crops: bool,
        effort: str,
        max_tokens: int,
        stream: bool,
        cruise_mode: bool = False,
        max_tokens_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        eff_max_tokens = self._effective_max_tokens(
            effort, max_tokens, cruise_mode=cruise_mode, max_tokens_override=max_tokens_override,
        )
        user_content = build_user_content(
            obs_json,
            images,
            prev_key_image=prev_key_image,
            api_format="responses",
            image_detail=self.image_detail,
            jpeg_quality=self.jpeg_quality,
            image_size=self.image_size,
            image_max_dim=self.image_max_dim,
            third_person_max_side=self.third_person_max_side,
            wrist_max_side=self.wrist_max_side,
            crops_max_side=self.crops_max_side,
            include_wrist=include_wrist,
            include_crops=include_crops,
        )
        return {
            "model": self.model,
            "store": False,
            "reasoning": {"effort": effort},
            "max_output_tokens": eff_max_tokens,
            "tools": tools,
            "tool_choice": self.model_profile.tool_choice(effort),
            "parallel_tool_calls": False,
            "prompt_cache_key": self.prompt_cache_key,
            "stream": stream,
            "input": [
                {
                    "role": "developer",
                    "content": (
                        f"{system_prompt}{self.model_profile.developer_prompt_suffix}"
                        if self.model_profile.developer_prompt_suffix
                        and not system_prompt.endswith(self.model_profile.developer_prompt_suffix)
                        else system_prompt
                    ),
                },
                {"role": "user", "content": user_content},
            ],
        }

    def _recover_deepseek(
        self, plan: VLMPlan, payload: Dict[str, Any], *, max_phases: int,
        **callbacks: Any,
    ) -> VLMPlan:
        """Fall back directly to effort='none' + tool_choice='required' if a thinking turn fails or truncates."""
        profile = self.model_profile
        if profile.thinking_cap is None:
            return plan
        cancel_event = callbacks.get("cancel_event")
        while not plan.parse_ok and not plan.aborted:
            if cancel_event is not None and cancel_event.is_set():
                break
            budget = int(payload["max_output_tokens"])
            cur_effort = str((payload.get("reasoning") or {}).get("effort") or "none")
            if payload["tool_choice"] == "auto" or cur_effort != "none":
                payload = {
                    **payload,
                    "reasoning": {"effort": "none"},
                    "tool_choice": "required",
                    "max_output_tokens": max(450, min(profile.nonthinking_cap, budget)),
                }
            else:
                break

            effort = payload["reasoning"]["effort"]
            start = time.perf_counter()
            try:
                data, wall, ttft, first, aborted, ts = self._post_sync(
                    payload, max_phases=max_phases, **callbacks,
                )
            except Exception as exc:
                done = time.perf_counter()
                failed = VLMPlan(
                    tool="", args={"error": self._redact(str(exc))}, effort=effort,
                    latency_ms=(done - start) * 1000, ttft_ms=0, prompt_tokens=0,
                    cached_tokens=0, completion_tokens=0, raw_model=self.model,
                    parse_ok=False, finish_status="error", decode_done_monotonic=done,
                )
                return _merge_attempt_telemetry(plan, failed)
            retry = self._extract_plan(
                data, effort, wall, ttft, max_phases=max_phases,
                first_phase_ms=first, aborted=aborted, ts_info=ts,
            )
            plan = _merge_attempt_telemetry(plan, retry)
        return plan

    def _call_sync(
        self,
        *,
        system_prompt: str,
        tools: List[Dict[str, Any]],
        obs_json: Dict[str, Any],
        images: Mapping[str, Any],
        prev_key_image: Any,
        include_wrist: bool,
        include_crops: bool,
        reasoning_effort: str,
        max_tokens: int,
        cruise_mode: bool = False,
        max_tokens_override: Optional[int] = None,
        receipt: Optional[Mapping[str, Any]] = None,
        step: int = 0,
    ) -> VLMPlan:
        effort = self.model_profile.resolve_effort(
            reasoning_effort, receipt=receipt, step=step, cruise_mode=cruise_mode,
        )
        cap = self._extract_max_phases(tools)
        payload = self._build_payload(
            system_prompt=system_prompt,
            tools=tools,
            obs_json=obs_json,
            images=images,
            prev_key_image=prev_key_image,
            include_wrist=include_wrist,
            include_crops=include_crops,
            effort=effort,
            max_tokens=max_tokens,
            stream=self.stream,
            cruise_mode=cruise_mode,
            max_tokens_override=max_tokens_override,
        )
        try:
            data, wall_ms, ttft_ms, first_phase_ms, aborted, ts_info = self._post_sync(payload, max_phases=cap)
        except Exception as exc:
            now_ts = time.perf_counter()
            return VLMPlan(
                tool="",
                args={"error": self._redact(str(exc))},
                effort=effort,
                latency_ms=0.0,
                ttft_ms=0.0,
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                raw_model=self.model,
                parse_ok=False,
                finish_status="error",
                decode_done_monotonic=now_ts,
            )

        plan = self._extract_plan(
            data,
            effort,
            wall_ms,
            ttft_ms,
            max_phases=cap,
            first_phase_ms=first_phase_ms,
            aborted=aborted,
            ts_info=ts_info,
        )

        if self.model_profile.name == "deepseek":
            return self._recover_deepseek(plan, payload, max_phases=cap)

        truncated = plan.finish_status == "incomplete" or plan.incomplete_reason == "max_output_tokens"
        if truncated and not plan.parse_ok and not cruise_mode and max_tokens_override is None:
            payload_retry = dict(payload)
            payload_retry["max_output_tokens"] = min(4096, int(payload["max_output_tokens"]) * 2)
            try:
                data2, wall2, _, fp2, ab2, ts2 = self._post_sync(payload_retry, max_phases=cap)
                return self._extract_plan(
                    data2,
                    effort,
                    wall_ms + wall2,
                    ttft_ms,
                    max_phases=cap,
                    first_phase_ms=fp2,
                    aborted=ab2,
                    ts_info=ts2,
                )
            except Exception:
                return plan

        return plan

    async def call_with_cache(
        self,
        system_prompt: Optional[str] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        belief: str = "",
        receipt: Optional[Mapping[str, Any]] = None,
        scene_3d: Optional[Sequence[Mapping[str, Any]]] = None,
        robot_tcp: Optional[Sequence[float]] = None,
        gripper_width_m: float = 0.0,
        step: int = 0,
        task_instruction: str = "",
        images: Optional[Mapping[str, Any]] = None,
        reasoning_effort: str = "low",
        max_tokens: int = 650,
        prev_key_image: Any = None,
        cruise_mode: bool = False,
        max_tokens_override: Optional[int] = None,
        user_intent_override: Optional[str] = None,
        in_flight_cruise: bool = False,
        tcp_velocity_mps: Optional[float] = None,
        queue_horizon_s: Optional[float] = None,
    ) -> VLMPlan:
        call = partial(
            self.plan, system_prompt, tools, belief, receipt, scene_3d, robot_tcp,
            gripper_width_m, step, task_instruction, images, reasoning_effort,
            max_tokens, prev_key_image, cruise_mode=cruise_mode,
            max_tokens_override=max_tokens_override, user_intent_override=user_intent_override,
            in_flight_cruise=in_flight_cruise, tcp_velocity_mps=tcp_velocity_mps,
            queue_horizon_s=queue_horizon_s,
        )
        return await asyncio.get_running_loop().run_in_executor(self._executor, call)

    def plan(
        self,
        system_prompt: Optional[str] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        belief: str = "",
        receipt: Optional[Mapping[str, Any]] = None,
        scene_3d: Optional[Sequence[Mapping[str, Any]]] = None,
        robot_tcp: Optional[Sequence[float]] = None,
        gripper_width_m: float = 0.0,
        step: int = 0,
        task_instruction: str = "",
        images: Optional[Mapping[str, Any]] = None,
        reasoning_effort: str = "low",
        max_tokens: int = 650,
        prev_key_image: Any = None,
        cruise_mode: bool = False,
        max_tokens_override: Optional[int] = None,
        user_intent_override: Optional[str] = None,
        in_flight_cruise: bool = False,
        tcp_velocity_mps: Optional[float] = None,
        queue_horizon_s: Optional[float] = None,
    ) -> VLMPlan:
        """Return a complete plan on the calling thread."""
        if self._closed:
            raise RuntimeError("Client closed")
        sys_str = system_prompt if system_prompt is not None else STATIC_SYSTEM_PROMPT
        norm_tools = to_responses_tools(tools if tools is not None else STATIC_TOOLS)
        tcp_list = list(robot_tcp) if robot_tcp is not None else [0.0, 0.0, 0.0, 3.1416, 0.0, 0.0]
        obs_json = build_observation_json(
            step=step,
            task_instruction=task_instruction,
            robot_tcp=tcp_list,
            gripper_width_m=gripper_width_m,
            last_execution_receipt=receipt,
            scene_objects_3d=scene_3d,
            task_belief=belief,
            user_intent_override=user_intent_override,
            in_flight_cruise=in_flight_cruise or cruise_mode,
            tcp_velocity_mps=tcp_velocity_mps,
            queue_horizon_s=queue_horizon_s,
        )
        attach_prev = prev_key_image if self._should_attach_prev_image(receipt, prev_key_image) else None
        include_wrist = self._should_include_wrist(step, receipt, tcp_list)
        include_crops = self._should_include_crops(step, receipt, gripper_width_m, scene_3d)
        plan = self._call_sync(
            system_prompt=sys_str, tools=norm_tools, obs_json=obs_json, images=images or {},
            prev_key_image=attach_prev, include_wrist=include_wrist, include_crops=include_crops,
            reasoning_effort=reasoning_effort, max_tokens=max_tokens,
            cruise_mode=cruise_mode, max_tokens_override=max_tokens_override, receipt=receipt, step=step,
        )
        plan.cruise_mode = cruise_mode
        return plan

    def stream_phases(
        self,
        *,
        system_prompt: Optional[str] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        belief: str = "",
        receipt: Optional[Mapping[str, Any]] = None,
        scene_3d: Optional[Sequence[Mapping[str, Any]]] = None,
        robot_tcp: Optional[Sequence[float]] = None,
        gripper_width_m: float = 0.0,
        step: int = 0,
        task_instruction: str = "",
        images: Optional[Mapping[str, Any]] = None,
        reasoning_effort: str = "low",
        max_tokens: int = 850,
        prev_key_image: Any = None,
        cruise_mode: bool = False,
        max_tokens_override: Optional[int] = None,
        user_intent_override: Optional[str] = None,
        in_flight_cruise: bool = False,
        tcp_velocity_mps: Optional[float] = None,
        queue_horizon_s: Optional[float] = None,
    ) -> StreamingPlanHandle:
        """Decode SSE on the thread pool. Blocking callers use pop_phase(),
        wait_until_done() and final_plan.result(). In an asyncio loop:

        Returns a `StreamingPlanHandle` immediately (non-blocking):
        - `await handle.phase_queue.get()` yields `StreamedPhaseEvent` as each phase closes
          in SSE (`phases[0]` arrives ~120-180ms after TTFT!), ending with `None`.
        - `handle.abort()` cancels the HTTP stream immediately if Parachute Watchdog fires.
        - `await handle.final_plan` returns the complete `VLMPlan` (with usage/cache/belief).
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        handle = StreamingPlanHandle(
            phase_queue=asyncio.Queue() if loop else None,
            final_plan=loop.create_future() if loop else None,
        )
        handle.cruise_mode = cruise_mode
        cancel_event = handle.abort_event

        sys_str = system_prompt if system_prompt is not None else STATIC_SYSTEM_PROMPT
        norm_tools = to_responses_tools(tools if tools is not None else STATIC_TOOLS)
        tcp_list = list(robot_tcp) if robot_tcp is not None else [0.0, 0.0, 0.0, 3.1416, 0.0, 0.0]
        obs_json = build_observation_json(
            step=step,
            task_instruction=task_instruction,
            robot_tcp=tcp_list,
            gripper_width_m=gripper_width_m,
            last_execution_receipt=receipt,
            scene_objects_3d=scene_3d,
            task_belief=belief,
            user_intent_override=user_intent_override,
            in_flight_cruise=in_flight_cruise or cruise_mode,
            tcp_velocity_mps=tcp_velocity_mps,
            queue_horizon_s=queue_horizon_s,
        )
        attach_prev = prev_key_image if self._should_attach_prev_image(receipt, prev_key_image) else None
        include_wrist = self._should_include_wrist(step, receipt, tcp_list)
        include_crops = self._should_include_crops(step, receipt, gripper_width_m, scene_3d)
        effort = self.model_profile.resolve_effort(
            reasoning_effort, receipt=receipt, step=step, cruise_mode=cruise_mode,
        )
        cap = self._extract_max_phases(norm_tools)
        payload = self._build_payload(
            system_prompt=sys_str,
            tools=norm_tools,
            obs_json=obs_json,
            images=images or {},
            prev_key_image=attach_prev,
            include_wrist=include_wrist,
            include_crops=include_crops,
            effort=effort,
            max_tokens=max_tokens,
            stream=True,
            cruise_mode=cruise_mode,
            max_tokens_override=max_tokens_override,
        )

        def _aborted_plan() -> VLMPlan:
            done = handle.decode_done_monotonic
            start = handle.req_start_monotonic or done
            return self._extract_plan(
                {}, effort, (done - start) * 1000, handle.ttft_ms,
                first_phase_ms=handle.first_phase_ms, aborted=True,
                ts_info={"req_start": start, "ttft": handle.ttft_monotonic,
                         "first_phase": handle.first_phase_monotonic, "decode_done": done},
            )

        handle._abort_plan = _aborted_plan

        published: List[Dict[str, Any]] = []
        prefix_changed = False

        def _on_phase(idx: int, ph: Dict[str, Any], arrival_ms: float, arrival_mono: float) -> None:
            nonlocal prefix_changed
            if self.model_profile.name == "deepseek":
                # A truncated attempt may already have delivered motion to the consumer.
                if idx < len(published):
                    prefix_changed |= published[idx] != ph
                    return
                if prefix_changed:
                    return
                published.append(ph)
                if handle.req_start_monotonic:
                    arrival_ms = (arrival_mono - handle.req_start_monotonic) * 1000
            if handle.first_phase_ms == 0.0:
                handle.first_phase_ms = arrival_ms
                handle.first_phase_monotonic = arrival_mono
            ev = StreamedPhaseEvent(
                index=idx,
                phase=ph,
                arrival_ms=round(arrival_ms, 2),
                arrival_monotonic=arrival_mono,
            )
            handle._publish(ev)

        def _on_tool_name(name: str) -> None:
            handle.tool_name = name

        def _on_ttft(ms: float, mono: float) -> None:
            if self.model_profile.name == "deepseek" and handle.ttft_monotonic:
                return
            handle.ttft_ms = round(ms, 2)
            handle.ttft_monotonic = mono

        def _on_req_start(mono: float) -> None:
            if self.model_profile.name == "deepseek" and handle.req_start_monotonic:
                return
            handle.req_start_monotonic = mono

        def _on_decode_done(mono: float) -> None:
            if not handle.aborted:
                handle.decode_done_monotonic = mono

        def _worker() -> None:
            try:
                callbacks = dict(
                    on_phase=_on_phase,
                    on_fault=handle._mark_fault,
                    on_tool_name=_on_tool_name,
                    on_ttft=_on_ttft,
                    on_req_start=_on_req_start,
                    on_decode_done=_on_decode_done,
                    cancel_event=cancel_event,
                    bind_resp=handle._bind_response,
                )
                data, wall_ms, ttft_ms, first_phase_ms, aborted, ts_info = self._post_sync(
                    payload, max_phases=cap, **callbacks,
                )
                plan = self._extract_plan(
                    data,
                    effort,
                    wall_ms,
                    ttft_ms,
                    max_phases=cap,
                    first_phase_ms=first_phase_ms,
                    aborted=aborted,
                    ts_info=ts_info,
                )
                if self.model_profile.name == "deepseek":
                    if published and (not plan.parse_ok or plan.aborted):
                        # #825 B5: Once any streamed phase has been emitted, NEVER retry against the stale
                        # pre-motion observation 鈥?fault immediately so the harness replans from a fresh frame!
                        handle._mark_fault(str((plan.args or {}).get("error") or "stream_parse_failed_after_emit"))
                    else:
                        plan = self._recover_deepseek(plan, payload, max_phases=cap, **callbacks)
                        if plan.attempts > 1 and published and plan.parse_ok and not plan.aborted:
                            if prefix_changed or plan.args.get("phases", [])[:len(published)] != published:
                                plan.parse_ok = False
                                plan.args = {"error": "Recovery disagrees with streamed phases"}
                                handle._mark_fault("stream_recovery_prefix_mismatch")
                if not plan.parse_ok and not plan.aborted:
                    handle._mark_fault(str((plan.args or {}).get("error") or f"response_{plan.finish_status or 'incomplete'}"))
            except Exception as exc:
                if handle.aborted:
                    return
                done_ts = time.perf_counter()
                if handle.decode_done_monotonic == 0.0:
                    handle.decode_done_monotonic = done_ts
                plan = VLMPlan(
                    tool="",
                    args={"error": self._redact(str(exc))},
                    effort=effort,
                    latency_ms=0.0,
                    ttft_ms=handle.ttft_ms,
                    prompt_tokens=0,
                    cached_tokens=0,
                    completion_tokens=0,
                    raw_model=self.model,
                    parse_ok=False,
                    finish_status="error",
                    first_phase_ms=handle.first_phase_ms,
                    req_start_monotonic=handle.req_start_monotonic,
                    ttft_monotonic=handle.ttft_monotonic,
                    first_phase_monotonic=handle.first_phase_monotonic,
                    decode_done_monotonic=handle.decode_done_monotonic,
                )

            handle._finish(plan)

        def _run() -> None:
            try:
                _worker()
            finally:
                with self._streams_lock:
                    self._streams.discard(handle)

        with self._streams_lock:
            if self._closed:
                raise RuntimeError("Client closed")
            self._streams.add(handle)
            self._executor.submit(_run)
        return handle

    plan_stream = stream_phases

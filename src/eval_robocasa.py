#!/usr/bin/env python3
"""Skydive-RUA Multi-GPU Benchmark Evaluator for RoboCasa (Zero Sim-State Oracle).

Evaluates the unified Skydive-RUA zero-oracle embodied manipulation harness on RoboCasa
kitchen tasks using calibrated RGB-D cameras (`robot0_agentview_left/right`,
`robot0_eye_in_hand`), SAM 3 vision perception (`VisualRGBDPerception`), pure robot
encoder/dead-reckoning URDF kinematics (`RoboCasaHarnessEnv`, `allow_sim_oracle=False`),
and `AstraVLMClient` (`openai/gpt-6.2-astra` or `deepseek/deepseek-v4.1-flash-1214`).

Strict Zero-Oracle & Hygiene Guarantees:
- `allow_sim_oracle` is permanently `False`.
- Policy and perception receive ONLY a closure-encapsulated sensor/actuator facade
  (`_PolicyEnvFacade`) that blocks `check_success`, `_backend`, `get_scene_entities`, and
  all private attributes with `PermissionError`.
- `env.check_success()` is evaluated strictly EXTERNALLY and IMMEDIATELY after
  `run_episode()` returns, with zero post-episode homing and separate grader-error tracking.
- No internal paths, hostnames, usernames, credentials, raw tracebacks, or raw endpoint URLs
  are persisted in job manifests, episode JSONs, or Markdown reports.
- Run manifest fingerprinting binds resume records strictly to matching effective configuration
  and accounts for every scheduled episode in the denominator.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from robocasa_env import (  # noqa: E402
    DEFAULT_PRIMARY_CAMERA,
    DEFAULT_SECONDARY_CAMERA,
    DEFAULT_WRIST_CAMERA,
    RoboCasaHarnessEnv,
    list_robocasa_tasks,
)


# ---------------------------------------------------------------------------
# Closure-Encapsulated Policy Facade (Zero Grader / Backend Access for Policy)
# ---------------------------------------------------------------------------
_POLICY_ALLOWED_ATTRS = frozenset({
    "allow_sim_oracle",
    "coordinate_frame",
    "frame_id",
    "control_freq",
    "control_dt",
    "horizon",
    "horizon_reached",
    "z_table_safe",
    "countertop_z_safe",
    "workspace_z_min",
    "mobile_base_active",
    "empty_grasp_width",
    "max_gripper_width",
    "max_gripper_width_m",
    "shoulder_pos_frame",
    "max_arm_reach_m",
    "max_reach_m",
    "effective_reach_m",
    "min_base_radius_m",
    "workspace_x_bounds",
    "workspace_y_bounds",
    "workspace_z_max",
    "support_plane_valid",
    "support_plane_z",
    "support_plane_confidence",
    "support_plane_residual_std",
    "support_plane_uncertainty_m",
    "support_plane_xy_extent_m",
    "task_instruction",
    "tcp_pose",
    "ready_pose_tcp",
    "agentview_w",
    "agentview_h",
    "wrist_w",
    "wrist_h",
    "primary_camera",
    "secondary_camera",
    "wrist_camera",
})

_POLICY_ALLOWED_METHODS = frozenset({
    "get_observation",
    "get_camera_matrices",
    "project_3d_to_agentview",
    "get_tcp_pose",
    "_get_tcp_pos_and_mat",
    "get_robot_qpos",
    "get_base_odometry",
    "get_gripper_width",
    "get_robot_link_positions",
    "get_safety_envelope",
    "check_ik_reachable",
    "resolve_reachable_pose",
    "gateway_preview",
    "interpolate_40hz",
    "step_controller",
})


_POLICY_THREAD_SAFE_READONLY_METHODS = frozenset({
    "check_ik_reachable",
    "project_3d_to_agentview",
    "get_camera_matrices",
    "get_robot_link_positions",
})

_POLICY_FORBIDDEN_ATTRS = frozenset({
    "check_success",
    "evaluate_external_success",
    "get_scene_entities",
    "reset",
    "close",
    "env_name",
    "seed_val",
    "sim",
    "task",
    "backend",
})


import weakref

_FACADE_REVOKERS: "weakref.WeakKeyDictionary[Any, Callable[[float], None]]" = weakref.WeakKeyDictionary()


class _PolicyEnvFacade:
    """Cooperative in-process Python API allowlist facade restricting policy access to sensor/actuator methods.

    Exposes only allowlisted sensor/actuator wrappers and defensive copies of NumPy array attributes while
    blocking grader/backend attributes (`check_success`, `_backend`, `sim`, etc.) from normal attribute
    lookup. Revoked immediately via `revoke_policy_facade()` upon `run_episode()` return so no post-return
    actuation can occur before external grading. This is an in-process API boundary rather than OS-process
    memory isolation against `__closure__` introspection.
    """

    __slots__ = ("_dispatch", "__weakref__")

    def __init__(self, env: Any) -> None:
        owner_thread = threading.main_thread()
        state_lock = threading.Lock()
        call_lock = threading.RLock()
        revoked = [False]
        in_flight = [0]
        wrapped_methods: Dict[str, Callable[..., Any]] = {}
        for mname in _POLICY_ALLOWED_METHODS:
            allow_bg = mname in _POLICY_THREAD_SAFE_READONLY_METHODS

            def _make_wrapper(attr_name: str, bg_ok: bool) -> Callable[..., Any]:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    if not bg_ok and threading.current_thread() is not owner_thread:
                        raise RuntimeError(
                            f"env_access_from_non_main_thread: '{attr_name}' is restricted to the main thread."
                        )
                    with state_lock:
                        if revoked[0]:
                            raise RuntimeError(
                                f"_PolicyEnvFacade has been revoked after policy return (blocked '{attr_name}')."
                            )
                        in_flight[0] += 1
                    try:
                        with call_lock:
                            with state_lock:
                                if revoked[0]:
                                    raise RuntimeError(
                                        f"_PolicyEnvFacade has been revoked after policy return (blocked '{attr_name}')."
                                    )
                            return getattr(env, attr_name)(*args, **kwargs)
                    finally:
                        with state_lock:
                            in_flight[0] -= 1

                _wrapped.__name__ = attr_name
                return _wrapped

            wrapped_methods[mname] = _make_wrapper(mname, allow_bg)

        def _dispatch(name: str) -> Any:
            with state_lock:
                if revoked[0]:
                    raise RuntimeError(
                        f"_PolicyEnvFacade has been revoked after policy return (blocked '{name}')."
                    )
            if name in wrapped_methods:
                return wrapped_methods[name]
            if name in _POLICY_ALLOWED_ATTRS:
                with call_lock:
                    with state_lock:
                        if revoked[0]:
                            raise RuntimeError(
                                f"_PolicyEnvFacade has been revoked after policy return (blocked '{name}')."
                            )
                    val = getattr(env, name)
                if hasattr(val, "copy") and callable(val.copy):
                    return val.copy()
                return val
            if name in _POLICY_FORBIDDEN_ATTRS or name.startswith("_"):
                raise PermissionError(
                    f"Policy access to '{name}' is forbidden by _PolicyEnvFacade (strict zero-oracle boundary)."
                )
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        def _revoke(drain_timeout_s: float = 0.0) -> None:
            steps_before = getattr(env, "_sim_steps_total", None)
            with state_lock:
                revoked[0] = True
                active = in_flight[0]
            if active > 0 and float(drain_timeout_s) > 0.0:
                deadline = time.monotonic() + float(drain_timeout_s)
                while time.monotonic() < deadline:
                    with state_lock:
                        active = in_flight[0]
                    if active == 0:
                        break
                    time.sleep(0.015)
            if active > 0:
                raise RuntimeError(
                    f"_PolicyEnvFacade revoked with {active} in-flight env call(s); failing episode closed."
                )
            if not call_lock.acquire(blocking=False):
                raise RuntimeError(
                    "_PolicyEnvFacade call lock still held at revocation; failing episode closed."
                )
            try:
                with state_lock:
                    if in_flight[0] > 0:
                        raise RuntimeError(
                            f"_PolicyEnvFacade detected {in_flight[0]} in-flight env call(s) after revocation."
                        )
                steps_after = getattr(env, "_sim_steps_total", None)
                if steps_before is not None and steps_after != steps_before:
                    raise RuntimeError(
                        f"_PolicyEnvFacade detected simulator mutation during revocation drain ({steps_before} -> {steps_after})."
                    )
            finally:
                call_lock.release()

        object.__setattr__(self, "_dispatch", _dispatch)
        _FACADE_REVOKERS[self] = _revoke

    def __getattr__(self, name: str) -> Any:
        dispatch: Callable[[str], Any] = object.__getattribute__(self, "_dispatch")
        return dispatch(name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise PermissionError("_PolicyEnvFacade is read-only.")


def revoke_policy_facade(facade: _PolicyEnvFacade, drain_timeout_s: float = 0.0) -> None:
    """Immediately revoke a `_PolicyEnvFacade` so no further sensor/actuator calls succeed post-return.

    When `drain_timeout_s > 0`, blocks new calls immediately (`revoked=True`) and allows up to
    `drain_timeout_s` for an already-cancelled read-only worker thread to exit cleanly, still
    failing closed if any call remains active, holds the call lock, or mutates simulator steps.
    """
    rev = _FACADE_REVOKERS.pop(facade, None)
    if rev is not None:
        rev(float(max(0.0, drain_timeout_s)))


# ---------------------------------------------------------------------------
# Artifact Redaction & Manifest Fingerprinting
# ---------------------------------------------------------------------------
_REDACT_PATTERNS = (
    (re.compile(r"https?://[^\s'\"<>]+", re.I), "<redacted-url>"),
    (re.compile(r"(?:/[A-Za-z0-9._-]+){2,}"), "<redacted-path>"),
    (re.compile(r"[A-Za-z]:\\[^\s'\"<>]+"), "<redacted-path>"),
    (re.compile(r"\b(?:sk|nvapi|ghp|Bearer)[-_A-Za-z0-9]{10,}\b"), "<redacted-secret>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<redacted-addr>"),
)


def sanitize_artifact_text(text: str, max_len: int = 240) -> str:
    """Redact file paths, URLs, IP addresses, and token-like strings before persisting artifacts."""
    out = str(text or "")
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    out = " ".join(out.split())
    return out[:max_len]


def _installed_pkg_version(pkg_name: str) -> str:
    try:
        import importlib.metadata as _im

        return str(_im.version(pkg_name))
    except Exception:
        return "unavailable"


_EXTERNAL_HASH_EXTENSIONS = frozenset({".py", ".yaml", ".yml", ".json", ".xml"})
_EXTERNAL_HASH_PRUNE_DIRS = frozenset({"__pycache__", ".git"})


def _hash_external_repo_checkout(pkg_name: str) -> str:
    """Walk and SHA-256 hash ALL *.py, *.yaml, *.yml, *.json, *.xml files under installed `pkg_name`."""
    from concurrent.futures import ThreadPoolExecutor
    import importlib.util

    h = hashlib.sha256()
    h.update(pkg_name.encode("utf-8"))
    h.update(_installed_pkg_version(pkg_name).encode("utf-8"))
    spec = importlib.util.find_spec(pkg_name)
    if spec is None or not spec.origin:
        h.update(b":NO_SPEC")
        return h.hexdigest()[:16]
    pkg_dir = Path(spec.origin).resolve().parent
    repo_root = pkg_dir.parent
    git_dir = repo_root / ".git"
    head_file = git_dir / "HEAD"
    if head_file.is_file():
        head_txt = head_file.read_text(encoding="utf-8", errors="replace").strip()
        h.update(b":GIT_HEAD:")
        h.update(head_txt.encode("utf-8"))
        if head_txt.startswith("ref:"):
            ref_path = git_dir / head_txt.split(":", 1)[1].strip()
            if ref_path.is_file():
                h.update(b":GIT_REF:")
                h.update(ref_path.read_bytes())
    entries: List[Tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in _EXTERNAL_HASH_PRUNE_DIRS)
        cur = Path(dirpath)
        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in _EXTERNAL_HASH_EXTENSIONS:
                continue
            fpath = cur / fname
            rel = fpath.relative_to(pkg_dir).as_posix()
            entries.append((rel, fpath))
    entries.sort(key=lambda item: item[0])
    paths_only = [p for _, p in entries]
    if len(paths_only) > 64:
        with ThreadPoolExecutor(max_workers=32) as pool:
            blobs = list(pool.map(Path.read_bytes, paths_only))
    else:
        blobs = [p.read_bytes() for p in paths_only]
    for (rel, _), data in zip(entries, blobs):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(data)
    h.update(f":COUNT={len(entries)}".encode("utf-8"))
    return h.hexdigest()[:16]


_VISION_IDENTITY_KEYS = (
    "status",
    "ok",
    "ready",
    "model",
    "model_name",
    "model_id",
    "checkpoint",
    "weights_sha256",
    "config_sha256",
    "server_code_sha256",
    "version",
    "backend",
    "dtype",
    "roi_input_size",
    "roi_cuda_graph",
    "vision_model",
    "service",
)

_VISION_REQUIRED_ATTESTATION_KEYS = (
    "model",
    "dtype",
    "roi_input_size",
    "roi_cuda_graph",
    "weights_sha256",
    "config_sha256",
    "server_code_sha256",
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def compute_local_vision_server_sha256() -> str:
    """Compute exact 64-hex SHA-256 of the repository's `src/vision_server.py`."""
    vs_path = ROOT_DIR / "src" / "vision_server.py"
    if not vs_path.is_file():
        raise FileNotFoundError(
            "Repository src/vision_server.py is missing; cannot verify vision server_code_sha256."
        )
    return hashlib.sha256(vs_path.read_bytes()).hexdigest()


def probe_vision_health_identity(
    url: str,
    timeout_s: float = 4.0,
    expected_server_code_sha256: Optional[str] = None,
    expected_weights_sha256: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Probe vision `/health`, verify strict 64-hex digests & repo `vision_server.py` match, and raw-hash `identity_sha256`.

    Requires HTTP 200, JSON object, `ok is True`, `ready is True`, strict types on all 7 required
    fields (`model`/`dtype`: non-empty str; `roi_input_size`: positive non-bool int; `roi_cuda_graph`:
    bool; `weights_sha256`/`config_sha256`/`server_code_sha256`: 64-hex SHA-256), and exact match of
    `server_code_sha256` against the local repository `src/vision_server.py` (plus optional weight pin).
    Computes `identity_sha256` from RAW unredacted fields before sanitizing persisted strings.
    """
    import urllib.request

    exp_code_sha = (
        str(expected_server_code_sha256).strip().lower()
        if expected_server_code_sha256 is not None
        else compute_local_vision_server_sha256().lower()
    )
    if not _SHA256_HEX_RE.fullmatch(exp_code_sha):
        return False, {"status": "invalid_expected_server_code_sha256"}
    exp_weights_sha = str(expected_weights_sha256 or "").strip().lower()
    if exp_weights_sha and not _SHA256_HEX_RE.fullmatch(exp_weights_sha):
        return False, {"status": "invalid_expected_weights_sha256"}

    health_url = url.rstrip("/") + "/health"
    try:
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if int(resp.status) != 200:
                return False, {"status": f"http_{int(resp.status)}"}
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except Exception:
                return False, {"status": "invalid_health_payload"}
            if not isinstance(data, dict):
                return False, {"status": "invalid_health_payload"}
            if data.get("ok") is not True or data.get("ready") is not True:
                return False, {"status": "not_ready"}
            invalid_keys: List[str] = []
            for k in _VISION_REQUIRED_ATTESTATION_KEYS:
                if k not in data or data[k] is None:
                    invalid_keys.append(k)
                    continue
                val = data[k]
                if k == "roi_input_size":
                    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                        invalid_keys.append(k)
                elif k == "roi_cuda_graph":
                    if not isinstance(val, bool):
                        invalid_keys.append(k)
                elif k in ("weights_sha256", "config_sha256", "server_code_sha256"):
                    if not isinstance(val, str) or not _SHA256_HEX_RE.fullmatch(val.strip()):
                        invalid_keys.append(k)
                else:
                    if not isinstance(val, str) or val.strip() == "":
                        invalid_keys.append(k)
            if invalid_keys:
                return False, {"status": "missing_or_invalid_vision_identity", "missing_keys": invalid_keys}

            if str(data["server_code_sha256"]).strip().lower() != exp_code_sha:
                return False, {"status": "server_code_sha256_mismatch"}
            if exp_weights_sha and str(data["weights_sha256"]).strip().lower() != exp_weights_sha:
                return False, {"status": "weights_sha256_mismatch"}

            raw_canonical: Dict[str, Any] = {}
            sanitized_ident: Dict[str, Any] = {}
            for k in _VISION_IDENTITY_KEYS:
                if k in data and data[k] is not None:
                    val = data[k]
                    raw_canonical[k] = val
                    sanitized_ident[k] = (
                        sanitize_artifact_text(str(val), max_len=120) if isinstance(val, str) else val
                    )
            identity_sha256 = hashlib.sha256(
                json.dumps(raw_canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            sanitized_ident["identity_sha256"] = identity_sha256
            sanitized_ident["attestation_level"] = (
                "server_code_verified_weights_pinned"
                if exp_weights_sha
                else "server_code_verified_self_reported_weights"
            )
            sanitized_ident.setdefault("status", "ok")
            return True, sanitized_ident
    except Exception:
        return False, {"status": "unreachable"}


_CORE_RUNTIME_FILES = (
    "src/robocasa_env.py",
    "src/eval_robocasa.py",
    "src/harness_loop.py",
    "src/streaming_otg.py",
    "src/fast_controller.py",
    "src/async_clocks.py",
    "src/prompts.py",
    "src/visual_perception.py",
    "src/vlm_client.py",
    "src/vision_server.py",
    "src/vlm_tools.json",
    "src/hud_renderer.py",
)


def compute_run_fingerprint(run_meta: Dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of config, vision attestation, FULL external trees & ALL core files."""
    h = hashlib.sha256()
    stable_keys = (
        "benchmark",
        "mode",
        "diagnostic_only",
        "conditions",
        "effective_loop_modes",
        "scheduled_jobs",
        "loop_mode",
        "perception_mode",
        "model",
        "robots",
        "env_split",
        "task_split",
        "schedule_scope",
        "seed_base",
        "obj_registries",
        "generative_textures",
        "primary_camera",
        "secondary_camera",
        "wrist_camera",
        "enable_mobile_base",
        "disable_midflight_hotswap",
        "max_turns",
        "max_tokens",
        "max_episode_s",
        "otg_v_max",
        "otg_a_max",
        "otg_j_max",
        "record_videos",
        "expected_vision_weights_sha256",
        "vision_identity_sha256",
        "vision_identity",
    )
    payload = {k: run_meta.get(k) for k in stable_keys}
    payload["mujoco_version"] = _installed_pkg_version("mujoco")
    payload["robocasa_version"] = _installed_pkg_version("robocasa")
    payload["robosuite_version"] = _installed_pkg_version("robosuite")
    payload["external_robocasa_sha"] = _hash_external_repo_checkout("robocasa")
    payload["external_robosuite_sha"] = _hash_external_repo_checkout("robosuite")
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    for rel in _CORE_RUNTIME_FILES:
        fpath = ROOT_DIR / rel
        h.update(rel.encode("utf-8"))
        if fpath.is_file():
            h.update(b":PRESENT:")
            h.update(fpath.read_bytes())
        else:
            h.update(b":ABSENT:")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Harness Config Builder (100% Unified Skydive Core · Strict Condition Allowlist)
# ---------------------------------------------------------------------------
_KNOWN_CONDITIONS = frozenset({
    "A0_single_move_legacy",
    "A0_baseline_single_move",
    "A1_multimove_4phase",
    "A1_multimove_3d",
    "A2_skydive_rua_full",
    "B1_skydive_v4_streaming",
    "B2_skydive_v5_async",
})


def resolve_effective_loop_mode(condition: str, requested_loop_mode: str = "streaming_v4") -> str:
    """Bind each evaluation condition to an explicit, unambiguous effective loop mode."""
    name = str(condition).strip()
    if name not in _KNOWN_CONDITIONS:
        raise ValueError(
            f"Unknown RoboCasa evaluation condition {condition!r}; "
            f"expected one of {sorted(_KNOWN_CONDITIONS)}."
        )
    if name == "B2_skydive_v5_async":
        return "async_3clock"
    if name in (
        "A0_single_move_legacy",
        "A0_baseline_single_move",
        "A1_multimove_4phase",
        "A1_multimove_3d",
        "B1_skydive_v4_streaming",
    ):
        return "streaming_v4"
    req = str(requested_loop_mode).strip().lower()
    return "async_3clock" if req in ("async_3clock", "3clock", "v5_async_3clock") else "streaming_v4"


def _make_harness_config(**kwargs: Any) -> Any:
    from harness_loop import HarnessConfig

    valid = set(inspect.signature(HarnessConfig).parameters.keys())
    unsupported = sorted(k for k in kwargs if k not in valid)
    if unsupported:
        raise TypeError(
            f"Unified HarnessConfig does not support required parameter(s): {unsupported}; "
            "refusing to silently drop configuration fields."
        )
    return HarnessConfig(**kwargs)


def build_robocasa_harness_config(
    condition: str,
    max_turns: int = 12,
    max_tokens: int = 950,
    verbose: bool = True,
    enable_midflight_hotswap: bool = True,
    loop_mode: str = "streaming_v4",
    control_dt_s: float = 0.05,
    otg_v_max: float = 0.45,
    otg_a_max: float = 2.60,
    otg_j_max: float = 38.0,
    max_sim_steps: Optional[int] = None,
    max_episode_s: float = 240.0,
) -> Any:
    """Build unified `HarnessConfig` bound to condition's effective loop mode and official `max_sim_steps`."""
    name = str(condition).strip()
    eff_loop = resolve_effective_loop_mode(name, loop_mode)
    use_async_3clock = eff_loop == "async_3clock"
    horizon_kwargs: Dict[str, Any] = {}
    if max_sim_steps is not None:
        if isinstance(max_sim_steps, bool) or int(max_sim_steps) <= 0:
            raise ValueError(f"max_sim_steps must be a positive integer, got {max_sim_steps!r}.")
        horizon_kwargs["max_sim_steps"] = int(max_sim_steps)
        horizon_kwargs["enforce_horizon"] = True
    async_kwargs: Dict[str, Any] = {}
    if use_async_3clock:
        async_kwargs["async_max_episode_s"] = float(max(30.0, float(max_episode_s)))
        async_kwargs["async_max_vlm_calls"] = int(max(1, int(max_turns)))

    if name in ("A0_single_move_legacy", "A0_baseline_single_move"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=False,
            enable_streaming_liftoff=False,
            enable_otg_servo=False,
            enable_midflight_hotswap=False,
            enable_async_3clock=False,
            max_phases_per_turn=1,
            max_tokens=min(max_tokens, 320),
            otg_dt=float(control_dt_s),
            force_effort="low",
            verbose=verbose,
            **horizon_kwargs,
        )

    if name in ("A1_multimove_4phase", "A1_multimove_3d"):
        return _make_harness_config(
            max_turns=max_turns,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=False,
            enable_lookahead=False,
            enable_active_3d=True,
            enable_streaming_liftoff=False,
            enable_otg_servo=False,
            enable_midflight_hotswap=False,
            enable_async_3clock=False,
            max_phases_per_turn=4,
            max_tokens=min(max_tokens, 480),
            otg_dt=float(control_dt_s),
            force_effort="low",
            verbose=verbose,
            **horizon_kwargs,
        )

    return _make_harness_config(
        max_turns=max_turns,
        enable_preview=True,
        enable_watchdog=True,
        enable_escalation=True,
        enable_lookahead=True,
        enable_active_3d=True,
        enable_streaming_liftoff=True,
        enable_otg_servo=True,
        enable_midflight_hotswap=enable_midflight_hotswap,
        enable_async_3clock=use_async_3clock,
        max_phases_per_turn=16,
        max_tokens=max_tokens,
        otg_dt=float(control_dt_s),
        otg_v_max=otg_v_max,
        otg_a_max=otg_a_max,
        otg_j_max=otg_j_max,
        otg_phase_timeout_s=5.0,
        force_effort=None,
        verbose=verbose,
        **horizon_kwargs,
        **async_kwargs,
    )


def _resolve_model_profile_name(model_name: str) -> str:
    low = str(model_name or "").strip().lower()
    if "deepseek" in low:
        return "deepseek"
    if "gemini" in low:
        return "gemini"
    return "astra"


# ---------------------------------------------------------------------------
# Resource Guard (RAM & /dev/shm <= 85% hard safety check)
# ---------------------------------------------------------------------------
def sample_system_resources(gpu_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Sample RAM %, /dev/shm %, and optional GPU utilization/VRAM (zero host/user PII)."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    try:
        mem: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    mem[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total = mem.get("MemTotal", 0)
        avail = mem.get("MemAvailable", mem.get("MemFree", 0))
        used = max(0, total - avail)
        info["ram_total_gib"] = round(total / (1024 ** 3), 2)
        info["ram_used_gib"] = round(used / (1024 ** 3), 2)
        info["ram_used_pct"] = round((100.0 * used / total) if total > 0 else 0.0, 1)
    except Exception:
        pass

    try:
        st = os.statvfs("/dev/shm")
        shm_cap = min(8_000_000_000, int(st.f_frsize * st.f_blocks))
        shm_used = int(st.f_frsize * max(0, st.f_blocks - st.f_bavail))
        info["shm_cap_gib"] = round(shm_cap / (1024 ** 3), 2)
        info["shm_used_gib"] = round(shm_used / (1024 ** 3), 3)
        info["shm_used_pct"] = round((100.0 * shm_used / shm_cap) if shm_cap > 0 else 0.0, 2)
    except Exception:
        pass

    if gpu_ids:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            gpus: Dict[str, Dict[str, float]] = {}
            wanted = {int(g) for g in gpu_ids}
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4 and parts[0].isdigit():
                    gi = int(parts[0])
                    if gi in wanted:
                        gpus[f"gpu{gi}"] = {
                            "util_pct": float(parts[1]),
                            "vram_used_mib": float(parts[2]),
                            "vram_total_mib": float(parts[3]),
                        }
            info["gpus"] = gpus
        except Exception:
            pass
    return info


def check_resource_guard_or_abort(ram_limit_pct: float = 85.0, shm_limit_pct: float = 85.0) -> None:
    snap = sample_system_resources()
    ram_pct = float(snap.get("ram_used_pct", 0.0))
    shm_pct = float(snap.get("shm_used_pct", 0.0))
    if ram_pct >= ram_limit_pct:
        raise RuntimeError(f"Resource guard abort: RAM usage {ram_pct:.1f}% >= {ram_limit_pct:.1f}%")
    if shm_pct >= shm_limit_pct:
        raise RuntimeError(f"Resource guard abort: /dev/shm usage {shm_pct:.1f}% >= {shm_limit_pct:.1f}%")


def resolve_vision_endpoint_for_slot(gpu_slot: int, base_port: int, override_url: str = "") -> str:
    """Resolve vision service endpoint strictly in process memory (never written to manifest JSON)."""
    env_url = os.environ.get("SKYDIVE_VISION_URL", "").strip()
    if override_url.strip():
        return override_url.strip()
    if env_url:
        return env_url
    return f"http://127.0.0.1:{int(base_port) + int(gpu_slot)}"


def check_vision_url(url: str, timeout_s: float = 4.0) -> bool:
    ok, _ = probe_vision_health_identity(url, timeout_s=timeout_s)
    return ok


# ---------------------------------------------------------------------------
# Parsing, Episode Resolution & Atomic Output Helpers
# ---------------------------------------------------------------------------
def parse_gpu_list(spec: str) -> List[int]:
    out: List[int] = []
    for part in str(spec).replace(" ", ",").split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(p))
    return sorted(set(out))


def resolve_task_episodes(
    mode: str,
    tasks_spec: str,
    task_split: str,
    trials: int,
    seed_base: int,
    split_registry: Optional[Sequence[str]] = None,
) -> List[Tuple[str, int]]:
    """Resolve `(env_name, trial_seed)` episode schedule dynamically and validate against declared `task_split`."""
    raw = str(tasks_spec or "auto").strip()
    split_key = str(task_split or "atomic_target").strip().lower()
    if raw.lower() in ("auto", "all"):
        if split_key == "custom":
            raise ValueError("--task-split custom requires explicit comma-separated --tasks.")
        available = (
            list(split_registry)
            if split_registry is not None
            else list_robocasa_tasks(split=split_key)
        )
        if not available:
            raise RuntimeError(
                f"No RoboCasa tasks discovered for split='{task_split}'. "
                "Verify robocasa is installed or pass explicit --tasks <TaskA,TaskB>."
            )
        if mode == "smoke":
            selected = available[:1]
        elif mode == "ablation":
            selected = available[:6]
        else:
            selected = available
    else:
        selected = [t.strip() for t in raw.split(",") if t.strip()]
        if len(selected) != len(set(selected)):
            raise ValueError(f"Duplicate task names in --tasks specification: {selected!r}.")
        if split_key != "custom":
            available = (
                list(split_registry)
                if split_registry is not None
                else list_robocasa_tasks(split=split_key)
            )
            if available:
                avail_set = set(available)
                outside = [t for t in selected if t not in avail_set]
                if outside:
                    raise ValueError(
                        f"Explicit --tasks {outside!r} are outside declared --task-split '{task_split}'; "
                        "use a matching --task-split or --task-split custom."
                    )
    if not selected:
        raise ValueError("Empty RoboCasa task schedule; at least one task is required.")

    ntrials = max(1, int(trials))
    episodes: List[Tuple[str, int]] = []
    seen_ep: set[Tuple[str, int]] = set()
    for tname in selected:
        for t_idx in range(ntrials):
            ep_key = (tname, int(seed_base) + t_idx)
            if ep_key in seen_ep:
                raise ValueError(f"Duplicate scheduled episode key: {ep_key!r}.")
            seen_ep.add(ep_key)
            episodes.append(ep_key)
    return episodes


def classify_schedule_scope(
    mode: str,
    tasks_spec: str,
    task_split: str,
    selected_tasks: Sequence[str],
    split_registry: Optional[Sequence[str]] = None,
) -> str:
    """Classify scheduled task scope honestly as `'full_split'`, `'subset'`, or `'custom'`."""
    split_key = str(task_split or "atomic_target").strip().lower()
    if split_key == "custom":
        return "custom"
    raw = str(tasks_spec or "auto").strip().lower()
    available = (
        list(split_registry)
        if split_registry is not None
        else list_robocasa_tasks(split=split_key)
    )
    if raw in ("auto", "all"):
        if str(mode).strip().lower() == "benchmark":
            return "full_split"
        if available and set(selected_tasks) == set(available):
            return "full_split"
        return "subset"
    if available and set(selected_tasks) == set(available):
        return "full_split"
    return "subset"


def episode_json_path(out_dir: Path, condition: str, env_name: str, trial_seed: int) -> Path:
    safe_cond = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(condition))
    safe_task = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(env_name))
    return out_dir / "episodes" / safe_cond / f"{safe_task}_seed{int(trial_seed)}.json"


def _trial_claim_lock_path(out_dir: Path, condition: str, env_name: str, trial_seed: int) -> Path:
    safe_cond = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(condition))
    safe_task = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(env_name))
    return out_dir / ".claims" / f"{safe_cond}__{safe_task}_seed{int(trial_seed)}.lock"


def _acquire_trial_claim_lock(out_dir: Path, condition: str, env_name: str, trial_seed: int) -> Path:
    """Acquire exclusive per-trial O_CREAT|O_EXCL claim lock preventing duplicate worker overwrites."""
    lock_path = _trial_claim_lock_path(out_dir, condition, env_name, trial_seed)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
    finally:
        os.close(fd)
    return lock_path


def _acquire_coordinator_lock(out_dir: Path) -> Tuple[Path, int]:
    """Acquire exclusive full-lifecycle coordinator lock (`out_dir/.coordinator.lock`) via O_CREAT|O_EXCL + flock."""
    lock_path = out_dir / ".coordinator.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            pass
        os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
    except Exception:
        try:
            os.close(fd)
        except Exception:
            pass
        try:
            lock_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    return lock_path, fd


def _release_coordinator_lock(handle: Optional[Tuple[Path, int]]) -> None:
    if handle is None:
        return
    lock_path, fd = handle
    try:
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
        except Exception:
            pass
        os.close(fd)
    except Exception:
        pass
    try:
        lock_path.unlink(missing_ok=True)
    except Exception:
        pass


def _episode_key_str(condition: str, task_name: str, trial_seed: int) -> str:
    return f"{condition}|{task_name}|{int(trial_seed)}"


def _finalization_payload_hash(body: Dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


_MANIFEST_HASH_KEYS = (
    "run_id",
    "run_fingerprint",
    "diagnostic_only",
    "scored_eligible",
    "vision_identity_sha256",
    "conditions",
    "scheduled_count",
    "scheduled_jobs",
    "run_meta",
)


def compute_manifest_sha256(manifest: Dict[str, Any]) -> str:
    """Compute canonical 64-hex SHA-256 over the authoritative `run_manifest.json` payload."""
    canonical = {k: manifest.get(k) for k in _MANIFEST_HASH_KEYS}
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def write_run_finalization(
    out_dir: Path,
    *,
    run_id: str,
    run_fingerprint: str,
    manifest_sha256: str,
    vision_identity_sha256: str,
    diagnostic_only: bool,
    failed_gpus: Sequence[int],
    attempts: Sequence[Dict[str, Any]],
    n_scheduled: int,
    n_errors: int,
    n_grading_errors: int,
    n_missing: int,
    integrity: Dict[str, int],
    episode_digests: Dict[str, Optional[str]],
    sys_start: Optional[Dict[str, Any]] = None,
    sys_end: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist tamper-evident `run_finalization.json` bound to `(manifest_sha256, run_fingerprint, run_id, episode_digests)`."""
    n_invalid = sum(int(v) for v in integrity.values())
    integ_ok = n_invalid == 0
    complete = int(n_missing) == 0 and len(failed_gpus) == 0
    scored_eligible = not bool(diagnostic_only)
    benchmark_eligible = bool(
        scored_eligible
        and complete
        and integ_ok
        and int(n_errors) == 0
        and int(n_grading_errors) == 0
    )
    body: Dict[str, Any] = {
        "run_id": str(run_id),
        "run_fingerprint": str(run_fingerprint),
        "manifest_sha256": str(manifest_sha256).strip().lower(),
        "vision_identity_sha256": str(vision_identity_sha256),
        "diagnostic_only": bool(diagnostic_only),
        "scored_eligible": scored_eligible,
        "complete": complete,
        "integrity_ok": integ_ok,
        "n_invalid_records": int(n_invalid),
        "benchmark_eligible": benchmark_eligible,
        "failed_gpus": [int(g) for g in failed_gpus],
        "attempts": list(attempts),
        "n_scheduled": int(n_scheduled),
        "n_errors": int(n_errors),
        "n_grading_errors": int(n_grading_errors),
        "n_missing": int(n_missing),
        "integrity": {str(k): int(v) for k, v in integrity.items()},
        "episode_digests": {
            str(k): (None if v is None else str(v).strip().lower())
            for k, v in sorted(episode_digests.items())
        },
        "sys_start": sys_start or {},
        "sys_end": sys_end or {},
    }
    payload = dict(body)
    payload["finalization_sha256"] = _finalization_payload_hash(body)
    _atomic_write_json(out_dir / "run_finalization.json", payload)
    return payload


def load_verified_run_finalization(
    out_dir: Path,
    *,
    expected_fp: str,
    expected_run_id: str,
    expected_vision_sha: str,
    expected_manifest_sha: Optional[str] = None,
    actual_episode_digests: Optional[Dict[str, Optional[str]]] = None,
) -> Dict[str, Any]:
    """Load and cryptographically verify `run_finalization.json`, manifest binding, and on-disk episode JSON digests."""
    fin_path = out_dir / "run_finalization.json"
    if not fin_path.is_file():
        raise FileNotFoundError(
            "Missing run_finalization.json; refusing unverified --recompute-report or no-work resume."
        )
    data = json.loads(fin_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Corrupt run_finalization.json (expected JSON object).")
    saved_sha = str(data.get("finalization_sha256", "")).strip().lower()
    if not _SHA256_HEX_RE.fullmatch(saved_sha):
        raise ValueError("Missing or malformed finalization_sha256 in run_finalization.json.")
    body = {k: v for k, v in data.items() if k != "finalization_sha256"}
    recomputed = _finalization_payload_hash(body)
    if recomputed != saved_sha:
        raise ValueError("Tampered run_finalization.json: finalization_sha256 mismatch.")
    if str(data.get("run_fingerprint", "")) != str(expected_fp):
        raise ValueError("run_finalization.json run_fingerprint does not match run_manifest.json.")
    if str(data.get("run_id", "")) != str(expected_run_id):
        raise ValueError("run_finalization.json run_id does not match run_manifest.json.")
    if str(data.get("vision_identity_sha256", "")) != str(expected_vision_sha):
        raise ValueError("run_finalization.json vision_identity_sha256 does not match run_manifest.json.")
    saved_man_sha = str(data.get("manifest_sha256", "")).strip().lower()
    if not _SHA256_HEX_RE.fullmatch(saved_man_sha):
        raise ValueError("Missing or malformed manifest_sha256 in run_finalization.json.")
    if expected_manifest_sha is not None and saved_man_sha != str(expected_manifest_sha).strip().lower():
        raise ValueError(
            "run_finalization.json manifest_sha256 does not match canonical run_manifest.json; "
            "refusing --recompute-report or resume on modified manifest/schedule."
        )
    saved_digests = data.get("episode_digests")
    if not isinstance(saved_digests, dict):
        raise ValueError("Missing episode_digests in run_finalization.json.")
    for ek, ev in saved_digests.items():
        if not isinstance(ek, str):
            raise ValueError(f"Invalid episode digest key in run_finalization.json: {ek!r}.")
        if ev is not None and (not isinstance(ev, str) or not _SHA256_HEX_RE.fullmatch(ev.strip())):
            raise ValueError(f"Invalid episode digest entry in run_finalization.json for {ek!r}.")
    if actual_episode_digests is not None and actual_episode_digests != saved_digests:
        raise ValueError(
            "On-disk episode JSON digests do not match run_finalization.json; "
            "refusing --recompute-report or no-work resume on modified, missing, or unexplained episode files."
        )
    return data


def _verify_recomputed_matches_finalization(
    fin: Dict[str, Any],
    agg: Dict[str, Any],
    integ: Dict[str, int],
    eff_failed_gpus: Sequence[int],
    diagnostic_only: bool,
) -> None:
    """Assert exact agreement between in-memory recomputed metrics/eligibility and verified `run_finalization.json`."""
    n_invalid = sum(int(v) for v in integ.values())
    integrity_ok = n_invalid == 0
    n_sched = int(agg.get("n_scheduled_total", -1))
    n_missing = int(agg.get("n_missing_total", -1))
    n_errors = int(agg.get("n_errors_total", -1))
    n_grading_err = int(agg.get("n_grading_errors_total", -1))
    complete = n_missing == 0 and len(eff_failed_gpus) == 0
    bench_elig = bool(
        (not diagnostic_only)
        and complete
        and integrity_ok
        and n_errors == 0
        and n_grading_err == 0
    )
    saved_integ = {str(k): int(v) for k, v in (fin.get("integrity") or {}).items()}
    saved_invalid = int(fin.get("n_invalid_records", sum(saved_integ.values())))
    if (
        n_sched != int(fin.get("n_scheduled", -2))
        or n_missing != int(fin.get("n_missing", -2))
        or n_errors != int(fin.get("n_errors", -2))
        or n_grading_err != int(fin.get("n_grading_errors", -2))
        or n_invalid != saved_invalid
        or {str(k): int(v) for k, v in integ.items()} != saved_integ
        or bench_elig != bool(fin.get("benchmark_eligible"))
    ):
        raise ValueError(
            "Recomputed metrics, integrity counts, or benchmark_eligible disagree with verified run_finalization.json; "
            "refusing to write inconsistent summary.json/report.md."
        )


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _construct_perception(
    env_facade: Any,
    task_instruction: str,
    vision_server_url: Optional[str],
    concepts: Optional[List[str]] = None,
) -> Any:
    """Build strict real-robot `VisualRGBDPerception` with the sensor-only facade."""
    from visual_perception import VisualRGBDPerception

    sig = inspect.signature(VisualRGBDPerception.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "env" in params:
        kwargs["env"] = env_facade
    if "task_instruction" in params:
        kwargs["task_instruction"] = task_instruction
    elif "instruction" in params:
        kwargs["instruction"] = task_instruction
    if "concepts" in params and concepts is not None:
        kwargs["concepts"] = concepts
    if vision_server_url:
        bound_url = False
        for k in ("server_url", "vision_server_url", "endpoint", "url"):
            if k in params:
                kwargs[k] = vision_server_url
                bound_url = True
                break
        if not bound_url:
            raise TypeError(
                "VisualRGBDPerception.__init__ does not accept any vision_server_url parameter; "
                "refusing silent drop of explicit vision endpoint."
            )
    perc = VisualRGBDPerception(**kwargs)
    if hasattr(perc, "set_task_instruction"):
        perc.set_task_instruction(task_instruction)
    elif hasattr(perc, "set_concepts") and concepts is not None:
        perc.set_concepts(concepts)
    return perc


def _construct_vlm_client(model_name: str) -> Any:
    from vlm_client import AstraVLMClient

    sig = inspect.signature(AstraVLMClient.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if model_name:
        if "model" in params:
            kwargs["model"] = model_name
        elif "model_name" in params:
            kwargs["model_name"] = model_name
        else:
            raise TypeError(
                "AstraVLMClient.__init__ does not accept model/model_name; refusing silent drop of explicit model."
            )
    return AstraVLMClient(**kwargs)


def diagnose_episode(record: Dict[str, Any]) -> str:
    if record.get("grading_error"):
        return "grader_error"
    if record.get("error"):
        return "runtime_error"
    if record.get("success"):
        return "success"
    reason = str(record.get("termination_reason", "")).lower()
    if "max_turns" in reason:
        return "max_turns_exhausted"
    if "finish" in reason or "end_after_macro" in reason or "success" in reason:
        return "premature_finish_or_goal_missed"
    if "abort" in reason or "safety" in reason or "support_plane" in reason:
        return "safety_or_calibration_abort"
    return "incomplete"


def _mean(vals: Sequence[float]) -> float:
    return round(float(sum(vals)) / len(vals), 3) if vals else 0.0


def _pct(num: int, den: int) -> float:
    return round(100.0 * float(num) / float(den), 2) if den > 0 else 0.0


def aggregate_records(
    records: Sequence[Dict[str, Any]],
    scheduled_jobs: Optional[Sequence[Tuple[str, str, int]]] = None,
) -> Dict[str, Any]:
    """Aggregate strictly against the scheduled job denominator (unaccounted jobs count as missing)."""
    by_cond: Dict[str, List[Dict[str, Any]]] = {}
    sched_by_cond: Dict[str, List[Tuple[str, int]]] = {}
    if scheduled_jobs:
        for cond, tname, tseed in scheduled_jobs:
            sched_by_cond.setdefault(str(cond), []).append((str(tname), int(tseed)))

    for rec in records:
        by_cond.setdefault(str(rec.get("condition", "default")), []).append(rec)

    all_conds = sorted(set(by_cond.keys()) | set(sched_by_cond.keys()))
    cond_summaries: Dict[str, Any] = {}
    total_missing = 0
    total_grading_errors = 0

    for cond in all_conds:
        recs = by_cond.get(cond, [])
        sched_list = sched_by_cond.get(cond)
        if sched_list is not None:
            rec_map = {(str(r.get("task_name")), int(r.get("trial_seed", 0))): r for r in recs}
            matched_recs: List[Dict[str, Any]] = []
            missing_items: List[Tuple[str, int]] = []
            for tname, tseed in sched_list:
                r = rec_map.get((tname, tseed))
                if r is not None:
                    matched_recs.append(r)
                else:
                    missing_items.append((tname, tseed))
            n_sched = len(sched_list)
            n_missing = len(missing_items)
            active_recs = matched_recs
        else:
            active_recs = recs
            n_sched = len(recs)
            n_missing = 0
            missing_items = []

        total_missing += n_missing
        valid_succ_recs = [
            r
            for r in active_recs
            if (r.get("success") is True)
            and (r.get("grading_ok") is True)
            and (r.get("allow_sim_oracle") is False)
            and not r.get("grading_error")
            and not r.get("error")
        ]
        n_succ = len(valid_succ_recs)
        n_grading_err = sum(
            1
            for r in active_recs
            if bool(r.get("grading_error")) or (r.get("grading_ok") is not True and not r.get("error"))
        )
        total_grading_errors += n_grading_err
        n_err = sum(1 for r in active_recs if r.get("error") or r.get("grading_error") or r.get("grading_ok") is not True)
        wall_all = [
            float(r.get("wall_time_s", 0.0))
            for r in active_recs
            if (r.get("grading_ok") is True) and not r.get("error") and not r.get("grading_error")
        ]
        wall_succ = [float(r.get("wall_time_s", 0.0)) for r in valid_succ_recs]
        turns_all = [
            float(r.get("n_turns", 0))
            for r in active_recs
            if (r.get("grading_ok") is True) and not r.get("error") and not r.get("grading_error")
        ]
        steps_all = [
            float(r.get("n_sim_steps", 0))
            for r in active_recs
            if (r.get("grading_ok") is True) and not r.get("error") and not r.get("grading_error")
        ]

        by_task: Dict[str, List[Dict[str, Any]]] = {}
        for r in active_recs:
            by_task.setdefault(str(r.get("task_name", "unknown")), []).append(r)
        for tname, _ in missing_items:
            by_task.setdefault(tname, [])

        task_table: Dict[str, Any] = {}
        for tname in sorted(by_task.keys()):
            trecs = by_task[tname]
            t_sched = (
                sum(1 for tn, _ in sched_list if tn == tname)
                if sched_list is not None
                else len(trecs)
            )
            tvalid_succ = [
                r
                for r in trecs
                if (r.get("success") is True)
                and (r.get("grading_ok") is True)
                and (r.get("allow_sim_oracle") is False)
                and not r.get("grading_error")
                and not r.get("error")
            ]
            tsucc = len(tvalid_succ)
            twall = [
                float(r.get("wall_time_s", 0.0))
                for r in trecs
                if (r.get("grading_ok") is True) and not r.get("error") and not r.get("grading_error")
            ]
            tswall = [float(r.get("wall_time_s", 0.0)) for r in tvalid_succ]
            task_table[tname] = {
                "n_scheduled": t_sched,
                "n_completed": len(trecs),
                "n_missing": max(0, t_sched - len(trecs)),
                "n_success": tsucc,
                "completion_rate_pct": _pct(tsucc, t_sched),
                "n_timed": len(twall),
                "avg_wall_time_s": _mean(twall),
                "avg_success_time_s": _mean(tswall),
            }

        diag_counts: Dict[str, int] = {}
        for r in active_recs:
            d = str(r.get("diagnosis", diagnose_episode(r)))
            diag_counts[d] = diag_counts.get(d, 0) + 1
        if n_missing > 0:
            diag_counts["missing_unaccounted"] = n_missing

        cond_summaries[cond] = {
            "n_scheduled": n_sched,
            "n_episodes": len(active_recs),
            "n_missing": n_missing,
            "n_success": n_succ,
            "n_errors": n_err,
            "n_grading_errors": n_grading_err,
            "n_timed": len(wall_all),
            "completion_rate_pct": _pct(n_succ, n_sched),
            "avg_wall_time_s": _mean(wall_all),
            "avg_success_time_s": _mean(wall_succ),
            "avg_turns": _mean(turns_all),
            "avg_sim_steps": _mean(steps_all),
            "diagnosis_counts": diag_counts,
            "per_task": task_table,
        }

    return {
        "n_scheduled_total": sum(c["n_scheduled"] for c in cond_summaries.values()),
        "n_completed_total": sum(c["n_episodes"] for c in cond_summaries.values()),
        "n_missing_total": total_missing,
        "n_errors_total": sum(c["n_errors"] for c in cond_summaries.values()),
        "n_grading_errors_total": total_grading_errors,
        "conditions": cond_summaries,
    }


def write_summary_and_report(
    out_dir: Path,
    records: Sequence[Dict[str, Any]],
    run_meta: Dict[str, Any],
    scheduled_jobs: Optional[Sequence[Tuple[str, str, int]]] = None,
    sys_start: Optional[Dict[str, Any]] = None,
    sys_end: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    agg = aggregate_records(records, scheduled_jobs=scheduled_jobs)
    diagnostic_only = bool(run_meta.get("diagnostic_only", False))
    integ = run_meta.get("integrity") or {}
    n_invalid_records = sum(int(v) for v in integ.values()) if isinstance(integ, dict) else 0
    integrity_ok = n_invalid_records == 0
    failed_gpus = [int(g) for g in (run_meta.get("failed_gpus") or [])]
    n_errors_total = int(agg.get("n_errors_total", 0))
    n_grading_errors_total = int(agg.get("n_grading_errors_total", 0))
    complete = int(agg.get("n_missing_total", 0)) == 0 and len(failed_gpus) == 0
    scored_eligible = not diagnostic_only
    benchmark_eligible = bool(
        scored_eligible
        and complete
        and integrity_ok
        and n_errors_total == 0
        and n_grading_errors_total == 0
    )

    schedule_scope = str(run_meta.get("schedule_scope") or "subset")
    meta_out = dict(run_meta)
    meta_out["schedule_scope"] = schedule_scope
    meta_out["diagnostic_only"] = diagnostic_only
    meta_out["scored_eligible"] = scored_eligible
    meta_out["complete"] = complete
    meta_out["integrity_ok"] = integrity_ok
    meta_out["failed_gpus"] = failed_gpus
    meta_out["n_errors_total"] = n_errors_total
    meta_out["n_grading_errors_total"] = n_grading_errors_total
    meta_out["benchmark_eligible"] = benchmark_eligible

    summary = {
        "schedule_scope": schedule_scope,
        "diagnostic_only": diagnostic_only,
        "scored_eligible": scored_eligible,
        "complete": complete,
        "integrity_ok": integrity_ok,
        "failed_gpus": failed_gpus,
        "n_errors_total": n_errors_total,
        "n_grading_errors_total": n_grading_errors_total,
        "benchmark_eligible": benchmark_eligible,
        "meta": meta_out,
        "aggregate": agg,
        "system_start": sys_start or {},
        "system_end": sys_end or {},
    }
    _atomic_write_json(out_dir / "summary.json", summary)

    title_suffix = (
        " [DIAGNOSTIC-ONLY — INELIGIBLE FOR BENCHMARK COMPARISON]"
        if diagnostic_only
        else ""
    )
    lines: List[str] = [
        f"# Skydive-RUA RoboCasa Benchmark Report (Zero Sim-State Oracle){title_suffix}",
        "",
    ]
    if diagnostic_only or not scored_eligible:
        lines.extend(
            [
                "> [!WARNING]",
                "> **DIAGNOSTIC-ONLY (INELIGIBLE FOR BENCHMARK COMPARISON)** — "
                "`diagnostic_only=True`, `scored_eligible=False`, `benchmark_eligible=False` "
                "(`--skip-vision-health-check` used; results cannot be resumed, recomputed, or reported as scored benchmarks).",
                "",
            ]
        )
    lines.extend([
        f"- **Model**: `{meta_out.get('model')}` | **Loop**: `{meta_out.get('loop_mode')}` | "
        f"**Task Population**: `{meta_out.get('task_split')}` | **Schedule Scope**: `{schedule_scope}` | "
        f"**Instance Split**: `{meta_out.get('env_split')}` | **allow_sim_oracle**: `False`",
        f"- **Cameras**: `{meta_out.get('primary_camera')}`, `{meta_out.get('secondary_camera')}`, "
        f"`{meta_out.get('wrist_camera')}` | **Mobile Base**: `{meta_out.get('enable_mobile_base')}` | "
        f"**Run Fingerprint**: `{meta_out.get('run_fingerprint', '')}` | "
        f"**Benchmark Eligible**: `{benchmark_eligible}` | "
        f"**Grading Errors**: `{n_grading_errors_total}` | "
        f"**Failed GPUs**: `{failed_gpus}` | "
        f"**Vision Attestation**: `{(meta_out.get('vision_identity') or {}).get('attestation_level', 'unverified')}`",
        "",
        "## Overall Summary",
        "",
        "| Condition | Scheduled | Completed | Missing | Success | Completion Rate | Avg Time (All, n_timed) | Avg Time (Succ) | Avg Turns |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cond, cs in agg["conditions"].items():
        lines.append(
            f"| `{cond}` | {cs['n_scheduled']} | {cs['n_episodes']} | {cs['n_missing']} | {cs['n_success']} | "
            f"**{cs['completion_rate_pct']:.1f}%** | {cs['avg_wall_time_s']:.2f}s (n={cs['n_timed']}) | "
            f"{cs['avg_success_time_s']:.2f}s | {cs['avg_turns']:.2f} |"
        )
    for cond, cs in agg["conditions"].items():
        lines.extend(
            [
                "",
                f"### Per-Task Breakdown (`{cond}`)",
                "",
                "| Task | Sched | Comp | Success | CR | Avg Time (All, n_timed) | Avg Time (Succ) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for tname, ts in cs["per_task"].items():
            lines.append(
                f"| `{tname}` | {ts['n_scheduled']} | {ts['n_completed']} | {ts['n_success']} | "
                f"{ts['completion_rate_pct']:.1f}% | {ts['avg_wall_time_s']:.2f}s (n={ts['n_timed']}) | "
                f"{ts['avg_success_time_s']:.2f}s |"
            )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Single-Episode & Worker Execution
# ---------------------------------------------------------------------------
async def run_single_episode(
    env: RoboCasaHarnessEnv,
    vlm: Any,
    condition: str,
    task_name: str,
    trial_seed: int,
    vision_server_url: str,
    args: argparse.Namespace,
    out_dir: Path,
    run_fingerprint: str,
    run_id: str = "",
    vision_identity_sha256: str = "",
) -> Dict[str, Any]:
    import prompts
    from harness_loop import run_episode
    from hud_renderer import HUDRecorder
    from vlm_client import select_reasoning_effort

    t0 = time.perf_counter()
    hud: Optional[Any] = None
    eff_loop_mode = resolve_effective_loop_mode(condition, str(args.loop_mode))
    ep_path = episode_json_path(out_dir, condition, task_name, trial_seed)
    claim_lock = _acquire_trial_claim_lock(out_dir, condition, task_name, trial_seed)
    record: Dict[str, Any] = {
        "benchmark": "RoboCasa",
        "diagnostic_only": bool(args.skip_vision_health_check),
        "scored_eligible": not bool(args.skip_vision_health_check),
        "run_fingerprint": str(run_fingerprint),
        "run_id": str(run_id),
        "vision_identity_sha256": str(vision_identity_sha256),
        "condition": str(condition),
        "task_name": str(task_name),
        "trial_seed": int(trial_seed),
        "allow_sim_oracle": False,
        "loop_mode": eff_loop_mode,
        "effective_loop_mode": eff_loop_mode,
        "model": str(args.model),
        "success": False,
        "grading_ok": False,
        "wall_time_s": 0.0,
        "n_turns": 0,
        "n_sim_steps": 0,
        "termination_reason": "",
        "error": None,
        "grading_error": None,
    }

    try:
        # Write-once guard under exclusive per-trial claim lock: NEVER overwrite a committed valid episode!
        if ep_path.is_file():
            try:
                existing_ep = json.loads(ep_path.read_text(encoding="utf-8"))
                k_ex, err_ex = _validate_episode_record(
                    existing_ep,
                    expected_fp=run_fingerprint,
                    expected_run_id=run_id,
                    expected_vision_sha=vision_identity_sha256,
                    require_scored_eligible=not bool(args.skip_vision_health_check),
                )
                if err_ex is None and k_ex == (str(condition), str(task_name), int(trial_seed)):
                    raise FileExistsError(
                        f"Refusing to overwrite already-committed episode record for {condition}/{task_name} seed={trial_seed}."
                    )
            except FileExistsError:
                raise
            except Exception:
                pass
        check_resource_guard_or_abort()
        env.reset(seed=int(trial_seed))
        instruction = str(env.task_instruction or "").strip()
        if not instruction:
            raise ValueError(
                "RoboCasa environment returned empty task_instruction; refusing to synthesize from task ID."
            )
        record["task_instruction"] = instruction
        record["support_plane_valid"] = bool(env.support_plane_valid)
        record["support_plane_confidence"] = float(env.support_plane_confidence)
        record["support_plane_uncertainty_m"] = float(env.support_plane_uncertainty_m)

        # Wrap env in closure-encapsulated sensor/actuator facade so policy NEVER sees check_success/_backend!
        env_facade = _PolicyEnvFacade(env)

        extract_concepts_fn = getattr(prompts, "extract_scene_concepts", None)
        concepts = extract_concepts_fn(instruction) if callable(extract_concepts_fn) else None
        perception = _construct_perception(
            env_facade=env_facade,
            task_instruction=instruction,
            vision_server_url=vision_server_url,
            concepts=concepts,
        )
        cfg = build_robocasa_harness_config(
            condition=condition,
            max_turns=int(args.max_turns),
            max_tokens=int(args.max_tokens),
            verbose=not bool(args.quiet),
            enable_midflight_hotswap=not bool(args.disable_midflight_hotswap),
            loop_mode=eff_loop_mode,
            control_dt_s=float(env.control_dt),
            otg_v_max=float(args.otg_v_max),
            otg_a_max=float(args.otg_a_max),
            otg_j_max=float(args.otg_j_max),
            max_sim_steps=int(env.horizon),
            max_episode_s=float(getattr(args, "max_episode_s", 240.0)),
        )

        if args.record_videos:
            vdir = out_dir / "videos" / str(condition)
            vdir.mkdir(parents=True, exist_ok=True)
            hud = HUDRecorder(
                output_mp4=vdir / f"{task_name}_seed{int(trial_seed)}.mp4",
                fps=20,
            )

        cond_system_prompt = (
            prompts.build_system_prompt(max_phases=cfg.max_phases_per_turn)
            if hasattr(prompts, "build_system_prompt")
            else getattr(prompts, "STATIC_SYSTEM_PROMPT", None)
        )
        cond_tools = (
            prompts.build_tools(max_phases=cfg.max_phases_per_turn)
            if hasattr(prompts, "build_tools")
            else getattr(prompts, "STATIC_TOOLS", None)
        )

        t_exec0 = time.perf_counter()
        revocation_error: Optional[Exception] = None
        try:
            ep_res = await run_episode(
                task_instruction=instruction,
                env=env_facade,
                perception=perception,
                vlm_client=vlm,
                config=cfg,
                system_prompt=cond_system_prompt,
                tools=cond_tools,
                select_effort_fn=select_reasoning_effort,
                hud=hud,
            )
        finally:
            try:
                revoke_policy_facade(env_facade, drain_timeout_s=2.0)
            except Exception as rev_exc:
                revocation_error = rev_exc
        if revocation_error is not None:
            raise revocation_error
        exec_wall_s = time.perf_counter() - t_exec0

        # STRICT EXTERNAL GRADING: evaluate predicate immediately via private env handle & assert zero sim steps!
        steps_before_grade = int(getattr(env, "_sim_steps_total", 0))
        try:
            success = bool(env.check_success())
            steps_after_grade = int(getattr(env, "_sim_steps_total", 0))
            if steps_after_grade != steps_before_grade:
                raise RuntimeError(
                    f"Simulator steps mutated during external grading ({steps_before_grade} -> {steps_after_grade})."
                )
            record["grading_ok"] = True
        except Exception as g_exc:
            success = False
            record["grading_ok"] = False
            record["grading_error"] = sanitize_artifact_text(f"{type(g_exc).__name__}: {g_exc}")

        ep_dict = ep_res.to_dict() if hasattr(ep_res, "to_dict") else dict(ep_res)
        turns_list = ep_dict.get("turns") or []
        record["success"] = success
        record["wall_time_s"] = round(float(exec_wall_s), 3)
        record["total_episode_wall_s"] = round(float(time.perf_counter() - t0), 3)
        record["n_turns"] = int(ep_dict.get("total_turns", ep_dict.get("n_turns", len(turns_list))))
        record["n_sim_steps"] = int(getattr(env, "_sim_steps_total", 0))
        record["termination_reason"] = str(
            ep_dict.get("finish_status", ep_dict.get("termination_reason", ""))
        )
        record["concepts"] = concepts
        record["vlm_cache_hit_pct"] = ep_dict.get("cache_hit_rate_pct")
        record["turns_summary"] = [
            {
                "turn": t.get("turn", t.get("turn_idx")),
                "tool": t.get("tool"),
                "effort": t.get("reasoning_effort", t.get("effort")),
                "phases_planned": t.get("num_phases_planned", t.get("phases_planned")),
                "phases_executed": t.get("completed_phases", t.get("phases_executed")),
                "ttft_ms": t.get("vlm_ttft_ms", t.get("ttft_ms")),
                "vlm_ms": t.get("vlm_wall_ms", t.get("vlm_ms")),
                "perc_ms": t.get("perception_ms"),
                "exec_ms": t.get("exec_wall_ms", t.get("exec_ms")),
                "sim_steps": t.get("sim_steps"),
                "status": t.get("receipt_status", t.get("status")),
                "reason": sanitize_artifact_text(str(t.get("receipt_reason", "")), max_len=120),
            }
            for t in turns_list
        ]
    except FileExistsError:
        # Release lock and propagate write-once conflict without overwriting committed episode!
        try:
            claim_lock.unlink(missing_ok=True)
        except Exception:
            pass
        raise
    except Exception as exc:
        # Persist strictly redacted exception class & sanitized message (ZERO raw tracebacks/paths/URLs!)
        record["error"] = sanitize_artifact_text(f"{type(exc).__name__}: {exc}")
        record["wall_time_s"] = round(float(time.perf_counter() - t0), 3)
    finally:
        if hud is not None and hasattr(hud, "close"):
            try:
                hud.close()
            except Exception:
                pass

    try:
        record["diagnosis"] = diagnose_episode(record)
        _atomic_write_json(ep_path, record)
    finally:
        try:
            claim_lock.unlink(missing_ok=True)
        except Exception:
            pass
    print(
        f"[eval_robocasa] {condition} | {task_name} seed={trial_seed} | "
        f"succ={record['success']} | time={record['wall_time_s']:.2f}s | "
        f"turns={record['n_turns']} | diag={record['diagnosis']}",
        flush=True,
    )
    return record


async def _run_worker_jobs(
    args: argparse.Namespace,
    jobs: Sequence[Tuple[str, str, int]],
    vision_server_url: str,
    egl_device_id: int,
    out_dir: Path,
    run_fingerprint: str,
    run_id: str = "",
    vision_identity_sha256: str = "",
) -> List[Dict[str, Any]]:
    vlm = _construct_vlm_client(args.model)
    obj_regs = tuple(s.strip() for s in str(args.obj_registries).split(",") if s.strip())
    env_split = None if str(args.env_split).strip().lower() == "none" else str(args.env_split).strip()
    gen_tex = (
        None
        if str(args.generative_textures).strip().lower() in ("none", "", "false")
        else str(args.generative_textures).strip()
    )

    records: List[Dict[str, Any]] = []
    cached_env: Optional[RoboCasaHarnessEnv] = None
    cached_task: Optional[str] = None

    try:
        for cond, task_name, trial_seed in jobs:
            if cached_task != task_name or cached_env is None:
                if cached_env is not None:
                    cached_env.close()
                    cached_env = None
                cached_env = RoboCasaHarnessEnv(
                    env_name=task_name,
                    robots=str(args.robots),
                    split=env_split,
                    seed=int(trial_seed),
                    obj_registries=obj_regs,
                    generative_textures=gen_tex,
                    primary_camera=str(args.primary_camera),
                    secondary_camera=str(args.secondary_camera),
                    wrist_camera=str(args.wrist_camera),
                    allow_sim_oracle=False,
                    enable_mobile_base=bool(
                        getattr(args, "enable_mobile_base", False)
                        and not getattr(args, "disable_mobile_base", False)
                    ),
                    render_gpu_device_id=int(egl_device_id),
                )
                cached_task = task_name

            rec = await run_single_episode(
                env=cached_env,
                vlm=vlm,
                condition=cond,
                task_name=task_name,
                trial_seed=int(trial_seed),
                vision_server_url=vision_server_url,
                args=args,
                out_dir=out_dir,
                run_fingerprint=run_fingerprint,
                run_id=run_id,
                vision_identity_sha256=vision_identity_sha256,
            )
            records.append(rec)
    finally:
        if cached_env is not None:
            cached_env.close()

    return records


def _validate_episode_record(
    rec: Any,
    expected_fp: Optional[str] = None,
    expected_run_id: Optional[str] = None,
    expected_vision_sha: Optional[str] = None,
    sched_set: Optional[set[Tuple[str, str, int]]] = None,
    require_scored_eligible: bool = False,
) -> Tuple[Optional[Tuple[str, str, int]], Optional[str]]:
    """Unified strict episode validator used across write/resume/recompute/reconciliation."""
    if not isinstance(rec, dict):
        return None, "unreadable"
    if not isinstance(rec.get("condition"), str) or not isinstance(rec.get("task_name"), str):
        return None, "schema_invalid"
    raw_seed = rec.get("trial_seed")
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        return None, "schema_invalid"
    key = (rec["condition"], rec["task_name"], raw_seed)
    if sched_set is not None and key not in sched_set:
        return None, "out_of_schedule"
    if rec.get("allow_sim_oracle") is not False:
        return None, "schema_invalid"
    if not isinstance(rec.get("success"), bool):
        return None, "schema_invalid"
    if not isinstance(rec.get("grading_ok"), bool):
        return None, "schema_invalid"
    if rec.get("success") is True and rec.get("grading_ok") is not True:
        return None, "schema_invalid"
    if require_scored_eligible:
        if rec.get("diagnostic_only") is not False or rec.get("scored_eligible") is not True:
            return None, "schema_invalid"
        vsha = rec.get("vision_identity_sha256")
        if not isinstance(vsha, str) or not _SHA256_HEX_RE.fullmatch(vsha.strip()):
            return None, "schema_invalid"
    if expected_fp and rec.get("run_fingerprint") != expected_fp:
        return None, "fingerprint_mismatch"
    if expected_run_id and rec.get("run_id") != expected_run_id:
        return None, "run_id_mismatch"
    if expected_vision_sha and rec.get("vision_identity_sha256") != expected_vision_sha:
        return None, "vision_identity_mismatch"
    return key, None


def _load_matching_records(
    out_dir: Path,
    scheduled_jobs: Optional[Sequence[Tuple[str, str, int]]] = None,
    run_fingerprint: Optional[str] = None,
    run_id: Optional[str] = None,
    vision_identity_sha256: Optional[str] = None,
    require_scored_eligible: bool = False,
    return_integrity: bool = False,
    return_digests: bool = False,
) -> Any:
    """Load strictly matching canonical-path episode records, tracking all integrity failures & full scheduled digests (incl. None)."""
    recs: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, str, int]] = set()
    episode_digests: Dict[str, Optional[str]] = {}
    if scheduled_jobs is not None:
        for c, t, s in scheduled_jobs:
            episode_digests[_episode_key_str(str(c), str(t), int(s))] = None
    integrity: Dict[str, int] = {
        "unreadable": 0,
        "schema_invalid": 0,
        "fingerprint_mismatch": 0,
        "run_id_mismatch": 0,
        "vision_identity_mismatch": 0,
        "duplicate_keys": 0,
        "unexpected_files": 0,
    }

    ep_root = out_dir / "episodes"
    sched_set = (
        {(str(c), str(t), int(s)) for c, t, s in scheduled_jobs}
        if scheduled_jobs is not None
        else None
    )
    if ep_root.is_dir():
        for jf in sorted(ep_root.rglob("*")):
            if not jf.is_file():
                continue
            if jf.suffix.lower() != ".json":
                integrity["unexpected_files"] += 1
                continue
            try:
                raw_bytes = jf.read_bytes()
                rec = json.loads(raw_bytes.decode("utf-8"))
            except Exception:
                integrity["unreadable"] += 1
                continue
            key, err_code = _validate_episode_record(
                rec,
                expected_fp=run_fingerprint,
                expected_run_id=run_id,
                expected_vision_sha=vision_identity_sha256,
                sched_set=sched_set,
                require_scored_eligible=require_scored_eligible,
            )
            if err_code == "out_of_schedule":
                integrity["unexpected_files"] += 1
                continue
            if err_code is not None or key is None:
                integrity[err_code or "schema_invalid"] += 1
                continue
            canonical_path = episode_json_path(out_dir, key[0], key[1], key[2]).resolve()
            if jf.resolve() != canonical_path:
                integrity["duplicate_keys" if key in seen_keys else "schema_invalid"] += 1
                continue
            if key in seen_keys:
                integrity["duplicate_keys"] += 1
                continue
            seen_keys.add(key)
            episode_digests[_episode_key_str(key[0], key[1], key[2])] = hashlib.sha256(raw_bytes).hexdigest()
            recs.append(rec)

    if return_integrity and return_digests:
        return recs, integrity, episode_digests
    if return_integrity:
        return recs, integrity
    if return_digests:
        return recs, episode_digests
    return recs


def _resolve_conditions(args: argparse.Namespace) -> List[str]:
    if args.mode == "ablation":
        conds = (
            ["A0_single_move_legacy", "A1_multimove_4phase", "A2_skydive_rua_full"]
            if str(args.ablation).strip().lower() == "all"
            else [c.strip() for c in str(args.ablation).split(",") if c.strip()]
        )
    else:
        conds = [str(args.condition).strip()]
    if not conds or any(not c for c in conds):
        raise ValueError("Empty RoboCasa evaluation condition list.")
    if len(conds) != len(set(conds)):
        raise ValueError(f"Duplicate RoboCasa evaluation conditions: {conds!r}.")
    for c in conds:
        if c not in _KNOWN_CONDITIONS:
            raise ValueError(
                f"Unknown RoboCasa evaluation condition {c!r}; "
                f"expected one of {sorted(_KNOWN_CONDITIONS)}."
            )
    return conds


def run_all(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    coord_lock: Optional[Tuple[Path, int]] = None
    if not args.worker_job_file:
        coord_lock = _acquire_coordinator_lock(out_dir)
    try:
        return _run_all_locked(args, out_dir)
    finally:
        _release_coordinator_lock(coord_lock)


def _run_all_locked(args: argparse.Namespace, out_dir: Path) -> Tuple[Dict[str, Any], int]:
    if getattr(args, "resume", False):
        raise RuntimeError(
            "Scored --resume is disabled for strict single-pass grading integrity; use a fresh output directory."
        )
    gpu_ids = parse_gpu_list(args.gpus)
    profile_name = _resolve_model_profile_name(args.model)
    conds = _resolve_conditions(args)

    manifest_path = out_dir / "run_manifest.json"
    existing_manifest: Optional[Dict[str, Any]] = None
    if manifest_path.is_file():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = None

    if args.recompute_report:
        if not manifest_path.is_file() or not isinstance(existing_manifest, dict):
            raise FileNotFoundError(
                f"Cannot --recompute-report without a valid run_manifest.json at {manifest_path.name}."
            )
        if existing_manifest.get("diagnostic_only") is not False or existing_manifest.get("scored_eligible") is not True:
            raise ValueError(
                "Refusing scored --recompute-report on diagnostic-only or unattested run_manifest.json."
            )
        man_fp = str(existing_manifest.get("run_fingerprint", "")).strip()
        man_run_id = str(existing_manifest.get("run_id", "")).strip()
        man_jobs_raw = existing_manifest.get("scheduled_jobs")
        if not man_fp or not man_run_id or not isinstance(man_jobs_raw, list) or not man_jobs_raw:
            raise ValueError("Corrupt or incomplete run_manifest.json; refusing --recompute-report.")
        scheduled_jobs = [
            (str(j["condition"]), str(j["task_name"]), int(j["trial_seed"])) for j in man_jobs_raw
        ]
        if len(scheduled_jobs) != len(set(scheduled_jobs)):
            raise ValueError("Duplicate scheduled_jobs in run_manifest.json; refusing --recompute-report.")
        man_meta = dict(existing_manifest.get("run_meta") or {})
        man_vision_sha = str(
            existing_manifest.get("vision_identity_sha256") or man_meta.get("vision_identity_sha256") or ""
        ).strip().lower()
        if not _SHA256_HEX_RE.fullmatch(man_vision_sha):
            raise ValueError(
                "Missing or invalid 64-hex vision_identity_sha256 in run_manifest.json; refusing --recompute-report."
            )
        man_meta.setdefault("benchmark", "RoboCasa")
        man_meta["diagnostic_only"] = False
        man_meta["scored_eligible"] = True
        man_meta["run_fingerprint"] = man_fp
        man_meta["run_id"] = man_run_id
        man_meta["vision_identity_sha256"] = man_vision_sha
        man_meta["scheduled_tasks"] = sorted({t for _, t, _ in scheduled_jobs})
        man_meta["scheduled_count"] = len(scheduled_jobs)
        man_sha = compute_manifest_sha256(existing_manifest)
        recs, integ, ep_digests = _load_matching_records(
            out_dir,
            scheduled_jobs=scheduled_jobs,
            run_fingerprint=man_fp,
            run_id=man_run_id,
            vision_identity_sha256=man_vision_sha,
            require_scored_eligible=True,
            return_integrity=True,
            return_digests=True,
        )
        fin = load_verified_run_finalization(
            out_dir,
            expected_fp=man_fp,
            expected_run_id=man_run_id,
            expected_vision_sha=man_vision_sha,
            expected_manifest_sha=man_sha,
            actual_episode_digests=ep_digests,
        )
        fin_failed_gpus = [int(g) for g in (fin.get("failed_gpus") or [])]
        # Verify recomputed metrics, integrity & benchmark_eligible in memory BEFORE writing summary/report (#574 B1)!
        agg_re = aggregate_records(recs, scheduled_jobs=scheduled_jobs)
        _verify_recomputed_matches_finalization(
            fin, agg_re, integ, fin_failed_gpus, diagnostic_only=False
        )
        man_meta["failed_gpus"] = fin_failed_gpus
        man_meta["attempts"] = list(fin.get("attempts") or [])
        man_meta["integrity"] = integ
        summary = write_summary_and_report(
            out_dir,
            recs,
            run_meta=man_meta,
            scheduled_jobs=scheduled_jobs,
            sys_start=fin.get("sys_start") or sample_system_resources(gpu_ids),
            sys_end=fin.get("sys_end") or sample_system_resources(gpu_ids),
        )
        bad_integ = sum(integ.values()) > 0
        n_err_re = int(agg_re.get("n_errors_total", 0))
        n_grading_err = int(agg_re.get("n_grading_errors_total", 0))
        rc = (
            0
            if (
                agg_re["n_missing_total"] == 0
                and not fin_failed_gpus
                and n_err_re == 0
                and n_grading_err == 0
                and not bad_integ
            )
            else 1
        )
        return summary, rc

    diagnostic_only = bool(args.skip_vision_health_check)
    if diagnostic_only:
        if args.resume:
            raise ValueError(
                "--resume is forbidden with --skip-vision-health-check (diagnostic-only unattested mode)."
            )
        if str(args.mode).strip().lower() != "smoke":
            raise ValueError(
                "--skip-vision-health-check is strictly restricted to diagnostic --mode smoke; "
                "scored benchmark/ablation runs require attested vision /health."
            )

    episodes = resolve_task_episodes(
        mode=str(args.mode),
        tasks_spec=str(args.tasks),
        task_split=str(args.task_split),
        trials=int(args.trials),
        seed_base=int(args.seed_base),
    )
    schedule_scope = classify_schedule_scope(
        mode=str(args.mode),
        tasks_spec=str(args.tasks),
        task_split=str(args.task_split),
        selected_tasks=sorted({t for t, _ in episodes}),
    )
    scheduled_jobs: List[Tuple[str, str, int]] = [
        (cond, tname, tseed) for cond in conds for (tname, tseed) in episodes
    ]

    effective_loop_modes = {c: resolve_effective_loop_mode(c, str(args.loop_mode)) for c in conds}

    # Probe live vision /health identity (strict 64-hex digests + repo vision_server.py SHA-256 check) (#524/#536 B2)
    exp_weights_sha = str(getattr(args, "expected_vision_weights_sha256", "") or "").strip().lower()
    if exp_weights_sha and not _SHA256_HEX_RE.fullmatch(exp_weights_sha):
        raise ValueError(
            f"--expected-vision-weights-sha256 must be a 64-char hex SHA-256 digest, got {exp_weights_sha!r}."
        )
    vision_identity: Dict[str, Any] = {
        "status": "skipped",
        "attestation_level": "unverified_diagnostic_only",
        "identity_sha256": "unattested_diagnostic_only",
    }
    if args.worker_job_file:
        job_data = json.loads(Path(args.worker_job_file).read_text(encoding="utf-8"))
        gpu_slot = int(job_data["vision_gpu_slot"])
        worker_vision_url = resolve_vision_endpoint_for_slot(
            gpu_slot=gpu_slot,
            base_port=int(args.vision_base_port),
            override_url=str(args.vision_server_url),
        )
        if not diagnostic_only:
            v_ok, v_ident = probe_vision_health_identity(
                worker_vision_url,
                expected_weights_sha256=exp_weights_sha or None,
            )
            if not v_ok:
                raise RuntimeError(
                    f"Worker vision server identity verification failed on slot {gpu_slot} ({v_ident.get('status')})."
                )
            vision_identity = v_ident
    elif not diagnostic_only:
        urls_to_check = sorted(
            {
                resolve_vision_endpoint_for_slot(g, int(args.vision_base_port), str(args.vision_server_url))
                for g in gpu_ids
            }
        )
        probed_idents: List[Dict[str, Any]] = []
        dead_count = 0
        for u in urls_to_check:
            v_ok, v_ident = probe_vision_health_identity(
                u,
                expected_weights_sha256=exp_weights_sha or None,
            )
            if not v_ok:
                dead_count += 1
            else:
                probed_idents.append(v_ident)
        if dead_count > 0:
            raise RuntimeError(
                f"Vision server identity verification failed for {dead_count}/{len(urls_to_check)} slot(s). "
                "Start a SAM 3 vision fleet whose /health emits valid 64-hex weights_sha256/config_sha256/server_code_sha256 matching src/vision_server.py."
            )
        uniq_shas = {str(x.get("identity_sha256", "")) for x in probed_idents}
        if len(uniq_shas) != 1 or "" in uniq_shas:
            raise RuntimeError(
                f"Heterogeneous or invalid vision /health identity_sha256 across GPU slots ({len(uniq_shas)} distinct)."
            )
        vision_identity = probed_idents[0]
    vision_identity_sha256 = str(vision_identity.get("identity_sha256", "unattested_diagnostic_only"))

    run_meta: Dict[str, Any] = {
        "benchmark": "RoboCasa",
        "mode": str(args.mode),
        "diagnostic_only": diagnostic_only,
        "scored_eligible": not diagnostic_only,
        "conditions": list(conds),
        "effective_loop_modes": effective_loop_modes,
        "scheduled_jobs": [[c, t, int(s)] for c, t, s in scheduled_jobs],
        "loop_mode": (
            next(iter(effective_loop_modes.values()))
            if len(set(effective_loop_modes.values())) == 1
            else "mixed"
        ),
        "perception_mode": "visual_rgbd",
        "allow_sim_oracle": False,
        "model": str(args.model),
        "model_profile": profile_name,
        "robots": str(args.robots),
        "env_split": str(args.env_split),
        "task_split": str(args.task_split),
        "schedule_scope": schedule_scope,
        "seed_base": int(args.seed_base),
        "obj_registries": str(args.obj_registries),
        "generative_textures": str(args.generative_textures),
        "primary_camera": str(args.primary_camera),
        "secondary_camera": str(args.secondary_camera),
        "wrist_camera": str(args.wrist_camera),
        "enable_mobile_base": bool(
            getattr(args, "enable_mobile_base", False)
            and not getattr(args, "disable_mobile_base", False)
        ),
        "disable_midflight_hotswap": bool(args.disable_midflight_hotswap),
        "gpus": gpu_ids,
        "max_turns": int(args.max_turns),
        "max_tokens": int(args.max_tokens),
        "max_episode_s": float(getattr(args, "max_episode_s", 240.0)),
        "otg_v_max": float(args.otg_v_max),
        "otg_a_max": float(args.otg_a_max),
        "otg_j_max": float(args.otg_j_max),
        "record_videos": bool(args.record_videos),
        "expected_vision_weights_sha256": exp_weights_sha,
        "vision_identity_sha256": vision_identity_sha256,
        "vision_identity": vision_identity,
    }
    run_fp = compute_run_fingerprint(run_meta)
    run_meta["run_fingerprint"] = run_fp
    run_meta["scheduled_tasks"] = sorted({t for _, t, _ in scheduled_jobs})
    run_meta["scheduled_count"] = len(scheduled_jobs)
    sys_start = sample_system_resources(gpu_ids)

    # Worker subprocess mode: independently verifies local run_fingerprint & vision_identity_sha256!
    if args.worker_job_file:
        manifest_fp = str(job_data.get("run_fingerprint", ""))
        manifest_vsha = str(job_data.get("vision_identity_sha256", ""))
        if not manifest_fp or run_fp != manifest_fp:
            raise RuntimeError(
                f"Worker local run_fingerprint ({run_fp}) does not match parent job manifest ({manifest_fp}); "
                "refusing mismatched code/config/vision execution."
            )
        if manifest_vsha and vision_identity_sha256 != manifest_vsha:
            raise RuntimeError(
                f"Worker vision_identity_sha256 ({vision_identity_sha256[:12]}) != manifest ({manifest_vsha[:12]})."
            )
        worker_run_id = str(job_data.get("run_id", ""))
        jobs = [(j["condition"], j["task_name"], int(j["trial_seed"])) for j in job_data["jobs"]]
        egl_dev = int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"))
        recs = asyncio.run(
            _run_worker_jobs(
                args,
                jobs,
                worker_vision_url,
                egl_device_id=egl_dev,
                out_dir=out_dir,
                run_fingerprint=run_fp,
                run_id=worker_run_id,
                vision_identity_sha256=vision_identity_sha256,
            )
        )
        return {"n_completed_in_worker": len(recs)}, 0

    # Strict single-pass clean output directory enforcement (#588): NEVER pool or overwrite prior runs!
    ep_root_existing = out_dir / "episodes"
    if (
        manifest_path.exists()
        or (out_dir / "run_finalization.json").exists()
        or (ep_root_existing.is_dir() and any(p.is_file() for p in ep_root_existing.rglob("*")))
    ):
        raise FileExistsError(
            f"Output directory '{out_dir.name}' already contains prior run artifacts "
            "(run_manifest.json, run_finalization.json, or episodes/); use a fresh output directory."
        )
    run_id = hashlib.sha256(f"{run_fp}:{time.time_ns()}:{os.getpid()}".encode("utf-8")).hexdigest()[:16]
    run_meta["run_id"] = run_id
    manifest_payload = {
        "run_id": run_id,
        "run_fingerprint": run_fp,
        "diagnostic_only": diagnostic_only,
        "scored_eligible": not diagnostic_only,
        "vision_identity_sha256": vision_identity_sha256,
        "conditions": list(conds),
        "scheduled_count": len(scheduled_jobs),
        "scheduled_jobs": [
            {"condition": c, "task_name": t, "trial_seed": int(s)} for c, t, s in scheduled_jobs
        ],
        "run_meta": {k: v for k, v in run_meta.items() if k != "scheduled_jobs"},
    }
    manifest_sha = compute_manifest_sha256(manifest_payload)
    _atomic_write_json(manifest_path, manifest_payload)

    pending_jobs: List[Tuple[str, str, int]] = list(scheduled_jobs)

    use_mesa = os.environ.get("LIBGL_ALWAYS_SOFTWARE", "0") == "1" or bool(
        os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").strip()
    )
    n_workers = int(args.workers) if int(args.workers) > 0 else len(gpu_ids)
    n_workers = max(1, min(n_workers, len(gpu_ids), max(1, len(pending_jobs))))
    failed_gpus: List[int] = []

    if n_workers == 1 or len(pending_jobs) <= 1:
        if pending_jobs:
            g0 = gpu_ids[0]
            if use_mesa:
                os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
                egl_dev = 0
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(g0)
                os.environ["MUJOCO_EGL_DEVICE_ID"] = str(g0)
                egl_dev = g0
            vurl = resolve_vision_endpoint_for_slot(g0, int(args.vision_base_port), str(args.vision_server_url))
            try:
                asyncio.run(
                    _run_worker_jobs(
                        args,
                        pending_jobs,
                        vurl,
                        egl_device_id=egl_dev,
                        out_dir=out_dir,
                        run_fingerprint=run_fp,
                        run_id=run_id,
                        vision_identity_sha256=vision_identity_sha256,
                    )
                )
            except BaseException:
                # Commit crash-safe failed run_finalization.json so subsequent --resume cannot erase the crash (#566 B1)!
                c_recs, c_integ, c_digests = _load_matching_records(
                    out_dir,
                    scheduled_jobs=scheduled_jobs,
                    run_fingerprint=run_fp,
                    run_id=run_id,
                    vision_identity_sha256=vision_identity_sha256,
                    require_scored_eligible=not diagnostic_only,
                    return_integrity=True,
                    return_digests=True,
                )
                c_agg = aggregate_records(c_recs, scheduled_jobs=scheduled_jobs)
                write_run_finalization(
                    out_dir,
                    run_id=run_id,
                    run_fingerprint=run_fp,
                    manifest_sha256=manifest_sha,
                    vision_identity_sha256=vision_identity_sha256,
                    diagnostic_only=diagnostic_only,
                    failed_gpus=[int(g0)],
                    attempts=[
                        {
                            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "n_new_jobs": len(pending_jobs),
                            "failed_gpus": [int(g0)],
                        }
                    ],
                    n_scheduled=len(scheduled_jobs),
                    n_errors=int(c_agg.get("n_errors_total", 0)),
                    n_grading_errors=int(c_agg.get("n_grading_errors_total", 0)),
                    n_missing=int(c_agg.get("n_missing_total", 0)),
                    integrity=c_integ,
                    episode_digests=c_digests,
                    sys_start=sys_start,
                    sys_end=sample_system_resources(gpu_ids),
                )
                raise
    else:
        task_buckets: Dict[str, List[Tuple[str, str, int]]] = {}
        for item in pending_jobs:
            task_buckets.setdefault(item[1], []).append(item)
        ordered_jobs: List[Tuple[str, str, int]] = []
        for tname in sorted(task_buckets.keys()):
            ordered_jobs.extend(task_buckets[tname])

        shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
        for i, (cond, tname, tseed) in enumerate(ordered_jobs):
            shards[i % n_workers].append(
                {"condition": cond, "task_name": tname, "trial_seed": int(tseed)}
            )

        procs: List[Tuple[int, subprocess.Popen, Path, Path, Any]] = []
        job_dir = out_dir / "_worker_jobs"
        job_dir.mkdir(parents=True, exist_ok=True)
        worker_py = shlex.split(os.environ.get("ROBOCASA_PYTHON", "").strip()) or [sys.executable]

        for w_idx in range(n_workers):
            if not shards[w_idx]:
                continue
            gpu_slot = gpu_ids[w_idx]
            jf = job_dir / f"worker_slot{gpu_slot}.json"
            # Store ONLY logical vision_gpu_slot, run_fingerprint & run_id (NO raw URLs in manifest JSON!)
            _atomic_write_json(
                jf,
                {
                    "vision_gpu_slot": int(gpu_slot),
                    "run_fingerprint": run_fp,
                    "run_id": run_id,
                    "vision_identity_sha256": vision_identity_sha256,
                    "jobs": shards[w_idx],
                },
            )
            cmd = [
                *worker_py,
                "-u",
                str(Path(__file__).resolve()),
                "--worker-job-file",
                str(jf),
                "--output-dir",
                str(out_dir),
                "--mode",
                str(args.mode),
                "--condition",
                str(args.condition),
                "--ablation",
                str(args.ablation),
                "--model",
                str(args.model),
                "--loop-mode",
                str(args.loop_mode),
                "--robots",
                str(args.robots),
                "--env-split",
                str(args.env_split),
                "--task-split",
                str(args.task_split),
                "--tasks",
                str(args.tasks),
                "--trials",
                str(args.trials),
                "--seed-base",
                str(args.seed_base),
                "--obj-registries",
                str(args.obj_registries),
                "--generative-textures",
                str(args.generative_textures),
                "--primary-camera",
                str(args.primary_camera),
                "--secondary-camera",
                str(args.secondary_camera),
                "--wrist-camera",
                str(args.wrist_camera),
                "--vision-base-port",
                str(args.vision_base_port),
                "--max-turns",
                str(args.max_turns),
                "--max-tokens",
                str(args.max_tokens),
                "--max-episode-s",
                str(getattr(args, "max_episode_s", 240.0)),
                "--otg-v-max",
                str(args.otg_v_max),
                "--otg-a-max",
                str(args.otg_a_max),
                "--otg-j-max",
                str(args.otg_j_max),
            ]
            if args.skip_vision_health_check:
                cmd.append("--skip-vision-health-check")
            if exp_weights_sha:
                cmd.extend(["--expected-vision-weights-sha256", exp_weights_sha])
            if getattr(args, "enable_mobile_base", False) and not args.disable_mobile_base:
                cmd.append("--enable-mobile-base")
            if args.disable_mobile_base:
                cmd.append("--disable-mobile-base")
            if args.disable_midflight_hotswap:
                cmd.append("--disable-midflight-hotswap")
            if args.record_videos:
                cmd.append("--record-videos")
            if args.quiet:
                cmd.append("--quiet")

            w_env = os.environ.copy()
            # Forward explicit --vision-server-url via private process env (never persisted in manifests/logs!)
            if str(args.vision_server_url).strip():
                w_env["SKYDIVE_VISION_URL"] = str(args.vision_server_url).strip()
            if use_mesa:
                w_env["CUDA_VISIBLE_DEVICES"] = "0"
                w_env["MUJOCO_EGL_DEVICE_ID"] = "0"
            else:
                w_env["CUDA_VISIBLE_DEVICES"] = str(gpu_slot)
                w_env["MUJOCO_EGL_DEVICE_ID"] = str(gpu_slot)

            log_path = job_dir / f"worker_slot{gpu_slot}.log"
            raw_log_path = job_dir / f".worker_slot{gpu_slot}.raw.tmp"
            raw_fh = open(raw_log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd, env=w_env, stdout=raw_fh, stderr=subprocess.STDOUT, text=True
            )
            procs.append((gpu_slot, proc, log_path, raw_log_path, raw_fh))

        for gpu_slot, proc, log_path, raw_log_path, raw_fh in procs:
            proc.wait()
            raw_fh.close()
            try:
                out_txt = raw_log_path.read_text(encoding="utf-8", errors="replace")
            finally:
                try:
                    raw_log_path.unlink(missing_ok=True)
                except Exception:
                    pass
            sanitized_lines = [sanitize_artifact_text(ln, max_len=400) for ln in out_txt.splitlines()]
            log_path.write_text("\n".join(sanitized_lines) + "\n", encoding="utf-8")
            if proc.returncode != 0:
                failed_gpus.append(gpu_slot)

    if failed_gpus:
        print(f"[eval_robocasa] WARNING: worker exit non-zero on slots {failed_gpus}", flush=True)

    sys_end = sample_system_resources(gpu_ids)
    matched_recs, integ, ep_digests = _load_matching_records(
        out_dir,
        scheduled_jobs=scheduled_jobs,
        run_fingerprint=run_fp,
        run_id=run_id,
        vision_identity_sha256=vision_identity_sha256,
        require_scored_eligible=not diagnostic_only,
        return_integrity=True,
        return_digests=True,
    )

    attempts_hist = [
        {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_new_jobs": len(pending_jobs),
            "failed_gpus": [int(g) for g in failed_gpus],
        }
    ]
    pre_agg = aggregate_records(matched_recs, scheduled_jobs=scheduled_jobs)
    missing_total = int(pre_agg["n_missing_total"])
    n_err_total = int(pre_agg.get("n_errors_total", 0))
    n_grading_err = int(pre_agg.get("n_grading_errors_total", 0))
    eff_failed_gpus = sorted(set(failed_gpus))

    write_run_finalization(
        out_dir,
        run_id=run_id,
        run_fingerprint=run_fp,
        manifest_sha256=manifest_sha,
        vision_identity_sha256=vision_identity_sha256,
        diagnostic_only=diagnostic_only,
        failed_gpus=eff_failed_gpus,
        attempts=attempts_hist,
        n_scheduled=len(scheduled_jobs),
        n_errors=n_err_total,
        n_grading_errors=n_grading_err,
        n_missing=missing_total,
        integrity=integ,
        episode_digests=ep_digests,
        sys_start=sys_start,
        sys_end=sys_end,
    )
    run_meta["failed_gpus"] = eff_failed_gpus
    run_meta["attempts"] = attempts_hist
    run_meta["integrity"] = integ
    summary = write_summary_and_report(
        out_dir,
        matched_recs,
        run_meta=run_meta,
        scheduled_jobs=scheduled_jobs,
        sys_start=sys_start,
        sys_end=sys_end,
    )
    bad_integ = sum(integ.values()) > 0
    print(
        f"[eval_robocasa] Wrote summary, report & run_finalization.json "
        f"(completed={len(matched_recs)}/{len(scheduled_jobs)}, missing={missing_total}, "
        f"errors={n_err_total}, grading_errors={n_grading_err}, failed_gpus={eff_failed_gpus}, integrity={integ}).",
        flush=True,
    )
    exit_code = (
        0
        if (
            missing_total == 0
            and not eff_failed_gpus
            and n_err_total == 0
            and n_grading_err == 0
            and not bad_integ
        )
        else 1
    )
    return summary, exit_code


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Skydive-RUA Zero-Oracle RoboCasa Benchmark Evaluator")
    p.add_argument("--mode", default="benchmark", choices=["smoke", "benchmark", "ablation"])
    p.add_argument("--condition", default="B1_skydive_v4_streaming")
    p.add_argument("--ablation", default="all")
    p.add_argument("--loop-mode", default="streaming_v4", choices=["streaming_v4", "async_3clock"])
    p.add_argument("--perception-mode", default="visual_rgbd", choices=["visual_rgbd"])
    p.add_argument("--model", default="openai/gpt-6.2-astra")
    p.add_argument("--robots", default="PandaOmron")
    p.add_argument("--env-split", default="pretrain", choices=["pretrain", "target", "all", "none"])
    p.add_argument(
        "--task-split",
        default="atomic_target",
        choices=["atomic_target", "atomic", "composite", "all", "custom"],
    )
    p.add_argument("--tasks", default="auto", help="Comma-separated RoboCasa task names or 'auto'")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--obj-registries", default="objaverse,lightwheel")
    p.add_argument("--generative-textures", default="none")
    p.add_argument("--primary-camera", default=DEFAULT_PRIMARY_CAMERA)
    p.add_argument("--secondary-camera", default=DEFAULT_SECONDARY_CAMERA)
    p.add_argument("--wrist-camera", default=DEFAULT_WRIST_CAMERA)
    p.add_argument("--enable-mobile-base", action="store_true")
    p.add_argument("--disable-mobile-base", action="store_true")
    p.add_argument("--gpus", default="0")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--vision-base-port", type=int, default=18900)
    p.add_argument("--vision-server-url", default="")
    p.add_argument("--expected-vision-weights-sha256", default="")
    p.add_argument("--skip-vision-health-check", action="store_true")
    p.add_argument("--output-dir", default="outputs/robocasa/run")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--recompute-report", action="store_true")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=950)
    p.add_argument("--max-episode-s", type=float, default=240.0)
    p.add_argument("--otg-v-max", type=float, default=0.28)
    p.add_argument("--otg-a-max", type=float, default=2.00)
    p.add_argument("--otg-j-max", type=float, default=30.0)
    p.add_argument("--disable-midflight-hotswap", action="store_true")
    p.add_argument("--record-videos", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--worker-job-file", default="")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _, rc = run_all(args)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())


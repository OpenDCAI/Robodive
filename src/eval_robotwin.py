"""Skydive-RUA Unified RoboTwin 2.0 Benchmark Runner (Real2Real · Zero Sim Oracle).

Runs the unified Skydive-RUA policy core (`VisualRGBDPerception`, `AstraVLMClient`,
`harness_loop.run_episode` / `run_episode_async_3clock`, `SmoothHotSwapOTG`, `HUDRecorder`)
on official RoboTwin 2.0 tasks across 1..8 A800 GPUs.

Key Guarantees:
- Strict `allow_sim_oracle=False` on `RoboTwinHarnessEnv`: policy sees ONLY calibrated
  head + active-wrist RGB-D cameras, robot joint/gripper encoders, and pure URDF kinematics.
- Strict external post-episode evaluation: `run_episode()` NEVER reads `env.check_success()`.
  Immediately after `run_episode()` returns, this runner grades the frozen policy-terminal
  state via official `env.evaluate_task_outcome()` (`task.check_success()`), with zero
  post-policy motion.
- Main-thread SAPIEN Vulkan execution via `_PolicyEnvFacade` running `asyncio.run(...)`
  directly on the main thread (rejecting non-main-thread actuation and revoking the facade
  synchronously upon policy return before external grading).
- Multi-GPU parallel worker pool mapped 1:1 to warm per-GPU SAM 3 vision servers
  (`--vision-base-port 18900`), crash-safe atomic per-episode JSON saving, single-pass
  fresh-dir integrity, `--recompute-report`, and strict RAM / `/dev/shm` (< 85%) safety guard.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness_loop import EpisodeResult, HarnessConfig, run_episode
from hud_renderer import HUDRecorder
from robotwin_env import (
    RoboTwinHarnessEnv,
    list_robotwin_tasks,
    resolve_robotwin_repo,
)

# Representative diverse 16-task core suite spanning clicking, pick-place, stacking,
# articulated doors/switches, and multi-object tabletop manipulation (`--tasks auto`).
DEFAULT_CORE_TASKS: Tuple[str, ...] = (
    "click_bell",
    "click_alarmclock",
    "turn_switch",
    "press_stapler",
    "place_empty_cup",
    "place_mouse_pad",
    "place_phone_stand",
    "place_object_scale",
    "place_can_basket",
    "place_container_plate",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_stapler_pad",
    "stack_blocks_two",
    "stack_bowls_two",
    "place_shoe",
)


# ---------------------------------------------------------------------------
# Harness Config Builder (Unified with eval_libero.py & eval_robodojo.py)
# ---------------------------------------------------------------------------
def _make_harness_config(**kwargs: Any) -> HarnessConfig:
    sig = inspect.signature(HarnessConfig)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return HarnessConfig(**filtered)


def build_robotwin_harness_config(
    *,
    max_turns: int = 8,
    max_tokens: int = 1000,
    max_sim_steps: Optional[int] = None,
    loop_mode: str = "streaming_v4",
    enable_midflight_hotswap: bool = False,
    verbose: bool = False,
) -> HarnessConfig:
    use_async = str(loop_mode).strip().lower() == "async_3clock"
    return _make_harness_config(
        max_turns=int(max_turns),
        max_tokens=int(max_tokens),
        max_sim_steps=(int(max_sim_steps) if max_sim_steps is not None else None),
        enforce_horizon=True,
        enable_preview=True,
        enable_watchdog=True,
        enable_escalation=True,
        enable_lookahead=True,
        enable_active_3d=True,
        enable_streaming_liftoff=True,
        enable_otg_servo=True,
        enable_async_3clock=use_async,
        enable_midflight_hotswap=bool(enable_midflight_hotswap),
        verbose=bool(verbose),
    )


# ---------------------------------------------------------------------------
# Resource Safety Guard & Parsing Helpers
# ---------------------------------------------------------------------------
def sample_system_resources() -> Dict[str, Any]:
    """Sample Pod RAM and `/dev/shm` usage (enforcing conservative 8GB `/dev/shm` cap)."""
    ram_pct = 0.0
    shm_pct = 0.0
    try:
        meminfo: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    meminfo[parts[0][:-1]] = int(parts[1]) * 1024
        total = float(meminfo.get("MemTotal", 0))
        avail = float(meminfo.get("MemAvailable", 0))
        if total > 0:
            ram_pct = 100.0 * (total - avail) / total
    except Exception:
        pass

    try:
        st = os.statvfs("/dev/shm")
        total_bytes = min(8_000_000_000, int(st.f_frsize * st.f_blocks))
        avail_bytes = int(st.f_frsize * st.f_bavail)
        used_bytes = max(0, int(st.f_frsize * st.f_blocks) - avail_bytes)
        if total_bytes > 0:
            shm_pct = 100.0 * float(used_bytes) / float(total_bytes)
    except Exception:
        pass

    return {"ram_pct": round(ram_pct, 2), "shm_pct": round(shm_pct, 2)}


def check_resource_guard_or_abort(snapshot: Dict[str, Any]) -> None:
    ram_pct = float(snapshot.get("ram_pct", 0.0))
    shm_pct = float(snapshot.get("shm_pct", 0.0))
    if ram_pct >= 85.0 or shm_pct >= 85.0:
        raise RuntimeError(
            f"Resource safety abort: RAM={ram_pct:.1f}% /dev/shm={shm_pct:.1f}% (limit 85.0%)."
        )


def check_vision_url(url: str, timeout_s: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(getattr(resp, "status", 0)) == 200
    except Exception:
        return False


_VISION_REQUIRED_ATTESTATION_KEYS: Tuple[str, ...] = (
    "model",
    "dtype",
    "roi_input_size",
    "roi_cuda_graph",
    "weights_sha256",
    "config_sha256",
    "server_code_sha256",
)
_VISION_SHA_KEYS: Tuple[str, ...] = (
    "weights_sha256",
    "config_sha256",
    "server_code_sha256",
)
_VISION_MODEL_ID_KEYS: Tuple[str, ...] = (
    "model",
    "model_id",
    "checkpoint",
    "weights_sha256",
    "vision_model",
)
_VISION_IDENTITY_KEYS: Tuple[str, ...] = (
    "model",
    "model_id",
    "checkpoint",
    "weights_sha256",
    "config_sha256",
    "server_code_sha256",
    "vision_model",
    "version",
    "dtype",
    "roi_input_size",
    "roi_cuda_graph",
    "backend",
    "service",
)


def _sanitize_identity_val(val: Any) -> Any:
    """Redact host filesystem paths from persisted metadata while preserving raw hash fidelity."""
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("/") or ":\\" in s:
            return "<redacted_path>"
        return s
    return val


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def compute_local_vision_server_code_sha256(src_dir: Path = SRC_DIR) -> str:
    """Return full 64-hex SHA-256 of local `src/vision_server.py` (raises if missing)."""
    vp = src_dir / "vision_server.py"
    if not vp.is_file():
        raise FileNotFoundError(f"Required local vision_server.py missing for verification: {vp}")
    return hashlib.sha256(vp.read_bytes()).hexdigest()


def parse_vision_health_identity(
    data: Any,
    *,
    require_attestation: bool = True,
    expected_server_code_sha256: Optional[str] = None,
    expected_weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate `/health` JSON and compute raw-unredacted `identity_sha256` + sanitized fields.

    For scored runs (`require_attestation=True`, default), strictly requires:
    - `ok is True` and `ready is True`
    - Strict field types: non-empty `str` for `model` and `dtype`, positive non-bool `int`
      for `roi_input_size`, strict `bool` for `roi_cuda_graph`, and full 64-char lowercase hex
      SHA-256 (`^[0-9a-f]{64}$`) for `weights_sha256`, `config_sha256`, and `server_code_sha256`.
    - Cross-checks `server_code_sha256` against local `src/vision_server.py` bytes (and optional
      `expected_weights_sha256` pin if supplied), labeling verification honestly as
      `server_code_and_weights_pinned` vs `server_code_verified_self_reported_weights`.
    """
    if not isinstance(data, dict):
        raise RuntimeError(f"Vision server /health payload is not a JSON object: {type(data).__name__}")
    if data.get("ok") is not True:
        raise RuntimeError(f"Vision server /health ok!=True: {data.get('ok')!r}")
    if data.get("ready") is not True:
        raise RuntimeError(f"Vision server /health ready!=True: {data.get('ready')!r}")

    has_concrete_model = any(
        (k in data and isinstance(data[k], str) and bool(data[k].strip()))
        for k in _VISION_MODEL_ID_KEYS
    )
    if not has_concrete_model:
        raise RuntimeError(
            f"Vision server /health lacks concrete model identity key ({_VISION_MODEL_ID_KEYS}): "
            f"got keys={sorted(data.keys())}"
        )

    verification_mode = "diagnostic_unverified"
    if require_attestation:
        missing_att = [
            k for k in _VISION_REQUIRED_ATTESTATION_KEYS
            if k not in data or data[k] is None or (isinstance(data[k], str) and not data[k].strip())
        ]
        if missing_att:
            raise RuntimeError(
                f"Vision server /health missing required scored-run identity fields: {missing_att}"
            )
        if not isinstance(data.get("model"), str) or not data["model"].strip():
            raise RuntimeError(f"Vision server /health invalid model: {data.get('model')!r}")
        if not isinstance(data.get("dtype"), str) or not data["dtype"].strip():
            raise RuntimeError(f"Vision server /health invalid dtype: {data.get('dtype')!r}")
        roi_sz = data.get("roi_input_size")
        if type(roi_sz) is not int or roi_sz <= 0:
            raise RuntimeError(f"Vision server /health roi_input_size must be positive int, got {roi_sz!r}")
        if type(data.get("roi_cuda_graph")) is not bool:
            raise RuntimeError(
                f"Vision server /health roi_cuda_graph must be strict bool, got {data.get('roi_cuda_graph')!r}"
            )
        for sk in _VISION_SHA_KEYS:
            sv = data.get(sk)
            if not isinstance(sv, str) or not _HEX64_RE.fullmatch(sv.strip().lower()):
                raise RuntimeError(
                    f"Vision server /health {sk} must be a 64-char hex SHA-256 digest, got {sv!r}"
                )
        exp_srv_sha = (
            expected_server_code_sha256.strip().lower()
            if expected_server_code_sha256 is not None
            else compute_local_vision_server_code_sha256()
        )
        got_srv_sha = data["server_code_sha256"].strip().lower()
        if got_srv_sha != exp_srv_sha:
            raise RuntimeError(
                f"Vision server code SHA mismatch: remote /health server_code_sha256={got_srv_sha!r} "
                f"!= local src/vision_server.py sha256={exp_srv_sha!r}."
            )
        if expected_weights_sha256 is not None and expected_weights_sha256.strip():
            exp_w_sha = expected_weights_sha256.strip().lower()
            if not _HEX64_RE.fullmatch(exp_w_sha):
                raise ValueError(f"--expected-vision-weights-sha256 must be 64-hex, got {expected_weights_sha256!r}")
            got_w_sha = data["weights_sha256"].strip().lower()
            if got_w_sha != exp_w_sha:
                raise RuntimeError(
                    f"Vision server weights SHA mismatch: remote weights_sha256={got_w_sha!r} != pinned {exp_w_sha!r}."
                )
            verification_mode = "server_code_and_weights_pinned"
        else:
            verification_mode = "server_code_verified_self_reported_weights"

    raw_identity: Dict[str, Any] = {}
    sanitized_identity: Dict[str, Any] = {}
    for key in _VISION_IDENTITY_KEYS:
        if key in data and data[key] is not None:
            val = data[key].strip().lower() if (key in _VISION_SHA_KEYS and isinstance(data[key], str)) else data[key]
            raw_identity[key] = val
            sanitized_identity[key] = _sanitize_identity_val(val)

    canonical_raw = json.dumps(raw_identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    identity_sha256 = hashlib.sha256(canonical_raw.encode("utf-8")).hexdigest()[:32]
    sanitized_identity["identity_sha256"] = identity_sha256
    sanitized_identity["verification_mode"] = verification_mode
    return sanitized_identity


def probe_vision_health_identity(
    url: str,
    timeout_s: float = 5.0,
    *,
    require_attestation: bool = True,
    expected_server_code_sha256: Optional[str] = None,
    expected_weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Probe SAM 3 vision `/health` and return sanitized non-URL identity with raw `identity_sha256`."""
    req = urllib.request.Request(f"{url.rstrip('/')}/health", method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        status = int(getattr(resp, "status", 0))
        if status != 200:
            raise RuntimeError(f"Vision server health returned HTTP {status}.")
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    return parse_vision_health_identity(
        data,
        require_attestation=require_attestation,
        expected_server_code_sha256=expected_server_code_sha256,
        expected_weights_sha256=expected_weights_sha256,
    )


def resolve_vision_identity_for_gpus(
    gpus: Sequence[int],
    *,
    vision_base_port: int = 18900,
    vision_server_url: Optional[str] = None,
    timeout_s: float = 5.0,
    require_attestation: bool = True,
    expected_server_code_sha256: Optional[str] = None,
    expected_weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Probe every scheduled GPU's vision server and assert homogeneous raw `identity_sha256`."""
    identities: List[Tuple[int, Dict[str, Any]]] = []
    for g in gpus:
        url = vision_server_url or f"http://127.0.0.1:{int(vision_base_port) + int(g)}"
        identities.append(
            (
                int(g),
                probe_vision_health_identity(
                    url,
                    timeout_s=timeout_s,
                    require_attestation=require_attestation,
                    expected_server_code_sha256=expected_server_code_sha256,
                    expected_weights_sha256=expected_weights_sha256,
                ),
            )
        )
    if not identities:
        raise ValueError("No GPUs provided for vision identity resolution.")
    ref_gpu, ref_id = identities[0]
    for g, ident in identities[1:]:
        if ident["identity_sha256"] != ref_id["identity_sha256"] or ident != ref_id:
            raise RuntimeError(
                f"Heterogeneous vision server identities across GPUs: GPU {ref_gpu}={ref_id!r} != GPU {g}={ident!r}."
            )
    return ref_id


def _trial_claim_path(out_dir: Path, task_config: str, task_name: str, seed: int) -> Path:
    return out_dir / ".claims" / f"{task_config}__{task_name}__seed{int(seed):03d}.lock"


def _acquire_trial_claim(claim_path: Path) -> int:
    """Atomically acquire exclusive lock (`O_CREAT | O_EXCL`) preventing concurrent duplicate execution."""
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
    return fd


def _release_trial_claim(fd: Optional[int], claim_path: Path) -> None:
    if fd is not None:
        try:
            os.close(fd)
        except Exception:
            pass
    try:
        claim_path.unlink(missing_ok=True)
    except Exception:
        pass


def parse_int_list(spec: str) -> List[int]:
    out: List[int] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            if hi < lo:
                raise ValueError(f"Descending integer range in spec: {spec!r}")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(tok))
    if not out:
        raise ValueError(f"Empty integer list spec: {spec!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate integer entries in spec: {spec!r} -> {out}")
    return out


def resolve_tasks(spec: str, robotwin_repo: Optional[str] = None) -> List[str]:
    all_official = list_robotwin_tasks(robotwin_repo)
    all_set = set(all_official)
    raw = str(spec or "auto").strip()
    if raw.lower() == "all":
        if not all_official:
            raise ValueError("Official RoboTwin task list is empty.")
        return list(all_official)
    if raw.lower() in ("auto", "core"):
        missing_core = [t for t in DEFAULT_CORE_TASKS if t not in all_set]
        if missing_core:
            raise ValueError(
                f"Required RoboTwin core tasks missing from official repo: {missing_core}"
            )
        return list(DEFAULT_CORE_TASKS)
    requested = [t.strip() for t in raw.split(",") if t.strip()]
    if not requested:
        raise ValueError(f"Empty task specification: {spec!r}")
    if len(set(requested)) != len(requested):
        raise ValueError(f"Duplicate task names in schedule: {requested}")
    unknown = [t for t in requested if t not in all_set]
    if unknown:
        raise ValueError(f"Unknown RoboTwin tasks: {unknown} (official count={len(all_official)})")
    return requested


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def episode_json_path(out_dir: Path, task_config: str, task_name: str, seed: int) -> Path:
    return out_dir / "episodes" / task_config / f"{task_name}__seed{int(seed):03d}.json"


def _hash_file_into(h: Any, label: str, path: Path, *, required: bool = False) -> None:
    h.update(label.encode("utf-8"))
    h.update(b"\0")
    if path.is_file():
        h.update(path.read_bytes())
    else:
        if required:
            raise FileNotFoundError(f"Required evaluation/runtime file missing for hashing: {label} ({path})")
        h.update(b"<missing>")
    h.update(b"\0")


def _stream_file_sha256(path: Path) -> str:
    """Compute full-file streaming SHA-256 (1 MiB chunks; never size-only or sampled)."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing for digest: {path}")
    fh = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(1 << 20)
            if not chunk:
                break
            fh.update(chunk)
    return fh.hexdigest()


def _hash_files_streaming_into(h: "hashlib._Hash", pairs: Sequence[Tuple[str, Path]]) -> None:
    """Hash `(label, path)` pairs deterministically using parallel full-file streaming SHA-256."""
    ordered = sorted(((str(lbl), Path(p)) for lbl, p in pairs), key=lambda x: x[0])
    if not ordered:
        return
    if len(ordered) <= 4:
        digests = [_stream_file_sha256(p) for _, p in ordered]
    else:
        with ThreadPoolExecutor(max_workers=min(8, len(ordered))) as ex:
            digests = list(ex.map(_stream_file_sha256, [p for _, p in ordered]))
    for (lbl, _), dig in zip(ordered, digests):
        h.update(lbl.encode("utf-8"))
        h.update(b"\0")
        h.update(dig.encode("ascii"))
        h.update(b"\0")


def compute_code_revision_sha(
    src_dir: Path = SRC_DIR,
    *,
    robotwin_repo: Optional[Union[str, Path]] = None,
    task_config: Optional[str] = None,
    tasks: Optional[Sequence[str]] = None,
) -> str:
    """Deterministic SHA-256 over ALL core runtime files, physics engine version, AND external RoboTwin assets/configs.

    Covers:
    - All Skydive-RUA adapter, runner, perception, controller, OTG, VLM, prompt, and vision-server files.
    - Installed physics engine version (`sapien.__version__`).
    - External RoboTwin repo: EVERY `.py`/`.yml`/`.yaml` file under `envs/` (incl. `envs/robot/`,
      `envs/camera/`, `envs/utils/`, `_base_task.py`, all task evaluators), EVERY `.yml`/`.yaml`
      under resolved `task_config/`, the ACTUAL embodiment `config.yml`, REQUIRED URDF, AND 100%
      of files (meshes/URDFs/SRDFs) under each configured embodiment directory via full-file
      streaming SHA-256, ALL scheduled `description/task_instruction/<task>.json`, ALL files under
      `assets/files/` and every referenced `assets/objects/<obj>/` directory (or ALL of `assets/objects/`
      when `cluttered_table` is enabled or `tasks` is unspecified), `assets/background_texture/` when
      `random_background` is enabled, and repo `.git/HEAD`.
    - Strictly raises `FileNotFoundError` if any grading-critical config, embodiment, URDF, asset dir,
      or task file is missing!
    """
    import yaml

    h = hashlib.sha256()
    try:
        import sapien  # type: ignore[import-not-found]
        sapien_ver = str(getattr(sapien, "__version__", "unknown"))
    except Exception:
        sapien_ver = "<sapien_unavailable>"
    h.update(f"physics/sapien:{sapien_ver}\0".encode("utf-8"))

    required_src = {"robotwin_env.py", "eval_robotwin.py", "harness_loop.py", "visual_perception.py"}
    tracked_src = (
        "robotwin_env.py",
        "eval_robotwin.py",
        "harness_loop.py",
        "visual_perception.py",
        "streaming_otg.py",
        "async_clocks.py",
        "fast_controller.py",
        "hud_renderer.py",
        "prompts.py",
        "vlm_client.py",
        "vision_server.py",
        "vlm_tools.json",
    )
    for fname in tracked_src:
        _hash_file_into(h, f"src/{fname}", src_dir / fname, required=(fname in required_src))
    _hash_file_into(h, "root/vlm_tools.json", src_dir.parent / "vlm_tools.json", required=False)

    if robotwin_repo is not None:
        repo_p = Path(robotwin_repo).expanduser().resolve()
        if not repo_p.is_dir():
            raise FileNotFoundError(f"RoboTwin repo directory not found: {repo_p}")

        git_head = repo_p / ".git" / "HEAD"
        if git_head.is_file():
            _hash_file_into(h, "robotwin/.git/HEAD", git_head, required=True)
            head_txt = git_head.read_text(encoding="utf-8", errors="ignore").strip()
            if head_txt.startswith("ref:"):
                ref_rel = head_txt.split(":", 1)[1].strip()
                ref_p = repo_p / ".git" / ref_rel
                if ref_p.is_file():
                    _hash_file_into(h, f"robotwin/.git/{ref_rel}", ref_p, required=True)

        cfg_dir = (repo_p / "env_cfg" / "task_config") if (repo_p / "env_cfg" / "task_config").is_dir() else (repo_p / "task_config")
        if not cfg_dir.is_dir():
            raise FileNotFoundError(f"RoboTwin task_config directory missing under {repo_p}")

        cam_cfg_p = cfg_dir / "_camera_config.yml"
        emb_cfg_p = cfg_dir / "_embodiment_config.yml"
        _hash_file_into(h, "robotwin/task_config/_camera_config.yml", cam_cfg_p, required=True)
        _hash_file_into(h, "robotwin/task_config/_embodiment_config.yml", emb_cfg_p, required=True)
        for yp in sorted(p for p in cfg_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".yml", ".yaml")):
            rel_y = yp.relative_to(cfg_dir).as_posix()
            _hash_file_into(h, f"robotwin/task_config_tree/{rel_y}", yp, required=True)

        tc_data: Dict[str, Any] = {}
        asset_pairs: List[Tuple[str, Path]] = []
        if task_config:
            tc_p = cfg_dir / f"{task_config}.yml"
            _hash_file_into(h, f"robotwin/task_config/{task_config}.yml", tc_p, required=True)
            loaded_tc = yaml.safe_load(tc_p.read_text(encoding="utf-8"))
            if isinstance(loaded_tc, dict):
                tc_data = loaded_tc
            emb_types = yaml.safe_load(emb_cfg_p.read_text(encoding="utf-8"))
            if isinstance(tc_data.get("embodiment"), list) and tc_data["embodiment"]:
                if not isinstance(emb_types, dict):
                    raise ValueError(f"Malformed _embodiment_config.yml at {emb_cfg_p}")
                for emb_name in tc_data["embodiment"]:
                    if emb_name not in emb_types or not isinstance(emb_types[emb_name], dict) or "file_path" not in emb_types[emb_name]:
                        raise FileNotFoundError(f"Embodiment {emb_name!r} missing from {emb_cfg_p}")
                    raw_fp = str(emb_types[emb_name]["file_path"])
                    emb_dir = Path(raw_fp)
                    if not emb_dir.is_absolute():
                        emb_dir = (repo_p / emb_dir).resolve()
                    if not emb_dir.is_dir():
                        raise FileNotFoundError(f"Embodiment directory missing: {emb_dir}")
                    emb_yml = emb_dir / "config.yml"
                    _hash_file_into(h, f"robotwin/embodiment/{emb_name}/config.yml", emb_yml, required=True)
                    emb_cfg_data = yaml.safe_load(emb_yml.read_text(encoding="utf-8"))
                    if not isinstance(emb_cfg_data, dict) or not str(emb_cfg_data.get("urdf_path") or "").strip():
                        raise FileNotFoundError(
                            f"Embodiment {emb_name!r} config {emb_yml} is missing required 'urdf_path'."
                        )
                    urdf_p = (emb_dir / str(emb_cfg_data["urdf_path"])).resolve()
                    if not urdf_p.is_file():
                        raise FileNotFoundError(f"Required embodiment URDF missing: {urdf_p}")
                    asset_pairs.append((f"robotwin/embodiment_urdf/{emb_name}", urdf_p))
                    emb_files = sorted(
                        p for p in emb_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                    )
                    if not emb_files:
                        raise FileNotFoundError(f"Embodiment directory {emb_dir} contains no asset files.")
                    for ef in emb_files:
                        rel_ef = ef.relative_to(emb_dir).as_posix()
                        asset_pairs.append((f"robotwin/embodiment_tree/{emb_name}/{rel_ef}", ef))

        envs_dir = repo_p / "envs"
        if not envs_dir.is_dir():
            raise FileNotFoundError(f"RoboTwin envs directory missing: {envs_dir}")
        _hash_file_into(h, "robotwin/envs/_base_task.py", envs_dir / "_base_task.py", required=True)
        for ep in sorted(
            p for p in envs_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".py", ".yml", ".yaml") and "__pycache__" not in p.parts
        ):
            rel_e = ep.relative_to(envs_dir).as_posix()
            _hash_file_into(h, f"robotwin/envs/{rel_e}", ep, required=True)

        scheduled_task_names = sorted(set(str(x) for x in tasks)) if tasks else []
        if scheduled_task_names:
            for t in scheduled_task_names:
                _hash_file_into(h, f"robotwin/scheduled_env/{t}.py", envs_dir / f"{t}.py", required=True)
                _hash_file_into(
                    h,
                    f"robotwin/description/task_instruction/{t}.json",
                    repo_p / "description" / "task_instruction" / f"{t}.json",
                    required=True,
                )

        # Full-file streaming SHA-256 over installed RoboTwin assets/ (embodiment + task objects + shared files + textures)
        assets_dir = repo_p / "assets"
        if not assets_dir.is_dir():
            raise FileNotFoundError(f"RoboTwin assets directory missing: {assets_dir}")
        files_sub = assets_dir / "files"
        if files_sub.is_dir():
            for af in sorted(p for p in files_sub.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
                asset_pairs.append((f"robotwin/assets/files/{af.relative_to(files_sub).as_posix()}", af))

        obj_dir = assets_dir / "objects"
        if not obj_dir.is_dir():
            raise FileNotFoundError(f"RoboTwin assets/objects directory missing: {obj_dir}")
        dom_rand = tc_data.get("domain_randomization") if isinstance(tc_data.get("domain_randomization"), dict) else {}
        cluttered = bool(dom_rand.get("cluttered_table", False))
        all_obj_dirs = {p.name: p for p in obj_dir.iterdir() if p.is_dir()}
        selected_obj_names: set[str] = set()
        if cluttered or not scheduled_task_names:
            selected_obj_names = set(all_obj_dirs.keys())
        else:
            scan_files = [envs_dir / "_base_task.py"] + [envs_dir / f"{t}.py" for t in scheduled_task_names]
            for sf in scan_files:
                txt = sf.read_text(encoding="utf-8", errors="replace")
                for tok in re.findall(r'["\']([0-9]{3}_[a-zA-Z0-9_-]+|[a-zA-Z0-9_-]+)["\']', txt):
                    if tok in all_obj_dirs:
                        selected_obj_names.add(tok)
                    elif re.fullmatch(r"[0-9]{3}_[a-zA-Z0-9_-]+", tok):
                        raise FileNotFoundError(
                            f"Referenced RoboTwin object asset directory missing under {obj_dir}: {tok!r} (from {sf.name})"
                        )
        for obj_name in sorted(selected_obj_names):
            od = all_obj_dirs[obj_name]
            ofiles = sorted(p for p in od.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
            if not ofiles:
                raise FileNotFoundError(f"RoboTwin object asset directory is empty: {od}")
            for ofp in ofiles:
                asset_pairs.append((f"robotwin/assets/objects/{obj_name}/{ofp.relative_to(od).as_posix()}", ofp))

        rand_bg = bool(dom_rand.get("random_background", False))
        if rand_bg:
            bg_dir = assets_dir / "background_texture"
            if not bg_dir.is_dir():
                raise FileNotFoundError(f"random_background=True but {bg_dir} is missing.")
            bg_files = sorted(p for p in bg_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
            if not bg_files:
                raise FileNotFoundError(f"random_background=True but {bg_dir} contains no files.")
            for bf in bg_files:
                asset_pairs.append((f"robotwin/assets/background_texture/{bf.relative_to(bg_dir).as_posix()}", bf))
        else:
            h.update(b"robotwin/assets/background_texture:disabled_by_task_config\0")

        _hash_files_streaming_into(h, asset_pairs)
    return h.hexdigest()[:16]


def compute_schedule_sha256(scheduled_trials: Sequence[Dict[str, Any]]) -> str:
    canonical = json.dumps(list(scheduled_trials), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def build_run_config(
    *,
    task_config: str,
    model: str,
    loop_mode: str,
    max_turns: int,
    max_tokens: int,
    code_revision_sha: str,
    vision_identity: Optional[Dict[str, Any]] = None,
    diagnostic_only: bool = False,
) -> Dict[str, Any]:
    vi = dict(vision_identity) if vision_identity is not None else {}
    return {
        "benchmark": "robotwin2",
        "task_config": str(task_config),
        "model": str(model),
        "loop_mode": str(loop_mode),
        "max_turns": int(max_turns),
        "max_tokens": int(max_tokens),
        "allow_sim_oracle": False,
        "diagnostic_only": bool(diagnostic_only),
        "code_revision_sha": str(code_revision_sha),
        "vision_identity": vi,
        "vision_identity_sha256": str(vi.get("identity_sha256", "")),
    }


def compute_run_config_hash(run_config: Dict[str, Any]) -> str:
    canonical = json.dumps(run_config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def build_scheduled_trials(task_config: str, tasks: Sequence[str], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    trials: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str, int]] = set()
    tc = str(task_config)
    for t in tasks:
        tn = str(t)
        for s in seeds:
            if isinstance(s, bool):
                raise ValueError(f"Boolean seed is invalid: {s!r}")
            sd = int(s)
            key = (tc, tn, sd)
            if key in seen:
                raise ValueError(f"Duplicate scheduled trial key: {key}")
            seen.add(key)
            trials.append({"task_config": tc, "task_name": tn, "seed": sd})
    if not trials:
        raise ValueError("Scheduled trial list is empty.")
    return trials


def _read_episode_json_strict(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Episode record {path} is not a JSON object.")
    return data


def _validate_episode_record_schema(
    rec: Dict[str, Any],
    *,
    expected_task_config: str,
    expected_task_name: str,
    expected_seed: int,
    expected_config_hash: str,
    expected_code_revision_sha: Optional[str] = None,
    expected_vision_identity_sha256: Optional[str] = None,
    expected_model: Optional[str] = None,
    expected_loop_mode: Optional[str] = None,
    expected_run_config: Optional[Dict[str, Any]] = None,
) -> None:
    """Strictly validate episode JSON schema, exact Python types, and manifest metadata consistency."""
    if not isinstance(rec, dict):
        raise ValueError("Episode record must be a dict.")
    if rec.get("benchmark") != "robotwin2":
        raise ValueError(f"Invalid benchmark field: {rec.get('benchmark')!r}")
    if rec.get("allow_sim_oracle") is not False:
        raise ValueError(f"allow_sim_oracle must be strict False, got {rec.get('allow_sim_oracle')!r}")
    if not isinstance(rec.get("task_config"), str) or rec["task_config"] != expected_task_config:
        raise ValueError(f"task_config mismatch: {rec.get('task_config')!r} != {expected_task_config!r}")
    if not isinstance(rec.get("task_name"), str) or rec["task_name"] != expected_task_name:
        raise ValueError(f"task_name mismatch: {rec.get('task_name')!r} != {expected_task_name!r}")
    seed_val = rec.get("seed")
    if type(seed_val) is not int or seed_val != expected_seed:
        raise ValueError(f"seed mismatch or non-int: {seed_val!r} != {expected_seed!r}")
    rec_hash = rec.get("config_hash")
    if not isinstance(rec_hash, str) or (expected_config_hash and rec_hash != expected_config_hash):
        raise ValueError(f"config_hash mismatch: {rec_hash!r} != {expected_config_hash!r}")
    if expected_code_revision_sha:
        if rec.get("code_revision_sha") != expected_code_revision_sha:
            raise ValueError(
                f"code_revision_sha mismatch: {rec.get('code_revision_sha')!r} != {expected_code_revision_sha!r}"
            )
    if expected_vision_identity_sha256:
        if rec.get("vision_identity_sha256") != expected_vision_identity_sha256:
            raise ValueError(
                f"vision_identity_sha256 mismatch: {rec.get('vision_identity_sha256')!r} != {expected_vision_identity_sha256!r}"
            )
    if expected_model:
        if rec.get("model") != expected_model:
            raise ValueError(f"model mismatch: {rec.get('model')!r} != {expected_model!r}")
    if expected_loop_mode:
        if rec.get("loop_mode") != expected_loop_mode:
            raise ValueError(f"loop_mode mismatch: {rec.get('loop_mode')!r} != {expected_loop_mode!r}")
    if expected_run_config is not None:
        if rec.get("run_config") != expected_run_config:
            raise ValueError("run_config mismatch against manifest.")
    if type(rec.get("env_success")) is not bool:
        raise ValueError(f"env_success must be strict bool, got {type(rec.get('env_success')).__name__}: {rec.get('env_success')!r}")
    err_val = rec.get("error")
    if err_val is not None:
        if not isinstance(err_val, str) or not err_val.strip():
            raise ValueError(f"error field must be None or non-empty str, got {err_val!r}")
        if rec["env_success"] is not False:
            raise ValueError("Error episode record cannot have env_success=True.")
    else:
        wall = rec.get("wall_time_s")
        if isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(float(wall)) or float(wall) < 0.0:
            raise ValueError(f"Invalid wall_time_s: {wall!r}")
        turns = rec.get("turns")
        if type(turns) is not int or turns < 0:
            raise ValueError(f"Invalid turns: {turns!r}")
        step_lim = rec.get("step_lim")
        if type(step_lim) is not int or step_lim <= 0:
            raise ValueError(f"Invalid step_lim: {step_lim!r}")
        take_cnt = rec.get("take_action_cnt")
        if type(take_cnt) is not int or not (0 <= take_cnt <= step_lim):
            raise ValueError(f"Invalid take_action_cnt={take_cnt!r} for step_lim={step_lim!r}")
        sim_steps = rec.get("total_sim_steps")
        if type(sim_steps) is not int or not (0 <= sim_steps <= step_lim):
            raise ValueError(f"Invalid total_sim_steps={sim_steps!r} for step_lim={step_lim!r}")
        if sim_steps != take_cnt:
            raise ValueError(
                f"Contradictory step counters: total_sim_steps={sim_steps} != take_action_cnt={take_cnt}"
            )
        score = rec.get("score")
        expected_score = 100.0 if rec["env_success"] else 0.0
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
            or float(score) != expected_score
        ):
            raise ValueError(
                f"Contradictory binary outcome: env_success={rec['env_success']!r} requires score={expected_score}, got {score!r}"
            )


# ---------------------------------------------------------------------------
# Main-Thread SAPIEN Vulkan Proxy (Zero Cross-Thread Vulkan Hazard)
# ---------------------------------------------------------------------------
_PROXY_ALLOWED_ATTRS = frozenset(
    {
        "active_arm",
        "allow_sim_oracle",
        "agentview_h",
        "agentview_w",
        "cancel_active_plan",
        "check_ik_reachable",
        "control_dt",
        "control_freq",
        "coordinate_frame",
        "empty_grasp_width",
        "_expected_unloaded_gripper_width",
        "fast_ctrl",
        "frame_id",
        "gateway_preview",
        "get_gripper_width",
        "get_observation",
        "get_robot_link_positions",
        "get_robot_qpos",
        "get_safety_envelope",
        "get_tcp_pose",
        "_get_tcp_pos_and_mat",
        "interpolate_40hz",
        "max_arm_reach_m",
        "max_gripper_width",
        "max_gripper_width_m",
        "max_reach_m",
        "min_base_radius_m",
        "project_3d_to_agentview",
        "resolve_reachable_pose",
        "select_arm_for_target",
        "shoulder_pos_frame",
        "step_budget_remaining",
        "step_controller",
        "step_lim",
        "support_plane_confidence",
        "support_plane_residual_std",
        "support_plane_uncertainty_m",
        "support_plane_valid",
        "support_plane_xy_extent_m",
        "task_instruction",
        "tcp_pose",
        "workspace_x_bounds",
        "workspace_y_bounds",
        "workspace_z_max",
        "z_table_safe",
    }
)

# Optional hardware-sensor/alias probes checked via `getattr(env, name, None)` by shared core
# modules that are legitimately absent on ALOHA-AgileX (returns AttributeError so getattr default
# applies cleanly, while EVERY forbidden/unlisted attribute still raises PermissionError).
_PROXY_OPTIONAL_ABSENT_ATTRS = frozenset(
    {
        "arm_reach_m",
        "base_exclusion_radius_m",
        "get_external_force_norm",
        "max_aperture_m",
        "reach_obs_radius_m",
        "workspace_z_min",
    }
)


# Pure CPU / read-only properties & NumPy kinematics queries safe from `asyncio.to_thread`
# read-only RGB-D perception (zero SAPIEN/PhysX calls, zero actuator/state mutation).
# ALL actuator & simulator-facing methods (`step_controller`, `get_observation`, `gateway_preview`,
# `get_tcp_pose`, etc.) strictly require the main SAPIEN thread!
_FACADE_THREAD_SAFE_READONLY_ATTRS = frozenset(
    {
        "active_arm",
        "agentview_h",
        "agentview_w",
        "allow_sim_oracle",
        "check_ik_reachable",
        "control_dt",
        "control_freq",
        "coordinate_frame",
        "empty_grasp_width",
        "_expected_unloaded_gripper_width",
        "frame_id",
        "max_arm_reach_m",
        "max_gripper_width_m",
        "max_reach_m",
        "project_3d_to_agentview",
        "step_budget_remaining",
        "step_lim",
        "support_plane_confidence",
        "support_plane_residual_std",
        "support_plane_valid",
        "workspace_x_bounds",
        "workspace_y_bounds",
        "workspace_z_max",
        "z_table_safe",
    }
)


class _PolicyEnvFacade:
    """Synchronous main-thread cooperative in-process Python allowlist facade for RoboTwin policy code.

    - Restricts normal attribute access strictly to `_PROXY_ALLOWED_ATTRS` (raising `PermissionError`
      on `_backend`, `_task`, `task_name`, `seed`, `evaluate_task_outcome`, `check_success`,
      `get_scene_entities`, etc.; this is an in-process API boundary, not OS-process memory isolation
      against hostile `__closure__` introspection).
    - Enforces main-thread execution on ALL actuator & simulator-facing methods (raising
      `RuntimeError("env_access_from_non_main_thread")` from any non-main thread) so actuation
      can NEVER run asynchronously or span policy return!
    - Synchronously revocable via `revoke_fn()` immediately when `await coro` returns on the main
      thread, permanently blocking any subsequent call (including cached method wrappers).
    """

    __slots__ = ("_resolve",)

    def __init__(
        self,
        env: Any,
        *,
        main_tid: int,
        revoked_event: threading.Event,
        revoke_lock: threading.Lock,
    ) -> None:
        def _guard(name: str) -> None:
            if name not in _FACADE_THREAD_SAFE_READONLY_ATTRS and threading.get_ident() != main_tid:
                raise RuntimeError(
                    f"env_access_from_non_main_thread: {name!r} may only be called on the main thread."
                )
            with revoke_lock:
                if revoked_event.is_set():
                    raise RuntimeError("Policy env facade revoked; refusing post-episode access.")

        def _resolve(name: str) -> Any:
            if name in _PROXY_OPTIONAL_ABSENT_ATTRS:
                raise AttributeError(name)
            if name not in _PROXY_ALLOWED_ATTRS:
                raise PermissionError(
                    f"Access to {name!r} through policy env facade is FORBIDDEN (allow_sim_oracle=False)."
                )
            _guard(name)
            attr = getattr(env, name)
            if callable(attr):
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    _guard(name)
                    return getattr(env, name)(*args, **kwargs)
                try:
                    _wrapped.__signature__ = inspect.signature(attr)  # type: ignore[attr-defined]
                except Exception:
                    pass
                return _wrapped
            if isinstance(attr, np.ndarray):
                return attr.copy()
            return attr

        object.__setattr__(self, "_resolve", _resolve)

    def __getattr__(self, name: str) -> Any:
        return object.__getattribute__(self, "_resolve")(name)


_MainThreadEnvProxy = _PolicyEnvFacade


def _read_env_step_counters(env: Any) -> Tuple[int, int]:
    """Read `(sim_steps_total, take_action_cnt)` directly on the main thread for terminal sealing."""
    sim_steps = int(getattr(env, "_sim_steps_total", 0))
    backend = getattr(env, "_backend", None)
    task = getattr(backend, "_task", None) if backend is not None else None
    if task is not None and hasattr(task, "take_action_cnt"):
        take_cnt = int(getattr(task, "take_action_cnt"))
    elif hasattr(env, "take_action_cnt"):
        take_cnt = int(getattr(env, "take_action_cnt"))
    else:
        take_cnt = sim_steps
    return sim_steps, take_cnt


def _run_coro_with_main_thread_env(env: Any, coro_factory: Any) -> Tuple[Any, Dict[str, int]]:
    """Run an async episode coroutine DIRECTLY on the main thread with synchronous facade revocation.

    Zero background event-loop thread, zero dispatch queue, zero in-flight actuation window:
    - All actuation/simulator calls execute synchronously on the main thread (non-main-thread
      actuation raises `RuntimeError("env_access_from_non_main_thread")`).
    - Inside `async def _guarded()`'s `finally:` on the exact same main thread, `revoked.set()`
      fires immediately upon `await coro` completion and seals `(sealed_sim_steps,
      sealed_take_action_cnt)` BEFORE `asyncio.run(...)` returns.
    """
    main_tid = threading.get_ident()
    revoked = threading.Event()
    revoke_lock = threading.Lock()
    facade = _PolicyEnvFacade(env, main_tid=main_tid, revoked_event=revoked, revoke_lock=revoke_lock)
    sealed_box: Dict[str, int] = {}

    def _revoke_and_seal() -> None:
        with revoke_lock:
            revoked.set()
            if "sealed_sim_steps" not in sealed_box:
                s_sim, s_take = _read_env_step_counters(env)
                sealed_box["sealed_sim_steps"] = s_sim
                sealed_box["sealed_take_action_cnt"] = s_take

    async def _guarded() -> Any:
        try:
            return await coro_factory(facade)
        finally:
            _revoke_and_seal()

    try:
        res = asyncio.run(_guarded())
    finally:
        _revoke_and_seal()
    return res, sealed_box


# ---------------------------------------------------------------------------
# Perception Construction & Single-Episode Execution
# ---------------------------------------------------------------------------
def _construct_perception(
    env_proxy: Any,
    task_instruction: str,
    vision_server_url: str,
    concepts: Optional[List[str]] = None,
) -> Any:
    from visual_perception import VisualRGBDPerception

    sig = inspect.signature(VisualRGBDPerception.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {"env": env_proxy}
    if "vision_server_url" in params:
        kwargs["vision_server_url"] = vision_server_url
    elif "server_url" in params:
        kwargs["server_url"] = vision_server_url
    else:
        raise TypeError("VisualRGBDPerception.__init__ must accept 'vision_server_url' or 'server_url'.")
    if "task_instruction" in params:
        kwargs["task_instruction"] = task_instruction
    if "concepts" in params and concepts is not None:
        kwargs["concepts"] = concepts
    return VisualRGBDPerception(**kwargs)


def run_single_episode(
    env: RoboTwinHarnessEnv,
    *,
    vlm_client: Any,
    task_name: str,
    task_config: str,
    seed: int,
    model: str,
    loop_mode: str,
    vision_url: str,
    max_turns: int,
    max_tokens: int,
    config_hash: str = "",
    code_revision_sha: str = "",
    run_config: Optional[Dict[str, Any]] = None,
    record_hud_dir: Optional[Path] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run one zero-oracle Skydive-RUA episode on `env` and grade strictly externally afterward."""
    import prompts
    from vlm_client import select_reasoning_effort

    check_resource_guard_or_abort(sample_system_resources())
    t_reset0 = time.perf_counter()
    env.reset(seed=int(seed))
    reset_wall_s = time.perf_counter() - t_reset0
    instruction = env.language_instruction

    extract_concepts_fn = getattr(prompts, "extract_scene_concepts", None)
    concepts = extract_concepts_fn(instruction) if callable(extract_concepts_fn) else None

    cfg = build_robotwin_harness_config(
        max_turns=max_turns,
        max_tokens=max_tokens,
        max_sim_steps=int(env.step_lim),
        loop_mode=loop_mode,
        verbose=verbose,
    )
    max_phases = int(getattr(cfg, "max_phases_per_turn", 16))
    cond_system_prompt = (
        prompts.build_system_prompt(max_phases=max_phases)
        if hasattr(prompts, "build_system_prompt")
        else getattr(prompts, "STATIC_SYSTEM_PROMPT", None)
    )
    cond_tools = (
        prompts.build_tools(max_phases=max_phases)
        if hasattr(prompts, "build_tools")
        else getattr(prompts, "STATIC_TOOLS", None)
    )

    hud_recorder = None
    hud_video_path = None
    if record_hud_dir is not None:
        record_hud_dir.mkdir(parents=True, exist_ok=True)
        hud_video_path = record_hud_dir / f"{task_name}__seed{int(seed):03d}.mp4"
        hud_recorder = HUDRecorder(
            output_mp4=hud_video_path,
            fps=20,
            snapshot_dir=record_hud_dir / f"snaps_{task_name}__seed{int(seed):03d}",
        )

    def _episode_coro(env_proxy: Any) -> Any:
        perception = _construct_perception(
            env_proxy, instruction, vision_url, concepts=concepts
        )
        return run_episode(
            task_instruction=instruction,
            env=env_proxy,
            perception=perception,
            vlm_client=vlm_client,
            config=cfg,
            system_prompt=cond_system_prompt,
            tools=cond_tools,
            select_effort_fn=select_reasoning_effort,
            hud=hud_recorder,
        )

    t_ep0 = time.perf_counter()
    ep_res, sealed_term = _run_coro_with_main_thread_env(env, _episode_coro)
    policy_wall_s = time.perf_counter() - t_ep0

    # STRICT EXTERNAL POST-EPISODE GRADING ON FROZEN POLICY-TERMINAL STATE (ZERO POST-POLICY MOTION!)
    pre_sim, pre_take = _read_env_step_counters(env)
    if pre_sim != sealed_term["sealed_sim_steps"] or pre_take != sealed_term["sealed_take_action_cnt"]:
        raise RuntimeError(
            f"Terminal boundary violation before external grading: "
            f"pre=({pre_sim},{pre_take}) != sealed=({sealed_term['sealed_sim_steps']},{sealed_term['sealed_take_action_cnt']})."
        )
    outcome = env.evaluate_task_outcome()
    post_sim, post_take = _read_env_step_counters(env)
    if (
        int(outcome.get("take_action_cnt", -1)) != sealed_term["sealed_take_action_cnt"]
        or post_sim != sealed_term["sealed_sim_steps"]
        or post_take != sealed_term["sealed_take_action_cnt"]
    ):
        raise RuntimeError(
            f"Terminal boundary violation across external grading: "
            f"post=({post_sim},{post_take},outcome={outcome.get('take_action_cnt')}) "
            f"!= sealed=({sealed_term['sealed_sim_steps']},{sealed_term['sealed_take_action_cnt']})."
        )
    env_success = bool(outcome.get("success", False))

    if hud_recorder is not None:
        try:
            hud_recorder.save()
        except Exception:
            pass

    turns_list = getattr(ep_res, "turns", None)
    n_turns = (
        int(getattr(ep_res, "total_turns", 0))
        if hasattr(ep_res, "total_turns")
        else (len(turns_list) if isinstance(turns_list, list) else int(turns_list or 0))
    )
    wd_empty = int(getattr(ep_res, "watchdog_empty_grasp_count", 0))
    wd_coll = int(getattr(ep_res, "watchdog_collision_count", 0))
    turn_summaries: List[Dict[str, Any]] = []
    if isinstance(turns_list, list):
        for tr in turns_list:
            if isinstance(tr, dict):
                turn_summaries.append(tr)
            else:
                turn_summaries.append(
                    {
                        "turn": int(getattr(tr, "turn_idx", getattr(tr, "turn", len(turn_summaries)))),
                        "tool": str(getattr(tr, "tool_name", getattr(tr, "action_type", ""))),
                        "status": str(getattr(tr, "receipt_status", getattr(tr, "status", ""))),
                        "phases": int(getattr(tr, "num_phases", getattr(tr, "phases_planned", 0))),
                        "steps": int(getattr(tr, "sim_steps", 0)),
                        "vlm_ms": round(float(getattr(tr, "vlm_wall_ms", 0.0)), 1),
                        "perc_ms": round(float(getattr(tr, "perception_ms", 0.0)), 1),
                    }
                )

    rec: Dict[str, Any] = {
        "benchmark": "robotwin2",
        "task_config": task_config,
        "task_name": task_name,
        "seed": int(seed),
        "instruction": instruction,
        "instruction_source": str(getattr(env, "instruction_source", "official_task_full_description")),
        "model": model,
        "loop_mode": loop_mode,
        "config_hash": str(config_hash),
        "code_revision_sha": str(code_revision_sha),
        "vision_identity_sha256": str((run_config or {}).get("vision_identity_sha256", "")),
        "run_config": dict(run_config) if run_config is not None else None,
        "allow_sim_oracle": False,
        "env_success": env_success,
        "score": float(outcome.get("score", 100.0 if env_success else 0.0)),
        "agent_declared_success": bool(getattr(ep_res, "agent_declared_success", False)),
        "finish_status": str(getattr(ep_res, "finish_status", "")),
        "finish_reason": str(getattr(ep_res, "finish_reason", "")),
        "wall_time_s": round(float(getattr(ep_res, "policy_wall_s", policy_wall_s)), 3),
        "raw_wall_time_s": round(policy_wall_s, 3),
        "reset_wall_s": round(reset_wall_s, 3),
        "turns": n_turns,
        "total_sim_steps": int(getattr(env, "_sim_steps_total", outcome["take_action_cnt"])),
        "take_action_cnt": int(outcome["take_action_cnt"]),
        "step_lim": int(outcome["step_lim"]),
        "preview_rejections": int(getattr(ep_res, "preview_rejections", 0)),
        "watchdog_empty_grasp": wd_empty,
        "watchdog_collision": wd_coll,
        "watchdog_triggers": wd_empty + wd_coll,
        "avg_vlm_wall_ms": round(float(getattr(ep_res, "avg_vlm_wall_ms", 0.0)), 1),
        "avg_vlm_ttft_ms": round(float(getattr(ep_res, "avg_vlm_ttft_ms", 0.0)), 1),
        "avg_ttfa_ms": round(float(getattr(ep_res, "avg_ttfa_ms", 0.0)), 1),
        "avg_perception_ms": round(float(getattr(ep_res, "avg_perception_ms", 0.0)), 1),
        "sim_motion_s": round(float(getattr(ep_res, "sim_motion_s", 0.0)), 3),
        "prompt_cache_hit_rate": round(float(getattr(ep_res, "prompt_cache_hit_ratio", 0.0)), 4),
        "support_plane_valid": bool(env.support_plane_valid),
        "support_plane_confidence": float(env.support_plane_confidence),
        "support_plane_residual_std": float(env.support_plane_residual_std),
        "turn_summaries": turn_summaries,
        "hud_video": hud_video_path.name if hud_video_path else None,
        "utc_finished": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    return rec


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report
# ---------------------------------------------------------------------------
def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def aggregate_records(
    records: List[Dict[str, Any]],
    *,
    scheduled_trials: Optional[Sequence[Dict[str, Any]]] = None,
    missing_trials: Sequence[Dict[str, Any]] = (),
    unreadable_trials: Sequence[Dict[str, Any]] = (),
    config_hash: str = "",
    code_revision_sha: str = "",
    diagnostic_only: bool = False,
    vision_verification_mode: str = "",
    worker_failures: int = 0,
) -> Dict[str, Any]:
    valid = [r for r in records if r.get("error") is None]
    errors = [r for r in records if r.get("error") is not None]
    n_scheduled = len(scheduled_trials) if scheduled_trials is not None else (
        len(records) + len(missing_trials) + len(unreadable_trials)
    )
    n_ok = sum(1 for r in valid if r.get("env_success") is True)
    # Strict evaluation-integrity rule: CR denominator is ALWAYS the full scheduled trial count
    # (missing, unreadable, and errored trials count strictly as failures, never dropped!).
    cr = (100.0 * n_ok / n_scheduled) if n_scheduled > 0 else 0.0

    by_task_sched: Dict[str, int] = defaultdict(int)
    if scheduled_trials is not None:
        for tr in scheduled_trials:
            by_task_sched[str(tr["task_name"])] += 1
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        tname = str(r.get("task_name", "unknown"))
        by_task[tname].append(r)
        if scheduled_trials is None:
            by_task_sched[tname] += 1
    for tr in list(missing_trials) + list(unreadable_trials):
        tname = str(tr.get("task_name", "unknown"))
        by_task.setdefault(tname, [])
        if scheduled_trials is None:
            by_task_sched[tname] += 1

    per_task: Dict[str, Any] = {}
    all_task_names = sorted(set(by_task.keys()) | set(by_task_sched.keys()))
    for tname in all_task_names:
        tlist = by_task.get(tname, [])
        t_valid = [r for r in tlist if r.get("error") is None]
        t_err = [r for r in tlist if r.get("error") is not None]
        t_sched = max(int(by_task_sched.get(tname, len(tlist))), len(tlist))
        t_ok = sum(1 for r in t_valid if r.get("env_success") is True)
        t_walls = [float(r.get("wall_time_s", 0.0)) for r in t_valid]
        per_task[tname] = {
            "scheduled_episodes": t_sched,
            "episodes": t_sched,
            "graded_episodes": len(t_valid),
            "error_episodes": len(t_err),
            "missing_or_unreadable": max(0, t_sched - len(tlist)),
            "successes": t_ok,
            "completion_rate_pct": round(100.0 * t_ok / t_sched, 2) if t_sched > 0 else 0.0,
            "avg_wall_s": round(_mean(t_walls), 3),
            "avg_turns": round(_mean([float(r.get("turns", 0)) for r in t_valid]), 2),
        }

    walls = [float(r.get("wall_time_s", 0.0)) for r in valid]
    succ_walls = [float(r.get("wall_time_s", 0.0)) for r in valid if r.get("env_success") is True]
    n_missing = len(missing_trials)
    n_unreadable = len(unreadable_trials)
    complete = bool(
        n_scheduled > 0
        and n_missing == 0
        and n_unreadable == 0
        and len(errors) == 0
        and int(worker_failures) == 0
    )
    benchmark_eligible = bool((not diagnostic_only) and complete)
    return {
        "benchmark": "robotwin2",
        "diagnostic_only": bool(diagnostic_only),
        "complete": complete,
        "benchmark_eligible": benchmark_eligible,
        "vision_verification_mode": str(vision_verification_mode),
        "worker_failures": int(worker_failures),
        "config_hash": str(config_hash),
        "code_revision_sha": str(code_revision_sha),
        "scheduled_episodes": n_scheduled,
        "total_episodes": n_scheduled,
        "graded_episodes": len(valid),
        "valid_episodes": len(valid),
        "error_episodes": len(errors),
        "missing_episodes": n_missing,
        "unreadable_episodes": n_unreadable,
        "failed_episodes": max(0, n_scheduled - n_ok),
        "successes": n_ok,
        "completion_rate_pct": round(cr, 2),
        "avg_wall_s": round(_mean(walls), 3),
        "avg_success_wall_s": round(_mean(succ_walls), 3),
        "avg_turns": round(_mean([float(r.get("turns", 0)) for r in valid]), 2),
        "avg_vlm_wall_ms": round(_mean([float(r.get("avg_vlm_wall_ms", 0.0)) for r in valid]), 1),
        "avg_perception_ms": round(_mean([float(r.get("avg_perception_ms", 0.0)) for r in valid]), 1),
        "avg_sim_motion_s": round(_mean([float(r.get("sim_motion_s", 0.0)) for r in valid]), 3),
        "missing_trials": list(missing_trials),
        "unreadable_trials": list(unreadable_trials),
        "per_task": per_task,
        "utc_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def write_summary_and_report(
    out_dir: Path,
    records: List[Dict[str, Any]],
    *,
    scheduled_trials: Optional[Sequence[Dict[str, Any]]] = None,
    missing_trials: Sequence[Dict[str, Any]] = (),
    unreadable_trials: Sequence[Dict[str, Any]] = (),
    config_hash: str = "",
    code_revision_sha: str = "",
    diagnostic_only: bool = False,
    vision_verification_mode: str = "",
    worker_failures: int = 0,
) -> Dict[str, Any]:
    summary = aggregate_records(
        records,
        scheduled_trials=scheduled_trials,
        missing_trials=missing_trials,
        unreadable_trials=unreadable_trials,
        config_hash=config_hash,
        code_revision_sha=code_revision_sha,
        diagnostic_only=diagnostic_only,
        vision_verification_mode=vision_verification_mode,
        worker_failures=worker_failures,
    )
    summary_name = "DIAGNOSTIC_SUMMARY.json" if diagnostic_only else "summary.json"
    report_name = "DIAGNOSTIC_REPORT.md" if diagnostic_only else "REPORT.md"
    _atomic_write_json(out_dir / summary_name, summary)
    if diagnostic_only:
        # Remove any stale scored filenames so diagnostic output can never be mistaken for an official report
        for stale in ("summary.json", "REPORT.md"):
            try:
                (out_dir / stale).unlink(missing_ok=True)
            except Exception:
                pass

    title = (
        "# [DIAGNOSTIC-ONLY · INELIGIBLE FOR BENCHMARK COMPARISON] RoboTwin 2.0 Report"
        if diagnostic_only
        else "# RoboTwin 2.0 Evaluation Report (Skydive-RUA · Zero Sim Oracle)"
    )
    lines = [title, ""]
    if diagnostic_only:
        lines.extend(
            [
                "> [!WARNING]",
                "> **DIAGNOSTIC-ONLY — INELIGIBLE FOR BENCHMARK COMPARISON** (`benchmark_eligible: false`): "
                "vision server `/health` verification digests were bypassed via `--diagnostic-unattested-vision`.",
                "",
            ]
        )
    elif not summary["complete"]:
        lines.extend(
            [
                "> [!WARNING]",
                f"> **INCOMPLETE / INTEGRITY FAILURE** (`benchmark_eligible: false`): "
                f"errors={summary['error_episodes']}, missing={summary['missing_episodes']}, "
                f"unreadable={summary['unreadable_episodes']}, worker_failures={summary['worker_failures']}.",
                "",
            ]
        )
    lines.extend(
        [
            f"- **Benchmark Eligible**: `{summary['benchmark_eligible']}` (`diagnostic_only={summary['diagnostic_only']}`, `complete={summary['complete']}`, `vision_verification={summary['vision_verification_mode']}`)",
            f"- **Completion Rate**: **{summary['successes']}/{summary['scheduled_episodes']} ({summary['completion_rate_pct']:.2f}%)** "
            f"(graded={summary['graded_episodes']}, errors={summary['error_episodes']}, "
            f"missing={summary['missing_episodes']}, unreadable={summary['unreadable_episodes']})",
            f"- **Run Config Hash**: `{summary['config_hash']}` (`code_rev={summary['code_revision_sha']}`)",
            f"- **Avg Episode Wall Time (All Graded)**: **{summary['avg_wall_s']:.2f}s** (success avg: {summary['avg_success_wall_s']:.2f}s, sim_motion {summary['avg_sim_motion_s']:.2f}s, avg VLM {summary['avg_vlm_wall_ms']:.0f}ms/turn, avg perc {summary['avg_perception_ms']:.0f}ms/turn)",
            f"- **Avg Turns**: {summary['avg_turns']:.2f}",
            "",
            "| Task | Success | CR (%) | Graded | Errors | Avg Wall (s) | Avg Turns |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tname, tstat in summary["per_task"].items():
        lines.append(
            f"| `{tname}` | {tstat['successes']}/{tstat['scheduled_episodes']} | {tstat['completion_rate_pct']:.1f}% | "
            f"{tstat['graded_episodes']} | {tstat['error_episodes']} | {tstat['avg_wall_s']:.2f} | {tstat['avg_turns']:.2f} |"
        )
    (out_dir / report_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Worker Loop & Multi-GPU Coordinator
# ---------------------------------------------------------------------------
def _run_worker_jobs(args: argparse.Namespace) -> int:
    from vlm_client import AstraVLMClient

    # Resolve absolute paths BEFORE RoboTwinHarnessEnv calls os.chdir(ROBOTWIN_REPO_DIR)
    jobs_path = Path(args.jobs_json).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    jobs: List[Dict[str, Any]] = json.loads(jobs_path.read_text(encoding="utf-8"))
    vision_url = args.vision_server_url or f"http://127.0.0.1:{int(args.vision_base_port) + int(args.gpu_id)}"
    diagnostic_only = bool(getattr(args, "diagnostic_unattested_vision", False))
    expected_weights_sha = getattr(args, "expected_vision_weights_sha256", None)
    local_vision_id = probe_vision_health_identity(
        vision_url,
        timeout_s=5.0,
        require_attestation=(not diagnostic_only),
        expected_weights_sha256=expected_weights_sha,
    )

    vlm_client = AstraVLMClient(model=args.model)

    # Group jobs by task_name so each RoboTwin scene/planner initializes once per task
    grouped: Dict[str, List[int]] = defaultdict(list)
    for j in jobs:
        grouped[str(j["task_name"])].append(int(j["seed"]))

    hud_dir = (out_dir / "hud_videos") if args.record_hud else None
    failures = 0

    # Independently measure local code, external RoboTwin evaluators, AND live vision server identity
    manifest = _load_manifest_strict(out_dir)
    manifest_tasks = sorted({str(tr["task_name"]) for tr in manifest["scheduled_trials"]})
    code_rev = compute_code_revision_sha(
        SRC_DIR,
        robotwin_repo=args.robotwin_repo,
        task_config=args.task_config,
        tasks=manifest_tasks,
    )
    run_cfg = build_run_config(
        task_config=args.task_config,
        model=args.model,
        loop_mode=args.loop_mode,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        code_revision_sha=code_rev,
        vision_identity=local_vision_id,
        diagnostic_only=diagnostic_only,
    )
    cfg_hash = compute_run_config_hash(run_cfg)
    manifest_hash = str(manifest["config_hash"])
    if cfg_hash != manifest_hash:
        raise RuntimeError(
            f"Worker local code/config/vision hash mismatch: local={cfg_hash!r} "
            f"(rev={code_rev!r}, vision={local_vision_id!r}) != manifest={manifest_hash!r}."
        )
    if args.config_hash and str(args.config_hash) != cfg_hash:
        raise RuntimeError(
            f"Worker local hash {cfg_hash!r} != coordinator flag {args.config_hash!r}."
        )
    if compute_schedule_sha256(manifest["scheduled_trials"]) != str(manifest.get("schedule_sha256", "")):
        raise RuntimeError("Worker manifest schedule_sha256 integrity mismatch.")

    try:
        for task_name, seeds in grouped.items():
            pending_seeds = []
            for s in seeds:
                jp = episode_json_path(out_dir, args.task_config, task_name, s)
                if args.resume and jp.is_file():
                    prev = _read_episode_json_strict(jp)
                    _validate_episode_record_schema(
                        prev,
                        expected_task_config=args.task_config,
                        expected_task_name=task_name,
                        expected_seed=int(s),
                        expected_config_hash=cfg_hash,
                        expected_code_revision_sha=code_rev,
                        expected_vision_identity_sha256=str(run_cfg["vision_identity_sha256"]),
                        expected_model=args.model,
                        expected_loop_mode=args.loop_mode,
                        expected_run_config=run_cfg,
                    )
                    # Strict resume immutability (#490 B1): EVERY existing schema-valid episode
                    # (including errored ones) is already attempted and NEVER silently retried/overwritten!
                    continue
                pending_seeds.append(s)
            if not pending_seeds:
                continue

            env: Optional[RoboTwinHarnessEnv] = None
            try:
                env = RoboTwinHarnessEnv(
                    task_name,
                    task_config=args.task_config,
                    seed=pending_seeds[0],
                    robotwin_repo=args.robotwin_repo,
                    allow_sim_oracle=False,
                    auto_reset=False,
                )
                for s in pending_seeds:
                    jp = episode_json_path(out_dir, args.task_config, task_name, s)
                    claim_path = _trial_claim_path(out_dir, args.task_config, task_name, s)
                    claim_fd: Optional[int] = None
                    try:
                        claim_fd = _acquire_trial_claim(claim_path)
                    except FileExistsError:
                        # Another worker already holds exclusive claim on this trial; never race/overwrite!
                        continue
                    committed_rec: Optional[Dict[str, Any]] = None
                    committed_err: Optional[str] = None
                    try:
                        if jp.is_file():
                            # Existing committed record found under exclusive claim -> immutable!
                            continue
                        try:
                            rec = run_single_episode(
                                env,
                                vlm_client=vlm_client,
                                task_name=task_name,
                                task_config=args.task_config,
                                seed=s,
                                model=args.model,
                                loop_mode=args.loop_mode,
                                vision_url=vision_url,
                                max_turns=args.max_turns,
                                max_tokens=args.max_tokens,
                                config_hash=cfg_hash,
                                code_revision_sha=code_rev,
                                run_config=run_cfg,
                                record_hud_dir=hud_dir,
                                verbose=args.verbose,
                            )
                            _atomic_write_json(jp, rec)
                            committed_rec = rec
                        except Exception as exc:
                            failures += 1
                            err_rec = {
                                "benchmark": "robotwin2",
                                "task_config": args.task_config,
                                "task_name": task_name,
                                "seed": int(s),
                                "model": args.model,
                                "loop_mode": args.loop_mode,
                                "config_hash": cfg_hash,
                                "code_revision_sha": code_rev,
                                "vision_identity_sha256": str(run_cfg["vision_identity_sha256"]),
                                "run_config": run_cfg,
                                "allow_sim_oracle": False,
                                "env_success": False,
                                "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc(),
                                "utc_finished": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            }
                            _atomic_write_json(jp, err_rec)
                            committed_err = str(exc)
                    finally:
                        _release_trial_claim(claim_fd, claim_path)

                    # Post-commit logging strictly OUTSIDE episode try/except so stdout errors
                    # can NEVER overwrite an already-committed episode grade!
                    try:
                        if committed_rec is not None:
                            status = "PASS" if committed_rec["env_success"] else "FAIL"
                            print(
                                f"[GPU {args.gpu_id}] {task_name} seed={s} -> {status} "
                                f"wall={committed_rec['wall_time_s']:.2f}s turns={committed_rec['turns']} "
                                f"steps={committed_rec['total_sim_steps']} reason={committed_rec['finish_reason']}",
                                flush=True,
                            )
                        elif committed_err is not None:
                            print(f"[GPU {args.gpu_id}] {task_name} seed={s} -> ERROR: {committed_err}", flush=True)
                    except Exception:
                        pass
            finally:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
    finally:
        close_fn = getattr(vlm_client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    return 0 if failures == 0 else 1


def load_and_reconcile_records(
    out_dir: Path,
    scheduled_trials: Sequence[Dict[str, Any]],
    expected_config_hash: str,
    *,
    expected_code_revision_sha: Optional[str] = None,
    expected_vision_identity_sha256: Optional[str] = None,
    expected_model: Optional[str] = None,
    expected_loop_mode: Optional[str] = None,
    expected_run_config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Reconcile saved episode JSONs strictly against the scheduled trial manifest and config_hash.

    - Rejects empty or duplicate scheduled trial manifests (`raise ValueError`).
    - Missing files are recorded in `missing_trials` (counted as failures in CR denominator).
    - Unreadable/corrupted/schema-invalid files (e.g. non-bool `env_success`, missing required
      fields, out-of-range step counts, mismatched metadata) are recorded in `unreadable_trials`
      (NEVER silently skipped or coerced!).
    - Config-hash mismatches or unscheduled stray files raise `ValueError` so runs from different
      models, loop modes, configs, vision servers, or code revisions can NEVER be merged.
    """
    if not scheduled_trials:
        raise ValueError("Cannot reconcile against an empty scheduled_trials manifest.")
    records: List[Dict[str, Any]] = []
    missing_trials: List[Dict[str, Any]] = []
    unreadable_trials: List[Dict[str, Any]] = []
    expected_paths: set[Path] = set()
    seen_keys: set[Tuple[str, str, int]] = set()

    for tr in scheduled_trials:
        tc = str(tr["task_config"])
        tn = str(tr["task_name"])
        sd_raw = tr["seed"]
        if type(sd_raw) is not int:
            raise ValueError(f"Non-integer seed in scheduled manifest: {tr!r}")
        sd = int(sd_raw)
        key = (tc, tn, sd)
        if key in seen_keys:
            raise ValueError(f"Duplicate scheduled trial key in manifest: {key}")
        seen_keys.add(key)

        jp = episode_json_path(out_dir, tc, tn, sd).resolve()
        expected_paths.add(jp)
        if not jp.is_file():
            missing_trials.append({"task_config": tc, "task_name": tn, "seed": sd})
            continue
        try:
            rec = _read_episode_json_strict(jp)
        except Exception as exc:
            unreadable_trials.append(
                {"task_config": tc, "task_name": tn, "seed": sd, "error": f"{type(exc).__name__}: {exc}"}
            )
            continue

        rec_hash = rec.get("config_hash")
        if expected_config_hash and (not isinstance(rec_hash, str) or rec_hash != expected_config_hash):
            raise ValueError(
                f"Config hash mismatch in {jp}: record has {rec_hash!r}, manifest expects {expected_config_hash!r}."
            )
        try:
            _validate_episode_record_schema(
                rec,
                expected_task_config=tc,
                expected_task_name=tn,
                expected_seed=sd,
                expected_config_hash=expected_config_hash,
                expected_code_revision_sha=expected_code_revision_sha,
                expected_vision_identity_sha256=expected_vision_identity_sha256,
                expected_model=expected_model,
                expected_loop_mode=expected_loop_mode,
                expected_run_config=expected_run_config,
            )
        except ValueError as exc:
            unreadable_trials.append(
                {"task_config": tc, "task_name": tn, "seed": sd, "error": f"SchemaError: {exc}"}
            )
            continue
        records.append(rec)

    ep_root = out_dir / "episodes"
    if ep_root.is_dir():
        stray = sorted(
            str(p.relative_to(out_dir))
            for p in ep_root.rglob("*.json")
            if p.resolve() not in expected_paths
        )
        if stray:
            raise ValueError(
                f"Unexpected unscheduled episode files in {out_dir}: {stray[:5]} (total {len(stray)}). "
                "Use a clean output directory per run manifest."
            )

    return records, missing_trials, unreadable_trials


def _manifest_path(out_dir: Path) -> Path:
    return out_dir / "run_manifest.json"


def _finalization_path(out_dir: Path) -> Path:
    return out_dir / "run_finalization.json"


def compute_episode_digests(
    out_dir: Path,
    scheduled_trials: Sequence[Dict[str, Any]],
) -> Dict[str, str]:
    """Compute deterministic SHA-256 byte digests of all committed scheduled episode JSONs."""
    digests: Dict[str, str] = {}
    for tr in scheduled_trials:
        tc = str(tr["task_config"])
        tname = str(tr["task_name"])
        seed = int(tr["seed"])
        jp = episode_json_path(out_dir, tc, tname, seed)
        if jp.is_file():
            key = f"{tc}/{tname}__seed{seed:03d}"
            digests[key] = hashlib.sha256(jp.read_bytes()).hexdigest()
    return dict(sorted(digests.items()))


def compute_finalization_sha256(payload: Dict[str, Any]) -> str:
    """Cryptographically bind run finalization provenance, worker outcomes, and episode byte digests."""
    core = {
        "benchmark": str(payload["benchmark"]),
        "config_hash": str(payload["config_hash"]),
        "code_revision_sha": str(payload["code_revision_sha"]),
        "schedule_sha256": str(payload["schedule_sha256"]),
        "diagnostic_only": bool(payload["diagnostic_only"]),
        "worker_receipts": list(payload["worker_receipts"]),
        "worker_failures": int(payload["worker_failures"]),
        "episode_digests": dict(payload["episode_digests"]),
    }
    raw = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_finalization_strict(
    out_dir: Path,
    *,
    expected_config_hash: str,
    expected_code_revision_sha: str,
    expected_schedule_sha256: str,
    expected_diagnostic_only: bool,
    scheduled_trials: Sequence[Dict[str, Any]],
    verify_episode_digests: bool = True,
) -> Dict[str, Any]:
    fp = _finalization_path(out_dir)
    if not fp.is_file():
        raise FileNotFoundError(
            f"Missing run finalization {fp}: cannot verify worker exit status or episode byte digests."
        )
    data = json.loads(fp.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Malformed run finalization {fp}: expected JSON object.")
    if data.get("benchmark") != "robotwin2":
        raise ValueError(f"Invalid benchmark in {fp}: {data.get('benchmark')!r}")
    if str(data.get("config_hash", "")) != str(expected_config_hash):
        raise ValueError(
            f"Finalization config_hash mismatch in {fp}: {data.get('config_hash')!r} != {expected_config_hash!r}"
        )
    if str(data.get("code_revision_sha", "")) != str(expected_code_revision_sha):
        raise ValueError(
            f"Finalization code_revision_sha mismatch in {fp}: {data.get('code_revision_sha')!r} != {expected_code_revision_sha!r}"
        )
    if str(data.get("schedule_sha256", "")) != str(expected_schedule_sha256):
        raise ValueError(
            f"Finalization schedule_sha256 mismatch in {fp}: {data.get('schedule_sha256')!r} != {expected_schedule_sha256!r}"
        )
    if type(data.get("diagnostic_only")) is not bool or data["diagnostic_only"] != bool(expected_diagnostic_only):
        raise ValueError(
            f"Finalization diagnostic_only mismatch in {fp}: {data.get('diagnostic_only')!r} != {expected_diagnostic_only!r}"
        )
    receipts = data.get("worker_receipts")
    if not isinstance(receipts, list) or not receipts:
        raise ValueError(f"Malformed worker_receipts in {fp}: must be a non-empty list.")
    computed_failures = 0
    for r in receipts:
        if (
            not isinstance(r, dict)
            or type(r.get("gpu_id")) is not int
            or type(r.get("returncode")) is not int
            or type(r.get("num_jobs")) is not int
            or r["num_jobs"] < 0
        ):
            raise ValueError(f"Malformed worker receipt in {fp}: {r!r}")
        if r["returncode"] != 0:
            computed_failures += 1
    wf = data.get("worker_failures")
    if type(wf) is not int or wf != computed_failures:
        raise ValueError(
            f"Tampered worker_failures in {fp}: recorded={wf!r} != receipts_nonzero={computed_failures}"
        )
    ep_digests = data.get("episode_digests")
    if not isinstance(ep_digests, dict):
        raise ValueError(f"Malformed episode_digests in {fp}: expected JSON object.")
    for k, v in ep_digests.items():
        if not isinstance(k, str) or not isinstance(v, str) or not _HEX64_RE.fullmatch(v):
            raise ValueError(f"Malformed episode digest entry in {fp}: {k!r}={v!r}")
    fin_sha = data.get("finalization_sha256")
    if not isinstance(fin_sha, str) or not _HEX64_RE.fullmatch(fin_sha):
        raise ValueError(f"Missing or malformed finalization_sha256 in {fp}.")
    if compute_finalization_sha256(data) != fin_sha:
        raise ValueError(f"Tampered run finalization {fp}: finalization_sha256 mismatch.")
    if verify_episode_digests:
        live_digests = compute_episode_digests(out_dir, scheduled_trials)
        if live_digests != ep_digests:
            raise ValueError(
                f"Episode file byte-digest mismatch against {fp}: committed episode JSONs were modified, added, or removed."
            )
    return data


def _write_run_finalization(
    out_dir: Path,
    *,
    config_hash: str,
    code_revision_sha: str,
    schedule_sha256: str,
    diagnostic_only: bool,
    scheduled_trials: Sequence[Dict[str, Any]],
    new_worker_receipts: Sequence[Dict[str, Any]],
    prior_receipts: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    combined_receipts: List[Dict[str, Any]] = [
        {
            "gpu_id": int(r["gpu_id"]),
            "returncode": int(r["returncode"]),
            "num_jobs": int(r["num_jobs"]),
        }
        for r in list(prior_receipts) + list(new_worker_receipts)
    ]
    worker_failures = sum(1 for r in combined_receipts if r["returncode"] != 0)
    episode_digests = compute_episode_digests(out_dir, scheduled_trials)
    payload: Dict[str, Any] = {
        "benchmark": "robotwin2",
        "config_hash": str(config_hash),
        "code_revision_sha": str(code_revision_sha),
        "schedule_sha256": str(schedule_sha256),
        "diagnostic_only": bool(diagnostic_only),
        "worker_receipts": combined_receipts,
        "worker_failures": int(worker_failures),
        "episode_digests": episode_digests,
    }
    payload["finalization_sha256"] = compute_finalization_sha256(payload)
    payload["utc_finalized"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    _atomic_write_json(_finalization_path(out_dir), payload)
    return payload


def _load_manifest_strict(out_dir: Path) -> Dict[str, Any]:
    mp = _manifest_path(out_dir)
    if not mp.is_file():
        raise FileNotFoundError(
            f"Missing run manifest {mp}: cannot verify scheduled denominator or config_hash."
        )
    data = json.loads(mp.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("scheduled_trials"), list)
        or not data.get("scheduled_trials")
        or not isinstance(data.get("config_hash"), str)
        or not data.get("config_hash")
        or not isinstance(data.get("run_config"), dict)
    ):
        raise ValueError(f"Malformed run manifest {mp}.")
    if compute_run_config_hash(data["run_config"]) != str(data["config_hash"]):
        raise ValueError(f"Tampered run manifest {mp}: run_config no longer hashes to config_hash.")
    expected_sched_sha = compute_schedule_sha256(data["scheduled_trials"])
    if str(data.get("schedule_sha256", "")) != expected_sched_sha:
        raise ValueError(f"Tampered run manifest {mp}: schedule_sha256 mismatch.")
    return data


def _validate_or_write_manifest(
    out_dir: Path,
    *,
    run_config: Dict[str, Any],
    config_hash: str,
    code_revision_sha: str,
    scheduled_trials: List[Dict[str, Any]],
    resume: bool,
) -> None:
    mp = _manifest_path(out_dir)
    sched_sha = compute_schedule_sha256(scheduled_trials)
    lock_path = out_dir / ".claims" / "manifest.lock"
    lock_fd = _acquire_trial_claim(lock_path)
    try:
        if mp.is_file():
            prev = _load_manifest_strict(out_dir)
            if bool(prev.get("run_config", {}).get("diagnostic_only", False)) or bool(run_config.get("diagnostic_only", False)):
                raise ValueError(
                    f"Output dir {out_dir} is diagnostic_only (unattested vision); --resume and merging are FORBIDDEN."
                )
            prev_hash = str(prev.get("config_hash", ""))
            prev_sched_sha = str(prev.get("schedule_sha256", ""))
            if prev_hash != config_hash or prev_sched_sha != sched_sha or prev.get("scheduled_trials") != scheduled_trials:
                raise ValueError(
                    f"Output dir {out_dir} already contains a DIFFERENT run manifest "
                    f"(existing config_hash={prev_hash!r}, sched={prev_sched_sha!r} vs "
                    f"current config_hash={config_hash!r}, sched={sched_sha!r}). "
                    "Use a clean output directory instead of merging runs."
                )
            if not resume:
                raise ValueError(
                    f"Output dir {out_dir} already contains run_manifest.json; pass --resume to continue "
                    "this exact manifest or choose a clean output directory."
                )
            return

        ep_root = out_dir / "episodes"
        if ep_root.is_dir() and any(ep_root.rglob("*.json")):
            raise ValueError(
                f"Output dir {out_dir} contains pre-existing episode JSONs without run_manifest.json; "
                "refusing to merge unverified records."
            )

        _atomic_write_json(
            mp,
            {
                "benchmark": "robotwin2",
                "config_hash": config_hash,
                "code_revision_sha": code_revision_sha,
                "vision_identity_sha256": str(run_config.get("vision_identity_sha256", "")),
                "diagnostic_only": bool(run_config.get("diagnostic_only", False)),
                "schedule_sha256": sched_sha,
                "run_config": run_config,
                "scheduled_trials": scheduled_trials,
                "utc_created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            },
        )
    finally:
        _release_trial_claim(lock_fd, lock_path)


def _coordinator_lock_path(out_dir: Path) -> Path:
    return out_dir / ".coordinator.lock"


def _acquire_coordinator_lock(out_dir: Path) -> Tuple[int, Path]:
    """Acquire exclusive per-output-dir coordinator lock (O_CREAT|O_EXCL + non-blocking flock)."""
    lock_path = _coordinator_lock_path(out_dir)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(fd, f"pid={os.getpid()}\n".encode("ascii"))
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            lock_path.unlink()
        except OSError:
            pass
        raise
    return fd, lock_path


def _release_coordinator_lock(fd: int, lock_path: Path) -> None:
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass
    try:
        lock_path.unlink()
    except OSError:
        pass


def run_coordinator(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    coord_fd, coord_lock_path = _acquire_coordinator_lock(out_dir)
    try:
        return _run_coordinator_locked(args, out_dir)
    finally:
        _release_coordinator_lock(coord_fd, coord_lock_path)


def _run_coordinator_locked(args: argparse.Namespace, out_dir: Path) -> int:
    if args.recompute_report:
        manifest = _load_manifest_strict(out_dir)
        sched = list(manifest["scheduled_trials"])
        cfg_hash = str(manifest["config_hash"])
        code_rev = str(manifest.get("code_revision_sha", ""))
        sched_sha = str(manifest["schedule_sha256"])
        m_cfg = manifest["run_config"]
        m_diag = bool(m_cfg.get("diagnostic_only", False))
        m_vmode = str(m_cfg.get("vision_identity", {}).get("verification_mode", ""))
        finalization = _load_finalization_strict(
            out_dir,
            expected_config_hash=cfg_hash,
            expected_code_revision_sha=code_rev,
            expected_schedule_sha256=sched_sha,
            expected_diagnostic_only=m_diag,
            scheduled_trials=sched,
            verify_episode_digests=True,
        )
        recs, missing, unreadable = load_and_reconcile_records(
            out_dir,
            sched,
            cfg_hash,
            expected_code_revision_sha=code_rev,
            expected_vision_identity_sha256=str(m_cfg.get("vision_identity_sha256", "")),
            expected_model=str(m_cfg.get("model", "")),
            expected_loop_mode=str(m_cfg.get("loop_mode", "")),
            expected_run_config=m_cfg,
        )
        summary = write_summary_and_report(
            out_dir,
            recs,
            scheduled_trials=sched,
            missing_trials=missing,
            unreadable_trials=unreadable,
            config_hash=cfg_hash,
            code_revision_sha=code_rev,
            diagnostic_only=m_diag,
            vision_verification_mode=m_vmode,
            worker_failures=int(finalization["worker_failures"]),
        )
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if summary["complete"] else 1

    repo = resolve_robotwin_repo(args.robotwin_repo)
    tasks = resolve_tasks(args.tasks, str(repo))
    seeds = parse_int_list(args.seeds)
    gpus = parse_int_list(args.gpus)

    diagnostic_only = bool(getattr(args, "diagnostic_unattested_vision", False))
    expected_weights_sha = getattr(args, "expected_vision_weights_sha256", None)
    if args.resume:
        raise RuntimeError(
            "Scored --resume is disabled for strict single-pass grading integrity; use a fresh output directory."
        )
    if _manifest_path(out_dir).exists() or _finalization_path(out_dir).exists():
        raise FileExistsError(
            f"Output dir {out_dir} already contains run artifacts; use a fresh output directory."
        )
    ep_root_pre = out_dir / "episodes"
    if ep_root_pre.is_dir() and any(ep_root_pre.rglob("*.json")):
        raise FileExistsError(
            f"Output dir {out_dir} already contains episode JSON(s); use a fresh output directory."
        )
    vision_identity = resolve_vision_identity_for_gpus(
        gpus,
        vision_base_port=args.vision_base_port,
        vision_server_url=args.vision_server_url,
        require_attestation=(not diagnostic_only),
        expected_weights_sha256=expected_weights_sha,
    )
    v_mode = str(vision_identity.get("verification_mode", ""))
    code_rev = compute_code_revision_sha(
        SRC_DIR,
        robotwin_repo=repo,
        task_config=args.task_config,
        tasks=tasks,
    )
    run_cfg = build_run_config(
        task_config=args.task_config,
        model=args.model,
        loop_mode=args.loop_mode,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        code_revision_sha=code_rev,
        vision_identity=vision_identity,
        diagnostic_only=diagnostic_only,
    )
    cfg_hash = compute_run_config_hash(run_cfg)
    scheduled_trials = build_scheduled_trials(args.task_config, tasks, seeds)
    sched_sha = compute_schedule_sha256(scheduled_trials)
    _validate_or_write_manifest(
        out_dir,
        run_config=run_cfg,
        config_hash=cfg_hash,
        code_revision_sha=code_rev,
        scheduled_trials=scheduled_trials,
        resume=bool(args.resume),
    )

    reconcile_kw = dict(
        expected_code_revision_sha=code_rev,
        expected_vision_identity_sha256=str(run_cfg["vision_identity_sha256"]),
        expected_model=args.model,
        expected_loop_mode=args.loop_mode,
        expected_run_config=run_cfg,
    )

    prior_receipts: List[Dict[str, Any]] = []
    if args.resume:
        fin_path = _finalization_path(out_dir)
        ep_root = out_dir / "episodes"
        has_existing_eps = ep_root.is_dir() and any(ep_root.rglob("*.json"))
        if fin_path.is_file():
            prior_fin = _load_finalization_strict(
                out_dir,
                expected_config_hash=cfg_hash,
                expected_code_revision_sha=code_rev,
                expected_schedule_sha256=sched_sha,
                expected_diagnostic_only=diagnostic_only,
                scheduled_trials=scheduled_trials,
                verify_episode_digests=True,
            )
            prior_receipts = list(prior_fin["worker_receipts"])
        elif has_existing_eps:
            raise FileNotFoundError(
                f"Unfinalized output directory {out_dir}: found existing episode JSON(s) without "
                "a verified run_finalization.json; refusing scored --resume."
            )

    all_jobs: List[Dict[str, Any]] = []
    for tr in scheduled_trials:
        t = str(tr["task_name"])
        s = int(tr["seed"])
        jp = episode_json_path(out_dir, args.task_config, t, s)
        if args.resume and jp.is_file():
            prev = _read_episode_json_strict(jp)
            _validate_episode_record_schema(
                prev,
                expected_task_config=args.task_config,
                expected_task_name=t,
                expected_seed=s,
                expected_config_hash=cfg_hash,
                **reconcile_kw,
            )
            # Strict resume immutability (#490 B1): never silently re-queue/overwrite any attempted episode!
            continue
        all_jobs.append({"task_name": t, "seed": s})

    if not all_jobs:
        # Strict finalization verification (#548 B1): no-work --resume MUST preserve existing
        # run_finalization.json (worker_failures & episode_digests) unchanged and NEVER reset worker_failures=0!
        finalization = _load_finalization_strict(
            out_dir,
            expected_config_hash=cfg_hash,
            expected_code_revision_sha=code_rev,
            expected_schedule_sha256=sched_sha,
            expected_diagnostic_only=diagnostic_only,
            scheduled_trials=scheduled_trials,
            verify_episode_digests=True,
        )
        recs, missing, unreadable = load_and_reconcile_records(out_dir, scheduled_trials, cfg_hash, **reconcile_kw)
        summary = write_summary_and_report(
            out_dir,
            recs,
            scheduled_trials=scheduled_trials,
            missing_trials=missing,
            unreadable_trials=unreadable,
            config_hash=cfg_hash,
            code_revision_sha=code_rev,
            diagnostic_only=diagnostic_only,
            vision_verification_mode=v_mode,
            worker_failures=int(finalization["worker_failures"]),
        )
        print(
            f"[eval_robotwin] All scheduled episodes already complete. "
            f"CR={summary['successes']}/{summary['scheduled_episodes']} ({summary['completion_rate_pct']:.2f}%) "
            f"eligible={summary['benchmark_eligible']} worker_failures={summary['worker_failures']}",
            flush=True,
        )
        return 0 if summary["complete"] else 1

    # Round-robin shard by task so each worker keeps tasks grouped cleanly
    task_to_jobs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for j in all_jobs:
        task_to_jobs[j["task_name"]].append(j)
    shards: List[List[Dict[str, Any]]] = [[] for _ in gpus]
    for idx, tname in enumerate(sorted(task_to_jobs.keys())):
        shards[idx % len(gpus)].extend(task_to_jobs[tname])

    # Single-GPU inline execution avoids extra subprocess overhead on 1-GPU smokes
    if len(gpus) == 1:
        g = gpus[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
        jobs_file = out_dir / f"_worker_gpu{g}.json"
        _atomic_write_json(jobs_file, shards[0])
        args.gpu_id = g
        args.jobs_json = str(jobs_file)
        args.config_hash = cfg_hash
        args.code_revision_sha = code_rev
        # Pre-commit in-progress receipt BEFORE running workers so even hard crash/SIGKILL leaves a failed finalization
        _write_run_finalization(
            out_dir,
            config_hash=cfg_hash,
            code_revision_sha=code_rev,
            schedule_sha256=sched_sha,
            diagnostic_only=diagnostic_only,
            scheduled_trials=scheduled_trials,
            new_worker_receipts=[{"gpu_id": int(g), "returncode": -1, "num_jobs": len(shards[0])}],
            prior_receipts=prior_receipts,
        )
        rc = 1
        try:
            rc = int(_run_worker_jobs(args))
        except BaseException:
            rc = 1
            raise
        finally:
            finalization = _write_run_finalization(
                out_dir,
                config_hash=cfg_hash,
                code_revision_sha=code_rev,
                schedule_sha256=sched_sha,
                diagnostic_only=diagnostic_only,
                scheduled_trials=scheduled_trials,
                new_worker_receipts=[{"gpu_id": int(g), "returncode": int(rc), "num_jobs": len(shards[0])}],
                prior_receipts=prior_receipts,
            )
        recs, missing, unreadable = load_and_reconcile_records(out_dir, scheduled_trials, cfg_hash, **reconcile_kw)
        summary = write_summary_and_report(
            out_dir,
            recs,
            scheduled_trials=scheduled_trials,
            missing_trials=missing,
            unreadable_trials=unreadable,
            config_hash=cfg_hash,
            code_revision_sha=code_rev,
            diagnostic_only=diagnostic_only,
            vision_verification_mode=v_mode,
            worker_failures=int(finalization["worker_failures"]),
        )
        tag = ("DIAGNOSTIC_DONE" if diagnostic_only else "DONE") if summary["complete"] else "INCOMPLETE/FAILED"
        print(
            f"[eval_robotwin] {tag} CR={summary['successes']}/{summary['scheduled_episodes']} "
            f"({summary['completion_rate_pct']:.2f}%) avg_wall={summary['avg_wall_s']:.2f}s "
            f"eligible={summary['benchmark_eligible']} errors={summary['error_episodes']} "
            f"missing={summary['missing_episodes']} unreadable={summary['unreadable_episodes']} "
            f"worker_failures={summary['worker_failures']}",
            flush=True,
        )
        return 0 if summary["complete"] else 1

    active_shards = [(g, shard) for g, shard in zip(gpus, shards) if shard]
    # Pre-commit in-progress worker receipts BEFORE spawning subprocesses (crash-safe on SIGKILL/exception)
    _write_run_finalization(
        out_dir,
        config_hash=cfg_hash,
        code_revision_sha=code_rev,
        schedule_sha256=sched_sha,
        diagnostic_only=diagnostic_only,
        scheduled_trials=scheduled_trials,
        new_worker_receipts=[{"gpu_id": int(g), "returncode": -1, "num_jobs": len(shard)} for g, shard in active_shards],
        prior_receipts=prior_receipts,
    )

    procs: List[Tuple[int, int, subprocess.Popen, Any]] = []
    bad_workers: List[Tuple[int, int]] = []
    new_worker_receipts: List[Dict[str, Any]] = []
    try:
        for g, shard in active_shards:
            jobs_file = out_dir / f"_worker_gpu{g}.json"
            _atomic_write_json(jobs_file, shard)
            env_w = os.environ.copy()
            env_w["CUDA_VISIBLE_DEVICES"] = str(g)
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--worker-mode",
                "--gpu-id",
                str(g),
                "--jobs-json",
                str(jobs_file),
                "--task-config",
                args.task_config,
                "--robotwin-repo",
                str(repo),
                "--model",
                args.model,
                "--loop-mode",
                args.loop_mode,
                "--vision-base-port",
                str(args.vision_base_port),
                "--max-turns",
                str(args.max_turns),
                "--max-tokens",
                str(args.max_tokens),
                "--config-hash",
                cfg_hash,
                "--code-revision-sha",
                code_rev,
                "--output-dir",
                str(out_dir),
            ]
            if args.vision_server_url:
                cmd.extend(["--vision-server-url", args.vision_server_url])
            if args.resume:
                cmd.append("--resume")
            if args.record_hud:
                cmd.append("--record-hud")
            if args.verbose:
                cmd.append("--verbose")
            if diagnostic_only:
                cmd.append("--diagnostic-unattested-vision")
            if expected_weights_sha:
                cmd.extend(["--expected-vision-weights-sha256", str(expected_weights_sha)])
            log_f = open(out_dir / f"worker_gpu{g}.log", "w", encoding="utf-8")
            p = subprocess.Popen(cmd, env=env_w, stdout=log_f, stderr=subprocess.STDOUT)
            procs.append((g, len(shard), p, log_f))
            print(f"[eval_robotwin] Launched GPU {g} worker pid={p.pid} ({len(shard)} eps)", flush=True)

        for g, n_jobs, p, _ in procs:
            rc = p.wait()
            new_worker_receipts.append({"gpu_id": int(g), "returncode": int(rc), "num_jobs": int(n_jobs)})
            if rc != 0:
                bad_workers.append((g, rc))
    except BaseException:
        # Record incomplete/failed receipts for any unwaited or unspawned workers before propagating
        recorded_gpus = {int(r["gpu_id"]) for r in new_worker_receipts}
        for g, n_jobs, p, _ in procs:
            if int(g) not in recorded_gpus:
                try:
                    p.terminate()
                    p.wait(timeout=5)
                except Exception:
                    pass
                rc_val = p.poll()
                new_worker_receipts.append(
                    {"gpu_id": int(g), "returncode": int(rc_val) if (rc_val is not None and rc_val != 0) else -1, "num_jobs": int(n_jobs)}
                )
                recorded_gpus.add(int(g))
        for g, shard in active_shards:
            if int(g) not in recorded_gpus:
                new_worker_receipts.append({"gpu_id": int(g), "returncode": -1, "num_jobs": len(shard)})
        _write_run_finalization(
            out_dir,
            config_hash=cfg_hash,
            code_revision_sha=code_rev,
            schedule_sha256=sched_sha,
            diagnostic_only=diagnostic_only,
            scheduled_trials=scheduled_trials,
            new_worker_receipts=new_worker_receipts,
            prior_receipts=prior_receipts,
        )
        raise
    finally:
        for _, _, _, log_f in procs:
            try:
                log_f.close()
            except Exception:
                pass

    finalization = _write_run_finalization(
        out_dir,
        config_hash=cfg_hash,
        code_revision_sha=code_rev,
        schedule_sha256=sched_sha,
        diagnostic_only=diagnostic_only,
        scheduled_trials=scheduled_trials,
        new_worker_receipts=new_worker_receipts,
        prior_receipts=prior_receipts,
    )
    recs, missing, unreadable = load_and_reconcile_records(out_dir, scheduled_trials, cfg_hash, **reconcile_kw)
    summary = write_summary_and_report(
        out_dir,
        recs,
        scheduled_trials=scheduled_trials,
        missing_trials=missing,
        unreadable_trials=unreadable,
        config_hash=cfg_hash,
        code_revision_sha=code_rev,
        diagnostic_only=diagnostic_only,
        vision_verification_mode=v_mode,
        worker_failures=int(finalization["worker_failures"]),
    )
    tag = ("DIAGNOSTIC_DONE" if diagnostic_only else "DONE") if summary["complete"] else "INCOMPLETE/FAILED"
    print(
        f"[eval_robotwin] {tag} CR={summary['successes']}/{summary['scheduled_episodes']} "
        f"({summary['completion_rate_pct']:.2f}%) avg_wall={summary['avg_wall_s']:.2f}s "
        f"eligible={summary['benchmark_eligible']} errors={summary['error_episodes']} "
        f"missing={summary['missing_episodes']} unreadable={summary['unreadable_episodes']} "
        f"bad_workers={bad_workers}",
        flush=True,
    )
    return 0 if summary["complete"] else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Skydive-RUA Zero-Oracle RoboTwin 2.0 Evaluator")
    p.add_argument("--tasks", default="auto", help="Task list: 'auto' (16 core), 'all' (50), or comma-separated names")
    p.add_argument("--seeds", default="0", help="Seed range or CSV (e.g. '0', '0-2', '0,1,2')")
    p.add_argument("--task-config", default="demo_clean", help="RoboTwin task config (demo_clean / demo_randomized)")
    p.add_argument("--robotwin-repo", default=None, help="Path to RoboTwin repo (or set ROBOTWIN_REPO_DIR)")
    p.add_argument("--model", default="openai/gpt-6.2-astra", help="VLM model name")
    p.add_argument("--loop-mode", default="streaming_v4", choices=("streaming_v4", "async_3clock"))
    p.add_argument("--gpus", default="0", help="GPU IDs (e.g. '0', '0-7', '0,1,2,3')")
    p.add_argument("--vision-base-port", type=int, default=18900, help="Base port for per-GPU SAM 3 fleet")
    p.add_argument("--vision-server-url", default=None, help="Optional single shared SAM 3 server URL")
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=1000)
    p.add_argument("--output-dir", default="outputs/robotwin")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--recompute-report", action="store_true")
    p.add_argument("--record-hud", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--diagnostic-unattested-vision",
        action="store_true",
        help="Allow unverified /health vision endpoints (marks run diagnostic_only, ineligible, & forbids --resume).",
    )
    p.add_argument(
        "--expected-vision-weights-sha256",
        default=None,
        help="Optional 64-hex SHA-256 pin for vision server weights_sha256.",
    )
    # Internal worker args
    p.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--gpu-id", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--jobs-json", default=None, help=argparse.SUPPRESS)
    p.add_argument("--config-hash", default="", help=argparse.SUPPRESS)
    p.add_argument("--code-revision-sha", default="", help=argparse.SUPPRESS)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker_mode:
        raise SystemExit(_run_worker_jobs(args))
    raise SystemExit(run_coordinator(args))


if __name__ == "__main__":
    main()

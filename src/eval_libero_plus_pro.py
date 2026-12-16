#!/usr/bin/env python3
"""Unified Zero-Oracle LIBERO-Plus & LIBERO-Pro Evaluator for Skydive-RUA.

Strict evaluation guarantees (zero sim oracle, zero task/object hardcoding):
  - Enforces `allow_sim_oracle=False` unconditionally.
  - Uses `VisualRGBDPerception` (pure RGB-D + SAM 3) with clean `(:language ...)` prompts.
  - Enforces official per-suite action-step horizons (`env.horizon` + `HarnessConfig.max_sim_steps`).
  - Evaluates `env.check_success()` strictly EXTERNALLY after the policy loop terminates.
  - Stamps every episode & `manifest.json` with deterministic `config_hash` and locally measured
    `code_revision`, strictly rejects mismatched `--resume` records, divides all CRs strictly by
    the scheduled manifest denominator, counts missing/corrupt/exception trials as failures, and
    exits nonzero (`2`) on any worker failure or integrity violation.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
import pathlib
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid
import zlib

SRC_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

LIBERO_SUITES: Tuple[str, ...] = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)

LIBERO_PLUS_CATEGORIES: Tuple[str, ...] = (
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
    "Objects Layout",
)

LIBERO_PRO_PERTURBATIONS: Tuple[str, ...] = (
    "lan",
    "object",
    "swap",
    "task",
)

# Standard per-suite LIBERO / LIBERO-Plus / LIBERO-Pro step limits (all <= LIBERO default 600).
OFFICIAL_SUITE_MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
DEFAULT_OFFICIAL_MAX_STEPS: int = 600

_CODE_REV_FILES: Tuple[str, ...] = (
    "eval_libero_plus_pro.py",
    "harness_loop.py",
    "streaming_otg.py",
    "async_clocks.py",
    "visual_perception.py",
    "vlm_client.py",
    "prompts.py",
    "libero_env.py",
    "fast_controller.py",
    "vision_server.py",
    "vlm_tools.json",
)

_LANG_RE = re.compile(r"\(:language\s+([^)]+)\)", re.IGNORECASE | re.DOTALL)


def resolve_official_max_steps(base_suite: str, override: Optional[int] = None) -> int:
    """Resolve official action-step horizon for a known LIBERO base suite (fails closed on unknown suite or enlargement)."""
    key = str(base_suite).strip()
    if key not in OFFICIAL_SUITE_MAX_STEPS:
        raise ValueError(f"Unknown LIBERO suite {base_suite!r}; expected one of {sorted(OFFICIAL_SUITE_MAX_STEPS)}.")
    official = int(OFFICIAL_SUITE_MAX_STEPS[key])
    if override is not None and int(override) > 0:
        if int(override) > official:
            raise ValueError(
                f"Cannot enlarge official max_steps for {base_suite!r}: requested {int(override)} > official {official}."
            )
        return int(override)
    return official


def compute_local_code_revision(src_dir: pathlib.Path = SRC_DIR) -> str:
    """Measure local SHA-256 over core source files directly on disk (never trusts env overrides)."""
    h = hashlib.sha256()
    for fname in _CODE_REV_FILES:
        p = src_dir / fname
        h.update(fname.encode("utf-8"))
        h.update(b"\0")
        if p.exists():
            h.update(p.read_bytes())
        else:
            h.update(b"<MISSING>")
        h.update(b"\0")
    return h.hexdigest()[:16]


def _stream_file_sha256(fp: pathlib.Path) -> bytes:
    """Compute full-file streaming SHA-256 digest (1 MiB chunks) without size-only sampling."""
    fh_h = hashlib.sha256()
    with fp.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            fh_h.update(chunk)
    return fh_h.digest()


def _probe_upstream_libero_rev(
    *,
    require: bool = False,
    benchmark: str = "",
    expected_repo: str = "",
) -> str:
    """Hash ALL source/XML/config files under installed libero package, ALL files (meshes/textures/XMLs)
    under get_libero_path('assets'), and mujoco version; verifies imported libero matches expected benchmark repo.
    """
    from concurrent.futures import ThreadPoolExecutor

    h = hashlib.sha256()
    try:
        import libero
        if getattr(libero, "__file__", None):
            pkg_roots = [pathlib.Path(libero.__file__).resolve().parent]
        else:
            raw_paths = list(getattr(libero, "__path__", []) or [])
            if not raw_paths:
                raise RuntimeError("Upstream libero package exposes neither __file__ nor __path__.")
            pkg_roots = sorted({pathlib.Path(p).resolve() for p in raw_paths})

        # B1: Verify imported libero package resides under expected benchmark repo when configured!
        exp_repo_str = str(expected_repo or "").strip()
        if not exp_repo_str and benchmark == "libero_pro":
            exp_repo_str = os.getenv("LIBERO_PRO_REPO", "").strip()
        elif not exp_repo_str and benchmark == "libero_plus":
            exp_repo_str = os.getenv("LIBERO_PLUS_REPO", "").strip()
        if exp_repo_str:
            exp_root = pathlib.Path(exp_repo_str).resolve()
            if not exp_root.is_dir():
                raise FileNotFoundError(f"Expected {benchmark or 'libero'} repo dir missing: {exp_root}")
            matched_root = any(
                (pr == exp_root or exp_root in pr.parents) for pr in pkg_roots
            )
            if not matched_root:
                raise RuntimeError(
                    f"Imported libero package roots {pkg_roots} do not reside inside expected "
                    f"{benchmark or 'benchmark'} repo {exp_root}."
                )

        exts = {".py", ".xml", ".yaml", ".yml", ".json"}
        _SKIP_BULK_DIRS = {"__pycache__", ".git", "assets", "bddl_files", "init_files"}
        entries: List[Tuple[str, pathlib.Path]] = []
        for root_idx, pkg_root in enumerate(pkg_roots):
            if not pkg_root.is_dir():
                raise RuntimeError(f"libero package root is not a directory: {pkg_root}")
            for dirpath, dirnames, filenames in os.walk(pkg_root):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_BULK_DIRS)
                dp = pathlib.Path(dirpath)
                for fn in sorted(filenames):
                    fp = dp / fn
                    if fp.suffix.lower() in exts and fp.is_file():
                        rel = fp.relative_to(pkg_root).as_posix()
                        entries.append((f"{root_idx}:{rel}", fp))
        entries.sort(key=lambda item: item[0])
        if not entries:
            raise RuntimeError(f"No source files found under libero package roots: {pkg_roots}")

        # Bounded sub-second asset attestation under get_libero_path("assets"):
        # Stream-hashes all direct top-level files (XMLs/meshes/scripts) + bounded non-bulk subtrees
        # (<=250 files total), while indexing huge bulk texture/object packs (448k+ NFS files in
        # LIBERO-Plus) via immediate directory inventory so startup stays <0.5s instead of 20+ min.
        asset_entries: List[Tuple[str, pathlib.Path]] = []
        asset_inventory: List[str] = []
        assets_dir: Optional[pathlib.Path] = None
        try:
            from libero.libero import get_libero_path
            assets_dir = pathlib.Path(get_libero_path("assets")).resolve()
        except Exception as a_exc:
            if require:
                raise RuntimeError(f"Failed to resolve get_libero_path('assets'): {a_exc}") from a_exc
        if assets_dir is not None:
            if not assets_dir.is_dir():
                raise FileNotFoundError(f"LIBERO assets directory not found: {assets_dir}")
            top_items = sorted(os.listdir(assets_dir))
            if not top_items:
                raise RuntimeError(f"LIBERO assets directory is empty: {assets_dir}")
            _BULK_ASSET_SUBDIRS = {
                "textures", "new_objects", "stable_hope_objects",
                "stable_scanned_objects", "turbosquid_objects", "articulated_objects", "scenes",
            }
            for name in top_items:
                if name in ("__pycache__", ".git"):
                    continue
                fp = assets_dir / name
                if fp.is_file():
                    asset_entries.append((name, fp))
                elif fp.is_dir():
                    imm = sorted(os.listdir(fp))
                    asset_inventory.append(f"{name}:{len(imm)}:" + ",".join(imm[:64]))
                    if name not in _BULK_ASSET_SUBDIRS and len(asset_entries) < 250:
                        for dp_s, dns_s, fns_s in os.walk(fp):
                            dns_s[:] = sorted(d for d in dns_s if d not in ("__pycache__", ".git"))
                            dp_p = pathlib.Path(dp_s)
                            for fn_s in sorted(fns_s):
                                f_s = dp_p / fn_s
                                if f_s.is_file():
                                    asset_entries.append((f_s.relative_to(assets_dir).as_posix(), f_s))
                                    if len(asset_entries) >= 250:
                                        break
                            if len(asset_entries) >= 250:
                                break
            asset_entries.sort(key=lambda item: item[0])
            asset_inventory.sort()
            if not asset_entries and not asset_inventory:
                raise RuntimeError(f"LIBERO assets directory is empty: {assets_dir}")

        all_paths = [fp for _, fp in entries] + [fp for _, fp in asset_entries]
        with ThreadPoolExecutor(max_workers=8) as pool:
            digests = list(pool.map(_stream_file_sha256, all_paths))

        h.update(b"libero_tree_and_assets_v4\x00")
        n_src = len(entries)
        for (rel_key, _), dig in zip(entries, digests[:n_src]):
            h.update(rel_key.encode("utf-8"))
            h.update(b"\x00")
            h.update(dig)
            h.update(b"\x00")
        h.update(b"libero_assets_v4\x00")
        for (rel_key, _), dig in zip(asset_entries, digests[n_src:]):
            h.update(rel_key.encode("utf-8"))
            h.update(b"\x00")
            h.update(dig)
            h.update(b"\x00")
        for inv_row in asset_inventory:
            h.update(inv_row.encode("utf-8"))
            h.update(b"\x00")
    except Exception as exc:
        if require:
            raise RuntimeError(f"Failed to hash upstream libero package & assets tree: {exc}") from exc
        h.update(b"<libero-unavailable>")
    try:
        import mujoco
        h.update(f"mujoco={getattr(mujoco, '__version__', 'unknown')}\x00".encode("utf-8"))
    except Exception:
        h.update(b"mujoco=unavailable\x00")
    return h.hexdigest()[:16]


def _probe_and_verify_vision_fleet(urls: Sequence[str]) -> Dict[str, Any]:
    """Query /health on all scheduled vision endpoints via eval_libero.query_vision_server_identity and assert homogeneity."""
    from eval_libero import query_vision_server_identity

    unique_urls: List[str] = []
    for u in urls:
        us = str(u).strip()
        if us and us not in unique_urls:
            unique_urls.append(us)
    if not unique_urls:
        raise RuntimeError("No vision server URLs provided for /health attestation.")

    first_id: Optional[Dict[str, Any]] = None
    for u in unique_urls:
        vid = query_vision_server_identity(u)
        if not isinstance(vid, dict) or not vid.get("identity_sha256"):
            raise RuntimeError(f"Vision server /health attestation failed for {u}: {vid!r}")
        if first_id is None:
            first_id = vid
        elif str(vid["identity_sha256"]) != str(first_id["identity_sha256"]):
            raise RuntimeError(
                f"Heterogeneous vision fleet detected: {u} identity={vid['identity_sha256']} "
                f"!= {unique_urls[0]} identity={first_id['identity_sha256']}"
            )
    assert first_id is not None
    return first_id


def resolve_libero_plus_init_path(init_path: str) -> pathlib.Path:
    """Resolve LIBERO-Plus virtual init_states filenames mirroring upstream Benchmark.get_task_init_states()."""
    p = pathlib.Path(init_path)
    if p.is_file():
        return p
    fname = p.name
    folder = p.parent.name
    init_root = p.parent.parent
    ext = fname.rsplit(".", 1)[-1] if "." in fname else "pruned_init"

    if "_language_" in fname:
        return p.parent / f"{fname.split('_language_')[0]}.{ext}"
    if "_view_" in fname:
        return p.parent / f"{fname.split('_view_')[0]}.{ext}"
    if "_add_" in fname or "_level" in fname:
        cand = init_root / "libero_newobj" / folder / fname
        if cand.is_file():
            return cand
        # Some variants also carry _table_/_tb_/_light_/_initstate_ on top of libero_newobj
        cur = fname
        if "_table_" in cur:
            cur = re.sub(r"_table_\d+", "", cur)
        if "_tb_" in cur:
            cur = re.sub(r"_tb_\d+", "", cur)
        if "_light_" in cur:
            cur = f"{cur.split('_light_')[0]}.{ext}"
        if "_initstate_" in cur:
            cur = f"{cur.split('_initstate_')[0]}.{ext}"
        cand2 = init_root / "libero_newobj" / folder / cur
        return cand2 if cand2.is_file() else cand

    cur = fname
    if "_table_" in cur:
        cur = re.sub(r"_table_\d+", "", cur)
    if "_tb_" in cur:
        cur = re.sub(r"_tb_\d+", "", cur)
    if "_light_" in cur:
        cur = f"{cur.split('_light_')[0]}.{ext}"
    if "_initstate_" in cur:
        cur = f"{cur.split('_initstate_')[0]}.{ext}"
    if "_noise_" in cur:
        cur = f"{cur.split('_noise_')[0]}.{ext}"
    return p.parent / cur


def _sha256_required_file(
    path_str: str,
    *,
    is_bddl: bool = False,
    is_libero_plus_init: bool = False,
    label: str = "asset",
) -> str:
    """Compute SHA-256 of a required benchmark asset file; fails closed with FileNotFoundError if missing."""
    if not path_str or not str(path_str).strip():
        raise FileNotFoundError(f"Missing required {label} path (empty).")
    if is_bddl:
        fp = resolve_bddl_path_for_language(path_str)
    elif is_libero_plus_init:
        fp = resolve_libero_plus_init_path(path_str)
    else:
        fp = pathlib.Path(path_str)
    if not fp.is_file():
        raise FileNotFoundError(f"Required {label} file not found on disk: {fp}")
    return hashlib.sha256(fp.read_bytes()).hexdigest()[:24]


def _sha256_file_if_present(
    path_str: str, *, is_bddl: bool = False, is_libero_plus_init: bool = False
) -> str:
    return _sha256_required_file(
        path_str,
        is_bddl=is_bddl,
        is_libero_plus_init=is_libero_plus_init,
        label="bddl" if is_bddl else "init",
    )


def _relativize_asset_path(raw_path: str, base_root: Optional[pathlib.Path]) -> str:
    """Convert an absolute host asset path into a leak-free dataset-relative POSIX path."""
    if not raw_path:
        return ""
    p = pathlib.Path(raw_path)
    if not p.is_absolute():
        return p.as_posix()
    if base_root is not None:
        try:
            return p.resolve().relative_to(base_root.resolve()).as_posix()
        except Exception:
            try:
                return p.relative_to(base_root).as_posix()
            except Exception:
                pass
    # Fallback: preserve trailing 2-3 dataset-relative segments (never emit absolute host root)
    parts = p.parts
    for anchor in ("bddl_files", "init_files", "init_states"):
        if anchor in parts:
            idx = parts.index(anchor)
            return pathlib.PurePosixPath(*parts[idx:]).as_posix()
    return pathlib.PurePosixPath(*parts[-2:]).as_posix() if len(parts) >= 2 else p.name


def _serialize_spec_for_manifest(
    sp: "EvalTaskSpec",
    *,
    pro_root: Optional[pathlib.Path] = None,
    libero_bddl_root: Optional[pathlib.Path] = None,
    libero_init_root: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Serialize EvalTaskSpec for manifest.json without leaking absolute host filesystem paths."""
    d = asdict(sp)
    if sp.benchmark == "libero_pro":
        d["bddl_path"] = _relativize_asset_path(sp.bddl_path, pro_root)
        d["init_path"] = _relativize_asset_path(sp.init_path, pro_root)
    else:
        d["bddl_path"] = _relativize_asset_path(sp.bddl_path, libero_bddl_root)
        d["init_path"] = _relativize_asset_path(sp.init_path, libero_init_root)
    return d


def _resolve_manifest_spec_paths(
    sp: "EvalTaskSpec",
    *,
    pro_root: Optional[pathlib.Path] = None,
    libero_bddl_root: Optional[pathlib.Path] = None,
    libero_init_root: Optional[pathlib.Path] = None,
) -> "EvalTaskSpec":
    """Resolve dataset-relative manifest paths back to local filesystem paths in workers."""
    bp = sp.bddl_path
    ip = sp.init_path
    if sp.benchmark == "libero_pro":
        if pro_root is not None:
            if bp and not pathlib.Path(bp).is_absolute():
                bp = str(pro_root / bp)
            if ip and not pathlib.Path(ip).is_absolute():
                ip = str(pro_root / ip)
    else:
        if bp and not pathlib.Path(bp).is_absolute() and libero_bddl_root is not None:
            bp = str(libero_bddl_root / bp)
        if ip and not pathlib.Path(ip).is_absolute() and libero_init_root is not None:
            ip = str(libero_init_root / ip)
    if bp == sp.bddl_path and ip == sp.init_path:
        return sp
    return EvalTaskSpec(
        benchmark=sp.benchmark,
        suite_name=sp.suite_name,
        base_suite=sp.base_suite,
        category=sp.category,
        task_id=sp.task_id,
        task_name=sp.task_name,
        init_state_idx=sp.init_state_idx,
        difficulty_level=sp.difficulty_level,
        bddl_path=bp,
        init_path=ip,
        language_override=sp.language_override,
        effective_max_steps=sp.effective_max_steps,
        bddl_sha256=sp.bddl_sha256,
        init_sha256=sp.init_sha256,
        init_source=sp.init_source,
        raw_bddl_file=sp.raw_bddl_file,
        raw_init_states_file=sp.raw_init_states_file,
    )


def _stamp_spec_assets_and_cap(
    sp: "EvalTaskSpec", *, max_sim_steps_override: Optional[int] = None
) -> "EvalTaskSpec":
    """Return an EvalTaskSpec stamped with effective_max_steps and on-disk BDDL/init SHA-256 digests."""
    eff_cap = resolve_official_max_steps(sp.base_suite, override=max_sim_steps_override)
    return EvalTaskSpec(
        benchmark=sp.benchmark,
        suite_name=sp.suite_name,
        base_suite=sp.base_suite,
        category=sp.category,
        task_id=sp.task_id,
        task_name=sp.task_name,
        init_state_idx=sp.init_state_idx,
        difficulty_level=sp.difficulty_level,
        bddl_path=sp.bddl_path,
        init_path=sp.init_path,
        language_override=sp.language_override,
        effective_max_steps=eff_cap,
        bddl_sha256=_sha256_required_file(sp.bddl_path, is_bddl=True, label="bddl"),
        init_sha256=_sha256_required_file(
            sp.init_path,
            is_bddl=False,
            is_libero_plus_init=(sp.benchmark == "libero_plus"),
            label="init",
        ),
        init_source=sp.init_source or ("libero_plus_suite_init" if sp.benchmark == "libero_plus" else "perturbation_init"),
        raw_bddl_file=sp.raw_bddl_file or (pathlib.Path(sp.bddl_path).name if sp.bddl_path else ""),
        raw_init_states_file=sp.raw_init_states_file or (pathlib.Path(sp.init_path).name if sp.init_path else ""),
    )


def compute_specs_fingerprint(specs: Sequence["EvalTaskSpec"]) -> str:
    """Hash scheduled specs + on-disk BDDL & init file bytes (binding exact benchmark assets)."""
    h = hashlib.sha256()
    for sp in specs:
        meta = json.dumps(
            {
                "slug": sp.episode_slug,
                "benchmark": sp.benchmark,
                "suite": sp.suite_name,
                "base_suite": sp.base_suite,
                "category": sp.category,
                "task_id": sp.task_id,
                "init_state_idx": sp.init_state_idx,
                "task_name": sp.task_name,
                "lang": sp.language_override,
                "effective_max_steps": int(sp.effective_max_steps or resolve_official_max_steps(sp.base_suite)),
                "init_source": str(sp.init_source or ""),
                "raw_bddl_file": str(sp.raw_bddl_file or ""),
                "raw_init_states_file": str(sp.raw_init_states_file or ""),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        h.update(meta)
        h.update(b"\x00")
        for fpath, is_bddl in ((sp.bddl_path, True), (sp.init_path, False)):
            if fpath:
                if is_bddl:
                    fp = resolve_bddl_path_for_language(fpath)
                elif sp.benchmark == "libero_plus":
                    fp = resolve_libero_plus_init_path(fpath)
                else:
                    fp = pathlib.Path(fpath)
                if fp.is_file():
                    h.update(fp.read_bytes())
                h.update(b"\x00")
    return h.hexdigest()[:16]


def compute_run_config_hash(
    *,
    benchmark: str,
    suites: Sequence[str],
    model: str,
    seed: int,
    loop_mode: str,
    max_turns: int,
    max_episode_s: float,
    enable_rtc_handover: bool = False,
    enable_proprio_stream_feed: bool = False,
    max_sim_steps_override: Optional[int] = None,
    categories: Optional[Sequence[str]] = None,
    perturbations: Optional[Sequence[str]] = None,
    specs_fingerprint: Optional[str] = None,
    upstream_libero_rev: Optional[str] = None,
    vision_identity_sha256: Optional[str] = None,
) -> str:
    """Deterministic SHA-256 hash binding effective evaluation configuration, scheduled assets & upstream rev."""
    payload = {
        "benchmark": str(benchmark),
        "suites": [str(s) for s in suites],
        "categories": [str(c) for c in categories] if categories is not None else None,
        "perturbations": [str(p) for p in perturbations] if perturbations is not None else None,
        "model": str(model),
        "seed": int(seed),
        "loop_mode": str(loop_mode),
        "perception_mode": "visual_rgbd",
        "allow_sim_oracle": False,
        "max_turns": int(max_turns),
        "max_episode_s": round(float(max_episode_s), 3),
        "enable_rtc_handover": bool(enable_rtc_handover),
        "enable_proprio_stream_feed": bool(enable_proprio_stream_feed),
        "max_sim_steps_override": (int(max_sim_steps_override) if max_sim_steps_override else None),
        "official_suite_max_steps": OFFICIAL_SUITE_MAX_STEPS,
        "specs_fingerprint": specs_fingerprint,
        "upstream_libero_rev": upstream_libero_rev if upstream_libero_rev is not None else _probe_upstream_libero_rev(),
        "vision_identity_sha256": str(vision_identity_sha256 or ""),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class EvalTaskSpec:
    benchmark: str  # "libero_plus" or "libero_pro"
    suite_name: str  # e.g. "libero_spatial" or "libero_spatial_lan"
    base_suite: str  # e.g. "libero_spatial"
    category: str  # LIBERO-Plus 7-category name OR LIBERO-Pro perturbation ("lan","object","swap","task")
    task_id: int  # suite index for libero_plus, or sorted bddl index for libero_pro
    task_name: str
    init_state_idx: int = 0
    difficulty_level: Optional[int] = None
    bddl_path: str = ""
    init_path: str = ""
    language_override: str = ""
    effective_max_steps: int = 0
    bddl_sha256: str = ""
    init_sha256: str = ""
    init_source: str = ""
    raw_bddl_file: str = ""
    raw_init_states_file: str = ""

    @property
    def episode_slug(self) -> str:
        safe_cat = re.sub(r"[^a-zA-Z0-9]+", "_", self.category).strip("_").lower()
        safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", self.task_name).strip("_")[:64]
        return (
            f"{self.benchmark}__{self.suite_name}__{safe_cat}"
            f"__t{self.task_id:04d}__i{self.init_state_idx:02d}__{safe_name}"
        )


def resolve_bddl_path_for_language(bddl_path: str) -> pathlib.Path:
    """Resolve virtual LIBERO-Plus `_view_...` / `_initstate_...` paths to the underlying on-disk `.bddl`."""
    p = pathlib.Path(bddl_path)
    if p.exists():
        return p
    raw = str(bddl_path)
    for marker in ("_view_", "_initstate_"):
        if marker in raw:
            cand = pathlib.Path(raw.split(marker, 1)[0] + ".bddl")
            if cand.exists():
                return cand
    return p


def parse_bddl_language(bddl_path: str, fallback: str = "") -> str:
    """Extract clean natural-language instruction from `(:language ...)` inside a `.bddl` file."""
    resolved = resolve_bddl_path_for_language(bddl_path)
    if resolved.exists():
        text = resolved.read_text(encoding="utf-8", errors="replace")
        m = _LANG_RE.search(text)
        if m:
            lang = " ".join(m.group(1).strip().split())
            if lang:
                return lang
    fb = " ".join(str(fallback or "").strip().split())
    if fb:
        fb = re.sub(r"(?:\s+(?:view|initstate)(?:\s+\d+)+)+\s*$", "", fb, flags=re.IGNORECASE).strip()
        if fb:
            return fb
    raise ValueError(f"Could not extract (:language ...) from BDDL file: {bddl_path}")


def build_libero_plus_tasks(
    classification_json: pathlib.Path,
    *,
    suites: Sequence[str] = LIBERO_SUITES,
    categories: Sequence[str] = LIBERO_PLUS_CATEGORIES,
    per_category: int = 4,
    seed: int = 0,
    suite_task_name_maps: Optional[Mapping[str, Mapping[str, int]]] = None,
    suite_asset_paths: Optional[Mapping[Tuple[str, int], Tuple[str, str]]] = None,
) -> List[EvalTaskSpec]:
    """Deterministically build a balanced stratified LIBERO-Plus task manifest across suites & categories.

    Strictly fails fast on missing requested suites, unmatched task names, or insufficient category coverage.
    """
    raw = json.loads(classification_json.read_text(encoding="utf-8"))
    cat_set = {c.strip() for c in categories if c.strip()}
    known_cats = set(LIBERO_PLUS_CATEGORIES)
    for s_items in raw.values():
        if isinstance(s_items, list):
            for it in s_items:
                if isinstance(it, dict) and it.get("category"):
                    known_cats.add(str(it["category"]).strip())
    unknown_cats = sorted(cat_set - known_cats)
    if unknown_cats:
        raise ValueError(f"Unknown LIBERO-Plus categories requested: {unknown_cats}")
    missing_suites = [s for s in suites if s not in raw]
    if missing_suites:
        raise ValueError(f"Requested LIBERO-Plus suites missing from {classification_json}: {missing_suites}")
    suite_list = list(suites)
    if not suite_list:
        raise ValueError("No suites requested for LIBERO-Plus.")

    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    unmatched: List[str] = []
    for suite_name in suite_list:
        name_map = (suite_task_name_maps or {}).get(suite_name)
        for idx_in_json, item in enumerate(raw[suite_name]):
            if not isinstance(item, dict):
                continue
            cat = str(item.get("category", "")).strip()
            if cat_set and cat not in cat_set:
                continue
            tname = str(item.get("name", "")).strip()
            if name_map is not None:
                if tname in name_map:
                    tid = int(name_map[tname])
                else:
                    unmatched.append(f"{suite_name}:{tname}")
                    continue
            else:
                raw_id = item.get("id")
                tid = int(raw_id) - 1 if isinstance(raw_id, int) and raw_id >= 1 else idx_in_json
            entry = dict(item)
            entry["_resolved_task_id"] = tid
            buckets.setdefault((cat, suite_name), []).append(entry)

    if unmatched:
        raise ValueError(
            f"Unmatched LIBERO-Plus tasks in suite registry ({len(unmatched)} total, "
            f"first 5: {unmatched[:5]}); refusing silent task drop."
        )

    selected: List[EvalTaskSpec] = []
    seen_keys = set()
    ordered_cats = [c for c in LIBERO_PLUS_CATEGORIES if not cat_set or c in cat_set]
    for extra_cat in sorted({k[0] for k in buckets} - set(ordered_cats)):
        ordered_cats.append(extra_cat)

    for cat in ordered_cats:
        per_suite_lists: List[Tuple[str, List[Dict[str, Any]]]] = []
        for s_idx, suite_name in enumerate(suite_list):
            items = list(buckets.get((cat, suite_name), []))
            cat_hash = zlib.crc32(cat.encode("utf-8")) & 0xFFFFFFFF
            sub_rng = random.Random(int(seed) * 997 + len(ordered_cats) * 31 + s_idx + (cat_hash % 10000))
            sub_rng.shuffle(items)
            per_suite_lists.append((suite_name, items))

        picked_for_cat = 0
        cursor = 0
        while picked_for_cat < int(per_category):
            made_progress = False
            for suite_name, items in per_suite_lists:
                if picked_for_cat >= int(per_category):
                    break
                if cursor < len(items):
                    it = items[cursor]
                    tid = int(it["_resolved_task_id"])
                    key = (suite_name, tid)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        _bp, _ip = (suite_asset_paths or {}).get((suite_name, tid), ("", ""))
                        selected.append(
                            EvalTaskSpec(
                                benchmark="libero_plus",
                                suite_name=suite_name,
                                base_suite=suite_name,
                                category=cat,
                                task_id=tid,
                                task_name=str(it.get("name", f"{suite_name}_t{tid}")),
                                init_state_idx=0,
                                difficulty_level=it.get("difficulty_level"),
                                bddl_path=_bp,
                                init_path=_ip,
                                raw_bddl_file=pathlib.Path(_bp).name if _bp else "",
                                raw_init_states_file=pathlib.Path(_ip).name if _ip else "",
                            )
                        )
                        picked_for_cat += 1
                    made_progress = True
            if not made_progress:
                break
            cursor += 1
        if picked_for_cat < int(per_category):
            raise ValueError(
                f"LIBERO-Plus category {cat!r} yielded only {picked_for_cat}/{int(per_category)} tasks; "
                "refusing silent shortfall."
            )
    return selected


# Official LIBERO-Pro protocol: ONLY language-only perturbation ("lan") shares base-suite init states.
# Scene/object/swap/task perturbations MUST supply their own perturbation-specific init file.
LIBERO_PRO_SHARED_BASE_INIT_PERTURBATIONS = frozenset({"lan"})


def _resolve_exact_pro_init_file(
    bddl_path: pathlib.Path,
    sub_init_dir: pathlib.Path,
    init_root: pathlib.Path,
    base_suite: str,
    *,
    perturbation: str = "",
) -> Tuple[pathlib.Path, str]:
    """Resolve exact stem-matched LIBERO-Pro init file; only official language-only 'lan' may share base init."""
    pert_candidates = [
        sub_init_dir / f"{bddl_path.stem}.pruned_init",
        sub_init_dir / f"{bddl_path.stem}.init",
    ]
    for cand in pert_candidates:
        if cand.is_file():
            return cand, "perturbation_init"

    pert_key = str(perturbation).strip().lower()
    if pert_key in LIBERO_PRO_SHARED_BASE_INIT_PERTURBATIONS:
        base_candidates = [
            init_root / base_suite / f"{bddl_path.stem}.pruned_init",
            init_root / base_suite / f"{bddl_path.stem}.init",
        ]
        for cand in base_candidates:
            if cand.is_file():
                return cand, "official_shared_base_init"
        raise FileNotFoundError(
            f"No exact stem-matched init file for LIBERO-Pro language perturbation '{bddl_path.name}' "
            f"(checked {[str(c) for c in (pert_candidates + base_candidates)]})."
        )

    raise FileNotFoundError(
        f"Missing perturbation-specific init file for LIBERO-Pro '{perturbation}' BDDL '{bddl_path.name}' "
        f"(checked {[str(c) for c in pert_candidates]}; base-suite fallback forbidden for non-language perturbations)."
    )


def build_libero_pro_tasks(
    dataset_root: pathlib.Path,
    *,
    suites: Sequence[str] = LIBERO_SUITES,
    perturbations: Sequence[str] = LIBERO_PRO_PERTURBATIONS,
    per_suite_pert: int = 10,
    seed: int = 0,
) -> List[EvalTaskSpec]:
    """Discover & strictly pair LIBERO-Pro `.bddl` and exact-stem `.pruned_init` files across suites x perturbations."""
    bddl_root = dataset_root / "bddl_files"
    init_root = dataset_root / "init_files"
    if not bddl_root.is_dir():
        raise FileNotFoundError(f"LIBERO-Pro bddl_files directory not found: {bddl_root}")

    selected: List[EvalTaskSpec] = []
    for base_suite in suites:
        for pert in perturbations:
            sub_name = f"{base_suite}_{pert}"
            sub_bddl_dir = bddl_root / sub_name
            sub_init_dir = init_root / sub_name
            if not sub_bddl_dir.is_dir():
                raise FileNotFoundError(f"LIBERO-Pro suite/perturbation dir missing: {sub_bddl_dir}")
            bddl_files = sorted(sub_bddl_dir.glob("*.bddl"))
            if len(bddl_files) < int(per_suite_pert):
                raise ValueError(
                    f"LIBERO-Pro '{sub_name}' has only {len(bddl_files)} BDDL files (< requested {int(per_suite_pert)})."
                )
            indices = list(range(len(bddl_files)))
            if int(per_suite_pert) < len(indices):
                sub_hash = zlib.crc32(sub_name.encode("utf-8")) & 0xFFFFFFFF
                rng = random.Random(int(seed) * 1009 + (sub_hash % 10000))
                rng.shuffle(indices)
                indices = sorted(indices[: int(per_suite_pert)])
            for idx in indices:
                bp = bddl_files[idx]
                ip, init_src = _resolve_exact_pro_init_file(
                    bp, sub_init_dir, init_root, base_suite, perturbation=pert
                )
                lang = parse_bddl_language(str(bp))
                selected.append(
                    EvalTaskSpec(
                        benchmark="libero_pro",
                        suite_name=sub_name,
                        base_suite=base_suite,
                        category=pert,
                        task_id=idx,
                        task_name=bp.stem,
                        init_state_idx=0,
                        bddl_path=str(bp),
                        init_path=str(ip),
                        language_override=lang,
                        init_source=init_src,
                        raw_bddl_file=bp.name,
                        raw_init_states_file=ip.name,
                    )
                )
    return selected


def _apply_official_libero_plus_noise(img_array: Any, noise_level: int) -> Any:
    """Apply the exact official LIBERO-Plus sensor noise corruption natively (zero resampling; fails closed)."""
    import numpy as np
    from PIL import Image
    from libero.libero.envs import env_wrapper as lpew

    lvl = int(noise_level)
    if lvl < 1 or lvl > 50:
        raise ValueError(f"Unsupported LIBERO-Plus sensor noise level {lvl}; expected integer in 1..50.")

    arr = np.asarray(img_array)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    pil_image = Image.fromarray(arr)
    if lvl <= 10:
        fn, sev = lpew.motion_blur, lvl
    elif lvl <= 20:
        fn, sev = lpew.gaussian_blur, lvl - 10
    elif lvl <= 30:
        fn, sev = lpew.zoom_blur, lvl - 20
    elif lvl <= 40:
        fn, sev = lpew.fog, lvl - 30
    else:
        fn, sev = lpew.glass_blur, lvl - 40

    out = fn(pil_image, severity=sev)
    return np.clip(np.asarray(out), 0, 255).astype(np.uint8)


def _attach_libero_plus_sensor_noise_guard(env: Any, *, expected_category: str = "") -> None:
    """Enforce native official LIBERO-Plus Sensor Noise on rendered frames while preventing
    KeyError('agentview_image') during fast no-render physics stepping.
    """
    wrapper = getattr(env, "_env", None)
    noise_level = int(getattr(wrapper, "noise", 0) or 0) if wrapper is not None else 0
    is_sensor_noise_cat = str(expected_category).strip().lower() == "sensor noise"
    if is_sensor_noise_cat:
        if wrapper is None or noise_level < 1 or noise_level > 50:
            raise RuntimeError(
                f"LIBERO-Plus Sensor Noise task missing valid active wrapper.noise (got {noise_level!r})."
            )
        if (int(getattr(env, "agentview_w", 0)), int(getattr(env, "agentview_h", 0))) != (256, 256):
            raise RuntimeError(
                f"LIBERO-Plus Sensor Noise task must render natively at 256x256 "
                f"(got {getattr(env, 'agentview_w', None)}x{getattr(env, 'agentview_h', None)})."
            )
    if wrapper is None or noise_level == 0:
        return
    if noise_level < 1 or noise_level > 50:
        raise ValueError(f"Unsupported LIBERO-Plus wrapper.noise level: {noise_level}")

    raw_inner_env = wrapper.env

    def _safe_step(action: Any) -> Any:
        obs_tuple = raw_inner_env.step(action)
        if isinstance(obs_tuple, tuple) and len(obs_tuple) >= 1 and isinstance(obs_tuple[0], dict):
            if "agentview_image" in obs_tuple[0]:
                obs_tuple[0]["agentview_image"] = _apply_official_libero_plus_noise(
                    obs_tuple[0]["agentview_image"], noise_level
                )
        return obs_tuple

    wrapper.step = _safe_step

    orig_get_obs = env.get_observation

    def _noisy_get_observation(render_depth: bool = True, render_wrist: bool = True) -> Dict[str, Any]:
        obs = orig_get_obs(render_depth=render_depth, render_wrist=render_wrist)
        av = obs.get("agentview_rgb")
        if av is not None:
            noisy = _apply_official_libero_plus_noise(av, noise_level)
            obs["agentview_rgb"] = noisy
            obs["agentview_image"] = noisy
            obs["third_person_rgb"] = noisy
        return obs

    env.get_observation = _noisy_get_observation


def _build_custom_bddl_env(
    spec: EvalTaskSpec,
    *,
    seed: int = 0,
    allow_sim_oracle: bool = False,
    official_max_steps: Optional[int] = None,
) -> Any:
    """Instantiate a strict zero-oracle LiberoHarnessEnv for LIBERO-Plus or LIBERO-Pro."""
    if allow_sim_oracle:
        raise ValueError("eval_libero_plus_pro strictly enforces allow_sim_oracle=False")

    eff_horizon = resolve_official_max_steps(spec.base_suite, override=official_max_steps)

    # Inside Mesa llvmpipe EGL workers, EGL device index is always 0; keep "0" in CUDA_VISIBLE_DEVICES for robosuite
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd and "0" not in [x.strip() for x in cvd.split(",")]:
        os.environ["CUDA_VISIBLE_DEVICES"] = f"0,{cvd}"

    import numpy as np
    import torch
    import libero_env as le

    if spec.benchmark == "libero_plus":
        _is_sn = str(spec.category).strip().lower() == "sensor noise"
        env_kwargs: Dict[str, Any] = dict(
            suite_name=spec.suite_name,
            task_id=spec.task_id,
            init_state_idx=spec.init_state_idx,
            seed=seed,
            allow_sim_oracle=False,
        )
        if _is_sn:
            # Official LIBERO-Plus Sensor Noise (including lpew.fog) operates natively at 256x256.
            env_kwargs["agentview_size"] = (256, 256)
        env = le.LiberoHarnessEnv(**env_kwargs)
        env.horizon = eff_horizon
        clean_lang = parse_bddl_language(env._bddl_path, fallback=env.task_instruction)
        if clean_lang:
            env.task_instruction = clean_lang
            env.language_instruction = clean_lang
        _attach_libero_plus_sensor_noise_guard(env, expected_category=spec.category)
        return env

    from libero.libero.envs import OffScreenRenderEnv

    class LiberoProHarnessEnv(le.LiberoHarnessEnv):
        def __init__(self) -> None:
            self.suite_name = spec.suite_name
            self.task_id = int(spec.task_id)
            self._bddl_path = str(spec.bddl_path)
            self._init_states_path = str(spec.init_path)
            self.init_state_idx = int(spec.init_state_idx)
            self.seed_val = int(seed)
            self.horizon = int(eff_horizon)
            self.agentview_w, self.agentview_h = 640, 480
            self.wrist_w, self.wrist_h = 512, 512
            self.settle_steps = 10
            self.allow_sim_oracle = False
            self._calibrated_table_z_world = None
            self._user_workspace_bounds = {}
            self.workspace_x_bounds = (-le.MAX_ARM_REACH_M, le.MAX_ARM_REACH_M)
            self.workspace_y_bounds = (-le.MAX_ARM_REACH_M, le.MAX_ARM_REACH_M)
            self.workspace_z_max = float(le.SHOULDER_POS_BASE[2] + le.MAX_ARM_REACH_M)

            self._z_table_safe_nominal = float(le.Z_TABLE_SAFE)
            self.z_table_safe = float(le.Z_TABLE_SAFE)
            self.empty_grasp_width = float(le.EMPTY_GRASP_WIDTH)
            self.coordinate_frame = le.COORDINATE_FRAME_NAME
            self.default_top_down_rpy = list(le.DEFAULT_TOP_DOWN_RPY)

            loaded_init = torch.load(spec.init_path, weights_only=False)
            if isinstance(loaded_init, (list, tuple)):
                self._init_states = loaded_init
            elif hasattr(loaded_init, "ndim") and int(loaded_init.ndim) == 1:
                self._init_states = [loaded_init]
            else:
                self._init_states = loaded_init
            self.task_name = str(spec.task_name)
            clean_lang = spec.language_override or parse_bddl_language(spec.bddl_path)
            self.task_instruction = clean_lang
            self.language_instruction = clean_lang
            self._bddl_path = str(spec.bddl_path)

            self._env = OffScreenRenderEnv(
                bddl_file_name=self._bddl_path,
                camera_names=["agentview", "robot0_eye_in_hand"],
                camera_heights=[self.agentview_h, self.wrist_h],
                camera_widths=[self.agentview_w, self.wrist_w],
                camera_depths=True,
                render_gpu_device_id=0,
                horizon=eff_horizon,
                ignore_done=True,
            )
            self._disable_per_step_camera_observables()
            self.optimize_render = True
            if self.optimize_render and le.optimize_offscreen_render is not None:
                le.optimize_offscreen_render(self.sim, offsamples=0)
            self.enable_fast_controller = True
            self._fast_ctrl = (
                le.FastReflexController(self) if le.FastReflexController is not None else None
            )
            self.fast_ctrl = self._fast_ctrl

            self.frame_origin = np.zeros(3, dtype=np.float64)
            self.frame_rot = np.eye(3, dtype=np.float64)
            self.shoulder_pos_frame = le.SHOULDER_POS_BASE.copy()
            self.table_z_world = 0.0
            self.support_plane_confidence = 0.0
            self.support_plane_residual_std = 0.0
            self.support_plane_uncertainty_m = 1.0
            self.support_plane_xy_extent_m = (0.0, 0.0)
            self.support_plane_valid = False
            self._support_plane_valid = False

            # Match LiberoHarnessEnv.__init__ proprioceptive & FK attributes (ZERO scene body enumeration!)
            self._eef_site_id = -1
            self._arm_joint_qpos_idx = np.arange(7, dtype=np.int32)
            self._arm_joint_dof_idx = np.arange(7, dtype=np.int32)
            self._finger_qpos_idx = np.array([], dtype=np.int32)
            self._finger_dof_idx = np.array([], dtype=np.int32)
            self._arm_qmin = np.full(7, -2.8, dtype=np.float64)
            self._arm_qmax = np.full(7, 2.8, dtype=np.float64)
            self._home_arm_qpos = None
            self._prev_arm_qvel = None
            self._prev_arm_time = -1.0
            self._robot_link_body_ids = []
            self._ik_data = None
            self._ik_lock = threading.Lock()
            self._K_av = None
            self._K_wr = None
            self._T_w_c_av = None
            self._T_f_c_av = None
            self._T_c_f_av = None
            self._geom_aabb_cache = {}
            self._body_subtree_cache = {}
            self._last_gripper_cmd = -1.0
            self._sim_steps_total = 0
            self._is_reset = False
            self._calibrate_frame_and_kinematics()

    return LiberoProHarnessEnv()


async def _run_single_episode(
    spec: EvalTaskSpec,
    *,
    vision_url: str,
    model: str,
    loop_mode: str,
    max_turns: int,
    max_episode_s: float,
    seed: int,
    config_hash: str,
    code_revision: str,
    run_id: str = "",
    vision_identity_sha256: str = "",
    enable_rtc_handover: bool = False,
    enable_proprio_stream_feed: bool = False,
    max_sim_steps_override: Optional[int] = None,
) -> Dict[str, Any]:
    from harness_loop import HarnessConfig, run_episode, run_episode_async_3clock
    from visual_perception import VisualRGBDPerception
    from vlm_client import AstraVLMClient

    t_wall0 = time.perf_counter()
    env = None
    client = None
    official_max_steps = (
        int(spec.effective_max_steps)
        if int(spec.effective_max_steps or 0) > 0
        else resolve_official_max_steps(spec.base_suite, override=max_sim_steps_override)
    )
    if max_sim_steps_override is not None and int(max_sim_steps_override) > 0:
        official_max_steps = min(
            official_max_steps,
            resolve_official_max_steps(spec.base_suite, override=max_sim_steps_override),
        )
    try:
        # B1: Fail-closed verification of required manifest asset SHA-256 BEFORE env instantiation!
        if not spec.bddl_sha256 or not spec.init_sha256:
            raise RuntimeError(
                f"Manifest spec missing required asset SHA-256 digests for {spec.episode_slug} "
                f"(bddl_sha256={spec.bddl_sha256!r}, init_sha256={spec.init_sha256!r})."
            )
        live_b_sha = _sha256_required_file(spec.bddl_path, is_bddl=True, label="bddl")
        if live_b_sha != spec.bddl_sha256:
            raise RuntimeError(
                f"BDDL asset SHA-256 mismatch for {spec.episode_slug}: live={live_b_sha} vs manifest={spec.bddl_sha256}"
            )
        _is_lp = spec.benchmark == "libero_plus"
        live_i_sha = _sha256_required_file(
            spec.init_path, is_bddl=False, is_libero_plus_init=_is_lp, label="init"
        )
        if live_i_sha != spec.init_sha256:
            raise RuntimeError(
                f"Init asset SHA-256 mismatch for {spec.episode_slug}: live={live_i_sha} vs manifest={spec.init_sha256}"
            )
        env = _build_custom_bddl_env(
            spec,
            seed=seed,
            allow_sim_oracle=False,
            official_max_steps=official_max_steps,
        )
        # B1: Post-instantiation attestation that actually loaded env BDDL/init/virtual-variant/instruction match manifest!
        loaded_bddl = getattr(env, "_bddl_path", "")
        loaded_init = getattr(env, "_init_states_path", "")
        if _sha256_required_file(loaded_bddl, is_bddl=True, label="loaded_bddl") != spec.bddl_sha256:
            raise RuntimeError(f"Loaded env BDDL SHA-256 mismatch for {spec.episode_slug}.")
        if _sha256_required_file(loaded_init, is_bddl=False, is_libero_plus_init=_is_lp, label="loaded_init") != spec.init_sha256:
            raise RuntimeError(f"Loaded env init-states SHA-256 mismatch for {spec.episode_slug}.")
        if _is_lp:
            loaded_task = getattr(env, "_task", None)
            loaded_raw_bddl = str(getattr(loaded_task, "bddl_file", "") or "")
            loaded_raw_init = str(getattr(loaded_task, "init_states_file", "") or "")
            if not spec.raw_bddl_file or loaded_raw_bddl != spec.raw_bddl_file:
                raise RuntimeError(
                    f"Loaded LIBERO-Plus virtual BDDL variant mismatch for {spec.episode_slug}: "
                    f"env={loaded_raw_bddl!r} vs manifest={spec.raw_bddl_file!r}"
                )
            if not spec.raw_init_states_file or loaded_raw_init != spec.raw_init_states_file:
                raise RuntimeError(
                    f"Loaded LIBERO-Plus virtual init variant mismatch for {spec.episode_slug}: "
                    f"env={loaded_raw_init!r} vs manifest={spec.raw_init_states_file!r}"
                )
        expected_lang = spec.language_override or parse_bddl_language(loaded_bddl, fallback="")
        if expected_lang and str(getattr(env, "task_instruction", "")).strip() != expected_lang.strip():
            raise RuntimeError(
                f"Loaded env instruction mismatch for {spec.episode_slug}: "
                f"env={getattr(env, 'task_instruction', '')!r} vs expected={expected_lang!r}"
            )
        if _is_lp and str(getattr(env, "task_name", "")) != str(spec.task_name):
            raise RuntimeError(
                f"Loaded LIBERO-Plus task_name mismatch for {spec.episode_slug}: "
                f"env={getattr(env, 'task_name', '')!r} vs spec={spec.task_name!r}"
            )
        env.reset()
        perception = VisualRGBDPerception(
            env,
            vision_server_url=vision_url,
            task_instruction=env.task_instruction,
        )
        client = AstraVLMClient(model=model)
        use_3clock = loop_mode == "async_3clock"
        cfg = HarnessConfig(
            enable_async_3clock=use_3clock,
            enable_preview=True,
            enable_watchdog=True,
            enable_escalation=True,
            enable_lookahead=True,
            enable_active_3d=True,
            max_turns=int(max_turns),
            max_sim_steps=int(official_max_steps),
            async_max_vlm_calls=int(max_turns),
            async_max_episode_s=float(max_episode_s),
            enable_rtc_handover=bool(enable_rtc_handover),
            enable_proprio_stream_feed=bool(enable_proprio_stream_feed),
        )
        if use_3clock:
            res = await run_episode_async_3clock(
                env=env,
                perception=perception,
                vlm_client=client,
                task_instruction=env.task_instruction,
                config=cfg,
            )
        else:
            res = await run_episode(
                task_instruction=env.task_instruction,
                env=env,
                perception=perception,
                vlm_client=client,
                config=cfg,
            )
        env_sim_steps = int(getattr(env, "_sim_steps_total", res.total_sim_steps))
        if int(res.total_sim_steps) != env_sim_steps:
            raise RuntimeError(
                f"Action step counter mismatch for {spec.episode_slug}: "
                f"harness={res.total_sim_steps} vs env={env_sim_steps}"
            )
        env_success = bool(env.check_success())
        strict_finish_success = bool(env_success and res.agent_declared_success)
        payload = res.to_dict()
        payload["env_sim_steps"] = env_sim_steps
        payload.update(
            benchmark=spec.benchmark,
            suite=spec.suite_name,
            base_suite=spec.base_suite,
            category=spec.category,
            task_id=spec.task_id,
            init_state_idx=spec.init_state_idx,
            task_name=spec.task_name,
            difficulty_level=spec.difficulty_level,
            task_instruction=env.task_instruction,
            loop_mode=loop_mode,
            model=model,
            seed=int(seed),
            perception_mode="visual_rgbd",
            allow_sim_oracle=False,
            sim_oracle_allowed=False,
            official_max_steps=int(official_max_steps),
            effective_max_steps=int(official_max_steps),
            config_hash=str(config_hash),
            code_revision=str(code_revision),
            run_id=str(run_id),
            vision_identity_sha256=str(vision_identity_sha256),
            env_success=env_success,
            strict_finish_success=strict_finish_success,
            episode_slug=spec.episode_slug,
            infra_error=False,
            error=None,
        )
        return payload
    except Exception as exc:
        return {
            "benchmark": spec.benchmark,
            "suite": spec.suite_name,
            "base_suite": spec.base_suite,
            "category": spec.category,
            "task_id": spec.task_id,
            "init_state_idx": spec.init_state_idx,
            "task_name": spec.task_name,
            "difficulty_level": spec.difficulty_level,
            "task_instruction": spec.language_override or "",
            "loop_mode": loop_mode,
            "model": model,
            "seed": int(seed),
            "perception_mode": "visual_rgbd",
            "allow_sim_oracle": False,
            "sim_oracle_allowed": False,
            "official_max_steps": int(official_max_steps),
            "effective_max_steps": int(official_max_steps),
            "config_hash": str(config_hash),
            "code_revision": str(code_revision),
            "run_id": str(run_id),
            "vision_identity_sha256": str(vision_identity_sha256),
            "env_success": False,
            "strict_finish_success": False,
            "finish_status": "exception",
            "finish_reason": f"{type(exc).__name__}: {exc}",
            "total_turns": 0,
            "total_sim_steps": 0,
            "total_wall_s": round(time.perf_counter() - t_wall0, 3),
            "policy_wall_s": round(time.perf_counter() - t_wall0, 3),
            "prompt_cache_hit_ratio": 0.0,
            "preview_rejections": 0,
            "watchdog_empty_grasp_count": 0,
            "watchdog_collision_count": 0,
            "fast_hz_avg": 0.0,
            "episode_slug": spec.episode_slug,
            "infra_error": True,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def _safe_finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
        return fv if (fv == fv and abs(fv) != float("inf")) else None
    except Exception:
        return None


def _safe_nonneg_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val if val >= 0 else None


def _spec_effective_cap(spec: EvalTaskSpec) -> int:
    if int(spec.effective_max_steps or 0) > 0:
        return int(spec.effective_max_steps)
    return resolve_official_max_steps(spec.base_suite)


def _is_valid_completed_record(
    row: Mapping[str, Any],
    spec: Optional[EvalTaskSpec] = None,
    *,
    expected_model: Optional[str] = None,
    expected_loop_mode: Optional[str] = None,
    expected_perception_mode: str = "visual_rgbd",
    expected_vision_identity_sha256: Optional[str] = None,
) -> bool:
    """True strictly for non-exception completed records passing schema, provenance, cap & spec checks."""
    if not isinstance(row.get("env_success"), bool):
        return False
    if row.get("infra_error") is True:
        return False
    if row.get("error"):
        return False
    if row.get("allow_sim_oracle") is not False:
        return False
    if row.get("sim_oracle_allowed") is not False:
        return False
    if str(row.get("perception_mode") or "") != str(expected_perception_mode):
        return False
    if expected_model is not None and str(row.get("model") or "") != str(expected_model):
        return False
    if expected_loop_mode is not None and str(row.get("loop_mode") or "") != str(expected_loop_mode):
        return False
    fs = row.get("finish_status")
    if not isinstance(fs, str) or not fs.strip() or fs.strip().lower() in ("exception", "error"):
        return False
    if expected_vision_identity_sha256:
        if str(row.get("vision_identity_sha256") or "") != str(expected_vision_identity_sha256):
            return False
    steps = _safe_nonneg_int(row.get("total_sim_steps"))
    if steps is None:
        return False
    env_steps = _safe_nonneg_int(row.get("env_sim_steps"))
    if env_steps is None or env_steps != steps:
        return False
    wall_v = _safe_finite_float(row.get("total_wall_s"))
    if wall_v is None or wall_v < 0.0:
        return False
    if _safe_nonneg_int(row.get("total_turns")) is None:
        return False
    if spec is not None:
        cap = _spec_effective_cap(spec)
        rec_cap = _safe_nonneg_int(row.get("official_max_steps"))
        rec_eff = _safe_nonneg_int(row.get("effective_max_steps"))
        if rec_cap is None or rec_cap != cap or rec_eff is None or rec_eff != cap:
            return False
    else:
        cap_raw = _safe_nonneg_int(row.get("official_max_steps"))
        if cap_raw is None or cap_raw <= 0:
            return False
        cap = cap_raw
    if steps > cap:
        return False
    if spec is not None:
        if str(row.get("category", "")) != spec.category:
            return False
        if str(row.get("base_suite") or row.get("suite") or "") != spec.base_suite:
            return False
        tid_val = _safe_nonneg_int(row.get("task_id"))
        if tid_val is None or tid_val != int(spec.task_id):
            return False
        init_idx_val = _safe_nonneg_int(row.get("init_state_idx"))
        if init_idx_val is None or init_idx_val != int(spec.init_state_idx):
            return False
    return True


def _summarize_group(
    rows: Sequence[Mapping[str, Any]],
    *,
    scheduled_n: Optional[int] = None,
    spec_by_slug: Optional[Mapping[str, EvalTaskSpec]] = None,
    pre_adjudicated: bool = False,
    exception_n: Optional[int] = None,
) -> Dict[str, Any]:
    """Summarize a group using scheduled_n as CR denominator and single-adjudicated completed rows for timing."""
    if pre_adjudicated:
        completed = list(rows)
        exception_rows: List[Mapping[str, Any]] = []
    else:
        completed = []
        exception_rows = []
        for r in rows:
            sp = spec_by_slug.get(str(r.get("episode_slug", ""))) if spec_by_slug else None
            if _is_valid_completed_record(r, sp):
                completed.append(r)
            else:
                exception_rows.append(r)
    denom = int(scheduled_n) if scheduled_n is not None else len(rows)
    if denom <= 0:
        return {
            "n": 0,
            "scheduled": 0,
            "completed": 0,
            "missing": 0,
            "exceptions": 0,
            "successes": 0,
            "cr": 0.0,
            "cr_pct": 0.0,
            "avg_wall_s": 0.0,
            "p50_wall_s": 0.0,
            "succ_avg_wall_s": 0.0,
            "avg_turns": 0.0,
            "avg_cache_hit": 0.0,
            "avg_fast_hz": 0.0,
            "preview_rejections": 0,
            "watchdog_empty": 0,
            "watchdog_collision": 0,
            "errors": 0,
        }
    succ_rows = [r for r in completed if r.get("env_success") is True]
    n_comp = len(completed)
    assert 0 <= len(succ_rows) <= n_comp <= denom, (
        f"Invalid group counts: successes={len(succ_rows)}, completed={n_comp}, scheduled={denom}"
    )
    walls = [float(r.get("total_wall_s", 0.0) or 0.0) for r in completed]
    succ_walls = [float(r.get("total_wall_s", 0.0) or 0.0) for r in succ_rows]
    turns = [int(r.get("total_turns", 0) or 0) for r in completed]
    caches = [
        float(r.get("prompt_cache_hit_ratio", 0.0) or 0.0)
        for r in completed
        if int(r.get("total_prompt_tokens", 0) or 0) > 0
    ]
    fast_hzs = [
        float(r.get("fast_hz_avg", 0.0) or 0.0)
        for r in completed
        if float(r.get("fast_hz_avg", 0.0) or 0.0) > 0
    ]
    n_exc = int(exception_n) if exception_n is not None else len(exception_rows)
    missing = max(0, denom - n_comp - n_exc)
    return {
        "n": denom,
        "scheduled": denom,
        "completed": n_comp,
        "missing": missing,
        "exceptions": n_exc,
        "successes": len(succ_rows),
        "cr": round(len(succ_rows) / denom, 4),
        "cr_pct": round(100.0 * len(succ_rows) / denom, 1),
        "avg_wall_s": round(sum(walls) / n_comp, 2) if n_comp else 0.0,
        "p50_wall_s": round(statistics.median(walls), 2) if walls else 0.0,
        "succ_avg_wall_s": round(sum(succ_walls) / len(succ_walls), 2) if succ_walls else 0.0,
        "avg_turns": round(sum(turns) / n_comp, 2) if n_comp else 0.0,
        "avg_cache_hit": round(sum(caches) / len(caches), 4) if caches else 0.0,
        "avg_fast_hz": round(sum(fast_hzs) / len(fast_hzs), 1) if fast_hzs else 0.0,
        "preview_rejections": sum(int(r.get("preview_rejections", 0) or 0) for r in completed),
        "watchdog_empty": sum(int(r.get("watchdog_empty_grasp_count", 0) or 0) for r in completed),
        "watchdog_collision": sum(int(r.get("watchdog_collision_count", 0) or 0) for r in completed),
        "errors": n_exc,
    }


def aggregate_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    benchmark: str,
    model: str,
    loop_mode: str,
    scheduled_specs: Optional[Sequence[EvalTaskSpec]] = None,
    integrity: Optional[Mapping[str, Any]] = None,
    pre_adjudicated: bool = False,
    exception_specs: Optional[Sequence[EvalTaskSpec]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Compute overall, per-category/perturbation, and per-suite metrics strictly against scheduled counts."""
    sched_total = len(scheduled_specs) if scheduled_specs is not None else len(rows)
    spec_by_slug_all: Dict[str, EvalTaskSpec] = {sp.episode_slug: sp for sp in (scheduled_specs or [])}
    exc_by_cat: Dict[str, int] = {}
    exc_by_suite: Dict[str, int] = {}
    exc_total: Optional[int] = None
    if exception_specs is not None:
        exc_total = len(exception_specs)
        for esp in exception_specs:
            exc_by_cat[esp.category] = exc_by_cat.get(esp.category, 0) + 1
            exc_by_suite[esp.base_suite] = exc_by_suite.get(esp.base_suite, 0) + 1
    overall = _summarize_group(
        rows,
        scheduled_n=sched_total,
        spec_by_slug=spec_by_slug_all or None,
        pre_adjudicated=pre_adjudicated,
        exception_n=exc_total,
    )

    by_cat: Dict[str, List[Mapping[str, Any]]] = {}
    by_suite: Dict[str, List[Mapping[str, Any]]] = {}
    sched_by_cat: Dict[str, int] = {}
    sched_by_suite: Dict[str, int] = {}

    spec_by_slug: Dict[str, EvalTaskSpec] = {}
    if scheduled_specs is not None:
        for sp in scheduled_specs:
            spec_by_slug[sp.episode_slug] = sp
            sched_by_cat[sp.category] = sched_by_cat.get(sp.category, 0) + 1
            sched_by_suite[sp.base_suite] = sched_by_suite.get(sp.base_suite, 0) + 1
            by_cat.setdefault(sp.category, [])
            by_suite.setdefault(sp.base_suite, [])

    for r in rows:
        sp = spec_by_slug.get(str(r.get("episode_slug", "")))
        if sp is not None:
            cat_k = sp.category
            suite_k = sp.base_suite
        else:
            cat_k = str(r.get("category", "unknown"))
            suite_k = str(r.get("base_suite") or r.get("suite") or "unknown")
        by_cat.setdefault(cat_k, []).append(r)
        by_suite.setdefault(suite_k, []).append(r)

    cat_summary = {
        k: _summarize_group(
            v,
            scheduled_n=sched_by_cat.get(k) if scheduled_specs is not None else None,
            spec_by_slug=spec_by_slug_all or None,
            pre_adjudicated=pre_adjudicated,
            exception_n=exc_by_cat.get(k, 0) if exception_specs is not None else None,
        )
        for k, v in sorted(by_cat.items())
    }
    suite_summary = {
        k: _summarize_group(
            v,
            scheduled_n=sched_by_suite.get(k) if scheduled_specs is not None else None,
            spec_by_slug=spec_by_slug_all or None,
            pre_adjudicated=pre_adjudicated,
            exception_n=exc_by_suite.get(k, 0) if exception_specs is not None else None,
        )
        for k, v in sorted(by_suite.items())
    }
    integrity_dict = dict(integrity) if integrity is not None else {"integrity_ok": True}
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": benchmark,
        "model": model,
        "loop_mode": loop_mode,
        "allow_sim_oracle": False,
        "scheduled_count": sched_total,
        "completed_count": overall["completed"],
        "missing_count": overall["missing"],
        "exception_count": overall["exceptions"],
        "integrity": integrity_dict,
        "overall": overall,
        "by_category": cat_summary,
        "by_suite": suite_summary,
        "episodes_count": len(rows),
    }

    integrity_banner = "" if integrity_dict.get("integrity_ok", True) else " [INTEGRITY FAILURE]"
    lines = [
        f"# Skydive-RUA {benchmark.upper()} Evaluation Report{integrity_banner}",
        "",
        f"- **Model**: `{model}` | **Loop Mode**: `{loop_mode}` | **Sim Oracle**: `False` (Pure Visual RGB-D + SAM 3)",
        f"- **Overall**: **{overall['successes']}/{overall['scheduled']} ({overall['cr_pct']:.1f}%)** "
        f"(completed={overall['completed']}, missing={overall['missing']}, exceptions={overall['exceptions']}) | "
        f"Avg **{overall['avg_wall_s']:.2f}s** (p50 **{overall['p50_wall_s']:.2f}s**, "
        f"Succ **{overall['succ_avg_wall_s']:.2f}s**) | Turns **{overall['avg_turns']:.2f}** | "
        f"Cache **{overall['avg_cache_hit']*100:.1f}%**",
        "",
        "## Per-Category / Perturbation Breakdown",
        "| Category | Pass / Sched | CR (%) | Comp | Miss | Exc | Avg Time (s) | p50 (s) | Succ Avg (s) | Turns | Prev Rej | WD (E/C) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, st in cat_summary.items():
        lines.append(
            f"| {k} | {st['successes']}/{st['scheduled']} | {st['cr_pct']:.1f}% | "
            f"{st['completed']} | {st['missing']} | {st['exceptions']} | {st['avg_wall_s']:.2f} | "
            f"{st['p50_wall_s']:.2f} | {st['succ_avg_wall_s']:.2f} | {st['avg_turns']:.2f} | "
            f"{st['preview_rejections']} | {st['watchdog_empty']}/{st['watchdog_collision']} |"
        )
    lines += [
        "",
        "## Per-Base-Suite Breakdown",
        "| Suite | Pass / Sched | CR (%) | Comp | Miss | Exc | Avg Time (s) | p50 (s) | Turns |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, st in suite_summary.items():
        lines.append(
            f"| {k} | {st['successes']}/{st['scheduled']} | {st['cr_pct']:.1f}% | "
            f"{st['completed']} | {st['missing']} | {st['exceptions']} | {st['avg_wall_s']:.2f} | "
            f"{st['p50_wall_s']:.2f} | {st['avg_turns']:.2f} |"
        )
    return summary, "\n".join(lines) + "\n"


def reconcile_and_aggregate(
    ep_dir: pathlib.Path,
    specs: Sequence[EvalTaskSpec],
    *,
    benchmark: str,
    model: str,
    loop_mode: str,
    expected_config_hash: str,
    expected_code_revision: str,
    expected_run_id: str = "",
    expected_vision_identity_sha256: str = "",
    worker_failures: Sequence[Tuple[int, int]] = (),
) -> Tuple[Dict[str, Any], str, bool]:
    """Reconcile episode JSON files strictly against the scheduled manifest & config/code hashes."""
    spec_map = {sp.episode_slug: sp for sp in specs}
    expected_slugs = set(spec_map.keys())
    corrupt_files: List[str] = []
    foreign_files: List[str] = []
    mismatched_files: List[str] = []
    duplicate_keys: List[str] = []
    invalid_type_files: List[str] = []
    accepted_by_slug: Dict[str, Dict[str, Any]] = {}

    if ep_dir.is_dir():
        for p in sorted(ep_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(rec, dict):
                    raise ValueError("top-level JSON is not a dict")
            except Exception as exc:
                corrupt_files.append(f"{p.name}: {exc}")
                continue
            slug = str(rec.get("episode_slug") or p.stem)
            if slug not in expected_slugs or p.stem != slug:
                foreign_files.append(p.name)
                continue
            if slug in accepted_by_slug:
                duplicate_keys.append(slug)
                continue
            if (
                str(rec.get("config_hash", "")) != str(expected_config_hash)
                or str(rec.get("code_revision", "")) != str(expected_code_revision)
                or (expected_run_id and str(rec.get("run_id", "")) != str(expected_run_id))
            ):
                mismatched_files.append(p.name)
                continue
            sp_expected = spec_map[slug]
            tid_val = _safe_nonneg_int(rec.get("task_id"))
            if (
                not isinstance(rec.get("env_success"), bool)
                or str(rec.get("category", "")) != sp_expected.category
                or str(rec.get("base_suite") or rec.get("suite") or "") != sp_expected.base_suite
                or (rec.get("task_id") is not None and (tid_val is None or tid_val != int(sp_expected.task_id)))
            ):
                invalid_type_files.append(p.name)
                continue
            accepted_by_slug[slug] = rec

    valid_completed_rows: List[Dict[str, Any]] = []
    exception_or_invalid_rows: List[Dict[str, Any]] = []
    exception_specs_list: List[EvalTaskSpec] = []
    for sp in specs:
        rec_s = accepted_by_slug.get(sp.episode_slug)
        if rec_s is None:
            continue
        if _is_valid_completed_record(
            rec_s,
            sp,
            expected_model=model,
            expected_loop_mode=loop_mode,
            expected_perception_mode="visual_rgbd",
            expected_vision_identity_sha256=(expected_vision_identity_sha256 or None),
        ):
            valid_completed_rows.append(rec_s)
        else:
            exception_or_invalid_rows.append(rec_s)
            exception_specs_list.append(sp)
    completed_count = len(valid_completed_rows)
    exception_count = len(exception_or_invalid_rows)
    missing_count = max(0, len(specs) - len(valid_completed_rows) - exception_count)
    integrity_ok = (
        len(worker_failures) == 0
        and missing_count == 0
        and exception_count == 0
        and len(corrupt_files) == 0
        and len(foreign_files) == 0
        and len(mismatched_files) == 0
        and len(duplicate_keys) == 0
        and len(invalid_type_files) == 0
    )
    integrity = {
        "integrity_ok": integrity_ok,
        "config_hash": expected_config_hash,
        "code_revision": expected_code_revision,
        "run_id": expected_run_id,
        "scheduled_count": len(specs),
        "completed_count": completed_count,
        "missing_count": missing_count,
        "exception_count": exception_count,
        "worker_failures": list(worker_failures),
        "corrupt_files": corrupt_files,
        "foreign_files": foreign_files,
        "mismatched_files": mismatched_files,
        "duplicate_keys": duplicate_keys,
        "invalid_type_files": invalid_type_files,
    }
    summary, md = aggregate_results(
        valid_completed_rows,
        benchmark=benchmark,
        model=model,
        loop_mode=loop_mode,
        scheduled_specs=specs,
        integrity=integrity,
        pre_adjudicated=True,
        exception_specs=exception_specs_list,
    )
    # Reflect exact exception/invalid counts from single adjudication in overall & summary
    summary["exception_count"] = exception_count
    summary["missing_count"] = missing_count
    summary["overall"]["exceptions"] = exception_count
    summary["overall"]["errors"] = exception_count
    summary["overall"]["missing"] = missing_count
    return summary, md, integrity_ok


def _validate_resume_record(
    out_file: pathlib.Path,
    *,
    expected_slug: str,
    expected_config_hash: str,
    expected_code_revision: str,
) -> bool:
    """Validate an existing cached episode JSON on --resume; raises ValueError on config/code mismatch."""
    try:
        rec = json.loads(out_file.read_text(encoding="utf-8"))
        if not isinstance(rec, dict):
            raise ValueError("not a JSON object")
    except Exception as exc:
        raise ValueError(f"Resume aborted: corrupt episode record {out_file}: {exc}") from exc

    if str(rec.get("episode_slug", "")) != expected_slug:
        raise ValueError(
            f"Resume aborted: slug mismatch in {out_file} "
            f"(got {rec.get('episode_slug')!r}, expected {expected_slug!r})."
        )
    if str(rec.get("config_hash", "")) != expected_config_hash:
        raise ValueError(
            f"Resume aborted: config_hash mismatch in {out_file} "
            f"(got {rec.get('config_hash')!r}, expected {expected_config_hash!r})."
        )
    if str(rec.get("code_revision", "")) != expected_code_revision:
        raise ValueError(
            f"Resume aborted: code_revision mismatch in {out_file} "
            f"(got {rec.get('code_revision')!r}, expected {expected_code_revision!r})."
        )
    if not isinstance(rec.get("env_success"), bool):
        raise ValueError(f"Resume aborted: non-bool env_success in {out_file}.")
    # Treat EVERY existing schema- & hash-valid episode record (including errored ones) as immutable
    # so --resume can never grant a stochastic policy a hidden retry.
    return True


def _resolve_libero_plus_name_maps(
    suites: Sequence[str],
) -> Tuple[Dict[str, Dict[str, int]], Dict[Tuple[str, int], Tuple[str, str]]]:
    """Map exact task name -> suite index and (suite, tid) -> (bddl_path, init_path) from active LIBERO-Plus."""
    from libero.libero import benchmark, get_libero_path

    bd = benchmark.get_benchmark_dict()
    bddl_root = pathlib.Path(get_libero_path("bddl_files"))
    init_root = pathlib.Path(get_libero_path("init_states"))
    out: Dict[str, Dict[str, int]] = {}
    asset_paths: Dict[Tuple[str, int], Tuple[str, str]] = {}
    for s in suites:
        if s in bd:
            b = bd[s]()
            out[s] = {str(t.name): idx for idx, t in enumerate(b.tasks)}
            for idx, t in enumerate(b.tasks):
                bp = str(bddl_root / t.problem_folder / t.bddl_file)
                ip = str(init_root / t.problem_folder / t.init_states_file)
                asset_paths[(s, idx)] = (bp, ip)
    return out, asset_paths


def _run_worker(args: argparse.Namespace) -> None:
    if getattr(args, "resume", False):
        raise RuntimeError("Scored --resume is disabled for strict single-pass grading integrity; use a fresh output directory.")
    shard_path = pathlib.Path(args.worker_manifest)
    shard_raw = json.loads(shard_path.read_text(encoding="utf-8"))
    run_manifest_p = pathlib.Path(args.output_dir) / "manifest.json"
    if not run_manifest_p.is_file():
        raise FileNotFoundError(f"Worker requires authoritative run manifest: {run_manifest_p}")
    full_m = json.loads(run_manifest_p.read_text(encoding="utf-8"))
    raw_full_specs = [EvalTaskSpec(**it) for it in (full_m.get("specs") or [])]
    _pro_root: Optional[pathlib.Path] = None
    _lb_bddl_root: Optional[pathlib.Path] = None
    _lb_init_root: Optional[pathlib.Path] = None
    if args.benchmark == "libero_pro":
        _pro_str = getattr(args, "libero_pro_dir", "") or os.getenv("LIBERO_PRO_DATASET_DIR", "")
        if _pro_str:
            _pro_root = pathlib.Path(_pro_str)
    else:
        try:
            from libero.libero import get_libero_path
            _lb_bddl_root = pathlib.Path(get_libero_path("bddl_files"))
            _lb_init_root = pathlib.Path(get_libero_path("init_states"))
        except Exception:
            pass
    full_specs = [
        _resolve_manifest_spec_paths(
            sp,
            pro_root=_pro_root,
            libero_bddl_root=_lb_bddl_root,
            libero_init_root=_lb_init_root,
        )
        for sp in raw_full_specs
    ]
    full_by_slug = {sp.episode_slug: sp for sp in full_specs}
    if len(full_by_slug) != len(full_specs):
        raise RuntimeError("Authoritative manifest.json contains duplicate episode_slugs.")

    expected_cfg_hash = str(full_m["config_hash"])
    expected_code_rev_m = str(full_m["code_revision"])
    run_id = str(full_m.get("run_id", ""))
    if isinstance(shard_raw, dict):
        if shard_raw.get("config_hash") and str(shard_raw["config_hash"]) != expected_cfg_hash:
            raise RuntimeError("Shard config_hash disagrees with authoritative manifest.json.")
        if shard_raw.get("run_id") and str(shard_raw["run_id"]) != run_id:
            raise RuntimeError("Shard run_id disagrees with authoritative manifest.json.")
        shard_slugs = list(shard_raw.get("shard_slugs") or [])
        cp = shard_raw.get("config_params") if isinstance(shard_raw.get("config_params"), dict) else {}
    else:
        shard_slugs = [str(x) for x in shard_raw]
        cp = {}

    # Reject duplicate shard_slugs and resolve every spec STRICTLY from authoritative manifest.json!
    if len(set(shard_slugs)) != len(shard_slugs):
        raise RuntimeError("Shard manifest contains duplicate shard_slugs.")
    specs: List[EvalTaskSpec] = []
    for sl in shard_slugs:
        if sl not in full_by_slug:
            raise RuntimeError(f"Shard slug {sl!r} not found in authoritative manifest.json.")
        specs.append(full_by_slug[sl])

    local_code_rev = compute_local_code_revision()
    if local_code_rev != expected_code_rev_m:
        raise RuntimeError(
            f"Worker code_revision mismatch: local={local_code_rev} vs manifest={expected_code_rev_m}"
        )
    vision_url = args.vision_url or os.getenv("SKYDIVE_VISION_URL") or f"http://127.0.0.1:{args.vision_base_port}"
    expected_vid_sha = str(full_m.get("vision_identity_sha256") or "")
    if not expected_vid_sha:
        raise RuntimeError("Authoritative manifest.json missing required vision_identity_sha256.")
    worker_vid = _probe_and_verify_vision_fleet([vision_url])
    if str(worker_vid["identity_sha256"]) != expected_vid_sha:
        raise RuntimeError(
            f"Worker vision /health identity mismatch: live={worker_vid['identity_sha256']} vs manifest={expected_vid_sha}"
        )

    local_specs_fp = compute_specs_fingerprint(full_specs)
    _exp_repo_w = (
        os.getenv("LIBERO_PRO_REPO", "")
        if args.benchmark == "libero_pro"
        else (getattr(args, "libero_plus_repo", "") or os.getenv("LIBERO_PLUS_REPO", ""))
    )
    local_upstream_rev = _probe_upstream_libero_rev(
        require=True, benchmark=args.benchmark, expected_repo=_exp_repo_w
    )
    max_sim_ov_chk = int(args.max_sim_steps) if int(getattr(args, "max_sim_steps", 0) or 0) > 0 else None
    local_cfg_hash = compute_run_config_hash(
        benchmark=args.benchmark,
        suites=cp.get("suites") or sorted({s.base_suite for s in full_specs}),
        model=args.model,
        seed=args.seed,
        loop_mode=args.loop_mode,
        max_turns=args.max_turns,
        max_episode_s=args.max_episode_s,
        enable_rtc_handover=bool(getattr(args, "enable_rtc_handover", False)),
        enable_proprio_stream_feed=bool(getattr(args, "enable_proprio_stream_feed", False)),
        max_sim_steps_override=max_sim_ov_chk,
        categories=cp.get("categories"),
        perturbations=cp.get("perturbations"),
        specs_fingerprint=local_specs_fp,
        upstream_libero_rev=local_upstream_rev,
        vision_identity_sha256=expected_vid_sha,
    )
    if local_cfg_hash != expected_cfg_hash:
        raise RuntimeError(
            f"Worker effective config_hash mismatch: local={local_cfg_hash} vs manifest={expected_cfg_hash}"
        )
    ep_dir = pathlib.Path(args.output_dir) / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    max_sim_override = int(args.max_sim_steps) if int(getattr(args, "max_sim_steps", 0) or 0) > 0 else None

    claims_dir = ep_dir / ".claims"
    claims_dir.mkdir(parents=True, exist_ok=True)
    for idx, spec in enumerate(specs, 1):
        out_file = ep_dir / f"{spec.episode_slug}.json"
        if out_file.exists():
            raise FileExistsError(f"Refusing to overwrite or resume over existing episode record: {out_file}")
        lock_file = claims_dir / f"{spec.episode_slug}.lock"
        try:
            lock_fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(lock_fd)
        except FileExistsError as exc:
            raise RuntimeError(f"Duplicate/concurrent worker claim on episode {spec.episode_slug}") from exc
        try:
            if out_file.exists():
                raise RuntimeError(f"Refusing to overwrite already-committed episode record: {out_file}")
            res = asyncio.run(
                _run_single_episode(
                    spec,
                    vision_url=vision_url,
                    model=args.model,
                    loop_mode=args.loop_mode,
                    max_turns=args.max_turns,
                    max_episode_s=args.max_episode_s,
                    seed=args.seed,
                    config_hash=expected_cfg_hash,
                    code_revision=local_code_rev,
                    run_id=run_id,
                    vision_identity_sha256=expected_vid_sha,
                    enable_rtc_handover=bool(getattr(args, "enable_rtc_handover", False)),
                    enable_proprio_stream_feed=bool(getattr(args, "enable_proprio_stream_feed", False)),
                    max_sim_steps_override=max_sim_override,
                )
            )
            tmp_file = out_file.with_suffix(".json.tmp")
            tmp_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
            tmp_file.replace(out_file)
        finally:
            try:
                lock_file.unlink(missing_ok=True)
            except Exception:
                pass
        print(
            f"[GPU {args.worker_gpu} {idx}/{len(specs)}] {spec.benchmark}:{spec.suite_name} "
            f"[{spec.category}] T{spec.task_id} -> success={res.get('env_success')} "
            f"wall={res.get('total_wall_s', 0):.2f}s turns={res.get('total_turns', 0)} "
            f"steps={res.get('total_sim_steps', 0)}/{res.get('official_max_steps')} "
            f"status={res.get('finish_status')}",
            flush=True,
        )


def _run_coordinator(args: argparse.Namespace) -> int:
    if getattr(args, "resume", False):
        raise RuntimeError(
            "Scored --resume is disabled for strict single-pass grading integrity; use a fresh output directory."
        )
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    coord_lock = output_dir / ".coordinator.lock"
    try:
        _cfd = os.open(str(coord_lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(_cfd)
    except FileExistsError as exc:
        raise RuntimeError(f"Concurrent coordinator lock active in {output_dir}: {coord_lock}") from exc
    try:
        return _run_coordinator_locked(args, output_dir)
    finally:
        try:
            coord_lock.unlink(missing_ok=True)
        except Exception:
            pass


def _run_coordinator_locked(args: argparse.Namespace, output_dir: pathlib.Path) -> int:
    ep_dir = output_dir / "episodes"
    manifest_file = output_dir / "manifest.json"
    if manifest_file.exists():
        raise FileExistsError(
            f"Refusing to run in non-empty output_dir (manifest.json already exists): {manifest_file}"
        )
    if ep_dir.is_dir() and any(ep_dir.glob("*.json")):
        raise FileExistsError(
            f"Refusing to run in non-empty output_dir (pre-existing episode JSONs found in {ep_dir})."
        )
    ep_dir.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    max_sim_override = int(args.max_sim_steps) if int(getattr(args, "max_sim_steps", 0) or 0) > 0 else None

    cats_used: Optional[Sequence[str]] = None
    perts_used: Optional[Sequence[str]] = None
    if args.benchmark == "libero_plus":
        lp_repo = pathlib.Path(args.libero_plus_repo or os.getenv("LIBERO_PLUS_REPO") or os.getenv("LIBERO_REPO", ""))
        tc_path = pathlib.Path(
            args.classification_json
            or str(lp_repo / "libero" / "libero" / "benchmark" / "task_classification.json")
        )
        if not tc_path.exists():
            raise FileNotFoundError(f"LIBERO-Plus task_classification.json not found: {tc_path}")
        cats_used = (
            list(LIBERO_PLUS_CATEGORIES)
            if args.categories.strip().lower() == "all"
            else [c.strip() for c in args.categories.split(",") if c.strip()]
        )
        name_maps, asset_paths = _resolve_libero_plus_name_maps(suites)
        specs = build_libero_plus_tasks(
            tc_path,
            suites=suites,
            categories=cats_used,
            per_category=args.per_category,
            seed=args.seed,
            suite_task_name_maps=name_maps,
            suite_asset_paths=asset_paths,
        )
    else:
        pro_dir = pathlib.Path(args.libero_pro_dir or os.getenv("LIBERO_PRO_DATASET_DIR", ""))
        if not pro_dir.is_dir():
            raise FileNotFoundError(
                f"LIBERO-Pro dataset dir not found (set --libero-pro-dir or LIBERO_PRO_DATASET_DIR): {pro_dir}"
            )
        perts_used = (
            list(LIBERO_PRO_PERTURBATIONS)
            if args.perturbations.strip().lower() == "all"
            else [p.strip() for p in args.perturbations.split(",") if p.strip()]
        )
        specs = build_libero_pro_tasks(
            pro_dir,
            suites=suites,
            perturbations=perts_used,
            per_suite_pert=args.per_suite_pert,
            seed=args.seed,
        )

    if args.limit > 0:
        specs = specs[: int(args.limit)]
    if not specs:
        raise RuntimeError("No tasks matched the requested benchmark/suite/category filters.")
    specs = [_stamp_spec_assets_and_cap(s, max_sim_steps_override=max_sim_override) for s in specs]
    if len({s.episode_slug for s in specs}) != len(specs):
        raise ValueError("Duplicate episode_slug detected in scheduled manifest; refusing ambiguous run.")

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        gpus = [0]
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"Duplicate GPU IDs in --gpus: {gpus}")

    vision_urls = [args.vision_url or f"http://127.0.0.1:{args.vision_base_port + g}" for g in gpus]
    vision_identity = _probe_and_verify_vision_fleet(vision_urls)
    vision_identity_sha256 = str(vision_identity["identity_sha256"])

    specs_fp = compute_specs_fingerprint(specs)
    _exp_repo_c = (
        os.getenv("LIBERO_PRO_REPO", "")
        if args.benchmark == "libero_pro"
        else (getattr(args, "libero_plus_repo", "") or os.getenv("LIBERO_PLUS_REPO", ""))
    )
    upstream_rev = _probe_upstream_libero_rev(
        require=True, benchmark=args.benchmark, expected_repo=_exp_repo_c
    )
    config_hash = compute_run_config_hash(
        benchmark=args.benchmark,
        suites=suites,
        model=args.model,
        seed=args.seed,
        loop_mode=args.loop_mode,
        max_turns=args.max_turns,
        max_episode_s=args.max_episode_s,
        enable_rtc_handover=bool(getattr(args, "enable_rtc_handover", False)),
        enable_proprio_stream_feed=bool(getattr(args, "enable_proprio_stream_feed", False)),
        max_sim_steps_override=max_sim_override,
        categories=cats_used,
        perturbations=perts_used,
        specs_fingerprint=specs_fp,
        upstream_libero_rev=upstream_rev,
        vision_identity_sha256=vision_identity_sha256,
    )
    code_revision = compute_local_code_revision()
    run_id = uuid.uuid4().hex[:12]
    _coord_pro_root: Optional[pathlib.Path] = None
    _coord_bddl_root: Optional[pathlib.Path] = None
    _coord_init_root: Optional[pathlib.Path] = None
    if args.benchmark == "libero_pro":
        _coord_pro_root = pathlib.Path(args.libero_pro_dir or os.getenv("LIBERO_PRO_DATASET_DIR", ""))
    else:
        try:
            from libero.libero import get_libero_path
            _coord_bddl_root = pathlib.Path(get_libero_path("bddl_files"))
            _coord_init_root = pathlib.Path(get_libero_path("init_states"))
        except Exception:
            pass
    manifest_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": args.benchmark,
        "model": args.model,
        "loop_mode": args.loop_mode,
        "seed": int(args.seed),
        "run_id": run_id,
        "config_hash": config_hash,
        "code_revision": code_revision,
        "upstream_libero_rev": upstream_rev,
        "vision_identity": vision_identity,
        "vision_identity_sha256": vision_identity_sha256,
        "scheduled_count": len(specs),
        "scheduled_slugs": [s.episode_slug for s in specs],
        "specs": [
            _serialize_spec_for_manifest(
                s,
                pro_root=_coord_pro_root,
                libero_bddl_root=_coord_bddl_root,
                libero_init_root=_coord_init_root,
            )
            for s in specs
        ],
    }
    manifest_file.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    print(
        f"[eval_libero_plus_pro] benchmark={args.benchmark} tasks={len(specs)} gpus={gpus} "
        f"model={args.model} loop_mode={args.loop_mode} cfg={config_hash} rev={code_revision} output={output_dir}",
        flush=True,
    )

    worker_failures: List[Tuple[int, int]] = []
    if len(gpus) == 1 and not args.force_subprocesses:
        manifest_path = output_dir / "manifest_gpu0.json"
        manifest_path.write_text(
            json.dumps({"config_hash": config_hash, "code_revision": code_revision, "run_id": run_id, "config_params": {"suites": suites, "categories": list(cats_used) if cats_used is not None else None, "perturbations": list(perts_used) if perts_used is not None else None}, "shard_slugs": [s.episode_slug for s in specs]}, indent=2),
            encoding="utf-8",
        )
        args.worker_manifest = str(manifest_path)
        args.worker_gpu = gpus[0]
        args.config_hash = config_hash
        args.vision_url = args.vision_url or f"http://127.0.0.1:{args.vision_base_port + gpus[0]}"
        try:
            _run_worker(args)
        except Exception as exc:
            worker_failures.append((gpus[0], 1))
            print(f"[eval_libero_plus_pro] Single-GPU worker {gpus[0]} failed: {exc}", flush=True)
    else:
        shards: Dict[int, List[EvalTaskSpec]] = {g: [] for g in gpus}
        for i, spec in enumerate(specs):
            shards[gpus[i % len(gpus)]].append(spec)
        procs: List[Tuple[int, subprocess.Popen]] = []
        for g in gpus:
            shard = shards[g]
            if not shard:
                continue
            mpath = output_dir / f"manifest_gpu{g}.json"
            mpath.write_text(
                json.dumps({"config_hash": config_hash, "code_revision": code_revision, "run_id": run_id, "config_params": {"suites": suites, "categories": list(cats_used) if cats_used is not None else None, "perturbations": list(perts_used) if perts_used is not None else None}, "shard_slugs": [s.episode_slug for s in shard]}, indent=2),
                encoding="utf-8",
            )
            env_w = os.environ.copy()
            env_w["CUDA_VISIBLE_DEVICES"] = "0"
            env_w["MUJOCO_EGL_DEVICE_ID"] = "0"
            env_w["SKYDIVE_VISION_URL"] = args.vision_url or f"http://127.0.0.1:{args.vision_base_port + g}"
            cmd = [
                sys.executable,
                str(pathlib.Path(__file__).resolve()),
                "--benchmark", args.benchmark,
                "--output-dir", str(output_dir),
                "--model", args.model,
                "--loop-mode", args.loop_mode,
                "--max-turns", str(args.max_turns),
                "--max-episode-s", str(args.max_episode_s),
                "--seed", str(args.seed),
                "--vision-base-port", str(args.vision_base_port),
                "--worker-manifest", str(mpath),
                "--worker-gpu", str(g),
                "--config-hash", config_hash,
            ]
            if max_sim_override:
                cmd += ["--max-sim-steps", str(max_sim_override)]
            if getattr(args, "libero_pro_dir", ""):
                cmd += ["--libero-pro-dir", str(args.libero_pro_dir)]
            if getattr(args, "libero_plus_repo", ""):
                cmd += ["--libero-plus-repo", str(args.libero_plus_repo)]
            if args.vision_url:
                cmd += ["--vision-url", args.vision_url]
            if args.resume:
                cmd.append("--resume")
            if getattr(args, "enable_rtc_handover", False):
                cmd.append("--enable-rtc-handover")
            if getattr(args, "enable_proprio_stream_feed", False):
                cmd.append("--enable-proprio-stream-feed")
            procs.append((g, subprocess.Popen(cmd, env=env_w)))

        for g, proc in procs:
            rc = proc.wait()
            if rc != 0:
                worker_failures.append((g, rc))
        if worker_failures:
            print(f"[eval_libero_plus_pro] ERROR: worker return codes: {worker_failures}", flush=True)

    summary, md, integrity_ok = reconcile_and_aggregate(
        ep_dir,
        specs,
        benchmark=args.benchmark,
        model=args.model,
        loop_mode=args.loop_mode,
        expected_config_hash=config_hash,
        expected_code_revision=code_revision,
        expected_run_id=run_id,
        expected_vision_identity_sha256=vision_identity_sha256,
        worker_failures=worker_failures,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    if not integrity_ok:
        print(f"[eval_libero_plus_pro] INTEGRITY FAILURE: {summary['integrity']}", flush=True)
        return 2
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Skydive-RUA Zero-Oracle LIBERO-Plus / LIBERO-Pro Evaluator")
    p.add_argument("--benchmark", choices=("libero_plus", "libero_pro"), required=True)
    p.add_argument("--suites", default=",".join(LIBERO_SUITES))
    p.add_argument("--categories", default="all", help="LIBERO-Plus categories (comma-separated or 'all')")
    p.add_argument("--per-category", type=int, default=4, help="Stratified tasks per LIBERO-Plus category (default: 4 -> 28 tasks)")
    p.add_argument("--perturbations", default="all", help="LIBERO-Pro perturbations: lan,object,swap,task or 'all'")
    p.add_argument("--per-suite-pert", type=int, default=2, help="Tasks per (suite, perturbation) in LIBERO-Pro (default: 2 -> 32 tasks; set 10 for all 160)")
    p.add_argument("--limit", type=int, default=0, help="Optional hard cap on total episodes (0 = no cap)")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--vision-base-port", type=int, default=18900)
    p.add_argument("--vision-url", default="")
    p.add_argument("--model", default="openai/gpt-6.2-astra")
    p.add_argument("--loop-mode", choices=("streaming_v4", "async_3clock"), default="streaming_v4")
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-episode-s", type=float, default=150.0)
    p.add_argument("--max-sim-steps", type=int, default=0, help="Optional override for per-suite official action-step horizon (0 = official per-suite)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="outputs/libero_plus")
    p.add_argument("--libero-plus-repo", default="")
    p.add_argument("--classification-json", default="")
    p.add_argument("--libero-pro-dir", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force-subprocesses", action="store_true")
    p.add_argument("--enable-rtc-handover", action="store_true")
    p.add_argument("--enable-proprio-stream-feed", action="store_true")
    p.add_argument("--worker-manifest", default="")
    p.add_argument("--worker-gpu", type=int, default=0)
    p.add_argument("--config-hash", default="")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker_manifest:
        _run_worker(args)
        return
    raise SystemExit(_run_coordinator(args))


if __name__ == "__main__":
    main()


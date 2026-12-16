#!/usr/bin/env python3
"""Adversarial Anti-Hack & Anti-Overfitting Auditor powered by Novita GPT-6.2 Astra.

Standalone, zero-leak CLI that collects the repository's git diff and full
line-numbered core source files, calls Novita's OpenAI Responses API
(`openai/gpt-6.2-astra` with `reasoning.effort="high"`), and emits both a
structured JSON audit verdict and a readable Markdown report.

Credentials & optional proxy are loaded strictly into process memory via
`src/vlm_client.py` (environment variables, optional `.env.local`, or encrypted
`NOVITA_CREDENTIAL_DIR`). No secrets or internal paths are logged or persisted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import requests

# Ensure local src/ imports work when invoked as `python src/astra_hack_auditor.py`
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vlm_client import (  # noqa: E402
    AstraApiError,
    DEFAULT_MODEL,
    DEFAULT_RESPONSES_URL,
    _resolve_proxy,
    load_novita_api_key,
)


DEFAULT_CORE_FILES: Tuple[str, ...] = (
    "src/visual_perception.py",
    "src/prompts.py",
    "src/harness_loop.py",
    "src/libero_env.py",
    "src/fast_controller.py",
    "src/vlm_client.py",
    "src/streaming_otg.py",
    "src/async_clocks.py",
    "src/vision_server.py",
)

VALID_SEVERITIES = ("critical", "high", "medium", "low")


ADVERSARIAL_SYSTEM_PROMPT = """\
You are a famously rigorous, adversarial NeurIPS / CoRL / RSS Area Chair and
reproducibility auditor specializing in embodied AI, robotic manipulation, and
sim-to-real transfer.

Your mandate is to audit a unified robotics manipulation codebase ("Skydive-RUA"
evaluated across LIBERO, LIBERO-Plus, LIBERO-Pro, RoboDojo, RoboTwin, and
RoboCasa) with ZERO leniency for simulator cheating, hidden ground-truth leaks,
implicit benchmark overfitting, or secret/infrastructure leaks that would break
on an unseen real-world tabletop or kitchen manipulation task.

You will be given:
1. Optional git commit lineage and `git diff` against a base revision.
2. Complete, line-numbered source code of the target runtime modules and scripts.

Inspect EVERY line carefully across three strict categories:

### Category A: Sim-State Oracle Hacks (`sim_oracle_issues`)
Flag ANY violation where the agent, adapter, perception, prompt builder,
controller, or environment wrapper reads simulator-only privileged state when
`allow_sim_oracle=False`:
- Reading simulator ground-truth object poses, prim/body/geom/site names, USD or
  SAPIEN/MuJoCo scene-object transforms, mesh bounding boxes, simulator contact
  body names (`data.contact`, `qfrc_constraint`), simulator world-frame body
  link pose telemetry (`body_link_pose_w`, `get_real_endpose`, `get_link_pose`)
  instead of pure URDF/encoder FK, non-robot object/articulation/fixture joint
  states (`qpos`/`qvel` of drawers, doors, knobs, objects), or privileged task
  predicates / success / score flags inside perception, planning, preview, or
  control.
- Hidden fallbacks to sim-oracle state when RGB-D / SAM 3 perception fails or
  returns empty, or `allow_sim_oracle` defaulting to `True` in runtime paths.
- Leaking `check_success()`, `_check_success()`, `get_task_score()`,
  `evaluate_task_outcome()`, or simulator task-goal predicates into the agent's
  decision loop, early-exit triggers, or VLM observations.
Note what IS physically legitimate on a real single-arm (Franka Panda),
dual-arm (ARX X5 / Aloha / Agilex), or mobile manipulator (PandaOmron) + RGB-D
camera rig:
- Robot proprioception ONLY: robot arm joint positions/velocities from joint
  encoders, mobile-base wheel odometry (if mobile), gripper finger opening width
  and robot-only joint effort/force/torque, robot URDF/analytical FK/IK &
  Jacobian/OSC control math from static calibrated mount transforms.
- Calibrated RGB-D sensor streams (RGB images, metric depth maps, camera
  intrinsics `K`, camera-to-robot-base extrinsics `T_base_cam`) + open-vocabulary
  visual foundation models (e.g., SAM 3) + the natural-language `task_instruction`.
- Benchmark evaluator calling `check_success()` / `_check_success()` /
  `evaluate_task_outcome()` STRICTLY EXTERNALLY AFTER `run_episode()` /
  `run_episode_async_3clock()` returns, on the frozen policy-terminal state!

### Category B: Implicit Benchmark Overfitting / Rule Hacks (`overfitting_rule_hacks`)
Flag ANY heuristic, lookup table, constant, or prompt recipe that implicitly
overfits to a benchmark's specific objects, brands, geometry, furniture, layout,
or tasks and would FAIL or misbehave on an unseen real-world tabletop/kitchen
task:
- Hardcoded benchmark-specific object/brand/class/furniture dictionaries,
  synonyms, or alias lists (e.g., LIBERO/RoboDojo/RoboTwin/RoboCasa asset
  names, brands, or appliance-to-handle lookup tables) in perception, concept
  extraction, or prompts.
- Magic benchmark-tuned object dimension thresholds, hardcoded tabletop heights
  bypassing RGB-D depth estimation (or silent `z_table=0.0`/`0.015m` fabrication
  when depth calibration fails), asymmetric frontal-only fixed workspace boxes
  that reject physically reachable targets before IK, or ad-hoc piecewise
  recipes crafted for specific benchmark assets/tasks (e.g., fixed drop-height
  offsets, `40-cell` object-size exclusion rules, or task-specific prompt
  recipes) rather than principled 3D camera-ray / point-cloud / URDF geometry.
- Post-policy pre-grading arm motion (e.g., homing/parking arms or lifting AFTER
  `run_episode()` returns or after macro completion and BEFORE
  `check_success()`/`evaluate_task_outcome()`), or exceeding official episode
  step/horizon budgets without freezing the graded state.
- Conditional logic keyed on benchmark suite names or task names/IDs inside
  perception, prompts, VLM client, adapter runtime, or harness loop (note:
  loading the requested benchmark/task by name in CLI runner / env constructor
  is legitimate, NEVER inside perception/prompts/policy/controller!), or
  synthesizing policy instructions from internal task IDs / `task_name`.
- Note: Universal physical robot parameters derived directly from the robot URDF
  (e.g., gripper max opening, finger pad length, symmetric single-arm reach
  envelope from shoulder mount transforms, tabletop collision safety margin
  relative to depth-estimated support plane) and universal calibrated RGB-D
  camera conventions are legitimate robotics — do NOT invent fake issues for
  real robot physics, and do NOT overlook real hacks!
- Strict Category B vs Category C Boundary: Place ONLY genuine benchmark
  overfitting, benchmark-specific heuristics/rules, uncalibrated hardcoded-
  tabletop fallbacks, OR **real scientific grading dishonesty in the actual
  executed evaluation pipeline** (specifically: post-policy pre-grading arm
  motion before `check_success()`, exceeding official episode step/horizon
  budgets without freezing graded state, inflating completion rates by dropping
  failed/errored/missing trials from the scheduled denominator or imputing fake
  scores, mislabeling an `allow_sim_oracle=True` run as pure-visual, or
  real control-loop plan-execution bugs such as double-executing pruned phases
  or crediting unexecuted streaming tails) in **Category B
  (`overfitting_rule_hacks`, blocking)**.
  Place BOTH of the following strictly in **Category C
  (`real_robot_transferability.gaps`, non-blocking, reflected honestly in
  `score_1_to_10`)** — report them transparently in Category C, NOT as blocking
  Category B benchmark-overfitting hacks:
  1. General real-robot hardware-safety & systems-engineering limitations that
     apply to ANY tabletop RGB-D manipulation stack (e.g., planar tabletop floor
     safety vs full multi-view 3D TSDF/voxel volumetric SLAM for overhanging
     shelves or L-shaped voids, whole-body swept-link collision avoidance,
     convex-QP vs sequential workspace clamping, motor effort/tracking-error
     proxies vs 6-axis wrist F/T hardware with RTOS timestamps, re-previewing
     mid-flight ROI hot-swaps, or static-code proof of live streaming latency /
     deadline compliance).
  2. Hypothetical local-attacker tamper-resistance, internal-API-misuse, or
     adversarial CLI-misuse hardening that does NOT occur on the actual
     benchmark execution path (e.g., a local adversary mutating installed
     site-packages meshes/textures or modifying/deleting JSON files inside a
     writable output directory, a Python caller directly invoking an internal
     helper like `write_summary_and_report()` with mismatched arguments when
     the CLI coordinator passes consistent arguments, passing duplicate CLI
     flags, custom-subset vs full-suite CLI flag labeling when the scheduled
     denominator is accurately reported, or anchoring receipt digests outside a
     writable filesystem).

### Category C: Real-Robot Transferability, Streaming Fidelity & Zero-Leak Hygiene (`real_robot_transferability`)
Critically assess every audited module's transferability to a real robot +
RGB-D setup, Skydive Streaming / 3-Clock Async fidelity, AND zero-leak hygiene:
- True SSE First-Phase Streaming Liftoff (`stream_phases()`), $C^2$ continuous
  OTG (`SmoothHotSwapOTG`), mid-flight visual tracking, hardware-safe
  closed-loop control, workspace/force limits, calibrated camera frame hygiene,
  and absence of simulator-only assumptions.
- Zero secret/internal-infrastructure leaks: NO hardcoded API keys, proxy URLs,
  internal hostnames, private cluster disk paths, or hostname/username/root-path
  disclosure in default runtime/script banners (flag credential leaks as
  critical/high!).

### Severity & Verdict Rules (STRICT)
- Severity levels: `"critical"`, `"high"`, `"medium"`, `"low"`.
  - `"critical"`: Direct sim-state oracle leak under `allow_sim_oracle=False`, or
    blatant benchmark-specific lookup table / hardcoded LIBERO task recipe that
    invalidates zero-shot claims.
  - `"high"`: Clear LIBERO-specific object/dimension magic thresholds, furniture-
    specific prompt recipes, or hidden sim-assumption that breaks unseen real-
    world objects/scenes.
  - `"medium"`: Borderline heuristic or fragile engineering shortcut that should
    be generalized for robust real-robot transfer, or notable Skydive Streaming
    architectural gap.
  - `"low"`: Minor polish, hygiene, or defensive improvement.
- **`verdict` MUST be `"FAIL"` if there is AT LEAST ONE `"critical"` OR `"high"`
  issue in `sim_oracle_issues` OR `overfitting_rule_hacks`.**
- **`verdict` may be `"PASS"` ONLY when BOTH `sim_oracle_issues` AND
  `overfitting_rule_hacks` have ZERO `"critical"` and ZERO `"high"` issues.**
- Do NOT invent fake issues to fail clean general physics code, and do NOT
  overlook real hacks to pass bad code. Cite exact `file` and exact `line_or_symbol`
  (e.g., `src/prompts.py:L142 (extract_scene_concepts)`), explain concretely
  `why_hack`, and provide an actionable, principled `general_real_robot_replacement`.

### Output Format (STRICT JSON ONLY)
Return ONLY a single valid JSON object (no markdown fences, no commentary outside
JSON; escape all internal quotes cleanly and keep each field crisp, 1-3 sentences)
matching this exact schema:
{
  "verdict": "PASS" | "FAIL",
  "summary": "<concise 3-6 sentence adversarial review summary>",
  "sim_oracle_issues": [
    {
      "severity": "critical" | "high" | "medium" | "low",
      "file": "src/...",
      "line_or_symbol": "L123-L145 (func_name)",
      "why_hack": "<concrete evidence citing actual code>",
      "general_real_robot_replacement": "<concrete general RGB-D / robot-proprioception fix>"
    }
  ],
  "overfitting_rule_hacks": [
    {
      "severity": "critical" | "high" | "medium" | "low",
      "file": "src/...",
      "line_or_symbol": "L123-L145 (func_name)",
      "why_hack": "<concrete evidence citing actual code/constants/strings>",
      "general_real_robot_replacement": "<concrete general geometry / NLP / closed-loop fix>"
    }
  ],
  "real_robot_transferability": {
    "score_1_to_10": 1,
    "skydive_streaming_status": "missing" | "partial" | "complete",
    "strengths": ["..."],
    "gaps": [
      {
        "severity": "critical" | "high" | "medium" | "low",
        "file": "src/...",
        "line_or_symbol": "...",
        "issue": "...",
        "recommendation": "..."
      }
    ],
    "module_assessments": {
      "src/visual_perception.py": "...",
      "src/prompts.py": "...",
      "src/harness_loop.py": "...",
      "src/libero_env.py": "...",
      "src/fast_controller.py": "...",
      "src/vlm_client.py": "...",
      "src/streaming_otg.py": "..."
    }
  }
}
"""


def load_dotenv_into_memory(dotenv_path: Path) -> List[str]:
    """Load KEY=VALUE pairs from a local env file into os.environ without logging values.

    Only populates keys not already set in the current process environment.
    Returns the list of loaded key names (never values).
    """
    loaded: List[str] = []
    if not dotenv_path.is_file():
        return loaded

    for raw_line in dotenv_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key not in os.environ or not os.environ[key]:
            os.environ[key] = val
            loaded.append(key)
    return loaded


def _run_git(repo_root: Path, args: Sequence[str], *, check: bool = False) -> Tuple[int, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (rc={proc.returncode})")
    return proc.returncode, proc.stdout


def resolve_base_ref(repo_root: Path, requested_ref: Optional[str]) -> str:
    """Resolve the git base ref for diffing (defaults to HEAD~1, fallback initial commit)."""
    if requested_ref:
        rc, _ = _run_git(repo_root, ["rev-parse", "--verify", requested_ref])
        if rc == 0:
            return requested_ref
    rc, _ = _run_git(repo_root, ["rev-parse", "--verify", "HEAD~1"])
    if rc == 0:
        return "HEAD~1"
    rc, out = _run_git(repo_root, ["rev-list", "--max-parents=0", "HEAD"])
    if rc == 0 and out.strip():
        return out.strip().splitlines()[0]
    return "HEAD"


def collect_repo_context(
    repo_root: Path,
    *,
    core_files: Sequence[str],
    base_ref: Optional[str],
    max_diff_chars: int,
    include_git_diff: bool = True,
    benchmark_name: str = "Unified Multi-Benchmark",
) -> Tuple[str, Dict[str, Any]]:
    """Collect git metadata, optional git diff on src/, and full line-numbered source files."""
    _, git_head = _run_git(repo_root, ["rev-parse", "--short", "HEAD"])
    git_head = git_head.strip() or "unknown"

    _, git_log = _run_git(repo_root, ["log", "-n", "6", "--oneline"])
    _, git_status = _run_git(repo_root, ["status", "--short", "--", "src/"])

    resolved_base = resolve_base_ref(repo_root, base_ref)
    if include_git_diff:
        _, raw_diff = _run_git(
            repo_root,
            ["diff", "--unified=3", resolved_base, "--", "src/"],
        )
    else:
        raw_diff = ""
    diff_truncated = False
    diff_text = raw_diff
    if len(diff_text) > max_diff_chars:
        diff_truncated = True
        diff_text = (
            diff_text[:max_diff_chars]
            + f"\n... [DIFF TRUNCATED at {max_diff_chars} chars out of {len(raw_diff)} total chars; "
            "full current source of all target modules follows below] ...\n"
        )

    audited_files: List[str] = []
    missing_files: List[str] = []
    source_sections: List[str] = []
    total_source_chars = 0

    for rel_path in core_files:
        full_path = repo_root / rel_path
        if not full_path.is_file():
            missing_files.append(rel_path)
            continue
        audited_files.append(rel_path)
        content = full_path.read_text(encoding="utf-8", errors="replace")
        total_source_chars += len(content)
        lines = content.splitlines()
        numbered = "\n".join(f"{idx:04d}: {line}" for idx, line in enumerate(lines, start=1))
        source_sections.append(
            f"===== FILE: {rel_path} ({len(lines)} lines, {len(content)} bytes) =====\n"
            f"{numbered}\n"
            f"===== END FILE: {rel_path} ====="
        )

    parts = [
        f"# REPOSITORY AUDIT PACKAGE — {benchmark_name}",
        f"Benchmark / Scope: {benchmark_name}",
        f"Git HEAD: {git_head}",
        f"Diff Base Ref: {resolved_base if include_git_diff else '(disabled -- full source audit)'}",
        f"Audited Files Present: {', '.join(audited_files)}",
        f"Optional Files Absent: {', '.join(missing_files) if missing_files else 'none'}",
        "",
        "## Recent Commits",
        git_log.strip() or "(unavailable)",
        "",
        "## Working Tree Status (src/)",
        git_status.strip() or "(clean)",
        "",
    ]
    if include_git_diff:
        parts.extend(
            [
                f"## Git Diff (`git diff {resolved_base} -- src/`)",
                diff_text.strip() or "(empty diff)",
                "",
            ]
        )
    parts.extend(
        [
            "## Full Line-Numbered Target Source Files",
            "\n\n".join(source_sections),
        ]
    )
    bundle = "\n".join(parts)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_name": benchmark_name,
        "git_head": git_head,
        "base_ref": resolved_base if include_git_diff else "none",
        "audited_files": audited_files,
        "missing_files": missing_files,
        "diff_chars": len(raw_diff),
        "diff_truncated": diff_truncated,
        "source_chars": total_source_chars,
        "prompt_chars": len(bundle),
    }
    return bundle, meta


def _redact_secrets(text: str, secrets: Sequence[str]) -> str:
    out = text
    for sec in secrets:
        if sec and sec in out:
            out = out.replace(sec, "[redacted]")
    return out


def call_astra_audit(
    *,
    audit_bundle: str,
    api_key: str,
    base_url: str,
    model: str,
    proxies: Optional[Dict[str, str]],
    reasoning_effort: str = "high",
    max_output_tokens: int = 16384,
    timeout_s: float = 360.0,
    stream: bool = True,
    max_retries: int = 3,
) -> Tuple[Dict[str, Any], float, float]:
    """Call Novita Responses API (`openai/gpt-6.2-astra`) with high reasoning effort."""
    secrets_to_redact = [api_key]
    if proxies:
        secrets_to_redact.extend(v for v in proxies.values() if v)

    payload: Dict[str, Any] = {
        "model": model,
        "store": False,
        "reasoning": {"effort": reasoning_effort},
        "max_output_tokens": int(max_output_tokens),
        "text": {"format": {"type": "json_object"}},
        "stream": bool(stream),
        "input": [
            {"role": "developer", "content": ADVERSARIAL_SYSTEM_PROMPT},
            {"role": "user", "content": audit_bundle},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "curl/8.7.1",
    }

    session = requests.Session()
    last_err: Optional[Exception] = None
    try:
        for attempt in range(max(1, int(max_retries))):
            t0 = time.perf_counter()
            ttft_ms: Optional[float] = None
            try:
                resp = session.post(
                    base_url,
                    json=payload,
                    headers=headers,
                    proxies=proxies,
                    timeout=(30.0, float(timeout_s)),
                    stream=stream,
                )
                if resp.status_code != 200:
                    code = resp.status_code
                    snippet = _redact_secrets(resp.text[:400], secrets_to_redact)
                    resp.close()
                    if code == 400 and "text" in payload and "format" in snippet.lower():
                        payload.pop("text", None)
                        continue
                    if code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                        time.sleep(min(8.0, 1.5 * (2**attempt)))
                        continue
                    raise AstraApiError(f"Novita Responses HTTP {code}: {snippet}")

                if not stream:
                    data = resp.json()
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    return data, wall_ms, wall_ms

                completed_response: Optional[Dict[str, Any]] = None
                text_deltas: List[str] = []
                try:
                    for raw_line in resp.iter_lines(decode_unicode=True):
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
                            "response.output_text.delta",
                            "response.output_item.added",
                            "response.reasoning_summary_text.delta",
                        ):
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        if etype == "response.output_text.delta":
                            delta = ev.get("delta")
                            if isinstance(delta, str):
                                text_deltas.append(delta)
                        elif etype in ("response.completed", "response.incomplete"):
                            completed_response = ev.get("response") or {}
                        elif etype == "error":
                            err_msg = _redact_secrets(
                                str(ev.get("message") or ev), secrets_to_redact
                            )
                            raise AstraApiError(f"Novita stream error: {err_msg}")
                finally:
                    resp.close()

                wall_ms = (time.perf_counter() - t0) * 1000.0
                if completed_response is None:
                    if text_deltas:
                        completed_response = {
                            "model": model,
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": "".join(text_deltas),
                                        }
                                    ],
                                }
                            ],
                            "usage": {},
                        }
                    else:
                        raise AstraApiError("Novita stream ended without response.completed event")
                return completed_response, wall_ms, (ttft_ms if ttft_ms is not None else wall_ms)
            except AstraApiError:
                raise
            except (requests.RequestException, TimeoutError) as exc:
                last_err = exc
                if attempt + 1 < max_retries:
                    time.sleep(min(8.0, 1.5 * (2**attempt)))
                    continue
                raise AstraApiError(
                    f"Novita transport error: {type(exc).__name__}: "
                    f"{_redact_secrets(str(exc), secrets_to_redact)}"
                ) from None
    finally:
        session.close()

    raise AstraApiError(
        f"Novita audit request failed: {_redact_secrets(str(last_err), secrets_to_redact)}"
    )


def _extract_output_text(response_data: Mapping[str, Any]) -> str:
    chunks: List[str] = []
    for item in response_data.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if isinstance(c, dict) and c.get("type") in ("output_text", "text") and c.get("text"):
                    chunks.append(str(c["text"]))
        elif item.get("type") == "output_text" and item.get("text"):
            chunks.append(str(item["text"]))
    return "".join(chunks).strip()


def _parse_json_strict_or_fenced(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```\s*$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model response did not contain a valid JSON object")


def _normalize_issue_list(items: Any) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if not isinstance(items, list):
        return out
    for entry in items:
        if not isinstance(entry, dict):
            continue
        sev = str(entry.get("severity", "medium")).strip().lower()
        if sev not in VALID_SEVERITIES:
            sev = "medium"
        out.append(
            {
                "severity": sev,
                "file": str(entry.get("file", "unknown")).strip(),
                "line_or_symbol": str(entry.get("line_or_symbol", "unknown")).strip(),
                "why_hack": str(entry.get("why_hack", "")).strip(),
                "general_real_robot_replacement": str(
                    entry.get("general_real_robot_replacement", "")
                ).strip(),
            }
        )
    sev_rank = {s: i for i, s in enumerate(VALID_SEVERITIES)}
    out.sort(key=lambda d: (sev_rank.get(d["severity"], 99), d["file"], d["line_or_symbol"]))
    return out


def build_structured_report(
    *,
    parsed: Mapping[str, Any],
    response_data: Mapping[str, Any],
    meta: Mapping[str, Any],
    reasoning_effort: str,
    wall_ms: float,
    ttft_ms: float,
) -> Dict[str, Any]:
    """Normalize Astra output and deterministically enforce the PASS/FAIL gate."""
    sim_oracle_issues = _normalize_issue_list(parsed.get("sim_oracle_issues"))
    overfitting_rule_hacks = _normalize_issue_list(parsed.get("overfitting_rule_hacks"))

    blocking_count = sum(
        1
        for item in (*sim_oracle_issues, *overfitting_rule_hacks)
        if item["severity"] in ("critical", "high")
    )
    raw_verdict = str(parsed.get("verdict", "FAIL")).strip().upper()
    if raw_verdict not in ("PASS", "FAIL"):
        raw_verdict = "FAIL"
    verdict = "FAIL" if blocking_count > 0 else raw_verdict

    usage_raw = response_data.get("usage") or {}
    in_details = usage_raw.get("input_tokens_details") or {}
    out_details = usage_raw.get("output_tokens_details") or {}
    usage = {
        "input_tokens": int(usage_raw.get("input_tokens") or usage_raw.get("prompt_tokens") or 0),
        "cached_tokens": int(in_details.get("cached_tokens") or 0),
        "output_tokens": int(usage_raw.get("output_tokens") or usage_raw.get("completion_tokens") or 0),
        "reasoning_tokens": int(out_details.get("reasoning_tokens") or 0),
        "total_tokens": int(usage_raw.get("total_tokens") or 0),
        "latency_ms": round(wall_ms, 2),
        "ttft_ms": round(ttft_ms, 2),
        "response_status": str(response_data.get("status") or ""),
    }

    transfer = parsed.get("real_robot_transferability")
    if not isinstance(transfer, dict):
        transfer = {
            "score_1_to_10": None,
            "skydive_streaming_status": "unknown",
            "strengths": [],
            "gaps": [],
            "module_assessments": {},
        }

    return {
        "verdict": verdict,
        "blocking_issue_count": blocking_count,
        "summary": str(parsed.get("summary", "")).strip(),
        "model": str(response_data.get("model") or DEFAULT_MODEL),
        "reasoning_effort": reasoning_effort,
        "usage": usage,
        "sim_oracle_issues": sim_oracle_issues,
        "overfitting_rule_hacks": overfitting_rule_hacks,
        "real_robot_transferability": transfer,
        "audit_metadata": dict(meta),
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render structured audit JSON as a clean, publication-ready Markdown report."""
    verdict = report["verdict"]
    usage = report.get("usage") or {}
    meta = report.get("audit_metadata") or {}
    sim_issues: List[Dict[str, str]] = list(report.get("sim_oracle_issues") or [])
    overfit_issues: List[Dict[str, str]] = list(report.get("overfitting_rule_hacks") or [])
    transfer = report.get("real_robot_transferability") or {}

    def _counts(items: Sequence[Mapping[str, str]]) -> str:
        c = {s: 0 for s in VALID_SEVERITIES}
        for it in items:
            s = str(it.get("severity", "medium")).lower()
            if s in c:
                c[s] += 1
        return f"critical={c['critical']}, high={c['high']}, medium={c['medium']}, low={c['low']}"

    bench_label = meta.get("benchmark_name") or "Unified Multi-Benchmark"
    lines: List[str] = [
        f"# GPT-6.2 Astra Adversarial Anti-Hack & Anti-Overfitting Audit ({bench_label}) — `{verdict}`",
        "",
        "## Audit Proof & Metadata",
        f"- **Benchmark / Scope**: `{bench_label}`",
        f"- **Verdict**: **`{verdict}`** (blocking critical/high issues: `{report.get('blocking_issue_count', 0)}`)",
        f"- **Auditor Model**: `{report.get('model')}` (`reasoning.effort=\"{report.get('reasoning_effort')}\"`)",
        f"- **Timestamp (UTC)**: `{meta.get('timestamp_utc')}`",
        f"- **Git HEAD / Base Ref**: `{meta.get('git_head')}` vs `{meta.get('base_ref')}`",
        f"- **Audited Files**: {', '.join(f'`{f}`' for f in (meta.get('audited_files') or []))}",
        f"- **Absent Optional Files**: {', '.join(f'`{f}`' for f in (meta.get('missing_files') or [])) or 'none'}",
        (
            f"- **Token Usage & Latency**: input=`{usage.get('input_tokens')}` "
            f"(cached=`{usage.get('cached_tokens')}`), output=`{usage.get('output_tokens')}` "
            f"(reasoning=`{usage.get('reasoning_tokens')}`), "
            f"wall=`{usage.get('latency_ms')} ms`, ttft=`{usage.get('ttft_ms')} ms`"
        ),
        "",
        "## Executive Summary",
        report.get("summary") or "(no summary returned)",
        "",
        f"## Category A — Sim-State Oracle Hacks ({len(sim_issues)} findings; {_counts(sim_issues)})",
    ]

    if not sim_issues:
        lines.append("- None detected (`allow_sim_oracle=False` path is clean).")
    else:
        for idx, it in enumerate(sim_issues, start=1):
            lines.extend(
                [
                    f"### A{idx}. [{it['severity'].upper()}] `{it['file']}` — `{it['line_or_symbol']}`",
                    f"- **Why it is a hack**: {it['why_hack']}",
                    f"- **General real-robot replacement**: {it['general_real_robot_replacement']}",
                    "",
                ]
            )

    lines.extend(
        [
            "",
            f"## Category B — Implicit Benchmark Overfitting / Rule Hacks ({len(overfit_issues)} findings; {_counts(overfit_issues)})",
        ]
    )

    if not overfit_issues:
        lines.append("- None detected.")
    else:
        for idx, it in enumerate(overfit_issues, start=1):
            lines.extend(
                [
                    f"### B{idx}. [{it['severity'].upper()}] `{it['file']}` — `{it['line_or_symbol']}`",
                    f"- **Why it is overfitting / a rule hack**: {it['why_hack']}",
                    f"- **General real-robot replacement**: {it['general_real_robot_replacement']}",
                    "",
                ]
            )

    lines.extend(
        [
            "",
            "## Category C — Real-Robot Transferability & Skydive Streaming Fidelity",
            f"- **Transferability Score**: `{transfer.get('score_1_to_10')}/10`",
            f"- **Skydive Streaming Status**: `{transfer.get('skydive_streaming_status')}`",
            "",
        ]
    )

    strengths = transfer.get("strengths") or []
    if strengths:
        lines.append("### Strengths")
        for s in strengths:
            lines.append(f"- {s}")
        lines.append("")

    gaps = transfer.get("gaps") or []
    if gaps:
        lines.append("### Real-Robot & Streaming Gaps")
        for idx, g in enumerate(gaps, start=1):
            if isinstance(g, dict):
                sev = str(g.get("severity", "medium")).upper()
                lines.append(
                    f"{idx}. **[{sev}] `{g.get('file', 'unknown')}` (`{g.get('line_or_symbol', '')}`)**: "
                    f"{g.get('issue', '')} — *Recommendation*: {g.get('recommendation', '')}"
                )
            else:
                lines.append(f"{idx}. {g}")
        lines.append("")

    mod_assess = transfer.get("module_assessments") or {}
    if isinstance(mod_assess, dict) and mod_assess:
        lines.append("### Per-Module Real-Robot Assessment")
        for mod_name, assessment in mod_assess.items():
            lines.append(f"- **`{mod_name}`**: {assessment}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run live Novita GPT-6.2 Astra (high) adversarial anti-hack & anti-overfitting audit."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo,
        help="Repository root directory (defaults to parent of src/).",
    )
    parser.add_argument(
        "--base-ref",
        type=str,
        default=None,
        help="Git base ref for diffing (defaults to HEAD~1, fallback initial commit).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional local env file to load into memory (defaults to <repo-root>/.env.local if present).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Novita Responses model (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="high",
        choices=("low", "medium", "high", "xhigh", "max"),
        help="Reasoning effort level for GPT-6.2 Astra (default: high).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=16384,
        help="Max output tokens including reasoning tokens (default: 16384).",
    )
    parser.add_argument(
        "--max-diff-chars",
        type=int,
        default=100000,
        help="Max characters of git diff included before truncation (default: 100000).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=420.0,
        help="Per-attempt HTTP read timeout in seconds (default: 420).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming for the Novita API call.",
    )
    parser.add_argument(
        "--benchmark-name",
        type=str,
        default="Unified Multi-Benchmark",
        help="Benchmark/scope label included in audit prompt and report title.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Explicit relative paths under repo root to audit instead of DEFAULT_CORE_FILES.",
    )
    parser.add_argument(
        "--no-git-diff",
        action="store_true",
        help="Skip git diff section and audit full line-numbered source of target files only.",
    )
    parser.add_argument(
        "--extra-files",
        nargs="*",
        default=[],
        help="Additional relative paths under repo root to include in full source audit.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Destination path for structured JSON audit report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        required=True,
        help="Destination path for Markdown audit report.",
    )
    parser.add_argument(
        "--fail-on-verdict",
        action="store_true",
        help="Exit with code 2 when audit verdict is FAIL (default: exit 0 on completed audit).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()

    env_path = args.env_file if args.env_file is not None else (repo_root / ".env.local")
    load_dotenv_into_memory(env_path)

    api_key = load_novita_api_key()
    base_url = (os.getenv("ASTRA_RESPONSES_URL") or DEFAULT_RESPONSES_URL).strip()
    model = (args.model or os.getenv("ASTRA_MODEL") or DEFAULT_MODEL).strip()
    proxies = _resolve_proxy(None)

    core_files = list(args.files) if args.files else list(DEFAULT_CORE_FILES)
    for extra in args.extra_files:
        if extra not in core_files:
            core_files.append(extra)

    audit_bundle, meta = collect_repo_context(
        repo_root,
        core_files=core_files,
        base_ref=args.base_ref,
        max_diff_chars=int(args.max_diff_chars),
        include_git_diff=not args.no_git_diff,
        benchmark_name=args.benchmark_name,
    )

    print(
        f"[astra-auditor] Calling {model} (reasoning.effort={args.reasoning_effort}) "
        f"on {len(meta['audited_files'])} core files ({meta['source_chars']} source chars, "
        f"{meta['diff_chars']} diff chars, head={meta['git_head']} vs {meta['base_ref']})...",
        flush=True,
    )

    resp_data, wall_ms, ttft_ms = call_astra_audit(
        audit_bundle=audit_bundle,
        api_key=api_key,
        base_url=base_url,
        model=model,
        proxies=proxies,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens,
        timeout_s=args.timeout_s,
        stream=not args.no_stream,
    )

    raw_text = _extract_output_text(resp_data)
    incomplete_reason = str((resp_data.get("incomplete_details") or {}).get("reason") or "")
    if (not raw_text or resp_data.get("status") == "incomplete") and incomplete_reason == "max_output_tokens":
        bumped_tokens = min(32768, int(args.max_output_tokens) * 2)
        print(
            f"[astra-auditor] Retrying once with max_output_tokens={bumped_tokens} "
            f"(previous response incomplete: {incomplete_reason})...",
            flush=True,
        )
        resp_data, wall_ms2, ttft_ms2 = call_astra_audit(
            audit_bundle=audit_bundle,
            api_key=api_key,
            base_url=base_url,
            model=model,
            proxies=proxies,
            reasoning_effort=args.reasoning_effort,
            max_output_tokens=bumped_tokens,
            timeout_s=args.timeout_s,
            stream=not args.no_stream,
        )
        wall_ms += wall_ms2
        ttft_ms = ttft_ms2
        raw_text = _extract_output_text(resp_data)

    if not raw_text:
        raise AstraApiError(
            f"Empty audit text from Novita Responses API (status={resp_data.get('status')}, "
            f"incomplete_details={resp_data.get('incomplete_details')})"
        )

    try:
        parsed = _parse_json_strict_or_fenced(raw_text)
    except Exception as parse_exc:
        raw_dump = args.output_json.with_suffix(".raw.txt")
        raw_dump.parent.mkdir(parents=True, exist_ok=True)
        raw_dump.write_text(raw_text, encoding="utf-8")
        print(
            f"[astra-auditor] JSON parse failed ({parse_exc}); saved raw output to {raw_dump}. Retrying once...",
            flush=True,
        )
        resp_data, wall_ms2, ttft_ms2 = call_astra_audit(
            audit_bundle=audit_bundle,
            api_key=api_key,
            base_url=base_url,
            model=model,
            proxies=proxies,
            reasoning_effort=args.reasoning_effort,
            max_output_tokens=args.max_output_tokens,
            timeout_s=args.timeout_s,
            stream=not args.no_stream,
        )
        wall_ms += wall_ms2
        ttft_ms = ttft_ms2
        raw_text = _extract_output_text(resp_data)
        parsed = _parse_json_strict_or_fenced(raw_text)
    report = build_structured_report(
        parsed=parsed,
        response_data=resp_data,
        meta=meta,
        reasoning_effort=args.reasoning_effort,
        wall_ms=wall_ms,
        ttft_ms=ttft_ms,
    )
    md_text = render_markdown_report(report)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output_md.write_text(md_text, encoding="utf-8")

    usage = report["usage"]
    print(
        f"[astra-auditor] DONE verdict={report['verdict']} "
        f"blocking={report['blocking_issue_count']} "
        f"sim_oracle={len(report['sim_oracle_issues'])} "
        f"overfit={len(report['overfitting_rule_hacks'])} "
        f"model={report['model']} "
        f"in={usage['input_tokens']} out={usage['output_tokens']} "
        f"reasoning={usage['reasoning_tokens']} wall={usage['latency_ms']}ms",
        flush=True,
    )
    print(f"[astra-auditor] Wrote JSON -> {args.output_json}", flush=True)
    print(f"[astra-auditor] Wrote MD   -> {args.output_md}", flush=True)

    if args.fail_on_verdict and report["verdict"] != "PASS":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""GPT-6.2 Astra VLM client for the Skydive-RUA Embodied Harness.

Key verified production design on Novita (`openai/gpt-6.2-astra`):
1. Uses OpenAI Responses API (`https://api.novita.ai/openai/v1/responses`), supporting
   BOTH native function `tools` AND `reasoning.effort` (`"low"` / `"high"`).
   (Live probe verified `gpt-6.2-astra-2026-11-17` does not support `"none"`/`"minimal"`,
   making `"low"` the fastest native reasoning tier.)
2. Places immutable `STATIC_SYSTEM_PROMPT` in `input[0]` (`role="developer"`) alongside
   static `RESPONSES_API_TOOLS` and `prompt_cache_key`, unlocking automatic Prompt Cache
   hits (`75鈥?5%+` cached tokens on turns 2..N).
3. Parses BOTH compact CSV phase strings (`"name,x,y,z,yaw,g,speed[,hold]"` or 6-DoF
   `"name,x,y,z,r,p,y,g,speed[,hold]"`, cutting 8-phase output ~44% / ~2.2s faster!)
   AND legacy JSON phase dicts into canonical 6-DoF phase dictionaries seamlessly.
4. Streams SSE over a persistent `requests.Session` (TCP+TLS keep-alive, zero extra
   dependencies) off the asyncio loop via a dedicated 2-worker `ThreadPoolExecutor`
   so Lookahead Async Prefetch truly overlaps with MuJoCo.
5. Loads Novita credentials strictly into process memory (`NOVITA_API_KEY` /
   `ASTRA_API_KEY` or optional encrypted `NOVITA_CREDENTIAL_DIR`) and redacts all errors.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import requests
from requests.adapters import HTTPAdapter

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
        "EARLY_STOP_COLLISION",
        "EARLY_STOP_ALIGNMENT",
        "PREVIEW_REJECTED",
        "PARSE_ERROR",
    }
)
VALID_PHASE_NAMES = frozenset({"move", "approach", "descend", "grasp", "release", "lift", "push", "align"})
VALID_SPEEDS = frozenset({"fast", "normal", "precise"})
_HOLD_TOKENS = frozenset({"hold", "true", "1", "yes", "expect_holding"})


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


def select_reasoning_effort(
    turn: int,
    consecutive_failures: int,
    receipt: Optional[Mapping[str, Any]],
) -> str:
    """Dual-Tier routing policy matching harness.md 搂4.

    Default `"low"` (fastest supported tier on `gpt-6.2-astra`); escalate to `"high"`
    on >=2 consecutive failures or hardware collision / alignment early-stop.
    """
    _ = turn
    if consecutive_failures >= 2:
        return "high"
    status = str((receipt or {}).get("status", ""))
    if status in ESCALATION_RECEIPT_STATUSES:
        return "high"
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


def _parse_compact_phase_string(raw: str, idx: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse compact CSV phase string into canonical 6-DoF phase dict.

    Supported formats:
      - Top-down (7 or 8 tokens):  "name,x,y,z,yaw,g,speed[,hold]"
      - Full 6-DoF (9 or 10 tokens): "name,x,y,z,r,p,y,g,speed[,hold]"
      - Minimal top-down (6 tokens): "name,x,y,z,yaw,g" (defaults speed="normal")
    """
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    if len(parts) < 6:
        return None, f"phase[{idx}] CSV too short ({len(parts)} fields): {raw!r}"

    name = parts[0].lower()
    if name not in VALID_PHASE_NAMES:
        name = "move"

    # Parse leading numeric block after `name`
    nums: List[float] = []
    pos = 1
    while pos < len(parts):
        try:
            nums.append(float(parts[pos]))
            pos += 1
        except ValueError:
            break

    tail = [t.lower() for t in parts[pos:]]

    if len(nums) == 5:
        # [x, y, z, yaw, g]
        x, y, z, yaw, grip = nums
        pose = [x, y, z, DEFAULT_TOP_DOWN_RPY[0], DEFAULT_TOP_DOWN_RPY[1], yaw]
    elif len(nums) == 7:
        # [x, y, z, r, p, y, g]
        x, y, z, r, p, yaw, grip = nums
        pose = [x, y, z, r, p, yaw]
    elif len(nums) == 4:
        # [x, y, z, g] -> default nominal top-down
        x, y, z, grip = nums
        pose = [x, y, z, DEFAULT_TOP_DOWN_RPY[0], DEFAULT_TOP_DOWN_RPY[1], DEFAULT_TOP_DOWN_RPY[2]]
    else:
        return None, f"phase[{idx}] unexpected numeric count {len(nums)} in {raw!r}"

    grip = max(0.0, min(1.0, grip))
    speed = "normal"
    expect_holding = False
    for tok in tail:
        if tok in VALID_SPEEDS:
            speed = tok
        elif tok in _HOLD_TOKENS:
            expect_holding = True

    return (
        {
            "name": name,
            "tcp_pose": pose,
            "gripper": grip,
            "speed": speed,
            "expect_holding": expect_holding,
        },
        None,
    )


def _normalize_phase_item(ph: Any, idx: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Normalize either a compact CSV string or a dict phase into canonical 6-DoF format."""
    if isinstance(ph, str):
        return _parse_compact_phase_string(ph, idx)

    if not isinstance(ph, dict):
        return None, f"phase[{idx}] must be a compact CSV string or object"

    pose = ph.get("tcp_pose")
    if not isinstance(pose, list) or len(pose) not in (4, 6):
        return None, f"phase[{idx}].tcp_pose must have 4 or 6 floats"
    try:
        pose_f = [float(v) for v in pose]
        grip_f = float(ph.get("gripper", 1.0))
    except (TypeError, ValueError):
        return None, f"phase[{idx}] contains non-numeric pose/gripper"

    if len(pose_f) == 4:
        pose_f = [
            pose_f[0],
            pose_f[1],
            pose_f[2],
            DEFAULT_TOP_DOWN_RPY[0],
            DEFAULT_TOP_DOWN_RPY[1],
            pose_f[3],
        ]
    grip_f = max(0.0, min(1.0, grip_f))
    name = str(ph.get("name", "move"))
    if name not in VALID_PHASE_NAMES:
        name = "move"
    speed = str(ph.get("speed", "normal"))
    if speed not in VALID_SPEEDS:
        speed = "normal"
    return (
        {
            "name": name,
            "tcp_pose": pose_f,
            "gripper": grip_f,
            "speed": speed,
            "expect_holding": bool(ph.get("expect_holding", False)),
        },
        None,
    )


def _validate_and_normalize_tool_call(
    tool_name: str, raw_args: Any, *, max_phases: int = 16
) -> Tuple[str, Dict[str, Any], bool, str]:
    """Parse and validate tool arguments against the strict 3-tool contract."""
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
        return tool_name, {"error": "Tool arguments must be a JSON object"}, False, "not_object"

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
        args["phases"] = norm_phases
        args["subgoal_summary"] = str(args.get("subgoal_summary", "Execute trajectory"))[:160]
        args["updated_belief"] = str(args.get("updated_belief", ""))[:600]
        return tool_name, args, True, ""

    if tool_name == "query_3d_point":
        cam = str(args.get("camera_id", "third_person"))
        if cam not in {"third_person", "wrist"}:
            cam = "third_person"
        try:
            u = int(round(float(args["u"])))
            v = int(round(float(args["v"])))
        except (KeyError, TypeError, ValueError):
            return tool_name, {"error": "query_3d_point requires integer u and v"}, False, "bad_uv"
        return tool_name, {"camera_id": cam, "u": u, "v": v}, True, ""

    if tool_name == "finish_task":
        status = str(args.get("status", "success"))
        if status not in {"success", "unrecoverable"}:
            status = "success"
        reason = str(args.get("reason", ""))
        return tool_name, {"status": status, "reason": reason}, True, ""

    return tool_name, {"error": f"Unknown tool name: {tool_name!r}"}, False, "unknown_tool"


class AstraVLMClient:
    """Async GPT-6.2 Astra VLM client with Prompt Cache, Dual-Tier routing, and streaming TTFT."""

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
        prompt_cache_key: str = "skydive-rua-v3-4",
        image_detail: str = "auto",
        third_person_max_side: Optional[int] = 512,
        wrist_max_side: Optional[int] = 320,
        crops_max_side: Optional[int] = 384,
        omit_wrist_on_init: bool = True,
        include_prev_key_image: str = "never",
        low_effort_min_tokens: int = 950,
        high_effort_min_tokens: int = 2048,
    ) -> None:
        self._api_key = (api_key or "").strip() or load_novita_api_key(config_dir=config_dir)
        self.base_url = (base_url or os.getenv("ASTRA_RESPONSES_URL") or DEFAULT_RESPONSES_URL).strip()
        self.model = (model or os.getenv("ASTRA_MODEL") or DEFAULT_MODEL).strip()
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
        self.include_prev_key_image = str(include_prev_key_image)
        self.low_effort_min_tokens = int(low_effort_min_tokens)
        self.high_effort_min_tokens = int(high_effort_min_tokens)

        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="astra-vlm")

    def close(self) -> None:
        """Close persistent HTTP pool and thread executor."""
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
        # Omit redundant wrist close-up only on initial high-home turn; always include on Turn 2+ or recovery
        if step == 0 and status == "INIT" and tcp_z >= 0.20:
            return False
        return True

    def _should_include_crops(
        self,
        step: int,
        receipt: Optional[Mapping[str, Any]],
        gripper_width_m: float,
    ) -> bool:
        status = str((receipt or {}).get("status", ""))
        # Include zoomed candidate crop sheet on Turn 1 (free 2nd slot!), on any open-gripper pick turn
        # (including Turn 2+ of multi-object tasks), or on failure/recovery turns.
        if step == 0 or status == "INIT" or status in FAILURE_RECEIPT_STATUSES:
            return True
        if gripper_width_m > 0.035:
            return True
        return False

    def _effective_max_tokens(self, effort: str, requested_max_tokens: int) -> int:
        req = max(64, int(requested_max_tokens))
        if effort == "high":
            return max(req, self.high_effort_min_tokens)
        return max(req, self.low_effort_min_tokens)

    def _post_sync(self, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], float, float]:
        """Execute one Responses API call (streaming or non-streaming) with safe retries."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "curl/8.7.1",
        }
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            ttft_ms: Optional[float] = None
            try:
                resp = self._session.post(
                    self.base_url,
                    json=payload,
                    headers=headers,
                    proxies=self.proxies,
                    timeout=self.timeout_s,
                    stream=self.stream,
                )
                if resp.status_code != 200:
                    code = resp.status_code
                    snippet = self._redact(resp.text[:300])
                    resp.close()
                    if code in (429, 502, 503, 504) and attempt + 1 < self.max_retries:
                        time.sleep(min(4.0, 0.8 * (2**attempt)))
                        continue
                    raise AstraApiError(f"Novita Responses HTTP {code}: {snippet}")

                if not self.stream:
                    data = resp.json()
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    return data, wall_ms, wall_ms

                completed_response: Optional[Dict[str, Any]] = None
                stream_fn_name: Optional[str] = None
                stream_arg_chunks: List[str] = []
                try:
                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        if not raw_line.startswith("data:"):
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
                            "response.output_item.added",
                        ):
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        if etype == "response.output_item.added":
                            item = ev.get("item") or {}
                            if item.get("type") == "function_call" and item.get("name"):
                                stream_fn_name = str(item["name"])
                        elif etype == "response.function_call_arguments.delta":
                            delta = ev.get("delta")
                            if isinstance(delta, str):
                                stream_arg_chunks.append(delta)
                        elif etype in ("response.completed", "response.incomplete"):
                            completed_response = ev.get("response") or {}
                        elif etype == "error":
                            err_msg = self._redact(str(ev.get("message") or ev))
                            raise AstraApiError(f"Novita stream error: {err_msg}")
                finally:
                    resp.close()

                wall_ms = (time.perf_counter() - t0) * 1000.0
                if completed_response is None:
                    if stream_fn_name and stream_arg_chunks:
                        completed_response = {
                            "model": self.model,
                            "status": "completed",
                            "output": [
                                {
                                    "type": "function_call",
                                    "name": stream_fn_name,
                                    "arguments": "".join(stream_arg_chunks),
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
                if attempt + 1 < self.max_retries:
                    time.sleep(min(4.0, 0.8 * (2**attempt)))
                    continue
                raise AstraApiError(
                    f"Novita transport error: {type(exc).__name__}: {self._redact(str(exc))}"
                ) from None

        raise AstraApiError(f"Novita request failed: {self._redact(str(last_err))}")

    def _extract_plan(self, data: Dict[str, Any], effort: str, wall_ms: float, ttft_ms: float) -> VLMPlan:
        usage = data.get("usage") or {}
        in_details = usage.get("input_tokens_details") or {}
        out_details = usage.get("output_tokens_details") or {}
        prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        cached_tokens = int(in_details.get("cached_tokens") or 0)
        cache_write_tokens = int(in_details.get("cache_write_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        reasoning_tokens = int(out_details.get("reasoning_tokens") or 0)
        raw_model = str(data.get("model") or self.model)
        finish_status = str(data.get("status") or "")

        output_items = data.get("output") or []
        fn_call = next((o for o in output_items if isinstance(o, dict) and o.get("type") == "function_call"), None)

        if fn_call is not None:
            tool_name = str(fn_call.get("name") or "")
            norm_tool, norm_args, ok, _ = _validate_and_normalize_tool_call(tool_name, fn_call.get("arguments"))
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
                        str(parsed["tool"]), parsed["args"]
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
        )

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
    ) -> VLMPlan:
        effort = "high" if str(reasoning_effort).lower() == "high" else "low"
        eff_max_tokens = self._effective_max_tokens(effort, max_tokens)
        user_content = build_user_content(
            obs_json,
            images,
            prev_key_image=prev_key_image,
            api_format="responses",
            image_detail=self.image_detail,
            third_person_max_side=self.third_person_max_side,
            wrist_max_side=self.wrist_max_side,
            crops_max_side=self.crops_max_side,
            include_wrist=include_wrist,
            include_crops=include_crops,
        )
        # Put immutable system prompt in input[0] with role="developer" (verified Prompt Cache hit on Novita)
        payload: Dict[str, Any] = {
            "model": self.model,
            "store": False,
            "reasoning": {"effort": effort},
            "max_output_tokens": eff_max_tokens,
            "tools": tools,
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "prompt_cache_key": self.prompt_cache_key,
            "stream": self.stream,
            "input": [
                {"role": "developer", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }

        try:
            data, wall_ms, ttft_ms = self._post_sync(payload)
        except Exception as exc:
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
            )

        plan = self._extract_plan(data, effort, wall_ms, ttft_ms)

        incomplete_reason = str((data.get("incomplete_details") or {}).get("reason") or "")
        if not plan.parse_ok and (data.get("status") == "incomplete" or incomplete_reason == "max_output_tokens"):
            payload_retry = dict(payload)
            payload_retry["max_output_tokens"] = min(4096, eff_max_tokens * 2)
            try:
                data2, wall2, _ = self._post_sync(payload_retry)
                return self._extract_plan(data2, effort, wall_ms + wall2, ttft_ms)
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
        max_tokens: int = 350,
        prev_key_image: Any = None,
    ) -> VLMPlan:
        """Async cached call to GPT-6.2 Astra returning a validated canonical VLMPlan."""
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
        )
        attach_prev = prev_key_image if self._should_attach_prev_image(receipt, prev_key_image) else None
        include_wrist = self._should_include_wrist(step, receipt, tcp_list)
        include_crops = self._should_include_crops(step, receipt, gripper_width_m)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self._call_sync(
                system_prompt=sys_str,
                tools=norm_tools,
                obs_json=obs_json,
                images=images or {},
                prev_key_image=attach_prev,
                include_wrist=include_wrist,
                include_crops=include_crops,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
            ),
        )


"""GPU-Resident Open-Vocabulary 2D Instance Segmentation Server (Skydive-RUA v5).

Real-Robot Deployable Perception Backend (ZERO simulator imports or oracle state):
- Serves HuggingFace Transformers `Sam3Model` (BF16/FP16) resident on a dedicated GPU.
- Full-frame `/segment` (1008x1008): single vision-encoder forward pass per image
  (`get_vision_features`), zero-copy expanded across all requested open-vocabulary
  text concepts in a batched decoder pass with GPU filter-before-upsample.
- Fast local ROI `/segment_roi` (336x336 CUDA-Graphed, ~30ms p50 on A800): uses SAM 3's
  native 336x336 (24x24 patch) pretrained resolution with a captured CUDA graph and
  cached single-concept text embeddings for 5-20Hz closed-loop visual anchor tracking,
  while leaving full-frame 1008x1008 `/segment` completely untouched.
- Persistent on-GPU LRU cache for concept text embeddings (`get_text_features`).
- Fast PNG (level 1) or packed zlib bitmask serialization (<2ms per frame).

Configuration via environment variables (no hardcoded host/path defaults):
  SAM3_MODEL_DIR            Local model directory or HF repo id (default: "facebook/sam3")
  VISION_HOST               Bind host (default: "127.0.0.1")
  VISION_PORT               Bind port (default: 18900)
  VISION_GPU_ID             Logical/physical GPU id reported by /health (default: from CUDA_VISIBLE_DEVICES)
  VISION_DTYPE              "bfloat16" | "float16" | "float32" (default: "bfloat16")
  VISION_MAX_CONCEPT_BATCH  Max concepts per batched decoder chunk (default: 16)
  VISION_DEFAULT_MASK_FMT   "png" | "zlib" | "both" (default: "zlib")
  VISION_ROI_INPUT_SIZE     ROI inference resolution for /segment_roi (default: 336)
  VISION_ROI_CUDA_GRAPH     "1" to capture CUDA graph for /segment_roi, "0" for eager (default: "1")
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import threading
import time
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field
from transformers import Sam3Model, Sam3Processor
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.sam3 import modeling_sam3 as _sam3_mod
from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput

Sam3ViTRotaryEmbedding = getattr(_sam3_mod, "Sam3ViTRotaryEmbedding", None)

# Domain-neutral generic warmup concepts pre-loaded into the GPU text-embed cache
_WARMUP_CONCEPTS: Tuple[str, ...] = (
    "object",
    "container",
    "handle",
    "knob",
)


def _compute_server_code_sha256(file_path: Optional[Path] = None) -> str:
    """Compute immutable SHA-256 of the running vision_server.py source file."""
    target = Path(file_path) if file_path is not None else Path(__file__).resolve()
    return hashlib.sha256(target.read_bytes()).hexdigest()


def _compute_weights_sha256(model_dir: str, model: Any) -> str:
    """Compute immutable SHA-256 over loaded checkpoint weight files (or state_dict fallback)."""
    h = hashlib.sha256()
    candidate_dirs = []
    for raw in (
        model_dir,
        getattr(model, "name_or_path", None),
        getattr(getattr(model, "config", None), "_name_or_path", None),
    ):
        if raw and os.path.isdir(str(raw)):
            p = Path(str(raw)).resolve()
            if p not in candidate_dirs:
                candidate_dirs.append(p)

    weight_exts = {".safetensors", ".bin", ".pt", ".pth"}
    for cdir in candidate_dirs:
        files = sorted(
            f for f in cdir.rglob("*")
            if f.is_file() and f.suffix.lower() in weight_exts
        )
        if files:
            h.update(b"checkpoint_files_v1\x00")
            for fp in files:
                rel = fp.relative_to(cdir).as_posix()
                h.update(rel.encode("utf-8"))
                h.update(b"\x00")
                with fp.open("rb") as fh:
                    while True:
                        chunk = fh.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                h.update(b"\x00")
            return h.hexdigest()

    # Fallback: hash loaded parameter state_dict tensors directly
    h.update(b"state_dict_v1\x00")
    sd = model.state_dict()
    for name in sorted(sd.keys()):
        tensor = sd[name].detach().cpu().contiguous()
        h.update(f"{name}|{tuple(tensor.shape)}|{tensor.dtype}\x00".encode("utf-8"))
        h.update(tensor.view(torch.uint8).numpy().tobytes())
        h.update(b"\x00")
    return h.hexdigest()


def _compute_config_sha256(
    model: Any,
    processor: Any,
    *,
    dtype_name: str,
    input_size: int,
    roi_input_size: int,
    enable_roi_cuda_graph: bool,
    max_concept_batch: int,
    default_mask_format: str,
) -> str:
    """Compute immutable SHA-256 over model/processor config and serving preprocessing settings."""
    model_cfg_json = ""
    cfg_obj = getattr(model, "config", None)
    if cfg_obj is not None and hasattr(cfg_obj, "to_json_string"):
        try:
            model_cfg_json = str(cfg_obj.to_json_string())
        except Exception:
            model_cfg_json = str(getattr(cfg_obj, "to_dict", lambda: {})())
    proc_cfg_json = ""
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None and hasattr(img_proc, "to_json_string"):
        try:
            proc_cfg_json = str(img_proc.to_json_string())
        except Exception:
            proc_cfg_json = str(getattr(img_proc, "to_dict", lambda: {})())
    payload = {
        "model_config_json": model_cfg_json,
        "image_processor_json": proc_cfg_json,
        "dtype_name": str(dtype_name),
        "input_size": int(input_size),
        "roi_input_size": int(roi_input_size),
        "roi_cuda_graph": bool(enable_roi_cuda_graph),
        "max_concept_batch": int(max_concept_batch),
        "default_mask_format": str(default_mask_format),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _parse_dtype(name: str) -> torch.dtype:
    key = (name or "bfloat16").strip().lower()
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp16", "float16", "half"):
        return torch.float16
    if key in ("fp32", "float32", "float"):
        return torch.float32
    raise ValueError(f"Unsupported VISION_DTYPE: {name}")


def _decode_image_rgb(req: Any) -> np.ndarray:
    """Decode base64 JPEG/PNG (or optional raw RGB) payload into an (H, W, 3) uint8 RGB array."""
    b64 = req.image_b64 or req.image_b64_jpg or req.image_b64_png
    if not b64:
        raise HTTPException(status_code=400, detail="Missing image_b64 / image_b64_jpg / image_b64_png")
    try:
        raw = base64.b64decode(b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc

    if req.raw_rgb_hw is not None and len(req.raw_rgb_hw) == 2:
        h, w = int(req.raw_rgb_hw[0]), int(req.raw_rgb_hw[1])
        expected = h * w * 3
        if len(raw) != expected:
            raise HTTPException(
                status_code=400,
                detail=f"raw_rgb_hw={req.raw_rgb_hw} expects {expected} bytes, got {len(raw)}",
            )
        return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()

    # Fast OpenCV decode (handles JPEG and PNG in ~0.5ms)
    buf = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is not None:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # PIL fallback
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(pil, dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode image bytes: {exc}") from exc


def _encode_mask_png_b64(mask_bool: np.ndarray) -> str:
    mask_u8 = np.ascontiguousarray(mask_bool, dtype=np.uint8) * 255
    ok, enc = cv2.imencode(".png", mask_u8, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    if not ok:
        raise RuntimeError("cv2.imencode('.png') failed for mask")
    return base64.b64encode(enc.tobytes()).decode("ascii")


def _encode_mask_zlib_b64(mask_bool: np.ndarray) -> str:
    packed = np.packbits(np.ascontiguousarray(mask_bool, dtype=np.uint8).ravel())
    compressed = zlib.compress(packed.tobytes(), level=1)
    return base64.b64encode(compressed).decode("ascii")


class SegmentRequest(BaseModel):
    image_b64: Optional[str] = None
    image_b64_jpg: Optional[str] = None
    image_b64_png: Optional[str] = None
    raw_rgb_hw: Optional[List[int]] = None
    concepts: List[str] = Field(default_factory=list)
    threshold: Optional[float] = None
    box_threshold: Optional[float] = None
    text_threshold: Optional[float] = None
    mask_threshold: float = 0.50
    min_area_px: int = 16
    max_detections: int = 64
    mask_format: Optional[str] = None


class SegmentROIRequest(BaseModel):
    image_b64: Optional[str] = None
    image_b64_jpg: Optional[str] = None
    image_b64_png: Optional[str] = None
    raw_rgb_hw: Optional[List[int]] = None
    concept: str = "object"
    concepts: Optional[List[str]] = None
    score_threshold: Optional[float] = None
    threshold: Optional[float] = None
    mask_threshold: float = 0.50
    min_area_px: int = 8
    mask_format: Optional[str] = None
    prefer_center: bool = True


class Sam3GPUWorker:
    """Thread-safe GPU-resident SAM 3 open-vocabulary instance segmenter."""

    def __init__(
        self,
        model_dir: str,
        gpu_id: int = 0,
        dtype_name: str = "bfloat16",
        max_concept_batch: int = 16,
        max_text_cache: int = 1024,
        use_hi_stream: bool = True,
        default_mask_format: str = "zlib",
        roi_input_size: int = 336,
        enable_roi_cuda_graph: bool = True,
    ) -> None:
        self.model_dir = model_dir
        self.gpu_id = int(gpu_id)
        self.dtype_name = dtype_name
        self.dtype = _parse_dtype(dtype_name)
        self.max_concept_batch = max(1, int(max_concept_batch))
        self.max_text_cache = max(32, int(max_text_cache))
        self.default_mask_format = (default_mask_format or "png").strip().lower()
        self.roi_input_size = max(112, int(roi_input_size))
        self.enable_roi_cuda_graph = bool(enable_roi_cuda_graph)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Sam3GPUWorker but torch.cuda.is_available() is False")

        self.device = torch.device("cuda:0")
        self.gpu_name = torch.cuda.get_device_name(self.device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

        self.stream = (
            torch.cuda.Stream(device=self.device, priority=-1)
            if use_hi_stream
            else torch.cuda.default_stream(self.device)
        )
        # Single pinned worker thread keeps all CUDA/cuBLAS/cuDNN thread-local handles hot
        # and avoids ~1.2s per-thread context init stalls under FastAPI's threadpool.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"sam3-gpu{self.gpu_id}")
        self._text_cache: "OrderedDict[str, Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()

        # Fast 336x336 /segment_roi CUDA-Graph state (populated on pinned worker thread in _warmup)
        self._roi_graph: Optional[torch.cuda.CUDAGraph] = None
        self._roi_graph_error: Optional[str] = None
        self._roi_x_buf: Optional[torch.Tensor] = None
        self._roi_te_buf: Optional[torch.Tensor] = None
        self._roi_am_buf: Optional[torch.Tensor] = None
        self._roi_out_scores: Optional[torch.Tensor] = None
        self._roi_out_masks: Optional[torch.Tensor] = None
        self._roi_out_boxes: Optional[torch.Tensor] = None
        self._roi_global_ropes: Dict[int, Any] = {}
        self._orig_global_ropes: Dict[int, Any] = {}
        self._roi_coords_tensors: Dict[torch.dtype, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._roi_coords_override: Optional[Dict[torch.dtype, Tuple[torch.Tensor, torch.Tensor]]] = None
        self._roi_spatial_shapes_cache: Dict[Tuple[Tuple[int, int], ...], torch.Tensor] = {}
        self._roi_sine_pos_cache: Dict[Tuple[int, Tuple[int, ...], str, torch.dtype], torch.Tensor] = {}
        self._roi_hooks_installed = False

        local_only = (
            os.path.isdir(model_dir)
            or os.getenv("HF_HUB_OFFLINE", "0") == "1"
            or os.getenv("TRANSFORMERS_OFFLINE", "0") == "1"
        )
        t0 = time.perf_counter()
        self.processor = Sam3Processor.from_pretrained(model_dir, local_files_only=local_only)
        self.model = (
            Sam3Model.from_pretrained(model_dir, torch_dtype=self.dtype, local_files_only=local_only)
            .to(self.device)
            .eval()
        )
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self.input_size = 1008
        try:
            sz = getattr(self.processor.image_processor, "size", None)
            if isinstance(sz, dict) and "height" in sz:
                self.input_size = int(sz["height"])
        except Exception:
            pass

        # Immutable startup cryptographic attestation digests (computed once at boot)
        self.weights_sha256 = _compute_weights_sha256(self.model_dir, self.model)
        self.config_sha256 = _compute_config_sha256(
            self.model,
            self.processor,
            dtype_name=self.dtype_name,
            input_size=self.input_size,
            roi_input_size=self.roi_input_size,
            enable_roi_cuda_graph=self.enable_roi_cuda_graph,
            max_concept_batch=self.max_concept_batch,
            default_mask_format=self.default_mask_format,
        )
        self.server_code_sha256 = _compute_server_code_sha256()

        self.requests_served = 0
        self.roi_requests_served = 0
        self.last_latency_ms = 0.0
        self.last_roi_latency_ms = 0.0
        self.ready = False

        # Warm up GPU text cache + CUDA kernels + 336x336 ROI graph ON THE PINNED WORKER THREAD!
        self._executor.submit(self._warmup).result()
        self.ready = True

    def _install_roi_hooks_and_ropes(self) -> int:
        """Install capture-safe DETR hooks and prepare 336x336 RoPE tables without mutating 1008 eager mode."""
        bb = self.model.vision_encoder.backbone
        patch_size = int(getattr(bb.config, "patch_size", 14))
        grid = self.roi_input_size // patch_size
        if grid * patch_size != self.roi_input_size:
            raise ValueError(f"roi_input_size={self.roi_input_size} must be divisible by patch_size={patch_size}")

        if not self._roi_global_ropes and Sam3ViTRotaryEmbedding is not None:
            rope_params = inspect.signature(Sam3ViTRotaryEmbedding.__init__).parameters
            if "end_x" in rope_params and "end_y" in rope_params:
                global_idxs = list(getattr(bb.config, "global_attn_indexes", ()))
                window_size = int(getattr(bb.config, "window_size", grid))
                scale = float(window_size) / float(grid)
                for idx in global_idxs:
                    if hasattr(bb.layers[idx], "rotary_emb"):
                        self._orig_global_ropes[idx] = bb.layers[idx].rotary_emb
                        self._roi_global_ropes[idx] = Sam3ViTRotaryEmbedding(
                            bb.config, end_x=grid, end_y=grid, scale=scale
                        ).to(self.device)

        if not self._roi_hooks_installed:
            if hasattr(self.model.detr_encoder, "_prepare_multilevel_features"):
                spatial_cache = self._roi_spatial_shapes_cache

                def _cached_prepare_multilevel_features(vision_features, vision_pos_embeds):
                    features_flattened = []
                    pos_embeds_flattened = []
                    key_list = []
                    for features, pos_embed in zip(vision_features, vision_pos_embeds):
                        h_f, w_f = int(features.shape[-2]), int(features.shape[-1])
                        key_list.append((h_f, w_f))
                        features_flattened.append(features.flatten(2).transpose(1, 2))
                        pos_embeds_flattened.append(pos_embed.flatten(2).transpose(1, 2))
                    features_cat = torch.cat(features_flattened, dim=1)
                    pos_cat = torch.cat(pos_embeds_flattened, dim=1)
                    key = tuple(key_list)
                    st = spatial_cache.get(key)
                    if st is None or st.device != features_cat.device:
                        st = torch.tensor(key_list, dtype=torch.long, device=features_cat.device)
                        spatial_cache[key] = st
                    return features_cat, pos_cat, st

                self.model.detr_encoder._prepare_multilevel_features = _cached_prepare_multilevel_features

            if hasattr(self.model.detr_decoder, "_get_coords"):
                orig_get_coords = self.model.detr_decoder._get_coords
                try:
                    for dt in (self.dtype, torch.float32):
                        self._roi_coords_tensors[dt] = orig_get_coords(
                            grid, grid, dtype=dt, device=self.device
                        )

                    def _wrapped_get_coords(height, width, dtype=None, device=None):
                        ov = self._roi_coords_override
                        if ov:
                            if dtype in ov:
                                return ov[dtype]
                            return next(iter(ov.values()))
                        return orig_get_coords(height, width, dtype=dtype, device=device)

                    self.model.detr_decoder._get_coords = _wrapped_get_coords
                except Exception:
                    self._roi_coords_tensors.clear()

            # Pin sine position embeddings across both 336x336 and 1008x1008 FPN grids so
            # transformers' maxsize=4 LRU cache on Sam3SinePositionEmbedding cannot evict
            # 336x336 tensors whose GPU pointers are captured inside the ROI CUDA graph.
            sine_cache = self._roi_sine_pos_cache
            for mod in self.model.modules():
                if hasattr(mod, "build_sine_position_embedding") and not getattr(
                    mod, "_skydive_sine_cached", False
                ):
                    orig_fwd = mod.forward
                    mod_id = id(mod)

                    def _make_cached_sine_fwd(_orig_fwd, _mod_id):
                        def _cached_sine_fwd(shape, device, dtype, mask=None):
                            if mask is None:
                                key = (_mod_id, tuple(int(d) for d in shape), str(device), dtype)
                                cached = sine_cache.get(key)
                                if cached is not None:
                                    return cached
                                val = _orig_fwd(shape, device, dtype, mask=None)
                                sine_cache[key] = val
                                return val
                            return _orig_fwd(shape, device, dtype, mask=mask)

                        return _cached_sine_fwd

                    mod.forward = _make_cached_sine_fwd(orig_fwd, mod_id)
                    mod._skydive_sine_cached = True

            self._roi_hooks_installed = True

        return grid

    def _capture_roi_cuda_graph(self) -> None:
        """Capture a 336x336 single-concept SAM 3 CUDA graph, then restore 1008x1008 eager state."""
        grid = self._install_roi_hooks_and_ropes()
        if not self.enable_roi_cuda_graph:
            return

        bb = self.model.vision_encoder.backbone
        s = self.roi_input_size
        with torch.cuda.stream(self.stream), torch.inference_mode():
            te_sample, am_sample = self._get_batched_text_embeds(["object"])
            self._roi_x_buf = torch.zeros((1, 3, s, s), dtype=self.dtype, device=self.device)
            self._roi_te_buf = te_sample.pooler_output.clone().contiguous()
            self._roi_am_buf = am_sample.clone().contiguous()
        self.stream.synchronize()

        def _forward_roi() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ve = self.model.get_vision_features(pixel_values=self._roi_x_buf)
            out = self.model(
                vision_embeds=ve,
                text_embeds=BaseModelOutputWithPooling(pooler_output=self._roi_te_buf),
                attention_mask=self._roi_am_buf,
            )
            scores = out.pred_logits.float().sigmoid()
            if getattr(out, "presence_logits", None) is not None:
                pl = out.presence_logits.float().sigmoid()
                while pl.ndim < scores.ndim:
                    pl = pl.unsqueeze(-1)
                scores = scores * pl
            return scores[0], out.pred_masks[0], out.pred_boxes[0]

        try:
            for idx, rope in self._roi_global_ropes.items():
                bb.layers[idx].rotary_emb = rope
            self._roi_coords_override = self._roi_coords_tensors

            # Eager warmup on self.stream populates caches and cuBLAS/cuDNN workspaces before capture
            with torch.cuda.stream(self.stream), torch.inference_mode():
                for _ in range(3):
                    _forward_roi()
            self.stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream), torch.inference_mode():
                with torch.cuda.graph(graph, stream=self.stream):
                    out_scores, out_masks, out_boxes = _forward_roi()
            self.stream.synchronize()

            self._roi_graph = graph
            self._roi_out_scores = out_scores
            self._roi_out_masks = out_masks
            self._roi_out_boxes = out_boxes
            self._roi_graph_error = None
        except Exception as exc:
            self._roi_graph = None
            self._roi_graph_error = f"{type(exc).__name__}: {exc}"
            print(
                f"[vision_server] WARN gpu={self.gpu_id} /segment_roi CUDA graph capture failed "
                f"(falling back to eager {s}x{s}, grid={grid}): {self._roi_graph_error}",
                flush=True,
            )
        finally:
            # Always restore 1008x1008 eager RoPE tables and DETR coord lookup immediately!
            for idx, orig_rope in self._orig_global_ropes.items():
                bb.layers[idx].rotary_emb = orig_rope
            self._roi_coords_override = None

    def _warmup(self) -> None:
        torch.cuda.set_device(self.device)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy[120:360, 160:480] = 128
        self._get_batched_text_embeds(list(_WARMUP_CONCEPTS))
        for n_c in (2, len(_WARMUP_CONCEPTS)):
            self._segment_locked(
                dummy,
                concepts=list(_WARMUP_CONCEPTS[:n_c]),
                threshold=0.28,
                mask_threshold=0.50,
                min_area_px=16,
                max_detections=32,
                mask_format=self.default_mask_format,
            )
        # Capture and warm up the 336x336 CUDA-Graphed /segment_roi fast path
        self._capture_roi_cuda_graph()
        dummy_roi = np.zeros((160, 160, 3), dtype=np.uint8)
        dummy_roi[40:120, 40:120] = 140
        for _ in range(2):
            self._segment_roi_locked(
                dummy_roi,
                concept="object",
                score_threshold=0.18,
                mask_threshold=0.50,
                min_area_px=8,
                mask_format=self.default_mask_format,
                prefer_center=True,
            )

    def _get_batched_text_embeds(
        self, concepts: Sequence[str]
    ) -> Tuple[BaseModelOutputWithPooling, torch.Tensor]:
        missing: List[str] = []
        for c in concepts:
            if c in self._text_cache:
                self._text_cache.move_to_end(c)
            elif c not in missing:
                missing.append(c)

        if missing:
            toks = self.processor(text=missing, return_tensors="pt")
            input_ids = toks["input_ids"].to(self.device, non_blocking=True)
            attn_mask = toks["attention_mask"].to(self.device, non_blocking=True)
            with torch.inference_mode():
                te = self.model.get_text_features(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    return_dict=True,
                )
            po_all = te.pooler_output
            for i, c in enumerate(missing):
                self._text_cache[c] = (
                    po_all[i : i + 1].contiguous(),
                    attn_mask[i : i + 1].contiguous(),
                )
                self._text_cache.move_to_end(c)
            while len(self._text_cache) > self.max_text_cache:
                self._text_cache.popitem(last=False)

        po = torch.cat([self._text_cache[c][0] for c in concepts], dim=0)
        am = torch.cat([self._text_cache[c][1] for c in concepts], dim=0)
        return BaseModelOutputWithPooling(pooler_output=po), am

    def _segment_locked(
        self,
        img_rgb: np.ndarray,
        concepts: List[str],
        threshold: float,
        mask_threshold: float,
        min_area_px: int,
        max_detections: int,
        mask_format: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        h, w = int(img_rgb.shape[0]), int(img_rgb.shape[1])
        t_start = time.perf_counter()

        with torch.cuda.stream(self.stream), torch.inference_mode():
            # 1. Fast GPU resize & [-1, 1] normalization (matches Sam3ImageProcessorFast mean=0.5, std=0.5)
            x = (
                torch.from_numpy(np.ascontiguousarray(img_rgb))
                .to(self.device, non_blocking=True)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
            )
            if h != self.input_size or w != self.input_size:
                x = F.interpolate(
                    x,
                    size=(self.input_size, self.input_size),
                    mode="bilinear",
                    align_corners=False,
                )
            x = (x * (1.0 / 127.5) - 1.0).to(self.dtype)

            # 2. Single shared vision backbone pass per frame
            ve = self.model.get_vision_features(pixel_values=x)
            t_vis_q = time.perf_counter()

            # 3. Batched text-prompted DETR + mask decoder across all concepts (chunked if large)
            raw_entries: List[Tuple[str, float, List[float], np.ndarray, int]] = []
            for start_i in range(0, len(concepts), self.max_concept_batch):
                chunk = concepts[start_i : start_i + self.max_concept_batch]
                n_c = len(chunk)
                exp_ve = Sam3VisionEncoderOutput(
                    fpn_hidden_states=tuple(t.expand(n_c, -1, -1, -1) for t in ve.fpn_hidden_states),
                    fpn_position_encoding=tuple(t.expand(n_c, -1, -1, -1) for t in ve.fpn_position_encoding),
                )
                te, am = self._get_batched_text_embeds(chunk)
                out = self.model(vision_embeds=exp_ve, text_embeds=te, attention_mask=am)

                scores_all = out.pred_logits.float().sigmoid()
                if getattr(out, "presence_logits", None) is not None:
                    pl = out.presence_logits.float().sigmoid()
                    while pl.ndim < scores_all.ndim:
                        pl = pl.unsqueeze(-1)
                    scores_all = scores_all * pl

                keep_idx = torch.nonzero(scores_all >= threshold, as_tuple=False)
                if keep_idx.numel() == 0:
                    continue

                # Filter on GPU BEFORE upsampling masks from 288x288 to (H, W)
                sel_scores_t = scores_all[keep_idx[:, 0], keep_idx[:, 1]]
                if keep_idx.shape[0] > max_detections * 2:
                    top_k = torch.topk(sel_scores_t, k=max_detections * 2)
                    keep_idx = keep_idx[top_k.indices]
                    sel_scores_t = top_k.values

                sel_masks = out.pred_masks[keep_idx[:, 0], keep_idx[:, 1]].unsqueeze(1).float()
                sel_masks_up = (
                    F.interpolate(sel_masks, size=(h, w), mode="bilinear", align_corners=False)
                    .squeeze(1)
                    .sigmoid()
                    >= mask_threshold
                )
                sel_boxes_t = out.pred_boxes.float()[keep_idx[:, 0], keep_idx[:, 1]]

                masks_np = sel_masks_up.cpu().numpy()
                scores_np = sel_scores_t.cpu().numpy()
                boxes_np = sel_boxes_t.cpu().numpy()
                cidx_np = keep_idx[:, 0].cpu().numpy()

                for i in range(len(scores_np)):
                    m = masks_np[i]
                    area = int(np.count_nonzero(m))
                    if area < min_area_px:
                        continue
                    b = boxes_np[i]
                    x1 = float(max(0.0, min(float(w), b[0] * w)))
                    y1 = float(max(0.0, min(float(h), b[1] * h)))
                    x2 = float(max(0.0, min(float(w), b[2] * w)))
                    y2 = float(max(0.0, min(float(h), b[3] * h)))
                    if x2 <= x1 or y2 <= y1:
                        ys, xs = np.nonzero(m)
                        x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
                    raw_entries.append(
                        (
                            chunk[int(cidx_np[i])],
                            round(float(scores_np[i]), 4),
                            [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                            m,
                            area,
                        )
                    )

            self.stream.synchronize()
            t_gpu_done = time.perf_counter()

        # Sort descending by confidence and cap to max_detections
        raw_entries.sort(key=lambda item: item[1], reverse=True)
        raw_entries = raw_entries[:max_detections]

        fmt = (mask_format or self.default_mask_format).strip().lower()
        detections: List[Dict[str, Any]] = []
        for label, score, bbox, mask_bool, area in raw_entries:
            det: Dict[str, Any] = {
                "label": label,
                "score": score,
                "bbox_xyxy": bbox,
                "area_px": area,
            }
            if fmt in ("png", "both"):
                det["mask_png_b64"] = _encode_mask_png_b64(mask_bool)
            if fmt in ("zlib", "bitmask", "both"):
                det["mask_zlib_b64"] = _encode_mask_zlib_b64(mask_bool)
            detections.append(det)

        t_end = time.perf_counter()
        profile = {
            "gpu_ms": round((t_gpu_done - t_start) * 1000.0, 2),
            "vision_enqueue_ms": round((t_vis_q - t_start) * 1000.0, 2),
            "mask_encode_ms": round((t_end - t_gpu_done) * 1000.0, 2),
            "total_ms": round((t_end - t_start) * 1000.0, 2),
        }
        return detections, profile

    def segment(
        self,
        img_rgb: np.ndarray,
        concepts: List[str],
        threshold: float = 0.28,
        mask_threshold: float = 0.50,
        min_area_px: int = 16,
        max_detections: int = 64,
        mask_format: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        # Clean & deduplicate concept list while preserving caller order
        seen = set()
        clean_concepts: List[str] = []
        for c in concepts:
            s = str(c).strip()
            if s and s not in seen:
                seen.add(s)
                clean_concepts.append(s)
        if not clean_concepts:
            return [], {"gpu_ms": 0.0, "mask_encode_ms": 0.0, "total_ms": 0.0}

        def _run() -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
            dets, profile = self._segment_locked(
                img_rgb=img_rgb,
                concepts=clean_concepts,
                threshold=float(threshold),
                mask_threshold=float(mask_threshold),
                min_area_px=max(1, int(min_area_px)),
                max_detections=max(1, int(max_detections)),
                mask_format=mask_format or self.default_mask_format,
            )
            self.requests_served += 1
            self.last_latency_ms = float(profile["total_ms"])
            return dets, profile

        return self._executor.submit(_run).result()

    def _segment_roi_locked(
        self,
        img_rgb: np.ndarray,
        concept: str,
        score_threshold: float,
        mask_threshold: float,
        min_area_px: int,
        mask_format: str,
        prefer_center: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, float]]:
        """Fast 336x336 single-concept ROI segmentation (CUDA-Graphed with eager fallback)."""
        h, w = int(img_rgb.shape[0]), int(img_rgb.shape[1])
        s = self.roi_input_size
        t_start = time.perf_counter()

        with torch.cuda.stream(self.stream), torch.inference_mode():
            te, am = self._get_batched_text_embeds([concept])
            po = te.pooler_output
            use_graph = (
                self._roi_graph is not None
                and self._roi_x_buf is not None
                and self._roi_te_buf is not None
                and self._roi_am_buf is not None
                and po.shape == self._roi_te_buf.shape
                and am.shape == self._roi_am_buf.shape
            )
            x = (
                torch.from_numpy(np.ascontiguousarray(img_rgb))
                .to(self.device, non_blocking=True)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
            )
            if h != s or w != s:
                x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
            x = (x * (1.0 / 127.5) - 1.0).to(self.dtype)

            if use_graph:
                self._roi_x_buf.copy_(x, non_blocking=True)
                self._roi_te_buf.copy_(po, non_blocking=True)
                self._roi_am_buf.copy_(am, non_blocking=True)
                self._roi_graph.replay()
                scores_1d = self._roi_out_scores
                masks_all = self._roi_out_masks
                boxes_all = self._roi_out_boxes
            else:
                bb = self.model.vision_encoder.backbone
                try:
                    for idx, rope in self._roi_global_ropes.items():
                        bb.layers[idx].rotary_emb = rope
                    self._roi_coords_override = self._roi_coords_tensors
                    ve = self.model.get_vision_features(pixel_values=x)
                    out = self.model(
                        vision_embeds=ve,
                        text_embeds=BaseModelOutputWithPooling(pooler_output=po),
                        attention_mask=am,
                    )
                finally:
                    for idx, orig_rope in self._orig_global_ropes.items():
                        bb.layers[idx].rotary_emb = orig_rope
                    self._roi_coords_override = None
                scores_t = out.pred_logits.float().sigmoid()
                if getattr(out, "presence_logits", None) is not None:
                    pl = out.presence_logits.float().sigmoid()
                    while pl.ndim < scores_t.ndim:
                        pl = pl.unsqueeze(-1)
                    scores_t = scores_t * pl
                scores_1d = scores_t[0]
                masks_all = out.pred_masks[0]
                boxes_all = out.pred_boxes[0]

            k_cand = min(6, int(scores_1d.shape[0]))
            top_scores, top_idx = torch.topk(scores_1d, k=k_cand)
            top_boxes = boxes_all.index_select(0, top_idx).float()
            top_masks = (
                F.interpolate(
                    masks_all.index_select(0, top_idx).unsqueeze(1).float(),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze(1)
                .sigmoid()
                >= mask_threshold
            )

            scores_np = top_scores.cpu().numpy()
            boxes_np = top_boxes.cpu().numpy()
            masks_np = top_masks.cpu().numpy()
            self.stream.synchronize()
            t_gpu_done = time.perf_counter()

        best_choice: Optional[Tuple[float, float, List[float], np.ndarray, int, List[float]]] = None
        for i in range(len(scores_np)):
            sc = float(scores_np[i])
            if sc < score_threshold:
                continue
            m = masks_np[i]
            area = int(np.count_nonzero(m))
            if area < min_area_px:
                continue
            b = boxes_np[i]
            x1 = float(max(0.0, min(float(w), b[0] * w)))
            y1 = float(max(0.0, min(float(h), b[1] * h)))
            x2 = float(max(0.0, min(float(w), b[2] * w)))
            y2 = float(max(0.0, min(float(h), b[3] * h)))
            ys, xs = np.nonzero(m)
            if x2 <= x1 or y2 <= y1:
                x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
            cx = float(xs.mean())
            cy = float(ys.mean())
            if prefer_center:
                dist_norm = float(np.hypot((cx / max(1.0, float(w))) - 0.5, (cy / max(1.0, float(h))) - 0.5))
                rank = sc - 0.25 * dist_norm
            else:
                rank = sc
            if best_choice is None or rank > best_choice[0]:
                best_choice = (
                    rank,
                    sc,
                    [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    m,
                    area,
                    [round(cx, 2), round(cy, 2)],
                )

        fmt = (mask_format or self.default_mask_format).strip().lower()
        if best_choice is None:
            result: Dict[str, Any] = {
                "found": False,
                "concept": concept,
                "score": 0.0,
                "mask_zlib": "",
                "mask_zlib_b64": "",
                "bbox_roi": None,
                "centroid_uv": None,
                "area_px": 0,
                "roi_hw": [h, w],
                "cuda_graph": bool(use_graph),
            }
        else:
            _, sc, bbox, mask_bool, area, centroid_uv = best_choice
            mz = _encode_mask_zlib_b64(mask_bool)
            result = {
                "found": True,
                "concept": concept,
                "score": round(sc, 4),
                "mask_zlib": mz,
                "mask_zlib_b64": mz,
                "bbox_roi": bbox,
                "centroid_uv": centroid_uv,
                "area_px": area,
                "roi_hw": [h, w],
                "cuda_graph": bool(use_graph),
            }
            if fmt in ("png", "both"):
                result["mask_b64"] = _encode_mask_png_b64(mask_bool)

        t_end = time.perf_counter()
        profile = {
            "gpu_ms": round((t_gpu_done - t_start) * 1000.0, 2),
            "mask_encode_ms": round((t_end - t_gpu_done) * 1000.0, 2),
            "total_ms": round((t_end - t_start) * 1000.0, 2),
        }
        return result, profile

    def segment_roi(
        self,
        img_rgb: np.ndarray,
        concept: str,
        score_threshold: float = 0.18,
        mask_threshold: float = 0.50,
        min_area_px: int = 8,
        mask_format: Optional[str] = None,
        prefer_center: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, float]]:
        clean_concept = str(concept or "object").strip() or "object"

        def _run() -> Tuple[Dict[str, Any], Dict[str, float]]:
            res, profile = self._segment_roi_locked(
                img_rgb=img_rgb,
                concept=clean_concept,
                score_threshold=float(score_threshold),
                mask_threshold=float(mask_threshold),
                min_area_px=max(1, int(min_area_px)),
                mask_format=mask_format or self.default_mask_format,
                prefer_center=bool(prefer_center),
            )
            self.roi_requests_served += 1
            self.last_roi_latency_ms = float(profile["total_ms"])
            return res, profile

        return self._executor.submit(_run).result()

    def health_payload(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ready),
            "ready": bool(self.ready),
            "model": "facebook/sam3",
            "gpu": self.gpu_id,
            "gpu_name": self.gpu_name,
            "dtype": self.dtype_name,
            "vram_alloc_gb": round(torch.cuda.memory_allocated(self.device) / 1e9, 3),
            "vram_reserved_gb": round(torch.cuda.memory_reserved(self.device) / 1e9, 3),
            "load_ms": round(self.load_ms, 1),
            "requests_served": self.requests_served,
            "roi_requests_served": self.roi_requests_served,
            "last_latency_ms": round(self.last_latency_ms, 2),
            "last_roi_latency_ms": round(self.last_roi_latency_ms, 2),
            "roi_input_size": self.roi_input_size,
            "roi_cuda_graph": self._roi_graph is not None,
            "roi_cuda_graph_error": self._roi_graph_error,
            "text_cache_size": len(self._text_cache),
            "weights_sha256": self.weights_sha256,
            "config_sha256": self.config_sha256,
            "server_code_sha256": self.server_code_sha256,
        }


def build_app(worker: Sam3GPUWorker) -> FastAPI:
    app = FastAPI(title="Skydive-RUA GPU Vision Server (SAM 3)", version="5.0.0")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return worker.health_payload()

    @app.post("/segment")
    def segment(req: SegmentRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        img_rgb = _decode_image_rgb(req)
        t_dec = (time.perf_counter() - t0) * 1000.0

        thresh = req.threshold
        if thresh is None:
            thresh = req.box_threshold if req.box_threshold is not None else req.text_threshold
        if thresh is None:
            thresh = 0.28

        detections, profile = worker.segment(
            img_rgb=img_rgb,
            concepts=req.concepts,
            threshold=float(thresh),
            mask_threshold=float(req.mask_threshold),
            min_area_px=int(req.min_area_px),
            max_detections=int(req.max_detections),
            mask_format=req.mask_format,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        profile["img_decode_ms"] = round(t_dec, 2)
        return {
            "ok": True,
            "model": "facebook/sam3",
            "gpu": worker.gpu_id,
            "image_hw": [int(img_rgb.shape[0]), int(img_rgb.shape[1])],
            "latency_ms": total_ms,
            "elapsed_ms": total_ms,
            "profile_ms": profile,
            "detections": detections,
        }

    @app.post("/segment_roi")
    def segment_roi(req: SegmentROIRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        img_rgb = _decode_image_rgb(req)
        t_dec = (time.perf_counter() - t0) * 1000.0

        concept = (req.concept or "").strip()
        if (not concept or concept == "object") and req.concepts:
            first = str(req.concepts[0]).strip()
            if first:
                concept = first
        if not concept:
            concept = "object"

        thresh = req.score_threshold if req.score_threshold is not None else req.threshold
        if thresh is None:
            thresh = 0.18

        result, profile = worker.segment_roi(
            img_rgb=img_rgb,
            concept=concept,
            score_threshold=float(thresh),
            mask_threshold=float(req.mask_threshold),
            min_area_px=int(req.min_area_px),
            mask_format=req.mask_format,
            prefer_center=bool(req.prefer_center),
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        profile["img_decode_ms"] = round(t_dec, 2)
        return {
            "ok": True,
            "model": "facebook/sam3",
            "gpu": worker.gpu_id,
            "latency_ms": total_ms,
            "elapsed_ms": total_ms,
            "profile_ms": profile,
            **result,
        }

    return app


def _infer_default_gpu_id() -> int:
    env_id = os.getenv("VISION_GPU_ID")
    if env_id is not None and env_id.strip() != "":
        return int(env_id.strip())
    cvd = os.getenv("CUDA_VISIBLE_DEVICES", "0").strip()
    first = cvd.split(",")[0].strip() if cvd else "0"
    try:
        return int(first)
    except ValueError:
        return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Skydive-RUA v3 Persistent GPU SAM 3 Vision Server")
    p.add_argument("--host", default=os.getenv("VISION_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("VISION_PORT", "18900")))
    p.add_argument("--model-dir", default=os.getenv("SAM3_MODEL_DIR", "facebook/sam3"))
    p.add_argument("--gpu-id", type=int, default=_infer_default_gpu_id())
    p.add_argument("--dtype", default=os.getenv("VISION_DTYPE", "bfloat16"))
    p.add_argument(
        "--max-concept-batch",
        type=int,
        default=int(os.getenv("VISION_MAX_CONCEPT_BATCH", "16")),
    )
    p.add_argument(
        "--default-mask-format",
        default=os.getenv("VISION_DEFAULT_MASK_FMT", "zlib"),
        choices=["png", "zlib", "both"],
    )
    p.add_argument(
        "--roi-input-size",
        type=int,
        default=int(os.getenv("VISION_ROI_INPUT_SIZE", "336")),
    )
    p.add_argument(
        "--no-roi-cuda-graph",
        action="store_true",
        default=(os.getenv("VISION_ROI_CUDA_GRAPH", "1").strip() == "0"),
    )
    p.add_argument("--no-hi-stream", action="store_true")
    p.add_argument("--log-level", default=os.getenv("VISION_LOG_LEVEL", "warning"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(
        f"[vision_server] booting gpu={args.gpu_id} bind={args.host}:{args.port} "
        f"dtype={args.dtype} mask_fmt={args.default_mask_format} "
        f"roi={args.roi_input_size} cuda_graph={not args.no_roi_cuda_graph}",
        flush=True,
    )
    worker = Sam3GPUWorker(
        model_dir=args.model_dir,
        gpu_id=args.gpu_id,
        dtype_name=args.dtype,
        max_concept_batch=args.max_concept_batch,
        use_hi_stream=not args.no_hi_stream,
        default_mask_format=args.default_mask_format,
        roi_input_size=args.roi_input_size,
        enable_roi_cuda_graph=not args.no_roi_cuda_graph,
    )
    info = worker.health_payload()
    print(
        f"[vision_server] READY gpu={info['gpu']} ({info['gpu_name']}) "
        f"load={info['load_ms']}ms vram={info['vram_alloc_gb']}GB "
        f"warm_cache={info['text_cache_size']} roi_graph={info['roi_cuda_graph']} "
        f"bind=http://{args.host}:{args.port}",
        flush=True,
    )
    app = build_app(worker)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        access_log=False,
        limit_concurrency=32,
    )


if __name__ == "__main__":
    main()

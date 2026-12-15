"""GPU-Resident Open-Vocabulary 2D Instance Segmentation Server (Skydive-RUA v3).

Real-Robot Deployable Perception Backend (ZERO simulator imports or oracle state):
- Serves HuggingFace Transformers `Sam3Model` (BF16/FP16) resident on a dedicated GPU.
- Single vision-encoder forward pass per image (`get_vision_features`), zero-copy expanded
  across all requested open-vocabulary text concepts in a batched decoder pass.
- Persistent on-GPU LRU cache for concept text embeddings (`get_text_features`).
- GPU filter-before-upsample: filters queries by confidence threshold BEFORE bilinearly
  upsampling masks from 288x288 to native `(H, W)`, cutting mask memory bandwidth >100x.
- Fast PNG (level 1) or packed zlib bitmask serialization (<2ms per frame).

Configuration via environment variables (no hardcoded host/path defaults):
  SAM3_MODEL_DIR            Local model directory or HF repo id (default: "facebook/sam3")
  VISION_HOST               Bind host (default: "127.0.0.1")
  VISION_PORT               Bind port (default: 18900)
  VISION_GPU_ID             Logical/physical GPU id reported by /health (default: from CUDA_VISIBLE_DEVICES)
  VISION_DTYPE              "bfloat16" | "float16" | "float32" (default: "bfloat16")
  VISION_MAX_CONCEPT_BATCH  Max concepts per batched decoder chunk (default: 16)
  VISION_DEFAULT_MASK_FMT   "png" | "zlib" | "both" (default: "png")
"""

from __future__ import annotations

import argparse
import base64
import io
import os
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
from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput

# Common real-world tabletop & kitchen concepts pre-warmed into the GPU text-embed cache
_WARMUP_CONCEPTS: Tuple[str, ...] = (
    "black bowl",
    "bowl",
    "plate",
    "ramekin",
    "basket",
    "mug",
    "white mug",
    "yellow mug",
    "ketchup bottle",
    "milk carton",
    "soup can",
    "sauce can",
    "cream cheese box",
    "butter box",
    "book",
    "caddy",
    "desk organizer",
    "moka pot",
    "coffee pot",
    "drawer handle",
    "wooden cabinet",
    "stove knob",
    "stove burner",
    "switch",
    "microwave",
    "door handle",
    "wine rack",
)


def _parse_dtype(name: str) -> torch.dtype:
    key = (name or "bfloat16").strip().lower()
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp16", "float16", "half"):
        return torch.float16
    if key in ("fp32", "float32", "float"):
        return torch.float32
    raise ValueError(f"Unsupported VISION_DTYPE: {name}")


def _decode_image_rgb(req: "SegmentRequest") -> np.ndarray:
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
    ) -> None:
        self.model_dir = model_dir
        self.gpu_id = int(gpu_id)
        self.dtype_name = dtype_name
        self.dtype = _parse_dtype(dtype_name)
        self.max_concept_batch = max(1, int(max_concept_batch))
        self.max_text_cache = max(32, int(max_text_cache))
        self.default_mask_format = (default_mask_format or "png").strip().lower()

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

        self.requests_served = 0
        self.last_latency_ms = 0.0
        self.ready = False

        # Warm up GPU text cache + CUDA kernels ON THE PINNED WORKER THREAD so Request #1 is fast!
        self._executor.submit(self._warmup).result()
        self.ready = True

    def _warmup(self) -> None:
        torch.cuda.set_device(self.device)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy[120:360, 160:480] = 128
        self._get_batched_text_embeds(list(_WARMUP_CONCEPTS))
        for n_c in (3, 4, 6):
            self._segment_locked(
                dummy,
                concepts=list(_WARMUP_CONCEPTS[:n_c]),
                threshold=0.28,
                mask_threshold=0.50,
                min_area_px=16,
                max_detections=32,
                mask_format=self.default_mask_format,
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
            "last_latency_ms": round(self.last_latency_ms, 2),
            "text_cache_size": len(self._text_cache),
        }


def build_app(worker: Sam3GPUWorker) -> FastAPI:
    app = FastAPI(title="Skydive-RUA GPU Vision Server (SAM 3)", version="3.0.0")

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
    p.add_argument("--no-hi-stream", action="store_true")
    p.add_argument("--log-level", default=os.getenv("VISION_LOG_LEVEL", "warning"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(
        f"[vision_server] booting gpu={args.gpu_id} bind={args.host}:{args.port} "
        f"dtype={args.dtype} mask_fmt={args.default_mask_format}",
        flush=True,
    )
    worker = Sam3GPUWorker(
        model_dir=args.model_dir,
        gpu_id=args.gpu_id,
        dtype_name=args.dtype,
        max_concept_batch=args.max_concept_batch,
        use_hi_stream=not args.no_hi_stream,
        default_mask_format=args.default_mask_format,
    )
    info = worker.health_payload()
    print(
        f"[vision_server] READY gpu={info['gpu']} ({info['gpu_name']}) "
        f"load={info['load_ms']}ms vram={info['vram_alloc_gb']}GB "
        f"warm_cache={info['text_cache_size']} bind=http://{args.host}:{args.port}",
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

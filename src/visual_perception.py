"""100% Pure Visual RGB-D + SAM 3 3D Perception & SoM (Skydive-RUA v3 · ZERO SIM ORACLE).

Real-Robot Deployable Perception Pipeline:
- NEVER reads MuJoCo object/fixture/body/geom/site/joint states (`allow_sim_oracle=False` safe!).
- Uses ONLY:
  1. Upright calibrated RGB-D frames (`agentview` 640x480 + `wrist` 512x512, `K`, `T_frame_cam`)
  2. Persistent local GPU SAM 3 server (`src/vision_server.py`) for open-vocabulary instance masks
  3. Robot proprioception (`robot_tcp`) + Franka URDF kinematics (`env.check_ik_reachable`)
- Pure RGB-D Point-Cloud Geometry (~4-6ms CPU):
  - Mask erosion + depth unprojection + quantile outlier cleanup -> 3D AABB (`center`, `bbox_size`, `z_top`)
  - 2D PCA Oriented Bounding Box (`obb_width`, `obb_length`, `obb_yaw`) directly from point cloud
    (automatically recovers thin grasp axis of rotated books, bottles, cans, moka pots!)
  - Point-cloud rim ring synthesis + point-cloud clearance + Franka URDF IK reachability for wide/hollow objects
  - Local RGB-D plane-normal fitting behind detected drawer/microwave handles -> `pull_axis` & `handle_rpy`
  - Detected stove knob/switch -> `knob_point` & `knob_turn_yaw`
- Renders real SAM 3 segmentation contours + crisp SoM numbered badges onto `agentview` (640x480 JPEG q=85)
  + clean `wrist` (512x512 JPEG q=85), and exposes `last_masks` for `HUDRecorder`.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import urllib.request
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

_SHOULDER_POS = np.array([0.0, 0.0, 0.333], dtype=np.float64)
# Franka Panda URDF hardware constants (known robot kinematics, zero scene assumptions)
_FRANKA_MAX_APERTURE_M = 0.0795
_MAX_WHOLE_GRASP_WIDTH_M = 0.072  # 90.5% of Panda aperture; wider objects require edge/rim grasps
_FRANKA_FINGER_HALF_LEN_M = 0.016  # Half width of Panda finger pad
_FRANKA_FINGER_PAD_HEIGHT_M = 0.024  # Physical vertical height of Panda finger rubber pad (24mm)
_FRANKA_FINGER_CAVITY_DEPTH_M = 0.044  # Physical Panda hand clearance from TCP grip_site to palm underside (44mm)
_FRANKA_SLICE_STRIDE_M = 0.012  # 50% vertical pad overlap across antipodal grasp slices
_MIN_EDGE_CLEARANCE_M = 0.012  # Physical finger-pad exterior collision clearance floor (12mm)
_FRANKA_REACH_OBS_RADIUS_M = 0.98  # Franka Panda URDF arm reach sphere (0.96m + 20mm observation margin)
_MIN_BASE_RADIUS_M = 0.14  # Robot mounting column radius (excludes base pedestal self-detections)
_ROBOT_LINK_CLEARANCE_M = 0.105  # Physical Panda link/wrist capsule radius for FK self-masking


def _resolve_robot_kinematics(obs: Optional[Mapping[str, Any]], env: Any) -> Tuple[float, float, float]:
    """Read active robot (max_aperture_m, max_reach_m, min_base_radius_m) from obs/env, defaulting to Panda."""
    def _pick(keys: Sequence[str], default_val: float, lo: float, hi: float) -> float:
        if isinstance(obs, Mapping):
            for k in keys:
                v = obs.get(k)
                if v is not None:
                    try:
                        fv = float(v)
                        if math.isfinite(fv) and lo <= fv <= hi:
                            return fv
                    except Exception:
                        pass
        if env is not None:
            for k in keys:
                try:
                    v = getattr(env, k, None)
                except (AttributeError, PermissionError):
                    v = None
                if v is not None:
                    try:
                        fv = float(v)
                        if math.isfinite(fv) and lo <= fv <= hi:
                            return fv
                    except Exception:
                        pass
        return float(default_val)

    max_ap = _pick(("max_gripper_width_m", "max_gripper_width", "max_aperture_m"), _FRANKA_MAX_APERTURE_M, 0.02, 0.30)
    max_reach = _pick(("max_reach_m", "max_arm_reach_m", "arm_reach_m", "reach_obs_radius_m"), _FRANKA_REACH_OBS_RADIUS_M, 0.30, 2.50)
    min_base_r = _pick(("min_base_radius_m", "base_exclusion_radius_m"), _MIN_BASE_RADIUS_M, 0.02, 0.45)
    return max_ap, max_reach, min_base_r

# Universal mechanical affordance keywords (domain-independent across any robot environment)
_ARTICULATED_PART_WORDS = ("handle", "knob", "switch", "button", "lever", "dial")

# Domain-agnostic universal geometric foreground concepts for 2nd-pass recall when fine-grained
# open-vocabulary queries miss an object (zero benchmark/brand dictionaries)
_UNIVERSAL_FOREGROUND_CONCEPTS = (
    "container", "box", "bottle", "can", "carton", "jar", "package",
    "block", "cylinder", "tool", "object",
)

# General English stop-words for domain-agnostic noun-phrase concept extraction
_NLP_STOPWORDS = frozenset({
    "pick", "up", "place", "put", "set", "move", "push", "pull", "open", "close", "turn", "on", "off",
    "stack", "align", "cover", "swap", "hang", "build", "fill", "pack", "pour", "insert", "press",
    "sort", "organize", "fold", "store", "arrange", "grasp", "grab", "lift", "drop", "take", "bring",
    "in", "into", "onto", "to", "from", "of", "the", "a", "an", "and", "or", "both", "it", "them",
    "that", "this", "these", "those", "next", "between", "left", "right", "front", "back", "top",
    "middle", "bottom", "center", "inside", "outside", "above", "below", "near", "beside", "table",
    "tabletop", "compartment", "side", "together", "apart", "one", "two", "three", "four", "five",
    "all", "each", "every", "by", "with", "using", "out", "around", "over", "under", "through",
    "across", "for", "at", "upon", "then", "also", "stored", "found", "used", "often", "holding",
})


def _singularize_english_word(word: str) -> str:
    """Standard domain-agnostic English plural -> singular normalization."""
    w = word.strip().lower()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "sses")) and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "os", "as")):
        return w[:-1]
    return w


def _singularize_phrase(phrase: str) -> str:
    toks = phrase.split()
    if not toks:
        return phrase
    toks[-1] = _singularize_english_word(toks[-1])
    return " ".join(toks)


def _calibrated_support_bounds(
    obs: Optional[Mapping[str, Any]], env: Any
) -> Tuple[Optional[float], Optional[float]]:
    """Return calibrated (support_plane_z, z_table_safe) ONLY when affirmatively valid & consistent."""
    obs_map = obs if isinstance(obs, Mapping) else {}
    valid_flag = obs_map.get("support_plane_valid")
    if valid_flag is None:
        valid_flag = getattr(env, "support_plane_valid", None)
    if valid_flag is not True:
        return None, None

    raw_sp = obs_map.get("support_plane_z")
    sp_z: Optional[float] = None
    if raw_sp is not None:
        val = float(raw_sp)
        if math.isfinite(val):
            sp_z = val

    raw_safe = obs_map.get("z_table_safe")
    if raw_safe is None:
        raw_safe = getattr(env, "z_table_safe", None)
    z_safe: Optional[float] = None
    if raw_safe is not None:
        val = float(raw_safe)
        if math.isfinite(val):
            z_safe = val

    if sp_z is None or z_safe is None or z_safe < sp_z:
        return None, None
    return sp_z, z_safe


def _extract_robot_links(obs: Optional[Mapping[str, Any]]) -> Optional[np.ndarray]:
    """Return finite robot FK link positions (N, 3) from proprioception ONLY; None if absent."""
    if not isinstance(obs, Mapping):
        return None
    raw_links = obs.get("robot_link_positions")
    if raw_links is not None:
        arr = np.asarray(raw_links, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 3 and np.all(np.isfinite(arr[:, :3])):
            return arr[:, :3]
    raw_tcp = obs.get("robot_tcp")
    if raw_tcp is not None:
        arr = np.asarray(raw_tcp, dtype=np.float64).reshape(-1)
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            return arr[:3].reshape(1, 3)
    return None


def _round_vec(vec: Sequence[float], digits: int = 4) -> List[float]:
    return [round(float(x), digits) for x in vec]


def _enhance_degraded_camera_rgb(rgb: np.ndarray) -> np.ndarray:
    """Pure-camera ISP auto-enhancement (LAB CLAHE + mild unsharp) ONLY on degraded frames.

    Triggers strictly from raw image statistics (low Laplacian sharpness, low contrast/fog,
    or dark/overexposed luminance). Returns clean sharp well-lit frames untouched.
    """
    arr = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    luma_mean = float(gray.mean())
    luma_std = float(gray.std())
    low_sharpness = lap_var < 110.0
    bad_exposure = luma_std < 32.0 or luma_mean < 40.0 or luma_mean > 215.0
    if not (low_sharpness or bad_exposure):
        return arr

    out = arr
    if bad_exposure or lap_var < 60.0:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if low_sharpness:
        blurred = cv2.GaussianBlur(out, (0, 0), 1.5)
        out = cv2.addWeighted(out, 1.45, blurred, -0.45, 0)
    return out


def _encode_jpeg_rgb(rgb: np.ndarray, quality: int = 85) -> bytes:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg', ...) failed")
    return buf.tobytes()


def default_extract_scene_concepts(task_instruction: str) -> List[str]:
    """Domain-agnostic English noun-phrase extractor from natural language (zero benchmark dicts)."""
    text = re.sub(r"[^a-z0-9\s-]", " ", (task_instruction or "").lower())
    tokens = [t for t in text.split() if t]
    phrases: List[str] = []
    cur: List[str] = []
    for tok in tokens:
        if tok in _NLP_STOPWORDS:
            if cur:
                phrases.append(" ".join(cur))
                cur = []
        else:
            cur.append(tok)
    if cur:
        phrases.append(" ".join(cur))

    concepts: List[str] = []

    def add(c: str) -> None:
        c = c.strip()
        if c and c not in concepts:
            concepts.append(c)

    for ph in phrases:
        add(_singularize_phrase(ph))

    if not concepts:
        concepts = ["object", "container"]
    return concepts[:7]


def _normalize_visual_label(raw_label: str) -> str:
    """Normalize an open-vocabulary visual query into a clean snake_case identifier."""
    s = re.sub(r"[^a-z0-9\s_-]", "", raw_label.strip().lower())
    return re.sub(r"[\s-]+", "_", s).strip("_") or "object"


class VisualRGBDPerception:
    """100% Pure Visual RGB-D + SAM 3 Perception (drop-in replacement for `Libero3DPerception`)."""

    def __init__(
        self,
        env: Any,
        vision_server_url: Optional[str] = None,
        server_url: Optional[str] = None,
        task_instruction: Optional[str] = None,
        concepts: Optional[List[str]] = None,
        jpeg_quality: int = 85,
        score_threshold: float = 0.18,
        mask_threshold: float = 0.50,
    ) -> None:
        self.env = env
        self.vision_server_url = (
            vision_server_url
            or server_url
            or os.getenv("VISION_SERVER_URL", "http://127.0.0.1:18900")
        ).rstrip("/")
        self.task_instruction = task_instruction or getattr(env, "task_instruction", "")
        self.concepts: Optional[List[str]] = list(concepts) if concepts is not None else None
        self.jpeg_quality = int(jpeg_quality)
        self.score_threshold = float(score_threshold)
        self.mask_threshold = float(mask_threshold)

        # Localhost HTTP opener that strictly bypasses any external HTTP proxy
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        self._last_obs: Optional[Dict[str, Any]] = None
        self._last_scene_3d: List[Dict[str, Any]] = []
        self._last_masks: List[Dict[str, Any]] = []
        self._last_vision_ms: float = 0.0
        self._ik_cache: Dict[Tuple[int, int, int, int], Tuple[bool, float]] = {}

    @property
    def last_scene_3d(self) -> List[Dict[str, Any]]:
        return list(self._last_scene_3d)

    @property
    def last_masks(self) -> List[Dict[str, Any]]:
        return list(self._last_masks)

    def set_task_instruction(self, task_instruction: str) -> None:
        self.task_instruction = str(task_instruction)

    def set_concepts(self, concepts: List[str]) -> None:
        self.concepts = list(concepts)

    def _resolve_concepts(
        self, task_instruction: Optional[str] = None, concepts: Optional[List[str]] = None
    ) -> List[str]:
        if concepts:
            resolved = list(concepts)
        elif self.concepts:
            resolved = list(self.concepts)
        else:
            inst = task_instruction or self.task_instruction or ""
            resolved = []
            try:
                import prompts

                fn = getattr(prompts, "extract_scene_concepts", None)
                if callable(fn):
                    res = fn(inst)
                    if res:
                        resolved = list(res)
            except Exception:
                pass
            if not resolved:
                resolved = default_extract_scene_concepts(inst)

        return resolved

    # ------------------------------------------------------------------
    # Exact RGB-D Pixel Unprojection (`query_3d_point`)
    # ------------------------------------------------------------------
    def _get_camera_and_depth(
        self, camera_id: str, obs: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        cam_key = str(camera_id).strip().lower()
        if cam_key in ("third_person", "agentview"):
            cam = obs["cameras"]["third_person"]
            depth = obs.get("agentview_depth")
            if depth is None:
                depth = obs.get("third_person_depth")
        elif cam_key in ("wrist", "robot0_eye_in_hand", "eye_in_hand"):
            cam = obs["cameras"]["wrist"]
            depth = obs.get("wrist_depth")
            if depth is None:
                depth = obs.get("robot0_eye_in_hand_depth")
        else:
            raise ValueError(f"Unsupported camera_id: {camera_id!r}")

        if depth is None:
            raise RuntimeError(f"Depth buffer missing for camera '{camera_id}'.")
        return cam, depth

    def unproject_pixel(
        self,
        camera_id_or_args: Union[str, Mapping[str, Any]],
        u: Optional[int] = None,
        v: Optional[int] = None,
        obs: Optional[Dict[str, Any]] = None,
    ) -> List[float]:
        """Unproject upright pixel `(u, v)` on `camera_id` to exact `[x, y, z]` in `robot_base` frame."""
        if isinstance(camera_id_or_args, Mapping):
            camera_id = str(camera_id_or_args["camera_id"])
            u_val = int(round(float(camera_id_or_args["u"])))
            v_val = int(round(float(camera_id_or_args["v"])))
        else:
            camera_id = str(camera_id_or_args)
            if u is None or v is None:
                raise ValueError("u and v must be provided when camera_id is a string.")
            u_val = int(round(float(u)))
            v_val = int(round(float(v)))

        cur_obs = obs if obs is not None else self._last_obs
        if cur_obs is None:
            cur_obs = self.env.get_observation(render_depth=True)
            self._last_obs = cur_obs

        cam, depth = self._get_camera_and_depth(camera_id, cur_obs)
        h, w = int(depth.shape[0]), int(depth.shape[1])
        ui = max(0, min(w - 1, u_val))
        vi = max(0, min(h - 1, v_val))

        z_m = float(depth[vi, ui])
        if not np.isfinite(z_m) or z_m <= 0.02 or z_m > 10.0:
            patch = depth[max(0, vi - 1) : min(h, vi + 2), max(0, ui - 1) : min(w, ui + 2)]
            valid = patch[np.isfinite(patch) & (patch > 0.02) & (patch < 10.0)]
            if valid.size == 0:
                raise RuntimeError(f"Invalid depth at ({ui}, {vi}) on {camera_id}.")
            z_m = float(np.median(valid))

        K = np.asarray(cam["K"], dtype=np.float64)
        T_f_c = np.asarray(cam["T_frame_cam"], dtype=np.float64)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        pt_c = np.array([(float(ui) - cx) * z_m / fx, (float(vi) - cy) * z_m / fy, z_m], dtype=np.float64)
        pt_f = T_f_c[:3, :3] @ pt_c + T_f_c[:3, 3]
        # Clamp near-surface unprojections ONLY when calibrated support safety floor is available
        sp_z, z_safe = _calibrated_support_bounds(cur_obs, self.env)
        if z_safe is not None:
            lower_ref = (sp_z - 0.02) if sp_z is not None else (z_safe - 0.035)
            if lower_ref <= float(pt_f[2]) < z_safe:
                pt_f[2] = z_safe
        return _round_vec(pt_f, 4)

    # ------------------------------------------------------------------
    # GPU SAM 3 Vision Server RPC
    # ------------------------------------------------------------------
    def _call_vision_server(
        self, rgb: np.ndarray, concepts: List[str]
    ) -> Tuple[List[Dict[str, Any]], float]:
        img_jpeg = _encode_jpeg_rgb(_enhance_degraded_camera_rgb(rgb), quality=92)
        b64_str = base64.b64encode(img_jpeg).decode("ascii")
        payload = json.dumps(
            {
                "image_b64": b64_str,
                "image_b64_jpg": b64_str,
                "concepts": concepts,
                "threshold": self.score_threshold,
                "box_threshold": self.score_threshold,
                "text_threshold": self.score_threshold,
                "mask_threshold": self.mask_threshold,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.vision_server_url}/segment",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=30.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("ok") is False:
            raise RuntimeError(f"Vision server error: {data}")
        elapsed = float(data.get("elapsed_ms", data.get("latency_ms", 0.0)))
        return list(data.get("detections") or []), elapsed

    # ------------------------------------------------------------------
    # Pure RGB-D Point Cloud Unprojection, PCA OBB & Plane Normal Fitting
    # ------------------------------------------------------------------
    def _unproject_depth_image(
        self, depth: np.ndarray, cam: Dict[str, Any]
    ) -> np.ndarray:
        """Vectorized unprojection of full (H, W) metric depth map to (H, W, 3) `robot_base` points."""
        h, w = int(depth.shape[0]), int(depth.shape[1])
        K = np.asarray(cam["K"], dtype=np.float64)
        T_f_c = np.asarray(cam["T_frame_cam"], dtype=np.float64)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        us = np.arange(w, dtype=np.float64)[None, :]
        vs = np.arange(h, dtype=np.float64)[:, None]
        z_raw = depth.astype(np.float64)
        valid_z = np.isfinite(z_raw) & (z_raw > 0.05) & (z_raw < 6.0)
        z = np.where(valid_z, z_raw, np.nan)
        x_c = (us - cx) * z / fx
        y_c = (vs - cy) * z / fy

        # Transform camera -> robot_base frame in vectorized float64
        R_fc = T_f_c[:3, :3]
        t_fc = T_f_c[:3, 3]
        x_f = R_fc[0, 0] * x_c + R_fc[0, 1] * y_c + R_fc[0, 2] * z + t_fc[0]
        y_f = R_fc[1, 0] * x_c + R_fc[1, 1] * y_c + R_fc[1, 2] * z + t_fc[1]
        z_f = R_fc[2, 0] * x_c + R_fc[2, 1] * y_c + R_fc[2, 2] * z + t_fc[2]
        return np.stack([x_f, y_f, z_f], axis=-1)

    @staticmethod
    def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
        inter = int(np.count_nonzero(m1 & m2))
        if inter == 0:
            return 0.0
        union = int(np.count_nonzero(m1 | m2))
        return inter / float(max(1, union))

    def _decode_detection_mask(self, d: Dict[str, Any], shape_hw: Tuple[int, int]) -> Optional[np.ndarray]:
        b64_png = d.get("mask_png_b64") or d.get("mask_b64")
        if b64_png:
            raw_png = base64.b64decode(b64_png)
            arr = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if arr is not None:
                return arr > 127
        # Optional zlib-compressed packed bitmask fallback
        z_b64 = d.get("mask_zlib_b64") or d.get("mask_bitmask_b64")
        if z_b64:
            import zlib

            h, w = shape_hw
            raw_bits = zlib.decompress(base64.b64decode(z_b64))
            unpacked = np.unpackbits(np.frombuffer(raw_bits, dtype=np.uint8))[: h * w]
            return unpacked.reshape(h, w) > 0
        # Fallback: bbox rectangle mask if mask omitted
        box = d.get("bbox_xyxy")
        if box and len(box) == 4:
            h, w = shape_hw
            m = np.zeros((h, w), dtype=bool)
            x1, y1, x2, y2 = [int(round(float(v))) for v in box]
            m[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
            return m
        return None

    def _deduplicate_masks(
        self, raw_dets: List[Dict[str, Any]], shape_hw: Tuple[int, int]
    ) -> List[Dict[str, Any]]:
        """Scale-invariant cross-class Mask IoU NMS preserving small articulated parts."""
        decoded = []
        min_score = float(self.score_threshold)
        for d in raw_dets:
            sc = float(d["score"])
            if sc < min_score:
                continue
            mask = self._decode_detection_mask(d, shape_hw)
            if mask is None:
                continue
            area = int(np.count_nonzero(mask))
            if area < 14:
                continue
            lbl = _normalize_visual_label(d["label"])
            is_part = any(w in lbl for w in _ARTICULATED_PART_WORDS)
            is_generic = bool(d.get("_generic_fallback", False))
            decoded.append(
                {
                    "raw_label": d["label"],
                    "label": lbl,
                    "score": sc,
                    "bbox_xyxy": d["bbox_xyxy"],
                    "mask": mask,
                    "area": area,
                    "is_part": is_part,
                    "is_generic": is_generic,
                }
            )

        # Prefer task-specific semantic queries when reasonably confident (>= 0.24), else pure score order
        decoded.sort(
            key=lambda x: (
                0 if (not x["is_generic"] and x["score"] >= 0.24) else 1,
                -x["score"],
            )
        )
        kept: List[Dict[str, Any]] = []
        for cand in decoded:
            dup = False
            for prev in kept:
                iou = self._mask_iou(cand["mask"], prev["mask"])
                # Never suppress a small articulated part (handle/knob/switch) nested inside a much larger parent fixture
                if cand["is_part"] != prev["is_part"]:
                    area_ratio = min(cand["area"], prev["area"]) / float(max(1, max(cand["area"], prev["area"])))
                    if iou > 0.65 and area_ratio > 0.55:
                        dup = True
                        break
                    continue
                # Cross-class Mask IoU NMS: suppress overlapping duplicate regardless of label
                if iou > 0.50:
                    dup = True
                    break
                # Also suppress duplicate containment of nearly identical masks with same category
                if cand["label"] == prev["label"]:
                    inter = int(np.count_nonzero(cand["mask"] & prev["mask"]))
                    if inter / float(max(1, min(cand["area"], prev["area"]))) > 0.72:
                        dup = True
                        break
            if not dup:
                kept.append(cand)
        return kept

    @staticmethod
    def _pca_obb_2d(pts_xy: np.ndarray) -> Tuple[float, float, float]:
        """Compute 2D PCA oriented bounding box -> (obb_width, obb_length, obb_yaw).

        `obb_yaw` aligns the Panda gripper opening axis (`[-sin(yaw), cos(yaw)]`) with the
        MINOR (thinnest) principal axis of the object!
        """
        if pts_xy.shape[0] < 8:
            mn, mx = pts_xy.min(axis=0), pts_xy.max(axis=0)
            dx, dy = float(mx[0] - mn[0]), float(mx[1] - mn[1])
            yaw = 0.0 if dy <= dx else round(math.pi * 0.5, 4)
            return min(dx, dy), max(dx, dy), yaw

        mean = pts_xy.mean(axis=0)
        centered = pts_xy - mean
        cov = (centered.T @ centered) / max(1, pts_xy.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # eigvals sorted ascending -> col 0 is minor axis, col 1 is major axis
        minor_dir = eigvecs[:, 0]
        major_dir = eigvecs[:, 1]
        proj_minor = centered @ minor_dir
        proj_major = centered @ major_dir
        w_min = float(np.percentile(proj_minor, 97) - np.percentile(proj_minor, 3))
        w_maj = float(np.percentile(proj_major, 97) - np.percentile(proj_major, 3))
        # #793 (b): For near-square objects (eig_ratio < 1.6), PCA eigenvectors are ill-conditioned;
        # fit exact minimum-area 2D bounding rectangle edges (<0.5 deg yaw error on cubes/blocks).
        eig_ratio = float(eigvals[1]) / max(float(eigvals[0]), 1e-12)
        if eig_ratio < 1.6 and hasattr(cv2, "minAreaRect") and hasattr(cv2, "boxPoints"):
            try:
                rect = cv2.minAreaRect(np.ascontiguousarray(pts_xy, dtype=np.float32))
                box = np.asarray(cv2.boxPoints(rect), dtype=np.float64)
                e0 = box[1] - box[0]
                e1 = box[2] - box[1]
                l0 = float(np.hypot(e0[0], e0[1]))
                l1 = float(np.hypot(e1[0], e1[1]))
                if max(l0, l1) > 1e-6:
                    minor_vec = (e0 / l0) if l0 <= l1 else (e1 / l1)
                    major_vec = (e1 / l1) if l0 <= l1 else (e0 / l0)
                    minor_dir = minor_vec
                    major_dir = major_vec
                    proj_minor = centered @ minor_dir
                    proj_major = centered @ major_dir
                    w_min = float(np.percentile(proj_minor, 97) - np.percentile(proj_minor, 3))
                    w_maj = float(np.percentile(proj_major, 97) - np.percentile(proj_major, 3))
            except Exception:
                pass

        # At yaw=y, Panda finger opening axis is [-sin(y), cos(y)] -> solve || minor_dir
        yaw = math.atan2(-float(minor_dir[0]), float(minor_dir[1]))
        while yaw > math.pi * 0.5:
            yaw -= math.pi
        while yaw < -math.pi * 0.5:
            yaw += math.pi
        return max(w_min, 0.005), max(w_maj, 0.005), round(float(yaw), 4)

    def _estimate_handle_pull_axis(
        self,
        handle_center: np.ndarray,
        handle_mask: np.ndarray,
        pts_map: np.ndarray,
        cam_pos_f: np.ndarray,
        support_plane_z: Optional[float] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[List[float]], float]:
        """Estimate the un-projected 3D outward surface normal around a handle from RGB-D depth.

        Publishes the true 3D surface normal `(nx, ny, nz)` as an unverified approach hypothesis
        (`motion_axis_verified=False`) without projecting away Z or injecting a fixed downward tilt.
        Withholds `(None, None, conf)` whenever observed local plane confidence is below 0.35.
        """
        kernel_outer = np.ones((25, 25), dtype=np.uint8)
        kernel_inner = np.ones((5, 5), dtype=np.uint8)
        ring = (
            cv2.dilate(handle_mask.astype(np.uint8), kernel_outer)
            - cv2.dilate(handle_mask.astype(np.uint8), kernel_inner)
        ) > 0
        ring_pts = pts_map[ring]
        if ring_pts.size > 0:
            dxy = np.linalg.norm(ring_pts[:, :2] - handle_center[:2], axis=1)
            dz = np.abs(ring_pts[:, 2] - handle_center[2])
            ok = (
                np.all(np.isfinite(ring_pts), axis=1)
                & (dxy < 0.14)
                & (dz < 0.09)
            )
            if support_plane_z is not None:
                ok &= ring_pts[:, 2] > support_plane_z + 0.010
            face_pts = ring_pts[ok]
        else:
            face_pts = np.empty((0, 3), dtype=np.float64)

        cam_dir3 = cam_pos_f[:3] - handle_center[:3]
        cam_dir3 = cam_dir3 / max(1e-6, float(np.linalg.norm(cam_dir3)))
        normal_conf = 0.0
        n_3d: Optional[np.ndarray] = None

        if face_pts.shape[0] >= 25:
            centered_3d = face_pts - face_pts.mean(axis=0)
            evals3, evecs3 = np.linalg.eigh(centered_3d.T @ centered_3d)
            planarity = max(0.0, min(1.0, 1.0 - float(evals3[0]) / max(float(evals3[1]), 1e-8)))
            cand_n3 = evecs3[:, 0].astype(np.float64)
            cand_n3 /= max(1e-6, float(np.linalg.norm(cand_n3)))
            # Orient 3D surface normal outward toward handle / observing camera
            handle_off3 = handle_center - face_pts.mean(axis=0)
            ref3 = handle_off3 if float(np.linalg.norm(handle_off3)) > 0.006 else cam_dir3
            if float(np.dot(cand_n3, ref3)) < 0.0:
                cand_n3 = -cand_n3

            normal_conf = round(planarity, 3)
            if planarity >= 0.35:
                n_3d = cand_n3

        # Fail honest: withhold approach hypothesis if local 3D surface normal confidence is too low
        if n_3d is None or normal_conf < 0.35:
            return None, None, round(normal_conf, 3)

        # Derive wrist approach orientation strictly along the negative 3D surface normal (no fixed tilt!)
        z_eef = -n_3d
        z_eef /= max(1e-6, float(np.linalg.norm(z_eef)))
        up_ref = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(z_eef[2])) < 0.95
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        x_eef = np.cross(up_ref, z_eef)
        x_eef /= max(1e-6, float(np.linalg.norm(x_eef)))
        y_eef = np.cross(z_eef, x_eef)
        y_eef /= max(1e-6, float(np.linalg.norm(y_eef)))
        R_handle = np.column_stack([x_eef, y_eef, z_eef])
        handle_rpy = R.from_matrix(R_handle).as_euler("xyz")
        if handle_rpy[0] < -2.8:
            handle_rpy[0] += 2.0 * math.pi
        return n_3d, _round_vec(handle_rpy, 4), normal_conf

    def _ik_probe(
        self, pt: np.ndarray, yaw: float, shoulder_pos: Optional[np.ndarray] = None
    ) -> Tuple[bool, float]:
        _ = shoulder_pos
        key = (int(round(pt[0] * 200)), int(round(pt[1] * 200)), int(round(pt[2] * 200)), int(round(yaw * 20)))
        cached = self._ik_cache.get(key)
        if cached is not None:
            return cached
        probe_fn = getattr(self.env, "check_ik_reachable", None)
        if not callable(probe_fn):
            return False, float("inf")
        res = probe_fn(pt, [math.pi, 0.0, yaw])
        self._ik_cache[key] = res
        return res

    def _pointcloud_clearance(
        self,
        pt: np.ndarray,
        self_idx: int,
        all_items: List[Dict[str, Any]],
    ) -> float:
        """Pure 3D clearance against all non-enclosing visually detected point-cloud AABBs."""
        self_ctr = all_items[self_idx]["_center"]
        min_clear = 1.0
        for j, other in enumerate(all_items):
            if j == self_idx:
                continue
            mn, mx = other["_aabb_min"], other["_aabb_max"]
            # Pure 3D spatial containment check: skip an enclosing parent container whose AABB wraps self_ctr
            if (
                mn[0] <= self_ctr[0] <= mx[0]
                and mn[1] <= self_ctr[1] <= mx[1]
                and mn[2] - 0.02 <= self_ctr[2] <= mx[2] + 0.04
            ):
                continue
            if mx[2] < pt[2] - 0.025 or mn[2] > pt[2] + 0.14:
                continue
            dx = max(mn[0] - pt[0], 0.0, pt[0] - mx[0])
            dy = max(mn[1] - pt[1], 0.0, pt[1] - mx[1])
            d = math.hypot(dx, dy)
            if d < min_clear:
                min_clear = d
        return min_clear

    @staticmethod
    def _fit_convex_front_axis(
        sl_xy: np.ndarray,
        u_ray: np.ndarray,
        u_perp: np.ndarray,
        max_aperture_m: float = _FRANKA_MAX_APERTURE_M,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Textbook 2D algebraic circle-fit vs line-fit convexity test on an observed front contour.

        When a single depth camera views a curved/cylindrical/octagonal solid, the front center
        is closer to the camera than the outer lateral flanks (`sagitta >= 3mm`) and a 2D circle
        fits the observed `(u_lat, u_ray)` contour strictly better than a straight line. Returns
        `(fitted_axis_xy, delta_ray)` ONLY when convex curvature is statistically verified;
        returns `(None, 0.0)` on flat planar faces (zero shift on flat boards/boxes).
        """
        if sl_xy.shape[0] < 16:
            return None, 0.0
        s_lat = sl_xy @ u_perp
        s_ray = sl_xy @ u_ray
        lat_mid = 0.5 * float(np.percentile(s_lat, 96) + np.percentile(s_lat, 4))
        w_lat = float(np.percentile(s_lat, 96) - np.percentile(s_lat, 4))
        if w_lat < 0.025:
            return None, 0.0

        u = s_lat - lat_mid
        v_med = float(np.median(s_ray))
        v = s_ray - v_med

        # Require statistically significant front-surface sagitta (center closer than flanks by >= 3mm)
        c_mask = np.abs(u) <= 0.25 * w_lat
        f_mask = np.abs(u) >= 0.30 * w_lat
        if int(np.count_nonzero(c_mask)) < 4 or int(np.count_nonzero(f_mask)) < 4:
            return None, 0.0
        v_center = float(np.median(v[c_mask]))
        v_flank = float(np.median(v[f_mask]))
        sagitta = v_flank - v_center
        if sagitta < 0.003:
            return None, 0.0

        # Model 1: Planar (straight line v = a*u + b) RMSE
        A_lin = np.column_stack([u, np.ones_like(u)])
        coef_lin, _, _, _ = np.linalg.lstsq(A_lin, v, rcond=None)
        rmse_lin = float(np.sqrt(np.mean((v - (A_lin @ coef_lin)) ** 2)))

        # Model 2: Algebraic 2D Kasa circle fit (u - uc)^2 + (v - vc)^2 = r^2
        A_cir = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
        rhs = u * u + v * v
        sol, _, _, _ = np.linalg.lstsq(A_cir, rhs, rcond=None)
        uc, vc, c_val = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = c_val + uc * uc + vc * vc
        if r2 <= 1e-8:
            return None, 0.0
        rad = math.sqrt(r2)
        # Circle center must lie behind observed front center with radius consistent with lateral width;
        # cap axis shift strictly by physical half-aperture centroid offset (<= 0.16 * graspable span)
        if vc <= v_center + 0.002 or not (0.22 * w_lat <= rad <= 0.95 * w_lat):
            return None, 0.0

        rmse_cir = float(np.sqrt(np.mean((np.hypot(u - uc, v - vc) - rad) ** 2)))
        if rmse_cir >= 0.85 * max(rmse_lin, 1e-5):
            return None, 0.0

        # Analytical half-cylinder centroid-to-axis bound: (1/pi) * D for diameter D <= max aperture
        max_shift = (1.0 / math.pi) * min(w_lat, max_aperture_m)
        delta_ray = float(np.clip(vc, 0.0, max_shift))
        axis_lat = lat_mid + float(np.clip(uc, -0.15 * w_lat, 0.15 * w_lat))
        axis_ray = v_med + delta_ray
        axis_xy = axis_lat * u_perp + axis_ray * u_ray
        return axis_xy, delta_ray

    def _synthesize_grasp_from_pointcloud(
        self,
        item: Dict[str, Any],
        idx: int,
        all_items: List[Dict[str, Any]],
        cam_pos_f: Optional[np.ndarray] = None,
        shoulder_pos: Optional[np.ndarray] = None,
        scene_depth_pts: Optional[np.ndarray] = None,
        workcell_z_max: Optional[float] = None,
        max_aperture_m: float = _FRANKA_MAX_APERTURE_M,
        max_reach_m: float = _FRANKA_REACH_OBS_RADIUS_M,
        min_base_radius_m: float = _MIN_BASE_RADIUS_M,
    ) -> None:
        """Synthesize grasp pose purely from 3D RGB-D point cloud, Panda URDF aperture, and IK.

        Never infers `is_fixture` from object dimensions or part labels; runs normal grasp
        synthesis on all objects (including portable carry handles) and explicitly decouples
        `whole_grasp_feasible`, `edge_grasp_feasible`, `grasp_feasible`, and `attachment="unknown"`.
        """
        sh = _SHOULDER_POS if shoulder_pos is None else np.asarray(shoulder_pos, dtype=np.float64)[:3]

        ctr = item["_center"]
        sz = item["_bbox_size"]
        dx, dy, dz = float(sz[0]), float(sz[1]), float(sz[2])
        z_top = float(item["z_top"])
        z_min = float(item["_z_min"])
        obb_w = float(item["_obb_width"])
        obb_l = float(item.get("_obb_length", max(dx, dy)))
        obb_yaw = float(item["_obb_yaw"])
        pts = item["_pts"]
        _z_support_opt = item.get("_support_plane_z")
        _z_safe_opt = item.get("_z_table_safe")
        if _z_support_opt is None or _z_safe_opt is None:
            uncal = {
                "grasp_point": _round_vec(ctr, 4),
                "grasp_yaw": round(float(obb_yaw), 4),
                "grasp_feasible": False,
                "whole_grasp_feasible": False,
                "edge_grasp_feasible": False,
                "grasp_type": "support_uncalibrated",
                "rim_offset_xy": [0.0, 0.0],
                "ik_reachable": False,
                "ik_margin": 0.0,
            }
            item.update(uncal)
            return uncal
        z_safe = float(_z_safe_opt)
        z_support_est = float(_z_support_opt)

        # Precompute upper-contour hollow concavity (detects bowls, baskets, and concave plates
        # whose depressed interior well sits strictly below an elevated outer rim)
        top_pts = pts[pts[:, 2] >= z_top - _FRANKA_FINGER_PAD_HEIGHT_M]
        has_hollow_concavity = False
        z_inner_med = float(z_top)
        rim_relief = 0.0
        cx_r, cy_r = float(ctr[0]), float(ctr[1])
        rel_xy = np.empty((0, 2), dtype=np.float64)
        radii = np.empty((0,), dtype=np.float64)
        if top_pts.shape[0] >= 12:
            cx_r = 0.5 * float(np.percentile(top_pts[:, 0], 96) + np.percentile(top_pts[:, 0], 4))
            cy_r = 0.5 * float(np.percentile(top_pts[:, 1], 96) + np.percentile(top_pts[:, 1], 4))
            rel_xy = top_pts[:, :2] - np.array([cx_r, cy_r], dtype=np.float64)
            radii = np.linalg.norm(rel_xy, axis=1)
            r_ref = float(np.percentile(radii, 95)) if radii.size else 0.0
            all_rel = pts[:, :2] - np.array([cx_r, cy_r], dtype=np.float64)
            all_rad = np.linalg.norm(all_rel, axis=1)
            inner_pts = pts[all_rad < 0.55 * max(r_ref, 0.02)]
            outer_pts = pts[all_rad >= 0.72 * max(r_ref, 0.02)]
            if inner_pts.shape[0] >= 8:
                z_inner_med = float(np.median(inner_pts[:, 2]))
            if inner_pts.shape[0] >= 8 and outer_pts.shape[0] >= 8:
                rim_relief = float(np.median(outer_pts[:, 2])) - z_inner_med
            # Require elevated rim points spanning >=4 angular sectors (true vessel rim, not a single spout)
            top_rim_mask = radii >= 0.65 * max(r_ref, 0.02)
            top_rim_angs = np.arctan2(rel_xy[top_rim_mask, 1], rel_xy[top_rim_mask, 0]) if int(np.count_nonzero(top_rim_mask)) > 0 else np.empty((0,))
            rim_sector_bins = len(set(int(math.floor(((a + math.pi) / (2.0 * math.pi)) * 8.0)) % 8 for a in top_rim_angs))
            has_hollow_concavity = bool(
                inner_pts.shape[0] >= 8
                and outer_pts.shape[0] >= 8
                and rim_sector_bins >= 4
                and rim_relief >= 0.004
            )
            if has_hollow_concavity:
                item["interior_center"] = _round_vec([cx_r, cy_r, max(z_safe, z_inner_med)], 4)
                item["interior_opening_m"] = round(float(2.0 * 0.65 * r_ref), 4)

        # ------------------------------------------------------------------
        # Case A: Object wider than Franka Panda parallel-jaw aperture (or hollow vessel wider
        # than aperture along its observed lateral diameter) ->
        # Observed-boundary edge/rim grasp planner requiring direct 3D local wall thickness
        # <= 90% Panda aperture AND direct 3D inner-jaw cavity/depressed clearance AND
        # outer-jaw collision clearance (ZERO shallow-height bypass; solid flat slabs rejected!).
        # ------------------------------------------------------------------
        max_whole_w = 0.905 * float(max_aperture_m)
        needs_edge_grasp = (obb_w > max_whole_w) or (
            has_hollow_concavity and obb_l > max_whole_w and dz < obb_l
        )
        if needs_edge_grasp:
            item["whole_grasp_feasible"] = False
            if top_pts.shape[0] < 12:
                item["edge_grasp_feasible"] = False
                item["grasp_feasible"] = False
                return

            # Isolate elevated upper rim band strictly above any depressed interior well so
            # shallow concave plates/trays expose their true physical rim flange thickness
            z_rim_floor = max(
                z_top - _FRANKA_FINGER_PAD_HEIGHT_M,
                z_inner_med + 0.35 * max(0.0, rim_relief),
            )
            rim_pts = pts[pts[:, 2] >= z_rim_floor]
            if rim_pts.shape[0] < 12:
                item["edge_grasp_feasible"] = False
                item["grasp_feasible"] = False
                return

            rim_rel_xy = rim_pts[:, :2] - np.array([cx_r, cy_r], dtype=np.float64)
            rim_radii = np.linalg.norm(rim_rel_xy, axis=1)
            angles_rim = np.arctan2(rim_rel_xy[:, 1], rim_rel_xy[:, 0])
            z_grasp = max(z_safe, z_top - min(_FRANKA_FINGER_PAD_HEIGHT_M, max(0.004, 0.50 * dz)))
            wall_setback = 0.75 * _FRANKA_FINGER_HALF_LEN_M

            best_score = -1e9
            best_pt: Optional[np.ndarray] = None
            best_yaw = 0.0
            best_off = [0.0, 0.0]

            for k in range(8):
                ang = k * (math.pi * 0.25)
                adiff = np.abs((angles_rim - ang + math.pi) % (2.0 * math.pi) - math.pi)
                sec_mask = adiff < (math.pi / 6.0)
                sec_pts = rim_pts[sec_mask]
                # Require direct local observed boundary support — NEVER borrow radius from other sectors!
                if sec_pts.shape[0] < 6:
                    continue
                sec_r = rim_radii[sec_mask]
                r_edge = float(np.percentile(sec_r, 88))
                r_inner = float(np.percentile(sec_r, 15))
                local_wall_t = r_edge - r_inner
                # Unconditionally verify local rim wall thickness fits within Panda parallel-jaw aperture
                if local_wall_t > 0.90 * max_aperture_m:
                    continue

                r_pinch = max(0.018, r_edge - wall_setback)
                u_out = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
                off_xy = r_pinch * u_out
                pt = np.array([cx_r + off_xy[0], cy_r + off_xy[1], z_grasp], dtype=np.float64)

                # Direct 3D inner-jaw cavity / depressed interior verification (explicitly rejects
                # flat-topped solid slabs where interior points sit flush with the outer edge!)
                z_sec_lip = float(np.percentile(sec_pts[:, 2], 85))
                r_in_jaw = max(0.0, r_pinch - 0.036)
                in_jaw_xy = np.array([cx_r + r_in_jaw * u_out[0], cy_r + r_in_jaw * u_out[1]], dtype=np.float64)
                in_jaw_pts = pts[
                    np.hypot(pts[:, 0] - in_jaw_xy[0], pts[:, 1] - in_jaw_xy[1]) <= 0.020
                ]
                if in_jaw_pts.shape[0] >= 4:
                    # Interior surface under the inner jaw must be genuinely depressed below the rim lip
                    if float(np.percentile(in_jaw_pts[:, 2], 75)) > z_sec_lip - 0.004:
                        continue
                elif not has_hollow_concavity:
                    # Never assume unobserved empty inner cavity without verified vessel concavity
                    continue

                # Align gripper finger opening axis [-sin(yaw), cos(yaw)] radially across rim wall u_out
                yaw = math.atan2(-float(u_out[0]), float(u_out[1]))
                while yaw > math.pi * 0.5:
                    yaw -= math.pi
                while yaw < -math.pi * 0.5:
                    yaw += math.pi

                r_sh = float(np.linalg.norm(pt - sh))
                if r_sh > max(0.20, max_reach_m - 0.04) or math.hypot(pt[0] - sh[0], pt[1] - sh[1]) < min_base_radius_m:
                    continue

                # Strict finger-pad collision clearance rejection (never merely penalize obstructed rims!)
                clear = self._pointcloud_clearance(pt, idx, all_items)
                outer_pt = np.array([pt[0] + 0.036 * u_out[0], pt[1] + 0.036 * u_out[1], z_grasp])
                outer_clear = self._pointcloud_clearance(outer_pt, idx, all_items)
                min_clear = min(clear, outer_clear)
                if min_clear < _MIN_EDGE_CLEARANCE_M:
                    continue

                ik_ok, ik_err = self._ik_probe(pt, yaw, shoulder_pos=sh)
                if not ik_ok:
                    continue
                app_z_ceil = (
                    float(workcell_z_max)
                    if workcell_z_max is not None
                    else float(sh[2] + 0.85)
                )
                # Adaptive vertical approach clearance bounded by observed free headroom (e.g. shelves/overhangs)
                obs_ceil = app_z_ceil
                if scene_depth_pts is not None and scene_depth_pts.shape[0] > 0:
                    _oh_mask = (
                        (np.hypot(scene_depth_pts[:, 0] - pt[0], scene_depth_pts[:, 1] - pt[1]) <= 0.060)
                        & (scene_depth_pts[:, 2] > z_top + 0.025)
                    )
                    if int(np.count_nonzero(_oh_mask)) >= 4:
                        obs_ceil = min(obs_ceil, float(np.percentile(scene_depth_pts[_oh_mask, 2], 5)) - 0.025)
                app_ok = False
                app_err = 0.0
                app_clr_sel = 0.10
                for _cand_clr in (0.10, 0.06, 0.03):
                    _app_z = min(obs_ceil, z_top + _cand_clr)
                    if _app_z < pt[2] + 0.020:
                        continue
                    _app_pt = np.array([pt[0], pt[1], _app_z], dtype=np.float64)
                    _ok, _err = self._ik_probe(_app_pt, yaw, shoulder_pos=sh)
                    if _ok:
                        app_ok = True
                        app_err = float(_err)
                        app_clr_sel = max(0.02, float(_app_z - z_top))
                        break
                if not app_ok:
                    continue

                score = (
                    min(min_clear, 0.12)
                    - 2.2 * max(0.0, r_sh - 0.70)
                    - 4.0 * ik_err
                    - 2.0 * app_err
                )
                if score > best_score:
                    best_score = score
                    best_pt = pt
                    best_yaw = yaw
                    best_off = [float(off_xy[0]), float(off_xy[1])]
                    best_app_clr = app_clr_sel

            if best_pt is None:
                item["edge_grasp_feasible"] = False
                item["grasp_feasible"] = False
                return
            item["edge_grasp_feasible"] = True
            item["grasp_feasible"] = True
            item["grasp_point"] = _round_vec(best_pt, 4)
            item["grasp_yaw"] = round(float(best_yaw), 4)
            item["rim_offset_xy"] = _round_vec(best_off, 4)
            item["approach_clearance_m"] = round(float(best_app_clr), 4)
            return

        # ------------------------------------------------------------------
        # Case B: Unified Franka finger-pad slice antipodal grasp scorer
        # Purely parameterized by physical Panda finger pad height (24mm) & observed 3D points
        # (ZERO discrete dz branches, ZERO prescribed height fractions, ZERO synthetic hidden-back shifts).
        # ------------------------------------------------------------------
        u_ray = np.array([1.0, 0.0], dtype=np.float64)
        u_perp = np.array([0.0, 1.0], dtype=np.float64)
        has_cam = False
        if cam_pos_f is not None:
            rv = ctr[:2] - np.asarray(cam_pos_f, dtype=np.float64)[:2]
            rn = float(np.linalg.norm(rv))
            if rn > 1e-4:
                u_ray = rv / rn
                u_perp = np.array([-u_ray[1], u_ray[0]], dtype=np.float64)
                has_cam = True

        # Report honest single-view depth thickness uncertainty without fabricating unseen back geometry
        full_ray_span = float(np.percentile(pts[:, :2] @ u_ray, 95) - np.percentile(pts[:, :2] @ u_ray, 5))
        full_lat_span = float(np.percentile(pts[:, :2] @ u_perp, 95) - np.percentile(pts[:, :2] @ u_perp, 5))
        item["depth_uncertainty_m"] = round(0.5 * max(0.0, full_lat_span - full_ray_span), 4)

        # Uniform horizontal slices parameterized strictly by physical Panda finger-pad height (24mm),
        # Panda finger-cavity palm clearance (44mm below overhead geometry), and swept open-finger
        # entry corridors (inner opening 79.5mm, blade thickness 14mm, pad width 32mm).
        half_pad = 0.5 * _FRANKA_FINGER_PAD_HEIGHT_M
        # Measure true local overhead surface height from fused raw RGB-D depth inside the Panda palm
        # footprint (r <= 42mm) so unsegmented top caps/knobs/lids never collide with the aluminum palm!
        z_overhead = z_top
        col_depth_pts: Optional[np.ndarray] = None
        hand_depth_pts: Optional[np.ndarray] = None
        if scene_depth_pts is not None and scene_depth_pts.shape[0] > 0:
            dxy_col = np.hypot(scene_depth_pts[:, 0] - ctr[0], scene_depth_pts[:, 1] - ctr[1])
            # #894 B4: True 3D Euclidean connected-component growth from segmented mask's 3D points
            # (2.5cm 3D spatial radius, ZERO fixed vertical cap) so connected tall necks/spouts/handles
            # merge cleanly into z_overhead while disconnected shelves or laterally adjacent objects stay separate!
            oh_cand = scene_depth_pts[
                (dxy_col <= 0.055)
                & (scene_depth_pts[:, 2] >= z_top - 0.015)
            ]
            if oh_cand.shape[0] >= 4 and pts.shape[0] > 0:
                seed_pts = pts[pts[:, 2] >= z_top - 0.030]
                if seed_pts.shape[0] == 0:
                    seed_pts = pts
                if seed_pts.shape[0] > 96:
                    seed_pts = seed_pts[np.linspace(0, seed_pts.shape[0] - 1, 96, dtype=int)]
                if oh_cand.shape[0] > 512:
                    vox = np.floor(oh_cand / 0.010).astype(np.int64)
                    _, v_idx = np.unique(vox, axis=0, return_index=True)
                    cand_rem = oh_cand[v_idx]
                else:
                    cand_rem = oh_cand
                frontier = seed_pts
                conn_chunks: List[np.ndarray] = []
                for _ in range(32):
                    if cand_rem.shape[0] == 0 or frontier.shape[0] == 0:
                        break
                    diff = cand_rem[:, None, :] - frontier[None, :, :]
                    d3 = np.min(np.sqrt(np.sum(diff * diff, axis=2)), axis=1)
                    hit = d3 <= 0.025
                    if not np.any(hit):
                        break
                    hit_pts = cand_rem[hit]
                    conn_chunks.append(hit_pts)
                    cand_rem = cand_rem[~hit]
                    if hit_pts.shape[0] > 96:
                        frontier = hit_pts[np.linspace(0, hit_pts.shape[0] - 1, 96, dtype=int)]
                    else:
                        frontier = hit_pts
                if conn_chunks:
                    conn_oh = np.concatenate(conn_chunks, axis=0)
                    if conn_oh.shape[0] >= 4:
                        z_overhead = max(z_top, float(np.percentile(conn_oh[:, 2], 98)))
            z_ceil_scan = z_overhead + _FRANKA_FINGER_CAVITY_DEPTH_M + 0.040
            col_depth_pts = scene_depth_pts[
                (dxy_col <= 0.085)
                & (scene_depth_pts[:, 2] >= max(z_support_est + 0.005, z_min - 0.005))
                & (scene_depth_pts[:, 2] <= z_ceil_scan)
            ]
            # Surrounding tall-obstacle points within Franka Panda hand chassis sweep radius (125mm)
            hand_depth_pts = scene_depth_pts[
                (dxy_col <= 0.125)
                & (scene_depth_pts[:, 2] >= z_safe + _FRANKA_FINGER_CAVITY_DEPTH_M)
                & (scene_depth_pts[:, 2] <= z_ceil_scan)
            ]

        z_palm_clear = z_overhead - _FRANKA_FINGER_CAVITY_DEPTH_M
        # Observed bottom within 15mm of calibrated support plane extends physically down to plane.
        z_base = z_support_est if (z_min - z_support_est) <= 0.015 else z_min
        # Unbiased geometric vertical midpoint (avoids top-face pixel-density bias from oblique cameras)
        z_com = 0.5 * (z_base + z_overhead)
        z_start = max(z_safe, z_base + half_pad, z_palm_clear)
        z_end = max(z_start, z_overhead - half_pad)
        n_steps = max(1, int(math.floor((z_end - z_start) / _FRANKA_SLICE_STRIDE_M)) + 1)
        z_centers = np.linspace(z_start, z_end, min(n_steps, 12))

        slices: List[Tuple[np.ndarray, float, bool]] = []
        for z_c in z_centers:
            z_cf = float(z_c)
            # Above the segmented body top, sample fused raw RGB-D points directly so unsegmented
            # top caps/knobs/necks use their true 3D centroid rather than truncated lower-body points!
            if col_depth_pts is not None and z_overhead > z_top + 0.008 and z_cf > z_top - 0.5 * half_pad:
                cap_sl = col_depth_pts[
                    (np.hypot(col_depth_pts[:, 0] - ctr[0], col_depth_pts[:, 1] - ctr[1]) <= 0.055)
                    & (col_depth_pts[:, 2] >= max(z_top + 0.002, z_cf - half_pad))
                    & (col_depth_pts[:, 2] <= min(z_overhead + 0.005, z_cf + half_pad + 0.005))
                ]
                if cap_sl.shape[0] >= 8:
                    slices.append((cap_sl, max(z_safe, z_palm_clear, z_cf), True))
                    continue
            sl = pts[(pts[:, 2] >= z_cf - half_pad) & (pts[:, 2] <= z_cf + half_pad)]
            if sl.shape[0] >= 12:
                # Use exact geometric slice center `z_cf` (NOT top-face-biased `median(sl[:,2])`)!
                slices.append((sl, max(z_safe, z_palm_clear, z_cf), False))
        if not slices:
            slices.append((pts, max(z_safe, z_palm_clear, z_com), False))

        max_fit = 0.92 * max_aperture_m
        best_score = -1e9
        best_pt: Optional[np.ndarray] = None
        best_yaw = obb_yaw
        fb_score = -1e9
        fb_pt: Optional[np.ndarray] = None
        fb_yaw = obb_yaw

        for sl_pts, z_cand, is_cap_slice in slices:
            # Top-down swept-volume points at & above finger pad (must clear gripper jaws during descent)
            if is_cap_slice:
                above_pts = sl_pts
            else:
                above_pts = pts[pts[:, 2] >= z_cand - half_pad]
                if above_pts.shape[0] < 12:
                    above_pts = sl_pts
            # Geometric bounding midpoint of observed swept cross-section
            sl_xy = 0.5 * (np.percentile(above_pts[:, :2], 4, axis=0) + np.percentile(above_pts[:, :2], 96, axis=0))
            # Textbook 2D circle-fit vs line-fit convexity check on observed front contour:
            # shifts strictly to fitted symmetry axis ONLY when convex curvature is statistically verified.
            conv_xy: Optional[np.ndarray] = None
            if has_cam and not is_cap_slice:
                conv_xy, _ = self._fit_convex_front_axis(sl_pts[:, :2], u_ray, u_perp, max_aperture_m=max_aperture_m)
            _, _, sl_yaw = self._pca_obb_2d(sl_pts[:, :2])
            cand_axes: List[np.ndarray] = [
                np.array([-math.sin(obb_yaw), math.cos(obb_yaw)], dtype=np.float64),
                np.array([-math.sin(sl_yaw), math.cos(sl_yaw)], dtype=np.float64),
                np.array([math.cos(sl_yaw), math.sin(sl_yaw)], dtype=np.float64),
            ]
            if has_cam:
                cand_axes.append(u_perp)
            # Add small ±0.26 rad jaw-angle variations so cluttered tall neighbors next to low
            # objects can be cleared by rotating the 206mm Franka hand housing away from contact!
            for da in (-0.26, 0.26):
                ang_v = obb_yaw + da
                cand_axes.append(np.array([-math.sin(ang_v), math.cos(ang_v)], dtype=np.float64))

            # Pre-filter fused raw RGB-D points in the vertical descent corridor above this slice
            corr_pts_z: Optional[np.ndarray] = None
            if col_depth_pts is not None and col_depth_pts.shape[0] > 0:
                z_corr_lo = max(z_support_est + 0.008, z_cand - half_pad)
                corr_pts_z = col_depth_pts[
                    (col_depth_pts[:, 2] >= z_corr_lo)
                    & (col_depth_pts[:, 2] <= z_overhead + 0.020)
                ]
            # Pre-filter tall scene obstacles in the Franka hand housing vertical sweep (+44mm..+115mm)
            hand_pts_z: Optional[np.ndarray] = None
            if hand_depth_pts is not None and hand_depth_pts.shape[0] > 0:
                hand_pts_z = hand_depth_pts[
                    (hand_depth_pts[:, 2] >= z_cand + _FRANKA_FINGER_CAVITY_DEPTH_M)
                    & (hand_depth_pts[:, 2] <= z_cand + 0.115)
                ]

            for u_jaw in cand_axes:
                proj = sl_pts[:, :2] @ u_jaw
                span = float(np.percentile(proj, 96) - np.percentile(proj, 4))
                if span > max_fit:
                    continue
                # Swept-volume collision check: upper geometry must fit inside open Panda fingers on descent
                above_proj = above_pts[:, :2] @ u_jaw
                above_span = float(np.percentile(above_proj, 96) - np.percentile(above_proj, 4))
                if above_span > max_aperture_m:
                    continue
                yaw = math.atan2(-float(u_jaw[0]), float(u_jaw[1]))
                while yaw > math.pi * 0.5:
                    yaw -= math.pi
                while yaw < -math.pi * 0.5:
                    yaw += math.pi

                # Dual-surface camera-lateral visibility physics: opposing surfaces along u_perp
                # are both directly observed, while back surfaces along u_ray are self-occluded.
                vis_align = abs(float(np.dot(u_jaw, u_perp))) if has_cam else 1.0
                if conv_xy is not None:
                    use_xy = conv_xy
                elif (not is_cap_slice) and has_cam and vis_align < 0.45 and top_pts.shape[0] >= 12:
                    use_xy = np.array([cx_r, cy_r], dtype=np.float64)
                else:
                    use_xy = sl_xy

                u_orth = np.array([-u_jaw[1], u_jaw[0]], dtype=np.float64)
                # Evaluate centered grasp + small along-object-length offsets (±10mm if object is
                # elongated along u_orth) so the wide Franka hand housing clears tall adjacent objects
                orth_proj = sl_pts[:, :2] @ u_orth
                orth_span = float(np.percentile(orth_proj, 96) - np.percentile(orth_proj, 4))
                shift_cands = [0.0]
                if orth_span >= 0.060 and hand_pts_z is not None and hand_pts_z.shape[0] >= 4:
                    shift_cands.extend([-0.012, 0.012])

                for s_orth in shift_cands:
                    cand_xy = use_xy + s_orth * u_orth
                    pt_c = np.array([float(cand_xy[0]), float(cand_xy[1]), max(z_safe, z_cand)], dtype=np.float64)
                    ik_ok, ik_err = self._ik_probe(pt_c, yaw, shoulder_pos=sh)
                    if not ik_ok:
                        continue

                    # 1) Pure-URDF swept vertical open-finger entry corridor check against fused RGB-D
                    corridor_hits = 0
                    scene_above_blocked = False
                    if corr_pts_z is not None and corr_pts_z.shape[0] >= 4:
                        rel_xy_c = corr_pts_z[:, :2] - pt_c[:2][None, :]
                        d_j = rel_xy_c @ u_jaw
                        d_o = rel_xy_c @ u_orth
                        in_pad_strip = np.abs(d_o) <= _FRANKA_FINGER_HALF_LEN_M
                        corridor_hits = int(
                            np.count_nonzero(
                                in_pad_strip
                                & (np.abs(d_j) >= 0.5 * max_aperture_m - 0.001)
                                & (np.abs(d_j) <= 0.054)
                            )
                        )
                        band_j = d_j[in_pad_strip & (np.abs(d_j) <= 0.065)]
                        if band_j.size >= 8:
                            band_span = float(np.percentile(band_j, 97) - np.percentile(band_j, 3))
                            if band_span > max_aperture_m:
                                scene_above_blocked = True

                    # 2) Pure-URDF Franka Panda hand chassis swept clearance (+44mm..+115mm above TCP;
                    #    206mm wide along u_jaw x 64mm thick along u_orth) against surrounding scene depth
                    hand_hits = 0
                    if hand_pts_z is not None and hand_pts_z.shape[0] >= 4:
                        rel_xy_h = hand_pts_z[:, :2] - pt_c[:2][None, :]
                        hj = np.abs(rel_xy_h @ u_jaw)
                        ho = np.abs(rel_xy_h @ u_orth)
                        hand_hits = int(np.count_nonzero((hj <= 0.108) & (ho <= 0.034)))

                    # Saturated aperture margin + dual-surface lateral visibility + CoM torque + IK.
                    # Prefer sturdy collision-free body grasps over protruding narrow top caps/knobs
                    # when a body slice is unobstructed; fall back to cap slice when body is blocked.
                    aperture_margin = min(0.015, max_fit - max(span, 0.85 * above_span))
                    score = (
                        aperture_margin
                        + 0.055 * vis_align
                        - 0.25 * abs(pt_c[2] - z_com)
                        - 0.40 * abs(s_orth)
                        - (0.035 if is_cap_slice else 0.0)
                        - 0.5 * ik_err
                    )
                    if corridor_hits < 4 and hand_hits < 4 and not scene_above_blocked:
                        if score > best_score:
                            best_score = score
                            best_pt = pt_c
                            best_yaw = yaw
                    else:
                        pen_score = (
                            score
                            - 0.008 * min(corridor_hits, 25)
                            - 0.012 * min(hand_hits, 25)
                            - (0.15 if scene_above_blocked else 0.0)
                        )
                        if pen_score > fb_score:
                            fb_score = pen_score
                            fb_pt = pt_c
                            fb_yaw = yaw

        if best_pt is None:
            if fb_pt is not None:
                item["whole_grasp_feasible"] = False
                item["edge_grasp_feasible"] = False
                item["grasp_feasible"] = False
                item["grasp_type"] = "collision_blocked"
                return
            item["whole_grasp_feasible"] = False
            item["edge_grasp_feasible"] = False
            item["grasp_feasible"] = False
            return
        if False:
            item["whole_grasp_feasible"] = False
            item["edge_grasp_feasible"] = False
            item["grasp_feasible"] = False
            return

        app_z_ceil_b = (
            float(workcell_z_max)
            if workcell_z_max is not None
            else float(sh[2] + 0.85)
        )
        # #793 (a): Measure true overhead ceiling & approach clearance above z_eff_top = max(z_top, z_overhead)
        # so an object's own unsegmented bottle neck/spout/cap is never misclassified as an external ceiling!
        z_eff_top = max(z_top, z_overhead)
        obs_ceil_b = app_z_ceil_b
        if scene_depth_pts is not None and scene_depth_pts.shape[0] > 0:
            _oh_b = (
                (np.hypot(scene_depth_pts[:, 0] - best_pt[0], scene_depth_pts[:, 1] - best_pt[1]) <= 0.060)
                & (scene_depth_pts[:, 2] > z_eff_top + 0.025)
            )
            if int(np.count_nonzero(_oh_b)) >= 4:
                obs_ceil_b = min(obs_ceil_b, float(np.percentile(scene_depth_pts[_oh_b, 2], 5)) - 0.025)
        app_ok_b = False
        app_clr_b = 0.10
        for _cand_clr in (0.10, 0.06, 0.03):
            _app_z = min(obs_ceil_b, z_eff_top + _cand_clr)
            if _app_z < best_pt[2] + 0.020:
                continue
            _ok_b, _ = self._ik_probe(np.array([best_pt[0], best_pt[1], _app_z], dtype=np.float64), best_yaw, shoulder_pos=sh)
            if _ok_b:
                app_ok_b = True
                app_clr_b = max(0.02, float(_app_z - z_eff_top))
                break
        if not app_ok_b:
            item["whole_grasp_feasible"] = False
            item["edge_grasp_feasible"] = False
            item["grasp_feasible"] = False
            return
        item["whole_grasp_feasible"] = True
        item["edge_grasp_feasible"] = False
        item["grasp_feasible"] = True
        item["grasp_point"] = _round_vec(best_pt, 4)
        item["grasp_yaw"] = round(float(best_yaw), 4)
        item["rim_offset_xy"] = [0.0, 0.0]
        item["approach_clearance_m"] = round(float(app_clr_b), 4)

    # ------------------------------------------------------------------
    # Crisp SAM 3 Contours + SoM Numbered Overlay
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Pure RGB Mask Color Estimation & Zoomed Candidate Crop Sheet
    # ------------------------------------------------------------------
    @staticmethod
    def _estimate_mask_color(rgb: np.ndarray, mask: np.ndarray) -> str:
        """Estimate dominant visual color token purely from segmented RGB pixels (~0.2ms)."""
        px = rgb[mask]
        if px.shape[0] < 4:
            return "unknown"
        if px.shape[0] > 400:
            step = max(1, px.shape[0] // 400)
            px = px[::step]
        hsv = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        h = hsv[:, 0].astype(np.int32)  # 0..179
        s = hsv[:, 1].astype(np.int32)  # 0..255
        v = hsv[:, 2].astype(np.int32)  # 0..255
        n = float(len(h))

        is_black = v < 52
        is_white = (s < 42) & (v >= 175)
        is_gray = (s < 42) & (~is_black) & (~is_white)
        is_color = (~is_black) & (~is_white) & (~is_gray)

        frac_black = float(np.count_nonzero(is_black)) / n
        frac_white = float(np.count_nonzero(is_white)) / n
        frac_gray = float(np.count_nonzero(is_gray)) / n
        frac_color = float(np.count_nonzero(is_color)) / n

        if frac_black >= 0.55:
            return "black"
        if frac_white >= 0.62 and frac_color < 0.25:
            return "white"
        if (frac_gray + frac_black) >= 0.65 and frac_color < 0.25:
            return "dark_gray" if float(np.median(v)) < 110 else "gray"

        if np.count_nonzero(is_color) >= 4:
            hc = h[is_color]
            vc = v[is_color]
            sc = s[is_color]
            bins = {
                "red": int(np.count_nonzero(((hc <= 8) | (hc >= 170)) & (vc >= 70))),
                "dark_brown": int(np.count_nonzero((hc <= 22) & (vc < 95))),
                "orange": int(np.count_nonzero((hc > 8) & (hc <= 20) & (vc >= 95))),
                "yellow": int(np.count_nonzero((hc > 20) & (hc <= 36) & (vc >= 100))),
                "green": int(np.count_nonzero((hc > 36) & (hc <= 86))),
                "blue": int(np.count_nonzero((hc > 86) & (hc <= 136))),
                "purple": int(np.count_nonzero((hc > 136) & (hc < 170))),
            }
            dom_name, dom_cnt = max(bins.items(), key=lambda kv: kv[1])
            if dom_cnt > 0:
                if dom_name in ("orange", "yellow") and float(np.median(sc)) < 95 and float(np.median(vc)) < 165:
                    dom_name = "brown"
                if frac_white >= 0.22 and dom_name in ("red", "blue", "yellow", "green", "orange"):
                    return f"{dom_name}_white"
                return dom_name

        if frac_white >= 0.35:
            return "white"
        return "brown" if float(np.median(v)) < 120 else "beige"

    @staticmethod
    def _render_candidate_crops(
        rgb: np.ndarray,
        scene_3d: List[Dict[str, Any]],
        masks_meta: List[Dict[str, Any]],
        grid_size: int = 384,
    ) -> Optional[np.ndarray]:
        """Render a clean 384x384 zoomed SoM candidate crop grid (never suppressed by size)."""
        meta_by_id = {int(m["id"]): m for m in masks_meta}
        cands = [
            o for o in scene_3d
            if not o.get("is_articulated_part", False) and int(o["id"]) in meta_by_id
        ]
        if len(cands) < 2:
            return None
        # Prioritize graspable objects first while keeping non-graspable/large objects visible
        cands.sort(key=lambda o: (0 if o.get("grasp_feasible", False) else 1, int(o["id"])))
        cands = cands[:9]

        n = len(cands)
        if n <= 4:
            cols, rows = 2, 2
        elif n <= 6:
            cols, rows = 3, 2
        else:
            cols, rows = 3, 3

        tile_w = grid_size // cols
        tile_h = grid_size // rows
        canvas = np.full((grid_size, grid_size, 3), (18, 22, 30), dtype=np.uint8)
        img_h, img_w = int(rgb.shape[0]), int(rgb.shape[1])
        font = cv2.FONT_HERSHEY_SIMPLEX

        for idx, item in enumerate(cands):
            r = idx // cols
            c = idx % cols
            x0, y0 = c * tile_w, r * tile_h
            meta = meta_by_id[int(item["id"])]
            bx1, by1, bx2, by2 = [float(v) for v in meta["bbox_xyxy"]]
            bw = max(12.0, bx2 - bx1)
            bh = max(12.0, by2 - by1)
            side = max(bw, bh) * 1.38
            side = max(46.0, min(side, float(min(img_w, img_h))))
            cx = 0.5 * (bx1 + bx2)
            cy = 0.5 * (by1 + by2)

            cx1 = int(round(max(0.0, min(float(img_w) - side, cx - 0.5 * side))))
            cy1 = int(round(max(0.0, min(float(img_h) - side, cy - 0.5 * side))))
            cx2 = min(img_w, max(cx1 + 8, int(round(cx1 + side))))
            cy2 = min(img_h, max(cy1 + 8, int(round(cy1 + side))))

            crop = rgb[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            # Fit crop cleanly below compact 18px header bar while preserving aspect ratio
            hdr_h = 18
            avail_w = tile_w - 4
            avail_h = tile_h - hdr_h - 4
            ch, cw = int(crop.shape[0]), int(crop.shape[1])
            scale = min(avail_w / float(max(1, cw)), avail_h / float(max(1, ch)))
            nw = max(1, int(round(cw * scale)))
            nh = max(1, int(round(ch * scale)))
            interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            resized = cv2.resize(crop, (nw, nh), interpolation=interp)

            ox = x0 + (tile_w - nw) // 2
            oy = y0 + hdr_h + (avail_h - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = resized

            # Crisp tile border & header pill `#ID color`
            cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x0 + tile_w - 2, y0 + tile_h - 2), (55, 68, 88), 1)
            cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x0 + tile_w - 2, y0 + hdr_h), (28, 36, 48), -1)
            color_tag = str(item.get("color", ""))
            tag = f"#{int(item['id'])} {color_tag}" if color_tag else f"#{int(item['id'])}"
            cv2.putText(canvas, tag[:14], (x0 + 5, y0 + 13), font, 0.40, (250, 200, 75), 1, cv2.LINE_AA)

        return canvas

    def _render_som_and_contours(
        self,
        agentview_rgb: np.ndarray,
        scene_3d: List[Dict[str, Any]],
        masks_meta: List[Dict[str, Any]],
    ) -> np.ndarray:
        """Draw translucent SAM 3 segmentation contours + crisp SoM badges (<3ms)."""
        canvas = np.ascontiguousarray(agentview_rgb.copy(), dtype=np.uint8)
        if not scene_3d:
            return canvas

        h, w = int(canvas.shape[0]), int(canvas.shape[1])

        # 1. Draw crisp SAM 3 mask contours
        for m_info in masks_meta:
            mask_u8 = (m_info["mask"].astype(np.uint8)) * 255
            is_part = bool(m_info.get("is_articulated_part", m_info.get("is_fixture", False)))
            contour_col = (72, 180, 255) if is_part else (48, 240, 175)
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, contour_col, 1, cv2.LINE_AA)

        # 2. Project 3D anchors and draw non-overlapping SoM badges
        marker_pts = [
            item.get("handle_point") or item.get("knob_point") or item["center"]
            for item in scene_3d
        ]
        uvs, valids = self.env.project_3d_to_agentview(marker_pts)

        placed_badges: List[Tuple[int, int]] = []
        font = cv2.FONT_HERSHEY_SIMPLEX

        for item, uv, is_valid in zip(scene_3d, uvs, valids):
            if not bool(is_valid):
                continue
            obj_id = int(item["id"])
            is_part = bool(item.get("is_articulated_part", False))
            graspable = bool(item.get("grasp_feasible", False))
            cx_px = int(round(float(uv[0])))
            cy_px = int(round(float(uv[1])))

            if is_part:
                badge_bg, dot_col = (56, 128, 224), (120, 210, 255)
            elif graspable:
                badge_bg, dot_col = (245, 166, 35), (0, 255, 180)
            else:
                badge_bg, dot_col = (120, 160, 200), (140, 200, 240)

            cv2.circle(canvas, (cx_px, cy_px), 4, (15, 20, 30), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx_px, cy_px), 3, dot_col, -1, cv2.LINE_AA)

            gp = item.get("grasp_point")
            if gp is not None and graspable:
                off = item.get("rim_offset_xy") or [0.0, 0.0]
                if math.hypot(off[0], off[1]) > 0.015:
                    g_uv, g_val = self.env.project_3d_to_agentview(gp)
                    if bool(g_val[0]):
                        gx_px, gy_px = int(round(float(g_uv[0, 0]))), int(round(float(g_uv[0, 1])))
                        cv2.circle(canvas, (gx_px, gy_px), 3, (0, 235, 255), 1, cv2.LINE_AA)

            bx, by = cx_px, max(16, cy_px - 22)
            for _ in range(8):
                if not any(math.hypot(bx - px, by - py) < 24.0 for px, py in placed_badges):
                    break
                bx = min(w - 18, bx + 22)
                by = max(16, by - 10)
            bx = max(16, min(w - 16, bx))
            by = max(16, min(h - 16, by))
            placed_badges.append((bx, by))

            cv2.line(canvas, (cx_px, cy_px), (bx, by), (20, 25, 35), 2, cv2.LINE_AA)
            cv2.line(canvas, (cx_px, cy_px), (bx, by), badge_bg, 1, cv2.LINE_AA)

            radius = 11 if obj_id < 10 else 13
            cv2.circle(canvas, (bx, by), radius + 1, (15, 20, 30), -1, cv2.LINE_AA)
            cv2.circle(canvas, (bx, by), radius, badge_bg, -1, cv2.LINE_AA)

            label_txt = str(obj_id)
            scale = 0.48 if obj_id < 10 else 0.42
            (tw, th), _ = cv2.getTextSize(label_txt, font, scale, 2)
            cv2.putText(canvas, label_txt, (bx - tw // 2, by + th // 2), font, scale, (10, 14, 22), 2, cv2.LINE_AA)

        return canvas

    # ------------------------------------------------------------------
    # Main Entrypoint: Pure Visual RGB-D + SAM 3 Perception
    # ------------------------------------------------------------------
    def extract_3d_and_som(
        self,
        obs: Optional[Dict[str, Any]] = None,
        task_instruction: Optional[str] = None,
        concepts: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, bytes]]:
        """Run SAM 3 + Pure RGB-D Point Cloud Geometry + SoM rendering (ZERO simulator oracle)."""
        cur_obs = obs if obs is not None else self.env.get_observation(render_depth=True)
        self._last_obs = cur_obs

        av_rgb = cur_obs["agentview_rgb"]
        av_depth = cur_obs["agentview_depth"]
        wr_rgb = cur_obs["wrist_rgb"]
        cam_av = cur_obs["cameras"]["third_person"]
        cam_pos_f = np.asarray(cam_av["T_frame_cam"], dtype=np.float64)[:3, 3]
        support_plane_z, z_safe_cal = _calibrated_support_bounds(cur_obs, self.env)
        shoulder_pos = np.asarray(
            cur_obs.get("shoulder_pos_frame") or getattr(self.env, "shoulder_pos_frame", _SHOULDER_POS),
            dtype=np.float64,
        )[:3]
        max_aperture_m, max_reach_m, min_base_radius_m = _resolve_robot_kinematics(cur_obs, self.env)
        robot_links = _extract_robot_links(cur_obs)

        query_concepts = self._resolve_concepts(task_instruction=task_instruction, concepts=concepts)
        raw_dets, vision_ms = self._call_vision_server(av_rgb, query_concepts)

        # Domain-agnostic 2nd-pass universal foreground discovery whenever any requested concept
        # yields 0 detections above threshold (or <2 total non-part detections), recovering missed
        # fine-grained packaging/containers without any benchmark-specific dictionaries.
        det_labels_norm = {_normalize_visual_label(d.get("label", "")) for d in raw_dets if float(d.get("score", 0.0)) >= self.score_threshold}
        non_part_queries = [
            _normalize_visual_label(c)
            for c in query_concepts
            if not any(w in c.lower() for w in _ARTICULATED_PART_WORDS)
        ]
        missing_concept = any(q not in det_labels_norm for q in non_part_queries)
        if missing_concept or len(raw_dets) < 2:
            fg_concepts = [c for c in _UNIVERSAL_FOREGROUND_CONCEPTS if _normalize_visual_label(c) not in det_labels_norm]
            if fg_concepts:
                fg_dets, fg_ms = self._call_vision_server(av_rgb, fg_concepts)
                vision_ms += fg_ms
                for fd in fg_dets:
                    fd["_generic_fallback"] = True
                raw_dets = list(raw_dets) + fg_dets

        self._last_vision_ms = vision_ms

        deduped = self._deduplicate_masks(raw_dets, (int(av_rgb.shape[0]), int(av_rgb.shape[1])))
        pts_map = self._unproject_depth_image(av_depth, cam_av)

        # Calibrated multi-view RGB-D fusion (agentview + optional eye-in-hand wrist RGB-D)
        # masked strictly by robot URDF FK links & support plane (100% real dual-camera hardware).
        wb = cur_obs.get("workspace_bounds") if isinstance(cur_obs.get("workspace_bounds"), Mapping) else {}
        wb_x = wb.get("x")
        wb_y = wb.get("y")
        workcell_z_max = float(wb["z_max"]) if (wb.get("z_max") is not None) else float(shoulder_pos[2] + 0.90)
        # #793 (c): Optional calibrated lower-Z recess bound (e.g. sink basins / lower drawers / stove knobs).
        # Remains None on flat tabletops (zero change to fixed-tabletop arms).
        _raw_wz_min = wb.get("workspace_z_min")
        if _raw_wz_min is None:
            _raw_wz_min = cur_obs.get("workspace_z_min")
        if _raw_wz_min is None:
            try:
                _raw_wz_min = getattr(self.env, "workspace_z_min", None)
            except (AttributeError, PermissionError, RuntimeError):
                _raw_wz_min = None
        workspace_z_min: Optional[float] = None
        if _raw_wz_min is not None:
            try:
                _wzf = float(_raw_wz_min)
                if math.isfinite(_wzf):
                    workspace_z_min = _wzf
            except (TypeError, ValueError):
                pass
        z_pts_floor: Optional[float] = None
        if support_plane_z is not None:
            z_pts_floor = (
                min(support_plane_z - 0.015, workspace_z_min)
                if workspace_z_min is not None
                else (support_plane_z - 0.015)
            )
        elif workspace_z_min is not None:
            z_pts_floor = workspace_z_min

        def _filter_workcell_pts(raw_pts: np.ndarray) -> np.ndarray:
            if raw_pts.size == 0:
                return np.empty((0, 3), dtype=np.float64)
            sh_d = np.linalg.norm(raw_pts - shoulder_pos[None, :], axis=1)
            xy_r = np.hypot(raw_pts[:, 0] - shoulder_pos[0], raw_pts[:, 1] - shoulder_pos[1])
            m = (
                np.all(np.isfinite(raw_pts), axis=1)
                & (xy_r >= min_base_radius_m)
                & (sh_d <= max_reach_m)
            )
            if z_pts_floor is not None:
                m &= raw_pts[:, 2] >= z_pts_floor
            if wb_x is not None and len(wb_x) >= 2:
                m &= (raw_pts[:, 0] >= float(wb_x[0])) & (raw_pts[:, 0] <= float(wb_x[1]))
            if wb_y is not None and len(wb_y) >= 2:
                m &= (raw_pts[:, 1] >= float(wb_y[0])) & (raw_pts[:, 1] <= float(wb_y[1]))
            return raw_pts[m]

        av_sub = _filter_workcell_pts(pts_map[::2, ::2].reshape(-1, 3))
        wr_sub = np.empty((0, 3), dtype=np.float64)
        wr_depth = cur_obs.get("wrist_depth")
        cam_wr = (cur_obs.get("cameras") or {}).get("wrist") if isinstance(cur_obs.get("cameras"), Mapping) else None
        if wr_depth is not None and cam_wr is not None:
            wr_map = self._unproject_depth_image(wr_depth, cam_wr)
            wr_raw = _filter_workcell_pts(wr_map[::2, ::2].reshape(-1, 3))
            if wr_raw.shape[0] > 0:
                if robot_links is not None:
                    # Mask robot arm/gripper points via URDF FK link spheres
                    d_links = np.min(
                        np.linalg.norm(wr_raw[:, None, :] - robot_links[None, :, :], axis=2),
                        axis=1,
                    )
                    wr_sub = wr_raw[d_links >= _ROBOT_LINK_CLEARANCE_M]
                else:
                    wr_sub = wr_raw
        if av_sub.shape[0] > 0 and robot_links is not None:
            d_av_links = np.min(
                np.linalg.norm(av_sub[:, None, :] - robot_links[None, :, :], axis=2),
                axis=1,
            )
            av_sub = av_sub[d_av_links >= _ROBOT_LINK_CLEARANCE_M]
        scene_depth_pts = (
            np.vstack([av_sub, wr_sub])
            if (av_sub.shape[0] > 0 and wr_sub.shape[0] > 0)
            else (av_sub if av_sub.shape[0] > 0 else wr_sub)
        )

        items: List[Dict[str, Any]] = []
        erode_k = np.ones((3, 3), dtype=np.uint8)

        for det in deduped:
            mask = det["mask"]
            if det["area"] > 120:
                eroded = cv2.erode(mask.astype(np.uint8), erode_k, iterations=1) > 0
                use_mask = eroded if int(np.count_nonzero(eroded)) >= 15 else mask
            else:
                use_mask = mask

            pts = _filter_workcell_pts(pts_map[use_mask])
            if pts.shape[0] < 10:
                continue

            q_lo = np.percentile(pts, 5, axis=0)
            q_hi = np.percentile(pts, 95, axis=0)
            inlier = np.all((pts >= q_lo - 0.01) & (pts <= q_hi + 0.01), axis=1)
            pts_c = pts[inlier] if int(np.count_nonzero(inlier)) >= 8 else pts

            mn = np.percentile(pts_c, 3, axis=0)
            mx = np.percentile(pts_c, 98, axis=0)
            # Fuse calibrated overhead wrist RGB-D points inside the object's 3D footprint when available
            _recessed_pre = bool(
                workspace_z_min is not None
                and support_plane_z is not None
                and float(mn[2]) < support_plane_z - 0.010
            )
            if wr_sub.shape[0] > 0:
                _wr_z_lo = (
                    float(mn[2])
                    if (_recessed_pre or support_plane_z is None)
                    else max(support_plane_z + 0.008, float(mn[2]))
                )
                wr_in = wr_sub[
                    (wr_sub[:, 0] >= mn[0] - 0.012)
                    & (wr_sub[:, 0] <= mx[0] + 0.012)
                    & (wr_sub[:, 1] >= mn[1] - 0.012)
                    & (wr_sub[:, 1] <= mx[1] + 0.012)
                    & (wr_sub[:, 2] >= _wr_z_lo)
                    & (wr_sub[:, 2] <= mx[2] + 0.030)
                ]
                if wr_in.shape[0] >= 12:
                    if wr_in.shape[0] > 300:
                        step = max(1, wr_in.shape[0] // 300)
                        wr_in = wr_in[::step]
                    pts_c = np.vstack([pts_c, wr_in])
                    mn = np.percentile(pts_c, 3, axis=0)
                    mx = np.percentile(pts_c, 98, axis=0)

            ctr = 0.5 * (mn + mx)
            sz = np.maximum(mx - mn, 0.008)
            z_top = float(mx[2])
            _recessed_item = bool(
                workspace_z_min is not None
                and support_plane_z is not None
                and float(mn[2]) < support_plane_z - 0.010
            )
            if _recessed_item:
                z_min = float(max(workspace_z_min, mn[2]))
            else:
                z_min = float(max(support_plane_z, mn[2])) if support_plane_z is not None else float(mn[2])

            # #894 B5: Reject low-confidence floor noise via calibrated support plane & confidence score
            # (no camera-distance-dependent image-area fraction veto!).
            if support_plane_z is not None and z_top < support_plane_z + 0.004:
                _surface_z_lo = (
                    min(support_plane_z - 0.010, workspace_z_min)
                    if workspace_z_min is not None
                    else (support_plane_z - 0.010)
                )
                _is_surface_target = (
                    float(det.get("score", 0.0)) >= 0.45
                    and z_top >= _surface_z_lo
                )
                if not _is_surface_target:
                    continue
            if robot_links is not None and float(np.min(np.linalg.norm(robot_links - ctr[None, :], axis=1))) < _ROBOT_LINK_CLEARANCE_M:
                continue

            obb_w, obb_l, obb_yaw = self._pca_obb_2d(pts_c[:, :2])
            lbl = det["label"]
            is_part = any(w in lbl for w in _ARTICULATED_PART_WORDS)
            # Reject spurious floor-level (when calibrated) or kinematically unreachable articulated-part detections
            if is_part:
                _part_z_floor = (
                    min(z_safe_cal, workspace_z_min)
                    if (z_safe_cal is not None and workspace_z_min is not None)
                    else z_safe_cal
                )
                below_floor = _part_z_floor is not None and float(ctr[2]) < _part_z_floor
                if below_floor or float(np.linalg.norm(ctr - shoulder_pos)) > max_reach_m:
                    continue
            color_hint = self._estimate_mask_color(av_rgb, use_mask)

            _item_support_z: Optional[float] = support_plane_z
            _item_z_safe: Optional[float] = z_safe_cal
            _item_support_cal: bool = bool(support_plane_z is not None and z_safe_cal is not None)
            if _recessed_item:
                # #825 B4: Estimate recessed local support strictly from independent non-mask surrounding RGB-D
                # points (small XY annulus outside object footprint) 鈥?NEVER fabricate support from z_min - 0.005!
                _ann_z: Optional[float] = None
                if scene_depth_pts.shape[0] > 0:
                    _out_xy = (
                        (scene_depth_pts[:, 0] < mn[0] - 0.008)
                        | (scene_depth_pts[:, 0] > mx[0] + 0.008)
                        | (scene_depth_pts[:, 1] < mn[1] - 0.008)
                        | (scene_depth_pts[:, 1] > mx[1] + 0.008)
                    )
                    _d_ann = np.hypot(scene_depth_pts[:, 0] - ctr[0], scene_depth_pts[:, 1] - ctr[1])
                    _r_max = max(0.10, 0.5 * float(max(sz[0], sz[1])) + 0.07)
                    _surr = scene_depth_pts[
                        _out_xy
                        & (_d_ann <= _r_max)
                        & (scene_depth_pts[:, 2] >= workspace_z_min)
                        & (scene_depth_pts[:, 2] <= float(mn[2]) + 0.020)
                    ]
                    if _surr.shape[0] >= 12:
                        _ann_z = float(np.percentile(_surr[:, 2], 25))
                if _ann_z is not None:
                    _item_support_z = _ann_z
                    _item_z_safe = max(workspace_z_min, _ann_z + 0.008)
                    _item_support_cal = True
                else:
                    _item_support_z = None
                    _item_z_safe = None
                    _item_support_cal = False
            item: Dict[str, Any] = {
                "label": lbl,
                "color": color_hint,
                "score": round(det["score"], 3),
                "center": _round_vec(ctr, 4),
                "bbox_size": _round_vec(sz, 4),
                "z_top": round(z_top, 4),
                "obb_width": round(obb_w, 4),
                "obb_yaw": round(obb_yaw, 4),
                "attachment": "unknown",
                "is_articulated_part": bool(is_part),
                "is_fixture": False,
                "support_calibrated": _item_support_cal,
                "source": "visual_rgbd_sam3",
                "_center": ctr,
                "_bbox_size": sz,
                "_aabb_min": mn,
                "_aabb_max": mx,
                "_z_min": z_min,
                "_support_plane_z": _item_support_z,
                "_z_table_safe": _item_z_safe,
                "_obb_width": obb_w,
                "_obb_length": obb_l,
                "_obb_yaw": obb_yaw,
                "_pts": pts_c,
                "_mask": mask,
                "_bbox_xyxy": det["bbox_xyxy"],
            }

            _part_z_clamp = _item_z_safe if _item_z_safe is not None else (workspace_z_min if _recessed_item else None)
            if _part_z_clamp is not None:
                if "handle" in lbl:
                    surf_n, handle_rpy, n_conf = self._estimate_handle_pull_axis(
                        ctr, mask, pts_map, cam_pos_f, support_plane_z=_item_support_z
                    )
                    hp_z = max(_part_z_clamp + 0.006, ctr[2])
                    item["handle_point"] = _round_vec([ctr[0], ctr[1], hp_z], 4)
                    item["normal_confidence"] = n_conf
                    item["motion_axis_verified"] = False
                    if surf_n is not None and handle_rpy is not None:
                        item["surface_normal"] = _round_vec(surf_n, 4)
                        item["approach_rpy"] = handle_rpy
                        item["handle_rpy"] = handle_rpy
                        # Un-projected 3D outward/inward surface normal approach hypothesis (unverified motion axis)
                        item["pull_axis"] = _round_vec(surf_n, 4)
                        item["push_axis"] = _round_vec(-surf_n, 4)
                elif any(w in lbl for w in ("knob", "switch", "dial", "button", "lever")):
                    cp_z = max(_part_z_clamp + 0.008, ctr[2])
                    ctrl_pt = _round_vec([ctr[0], ctr[1], cp_z], 4)
                    item["control_point"] = ctrl_pt
                    item["knob_point"] = ctrl_pt
                    item["control_affordance"] = "rotary_or_press"

            items.append(item)

        # Synthesize pure point-cloud grasps with cross-object point-cloud clearance + Franka URDF IK
        for idx, item in enumerate(items):
            self._synthesize_grasp_from_pointcloud(
                item,
                idx,
                items,
                cam_pos_f=cam_pos_f,
                shoulder_pos=shoulder_pos,
                scene_depth_pts=scene_depth_pts,
                workcell_z_max=workcell_z_max,
                max_aperture_m=max_aperture_m,
                max_reach_m=max_reach_m,
                min_base_radius_m=min_base_radius_m,
            )

        # Deterministic spatial ordering: graspable objects first, then non-graspable bodies, then parts
        items.sort(
            key=lambda e: (
                0 if e.get("grasp_feasible", False) else (2 if e.get("is_articulated_part", False) else 1),
                round(float(e["_center"][0]), 2),
                round(float(e["_center"][1]), 2),
                e["label"],
            )
        )

        scene_3d: List[Dict[str, Any]] = []
        masks_meta: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            obj_id = idx + 1
            masks_meta.append(
                {
                    "id": obj_id,
                    "label": item["label"],
                    "score": item["score"],
                    "bbox_xyxy": item["_bbox_xyxy"],
                    "mask": item["_mask"],
                    "is_articulated_part": item["is_articulated_part"],
                    "is_fixture": item["is_fixture"],
                    "grasp_feasible": bool(item.get("grasp_feasible", False)),
                }
            )
            clean_entry = {k: v for k, v in item.items() if not k.startswith("_")}
            clean_entry = {"id": obj_id, **clean_entry}
            scene_3d.append(clean_entry)

        self._last_scene_3d = scene_3d
        self._last_masks = masks_meta

        som_rgb = self._render_som_and_contours(av_rgb, scene_3d, masks_meta)
        annotated_imgs: Dict[str, bytes] = {
            "third_person": _encode_jpeg_rgb(som_rgb, quality=self.jpeg_quality),
        }
        if wr_rgb is not None:
            annotated_imgs["wrist"] = _encode_jpeg_rgb(wr_rgb, quality=self.jpeg_quality)
        crop_rgb = self._render_candidate_crops(av_rgb, scene_3d, masks_meta, grid_size=512)
        if crop_rgb is not None:
            annotated_imgs["candidate_crops"] = _encode_jpeg_rgb(crop_rgb, quality=90)
        return scene_3d, annotated_imgs

    # ------------------------------------------------------------------
    # Skydive Streaming Mid-Flight Visual Target Tracker (~200ms via GPU SAM 3)
    # ------------------------------------------------------------------
    def track_target_midflight(
        self,
        obs: Optional[Dict[str, Any]],
        concept: str,
        prev_center: Sequence[float],
        max_jump_m: float = 0.40,
    ) -> Dict[str, Any]:
        """Track a single target object mid-flight using calibrated RGB-D + 1-concept GPU SAM 3.

        Designed for real-time C^2 OTG hot-swap (`SharedControlState.target_tcp` override) when
        a target object moves or is displaced while the robot arm is flying in mid-air.
        Returns updated 3D center, grasp_point, grasp_yaw, rim_offset_xy, delta_xyz, and shift_m.
        """
        import time as _time

        t0 = _time.perf_counter()
        cur_obs = obs if obs is not None else self.env.get_observation(render_depth=True, render_wrist=False)
        av_rgb = cur_obs["agentview_rgb"]
        av_depth = cur_obs["agentview_depth"]
        cam_av = cur_obs["cameras"]["third_person"]
        cam_pos_f = np.asarray(cam_av["T_frame_cam"], dtype=np.float64)[:3, 3]
        support_plane_z, z_safe_cal = _calibrated_support_bounds(cur_obs, self.env)
        shoulder_pos = np.asarray(
            cur_obs.get("shoulder_pos_frame") or getattr(self.env, "shoulder_pos_frame", _SHOULDER_POS),
            dtype=np.float64,
        )[:3]
        robot_links = _extract_robot_links(cur_obs)
        prev_c = np.asarray(prev_center, dtype=np.float64)[:3]

        query = str(concept or "object").replace("_", " ").strip()
        raw_dets, vision_ms = self._call_vision_server(av_rgb, [query])
        self._last_vision_ms = vision_ms

        h, w = int(av_rgb.shape[0]), int(av_rgb.shape[1])
        deduped = self._deduplicate_masks(raw_dets, (h, w))
        pts_map = self._unproject_depth_image(av_depth, cam_av)
        erode_k = np.ones((3, 3), dtype=np.uint8)

        wb = cur_obs.get("workspace_bounds") if isinstance(cur_obs.get("workspace_bounds"), Mapping) else {}
        wb_x = wb.get("x")
        wb_y = wb.get("y")
        workcell_z_max = float(wb["z_max"]) if (wb.get("z_max") is not None) else float(shoulder_pos[2] + 0.90)
        _q_max_ap, _q_max_reach, _q_min_base_r = _resolve_robot_kinematics(cur_obs, self.env)

        candidates: List[Dict[str, Any]] = []
        for det in deduped:
            mask = det["mask"]
            if det["area"] > 120:
                eroded = cv2.erode(mask.astype(np.uint8), erode_k, iterations=1) > 0
                use_mask = eroded if int(np.count_nonzero(eroded)) >= 15 else mask
            else:
                use_mask = mask
            pts = pts_map[use_mask]
            sh_dist = np.linalg.norm(pts - shoulder_pos[None, :], axis=1)
            xy_rad = np.hypot(pts[:, 0] - shoulder_pos[0], pts[:, 1] - shoulder_pos[1])
            valid = (
                np.all(np.isfinite(pts), axis=1)
                & (xy_rad >= _q_min_base_r)
                & (sh_dist <= _q_max_reach)
            )
            if support_plane_z is not None:
                valid &= pts[:, 2] >= support_plane_z - 0.015
            if wb_x is not None and len(wb_x) >= 2:
                valid &= (pts[:, 0] >= float(wb_x[0])) & (pts[:, 0] <= float(wb_x[1]))
            if wb_y is not None and len(wb_y) >= 2:
                valid &= (pts[:, 1] >= float(wb_y[0])) & (pts[:, 1] <= float(wb_y[1]))
            pts = pts[valid]
            if pts.shape[0] < 10:
                continue
            q_lo = np.percentile(pts, 5, axis=0)
            q_hi = np.percentile(pts, 95, axis=0)
            inlier = np.all((pts >= q_lo - 0.01) & (pts <= q_hi + 0.01), axis=1)
            pts_c = pts[inlier] if int(np.count_nonzero(inlier)) >= 8 else pts
            mn = np.percentile(pts_c, 3, axis=0)
            mx = np.percentile(pts_c, 98, axis=0)
            ctr = 0.5 * (mn + mx)
            sz = np.maximum(mx - mn, 0.008)
            z_top = float(mx[2])
            if support_plane_z is not None and z_top < support_plane_z + 0.004:
                if not (
                    float(det.get("score", 0.0)) >= 0.45
                    and z_top >= support_plane_z - 0.010
                ):
                    continue
            # Exclude robot arm/gripper via pure URDF FK link positions
            if robot_links is not None and float(np.min(np.linalg.norm(robot_links - ctr[None, :], axis=1))) < _ROBOT_LINK_CLEARANCE_M:
                continue
            dist_prev = float(np.linalg.norm(ctr[:2] - prev_c[:2]))
            if dist_prev > float(max_jump_m):
                continue
            obb_w, obb_l, obb_yaw = self._pca_obb_2d(pts_c[:, :2])
            cand: Dict[str, Any] = {
                "label": det["label"],
                "score": round(float(det["score"]), 3),
                "center": _round_vec(ctr, 4),
                "bbox_size": _round_vec(sz, 4),
                "z_top": round(z_top, 4),
                "obb_width": round(obb_w, 4),
                "obb_yaw": round(obb_yaw, 4),
                "is_fixture": False,
                "is_articulated_part": False,
                "_center": ctr,
                "_bbox_size": sz,
                "_aabb_min": mn,
                "_aabb_max": mx,
                "_z_min": float(max(support_plane_z, mn[2])) if support_plane_z is not None else float(mn[2]),
                "_support_plane_z": support_plane_z,
                "_z_table_safe": z_safe_cal,
                "_obb_width": obb_w,
                "_obb_length": obb_l,
                "_obb_yaw": obb_yaw,
                "_pts": pts_c,
                "_mask": mask,
                "_bbox_xyxy": det["bbox_xyxy"],
                "_dist_prev": dist_prev,
            }
            candidates.append(cand)

        total_ms = ( _time.perf_counter() - t0 ) * 1000.0
        if not candidates:
            return {
                "found": False,
                "concept": query,
                "vision_ms": round(vision_ms, 1),
                "latency_ms": round(total_ms, 1),
            }

        # Associate with the closest high-confidence semantic match to previous tracked position
        # (prevents weak background distractors from stealing tracking under low detection thresholds)
        max_sc = max(c["score"] for c in candidates)
        pool = [i for i, c in enumerate(candidates) if c["score"] >= max(0.32, 0.55 * max_sc)]
        if not pool:
            pool = list(range(len(candidates)))
        if support_plane_z is None or z_safe_cal is None:
            return {
                "found": False,
                "reason": "support_uncalibrated",
                "concept": query,
                "vision_ms": round(vision_ms, 1),
                "latency_ms": round(total_ms, 1),
            }
        best_idx = min(pool, key=lambda i: candidates[i]["_dist_prev"] - 0.15 * candidates[i]["score"])
        self._synthesize_grasp_from_pointcloud(
            candidates[best_idx], best_idx, candidates, cam_pos_f=cam_pos_f, shoulder_pos=shoulder_pos
        )
        best = candidates[best_idx]
        delta_xyz = best["_center"] - prev_c
        return {
            "found": True,
            "concept": query,
            "label": best["label"],
            "score": best["score"],
            "center": best["center"],
            "z_top": best["z_top"],
            "grasp_point": best.get("grasp_point"),
            "grasp_yaw": best.get("grasp_yaw"),
            "rim_offset_xy": best.get("rim_offset_xy", [0.0, 0.0]),
            "approach_clearance_m": best.get("approach_clearance_m"),
            "delta_xyz": _round_vec(delta_xyz, 4),
            "shift_m": round(float(np.linalg.norm(delta_xyz[:2])), 4),
            "bbox_xyxy": best["_bbox_xyxy"],
            "mask": best["_mask"],
            "vision_ms": round(vision_ms, 1),
            "latency_ms": round(total_ms, 1),
        }

    # ------------------------------------------------------------------
    # Skydive v5.0 Medium-Clock (5-20Hz) Local 160x160 ROI Anchor Tracker
    # ------------------------------------------------------------------
    def _decode_roi_mask(
        self, data: Mapping[str, Any], roi_h: int, roi_w: int
    ) -> Optional[np.ndarray]:
        """Decode `/segment_roi` mask payload (`mask_zlib`, `mask_b64`, or `rle`) defensively."""
        import zlib

        if data.get("mask_zlib"):
            try:
                raw = zlib.decompress(base64.b64decode(data["mask_zlib"]))
                if len(raw) == roi_h * roi_w:
                    return np.frombuffer(raw, dtype=np.uint8).reshape((roi_h, roi_w)) > 0
                arr = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: roi_h * roi_w]
                if arr.size == roi_h * roi_w:
                    return arr.reshape((roi_h, roi_w)) > 0
            except Exception:
                pass
        if data.get("mask_b64"):
            try:
                raw = base64.b64decode(data["mask_b64"])
                img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    if img.shape != (roi_h, roi_w):
                        img = cv2.resize(img, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
                    return img > 127
            except Exception:
                pass
        if isinstance(data.get("rle"), dict):
            return self._decode_detection_mask({"rle": data["rle"]}, (roi_h, roi_w))
        return None

    def _call_segment_roi(
        self,
        roi_rgb: np.ndarray,
        concept: str,
        *,
        vision_server_url: Optional[str] = None,
        score_threshold: float = 0.18,
        timeout_s: float = 1.2,
    ) -> Optional[Dict[str, Any]]:
        """POST 160x160 local ROI JPEG crop to fast GPU `/segment_roi` endpoint (15-40ms)."""
        url = (vision_server_url or self.vision_server_url).rstrip("/") + "/segment_roi"
        payload = json.dumps(
            {
                "image_b64": base64.b64encode(_encode_jpeg_rgb(roi_rgb, quality=80)).decode("ascii"),
                "concept": str(concept or "object").replace("_", " ").strip(),
                "score_threshold": float(score_threshold),
                "mask_threshold": float(self.mask_threshold),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def track_anchor_roi(
        self,
        obs: Optional[Mapping[str, Any]],
        anchor: Any,
        *,
        vision_server_url: Optional[str] = None,
        roi_size: int = 160,
        use_sam3_roi: bool = True,
        score_threshold: float = 0.18,
        max_jump_m: float = 0.35,
    ) -> Dict[str, Any]:
        """Track a 3D `AnchorBinding` at 5-20Hz via 160x160 local ROI (pure RGB-D + `/segment_roi`).

        Projects `anchor_xyz` into `agentview`, crops a 160x160 ROI, and tracks either via
        fast GPU `/segment_roi` SAM-3 refresh (15-40ms) or pure-RGB-D depth-patch centroid
        (~3-8ms CPU, also automatic fallback if `/segment_roi` is absent). ZERO sim oracle!
        """
        import time as _time

        t0 = _time.perf_counter()
        cur_obs = obs if obs is not None else self.env.get_observation(render_depth=True, render_wrist=False)
        av_rgb = cur_obs.get("agentview_rgb")
        av_depth = cur_obs.get("agentview_depth")
        cams = cur_obs.get("cameras") or {}
        cam_av = cams.get("third_person")
        if av_rgb is None or av_depth is None or cam_av is None:
            return {"found": False, "method": "none", "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2)}

        if isinstance(anchor, Mapping):
            anchor_xyz = np.asarray(anchor.get("anchor_xyz") or anchor.get("center"), dtype=np.float64)[:3]
            concept = str(anchor.get("concept") or anchor.get("label") or "object")
            bbox_sz = np.asarray(anchor.get("bbox_size") or [0.06, 0.06, 0.06], dtype=np.float64)[:3]
            z_top_prev = float(anchor.get("z_top", anchor_xyz[2] + 0.5 * bbox_sz[2]))
            local_off = np.asarray(anchor.get("local_offset_xyz") or [0.0, 0.0, 0.0], dtype=np.float64)[:3]
            local_rpy = tuple(float(x) for x in (anchor.get("local_rpy") or (math.pi, 0.0, 0.0))[:3])
        else:
            anchor_xyz = np.asarray(anchor.anchor_xyz, dtype=np.float64)[:3]
            concept = str(getattr(anchor, "concept", "object"))
            bbox_sz = np.asarray(getattr(anchor, "bbox_size", (0.06, 0.06, 0.06)), dtype=np.float64)[:3]
            z_top_prev = float(getattr(anchor, "z_top", anchor_xyz[2] + 0.5 * bbox_sz[2]))
            local_off = np.asarray(getattr(anchor, "local_offset_xyz", (0.0, 0.0, 0.0)), dtype=np.float64)[:3]
            local_rpy = tuple(float(x) for x in getattr(anchor, "local_rpy", (math.pi, 0.0, 0.0))[:3])

        K = np.asarray(cam_av["K"], dtype=np.float64)
        T_fc = np.asarray(cam_av["T_frame_cam"], dtype=np.float64)
        T_cf = np.linalg.inv(T_fc)
        p_cam = T_cf[:3, :3] @ anchor_xyz + T_cf[:3, 3]
        h, w = int(av_rgb.shape[0]), int(av_rgb.shape[1])
        if float(p_cam[2]) <= 0.05:
            return {"found": False, "method": "none", "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2)}

        u0 = float(K[0, 0] * (p_cam[0] / p_cam[2]) + K[0, 2])
        v0 = float(K[1, 1] * (p_cam[1] / p_cam[2]) + K[1, 2])
        half = max(32, int(roi_size) // 2)
        x0 = max(0, min(w - 2 * half, int(round(u0)) - half))
        y0 = max(0, min(h - 2 * half, int(round(v0)) - half))
        x1 = min(w, x0 + 2 * half)
        y1 = min(h, y0 + 2 * half)
        roi_h, roi_w = y1 - y0, x1 - x0
        if roi_h < 16 or roi_w < 16:
            return {"found": False, "method": "none", "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2)}

        roi_rgb = av_rgb[y0:y1, x0:x1]
        roi_depth = av_depth[y0:y1, x0:x1].astype(np.float64)
        support_plane_z, z_safe_cal = _calibrated_support_bounds(cur_obs, self.env)
        robot_links = _extract_robot_links(cur_obs)

        # Unproject ONLY the 160x160 ROI pixels (~1.5ms CPU!)
        us = (np.arange(x0, x1, dtype=np.float64))[None, :]
        vs = (np.arange(y0, y1, dtype=np.float64))[:, None]
        z_c = roi_depth
        x_c = (us - float(K[0, 2])) * z_c / float(K[0, 0])
        y_c = (vs - float(K[1, 2])) * z_c / float(K[1, 1])
        pts_c = np.stack([x_c, y_c, z_c], axis=-1)
        pts_roi = pts_c @ T_fc[:3, :3].T + T_fc[:3, 3][None, None, :]

        # Try GPU `/segment_roi` SAM-3 refresh if requested, else fast pure-RGB-D depth-patch
        method = "depth_patch"
        score = 0.85
        sel_pts: Optional[np.ndarray] = None
        if use_sam3_roi:
            resp = self._call_segment_roi(
                roi_rgb,
                concept,
                vision_server_url=vision_server_url,
                score_threshold=score_threshold,
            )
            if isinstance(resp, Mapping) and resp.get("found", True):
                mask_roi = self._decode_roi_mask(resp, roi_h, roi_w)
                if mask_roi is not None and int(np.count_nonzero(mask_roi)) >= 12:
                    m_pts = pts_roi[mask_roi]
                    m_valid = np.all(np.isfinite(m_pts), axis=1) & (roi_depth[mask_roi] > 0.10)
                    if support_plane_z is not None:
                        m_valid &= m_pts[:, 2] >= support_plane_z + 0.003
                    m_pts = m_pts[m_valid]
                    if m_pts.shape[0] >= 10:
                        sel_pts = m_pts
                        method = "sam3_roi"
                        score = float(resp.get("score", 0.90))

        if sel_pts is None:
            # Pure-RGB-D depth-patch foreground cluster inside the 160x160 ROI (~3-6ms total!)
            flat = pts_roi.reshape(-1, 3)
            d_flat = roi_depth.reshape(-1)
            r_search = max(0.10, min(float(max_jump_m), 1.6 * float(max(bbox_sz[0], bbox_sz[1])) + 0.05))
            z_lo_raw = float(anchor_xyz[2]) - 0.65 * float(bbox_sz[2]) - 0.025
            z_lo = max(support_plane_z + 0.004, z_lo_raw) if support_plane_z is not None else z_lo_raw
            z_hi = max(z_top_prev + 0.05, float(anchor_xyz[2]) + 0.65 * float(bbox_sz[2]) + 0.04)
            dxy = np.hypot(flat[:, 0] - anchor_xyz[0], flat[:, 1] - anchor_xyz[1])
            fg = (
                np.all(np.isfinite(flat), axis=1)
                & (d_flat > 0.10)
                & (d_flat < 4.0)
                & (flat[:, 2] >= z_lo)
                & (flat[:, 2] <= z_hi)
                & (dxy <= r_search)
            )
            cand_pts = flat[fg]
            if cand_pts.shape[0] >= 12:
                if robot_links.shape[0] > 0:
                    d_rob = np.min(
                        np.linalg.norm(cand_pts[:, None, :] - robot_links[None, :, :], axis=2),
                        axis=1,
                    )
                    cand_pts = cand_pts[d_rob >= _ROBOT_LINK_CLEARANCE_M]
                if cand_pts.shape[0] >= 10:
                    sel_pts = cand_pts

        if sel_pts is None or sel_pts.shape[0] < 10:
            return {
                "found": False,
                "method": method,
                "roi_xyxy": [x0, y0, x1, y1],
                "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2),
            }

        q_lo = np.percentile(sel_pts, 8, axis=0)
        q_hi = np.percentile(sel_pts, 92, axis=0)
        inlier = np.all((sel_pts >= q_lo - 0.008) & (sel_pts <= q_hi + 0.008), axis=1)
        pts_clean = sel_pts[inlier] if int(np.count_nonzero(inlier)) >= 8 else sel_pts
        mn = np.percentile(pts_clean, 5, axis=0)
        mx = np.percentile(pts_clean, 95, axis=0)
        ctr = 0.5 * (mn + mx)
        delta = ctr - anchor_xyz
        shift_m = float(np.linalg.norm(delta[:2]))
        if shift_m > float(max_jump_m):
            return {
                "found": False,
                "method": method,
                "roi_xyxy": [x0, y0, x1, y1],
                "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2),
            }

        if support_plane_z is None or z_safe_cal is None:
            return {
                "found": False,
                "method": "support_uncalibrated",
                "roi_xyxy": [x0, y0, x1, y1],
                "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2),
            }
        tgt_xyz = ctr + local_off
        return {
            "found": True,
            "method": method,
            "score": round(score, 3),
            "center": _round_vec(ctr, 4),
            "z_top": round(float(mx[2]), 4),
            "delta_xyz": _round_vec(delta, 4),
            "shift_m": round(shift_m, 4),
            "target_tcp": _round_vec([tgt_xyz[0], tgt_xyz[1], tgt_xyz[2], *local_rpy], 4),
            "roi_xyxy": [x0, y0, x1, y1],
            "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2),
        }


def track_anchor_roi(
    obs: Mapping[str, Any],
    anchor: Any,
    *,
    vision_server_url: Optional[str] = None,
    roi_size: int = 160,
    use_sam3_roi: bool = True,
    score_threshold: float = 0.18,
    max_jump_m: float = 0.35,
) -> Dict[str, Any]:
    """Module-level convenience wrapper for 5-20Hz local ROI anchor tracking (ZERO sim oracle)."""
    tracker = VisualRGBDPerception(env=None, vision_server_url=vision_server_url)
    return tracker.track_anchor_roi(
        obs,
        anchor,
        vision_server_url=vision_server_url,
        roi_size=roi_size,
        use_sam3_roi=use_sam3_roi,
        score_threshold=score_threshold,
        max_jump_m=max_jump_m,
    )
def build_before_after_diff_crop(
    before_rgb: Optional[np.ndarray],
    after_rgb: Optional[np.ndarray],
    *,
    focus_xyz: Optional[Sequence[float]] = None,
    cam_meta: Optional[Mapping[str, Any]] = None,
    crop_size: int = 192,
    out_tile_size: int = 224,
) -> Optional[np.ndarray]:
    """Render a side-by-side pure-RGB BEFORE | AFTER zoomed verification crop.

    Pure real-robot visual inspection helper (ZERO simulator state):
    - Projects `focus_xyz` via calibrated `cam_meta` (`K`, `T_frame_cam`) when provided,
      or falls back to the peak smoothed RGB change region between `before_rgb` and `after_rgb`.
    - Crops both frames with identical pixel bounds so subtle state transitions (flush closure,
      indicator glow, interior seating, surface contact) stand out side-by-side in ~1ms CPU.
    """
    if before_rgb is None or after_rgb is None:
        return None
    b_arr = np.asarray(before_rgb)
    a_arr = np.asarray(after_rgb)
    if b_arr.ndim != 3 or a_arr.ndim != 3 or b_arr.shape[:2] != a_arr.shape[:2]:
        return None
    h, w = int(a_arr.shape[0]), int(a_arr.shape[1])
    if h < 32 or w < 32:
        return None

    u_c: Optional[float] = None
    v_c: Optional[float] = None
    if focus_xyz is not None and cam_meta is not None:
        try:
            K = np.asarray(cam_meta["K"], dtype=np.float64)
            T_fc = np.asarray(cam_meta["T_frame_cam"], dtype=np.float64)
            T_cf = np.linalg.inv(T_fc)
            p_f = np.asarray(focus_xyz, dtype=np.float64)[:3]
            p_c = T_cf[:3, :3] @ p_f + T_cf[:3, 3]
            if float(p_c[2]) > 0.05:
                u_p = float(K[0, 0] * (p_c[0] / p_c[2]) + K[0, 2])
                v_p = float(K[1, 1] * (p_c[1] / p_c[2]) + K[1, 2])
                if 0.0 <= u_p < float(w) and 0.0 <= v_p < float(h):
                    u_c, v_c = u_p, v_p
        except Exception:
            u_c = v_c = None

    if u_c is None or v_c is None:
        diff_gray = np.abs(a_arr.astype(np.int16) - b_arr.astype(np.int16)).mean(axis=2).astype(np.float32)
        k = max(5, min(31, (min(h, w) // 16) | 1))
        blurred = cv2.blur(diff_gray, (k, k))
        if float(blurred.max()) >= 4.0:
            peak = int(np.argmax(blurred))
            v_c = float(peak // w)
            u_c = float(peak % w)
        else:
            u_c, v_c = 0.5 * w, 0.5 * h

    side = max(64, min(int(crop_size), h, w))
    half = side // 2
    x0 = max(0, min(w - side, int(round(u_c)) - half))
    y0 = max(0, min(h - side, int(round(v_c)) - half))
    x1, y1 = x0 + side, y0 + side

    tile = max(64, int(out_tile_size))
    b_tile = cv2.resize(b_arr[y0:y1, x0:x1], (tile, tile), interpolation=cv2.INTER_AREA)
    a_tile = cv2.resize(a_arr[y0:y1, x0:x1], (tile, tile), interpolation=cv2.INTER_AREA)
    if b_tile.dtype != np.uint8:
        b_tile = np.clip(b_tile, 0, 255).astype(np.uint8)
    if a_tile.dtype != np.uint8:
        a_tile = np.clip(a_tile, 0, 255).astype(np.uint8)

    divider = np.full((tile, 4, 3), 235, dtype=np.uint8)
    canvas = np.concatenate([b_tile, divider, a_tile], axis=1)
    for x_off, tag in ((6, "BEFORE"), (tile + 10, "AFTER")):
        cv2.rectangle(canvas, (x_off - 2, 4), (x_off + 74, 24), (20, 24, 32), -1)
        cv2.putText(canvas, tag, (x_off + 2, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas

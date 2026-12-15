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
# Franka Panda parallel-jaw hardware opening aperture (URDF physical constant)
_FRANKA_MAX_APERTURE_M = 0.0795
_MAX_WHOLE_GRASP_WIDTH_M = 0.072  # 90.5% of Panda aperture; wider objects require rim grasps

# Universal mechanical affordance keywords (domain-independent across any robot environment)
_ARTICULATED_PART_WORDS = ("handle", "knob", "switch", "button", "lever", "dial")
_ENCLOSURE_FIXTURE_WORDS = ("cabinet", "drawer", "stove", "oven", "microwave", "fridge", "shelf", "rack", "basket", "tray", "organizer", "caddy")

# General English stop-words for domain-agnostic noun-phrase concept extraction
_NLP_STOPWORDS = frozenset({
    "pick", "up", "place", "put", "set", "move", "push", "pull", "open", "close", "turn", "on", "off",
    "in", "into", "onto", "to", "from", "of", "the", "a", "an", "and", "both", "it", "them", "that",
    "this", "next", "between", "left", "right", "front", "back", "top", "middle", "bottom", "center",
    "inside", "outside", "above", "below", "near", "beside", "table", "tabletop", "compartment", "side",
})


def _round_vec(vec: Sequence[float], digits: int = 4) -> List[float]:
    return [round(float(x), digits) for x in vec]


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
        add(ph)

    # Universal mechanical affordance expansion (applies to any articulated household/lab fixture)
    joined = " ".join(tokens)
    if "drawer" in joined:
        add("drawer handle")
    if "stove" in joined or "burner" in joined:
        add("stove knob")
        add("switch")
    if any(w in joined for w in ("microwave", "oven", "fridge", "door")):
        add("door handle")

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
        score_threshold: float = 0.28,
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

        # Universal mechanical affordance expansion (domain-agnostic)
        lower_set = {c.strip().lower() for c in resolved}
        if any("stove" in c or "knob" in c or "burner" in c for c in lower_set) and "switch" not in lower_set:
            if len(resolved) < 7:
                resolved.append("switch")
            else:
                resolved[-1] = "switch"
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
        return _round_vec(pt_f, 4)

    # ------------------------------------------------------------------
    # GPU SAM 3 Vision Server RPC
    # ------------------------------------------------------------------
    def _call_vision_server(
        self, rgb: np.ndarray, concepts: List[str]
    ) -> Tuple[List[Dict[str, Any]], float]:
        img_jpeg = _encode_jpeg_rgb(rgb, quality=92)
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
        z = depth.astype(np.float64)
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
        """Cross-class Mask IoU NMS (`IoU > 0.65` / `0.50`) preserving small articulated parts."""
        decoded = []
        min_std_score = max(self.score_threshold, 0.33)
        for d in raw_dets:
            mask = self._decode_detection_mask(d, shape_hw)
            if mask is None:
                continue
            area = int(np.count_nonzero(mask))
            if area < 14:
                continue
            lbl = _normalize_visual_label(d["label"])
            sc = float(d["score"])
            is_part = any(w in lbl for w in _ARTICULATED_PART_WORDS)
            is_large_enclosure = (area > 4500) or any(w in lbl for w in _ENCLOSURE_FIXTURE_WORDS)
            # Filter low-confidence cross-class ghost masks while keeping small articulated parts & large enclosures
            if not is_part and not is_large_enclosure and sc < min_std_score:
                continue
            decoded.append(
                {
                    "raw_label": d["label"],
                    "label": lbl,
                    "score": sc,
                    "bbox_xyxy": d["bbox_xyxy"],
                    "mask": mask,
                    "area": area,
                    "is_part": is_part,
                }
            )

        # Sort by score descending so cross-class NMS always keeps the highest-confidence label!
        decoded.sort(key=lambda x: x["score"], reverse=True)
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
    ) -> Tuple[np.ndarray, List[float]]:
        """Estimate horizontal pull_axis & handle_rpy purely from RGB-D cabinet/door face around handle!"""
        h, w = handle_mask.shape
        # Dilate handle mask to find surrounding cabinet/door front-face pixels
        kernel_outer = np.ones((25, 25), dtype=np.uint8)
        kernel_inner = np.ones((5, 5), dtype=np.uint8)
        ring = (
            cv2.dilate(handle_mask.astype(np.uint8), kernel_outer)
            - cv2.dilate(handle_mask.astype(np.uint8), kernel_inner)
        ) > 0
        ring_pts = pts_map[ring]
        # Filter to points near the handle's 3D neighborhood (within 14cm XY, 9cm Z, above table)
        if ring_pts.size > 0:
            dxy = np.linalg.norm(ring_pts[:, :2] - handle_center[:2], axis=1)
            dz = np.abs(ring_pts[:, 2] - handle_center[2])
            ok = (dxy < 0.14) & (dz < 0.09) & (ring_pts[:, 2] > 0.015)
            face_pts = ring_pts[ok]
        else:
            face_pts = np.empty((0, 3), dtype=np.float64)

        # Fallback direction: vector from handle toward camera/workspace center
        cam_dir = cam_pos_f[:2] - handle_center[:2]
        cam_dir = cam_dir / max(1e-6, float(np.linalg.norm(cam_dir)))

        if face_pts.shape[0] >= 25:
            xy = face_pts[:, :2]
            centered = xy - xy.mean(axis=0)
            _, eigvecs = np.linalg.eigh(centered.T @ centered)
            # Minor eigenvector in XY is normal to the vertical front panel!
            n_xy = eigvecs[:, 0].astype(np.float64)
            n_xy = n_xy / max(1e-6, float(np.linalg.norm(n_xy)))
            # Orient outward (toward camera / toward handle from panel)
            handle_offset = handle_center[:2] - xy.mean(axis=0)
            ref_dir = handle_offset if float(np.linalg.norm(handle_offset)) > 0.006 else cam_dir
            if float(np.dot(n_xy, ref_dir)) < 0.0:
                n_xy = -n_xy
        else:
            # Pure geometric fallback: horizontal axis pointing toward workspace center [0.55, 0.0]
            to_ctr = np.array([0.55 - handle_center[0], 0.0 - handle_center[1]], dtype=np.float64)
            n_xy = to_ctr / max(1e-6, float(np.linalg.norm(to_ctr)))

        pull_axis = np.array([n_xy[0], n_xy[1], 0.0], dtype=np.float64)

        # Analytical horizontal-facing handle_rpy (wrist clears upper drawers, fingers pinch bar vertically)
        tilt = 1.35
        z_eef = -math.sin(tilt) * pull_axis - math.cos(tilt) * np.array([0.0, 0.0, 1.0])
        x_eef = np.array([pull_axis[1], -pull_axis[0], 0.0], dtype=np.float64)
        y_eef = np.cross(z_eef, x_eef)
        R_handle = np.column_stack([x_eef, y_eef, z_eef])
        handle_rpy = R.from_matrix(R_handle).as_euler("xyz")
        if handle_rpy[0] < -2.8:
            handle_rpy[0] += 2.0 * math.pi
        return pull_axis, _round_vec(handle_rpy, 4)

    def _ik_probe(self, pt: np.ndarray, yaw: float) -> Tuple[bool, float]:
        if float(np.linalg.norm(pt - _SHOULDER_POS)) < 0.72:
            return True, 0.0
        key = (int(round(pt[0] * 200)), int(round(pt[1] * 200)), int(round(pt[2] * 200)), int(round(yaw * 20)))
        cached = self._ik_cache.get(key)
        if cached is not None:
            return cached
        probe_fn = getattr(self.env, "check_ik_reachable", None)
        if probe_fn is None:
            return True, 0.0
        res = probe_fn(pt, [math.pi, 0.0, yaw])
        self._ik_cache[key] = res
        return res

    def _pointcloud_clearance(
        self,
        pt: np.ndarray,
        self_idx: int,
        all_items: List[Dict[str, Any]],
    ) -> float:
        """Pure 3D clearance against all other visually detected object/fixture AABBs."""
        min_clear = 1.0
        for j, other in enumerate(all_items):
            if j == self_idx:
                continue
            if "drawer" in other["label"] and "handle" not in other["label"]:
                continue
            mn, mx = other["_aabb_min"], other["_aabb_max"]
            if mx[2] < pt[2] - 0.025 or mn[2] > pt[2] + 0.14:
                continue
            dx = max(mn[0] - pt[0], 0.0, pt[0] - mx[0])
            dy = max(mn[1] - pt[1], 0.0, pt[1] - mx[1])
            d = math.hypot(dx, dy)
            if d < min_clear:
                min_clear = d
        return min_clear

    def _synthesize_grasp_from_pointcloud(
        self,
        item: Dict[str, Any],
        idx: int,
        all_items: List[Dict[str, Any]],
        cam_pos_f: Optional[np.ndarray] = None,
    ) -> None:
        """Synthesize grasp_point / grasp_yaw / rim_offset_xy purely from RGB-D point cloud + Franka URDF IK."""
        if item["is_fixture"]:
            return

        ctr = item["_center"]
        sz = item["_bbox_size"]
        dx, dy, dz = float(sz[0]), float(sz[1]), float(sz[2])
        z_top = float(item["z_top"])
        z_min = float(item["_z_min"])
        obb_w = float(item["_obb_width"])
        obb_yaw = float(item["_obb_yaw"])
        pts = item["_pts"]
        z_safe = float(getattr(self.env, "z_table_safe", 0.015))

        # Pure hardware aperture criterion: objects wider than 90.5% of Franka Panda's 79.5mm
        # finger opening cannot be straddled whole and are grasped along their top rim perimeter.
        is_wide_rim_object = obb_w > _MAX_WHOLE_GRASP_WIDTH_M

        if is_wide_rim_object:
            # Extract rim ring directly from top 1.8cm of RGB-D point cloud!
            top_pts = pts[pts[:, 2] >= z_top - 0.018]
            if top_pts.shape[0] >= 12:
                rx_est = 0.5 * float(np.percentile(top_pts[:, 0], 96) - np.percentile(top_pts[:, 0], 4))
                ry_est = 0.5 * float(np.percentile(top_pts[:, 1], 96) - np.percentile(top_pts[:, 1], 4))
                cx_r = 0.5 * float(np.percentile(top_pts[:, 0], 96) + np.percentile(top_pts[:, 0], 4))
                cy_r = 0.5 * float(np.percentile(top_pts[:, 1], 96) + np.percentile(top_pts[:, 1], 4))
            else:
                rx_est, ry_est = 0.5 * dx, 0.5 * dy
                cx_r, cy_r = float(ctr[0]), float(ctr[1])

            # Continuous height-proportional wall setback: shallow platters stay on outer lip,
            # taller tapered vessels inset smoothly toward the vessel wall centerline.
            t_height = max(0.0, min(1.0, (dz - 0.012) / 0.030))
            rim_inset = 0.0055 + 0.0035 * t_height
            r_cap = 0.052 - 0.008 * t_height
            rx = max(0.022, min(rx_est - rim_inset, r_cap))
            ry = max(0.022, min(ry_est - rim_inset, r_cap))
            z_grasp = max(z_safe, z_top - min(0.024, max(0.004, 0.50 * dz)))

            candidates = [
                (np.array([0.0, +ry, 0.0]), 0.0, 0.016),
                (np.array([0.0, -ry, 0.0]), 0.0, 0.008),
                (np.array([-rx, 0.0, 0.0]), math.pi * 0.5, 0.014),
                (np.array([+rx, 0.0, 0.0]), math.pi * 0.5, 0.000),
            ]
            best_score = -1e9
            best_pt = np.array([cx_r - rx, cy_r, z_grasp], dtype=np.float64)
            best_yaw = math.pi * 0.5
            best_off = [-rx, 0.0]

            for off, yaw, bonus in candidates:
                pt = np.array([cx_r + off[0], cy_r + off[1], z_grasp], dtype=np.float64)
                if not (0.14 <= pt[0] <= 0.92 and -0.54 <= pt[1] <= 0.54):
                    continue
                clear = self._pointcloud_clearance(pt, idx, all_items)
                out_dir = off[:2] / max(1e-6, float(np.linalg.norm(off[:2])))
                outer_pt = np.array([pt[0] + 0.036 * out_dir[0], pt[1] + 0.036 * out_dir[1], z_grasp])
                outer_clear = self._pointcloud_clearance(outer_pt, idx, all_items)

                r_sh = float(np.linalg.norm(pt - _SHOULDER_POS))
                ik_ok, ik_err = self._ik_probe(pt, yaw)
                app_ok, app_err = (True, 0.0)
                if ik_ok:
                    app_pt = np.array([pt[0], pt[1], min(0.60, z_top + 0.12)], dtype=np.float64)
                    app_ok, app_err = self._ik_probe(app_pt, yaw)

                reach_pen = 0.0
                if not ik_ok:
                    reach_pen -= 10.0 + ik_err * 20.0
                if not app_ok:
                    reach_pen -= 5.0 + app_err * 10.0
                reach_pen -= 2.2 * max(0.0, r_sh - 0.70) + 2.5 * max(0.0, float(pt[0]) - 0.70) + 4.0 * ik_err

                score = reach_pen + min(clear, outer_clear, 0.12) + bonus
                if score > best_score:
                    best_score = score
                    best_pt = pt
                    best_yaw = yaw
                    best_off = [float(off[0]), float(off[1])]

            item["grasp_point"] = _round_vec(best_pt, 4)
            item["grasp_yaw"] = round(float(best_yaw), 4)
            item["rim_offset_xy"] = _round_vec(best_off, 4)
            return

        # Narrow solid object (bottles, cans, books, moka pots, cartons, boxes, butter):
        # 1) Pure RGB-D vertical Z-band narrow-waist search for tall non-hollow objects
        z_grasp = max(z_safe + 0.004, min(float(ctr[2]) + 0.005, z_top - min(0.018, 0.35 * max(dz, 0.02))))
        yaw = obb_yaw
        grasp_xy = np.array([float(ctr[0]), float(ctr[1])], dtype=np.float64)

        if dz > 0.10:
            z_grasp = max(z_safe + 0.008, z_min + 0.54 * dz)
            if obb_w >= 0.040 and pts.shape[0] >= 80:
                best_band_cost = 1e9
                best_z = z_grasp
                best_yaw = yaw
                z_lo_scan = z_min + 0.32 * dz
                z_hi_scan = z_min + 0.70 * dz
                z_cur = z_lo_scan
                while z_cur <= z_hi_scan:
                    sl = pts[(pts[:, 2] >= z_cur) & (pts[:, 2] < z_cur + 0.026)]
                    if sl.shape[0] >= 25:
                        bw, _, byaw = self._pca_obb_2d(sl[:, :2])
                        if bw <= 0.072:
                            z_mid = float(np.median(sl[:, 2]))
                            frac = (z_mid - z_min) / max(dz, 1e-4)
                            cost = bw + 0.045 * abs(frac - 0.50)
                            if cost < best_band_cost:
                                best_band_cost = cost
                                best_z = max(z_safe + 0.012, z_mid)
                                best_yaw = byaw
                    z_cur += 0.015
                z_grasp = best_z
                yaw = best_yaw

        # 2) Single-view RGB-D camera-ray geometry for upright solid objects (z_top >= 11cm):
        #    - Compact upright cartons/bottles (lat_span <= 7.2cm, e.g. milk/OJ/bottles):
        #      single-view depth truncates ray_span (~2.5-3.5cm), tricking 2D PCA into pinching along
        #      the occluded depth ray. Instead, pinch across the 100%-observed lateral camera axis
        #      `u_perp` (yaw ~ 0.0, zero depth bias!) and shift inward along `u_ray` into the carton center.
        #    - Wide-handled tall objects (lat_span > 7.2cm, obb_w >= 4.0cm, e.g. moka pot):
        #      keep narrow-waist yaw & self-occlusion inward shift (up to 16mm) along `u_ray`.
        #    - Wide flat/rotated slabs (e.g. 45-deg book, lat_span > 7.2cm, obb_w < 4.0cm):
        #      keep exact 2D PCA minor-axis `obb_yaw` untouched!
        if cam_pos_f is not None and z_top >= 0.110 and pts.shape[0] >= 40:
            ray_xy = grasp_xy - np.asarray(cam_pos_f, dtype=np.float64)[:2]
            rn = float(np.linalg.norm(ray_xy))
            if rn > 1e-4:
                u_ray = ray_xy / rn
                u_perp = np.array([-u_ray[1], u_ray[0]], dtype=np.float64)
                proj_ray = pts[:, :2] @ u_ray
                proj_lat = pts[:, :2] @ u_perp
                ray_span = float(np.percentile(proj_ray, 95) - np.percentile(proj_ray, 5))
                lat_span = float(np.percentile(proj_lat, 95) - np.percentile(proj_lat, 5))
                if lat_span <= 0.072:
                    # Align finger opening axis [-sin(yaw), cos(yaw)] with observed lateral axis u_perp!
                    lat_yaw = math.atan2(-float(u_perp[0]), float(u_perp[1]))
                    while lat_yaw > math.pi * 0.5:
                        lat_yaw -= math.pi
                    while lat_yaw < -math.pi * 0.5:
                        lat_yaw += math.pi
                    yaw = round(float(lat_yaw), 4)
                    if lat_span > ray_span + 0.005:
                        inward_shift = min(0.014, max(0.0, 0.50 * (lat_span - ray_span)))
                        grasp_xy = grasp_xy + inward_shift * u_ray
                elif obb_w >= 0.040 and lat_span > ray_span + 0.008:
                    inward_shift = min(0.016, max(0.0, 0.35 * (lat_span - ray_span)))
                    grasp_xy = grasp_xy + inward_shift * u_ray

        pt = np.array([float(grasp_xy[0]), float(grasp_xy[1]), z_grasp], dtype=np.float64)
        ok_y, _ = self._ik_probe(pt, yaw)
        if not ok_y:
            alt = yaw + math.pi * 0.5
            while alt > math.pi * 0.5:
                alt -= math.pi
            ok_alt, _ = self._ik_probe(pt, alt)
            if ok_alt:
                yaw = round(float(alt), 4)

        item["grasp_point"] = _round_vec(pt, 4)
        item["grasp_yaw"] = round(float(yaw), 4)
        item["rim_offset_xy"] = [0.0, 0.0]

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
        """Render a clean 384x384 zoomed SoM candidate crop grid (up to 9 non-fixture objects)."""
        meta_by_id = {int(m["id"]): m for m in masks_meta}
        cands = [o for o in scene_3d if not o.get("is_fixture", False) and int(o["id"]) in meta_by_id]
        if len(cands) < 2:
            return None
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
            is_fix = bool(m_info.get("is_fixture", False))
            contour_col = (72, 180, 255) if is_fix else (48, 240, 175)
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
            is_fixture = bool(item.get("is_fixture", False))
            cx_px = int(round(float(uv[0])))
            cy_px = int(round(float(uv[1])))

            badge_bg = (56, 128, 224) if is_fixture else (245, 166, 35)
            dot_col = (120, 210, 255) if is_fixture else (0, 255, 180)

            cv2.circle(canvas, (cx_px, cy_px), 4, (15, 20, 30), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx_px, cy_px), 3, dot_col, -1, cv2.LINE_AA)

            gp = item.get("grasp_point")
            if gp is not None and not is_fixture:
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
        robot_tcp = np.asarray(cur_obs.get("robot_tcp", [0.45, 0.0, 0.27]), dtype=np.float64)[:3]

        query_concepts = self._resolve_concepts(task_instruction=task_instruction, concepts=concepts)
        raw_dets, vision_ms = self._call_vision_server(av_rgb, query_concepts)
        self._last_vision_ms = vision_ms

        deduped = self._deduplicate_masks(raw_dets, (int(av_rgb.shape[0]), int(av_rgb.shape[1])))
        pts_map = self._unproject_depth_image(av_depth, cam_av)

        items: List[Dict[str, Any]] = []
        erode_k = np.ones((3, 3), dtype=np.uint8)

        for det in deduped:
            mask = det["mask"]
            # Erode larger masks by 1px to remove silhouette depth bleeding
            if det["area"] > 120:
                eroded = cv2.erode(mask.astype(np.uint8), erode_k, iterations=1) > 0
                use_mask = eroded if int(np.count_nonzero(eroded)) >= 15 else mask
            else:
                use_mask = mask

            pts = pts_map[use_mask]
            # Keep valid points inside plausible tabletop workspace
            valid = (
                np.all(np.isfinite(pts), axis=1)
                & (pts[:, 0] >= 0.12)
                & (pts[:, 0] <= 1.05)
                & (pts[:, 1] >= -0.65)
                & (pts[:, 1] <= 0.65)
                & (pts[:, 2] >= -0.015)
                & (pts[:, 2] <= 0.65)
            )
            pts = pts[valid]
            if pts.shape[0] < 10:
                continue

            # Quantile outlier rejection (removes stray background/table pixels)
            q_lo = np.percentile(pts, 5, axis=0)
            q_hi = np.percentile(pts, 95, axis=0)
            inlier = np.all((pts >= q_lo - 0.01) & (pts <= q_hi + 0.01), axis=1)
            pts_c = pts[inlier] if int(np.count_nonzero(inlier)) >= 8 else pts

            mn = np.percentile(pts_c, 3, axis=0)
            mx = np.percentile(pts_c, 98, axis=0)
            ctr = 0.5 * (mn + mx)
            sz = np.maximum(mx - mn, 0.008)
            z_top = float(mx[2])
            z_min = float(max(0.0, mn[2]))

            # Filter out flat table-surface false positives & robot-arm self-detections (proprioception-only)
            if z_top < 0.006:
                continue
            if (float(np.linalg.norm(ctr - robot_tcp)) < 0.095 and float(ctr[2]) > 0.22) or float(ctr[2]) > 0.42:
                continue

            obb_w, obb_l, obb_yaw = self._pca_obb_2d(pts_c[:, :2])
            lbl = det["label"]
            is_fixture = (
                any(w in lbl for w in _ARTICULATED_PART_WORDS)
                or any(w in lbl for w in _ENCLOSURE_FIXTURE_WORDS)
                or (obb_w > 0.135 and obb_l > 0.135)
            )
            color_hint = self._estimate_mask_color(av_rgb, use_mask)

            item: Dict[str, Any] = {
                "label": lbl,
                "color": color_hint,
                "score": round(det["score"], 3),
                "center": _round_vec(ctr, 4),
                "bbox_size": _round_vec(sz, 4),
                "z_top": round(z_top, 4),
                "obb_width": round(obb_w, 4),
                "obb_yaw": round(obb_yaw, 4),
                "is_fixture": bool(is_fixture),
                "source": "visual_rgbd_sam3",
                # Internal geometry working arrays (stripped before returning JSON)
                "_center": ctr,
                "_bbox_size": sz,
                "_aabb_min": mn,
                "_aabb_max": mx,
                "_z_min": z_min,
                "_obb_width": obb_w,
                "_obb_yaw": obb_yaw,
                "_pts": pts_c,
                "_mask": mask,
                "_bbox_xyxy": det["bbox_xyxy"],
            }

            # Pure RGB-D affordances for detected handles & stove knobs!
            if "handle" in lbl:
                pull_ax, handle_rpy = self._estimate_handle_pull_axis(ctr, mask, pts_map, cam_pos_f)
                item["handle_point"] = _round_vec(
                    [ctr[0], ctr[1], max(float(getattr(self.env, "z_table_safe", 0.015)) + 0.008, ctr[2])], 4
                )
                item["handle_rpy"] = handle_rpy
                item["pull_axis"] = _round_vec(pull_ax, 4)
                item["push_axis"] = _round_vec(-pull_ax, 4)
            elif any(w in lbl for w in ("knob", "switch", "dial", "button")):
                z_safe = float(getattr(self.env, "z_table_safe", 0.015))
                item["knob_point"] = _round_vec([ctr[0], ctr[1], max(z_safe + 0.015, z_top - 0.010)], 4)
                item["rotary_affordance"] = True

            items.append(item)

        # Deterministic spatial ordering: graspable objects first, then fixtures
        items.sort(
            key=lambda e: (
                1 if e["is_fixture"] else 0,
                round(float(e["_center"][0]), 2),
                round(float(e["_center"][1]), 2),
                e["label"],
            )
        )

        # Synthesize pure point-cloud grasps with cross-object point-cloud clearance + Franka URDF IK
        for idx, item in enumerate(items):
            self._synthesize_grasp_from_pointcloud(item, idx, items, cam_pos_f=cam_pos_f)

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
                    "is_fixture": item["is_fixture"],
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
        crop_rgb = self._render_candidate_crops(av_rgb, scene_3d, masks_meta, grid_size=384)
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
        robot_tcp = np.asarray(cur_obs.get("robot_tcp", [0.45, 0.0, 0.27]), dtype=np.float64)[:3]
        prev_c = np.asarray(prev_center, dtype=np.float64)[:3]

        query = str(concept or "object").replace("_", " ").strip()
        raw_dets, vision_ms = self._call_vision_server(av_rgb, [query])
        self._last_vision_ms = vision_ms

        h, w = int(av_rgb.shape[0]), int(av_rgb.shape[1])
        deduped = self._deduplicate_masks(raw_dets, (h, w))
        pts_map = self._unproject_depth_image(av_depth, cam_av)
        erode_k = np.ones((3, 3), dtype=np.uint8)

        candidates: List[Dict[str, Any]] = []
        for det in deduped:
            mask = det["mask"]
            if det["area"] > 120:
                eroded = cv2.erode(mask.astype(np.uint8), erode_k, iterations=1) > 0
                use_mask = eroded if int(np.count_nonzero(eroded)) >= 15 else mask
            else:
                use_mask = mask
            pts = pts_map[use_mask]
            valid = (
                np.all(np.isfinite(pts), axis=1)
                & (pts[:, 0] >= 0.12)
                & (pts[:, 0] <= 1.05)
                & (pts[:, 1] >= -0.65)
                & (pts[:, 1] <= 0.65)
                & (pts[:, 2] >= -0.015)
                & (pts[:, 2] <= 0.65)
            )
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
            if z_top < 0.006:
                continue
            # Exclude robot gripper/wrist self-mask
            if (float(np.linalg.norm(ctr - robot_tcp)) < 0.095 and float(ctr[2]) > 0.22) or float(ctr[2]) > 0.42:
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
                "_center": ctr,
                "_bbox_size": sz,
                "_aabb_min": mn,
                "_aabb_max": mx,
                "_z_min": float(max(0.0, mn[2])),
                "_obb_width": obb_w,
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

        # Associate with the instance closest in 3D to previous tracked position
        best_idx = min(range(len(candidates)), key=lambda i: candidates[i]["_dist_prev"])
        self._synthesize_grasp_from_pointcloud(candidates[best_idx], best_idx, candidates, cam_pos_f=cam_pos_f)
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
            "delta_xyz": _round_vec(delta_xyz, 4),
            "shift_m": round(float(np.linalg.norm(delta_xyz[:2])), 4),
            "bbox_xyxy": best["_bbox_xyxy"],
            "mask": best["_mask"],
            "vision_ms": round(vision_ms, 1),
            "latency_ms": round(total_ms, 1),
        }

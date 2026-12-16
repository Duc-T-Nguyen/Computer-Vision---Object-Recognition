"""
hoi_model.py
============
Unified Human-Object Interaction (HOI) detection & temporal action model.

Key architectural fixes:
  1. Single unified `OnePassHOINet` interface (synced with both `hoi_pipeline.py`
     and `test_hoi.py`) wrapping frozen YOLO perception + a lightweight temporal
     action head (`HOIHead`).
  2. Person-centered, torso-scale-invariant pose + object + real kinematic
     features (no raw screen coordinates, no synthetic label-leaked velocity,
     no unused `CropCNN` crops).
  3. Lightweight multi-scale depthwise-separable 1D-TCN `HOIHead` (~30K params)
     with Temporal Attention Pooling over a rolling T-frame window (`SEQ_LEN=16`),
     replacing the ~340K-param single-frame 2-token Transformer and hardcoded
     geometry/state-machine overrides.
  4. Fixed `HOIDataset` that runs BOTH pose and object detection, caches raw
     per-clip trajectories on disk, performs stratified clip-level train/val
     splitting, uses motion-aware windowing for dynamic clips (`throwing`,
     `catching`), and applies sequence-level geometric/temporal augmentations.
"""

import hashlib
import math
import os
import random
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════
NUM_KP = 17
HOI_CLASSES = ["throwing", "catching", "holding", "no_interaction"]
NUM_HOI = len(HOI_CLASSES)
HOI_IDX = {c: i for i, c in enumerate(HOI_CLASSES)}
DYNAMIC_CLASSES = {HOI_IDX["throwing"], HOI_IDX["catching"]}

PERSON_CLS = 0
OBJECT_CLASSES = [
    32,  # sports ball
    39,  # bottle
    41,  # cup
    45,  # bowl
    46,  # banana
    47,  # apple
    49,  # orange
    63,  # laptop
    64,  # mouse
    65,  # remote
    66,  # keyboard
    67,  # cell phone
    73,  # book
    74,  # clock
    76,  # scissors
    77,  # teddy bear
]
BALL_CLS = 32

PERSON_CONF = 0.40
OBJECT_CONF = 0.18
YOLO_IMGSZ  = 320  # Faster inference (~2.2x fewer FLOPs than 480)
MIN_OBJ_PERSON_AREA_RATIO = 0.008
MAX_OBJ_PERSON_AREA_RATIO = 0.55
WRIST_SEARCH_RATIO = 0.90
MIN_OBJECT_CONF_FINAL = 0.18

SEQ_LEN = 16       # Rolling temporal window (frames, ~0.53s at 30 FPS)
FEAT_DIM = 78      # 51 (pose) + 16 (spatial/object) + 11 (real kinematics)
D_MODEL = 64       # Compact hidden dim to prevent overfitting on small datasets

# COCO-17 left/right keypoint swap pairs for horizontal flip augmentation
KP_FLIP_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8),
    (9, 10), (11, 12), (13, 14), (15, 16),
]

COLORS = {
    "throwing":       (0,   0,   220),
    "catching":       (0,   180,  80),
    "holding":        (180, 160,   0),
    "no_interaction": (100, 100, 100),
    "ball":           (0,   165, 255),
    "skeleton":       (180, 180, 180),
    "wrist":          (255,   0, 220),
}

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 5), (0, 6),
]


# ══════════════════════════════════════════════════════════════
# Result container & lightweight temporal probability smoother
# ══════════════════════════════════════════════════════════════
@dataclass
class HOIResult:
    hoi_class:   str   = "no_interaction"
    confidence:  float = 0.0
    scores:      dict  = field(default_factory=dict)
    person_bbox: Optional[np.ndarray] = None
    ball_bbox:   Optional[np.ndarray] = None
    keypoints:   Optional[np.ndarray] = None
    frame_idx:   int   = 0

    def __str__(self):
        sc = " ".join(f"{c}:{v:.2f}" for c, v in self.scores.items())
        return f"[{self.frame_idx:05d}] {self.hoi_class:<16} conf={self.confidence:.2f}  {sc}"


class TemporalSmoother:
    """Light EMA smoother over predicted class probabilities."""
    def __init__(self, alpha: float = 0.50):
        self.alpha = alpha
        self.smoothed = {c: 1.0 / NUM_HOI for c in HOI_CLASSES}

    def update(self, scores: dict) -> dict:
        for c in HOI_CLASSES:
            self.smoothed[c] = (
                self.alpha * scores.get(c, 0.0)
                + (1.0 - self.alpha) * self.smoothed[c]
            )
        t = sum(self.smoothed.values()) + 1e-9
        return {c: v / t for c, v in self.smoothed.items()}

    def reset(self):
        self.smoothed = {c: 1.0 / NUM_HOI for c in HOI_CLASSES}


# ══════════════════════════════════════════════════════════════
# Geometry & YOLO parsing helpers (shared between train & eval!)
# ══════════════════════════════════════════════════════════════
def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ua + 1e-6)


def _clamp_bbox(bbox: np.ndarray, W: int, H: int) -> np.ndarray:
    return np.array([
        max(0.0, float(bbox[0])), max(0.0, float(bbox[1])),
        min(float(W), float(bbox[2])), min(float(H), float(bbox[3])),
    ], dtype=np.float32)


def _box_dist(bbox: np.ndarray, cx: float, cy: float) -> float:
    return math.hypot((bbox[0] + bbox[2]) / 2.0 - cx, (bbox[1] + bbox[3]) / 2.0 - cy)


def parse_yolo_pair(pose_r, det_r, H: int, W: int) -> Tuple[List[dict], Optional[np.ndarray]]:
    """
    Parse person+keypoints from yolov8n-pose and objects from yolov8n.
    Used identically during dataset extraction and live inference so train/test match.
    """
    persons = []
    kp_data = pose_r.keypoints.data if pose_r.keypoints is not None else None
    kp_cursor = 0
    if pose_r.boxes is not None:
        for box in pose_r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            bbox = np.array(box.xyxy[0].tolist(), dtype=np.float32)
            if cls == PERSON_CLS and conf >= PERSON_CONF:
                kps = (
                    kp_data[kp_cursor].cpu().numpy().astype(np.float32)
                    if kp_data is not None and kp_cursor < len(kp_data)
                    else np.zeros((NUM_KP, 3), dtype=np.float32)
                )
                persons.append({"bbox": _clamp_bbox(bbox, W, H), "kps": kps, "conf": conf})
            kp_cursor += 1

    # Keep highest-confidence / largest person first
    persons.sort(key=lambda p: (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]), reverse=True)

    raw_objects = []
    if det_r.boxes is not None:
        for box in det_r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            bbox = np.array(box.xyxy[0].tolist(), dtype=np.float32)
            if cls != PERSON_CLS:
                raw_objects.append({"bbox": _clamp_bbox(bbox, W, H), "conf": conf, "cls": cls})

    if not raw_objects or not persons:
        return persons, None

    px1, py1, px2, py2 = persons[0]["bbox"]
    person_area = max((px2 - px1) * (py2 - py1), 1.0)

    def obj_area(o):
        b = o["bbox"]
        return max((b[2] - b[0]) * (b[3] - b[1]), 1.0)

    objects = []
    for o in raw_objects:
        ratio = obj_area(o) / person_area
        if MIN_OBJ_PERSON_AREA_RATIO <= ratio <= MAX_OBJ_PERSON_AREA_RATIO:
            min_conf = 0.15 if ratio < 0.05 else MIN_OBJECT_CONF_FINAL
            if o["conf"] >= min_conf:
                objects.append(o)

    if not objects:
        objects = [
            o for o in raw_objects
            if obj_area(o) / person_area >= MIN_OBJ_PERSON_AREA_RATIO * 0.4
            and o["conf"] >= 0.12
        ]

    if not objects:
        return persons, None

    # IoU dedup
    objects.sort(key=lambda o: o["conf"], reverse=True)
    kept = []
    for o in objects:
        if not any(_iou(o["bbox"], k["bbox"]) > 0.55 for k in kept):
            kept.append(o)
    objects = kept

    # Prefer object nearest to visible wrists
    kps = persons[0]["kps"]
    person_w = max(px2 - px1, 1.0)
    max_wrist_dist = person_w * WRIST_SEARCH_RATIO
    wrists = [
        (float(kps[i][0]), float(kps[i][1]))
        for i in (9, 10) if float(kps[i][2]) > 0.10
    ]

    best_obj = None
    if wrists:
        def wdist(obj):
            ocx = (obj["bbox"][0] + obj["bbox"][2]) / 2.0
            ocy = (obj["bbox"][1] + obj["bbox"][3]) / 2.0
            return min(math.hypot(ocx - wx, ocy - wy) for wx, wy in wrists)

        nearby = [o for o in objects if wdist(o) < max_wrist_dist]
        if nearby:
            best_obj = min(nearby, key=wdist)["bbox"]

    if best_obj is None:
        pcx = (px1 + px2) / 2.0
        pcy = (py1 + py2) / 2.0
        interior = [
            o for o in objects
            if px1 < (o["bbox"][0] + o["bbox"][2]) / 2.0 < px2
            and py1 < (o["bbox"][1] + o["bbox"][3]) / 2.0 < py2
        ]
        if interior:
            best_obj = min(
                interior,
                key=lambda o: math.hypot(
                    (o["bbox"][0] + o["bbox"][2]) / 2.0 - pcx,
                    (o["bbox"][1] + o["bbox"][3]) / 2.0 - pcy,
                ),
            )["bbox"]

    return persons, best_obj


# ══════════════════════════════════════════════════════════════
# Person-centered, scale-invariant sequence feature encoder
# ══════════════════════════════════════════════════════════════
def _torso_frame(pbox: np.ndarray, kps: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute translation- & scale-invariant anchor (cx, cy, scale) from a person.
    Anchor = midpoint of hips (11,12), falling back to shoulders (5,6), then pbox center.
    Scale  = torso length (shoulder-mid to hip-mid), falling back to 0.4 * person_h.
    """
    px1, py1, px2, py2 = pbox
    ph = max(float(py2 - py1), 1.0)
    pw = max(float(px2 - px1), 1.0)

    sh_vis = [kps[i, :2] for i in (5, 6) if kps[i, 2] > 0.20]
    hp_vis = [kps[i, :2] for i in (11, 12) if kps[i, 2] > 0.20]

    sh_mid = np.mean(sh_vis, axis=0) if sh_vis else None
    hp_mid = np.mean(hp_vis, axis=0) if hp_vis else None

    if hp_mid is not None:
        cx, cy = float(hp_mid[0]), float(hp_mid[1])
    elif sh_mid is not None:
        cx, cy = float(sh_mid[0]), float(sh_mid[1])
    else:
        cx, cy = (px1 + px2) / 2.0, (py1 + py2) / 2.0

    if sh_mid is not None and hp_mid is not None:
        torso = float(np.linalg.norm(sh_mid - hp_mid))
        scale = max(torso, 0.15 * ph, 10.0)
    else:
        scale = max(0.40 * ph, 0.50 * pw, 10.0)

    return cx, cy, scale


def encode_frame_invariant(
    pbox: np.ndarray,
    kps: np.ndarray,
    obj_bbox: Optional[np.ndarray],
    prev_state: Optional[dict] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Encode a single frame into a 78-dim person-centered, scale-invariant vector
    with REAL frame-to-frame kinematics (zero absolute image coordinates, zero
    synthetic velocity).
    """
    cx, cy, scale = _torso_frame(pbox, kps)

    # 1) Person-centered, torso-scaled keypoints (17 * 3 = 51 dims)
    pose = np.zeros((NUM_KP, 3), dtype=np.float32)
    valid_kp = kps[:, 2] > 0.10
    pose[valid_kp, 0] = np.clip((kps[valid_kp, 0] - cx) / scale, -4.0, 4.0)
    pose[valid_kp, 1] = np.clip((kps[valid_kp, 1] - cy) / scale, -4.0, 4.0)
    pose[valid_kp, 2] = np.clip(kps[valid_kp, 2], 0.0, 1.0)
    pose_flat = pose.reshape(-1)  # 51

    # 2) Object-person invariant geometry (16 dims)
    obj_visible = 1.0 if obj_bbox is not None else 0.0
    obj_rel_center = np.zeros(2, dtype=np.float32)
    obj_rel_size = np.zeros(2, dtype=np.float32)
    l_w2o = np.zeros(3, dtype=np.float32)
    l_in_obj = 0.0
    r_w2o = np.zeros(3, dtype=np.float32)
    r_in_obj = 0.0
    min_w2o_dist = 4.0
    obj_above_sh = 0.0

    ocx_norm = ocy_norm = None
    if obj_bbox is not None:
        ox1, oy1, ox2, oy2 = obj_bbox
        ocx = (ox1 + ox2) / 2.0
        ocy = (oy1 + oy2) / 2.0
        ow = max(ox2 - ox1, 1.0)
        oh = max(oy2 - oy1, 1.0)
        ocx_norm = float(np.clip((ocx - cx) / scale, -4.0, 4.0))
        ocy_norm = float(np.clip((ocy - cy) / scale, -4.0, 4.0))
        obj_rel_center[:] = (ocx_norm, ocy_norm)
        obj_rel_size[:] = (
            float(np.clip(ow / scale, 0.0, 3.0)),
            float(np.clip(oh / scale, 0.0, 3.0)),
        )

        # Left wrist (9) and Right wrist (10) relative to object
        dists = []
        for idx, vec_out in ((9, l_w2o), (10, r_w2o)):
            if kps[idx, 2] > 0.15:
                dx = float(np.clip((ocx - kps[idx, 0]) / scale, -4.0, 4.0))
                dy = float(np.clip((ocy - kps[idx, 1]) / scale, -4.0, 4.0))
                d = min(4.0, math.hypot(dx, dy))
                vec_out[:] = (dx, dy, d)
                dists.append(d)
                in_box = 1.0 if (ox1 <= kps[idx, 0] <= ox2 and oy1 <= kps[idx, 1] <= oy2) else 0.0
                if idx == 9:
                    l_in_obj = in_box
                else:
                    r_in_obj = in_box
        if dists:
            min_w2o_dist = min(dists)

        for sh_i in (5, 6):
            if kps[sh_i, 2] > 0.20:
                obj_above_sh = max(obj_above_sh, float(np.clip((kps[sh_i, 1] - ocy) / scale, -2.0, 2.0)))

    # Arm geometry: elbow extension & wrist-above-shoulder (2 dims)
    elbow_ext = 0.0
    for sh_i, el_i, wr_i in ((5, 7, 9), (6, 8, 10)):
        if kps[sh_i, 2] > 0.20 and kps[el_i, 2] > 0.20 and kps[wr_i, 2] > 0.20:
            ba = kps[sh_i, :2] - kps[el_i, :2]
            bc = kps[wr_i, :2] - kps[el_i, :2]
            cos = float(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8))
            ang = math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0))))
            elbow_ext = max(elbow_ext, max(0.0, (ang - 90.0) / 90.0))

    wrist_above_sh = 0.0
    for wr_i, sh_i in ((9, 5), (10, 6)):
        if kps[wr_i, 2] > 0.20 and kps[sh_i, 2] > 0.20:
            wrist_above_sh = max(
                wrist_above_sh,
                float(np.clip((kps[sh_i, 1] - kps[wr_i, 1]) / scale, -2.0, 2.0)),
            )

    spatial = np.array([
        obj_visible,
        obj_rel_center[0], obj_rel_center[1],
        obj_rel_size[0], obj_rel_size[1],
        l_w2o[0], l_w2o[1], l_w2o[2], l_in_obj,
        r_w2o[0], r_w2o[1], r_w2o[2], r_in_obj,
        min_w2o_dist,
        elbow_ext,
        wrist_above_sh,
    ], dtype=np.float32)  # 16

    # 3) Real frame-to-frame kinematics (11 dims)
    l_vel = np.zeros(2, dtype=np.float32)
    r_vel = np.zeros(2, dtype=np.float32)
    obj_vel = np.zeros(2, dtype=np.float32)
    d_min_dist = 0.0

    lw_pos = pose[9, :2].copy() if kps[9, 2] > 0.15 else None
    rw_pos = pose[10, :2].copy() if kps[10, 2] > 0.15 else None
    o_pos = np.array([ocx_norm, ocy_norm], dtype=np.float32) if ocx_norm is not None else None

    if prev_state is not None:
        if lw_pos is not None and prev_state["lw"] is not None:
            l_vel = np.clip(lw_pos - prev_state["lw"], -2.0, 2.0)
        if rw_pos is not None and prev_state["rw"] is not None:
            r_vel = np.clip(rw_pos - prev_state["rw"], -2.0, 2.0)
        if o_pos is not None and prev_state["obj"] is not None:
            obj_vel = np.clip(o_pos - prev_state["obj"], -2.0, 2.0)
        if obj_visible > 0.5 and prev_state["obj_vis"] > 0.5:
            d_min_dist = float(np.clip(min_w2o_dist - prev_state["min_dist"], -2.0, 2.0))

    l_speed = float(np.linalg.norm(l_vel))
    r_speed = float(np.linalg.norm(r_vel))
    if l_speed >= r_speed:
        max_w_speed = l_speed
        upward = float(-l_vel[1])
    else:
        max_w_speed = r_speed
        upward = float(-r_vel[1])
    obj_speed = float(np.linalg.norm(obj_vel))

    kinematics = np.array([
        l_vel[0], l_vel[1],
        r_vel[0], r_vel[1],
        max_w_speed,
        upward,
        obj_vel[0], obj_vel[1],
        obj_speed,
        d_min_dist,
        obj_above_sh,
    ], dtype=np.float32)  # 11

    feat = np.concatenate([pose_flat, spatial, kinematics], axis=0)  # 78
    state = {
        "lw": lw_pos,
        "rw": rw_pos,
        "obj": o_pos,
        "obj_vis": obj_visible,
        "min_dist": min_w2o_dist,
    }
    return feat, state


def encode_sequence_invariant(
    pboxes: np.ndarray,
    kps_seq: np.ndarray,
    obj_bboxes: np.ndarray,
    obj_valid: np.ndarray,
) -> np.ndarray:
    """Encode a T-frame trajectory of raw detections into (T, FEAT_DIM) features."""
    T = len(pboxes)
    feats = np.zeros((T, FEAT_DIM), dtype=np.float32)
    prev = None
    for t in range(T):
        ob = obj_bboxes[t] if obj_valid[t] > 0.5 else None
        feats[t], prev = encode_frame_invariant(pboxes[t], kps_seq[t], ob, prev)
    return feats


# ══════════════════════════════════════════════════════════════
# Lightweight Temporal HOI Head (~30K params)
# ══════════════════════════════════════════════════════════════
class DepthwiseTemporalBlock(nn.Module):
    """Residual depthwise-separable dilated 1D conv block."""
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.30):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(
            channels, channels, kernel_size=kernel_size,
            padding=padding, dilation=dilation, groups=channels,
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(8, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = self.dw(x)
        h = self.pw(h)
        h = self.norm(h)
        h = self.act(h)
        h = self.drop(h)
        return x + h


class HOIHead(nn.Module):
    """
    Lightweight Multi-Scale Depthwise 1D-TCN with Temporal Attention Pooling
    and Multiple Instance Learning (MIL) bag pooling support.

    Inputs:
      - (B, T, FEAT_DIM): single window per sample (live inference or standard training)
      - (B, K, T, FEAT_DIM): MIL bag of K sub-windows per clip (handles noisy
        3-second clip labels by attention/max pooling over sub-windows)
    Output:
      - (B, NUM_HOI) logits
    """
    def __init__(
        self,
        in_dim: int = FEAT_DIM,
        d_model: int = D_MODEL,
        num_classes: int = NUM_HOI,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.85),
        )
        self.tcn = nn.Sequential(
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=1, dropout=dropout),
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=2, dropout=dropout),
            DepthwiseTemporalBlock(d_model, kernel_size=3, dilation=4, dropout=dropout),
        )
        # Temporal attention pooling focuses on peak action frames inside a window
        self.attn_pool = nn.Linear(d_model, 1)
        # MIL sub-window attention pooling focuses on active sub-windows inside a 3s clip
        self.bag_attn = nn.Linear(d_model * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _encode_window(self, seq_feat: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(seq_feat)                        # (B, T, C)
        h = self.tcn(h.transpose(1, 2)).transpose(1, 2)   # (B, T, C)
        attn_w = F.softmax(self.attn_pool(h), dim=1)      # (B, T, 1)
        pooled_attn = (h * attn_w).sum(dim=1)             # (B, C)
        pooled_max = h.max(dim=1).values                  # (B, C)
        return torch.cat([pooled_attn, pooled_max], dim=1)  # (B, 2C)

    def forward(self, seq_feat: torch.Tensor) -> torch.Tensor:
        if seq_feat.dim() == 4:
            # MIL bag input: (B, K, T, F)
            B, K, T, F_dim = seq_feat.shape
            emb = self._encode_window(seq_feat.reshape(B * K, T, F_dim))  # (B*K, 2C)
            emb = emb.reshape(B, K, -1)                                   # (B, K, 2C)
            bag_w = F.softmax(self.bag_attn(emb), dim=1)                  # (B, K, 1)
            bag_attn = (emb * bag_w).sum(dim=1)                           # (B, 2C)
            bag_max = emb.max(dim=1).values                               # (B, 2C)
            fused = 0.5 * (bag_attn + bag_max)
            return self.classifier(fused)

        if seq_feat.dim() == 2:
            seq_feat = seq_feat.unsqueeze(1)  # (B, 1, F) fallback
        fused = self._encode_window(seq_feat)
        return self.classifier(fused)


# ══════════════════════════════════════════════════════════════
# Unified 1-Pass HOI Network (synced with hoi_pipeline.py & test_hoi.py)
# ══════════════════════════════════════════════════════════════
class LatestFrameCamera:
    """
    Background camera reader that continuously drains OpenCV's capture buffer
    and keeps only the most recent frame, eliminating multi-frame queue lag.
    """
    def __init__(self, camera_idx: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.cap = cv2.VideoCapture(camera_idx)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_idx}. Try changing the device index.")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ok: bool = False
        self._stopped: bool = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        while not self._stopped:
            ok, frame = self.cap.read()
            with self._lock:
                self._ok = ok
                if ok and frame is not None:
                    self._frame = frame
            if not ok:
                break

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self):
        self._stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


class OnePassHOINet(nn.Module):
    """
    Unified 1-pass inference & training module:
      - Frozen pretrained YOLO pose + object perception run IN PARALLEL at
        `imgsz=320` via a 2-worker ThreadPoolExecutor.
      - Rolling T-frame invariant feature buffer.
      - Lightweight Temporal 1D-TCN `HOIHead` (no hardcoded geometry/state-machine
        overrides).
    """
    def __init__(
        self,
        yolo_pose_path: str = "yolov8n-pose.pt",
        yolo_det_path:  str = "yolov8n.pt",
        imgsz:          int = YOLO_IMGSZ,
        seq_len:        int = SEQ_LEN,
        d_model:        int = D_MODEL,
        smooth_alpha:   float = 0.50,
        device:         Optional[str] = None,
    ):
        super().__init__()
        self.yolo_pose_path = yolo_pose_path
        self.yolo_det_path = yolo_det_path
        self.imgsz = imgsz
        self.seq_len = seq_len
        self.device_str = device or (
            "mps" if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.head = HOIHead(in_dim=FEAT_DIM, d_model=d_model, num_classes=NUM_HOI)
        self.smoother = TemporalSmoother(alpha=smooth_alpha)

        self._yolo_pose = None
        self._yolo_det = None
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._feat_buf: deque = deque(maxlen=seq_len)
        self._prev_state: Optional[dict] = None
        self._fidx = 0

    def close(self):
        self._pool.shutdown(wait=False)

    def _ensure_perception(self):
        if self._yolo_pose is not None and self._yolo_det is not None:
            return
        from ultralytics import YOLO
        print(f"[HOI] Loading frozen perception: {self.yolo_pose_path} + {self.yolo_det_path} (imgsz={self.imgsz}, parallel)")
        self._yolo_pose = YOLO(self.yolo_pose_path)
        self._yolo_det = YOLO(self.yolo_det_path)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        f_pose = self._pool.submit(
            self._yolo_pose, dummy, classes=[PERSON_CLS], conf=PERSON_CONF,
            imgsz=self.imgsz, verbose=False, device=self.device_str,
        )
        f_det = self._pool.submit(
            self._yolo_det, dummy, classes=OBJECT_CLASSES, conf=OBJECT_CONF,
            imgsz=self.imgsz, verbose=False, device=self.device_str,
        )
        f_pose.result()
        f_det.result()
        print("[HOI] Perception warmed up.")

    def reset_temporal_state(self):
        self._feat_buf.clear()
        self._prev_state = None
        self.smoother.reset()
        self._fidx = 0

    def forward(self, seq_feat: torch.Tensor) -> torch.Tensor:
        return self.head(seq_feat)

    @torch.no_grad()
    def predict(self, frame_bgr: np.ndarray, debug: bool = False) -> HOIResult:
        """Single-call frame-to-HOI prediction running pose & det in parallel."""
        self._ensure_perception()
        self.head.eval()
        self._fidx += 1
        H, W = frame_bgr.shape[:2]

        f_pose = self._pool.submit(
            self._yolo_pose,
            frame_bgr, classes=[PERSON_CLS], conf=PERSON_CONF,
            imgsz=self.imgsz, verbose=False, device=self.device_str,
        )
        f_det = self._pool.submit(
            self._yolo_det,
            frame_bgr, classes=OBJECT_CLASSES, conf=OBJECT_CONF,
            imgsz=self.imgsz, verbose=False, device=self.device_str,
        )
        pose_results = f_pose.result()
        det_results = f_det.result()

        if debug and self._fidx % 10 == 0:
            r0 = det_results[0]
            print(f"\n--- Frame {self._fidx} ---")
            if r0.boxes is not None and len(r0.boxes):
                for box in r0.boxes:
                    cid = int(box.cls[0])
                    conf = float(box.conf[0])
                    name = self._yolo_det.names.get(cid, str(cid))
                    print(f"  det cls={cid:3d} ({name:<20}) conf={conf:.2f}")
            else:
                print("  det: (no detections)")

        persons, obj_bbox = parse_yolo_pair(pose_results[0], det_results[0], H, W)

        if not persons:
            self._prev_state = None
            empty = {c: (1.0 if c == "no_interaction" else 0.0) for c in HOI_CLASSES}
            sm = self.smoother.update(empty)
            return HOIResult(
                hoi_class="no_interaction", confidence=round(sm["no_interaction"], 3),
                scores=sm, person_bbox=None, ball_bbox=obj_bbox,
                keypoints=None, frame_idx=self._fidx,
            )

        if obj_bbox is not None:
            ocx = (obj_bbox[0] + obj_bbox[2]) / 2.0
            ocy = (obj_bbox[1] + obj_bbox[3]) / 2.0
            person = min(persons, key=lambda p: _box_dist(p["bbox"], ocx, ocy))
        else:
            person = persons[0]

        pbox = person["bbox"]
        kps = person["kps"]

        feat, self._prev_state = encode_frame_invariant(pbox, kps, obj_bbox, self._prev_state)
        self._feat_buf.append(feat)

        # Pad the start of the buffer by repeating the earliest available frame
        buf_list = list(self._feat_buf)
        if len(buf_list) < self.seq_len:
            pad = [buf_list[0]] * (self.seq_len - len(buf_list))
            buf_list = pad + buf_list

        seq_np = np.stack(buf_list, axis=0)  # (T, FEAT_DIM)
        head_device = next(self.head.parameters()).device
        seq_t = torch.from_numpy(seq_np).unsqueeze(0).to(head_device)
        logits = self.head(seq_t)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

        frame_scores = {c: float(probs[i]) for i, c in enumerate(HOI_CLASSES)}
        smoothed = self.smoother.update(frame_scores)
        best = max(smoothed, key=smoothed.get)

        return HOIResult(
            hoi_class=best,
            confidence=round(smoothed[best], 3),
            scores=smoothed,
            person_bbox=pbox,
            ball_bbox=obj_bbox,
            keypoints=kps,
            frame_idx=self._fidx,
        )

    def save_head(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "state_dict": self.head.state_dict(),
            "in_dim": self.head.in_dim,
            "d_model": self.head.d_model,
            "seq_len": self.seq_len,
            "classes": HOI_CLASSES,
        }, path)
        print(f"[HOI] HOI head saved → {path}")

    def load_head(self, path: str):
        try:
            ckpt = torch.load(path, map_location=self.device_str, weights_only=False)
            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            self.head.load_state_dict(state)
            print(f"[HOI] HOI head loaded ← {path}")
        except Exception as e:
            print(f"[HOI] Could not load HOI head ({path}): {e}")
            print("[HOI] Tip: retrain with `python test_hoi.py --train` for the new temporal head.")


class HOIDetector:
    """Backward-compatible wrapper around `OnePassHOINet` used by `test_hoi.py`."""
    def __init__(
        self,
        hoi_head_path: Optional[str] = None,
        yolo_path:     str = "yolov8n-pose.pt",
        device:        str = "cuda" if torch.cuda.is_available() else "cpu",
        conf:          float = 0.40,
        smooth_alpha:  float = 0.50,
    ):
        self.device = device
        self.conf = conf
        self.net = OnePassHOINet(
            yolo_pose_path=yolo_path,
            yolo_det_path="yolov8n.pt",
            smooth_alpha=smooth_alpha,
            device=device,
        ).to(device)
        self.net._ensure_perception()
        if hoi_head_path:
            self.net.load_head(hoi_head_path)
        else:
            print("[HOI] No HOI head weights given — using random weights.")
        self.head = self.net.head
        self.head.eval()
        print(f"[HOI] Ready on {device}.")

    def predict(self, frame_bgr: np.ndarray, debug: bool = False) -> HOIResult:
        return self.net.predict(frame_bgr, debug=debug)

    def reset(self):
        self.net.reset_temporal_state()

    def train_mode(self):
        self.head.train()

    def eval_mode(self):
        self.head.eval()

    def save_head(self, path: str):
        self.net.save_head(path)


def model_summary(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {model.__class__.__name__}: total={total:,} params  trainable={trainable:,}")


# ══════════════════════════════════════════════════════════════
# Clip Extraction, Caching & Sequence Augmentation
# ══════════════════════════════════════════════════════════════
def _discover_clips(data_root: str) -> List[Tuple[str, int, List[str]]]:
    """
    Discover clips under data/<class>/<clip_dir>/*.jpg.
    Returns list of (clip_key, label_idx, sorted_frame_paths).
    """
    root = Path(data_root)
    clips: List[Tuple[str, int, List[str]]] = []
    for lbl_idx, label in enumerate(HOI_CLASSES):
        lbl_dir = root / label
        if not lbl_dir.exists():
            continue
        # Group by parent directory (e.g. clip_0001_frames/)
        by_dir: Dict[Path, List[str]] = {}
        for fpath in sorted(lbl_dir.rglob("*.jpg")):
            by_dir.setdefault(fpath.parent, []).append(str(fpath))
        for cdir in sorted(by_dir.keys()):
            frames = sorted(by_dir[cdir])
            if len(frames) >= 2:
                clip_key = f"{label}__{cdir.name}"
                clips.append((clip_key, lbl_idx, frames))
    return clips


def _extract_or_load_clips(
    data_root: str,
    yolo_pose_path: str = "yolov8n-pose.pt",
    yolo_det_path: str = "yolov8n.pt",
    device: str = "cpu",
    force_reextract: bool = False,
) -> List[dict]:
    """
    Extract raw per-frame person bboxes, keypoints, and object bboxes using BOTH
    yolov8n-pose.pt and yolov8n.pt, and cache each clip to data/.hoi_cache/*.npz.
    """
    clips_meta = _discover_clips(data_root)
    if not clips_meta:
        return []

    cache_dir = Path(data_root) / ".hoi_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    yolo_pose = None
    yolo_det = None
    loaded: List[dict] = []
    to_extract = 0

    for clip_key, lbl_idx, frames in clips_meta:
        sig = hashlib.md5(f"{clip_key}:{len(frames)}".encode()).hexdigest()[:8]
        cache_path = cache_dir / f"{clip_key}_{sig}.npz"

        if cache_path.exists() and not force_reextract:
            arr = np.load(cache_path)
            pboxes_c = arr["pboxes"].astype(np.float32)
            kps_c = arr["kps"].astype(np.float32)
            obj_bboxes_c = arr["obj_bboxes"].astype(np.float32)
            obj_valid_c = arr["obj_valid"].astype(np.float32)
            feats_c = (
                arr["feats"].astype(np.float32)
                if "feats" in arr.files
                else encode_sequence_invariant(pboxes_c, kps_c, obj_bboxes_c, obj_valid_c)
            )
            loaded.append({
                "clip_key": clip_key,
                "label": int(lbl_idx),
                "pboxes": pboxes_c,
                "kps": kps_c,
                "obj_bboxes": obj_bboxes_c,
                "obj_valid": obj_valid_c,
                "feats": feats_c,
                "W": int(arr["W"]),
                "H": int(arr["H"]),
                "motion": arr["motion"].astype(np.float32),
            })
            continue

        if yolo_pose is None:
            from ultralytics import YOLO
            print(f"[Cache] Extracting pose + object trajectories into {cache_dir} (one-time)...")
            yolo_pose = YOLO(yolo_pose_path)
            yolo_det = YOLO(yolo_det_path)

        to_extract += 1
        N = len(frames)
        pboxes = np.zeros((N, 4), dtype=np.float32)
        kps_arr = np.zeros((N, NUM_KP, 3), dtype=np.float32)
        obj_bboxes = np.zeros((N, 4), dtype=np.float32)
        obj_valid = np.zeros((N,), dtype=np.float32)
        W_ref, H_ref = 640, 480

        for fi, fpath in enumerate(frames):
            frame = cv2.imread(fpath)
            if frame is None:
                continue
            H, W = frame.shape[:2]
            W_ref, H_ref = W, H
            pose_r = yolo_pose(
                frame, classes=[PERSON_CLS], conf=PERSON_CONF,
                imgsz=YOLO_IMGSZ, verbose=False, device=device,
            )[0]
            det_r = yolo_det(
                frame, classes=OBJECT_CLASSES, conf=OBJECT_CONF,
                imgsz=YOLO_IMGSZ, verbose=False, device=device,
            )[0]
            persons, obj_bbox = parse_yolo_pair(pose_r, det_r, H, W)
            if persons:
                if obj_bbox is not None:
                    ocx = (obj_bbox[0] + obj_bbox[2]) / 2.0
                    ocy = (obj_bbox[1] + obj_bbox[3]) / 2.0
                    person = min(persons, key=lambda p: _box_dist(p["bbox"], ocx, ocy))
                else:
                    person = persons[0]
                pboxes[fi] = person["bbox"]
                kps_arr[fi] = person["kps"]
            else:
                pboxes[fi] = np.array([0, 0, W, H], dtype=np.float32)

            if obj_bbox is not None:
                obj_bboxes[fi] = obj_bbox
                obj_valid[fi] = 1.0

        # Compute per-frame motion energy (wrist + object speed) for motion-aware sampling
        seq_feats = encode_sequence_invariant(pboxes, kps_arr, obj_bboxes, obj_valid)
        # indices 71 (max_w_speed), 75 (obj_speed), 76 (|d_min_dist|)
        motion = seq_feats[:, 71] + seq_feats[:, 75] + np.abs(seq_feats[:, 76])

        np.savez_compressed(
            cache_path,
            pboxes=pboxes,
            kps=kps_arr,
            obj_bboxes=obj_bboxes,
            obj_valid=obj_valid,
            feats=seq_feats.astype(np.float32),
            W=np.int32(W_ref),
            H=np.int32(H_ref),
            motion=motion.astype(np.float32),
        )
        loaded.append({
            "clip_key": clip_key,
            "label": int(lbl_idx),
            "pboxes": pboxes,
            "kps": kps_arr,
            "obj_bboxes": obj_bboxes,
            "obj_valid": obj_valid,
            "feats": seq_feats.astype(np.float32),
            "W": W_ref,
            "H": H_ref,
            "motion": motion.astype(np.float32),
        })
        if to_extract % 10 == 0:
            print(f"  [Cache] Extracted {to_extract} clips so far...")

    if to_extract > 0:
        print(f"[Cache] Finished extracting {to_extract} new clips ({len(loaded)} total).")
    return loaded


def _augment_raw_window(
    pboxes: np.ndarray,
    kps: np.ndarray,
    obj_bboxes: np.ndarray,
    obj_valid: np.ndarray,
    W: int,
    H: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sequence-consistent geometric & detection-dropout augmentations:
      - 50% horizontal mirror flip (with COCO left/right keypoint swap)
      - Random slight 2D rotation (±10°) & scale jitter (0.9–1.1) around clip center
      - Keypoint & bbox Gaussian jitter
      - Random object / wrist dropout to simulate motion blur / missed detections
    """
    pboxes = pboxes.copy()
    kps = kps.copy()
    obj_bboxes = obj_bboxes.copy()
    obj_valid = obj_valid.copy()
    T = len(pboxes)

    # 1) Horizontal flip (doubles effective data & prevents handedness overfitting)
    if random.random() < 0.5:
        pboxes[:, [0, 2]] = W - pboxes[:, [2, 0]]
        obj_bboxes[:, [0, 2]] = W - obj_bboxes[:, [2, 0]]
        vis = kps[:, :, 2] > 0.05
        kps[:, :, 0] = np.where(vis, W - kps[:, :, 0], kps[:, :, 0])
        for li, ri in KP_FLIP_PAIRS:
            tmp = kps[:, li, :].copy()
            kps[:, li, :] = kps[:, ri, :]
            kps[:, ri, :] = tmp

    # 2) Small consistent 2D rotation (±10 deg) + scale jitter around mean person center
    if random.random() < 0.7:
        angle = math.radians(random.uniform(-10.0, 10.0))
        sc = random.uniform(0.90, 1.10)
        ca, sa = math.cos(angle) * sc, math.sin(angle) * sc
        cx0 = float(np.mean((pboxes[:, 0] + pboxes[:, 2]) / 2.0))
        cy0 = float(np.mean((pboxes[:, 1] + pboxes[:, 3]) / 2.0))

        dx = kps[:, :, 0] - cx0
        dy = kps[:, :, 1] - cy0
        vis = kps[:, :, 2] > 0.05
        kps[:, :, 0] = np.where(vis, cx0 + ca * dx - sa * dy, kps[:, :, 0])
        kps[:, :, 1] = np.where(vis, cy0 + sa * dx + ca * dy, kps[:, :, 1])

        # Rotate object centers and scale sizes
        ocx = (obj_bboxes[:, 0] + obj_bboxes[:, 2]) / 2.0
        ocy = (obj_bboxes[:, 1] + obj_bboxes[:, 3]) / 2.0
        ow = (obj_bboxes[:, 2] - obj_bboxes[:, 0]) * sc
        oh = (obj_bboxes[:, 3] - obj_bboxes[:, 1]) * sc
        odx, ody = ocx - cx0, ocy - cy0
        nocx = cx0 + ca * odx - sa * ody
        nocy = cy0 + sa * odx + ca * ody
        obj_bboxes[:, 0] = nocx - ow / 2.0
        obj_bboxes[:, 2] = nocx + ow / 2.0
        obj_bboxes[:, 1] = nocy - oh / 2.0
        obj_bboxes[:, 3] = nocy + oh / 2.0

    # 3) Keypoint & object Gaussian noise
    kp_noise = np.random.normal(0.0, 2.5, size=(T, NUM_KP, 2)).astype(np.float32)
    vis = (kps[:, :, 2:3] > 0.15).astype(np.float32)
    kps[:, :, :2] += kp_noise * vis
    obj_bboxes += np.random.normal(0.0, 2.0, size=obj_bboxes.shape).astype(np.float32)

    # 4) Detection dropout (1–4 frames) to simulate motion blur / momentary YOLO misses
    if random.random() < 0.25 and T >= 4:
        drop_len = random.randint(1, min(4, T // 3))
        start = random.randint(0, T - drop_len)
        obj_valid[start:start + drop_len] = 0.0
    if random.random() < 0.20 and T >= 4:
        wr = random.choice([9, 10])
        drop_len = random.randint(1, min(4, T // 3))
        start = random.randint(0, T - drop_len)
        kps[start:start + drop_len, wr, 2] = 0.0

    return pboxes, kps, obj_bboxes, obj_valid


def _active_motion_bounds(motion: np.ndarray, min_span: int) -> Tuple[int, int]:
    """
    Trim idle start/end frames of a 3s dynamic clip around its peak motion region.
    Returns inclusive-exclusive [lo, hi) frame bounds guaranteed to be >= min_span.
    """
    n = len(motion)
    if n <= min_span or float(motion.max()) <= 1e-4:
        return 0, n
    win = min(min_span, n)
    energy = np.convolve(motion, np.ones(win, dtype=np.float32) / win, mode="valid")
    peak_start = int(np.argmax(energy))
    peak_center = peak_start + win // 2
    half_keep = max(min_span, int(round(win * 1.4)))
    lo = max(0, peak_center - half_keep)
    hi = min(n, peak_center + half_keep)
    if hi - lo < min_span:
        lo = max(0, min(lo, n - min_span))
        hi = min(n, lo + min_span)
    return lo, hi


def _sample_window_indices(
    n_frames: int,
    seq_len: int,
    motion: np.ndarray,
    label: int,
    train: bool,
    window_idx: int = 0,
    windows_per_clip: int = 1,
) -> np.ndarray:
    """
    Select `seq_len` frame indices from a clip:
      - Trims idle start/end frames for dynamic classes (`throwing`, `catching`)
        around peak wrist/object motion.
      - During training: random speed perturbation (0.75x–1.25x) and motion-biased
        random start offsets.
      - During validation: deterministic evenly-spaced / peak-centered windows.
    """
    if n_frames <= 1:
        return np.zeros(seq_len, dtype=np.int64)

    lo, hi = (
        _active_motion_bounds(motion, seq_len)
        if label in DYNAMIC_CLASSES
        else (0, n_frames)
    )
    sub_n = hi - lo
    sub_motion = motion[lo:hi]

    if train:
        speed = random.uniform(0.75, 1.25)
        span = max(2, int(round(seq_len * speed)))
        span = min(span, sub_n)

        if label in DYNAMIC_CLASSES and sub_n > span and float(sub_motion.max()) > 1e-4:
            kernel = np.ones(span, dtype=np.float32) / span
            energy = np.convolve(sub_motion, kernel, mode="valid")
            probs = (energy + 1e-4) ** 2
            probs /= probs.sum()
            start = lo + int(np.random.choice(len(probs), p=probs))
        else:
            start = lo + random.randint(0, max(0, sub_n - span))

        idxs = np.linspace(start, min(n_frames - 1, start + span - 1), seq_len)
        return np.round(idxs).astype(np.int64)

    # Deterministic validation sampling
    span = min(seq_len, sub_n)
    if label in DYNAMIC_CLASSES and sub_n > span and float(sub_motion.max()) > 1e-4:
        kernel = np.ones(span, dtype=np.float32) / span
        energy = np.convolve(sub_motion, kernel, mode="valid")
        peak_start = lo + int(np.argmax(energy))
        if windows_per_clip == 1:
            start = peak_start
        else:
            offset = (window_idx - windows_per_clip // 2) * max(1, span // 3)
            start = int(np.clip(peak_start + offset, lo, hi - span))
    else:
        max_start = max(0, sub_n - span)
        if windows_per_clip <= 1:
            start = lo + max_start // 2
        else:
            start = lo + int(round(window_idx * max_start / (windows_per_clip - 1)))

    idxs = np.linspace(start, min(n_frames - 1, start + span - 1), seq_len)
    return np.round(idxs).astype(np.int64)


# ══════════════════════════════════════════════════════════════
# Dataset & Loss
# ══════════════════════════════════════════════════════════════
class HOIDataset(torch.utils.data.Dataset):
    """
    Clip-level temporal sequence dataset:
      - Uses BOTH yolov8n-pose.pt and yolov8n.pt (cached in data/.hoi_cache/).
      - Stratified clip-level split (`split="train" | "val" | "all"`), with optional
        `k_folds` / `fold_idx` for GroupKFold cross-validation.
      - Supports single-window mode (`bag_size=1`, shape `[T, FEAT_DIM]`) or
        Multiple Instance Learning mode (`bag_size>1`, shape `[K, T, FEAT_DIM]`).
    """
    def __init__(
        self,
        data_root:        str = "data",
        split:            str = "train",
        val_ratio:        float = 0.20,
        k_folds:          Optional[int] = None,
        fold_idx:         int = 0,
        seq_len:          int = SEQ_LEN,
        windows_per_clip: int = 6,
        bag_size:         int = 3,
        seed:             int = 42,
        yolo_path:        str = "yolov8n-pose.pt",
        yolo_det_path:    str = "yolov8n.pt",
        device:           str = "cpu",
        force_reextract:  bool = False,
        **kwargs,
    ):
        self.split = split
        self.seq_len = seq_len
        self.bag_size = max(1, int(bag_size))
        self.train_mode = (split == "train")
        self.windows_per_clip = windows_per_clip if self.train_mode else 1

        all_clips = _extract_or_load_clips(
            data_root=data_root,
            yolo_pose_path=yolo_path,
            yolo_det_path=yolo_det_path,
            device=device,
            force_reextract=force_reextract,
        )

        # Deterministic stratified split by clip_id (never splits frames of same clip!)
        rng = random.Random(seed)
        by_class: Dict[int, List[dict]] = {i: [] for i in range(NUM_HOI)}
        for c in all_clips:
            by_class[c["label"]].append(c)

        selected: List[dict] = []
        for cls_idx in range(NUM_HOI):
            cls_clips = list(by_class[cls_idx])
            rng.shuffle(cls_clips)
            if split == "all" or len(cls_clips) <= 1:
                selected.extend(cls_clips)
            elif k_folds is not None and k_folds > 1:
                # Stratified GroupKFold by clip
                fold_val = [c for i, c in enumerate(cls_clips) if i % k_folds == (fold_idx % k_folds)]
                fold_tr = [c for i, c in enumerate(cls_clips) if i % k_folds != (fold_idx % k_folds)]
                if not fold_val:
                    fold_val, fold_tr = cls_clips[:1], cls_clips[1:]
                selected.extend(fold_val if split == "val" else fold_tr)
            else:
                n_val = max(1, int(round(len(cls_clips) * val_ratio)))
                if split == "val":
                    selected.extend(cls_clips[:n_val])
                else:
                    selected.extend(cls_clips[n_val:])

        self.clips = selected
        counts = ", ".join(
            f"{HOI_CLASSES[i]}:{sum(1 for c in self.clips if c['label'] == i)}"
            for i in range(NUM_HOI)
        )
        print(
            f"[Dataset:{split}] {len(self.clips)} clips × {self.windows_per_clip} samples "
            f"(bag_size={self.bag_size}) = {len(self)} items  ({counts})"
        )

    def class_counts(self) -> np.ndarray:
        counts = np.zeros(NUM_HOI, dtype=np.float32)
        for c in self.clips:
            counts[c["label"]] += 1.0
        return counts

    def __len__(self) -> int:
        return len(self.clips) * self.windows_per_clip

    def _build_one_window(self, clip: dict, win_idx: int, total_wins: int) -> np.ndarray:
        idxs = _sample_window_indices(
            n_frames=len(clip["pboxes"]),
            seq_len=self.seq_len,
            motion=clip["motion"],
            label=clip["label"],
            train=self.train_mode,
            window_idx=win_idx,
            windows_per_clip=total_wins,
        )
        if not self.train_mode and "feats" in clip:
            # Fast path: use precomputed cached (N_frames, FEAT_DIM) on validation
            return clip["feats"][idxs].copy()

        pboxes = clip["pboxes"][idxs]
        kps = clip["kps"][idxs]
        obj_bboxes = clip["obj_bboxes"][idxs]
        obj_valid = clip["obj_valid"][idxs]
        if self.train_mode:
            pboxes, kps, obj_bboxes, obj_valid = _augment_raw_window(
                pboxes, kps, obj_bboxes, obj_valid, clip["W"], clip["H"]
            )
        return encode_sequence_invariant(pboxes, kps, obj_bboxes, obj_valid)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        clip = self.clips[idx // self.windows_per_clip]
        win_idx = idx % self.windows_per_clip
        label = clip["label"]

        if self.bag_size <= 1:
            seq_feat = self._build_one_window(clip, win_idx, self.windows_per_clip)
            return torch.from_numpy(seq_feat), torch.tensor(label, dtype=torch.long)

        # MIL bag: K sub-windows per clip -> (K, T, FEAT_DIM)
        bag = np.stack(
            [self._build_one_window(clip, k, self.bag_size) for k in range(self.bag_size)],
            axis=0,
        )
        return torch.from_numpy(bag), torch.tensor(label, dtype=torch.long)


class HOILoss(nn.Module):
    def __init__(self, class_weights: Optional[torch.Tensor] = None, label_smoothing: float = 0.08):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.ce(logits, labels)


def _macro_f1(preds: np.ndarray, labels: np.ndarray, num_classes: int = NUM_HOI) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2.0 * tp / denom)
    return float(np.mean(f1s)) if f1s else 0.0


# ══════════════════════════════════════════════════════════════
# Trainer & Training Entrypoint
# ══════════════════════════════════════════════════════════════
class HOITrainer:
    """Trainer for `OnePassHOINet` / `HOIHead` with clip-level validation & early stopping."""
    def __init__(
        self,
        model:           nn.Module,
        lr:              float = 1e-3,
        weight_decay:    float = 1e-2,
        label_smoothing: float = 0.08,
        device:          str = "cpu",
        checkpoint_dir:  str = "checkpoints",
        class_weights:   Optional[torch.Tensor] = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        cw = class_weights.to(device) if class_weights is not None else None
        self.criterion = HOILoss(class_weights=cw, label_smoothing=label_smoothing).to(device)
        head_params = model.head.parameters() if hasattr(model, "head") else model.parameters()
        self.optimizer = torch.optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)

    def save(self, path: str):
        if hasattr(self.model, "save_head"):
            self.model.save_head(path)
        else:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        if hasattr(self.model, "load_head"):
            self.model.load_head(path)
        else:
            self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=False))

    @torch.no_grad()
    def evaluate(self, val_loader) -> Tuple[float, float, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []
        for seq_x, labels in val_loader:
            seq_x = seq_x.to(self.device)
            labels = labels.to(self.device)
            logits = self.model(seq_x)
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        if not all_labels:
            return 0.0, 0.0, 0.0
        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_labels)
        avg_loss = total_loss / max(len(targets), 1)
        acc = float((preds == targets).mean())
        f1 = _macro_f1(preds, targets)
        return avg_loss, acc, f1

    def train(
        self,
        train_loader,
        val_loader=None,
        epochs: int = 40,
        save_path: Optional[str] = None,
        patience: int = 12,
    ):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(epochs, 1))
        best_metric = -1.0
        no_improve = 0
        out_path = save_path or os.path.join(self.checkpoint_dir, "hoi_head.pt")

        for epoch in range(epochs):
            self.model.train()
            total_loss = correct = total = 0
            for seq_x, labels in train_loader:
                seq_x = seq_x.to(self.device)
                labels = labels.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(seq_x)
                loss = self.criterion(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                total_loss += loss.item() * len(labels)
                correct += int((logits.argmax(1) == labels).sum().item())
                total += len(labels)

            scheduler.step()
            tr_loss = total_loss / max(total, 1)
            tr_acc = correct / max(total, 1)
            lr_now = self.optimizer.param_groups[0]["lr"]

            if val_loader is not None and len(val_loader) > 0:
                val_loss, val_acc, val_f1 = self.evaluate(val_loader)
                print(
                    f"Epoch {epoch+1:03d}/{epochs}  "
                    f"train_loss={tr_loss:.4f} acc={tr_acc:.2%}  |  "
                    f"val_loss={val_loss:.4f} acc={val_acc:.2%} macro_f1={val_f1:.3f}  "
                    f"lr={lr_now:.2e}"
                )
                if val_f1 > best_metric:
                    best_metric = val_f1
                    no_improve = 0
                    self.save(out_path)
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"[Train] Early stopping at epoch {epoch+1} (best val macro_f1={best_metric:.3f}).")
                        break
            else:
                print(
                    f"Epoch {epoch+1:03d}/{epochs}  "
                    f"train_loss={tr_loss:.4f} acc={tr_acc:.2%}  lr={lr_now:.2e}"
                )
                if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                    self.save(out_path)

        print(f"\n[Train] Done. Best checkpoint: {out_path} (best val macro_f1={best_metric:.3f})")
        return self.model


def train_hoi_head(
    data_root:  str   = "data",
    save_path:  str   = "checkpoints/hoi_head.pt",
    epochs:     int   = 40,
    batch_size: int   = 16,
    lr:         float = 1e-3,
    device:     str   = "cpu",
    yolo_path:  str   = "yolov8n-pose.pt",
):
    train_ds = HOIDataset(
        data_root=data_root, split="train", val_ratio=0.20,
        seq_len=SEQ_LEN, windows_per_clip=6,
        yolo_path=yolo_path, device=device,
    )
    val_ds = HOIDataset(
        data_root=data_root, split="val", val_ratio=0.20,
        seq_len=SEQ_LEN, windows_per_clip=3,
        yolo_path=yolo_path, device=device,
    )
    if len(train_ds) == 0:
        print("[Train] No data found. Run data_collector.py first.")
        return None

    # Automatic inverse-frequency class weights from clip counts
    counts = train_ds.class_counts()
    inv = np.where(counts > 0, counts.sum() / (NUM_HOI * np.maximum(counts, 1.0)), 1.0)
    class_weights = torch.tensor(inv, dtype=torch.float32)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0,
    )

    net = OnePassHOINet(yolo_pose_path=yolo_path, device=device).to(device)
    model_summary(net.head)
    print(f"[Train] {epochs} epochs  device={device}  class_weights={np.round(inv, 2).tolist()}\n")

    trainer = HOITrainer(
        net, lr=lr, weight_decay=1e-2, device=device,
        checkpoint_dir=os.path.dirname(save_path) or "checkpoints",
        class_weights=class_weights,
    )
    trainer.train(train_loader, val_loader=val_loader, epochs=epochs, save_path=save_path)
    return net.head


# ══════════════════════════════════════════════════════════════
# Visualization
# ══════════════════════════════════════════════════════════════
def draw_results(frame: np.ndarray, result: HOIResult, fps: float = 0.0) -> np.ndarray:
    out = frame.copy()
    cls = result.hoi_class
    color = COLORS.get(cls, (180, 180, 180))
    H, W = out.shape[:2]

    if result.ball_bbox is not None:
        x1, y1, x2, y2 = result.ball_bbox.astype(int)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W, x2); y2 = min(H, y2)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(out, (x1, y1), (x2, y2), COLORS["ball"], 2)
            cv2.putText(out, "object", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS["ball"], 2, cv2.LINE_AA)

    if result.person_bbox is not None:
        x1, y1, x2, y2 = result.person_bbox.astype(int)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W, x2); y2 = min(H, y2)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            bg_y = max(y1 - 24, 0)
            cv2.rectangle(out, (x1, bg_y), (x2, bg_y + 22), color, -1)
            cv2.putText(out, f"person  [{cls}]", (x1 + 4, bg_y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    if result.keypoints is not None:
        kps = result.keypoints
        for i, j in SKELETON_EDGES:
            xi, yi, ci = kps[i]; xj, yj, cj = kps[j]
            if ci > 0.25 and cj > 0.25:
                cv2.line(out, (int(xi), int(yi)), (int(xj), int(yj)),
                         COLORS["skeleton"], 1, cv2.LINE_AA)
        for k in range(NUM_KP):
            x, y, c = kps[k]
            if c > 0.25:
                kc = COLORS["wrist"] if k in (9, 10) else (80, 220, 80)
                cv2.circle(out, (int(x), int(y)), 4, kc, -1)

    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (W, 58), (15, 15, 15), -1)
    cv2.addWeighted(ov, 0.72, out, 0.28, 0, out)
    cv2.putText(out, cls.replace("_", " ").upper(),
                (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
    cv2.putText(out, f"conf {result.confidence:.0%}  |  FPS {fps:.1f}",
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 190, 190), 1, cv2.LINE_AA)

    bx = W - 170
    for i, (c, v) in enumerate(sorted(result.scores.items(), key=lambda t: -t[1])):
        by0 = 8 + i * 22
        cv2.rectangle(out, (bx, by0), (bx + int(v * 148), by0 + 14),
                      COLORS.get(c, (120, 120, 120)), -1)
        cv2.putText(out, f"{c:<16} {v:.2f}", (bx - 2, by0 + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (220, 220, 220), 1)
    return out

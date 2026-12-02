"""Shared helpers: paths, label IO, box math and the distance model."""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VIDEOS = DATA / "videos"
FRAMES = DATA / "frames"
LABELS = DATA / "labels"          # json per clip: {frame_name: [[x1,y1,x2,y2,conf,src], ...]}
TRAIN_CLIPS = ["trainA", "trainB", "trainC", "trainD"]
EVAL_CLIP = "eval"

# --------------------------------------------------------------------------------------
# Distance model (pinhole).  All Pexels clips are consumer-drone footage; we assume a
# DJI-style 24 mm-equivalent lens -> horizontal FOV 2*atan(18/24) = 73.7 deg.
# A vehicle of real length L that spans l pixels in an image whose LONG side is W sits at
#     d = f_px * L / l,   f_px = (W/2) / tan(HFOV/2)
# (HFOV is the FOV across the sensor's long side; the eval clip is shot in portrait
# 2160x3840, so for it the long side is the image height.)
# We use L = 4.5 m (typical passenger car) and l = the longer side of the box, measured
# in pixels of the stored frame (long side downscaled to 1920).
# --------------------------------------------------------------------------------------
HFOV_DEG = 73.7
CAR_LEN_M = 4.5
BANDS = {"0-200m": (0.0, 200.0), "200-400m": (200.0, 400.0)}


def focal_px(img_long: int, hfov_deg: float = HFOV_DEG) -> float:
    return (img_long / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def box_distance(box, img_long: int) -> float:
    """Distance (m) of a box [x1,y1,x2,y2,...] in an image whose long side is img_long px."""
    l = max(box[2] - box[0], box[3] - box[1], 1e-3)
    return focal_px(img_long) * CAR_LEN_M / l


def band_of(dist: float):
    for name, (lo, hi) in BANDS.items():
        if lo <= dist < hi:
            return name
    return None  # > 400 m: outside both bands


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between two sets of xyxy boxes, shapes (N,4) and (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)[:, :4]
    b = np.asarray(b, dtype=np.float32)[:, :4]
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_json(p):
    return json.loads(Path(p).read_text())


def save_json(obj, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1))


def frame_meta(clip):
    """meta.json written by extract_frames.py: fps, sampled stride, size, frame list."""
    m = load_json(FRAMES / clip / "meta.json")
    m["long"] = max(m["w"], m["h"])
    return m

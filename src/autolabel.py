"""Step 2 - pre-label every extracted frame with general pretrained models.

Two labellers, both trained on general (non-aerial) data, so rule 3 holds:
  * YOLO11x (COCO)            - classes car / motorcycle / bus / truck
  * YOLO-World v2-x (open-vocabulary, prompts "car", "truck", "bus", "van")
Both are run SAHI-style: one pass on the full frame plus a pass on overlapping
640x640 tiles upsampled to 1280, because distant vehicles are only ~10-20 px wide
and COCO models miss them at native scale.  Per model the passes are merged with
class-agnostic NMS; the two models are then fused by IoU matching:
    matched in both models -> src="both"   (conf-weighted average box)
    only one model         -> src="yolo"/"world"
Nothing is thrown away here except very low confidence boxes; deciding what is
real is the job of clean_labels.py.  Output: data/labels/raw/<clip>.json
"""
import argparse

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from tqdm import tqdm
from ultralytics import YOLO, YOLOWorld

from common import EVAL_CLIP, FRAMES, LABELS, ROOT, TRAIN_CLIPS, frame_meta, iou_matrix, save_json

COCO_VEHICLES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
WORLD_PROMPTS = ["car", "truck", "bus", "van"]
TILE, OVERLAP, TILE_IMGSZ, FULL_IMGSZ = 640, 160, 1280, 1920


def tiles(w, h):
    xs = list(range(0, max(w - TILE, 0) + 1, TILE - OVERLAP))
    ys = list(range(0, max(h - TILE, 0) + 1, TILE - OVERLAP))
    if xs[-1] + TILE < w:
        xs.append(w - TILE)
    if ys[-1] + TILE < h:
        ys.append(h - TILE)
    return [(x, y) for y in ys for x in xs]


def run_model(model, img, conf, classes):
    h, w = img.shape[:2]
    boxes = []
    r = model.predict(img, imgsz=FULL_IMGSZ, conf=conf, classes=classes, verbose=False, half=True)[0]
    boxes.append(np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()])
    offs = tiles(w, h)
    crops = [img[y:y + TILE, x:x + TILE] for x, y in offs]
    rs = model.predict(crops, imgsz=TILE_IMGSZ, conf=conf, classes=classes, verbose=False, half=True)
    for (x, y), r in zip(offs, rs):
        b = r.boxes.xyxy.cpu().numpy()
        if len(b) == 0:
            continue
        # drop boxes cut by an interior tile border: the neighbouring tile sees them whole
        m = np.ones(len(b), bool)
        if x > 0:
            m &= b[:, 0] > 2
        if y > 0:
            m &= b[:, 1] > 2
        if x + TILE < w:
            m &= b[:, 2] < TILE - 2
        if y + TILE < h:
            m &= b[:, 3] < TILE - 2
        b = b[m] + np.array([x, y, x, y])
        boxes.append(np.c_[b, r.boxes.conf.cpu().numpy()[m]])
    b = np.concatenate(boxes) if boxes else np.zeros((0, 5))
    if len(b) == 0:
        return b
    keep = nms(torch.tensor(b[:, :4]).float(), torch.tensor(b[:, 4]).float(), 0.5).numpy()
    b = b[keep]
    # remove boxes almost fully contained in a bigger, more confident one (tile fragments)
    out = []
    for i in np.argsort(-b[:, 4]):
        bi = b[i]
        area = (bi[2] - bi[0]) * (bi[3] - bi[1])
        dup = False
        for o in out:
            ix = max(0, min(bi[2], o[2]) - max(bi[0], o[0])) * max(0, min(bi[3], o[3]) - max(bi[1], o[1]))
            if ix > 0.8 * area:
                dup = True
                break
        if not dup:
            out.append(bi)
    return np.array(out)


def fuse(a, b, thr=0.5):
    """Fuse boxes of two models. Returns list of [x1,y1,x2,y2,conf,src]."""
    res = []
    iou = iou_matrix(a, b)
    used_a, used_b = set(), set()
    while iou.size and iou.max() >= thr:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        wa, wb = a[i, 4], b[j, 4]
        box = (a[i, :4] * wa + b[j, :4] * wb) / (wa + wb)
        res.append([*map(float, box), float(max(wa, wb)), "both"])
        used_a.add(i), used_b.add(j)
        iou[i, :] = 0
        iou[:, j] = 0
    res += [[*map(float, a[i, :4]), float(a[i, 4]), "yolo"] for i in range(len(a)) if i not in used_a]
    res += [[*map(float, b[j, :4]), float(b[j, 4]), "world"] for j in range(len(b)) if j not in used_b]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=TRAIN_CLIPS + [EVAL_CLIP])
    ap.add_argument("--conf", type=float, default=0.10)
    a = ap.parse_args()
    yolo = YOLO(str(ROOT / "weights" / "yolo11x.pt"))
    world = YOLOWorld(str(ROOT / "weights" / "yolov8x-worldv2.pt"))
    world.set_classes(WORLD_PROMPTS)
    for clip in a.clips:
        meta = frame_meta(clip)
        out = {}
        for f in tqdm(meta["frames"], desc=clip):
            img = cv2.imread(str(FRAMES / clip / f["name"]))
            by = run_model(yolo, img, a.conf, COCO_VEHICLES)
            bw = run_model(world, img, a.conf, None)
            out[f["name"]] = fuse(by, bw)
        save_json(out, LABELS / "raw" / f"{clip}.json")
        n = sum(len(v) for v in out.values())
        print(clip, "raw boxes:", n)


if __name__ == "__main__":
    main()

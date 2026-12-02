"""Add RT-DETR-l (COCO pretrained, transformer detector) as a 3rd teacher to the
auto-labelling ensemble.

Runs RT-DETR-l SAHI-style (full frame + 640x640 overlapping tiles) on every frame,
saves its standalone detections to data/labels/raw_rtdetr/<clip>.json, and fuses
them into data/labels/raw/<clip>.json (which already holds YOLO11x + YOLO-Worldv2-x):
  * matched with "both"         -> "all3"  (3/3 models agree)
  * matched with "yolo"/"world" -> "both"  (2/3 models agree)
  * RT-DETR only                -> "rtdetr"
"""
import argparse

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from tqdm import tqdm
from ultralytics import RTDETR

from common import EVAL_CLIP, FRAMES, LABELS, ROOT, TRAIN_CLIPS, frame_meta, iou_matrix, load_json, save_json

COCO_VEHICLES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
TILE, OVERLAP, TILE_IMGSZ, FULL_IMGSZ = 640, 160, 640, 1280


def tiles(w, h):
    xs = list(range(0, max(w - TILE, 0) + 1, TILE - OVERLAP))
    ys = list(range(0, max(h - TILE, 0) + 1, TILE - OVERLAP))
    if xs[-1] + TILE < w:
        xs.append(w - TILE)
    if ys[-1] + TILE < h:
        ys.append(h - TILE)
    return [(x, y) for y in ys for x in xs]


def run_rtdetr(model, img, conf):
    h, w = img.shape[:2]
    boxes = []
    r = model.predict(img, imgsz=FULL_IMGSZ, conf=conf, classes=COCO_VEHICLES, verbose=False, half=True)[0]
    if len(r.boxes):
        boxes.append(np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()])
    offs = tiles(w, h)
    crops = [img[y:y + TILE, x:x + TILE] for x, y in offs]
    rs = model.predict(crops, imgsz=TILE_IMGSZ, conf=conf, classes=COCO_VEHICLES, verbose=False, half=True)
    for (x, y), r in zip(offs, rs):
        if len(r.boxes) == 0:
            continue
        b = r.boxes.xyxy.cpu().numpy()
        m = np.ones(len(b), bool)
        if x > 0:
            m &= b[:, 0] > 2
        if y > 0:
            m &= b[:, 1] > 2
        if x + TILE < w:
            m &= b[:, 2] < TILE - 2
        if y + TILE < h:
            m &= b[:, 3] < TILE - 2
        if m.any():
            b = b[m] + np.array([x, y, x, y])
            boxes.append(np.c_[b, r.boxes.conf.cpu().numpy()[m]])
    b = np.concatenate(boxes) if boxes else np.zeros((0, 5))
    if len(b) == 0:
        return b
    keep = nms(torch.tensor(b[:, :4]).float(), torch.tensor(b[:, 4]).float(), 0.5).numpy()
    b = b[keep]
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


def fuse_third(existing, dets_r, thr=0.5):
    """Fuse RT-DETR boxes (N,5) into existing list of [x1,y1,x2,y2,conf,src]."""
    if len(dets_r) == 0:
        return existing
    if len(existing) == 0:
        return [[*map(float, d[:4]), float(d[4]), "rtdetr"] for d in dets_r]
    ex_arr = np.array([e[:4] for e in existing], dtype=np.float32)
    iou = iou_matrix(ex_arr, dets_r[:, :4])
    res = [list(e) for e in existing]
    used_e, used_r = set(), set()
    while iou.size and iou.max() >= thr:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        we = res[i][4] * (2.0 if res[i][5] == "both" else 1.0)
        wr = float(dets_r[j, 4])
        box = (np.array(res[i][:4]) * we + dets_r[j, :4] * wr) / (we + wr)
        new_src = "all3" if res[i][5] == "both" else "both"
        res[i] = [*map(float, box), float(max(res[i][4], wr)), new_src]
        used_e.add(i)
        used_r.add(j)
        iou[i, :] = 0
        iou[:, j] = 0
    for j in range(len(dets_r)):
        if j not in used_r:
            res.append([*map(float, dets_r[j, :4]), float(dets_r[j, 4]), "rtdetr"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=TRAIN_CLIPS + [EVAL_CLIP])
    ap.add_argument("--conf", type=float, default=0.20)
    a = ap.parse_args()
    model = RTDETR(str(ROOT / "weights" / "rtdetr-l.pt"))
    for clip in a.clips:
        meta = frame_meta(clip)
        raw_path = LABELS / "raw" / f"{clip}.json"
        existing = load_json(raw_path)
        rt_out, fused = {}, {}
        for f in tqdm(meta["frames"], desc=f"rtdetr:{clip}"):
            img = cv2.imread(str(FRAMES / clip / f["name"]))
            br = run_rtdetr(model, img, a.conf)
            rt_out[f["name"]] = [[*map(float, d[:4]), float(d[4]), "rtdetr"] for d in br]
            fused[f["name"]] = fuse_third(existing[f["name"]], br)
        save_json(rt_out, LABELS / "raw_rtdetr" / f"{clip}.json")
        save_json(fused, raw_path)
        counts = {}
        for v in fused.values():
            for b in v:
                counts[b[5]] = counts.get(b[5], 0) + 1
        print(clip, "fused counts:", counts)


if __name__ == "__main__":
    main()

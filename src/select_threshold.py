"""Inference helpers + threshold selection on the validation split (training clips).

  python src/select_threshold.py --weights runs/tiny_p2/weights/best.pt
writes runs/<exp>/threshold.json, the ONLY place evaluate.py reads its
confidence threshold from.
"""
import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import FRAMES, LABELS, ROOT, TRAIN_CLIPS, frame_meta, load_json, save_json
from metrics import best_f1_threshold, operational_metrics, ap_band

IMGSZ = 960


def predict(model, clip, names, imgsz=IMGSZ, conf=0.001, batch=8):
    out = {}
    for i in range(0, len(names), batch):
        chunk = names[i:i + batch]
        imgs = [cv2.imread(str(FRAMES / clip / n)) for n in chunk]
        rs = model.predict(imgs, imgsz=imgsz, conf=conf, iou=0.6, max_det=300, verbose=False, half=True)
        for n, r in zip(chunk, rs):
            b = r.boxes
            out[n] = [[*map(float, xy), float(c)] for xy, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy())]
    return out


def val_frames(clip, dataset="data/yolo"):
    vd = ROOT / dataset / "images" / "val"
    return sorted(p.name for p in vd.glob(f"{clip}_*.jpg"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--holdout", default=None, help="CV fold: clip excluded from training/val")
    a = ap.parse_args()
    dataset = "data/yolo" if a.holdout is None else f"data/yolo_cv_{a.holdout}"
    model = YOLO(a.weights)
    names_all, gt_all, pr_all = [], {}, {}
    per_clip = {}
    clips = [c for c in TRAIN_CLIPS if c != a.holdout]
    for clip in clips:
        meta = frame_meta(clip)
        names = val_frames(clip, dataset)
        gt = load_json(LABELS / "clean" / f"{clip}.json")
        pr = predict(model, clip, names, a.imgsz)
        names_all += names
        gt_all.update({n: gt[n] for n in names})
        pr_all.update(pr)
        per_clip[clip] = (names, meta)
    w = frame_meta(clips[0])["long"]
    conf, f1, curve = best_f1_threshold(names_all, gt_all, pr_all, w)
    report = {"weights": a.weights, "imgsz": a.imgsz, "holdout": a.holdout, "conf": conf, "val_f1": f1,
              "f1_curve": curve,
              "val_mAP50": {b: ap_band(names_all, gt_all, pr_all, w, b) for b in [None, "0-200m", "200-400m"]},
              "val_per_clip": {}}
    report["val_mAP50"]["both"] = report["val_mAP50"].pop(None)
    for clip, (names, meta) in per_clip.items():
        report["val_per_clip"][clip] = operational_metrics(names, gt_all, pr_all, conf, meta["fps"], meta["long"])
    out = Path(a.weights).parents[1] / "threshold.json"
    save_json(report, out)
    print(json.dumps({k: v for k, v in report.items() if k != "f1_curve"}, indent=1))


if __name__ == "__main__":
    main()

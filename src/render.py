"""Visual outputs on the eval clip.

  results/frames/*.jpg   - eval frames, ground truth vs predictions:
                           green = TP (prediction), red = FP, yellow = missed GT (FN),
                           thin grey = GT beyond 400 m (not scored).
  results/eval_demo.mp4  - the detector run on every frame of the eval video
                           (native fps), boxes coloured by estimated range band.
"""
import argparse

import cv2
import numpy as np
from ultralytics import YOLO

from common import EVAL_CLIP, FRAMES, LABELS, ROOT, VIDEOS, band_of, box_distance, frame_meta, load_json
from metrics import match

RES = ROOT / "results"
COL_BAND = {"0-200m": (0, 220, 0), "200-400m": (0, 200, 255), None: (160, 160, 160)}


def draw_frames(names, gt, pr, conf, w, n=6):
    od = RES / "frames"
    od.mkdir(parents=True, exist_ok=True)
    pick = [names[int(i)] for i in np.linspace(0, len(names) - 1, n)]
    for name in pick:
        img = cv2.imread(str(FRAMES / EVAL_CLIP / name))
        g = gt[name]
        p = [x for x in pr[name] if x[4] >= conf]
        m = match(g, p)
        mg, mp = {i for i, _ in m}, {j for _, j in m}
        for i, b in enumerate(g):
            band = band_of(box_distance(b, w))
            if i not in mg:
                col, t = ((0, 255, 255), 2) if band else ((140, 140, 140), 1)
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, t)
        for j, b in enumerate(p):
            col = (0, 255, 0) if j in mp else (0, 0, 255)
            if j not in mp and band_of(box_distance(b, w)) is None:
                continue
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
        cv2.putText(img, f"{name}  green=TP  red=FP  yellow=missed GT  grey=GT>400m", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(str(od / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def demo_video(model, conf, imgsz, out_w=1280):
    cap = cv2.VideoCapture(str(VIDEOS / f"{EVAL_CLIP}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    meta = frame_meta(EVAL_CLIP)
    s_in = meta["w"] / W                       # model sees the same 1920-wide frames as in eval
    out_h = round(H * out_w / W)
    vw = cv2.VideoWriter(str(RES / "eval_demo_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if s_in < 1:
            img = cv2.resize(img, (meta["w"], meta["h"]), interpolation=cv2.INTER_AREA)
        r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False, half=True)[0]
        for b in r.boxes.xyxy.cpu().numpy():
            band = band_of(box_distance(b, meta["long"]))
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL_BAND[band], 2)
        img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
        cv2.putText(img, "green: 0-200 m   orange: 200-400 m   grey: >400 m", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        vw.write(img)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/tiny_p2_aifi")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    th = load_json(ROOT / a.run / "threshold.json")
    meta = frame_meta(EVAL_CLIP)
    names = [f["name"] for f in meta["frames"]]
    gt = load_json(LABELS / "clean" / f"{EVAL_CLIP}.json")
    pr = load_json(RES / "eval_predictions.json")
    draw_frames(names, gt, pr, th["conf"], meta["long"])
    if not a.no_video:
        demo_video(YOLO(th["weights"]), th["conf"], th["imgsz"])


if __name__ == "__main__":
    main()

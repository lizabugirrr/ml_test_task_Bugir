"""Visual audit of the labels: render contact sheets that a person (here: the AI
agent driving this repo, see README) looks at to find systematic labeller errors.

For each clip it writes to data/audit/<clip>/:
  frames_XX.jpg   - full frames: green = final label, red = baseline box the cleaner
                    removed, cyan = box added by interpolation, magenta = size-fixed,
                    with a 100-px grid so coordinates for manual edits can be read off.
  removed.jpg     - crops of the most confident boxes the cleaner removed
                    ("did we delete real cars?")
  weakest.jpg     - crops of the least supported boxes the cleaner kept
                    ("are we keeping junk?")
"""
import argparse
import random

import cv2
import numpy as np

from common import DATA, EVAL_CLIP, FRAMES, LABELS, TRAIN_CLIPS, frame_meta, iou_matrix, load_json

OUT = DATA / "audit"


def crop(img, b, size=96, pad=1.0):
    x1, y1, x2, y2 = b[:4]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(x2 - x1, y2 - y1) * (1 + pad) + 16
    h, w = img.shape[:2]
    a, c = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    bb, d = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    im = img[c:d, a:bb].copy()
    cv2.rectangle(im, (int(x1 - a), int(y1 - c)), (int(x2 - a), int(y2 - c)), (0, 255, 255), 1)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_NEAREST)


def sheet(crops, labels, cols=12):
    if not crops:
        return np.zeros((10, 10, 3), np.uint8)
    rows = (len(crops) + cols - 1) // cols
    s = crops[0].shape[0]
    out = np.zeros((rows * (s + 14), cols * s, 3), np.uint8)
    for i, (c, l) in enumerate(zip(crops, labels)):
        r, k = divmod(i, cols)
        out[r * (s + 14):r * (s + 14) + s, k * s:(k + 1) * s] = c
        cv2.putText(out, l, (k * s + 2, r * (s + 14) + s + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1)
    return out


def draw_grid(img, step=100):
    for x in range(0, img.shape[1], step):
        cv2.line(img, (x, 0), (x, img.shape[0]), (80, 80, 80), 1)
        cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    for y in range(0, img.shape[0], step):
        cv2.line(img, (0, y), (img.shape[1], y), (80, 80, 80), 1)
        cv2.putText(img, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)


def audit(clip, n_frames, base_conf, seed=0):
    meta = frame_meta(clip)
    raw = load_json(LABELS / "raw" / f"{clip}.json")
    clean = load_json(LABELS / "clean" / f"{clip}.json")
    od = OUT / clip
    od.mkdir(parents=True, exist_ok=True)
    names = [f["name"] for f in meta["frames"]]
    rnd = random.Random(seed)
    pick = sorted(rnd.sample(names, min(n_frames, len(names))))
    removed, weakest = [], []
    for name in names:
        fin = clean[name]
        base = [b for b in raw[name] if b[4] >= base_conf]
        iou = iou_matrix(np.array([b[:4] for b in base]).reshape(-1, 4), np.array([b[:4] for b in fin]).reshape(-1, 4))
        for i, b in enumerate(base):
            if iou.shape[1] == 0 or iou[i].max() < 0.5:
                removed.append((b[4], name, b))
        for b in fin:
            if b[5] not in ("both", "all3", "manual") and "both" not in b[5] and "all3" not in b[5]:
                weakest.append((b[4], name, b))
    for k, name in enumerate(pick):
        img = cv2.imread(str(FRAMES / clip / name))
        draw_grid(img)
        for c, n, b in removed:
            if n == name:
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
        for b in clean[name]:
            col = (255, 255, 0) if b[5] == "interp" else (255, 0, 255) if "fixed" in b[5] else (0, 255, 0)
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 1)
        cv2.putText(img, name, (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(od / f"frames_{k:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cache = {}

    def get(n):
        if n not in cache:
            cache[n] = cv2.imread(str(FRAMES / clip / n))
        return cache[n]

    removed.sort(key=lambda x: -x[0])
    weakest.sort(key=lambda x: x[0])
    for fname, items in (("removed.jpg", removed[:96]), ("weakest.jpg", weakest[:96])):
        crops = [crop(get(n), b) for _, n, b in items]
        labels = [f"{c:.2f} {b[5][:5]} {n.split('_')[1][:5]}" for c, n, b in items]
        cv2.imwrite(str(od / fname), sheet(crops, labels))
    print(clip, "removed:", len(removed), "weak kept:", len(weakest))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=TRAIN_CLIPS + [EVAL_CLIP])
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--base-conf", type=float, default=0.30)
    a = ap.parse_args()
    for c in a.clips:
        audit(c, a.frames, a.base_conf)

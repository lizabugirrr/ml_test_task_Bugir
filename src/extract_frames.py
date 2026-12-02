"""Pull frames out of the clips.

Training clips are sampled at --train-fps (default 5 fps): dense enough that the
label-cleaning tracker can link boxes between frames, sparse enough that we do not
store hundreds of near-identical images.  The eval clip is sampled at --eval-fps
(default 10 fps) because time-to-first-detection needs finer time resolution.
Frames whose long side exceeds --max-side are downscaled (4K -> 1920 long side) - the shipped detector
would never see 4K on the aircraft either.
"""
import argparse

import cv2

from common import EVAL_CLIP, FRAMES, TRAIN_CLIPS, VIDEOS, save_json


def extract(clip, target_fps, max_side):
    cap = cv2.VideoCapture(str(VIDEOS / f"{clip}.mp4"))
    assert cap.isOpened(), clip
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, round(fps / target_fps))
    scale = min(1.0, max_side / max(W, H))
    out = FRAMES / clip
    out.mkdir(parents=True, exist_ok=True)
    frames, i = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % stride == 0:
            if scale < 1:
                img = cv2.resize(img, (round(W * scale), round(H * scale)), interpolation=cv2.INTER_AREA)
            name = f"{clip}_{i:05d}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frames.append({"name": name, "src_idx": i, "t": i / fps})
        i += 1
    meta = {"clip": clip, "src_fps": fps, "src_frames": n, "src_w": W, "src_h": H, "stride": stride,
            "fps": fps / stride, "w": round(W * scale), "h": round(H * scale), "frames": frames}
    save_json(meta, out / "meta.json")
    print(f"{clip}: {W}x{H}@{fps:.2f} {n} frames ({n / fps:.1f}s) -> {len(frames)} frames @ {fps / stride:.2f} fps, "
          f"{meta['w']}x{meta['h']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-fps", type=float, default=5)
    ap.add_argument("--eval-fps", type=float, default=10)
    ap.add_argument("--max-side", type=int, default=1920)
    ap.add_argument("--clips", nargs="*", default=TRAIN_CLIPS + [EVAL_CLIP])
    a = ap.parse_args()
    for c in a.clips:
        extract(c, a.eval_fps if c.startswith("eval") else a.train_fps, a.max_side)

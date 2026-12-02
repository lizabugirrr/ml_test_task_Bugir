"""Build a YOLO-format dataset from cleaned labels.

  python src/build_dataset.py                    # main model: all 4 training clips
  python src/build_dataset.py --holdout trainB   # CV fold: trainB becomes the test clip

Split (rule 1 - test clips are never used for any decision):
  train : first 80 % of every training clip
  val   : last 20 % of every training clip, with a 1-second gap dropped in between
          so that val frames are not near-duplicates of the last train frames.
  test  : the held-out clip(s) - only used by evaluate.py
Val is what picks the checkpoint, the epoch count (early stopping) and the
confidence threshold.
"""
import argparse
import os
import shutil

from common import DATA, EVAL_CLIP, FRAMES, LABELS, TRAIN_CLIPS, frame_meta, load_json

VAL_FRAC, GAP_S = 0.2, 1.0


def write(root, split, clip, frame, boxes, w, h):
    img_dst = root / "images" / split / frame
    lbl_dst = root / "labels" / split / frame.replace(".jpg", ".txt")
    img_dst.parent.mkdir(parents=True, exist_ok=True)
    lbl_dst.parent.mkdir(parents=True, exist_ok=True)
    if not img_dst.exists():
        os.symlink(FRAMES / clip / frame, img_dst)
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b[:4]
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    lbl_dst.write_text("\n".join(lines))


def dataset_dir(holdout=None):
    return DATA / ("yolo" if holdout is None else f"yolo_cv_{holdout}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default=None, help="training clip to hold out (CV fold)")
    a = ap.parse_args()
    root = dataset_dir(a.holdout)
    if root.exists():
        shutil.rmtree(root)
    train_clips = [c for c in TRAIN_CLIPS if c != a.holdout]
    test_clips = [EVAL_CLIP] if a.holdout is None else [a.holdout]
    counts = {}
    for clip in train_clips + test_clips:
        meta, lab = frame_meta(clip), load_json(LABELS / "clean" / f"{clip}.json")
        T = meta["frames"][-1]["t"]
        t_val = T * (1 - VAL_FRAC)
        for f in meta["frames"]:
            if clip in test_clips:
                split = "test"
            elif f["t"] < t_val - GAP_S:
                split = "train"
            elif f["t"] >= t_val:
                split = "val"
            else:
                continue
            write(root, split, clip, f["name"], lab[f["name"]], meta["w"], meta["h"])
            c = counts.setdefault(f"{clip}/{split}", [0, 0])
            c[0] += 1
            c[1] += len(lab[f["name"]])
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: vehicle\n")
    print(root)
    for k, (n, b) in sorted(counts.items()):
        print(f"{k:16s} frames={n:4d} boxes={b}")


if __name__ == "__main__":
    main()

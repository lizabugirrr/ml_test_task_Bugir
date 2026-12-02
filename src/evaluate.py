"""Final measurement on the held-out eval clip.

Reads the confidence threshold and image size chosen on validation data from
runs/<exp>/threshold.json - there is deliberately no --conf flag.
Writes results/metrics.json, results/metrics.md and results/eval_predictions.json.
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from common import EVAL_CLIP, HFOV_DEG, CAR_LEN_M, LABELS, ROOT, box_distance, band_of, frame_meta, load_json, save_json
from metrics import IOU_THR, ap_band, operational_metrics
from select_threshold import predict

RES = ROOT / "results"


def gt_band_counts(gt, w):
    c = {"0-200m": 0, "200-400m": 0, ">400m": 0}
    for v in gt.values():
        for b in v:
            c[band_of(box_distance(b, w)) or ">400m"] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/tiny_p2_aifi")
    ap.add_argument("--clip", default=EVAL_CLIP)
    a = ap.parse_args()
    run = ROOT / a.run
    th = load_json(run / "threshold.json")
    if th.get("holdout") and th["holdout"] != a.clip:
        raise SystemExit(f"run {a.run} is a CV fold for {th['holdout']}, not {a.clip}")
    model = YOLO(th["weights"])
    meta = frame_meta(a.clip)
    names = [f["name"] for f in meta["frames"]]
    gt = load_json(LABELS / "clean" / f"{a.clip}.json")
    pr = predict(model, a.clip, names, th["imgsz"])
    w = meta["long"]
    ops = operational_metrics(names, gt, pr, th["conf"], meta["fps"], w)
    maps = {"both": ap_band(names, gt, pr, w, None),
            "0-200m": ap_band(names, gt, pr, w, "0-200m"), "200-400m": ap_band(names, gt, pr, w, "200-400m")}
    n_params = sum(p.numel() for p in model.model.parameters())
    res = {"clip": a.clip, "frames": len(names), "fps": meta["fps"], "duration_s": len(names) / meta["fps"],
           "conf": th["conf"], "imgsz": th["imgsz"], "iou_thr": IOU_THR, "params": n_params,
           "hfov_deg": HFOV_DEG, "car_len_m": CAR_LEN_M, "gt_boxes_per_band": gt_band_counts(gt, w),
           "bands": ops, "mAP50": maps}
    RES.mkdir(exist_ok=True)
    tag = "" if a.clip == EVAL_CLIP and a.run == "runs/tiny_p2_aifi" else f"_{Path(a.run).name}_{a.clip}"
    save_json(pr, RES / f"eval_predictions{tag}.json")
    save_json(res, RES / f"metrics{tag}.json")
    b1, b2 = ops["0-200m"], ops["200-400m"]
    md = [f"| Metric | 0-200 m | 200-400 m |", "|---|---|---|",
          f"| Detection rate TP/(TP+FN) | {b1['detection_rate']:.2f} | {b2['detection_rate']:.2f} |",
          f"| Precision TP/(TP+FP) | {b1['precision']:.2f} | {b2['precision']:.2f} |",
          f"| False alarms / min | {b1['false_alarms_per_min']:.1f} | {b2['false_alarms_per_min']:.1f} |",
          f"| Time to first detection, median (mean) s | {b1['ttfd_median_s']:.2f} ({b1['ttfd_mean_s']:.2f}) | "
          f"{b2['ttfd_median_s']:.2f} ({b2['ttfd_mean_s']:.2f}) |",
          f"| Tracks never detected / tracks in band | {b1['tracks_never_detected']}/{b1['tracks']} | "
          f"{b2['tracks_never_detected']}/{b2['tracks']} |",
          f"| mAP@0.5 | {maps['0-200m']:.3f} | {maps['200-400m']:.3f} |",
          f"| TP / FN / FP | {b1['TP']}/{b1['FN']}/{b1['FP']} | {b2['TP']}/{b2['FN']}/{b2['FP']} |",
          "", f"mAP@0.5 over both bands: {maps['both']:.3f}. conf={th['conf']:.2f} (chosen on val), "
              f"imgsz={th['imgsz']}, {len(names)} frames @ {meta['fps']:.1f} fps, params={n_params:,}"]
    (RES / f"metrics{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps(res["gt_boxes_per_band"]))


if __name__ == "__main__":
    main()

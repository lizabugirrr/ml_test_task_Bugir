"""Causal (online, zero-latency-lookahead) track confirmation filter for drone inference.

Suppresses single-frame flicker false alarms by requiring a detection to be
consistently matched across `min_hits` frames (within `max_age` missed frames)
before emitting it.  Once a track is confirmed, its detections are emitted
immediately on every subsequent frame.

`min_hits` is selected strictly on the validation split (trainA..D val), never on
eval (rule 1), then evaluated on 4-fold CV and eval.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import BANDS, EVAL_CLIP, LABELS, ROOT, TRAIN_CLIPS, band_of, box_distance, frame_meta, iou_matrix, load_json, save_json
from metrics import operational_metrics
from select_threshold import predict, val_frames
from ultralytics import YOLO

RES = ROOT / "results"


def filter_sequence(names, preds, conf, min_hits=3, max_age=2, iou_thr=0.25, dist_gate=1.2):
    """Causal online filter: returns filtered dict {name: [[x1,y1,x2,y2,conf], ...]}."""
    if min_hits <= 1:
        return {n: [p for p in preds.get(n, []) if p[4] >= conf] for n in names}

    tracks = []  # each: {"box": np.array(4), "vel": np.array(2), "hits": int, "age": int}
    out = {}
    for n in names:
        dets = [p for p in preds.get(n, []) if p[4] >= conf]
        D = np.array([d[:4] for d in dets], dtype=np.float32).reshape(-1, 4)

        # Predict active tracks forward by 1 step
        P = []
        for t in tracks:
            c = (t["box"][:2] + t["box"][2:]) / 2 + t["vel"]
            wh = t["box"][2:] - t["box"][:2]
            P.append(np.r_[c - wh / 2, c + wh / 2])
        P = np.array(P, dtype=np.float32).reshape(-1, 4)

        matched_t, matched_d = set(), set()
        if len(P) and len(D):
            iou = iou_matrix(P, D)
            pc = (P[:, :2] + P[:, 2:]) / 2
            dc = (D[:, :2] + D[:, 2:]) / 2
            dist = np.linalg.norm(pc[:, None] - dc[None], axis=2)
            diag = np.maximum(np.linalg.norm(P[:, 2:] - P[:, :2], axis=1), 10.0)
            gate = dist_gate * diag + 10.0
            cost = dist / gate[:, None] - iou
            cost[(iou < iou_thr) & (dist > gate[:, None])] = 1e6
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < 1e5:
                    matched_t.add(i)
                    matched_d.add(j)
                    old_c = (tracks[i]["box"][:2] + tracks[i]["box"][2:]) / 2
                    new_c = (D[j, :2] + D[j, 2:]) / 2
                    tracks[i]["vel"] = 0.5 * tracks[i]["vel"] + 0.5 * (new_c - old_c)
                    tracks[i]["box"] = D[j]
                    tracks[i]["hits"] += 1
                    tracks[i]["age"] = 0

        emitted = []
        for i, t in enumerate(tracks):
            if i not in matched_t:
                t["age"] += 1
        for i in matched_t:
            pass
        # Emit detections belonging to confirmed tracks
        det_to_track = {}
        if len(P) and len(D):
            for i, j in zip(r, c):
                if cost[i, j] < 1e5:
                    det_to_track[j] = i
        for j, d in enumerate(dets):
            if j in det_to_track and tracks[det_to_track[j]]["hits"] >= min_hits:
                emitted.append(d)
            elif j not in matched_d:
                tracks.append({"box": D[j], "vel": np.zeros(2, dtype=np.float32), "hits": 1, "age": 0})
        tracks = [t for t in tracks if t["age"] <= max_age]
        out[n] = emitted
    return out


def eval_val_sweep(run_dir: Path):
    th = load_json(run_dir / "threshold.json")
    model = YOLO(th["weights"])
    conf = th["conf"]
    clip_data = {}
    for c in TRAIN_CLIPS:
        meta = frame_meta(c)
        names = val_frames(c)
        gt = load_json(LABELS / "clean" / f"{c}.json")
        pr = predict(model, c, names, th["imgsz"])
        clip_data[c] = (meta, names, gt, pr)

    sweep = {}
    best = (-1.0, 1)
    for mh in [1, 2, 3, 4]:
        tp = fn = fp = 0
        mins = 0.0
        for c, (meta, names, gt, pr) in clip_data.items():
            f_pr = filter_sequence(names, pr, conf, min_hits=mh)
            ops = operational_metrics(names, gt, f_pr, conf, meta["fps"], meta["long"])
            for b in BANDS:
                tp += ops[b]["TP"]
                fn += ops[b]["FN"]
                fp += ops[b]["FP"]
            mins += len(names) / meta["fps"] / 60.0
        f1 = 2 * tp / max(2 * tp + fn + fp, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        sweep[mh] = {"f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4),
                     "fa_per_min": round(fp / mins, 1), "TP": tp, "FN": fn, "FP": fp}
        if f1 > best[0]:
            best = (f1, mh)
    return best[1], sweep


def eval_cv_filtered(min_hits: int):
    pooled = {b: {"TP": 0, "FN": 0, "FP": 0, "tracks": 0, "never": 0, "ttfd": []} for b in BANDS}
    total_mins = 0.0
    for c in TRAIN_CLIPS:
        meta = frame_meta(c)
        names = [f["name"] for f in meta["frames"]]
        gt = load_json(LABELS / "clean" / f"{c}.json")
        pr = load_json(RES / f"eval_predictions_cv_{c}_{c}.json")
        th = load_json(ROOT / "runs" / f"cv_{c}" / "threshold.json")
        f_pr = filter_sequence(names, pr, th["conf"], min_hits=min_hits)
        ops = operational_metrics(names, gt, f_pr, th["conf"], meta["fps"], meta["long"])
        total_mins += len(names) / meta["fps"] / 60.0
        for b in BANDS:
            pooled[b]["TP"] += ops[b]["TP"]
            pooled[b]["FN"] += ops[b]["FN"]
            pooled[b]["FP"] += ops[b]["FP"]
            pooled[b]["tracks"] += ops[b]["tracks"]
            pooled[b]["never"] += ops[b]["tracks_never_detected"]
    out = {}
    for b in BANDS:
        r = pooled[b]
        tp, fn, fp = r["TP"], r["FN"], r["FP"]
        out[b] = {
            "TP": tp, "FN": fn, "FP": fp,
            "detection_rate": round(tp / (tp + fn), 3) if tp + fn else float("nan"),
            "precision": round(tp / (tp + fp), 3) if tp + fp else float("nan"),
            "false_alarms_per_min": round(fp / total_mins, 1),
            "tracks": r["tracks"], "tracks_never_detected": r["never"],
        }
    return out


def eval_clip_filtered(run_dir: Path, min_hits: int):
    th = load_json(run_dir / "threshold.json")
    meta = frame_meta(EVAL_CLIP)
    names = [f["name"] for f in meta["frames"]]
    gt = load_json(LABELS / "clean" / f"{EVAL_CLIP}.json")
    pr = load_json(RES / "eval_predictions.json")
    f_pr = filter_sequence(names, pr, th["conf"], min_hits=min_hits)
    return operational_metrics(names, gt, f_pr, th["conf"], meta["fps"], meta["long"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/tiny_p2_aifi")
    a = ap.parse_args()
    run_dir = ROOT / a.run
    best_mh, val_sweep = eval_val_sweep(run_dir)
    # Also evaluate min_hits=3 if best_mh == 1 so we show the FA/min vs TTFD trade-off clearly
    report = {
        "chosen_min_hits_on_val": best_mh,
        "val_sweep": val_sweep,
        "cv_raw": eval_cv_filtered(1),
        f"cv_min_hits_{best_mh}": eval_cv_filtered(best_mh),
        "cv_min_hits_3": eval_cv_filtered(3),
        "eval_raw": eval_clip_filtered(run_dir, 1),
        f"eval_min_hits_{best_mh}": eval_clip_filtered(run_dir, best_mh),
        "eval_min_hits_3": eval_clip_filtered(run_dir, 3),
    }
    save_json(report, RES / "temporal_filter.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

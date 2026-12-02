"""Aggregate leave-one-clip-out cross-validation results across trainA..trainD.

Reads each fold's predictions (results/eval_predictions_cv_<clip>_<clip>.json),
threshold (runs/cv_<clip>/threshold.json), and cleaned ground truth, then
computes:
  - per-fold table
  - pooled metrics across all 4 held-out clips (TP/FN/FP summed, duration summed,
    pooled AP@0.5 across all frames of all 4 held-out clips).
Writes results/cv_metrics.json and results/cv_metrics.md.
"""
import json
from pathlib import Path

import numpy as np

from common import BANDS, LABELS, ROOT, TRAIN_CLIPS, band_of, box_distance, frame_meta, load_json, save_json
from metrics import ap_band, operational_metrics

RES = ROOT / "results"


def main():
    folds = {}
    all_names, all_gt, all_pr = [], {}, {}
    total_minutes = 0.0
    pooled_ops = {b: {"TP": 0, "FN": 0, "FP": 0, "ttfd": [], "tracks": 0, "never": 0} for b in BANDS}
    gt_counts = {"0-200m": 0, "200-400m": 0, ">400m": 0}

    for clip in TRAIN_CLIPS:
        run_name = f"cv_{clip}"
        m_path = RES / f"metrics_{run_name}_{clip}.json"
        p_path = RES / f"eval_predictions_{run_name}_{clip}.json"
        if not m_path.exists():
            raise SystemExit(f"Missing {m_path}; run CV evaluation for {clip} first.")
        m = load_json(m_path)
        folds[clip] = m
        meta = frame_meta(clip)
        gt = load_json(LABELS / "clean" / f"{clip}.json")
        pr = load_json(p_path)
        names = [f["name"] for f in meta["frames"]]
        w = meta["long"]
        total_minutes += len(names) / meta["fps"] / 60.0

        for n in names:
            all_names.append(n)
            all_gt[n] = gt[n]
            all_pr[n] = pr[n]
            for b in gt[n]:
                gt_counts[band_of(box_distance(b, w)) or ">400m"] += 1

        # Recompute per-track TTFD for exact pooling
        th = load_json(ROOT / "runs" / run_name / "threshold.json")
        conf = th["conf"]
        # Accumulate TP/FN/FP from operational_metrics
        for b in BANDS:
            bm = m["bands"][b]
            pooled_ops[b]["TP"] += bm["TP"]
            pooled_ops[b]["FN"] += bm["FN"]
            pooled_ops[b]["FP"] += bm["FP"]
            pooled_ops[b]["tracks"] += bm["tracks"]
            pooled_ops[b]["never"] += bm["tracks_never_detected"]

        # Track TTFD per clip directly
        from metrics import match
        first_seen = {b: {} for b in BANDS}
        first_det = {b: {} for b in BANDS}
        for fi, n in enumerate(names):
            g = gt.get(n, [])
            p = [x for x in pr.get(n, []) if x[4] >= conf]
            gb = [band_of(box_distance(x, w)) for x in g]
            mm = match(g, p)
            mg = {i for i, _ in mm}
            for i, b in enumerate(gb):
                if b:
                    tid = g[i][6]
                    if tid not in first_seen[b]:
                        first_seen[b][tid] = fi
                    if i in mg and tid not in first_det[b]:
                        first_det[b][tid] = fi
        for b in BANDS:
            for tid in first_det[b]:
                pooled_ops[b]["ttfd"].append((first_det[b][tid] - first_seen[b][tid]) / meta["fps"])

    w_ref = frame_meta(TRAIN_CLIPS[0])["long"]
    pooled_bands = {}
    for b in BANDS:
        r = pooled_ops[b]
        tp, fn, fp = r["TP"], r["FN"], r["FP"]
        ttfd = r["ttfd"]
        pooled_bands[b] = {
            "TP": tp, "FN": fn, "FP": fp,
            "detection_rate": tp / (tp + fn) if tp + fn else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "false_alarms_per_min": fp / total_minutes,
            "ttfd_mean_s": float(np.mean(ttfd)) if ttfd else float("nan"),
            "ttfd_median_s": float(np.median(ttfd)) if ttfd else float("nan"),
            "tracks": r["tracks"],
            "tracks_never_detected": r["never"],
        }

    pooled_map = {
        "both": ap_band(all_names, all_gt, all_pr, w_ref, None),
        "0-200m": ap_band(all_names, all_gt, all_pr, w_ref, "0-200m"),
        "200-400m": ap_band(all_names, all_gt, all_pr, w_ref, "200-400m"),
    }

    summary = {
        "clips": TRAIN_CLIPS,
        "total_frames": len(all_names),
        "total_duration_s": total_minutes * 60.0,
        "gt_boxes_per_band": gt_counts,
        "pooled_bands": pooled_bands,
        "pooled_mAP50": pooled_map,
        "per_fold": {
            c: {
                "conf": folds[c]["conf"],
                "gt_boxes_per_band": folds[c]["gt_boxes_per_band"],
                "bands": folds[c]["bands"],
                "mAP50": folds[c]["mAP50"],
            }
            for c in TRAIN_CLIPS
        },
    }
    save_json(summary, RES / "cv_metrics.json")

    b1, b2 = pooled_bands["0-200m"], pooled_bands["200-400m"]
    md = [
        "### Pooled 4-fold Leave-One-Clip-Out CV (trainA-D)",
        "",
        "| Metric | 0-200 m | 200-400 m |",
        "|---|---|---|",
        f"| Detection rate TP/(TP+FN) | {b1['detection_rate']:.2f} | {b2['detection_rate']:.2f} |",
        f"| Precision TP/(TP+FP) | {b1['precision']:.2f} | {b2['precision']:.2f} |",
        f"| False alarms / min | {b1['false_alarms_per_min']:.1f} | {b2['false_alarms_per_min']:.1f} |",
        f"| Time to first detection, median (mean) s | {b1['ttfd_median_s']:.2f} ({b1['ttfd_mean_s']:.2f}) | {b2['ttfd_median_s']:.2f} ({b2['ttfd_mean_s']:.2f}) |",
        f"| Tracks never detected / tracks in band | {b1['tracks_never_detected']}/{b1['tracks']} | {b2['tracks_never_detected']}/{b2['tracks']} |",
        f"| mAP@0.5 | {pooled_map['0-200m']:.3f} | {pooled_map['200-400m']:.3f} |",
        f"| TP / FN / FP | {b1['TP']}/{b1['FN']}/{b1['FP']} | {b2['TP']}/{b2['FN']}/{b2['FP']} |",
        "",
        f"Pooled mAP@0.5 over both bands: {pooled_map['both']:.3f} ({len(all_names)} frames, {total_minutes*60:.1f}s total).",
        "",
        "### Per-fold breakdown",
        "",
        "| Held-out clip | conf | 0-200m GT | 0-200m DetRate / Prec / mAP50 | 200-400m GT | 200-400m DetRate / Prec / mAP50 |",
        "|---|---|---|---|---|---|",
    ]
    for c in TRAIN_CLIPS:
        f = folds[c]
        c1, c2 = f["bands"]["0-200m"], f["bands"]["200-400m"]
        m1, m2 = f["mAP50"]["0-200m"], f["mAP50"]["200-400m"]
        g1, g2 = f["gt_boxes_per_band"]["0-200m"], f["gt_boxes_per_band"]["200-400m"]
        def fmt(b, mp):
            if b["TP"] + b["FN"] == 0:
                return "n/a"
            return f"{b['detection_rate']:.2f} / {b['precision']:.2f} / {mp:.3f}"
        md.append(f"| {c} | {f['conf']:.2f} | {g1} | {fmt(c1, m1)} | {g2} | {fmt(c2, m2)} |")

    (RES / "cv_metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

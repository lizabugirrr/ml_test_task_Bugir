"""Per-distance-band metrics.

Definitions (fixed before looking at any eval number):
  * Matching: per frame, Hungarian assignment on IoU, a pair counts if IoU >= 0.5.
  * Band of a ground-truth box: from its own size (common.box_distance).
    Band of an unmatched prediction (a false positive): from its own size.
    A TP is counted in the band of its ground truth.
  * Boxes estimated beyond 400 m belong to no band: such GT are not counted as
    misses, and predictions matched to them are not false alarms.
  * Detection rate  = TP / (TP + FN)        per band
    Precision       = TP / (TP + FP)        per band
    False alarms/min= FP / (N_frames / fps / 60).  The task sheet writes
      FP x 60 / N_frames, which equals ours only at 1 fps; we normalise by
      real clip time so the number does not depend on the sampling rate.
    Time to first detection: for each GT track, t0 = first frame it is visible
      inside the band, t1 = first frame >= t0 where it is matched while inside
      the band; TTFD = t1 - t0.  Report mean and median over tracks that were
      detected, plus how many tracks in the band were never detected.
    mAP@0.5: VOC-style all-point AP over predictions at conf >= 0.001; per band,
      GT outside the band and unmatched predictions outside the band are ignored
      (COCO area-range convention).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from common import BANDS, band_of, box_distance, iou_matrix

IOU_THR = 0.5


def match(gt, pr, thr=IOU_THR):
    """Return list of (gi, pi) matches."""
    if len(gt) == 0 or len(pr) == 0:
        return []
    iou = iou_matrix(np.array(gt)[:, :4], np.array(pr)[:, :4])
    r, c = linear_sum_assignment(-iou)
    return [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]


def operational_metrics(names, gt, pred, conf, fps, img_w):
    """gt[name] = [[x1,y1,x2,y2,conf,src,track_id],...]; pred[name] = [[x1,y1,x2,y2,conf],...]"""
    res = {b: {"TP": 0, "FN": 0, "FP": 0} for b in BANDS}
    first_seen = {b: {} for b in BANDS}     # track -> frame index first in band
    first_det = {b: {} for b in BANDS}
    for fi, n in enumerate(names):
        g = gt.get(n, [])
        p = [x for x in pred.get(n, []) if x[4] >= conf]
        gb = [band_of(box_distance(x, img_w)) for x in g]
        pb = [band_of(box_distance(x, img_w)) for x in p]
        m = match(g, p)
        mg = {i for i, _ in m}
        mp = {j for _, j in m}
        for i, j in m:
            if gb[i]:
                res[gb[i]]["TP"] += 1
        for i, b in enumerate(gb):
            if b and i not in mg:
                res[b]["FN"] += 1
            if b:
                tid = g[i][6]
                if tid not in first_seen[b]:
                    first_seen[b][tid] = fi
                if i in mg and tid not in first_det[b]:
                    first_det[b][tid] = fi
        for j, b in enumerate(pb):
            if b and j not in mp:
                res[b]["FP"] += 1
    minutes = len(names) / fps / 60
    out = {}
    for b, r in res.items():
        tp, fn, fp = r["TP"], r["FN"], r["FP"]
        ttfd = [(first_det[b][t] - first_seen[b][t]) / fps for t in first_det[b]]
        out[b] = {**r,
                  "detection_rate": tp / (tp + fn) if tp + fn else float("nan"),
                  "precision": tp / (tp + fp) if tp + fp else float("nan"),
                  "false_alarms_per_min": fp / minutes,
                  "ttfd_mean_s": float(np.mean(ttfd)) if ttfd else float("nan"),
                  "ttfd_median_s": float(np.median(ttfd)) if ttfd else float("nan"),
                  "tracks": len(first_seen[b]), "tracks_never_detected": len(first_seen[b]) - len(first_det[b])}
    return out


def ap_band(names, gt, pred, img_w, band):
    """AP@0.5 for one band (or all bands if band is None)."""
    scores, tps = [], []
    npos = 0
    for n in names:
        g = gt.get(n, [])
        p = sorted(pred.get(n, []), key=lambda x: -x[4])
        gd = [band_of(box_distance(x, img_w)) for x in g]
        if band is None:
            g_in = [d is not None for d in gd]
        else:
            g_in = [d == band for d in gd]
        npos += sum(g_in)
        used = [False] * len(g)
        iou = iou_matrix(np.array(p).reshape(-1, 5)[:, :4], np.array([x[:4] for x in g]).reshape(-1, 4))
        for j, x in enumerate(p):
            best, bi = 0, -1
            for i in range(len(g)):
                if not used[i] and iou[j, i] > best:
                    best, bi = iou[j, i], i
            if best >= IOU_THR:
                used[bi] = True
                if g_in[bi]:
                    scores.append(x[4]); tps.append(1)
                # matched an out-of-band GT -> ignored
            else:
                pbd = band_of(box_distance(x, img_w))
                inside = (pbd is not None) if band is None else (pbd == band)
                if inside:
                    scores.append(x[4]); tps.append(0)
    if npos == 0:
        return float("nan")
    order = np.argsort(-np.array(scores))
    tp = np.array(tps)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.r_[0, rec, 1]
    mpre = np.r_[1, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def best_f1_threshold(names, gt, pred, img_w, grid=np.arange(0.05, 0.91, 0.01)):
    """Confidence threshold that maximises F1 over both bands (used on VAL only)."""
    best = (0, 0.25)
    curve = []
    for c in grid:
        tp = fn = fp = 0
        for n in names:
            g = [x for x in gt.get(n, []) if band_of(box_distance(x, img_w))]
            p = [x for x in pred.get(n, []) if x[4] >= c]
            m = match(gt.get(n, []), p)
            mp = {j for _, j in m}
            gin = {i for i, x in enumerate(gt.get(n, [])) if band_of(box_distance(x, img_w))}
            tp += sum(1 for i, _ in m if i in gin)
            fn += len(gin) - sum(1 for i, _ in m if i in gin)
            fp += sum(1 for j, x in enumerate(p) if j not in mp and band_of(box_distance(x, img_w)))
        f1 = 2 * tp / max(2 * tp + fn + fp, 1)
        curve.append((float(c), f1))
        if f1 > best[0]:
            best = (f1, float(c))
    return best[1], best[0], curve

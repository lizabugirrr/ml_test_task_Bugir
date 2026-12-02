"""Step 3 - check and correct the model labels.

A single frame tells you little about whether a 15-px blob is a car; a sequence
tells you a lot.  Real vehicles persist, move smoothly and keep their size;
labeller mistakes flicker.  So the correction is track-based:

 1. Camera motion: the drone moves, so consecutive frames are aligned with an
    ORB + RANSAC similarity transform before associating boxes.
 2. Tracking: greedy/Hungarian association on motion-compensated, velocity-
    predicted centres, gated by box size.  Every candidate box gets a track id.
 3. Decisions per track (thresholds chosen by looking at training-clip contact
    sheets, never at eval):
      keep  - track is long enough and supported (see keep_track()).
      drop  - short, low-confidence, single-model tracks (flicker FPs).
 4. Repairs inside kept tracks:
      add   - gaps of <= MAX_GAP frames are filled by interpolation (missed boxes).
      fix   - boxes whose size jumps away from the track's running median are
              resized to the median around the same centre (bad box extents).
 5. Manual edits from data/labels/manual_edits.json (from the visual audit) are
    applied last: ignore regions (e.g. a billboard that looks like a truck) and
    explicit add/remove entries.

The "baseline" we diff against is what a reasonable person would get by simply
thresholding the fused model output at BASE_CONF; added/removed/fixed counts are
reported against it in data/labels/clean/<clip>_stats.json.
"""
import argparse
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from common import EVAL_CLIP, FRAMES, LABELS, TRAIN_CLIPS, frame_meta, iou_matrix, load_json, save_json

BASE_CONF = 0.30      # naive operating point of the labeller (baseline for the stats)
MIN_LEN = 3           # min track length (frames) for a weakly supported track
MAX_GAP = 3           # max frames to interpolate across
GATE = 1.5            # association gate, in units of box diagonal (+ abs slack below)
GATE_PX = 12.0


def camera_motion(prev, cur, scale=0.5):
    """2x3 similarity transform mapping prev-frame pixel coords to cur-frame coords."""
    g0 = cv2.cvtColor(cv2.resize(prev, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(cv2.resize(cur, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(g0, 1500, 0.01, 8)
    if p0 is None or len(p0) < 20:
        return np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=4)
    st = st.ravel() == 1
    if st.sum() < 20:
        return np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    M, _ = cv2.estimateAffinePartial2D(p0[st], p1[st], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None:
        return np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    M[:, 2] /= scale
    return M


def warp_pts(M, pts):
    return pts @ M[:, :2].T + M[:, 2]


def track(clip, raw):
    meta = frame_meta(clip)
    names = [f["name"] for f in meta["frames"]]
    tracks = []          # each: dict(id, obs={fi: box}, )
    active = []          # indices into tracks
    prev_img = None
    motions = []
    for fi, name in enumerate(names):
        img = cv2.imread(str(FRAMES / clip / name))
        M = camera_motion(prev_img, img) if prev_img is not None else np.eye(3)[:2]
        motions.append(M)
        prev_img = img
        dets = [b for b in raw[name]]
        D = np.array([b[:4] for b in dets], np.float64).reshape(-1, 4)
        # predict every active track into this frame
        preds, keep_active = [], []
        for ti in active:
            t = tracks[ti]
            last_f = max(t["obs"])
            if fi - last_f > MAX_GAP + 1:
                continue
            keep_active.append(ti)
            b = np.array(t["obs"][last_f][:4])
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            # carry centre through camera motion for each skipped frame, plus own velocity
            for k in range(last_f + 1, fi + 1):
                c = warp_pts(motions[k], c[None])[0] + t["vel"]
            s = motions[fi][0, 0] ** 2 + motions[fi][1, 0] ** 2
            wh = (b[2:] - b[:2]) * np.sqrt(s)
            preds.append(np.r_[c - wh / 2, c + wh / 2])
        active = keep_active
        P = np.array(preds).reshape(-1, 4)
        assigned = {}
        if len(P) and len(D):
            pc = (P[:, :2] + P[:, 2:]) / 2
            dc = (D[:, :2] + D[:, 2:]) / 2
            dist = np.linalg.norm(pc[:, None] - dc[None], axis=2)
            diag = np.linalg.norm(P[:, 2:] - P[:, :2], axis=1)
            gate = GATE * diag + GATE_PX
            # size consistency term: log area ratio
            pa = np.prod(P[:, 2:] - P[:, :2], 1)
            da = np.prod(D[:, 2:] - D[:, :2], 1)
            sr = np.abs(np.log((pa[:, None] + 1) / (da[None] + 1)))
            cost = dist / gate[:, None] + 0.5 * sr - 0.5 * iou_matrix(P, D)
            cost[(dist > gate[:, None]) | (sr > 1.2)] = 1e6
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < 1e5:
                    assigned[j] = active[i]
        for j, det in enumerate(dets):
            if j in assigned:
                t = tracks[assigned[j]]
                last_f = max(t["obs"])
                ob = np.array(t["obs"][last_f][:4])
                oc = np.array([(ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2])
                for k in range(last_f + 1, fi + 1):
                    oc = warp_pts(motions[k], oc[None])[0]
                nc = np.array([(det[0] + det[2]) / 2, (det[1] + det[3]) / 2])
                v = (nc - oc) / (fi - last_f)
                t["vel"] = 0.5 * t["vel"] + 0.5 * v if len(t["obs"]) > 1 else v
                t["obs"][fi] = det
            else:
                tracks.append({"id": len(tracks), "obs": {fi: det}, "vel": np.zeros(2)})
                active.append(len(tracks) - 1)
    return names, tracks


def keep_track(t):
    confs = np.array([o[4] for o in t["obs"].values()])
    srcs = [o[5] for o in t["obs"].values()]
    both = np.mean([s in ("both", "all3", "interp") for s in srcs])
    n = len(confs)
    # Multi-model consensus tracks (2+ teachers agree on at least part of the track)
    if n >= MIN_LEN and both >= 0.25:
        return True
    if n >= 2 and both >= 0.5 and confs.max() >= 0.25:
        return True
    if both == 1.0 and confs.max() >= 0.45:
        return True
    # Single-model track: only keep if long, high-confidence, AND actually moving
    # (static single-model tracks are sheds, cones, signs, roofs, barriers).
    if n >= 5 and confs.max() >= 0.65 and float(np.linalg.norm(t["vel"])) >= 2.0:
        return True
    return False


def in_region(box, regions):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regions)


def clean(clip, img_w, img_h, manual):
    raw = load_json(LABELS / "raw" / f"{clip}.json")
    names, tracks = track(clip, raw)
    out = defaultdict(list)    # name -> list of [x1,y1,x2,y2,conf,src,track_id]
    n_fixed = n_interp = 0
    kept_tracks = 0
    for t in tracks:
        if not keep_track(t):
            continue
        kept_tracks += 1
        fis = sorted(t["obs"])
        # --- fill short gaps -----------------------------------------------------------
        for a, b in zip(fis[:-1], fis[1:]):
            if 1 < b - a <= MAX_GAP + 1:
                A, B = np.array(t["obs"][a][:4]), np.array(t["obs"][b][:4])
                for k in range(a + 1, b):
                    w = (k - a) / (b - a)
                    t["obs"][k] = [*map(float, A * (1 - w) + B * w), 0.0, "interp"]
                    n_interp += 1
        fis = sorted(t["obs"])
        # --- fix size outliers against running median ------------------------------
        wh = np.array([[t["obs"][f][2] - t["obs"][f][0], t["obs"][f][3] - t["obs"][f][1]] for f in fis])
        for i, f in enumerate(fis):
            lo, hi = max(0, i - 3), min(len(fis), i + 4)
            if hi - lo < 4:
                continue
            med = np.median(np.delete(wh[lo:hi], i - lo, axis=0), axis=0)
            ratio = wh[i] / np.maximum(med, 1)
            if np.any(ratio > 1.5) or np.any(ratio < 0.6):
                o = t["obs"][f]
                cx, cy = (o[0] + o[2]) / 2, (o[1] + o[3]) / 2
                t["obs"][f] = [cx - med[0] / 2, cy - med[1] / 2, cx + med[0] / 2, cy + med[1] / 2, o[4],
                               o[5] if o[5] == "interp" else o[5] + "+fixed"]
                n_fixed += 1
        for f in fis:
            o = t["obs"][f]
            box = [max(0.0, o[0]), max(0.0, o[1]), min(float(img_w), o[2]), min(float(img_h), o[3])]
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            if (box[2] - box[0]) * (box[3] - box[1]) > 0.25 * img_w * img_h:
                continue
            out[names[f]].append([*box, o[4], o[5], t["id"]])

    # --- manual edits from the visual audit -----------------------------------------------
    m = manual.get(clip, {})
    n_manual_rm = n_manual_add = 0
    regions = m.get("ignore_regions", [])
    for name in names:
        before = len(out[name])
        out[name] = [b for b in out[name] if not in_region(b, regions)]
        n_manual_rm += before - len(out[name])
    for name, idx_boxes in m.get("remove", {}).items():
        before = len(out[name])
        rm = np.array(idx_boxes).reshape(-1, 4)
        if len(out[name]):
            hit = iou_matrix(np.array([b[:4] for b in out[name]]), rm).max(1) > 0.3
            out[name] = [b for b, h in zip(out[name], hit) if not h]
        n_manual_rm += before - len(out[name])
    for name, boxes in m.get("add", {}).items():
        for b in boxes:
            out[name].append([*map(float, b), 1.0, "manual", -1])
            n_manual_add += 1

    # --- stats against the naive baseline -------------------------------------------------
    added = removed = matched = 0
    for name in names:
        base = np.array([b[:4] for b in raw[name] if b[4] >= BASE_CONF]).reshape(-1, 4)
        fin = np.array([b[:4] for b in out[name]]).reshape(-1, 4)
        iou = iou_matrix(base, fin)
        mb = (iou.max(1) >= 0.5) if iou.size else np.zeros(len(base), bool)
        mf = (iou.max(0) >= 0.5) if iou.size else np.zeros(len(fin), bool)
        removed += int((~mb).sum())
        added += int((~mf).sum())
        matched += int(mb.sum())
    stats = {"clip": clip, "frames": len(names), "raw_candidates": sum(len(v) for v in raw.values()),
             "baseline_boxes(conf>=%.2f)" % BASE_CONF: sum(sum(b[4] >= BASE_CONF for b in v) for v in raw.values()),
             "final_boxes": sum(len(out[n]) for n in names), "tracks_total": len(tracks), "tracks_kept": kept_tracks,
             "vs_baseline": {"removed": removed, "added": added, "kept": matched},
             "repairs": {"interpolated_boxes": n_interp, "size_fixed_boxes": n_fixed,
                         "manual_removed": n_manual_rm, "manual_added": n_manual_add}}
    save_json({n: out[n] for n in names}, LABELS / "clean" / f"{clip}.json")
    save_json(stats, LABELS / "clean" / f"{clip}_stats.json")
    print(stats)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=TRAIN_CLIPS + [EVAL_CLIP])
    a = ap.parse_args()
    mp = LABELS / "manual_edits.json"
    manual = load_json(mp) if mp.exists() else {}
    for c in a.clips:
        meta = frame_meta(c)
        clean(c, meta["w"], meta["h"], manual)

### Pooled 4-fold Leave-One-Clip-Out CV (trainA-D)

| Metric | 0-200 m | 200-400 m |
|---|---|---|
| Detection rate TP/(TP+FN) | 0.07 | 0.04 |
| Precision TP/(TP+FP) | 0.11 | 0.07 |
| False alarms / min | 4027.8 | 1999.9 |
| Time to first detection, median (mean) s | 1.20 (2.72) | 1.20 (2.64) |
| Tracks never detected / tracks in band | 259/394 | 325/376 |
| mAP@0.5 | 0.019 | 0.009 |
| TP / FN / FP | 728/9903/6175 | 226/5939/3066 |

Pooled mAP@0.5 over both bands: 0.015 (450 frames, 92.0s total).

### Per-fold breakdown

| Held-out clip | conf | 0-200m GT | 0-200m DetRate / Prec / mAP50 | 200-400m GT | 200-400m DetRate / Prec / mAP50 |
|---|---|---|---|---|---|
| trainA | 0.25 | 157 | 0.00 / 0.00 / 0.002 | 2301 | 0.00 / 0.00 / 0.003 |
| trainB | 0.24 | 872 | 0.03 / 0.04 / 0.007 | 1151 | 0.00 / 0.80 / 0.014 |
| trainC | 0.24 | 1527 | 0.07 / 0.16 / 0.071 | 1011 | 0.15 / 0.54 / 0.193 |
| trainD | 0.21 | 8075 | 0.07 / 0.11 / 0.019 | 1702 | 0.04 / 0.02 / 0.003 |

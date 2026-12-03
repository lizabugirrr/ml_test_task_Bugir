# Side Experiments & Logs

Detailed breakdowns kept out of the main `README.md` (rule 6).

## 1. Architecture Comparison on Validation (`tiny_p2` vs `tiny_p2_aifi`)

Both detectors are <500k parameters, trained from scratch on the same 340-frame train split (`imgsz=960`, `batch=4`, AdamW `lr0=0.002`, cosine LR, `epochs=80`, `patience=20`). Everything below is measured on the 90-frame internal `val` split (`trainA..D`, last 20% with 1 s gap) — never on `eval`.

| Model | P5 context block | Params | GFLOPs @ 960 | Best `conf` (val) | Val F1 | Val mAP@0.5 (0–200 m) | Val mAP@0.5 (200–400 m) | Val mAP@0.5 (both) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `configs/tiny_p2.yaml` | `C2PSA` (96 ch) | 484,323 | 3.9 | 0.26 | 0.513 | 0.533 | 0.389 | 0.468 |
| **`configs/tiny_p2_aifi.yaml`** | **`AIFI` 2D Transformer (80 ch, cm=160, 4 heads)** | **465,779** | **4.0** | **0.26** | **0.527** | **0.550** | **0.390** | **0.477** |

`tiny_p2_aifi` won on every validation metric while using 18,544 fewer parameters, so it was selected as the shipped model and used for 4-fold CV and `eval`.

---

## 2. Per-Clip Auto-Labelling & Cleaning Statistics

Raw candidates come from the 3-teacher SAHI ensemble (`YOLO11x` COCO + `YOLO-Worldv2-x` open-vocab + `RT-DETR-l` COCO). The naive baseline is thresholding fused candidates at `conf >= 0.30`.

| Clip | Frames | Raw candidates | Baseline (`conf>=0.30`) | Final clean boxes | Tracks kept / total | Removed vs baseline | Added vs baseline | Interpolated | Size-fixed | Manual removed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trainA` | 96 | 4,827 | 3,154 | 3,256 | 117 / 404 | 548 | 648 | 168 | 40 | 53 |
| `trainB` | 150 | 4,382 | 2,083 | 2,683 | 107 / 547 | 480 | 1,069 | 224 | 83 | 0 |
| `trainC` | 81 | 2,780 | 2,390 | 2,568 | 109 / 179 | 138 | 299 | 89 | 122 | 46 |
| `trainD` | 123 | 13,838 | 7,374 | 9,903 | 256 / 819 | 1,543 | 4,004 | 630 | 561 | 264 |
| `eval` | 306 | 969 | 845 | 838 | 14 / 64 | 36 | 27 | 5 | 23 | 0 |
| **Total** | **756** | **26,796** | **15,846** | **19,248** | **603 / 2,013** | **2,745** | **6,047** | **1,116** | **829** | **363** |

### Distance-Band Distribution of Clean Labels

| Clip | 0–200 m | 200–400 m | >400 m | Min / Median / Max distance |
|---|---:|---:|---:|---|
| `trainA` | 157 | 2,301 | 798 | 73 m / 351 m / 991 m |
| `trainB` | 872 | 1,151 | 660 | 19 m / 281 m / 1,179 m |
| `trainC` | 1,527 | 1,011 | 30 | 10 m / 158 m / 524 m |
| `trainD` | 8,075 | 1,702 | 126 | 19 m / 121 m / 633 m |
| `eval` | 838 | 0 | 0 | 18 m / 31 m / 122 m |

---

## 3. Per-Fold Leave-One-Clip-Out CV Breakdown (`tiny_p2_aifi`)

Each fold trains on 3 clips (`epochs=60`, `patience=15`, `imgsz=960`, `batch=4`), selects `conf` on the internal val split of those 3 clips, and evaluates on the full held-out 4th clip.

| Held-out clip | Val-chosen `conf` | 0–200 m GT | 0–200 m DetRate / Prec / mAP@0.5 | 200–400 m GT | 200–400 m DetRate / Prec / mAP@0.5 |
|---|---:|---:|---|---:|---|
| `trainA` | 0.25 | 157 | 0.00 / 0.00 / 0.002 | 2,301 | 0.00 / 0.00 / 0.003 |
| `trainB` | 0.24 | 872 | 0.03 / 0.04 / 0.007 | 1,151 | 0.00 / 0.80 / 0.014 |
| `trainC` | 0.24 | 1,527 | 0.07 / 0.16 / 0.071 | 1,011 | 0.15 / 0.54 / 0.193 |
| `trainD` | 0.21 | 8,075 | 0.07 / 0.11 / 0.019 | 1,702 | 0.04 / 0.02 / 0.003 |

`trainC` (oblique highway) transfers best because it shares highway geometry with `trainA` and oblique camera pitch with `trainB`; `trainA` (green cloverleaf) and `trainB` (dusk rural town) are visually unique among the 3 remaining clips.

---

## 4. ONNX Export & Quantization Benchmark (`tiny_p2_aifi`, `imgsz=960`)

INT8 static QDQ quantization (`src/export_onnx.py`) was calibrated using 40 frames sampled evenly from `data/yolo/images/train` only (never `eval`). Latency measured with `onnxruntime` CPUExecutionProvider on AMD Ryzen 5 5500H (average of 10 runs after 3 warmups).

| Format | File | Size (MB) | CPU latency (ms) | CPU FPS | Speedup vs FP32 |
|---|---|---:|---:|---:|---:|
| PyTorch FP32 | `weights/tiny_p2_aifi_best.pt` | 1.36 | — | — | — |
| ONNX FP32 | `weights/export/detector_fp32.onnx` | 3.58 | 217.9 | 4.6 | 1.00× |
| ONNX FP16 | `weights/export/detector_fp16.onnx` | 1.83 | 176.0 | 5.7 | 1.24× |
| **ONNX INT8 (QDQ)** | **`weights/export/detector_int8.onnx`** | **1.72** | **91.0** | **11.0** | **2.40×** |

GPU inference latency of `tiny_p2_aifi` on RTX 2050 (FP16, `960×960`): **7.1 ms/frame** (~140 FPS).

---

## 5. Causal Temporal Confirmation Post-Filter (`src/temporal_filter.py`)

We tested an online, zero-parameter causal track confirmation filter (`min_hits ∈ {1, 2, 3, 4}`, `max_age=2`) that suppresses detections until they persist across `min_hits` frames.

| Setting | Val F1 / Prec / FA/min | CV 0–200 m Prec / FA/min | CV 200–400 m Prec / FA/min | Eval 0–200 m FA/min / TTFD med | Eval 200–400 m FA/min |
|---|---:|---:|---:|---:|---:|
| Raw (`min_hits=1`) | 0.527 / 0.623 / 3167 | 0.105 / 4028 | 0.069 / 2000 | 6025 / 0.10 s | 316 |
| **Causal `min_hits=3`** | **0.486 / 0.659 / 2283 (−28%)** | **0.107 / 2913 (−28%)** | **0.076 / 1331 (−33%)** | **5012 (−17%) / 0.20 s** | **227 (−28%)** |

Key finding: temporal confirmation removes **~28–33%** of false alarms (1-frame flicker) at the exact expected 2-frame TTFD cost (`0.10 s → 0.20 s` at 10 fps), while preserving 12/14 detected tracks on `eval`. The remaining ~70% of FPs are **temporally persistent** (hood+trunk splits on close-up cars and static roadside clutter), confirming that the primary bottleneck is domain/scale generalization rather than single-frame noise.

---

## 6. Iteration 2: ImageNet-Pretrained `<500k` Backbone + `P5/32` (`configs/mnv3_p2p5.yaml`)

Motivated by v1's cross-scene CV failure and close-up splitting, we built `mnv3_p2p5` (450,314 params; 448,969 fused; 5.3 GFLOPs @ 960):
- Backbone: `torchvision.models.mobilenet_v3_small` layers 0–9 (**282,368 ImageNet-pretrained params**, rule 3 compliant) via Ultralytics' native `TorchVision` + `Index` modules.
- Neck & Head: compact PAN-FPN with **4-scale `Detect(P2/4, P3/8, P4/16, P5/32)`**, `reg_max=8`, `nc=1`.
- Training: `epochs=80`, `imgsz=960`, `batch=4`, `lr0=0.0015`, `scale=0.7`; `conf=0.25` chosen strictly on `val`.
- **Eval (`0–200 m`, 306 frames @ 10 fps):** Detection rate **0.91** (`TP=763, FN=75, FP=3983`), **14/14 tracks detected** (0 missed), TTFD median **0.10 s** (mean 0.08 s), Precision **0.16**, **mAP@0.5 = 0.594** (both bands: **0.533**).
- **ONNX export (`weights/export_v2/`):** FP32 `3.27 MB` (246 ms CPU), FP16 `1.69 MB` (143 ms CPU), INT8 static QDQ `1.69 MB` (**103.7 ms CPU / 9.6 FPS**, 2.37× speedup).

---

## 6. Iteration 2 (Post-Hoc Validation of Diagnosis): ImageNet Backbone + `P5/32` (`configs/mnv3_p2p5.yaml`)

To test the exact two hypotheses from our v1 diagnosis — (1) ImageNet pretraining instead of training from scratch (rule 3 allows ImageNet) and (2) restoring a lightweight `P5/32` detection head alongside `P2/4–P4/16` — we built `configs/mnv3_p2p5.yaml`:
- **450,314 parameters** (5.3 GFLOPs fused @ 960): `MobileNetV3-Small` layers `0..9` (282,368 ImageNet-pretrained params up to stride 32) + compact FPN/PAN neck + `Detect(P2/4, P3/8, P4/16, P5/32)` (`reg_max=8`).
- Trained for 80 epochs with `scale=0.7`, `lr0=0.0015`; `conf=0.25` selected strictly on `val`.
- *Rule 1 transparency:* because v1's `eval` frames had already been inspected before designing v2, v1 remains our strictly blind primary submission and v2 is reported separately as a post-hoc experiment.

| Model | Params | Backbone | Heads | `eval` 0–200 m DetRate | Tracks found | `eval` Precision | `eval` mAP@0.5 (0–200 m) | ONNX INT8 size / CPU ms |
|---|---:|---|---|---:|---:|---:|---:|---:|
| v1 `tiny_p2_aifi` *(blind)* | 465,779 | Scratch | P2–P4 | 0.30 | 12 / 14 | 0.07 | 0.050 | 1.72 MB / 91.0 ms |
| **v2 `mnv3_p2p5`** *(post-hoc)* | **450,314** | **ImageNet MNV3-S** | **P2–P5** | **0.91** | **14 / 14** | **0.16** | **0.594** | **1.69 MB / 53.7 ms** |

Result: restoring `P5/32` + ImageNet pretraining eliminated the hood+trunk splitting completely (see `results/frames_v2/` and `results/eval_demo_v2.mp4`), jumping `eval` detection rate from `0.30 → 0.91` (14/14 tracks, median TTFD `0.10 s`) and `mAP@0.5` nearly **12×** (`0.050 → 0.594`, `0.533` overall) with fewer parameters. The remaining FPs on v2 are mostly large `P5` boxes on the bright green bike lane (a texture absent from all 4 training clips).

---

## Label cleaning details (moved from README section 2)

**Checking and correcting (`src/clean_labels.py`, `src/audit_sheets.py`):**
1. *Camera-motion-compensated tracking:* consecutive frames are aligned with Lucas–Kanade optical flow + RANSAC similarity transform; boxes are linked with Hungarian assignment gated by box diagonal and log-area consistency.
2. *Visual audit first pass:* we rendered contact sheets (`frames_XX.jpg`, `removed.jpg`, `weakest.jpg`) and inspected them by eye. Two systematic teacher failures jumped out immediately:
   - Single-model `RT-DETR` / `YOLO-World` detections on **static non-vehicles** (sheds/bleachers in `trainB`, orange traffic cones in `trainC`, rooftops/manholes in `trainD`, park kiosk/lamppost sign/red road barriers in `eval`) persisted across frames and survived a naive length-only filter.
   - Two giant full-scene boxes (>25% frame area) appeared in `eval`.
3. *Principled fixes:* we updated `keep_track()` to require **multi-model consensus** (`≥2` teachers on `≥25%` of track frames) OR **motion** (for long single-model tracks, velocity `≥ 2 px/frame` in camera-compensated coordinates), added an area cap (`≤ 25%` of frame), interpolated short gaps (`≤ 3` frames), repaired box-size outliers against the track's running median, and added 9 static `ignore_regions` in `data/labels/manual_edits.json` (swimming pool in `trainA`, utility box + cone row in `trainC`, roofs/manhole/red dividers in `trainD`).
4. *Second visual audit:* confirmed 46/48 weakest kept boxes in `eval` were real vehicles before the area cap removed the final 2 bad boxes.

## Deployment export, v1 (moved from README section 3)

- **Deployment export (`src/export_onnx.py`):** exported to ONNX FP32 (3.58 MB, 217.9 ms CPU), FP16 (1.83 MB, 176.0 ms), and **INT8 static QDQ** (1.72 MB, **91.0 ms / 11.0 FPS on CPU** — 2.4× speedup; calibrated strictly on 40 `train` frames). GPU latency is 7.1 ms/frame.

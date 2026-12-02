PY := .venv/bin/python
export YOLO_CONFIG_DIR := $(CURDIR)/.ultralytics
export PYTHONPATH := $(CURDIR)/src

.PHONY: setup frames label clean audit dataset train threshold eval render cv export all

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
	uv pip install --python $(PY) -r requirements.txt

frames:      ## videos in data/videos/{trainA..D,eval}.mp4 -> data/frames
	$(PY) src/extract_frames.py
label:       ## pretrained labellers (YOLO11x + YOLO-Worldv2-x + RT-DETR-l) -> data/labels/raw
	$(PY) src/autolabel.py
	$(PY) src/autolabel_rtdetr.py
clean:       ## track-based correction + manual edits -> data/labels/clean
	$(PY) src/clean_labels.py
audit:       ## contact sheets for visual review -> data/audit
	$(PY) src/audit_sheets.py
dataset:     ## YOLO dataset, train/val split from training clips only
	$(PY) src/build_dataset.py
train:
	$(PY) src/train.py --cfg configs/tiny_p2_aifi.yaml --name tiny_p2_aifi --epochs 80 --patience 20 --imgsz 960 --batch 4
threshold:   ## conf threshold chosen on val split
	$(PY) src/select_threshold.py --weights runs/tiny_p2_aifi/weights/best.pt --imgsz 960
eval:        ## per-band metrics on the eval clip
	$(PY) src/evaluate.py --run runs/tiny_p2_aifi
render:      ## result frames + demo video
	$(PY) src/render.py --run runs/tiny_p2_aifi
	ffmpeg -y -loglevel error -i results/eval_demo_raw.mp4 -c:v libx264 -crf 26 -pix_fmt yuv420p results/eval_demo.mp4 && rm results/eval_demo_raw.mp4

cv:          ## 4-fold leave-one-clip-out cross-validation on trainA..trainD
	for c in trainA trainB trainC trainD; do \
		$(PY) src/build_dataset.py --holdout $$c && \
		$(PY) src/train.py --cfg configs/tiny_p2_aifi.yaml --name cv_$$c --data data/yolo_cv_$$c/data.yaml --epochs 60 --patience 15 --imgsz 960 --batch 4 && \
		$(PY) src/select_threshold.py --weights runs/cv_$$c/weights/best.pt --holdout $$c --imgsz 960 && \
		$(PY) src/evaluate.py --run runs/cv_$$c --clip $$c || exit 1; \
	done
	$(PY) src/cv_summary.py

export:      ## export best model to ONNX FP32/FP16/INT8 (calibrated on train split only)
	$(PY) src/export_onnx.py --weights runs/tiny_p2_aifi/weights/best.pt --imgsz 960

all: frames label clean dataset train threshold eval render export

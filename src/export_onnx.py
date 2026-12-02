"""Export the trained <500k detector to ONNX (FP32, FP16, and INT8 static QDQ).

INT8 calibration uses ONLY frames from the training split (data/yolo/images/train),
keeping the held-out eval clip completely out of calibration (rule 1).
Also benchmarks file sizes and CPU inference latency via onnxruntime.
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

from common import DATA, ROOT, save_json


def letterbox_rgb(img_path: Path, imgsz: int) -> np.ndarray:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_h, pad_w = imgsz - nh, imgsz - nw
    top, left = pad_h // 2, pad_w // 2
    img = cv2.copyMakeBorder(img, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(img[None])


class TrainCalibrationReader(CalibrationDataReader):
    """Calibration reader sampling evenly from training images only."""

    def __init__(self, input_name: str, imgsz: int, n_samples: int = 40):
        imgs = sorted((DATA / "yolo" / "images" / "train").glob("*.jpg"))
        idx = np.linspace(0, len(imgs) - 1, min(n_samples, len(imgs)), dtype=int)
        self.paths = [imgs[i] for i in idx]
        self.input_name = input_name
        self.imgsz = imgsz
        self._iter = None

    def get_next(self):
        if self._iter is None:
            self._iter = iter(self.paths)
        p = next(self._iter, None)
        if p is None:
            return None
        return {self.input_name: letterbox_rgb(p, self.imgsz)}


def bench_ort(onnx_path: Path, imgsz: int, runs: int = 10, warmup: int = 3) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
    x = np.random.rand(1, 3, imgsz, imgsz).astype(dtype)
    for _ in range(warmup):
        sess.run(None, {inp.name: x})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {inp.name: x})
    return (time.perf_counter() - t0) / runs * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--out-dir", default="weights/export")
    ap.add_argument("--calib-samples", type=int, default=40)
    a = ap.parse_args()

    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    n_params = sum(p.numel() for p in model.model.parameters())

    # 1. FP32 ONNX
    exported = Path(model.export(format="onnx", imgsz=a.imgsz, simplify=True, opset=17, dynamic=False))
    fp32_path = out / "detector_fp32.onnx"
    shutil.copy2(exported, fp32_path)

    # 2. FP16 ONNX (Ultralytics half=True export or onnxruntime float16 converter)
    fp16_path = out / "detector_fp16.onnx"
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        m_fp32 = onnx.load(str(fp32_path))
        m_fp16 = convert_float_to_float16(m_fp32, keep_io_types=True)
        onnx.save(m_fp16, str(fp16_path))
    except Exception as e:
        print("FP16 conversion skipped:", e)
        fp16_path = None

    # 3. INT8 static QDQ quantization calibrated on training frames only
    prep_path = out / "detector_prep.onnx"
    int8_path = out / "detector_int8.onnx"
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
    sess = ort.InferenceSession(str(prep_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    reader = TrainCalibrationReader(inp_name, a.imgsz, a.calib_samples)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    prep_path.unlink(missing_ok=True)

    # 4. Size & CPU latency benchmark
    report = {"weights": a.weights, "params": n_params, "imgsz": a.imgsz, "models": {}}
    for tag, p in [("pt", Path(a.weights)), ("onnx_fp32", fp32_path), ("onnx_fp16", fp16_path), ("onnx_int8", int8_path)]:
        if p is None or not p.exists():
            continue
        entry = {"path": str(p.resolve().relative_to(ROOT)), "size_mb": round(p.stat().st_size / (1024 * 1024), 3)}
        if p.suffix == ".onnx":
            try:
                entry["cpu_latency_ms"] = round(bench_ort(p, a.imgsz), 1)
            except Exception as e:
                entry["cpu_latency_ms"] = f"err: {e}"
        report["models"][tag] = entry

    save_json(report, ROOT / "results" / "onnx_benchmark.json")
    print(report)


if __name__ == "__main__":
    main()

"""Train the <500k-parameter detector from scratch (no pretrained weights exist for
this architecture; COCO weights of yolo11n cannot be loaded after the channel cut).

Checkpoint and epoch count are chosen on the validation split only:
ultralytics keeps best.pt by val fitness (0.1*mAP50 + 0.9*mAP50-95) and stops
after `patience` epochs without improvement.
"""
import argparse

from ultralytics import YOLO

from common import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/tiny_p2.yaml")
    ap.add_argument("--name", default="tiny_p2")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args()
    model = YOLO(str(ROOT / a.cfg))
    n = sum(p.numel() for p in model.model.parameters())
    print(f"parameters: {n:,}")
    assert n < 500_000, n
    model.train(data=str(ROOT / a.data), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz,
                batch=a.batch, project=str(ROOT / "runs"), name=a.name, exist_ok=True, single_cls=True,
                optimizer="AdamW", lr0=a.lr0, cos_lr=True, warmup_epochs=3,
                mosaic=1.0, close_mosaic=10, scale=a.scale, translate=0.1, degrees=10.0, flipud=0.5, fliplr=0.5,
                hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, mixup=0.0, max_det=300,
                workers=4, cache=False, amp=True, plots=True, seed=0, deterministic=False, pretrained=False)


if __name__ == "__main__":
    main()

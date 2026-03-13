#!/usr/bin/env python3
"""
YOLOv8 Training Script for Electrical Symbol Detection
"""

import os
from ultralytics import YOLO

# Configuration
DATA_YAML = "/home/user/persistent/BIMBOM/yolov8_dataset_latest/data.yaml"

MODEL_SIZE = "n"        # n, s, m, l, x
EPOCHS = 100
IMG_SIZE = 1024          # consider 960/1024 if symbols are small
BATCH = -1              # -1 = auto batch (safer). Or set 16 if you prefer fixed.
DEVICE = 0              # 0 or "cpu"
WORKERS = 16             # try 8/16 depending on CPU
CACHE = False         # "ram" if you have lots of RAM, else "disk" or False

PROJECT_DIR = "/home/user/persistent/BIMBOM/yolo_runs_claude_latest"
RUN_NAME = f"detector_yolov8{MODEL_SIZE}_img{IMG_SIZE}"

print("=" * 60)
print("YOLOv8 Training Configuration")
print("=" * 60)
print(f"Data config: {DATA_YAML}")
print(f"Model: yolov8{MODEL_SIZE}.pt")
print(f"Epochs: {EPOCHS}")
print(f"Image size: {IMG_SIZE}")
print(f"Batch: {BATCH}")
print(f"Device: {DEVICE}")
print(f"Workers: {WORKERS}")
print(f"Cache: {CACHE}")
print(f"Project: {PROJECT_DIR}")
print(f"Run name: {RUN_NAME}")
print("=" * 60)


def train_model():
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(f"data.yaml not found at {DATA_YAML}")

    print(f"\n📦 Loading pretrained YOLOv8{MODEL_SIZE} model...")
    model = YOLO(f"yolov8{MODEL_SIZE}.pt")

    print("\n🚀 Starting training...\n")

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        cache=CACHE,
        amp=True,            # mixed precision on GPU
        patience=20,
        save=True,
        save_period=10,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
        plots=True,

        # Optional tuning (often helps a bit)
        cos_lr=True,
        optimizer="AdamW",
        lr0=0.005,
    )

    print("\n" + "=" * 60)
    print("✅ Training completed!")
    print("=" * 60)
    print(f"Run directory: {results.save_dir}")
    print(f"Best weights:  {results.save_dir}/weights/best.pt")
    print(f"Last weights:  {results.save_dir}/weights/last.pt")
    print("=" * 60)

    print("\n📊 Validating model on validation set...")
    metrics = model.val(data=DATA_YAML, imgsz=IMG_SIZE, device=DEVICE)

    print("\n" + "=" * 60)
    print("Validation Metrics:")
    print("=" * 60)
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    print("=" * 60)

    return model


if __name__ == "__main__":
    try:
        train_model()
        print("\n✅ All done!")
    except Exception as e:
        print(f"\n❌ Error during training: {e}")

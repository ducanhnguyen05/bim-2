#!/usr/bin/env python3
from ultralytics import YOLO
import os
from datetime import datetime

DATA_YAML = "/home/user/persistent/BIMBOM/yolov8_dataset3/data.yaml"
MODEL_SIZE = "n"
EPOCHS = 100
IMG_SIZE = 1024
BATCH_SIZE = 16
DEVICE = 0

RUN_NAME = f"detector_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
PROJECT_DIR = "/home/user/persistent/BIMBOM/yolo_runs_gpt"

def train_model():
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(f"data.yaml not found: {DATA_YAML}")

    print(f"Loading YOLOv8{MODEL_SIZE} pretrained model...")
    model = YOLO(f"yolov8{MODEL_SIZE}.pt", task="detect")  # force detect task

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,

        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=False,

        # Training behavior
        patience=20,
        save=True,
        save_period=10,
        plots=True,

        # Practical improvements
        rect=True,          # good for plan images
        cache=False,         # speed
        workers=8,          # adjust to your machine
        close_mosaic=10,    # cleaner convergence at end

        # Optional stability knobs (uncomment if needed)
        optimizer="AdamW",
        # lr0=0.003,
    )

    save_dir = model.trainer.save_dir
    print("\n✅ Training completed!")
    print(f"Run folder: {save_dir}")
    print(f"Best model:  {save_dir}/weights/best.pt")
    print(f"Last model:  {save_dir}/weights/last.pt")

    print("\n📊 Validating...")
    metrics = model.val(data=DATA_YAML, imgsz=IMG_SIZE, device=DEVICE)
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")

    return model

if __name__ == "__main__":
    try:
        train_model()
        print("\n✅ Done.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
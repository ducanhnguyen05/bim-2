#!/usr/bin/env python3
"""
YOLOv8 Testing and Inference Script for Electrical Symbol Detection
"""

from ultralytics import YOLO
import cv2
import os
from pathlib import Path

# Configuration
MODEL_PATH = "/home/user/persistent/BIMBOM/yolo_runs_claude_5/detector_yolov8n_img1024/weights/best.pt"
TEST_SOURCE = "/home/user/persistent/BIMBOM/yolov8_dataset3/images/test"
OUTPUT_DIR = "/home/user/persistent/BIMBOM/final_output_5/test_results"
CONFIDENCE_THRESHOLD = 0.25  # Minimum confidence for detection
IOU_THRESHOLD = 0.45  # IoU threshold for NMS

print("="*60)
print("YOLOv8 Testing Configuration")
print("="*60)
print(f"Model: {MODEL_PATH}")
print(f"Test source: {TEST_SOURCE}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
print(f"IoU threshold: {IOU_THRESHOLD}")
print("="*60)

def test_model():
    """Run inference on test images (memory-safe streaming)"""

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        return
    if not os.path.exists(TEST_SOURCE):
        print(f"❌ Error: Test source not found at {TEST_SOURCE}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n📦 Loading trained model from {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)

    print(f"\n🔍 Running inference on {TEST_SOURCE} (streaming)...")

    # IMPORTANT: stream=True prevents loading all results into RAM
    results_iter = model.predict(
        source=TEST_SOURCE,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=1024,        # keep your size; if still killed, try 640
        batch=1,           # safest; later try 2/4 if stable
        stream=True,       # <<< key fix
        save=True,
        save_txt=True,
        save_conf=True,
        project=OUTPUT_DIR,
        name='predictions',
        exist_ok=False,    # make a new folder each run
        verbose=False,     # reduce console spam
        line_width=2,
    )

    print("\n" + "="*60)
    print("Detection Summary (streaming)")
    print("="*60)

    total_detections = 0
    total_images = 0

    # iterate results one-by-one; nothing big stored in RAM
    for r in results_iter:
        total_images += 1
        total_detections += len(r.boxes)

        # print progress every 200 images
        if total_images % 200 == 0:
            print(f"Processed {total_images} images | total detections: {total_detections}")

    print("="*60)
    print(f"Processed images: {total_images}")
    print(f"Total detections: {total_detections}")
    print(f"Results saved to: {OUTPUT_DIR}/predictions*/")
    print("="*60)

def test_on_real_drawing():
    """Test model on your actual electrical drawings"""
    
    drawing_path = input("\nEnter path to your real electrical drawing (or press Enter to skip): ").strip()
    
    if not drawing_path or not os.path.exists(drawing_path):
        print("Skipping real drawing test.")
        return
    
    print(f"\n🔍 Testing on real drawing: {drawing_path}")
    
    model = YOLO(MODEL_PATH)
    
    # Run inference
    results = model.predict(
        source=drawing_path,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        save=True,
        project=OUTPUT_DIR,
        name='real_drawing_test',
        exist_ok=True,
        show_labels=True,
        show_conf=True,
        line_width=3,
    )
    
    result = results[0]
    num_detections = len(result.boxes)
    
    print("\n" + "="*60)
    print("Real Drawing Detection Results")
    print("="*60)
    print(f"Detected {num_detections} light(s)")
    
    if num_detections > 0:
        confidences = result.boxes.conf.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        
        for i, (box, conf) in enumerate(zip(boxes, confidences)):
            x1, y1, x2, y2 = box
            print(f"Light {i+1}:")
            print(f"  Position: ({int(x1)}, {int(y1)}) to ({int(x2)}, {int(y2)})")
            print(f"  Confidence: {conf:.2%}")
    
    print(f"\nResult saved to: {OUTPUT_DIR}/real_drawing_test/")
    print("="*60)

def evaluate_on_test_set():
    """Evaluate model performance on test set"""
    
    data_yaml = input("\nEnter path to data.yaml (or press Enter to skip evaluation): ").strip()
    
    if not data_yaml or not os.path.exists(data_yaml):
        print("Skipping test set evaluation.")
        return
    
    print(f"\n📊 Evaluating on test set...")
    
    model = YOLO(MODEL_PATH)
    
    # Run validation on test set
    metrics = model.val(
        data=data_yaml,
        split='test',  # Use test set
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
    )
    
    print("\n" + "="*60)
    print("Test Set Evaluation Metrics")
    print("="*60)
    print(f"mAP50 (IoU=0.5): {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"F1-Score: {2 * (metrics.box.mp * metrics.box.mr) / (metrics.box.mp + metrics.box.mr):.4f}")
    print("="*60)

if __name__ == "__main__":
    try:
        # Run inference on test images
        results = test_model()
        
        # Optionally test on real drawing
        test_on_real_drawing()
        
        # Optionally evaluate on test set
        evaluate_on_test_set()
        
        print("\n✅ Testing complete!")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
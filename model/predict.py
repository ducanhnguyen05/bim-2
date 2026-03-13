#!/usr/bin/env python3
"""
Simple prediction script for a single image using trained YOLOv8 model
"""

from ultralytics import YOLO
import cv2
import os

# Configuration
MODEL_PATH = "/home/user/persistent/BIMBOM/yolo_runs_claude_latest/detector_enhanced/weights/best.pt"
IMAGE_PATH = input("Enter path to image to predict: ").strip()
OUTPUT_DIR = "/home/user/persistent/BIMBOM/out/report_image"
CONFIDENCE_THRESHOLD = 0.25  # Adjust if needed (lower = more detections, higher = fewer but more confident)

print("="*60)
print("YOLOv8 Prediction")
print("="*60)
print(f"Model: {MODEL_PATH}")
print(f"Image: {IMAGE_PATH}")
print(f"Output: {OUTPUT_DIR}")
print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
print("="*60)

# Check if files exist
if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: Model not found at {MODEL_PATH}")
    exit(1)

if not os.path.exists(IMAGE_PATH):
    print(f"❌ Error: Image not found at {IMAGE_PATH}")
    exit(1)

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model
print("\n📦 Loading model...")
model = YOLO(MODEL_PATH)

# Run prediction
print(f"\n🔍 Running prediction on {os.path.basename(IMAGE_PATH)}...")
results = model.predict(
    source=IMAGE_PATH,
    conf=CONFIDENCE_THRESHOLD,
    save=True,
    save_txt=True,      # Save detection coordinates
    save_conf=True,     # Save confidence scores
    project=OUTPUT_DIR,
    name='result',
    exist_ok=True,
    show_labels=True,
    show_conf=True,
    line_width=3,
)

# Get results
result = results[0]
num_detections = len(result.boxes)

print("\n" + "="*60)
print("Detection Results")
print("="*60)
print(f"Total lights detected: {num_detections}")

if num_detections > 0:
    # Get detection details
    boxes = result.boxes.xyxy.cpu().numpy()  # Bounding boxes
    confidences = result.boxes.conf.cpu().numpy()  # Confidence scores
    classes = result.boxes.cls.cpu().numpy()  # Class IDs
    
    print("\nDetailed Results:")
    print("-" * 60)
    for i, (box, conf, cls) in enumerate(zip(boxes, confidences, classes)):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        print(f"\nLight {i+1}:")
        print(f"  Position: ({int(center_x)}, {int(center_y)})")
        print(f"  Bounding Box: ({int(x1)}, {int(y1)}) to ({int(x2)}, {int(y2)})")
        print(f"  Size: {int(width)} × {int(height)} pixels")
        print(f"  Confidence: {conf:.2%}")
else:
    print("\n⚠️  No lights detected in this image.")
    print("Try adjusting the confidence threshold if you expect detections.")

# Print output location
print("\n" + "="*60)
print("Output Files")
print("="*60)
annotated_image = os.path.join(OUTPUT_DIR, 'result', os.path.basename(IMAGE_PATH))
labels_file = os.path.join(OUTPUT_DIR, 'result/labels', os.path.basename(IMAGE_PATH).replace('.png', '.txt'))

print(f"Annotated image: {annotated_image}")
print(f"Detection coordinates: {labels_file}")
print("="*60)

# Optional: Display summary statistics
if num_detections > 0:
    avg_confidence = confidences.mean()
    min_confidence = confidences.min()
    max_confidence = confidences.max()
    
    print("\nStatistics:")
    print(f"  Average confidence: {avg_confidence:.2%}")
    print(f"  Min confidence: {min_confidence:.2%}")
    print(f"  Max confidence: {max_confidence:.2%}")
    print("="*60)

print("\n✅ Prediction complete!")
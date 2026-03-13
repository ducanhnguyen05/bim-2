#!/usr/bin/env python3
"""
Diagnostic tool to analyze missed detections
Shows confidence scores for all detections, helping identify threshold issues
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os

# Configuration
MODEL_PATH = input("Enter path to trained model: ").strip()
IMAGE_PATH = input("Enter path to image with missing detections: ").strip()
OUTPUT_DIR = input("Enter output directory: ").strip()

print("="*60)
print("Detection Diagnostic Tool")
print("="*60)

if not os.path.exists(MODEL_PATH) or not os.path.exists(IMAGE_PATH):
    print("Error: Files not found")
    exit(1)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model and image
model = YOLO(MODEL_PATH)
image = cv2.imread(IMAGE_PATH)

# Run detection with VERY LOW threshold to see everything the model considers
print("\n🔍 Running detection with very low threshold (0.01)...")
print("This shows EVERYTHING the model considers, including low-confidence detections\n")

results = model.predict(
    source=IMAGE_PATH,
    conf=0.01,  # Very low threshold
    verbose=False,
)

result = results[0]
boxes = result.boxes

if len(boxes) == 0:
    print("❌ No detections at all! Model might have issues.")
    exit(1)

# Get all detection info
xyxy = boxes.xyxy.cpu().numpy()
confidences = boxes.conf.cpu().numpy()
classes = boxes.cls.cpu().numpy()
class_names = model.names

# Sort by confidence (lowest first)
sorted_indices = np.argsort(confidences)

print("="*60)
print("All Detections (Sorted by Confidence)")
print("="*60)
print(f"{'#':<4} {'Class':<15} {'Confidence':<12} {'Position (x,y)':<20} {'Size'}")
print("-"*60)

# Statistics by class
class_stats = {}
for cls_id in class_names.keys():
    class_stats[cls_id] = {
        'name': class_names[cls_id],
        'confidences': [],
        'count': 0
    }

for idx, i in enumerate(sorted_indices):
    cls_id = int(classes[i])
    conf = confidences[i]
    box = xyxy[i]
    
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    width = x2 - x1
    height = y2 - y1
    
    class_name = class_names[cls_id]
    class_stats[cls_id]['confidences'].append(conf)
    class_stats[cls_id]['count'] += 1
    
    # Mark low confidence detections
    marker = " ⚠️ LOW" if conf < 0.25 else ""
    
    print(f"{idx+1:<4} {class_name:<15} {conf:<12.4f} ({int(center_x)}, {int(center_y)})<20 {int(width)}×{int(height)}{marker}")

# Class statistics
print("\n" + "="*60)
print("Statistics by Class")
print("="*60)

for cls_id, stats in class_stats.items():
    if stats['count'] > 0:
        confs = np.array(stats['confidences'])
        print(f"\n{stats['name']}:")
        print(f"  Total detections: {stats['count']}")
        print(f"  Confidence range: {confs.min():.4f} - {confs.max():.4f}")
        print(f"  Average confidence: {confs.mean():.4f}")
        print(f"  Below 0.25: {np.sum(confs < 0.25)} detections")
        print(f"  Below 0.15: {np.sum(confs < 0.15)} detections")
        print(f"  Below 0.10: {np.sum(confs < 0.10)} detections")

# Create visualization with ALL detections
print("\n🎨 Creating visualization with ALL detections...")

output_image = image.copy()

for i, box in enumerate(xyxy):
    cls_id = int(classes[i])
    conf = confidences[i]
    x1, y1, x2, y2 = map(int, box)
    
    class_name = class_names[cls_id]
    
    # Color based on confidence
    if conf >= 0.25:
        color = (0, 255, 0)  # Green - normal detections
    elif conf >= 0.15:
        color = (0, 255, 255)  # Yellow - medium confidence
    elif conf >= 0.10:
        color = (0, 165, 255)  # Orange - low confidence
    else:
        color = (0, 0, 255)  # Red - very low confidence
    
    # Draw box
    cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 2)
    
    # Label
    label = f"{class_name} {conf:.2f}"
    (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(output_image, (x1, y1-label_h-5), (x1+label_w, y1), color, -1)
    cv2.putText(output_image, label, (x1, y1-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

# Save
output_path = os.path.join(OUTPUT_DIR, 'all_detections_with_confidence.png')
cv2.imwrite(output_path, output_image)

print(f"\n✅ Visualization saved to: {output_path}")

# Add legend
print("\n" + "="*60)
print("Color Legend in Output Image")
print("="*60)
print("🟢 Green:  Confidence ≥ 0.25 (normal threshold)")
print("🟡 Yellow: Confidence 0.15-0.24 (medium)")
print("🟠 Orange: Confidence 0.10-0.14 (low)")
print("🔴 Red:    Confidence < 0.10 (very low)")

print("\n" + "="*60)
print("Analysis and Recommendations")
print("="*60)

# Find the 2 lowest confidence socket detections
socket_cls_id = None
for cls_id, name in class_names.items():
    if 'socket' in name.lower() or 'outlet' in name.lower():
        socket_cls_id = cls_id
        break

if socket_cls_id is not None:
    socket_confs = [confidences[i] for i in range(len(classes)) if classes[i] == socket_cls_id]
    
    if len(socket_confs) > 0:
        socket_confs_sorted = sorted(socket_confs)
        
        print(f"\nSocket detections: {len(socket_confs)}")
        print(f"Lowest confidence sockets:")
        for i, conf in enumerate(socket_confs_sorted[:5]):  # Show 5 lowest
            print(f"  {i+1}. Confidence: {conf:.4f}")
        
        if len(socket_confs_sorted) >= 2:
            two_lowest = socket_confs_sorted[:2]
            if two_lowest[0] < 0.25 or two_lowest[1] < 0.25:
                print(f"\n⚠️  The 2 lowest confidence sockets have confidences:")
                print(f"     {two_lowest[0]:.4f} and {two_lowest[1]:.4f}")
                print(f"\n💡 RECOMMENDATION: These might be your missing sockets!")
                print(f"   Current threshold: 0.25")
                print(f"   Recommended: {max(0.05, min(two_lowest) - 0.02):.2f}")

print("\n" + "="*60)
print("Next Steps:")
print("="*60)
print("1. Check the output image - look for yellow/orange/red boxes")
print("2. These colored boxes are being filtered out by your threshold")
print("3. If they're actual sockets, lower your confidence threshold")
print("4. Re-run prediction with the recommended threshold")
print("="*60)
import cv2
import numpy as np
import os

# Configuration
#DRAWING_PATH = '/home/user/persistent/BIMBOM/out/debug/device_color_filter/page_000_red_orange_on_white.png'
DRAWING_PATH = '/home/user/persistent/BIMBOM/out/rendered/page_000.png'
OUTPUT_DIR = '/home/user/persistent/BIMBOM/shape_detection'
CROP_SIZE = 2000
OVERLAP = 300

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/crops", exist_ok=True)

print("=== Loading Image ===")
drawing = cv2.imread(DRAWING_PATH, 0)
print(f"Drawing size: {drawing.shape}")

# Prepare full image for visualization
drawing_color = cv2.cvtColor(drawing, cv2.COLOR_GRAY2BGR)

# Calculate crop grid
height, width = drawing.shape
stride = CROP_SIZE - OVERLAP
rows = int(np.ceil((height - OVERLAP) / stride))
cols = int(np.ceil((width - OVERLAP) / stride))

print(f"\n=== Processing {rows}x{cols} = {rows*cols} crops ===")

all_detections = []
total_matches = 0

def is_diamond_shape(contour):
    """Check if a contour is diamond-shaped"""
    # Get the approximated polygon
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
    
    # Diamond should have 4 vertices
    if len(approx) != 4:
        return False
    
    # Check area (filter out very small or very large shapes)
    area = cv2.contourArea(contour)
    if area < 1000 or area > 100000:  # Adjust these values based on your symbols
        return False
    
    # Get bounding box aspect ratio
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / h
    
    # Diamond should be roughly square (aspect ratio close to 1)
    if aspect_ratio < 0.7 or aspect_ratio > 1.3:
        return False
    
    # Check if it's rotated ~45 degrees (diamond orientation)
    # Get the minimum area rectangle
    rect = cv2.minAreaRect(contour)
    angle = rect[2]
    
    # Diamond should be rotated around 45 degrees
    # Normalize angle to 0-90 range
    if angle < -45:
        angle = 90 + angle
    
    # Allow some tolerance (30-60 degrees)
    if not (30 < angle < 60 or -60 < angle < -30):
        return False
    
    return True

# Process each crop
for row in range(rows):
    for col in range(cols):
        # Calculate crop coordinates
        y_start = row * stride
        x_start = col * stride
        y_end = min(y_start + CROP_SIZE, height)
        x_end = min(x_start + CROP_SIZE, width)
        
        # Extract crop
        crop = drawing[y_start:y_end, x_start:x_end]
        crop_id = f"crop_r{row:02d}_c{col:02d}"
        
        # Apply threshold to get binary image
        _, binary = cv2.threshold(crop, 200, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter for diamond shapes
        diamonds = [c for c in contours if is_diamond_shape(c)]
        
        if diamonds:
            crop_color = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            
            for diamond in diamonds:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(diamond)
                
                # Draw blue box on crop
                cv2.rectangle(crop_color, (x, y), (x + w, y + h), (255, 0, 0), 3)
                
                # Global coordinates
                global_x = x_start + x
                global_y = y_start + y
                all_detections.append((global_x, global_y, w, h))
                
                # Draw on full image
                cv2.rectangle(drawing_color, 
                            (global_x, global_y),
                            (global_x + w, global_y + h),
                            (255, 0, 0), 8)
            
            # Save crop with detections
            crop_output_path = f"{OUTPUT_DIR}/crops/{crop_id}_diamonds_{len(diamonds)}.png"
            cv2.imwrite(crop_output_path, crop_color)
            
            total_matches += len(diamonds)
            print(f"  {crop_id}: {len(diamonds)} diamonds - saved")

print(f"\n=== Detection Summary ===")
print(f"Total crops processed: {rows * cols}")
print(f"Total diamonds found: {total_matches}")

# Remove duplicates from overlapping regions
unique_detections = []
tolerance = 50  # pixels

for x, y, w, h in all_detections:
    is_duplicate = False
    for ux, uy, uw, uh in unique_detections:
        if abs(x - ux) < tolerance and abs(y - uy) < tolerance:
            is_duplicate = True
            break
    if not is_duplicate:
        unique_detections.append((x, y, w, h))

print(f"After removing duplicates: {len(unique_detections)} unique diamonds")

# Save full image
full_output_path = f"{OUTPUT_DIR}/full_image_detections.png"
cv2.imwrite(full_output_path, drawing_color)
print(f"\n✓ Full image saved to: {full_output_path}")

# Create preview
preview_scale = 0.15
preview = cv2.resize(drawing_color, 
                     (int(drawing_color.shape[1] * preview_scale),
                      int(drawing_color.shape[0] * preview_scale)))
preview_path = f"{OUTPUT_DIR}/preview_detections.png"
cv2.imwrite(preview_path, preview)
print(f"✓ Preview saved to: {preview_path}")

# Save coordinates
coords_path = f"{OUTPUT_DIR}/detection_coordinates.txt"
with open(coords_path, 'w') as f:
    f.write(f"Total detections: {len(unique_detections)}\n\n")
    f.write("Coordinates (x, y, width, height):\n")
    for i, (x, y, w, h) in enumerate(unique_detections, 1):
        f.write(f"{i}. ({x}, {y}, {w}, {h})\n")

print(f"✓ Coordinates saved to: {coords_path}")
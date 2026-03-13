import cv2
import numpy as np

def is_square_or_diamond(cnt):
    """Checks if a contour strictly matches a square or diamond geometry."""
    # 1. Perimeter-based approximation
    peri = cv2.arcLength(cnt, True)
    # epsilon is the precision; 3-4% of perimeter is ideal for symbols
    approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
    
    # 2. Geometry Check: Must have 4 corners
    if len(approx) != 4:
        return False
    
    # 3. Convexity Check: Squares must be convex (no dents)
    if not cv2.isContourConvex(approx):
        return False

    # 4. Aspect Ratio and Solidity
    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = float(w) / h
    area = cv2.contourArea(cnt)
    rect_area = w * h
    solidity = float(area) / rect_area if rect_area > 0 else 0

    # Rules: 
    # - Aspect ratio close to 1 (0.7 to 1.3 to allow for diamonds)
    # - Solidity should be high (>0.8) meaning it fills its bounding box
    if 0.7 <= aspect_ratio <= 1.3 and solidity > 0.1: # Solidity is low for thin outlines
        return True
    
    return False

def detect_in_tile(tile, offset_x, offset_y):
    hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
    
    # Targeting the Red-Orange symbols
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([20, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    
    mask = cv2.add(mask1, mask2)
    
    # Morphological opening to remove tiny noise (dots/text bits)
    kernel = np.ones((2,2), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    found_boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 10: # Minimum size to ignore text noise
            if is_square_or_diamond(cnt):
                x, y, w, h = cv2.boundingRect(cnt)
                found_boxes.append((x + offset_x, y + offset_y, w, h))
    return found_boxes

# --- Main Processing Loop ---
image_path = '/home/user/persistent/BIMBOM/out/debug/device_color_filter/page_000_red_orange_on_white.png'
img = cv2.imread(image_path)
output_img = img.copy()
height, width = img.shape[:2]

tile_size = 800 # Slightly larger tiles for better context
all_squares = []

for y in range(0, height, tile_size):
    for x in range(0, width, tile_size):
        tile = img[y:min(y + tile_size, height), x:min(x + tile_size, width)]
        all_squares.extend(detect_in_tile(tile, x, y))

# Draw the results
for (bx, by, bw, bh) in all_squares:
    cv2.rectangle(output_img, (bx, by), (bx + bw, by + bh), (255, 0, 0), 2)

print(f"Strict Detection Finished. Found: {len(all_squares)}")
cv2.imwrite('refined_squares.png', output_img)
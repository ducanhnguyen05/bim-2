from pathlib import Path
import cv2

root = Path("/home/user/persistent/BIMBOM/yolov8_dataset3/images")
bad = []

for p in root.rglob("*.png"):
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        bad.append(p)

print("Bad images:", len(bad))
for p in bad[:50]:
    print(p)
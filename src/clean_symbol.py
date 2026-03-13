import cv2
import numpy as np

def remove_small_blob_keep_largest(in_path, out_path):
    # Read with alpha if present
    img = cv2.imread(in_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Cannot read: {in_path}")

    # Make a binary mask of "ink" pixels
    if img.ndim == 2:
        mask = (img > 0).astype(np.uint8) * 255
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        has_alpha = False
    elif img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        mask = (alpha > 0).astype(np.uint8) * 255
        has_alpha = True
    else:  # BGR
        bgr = img
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = (gray < 250).astype(np.uint8) * 255  # non-white
        has_alpha = False

    # Connected components on mask
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        cv2.imwrite(out_path, img)
        return

    # Find largest component (ignore background label 0)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + int(np.argmax(areas))

    # Build mask for only the largest blob
    keep = (labels == largest_label).astype(np.uint8) * 255

    # Optional: fill tiny holes / smooth edges a bit
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, k, iterations=1)

    if has_alpha:
        out = img.copy()
        out[:, :, 3] = keep  # keep only largest blob in alpha
        cv2.imwrite(out_path, out)
    else:
        # Paint removed pixels white
        out = bgr.copy()
        out[keep == 0] = (255, 255, 255)
        cv2.imwrite(out_path, out)

# Example:
remove_small_blob_keep_largest(
    "/home/user/persistent/BIMBOM/out/symbol_library2/page_000/crops/page000_sym_00155_switch.png",
    "/home/user/persistent/BIMBOM/out/symbol_library2/page_000/crops/page000_sym_00155_switch_clean.png"
)

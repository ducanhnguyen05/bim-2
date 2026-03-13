import os
from pathlib import Path
import cv2
import numpy as np


# ---------------- CONFIG ----------------
IMG_PATH = "/home/user/persistent/BIMBOM/out/debug/device_color_filter/page_000_red_orange_on_white.png"

OUT_DIR = "/home/user/persistent/BIMBOM/out/debug/diamond_detect_no_lmm_v2"
TILES_DIR = os.path.join(OUT_DIR, "tiles")
TILES_BOXED_DIR = os.path.join(OUT_DIR, "tiles_boxed")
MASKS_DIR = os.path.join(OUT_DIR, "tile_masks")
TILES_REJECTED_DIR = os.path.join(OUT_DIR, "tiles_rejected")
FULL_BOXED_PATH = os.path.join(OUT_DIR, "page_000_diamonds_boxed.png")
DETECTIONS_TXT = os.path.join(OUT_DIR, "detections_xyxy.txt")

# Tiling
TILE_SIZE = 1024
OVERLAP = 0.30

# Binary extraction (red/orange on white)
NONWHITE_THRESH = 250  # slightly more permissive than 245

# Morphology to close tiny gaps
CLOSE_KERNEL = (7, 7)
DILATE_ITERS = 1
CLOSE_ITERS = 2

# Candidate filters (more permissive for debug)
MIN_AREA = 80
MAX_AREA = 200000  # <<< IMPORTANT: much larger
ASPECT_MAX = 3.0
RECT_FILL_MIN = 0.05  # allow low for now
SIDE_RATIO_MAX = 2.0
ANGLE_TOL_DEG = 30  # relaxed

# NMS
NMS_IOU_THRESH = 0.4


# -------------- Helpers --------------
def ensure_dirs():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(TILES_DIR).mkdir(parents=True, exist_ok=True)
    Path(TILES_BOXED_DIR).mkdir(parents=True, exist_ok=True)
    Path(MASKS_DIR).mkdir(parents=True, exist_ok=True)
    Path(TILES_REJECTED_DIR).mkdir(parents=True, exist_ok=True)


def tile_generator(w, h, tile_size, overlap):
    step = int(tile_size * (1.0 - overlap))
    step = max(step, 1)
    for y0 in range(0, h, step):
        y1 = min(y0 + tile_size, h)
        if y1 == h:
            y0 = max(0, h - tile_size)
            y1 = h
        for x0 in range(0, w, step):
            x1 = min(x0 + tile_size, w)
            if x1 == w:
                x0 = max(0, w - tile_size)
                x1 = w
            yield x0, y0, x1, y1
        if y1 == h:
            break


def to_binary_mask(tile_bgr):
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray < NONWHITE_THRESH).astype(np.uint8) * 255

    if DILATE_ITERS > 0:
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=DILATE_ITERS)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones(CLOSE_KERNEL, np.uint8), iterations=CLOSE_ITERS
    )
    # Light open to remove isolated pixels (keep it gentle)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    return mask


def angle_deg(p0, p1, p2):
    v1 = (p0 - p1).astype(np.float32)
    v2 = (p2 - p1).astype(np.float32)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cosang = float(np.dot(v1, v2) / (n1 * n2))
    cosang = max(-1.0, min(1.0, cosang))
    return np.degrees(np.arccos(cosang))


def order_quad(pts):
    pts = np.array(pts, dtype=np.float32)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    idx = np.argsort(ang)
    return pts[idx]


def polygon_side_lengths(pts4):
    pts = np.array(pts4, dtype=np.float32)
    lens = []
    for i in range(4):
        lens.append(float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])))
    return lens


def is_squareish(contour, dbg):
    # dbg is a dict of counters for rejection reasons
    area = cv2.contourArea(contour)
    if area < MIN_AREA:
        dbg["rej_small_area"] += 1
        return None
    if area > MAX_AREA:
        dbg["rej_big_area"] += 1
        return None

    x, y, w, h = cv2.boundingRect(contour)
    ar = max(w, h) / max(1, min(w, h))
    if ar > ASPECT_MAX:
        dbg["rej_aspect"] += 1
        return None

    rect = cv2.minAreaRect(contour)
    (cx, cy), (rw, rh), _ = rect
    rect_area = max(rw * rh, 1e-6)
    fill = area / rect_area
    if fill < RECT_FILL_MIN:
        dbg["rej_fill"] += 1
        return None

    peri = cv2.arcLength(contour, True)
    if peri < 1e-6:
        dbg["rej_peri"] += 1
        return None

    # Make it more stable for broken outlines: approximate convex hull instead of raw contour
    hull = cv2.convexHull(contour)
    peri_h = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.02 * peri_h, True)  # tighter than 0.04
    if len(approx) != 4:
        dbg["rej_not4"] += 1
        return None
    if not cv2.isContourConvex(approx):
        dbg["rej_not_convex"] += 1
        return None

    pts = order_quad(approx.reshape(-1, 2))

    # Angles ~ 90
    for i in range(4):
        p0 = pts[(i - 1) % 4]
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        a = angle_deg(p0, p1, p2)
        if a is None or abs(a - 90.0) > ANGLE_TOL_DEG:
            dbg["rej_angles"] += 1
            return None

    # Side lengths similar
    lens = polygon_side_lengths(pts)
    mn, mx = min(lens), max(lens)
    if mn < 1e-6 or (mx / mn) > SIDE_RATIO_MAX:
        dbg["rej_sides"] += 1
        return None

    # Use minAreaRect bbox for output
    box = cv2.boxPoints(rect).astype(np.int32)
    bx0, by0 = int(box[:, 0].min()), int(box[:, 1].min())
    bx1, by1 = int(box[:, 0].max()), int(box[:, 1].max())
    dbg["accept"] += 1
    return (bx0, by0, bx1, by1), float(fill)


def iou_xyxy(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else (inter / union)


def nms(dets, iou_thresh):
    dets = sorted(dets, key=lambda x: x[1], reverse=True)
    kept = []
    while dets:
        best = dets.pop(0)
        kept.append(best)
        dets = [d for d in dets if iou_xyxy(best[0], d[0]) < iou_thresh]
    return kept


def draw_boxes(img_bgr, boxes, color, thickness=2):
    out = img_bgr.copy()
    for (x0, y0, x1, y1) in boxes:
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)
    return out


# -------------- Main --------------
def main():
    ensure_dirs()

    img = cv2.imread(IMG_PATH)
    if img is None:
        raise RuntimeError(f"Could not read image: {IMG_PATH}")
    H, W = img.shape[:2]
    print(f"[INFO] Loaded {IMG_PATH} size={W}x{H}")

    global_dets = []  # (global_xyxy, score)

    tile_idx = 0
    for x0, y0, x1, y1 in tile_generator(W, H, TILE_SIZE, OVERLAP):
        tile = img[y0:y1, x0:x1]
        mask = to_binary_mask(tile)

        tile_name = f"tile_{tile_idx:05d}_x{x0}_y{y0}_w{x1-x0}_h{y1-y0}"
        cv2.imwrite(os.path.join(TILES_DIR, tile_name + ".png"), tile)
        cv2.imwrite(os.path.join(MASKS_DIR, tile_name + "_mask.png"), mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dbg = {
            "contours": len(contours),
            "rej_small_area": 0,
            "rej_big_area": 0,
            "rej_aspect": 0,
            "rej_fill": 0,
            "rej_peri": 0,
            "rej_not4": 0,
            "rej_not_convex": 0,
            "rej_angles": 0,
            "rej_sides": 0,
            "accept": 0,
        }

        tile_boxes = []
        rejected_boxes = []

        for c in contours:
            res = is_squareish(c, dbg)
            if res is None:
                # show rejected bbox for debugging too
                rx, ry, rw, rh = cv2.boundingRect(c)
                rejected_boxes.append((rx, ry, rx + rw, ry + rh))
                continue

            (bx0, by0, bx1, by1), score = res
            global_dets.append(((bx0 + x0, by0 + y0, bx1 + x0, by1 + y0), score))
            tile_boxes.append((bx0, by0, bx1, by1))

        # Save debug boxed tiles
        boxed_tile = draw_boxes(tile, tile_boxes, color=(255, 0, 0), thickness=2)  # blue
        cv2.imwrite(os.path.join(TILES_BOXED_DIR, tile_name + "_boxed.png"), boxed_tile)

        rejected_tile = draw_boxes(tile, rejected_boxes, color=(0, 255, 255), thickness=1)  # yellow
        cv2.imwrite(os.path.join(TILES_REJECTED_DIR, tile_name + "_rejected.png"), rejected_tile)

        if dbg["accept"] > 0:
            print(f"[TILE {tile_idx:05d}] accept={dbg['accept']} total_contours={dbg['contours']} dbg={dbg}")

        tile_idx += 1

    print(f"[INFO] Raw detections (with overlap duplicates): {len(global_dets)}")

    merged = nms(global_dets, NMS_IOU_THRESH)
    final_boxes = [b for (b, _) in merged]
    print(f"[INFO] Final detections after NMS: {len(final_boxes)}")

    with open(DETECTIONS_TXT, "w", encoding="utf-8") as f:
        for (b, s) in merged:
            f.write(f"{b[0]},{b[1]},{b[2]},{b[3]},{s:.4f}\n")

    full_boxed = draw_boxes(img, final_boxes, color=(255, 0, 0), thickness=3)
    cv2.imwrite(FULL_BOXED_PATH, full_boxed)

    print("[OK] Wrote outputs:")
    print(f"  Tiles:          {TILES_DIR}")
    print(f"  Tile masks:     {MASKS_DIR}")
    print(f"  Tile boxed:     {TILES_BOXED_DIR}")
    print(f"  Tile rejected:  {TILES_REJECTED_DIR}")
    print(f"  Full boxed:     {FULL_BOXED_PATH}")
    print(f"  Detections:     {DETECTIONS_TXT}")


if __name__ == "__main__":
    main()

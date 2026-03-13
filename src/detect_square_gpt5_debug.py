import os
import base64
import json
from pathlib import Path
from typing import List, Dict, Tuple

import cv2
import numpy as np
from openai import OpenAI

# ---------------- CONFIG ----------------
IMAGE_PATH = "/home/user/persistent/BIMBOM/out/debug/device_color_filter2/page_2_red_orange_on_white.png"  # or the full page path
OUT_DIR    = "debug_tiles"
OUT_FULL   = "annotated_full_image3.png"

MODEL      = "gpt-5.2"
MIN_GPT_CONF = 0.15           # keep low; you will filter later with final_conf
PADDING    = 20               # for refinement ROI around GPT box (inside tile)

# Tiling
TILE_SIZE  = 1024
OVERLAP    = 256              # overlap so symbols near borders still appear fully in at least 1 tile

# Filtering/dedup
MIN_FINAL_CONF = 0.20         # just for debug; you can set to 0.0 to keep all
NMS_IOU_TH = 0.25             # lower = more aggressive merging
# ---------------------------------------

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def to_data_url_from_bgr(tile_bgr: np.ndarray) -> str:
    """Encode an OpenCV BGR image to PNG data URL."""
    ok, buf = cv2.imencode(".png", tile_bgr)
    if not ok:
        raise RuntimeError("Failed to encode tile as PNG.")
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def extract_json(text: str) -> str:
    text = text.strip()
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        return text
    first = min([i for i in [text.find("["), text.find("{")] if i != -1], default=-1)
    if first == -1:
        raise ValueError("No JSON found in model output.")
    last = text.rfind("]") if text[first] == "[" else text.rfind("}")
    if last == -1:
        raise ValueError("Unclosed JSON in model output.")
    return text[first:last + 1]


def gpt5_detect_diamonds_in_tile(tile_bgr: np.ndarray) -> List[Dict]:
    """
    Detect square/diamond symbols in a tile. Returns axis-aligned boxes in tile coords:
      [{"x","y","w","h","confidence"}]
    """
    H, W = tile_bgr.shape[:2]
    data_url = to_data_url_from_bgr(tile_bgr)

    prompt = f"""
You are given an image tile of size {W}x{H}.

Detect ALL square symbols (including rotated squares/diamonds).
Return ONLY valid JSON of this shape:

{{
  "boxes": [
    {{"x": 0, "y": 0, "w": 0, "h": 0, "confidence": 0.0}}
  ]
}}

Notes:
- Boxes are axis-aligned and in PIXELS within this TILE.
- (x,y) top-left, w/h positive.
- Include partially visible squares too (we will score completeness later).
- confidence is 0..1.
- If none, return {{"boxes":[]}}.
"""

    resp = client.responses.create(
        model=MODEL,
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": data_url},
            ],
        }],
    )

    parsed = json.loads(extract_json(resp.output_text))
    boxes = parsed.get("boxes", [])

    out = []
    for b in boxes:
        x = int(round(b["x"]))
        y = int(round(b["y"]))
        w = int(round(b["w"]))
        h = int(round(b["h"]))
        conf = float(b.get("confidence", 0.0))

        x = max(0, min(x, W - 1))
        y = max(0, min(y, H - 1))
        w = max(1, min(w, W - x))
        h = max(1, min(h, H - y))
        conf = max(0.0, min(conf, 1.0))

        if conf >= MIN_GPT_CONF:
            out.append({"x": x, "y": y, "w": w, "h": h, "confidence": conf})
    return out


def red_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 70, 50])
    upper1 = np.array([10, 255, 255])
    lower2 = np.array([170, 70, 50])
    upper2 = np.array([180, 255, 255])
    m1 = cv2.inRange(hsv, lower1, upper1)
    m2 = cv2.inRange(hsv, lower2, upper2)
    m = cv2.bitwise_or(m1, m2)

    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    return m


def refine_to_tight_rotated_box(tile_bgr: np.ndarray, det: Dict, padding: int = 20) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Refine axis-aligned GPT box -> tight rotated box inside TILE coords.
    Returns (box4_in_tile, center_in_tile).
    """
    H, W = tile_bgr.shape[:2]
    x, y, w, h = det["x"], det["y"], det["w"], det["h"]

    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(W, x + w + padding)
    y1 = min(H, y + h + padding)

    roi = tile_bgr[y0:y1, x0:x1]
    m = red_mask(roi)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        box = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32)
        center = (x + w // 2, y + h // 2)
        return box, center

    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = np.int32(np.round(box))
    box[:, 0] += x0
    box[:, 1] += y0

    cx, cy = rect[0]
    center = (int(round(cx + x0)), int(round(cy + y0)))
    return box, center


def completeness_score_for_box(img_bgr: np.ndarray, box4: np.ndarray) -> float:
    pts = box4.astype(np.float32)

    def dist(a, b): return float(np.linalg.norm(a - b))
    w = int(round(max(dist(pts[0], pts[1]), dist(pts[2], pts[3]))))
    h = int(round(max(dist(pts[1], pts[2]), dist(pts[3], pts[0]))))
    w = max(w, 10)
    h = max(h, 10)

    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    patch = cv2.warpPerspective(img_bgr, M, (w, h))

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
    m2 = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    t = max(2, min(w, h) // 12)

    top = mask[0:t, :]
    bottom = mask[h - t:h, :]
    left = mask[:, 0:t]
    right = mask[:, w - t:w]

    def presence(band: np.ndarray) -> float:
        return float(np.mean(band > 0))

    p_top, p_bottom, p_left, p_right = map(presence, [top, bottom, left, right])

    edge_hits = sum(p > 0.03 for p in [p_top, p_bottom, p_left, p_right])
    edge_score = edge_hits / 4.0

    mag = (p_top + p_bottom + p_left + p_right) / 4.0
    mag_score = min(1.0, mag / 0.15)

    comp = 0.7 * edge_score + 0.3 * mag_score
    return float(np.clip(comp, 0.0, 1.0))


def rotated_box_to_aabb(box4: np.ndarray) -> Tuple[int, int, int, int]:
    xs = box4[:, 0]
    ys = box4[:, 1]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return x0, y0, x1, y1


def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    return inter / float(area_a + area_b - inter)


def nms_dedup(dets: List[Dict], iou_th: float = 0.25) -> List[Dict]:
    """
    Deduplicate detections by IoU on AABB of rotated boxes.
    Keep higher confidence.
    det dict must include: "box4_full" and "final_conf"
    """
    dets = sorted(dets, key=lambda d: d["final_conf"], reverse=True)
    kept: List[Dict] = []
    kept_aabbs: List[Tuple[int, int, int, int]] = []

    for d in dets:
        aabb = rotated_box_to_aabb(d["box4_full"])
        suppress = False
        for ka in kept_aabbs:
            if iou(aabb, ka) >= iou_th:
                suppress = True
                break
        if not suppress:
            kept.append(d)
            kept_aabbs.append(aabb)
    return kept


def draw_rotated(out_bgr: np.ndarray, box4: np.ndarray, center: Tuple[int, int], conf: float) -> None:
    cv2.polylines(out_bgr, [box4], True, (255, 0, 0), 3)
    tx = int(np.min(box4[:, 0]))
    ty = int(np.min(box4[:, 1])) - 8
    if ty < 12:
        ty = int(np.min(box4[:, 1])) + 18
    label = f"({center[0]},{center[1]}) conf={conf:.2f}"
    cv2.putText(out_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2, cv2.LINE_AA)


def iter_tiles(img: np.ndarray, tile_size: int, overlap: int):
    H, W = img.shape[:2]
    step = tile_size - overlap
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            y1 = min(H, y0 + tile_size)
            x1 = min(W, x0 + tile_size)
            tile = img[y0:y1, x0:x1]
            yield x0, y0, tile


def main():
    ensure_dir(OUT_DIR)
    tiles_dir = os.path.join(OUT_DIR, "tiles")
    ann_dir   = os.path.join(OUT_DIR, "tiles_annotated")
    ensure_dir(tiles_dir)
    ensure_dir(ann_dir)

    full = cv2.imread(IMAGE_PATH)
    if full is None:
        raise FileNotFoundError(IMAGE_PATH)

    H, W = full.shape[:2]
    print("Full image size:", (W, H))

    all_dets_full: List[Dict] = []
    tile_index = 0

    for x0, y0, tile in iter_tiles(full, TILE_SIZE, OVERLAP):
        tile_index += 1
        th, tw = tile.shape[:2]
        tile_name = f"tile_{tile_index:05d}_x{x0}_y{y0}_w{tw}_h{th}.png"
        tile_path = os.path.join(tiles_dir, tile_name)
        cv2.imwrite(tile_path, tile)

        # GPT detections in tile coords
        boxes = gpt5_detect_diamonds_in_tile(tile)

        refined_tile: List[Dict] = []
        for b in boxes:
            box4_tile, center_tile = refine_to_tight_rotated_box(tile, b, padding=PADDING)
            comp = completeness_score_for_box(tile, box4_tile)
            final_conf = b["confidence"] * comp

            # Map to full-image coords
            box4_full = box4_tile.copy()
            box4_full[:, 0] += x0
            box4_full[:, 1] += y0
            center_full = (center_tile[0] + x0, center_tile[1] + y0)

            det_full = {
                "box4_full": box4_full,
                "center_full": center_full,
                "final_conf": final_conf,
                "raw_conf": b["confidence"],
                "completeness": comp,
                "tile": tile_name,
            }
            all_dets_full.append(det_full)

            # Keep for tile debug drawing
            refined_tile.append({
                "box4": box4_tile,
                "center": center_tile,
                "confidence": final_conf,
            })

        # Save annotated tile for debug
        tile_ann = tile.copy()
        for r in refined_tile:
            draw_rotated(tile_ann, r["box4"], r["center"], r["confidence"])
        ann_path = os.path.join(ann_dir, tile_name.replace(".png", "_ann.png"))
        cv2.imwrite(ann_path, tile_ann)

        print(f"[{tile_index}] saved tile + ann, detections={len(refined_tile)}")

    # Dedup across tiles (overlaps)
    deduped = nms_dedup(all_dets_full, iou_th=NMS_IOU_TH)

    # Optionally filter by final_conf for the full debug image
    kept = [d for d in deduped if d["final_conf"] >= MIN_FINAL_CONF]

    # Draw on full image
    full_ann = full.copy()
    for d in kept:
        draw_rotated(full_ann, d["box4_full"], d["center_full"], d["final_conf"])
    cv2.imwrite(OUT_FULL, full_ann)

    # Save raw detections list for debugging
    det_json = os.path.join(OUT_DIR, "detections_full.json")
    serializable = []
    for d in deduped:
        serializable.append({
            "center_full": list(d["center_full"]),
            "final_conf": float(d["final_conf"]),
            "raw_conf": float(d["raw_conf"]),
            "completeness": float(d["completeness"]),
            "tile": d["tile"],
            "box4_full": d["box4_full"].tolist(),
        })
    with open(det_json, "w") as f:
        json.dump(serializable, f, indent=2)

    print("Saved full annotated:", OUT_FULL)
    print("Saved detections json:", det_json)
    print(f"Total tile dets: {len(all_dets_full)} | after dedup: {len(deduped)} | kept for full draw: {len(kept)}")


if __name__ == "__main__":
    main()

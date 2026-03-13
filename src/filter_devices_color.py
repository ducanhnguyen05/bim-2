import os
from pathlib import Path

import fitz  # PyMuPDF
import cv2
import numpy as np


# ----------------- CONFIG -----------------
PDF_PATH = "data/SÃ_HKÃ_TASO 2.KRS.pdf"   # change to your file
DPI = 500

OUT_RENDERED = "out/rendered"
OUT_DEBUG = "out/debug/device_color_filter2"
# ------------------------------------------
import os
from pathlib import Path
import cv2
import numpy as np


def extract_symbol_crops(img_bgr, mask, out_dir, page_i,
                         pad=4,
                         min_area=80,
                         max_area=20000,
                         min_wh=6,
                         max_wh=400,
                         max_aspect=6.0,
                         make_transparent=True):
    """
    Extract connected components from mask and save each as a crop PNG.
    Keeps exact size in pixels (no resizing).

    Filters (tune!):
      - min_area/max_area: remove tiny noise and huge regions
      - min_wh/max_wh: remove too small/too large blobs
      - max_aspect: remove long thin wires (high w/h or h/w)
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    H, W = mask.shape[:2]

    # Make sure mask is binary 0/255
    bin_mask = (mask > 0).astype(np.uint8) * 255

    # Connected components is usually easier than contours for this
    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

    saved = 0
    for label_id in range(1, num_labels):  # 0 is background
        x, y, w, h, area = stats[label_id]

        # Basic filters
        if area < min_area or area > max_area:
            continue
        if w < min_wh or h < min_wh or w > max_wh or h > max_wh:
            continue

        aspect = max(w / float(h), h / float(w))
        if aspect > max_aspect:
            # likely wiring segment or text line fragment
            continue

        # Pad and clamp
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(W, x + w + pad)
        y1 = min(H, y + h + pad)

        crop_bgr = img_bgr[y0:y1, x0:x1].copy()
        crop_mask = bin_mask[y0:y1, x0:x1].copy()

        if make_transparent:
            # Create BGRA with alpha from the mask
            crop_bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
            crop_bgra[:, :, 3] = crop_mask  # alpha channel
            out_path = os.path.join(out_dir, f"page{page_i:03d}_sym_{saved:05d}.png")
            cv2.imwrite(out_path, crop_bgra)
        else:
            out_path = os.path.join(out_dir, f"page{page_i:03d}_sym_{saved:05d}.png")
            cv2.imwrite(out_path, crop_bgr)

        saved += 1

    return saved


def render_pages(pdf_path, out_dir=OUT_RENDERED, dpi=DPI):
    """
    Render each PDF page to a PNG image (BGR) and return list of (page_index, img_path, zoom).
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    out = []
    for i in range(len(doc)):
        pix = doc[i].get_pixmap(matrix=mat, alpha=False)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        path = f"{out_dir}/page_{i:03d}.png"
        cv2.imwrite(path, img)
        out.append((i, path, zoom))
    return out


def mask_red_orange(img_bgr):
    """
    Mask red + orange pixels in HSV.
    Returns a binary mask (uint8 0/255).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Tune these if needed:
    # - Increase S/V minimums if you get too much grey/black noise.
    # - Adjust orange range if your symbols are more yellow/brown.
    s_min, v_min = 60, 60

    # Red splits around HSV hue boundary
    lower_red1 = np.array([0,   s_min, v_min], dtype=np.uint8)
    upper_red1 = np.array([12,  255,   255], dtype=np.uint8)
    lower_red2 = np.array([170, s_min, v_min], dtype=np.uint8)
    upper_red2 = np.array([179, 255,   255], dtype=np.uint8)

    # Orange range
    lower_orange = np.array([12,  s_min, v_min], dtype=np.uint8)
    upper_orange = np.array([35,  255,   255], dtype=np.uint8)

    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
    mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)

    mask = cv2.bitwise_or(mask_red, mask_orange)

    # Clean up: remove specks, connect strokes a bit
    mask = cv2.medianBlur(mask, 3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)

    return mask


def save_three_outputs(img_bgr, mask, out_prefix):
    """
    Save:
      1) red/orange pixels on white background
      2) binary mask
      3) overlay (mask highlighted on original)
    """
    h, w = img_bgr.shape[:2]

    # 1) on white background
    white = np.full((h, w, 3), 255, dtype=np.uint8)
    only_color_on_white = white.copy()
    only_color_on_white[mask > 0] = img_bgr[mask > 0]

    # 2) mask (binary)
    mask_img = mask

    # 3) overlay
    overlay = img_bgr.copy()
    # draw mask in bright green on top (transparent)
    green = np.zeros_like(img_bgr)
    green[:, :, 1] = 255
    alpha = 0.35
    overlay = np.where(mask[:, :, None] > 0, (overlay * (1 - alpha) + green * alpha).astype(np.uint8), overlay)

    cv2.imwrite(out_prefix + "_red_orange_on_white.png", only_color_on_white)
    cv2.imwrite(out_prefix + "_mask.png", mask_img)
    cv2.imwrite(out_prefix + "_overlay.png", overlay)

import os
import csv
from pathlib import Path
import cv2
import numpy as np


def draw_crop_axes(img_bgr_or_bgra, step=20):
    """
    Draw axis (0,0 at top-left) + ticks on a crop image.
    Works for BGR or BGRA. Returns same channel count.
    """
    out = img_bgr_or_bgra.copy()
    h, w = out.shape[:2]

    # Determine color depending on channels
    if out.shape[2] == 4:
        axis_color = (0, 0, 0, 255)
        grid_color = (180, 180, 180, 255)
        text_color = (0, 0, 0, 255)
    else:
        axis_color = (0, 0, 0)
        grid_color = (180, 180, 180)
        text_color = (0, 0, 0)

    # Light grid
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h-1), grid_color, 1)
    for y in range(0, h, step):
        cv2.line(out, (0, y), (w-1, y), grid_color, 1)

    # Axis lines
    cv2.line(out, (0, 0), (w-1, 0), axis_color, 2)
    cv2.line(out, (0, 0), (0, h-1), axis_color, 2)

    # Labels
    cv2.putText(out, "(0,0)", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
    cv2.putText(out, f"w={w}px h={h}px", (5, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

    # Tick labels along top and left
    for x in range(0, w, step):
        cv2.putText(out, str(x), (x+2, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.putText(out, str(y), (5, y+12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1, cv2.LINE_AA)

    return out


def extract_symbol_crops_with_axis(img_bgr, mask, out_dir, page_i,
                                   pad=4,
                                   min_area=80,
                                   max_area=20000,
                                   min_wh=6,
                                   max_wh=400,
                                   max_aspect=6.0,
                                   make_transparent=True,
                                   crop_axis_step=20):
    """
    Extract connected components, save:
      - crop PNG (optionally transparent background)
      - crop preview PNG with axis + ticks
      - a CSV file of original-page bounding boxes (pixel coords)

    Returns number of saved crops.
    """
    out_dir = Path(out_dir)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    (out_dir / "crops_with_axis").mkdir(parents=True, exist_ok=True)

    H, W = mask.shape[:2]
    bin_mask = (mask > 0).astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

    csv_path = out_dir / f"page_{page_i:03d}_symbols.csv"
    rows = []
    saved = 0

    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]

        if area < min_area or area > max_area:
            continue
        if w < min_wh or h < min_wh or w > max_wh or h > max_wh:
            continue
        aspect = max(w / float(h), h / float(w))
        if aspect > max_aspect:
            continue

        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(W, x + w + pad)
        y1 = min(H, y + h + pad)

        crop_bgr = img_bgr[y0:y1, x0:x1].copy()
        crop_mask = bin_mask[y0:y1, x0:x1].copy()

        # Save crop (transparent preferred)
        crop_name = f"page{page_i:03d}_sym_{saved:05d}.png"
        crop_path = out_dir / "crops" / crop_name

        if make_transparent:
            crop_bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
            crop_bgra[:, :, 3] = crop_mask
            cv2.imwrite(str(crop_path), crop_bgra)

            # Axis preview
            preview = draw_crop_axes(crop_bgra, step=crop_axis_step)
            cv2.imwrite(str(out_dir / "crops_with_axis" / crop_name), preview)
        else:
            cv2.imwrite(str(crop_path), crop_bgr)

            preview = draw_crop_axes(crop_bgr, step=crop_axis_step)
            cv2.imwrite(str(out_dir / "crops_with_axis" / crop_name), preview)

        rows.append({
            "crop_file": crop_name,
            "page_index": page_i,
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "w": (x1 - x0), "h": (y1 - y0),
            "area": int(area)
        })

        saved += 1

    # Write CSV metadata
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["crop_file","page_index","x0","y0","x1","y1","w","h","area"])
        writer.writeheader()
        writer.writerows(rows)

    return saved, str(csv_path)

def write_symbol_ratios_csv(out_dir, page_w, page_h, crops_dir):
    """
    Scan the saved crops and write a CSV containing crop size ratios
    relative to the rendered page size.
    """
    out_dir = Path(out_dir)
    crops_dir = Path(crops_dir)

    ratio_csv = out_dir / "symbol_ratios.csv"

    rows = []
    for p in sorted(crops_dir.glob("*.png")):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        h, w = img.shape[:2]
        rows.append({
            "symbol_path": str(p.resolve()),
            "src_page_w": int(page_w),
            "src_page_h": int(page_h),
            "crop_w": int(w),
            "crop_h": int(h),
            "ratio_w": float(w) / float(page_w),
            "ratio_h": float(h) / float(page_h),
        })

    # overwrite each run
    with open(ratio_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["symbol_path","src_page_w","src_page_h","crop_w","crop_h","ratio_w","ratio_h"]
        )
        writer.writeheader()
        writer.writerows(rows)

    return str(ratio_csv), len(rows)

def main():
    Path(OUT_DEBUG).mkdir(parents=True, exist_ok=True)

    rendered = render_pages(PDF_PATH, out_dir=OUT_RENDERED, dpi=DPI)

    OUT_SYMBOLS = "out/symbol_library2"
    

    for page_i, img_path, _zoom in rendered:
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Could not read rendered page image: {img_path}")

        mask = mask_red_orange(img)

        out_prefix = os.path.join(OUT_DEBUG, f"page_{page_i:03d}")
        
        save_three_outputs(img, mask, out_prefix)
        only_color_on_white = cv2.imread(out_prefix + "_red_orange_on_white.png")

        # Use the colored content on white as your source for crops
        only_color_on_white = cv2.imread(out_prefix + "_red_orange_on_white.png")

        saved, csv_path = extract_symbol_crops_with_axis(
            img_bgr=only_color_on_white,   # or `img` if you prefer
            mask=mask,
            out_dir=os.path.join(OUT_SYMBOLS, f"page_{page_i:03d}"),
            page_i=page_i,
            pad=4,
            min_area=80,
            max_area=20000,
            min_wh=6,
            max_wh=400,
            max_aspect=6.0,
            make_transparent=True,
            crop_axis_step=20
        )

        print(f"[OK] page {page_i}: extracted {saved} symbol crops")
        print(f"     metadata CSV: {csv_path}")


        # --- NEW: write symbol ratio CSV next to the crops folder ---
        page_h, page_w = img.shape[:2]

        ratios_csv, n_rows = write_symbol_ratios_csv(
            out_dir=os.path.join(OUT_SYMBOLS, f"page_{page_i:03d}"),
            page_w=page_w,
            page_h=page_h,
            crops_dir=os.path.join(OUT_SYMBOLS, f"page_{page_i:03d}", "crops")
        )
        print(f"     ratios CSV: {ratios_csv} ({n_rows} rows)")


if __name__ == "__main__":
    main()

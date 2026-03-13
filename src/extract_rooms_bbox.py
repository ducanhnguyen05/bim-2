import os
import re
from pathlib import Path

import fitz  # PyMuPDF
import cv2
import numpy as np
import pandas as pd
import pytesseract


# ----------- CONFIG (edit these if needed) -----------
# Room label patterns (add more if your drawings use other codes)
ROOM_RE = re.compile(r"^(MH\s*\d+|KPH|VH|KHH|WC|ET|OH|KT|PH|SAUNA)$", re.IGNORECASE)

DPI = 500
OUT_DIR = "out"
PDF_PATH = "/home/user/persistent/BIMBOM/data/SÃ_HKÃ_TASO 2.KRS.pdf"
# ----------------------------------------------------


def render_pages(pdf_path: str, out_dir="out/rendered", dpi=500):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    out = []
    for i in range(len(doc)):
        pix = doc[i].get_pixmap(matrix=mat, alpha=False)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        path = f"{out_dir}/page_2.png"
        cv2.imwrite(path, img)
        out.append((i, path, zoom))
    return out


def extract_largest_embedded_image(doc: fitz.Document, page_index: int, out_dir="out/bg"):
    """
    Extract the biggest embedded image (typically the floorplan background).
    Returns: (img_path, img_rect_pdf)
      - img_path: saved embedded image file
      - img_rect_pdf: fitz.Rect where this embedded image is placed on the PDF page (PDF coords)
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    page = doc[page_index]
    imgs = page.get_images(full=True)
    if not imgs:
        raise RuntimeError(f"No embedded images found on page {page_index}")

    best = None
    for img in imgs:
        xref = img[0]
        info = doc.extract_image(xref)
        area = info["width"] * info["height"]
        if best is None or area > best["area"]:
            best = {"xref": xref, "info": info, "area": area}

    xref = best["xref"]
    info = best["info"]
    ext = info["ext"]

    img_path = os.path.join(out_dir, f"page_{page_index:03d}_bg.{ext}")
    with open(img_path, "wb") as f:
        f.write(info["image"])

    rects = page.get_image_rects(xref)
    if not rects:
        raise RuntimeError(f"Could not get placement rect for image xref={xref} page={page_index}")

    # Usually the first rect is fine
    return img_path, rects[0]


def ocr_room_labels(bg_bgr: np.ndarray):
    """
    OCR room labels on the embedded background image.
    Returns list of dict: {text, x, y, w, h, conf}
    """
    gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)

    # Improve OCR: binarize and lightly denoise
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # OCR config: room codes are short, uppercase + digits
    cfg = "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config=cfg)

    # DEBUG: show some OCR tokens with confidence
    pairs = []
    for i, txt in enumerate(data["text"]):
        t = (txt or "").strip()
        t = re.sub(r"[^A-Za-z0-9]", "", t)
        if not t:
            continue
        conf = float(data["conf"][i]) if data["conf"][i] != "-1" else -1.0
        pairs.append((conf, t))
    pairs.sort(reverse=True)

    print("Top OCR tokens:", pairs[:50])


    out = []
    n = len(data["text"])
    for i in range(n):
        t = (data["text"][i] or "").strip()
        if not t:
            continue
        if not ROOM_RE.match(t):
            continue

        conf = float(data["conf"][i]) if data["conf"][i] != "-1" else -1.0
        x, y, w, h = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])

        # filter tiny garbage
        if w < 10 or h < 8:
            continue

        out.append({"text": t, "x": x, "y": y, "w": w, "h": h, "conf": conf})

    return out, bw


def make_wall_mask(bg_bw: np.ndarray):
    """
    Create an obstacle mask (walls) from a binarized background image.
    Output is a binary image:
      wall/obstacle = 0
      free space = 255
    """
    # bg_bw: white background=255, black lines=0-ish after Otsu.
    # We want walls/obstacles as 0, free as 255.

    # Invert so lines become white to process them
    inv = cv2.bitwise_not(bg_bw)

    # Thicken walls to close tiny gaps
    inv = cv2.dilate(inv, np.ones((5, 5), np.uint8), iterations=1)

    # Remove small text specks a bit (optional)
    inv = cv2.morphologyEx(inv, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    # Now inv has walls (mostly) as white. Convert to obstacle mask:
    # obstacle = 0 where wall exists, free = 255
    wall_mask = np.where(inv > 0, 0, 255).astype(np.uint8)

    return wall_mask


def find_nearby_free_pixel(free_mask: np.ndarray, x: int, y: int, max_r=25):
    """
    Seed point may fall on text; search nearby for a free pixel.
    free_mask: free=255 obstacle=0
    """
    h, w = free_mask.shape[:2]
    if 0 <= x < w and 0 <= y < h and free_mask[y, x] == 255:
        return x, y

    for r in range(2, max_r + 1, 2):
        for dy in range(-r, r + 1, 2):
            for dx in range(-r, r + 1, 2):
                xx, yy = x + dx, y + dy
                if 0 <= xx < w and 0 <= yy < h and free_mask[yy, xx] == 255:
                    return xx, yy
    return None


def floodfill_room_bbox(free_mask: np.ndarray, seed_xy):
    """
    Flood fill free space from seed and return bounding box + area of the filled region.
    free_mask: free=255, obstacle=0
    """
    h, w = free_mask.shape[:2]
    x, y = seed_xy

    # floodFill needs a mask that's 2 pixels larger
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)

    # We flood fill on a copy
    img = free_mask.copy()

    # Fill value can be 128 (mark filled region)
    _, _, _, rect = cv2.floodFill(img, mask, (x, y), 128)

    # Extract filled region: pixels == 128
    filled = (img == 128).astype(np.uint8)

    ys, xs = np.where(filled > 0)
    if len(xs) == 0:
        return None

    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    area = int(filled.sum())

    return {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2), "area": area}


def map_bg_bbox_to_rendered_px(bg_bbox, bg_w, bg_h, bg_rect_pdf: fitz.Rect, zoom: float):
    """
    bg_bbox is in embedded bg image pixel coords.
    bg_rect_pdf maps bg image onto PDF coords.
    zoom maps PDF coords -> rendered px.
    """
    x0, y0, x1, y1 = bg_rect_pdf.x0, bg_rect_pdf.y0, bg_rect_pdf.x1, bg_rect_pdf.y1
    sx = (x1 - x0) / bg_w
    sy = (y1 - y0) / bg_h

    # bg px -> pdf coords
    pdf_x1 = x0 + bg_bbox["x1"] * sx
    pdf_y1 = y0 + bg_bbox["y1"] * sy
    pdf_x2 = x0 + bg_bbox["x2"] * sx
    pdf_y2 = y0 + bg_bbox["y2"] * sy

    # pdf -> rendered px
    return {
        "x1": float(pdf_x1 * zoom),
        "y1": float(pdf_y1 * zoom),
        "x2": float(pdf_x2 * zoom),
        "y2": float(pdf_y2 * zoom),
    }


def extract_rooms_bbox(pdf_path=PDF_PATH, dpi=DPI,
                       out_rooms_csv="out/csv/rooms_bbox.csv",
                       debug_dir="out/debug"):
    Path("out/csv").mkdir(parents=True, exist_ok=True)
    Path(debug_dir).mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    rendered = render_pages(pdf_path, out_dir="out/rendered", dpi=dpi)

    all_rows = []

    for page_i, rendered_path, zoom in rendered:
        # 1) extract embedded background image
        bg_path, bg_rect = extract_largest_embedded_image(doc, page_i, out_dir="out/bg")
        bg = cv2.imread(bg_path)
        if bg is None:
            raise RuntimeError(f"Could not read extracted bg image: {bg_path}")

        bg_h, bg_w = bg.shape[:2]

        # 2) OCR room labels
        labels, bg_bw = ocr_room_labels(bg)

        # 3) wall/free mask
        free_mask = make_wall_mask(bg_bw)

        # For debugging: draw results on rendered page
        rend = cv2.imread(rendered_path)
        if rend is None:
            raise RuntimeError(f"Could not read rendered page image: {rendered_path}")
        dbg = rend.copy()

        # 4) For each room label -> flood fill -> bbox
        for idx, lab in enumerate(labels):
            # seed point: center of label bbox
            sx = lab["x"] + lab["w"] // 2
            sy = lab["y"] + lab["h"] // 2

            seed = find_nearby_free_pixel(free_mask, sx, sy, max_r=30)
            if seed is None:
                continue

            room_bb = floodfill_room_bbox(free_mask, seed)
            if room_bb is None:
                continue

            # basic sanity filters (tune if needed)
            w = room_bb["x2"] - room_bb["x1"]
            h = room_bb["y2"] - room_bb["y1"]
            if w < 80 or h < 80:
                continue
            if room_bb["area"] < 2000:
                continue

            # 5) map to rendered page pixel coords
            mapped = map_bg_bbox_to_rendered_px(room_bb, bg_w, bg_h, bg_rect, zoom)

            room_id = f"{lab['text'].upper()}_{page_i}"
            all_rows.append({
                "page": page_i,
                "room_id": room_id,
                "room_text": lab["text"].upper(),
                "conf": lab["conf"],
                "x1": mapped["x1"],
                "y1": mapped["y1"],
                "x2": mapped["x2"],
                "y2": mapped["y2"],
            })

            # draw bbox for debug
            x1p, y1p, x2p, y2p = int(mapped["x1"]), int(mapped["y1"]), int(mapped["x2"]), int(mapped["y2"])
            cv2.rectangle(dbg, (x1p, y1p), (x2p, y2p), (0, 255, 0), 3)
            cv2.putText(dbg, lab["text"].upper(), (x1p, max(0, y1p - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imwrite(os.path.join(debug_dir, f"rooms_bbox_page_{page_i:03d}.png"), dbg)

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["page", "room_text"])
    df.to_csv(out_rooms_csv, index=False)
    print(f"Wrote {out_rooms_csv} ({len(df)} rooms).")
    print(f"Debug images: out/debug/rooms_bbox_page_*.png")
    return df


if __name__ == "__main__":
    extract_rooms_bbox()

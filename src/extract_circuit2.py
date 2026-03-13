import fitz
import numpy as np
import cv2
import pandas as pd
import re
from pathlib import Path

# ----------------------------
# 1) Render PDF pages to images
# ----------------------------
def render_pages(pdf_path, out_dir="rendered", dpi=500):
    Path(out_dir).mkdir(exist_ok=True)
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

# ----------------------------
# 2) Circuit ID regex
# ----------------------------
CIRCUIT_RE = re.compile(r"^(\d+(\.\d+)?|[BC]\d+(\.\d+)?)$", re.IGNORECASE)

# ----------------------------
# 3) Masks
# ----------------------------
def pink_mask(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([140, 50, 50])
    upper = np.array([175, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.medianBlur(mask, 3)
    return mask

def white_line_mask(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # threshold for bright strokes (tune 180~230 if needed)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    mask = cv2.medianBlur(mask, 3)
    return mask

def pick_best_mask(img_bgr):
    """
    Compute BOTH masks and choose the one with higher coverage.
    This fixes your case where the page is white-on-black but 'pink' is chosen by noise.
    """
    pm = pink_mask(img_bgr)
    wm = white_line_mask(img_bgr)

    p_count = int((pm > 0).sum())
    w_count = int((wm > 0).sum())

    # If pink has meaningful pixels AND not wildly smaller than white, keep it.
    # Otherwise use white.
    if p_count > 2000 and p_count >= 0.25 * w_count:
        return pm, "pink"
    else:
        return wm, "white"

# ----------------------------
# 4) Vector words from PDF
# ----------------------------
def extract_vector_words(doc, page_index):
    page = doc[page_index]
    return page.get_text("words")

# ----------------------------
# 5) Fill regions (ring -> filled interior)
# ----------------------------
def filled_regions(mask):
    # stronger close helps broken circle arcs
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    h, w = closed.shape
    flood = closed.copy()
    ffmask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ffmask, (0, 0), 255)
    inv = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(closed, inv)

    # Optional: dilate slightly so text center on the boundary still counts as "inside"
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    filled = cv2.dilate(filled, k2, iterations=1)

    return filled

def circle_contours_from_filled(filled, min_area=80, max_area=300000, min_circularity=0.25):
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    good = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        circularity = 4 * np.pi * area / (peri * peri)
        if circularity < min_circularity:
            continue
        good.append(c)
    return good

def inside_filled(filled, x_px, y_px):
    h, w = filled.shape[:2]
    xi, yi = int(round(x_px)), int(round(y_px))
    if xi < 0 or yi < 0 or xi >= w or yi >= h:
        return False
    return filled[yi, xi] > 0

# ----------------------------
# 6) Main detection
# ----------------------------
def detect_circuit_ids(
    pdf_path,
    dpi=500,
    out_csv="step2_circuits.csv",
    debug=True,
    debug_dir="debug",
):
    Path(debug_dir).mkdir(exist_ok=True)

    doc = fitz.open(pdf_path)
    rendered = render_pages(pdf_path, dpi=dpi)

    rows = []

    for page_i, img_path, zoom in rendered:
        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        mask, mask_mode = pick_best_mask(img)
        filled = filled_regions(mask)
        circle_cnts = circle_contours_from_filled(filled)

        words = extract_vector_words(doc, page_i)
        dbg = img.copy()

        cand = 0
        kept = 0

        if debug:
            cv2.drawContours(dbg, circle_cnts, -1, (255, 0, 0), 2)

        for (x0, y0, x1, y1, text, *_rest) in words:
            t = (text or "").strip()
            if not t or not CIRCUIT_RE.match(t):
                continue
            cand += 1

            cx_px = ((x0 + x1) / 2) * zoom
            cy_px = ((y0 + y1) / 2) * zoom

            # KEY VALIDATION: inside filled circle region (robust)
            if not inside_filled(filled, cx_px, cy_px):
                continue

            kept += 1
            rows.append({
                "page": page_i,
                "circuit_id": t,
                "cx_px": float(cx_px),
                "cy_px": float(cy_px),
                "word_bbox_pdf": f"{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}",
                "mask_mode": mask_mode,
            })

            if debug:
                cv2.circle(dbg, (int(cx_px), int(cy_px)), 12, (0, 255, 0), 2)
                cv2.putText(
                    dbg, t,
                    (int(cx_px) + 15, int(cy_px) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2
                )

        if debug:
            cv2.imwrite(f"{debug_dir}/debug_circuits_page_{page_i:03d}.png", dbg)
            cv2.imwrite(f"{debug_dir}/mask_{mask_mode}_page_{page_i:03d}.png", mask)
            cv2.imwrite(f"{debug_dir}/filled_page_{page_i:03d}.png", filled)

        print(f"[page {page_i}] mask={mask_mode}, candidates={cand}, kept={kept}, circles={len(circle_cnts)}")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(df)} circuit IDs).")
    if debug:
        print(f"Wrote debug images into: {debug_dir}/")
    return df

# ----------------------------
# 7) Example run
# ----------------------------
if __name__ == "__main__":
    detect_circuit_ids(
        "data/SÃ_HKÃ_TASO 1.KRS.pdf",
        dpi=500,
        out_csv="step2_circuits.csv",
        debug=True,
        debug_dir="debug",
    )

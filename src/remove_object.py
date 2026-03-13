"""
Remove red/orange/pink (electrical overlay) from a PDF floorplan and save as image.

Input:
  /home/user/persistent/BIMBOM/data/SÃ_HKÃ_TASO 2.KRS.pdf

Output:
  - A cleaned PNG per page (default: first page only)
  - Optionally a cleaned PDF too

Install deps if needed:
  pip install pymupdf opencv-python numpy
"""

import os
import cv2
import fitz  # PyMuPDF
import numpy as np


PDF_PATH = r"/home/user/persistent/BIMBOM/data/SÃ_HKÃ_TASO 1.KRS.pdf"
OUT_DIR = r"/home/user/persistent/BIMBOM/output_cleaned"
os.makedirs(OUT_DIR, exist_ok=True)

# Render resolution: increase if symbols are thin / small (e.g., 300–600)
DPI = 400
# Process only the first page by default; set to None to process all pages
ONLY_PAGE_INDEX = 0  # 0-based. Use None for all pages.

# --- Color removal settings (tune if needed) ---
# We remove "warm" hues (red/orange/pink) with high saturation.
# If your overlay is light/pastel pink, lower SAT_MIN.
SAT_MIN = 35
VAL_MIN = 40

# Red wraps around HSV hue axis, so we use two ranges for red and one for orange/pink.
# OpenCV HSV hue range: 0..179
HSV_RANGES = [
    # Red (low hues)
    ((0,   SAT_MIN, VAL_MIN), (10, 255, 255)),
    # Red (high hues)
    ((165, SAT_MIN, VAL_MIN), (179, 255, 255)),
    # Orange / magenta-ish (tweak as needed)
    ((10,  SAT_MIN, VAL_MIN), (30, 255, 255)),
    # Pink / magenta-ish (sometimes the "pink" wiring lands here)
    ((140, SAT_MIN, VAL_MIN), (165, 255, 255)),
]

# If you notice black/gray plan lines getting removed, increase SAT_MIN (less aggressive).
# If you notice pink leftovers, decrease SAT_MIN or widen hue ranges.


def render_page_to_bgr(doc: fitz.Document, page_index: int, dpi: int) -> np.ndarray:
    """Render a PDF page to a BGR image (OpenCV)."""
    page = doc.load_page(page_index)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)  # alpha False gives RGB
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    # PyMuPDF gives RGB; OpenCV expects BGR
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def remove_warm_overlay(bgr: np.ndarray) -> np.ndarray:
    """Mask red/orange/pink pixels and paint them white, keeping the floorplan."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for (lo, hi) in HSV_RANGES:
        lo = np.array(lo, dtype=np.uint8)
        hi = np.array(hi, dtype=np.uint8)
        mask |= cv2.inRange(hsv, lo, hi)

    # Clean the mask a bit: remove tiny specks and fill small gaps
    # Kernel sizes may be tuned based on your DPI
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    # Optional: slightly expand to fully cover antialiased colored strokes
    mask = cv2.dilate(mask, k, iterations=1)

    out = bgr.copy()
    out[mask > 0] = (255, 255, 255)  # paint masked pixels white
    return out
import cv2
import numpy as np


def draw_axis_grid(img_bgr, step=200, axis_len=800, margin=30, tick=12, font_scale=0.6, thickness=2):
    """
    Draws:
      - X axis (to the right) and Y axis (down) from top-left corner with margin
      - Grid lines every `step` pixels
      - Pixel coordinate labels on grid lines

    Returns annotated BGR image.
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # Grid lines
    grid_color = (220, 220, 220)  # light gray
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h-1), grid_color, 1)
        cv2.putText(out, f"x={x}", (x+3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120,120,120), 1, cv2.LINE_AA)

    for y in range(0, h, step):
        cv2.line(out, (0, y), (w-1, y), grid_color, 1)
        cv2.putText(out, f"y={y}", (3, y-5 if y > 15 else y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120,120,120), 1, cv2.LINE_AA)

    # Axes origin (with margin so labels are visible)
    ox, oy = margin, margin

    # Axes lines
    axis_color = (0, 0, 0)
    x_end = min(w-1, ox + axis_len)
    y_end = min(h-1, oy + axis_len)
    cv2.arrowedLine(out, (ox, oy), (x_end, oy), axis_color, thickness, tipLength=0.02)
    cv2.arrowedLine(out, (ox, oy), (ox, y_end), axis_color, thickness, tipLength=0.02)

    # Ticks on axes every `step`
    for x in range(ox, x_end+1, step):
        cv2.line(out, (x, oy - tick), (x, oy + tick), axis_color, 1)
        cv2.putText(out, str(x - ox), (x - 10, oy - tick - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, axis_color, 1, cv2.LINE_AA)

    for y in range(oy, y_end+1, step):
        cv2.line(out, (ox - tick, y), (ox + tick, y), axis_color, 1)
        cv2.putText(out, str(y - oy), (ox + tick + 6, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, axis_color, 1, cv2.LINE_AA)

    # Axis labels
    cv2.putText(out, "X (pixels)", (x_end - 140, oy - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, axis_color, 2, cv2.LINE_AA)
    cv2.putText(out, "Y (pixels)", (ox + 10, y_end - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, axis_color, 2, cv2.LINE_AA)

    # Origin label
    cv2.circle(out, (ox, oy), 5, (0,0,255), -1)
    cv2.putText(out, f"origin ({ox},{oy})", (ox + 10, oy + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2, cv2.LINE_AA)

    return out


def main():
    doc = fitz.open(PDF_PATH)
    page_indices = [ONLY_PAGE_INDEX] if ONLY_PAGE_INDEX is not None else list(range(len(doc)))

    for i in page_indices:
        bgr = render_page_to_bgr(doc, i, DPI)
        cleaned = remove_warm_overlay(bgr)

        out_png = os.path.join(OUT_DIR, f"cleaned_page_{i+1:02d}.png")
        cv2.imwrite(out_png, cleaned)
        annot = draw_axis_grid(cleaned, step=200)
        out_axis_png = os.path.join(OUT_DIR, f"cleaned_page_{i+1:02d}_with_axis.png")
        cv2.imwrite(out_axis_png, annot)


        print(f"Saved: {out_png}")

    doc.close()


if __name__ == "__main__":
    main()

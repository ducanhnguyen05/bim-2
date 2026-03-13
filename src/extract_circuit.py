import fitz
import numpy as np
import cv2
from pathlib import Path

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
        path = f"{out_dir}/page_2.png"
        cv2.imwrite(path, img)
        out.append((i, path, zoom))
    return out


import fitz
import numpy as np
import cv2
import pandas as pd
import re
from pathlib import Path

# --- keep your render_pages(pdf_path, ...) as-is ---

# circuit formats you might have (adjust if needed)
CIRCUIT_RE = re.compile(r"^(\d+\.\d+|[BC]\d+(\.\d+)?)$", re.IGNORECASE)  # 1.1, 10.2, C10, C16, B10
#CIRCUIT_RE = re.compile(r"^(\d+(\.\d+)?|[BC]\d+(\.\d+)?)$", re.IGNORECASE)
def pink_mask(img_bgr):
    """Return mask of pink/magenta pixels (wiring + circles)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([140, 50, 50])
    upper = np.array([175, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.medianBlur(mask, 3)
    return mask

def extract_vector_words(doc, page_index):
    """Vector words with bounding boxes in PDF coordinates."""
    page = doc[page_index]
    return page.get_text("words")  # (x0,y0,x1,y1,text,block,line,word)

def is_near_pink(mask, x_px, y_px, r=18, min_pink_ratio=0.06):
    """
    Check if there's enough pink pixels near (x_px,y_px).
    Useful to ensure the text is inside/near a pink circle.
    """
    h, w = mask.shape[:2]
    x0 = max(0, int(x_px - r))
    y0 = max(0, int(y_px - r))
    x1 = min(w, int(x_px + r))
    y1 = min(h, int(y_px + r))
    roi = mask[y0:y1, x0:x1]
    if roi.size == 0:
        return False
    pink_ratio = (roi > 0).mean()
    return pink_ratio >= min_pink_ratio

def detect_circuit_ids(pdf_path, dpi=500, out_csv="step2_circuits.csv", debug=True):
    """
    Detect circuit IDs primarily from vector text, validated by proximity to pink pixels.
    Outputs a CSV with circuit text and image coordinates.
    """
    doc = fitz.open(pdf_path)
    rendered = render_pages(pdf_path, dpi=dpi)  # uses your function: returns (page_i, img_path, zoom)

    rows = []

    for page_i, img_path, zoom in rendered:
        img = cv2.imread(img_path)
        pmask = pink_mask(img)

        words = extract_vector_words(doc, page_i)

        # Debug image
        dbg = img.copy()

        for (x0, y0, x1, y1, text, *_rest) in words:
            t = (text or "").strip()
            if not t:
                continue
            if not CIRCUIT_RE.match(t):
                continue

            # word center in PDF coords -> image px
            cx_pdf = (x0 + x1) / 2
            cy_pdf = (y0 + y1) / 2
            cx_px = cx_pdf * zoom
            cy_px = cy_pdf * zoom

            # Validate it's near pink (likely inside a pink circle)
            if not is_near_pink(pmask, cx_px, cy_px, r=20, min_pink_ratio=0.02):
                continue

            rows.append({
                "page": page_i,
                "circuit_id": t,
                "cx_px": cx_px,
                "cy_px": cy_px,
                "word_bbox_pdf": f"{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}",
            })

            if debug:
                cv2.circle(dbg, (int(cx_px), int(cy_px)), 12, (0, 255, 0), 2)
                cv2.putText(dbg, t, (int(cx_px)+15, int(cy_px)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        if debug:
            cv2.imwrite(f"debug_circuits_page_{page_i:03d}.png", dbg)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(df)} circuit IDs).")
    if debug:
        print("Wrote debug_circuits_page_*.png")
    return df

# Example run:
# detect_circuit_ids("jatko2/SÄHKÖTASO 2.KRS.pdf", dpi=500)
detect_circuit_ids("/home/user/persistent/BIMBOM/data/SÃ_HKÃ_TASO 2.KRS.pdf", dpi=500)

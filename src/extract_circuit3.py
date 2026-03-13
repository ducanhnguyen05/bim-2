import fitz
import numpy as np
import cv2
import pandas as pd
import re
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
        path = f"{out_dir}/page_{i:03d}.png"
        cv2.imwrite(path, img)
        out.append((i, path, zoom))
    return out

# Updated regex to accept single digits
CIRCUIT_RE = re.compile(r"^(\d+(\.\d+)?|[BC]\d+(\.\d+)?)$", re.IGNORECASE)

def pink_mask(img_bgr):
    """Return mask of pink/magenta pixels (wiring + circles)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([140, 50, 50])
    upper = np.array([175, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.medianBlur(mask, 3)
    return mask

def detect_pink_circles(mask, min_radius=15, max_radius=50):
    """
    Detect pink circles using HoughCircles.
    Returns list of (x, y, radius) tuples.
    """
    circles = cv2.HoughCircles(
        mask,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=30,  # Minimum distance between circle centers
        param1=50,   # Canny edge detection threshold
        param2=15,   # Accumulator threshold (lower = more circles detected)
        minRadius=min_radius,
        maxRadius=max_radius
    )
    
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        return [(x, y, r) for (x, y, r) in circles]
    return []

def extract_vector_words(doc, page_index):
    """Vector words with bounding boxes in PDF coordinates."""
    page = doc[page_index]
    return page.get_text("words")  # (x0,y0,x1,y1,text,block,line,word)

def detect_circuit_ids(pdf_path, dpi=500, out_csv="step2_circuits.csv", debug=True):
    """
    Detect circuit IDs by first finding pink circles, then matching text inside them.
    Outputs a CSV with circuit text and image coordinates.
    """
    doc = fitz.open(pdf_path)
    rendered = render_pages(pdf_path, dpi=dpi)

    rows = []

    for page_i, img_path, zoom in rendered:
        img = cv2.imread(img_path)
        pmask = pink_mask(img)
        
        # First, detect all pink circles
        circles = detect_pink_circles(pmask, min_radius=15, max_radius=50)
        print(f"Page {page_i}: Found {len(circles)} pink circles")
        
        # Get all text from PDF
        words = extract_vector_words(doc, page_i)

        # Debug image
        dbg = img.copy()
        
        # Draw detected circles for debugging
        if debug:
            for (circle_x, circle_y, circle_r) in circles:
                cv2.circle(dbg, (int(circle_x), int(circle_y)), int(circle_r), (255, 0, 255), 2)

        # Now find text that matches circuit pattern and is inside a circle
        for (x0, y0, x1, y1, text, *_rest) in words:
            t = (text or "").strip()
            if not t:
                continue
            if not CIRCUIT_RE.match(t):
                continue

            # Word center in PDF coords -> image px
            cx_pdf = (x0 + x1) / 2
            cy_pdf = (y0 + y1) / 2
            cx_px = cx_pdf * zoom
            cy_px = cy_pdf * zoom

            # Check if text is inside ANY detected circle
            inside_circle = False
            matched_circle = None
            for (circle_x, circle_y, circle_r) in circles:
                dist = np.sqrt((cx_px - circle_x)**2 + (cy_px - circle_y)**2)
                # Text center should be within 70% of circle radius
                if dist < circle_r * 0.7:
                    inside_circle = True
                    matched_circle = (circle_x, circle_y, circle_r)
                    break
            
            if not inside_circle:
                continue

            rows.append({
                "page": page_i,
                "circuit_id": t,
                "cx_px": cx_px,
                "cy_px": cy_px,
                "circle_x": matched_circle[0],
                "circle_y": matched_circle[1],
                "circle_r": matched_circle[2],
                "word_bbox_pdf": f"{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}",
            })

            if debug:
                # Draw green circle and text for detected circuit IDs
                cv2.circle(dbg, (int(cx_px), int(cy_px)), 12, (0, 0, 255), 2)
                cv2.putText(dbg, t, (int(cx_px)+15, int(cy_px)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if debug:
            cv2.imwrite(f"debug_circuits_page_{page_i:03d}.png", dbg)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(df)} circuit IDs).")
    if debug:
        print("Wrote debug_circuits_page_*.png")
    return df

# Example run:
if __name__ == "__main__":
    detect_circuit_ids("data/SÃ_HKÃ_TASO 2.KRS.pdf", dpi=500)
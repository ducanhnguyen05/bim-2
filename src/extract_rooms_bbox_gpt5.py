# src/extract_rooms_bbox_gpt5.py
import os
import base64
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import fitz  # pymupdf
import cv2
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from openai import OpenAI

# ----------------- CONFIG -----------------
PDF_PATH = "/home/user/persistent/BIMBOM/data/SÃ_HKÃ_TASO 2.KRS.pdf"   # <-- fix your filename encoding here
DPI = 500
MODEL = "gpt-5.2"  # or "gpt-5"

OUT_RENDERED = "out/rendered"
OUT_BG = "out/bg"
OUT_CSV = "out/csv"
OUT_DEBUG = "out/debug"
from datetime import datetime

RUN_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")
def with_tag(path: str) -> str:
    # "out/csv/rooms_bbox.csv" -> "out/csv/rooms_bbox__20260121_154233.csv"
    p = Path(path)
    return str(p.with_name(f"{p.stem}__{RUN_TAG}{p.suffix}"))


# Room crop size in the IMAGE WHERE LABELS ARE DETECTED
# (This becomes your "room region" for later looping)
ROOM_CROP_W = 1400
ROOM_CROP_H = 1400

# GPT tiling params
TILE_SIZE = 1400
TILE_OVERLAP = 250

# Try detecting on embedded background image first (recommended)
USE_EMBEDDED_BG_FOR_LABELS = True
# ------------------------------------------



client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


import re

# ----- Room label allow-list -----
ALLOW_EXACT = {
    "KPH", "VH", "KHH",
    "KATTOTERASSI",
    "PAIKKA HORMILLE",
    "WC", "VAR", "MH", "TUPAK + RT + OH", "ET+käytävä", "tupa", "PSH", "S", "AK"
}

MH_RE = re.compile(r"^MH\d+$", re.IGNORECASE)


# ---------- Render pages ----------
def render_pages(pdf_path: str, out_dir: str = OUT_RENDERED, dpi: int = DPI):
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


# ---------- Extract embedded background ----------
def extract_best_background_image(doc: fitz.Document, page_index: int, out_dir=OUT_BG,
                                  min_page_area_ratio: float = 0.15):
    """
    Pick the embedded image that covers the largest area on the PDF page
    (using get_image_rects), not the highest pixel resolution.
    This avoids selecting logos/stamps.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    page = doc[page_index]
    imgs = page.get_images(full=True)
    if not imgs:
        raise RuntimeError(f"No embedded images found on page {page_index}")

    page_area = float(page.rect.width * page.rect.height)

    best = None
    for k, img in enumerate(imgs):
        xref = img[0]
        rects = page.get_image_rects(xref)  # placement rects on page
        if not rects:
            continue

        # some images can appear multiple times; take the largest placement
        rect = max(rects, key=lambda r: float(r.width * r.height))
        rect_area = float(rect.width * rect.height)

        # skip tiny placements (logos)
        if rect_area < min_page_area_ratio * page_area:
            continue

        info = doc.extract_image(xref)
        if best is None or rect_area > best["rect_area"]:
            best = {
                "xref": xref,
                "rect": rect,
                "rect_area": rect_area,
                "info": info
            }

    if best is None:
        raise RuntimeError(
            "No suitable large embedded background image found. "
            "This likely means the floor plan is vector (not an embedded image)."
        )

    info = best["info"]
    ext = info["ext"]
    img_path = os.path.join(out_dir, f"page_{page_index:03d}_bg.{ext}")
    with open(img_path, "wb") as f:
        f.write(info["image"])

    return img_path, best["rect"], (info["width"], info["height"])



def b64_png(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return base64.b64encode(buf).decode("utf-8")


# ---------- Structured output schema ----------
class RoomLabel(BaseModel):
    text: str = Field(..., description="Room label text (code or name).")
    x1: int = Field(..., ge=0, description="Left of label bbox in image pixels")
    y1: int = Field(..., ge=0, description="Top of label bbox in image pixels")
    x2: int = Field(..., ge=0, description="Right of label bbox in image pixels")
    y2: int = Field(..., ge=0, description="Bottom of label bbox in image pixels")


class RoomLabelsOut(BaseModel):
    labels: List[RoomLabel]


# ---------- GPT-5 tiled room label detection ----------
def gpt5_find_room_labels_on_tile(tile_bgr: np.ndarray, model: str = MODEL) -> RoomLabelsOut:
    img_b64 = b64_png(tile_bgr)

    # IMPORTANT: less strict prompt => model returns labels instead of skipping everything.
    prompt = (
        "You are looking at a zoomed-in tile of a Finnish building floor plan.\n"
        "Return ONLY room labels from this allowed set:\n"
        "- MH1, MH2, MH3... (MH followed by digits)\n"
        "- KPH\n"
        "- VH\n"
        "- KHH\n"
        "- KATTOTERASSI\n"
        "- PAIKKA HORMILLE\n"
        "-WC\n"
        "-VAR\n"
        "-TUPAK + RT + OH\n"
        "-ET+käytävä\n"
        "-tupa\n"
        "-PSH\n"
        "-S\n"
        "-AK\n"
        "Do NOT return: VARATIE, US2/US3/US4, HTM, RJ, PK, KR, notes, dimensions, m2, elevations.\n"
        "Return bounding boxes tight around the label text.\n"
        "If uncertain, skip.\n"
        "Return JSON matching the schema."
    )


    resp = client.responses.parse(
        model=model,
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": f"data:image/png;base64,{img_b64}"},
            ],
        }],
        text_format=RoomLabelsOut,
    )
    return resp.output_parsed


def gpt5_find_room_labels_tiled(
    img_bgr: np.ndarray,
    tile_size: int = TILE_SIZE,
    overlap: int = TILE_OVERLAP,
    model: str = MODEL
) -> List[Dict]:
    """
    Split image into overlapping tiles, run GPT on each tile,
    merge results back into full-image coordinates.
    Returns list of dicts: {text,x1,y1,x2,y2}
    """
    H, W = img_bgr.shape[:2]
    step = tile_size - overlap
    all_labs: List[Dict] = []

    for y in range(0, H, step):
        y1 = min(H, y + tile_size)
        y0 = max(0, y1 - tile_size)

        for x in range(0, W, step):
            x1 = min(W, x + tile_size)
            x0 = max(0, x1 - tile_size)

            tile = img_bgr[y0:y1, x0:x1].copy()
            parsed = gpt5_find_room_labels_on_tile(tile, model=model)

            if parsed and parsed.labels:
                for lab in parsed.labels:
                    if lab.x2 <= lab.x1 or lab.y2 <= lab.y1:
                        continue
                    all_labs.append({
                        "text": lab.text.strip(),
                        "x1": int(lab.x1 + x0),
                        "y1": int(lab.y1 + y0),
                        "x2": int(lab.x2 + x0),
                        "y2": int(lab.y2 + y0),
                    })

    # De-dup overlapping tile outputs: bin by (text, center grid)
    dedup = {}
    for lab in all_labs:
        cx = (lab["x1"] + lab["x2"]) // 2
        cy = (lab["y1"] + lab["y2"]) // 2
        key = (lab["text"].upper(), cx // 50, cy // 50)
        dedup[key] = lab

    return list(dedup.values())


# ---------- Room region creation (fixed crop around label point) ----------
def make_room_crop_bbox(
    img_w: int, img_h: int, cx: int, cy: int,
    crop_w: int = ROOM_CROP_W, crop_h: int = ROOM_CROP_H
) -> Dict:
    x1 = max(0, cx - crop_w // 2)
    y1 = max(0, cy - crop_h // 2)
    x2 = min(img_w, cx + crop_w // 2)
    y2 = min(img_h, cy + crop_h // 2)
    return {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)}


# ---------- Mapping: bg image coords -> rendered page coords ----------
def map_bg_bbox_to_rendered_px(
    bg_bbox: Dict, bg_w: int, bg_h: int, bg_rect_pdf: fitz.Rect, zoom: float
) -> Dict:
    """
    bg image px -> PDF coords (using bg_rect_pdf) -> rendered page px (using zoom)
    """
    x0, y0, x1, y1 = bg_rect_pdf.x0, bg_rect_pdf.y0, bg_rect_pdf.x1, bg_rect_pdf.y1
    sx = (x1 - x0) / bg_w
    sy = (y1 - y0) / bg_h

    pdf_x1 = x0 + bg_bbox["x1"] * sx
    pdf_y1 = y0 + bg_bbox["y1"] * sy
    pdf_x2 = x0 + bg_bbox["x2"] * sx
    pdf_y2 = y0 + bg_bbox["y2"] * sy

    return {
        "x1": float(pdf_x1 * zoom),
        "y1": float(pdf_y1 * zoom),
        "x2": float(pdf_x2 * zoom),
        "y2": float(pdf_y2 * zoom),
    }


def draw_debug_labels(img_bgr: np.ndarray, labels: List[Dict], out_path: str):
    dbg = img_bgr.copy()
    for lab in labels:
        cv2.rectangle(dbg, (lab["x1"], lab["y1"]), (lab["x2"], lab["y2"]), (0, 255, 0), 2)
        cv2.putText(
            dbg, lab["text"][:20],
            (lab["x1"], max(0, lab["y1"] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
    cv2.imwrite(out_path, dbg)




def normalize_room_text(s: str) -> str:
    s = (s or "").strip().upper()
    s = re.sub(r"\s+", " ", s)          # collapse spaces
    s = s.replace("–", "-").replace("—", "-")
    s = s.replace(",", ".")             # just in case OCR returns comma
    return s

def is_allowed_room_text(s: str) -> bool:
    s = normalize_room_text(s)
    # allow MH + digits
    if MH_RE.match(s):
        return True
    # allow exact Finnish room codes/names you want
    if s in ALLOW_EXACT:
        return True
    return False



def main():
    Path(OUT_CSV).mkdir(parents=True, exist_ok=True)
    Path(OUT_DEBUG).mkdir(parents=True, exist_ok=True)
    Path(OUT_BG).mkdir(parents=True, exist_ok=True)

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Do: export OPENAI_API_KEY='...'\n"
                           "Also: revoke any key you pasted publicly.")

    doc = fitz.open(PDF_PATH)
    rendered = render_pages(PDF_PATH, out_dir=OUT_RENDERED, dpi=DPI)

    all_rows = []

    for page_i, rendered_path, zoom in rendered:
        rend = cv2.imread(rendered_path)
        if rend is None:
            raise RuntimeError(f"Failed to read rendered image: {rendered_path}")

        # Decide which image to run label detection on
        label_img = None
        bg_rect = None
        bg_w = bg_h = None
        using_bg = False

        if USE_EMBEDDED_BG_FOR_LABELS:
            try:
                bg_path, bg_rect, (bg_w, bg_h) = extract_best_background_image(doc, page_i, out_dir=OUT_BG)
                bg = cv2.imread(bg_path)
                if bg is not None:
                    using_bg = True
                    label_img = bg
                    #cv2.imwrite(f"{OUT_DEBUG}/bg_page_{page_i:03d}.png", bg)
                    cv2.imwrite(with_tag(f"{OUT_DEBUG}/bg_page_{page_i:03d}.png"), bg)
                else:
                    label_img = rend
            except Exception as e:
                print(f"[WARN] Embedded bg extract failed on page {page_i}: {e}")
                label_img = rend
        else:
            label_img = rend

        # GPT-5 tiled detection
        labels = gpt5_find_room_labels_tiled(label_img, tile_size=TILE_SIZE, overlap=TILE_OVERLAP, model=MODEL)
        print(f"Page {page_i}: Found labels = {len(labels)} (using_bg={using_bg})")

                # --- FILTER labels to only allowed room texts ---
        labels = [
            lab for lab in labels
            if is_allowed_room_text(lab.get("text", ""))
        ]
        print(f"Page {page_i}: Labels after filter = {len(labels)}")


        # Debug: label boxes in label image coordinates
        if using_bg:
            draw_debug_labels(label_img, labels,with_tag(f"{OUT_DEBUG}/room_labels_bgcoords_page_{page_i:03d}.png"))
        else:
            draw_debug_labels(label_img, labels,with_tag(f"{OUT_DEBUG}/room_labels_renderedcoords_page_{page_i:03d}.png"))

        # Build room crop boxes around label centers
        for lab in labels:
            cx = int((lab["x1"] + lab["x2"]) / 2)
            cy = int((lab["y1"] + lab["y2"]) / 2)

            # Create a fixed crop bbox in the SAME coordinate system as label_img
            img_h, img_w = label_img.shape[:2]
            crop_bb = make_room_crop_bbox(img_w, img_h, cx, cy, ROOM_CROP_W, ROOM_CROP_H)

            room_text = normalize_room_text(lab["text"])

            if not room_text:
                continue

            # Convert crop bbox to rendered-page pixel coords
            if using_bg:
                # Map bg coords -> rendered coords
                mapped = map_bg_bbox_to_rendered_px(crop_bb, bg_w, bg_h, bg_rect, zoom)
                out_x1, out_y1, out_x2, out_y2 = mapped["x1"], mapped["y1"], mapped["x2"], mapped["y2"]
            else:
                # Already in rendered coords
                out_x1, out_y1, out_x2, out_y2 = float(crop_bb["x1"]), float(crop_bb["y1"]), float(crop_bb["x2"]), float(crop_bb["y2"])

            room_id = f"{room_text}_{page_i}"

            all_rows.append({
                "page": page_i,
                "room_id": room_id,
                "room_text": room_text,
                "x1": out_x1,
                "y1": out_y1,
                "x2": out_x2,
                "y2": out_y2,
            })

        # Debug: draw room crop boxes on rendered image
        dbg_rend = rend.copy()
        for row in [r for r in all_rows if r["page"] == page_i]:
            x1p, y1p, x2p, y2p = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
            cv2.rectangle(dbg_rend, (x1p, y1p), (x2p, y2p), (0, 255, 0), 2)
            cv2.putText(dbg_rend, row["room_text"], (x1p, max(0, y1p - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        #cv2.imwrite(f"{OUT_DEBUG}/rooms_bbox_on_rendered_page_{page_i:03d}.png", dbg_rend)
        cv2.imwrite(with_tag(f"{OUT_DEBUG}/rooms_bbox_on_rendered_page_{page_i:03d}.png"), dbg_rend)


    df = pd.DataFrame(all_rows)

    # De-dup: same room_text near same area (optional)
    if not df.empty:
        df["cx"] = (df["x1"] + df["x2"]) / 2
        df["cy"] = (df["y1"] + df["y2"]) / 2
        df["gridx"] = (df["cx"] / 80).astype(int)
        df["gridy"] = (df["cy"] / 80).astype(int)
        #df = df.drop_duplicates(subset=["page", "room_text", "gridx", "gridy"])
        df = df.drop_duplicates(subset=["page", "room_text"], keep="first")

        df = df.drop(columns=["cx", "cy", "gridx", "gridy"])

    out_path = f"{OUT_CSV}/rooms_bbox.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} rooms)")
    print(f"Debug images are in: {OUT_DEBUG}/")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np

# ===================== CONFIG (EDIT THESE) =====================

OUT_DIR = Path("/home/user/persistent/BIMBOM/out/report_image")

# Folder that contains your 100 background images
BASE_DIR = Path("/home/user/persistent/BIMBOM/background_image")
BASE_GLOB = "16.png"   # adjust if needed

# Where your symbols live
SYMBOL_DIR = Path("/home/user/persistent/BIMBOM/out/manual_crops")
SYMBOL_GLOB = "*.png"

RATIO_CSV = Path("/home/user/persistent/BIMBOM/out/report_image/symbols_ratios.csv")
# If you created it in symbol_library (not symbol_library2), change accordingly.
# Allowed placement rectangles: (x1,y1,x2,y2)
'''REGIONS: List[Tuple[int, int, int, int]] = [
    (1000, 500, 2000, 1000),
    (5000, 1200, 8000, 4000),
]'''
REGIONS = None
USE_FULL_IMAGE = (REGIONS is None)

REGION_WEIGHTS: Optional[List[float]] = None

PLACEMENTS_PER_IMAGE = 50
ANCHOR_DEFAULT = "topleft"
BBOX_MARGIN = 0
MAX_ATTEMPTS = 30000

# --- How many outputs per base image ---
# If VARIATIONS_PER_BASE = 100, each base produces 100 CSV+images.
# If VARIATIONS_PER_BASE = 1, each base produces 1 CSV+image.
VARIATIONS_PER_BASE = 10

BASE_SEED = 1000  # seed will be BASE_SEED + base_index*100000 + variation_index

RANDOM_ROTATE = True
ROT_CHOICES = [0, 90, 180, 270]   # include 0 if you want “no rotation” sometimes

# ===============================================================

def rotate_bgra_keep_bounds(img_bgra: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img_bgra.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int(round(h * sin + w * cos))
    new_h = int(round(h * cos + w * sin))

    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy

    return cv2.warpAffine(
        img_bgra, M, (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        #flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

def rot_bbox_wh(w: int, h: int, rot: int) -> Tuple[int, int]:
    if rot in (90, 270):
        return h, w
    return w, h

def load_symbol_pool() -> List[Path]:
    if isinstance(SYMBOL_GLOB, list):
        # Exact filenames
        symbols = [SYMBOL_DIR / name for name in SYMBOL_GLOB]
    else:
        # Glob pattern
        symbols = sorted(SYMBOL_DIR.glob(SYMBOL_GLOB))

    if not symbols:
        raise RuntimeError(f"No symbols found in {SYMBOL_DIR} matching {SYMBOL_GLOB}")

    return symbols

def load_ratio_map(ratio_csv: Path) -> Dict[str, Tuple[float, float]]:
    """
    Reads symbol_ratios.csv and returns:
      ratio_map[absolute_symbol_path_string] = (ratio_w, ratio_h)
    """
    if not ratio_csv.exists():
        raise RuntimeError(f"Ratio CSV not found: {ratio_csv}")

    ratio_map: Dict[str, Tuple[float, float]] = {}
    with open(ratio_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = str(Path(row["symbol_path"]).resolve())
            rw = float(row["ratio_w"])
            rh = float(row["ratio_h"])
            ratio_map[p] = (rw, rh)

    if not ratio_map:
        raise RuntimeError(f"Ratio CSV is empty: {ratio_csv}")
    return ratio_map


def build_scaled_size_map(symbols: List[Path],
                          ratio_map: Dict[str, Tuple[float, float]],
                          bg_w: int, bg_h: int,
                          min_px: int = 6) -> Dict[Path, Tuple[int, int]]:
    """
    Compute per-background symbol sizes using ratios:
      new_w = ratio_w * bg_w
      new_h = ratio_h * bg_h

    Returns: sizes[symbol_path] = (new_w, new_h)
    """
    sizes: Dict[Path, Tuple[int, int]] = {}
    for p in symbols:
        key = str(p.resolve())
        if key not in ratio_map:
            raise RuntimeError(f"Missing ratio for symbol: {p} (key={key}) in {RATIO_CSV}")

        rw, rh = ratio_map[key]
        SCALE_UP = 1.2
        w = max(min_px, int(round(rw * bg_w * SCALE_UP)))
        h = max(min_px, int(round(rh * bg_h * SCALE_UP)))
        sizes[p] = (w, h)
    return sizes

def pick_region(rng: random.Random) -> Tuple[int, int, int, int]:
    if REGION_WEIGHTS is None:
        return rng.choice(REGIONS)
    return rng.choices(REGIONS, weights=REGION_WEIGHTS, k=1)[0]


def random_point_in_rect(rng: random.Random, rect: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = rect
    return rng.randint(x1, x2), rng.randint(y1, y2)


def read_symbol_tight_size(symbol_path: Path) -> Tuple[int, int]:
    img = cv2.imread(str(symbol_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Cannot read symbol: {symbol_path}")

    if img.ndim == 2:
        mask = (img > 0).astype(np.uint8) * 255
    elif img.shape[2] == 4:
        mask = (img[:, :, 3] > 0).astype(np.uint8) * 255
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = (gray < 250).astype(np.uint8) * 255

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        h, w = img.shape[:2]
        return w, h

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return int(x1 - x0 + 1), int(y1 - y0 + 1)


def build_symbol_size_map(symbols: List[Path]) -> Dict[Path, Tuple[int, int]]:
    return {p: read_symbol_tight_size(p) for p in symbols}


def rects_intersect(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def add_margin(bbox: Tuple[int, int, int, int], m: int) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (x0 - m, y0 - m, x1 + m, y1 + m)


def placement_bbox(x: int, y: int, w: int, h: int, anchor: str) -> Tuple[int, int, int, int]:
    if anchor == "center":
        x0 = int(round(x - w / 2))
        y0 = int(round(y - h / 2))
    else:
        x0, y0 = x, y
    return (x0, y0, x0 + w, y0 + h)


def bbox_fits_in_region(bbox: Tuple[int, int, int, int], region: Tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = bbox
    rx0, ry0, rx1, ry1 = region
    return (x0 >= rx0) and (y0 >= ry0) and (x1 <= rx1) and (y1 <= ry1)


def generate_rows_no_overlap_all_regions(
    symbols: List[Path],
    sizes: Dict[Path, Tuple[int, int]],
    total_n: int,
    rng: random.Random,
    anchor: str
) -> List[dict]:
    if total_n < len(REGIONS):
        raise ValueError(f"PLACEMENTS_PER_IMAGE ({total_n}) must be >= number of REGIONS ({len(REGIONS)})")

    rows: List[dict] = []
    placed_bboxes: List[Tuple[int, int, int, int]] = []

    def try_place_in_specific_region(region: Tuple[int,int,int,int]) -> bool:
        for _ in range(3000):
            sym = rng.choice(symbols)
            w, h = sizes[sym]
            x, y = random_point_in_rect(rng, region)


            rot = rng.choice(ROT_CHOICES) if RANDOM_ROTATE else 0
            bw, bh = rotated_bbox_wh(w, h, rot)   # use bw,bh for placement/overlap
            bbox = placement_bbox(x, y, bw, bh, anchor)

            if not bbox_fits_in_region(bbox, region):
                continue

            bbox_m = add_margin(bbox, BBOX_MARGIN)
            if any(rects_intersect(bbox_m, pb) for pb in placed_bboxes):
                continue

            placed_bboxes.append(bbox_m)

            rows.append({"symbol": str(sym), "x": x, "y": y, "anchor": anchor, "rot": rot})

            return True
        return False

    # Phase 1: 1 per region
    for idx, region in enumerate(REGIONS):
        if not try_place_in_specific_region(region):
            raise RuntimeError(f"Could not place mandatory symbol in region #{idx}: {region}")

    # Phase 2: fill remaining
    remaining = total_n - len(REGIONS)
    attempts = 0
    while remaining > 0 and attempts < MAX_ATTEMPTS:
        attempts += 1
        sym = rng.choice(symbols)
        w, h = sizes[sym]

        region = pick_region(rng)
        x, y = random_point_in_rect(rng, region)

        rot = rng.choice(ROT_CHOICES) if RANDOM_ROTATE else 0
        bw, bh = rotated_bbox_wh(w, h, rot)   # use bw,bh for placement/overlap
        bbox = placement_bbox(x, y, bw, bh, anchor)
        if not bbox_fits_in_region(bbox, region):
            continue

        bbox_m = add_margin(bbox, BBOX_MARGIN)
        if any(rects_intersect(bbox_m, pb) for pb in placed_bboxes):
            continue

        placed_bboxes.append(bbox_m)
        rows.append({"symbol": str(sym), "x": x, "y": y, "anchor": anchor, "rot": rot})
        remaining -= 1

    if remaining > 0:
        raise RuntimeError(f"Could not place all symbols without overlap (missing {remaining}).")

    return rows


def write_csv_atomic(rows: List[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".tmp.csv")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "x", "y", "anchor", "rot"])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out_csv)

import math

def rotated_bbox_wh(w: int, h: int, angle_deg: float) -> Tuple[int, int]:
    """
    Axis-aligned bounding box size after rotating a w×h rectangle by angle.
    """
    a = math.radians(angle_deg)
    cos = abs(math.cos(a))
    sin = abs(math.sin(a))
    new_w = int(round(w * cos + h * sin))
    new_h = int(round(w * sin + h * cos))
    return new_w, new_h

def read_symbol_as_bgra(symbol_path: Path) -> np.ndarray:
    sym = cv2.imread(str(symbol_path), cv2.IMREAD_UNCHANGED)
    if sym is None:
        raise RuntimeError(f"Could not read symbol: {symbol_path}")

    if sym.ndim == 2:
        sym = cv2.cvtColor(sym, cv2.COLOR_GRAY2BGRA)
    elif sym.shape[2] == 3:
        bgra = cv2.cvtColor(sym, cv2.COLOR_BGR2BGRA)
        gray = cv2.cvtColor(sym, cv2.COLOR_BGR2GRAY)
        alpha = np.where(gray < 250, 255, 0).astype(np.uint8)
        bgra[:, :, 3] = alpha
        sym = bgra
    return sym


def alpha_blend(base_bgr: np.ndarray, sym_bgra: np.ndarray, x: int, y: int) -> np.ndarray:
    out = base_bgr.copy()
    H, W = out.shape[:2]
    sh, sw = sym_bgra.shape[:2]

    x0 = max(0, x); y0 = max(0, y)
    x1 = min(W, x + sw); y1 = min(H, y + sh)
    if x0 >= x1 or y0 >= y1:
        return out

    sx0 = x0 - x; sy0 = y0 - y
    sx1 = sx0 + (x1 - x0); sy1 = sy0 + (y1 - y0)

    roi = out[y0:y1, x0:x1].astype(np.float32)
    sym = sym_bgra[sy0:sy1, sx0:sx1].astype(np.float32)
    sym_rgb = sym[:, :, :3]
    alpha = sym[:, :, 3:4] / 255.0

    out[y0:y1, x0:x1] = (roi * (1 - alpha) + sym_rgb * alpha).astype(np.uint8)
    return out


def paste_rows_to_image(base_img: np.ndarray, rows: List[dict], sizes: Dict[Path, Tuple[int, int]]) -> np.ndarray:
    img = base_img.copy()
    for r in rows:
        sym_path = Path(r["symbol"])
        x = int(r["x"]); y = int(r["y"])
        anchor = (r.get("anchor") or ANCHOR_DEFAULT).strip().lower()
        rot = float(r.get("rot", 0.0))

        sym = read_symbol_as_bgra(sym_path)

        target_w, target_h = sizes[sym_path]
       #sym = cv 2.resize(sym, (target_w, target_h), interpolation=cv2.INTER_AREA)

       # choose interpolation based on scale direction
        h0, w0 = sym.shape[:2]
        if target_w < w0 or target_h < h0:
            interp = cv2.INTER_AREA          # downscale
        else:
            interp = cv2.INTER_NEAREST       # upscale = crisp edges (or INTER_CUBIC for smoother)
        sym = cv2.resize(sym, (target_w, target_h), interpolation=interp)


        alpha = sym[:, :, 3]
        sym[:, :, 3] = np.where(alpha > 128, 255, 0).astype(np.uint8)

        # --- NEW: random rotation ---
        if RANDOM_ROTATE and abs(rot) > 1e-6:
            sym = rotate_bgra_keep_bounds(sym, rot)

        sh, sw = sym.shape[:2]
        if anchor == "center":
            x = int(round(x - sw / 2))
            y = int(round(y - sh / 2))

        img = alpha_blend(img, sym, x, y)
    return img


def main():
    global REGIONS

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_paths = sorted(BASE_DIR.glob(BASE_GLOB))
    if not base_paths:
        raise RuntimeError(f"No base images found in {BASE_DIR} matching {BASE_GLOB}")

    symbols = load_symbol_pool()
    ratio_map = load_ratio_map(RATIO_CSV)

    completed_bases = 0

    for b_idx, base_path in enumerate(base_paths):
        base_name = base_path.stem

        # ---- Count existing variations ----
        existing = 0
        for v in range(VARIATIONS_PER_BASE):
            img_path = OUT_DIR / f"{base_name}__placed_{v:03d}.png"
            csv_path = OUT_DIR / f"{base_name}__placements_{v:03d}.csv"
            if img_path.exists() and csv_path.exists():
                existing += 1

        if existing == VARIATIONS_PER_BASE:
            print(f"[SKIP] {base_path.name} already complete ({existing}/{VARIATIONS_PER_BASE})")
            completed_bases += 1
            continue

        print(f"[INFO] {base_path.name}: {existing}/{VARIATIONS_PER_BASE} already done")

        base = cv2.imread(str(base_path), cv2.IMREAD_COLOR)
        if base is None:
            print(f"[WARN] Skip unreadable base: {base_path}")
            continue

        H, W = base.shape[:2]
        print(f"[INFO] {base_path.name}: size={W}x{H}")

        sizes = build_scaled_size_map(symbols, ratio_map, bg_w=W, bg_h=H, min_px=20)

        avg_w = int(np.mean([sizes[s][0] for s in sizes]))
        avg_h = int(np.mean([sizes[s][1] for s in sizes]))
        approx_per_symbol = (avg_w + 2*BBOX_MARGIN) * (avg_h + 2*BBOX_MARGIN)
        max_by_area = max(1, (W * H) // max(1, approx_per_symbol))

        placements_for_this_base = min(PLACEMENTS_PER_IMAGE, max_by_area)

        if placements_for_this_base < PLACEMENTS_PER_IMAGE:
            print(f"[INFO] Capping placements: {PLACEMENTS_PER_IMAGE} -> {placements_for_this_base}")

        if USE_FULL_IMAGE:
            regions_for_this_base = [(0, 0, W - 1, H - 1)]
        else:
            regions_for_this_base = REGIONS

        REGIONS = regions_for_this_base

        for v in range(VARIATIONS_PER_BASE):

            img_path = OUT_DIR / f"{base_name}__placed_{v:03d}.png"
            csv_path = OUT_DIR / f"{base_name}__placements_{v:03d}.csv"

            if img_path.exists() and csv_path.exists():
                continue

            if v % 1000 == 0:
                print(f"[PROGRESS] {base_name}: variation {v}/{VARIATIONS_PER_BASE}")

            seed = BASE_SEED + b_idx * 100000 + v
            rng = random.Random(seed)

            rows = generate_rows_no_overlap_all_regions(
                symbols=symbols,
                sizes=sizes,
                total_n=placements_for_this_base,
                rng=rng,
                anchor=ANCHOR_DEFAULT
            )

            write_csv_atomic(rows, csv_path)

            composed = paste_rows_to_image(base, rows, sizes)
            cv2.imwrite(str(img_path), composed)

        print(f"[OK] Finished base {b_idx+1}/{len(base_paths)}: {base_path.name}")
        completed_bases += 1

    print("\n=====================================")
    print(f"[SUMMARY] Base images completed: {completed_bases} / {len(base_paths)}")
    print(f"Files saved in: {OUT_DIR}")
    print("=====================================")



if __name__ == "__main__":
    main()

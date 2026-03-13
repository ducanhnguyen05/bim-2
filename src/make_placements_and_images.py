#!/usr/bin/env python3
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np


# ===================== CONFIG (EDIT THESE) =====================

OUT_DIR = Path("/home/user/persistent/BIMBOM/out/place_csv")

BASE_IMAGE = Path("/home/user/persistent/BIMBOM/output_cleaned/cleaned_page_01_with_axis.png")

SYMBOL_DIR = Path("/home/user/persistent/BIMBOM/out/symbol_library/page_000/crops")
SYMBOL_GLOB = [
    "page000_sym_00024_light_clean.png",
    "page000_sym_00038_socket_east.png",
    "page000_sym_00093_socket_west.png",
    "page000_sym_00161_socket_north.png",
    "page000_sym_00172_socket_south.png",
]

# Rectangles allowed for placements: (x1,y1,x2,y2), x1<x2, y1<y2
REGIONS: List[Tuple[int, int, int, int]] = [
    (3830, 2550, 4400, 3300),
    (5230, 2550, 5800, 3300),
    (6000, 2550, 7300, 3300),
    (3830, 3400, 6400, 3700),
    (3830, 3830, 5100, 4500),
    (5230, 3830, 6400, 4500),
    (6500, 3830, 7300, 4500),

    # add more here...
]

REGION_WEIGHTS: Optional[List[float]] = None  # or e.g. [0.7, 0.3]

N_VARIATIONS = 10
PLACEMENTS_PER_IMAGE = 15

ANCHOR_DEFAULT = "topleft"  # "topleft" or "center"
BBOX_MARGIN = 6             # keep a small gap between symbols
MAX_ATTEMPTS = 30000

BASE_SEED = 1000            # each variation uses BASE_SEED + i

# ===============================================================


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


def pick_region(rng: random.Random) -> Tuple[int, int, int, int]:
    if REGION_WEIGHTS is None:
        return rng.choice(REGIONS)
    return rng.choices(REGIONS, weights=REGION_WEIGHTS, k=1)[0]


def random_point_in_rect(rng: random.Random, rect: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = rect
    return rng.randint(x1, x2), rng.randint(y1, y2)


def read_symbol_tight_size(symbol_path: Path) -> Tuple[int, int]:
    """
    Tight (w,h) based on alpha (preferred) or non-white pixels.
    """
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
    """
    (x0,y0,x1,y1) with x1,y1 exclusive
    """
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
    placed_bboxes: List[Tuple[int, int, int, int]] = []  # bboxes with margin

    def try_place_in_specific_region(region: Tuple[int,int,int,int]) -> bool:
        for _ in range(3000):
            sym = rng.choice(symbols)
            w, h = sizes[sym]
            x, y = random_point_in_rect(rng, region)

            bbox = placement_bbox(x, y, w, h, anchor)
            if not bbox_fits_in_region(bbox, region):
                continue

            bbox_m = add_margin(bbox, BBOX_MARGIN)
            if any(rects_intersect(bbox_m, pb) for pb in placed_bboxes):
                continue

            placed_bboxes.append(bbox_m)
            rows.append({"symbol": str(sym), "x": x, "y": y, "anchor": anchor})
            return True
        return False

    # Phase 1: guarantee 1 per region
    for idx, region in enumerate(REGIONS):
        if not try_place_in_specific_region(region):
            raise RuntimeError(
                f"Could not place mandatory symbol in region #{idx}: {region}. "
                f"Try enlarging region, reducing BBOX_MARGIN, or using smaller symbols."
            )

    # Phase 2: fill remaining across all regions
    remaining = total_n - len(REGIONS)
    attempts = 0
    while remaining > 0 and attempts < MAX_ATTEMPTS:
        attempts += 1
        sym = rng.choice(symbols)
        w, h = sizes[sym]

        region = pick_region(rng)
        x, y = random_point_in_rect(rng, region)

        bbox = placement_bbox(x, y, w, h, anchor)
        if not bbox_fits_in_region(bbox, region):
            continue

        bbox_m = add_margin(bbox, BBOX_MARGIN)
        if any(rects_intersect(bbox_m, pb) for pb in placed_bboxes):
            continue

        placed_bboxes.append(bbox_m)
        rows.append({"symbol": str(sym), "x": x, "y": y, "anchor": anchor})
        remaining -= 1

    if remaining > 0:
        raise RuntimeError(
            f"Could not place all symbols without overlap (missing {remaining}). "
            f"Reduce PLACEMENTS_PER_IMAGE / BBOX_MARGIN or enlarge REGIONS."
        )

    return rows


def write_csv_atomic(rows: List[dict], out_csv: Path) -> None:
    """
    Always overwrites (no append). Writes to temp then renames to avoid partial files.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".tmp.csv")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "x", "y", "anchor"])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out_csv)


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
    elif sym.shape[2] != 4:
        raise RuntimeError("Unsupported symbol channel count")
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


def paste_rows_to_image(base_img: np.ndarray, rows: List[dict]) -> np.ndarray:
    img = base_img.copy()
    for r in rows:
        sym_path = Path(r["symbol"])
        x = int(r["x"]); y = int(r["y"])
        anchor = (r.get("anchor") or ANCHOR_DEFAULT).strip().lower()

        sym = read_symbol_as_bgra(sym_path)
        sh, sw = sym.shape[:2]

        if anchor == "center":
            x = int(round(x - sw / 2))
            y = int(round(y - sh / 2))

        img = alpha_blend(img, sym, x, y)
    return img


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base = cv2.imread(str(BASE_IMAGE), cv2.IMREAD_COLOR)
    if base is None:
        raise RuntimeError(f"Cannot read base image: {BASE_IMAGE}")

    symbols = load_symbol_pool()
    sizes = build_symbol_size_map(symbols)

    for i in range(N_VARIATIONS):
        seed = BASE_SEED + i
        rng = random.Random(seed)

        rows = generate_rows_no_overlap_all_regions(
            symbols=symbols,
            sizes=sizes,
            total_n=PLACEMENTS_PER_IMAGE,
            rng=rng,
            anchor=ANCHOR_DEFAULT
        )

        csv_path = OUT_DIR / f"placements_{i:03d}.csv"
        img_path = OUT_DIR / f"placed_{i:03d}.png"

        write_csv_atomic(rows, csv_path)

        composed = paste_rows_to_image(base, rows)
        cv2.imwrite(str(img_path), composed)

        print(f"[OK] {i:03d} -> {csv_path.name}, {img_path.name} (seed={seed})")

    print(f"\nDone. Files saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()

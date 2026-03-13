#!/usr/bin/env python3
from __future__ import annotations
import csv
import random
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import cv2
import numpy as np

# -------------------- CONFIG YOU EDIT --------------------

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

REGION_WEIGHTS: Optional[List[float]] = None

SYMBOL_DIR = Path("/home/user/persistent/BIMBOM/out/symbol_library/page_000/crops")
SYMBOL_GLOB = "page000_sym_00024_light_clean.png"
MAX_SYMBOLS: Optional[int] = None

PLACEMENTS_PER_IMAGE = 15
ANCHOR = "topleft"   # "topleft" or "center"

# Extra padding (pixels) added around each placed bbox to keep spacing
BBOX_MARGIN = 6

# If too many rejections happen, increase attempts or enlarge regions
MAX_ATTEMPTS = 20000

SEED: Optional[int] = 123
OUT_CSV = Path("/home/user/persistent/BIMBOM/out/place_csv/placements_random.csv")

# --------------------------------------------------------


def load_symbol_pool() -> List[Path]:
    paths = sorted(SYMBOL_DIR.glob(SYMBOL_GLOB))
    if not paths:
        raise RuntimeError(f"No symbols found in {SYMBOL_DIR} matching {SYMBOL_GLOB}")
    if MAX_SYMBOLS is not None:
        paths = paths[:MAX_SYMBOLS]
    return paths


def pick_region(rng: random.Random) -> Tuple[int, int, int, int]:
    if REGION_WEIGHTS is None:
        return rng.choice(REGIONS)
    return rng.choices(REGIONS, weights=REGION_WEIGHTS, k=1)[0]


def random_point_in_rect(rng: random.Random, rect: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = rect
    return rng.randint(x1, x2), rng.randint(y1, y2)


def read_symbol_tight_size(symbol_path: Path) -> Tuple[int, int]:
    """
    Returns (tight_w, tight_h) based on alpha (preferred) or non-white pixels.
    This makes overlap checks more accurate than using full image size.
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
        # fallback to full image size
        h, w = img.shape[:2]
        return w, h

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    tight_w = int(x1 - x0 + 1)
    tight_h = int(y1 - y0 + 1)
    return tight_w, tight_h


def build_symbol_size_map(symbols: List[Path]) -> Dict[Path, Tuple[int, int]]:
    sizes = {}
    for p in symbols:
        sizes[p] = read_symbol_tight_size(p)
    return sizes


def rects_intersect(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def placement_bbox(x: int, y: int, w: int, h: int, anchor: str) -> Tuple[int, int, int, int]:
    """
    Returns bbox as (x0,y0,x1,y1) where x1,y1 are exclusive (python slicing style).
    """
    if anchor == "center":
        x0 = int(round(x - w / 2))
        y0 = int(round(y - h / 2))
    else:  # topleft
        x0, y0 = x, y

    return (x0, y0, x0 + w, y0 + h)


def clamp_bbox_to_region(bbox: Tuple[int, int, int, int], region: Tuple[int, int, int, int]) -> bool:
    """
    Ensure bbox fully fits inside region.
    """
    x0, y0, x1, y1 = bbox
    rx0, ry0, rx1, ry1 = region
    return (x0 >= rx0) and (y0 >= ry0) and (x1 <= rx1) and (y1 <= ry1)


def add_margin(bbox: Tuple[int, int, int, int], m: int) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (x0 - m, y0 - m, x1 + m, y1 + m)


def generate_rows_no_overlap_all_regions(symbols: List[Path],
                                         sizes: Dict[Path, Tuple[int, int]],
                                         total_n: int,
                                         rng: random.Random) -> List[dict]:
    """
    Places symbols with no-overlap, ensuring each region gets at least 1 symbol.
    Two-phase:
      1) 1 per region
      2) remaining placements across all regions
    """
    if total_n < len(REGIONS):
        raise ValueError(f"total_n={total_n} must be >= number of regions={len(REGIONS)}")

    rows: List[dict] = []
    placed_bboxes: List[Tuple[int, int, int, int]] = []  # with margin

    def try_place_in_region(region: Tuple[int,int,int,int]) -> bool:
        # Try a bunch of attempts to place one symbol in a specific region
        for _ in range(2000):
            sym = rng.choice(symbols)
            w, h = sizes[sym]

            x, y = random_point_in_rect(rng, region)
            bbox = placement_bbox(x, y, w, h, ANCHOR)

            if not clamp_bbox_to_region(bbox, region):
                continue

            bbox_m = add_margin(bbox, BBOX_MARGIN)
            if any(rects_intersect(bbox_m, pb) for pb in placed_bboxes):
                continue

            placed_bboxes.append(bbox_m)
            rows.append({"symbol": str(sym), "x": x, "y": y, "anchor": ANCHOR})
            return True
        return False

    # --- Phase 1: guarantee at least 1 symbol per region ---
    for idx, region in enumerate(REGIONS):
        ok = try_place_in_region(region)
        if not ok:
            raise RuntimeError(
                f"Failed to place the mandatory symbol in region #{idx} {region}. "
                f"Try enlarging this region, reducing BBOX_MARGIN, or using smaller symbols."
            )

    # --- Phase 2: place remaining symbols across all regions ---
    remaining = total_n - len(REGIONS)
    attempts = 0
    while remaining > 0 and attempts < MAX_ATTEMPTS:
        attempts += 1

        sym = rng.choice(symbols)
        w, h = sizes[sym]

        region = pick_region(rng)
        x, y = random_point_in_rect(rng, region)

        bbox = placement_bbox(x, y, w, h, ANCHOR)
        if not clamp_bbox_to_region(bbox, region):
            continue

        bbox_m = add_margin(bbox, BBOX_MARGIN)
        if any(rects_intersect(bbox_m, pb) for pb in placed_bboxes):
            continue

        placed_bboxes.append(bbox_m)
        rows.append({"symbol": str(sym), "x": x, "y": y, "anchor": ANCHOR})
        remaining -= 1

    if remaining > 0:
        raise RuntimeError(
            f"Could not place all symbols without overlap. Missing {remaining} placements.\n"
            f"Try: reduce PLACEMENTS_PER_IMAGE, reduce BBOX_MARGIN, enlarge REGIONS, or increase MAX_ATTEMPTS."
        )

    return rows



def write_csv(rows: List[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "x", "y", "anchor"])
        w.writeheader()
        w.writerows(rows)


def main():
    rng = random.Random(SEED) if SEED is not None else random.Random()

    symbols = load_symbol_pool()
    sizes = build_symbol_size_map(symbols)

    rows = generate_rows_no_overlap_all_regions(symbols, sizes, PLACEMENTS_PER_IMAGE, rng)
    write_csv(rows, OUT_CSV)

    print(f"[OK] Wrote {len(rows)} placements (no overlap) to: {OUT_CSV}")


if __name__ == "__main__":
    main()

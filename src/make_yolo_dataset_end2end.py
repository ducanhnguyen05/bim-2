#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np


# ===================== CONFIG (EDIT THESE) =====================

# Background images (your 40 base images)
BASE_DIR = Path("/home/user/persistent/BIMBOM/background_image")
BASE_GLOB = "*.png"

# Where symbols live (your manual crops)
SYMBOL_DIR = Path("/home/user/persistent/BIMBOM/out/manual_crops")
SYMBOL_GLOB = "*.png"

# Ratio CSV created in step 1 (must contain symbol_path,ratio_w,ratio_h, etc.)
RATIO_CSV = Path("/home/user/persistent/BIMBOM/out/manual_crops/symbol_ratios.csv")

# Output YOLO dataset root
DATASET_ROOT = Path("/home/user/persistent/BIMBOM/yolov8_dataset_latest")

# Splits by BACKGROUND (IMPORTANT)
SPLIT_SEED = 123
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# TEST = remaining

# How many synthetic images per background in each split
VARIATIONS_TRAIN = 1000
VARIATIONS_VAL = 600
VARIATIONS_TEST = 600

# Objects per image
PLACEMENTS_PER_IMAGE = 50
ANCHOR_DEFAULT = "topleft"

# Placement regions: set to None for full image
REGIONS = None
USE_FULL_IMAGE = (REGIONS is None)

# overlap padding (pixels) around bboxes
BBOX_MARGIN = 0
MAX_ATTEMPTS = 30000

# Scale tweak
SCALE_UP = 1.2
MIN_SYMBOL_PX = 20  # minimum pasted symbol size (full crop dims)

# Rotation
RANDOM_ROTATE = True
ROT_CHOICES = [0, 90, 180, 270]  # change to [90,180,270] if you want always rotated

# Debug outputs
SAVE_DEBUG_IMAGES = True   # draws GT boxes on pasted image
SAVE_PLACEMENT_CSV = True  # saves placements CSV per image

# ===============================================================


# ---- Class list (must match your data.yaml) ----
NAMES = [
    "antenna", "junction_box", "lamp_point", "lamp_point2",
    "light_diamond", "light_dot", "smoke_alarm", "socket",
    "switch_diamond", "switch_double", "switch", "T", "transformer"
]
NAME_TO_ID = {n: i for i, n in enumerate(NAMES)}


def class_id_from_symbol_filename(sym_path: Path) -> int:
    """
    Map symbol file name -> one of the 13 classes above.

    IMPORTANT: This relies on your symbol filenames containing these keywords.
    Adjust rules here to match your naming scheme.
    """
    n = sym_path.name.lower()

    # More specific first:
    if "lamp_point2" in n: return NAME_TO_ID["lamp_point2"]
    if "lamp_point" in n:  return NAME_TO_ID["lamp_point"]
    if "switch_double" in n: return NAME_TO_ID["switch_double"]
    if "switch_diamond" in n: return NAME_TO_ID["switch_diamond"]
    if "light_diamond" in n: return NAME_TO_ID["light_diamond"]
    if "light_dot" in n: return NAME_TO_ID["light_dot"]

    if "antenna" in n: return NAME_TO_ID["antenna"]
    if "junction" in n or "junction_box" in n: return NAME_TO_ID["junction_box"]
    if "smoke" in n or "smoke_alarm" in n: return NAME_TO_ID["smoke_alarm"]
    if "socket" in n: return NAME_TO_ID["socket"]
    if "transformer" in n: return NAME_TO_ID["transformer"]

    # 'T' is tricky; use something explicit in filename if possible:
    if n == "t.png" or n.endswith("_t.png") or "_t_" in n:
        return NAME_TO_ID["T"]

    # generic switch (must come after switch_* checks)
    if "switch" in n: return NAME_TO_ID["switch"]

    # fallback (pick a safe default)
    return NAME_TO_ID["light_dot"]


# ------------------ IO / Ratio helpers ------------------

def load_symbol_pool() -> List[Path]:
    syms = sorted(SYMBOL_DIR.glob(SYMBOL_GLOB))
    if not syms:
        raise RuntimeError(f"No symbols found in {SYMBOL_DIR} matching {SYMBOL_GLOB}")
    return syms


def load_ratio_map(ratio_csv: Path) -> Dict[str, Tuple[float, float]]:
    if not ratio_csv.exists():
        raise RuntimeError(f"Ratio CSV not found: {ratio_csv}")

    ratio_map: Dict[str, Tuple[float, float]] = {}
    with open(ratio_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = str(Path(row["symbol_path"]).resolve())
            ratio_map[p] = (float(row["ratio_w"]), float(row["ratio_h"]))

    if not ratio_map:
        raise RuntimeError(f"Ratio CSV is empty: {ratio_csv}")
    return ratio_map


def build_scaled_size_map(symbols: List[Path], ratio_map: Dict[str, Tuple[float, float]],
                          bg_w: int, bg_h: int) -> Dict[Path, Tuple[int, int]]:
    sizes: Dict[Path, Tuple[int, int]] = {}
    for p in symbols:
        key = str(p.resolve())
        if key not in ratio_map:
            raise RuntimeError(f"Missing ratio for symbol: {p} (key={key}) in {RATIO_CSV}")
        rw, rh = ratio_map[key]
        w = max(MIN_SYMBOL_PX, int(round(rw * bg_w * SCALE_UP)))
        h = max(MIN_SYMBOL_PX, int(round(rh * bg_h * SCALE_UP)))
        sizes[p] = (w, h)
    return sizes


# ------------------ Geometry helpers ------------------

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
        img_bgra,
        M,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def rotated_bbox_wh(w: int, h: int, angle_deg: float) -> Tuple[int, int]:
    a = math.radians(angle_deg)
    cos = abs(math.cos(a))
    sin = abs(math.sin(a))
    return int(round(w * cos + h * sin)), int(round(w * sin + h * cos))


def placement_bbox(x: int, y: int, w: int, h: int, anchor: str) -> Tuple[int, int, int, int]:
    if anchor == "center":
        x0 = int(round(x - w / 2))
        y0 = int(round(y - h / 2))
    else:
        x0, y0 = x, y
    return x0, y0, x0 + w, y0 + h


def add_margin(b: Tuple[int, int, int, int], m: int) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = b
    return x0 - m, y0 - m, x1 + m, y1 + m


def rects_intersect(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def clamp_bbox(x0, y0, x1, y1, W, H):
    x0 = max(0, min(W - 1, x0))
    y0 = max(0, min(H - 1, y0))
    x1 = max(0, min(W, x1))
    y1 = max(0, min(H, y1))
    return x0, y0, x1, y1


def yolo_line(cls_id: int, x0: int, y0: int, x1: int, y1: int, W: int, H: int) -> str:
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = x0 + bw / 2.0
    cy = y0 + bh / 2.0
    return f"{cls_id} {cx / W:.6f} {cy / H:.6f} {bw / W:.6f} {bh / H:.6f}"


# ------------------ Image helpers ------------------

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

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(W, x + sw)
    y1 = min(H, y + sh)
    if x0 >= x1 or y0 >= y1:
        return out

    sx0 = x0 - x
    sy0 = y0 - y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    roi = out[y0:y1, x0:x1].astype(np.float32)
    sym = sym_bgra[sy0:sy1, sx0:sx1].astype(np.float32)
    sym_rgb = sym[:, :, :3]
    alpha = sym[:, :, 3:4] / 255.0

    out[y0:y1, x0:x1] = (roi * (1 - alpha) + sym_rgb * alpha).astype(np.uint8)
    return out


# ------------------ Placement generation ------------------

def pick_region(rng: random.Random, regions: List[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    return rng.choice(regions)


def random_point_in_rect(rng: random.Random, rect: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = rect
    return rng.randint(x1, x2), rng.randint(y1, y2)


def generate_rows_no_overlap(symbols: List[Path],
                             sizes: Dict[Path, Tuple[int, int]],
                             total_n: int,
                             rng: random.Random,
                             anchor: str,
                             regions: List[Tuple[int, int, int, int]]) -> List[dict]:
    """
    Ensures each region has at least 1 symbol, then fills the rest.
    Overlap is based on rotated bbox size.
    """
    if total_n < len(regions):
        raise ValueError(f"PLACEMENTS_PER_IMAGE ({total_n}) must be >= number of regions ({len(regions)})")

    rows: List[dict] = []
    placed: List[Tuple[int, int, int, int]] = []

    def fits_in_region(bbox, region):
        x0, y0, x1, y1 = bbox
        rx0, ry0, rx1, ry1 = region
        return (x0 >= rx0) and (y0 >= ry0) and (x1 <= rx1) and (y1 <= ry1)

    def try_place_in_region(region) -> bool:
        for _ in range(4000):
            sym = rng.choice(symbols)
            w, h = sizes[sym]
            rot = rng.choice(ROT_CHOICES) if RANDOM_ROTATE else 0
            bw, bh = rotated_bbox_wh(w, h, rot)

            x, y = random_point_in_rect(rng, region)
            bbox = placement_bbox(x, y, bw, bh, anchor)
            if not fits_in_region(bbox, region):
                continue

            bbox_m = add_margin(bbox, BBOX_MARGIN)
            if any(rects_intersect(bbox_m, pb) for pb in placed):
                continue

            placed.append(bbox_m)
            rows.append({"symbol": str(sym), "x": x, "y": y, "anchor": anchor, "rot": rot})
            return True
        return False

    # Phase 1: guarantee 1 per region
    for idx, region in enumerate(regions):
        if not try_place_in_region(region):
            raise RuntimeError(f"Could not place mandatory symbol in region #{idx}: {region}")

    # Phase 2: fill remaining
    remaining = total_n - len(regions)
    attempts = 0
    while remaining > 0 and attempts < MAX_ATTEMPTS:
        attempts += 1
        region = pick_region(rng, regions)
        sym = rng.choice(symbols)
        w, h = sizes[sym]
        rot = rng.choice(ROT_CHOICES) if RANDOM_ROTATE else 0
        bw, bh = rotated_bbox_wh(w, h, rot)

        x, y = random_point_in_rect(rng, region)
        bbox = placement_bbox(x, y, bw, bh, anchor)
        if not fits_in_region(bbox, region):
            continue

        bbox_m = add_margin(bbox, BBOX_MARGIN)
        if any(rects_intersect(bbox_m, pb) for pb in placed):
            continue

        placed.append(bbox_m)
        rows.append({"symbol": str(sym), "x": x, "y": y, "anchor": anchor, "rot": rot})
        remaining -= 1

    if remaining > 0:
        raise RuntimeError(f"Could not place all symbols without overlap (missing {remaining}).")
    return rows


# ------------------ Dataset writing ------------------

def ensure_dataset_dirs():
    for split in ["train", "val", "test"]:
        (DATASET_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
        if SAVE_DEBUG_IMAGES:
            (DATASET_ROOT / "debug" / split).mkdir(parents=True, exist_ok=True)
        if SAVE_PLACEMENT_CSV:
            (DATASET_ROOT / "placements" / split).mkdir(parents=True, exist_ok=True)


def write_data_yaml():
    yaml_path = DATASET_ROOT / "data.yaml"
    content = (
        f"path: {DATASET_ROOT}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: {len(NAMES)}\n"
        f"names: {NAMES}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")


def paste_and_label(base_img: np.ndarray,
                    rows: List[dict],
                    sizes: Dict[Path, Tuple[int, int]]) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Returns:
      composed_image, yolo_lines, debug_image(with boxes)
    Labels match the actual pasted (scaled + rotated) symbols.
    """
    img = base_img.copy()
    dbg = base_img.copy()
    H, W = img.shape[:2]
    lines: List[str] = []

    for r in rows:
        sym_path = Path(r["symbol"])
        x = int(r["x"])
        y = int(r["y"])
        anchor = (r.get("anchor") or ANCHOR_DEFAULT).strip().lower()
        rot = int(r.get("rot", 0))

        # base scaled size
        w, h = sizes[sym_path]

        # create symbol image
        sym = read_symbol_as_bgra(sym_path)

        # resize symbol to scaled size (crisp)
        h0, w0 = sym.shape[:2]
        interp = cv2.INTER_AREA if (w < w0 or h < h0) else cv2.INTER_NEAREST
        sym = cv2.resize(sym, (w, h), interpolation=interp)

        # hard alpha threshold to keep crisp edges
        alpha = sym[:, :, 3]
        sym[:, :, 3] = np.where(alpha > 128, 255, 0).astype(np.uint8)

        # rotate symbol image (canvas expands)
        if RANDOM_ROTATE and rot != 0:
            sym = rotate_bgra_keep_bounds(sym, rot)

        sh, sw = sym.shape[:2]

        # For labels, use axis-aligned bbox size that matches rotated symbol canvas
        # (This matches what’s actually pasted.)
        bw, bh = sw, sh

        x0, y0, x1, y1 = placement_bbox(x, y, bw, bh, anchor)
        x0, y0, x1, y1 = clamp_bbox(x0, y0, x1, y1, W, H)

        cls_id = class_id_from_symbol_filename(sym_path)
        lines.append(yolo_line(cls_id, x0, y0, x1, y1, W, H))

        # paste
        px = x0 if anchor == "topleft" else int(round(x - sw / 2))
        py = y0 if anchor == "topleft" else int(round(y - sh / 2))
        img = alpha_blend(img, sym, px, py)
        dbg = alpha_blend(dbg, sym, px, py)

        # debug box
        if SAVE_DEBUG_IMAGES:
            cv2.rectangle(dbg, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(dbg, NAMES[cls_id], (x0, max(0, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

    return img, lines, dbg


def main():
    ensure_dataset_dirs()
    write_data_yaml()

    base_paths = sorted(BASE_DIR.glob(BASE_GLOB))
    if not base_paths:
        raise RuntimeError(f"No background images found in {BASE_DIR} matching {BASE_GLOB}")

    symbols = load_symbol_pool()
    ratio_map = load_ratio_map(RATIO_CSV)

    # ---- split BACKGROUNDS into train/val/test (no overlap) ----
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(base_paths)

    n = len(base_paths)
    n_train = int(round(n * TRAIN_RATIO))
    n_val = int(round(n * VAL_RATIO))
    train_bgs = base_paths[:n_train]
    val_bgs = base_paths[n_train:n_train + n_val]
    test_bgs = base_paths[n_train + n_val:]

    print(f"[SPLIT] backgrounds total={n} train={len(train_bgs)} val={len(val_bgs)} test={len(test_bgs)}")
    print("[SPLIT] train examples:", [p.name for p in train_bgs[:]])
    print("[SPLIT] val examples:", [p.name for p in val_bgs[:]])
    print("[SPLIT] test examples:", [p.name for p in test_bgs[:]])

    def regions_for_base(W, H):
        if USE_FULL_IMAGE:
            return [(0, 0, W - 1, H - 1)]
        return REGIONS

    def process_split(split_name: str, bg_list: List[Path], variations: int):
        for bg_idx, bg_path in enumerate(bg_list):
            base = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
            if base is None:
                print(f"[WARN] Skip unreadable background: {bg_path}")
                continue

            H, W = base.shape[:2]
            sizes = build_scaled_size_map(symbols, ratio_map, bg_w=W, bg_h=H)
            regions = regions_for_base(W, H)

            bg_stem = bg_path.stem

            for v in range(variations):
                # deterministic seed per (split, background, variation)
                local_seed = (hash(split_name) & 0xFFFF) * 1000000 + (hash(bg_stem) & 0xFFFF) * 1000 + v
                local_rng = random.Random(local_seed)

                rows = generate_rows_no_overlap(
                    symbols=symbols,
                    sizes=sizes,
                    total_n=PLACEMENTS_PER_IMAGE,
                    rng=local_rng,
                    anchor=ANCHOR_DEFAULT,
                    regions=regions
                )

                out_stem = f"{bg_stem}__placed_{v:03d}"

                img_out = DATASET_ROOT / "images" / split_name / f"{out_stem}.png"
                lbl_out = DATASET_ROOT / "labels" / split_name / f"{out_stem}.txt"

                composed, yolo_lines, dbg = paste_and_label(base, rows, sizes)

                cv2.imwrite(str(img_out), composed)
                lbl_out.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

                if SAVE_DEBUG_IMAGES:
                    dbg_out = DATASET_ROOT / "debug" / split_name / f"{out_stem}.png"
                    cv2.imwrite(str(dbg_out), dbg)

                if SAVE_PLACEMENT_CSV:
                    csv_out = DATASET_ROOT / "placements" / split_name / f"{out_stem}.csv"
                    with open(csv_out, "w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=["symbol", "x", "y", "anchor", "rot"])
                        w.writeheader()
                        w.writerows(rows)

            print(f"[OK] {split_name}: {bg_path.name} -> {variations} images")

    process_split("train", train_bgs, VARIATIONS_TRAIN)
    process_split("val", val_bgs, VARIATIONS_VAL)
    process_split("test", test_bgs, VARIATIONS_TEST)

    print(f"\nDone. Dataset written to: {DATASET_ROOT}")
    print("Now train using data.yaml at:")
    print(DATASET_ROOT / "data.yaml")


if __name__ == "__main__":
    main()
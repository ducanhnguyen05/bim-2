#!/usr/bin/env python3
from __future__ import annotations

import csv
import shutil
import math
from pathlib import Path
from typing import Dict, Tuple, List, Set

import cv2

# ---------------- CONFIG ----------------
SRC_DIR = Path("/home/user/persistent/BIMBOM/out/report_image")
OUT_ROOT = Path("/home/user/persistent/BIMBOM/out/report_image")

OUT_DATA_DIR = OUT_ROOT / "obj_train_data"
OUT_DEBUG_DIR = OUT_ROOT / "debug"

OBJ_DATA_PATH = OUT_ROOT / "obj.data"
OBJ_NAMES_PATH = OUT_ROOT / "obj.names"
TRAIN_TXT_PATH = OUT_ROOT / "train.txt"
BACKUP_DIR = OUT_ROOT / "backup"

IMAGE_GLOB = "*__placed_*.png"
CSV_GLOB   = "*__placements_*.csv"

RATIO_CSV = Path("/home/user/persistent/BIMBOM/out/manual_crops/symbol_ratios.csv")
MIN_PX = 6

# Robustness for streaming SRC_DIR
STREAM_SAFE = True
SKIP_IF_OUTPUT_EXISTS = True  # if output image+label already exist, skip

# Mirror under OUT_ROOT/data (Darknet-style). For 40k images this is heavy,
# but this implementation mirrors incrementally (only new files).
MIRROR_DATA_DIR = False
# ----------------------------------------


def ensure_dirs() -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)


def load_ratio_table(ratio_csv: Path) -> List[dict]:
    if not ratio_csv.exists():
        raise RuntimeError(f"Ratio CSV not found: {ratio_csv}")

    with open(ratio_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"Ratio CSV is empty: {ratio_csv}")
    return rows


def build_class_maps_from_ratio_csv(
    ratio_rows: List[dict],
) -> Tuple[List[str], Dict[str, int], Dict[str, Tuple[float, float]]]:
    class_names: List[str] = []
    seen = set()
    ratio_map: Dict[str, Tuple[float, float]] = {}

    for r in ratio_rows:
        p = str(Path(r["symbol_path"]).resolve())
        rw = float(r["ratio_w"])
        rh = float(r["ratio_h"])
        ratio_map[p] = (rw, rh)

        cls_name = Path(p).stem
        if cls_name not in seen:
            seen.add(cls_name)
            class_names.append(cls_name)

    class_to_id = {name: i for i, name in enumerate(class_names)}
    return class_names, class_to_id, ratio_map


def rotated_bbox_wh(w: int, h: int, angle_deg: float) -> Tuple[int, int]:
    a = math.radians(angle_deg)
    c = abs(math.cos(a))
    s = abs(math.sin(a))
    new_w = int(round(w * c + h * s))
    new_h = int(round(w * s + h * c))
    return max(1, new_w), max(1, new_h)


def yolo_line_from_bbox(
    cls_id: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    img_w: int,
    img_h: int,
) -> Tuple[str, Tuple[int, int, int, int]]:
    # clamp
    x0c = max(0, min(img_w - 1, x0))
    y0c = max(0, min(img_h - 1, y0))
    x1c = max(0, min(img_w, x1))
    y1c = max(0, min(img_h, y1))

    bw = max(1, x1c - x0c)
    bh = max(1, y1c - y0c)
    cx = x0c + bw / 2.0
    cy = y0c + bh / 2.0

    line = f"{cls_id} {cx/img_w:.6f} {cy/img_h:.6f} {bw/img_w:.6f} {bh/img_h:.6f}"
    return line, (x0c, y0c, x1c, y1c)


def placement_to_bbox(x: int, y: int, w: int, h: int, anchor: str) -> Tuple[int, int, int, int]:
    if anchor == "center":
        x0 = int(round(x - w / 2))
        y0 = int(round(y - h / 2))
    else:
        x0, y0 = x, y
    return (x0, y0, x0 + w, y0 + h)


def safe_read_csv_rows(csv_path: Path) -> List[dict] | None:
    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if not rows:
            return None
        return rows
    except Exception:
        return None


def safe_imread(path: Path):
    try:
        return cv2.imread(str(path), cv2.IMREAD_COLOR)
    except Exception:
        return None


def ensure_metadata_files(class_names: List[str]) -> None:
    """
    Write obj.names and obj.data once (or rewrite if missing/changed).
    """
    desired_names = "\n".join(class_names) + "\n"
    need_write_names = True
    if OBJ_NAMES_PATH.exists():
        try:
            existing = OBJ_NAMES_PATH.read_text(encoding="utf-8")
            if existing == desired_names:
                need_write_names = False
        except Exception:
            need_write_names = True

    if need_write_names:
        OBJ_NAMES_PATH.write_text(desired_names, encoding="utf-8")
        print(f"[META] wrote {OBJ_NAMES_PATH}")

    desired_data = (
        f"classes = {len(class_names)}\n"
        "train = data/train.txt\n"
        "names = data/obj.names\n"
        "backup = backup/\n"
    )
    need_write_data = True
    if OBJ_DATA_PATH.exists():
        try:
            existing = OBJ_DATA_PATH.read_text(encoding="utf-8")
            if existing == desired_data:
                need_write_data = False
        except Exception:
            need_write_data = True

    if need_write_data:
        OBJ_DATA_PATH.write_text(desired_data, encoding="utf-8")
        print(f"[META] wrote {OBJ_DATA_PATH}")


def ensure_data_mirror_base() -> Tuple[Path, Path]:
    """
    Create OUT_ROOT/data and copy obj.names + (ensure train.txt exists in root).
    Returns (data_dir, data_obj_train_dir).
    """
    data_dir = OUT_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Ensure root train.txt exists
    TRAIN_TXT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not TRAIN_TXT_PATH.exists():
        TRAIN_TXT_PATH.write_text("", encoding="utf-8")

    # Copy obj.names into /data
    shutil.copy2(OBJ_NAMES_PATH, data_dir / "obj.names")

    # Ensure train.txt exists in /data; we'll mirror after appends
    if not (data_dir / "train.txt").exists():
        shutil.copy2(TRAIN_TXT_PATH, data_dir / "train.txt")

    data_obj_train = data_dir / "obj_train_data"
    data_obj_train.mkdir(parents=True, exist_ok=True)
    return data_dir, data_obj_train


def load_existing_train_set(train_txt: Path) -> Set[str]:
    """
    Load existing lines to avoid duplicates when appending.
    """
    if not train_txt.exists():
        return set()
    try:
        lines = [ln.strip() for ln in train_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return set(lines)
    except Exception:
        return set()


def append_train_line(train_txt: Path, line: str) -> None:
    """
    Append one line to train.txt.
    """
    with open(train_txt, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def process_once(
    class_to_id: Dict[str, int],
    ratio_map: Dict[str, Tuple[float, float]],
    train_seen: Set[str],
    data_dir: Path | None,
    data_obj_train: Path | None,
) -> int:
    """
    Process currently available pairs in SRC_DIR.
    Appends to train.txt incrementally.
    Returns number of newly processed images.
    """
    img_paths = sorted(SRC_DIR.glob(IMAGE_GLOB))
    csv_paths = sorted(SRC_DIR.glob(CSV_GLOB))
    csv_by_name = {p.name: p for p in csv_paths}

    processed = 0

    for img_path in img_paths:
        expected_csv_name = img_path.stem.replace("__placed_", "__placements_") + ".csv"
        csv_path = csv_by_name.get(expected_csv_name)

        if csv_path is None:
            if STREAM_SAFE:
                continue
            raise RuntimeError(f"Missing CSV for {img_path.name} (expected {expected_csv_name})")

        out_stem = img_path.stem
        out_img_name = f"{out_stem}.png"
        out_lbl_name = f"{out_stem}.txt"

        out_img_path = OUT_DATA_DIR / out_img_name
        out_lbl_path = OUT_DATA_DIR / out_lbl_name
        out_dbg_path = OUT_DEBUG_DIR / out_img_name

        if SKIP_IF_OUTPUT_EXISTS and out_img_path.exists() and out_lbl_path.exists():
            # also ensure train.txt line exists (in case of earlier crash)
            train_line = f"data/obj_train_data/{out_img_name}"
            if train_line not in train_seen:
                append_train_line(TRAIN_TXT_PATH, train_line)
                train_seen.add(train_line)
                if MIRROR_DATA_DIR and data_dir is not None:
                    shutil.copy2(TRAIN_TXT_PATH, data_dir / "train.txt")
            continue

        img = safe_imread(img_path)
        if img is None:
            if STREAM_SAFE:
                continue
            raise RuntimeError(f"Cannot read image: {img_path}")

        H, W = img.shape[:2]

        rows = safe_read_csv_rows(csv_path)
        if rows is None:
            if STREAM_SAFE:
                continue
            raise RuntimeError(f"CSV unreadable/empty: {csv_path}")

        dbg = img.copy()
        yolo_lines: List[str] = []
        bad_rows = 0

        for row in rows:
            try:
                sym_abs = str(Path(row["symbol"]).resolve())
                if sym_abs not in ratio_map:
                    raise RuntimeError(f"Missing symbol in ratio CSV: {sym_abs}")

                cls_name = Path(sym_abs).stem
                cls_id = class_to_id[cls_name]

                x = int(float(row["x"]))
                y = int(float(row["y"]))
                anchor = (row.get("anchor") or "topleft").strip().lower()
                rot = float(row.get("rot", 0.0) or 0.0)

                rw, rh = ratio_map[sym_abs]
                sw = max(MIN_PX, int(round(rw * W)))
                sh = max(MIN_PX, int(round(rh * H)))

                if abs(rot) > 1e-6:
                    bw, bh = rotated_bbox_wh(sw, sh, rot)
                else:
                    bw, bh = sw, sh

                x0, y0, x1, y1 = placement_to_bbox(x, y, bw, bh, anchor)
                line, (x0c, y0c, x1c, y1c) = yolo_line_from_bbox(cls_id, x0, y0, x1, y1, W, H)
                yolo_lines.append(line)

                cv2.rectangle(dbg, (x0c, y0c), (x1c, y1c), (0, 255, 0), 2)
                cv2.putText(
                    dbg, cls_name, (x0c, max(0, y0c - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA
                )
            except Exception:
                bad_rows += 1
                continue

        if not yolo_lines:
            # not ready or too broken
            if STREAM_SAFE:
                continue
            raise RuntimeError(f"No valid labels for {img_path.name} from {csv_path.name}")

        # Write label, copy image, debug
        out_lbl_path.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        shutil.copy2(img_path, out_img_path)
        cv2.imwrite(str(out_dbg_path), dbg)

        # Append to train.txt (only once)
        train_line = f"data/obj_train_data/{out_img_name}"
        if train_line not in train_seen:
            append_train_line(TRAIN_TXT_PATH, train_line)
            train_seen.add(train_line)

            # Mirror updated train.txt into /data
            if MIRROR_DATA_DIR and data_dir is not None:
                shutil.copy2(TRAIN_TXT_PATH, data_dir / "train.txt")

        # Mirror this image+label into /data/obj_train_data incrementally
        if MIRROR_DATA_DIR and data_obj_train is not None:
            shutil.copy2(out_img_path, data_obj_train / out_img_path.name)
            shutil.copy2(out_lbl_path, data_obj_train / out_lbl_path.name)

        processed += 1

        if processed % 50 == 0:
            print(f"[INFO] processed {processed} new images so far...")

        print(f"[OK] {img_path.name} -> {out_img_name}, labels: {len(yolo_lines)}, bad_rows: {bad_rows}")

    return processed


def main():
    ensure_dirs()

    ratio_rows = load_ratio_table(RATIO_CSV)
    class_names, class_to_id, ratio_map = build_class_maps_from_ratio_csv(ratio_rows)

    # Write obj.names and obj.data immediately
    ensure_metadata_files(class_names)

    # Prepare /data mirror base (obj.names + train.txt)
    data_dir = None
    data_obj_train = None
    if MIRROR_DATA_DIR:
        data_dir, data_obj_train = ensure_data_mirror_base()

    # Load already-added train lines to avoid duplicates
    train_seen = load_existing_train_set(TRAIN_TXT_PATH)

    processed = process_once(class_to_id, ratio_map, train_seen, data_dir, data_obj_train)

    # Ensure /data copies of obj.names are up to date
    if MIRROR_DATA_DIR and data_dir is not None:
        shutil.copy2(OBJ_NAMES_PATH, data_dir / "obj.names")
        # train.txt is already copied after each append, but do a final sync anyway
        shutil.copy2(TRAIN_TXT_PATH, data_dir / "train.txt")

    print(f"\nDone. New processed this run: {processed}")
    print(f"- OUT_ROOT: {OUT_ROOT}")
    print(f"- obj.names: {OBJ_NAMES_PATH}")
    print(f"- obj.data : {OBJ_DATA_PATH}")
    print(f"- train.txt: {TRAIN_TXT_PATH}")
    if MIRROR_DATA_DIR:
        print(f"- mirrored under: {OUT_ROOT / 'data'}")


if __name__ == "__main__":
    main()
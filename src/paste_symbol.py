#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np


def load_base(work_path: Path, init_path: Path | None):
    """
    If work_path exists: load it (append mode).
    Else: require init_path and copy it to work_path.
    """
    work_path.parent.mkdir(parents=True, exist_ok=True)

    if work_path.exists():
        img = cv2.imread(str(work_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Could not read existing work image: {work_path}")
        return img

    if init_path is None:
        raise ValueError("--work does not exist. Provide --init to create it.")

    init_img = cv2.imread(str(init_path), cv2.IMREAD_COLOR)
    if init_img is None:
        raise RuntimeError(f"Could not read init image: {init_path}")

    cv2.imwrite(str(work_path), init_img)
    return init_img


def read_symbol_as_bgra(symbol_path: Path) -> np.ndarray:
    sym = cv2.imread(str(symbol_path), cv2.IMREAD_UNCHANGED)
    if sym is None:
        raise RuntimeError(f"Could not read symbol: {symbol_path}")

    # Ensure BGRA
    if sym.ndim == 2:
        sym = cv2.cvtColor(sym, cv2.COLOR_GRAY2BGRA)
    elif sym.shape[2] == 3:
        # Build alpha: non-white becomes opaque (simple heuristic)
        bgra = cv2.cvtColor(sym, cv2.COLOR_BGR2BGRA)
        gray = cv2.cvtColor(sym, cv2.COLOR_BGR2GRAY)
        alpha = np.where(gray < 250, 255, 0).astype(np.uint8)
        bgra[:, :, 3] = alpha
        sym = bgra
    elif sym.shape[2] != 4:
        raise RuntimeError("Unsupported symbol image channels.")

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
        # completely outside
        return out

    sx0 = x0 - x
    sy0 = y0 - y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    roi = out[y0:y1, x0:x1].astype(np.float32)
    sym = sym_bgra[sy0:sy1, sx0:sx1].astype(np.float32)

    sym_rgb = sym[:, :, :3]
    alpha = sym[:, :, 3:4] / 255.0

    blended = roi * (1.0 - alpha) + sym_rgb * alpha
    out[y0:y1, x0:x1] = blended.astype(np.uint8)
    return out


def paste_one(base_bgr: np.ndarray, symbol_path: Path, x: int, y: int, anchor: str) -> np.ndarray:
    sym = read_symbol_as_bgra(symbol_path)
    sh, sw = sym.shape[:2]

    if anchor == "center":
        x = int(round(x - sw / 2))
        y = int(round(y - sh / 2))
    elif anchor != "topleft":
        raise ValueError("anchor must be 'topleft' or 'center'")

    return alpha_blend(base_bgr, sym, x, y)


def save_copy(work_path: Path, img_bgr: np.ndarray):
    """
    Save a versioned copy next to work_path:
      work.png -> work_v0001.png, work_v0002.png, ...
    """
    stem = work_path.stem
    ext = work_path.suffix
    parent = work_path.parent

    n = 1
    while True:
        candidate = parent / f"{stem}_v{n:04d}{ext}"
        if not candidate.exists():
            cv2.imwrite(str(candidate), img_bgr)
            return candidate
        n += 1


def run_csv(base_bgr: np.ndarray, csv_path: Path, default_anchor: str):
    """
    CSV columns supported:
      symbol,x,y[,anchor]
    """
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"symbol", "x", "y"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"CSV must contain columns: {required} (optional: anchor). Got: {reader.fieldnames}")

        img = base_bgr
        for i, row in enumerate(reader, start=1):
            symbol = Path(row["symbol"])
            x = int(float(row["x"]))
            y = int(float(row["y"]))
            anchor = (row.get("anchor") or default_anchor).strip().lower()
            img = paste_one(img, symbol, x, y, anchor)
        return img


def main():
    ap = argparse.ArgumentParser()

    # Work / init
    ap.add_argument("--work", required=True, help="Working image path to append to (read + write).")
    ap.add_argument("--init", default=None, help="Initial base image used to create --work if it doesn't exist.")

    # Manual single placement
    ap.add_argument("--symbol", default=None, help="Symbol PNG path (manual mode).")
    ap.add_argument("--x", type=int, default=None, help="X pixel coordinate (manual mode).")
    ap.add_argument("--y", type=int, default=None, help="Y pixel coordinate (manual mode).")
    ap.add_argument("--anchor", choices=["topleft", "center"], default="topleft",
                    help="Interpretation of (x,y) in manual mode and as default for CSV rows.")

    # Batch
    ap.add_argument("--csv", default=None, help="CSV file to batch paste. Columns: symbol,x,y[,anchor]")

    # Saving behavior
    ap.add_argument("--save-copy", action="store_true",
                    help="Also save a versioned copy each run (work_v0001.png, ...).")

    args = ap.parse_args()

    work_path = Path(args.work)
    init_path = Path(args.init) if args.init else None

    # Load existing work image or create it from init
    base = load_base(work_path, init_path)

    # Choose mode
    if args.csv:
        img = run_csv(base, Path(args.csv), args.anchor)
    else:
        # Manual requires symbol,x,y
        if not args.symbol or args.x is None or args.y is None:
            raise ValueError("Manual mode requires --symbol --x --y (or use --csv).")
        img = paste_one(base, Path(args.symbol), args.x, args.y, args.anchor)

    # Save back to work (append behavior)
    cv2.imwrite(str(work_path), img)
    print(f"[OK] Updated work image: {work_path}")

    # Optional versioned snapshot
    if args.save_copy:
        snap = save_copy(work_path, img)
        print(f"[OK] Saved snapshot: {snap}")


if __name__ == "__main__":
    main()

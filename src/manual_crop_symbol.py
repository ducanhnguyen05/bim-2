#!/usr/bin/env python3
import argparse
from pathlib import Path
import cv2
import numpy as np


def crop_with_alpha(page_bgr, mask, x0, y0, x1, y1, pad=0):
    H, W = mask.shape[:2]
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(W, x1 + pad); y1 = min(H, y1 + pad)

    crop_bgr = page_bgr[y0:y1, x0:x1].copy()
    crop_m = mask[y0:y1, x0:x1].copy()

    # BGRA with alpha from mask
    crop_bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    crop_bgra[:, :, 3] = np.where(crop_m > 0, 255, 0).astype(np.uint8)
    return crop_bgra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", required=True, help="Symbols-only page image (red/orange on white) OR original page.")
    ap.add_argument("--mask", required=False, help="Mask image (0/255). If provided, we output transparent PNG.")
    ap.add_argument("--x0", type=int, required=True)
    ap.add_argument("--y0", type=int, required=True)
    ap.add_argument("--x1", type=int, required=True)
    ap.add_argument("--y1", type=int, required=True)
    ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--out", required=True, help="Output PNG path.")
    args = ap.parse_args()

    page = cv2.imread(args.page, cv2.IMREAD_COLOR)
    if page is None:
        raise RuntimeError(f"Cannot read page: {args.page}")

    if args.mask:
        mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Cannot read mask: {args.mask}")
        out_img = crop_with_alpha(page, mask, args.x0, args.y0, args.x1, args.y1, pad=args.pad)
        cv2.imwrite(args.out, out_img)
    else:
        # No mask: just crop BGR
        H, W = page.shape[:2]
        x0 = max(0, args.x0 - args.pad); y0 = max(0, args.y0 - args.pad)
        x1 = min(W, args.x1 + args.pad); y1 = min(H, args.y1 + args.pad)
        crop = page[y0:y1, x0:x1].copy()
        cv2.imwrite(args.out, crop)

    print(f"[OK] Saved manual crop: {args.out}")


if __name__ == "__main__":
    main()

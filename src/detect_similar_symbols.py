# detect_similar_symbols.py
import os
import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Tuple

import cv2
import numpy as np


# ---------------- CONFIG ----------------
INPUT_IMG = "out/debug/device_color_filter/page_001_red_orange_on_white.png"
OUT_DIR = "out/debug/device_symbol_clusters"

# White/background detection:
WHITE_THR = 245          # pixels brighter than this (on all channels) are treated as background
NONWHITE_DIST_THR = 20   # or distance from white > this

# Morphology (tune if symbols break apart or merge too much)
DILATE_K = 3
DILATE_ITERS = 1
CLOSE_K = 3
CLOSE_ITERS = 1

# Connected component filtering (tune!)
MIN_AREA = 20
MAX_AREA = 15000
MIN_W, MIN_H = 4, 4

# Text-like rejection (tune!)
MAX_ASPECT = 7.0        # very long components are likely text / leaders
MIN_EXTENT = 0.05       # extent = area/(w*h). very tiny extent often noise
MAX_EXTENT = 0.90       # very filled rectangles may be artifacts

# Clustering threshold (lower => more clusters, higher => fewer)
CLUSTER_DIST_THR = 1.15

# Debug draw
BOX_THICKNESS = 2
FONT_SCALE = 0.55
# --------------------------------------


@dataclass
class Cand:
    x: int
    y: int
    w: int
    h: int
    area: int
    hu: np.ndarray
    desc: np.ndarray


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def nonwhite_mask(bgr: np.ndarray) -> np.ndarray:
    """
    Binary mask of non-white pixels from a "red/orange on white" image.
    255 = foreground (symbols), 0 = background
    """
    # method 1: all channels bright => white
    white = (bgr[:, :, 0] >= WHITE_THR) & (bgr[:, :, 1] >= WHITE_THR) & (bgr[:, :, 2] >= WHITE_THR)

    # method 2: distance from pure white
    diff = bgr.astype(np.int16) - 255
    dist = np.sqrt((diff * diff).sum(axis=2))
    near_white = dist <= NONWHITE_DIST_THR

    bg = white | near_white
    mask = (~bg).astype(np.uint8) * 255
    return mask


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """
    Connect small gaps and smooth noise.
    """
    m = mask.copy()

    # close (fill small gaps)
    if CLOSE_K > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_K, CLOSE_K))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=CLOSE_ITERS)

    # dilate (connect broken symbol strokes a bit)
    if DILATE_K > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DILATE_K, DILATE_K))
        m = cv2.dilate(m, k, iterations=DILATE_ITERS)

    return m


def hu_moments_for_component(comp_mask: np.ndarray) -> np.ndarray:
    """
    Compute log-scaled Hu moments (7,) from a binary mask.
    """
    m = cv2.moments(comp_mask, binaryImage=True)
    hu = cv2.HuMoments(m).flatten()

    # log transform for stability
    eps = 1e-30
    hu = -np.sign(hu) * np.log10(np.abs(hu) + eps)
    return hu.astype(np.float32)


def extract_candidates(mask: np.ndarray) -> List[Cand]:
    """
    Connected components on binary mask. Returns filtered candidates with descriptors.
    """
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    cands: List[Cand] = []
    for i in range(1, num):  # skip 0 background
        x, y, w, h, area = stats[i].tolist()

        if area < MIN_AREA or area > MAX_AREA:
            continue
        if w < MIN_W or h < MIN_H:
            continue

        ar = w / float(h)
        extent = area / float(w * h + 1e-9)

        # reject very text-like or weird blobs
        if ar > MAX_ASPECT or (1.0 / ar) > MAX_ASPECT:
            continue
        if extent < MIN_EXTENT or extent > MAX_EXTENT:
            continue

        comp = (labels[y:y+h, x:x+w] == i).astype(np.uint8) * 255
        hu = hu_moments_for_component(comp)

        # descriptor: Hu (7) + geometry (3)
        desc = np.concatenate([
            hu,
            np.array([
                np.log1p(area),
                np.log1p(w),
                np.log1p(h),
            ], dtype=np.float32)
        ])

        cands.append(Cand(x=x, y=y, w=w, h=h, area=area, hu=hu, desc=desc))

    return cands


def normalize_desc(descs: np.ndarray) -> np.ndarray:
    """
    z-score normalization across candidates.
    """
    mu = descs.mean(axis=0, keepdims=True)
    sd = descs.std(axis=0, keepdims=True) + 1e-6
    return (descs - mu) / sd


def greedy_cluster(descs_norm: np.ndarray, dist_thr: float) -> Tuple[List[int], List[np.ndarray]]:
    """
    Simple clustering without sklearn:
    - iterate candidates
    - assign to first cluster whose centroid is within dist_thr
    - else create new cluster
    Returns (assignments, centroids)
    """
    assigns: List[int] = [-1] * len(descs_norm)
    centroids: List[np.ndarray] = []
    counts: List[int] = []

    for i, d in enumerate(descs_norm):
        best_k = -1
        best_dist = 1e9

        for k, c in enumerate(centroids):
            dist = float(np.linalg.norm(d - c))
            if dist < best_dist:
                best_dist = dist
                best_k = k

        if best_k != -1 and best_dist <= dist_thr:
            assigns[i] = best_k
            # update centroid (online mean)
            counts[best_k] += 1
            lr = 1.0 / counts[best_k]
            centroids[best_k] = (1 - lr) * centroids[best_k] + lr * d
        else:
            assigns[i] = len(centroids)
            centroids.append(d.copy())
            counts.append(1)

    return assigns, centroids


def color_for_id(k: int) -> Tuple[int, int, int]:
    # deterministic pseudo-random bright-ish color
    rng = np.random.default_rng(seed=12345 + k * 999)
    c = rng.integers(low=40, high=255, size=3).tolist()
    return int(c[0]), int(c[1]), int(c[2])


def main():
    ensure_dir(OUT_DIR)
    out_json = os.path.join(OUT_DIR, "clusters.json")
    out_dbg = os.path.join(OUT_DIR, "clusters_debug.png")
    out_mask = os.path.join(OUT_DIR, "mask.png")

    bgr = cv2.imread(INPUT_IMG)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {INPUT_IMG}")

    # 1) mask + cleanup
    mask = nonwhite_mask(bgr)
    mask = clean_mask(mask)
    cv2.imwrite(out_mask, mask)

    # 2) candidates
    cands = extract_candidates(mask)
    if len(cands) == 0:
        print("No candidates found. Try lowering MIN_AREA / relaxing filters or morphology.")
        # still write empty outputs
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"clusters": [], "total_candidates": 0}, f, ensure_ascii=False, indent=2)
        cv2.imwrite(out_dbg, bgr)
        print(f"Wrote: {out_json}")
        print(f"Wrote: {out_dbg}")
        return

    descs = np.stack([c.desc for c in cands], axis=0)
    descs_norm = normalize_desc(descs)

    # 3) cluster
    assigns, _ = greedy_cluster(descs_norm, CLUSTER_DIST_THR)

    # 4) summarize clusters
    clusters: Dict[int, List[int]] = {}
    for idx, k in enumerate(assigns):
        clusters.setdefault(k, []).append(idx)

    # sort clusters by size desc
    cluster_items = sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True)

    # 5) write json
    out = {
        "input_image": INPUT_IMG,
        "total_candidates": len(cands),
        "cluster_dist_threshold": CLUSTER_DIST_THR,
        "num_clusters": len(cluster_items),
        "clusters": []
    }

    for k, members in cluster_items:
        out["clusters"].append({
            "cluster_id": int(k),
            "count": int(len(members)),
            "members": [
                {
                    "x1": int(cands[i].x),
                    "y1": int(cands[i].y),
                    "x2": int(cands[i].x + cands[i].w),
                    "y2": int(cands[i].y + cands[i].h),
                    "area": int(cands[i].area),
                }
                for i in members
            ]
        })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 6) debug draw
    dbg = bgr.copy()
    for k, members in cluster_items:
        col = color_for_id(k)
        for i in members:
            c = cands[i]
            x1, y1, x2, y2 = c.x, c.y, c.x + c.w, c.y + c.h
            cv2.rectangle(dbg, (x1, y1), (x2, y2), col, BOX_THICKNESS)

        # label one representative
        rep = cands[members[0]]
        label = f"id={k} n={len(members)}"
        cv2.putText(
            dbg, label,
            (rep.x, max(0, rep.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            col,
            2,
            cv2.LINE_AA
        )

    cv2.imwrite(out_dbg, dbg)

    # 7) print counts
    print(f"Input: {INPUT_IMG}")
    print(f"Candidates kept: {len(cands)}")
    print(f"Clusters: {len(cluster_items)}")
    print("Top clusters by count:")
    for k, members in cluster_items[:12]:
        print(f"  cluster {k:>3}: {len(members)}")

    print(f"\nWrote MASK : {out_mask}")
    print(f"Wrote JSON : {out_json}")
    print(f"Wrote DEBUG: {out_dbg}")


if __name__ == "__main__":
    main()

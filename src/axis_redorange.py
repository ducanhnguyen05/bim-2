import os
from pathlib import Path
import cv2
import numpy as np

IN_PATH = "/home/user/persistent/BIMBOM/out/debug/device_color_filter2/page_000_red_orange_on_white.png"
OUT_PATH = "/home/user/persistent/BIMBOM/out/debug/device_color_filter2/page_000_red_orange_on_white_with_axis.png"

def draw_axis_grid(img_bgr, step=200, axis_len=1200, margin=30, tick=10):
    """
    Grid shows absolute page pixel coordinates.
    Origin (0,0) is top-left of the image.
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # Grid
    grid_color = (220, 220, 220)
    label_color = (120, 120, 120)

    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h - 1), grid_color, 1)
        cv2.putText(out, f"x={x}", (x + 3, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1, cv2.LINE_AA)

    for y in range(0, h, step):
        cv2.line(out, (0, y), (w - 1, y), grid_color, 1)
        yy = y - 6 if y > 18 else y + 18
        cv2.putText(out, f"y={y}", (3, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_color, 1, cv2.LINE_AA)

    # Axes (for visual reference)
    ox, oy = margin, margin
    x_end = min(w - 1, ox + axis_len)
    y_end = min(h - 1, oy + axis_len)

    axis_color = (0, 0, 0)
    cv2.arrowedLine(out, (ox, oy), (x_end, oy), axis_color, 2, tipLength=0.02)
    cv2.arrowedLine(out, (ox, oy), (ox, y_end), axis_color, 2, tipLength=0.02)

    # Tick marks on axes (relative to axis origin)
    for x in range(ox, x_end + 1, step):
        cv2.line(out, (x, oy - tick), (x, oy + tick), axis_color, 1)
        cv2.putText(out, str(x - ox), (x - 12, oy - tick - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, axis_color, 1, cv2.LINE_AA)

    for y in range(oy, y_end + 1, step):
        cv2.line(out, (ox - tick, y), (ox + tick, y), axis_color, 1)
        cv2.putText(out, str(y - oy), (ox + tick + 6, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, axis_color, 1, cv2.LINE_AA)

    cv2.circle(out, (ox, oy), 5, (0, 0, 255), -1)
    cv2.putText(out, "origin", (ox + 10, oy + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    return out


def main():
    img = cv2.imread(IN_PATH, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read: {IN_PATH}")

    annotated = draw_axis_grid(img, step=200, axis_len=1200)

    Path(os.path.dirname(OUT_PATH)).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(OUT_PATH, annotated)
    print(f"[OK] Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()

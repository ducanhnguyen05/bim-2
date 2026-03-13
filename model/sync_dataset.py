#!/usr/bin/env python3
import time
import shutil
import hashlib
from pathlib import Path

SOURCE_DIR = Path("/home/user/persistent/BIMBOM/symbols_dataset3/obj_train_data")
OUTPUT_DIR = Path("/home/user/persistent/BIMBOM/yolov8_dataset3")

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

CLASS_NAMES = [
    "antenna","junction_box","lamp_point","lamp_point2","light_diamond","light_dot",
    "smoke_alarm","socket","switch_diamond","switch_double","switch","T","transformer"
]

SLEEP_SEC = 5
STOP_AFTER_IDLE_ROUNDS = 0  # 0 = never stop


# -------------------------------------------------------------

def ensure_dirs(base: Path):
    for split in ["train", "val", "test"]:
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        (base / "labels" / split).mkdir(parents=True, exist_ok=True)


def split_for_filename(name: str) -> str:
    h = hashlib.md5(name.encode("utf-8")).hexdigest()
    r = int(h[:8], 16) / 0xFFFFFFFF

    if r < TRAIN_RATIO:
        return "train"
    elif r < TRAIN_RATIO + VAL_RATIO:
        return "val"
    else:
        return "test"


def write_data_yaml(out_dir: Path):
    yaml = (
        f"path: {out_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    (out_dir / "data.yaml").write_text(yaml, encoding="utf-8")


def sync_once() -> dict:
    """
    Scan source directory once.
    Returns statistics dictionary.
    """
    pngs = sorted(SOURCE_DIR.glob("*.png"))

    copied = 0
    skipped = 0
    not_ready = 0

    total_source = len(pngs)
    split_counts = {"train": 0, "val": 0, "test": 0}

    for img_path in pngs:
        lbl_path = img_path.with_suffix(".txt")

        if not lbl_path.exists():
            not_ready += 1
            continue

        split = split_for_filename(img_path.name)
        split_counts[split] += 1

        dst_img = OUTPUT_DIR / "images" / split / img_path.name
        dst_lbl = OUTPUT_DIR / "labels" / split / lbl_path.name

        if dst_img.exists() and dst_lbl.exists():
            skipped += 1
            continue

        shutil.copy2(img_path, dst_img)
        shutil.copy2(lbl_path, dst_lbl)
        copied += 1

    # Actual copied counts in output
    actual_train = len(list((OUTPUT_DIR / "images/train").glob("*.png")))
    actual_val = len(list((OUTPUT_DIR / "images/val").glob("*.png")))
    actual_test = len(list((OUTPUT_DIR / "images/test").glob("*.png")))

    return {
        "copied": copied,
        "skipped": skipped,
        "not_ready": not_ready,
        "total_source": total_source,
        "train_expected": split_counts["train"],
        "val_expected": split_counts["val"],
        "test_expected": split_counts["test"],
        "train_actual": actual_train,
        "val_actual": actual_val,
        "test_actual": actual_test,
    }


# -------------------------------------------------------------

def main():
    if not SOURCE_DIR.exists():
        raise SystemExit(f"Source directory not found: {SOURCE_DIR}")

    ensure_dirs(OUTPUT_DIR)
    write_data_yaml(OUTPUT_DIR)

    idle_rounds = 0
    total_copied = 0

    print(f"[WATCH] syncing from {SOURCE_DIR} -> {OUTPUT_DIR}")
    print(f"[WATCH] scan every {SLEEP_SEC}s (Ctrl+C to stop)")

    while True:
        stats = sync_once()

        copied = stats["copied"]
        skipped = stats["skipped"]
        not_ready = stats["not_ready"]
        total_source = stats["total_source"]

        train_expected = stats["train_expected"]
        val_expected = stats["val_expected"]
        test_expected = stats["test_expected"]

        train_actual = stats["train_actual"]
        val_actual = stats["val_actual"]
        test_actual = stats["test_actual"]

        total_copied += copied

        if copied == 0:
            idle_rounds += 1
        else:
            idle_rounds = 0

        print("=" * 65)
        print("[DATASET STATUS]")
        print(f"Total source images           : {total_source}")
        print(f"Not ready (missing labels)    : {not_ready}")
        print("")
        print("Expected split from source:")
        print(f"  Train: {train_expected}")
        print(f"  Val  : {val_expected}")
        print(f"  Test : {test_expected}")
        print("")
        print("Actual copied in YOLOv8 folder:")
        print(f"  Train: {train_actual}")
        print(f"  Val  : {val_actual}")
        print(f"  Test : {test_actual}")
        print("")
        print(f"Copied this round             : {copied}")
        print(f"Already synced (skipped)      : {skipped}")
        print(f"Total copied since start      : {total_copied}")
        print(f"Idle rounds                   : {idle_rounds}")
        print("=" * 65)

        if STOP_AFTER_IDLE_ROUNDS and idle_rounds >= STOP_AFTER_IDLE_ROUNDS:
            print("[STOP] No new files for a while. Exiting.")
            break

        time.sleep(SLEEP_SEC)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Resize images in place so the longest side is at most --max-size pixels,
save every image as JPEG and remove the original if the format changed.

Usage examples
--------------
# Process correct-labels/train/images with the defaults (1280 px, quality 90)
python Auxiliar/Datasets/resize_dataset.py

# Process correct-labels/test/images
python Auxiliar/Datasets/resize_dataset.py --split test

# Process the frames of Dataset/unlabeled/video 19/images/
python Auxiliar/Datasets/resize_dataset.py --video-no-label 19

# Process any directory (overrides --video-no-label and --split)
python Auxiliar/Datasets/resize_dataset.py --path "Dataset/unlabeled/video 5/images"

# Smaller images, stronger JPEG compression
python Auxiliar/Datasets/resize_dataset.py --max-size 640 --quality 85

Notes
-----
Modes, by priority: --path <dir>, then --video-no-label N
(Dataset/unlabeled/video N/images/), else
Dataset/labeled/correct-labels/<split>/images/ (--split, default train).
Images already within --max-size are still re-encoded as JPEG (lossy), and a
.png becomes a .jpg with the same stem.
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))

import project_paths as paths  # noqa: E402

UNLABELED_DIR = paths.UNLABELED_DIR


def resize_images(src_path: Path, max_size: int, quality: int):
    """Downscale the images of `src_path` to `max_size` and rewrite them as JPEG."""
    if not src_path.exists():
        print(f"Error: Directory not found: {src_path}")
        sys.exit(1)

    all_imgs = sorted([
        f for f in src_path.iterdir()
        if f.suffix.lower() in (".jpg", ".jpeg", ".png")
    ])
    total_imgs = len(all_imgs)

    if total_imgs == 0:
        print(f"No images found in: {src_path}")
        return

    print(f"Resize dataset: {src_path}")
    print(f"Total images: {total_imgs} | Max size: {max_size}px | JPEG quality: {quality}")
    print()

    resized_count = 0
    skipped_count = 0

    for i, img_path in enumerate(all_imgs, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [{i}/{total_imgs}] Warning: can't read {img_path.name}")
            skipped_count += 1
            continue

        h, w = img.shape[:2]
        scale = max_size / max(h, w)

        if scale < 1.0:
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"  [{i}/{total_imgs}] {img_path.name}: {w}x{h} → {new_w}x{new_h}")
            resized_count += 1
        elif i % 500 == 0:
            print(f"  [{i}/{total_imgs}] Processing...")

        dst_path = src_path / f"{img_path.stem}.jpg"
        cv2.imwrite(str(dst_path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])

        # Remove original if format changed (e.g. .png → .jpg)
        if img_path != dst_path:
            img_path.unlink(missing_ok=False)

    print(f"\nDone. Resized: {resized_count} | Already OK: {total_imgs - resized_count - skipped_count} | Skipped: {skipped_count}")


def main():
    """Pick the images directory from the CLI and resize it."""
    parser = argparse.ArgumentParser(description="Resize dataset images.")
    parser.add_argument(
        "--video-no-label",
        type=int,
        default=None,
        help="Video number to process from Dataset/unlabeled/video N/images/",
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="Custom path to an images directory. Overrides other modes.",
    )
    parser.add_argument(
        "--split",
        choices=paths.SPLITS,
        default="train",
        help="Which correct-labels split to process by default (default: train).",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=1280,
        help="Max dimension in pixels (default: 1280).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=90,
        help="JPEG quality 1-100 (default: 90).",
    )

    args = parser.parse_args()

    if args.path:
        src_path = Path(args.path).resolve()
    elif args.video_no_label is not None:
        src_path = UNLABELED_DIR / f"video {args.video_no_label}" / "images"
    else:
        src_path = paths.correct_labels_dir(args.split) / "images"

    resize_images(src_path, args.max_size, args.quality)


if __name__ == "__main__":
    main()
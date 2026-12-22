#!/usr/bin/env python3
"""
Extract frames from a video when a significant visual change is detected
(differencing each frame against the previous one), plus one forced frame
every --frame-rate frames without a save.

Usage examples
--------------
# Extract the frames of Videos/video 19/ with the default thresholds
python Auxiliar/Datasets/frames_split.py --video 19

# Make the change detection more sensitive
python Auxiliar/Datasets/frames_split.py --video 5 --pixel-threshold 25 --area-threshold 0.15

# Force a frame at least every 30 frames and name the files custom_prefix_NNNN.png
python Auxiliar/Datasets/frames_split.py --video 12 --frame-rate 30 --base-name custom_prefix

Notes
-----
The video is loaded from Videos/video N/ (asks which one if the folder holds
several) and the frames are saved as uncompressed PNG to
Dataset/unlabeled/video N/images/<base name>_<NNNN>.png. The base name
defaults to the video file name without extension. The first frame is always
saved. --frame-rate defaults to 60.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))

from project_paths import UNLABELED_DIR, VIDEOS_DIR  # noqa: E402


def find_video_file(video_dir: Path) -> Path | None:
    """Finds the video file in a directory (asks which one if there are several)."""
    video_extensions = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm"}
    candidates = [
        f for f in video_dir.iterdir()
        if f.is_file() and f.suffix.lower() in video_extensions
    ]
    if not candidates:
        return None
    if len(candidates) > 1:
        print(f"  Multiple videos found in {video_dir.name}/:")
        for i, c in enumerate(candidates):
            print(f"    [{i}] {c.name}")
        choice = input(f"  Choose [0-{len(candidates)-1}]: ").strip()
        try:
            return candidates[int(choice)]
        except (ValueError, IndexError):
            print("  Invalid choice.")
            return None
    return candidates[0]


def extract_dynamic_frames(
    video_path: Path,
    output_dir: Path,
    base_name: str,
    pixel_threshold: int = 30,
    area_threshold: float = 0.20,
    frame_rate: int = 240,
):
    """Save the first frame and every frame where more than `area_threshold` of
    the pixels changed by more than `pixel_threshold` from the previous frame,
    or `frame_rate` frames passed since the last save."""
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Error: Could not open video:\n  {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"  Video loaded: {video_path.name}")
    print(f"  Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"  FPS: {fps:.1f} | Total frames: {total_frames} | Duration: {duration:.1f}s")
    print(f"  Output: {output_dir}")
    print(f"  Settings: pixel_threshold={pixel_threshold}, area_threshold={area_threshold}, frame_rate={frame_rate}")
    print()

    frames_since_last_save = 0
    save_frames = 0
    prev_gray = None
    frame_idx = 0

    png_parameters = [int(cv2.IMWRITE_PNG_COMPRESSION), 0]

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        frame_idx += 1
        current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is None:
            name_file = output_dir / f"{base_name}_{save_frames:04d}.png"
            success = cv2.imwrite(str(name_file), frame, png_parameters)
            if not success:
                print(f"  Error saving: {name_file}")

            prev_gray = current_gray
            save_frames += 1
            frames_since_last_save = 0
            continue

        frames_since_last_save += 1

        diff = cv2.absdiff(prev_gray, current_gray)
        _, thresh = cv2.threshold(diff, pixel_threshold, 255, cv2.THRESH_BINARY)
        ratio_change = np.count_nonzero(thresh) / thresh.size

        if ratio_change > area_threshold or frames_since_last_save >= frame_rate:
            name_file = output_dir / f"{base_name}_{save_frames:04d}.png"
            success = cv2.imwrite(str(name_file), frame, png_parameters)
            if not success:
                print(f"  Error saving: {name_file}")

            save_frames += 1
            frames_since_last_save = 0

        prev_gray = current_gray

        # Progress every 1000 frames
        if frame_idx % 1000 == 0:
            pct = frame_idx / total_frames * 100 if total_frames > 0 else 0
            print(f"  [{pct:5.1f}%] Frame {frame_idx}/{total_frames} — {save_frames} extracted so far")

    cap.release()
    print(f"\n  Done. Extracted {save_frames} frames from {frame_idx} total.")


def main():
    """Parse the CLI, find the video of Videos/video N and extract its frames."""
    parser = argparse.ArgumentParser(
        description="Extract dynamic frames from a video in Videos/video N/."
    )
    parser.add_argument(
        "--video",
        type=int,
        required=True,
        help="Video number (e.g. 19 for Videos/video 19/)",
    )
    parser.add_argument(
        "--base-name",
        type=str,
        default=None,
        help="Prefix for output filenames. Default: video filename without extension.",
    )
    parser.add_argument(
        "--pixel-threshold",
        type=int,
        default=30,
        help="Pixel intensity difference to count as changed (0-255). Default: 30.",
    )
    parser.add_argument(
        "--area-threshold",
        type=float,
        default=0.20,
        help="Fraction of pixels that must change to trigger extraction (0.0-1.0). Default: 0.20.",
    )
    parser.add_argument(
        "--frame-rate",
        type=int,
        default=60,
        help="Max frames between forced saves even without change. Default: 60.",
    )

    args = parser.parse_args()

    video_dir = VIDEOS_DIR / f"video {args.video}"
    if not video_dir.exists():
        print(f"Error: {video_dir} does not exist.")
        print(f"Available folders:")
        if VIDEOS_DIR.exists():
            for d in sorted(VIDEOS_DIR.iterdir()):
                if d.is_dir() and d.name.startswith("video "):
                    print(f"  {d.name}")
        sys.exit(1)

    print(f"Looking for video in: {video_dir}")
    video_file = find_video_file(video_dir)
    if video_file is None:
        print(f"Error: No video file found in {video_dir}")
        sys.exit(1)

    base_name = args.base_name if args.base_name else video_file.stem
    output_dir = UNLABELED_DIR / f"video {args.video}" / "images"

    print(f"\n{'='*60}")
    print(f"  FRAME EXTRACTION — video {args.video}")
    print(f"{'='*60}")

    extract_dynamic_frames(
        video_path=video_file,
        output_dir=output_dir,
        base_name=base_name,
        pixel_threshold=args.pixel_threshold,
        area_threshold=args.area_threshold,
        frame_rate=args.frame_rate,
    )


if __name__ == "__main__":
    main()
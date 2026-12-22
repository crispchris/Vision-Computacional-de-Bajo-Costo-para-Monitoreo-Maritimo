#!/usr/bin/env python3
"""
Audit the image/label pairs of each source folder in uncorrect-labels/<split>:
report images without a label, labels without an image and image stems that
appear with more than one extension. Read-only.

Usage examples
--------------
# Check every video and public folder of the train split
python Auxiliar/Datasets/mismatch_UL.py

# Only check one video folder ('video 5')
python Auxiliar/Datasets/mismatch_UL.py --video 5

# Only check the public (dsP) folders; --prefix dsY for the video ones
python Auxiliar/Datasets/mismatch_UL.py --prefix dsP

# Check the test sources ('source N')
python Auxiliar/Datasets/mismatch_UL.py --split test

Notes
-----
--video and --prefix only apply to the train split; with --video, --prefix is
ignored. Only folders named 'video N', 'public N' (train) or 'source N'
(test) are checked.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))

from dataset_names import IMAGE_SUFFIXES, source_folder_number  # noqa: E402
from project_paths import SPLITS, uncorrect_labels_dir  # noqa: E402


def audit_folder(folder: Path) -> tuple[list[str], list[str], list[str]]:
    """
    Returns (images_without_label, labels_without_image, duplicate_image_stems).
    """
    imgs_dir = folder / "images"
    lbls_dir = folder / "labels"

    img_stems: dict[str, list[str]] = {}  # stem → list of full filenames
    lbl_stems: set[str] = set()

    if imgs_dir.exists():
        for f in imgs_dir.iterdir():
            if f.suffix.lower() in IMAGE_SUFFIXES:
                img_stems.setdefault(f.stem, []).append(f.name)

    if lbls_dir.exists():
        lbl_stems = {f.stem for f in lbls_dir.iterdir() if f.suffix.lower() == ".txt"}

    img_stem_set = set(img_stems.keys())
    imgs_only = sorted(img_stem_set - lbl_stems)
    lbls_only = sorted(lbl_stems - img_stem_set)

    # Detect duplicate stems (same name, different extension)
    duplicates = sorted([stem for stem, files in img_stems.items() if len(files) > 1])

    return imgs_only, lbls_only, duplicates


def main():
    """Select the folders from the CLI, audit each one and print a summary."""
    parser = argparse.ArgumentParser(description="Audit image/label pairs in uncorrect-labels.")
    parser.add_argument("--split", choices=SPLITS, default="train",
                        help="Which split of uncorrect-labels (default: train).")
    parser.add_argument("--video", type=int, default=None, help="Only check this video number.")
    parser.add_argument("--prefix", type=str, choices=["dsY", "dsP", "both"], default="both",
                        help="Only check video (dsY) or public (dsP) folders (train split).")
    args = parser.parse_args()

    uncorrect_dir = uncorrect_labels_dir(args.split)
    if not uncorrect_dir.exists():
        print(f"Error: {uncorrect_dir} not found.")
        sys.exit(1)

    all_folders = [d for d in uncorrect_dir.iterdir() if d.is_dir()]

    if args.split == "test":
        # Every test source is a 'source N' folder (dsT)
        all_folders = sorted([d for d in all_folders if d.name.startswith("source ")],
                             key=source_folder_number)
    elif args.video is not None:
        all_folders = [d for d in all_folders if d.name == f"video {args.video}"]
        if not all_folders:
            print(f"Error: video {args.video} not found in uncorrect-labels.")
            sys.exit(1)
    else:
        video_folders = sorted(
            [d for d in all_folders if d.name.startswith("video ")],
            key=source_folder_number,
        )
        public_folders = sorted(
            [d for d in all_folders if d.name.startswith("public ")],
            key=source_folder_number,
        )

        if args.prefix == "dsY":
            all_folders = video_folders
        elif args.prefix == "dsP":
            all_folders = public_folders
        else:
            all_folders = video_folders + public_folders

    total_img_orphans = 0
    total_lbl_orphans = 0
    total_duplicates = 0
    clean_folders = 0

    print(f"\n{'='*70}")
    print(f"  AUDIT: image/label pair mismatches in uncorrect-labels/{args.split}")
    print(f"{'='*70}")

    for folder in all_folders:
        imgs_only, lbls_only, duplicates = audit_folder(folder)

        if not imgs_only and not lbls_only and not duplicates:
            clean_folders += 1
            continue

        print(f"\n  {folder.name}:")

        if duplicates:
            imgs_dir = folder / "images"
            print(f"    DUPLICATE stems ({len(duplicates)}) — same name, different extension:")
            for stem in duplicates:
                # Find the actual files
                files = [f.name for f in imgs_dir.iterdir() if f.stem == stem and f.suffix.lower() in IMAGE_SUFFIXES]
                print(f"      {stem}: {files}")
            total_duplicates += len(duplicates)

        if imgs_only:
            print(f"    Images WITHOUT label ({len(imgs_only)}):")
            for stem in imgs_only:
                print(f"      {stem}")
            total_img_orphans += len(imgs_only)

        if lbls_only:
            print(f"    Labels WITHOUT image ({len(lbls_only)}):")
            for stem in lbls_only:
                print(f"      {stem}")
            total_lbl_orphans += len(lbls_only)

    print(f"\n{'-'*70}")
    print(f"  Summary:")
    print(f"    Folders checked:          {len(all_folders)}")
    print(f"    Clean (no mismatches):    {clean_folders}")
    print(f"    Images without label:     {total_img_orphans}")
    print(f"    Labels without image:     {total_lbl_orphans}")
    print(f"    Duplicate image stems:    {total_duplicates}")

    if total_img_orphans == 0 and total_lbl_orphans == 0 and total_duplicates == 0:
        print(f"\n  All pairs match. ✓")

    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
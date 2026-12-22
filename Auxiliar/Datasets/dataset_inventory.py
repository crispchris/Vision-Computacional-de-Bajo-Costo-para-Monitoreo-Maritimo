#!/usr/bin/env python3
"""
Print an inventory of the dataset: image/label counts per source in
uncorrect-labels and correct-labels (with ship boxes, backgrounds and
image/label mismatches) and the frames pending annotation in unlabeled/.

Usage examples
--------------
# Everything (the default when no section flag is given), both splits
python Auxiliar/Datasets/dataset_inventory.py

# Same, explicitly
python Auxiliar/Datasets/dataset_inventory.py --all

# Only correct-labels of the test split
python Auxiliar/Datasets/dataset_inventory.py --correct-labels --split test

# Only the uncorrect-labels source folders of the train split
python Auxiliar/Datasets/dataset_inventory.py --uncorrect-labels --split train

# Only the unlabeled video frames
python Auxiliar/Datasets/dataset_inventory.py --unlabeled

Notes
-----
uncorrect-labels folders are named by the folder pattern: train 'video N' ->
dsY, 'public N' -> dsP; test 'source N' -> dsT. 'Used' counts the images of
each source already in correct-labels/<split>/images. --split only affects
correct-labels and uncorrect-labels.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))

from dataset_names import (  # noqa: E402
    IMAGE_SUFFIXES, get_source_id, sort_source_key, source_folder_number,
    uncorrect_label_sources,
)
from project_paths import (  # noqa: E402
    SPLITS, UNLABELED_DIR, correct_labels_dir, uncorrect_labels_dir,
)


def count_files(directory: Path, extensions: set[str] | None = None) -> int:
    """Number of entries in `directory` with one of `extensions` (all files if None)."""
    if not directory.exists():
        return 0
    if extensions:
        return sum(1 for f in directory.iterdir() if f.suffix.lower() in extensions)
    return sum(1 for f in directory.iterdir() if f.is_file())


def scan_uncorrect_labels(split: str):
    """Prints labels, images and how many are used in correct-labels, per
    uncorrect-labels/<split> source folder."""
    uncorrect_dir = uncorrect_labels_dir(split)
    if not uncorrect_dir.exists():
        print(f"  [SKIP] uncorrect-labels not found: {uncorrect_dir}")
        return

    if split == "test":
        sources = uncorrect_label_sources(uncorrect_dir, "test")
        prefixes = [source_id for source_id, _ in sources]
        all_sorted = [folder for _, folder in sources]
    else:
        all_folders = [d for d in uncorrect_dir.iterdir() if d.is_dir()]
        video_folders = sorted(
            [d for d in all_folders if "video" in d.name.lower()],
            key=source_folder_number,
        )
        public_folders = sorted(
            [d for d in all_folders if "public" in d.name.lower()],
            key=source_folder_number,
        )

        all_sorted = video_folders + public_folders
        prefixes = (
            [f"dsY{i}" for i in range(len(video_folders))]
            + [f"dsP{i}" for i in range(len(public_folders))]
        )

    # Count what's actually used in correct-labels per source
    used_by_source: dict[str, int] = {}
    cl_imgs = correct_labels_dir(split) / "images"
    if cl_imgs.exists():
        for f in cl_imgs.iterdir():
            if f.suffix.lower() in IMAGE_SUFFIXES:
                src = get_source_id(f.name)
                used_by_source[src] = used_by_source.get(src, 0) + 1

    print(f"{'ID':<8} | {'Folder':<20} | {'Labels':<8} | {'Imgs UL':<8} | {'Used':<8} | {'Unused':<8} | {'Usage %':<8}")
    print("-" * 85)

    total_lbls = 0
    total_imgs_ul = 0
    total_used = 0

    for prefix, folder in zip(prefixes, all_sorted):
        lbls_dir = folder / "labels"
        imgs_dir = folder / "images"
        n_lbls = count_files(lbls_dir, {".txt"})
        n_imgs_ul = count_files(imgs_dir, IMAGE_SUFFIXES)
        n_used = used_by_source.get(prefix, 0)
        n_unused = n_lbls - n_used
        usage_pct = (n_used / n_lbls * 100) if n_lbls > 0 else 0

        total_lbls += n_lbls
        total_imgs_ul += n_imgs_ul
        total_used += n_used

        print(
            f"{prefix:<8} | {folder.name:<20} | {n_lbls:<8} | {n_imgs_ul:<8} | "
            f"{n_used:<8} | {n_unused:<8} | {usage_pct:>5.1f}%"
        )

    total_unused = total_lbls - total_used
    total_pct = (total_used / total_lbls * 100) if total_lbls > 0 else 0
    print("-" * 85)
    print(
        f"{'TOTAL':<8} | {'':<20} | {total_lbls:<8} | {total_imgs_ul:<8} | "
        f"{total_used:<8} | {total_unused:<8} | {total_pct:>5.1f}%"
    )

    if total_unused > 0:
        print(f"\n  {total_unused} labeled images available but not in use.")
    if total_imgs_ul > 0:
        print(
            f"  {total_imgs_ul} images still in uncorrect-labels "
            f"({'matches unused count' if total_imgs_ul == total_unused else f'expected {total_unused} — check for orphans'})"
        )


def scan_correct_labels(split: str):
    """Scans correct-labels/<split> grouped by source ID."""
    split_dir = correct_labels_dir(split)
    if not split_dir.exists():
        print(f"  [SKIP] correct-labels not found: {split_dir}")
        return

    imgs_dir = split_dir / "images"
    lbls_dir = split_dir / "labels"

    # Count per source
    img_by_source: dict[str, int] = {}
    lbl_by_source: dict[str, int] = {}

    if imgs_dir.exists():
        for f in imgs_dir.iterdir():
            if f.suffix.lower() in IMAGE_SUFFIXES:
                src = get_source_id(f.name)
                img_by_source[src] = img_by_source.get(src, 0) + 1

    if lbls_dir.exists():
        for f in lbls_dir.iterdir():
            if f.suffix.lower() == ".txt":
                src = get_source_id(f.name)
                lbl_by_source[src] = lbl_by_source.get(src, 0) + 1

    all_sources = sorted(set(img_by_source) | set(lbl_by_source), key=sort_source_key)

    # Count backgrounds (empty labels) and ship boxes per source
    ship_by_source: dict[str, int] = {}
    bg_by_source: dict[str, int] = {}

    if lbls_dir.exists():
        for f in lbls_dir.iterdir():
            if f.suffix.lower() != ".txt":
                continue
            src = get_source_id(f.name)

            # one box per non-empty line (with or without a trailing newline);
            # a file without any box (empty or whitespace only) is a background
            n_boxes = sum(1 for line in f.read_bytes().splitlines() if line.strip())
            if n_boxes == 0:
                bg_by_source[src] = bg_by_source.get(src, 0) + 1
            else:
                ship_by_source[src] = ship_by_source.get(src, 0) + n_boxes

    print(f"{'Source':<10} | {'Images':<10} | {'Labels':<10} | {'Ships':<10} | {'BG':<10} | {'Match':<8}")
    print("-" * 75)

    total_imgs = 0
    total_lbls = 0
    total_ships = 0
    total_bg = 0
    mismatches = 0

    for src in all_sources:
        n_imgs = img_by_source.get(src, 0)
        n_lbls = lbl_by_source.get(src, 0)
        n_bg = bg_by_source.get(src, 0)
        n_ships = ship_by_source.get(src, 0)
        #n_ships = n_lbls - n_bg

        total_imgs += n_imgs
        total_lbls += n_lbls
        total_ships += n_ships
        total_bg += n_bg

        match = "✓" if n_imgs == n_lbls else f"✗ Δ{abs(n_imgs - n_lbls)}"
        if n_imgs != n_lbls:
            mismatches += 1

        print(f"{src:<10} | {n_imgs:<10} | {n_lbls:<10} | {n_ships:<10} | {n_bg:<10} | {match:<8}")

    print("-" * 75)
    print(f"{'TOTAL':<10} | {total_imgs:<10} | {total_lbls:<10} | {total_ships:<10} | {total_bg:<10} |")
    print(f"  BG ratio: {total_bg / total_lbls * 100:.1f}%" if total_lbls > 0 else "")

    if mismatches:
        print(f"\n  WARNING: {mismatches} source(s) have image/label count mismatches!")


def scan_unlabeled():
    """Prints the image count of each Dataset/unlabeled folder."""
    if not UNLABELED_DIR.exists():
        print(f"  [SKIP] unlabeled not found: {UNLABELED_DIR}")
        return

    folders = sorted(
        [d for d in UNLABELED_DIR.iterdir() if d.is_dir()],
        key=source_folder_number,
    )

    if not folders:
        print("  No unlabeled video folders found.")
        return

    print(f"{'Folder':<25} | {'Images':<10}")
    print("-" * 40)

    total = 0
    for folder in folders:
        imgs_dir = folder / "images"
        n = count_files(imgs_dir, IMAGE_SUFFIXES) if imgs_dir.exists() else count_files(folder, IMAGE_SUFFIXES)
        total += n
        print(f"{folder.name:<25} | {n:<10}")

    print("-" * 40)
    print(f"{'TOTAL':<25} | {total:<10}")


def main():
    """Parse the CLI and print the selected sections."""
    parser = argparse.ArgumentParser(description="Dataset inventory and health check.")
    parser.add_argument("--correct-labels",   action="store_true", help="Scan correct-labels (consolidated)")
    parser.add_argument("--uncorrect-labels", action="store_true", help="Scan uncorrect-labels (per source folder)")
    parser.add_argument("--unlabeled",         action="store_true", help="Scan unlabeled videos")
    parser.add_argument("--all",               action="store_true", help="Scan everything")
    parser.add_argument("--split", choices=[*SPLITS, "both"], default="both",
                        help="Which split of correct-labels / uncorrect-labels (default: both)")

    args = parser.parse_args()

    # Default to --all if nothing specified
    if not any([args.correct_labels, args.uncorrect_labels, args.unlabeled, args.all]):
        args.all = True

    splits = SPLITS if args.split == "both" else (args.split,)

    if args.all or args.uncorrect_labels:
        for split in splits:
            print(f"\n{'='*75}")
            print(f" UNCORRECT-LABELS/{split.upper()} (per source folder)")
            print(f"{'='*75}")
            scan_uncorrect_labels(split)

    if args.all or args.correct_labels:
        for split in splits:
            print(f"\n{'='*75}")
            print(f" CORRECT-LABELS/{split.upper()} (consolidated, by source ID)")
            print(f"{'='*75}")
            scan_correct_labels(split)

    if args.all or args.unlabeled:
        print(f"\n{'='*75}")
        print(f" UNLABELED (pending annotation)")
        print(f"{'='*75}")
        scan_unlabeled()

    print()


if __name__ == "__main__":
    main()
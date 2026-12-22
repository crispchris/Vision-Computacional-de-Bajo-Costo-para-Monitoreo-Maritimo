#!/usr/bin/env python3
"""
Remove problematic characters from file names while keeping image/label
pairs synchronized: accents are stripped to ASCII, names are lowercased,
whitespace becomes '_' and other special characters are dropped.

Usage examples
--------------
# Clean correct-labels/<train|test>/images + labels
python Auxiliar/Datasets/clean_filenames.py --correct-labels

# Preview the renames in all of uncorrect-labels/ (both splits, recursively)
python Auxiliar/Datasets/clean_filenames.py --uncorrect-labels --dry-run

# Clean the frames of Dataset/unlabeled/video 19/
python Auxiliar/Datasets/clean_filenames.py --video-no-label 19

# Clean custom directories, recursively (--path can be repeated)
python Auxiliar/Datasets/clean_filenames.py --path "Dataset/unlabeled/video 5" --path "Videos/video 5"

# Combine several modes in one run
python Auxiliar/Datasets/clean_filenames.py --correct-labels --uncorrect-labels

Notes
-----
At least one target (--correct-labels, --uncorrect-labels, --video-no-label or
--path) is required. Files sharing a stem anywhere in the targets are renamed
together; hyphens and dots are kept (IDs like dsY1-3, Roboflow '.rf.' names).
If the clean name is taken, '_1', '_2', ... is appended.
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))

from project_paths import (  # noqa: E402
    SPLITS, UNCORRECT_LABELS_ROOT, UNLABELED_DIR, correct_labels_dir,
)


def clean_text(text: str) -> str:
    """
    Removes problematic characters from a string.
    Keeps hyphens (-) for IDs like dsY1-3.
    """
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')
    text = text.lower()
    text = re.sub(r'\s+', '_', text)
    text = re.sub(r'[^a-z0-9_.\-]', '', text)
    text = re.sub(r'_+', '_', text)
    return text


def clean_dataset(directories: list[str], dry_run: bool = False):
    """
    Recursively iterates through directories and cleans filenames.
    Maintains synchronization between image and label pairs.
    """
    files = []

    for directory in directories:
        base_path = Path(directory)
        if not base_path.exists():
            print(f"  Warning: '{directory}' does not exist. Skipping.")
            continue
        files.extend([f for f in base_path.rglob('*') if f.is_file()])

    if not files:
        print("  No files found to process.")
        return

    # Group files by stem to keep image/label pairs synchronized
    files_by_name: dict[str, list[Path]] = {}
    for file in files:
        files_by_name.setdefault(file.stem, []).append(file)

    print(f"  Found {len(files)} files ({len(files_by_name)} unique names). Scanning...")

    changes_made = 0
    already_clean = 0

    for original_name, file_list in sorted(files_by_name.items()):
        clean_name = clean_text(original_name)

        # Check if any file in the group actually needs renaming
        needs_rename = False
        for file in file_list:
            clean_ext = clean_text(file.suffix)
            new_path = file.parent / f"{clean_name}{clean_ext}"
            if file != new_path:
                needs_rename = True
                break

        if not needs_rename:
            already_clean += 1
            continue

        # Collision avoidance across all paired files
        counter = 1
        current_clean_name = clean_name

        while True:
            collision = False
            for file in file_list:
                clean_ext = clean_text(file.suffix)
                new_path = file.parent / f"{current_clean_name}{clean_ext}"
                if new_path.exists() and new_path != file:
                    collision = True
                    break

            if collision:
                current_clean_name = f"{clean_name}_{counter}"
                counter += 1
            else:
                break

        # Rename all files in the group
        for file in file_list:
            clean_ext = clean_text(file.suffix)
            new_name = f"{current_clean_name}{clean_ext}"
            new_path = file.parent / new_name

            if file != new_path:
                if dry_run:
                    print(f"    [DRY] {file.parent.name}/{file.name} → {new_name}")
                else:
                    file.rename(new_path)
                    print(f"    {file.parent.name}/{file.name} → {new_name}")
                changes_made += 1

    print(f"\n  {'Would rename' if dry_run else 'Renamed'}: {changes_made} files")
    print(f"  Already clean: {already_clean} groups")


def main():
    """Collect the target directories from the CLI and clean them."""
    parser = argparse.ArgumentParser(description="Clean dataset filenames.")
    parser.add_argument(
        "--correct-labels",
        action="store_true",
        help="Process correct-labels/<train|test>/images + labels",
    )
    parser.add_argument(
        "--uncorrect-labels",
        action="store_true",
        help="Process all of uncorrect-labels/ recursively",
    )
    parser.add_argument(
        "--video-no-label",
        type=int,
        default=None,
        help="Process Dataset/unlabeled/video N/",
    )
    parser.add_argument(
        "--path",
        type=str,
        action="append",
        default=None,
        help="Custom directory to process (can use multiple times).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without renaming.",
    )

    args = parser.parse_args()

    # Build list of target directories
    targets: list[str] = []

    if args.correct_labels:
        for split in SPLITS:
            for sub in ("images", "labels"):
                if (correct_labels_dir(split) / sub).is_dir():
                    targets.append(str(correct_labels_dir(split) / sub))

    if args.uncorrect_labels:
        targets.append(str(UNCORRECT_LABELS_ROOT))

    if args.video_no_label is not None:
        video_dir = UNLABELED_DIR / f"video {args.video_no_label}"
        targets.append(str(video_dir))

    if args.path:
        targets.extend(args.path)

    if not targets:
        print("No targets specified. Use --correct-labels, --uncorrect-labels, --video-no-label, or --path.")
        print("Run with --help for usage.")
        sys.exit(1)

    if args.dry_run:
        print("*** DRY RUN — no files will be modified ***\n")

    print(f"Targets:")
    for t in targets:
        exists = "✓" if Path(t).exists() else "✗"
        print(f"  [{exists}] {t}")
    print()

    clean_dataset(targets, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
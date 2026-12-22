#!/usr/bin/env python3
"""
Remove a dataset source (e.g. dsY1, dsP2, dsT0) from the project and shift
the higher IDs of the same kind down by one so the sequence has no gap.

Usage examples
--------------
# Remove a video source (train split): its files, its Videos/ folder and its
# uncorrect-labels folder
python Auxiliar/Datasets/remove_source.py --id dsY1

# Remove a public (Roboflow) source of the train split
python Auxiliar/Datasets/remove_source.py --id dsP2

# Remove a source of the test split
python Auxiliar/Datasets/remove_source.py --id dsT0

Notes
-----
dsY and dsP live in the train split, dsT in the test split. Three locations
are handled, each with its own behaviour:

1. correct-labels/<split>/images + labels -> delete the source's files and
   rename the higher IDs of the same prefix (dsY3 -> dsY2, ...)
2. Videos/video N -> move its files and subfolders to Videos/Predict, delete
   the empty folder and renumber the higher video folders (only dsY sources;
   may not exist on all machines). Refuses if a subfolder name is already
   taken in Predict/
3. uncorrect-labels/<split>/video N, public N or source N -> delete the
   folder, renumber the higher folders of that kind and the file IDs inside
   them (may not exist on all machines)

Folder number N maps to ID N-1 ('video 2' = dsY1). Every destructive action
is confirmed with an interactive prompt showing exactly what will happen.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))

from dataset_names import (  # noqa: E402
    FOLDER_TYPE_OF_PREFIX, IMAGE_SUFFIXES, SPLIT_OF_PREFIX, get_source_id, has_source_prefix,
)
from project_paths import VIDEOS_DIR, correct_labels_dir, uncorrect_labels_dir  # noqa: E402


def parse_source_id(source_id: str):
    """
    Parses a source ID like dsY1, dsP2 or dsT0.
    Returns (prefix, number) e.g. ('dsY', 1) or ('dsP', 2).
    """
    m = re.match(r'^(ds[YPT])(\d+)$', source_id)
    if not m:
        print(f"[ERROR] Invalid source ID: '{source_id}'")
        print("  Expected format: dsY0, dsY1, dsP0, dsP2, dsT0, etc.")
        sys.exit(1)
    return m.group(1), int(m.group(2))


def confirm(message: str) -> bool:
    """Asks for confirmation. Returns True if user accepts."""
    response = input(f"\n{message} [y/N]: ").strip().lower()
    return response in ("y", "yes")


def find_matching_files(directory: Path, source_id: str, ext_filter: list = None):
    """Finds all files in a directory whose source ID is exactly `source_id`
    (optionally only with the suffixes in ext_filter)."""
    if not directory.exists():
        return []
    matches = []
    for f in directory.iterdir():
        if ext_filter and f.suffix.lower() not in ext_filter:
            continue
        src = get_source_id(f.stem)
        if src == source_id:
            matches.append(f)
    return sorted(matches)


# ===========================================================================
# Step 1: correct-labels
# ===========================================================================

def step_correct_labels(source_id: str, prefix: str, number: int):
    """Deletes matching files from correct-labels and reorders higher-numbered IDs."""
    split_dir = correct_labels_dir(SPLIT_OF_PREFIX[prefix])
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    if not split_dir.exists():
        print(f"\n[SKIP] correct-labels not found at: {split_dir}")
        return

    img_matches = find_matching_files(
        images_dir, source_id, ext_filter=IMAGE_SUFFIXES
    )
    lbl_matches = find_matching_files(
        labels_dir, source_id, ext_filter=[".txt"]
    )

    if not img_matches and not lbl_matches:
        print(f"\n[SKIP] No files found for {source_id} in correct-labels/")
        return

    # Find all higher-numbered IDs of the same prefix that need reordering
    all_source_ids = set()
    for subdir in (images_dir, labels_dir):
        if not subdir.exists():
            continue
        for f in subdir.iterdir():
            sid = get_source_id(f.stem)
            if sid != "other":
                all_source_ids.add(sid)

    ids_to_shift = []
    for sid in sorted(all_source_ids):
        m = re.match(r'(ds[YPT]?)(\d+)$', sid)
        if m and m.group(1) == prefix and int(m.group(2)) > number:
            ids_to_shift.append((sid, int(m.group(2))))

    ids_to_shift.sort(key=lambda x: x[1])  # ascending order

    print(f"\n{'='*60}")
    print(f" STEP 1: correct-labels/{split_dir.name} ({source_id})")
    print(f"{'='*60}")
    print(f"  Images to delete: {len(img_matches)}")
    if img_matches:
        print(f"    First: {img_matches[0].name}")
        print(f"    Last:  {img_matches[-1].name}")
    print(f"  Labels to delete: {len(lbl_matches)}")
    if lbl_matches:
        print(f"    First: {lbl_matches[0].name}")
        print(f"    Last:  {lbl_matches[-1].name}")

    if ids_to_shift:
        print(f"  Reorder ({prefix} IDs only):")
        for sid, num in ids_to_shift:
            new_id = f"{prefix}{num - 1}"
            print(f"    {sid} → {new_id}")

    if not confirm(
        f"Delete {len(img_matches)} images + {len(lbl_matches)} labels "
        f"and reorder {len(ids_to_shift)} IDs?"
    ):
        print("  Skipped.")
        return

    # Delete target files
    for f in img_matches:
        f.unlink()
    for f in lbl_matches:
        f.unlink()
    print(f"  Deleted {len(img_matches)} images + {len(lbl_matches)} labels.")

    # Reorder: rename files with higher IDs (ascending to avoid collisions)
    for old_id, num in ids_to_shift:
        new_id = f"{prefix}{num - 1}"
        renamed_count = 0

        for subdir in (images_dir, labels_dir):
            if not subdir.exists():
                continue
            for f in sorted(subdir.iterdir()):
                # has_source_prefix, not startswith: 'dsY1' must not match dsY10..dsY19
                if has_source_prefix(f.name, old_id):
                    new_name = new_id + f.name[len(old_id):]
                    f.rename(subdir / new_name)
                    renamed_count += 1

        print(f"  Renamed {old_id} → {new_id} ({renamed_count} files)")


# ===========================================================================
# Step 2: Videos (only dsY)
# ===========================================================================

def step_videos(prefix: str, number: int, source_id: str):
    """Moves the video folder's files and subfolders to Videos/Predict,
    deletes the empty folder and renumbers the higher video folders (dsY only)."""
    if prefix != "dsY":
        print(f"\n[SKIP] {source_id} is not a dsY source — Videos/ not affected.")
        return

    if not VIDEOS_DIR.exists():
        print(f"\n[SKIP] Videos/ not found at: {VIDEOS_DIR}")
        return

    folder_number = number + 1  # dsY0 = video 1
    target_folder = VIDEOS_DIR / f"video {folder_number}"

    if not target_folder.exists():
        print(f"\n[SKIP] Videos/video {folder_number} not found — skipping Videos/")
        return

    predict_dir = VIDEOS_DIR / "Predict"

    # Find all video folders to understand the full range
    video_folders = sorted(
        [d for d in VIDEOS_DIR.iterdir() if d.is_dir() and d.name.startswith("video ")],
        key=lambda d: int(d.name.split()[-1])
    )

    video_numbers = [int(d.name.split()[-1]) for d in video_folders]

    # Folders that need reordering: those with number > the one being removed
    folders_to_shift = [
        d for d in video_folders if int(d.name.split()[-1]) > folder_number
    ]

    print(f"\n{'='*60}")
    print(f" STEP 2: Videos/ ({source_id} = video {folder_number})")
    print(f"{'='*60}")
    print(f"  Current video folders: {[d.name for d in video_folders]}")

    files_inside = sorted([f for f in target_folder.iterdir() if f.is_file()])
    subfolders_inside = sorted([d for d in target_folder.iterdir() if d.is_dir()])
    # A subfolder is moved whole; one already in Predict/ would be nested into
    # it or merged, so refuse instead of guessing
    clashes = [d.name for d in subfolders_inside if (predict_dir / d.name).exists()]
    if clashes:
        print(f"\n[ERROR] Predict/ already has folder(s) named {clashes}; move or rename "
              f"them (or the ones in 'video {folder_number}/') and run again. Videos/ not changed.")
        return
    print(f"  Action: Move {len(files_inside)} file(s) from 'video {folder_number}/' → Predict/")
    if files_inside:
        print(f"    First: {files_inside[0].name}")
        if len(files_inside) > 1:
            print(f"    Last:  {files_inside[-1].name}")
    if subfolders_inside:
        print(f"  Action: Move {len(subfolders_inside)} subfolder(s) whole → Predict/: "
              f"{[d.name for d in subfolders_inside]}")
    if folders_to_shift:
        print(f"  Reorder:")
        for d in folders_to_shift:
            old_num = int(d.name.split()[-1])
            print(f"    video {old_num} → video {old_num - 1}")

    if not confirm("Proceed with Videos/ changes?"):
        print("  Skipped.")
        return

    # Move files to Predict/
    predict_dir.mkdir(parents=True, exist_ok=True)
    for f in files_inside:
        dest = predict_dir / f.name
        if dest.exists():
            print(f"  [WARNING] {f.name} already exists in Predict/, overwriting.")
        shutil.move(str(f), str(dest))
        print(f"  Moved {f.name} → Predict/")
    for d in subfolders_inside:
        shutil.move(str(d), str(predict_dir / d.name))
        print(f"  Moved {d.name}/ → Predict/")

    # Remove the now empty folder; rmdir (not rmtree) so nothing left in it is deleted
    try:
        target_folder.rmdir()
    except OSError as e:
        print(f"  [ERROR] video {folder_number}/ is not empty after the move ({e}); "
              f"Videos/ not renumbered.")
        return
    print(f"  Removed empty video {folder_number}/")

    # Reorder: rename from lowest to highest to avoid collisions
    for d in folders_to_shift:
        old_num = int(d.name.split()[-1])
        new_name = VIDEOS_DIR / f"video {old_num - 1}"
        d.rename(new_name)
        print(f"  Renamed video {old_num} → video {old_num - 1}")

    print(f"  Videos/ reorder complete.")


# ===========================================================================
# Step 3: uncorrect-labels
# ===========================================================================

def step_uncorrect_labels(prefix: str, number: int, source_id: str):
    """Deletes the matching folder in uncorrect-labels and reorders."""
    uncorrect_dir = uncorrect_labels_dir(SPLIT_OF_PREFIX[prefix])
    if not uncorrect_dir.exists():
        print(f"\n[SKIP] uncorrect-labels/ not found at: {uncorrect_dir}")
        return

    # Determine folder type and number
    folder_type = FOLDER_TYPE_OF_PREFIX.get(prefix)
    if folder_type is None:
        print(f"\n[SKIP] Unknown prefix: {prefix}")
        return

    folder_number = number + 1  # dsY0 = video 1, dsP0 = public 1, dsT0 = source 1
    target_folder = uncorrect_dir / f"{folder_type} {folder_number}"

    if not target_folder.exists():
        print(
            f"\n[SKIP] uncorrect-labels/{folder_type} {folder_number} "
            f"not found — skipping uncorrect-labels/"
        )
        return

    # Find all folders of the same type
    same_type_folders = sorted(
        [
            d for d in uncorrect_dir.iterdir()
            if d.is_dir() and d.name.startswith(f"{folder_type} ")
        ],
        key=lambda d: int(d.name.split()[-1])
    )

    folders_to_shift = [
        d for d in same_type_folders if int(d.name.split()[-1]) > folder_number
    ]

    # Count and list files inside
    all_files = sorted([f for f in target_folder.rglob("*") if f.is_file()])
    file_count = len(all_files)

    # Subfolder breakdown
    subfolder_counts = {}
    for f in all_files:
        rel = f.relative_to(target_folder)
        sub = rel.parts[0] if len(rel.parts) > 1 else "(root)"
        subfolder_counts[sub] = subfolder_counts.get(sub, 0) + 1

    print(f"\n{'='*60}")
    print(f" STEP 3: uncorrect-labels/{uncorrect_dir.name}/ ({source_id} = {folder_type} {folder_number})")
    print(f"{'='*60}")
    print(f"  Current {folder_type} folders: {[d.name for d in same_type_folders]}")
    print(f"  Action: Delete '{folder_type} {folder_number}' ({file_count} files)")
    if all_files:
        print(f"    First: {all_files[0].relative_to(target_folder)}")
        if len(all_files) > 1:
            print(f"    Last:  {all_files[-1].relative_to(target_folder)}")
    for sub, count in sorted(subfolder_counts.items()):
        print(f"    {sub}/: {count} files")
    if folders_to_shift:
        print(f"  Reorder (only {folder_type} folders affected):")
        for d in folders_to_shift:
            old_num = int(d.name.split()[-1])
            old_id = f"{prefix}{old_num - 1}"   # dsY2 for video 3
            new_id = f"{prefix}{old_num - 2}"   # dsY1
            print(f"    {folder_type} {old_num} → {folder_type} {old_num - 1}")
            print(f"      File IDs: {old_id}... → {new_id}...")

    if not confirm(f"Proceed with uncorrect-labels/ changes?"):
        print("  Skipped.")
        return

    # Delete
    shutil.rmtree(target_folder)
    print(f"  Deleted {folder_type} {folder_number}/")

    # Reorder same-type folders and rename files inside
    for d in folders_to_shift:
        old_num = int(d.name.split()[-1])
        old_id = f"{prefix}{old_num - 1}"   # folder "video 3" has files starting with dsY2
        new_id = f"{prefix}{old_num - 2}"   # should become dsY1

        # Rename files inside images/ and labels/ subdirectories
        renamed_count = 0
        for subdir_name in ("images", "labels"):
            subdir = d / subdir_name
            if not subdir.exists():
                continue
            for f in sorted(subdir.iterdir()):
                if has_source_prefix(f.name, old_id):
                    new_file_name = new_id + f.name[len(old_id):]
                    f.rename(subdir / new_file_name)
                    renamed_count += 1

        # Rename the folder itself
        new_folder = uncorrect_dir / f"{folder_type} {old_num - 1}"
        d.rename(new_folder)
        print(
            f"  Renamed {folder_type} {old_num} → {folder_type} {old_num - 1} "
            f"({renamed_count} files: {old_id} → {new_id})"
        )

    print(f"  uncorrect-labels/ reorder complete.")


# ===========================================================================
# Main
# ===========================================================================

def main():
    """Parse --id and run the three removal steps."""
    parser = argparse.ArgumentParser(
        description="Remove a dataset source and reorder dependent folders."
    )
    parser.add_argument(
        "--id",
        type=str,
        required=True,
        help="Source ID to remove (e.g. dsY1, dsP2, dsT0)",
    )

    args = parser.parse_args()
    source_id = args.id
    prefix, number = parse_source_id(source_id)

    print(f"\n{'#'*60}")
    print(f"  REMOVE SOURCE: {source_id}")
    print(f"  Prefix: {prefix}  |  Number: {number}")
    print(f"  Mapped folders: ", end="")
    if prefix == "dsY":
        print(f"video {number + 1} (Videos + uncorrect-labels/train)")
    elif prefix == "dsP":
        print(f"public {number + 1} (uncorrect-labels/train only)")
    else:
        print(f"source {number + 1} (uncorrect-labels/test only)")
    print(f"{'#'*60}")

    # Step 1: always process correct-labels
    step_correct_labels(source_id, prefix, number)

    # Step 2: Videos/ (dsY only, may not exist)
    step_videos(prefix, number, source_id)

    # Step 3: uncorrect-labels (may not exist)
    step_uncorrect_labels(prefix, number, source_id)

    print(f"\n{'#'*60}")
    print(f"  DONE — {source_id} removed.")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
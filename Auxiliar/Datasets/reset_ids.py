#!/usr/bin/env python3
"""
Close the gaps in the dsY, dsP and dsT source ID sequences by renaming files
and folders. For example, if dsY0 is missing but dsY1, dsY2, dsY3 exist, it
renames dsY1->dsY0, dsY2->dsY1, dsY3->dsY2. Asks for confirmation before
applying each prefix's renames.

Usage examples
--------------
# Preview the renames of every prefix (dsY, dsP, dsT) without touching anything
python Auxiliar/Datasets/reset_ids.py --dry-run

# Close the gaps of every prefix, detected over all locations
python Auxiliar/Datasets/reset_ids.py

# Only the train prefixes (dsY + dsP)
python Auxiliar/Datasets/reset_ids.py --prefix both

# Only dsY, detecting the gaps from the uncorrect-labels folder names alone
python Auxiliar/Datasets/reset_ids.py --prefix dsY --source uncorrect-labels

# Only dsP, detecting the gaps from the correct-labels file names alone
python Auxiliar/Datasets/reset_ids.py --prefix dsP --source correct-labels

# Preview dsY with the gaps detected from the Videos/ folders alone
python Auxiliar/Datasets/reset_ids.py --prefix dsY --source videos --dry-run

# Only the test split (dsT)
python Auxiliar/Datasets/reset_ids.py --prefix dsT

# Audit that the files inside each uncorrect-labels folder carry its prefix
# (fixes leftovers of interrupted renames); preview first
python Auxiliar/Datasets/reset_ids.py --audit --dry-run
python Auxiliar/Datasets/reset_ids.py --audit

Notes
-----
dsY, dsP (train split) and dsT (test split) are reordered independently.
--source only chooses where the gaps are detected; the renames are applied to
every location that has the affected IDs. --audit ignores --prefix/--source
and checks every kind of source.

Affected locations (each handled only if it exists):
  1. correct-labels/<split>/images + labels -> rename file prefixes
  2. Videos/video N                  -> rename folders (dsY only)
  3. uncorrect-labels/train/video N  -> rename folders + file prefixes (dsY only)
  4. uncorrect-labels/train/public N -> rename folders + file prefixes (dsP only)
  5. uncorrect-labels/test/source N  -> rename folders + file prefixes (dsT only)

Folder number N maps to ID N-1 ('video 3' = dsY2).
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))

from dataset_names import (  # noqa: E402
    FOLDER_TYPE_OF_PREFIX, SPLIT_OF_PREFIX, get_source_id, has_source_prefix,
)
from project_paths import VIDEOS_DIR, correct_labels_dir, uncorrect_labels_dir  # noqa: E402


def correct_dir_of(prefix: str) -> Path:
    """correct-labels/<split> of the split a prefix belongs to."""
    return correct_labels_dir(SPLIT_OF_PREFIX[prefix])


def uncorrect_dir_of(prefix: str) -> Path:
    """uncorrect-labels/<split> of the split a prefix belongs to."""
    return uncorrect_labels_dir(SPLIT_OF_PREFIX[prefix])


def confirm(message: str) -> bool:
    """Ask a yes/no question; True only for 'y'/'yes'."""
    response = input(f"\n{message} [y/N]: ").strip().lower()
    return response in ("y", "yes")


def scan_ids_in_correct_labels(prefix: str) -> set[int]:
    """Scans correct-labels for all existing IDs of a given prefix."""
    found: set[int] = set()
    for subdir_name in ("images", "labels"):
        subdir = correct_dir_of(prefix) / subdir_name
        if not subdir.exists():
            continue
        for f in subdir.iterdir():
            m = re.match(rf'^({re.escape(prefix)})(\d+)', f.name)
            if m:
                found.add(int(m.group(2)))
    return found


def scan_ids_in_uncorrect_labels(prefix: str) -> set[int]:
    """Scans uncorrect-labels folder names for existing IDs."""
    found: set[int] = set()
    uncorrect_dir = uncorrect_dir_of(prefix)
    if not uncorrect_dir.exists():
        return found

    folder_type = FOLDER_TYPE_OF_PREFIX[prefix]
    for d in uncorrect_dir.iterdir():
        if d.is_dir() and d.name.startswith(f"{folder_type} "):
            m = re.search(r'(\d+)', d.name)
            if m:
                # folder "video 3" = dsY2 (number - 1)
                found.add(int(m.group(1)) - 1)
    return found


def scan_ids_in_videos(prefix: str) -> set[int]:
    """Scans Videos/ folder names for existing IDs (dsY only)."""
    found: set[int] = set()
    if prefix != "dsY" or not VIDEOS_DIR.exists():
        return found

    for d in VIDEOS_DIR.iterdir():
        if d.is_dir() and d.name.startswith("video "):
            m = re.search(r'(\d+)', d.name)
            if m:
                found.add(int(m.group(1)) - 1)
    return found


def scan_all_ids(prefix: str, source: str = "all") -> list[int]:
    """Scans the specified location(s) for IDs. Shows all locations for context."""
    cl_ids = scan_ids_in_correct_labels(prefix)
    ul_ids = scan_ids_in_uncorrect_labels(prefix)
    v_ids  = scan_ids_in_videos(prefix)

    if cl_ids:
        marker = " ← scanning" if source == "correct-labels" else ""
        print(f"  correct-labels:   {sorted(cl_ids)}{marker}")
    if ul_ids:
        marker = " ← scanning" if source == "uncorrect-labels" else ""
        print(f"  uncorrect-labels: {sorted(ul_ids)}{marker}")
    if v_ids:
        marker = " ← scanning" if source == "videos" else ""
        print(f"  Videos/:          {sorted(v_ids)}{marker}")

    if source == "correct-labels":
        return sorted(cl_ids)
    elif source == "uncorrect-labels":
        return sorted(ul_ids)
    elif source == "videos":
        return sorted(v_ids)
    else:
        return sorted(cl_ids | ul_ids | v_ids)


def find_gaps(ids: list[int]) -> list[tuple[int, int]]:
    """
    Given a sorted list of existing IDs [1, 3, 5], returns the rename map
    needed to close gaps: [(1,0), (3,1), (5,2)] meaning id 1→0, 3→1, 5→2.
    Only returns entries where old != new.
    """
    renames = []
    for new_num, old_num in enumerate(ids):
        if old_num != new_num:
            renames.append((old_num, new_num))
    return renames


def rename_files_in_dir(directory: Path, old_prefix: str, new_prefix: str, dry_run: bool) -> int:
    """Renames all files starting with old_prefix to new_prefix in a directory.

    has_source_prefix, not startswith: 'dsY1' must not take dsY10..dsY19 with
    it, nor '__tmp_dsY1' the temporaries of dsY10..dsY19.
    """
    if not directory.exists():
        return 0
    count = 0
    for f in sorted(directory.iterdir()):
        if has_source_prefix(f.name, old_prefix):
            new_name = new_prefix + f.name[len(old_prefix):]
            if dry_run:
                print(f"      [DRY] {f.name} → {new_name}")
            else:
                f.rename(directory / new_name)
            count += 1
    return count


def reorder_correct_labels(prefix: str, renames: list[tuple[int, int]], dry_run: bool):
    """Renames file prefixes in correct-labels/<split>/images and labels.
    Uses a two-pass temp rename to avoid collisions."""
    split_dir = correct_dir_of(prefix)
    if not split_dir.exists():
        print(f"  [SKIP] correct-labels not found")
        return

    print(f"\n  correct-labels/{split_dir.name}:")
    total = 0

    # Pass 1: rename to temporary prefix to avoid collisions. Skipped on
    # --dry-run: no temporaries are created, so pass 2 previews old -> final
    for old_num, new_num in ([] if dry_run else renames):
        old_id = f"{prefix}{old_num}"
        tmp_id = f"__tmp_{prefix}{new_num}"
        for subdir_name in ("images", "labels"):
            subdir = split_dir / subdir_name
            rename_files_in_dir(subdir, old_id, tmp_id, dry_run)

    # Pass 2: rename from temp to final (on --dry-run, from the original name)
    for old_num, new_num in renames:
        src_id = f"{prefix}{old_num}" if dry_run else f"__tmp_{prefix}{new_num}"
        new_id = f"{prefix}{new_num}"
        count = 0
        for subdir_name in ("images", "labels"):
            subdir = split_dir / subdir_name
            count += rename_files_in_dir(subdir, src_id, new_id, dry_run)
        print(f"    {prefix}{old_num} → {new_id} ({count} files)")
        total += count

    print(f"    Total: {total} files {'to rename' if dry_run else 'renamed'}")


def reorder_videos(renames: list[tuple[int, int]], dry_run: bool):
    """Renames video folders in Videos/. Only for dsY. Two-pass to avoid collisions."""
    if not VIDEOS_DIR.exists():
        print(f"  [SKIP] Videos/ not found")
        return

    existing = {
        int(d.name.split()[-1]): d
        for d in VIDEOS_DIR.iterdir()
        if d.is_dir() and d.name.startswith("video ")
    }

    applicable = [(old, new) for old, new in renames if (old + 1) in existing]
    if not applicable:
        print(f"  [SKIP] Videos/ — no matching folders to rename")
        return

    print(f"\n  Videos/:")

    # Pass 1: rename to temp
    for old_num, new_num in applicable:
        old_folder = old_num + 1
        old_path = VIDEOS_DIR / f"video {old_folder}"
        tmp_path = VIDEOS_DIR / f"__tmp_video {new_num + 1}"
        if old_path.exists() and not dry_run:
            old_path.rename(tmp_path)

    # Pass 2: rename to final
    for old_num, new_num in applicable:
        new_folder = new_num + 1
        tmp_path = VIDEOS_DIR / f"__tmp_video {new_folder}"
        new_path = VIDEOS_DIR / f"video {new_folder}"
        if dry_run:
            print(f"    [DRY] video {old_num + 1} → video {new_folder}")
        else:
            tmp_path.rename(new_path)
            print(f"    video {old_num + 1} → video {new_folder}")


def reorder_uncorrect_labels(prefix: str, folder_type: str, renames: list[tuple[int, int]], dry_run: bool):
    """Renames folders and file prefixes in uncorrect-labels/. Two-pass to avoid collisions."""
    uncorrect_dir = uncorrect_dir_of(prefix)
    if not uncorrect_dir.exists():
        print(f"  [SKIP] uncorrect-labels/ not found")
        return

    existing = {
        int(d.name.split()[-1]): d
        for d in uncorrect_dir.iterdir()
        if d.is_dir() and d.name.startswith(f"{folder_type} ")
    }

    applicable = [(old, new) for old, new in renames if (old + 1) in existing]
    if not applicable:
        print(f"  [SKIP] uncorrect-labels/ — no matching {folder_type} folders")
        return

    print(f"\n  uncorrect-labels/ ({folder_type} folders):")

    # Pass 1: rename files inside + rename folder to temp
    for old_num, new_num in applicable:
        old_folder_num = old_num + 1
        old_id = f"{prefix}{old_num}"
        new_id = f"{prefix}{new_num}"
        old_path = uncorrect_dir / f"{folder_type} {old_folder_num}"
        tmp_path = uncorrect_dir / f"__tmp_{folder_type} {new_num + 1}"

        if not old_path.exists():
            continue

        # Rename files inside
        for subdir_name in ("images", "labels"):
            subdir = old_path / subdir_name
            rename_files_in_dir(subdir, old_id, new_id, dry_run)

        # Rename folder to temp
        if not dry_run:
            old_path.rename(tmp_path)

    # Pass 2: rename from temp to final
    for old_num, new_num in applicable:
        old_folder_num = old_num + 1
        new_folder_num = new_num + 1
        old_id = f"{prefix}{old_num}"
        new_id = f"{prefix}{new_num}"
        tmp_path = uncorrect_dir / f"__tmp_{folder_type} {new_folder_num}"
        new_path = uncorrect_dir / f"{folder_type} {new_folder_num}"

        if dry_run:
            print(
                f"    [DRY] {folder_type} {old_folder_num} → {folder_type} {new_folder_num} "
                f"(files: {old_id} → {new_id})"
            )
        else:
            if tmp_path.exists():
                tmp_path.rename(new_path)
                print(
                    f"    {folder_type} {old_folder_num} → {folder_type} {new_folder_num} "
                    f"(files: {old_id} → {new_id})"
                )


def process_prefix(prefix: str, dry_run: bool, source: str = "all"):
    """Detects gaps and reorders for one prefix (dsY, dsP or dsT)."""
    folder_type = FOLDER_TYPE_OF_PREFIX[prefix]

    ids = scan_all_ids(prefix, source)
    if not ids:
        print(f"\n  No {prefix} IDs found. Nothing to do.")
        return

    renames = find_gaps(ids)
    if not renames:
        print(f"\n  {prefix} sequence is already contiguous: {prefix}0 – {prefix}{ids[-1]} ✓")
        return

    print(f"\n{'='*60}")
    print(f"  {prefix} REORDER PLAN")
    print(f"{'='*60}")
    print(f"  Found IDs: {[f'{prefix}{i}' for i in ids]}")
    print(f"  Missing: {[f'{prefix}{i}' for i in range(ids[-1]+1) if i not in ids]}")
    print(f"  Renames needed:")
    for old_num, new_num in renames:
        print(f"    {prefix}{old_num} → {prefix}{new_num}")

    if not dry_run and not confirm(f"Apply {len(renames)} renames for {prefix}?"):
        print("  Skipped.")
        return

    # Apply to every location; each one renames through temporaries, so the
    # order of the renames cannot cause collisions
    reorder_correct_labels(prefix, renames, dry_run)

    if prefix == "dsY":
        reorder_videos(renames, dry_run)

    reorder_uncorrect_labels(prefix, folder_type, renames, dry_run)

    print(f"\n  {prefix} reorder {'preview' if dry_run else 'complete'}.")


def audit_uncorrect_labels(dry_run: bool):
    """
    Checks that files inside each uncorrect-labels folder have the correct
    prefix based on the folder name.  e.g. video 5 should contain dsY4-* files.
    Detects and optionally fixes mismatches from interrupted renames.
    """
    # (folders, prefix, folder type) of every kind of source, train and test
    groups = []
    for prefix_base in ("dsY", "dsP", "dsT"):
        uncorrect_dir = uncorrect_dir_of(prefix_base)
        if not uncorrect_dir.exists():
            continue
        folder_type = FOLDER_TYPE_OF_PREFIX[prefix_base]
        groups.append((sorted(
            [d for d in uncorrect_dir.iterdir() if d.is_dir() and d.name.startswith(f"{folder_type} ")],
            key=lambda d: int(d.name.split()[-1]),
        ), prefix_base, folder_type))
    if not groups:
        print(f"  [SKIP] uncorrect-labels not found")
        return

    print(f"\n{'='*70}")
    print(f"  AUDIT: uncorrect-labels file prefix consistency")
    print(f"{'='*70}")

    total_mismatches = 0
    total_fixed = 0

    for folder_list, prefix_base, folder_type in groups:
        for folder in folder_list:
            folder_num = int(folder.name.split()[-1])
            expected_prefix = f"{prefix_base}{folder_num - 1}"  # video 1 = dsY0

            # Scan files inside images/ and labels/
            wrong_files: list[tuple[Path, str, str]] = []  # (file, current_prefix, expected)
            no_id_files: list[Path] = []  # files with no ID prefix at all

            for subdir_name in ("images", "labels"):
                subdir = folder / subdir_name
                if not subdir.exists():
                    continue
                for f in sorted(subdir.iterdir()):
                    if not f.is_file():
                        continue
                    current_prefix = get_source_id(f.name)
                    if current_prefix != "other":
                        if current_prefix != expected_prefix:
                            wrong_files.append((f, current_prefix, expected_prefix))
                    else:
                        # File has no source ID prefix
                        no_id_files.append(f)

            # --- Report and fix: wrong prefix ---
            if wrong_files:
                by_prefix: dict[str, int] = {}
                for _, cur, _ in wrong_files:
                    by_prefix[cur] = by_prefix.get(cur, 0) + 1

                prefix_summary = ", ".join(f"{p}({c})" for p, c in sorted(by_prefix.items()))
                print(
                    f"\n  {folder.name} (expected {expected_prefix}): "
                    f"{len(wrong_files)} wrong prefix [{prefix_summary}]"
                )
                print(f"    First: {wrong_files[0][0].name}")
                print(f"    Last:  {wrong_files[-1][0].name}")

                total_mismatches += len(wrong_files)

                if not dry_run:
                    if not confirm(
                        f"  Fix {len(wrong_files)} files in {folder.name}? "
                        f"({prefix_summary} → {expected_prefix})"
                    ):
                        print("    Skipped.")
                    else:
                        for f, current_prefix, exp_prefix in wrong_files:
                            new_name = exp_prefix + f.name[len(current_prefix):]
                            f.rename(f.parent / new_name)
                            total_fixed += 1
                        print(f"    Fixed {len(wrong_files)} files.")
                else:
                    for f, current_prefix, exp_prefix in wrong_files[:3]:
                        new_name = exp_prefix + f.name[len(current_prefix):]
                        print(f"    [DRY] {f.parent.name}/{f.name} → {new_name}")
                    if len(wrong_files) > 3:
                        print(f"    ... and {len(wrong_files) - 3} more")

            # --- Report and fix: missing prefix ---
            if no_id_files:
                print(
                    f"\n  {folder.name} (expected {expected_prefix}): "
                    f"{len(no_id_files)} files WITHOUT any ID prefix"
                )
                print(f"    First: {no_id_files[0].name}")
                if len(no_id_files) > 1:
                    print(f"    Last:  {no_id_files[-1].name}")
                print(f"    Will add prefix: {expected_prefix}_")

                total_mismatches += len(no_id_files)

                if not dry_run:
                    if not confirm(
                        f"  Add '{expected_prefix}_' prefix to {len(no_id_files)} files in {folder.name}?"
                    ):
                        print("    Skipped.")
                    else:
                        for f in no_id_files:
                            new_name = f"{expected_prefix}_{f.name}"
                            f.rename(f.parent / new_name)
                            total_fixed += 1
                        print(f"    Prefixed {len(no_id_files)} files.")
                else:
                    for f in no_id_files[:3]:
                        new_name = f"{expected_prefix}_{f.name}"
                        print(f"    [DRY] {f.parent.name}/{f.name} → {new_name}")
                    if len(no_id_files) > 3:
                        print(f"    ... and {len(no_id_files) - 3} more")

    if total_mismatches == 0:
        print("\n  All folders have correct file prefixes. ✓")
    else:
        if dry_run:
            print(f"\n  Found {total_mismatches} mismatched files total. Run without --dry-run to fix.")
        else:
            print(f"\n  Fixed {total_fixed} / {total_mismatches} mismatched files.")

    print(f"{'='*70}")


def main():
    """Parse the CLI and run the audit or the gap closing per prefix."""
    parser = argparse.ArgumentParser(
        description="Detect gaps in the dsY/dsP/dsT ID sequences and reorder to fill them."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview all changes without renaming anything.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        choices=["dsY", "dsP", "dsT", "both", "all"],
        default="all",
        help="Which prefix to reorder: both = dsY + dsP (train), all = dsY + dsP + dsT. "
             "Default: all.",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["all", "correct-labels", "uncorrect-labels", "videos"],
        default="all",
        help=(
            "Which location to use for gap detection. "
            "'all' uses the union (default). "
            "'uncorrect-labels' detects gaps only in that location. "
            "Reordering is always applied to ALL locations that have the affected IDs."
        ),
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help=(
            "Audit uncorrect-labels folders: check that files inside each folder "
            "have the correct prefix based on the folder name. Fixes mismatches "
            "from interrupted renames."
        ),
    )

    args = parser.parse_args()

    if args.dry_run:
        print("\n*** DRY RUN — no files will be modified ***\n")

    if args.audit:
        audit_uncorrect_labels(args.dry_run)
        print(f"\n{'#'*60}")
        print(f"  {'DRY RUN complete — no changes made.' if args.dry_run else 'Audit done.'}")
        print(f"{'#'*60}\n")
        return

    source_label = args.source if args.source != "all" else "all locations"
    print(f"Scanning {source_label} for ID gaps...")

    if args.prefix in ("dsY", "both", "all"):
        process_prefix("dsY", args.dry_run, args.source)

    if args.prefix in ("dsP", "both", "all"):
        process_prefix("dsP", args.dry_run, args.source)

    if args.prefix in ("dsT", "all"):
        process_prefix("dsT", args.dry_run, args.source)

    print(f"\n{'#'*60}")
    print(f"  {'DRY RUN complete — no changes made.' if args.dry_run else 'All done.'}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
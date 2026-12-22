#!/usr/bin/env python3
"""
Move the dataset to the train/test layout, once per machine: the old
correct-labels/ and uncorrect-labels/ contents move into their train/ folder.

Usage examples
--------------
# Show what it would do, changing nothing
python Auxiliar/Datasets/migrate_test_split.py --dry-run

# Migrate (asks before moving anything)
python Auxiliar/Datasets/migrate_test_split.py

# Migrate a dataset root other than Dataset/
python Auxiliar/Datasets/migrate_test_split.py --dataset-dir D:/Dataset

Notes
-----
Before:                                   After:
  Dataset/labeled/correct-labels/           Dataset/labeled/correct-labels/
      images/ labels/                           train/images/ train/labels/ train/sources.json
                                                test/images/  test/labels/
  Dataset/labeled/uncorrect-labels/         Dataset/labeled/uncorrect-labels/
      video N/ public N/                        train/video N/ train/public N/
                                                test/          (the 'source N' folders go here)

Nothing is renamed or rewritten: the same files move one folder down, so the
runs trained before keep working (their train/val lists are translated by
project_paths.relocate_dataset_path). Also:

  - the Ultralytics *.cache files of the pool are deleted: they hold absolute
    paths of the old layout and Ultralytics rebuilds them on the next run;
  - every public source of the train split gets the classes.json
    label_converter.py now reads, with the map that was hard-coded for it
    (dsP0: 0 -> ship; dsP1: 0..3 -> ship). A class its labels use that the
    old map did not list was silently dropped; it is written as drop_box, so
    the conversion stays the same;
  - correct-labels/train/sources.json records each train source's folder and
    class map.

Run it with no training job running on the machine: a job reads the pool
until it ends. Parts already migrated are skipped, so it can run again.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import project_paths as paths  # noqa: E402
from dataset_names import uncorrect_label_sources  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_converter as lc  # noqa: E402

# The maps label_converter.py had hard-coded before the split, by position
LEGACY_PUBLIC_MAPS = {
    "dsP0": {"0": "ship"},
    "dsP1": {str(i): "ship" for i in range(4)},
}


def plan_correct_labels(root):
    """[(what, src, dst)] to move correct-labels/<x> into correct-labels/train/."""
    steps = []
    train = root / "train"
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if child.name in paths.SPLITS:
            continue
        if child.suffix == ".cache":
            steps.append(("delete", child, None))
        else:
            steps.append(("move", child, train / child.name))
    return steps


def plan_uncorrect_labels(root):
    """[(what, src, dst)] to move every source folder into uncorrect-labels/train/."""
    if not root.is_dir():
        return []
    return [("move", child, root / "train" / child.name)
            for child in sorted(root.iterdir()) if child.name not in paths.SPLITS]


def class_map_plan(train_dir):
    """[(source_id, folder, classes)] of the train public sources without classes.json."""
    plan = []
    if not train_dir.is_dir():
        return plan
    for source_id, folder in uncorrect_label_sources(train_dir, "train"):
        if lc.is_video(source_id) or (folder / lc.CLASSES_FILE).exists():
            continue
        legacy = LEGACY_PUBLIC_MAPS.get(source_id)
        if legacy is None:
            plan.append((source_id, folder, None))   # never had a map: label_converter asks
            continue
        found = lc.classes_in(folder / "labels")
        classes = {c: legacy.get(c, "drop_box") for c in sorted(set(found) | set(legacy),
                                                                  key=lambda k: (len(k), k))}
        plan.append((source_id, folder, classes))
    return plan


def main():
    """Plan and apply the layout move, then the class maps and sources.json."""
    parser = argparse.ArgumentParser(description="Move the dataset to the train/test layout.")
    parser.add_argument("--dry-run", action="store_true", help="Only show what it would do")
    parser.add_argument("--dataset-dir", type=Path, default=paths.DATASET_DIR,
                        help=f"Dataset root (default: {paths.DATASET_DIR})")
    args = parser.parse_args()

    labeled = args.dataset_dir / "labeled"
    correct_root = labeled / "correct-labels"
    uncorrect_root = labeled / "uncorrect-labels"

    moves = plan_correct_labels(correct_root) + plan_uncorrect_labels(uncorrect_root)
    print(f"Dataset: {args.dataset_dir}\n")
    if moves:
        print("Layout:")
        for what, src, dst in moves:
            target = "" if dst is None else f" -> {dst.relative_to(labeled).as_posix()}"
            print(f"  {what:<6} {src.relative_to(labeled).as_posix()}{target}")
    else:
        print("Layout: already train/test.")
    new_dirs = [correct_root / s / sub for s in paths.SPLITS for sub in ("images", "labels")]
    if uncorrect_root.is_dir() or moves:
        new_dirs += [uncorrect_root / s for s in paths.SPLITS]
    # Not the ones a move creates (its destination and the folders above it)
    made_by_moves = {p for _, _, dst in moves if dst for p in (dst, *dst.parents)}
    new_dirs = [d for d in new_dirs if not d.exists() and d not in made_by_moves]
    for d in new_dirs:
        print(f"  create {d.relative_to(labeled).as_posix()}/")

    if args.dry_run:
        # The source folders, wherever they are now (before or after the move)
        here = uncorrect_root / "train" if (uncorrect_root / "train").is_dir() else uncorrect_root
        plan = class_map_plan(here) if here.is_dir() else []
        if plan:
            print("\nClass maps (classes.json):")
        for source_id, folder, classes in plan:
            print(f"  {source_id} ('{folder.name}'): "
                  + ("no previous map; label_converter.py will ask" if classes is None
                     else f"write {classes}"))
        print("\nDry run: nothing changed.")
        return 0

    if moves or new_dirs:
        answer = input("\nMove the dataset to this layout? No training job may be running. [y/N]: ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Nothing changed.")
            return 1
        for what, src, dst in moves:
            if what == "delete":
                src.unlink()
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    raise SystemExit(f"{dst} already exists: move {src} by hand")
                shutil.move(str(src), str(dst))
        for d in new_dirs:
            d.mkdir(parents=True, exist_ok=True)
        print("Layout done.")

    # ---- class maps of the train public sources --------------------------
    train_uncorrect = uncorrect_root / "train"
    plan = class_map_plan(train_uncorrect)
    for source_id, folder, classes in plan:
        if classes is None:
            print(f"  {source_id} ('{folder.name}'): no previous map; "
                  f"label_converter.py will ask for it")
            continue
        payload = {"classes": classes}
        names = lc.class_names(folder)
        if names:
            payload["names"] = names
        payload["note"] = lc.CLASSES_NOTE
        (folder / lc.CLASSES_FILE).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"  {source_id} ('{folder.name}'): wrote {lc.CLASSES_FILE} {classes}")

    # ---- the record of the converted train sources ------------------------
    record = correct_root / "train" / lc.SOURCES_FILE
    if train_uncorrect.is_dir() and not record.exists():
        sources = uncorrect_label_sources(train_uncorrect, "train")
        lc.record_sources(correct_root / "train", sources, list(range(len(sources))))
        print(f"  wrote {record.relative_to(labeled).as_posix()} ({len(sources)} sources)")

    print("\nDone. Training reads Dataset/labeled/correct-labels/train from now on.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Undo label_converter.py: return the images of correct-labels to their
uncorrect-labels folder and remove the converted labels.

Usage examples
--------------
# Return every train source
python Auxiliar/Datasets/return_sources.py

# Return one source, by ID...
python Auxiliar/Datasets/return_sources.py --source dsY2

# ...or by its folder name (several can be given)
python Auxiliar/Datasets/return_sources.py --source "video 3" dsP1

# Return the test sources of a dataset root other than Dataset/
python Auxiliar/Datasets/return_sources.py --split test --dataset-dir D:/Dataset

Notes
-----
Each split on its own: correct-labels/<split> goes back to
uncorrect-labels/<split>.

Each image goes back to the folder its prefix names (dsY2 -> the third video
folder, see dataset_names.uncorrect_label_sources) with its scene number
removed ('dsY2-1_x.jpg' -> 'dsY2_x.jpg'). The labels in correct-labels are
deleted, not moved: the originals never left uncorrect-labels. The sources
returned are also removed from correct-labels/<split>/sources.json.

Without --source, correct-labels/<split>/images is removed if it ends up
empty and correct-labels/<split>/labels is deleted whole, except the labels of
images left in place (unknown prefix). With --source, only the selected
sources' images and labels are touched; the folders are removed only if
nothing else is left in them.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import project_paths as paths  # noqa: E402
from dataset_names import select_sources, uncorrect_label_sources  # noqa: E402


def source_prefix(stem):
    """'dsY2-1_x' -> ('dsY2_x', 'dsY2_'); the prefix is None if it has none."""
    # Clean up the scene number if it exists (e.g., dsY2-1_ -> dsY2_)
    orig_stem = re.sub(r'(ds[YPT]?\d+)-\d+_', r'\1_', stem)
    # Extract the exact prefix (e.g., dsY2_)
    match_prefix = re.match(r'(ds[YPT]?\d+_)', orig_stem)
    return orig_stem, (match_prefix.group(1) if match_prefix else None)


def parse_args(argv=None):
    """Parse the CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Return correct-labels images to their uncorrect-labels folder.")
    parser.add_argument("--split", choices=paths.SPLITS, default="train",
                        help="Which split to return (default: train)")
    parser.add_argument("--source", nargs="+", default=None, metavar="SOURCE",
                        help="Only these sources: an ID (dsY2, dsP0, dsT1) or a folder "
                             "name ('video 3'). Default: every source of the split")
    parser.add_argument("--dataset-dir", type=Path, default=paths.DATASET_DIR,
                        help=f"Dataset root (default: {paths.DATASET_DIR})")
    return parser.parse_args(argv)


def main(argv=None):
    """Move the images back, delete the labels and update sources.json."""
    args = parse_args(argv)
    base = args.dataset_dir
    path_uncorrect_labels = (base / "labeled" / "uncorrect-labels" / args.split).resolve()
    correct_labels = base / "labeled" / "correct-labels" / args.split
    if not path_uncorrect_labels.is_dir():
        raise SystemExit(f"{path_uncorrect_labels} does not exist")

    # --- 1. FOLDER SEPARATION ---
    sources = uncorrect_label_sources(path_uncorrect_labels, args.split)
    all_sorted_folders = [folder for _, folder in sources]

    imgs_dir = correct_labels / 'images'
    labels_dir = correct_labels / 'labels'

    dataset_imgs_paths = [d / "images" for d in all_sorted_folders]

    prefixes = [f"{source_id}_" for source_id, _ in sources]

    wanted = None
    if args.source:
        chosen = select_sources(sources, args.source)
        wanted = {f"{s}_" for s in chosen}
        print("Sources: " + ", ".join(f"{s} ('{f.name}')" for s, f in sources if s in chosen))

    if imgs_dir.exists():
        list_img = list(imgs_dir.iterdir())
        if wanted is not None:
            list_img = [img for img in list_img if source_prefix(img.stem)[1] in wanted]
        print(f"Amount of images processed to return: {len(list_img)}")
        for img in list_img:
            if not img.is_file():
                continue

            orig_stem, img_prefix = source_prefix(img.stem)

            if img_prefix:
                # Find the index of this prefix in our original list
                if img_prefix in prefixes:
                    folder_idx = prefixes.index(img_prefix)
                    dest = dataset_imgs_paths[folder_idx] / f"{orig_stem}{img.suffix}"

                    if dest.exists():
                        dest.unlink()

                    img.rename(dest)
                else:
                    print(f"No uncorrect-labels/{args.split} folder for prefix "
                          f"'{img_prefix}', left in place: {img.name}")
            else:
                print(f"Could not determine the origin of: {img.name}")

        # Final cleanup (with --source, only if no other source is left)
        if wanted is None or not any(imgs_dir.iterdir()):
            try:
                imgs_dir.rmdir()
                print(f"Directory '{imgs_dir}' deleted.")
            except OSError as e:
                print(f"Could not delete '{imgs_dir}': {e}")

    # Images left in place (unknown prefix) keep their labels
    kept_stems = ({p.stem for p in imgs_dir.iterdir() if p.is_file()}
                  if imgs_dir.exists() else set())

    if labels_dir.exists() and labels_dir.is_dir():
        if wanted is None and kept_stems:
            removed = 0
            for lbl in labels_dir.iterdir():
                if lbl.is_file() and lbl.stem not in kept_stems:
                    lbl.unlink()
                    removed += 1
            print(f"Labels deleted from '{labels_dir}': {removed} "
                  f"(kept the labels of the {len(kept_stems)} images left in place)")
        elif wanted is None:
            try:
                shutil.rmtree(labels_dir)
                print(f"Directory '{labels_dir}' and its contents deleted.")
            except OSError as e:
                print(f"Error deleting directory '{labels_dir}': {e}")
        else:
            removed = 0
            for lbl in labels_dir.iterdir():
                if lbl.is_file() and source_prefix(lbl.stem)[1] in wanted:
                    lbl.unlink()
                    removed += 1
            print(f"Labels of the selected sources deleted from '{labels_dir}': {removed}")
            if not any(labels_dir.iterdir()):
                labels_dir.rmdir()
                print(f"Directory '{labels_dir}' deleted.")

    # The record label_converter.py keeps of the converted sources
    record = correct_labels / "sources.json"
    if record.exists():
        kept = {} if wanted is None else {
            s: v for s, v in json.loads(record.read_text(encoding="utf-8")).items()
            if f"{s}_" not in wanted}
        if kept:
            record.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
        else:
            record.unlink()


if __name__ == "__main__":
    main()

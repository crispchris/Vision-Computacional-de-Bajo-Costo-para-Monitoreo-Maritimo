"""
Adapt the uncorrect-labels sources to the project scheme and move them into
correct-labels: prefix every file with its source ID, map the classes to the
project's single 'ship' class, move them and split video frames into scenes.

Usage examples
--------------
# Convert every train source
python Auxiliar/Datasets/label_converter.py

# Convert one source, by ID...
python Auxiliar/Datasets/label_converter.py --source dsY2

# ...or by its folder name
python Auxiliar/Datasets/label_converter.py --source "video 3"

# Convert several sources at once
python Auxiliar/Datasets/label_converter.py --source dsY2 dsP1

# Convert the test sources, with a looser near-copy threshold in the duplicate check
python Auxiliar/Datasets/label_converter.py --split test --min-similarity 0.9

# Convert one test source without the duplicate check, on another dataset root
python Auxiliar/Datasets/label_converter.py --split test --source dsT1 --no-duplicate-check --dataset-dir D:/Dataset

Notes
-----
Each split is converted on its own: uncorrect-labels/<split> goes into
correct-labels/<split>. Train sources are 'video N' (dsY) and 'public N'
(dsP); test sources are 'source N' (dsT), whatever their origin.

Before touching any file, every selected source needs a class map:
  - video sources (dsY) use the fixed one: 0 ship, 1 discard the image,
    2 scene change;
  - every other source reads the classes.json in its folder. If it has none,
    or its labels use a class the file does not list, the script asks what to
    do with each such class (showing its box and image counts, and its name
    from the folder's Roboflow data.yaml when there is one) and saves the
    answers there. Ctrl+C during the questions leaves the dataset untouched.

Then, still before touching any file, duplicates.py looks for copies of the
selected sources' images (exact, or the same picture re-encoded, resized,
flipped or rotated) in the other split, in the other sources of the same
split and, for test sources, inside each source. It prints what it finds and
writes every pair to Dataset/labeled/duplicates_<split>.tsv; if an image is
also in the other split it asks before converting (--no-duplicate-check
skips it, --min-similarity tunes it).

Steps, for each selected source:
  1. Name its folder: train video folders sorted by N are dsY0, dsY1, ... and
     the rest dsP0, dsP1, ...; test folders sorted by N are dsT0, dsT1, ...
     (dataset_names.uncorrect_label_sources). The IDs come from ALL the
     folders of the split, so --source dsY2 still means the third video.
  2. Prefix its images and labels with the ID ('dsY2_'), in place. Asks first
     whether to strip IDs a file already has.
  3. Create an empty label for each image without one (background).
  4. Map its classes into a temporary Dataset/_labeling/ folder. A label with a
     class mapped to '1' is dropped whole; class '2' marks a scene change.
  5. Count the classes.
  6. Move the images that kept a label to correct-labels/<split>/images. If
     any of those images or labels already exists in correct-labels/<split>,
     it stops before moving anything (deleting _labeling) and lists them.
  7. Move the mapped labels to correct-labels/<split>/labels, delete _labeling
     and record each source's folder and class map in
     correct-labels/<split>/sources.json.
  8. Split into scenes: 'dsY2_x' becomes 'dsY2-<scene>_x', the scene number
     going up at every label with a class 2 (whose class-2 lines are removed).
     With --source, only the selected sources are segmented.

The original labels stay in uncorrect-labels; return_sources.py undoes the
move (images back, correct-labels/<split>/labels removed).
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import project_paths as paths  # noqa: E402
from dataset_names import (  # noqa: E402
    IMAGE_SUFFIXES as img_extensions, select_sources, uncorrect_label_sources,
)

# An ID a file name may already start with: ds, dsY, dsP or dsT, with or
# without a scene ('dsY2_', 'dsY2-3_')
id_pattern = r'^ds[YPT]?[\d\-]+_'

MAP_Y = {'0': '0', '1': '1', '2': '2'}  # every video folder

# ---------------------------------------------------------------------------
# Class maps of the non-video sources (classes.json in each source folder)
# ---------------------------------------------------------------------------

CLASSES_FILE = "classes.json"
SOURCES_FILE = "sources.json"
# What classes.json can say about a class, and the code step 4 applies for it
ACTIONS = {"ship": "0", "drop_box": "e", "discard_image": "1"}
ANSWERS = {"s": "ship", "d": "drop_box", "x": "discard_image"}
CLASSES_NOTE = ("label_converter.py class map: ship -> the box becomes class 0 (ship); "
                "drop_box -> the box is removed; discard_image -> the whole image is "
                "left out of correct-labels")
VIDEO_NOTE = "video source, fixed map: 0 ship, 1 discard the image, 2 scene change"


def is_video(source_id):
    """Whether the source is a video (dsY), which uses the fixed MAP_Y."""
    return source_id.startswith("dsY")


def classes_in(label_dir):
    """{class: [boxes, images]} of the labels in label_dir."""
    found = {}
    if not label_dir.is_dir():
        return found
    for txt in label_dir.glob("*.txt"):
        seen = set()
        for line in txt.read_text().splitlines():
            parts = line.split()
            if parts:
                found.setdefault(parts[0], [0, 0])[0] += 1
                seen.add(parts[0])
        for c in seen:
            found[c][1] += 1
    return found


def class_names(folder):
    """{class: name} from the source's Roboflow data.yaml, if it has one."""
    data = folder / "data.yaml"
    if not data.exists():
        return {}
    try:
        import yaml
        names = (yaml.safe_load(data.read_text(encoding="utf-8")) or {}).get("names")
    except Exception:  # noqa: BLE001  (a malformed data.yaml only loses the names)
        return {}
    if isinstance(names, list):
        return {str(i): str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        return {str(k): str(v) for k, v in names.items()}
    return {}


def read_class_map(folder):
    """The 'classes' of the folder's classes.json ({} if it has none), validated."""
    path = folder / CLASSES_FILE
    if not path.exists():
        return {}
    try:
        classes = json.loads(path.read_text(encoding="utf-8")).get("classes", {})
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path} is not valid JSON: {e}")
    bad = {c: a for c, a in classes.items() if a not in ACTIONS}
    if bad:
        raise SystemExit(f"{path}: unknown action(s) {bad}; valid: {', '.join(ACTIONS)}")
    return classes


def ask_class_map(source_id, folder, classes, missing, found):
    """Ask what to do with each class in `missing`; returns `classes` completed."""
    names = class_names(folder)
    print(f"\n{source_id} ('{folder.name}'): "
          f"{'no ' + CLASSES_FILE if not classes else 'classes not in its ' + CLASSES_FILE}")
    for c in sorted(missing, key=lambda k: (len(k), k)):
        boxes, images = found[c]
        name = f" '{names[c]}'" if c in names else ""
        while True:
            answer = input(f"  class {c}{name}: {boxes} boxes in {images} images -> "
                           f"[s]hip / [d]rop box / [x] discard image: ").strip().lower()
            if answer in ANSWERS:
                classes[c] = ANSWERS[answer]
                break
            print("  answer s, d or x")
    payload = {"classes": dict(sorted(classes.items(), key=lambda kv: (len(kv[0]), kv[0])))}
    if names:
        payload["names"] = names
    payload["note"] = CLASSES_NOTE
    (folder / CLASSES_FILE).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"  saved {folder / CLASSES_FILE}")
    return classes


def resolve_class_maps(sources, selected, label_dirs):
    """{index: conversion dict} for every selected source, asking for the
    classes a non-video source's classes.json does not cover. Runs before any
    file of the dataset is touched."""
    conversion = {}
    for idx in selected:
        source_id, folder = sources[idx]
        if is_video(source_id):
            conversion[idx] = MAP_Y
            continue
        classes = read_class_map(folder)
        found = classes_in(label_dirs[idx])
        missing = set(found) - set(classes)
        if missing:
            classes = ask_class_map(source_id, folder, classes, missing, found)
        conversion[idx] = {c: ACTIONS[a] for c, a in classes.items()}
    return conversion


def record_sources(split_dir, sources, selected):
    """Add the selected sources (folder and class map) to <split>/sources.json."""
    path = split_dir / SOURCES_FILE
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for idx in selected:
        source_id, folder = sources[idx]
        record[source_id] = {
            "folder": folder.name,
            "classes": VIDEO_NOTE if is_video(source_id) else read_class_map(folder),
        }
    split_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(record.items())), indent=2) + "\n", encoding="utf-8")


def parse_args(argv=None):
    """Parse the CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Prefix, map and move uncorrect-labels sources into correct-labels.")
    parser.add_argument("--split", choices=paths.SPLITS, default="train",
                        help="Which split to convert (default: train)")
    parser.add_argument("--source", nargs="+", default=None, metavar="SOURCE",
                        help="Only these sources: an ID (dsY2, dsP0, dsT1) or a folder name "
                             "('video 3'). Default: every source of the split")
    parser.add_argument("--dataset-dir", type=Path, default=paths.DATASET_DIR,
                        help=f"Dataset root (default: {paths.DATASET_DIR})")
    parser.add_argument("--min-similarity", type=float, default=None, metavar="S",
                        help="Similarity (-1..1) from which two images count as near copies "
                             "in the duplicate check (default: duplicates.py's)")
    parser.add_argument("--no-duplicate-check", action="store_true",
                        help="Skip looking for copies of these images in the other split")
    return parser.parse_args(argv)


def main(argv=None):
    """Run the conversion steps on the selected sources of the split."""
    args = parse_args(argv)
    base = args.dataset_dir
    path_uncorrect_labels = (base / "labeled" / "uncorrect-labels" / args.split).resolve()
    correct_labels = base / "labeled" / "correct-labels" / args.split
    if not path_uncorrect_labels.is_dir():
        raise SystemExit(f"{path_uncorrect_labels} does not exist")

    # --- 1. FOLDER SEPARATION ---
    sources = uncorrect_label_sources(path_uncorrect_labels, args.split)
    all_sorted_folders = [folder for _, folder in sources]

    # Each source folder holds its labels/ and images/ directly
    datasets_labeling_paths = [d / "labels" for d in all_sorted_folders]
    dataset_imgs_paths = [d / "images" for d in all_sorted_folders]

    # Parallel list of prefixes
    prefixes = [f"{source_id}_" for source_id, _ in sources]

    # The sources this run touches, as indexes into the lists above
    if args.source:
        wanted = select_sources(sources, args.source)
        selected = [i for i, (source_id, _) in enumerate(sources) if source_id in wanted]
        print("Sources: " + ", ".join(f"{sources[i][0]} ('{sources[i][1].name}')"
                                       for i in selected))
    else:
        selected = list(range(len(sources)))

    # Every class map first: the questions happen before any file moves
    class_conversion = resolve_class_maps(sources, selected, datasets_labeling_paths)

    # Copies of these images in the other split (a test image the models
    # trained on, or the other way round), also before any file moves
    if not args.no_duplicate_check:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import duplicates  # numpy + Pillow: only loaded when converting

        min_similarity = (duplicates.DEFAULT_MIN_SIMILARITY if args.min_similarity is None
                          else args.min_similarity)
        report = duplicates.check_sources(base / "labeled", args.split, sources, selected,
                                          min_similarity)
        if report.other_split_total:
            other = "train" if args.split == "test" else "test"
            answer = input(f"\n{report.other_split_total} image(s) of these sources also appear "
                           f"in the {other} split (every pair in {report.path.name}). "
                           f"Convert anyway? [y/N]: ").strip().lower()
            if answer not in ("y", "yes"):
                raise SystemExit("Nothing converted. Take those images out of the source "
                                 "folder and run again (or pass --no-duplicate-check).")

    rename_files = 0

    # --- 2. RENAMING ORIGINAL FILES ---
    reset_input = input("Do you want to reset and remove previous IDs (dsX_, dsX-Y_) from files? (y/n): ").strip().lower()
    reset_ids = (reset_input == 'y')

    for idx in selected:
        label_dir, img_dir = datasets_labeling_paths[idx], dataset_imgs_paths[idx]
        pre_name = prefixes[idx]

        if label_dir.exists():
            for txt_file in label_dir.glob('*.txt'):
                has_old_id = bool(re.match(id_pattern, txt_file.name))

                if has_old_id and not reset_ids:
                    continue

                clean_name = re.sub(id_pattern, '', txt_file.name)
                new_name = pre_name + clean_name

                # Only rename if there is a real change
                if txt_file.name != new_name:
                    txt_file.rename(label_dir / new_name)
                    rename_files += 1

        if img_dir.exists():
            for img_file in img_dir.iterdir():
                if img_file.suffix.lower() in img_extensions:
                    has_old_id = bool(re.match(id_pattern, img_file.name))
                    if has_old_id and not reset_ids:
                        continue

                    clean_name = re.sub(id_pattern, '', img_file.name)
                    new_name = pre_name + clean_name

                    if img_file.name != new_name:
                        img_file.rename(img_dir / new_name)
                        rename_files += 1

    print(f"Renaming completed. {rename_files} files were modified directly in their original folders.")

    # --- 3. EMPTY LABELS GENERATION ---
    empty_labels_created = 0

    for idx in selected:
        label_dir, img_dir = datasets_labeling_paths[idx], dataset_imgs_paths[idx]
        if img_dir.exists():
            label_dir.mkdir(parents=True, exist_ok=True)

            for img_file in img_dir.iterdir():
                if img_file.suffix.lower() in img_extensions:
                    base_name = img_file.stem
                    expected_label_path = label_dir / f"{base_name}.txt"

                    if not expected_label_path.exists():
                        with open(expected_label_path, 'w'):
                            pass
                        empty_labels_created += 1

    print(f"Generation completed. {empty_labels_created} empty .txt files were created.")

    # --- 4. CLASS MAPPING AND CONVERSION ---
    # class_conversion[idx]: the map resolve_class_maps() built for each source

    labeling_dir = base / '_labeling'
    labeling_dir.mkdir(parents=True, exist_ok=True)

    label_file_amount = 0

    # Generation of the temporary _labeling folder applying the map
    for idx in selected:
        for file in datasets_labeling_paths[idx].iterdir():
            if file.suffix == '.txt':
                output_filename = labeling_dir / file.name
                erase_file = False
                with open(file, 'r') as src_file, open(output_filename, 'w') as dst_file:
                    for line in src_file:
                        annotation = line.strip().split()

                        if not annotation:
                            continue

                        original_class = annotation[0]
                        conversion_dict = class_conversion[idx]  # Gets the corresponding map

                        if original_class in conversion_dict:
                            new_class = conversion_dict[original_class]
                            if new_class == '1':
                                erase_file = True
                                break

                            if new_class == 'e':
                                continue

                            annotation[0] = new_class
                            output_line = ' '.join(annotation) + '\n'
                            dst_file.write(output_line)

                if erase_file and output_filename.exists():
                    output_filename.unlink()
                else:
                    label_file_amount += 1

    print(f"Total amount of label files: {label_file_amount}")

    # --- 5. CLASS COUNTING ---
    count = [0, 0, 0]
    for labeling in labeling_dir.iterdir():
        with open(labeling, 'r') as f:
            lines = f.readlines()
            for line in lines:
                annotation = line.strip().split()
                if annotation:
                    # Ensure we don't go out of bounds if there are classes > 2
                    class_idx = int(annotation[0])
                    if class_idx < len(count):
                        count[class_idx] += 1

    print(f"Class distribution (0, 1, 2): {count}")

    # --- 6. MOVE IMAGES TO CORRECT-LABELS ---
    imgs_dir = correct_labels / 'images'
    labels_dir = correct_labels / 'labels'

    labeling_files = list(labeling_dir.glob('*.txt'))
    approved_file_names = {f.stem for f in labeling_files}

    # Before anything moves: a label or image already in correct-labels under
    # the same name would be skipped (and its label lost with _labeling) or
    # stop the move half-way, splitting image/label pairs across folders
    collisions = [labels_dir / f.name for f in labeling_files if (labels_dir / f.name).exists()]
    for idx in selected:
        collisions += [imgs_dir / file.name for file in dataset_imgs_paths[idx].iterdir()
                       if file.stem in approved_file_names and (imgs_dir / file.name).exists()]
    if collisions:
        shutil.rmtree(labeling_dir)
        shown = "\n".join(f"  {c}" for c in collisions[:10])
        more = f"\n  ... and {len(collisions) - 10} more" if len(collisions) > 10 else ""
        raise SystemExit(f"{len(collisions)} file(s) already exist in correct-labels/{args.split}:\n"
                         f"{shown}{more}\nNothing was moved. Remove or rename them "
                         f"(return_sources.py undoes a previous conversion) and run again.")

    imgs_dir.mkdir(parents=True, exist_ok=True)
    moved_images = 0
    for idx in selected:
        for file in dataset_imgs_paths[idx].iterdir():
            if file.stem in approved_file_names:
                shutil.move(str(file), str(imgs_dir))
                moved_images += 1

    print(f"Images moved to correct-labels: {moved_images}")
    print(f"Total in images directory: {len(list(imgs_dir.iterdir()))}")

    # --- 7. MOVE LABELS AND CLEAN UP TEMPORARY FILES ---
    empty_files = 0
    labels_dir.mkdir(parents=True, exist_ok=True)

    adapted_lbls = list(labeling_dir.glob('*.txt'))

    for lbl in adapted_lbls:
        output = labels_dir / lbl.name
        if not output.exists():
            shutil.move(str(lbl), str(labels_dir))
        else:
            print(f"Skipping: '{lbl.name}' already exists in destination.")

    # Cleanup of the temporary _labeling folder
    try:
        if labeling_dir.exists() and labeling_dir.is_dir():
            shutil.rmtree(labeling_dir)
            print(f"Directory '{labeling_dir}' and all its contents deleted.")
    except OSError as e:
        print(f"Error deleting directory '{labeling_dir}': {e}")

    record_sources(correct_labels, sources, selected)

    # Count resulting empty files
    for file in labels_dir.iterdir():
        if file.stat().st_size == 0:
            empty_files += 1
    print(f"Empty label files in correct-labels: {empty_files}")

    # --- 8. SCENE SEGMENTATION ---
    images_dir = imgs_dir
    segment = {prefixes[i][:-1] for i in selected}  # 'dsY2_' -> 'dsY2'

    scene_counters = {}
    # Image of each stem, whatever the case of its extension ('.JPG' too)
    images_by_stem = {f.stem: f for f in images_dir.iterdir()
                      if f.suffix.lower() in img_extensions}

    for lbl_file in sorted(labels_dir.glob('*.txt')):
        # A name not yet split into scenes: '<ds, dsY, dsP or dsT ID>_<rest>'
        m =re.match(r'(ds[YPT]?\d+)_(.+)', lbl_file.stem)
        if not m:
            continue

        prefix, rest = m.group(1), m.group(2)
        # With --source, the other sources' unsegmented labels are left alone
        if args.source and prefix not in segment:
            continue
        scene_counters.setdefault(prefix, 0)

        content = lbl_file.read_text()
        lines = content.splitlines()
        rest_lines = []
        bumped = False

        for line in lines:
            parts = line.strip().split()
            if parts and parts[0] == '2':
                bumped = True
            else:
                rest_lines.append(line)

        if bumped:
            scene_counters[prefix] += 1

        scene = scene_counters[prefix]
        old_stem = lbl_file.stem
        new_stem = f'{prefix}-{scene}_{rest}'

        # Check both targets before renaming either, so a clash never leaves
        # the image under the new name and its label under the old one
        old_img = images_by_stem.get(old_stem)
        new_lbl_path = labels_dir / f'{new_stem}.txt'
        new_img_path = (images_dir / f'{new_stem}{old_img.suffix}'
                        if old_img is not None else None)

        if new_lbl_path.exists() or (new_img_path is not None and new_img_path.exists()):
            clash = new_lbl_path if new_lbl_path.exists() else new_img_path
            print(f"Skipping {old_stem}: {clash.name} already exists.")
            continue

        # Rename the corresponding image, then the label
        if old_img is not None:
            old_img.rename(new_img_path)
        lbl_file.rename(new_lbl_path)

        # Overwrite without the '2's
        if bumped:
            if rest_lines:
                new_lbl_path.write_text('\n'.join(rest_lines) + '\n')
            else:
                new_lbl_path.write_text('')

    print('Scene segmentation completed.')


if __name__ == "__main__":
    main()

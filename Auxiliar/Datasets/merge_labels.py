#!/usr/bin/env python3
"""
Merge the .txt label files of two folders into an output folder. Files with
the same name get their contents combined (A's lines, then B's); files unique
to either folder are copied as-is.

Usage examples
--------------
# Interactive: pick folders A and B and the output path from prompts
python Auxiliar/Datasets/merge_labels.py

# Non-interactive: merge two label folders into a third one
python Auxiliar/Datasets/merge_labels.py --folder-a "Dataset/labeled/uncorrect-labels/train/video 3/labels" --folder-b "Dataset/unlabeled/video 3/labels" --output Dataset/labeled/merged_output/labels

Notes
-----
The non-interactive mode needs all three of --folder-a, --folder-b and
--output; with any of them missing the script falls back to the interactive
mode. The interactive picker offers the folders of uncorrect-labels/<split>,
unlabeled and correct-labels/<split>, and defaults the output to
Dataset/labeled/merged_output/labels.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
from project_paths import (  # noqa: E402
    MERGED_OUTPUT_DIR, UNLABELED_DIR, correct_labels_dir, uncorrect_labels_dir,
)

LOCATIONS = {
    "uncorrect-labels/train": uncorrect_labels_dir("train"),
    "uncorrect-labels/test":  uncorrect_labels_dir("test"),
    "unlabeled":              UNLABELED_DIR,
    "correct-labels/train":   correct_labels_dir("train"),
    "correct-labels/test":    correct_labels_dir("test"),
}


def list_subfolders(base: Path) -> list[Path]:
    """Lists subfolders sorted by type and number."""
    if not base.exists():
        return []
    folders = [d for d in base.iterdir() if d.is_dir()]

    def sort_key(p):
        """Video folders first, then by the first number in the name."""
        m =re.search(r'(\d+)', p.name)
        prefix = 0 if "video" in p.name.lower() else 1
        return (prefix, int(m.group(1)) if m else 999)

    return sorted(folders, key=sort_key)


def list_inner_options(folder: Path) -> list[Path]:
    """Lists the non-empty inner directories (labels/, images/), or the folder itself if none."""
    options = []
    for name in ("labels", "images"):
        sub = folder / name
        if sub.exists() and any(sub.iterdir()):
            options.append(sub)
    if not options:
        options.append(folder)
    return options


def pick_folder(label: str) -> Path:
    """Interactive folder picker: location, then folder, then labels/ or images/."""
    print(f"\n  Where is {label}?")
    loc_keys = list(LOCATIONS.keys())
    for i, key in enumerate(loc_keys):
        exists = "+" if LOCATIONS[key].exists() else "-"
        print(f"    [{i}] {key} [{exists}]")

    choice = input(f"  Choose location [0-{len(loc_keys)-1}]: ").strip()
    try:
        base = LOCATIONS[loc_keys[int(choice)]]
    except (ValueError, IndexError):
        print("  Invalid choice.")
        sys.exit(1)

    if not base.exists():
        print(f"  Error: {base} does not exist.")
        sys.exit(1)

    subfolders = list_subfolders(base)
    if not subfolders:
        print(f"  No subfolders found in {base}")
        sys.exit(1)

    print(f"\n  Available folders in {loc_keys[int(choice)]}:")
    for i, folder in enumerate(subfolders):
        has_labels = (folder / "labels").exists()
        has_images = (folder / "images").exists()
        tags = []
        if has_labels:
            tags.append("labels")
        if has_images:
            tags.append("images")
        tag_str = f" ({', '.join(tags)})" if tags else ""
        print(f"    [{i}] {folder.name}{tag_str}")

    idx = input(f"  Choose folder [0-{len(subfolders)-1}]: ").strip()
    try:
        chosen = subfolders[int(idx)]
    except (ValueError, IndexError):
        print("  Invalid choice.")
        sys.exit(1)

    inner = list_inner_options(chosen)
    if len(inner) == 1:
        return inner[0]

    print(f"\n  Which subfolder in {chosen.name}?")
    for i, p in enumerate(inner):
        n_files = sum(1 for f in p.iterdir() if f.is_file())
        print(f"    [{i}] {p.name}/ ({n_files} files)")

    sub_idx = input(f"  Choose [0-{len(inner)-1}]: ").strip()
    try:
        return inner[int(sub_idx)]
    except (ValueError, IndexError):
        print("  Invalid choice.")
        sys.exit(1)


def merge(folder_a: Path, folder_b: Path, output: Path):
    """Merges txt files from two folders into output."""
    output.mkdir(parents=True, exist_ok=True)

    files_a = {f.name: f for f in folder_a.iterdir() if f.suffix == ".txt"}
    files_b = {f.name: f for f in folder_b.iterdir() if f.suffix == ".txt"}

    all_names = sorted(set(files_a.keys()) | set(files_b.keys()))

    merged_count = 0
    copied_a_count = 0
    copied_b_count = 0

    for name in all_names:
        out_path = output / name

        if name in files_a and name in files_b:
            content_a = files_a[name].read_text(encoding="utf-8").rstrip("\n")
            content_b = files_b[name].read_text(encoding="utf-8").rstrip("\n")

            parts = []
            if content_a:
                parts.append(content_a)
            if content_b:
                parts.append(content_b)

            out_path.write_text("\n".join(parts) + "\n" if parts else "", encoding="utf-8")
            merged_count += 1

        elif name in files_a:
            out_path.write_text(files_a[name].read_text(encoding="utf-8"), encoding="utf-8")
            copied_a_count += 1

        else:
            out_path.write_text(files_b[name].read_text(encoding="utf-8"), encoding="utf-8")
            copied_b_count += 1

    print(f"\n{'='*50}")
    print(f"  Done!")
    print(f"  Folder A: {folder_a}")
    print(f"  Folder B: {folder_b}")
    print(f"  Output:   {output}")
    print(f"{'='*50}")
    print(f"  Merged (both folders): {merged_count}")
    print(f"  Only in folder A:     {copied_a_count}")
    print(f"  Only in folder B:     {copied_b_count}")
    print(f"  Total files:          {len(all_names)}")
    print(f"{'='*50}")


def main():
    """Take the folders from the CLI (or ask for them) and merge."""
    parser = argparse.ArgumentParser(description="Merge txt label files from two folders.")
    parser.add_argument("--folder-a", type=str, default=None, help="First folder (skip interactive)")
    parser.add_argument("--folder-b", type=str, default=None, help="Second folder (skip interactive)")
    parser.add_argument("--output",   type=str, default=None, help="Output folder")

    args = parser.parse_args()

    if args.folder_a and args.folder_b and args.output:
        folder_a = Path(args.folder_a).resolve()
        folder_b = Path(args.folder_b).resolve()
        output   = Path(args.output).resolve()

        for p, name in [(folder_a, "folder-a"), (folder_b, "folder-b")]:
            if not p.exists():
                print(f"[ERROR] {name} not found: {p}")
                sys.exit(1)
    else:
        print("=" * 50)
        print("  Merge Label Files — Interactive Mode")
        print("=" * 50)

        folder_a = pick_folder("Folder A")
        folder_b = pick_folder("Folder B")

        print("\n  Selected:")
        print(f"    A: {folder_a}")
        print(f"    B: {folder_b}")

        default_output = MERGED_OUTPUT_DIR / "labels"
        custom = input(f"\n  Output path [{default_output}]: ").strip()
        output = Path(custom).resolve() if custom else default_output

    merge(folder_a, folder_b, output)


if __name__ == "__main__":
    main()
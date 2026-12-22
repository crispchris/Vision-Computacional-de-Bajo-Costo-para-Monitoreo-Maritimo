"""
Remove every box of one class from the labels of an uncorrect-labels video
folder (uncorrect-labels/train/video N/labels), before label_converter.py.

Usage examples
--------------
# Remove the class 2 boxes from the labels of 'video 5'
python Auxiliar/Datasets/remove_class_UL.py --class-id 2 --video-number 5

Notes
-----
Both --class-id and --video-number are needed; without either the script
only prints a warning; a missing labels folder is an error. Only the .txt
label files are rewritten, in place (no backup);
a label left without boxes becomes empty (background). Only 'video N'
folders of the train split are supported.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import project_paths as paths  # noqa: E402


def main():
    """Rewrite each label of the chosen video folder without the chosen class."""
    parser = argparse.ArgumentParser(
        description="Remove a class of the labels before conversion"
    )
    parser.add_argument(
        "--class-id",
        type=int,
        default=None,
        help="The id of the class you want to remove"
    )
    parser.add_argument(
        "--video-number",
        type=int,
        default=None,
        help="Number of the video you want to remove a class of"
    )

    args = parser.parse_args()

    # The video folders live in the train split
    path_uncorrect_labels = paths.uncorrect_labels_dir("train")

    if args.video_number == None or args.class_id == None:
        print("[WARNING] You have to choose which id and which video you want to remove.")
        sys.exit()
    selected_video_labels = path_uncorrect_labels / f"video {args.video_number}" / "labels"
    print(selected_video_labels.as_posix())
    if not selected_video_labels.is_dir():
        sys.exit(f"[ERROR] Labels folder not found: {selected_video_labels.as_posix()}")
    for label in selected_video_labels.iterdir():
        # Only the .txt label files; anything else in labels/ is left untouched
        if not label.is_file() or label.suffix.lower() != ".txt":
            continue
        lines = label.read_text().splitlines()
        filtered = []
        for line in lines:
            annotation = line.strip().split()
            if not annotation:
                continue
            if int(annotation[0]) != args.class_id:
                filtered.append(line)
        label.write_text('\n'.join(filtered) + '\n' if filtered else '')


if __name__ == "__main__":
    main()
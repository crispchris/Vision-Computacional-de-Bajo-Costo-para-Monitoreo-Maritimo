"""
Download the aerial ship detection dataset (correct-labels) from Hugging
Face, extract each split and print its image/label counts.

Usage examples
--------------
# Download both splits, train and test
python Auxiliar/Datasets/download_dataset.py

# Download only the train split (e.g. on the cluster)
python Auxiliar/Datasets/download_dataset.py --split train

# Download only the test split
python Auxiliar/Datasets/download_dataset.py --split test

Requires:
    - huggingface_hub installed (pip install huggingface_hub)

Notes
-----
The dataset (hf_hub.DATASET) is public, so no token is needed for download.
Each split comes as 'correct-labels-<split>.zip' and lands in
Dataset/labeled/correct-labels/<split>/; the zip is deleted after extraction.
The dataset as it was before the train/test split is the tag
'pre-test-split' of the repo.
"""

import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import hf_hub as hub  # noqa: E402
import project_paths as paths  # noqa: E402

REPO = hub.DATASET
LABELED_DIR = paths.LABELED_DIR


def zip_name(split):
    """Name of a split's zip on the repo: 'correct-labels-<split>.zip'."""
    return f"correct-labels-{split}.zip"


def parse_args():
    """Parse the CLI arguments."""
    parser = argparse.ArgumentParser(description="Download the dataset from Hugging Face")
    parser.add_argument("--split", choices=[*paths.SPLITS, "both"], default="both",
                        help="Which split of correct-labels to download (default: both)")
    return parser.parse_args()


def main():
    """Download, extract and count the selected splits."""
    args = parse_args()
    splits = paths.SPLITS if args.split == "both" else (args.split,)
    print(f"Downloading dataset from '{REPO.id}'...")

    LABELED_DIR.mkdir(parents=True, exist_ok=True)

    patterns = [zip_name(split) for split in splits]

    try:
        snapshot_download(
            repo_id=REPO.id,
            repo_type=REPO.repo_type,
            local_dir=LABELED_DIR,
            allow_patterns=patterns,
        )
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        sys.exit(1)

    print("\nDownload complete! Extracting files...")

    for split in splits:
        zip_path = LABELED_DIR / zip_name(split)

        if not zip_path.exists():
            print(f" -> Warning: Expected '{zip_path.name}' but it was not found.")
            continue

        hub.extract_zip(zip_path, split, paths.correct_labels_dir(split))

        zip_path.unlink()
        print(f" -> '{zip_path.name}' extracted and removed to save space.")

    # Clean up huggingface_hub metadata
    for meta in (LABELED_DIR / ".huggingface", LABELED_DIR / ".cache" / "huggingface"):
        if meta.exists():
            shutil.rmtree(meta)

    # Final count — images and labels separately for verification
    print(f"\nDataset ready at: {paths.CORRECT_LABELS_ROOT}")
    for split in splits:
        split_path = paths.correct_labels_dir(split)
        if split_path.exists():
            images_dir = split_path / "images"
            labels_dir = split_path / "labels"
            images = list(images_dir.rglob("*.*")) if images_dir.exists() else []
            labels = list(labels_dir.rglob("*.*")) if labels_dir.exists() else []
            print(f"  -> 'correct-labels/{split}/': {len(images)} images, {len(labels)} labels")

            if images and labels and len(images) != len(labels):
                print(
                    f"  -> WARNING: image/label count mismatch! "
                    f"({len(images)} images vs {len(labels)} labels)"
                )
        else:
            print(f"  -> Warning: 'correct-labels/{split}/' not found.")


if __name__ == "__main__":
    main()

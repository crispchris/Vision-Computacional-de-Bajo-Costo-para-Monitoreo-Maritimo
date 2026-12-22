"""
Upload the aerial ship detection dataset (correct-labels) to Hugging Face,
one zip per split.

Usage examples
--------------
# Zip and upload both splits, train and test
python Auxiliar/Datasets/upload_dataset.py

# Zip and upload only the test split
python Auxiliar/Datasets/upload_dataset.py --split test

# Zip and upload only the train split
python Auxiliar/Datasets/upload_dataset.py --split train

Requires:
    - huggingface_hub installed (pip install huggingface_hub)
    - HF_TOKEN env var set (or `hf auth login`) with a write access token

What it does:
    - Compresses each Dataset/labeled/correct-labels/<split>/ (images/ +
      labels/) into 'correct-labels-<split>.zip', with '<split>/' as the
      archive root. One zip per split, so changing the test set never
      re-uploads train (and the cluster can download train alone)
    - Uploads it to hf_hub.DATASET (creates the repo if it doesn't exist; the
      repo is private by default). If the repo exists, asks whether to delete
      the old raw 'correct-labels/' folder first (from before the zips)
    - The local zips stay in Dataset/labeled/ after the upload

Notes
-----
The zip of the dataset before the train/test split, 'correct-labels.zip', is
left on the repo; its last version is kept under the tag 'pre-test-split'.
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import hf_hub as hub  # noqa: E402
import project_paths as paths  # noqa: E402

REPO = hub.DATASET
LABELED_DIR = paths.LABELED_DIR
LEGACY_RAW_FOLDER = "correct-labels"   # loose files uploaded before the zips


def zip_name(split):
    """Name of a split's zip on the repo: 'correct-labels-<split>.zip'."""
    return f"correct-labels-{split}.zip"


def parse_args():
    """Parse the CLI arguments."""
    parser = argparse.ArgumentParser(description="Upload the dataset to Hugging Face")
    parser.add_argument("--split", choices=[*paths.SPLITS, "both"], default="both",
                        help="Which split of correct-labels to upload (default: both)")
    return parser.parse_args()


def main():
    """Check the splits, authenticate, then zip and upload each one."""
    args = parse_args()
    splits = paths.SPLITS if args.split == "both" else (args.split,)
    api = HfApi()

    print(f"Preparing dataset '{REPO.id}' for upload...\n")

    for split in splits:
        path = paths.correct_labels_dir(split)
        if not path.is_dir():
            print(f"Error: 'correct-labels/{split}/' not found at {path}")
            sys.exit(1)
        img_dir = path / "images"
        lbl_dir = path / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            print(f"Error: 'correct-labels/{split}/' must contain 'images/' and 'labels/' subdirectories")
            sys.exit(1)
        print(f"  Found 'correct-labels/{split}/':")
        print(f"    images: {len(list(img_dir.iterdir()))}")
        print(f"    labels: {len(list(lbl_dir.iterdir()))}")

    hub.authenticate(api)
    is_new = hub.ensure_repo(api, REPO)

    overwrite_mode = False

    if not is_new:
        # Ask whether to delete the legacy raw folder before uploading the zips
        while True:
            choice = input(
                "\nWhat do you want to do with the existing data on Hugging Face?\n"
                f" [1] CLEAN & UPLOAD ZIP: Delete the old raw '{LEGACY_RAW_FOLDER}/' folder (if any) and upload as .zip.\n"
                " [2] JUST UPLOAD ZIP: Upload/Overwrite the .zip file directly.\n"
                "Enter 1 or 2: "
            ).strip()

            if choice == '1':
                overwrite_mode = True
                print("\nSelected: CLEAN & UPLOAD (Previous remote folders will be deleted).")
                break
            elif choice == '2':
                overwrite_mode = False
                print("\nSelected: JUST UPLOAD ZIP.")
                break
            else:
                print("Invalid option. Please enter '1' or '2'.")

    # If the repo existed and the user chose CLEAN (Option 1)
    if not is_new and overwrite_mode:
        print(f"\nDeleting old raw files in remote directory '{LEGACY_RAW_FOLDER}/'...")
        try:
            api.delete_folder(path_in_repo=LEGACY_RAW_FOLDER, repo_id=REPO.id,
                              repo_type=REPO.repo_type)
            print(" Remote raw folder deleted successfully.")
        except Exception:  # noqa: BLE001
            print(" Note: Could not delete remote folder (it might not exist).")

    for split in splits:
        split_path = paths.correct_labels_dir(split)
        zip_file_path = LABELED_DIR / zip_name(split)

        print(f"\nCompressing 'correct-labels/{split}/' into a .zip file...")
        print("This avoids the 10,000 files limit and speeds up the upload. Please wait...")
        # '<split>/' as the archive root; download_dataset.py extracts it into
        # correct-labels/<split>/
        hub.make_zip(split_path, zip_file_path)
        print(f" Compression finished: {zip_file_path.name}")

        print(f"\nUploading '{zip_file_path.name}' to Hugging Face...")
        api.upload_file(
            path_or_fileobj=str(zip_file_path),
            path_in_repo=zip_file_path.name,
            repo_id=REPO.id,
            repo_type=REPO.repo_type,
        )
        print(" Upload finished.")

    print("\nUpload complete!")
    print(f"Dataset: {REPO.url}")

    if is_new:
        hub.print_private_notice(REPO)

    print("\nDone!")


if __name__ == "__main__":
    main()

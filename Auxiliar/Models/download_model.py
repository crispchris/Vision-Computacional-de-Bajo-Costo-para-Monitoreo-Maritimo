"""
Download trained runs from the Hugging Face model repo into
Trained_models/<group>/<run>/, restoring each run's train_config.json and
merging the group's group_config.json with the local one.

Usage examples
--------------
# Download two specific runs (a k-fold run and a final model)
python Auxiliar/Models/download_model.py --folders NA_PTF_1 A_PTF_final

# Download every run of two groups
python Auxiliar/Models/download_model.py --group NA_PTF A_PTF

# Download every group of the PTF/ section (several sections can be given: PTF PT)
python Auxiliar/Models/download_model.py --section PTF

# Download every run of the repo that is not local yet
python Auxiliar/Models/download_model.py --all

# Download every run of the repo, replacing the local copies too
python Auxiliar/Models/download_model.py --all --overwrite

Notes
-----
--folders, --group, --section and --all are mutually exclusive and one is
required. --all skips the runs already in Trained_models/<group>/<run>/ and
downloads only the missing ones; --overwrite (only with --all) re-downloads
those too. The other selections always replace the runs they download.

Requires:
    - huggingface_hub installed (pip install huggingface_hub)

The model repo (hf_hub.MODELS) is public, so no token is needed for
download. The repo stores each group as '<section>/<group>/' (PTF/ or PT/, see
hf_hub.py), with one '<run>.zip' per run and the group's 'group_config.json'
(see Trainings/model_store.py). --section downloads every group of one of
them. Runs land in Trained_models/<group>/<run>/ whatever their section, each
with its train_config.json, restored from group_config.json when the zip
predates it.
"""

import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import hf_hub as hub  # noqa: E402
import model_store as ms  # noqa: E402

REPO = hub.MODELS
TRAINED_DIR = ms.TRAINED_MODELS_DIR
STAGING_DIR = TRAINED_DIR / ".hf_download"


def parse_args():
    """Command-line arguments (--overwrite is rejected without --all)."""
    parser = argparse.ArgumentParser(
        description="Download trained models from Hugging Face")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--folders", nargs="+",
                       help="Specific runs to download (e.g. NA_PTF_1 A_PTF_final)")
    group.add_argument("--group", nargs="+",
                       help="Every run of these groups (e.g. NA_PT A_PT)")
    group.add_argument("--section", nargs="+", choices=hub.MODEL_SECTIONS,
                       help="Every run of every group in these sections of the repo "
                            "(PTF: the *_PTF groups; PT: the rest)")
    group.add_argument("--all", action="store_true",
                       help="Download every run in the repo that is not already "
                            "in Trained_models/")
    parser.add_argument("--overwrite", action="store_true",
                        help="With --all, also re-download the runs already present locally")
    args = parser.parse_args()
    if args.overwrite and not args.all:
        parser.error("--overwrite only applies to --all (the other selections "
                     "always replace what they download)")
    return args


def is_local(run, group):
    """Whether the run is already extracted in Trained_models/<group>/<run>/."""
    return ms.is_run_dir(TRAINED_DIR / group / run)


def list_remote_runs():
    """({run: group}, {group: section}) for every '<section>/<group>/<run>.zip'."""
    return hub.list_model_runs(REPO)


def main():
    """Downloads the selected run zips and group configs, extracts and restores them."""
    args = parse_args()

    try:
        ms.check_layout(TRAINED_DIR)
    except ms.LayoutError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"Downloading models from '{REPO.id}'...")

    try:
        remote, sections = list_remote_runs()
    except Exception as e:  # noqa: BLE001
        print(f"Error listing repo files: {e}")
        sys.exit(1)

    def prefix(group):
        """'<section>/<group>', the group's folder in the repo."""
        return f"{sections[group]}/{group}"

    if args.all:
        selected = sorted(remote, key=ms.run_sort_key)
        if not args.overwrite:
            present = [r for r in selected if is_local(r, remote[r])]
            selected = [r for r in selected if r not in present]
            print(f"{len(remote)} run(s) in the repo: {len(present)} already local "
                  f"(skipped, --overwrite re-downloads them), {len(selected)} to download.")
            if not selected:
                print(f"Nothing to download: every run is already in {TRAINED_DIR}")
                return
    elif args.group is not None:
        groups = set(remote.values())
        unknown = [g for g in args.group if g not in groups]
        if unknown:
            print(f"Error: group(s) not in the repo: {', '.join(unknown)}. "
                  f"Available: {', '.join(sorted(groups))}")
            sys.exit(1)
        selected = sorted((r for r, g in remote.items() if g in args.group),
                          key=ms.run_sort_key)
    elif args.section is not None:
        groups = sorted(g for g, s in sections.items() if s in args.section)
        print(f"Section(s) {', '.join(args.section)}: {', '.join(groups) or 'no groups'}")
        selected = sorted((r for r, g in remote.items() if g in groups),
                          key=ms.run_sort_key)
    else:
        selected = []
        for f in args.folders:
            if f in remote:
                selected.append(f)
            else:
                print(f"Warning: '{f}' not found in the repo, skipping")

    if not selected:
        print("Error: no folders found to download")
        sys.exit(1)

    groups = sorted({remote[run] for run in selected})
    patterns = ([f"{prefix(remote[run])}/{run}.zip" for run in selected]
                + [f"{prefix(group)}/{ms.GROUP_CONFIG}" for group in groups])

    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    STAGING_DIR.mkdir(parents=True)

    try:
        snapshot_download(
            repo_id=REPO.id,
            repo_type=REPO.repo_type,
            local_dir=STAGING_DIR,
            allow_patterns=patterns,
        )
    except Exception as e:
        print(f"Error downloading models: {e}")
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
        sys.exit(1)

    print("\nDownload complete! Extracting files...")

    for run in selected:
        dst = TRAINED_DIR / remote[run] / run

        if dst.exists():
            print(f" -> Removing existing local '{remote[run]}/{run}/'...")
            shutil.rmtree(dst)

        zip_path = STAGING_DIR / prefix(remote[run]) / f"{run}.zip"
        if not zip_path.exists():
            print(f" -> Warning: Expected '{prefix(remote[run])}/{zip_path.name}' but it "
                  f"was not found.")
            continue
        hub.extract_zip(zip_path, run, dst)
        print(f" -> '{zip_path.name}' extracted.")

    # Each run's train_config.json, and the group's config merged with the local one
    for group in groups:
        group_dir = TRAINED_DIR / group
        group_dir.mkdir(parents=True, exist_ok=True)
        remote_config = ms.read_json(STAGING_DIR / prefix(group) / ms.GROUP_CONFIG)
        if remote_config is None:
            print(f" -> Warning: '{prefix(group)}/{ms.GROUP_CONFIG}' is not in the repo.")
            remote_config = {}
        restored = ms.restore_run_configs(group_dir, remote_config)
        if restored:
            print(f" -> {ms.TRAIN_CONFIG} restored from {group}/{ms.GROUP_CONFIG} "
                  f"for {len(restored)} run(s).")
        ms.write_group_config(group_dir, remote_config.get("runs"),
                              remote_config.get("selection"))

    # Clean up staging dir (zips + huggingface_hub metadata)
    shutil.rmtree(STAGING_DIR, ignore_errors=True)

    # Final count for verification
    print(f"\nModels ready at: {TRAINED_DIR}")
    for run in selected:
        dst = TRAINED_DIR / remote[run] / run
        if dst.exists():
            files = [f for f in dst.rglob("*") if f.is_file()]
            print(f"  -> '{remote[run]}/{run}/': {len(files)} files")
        else:
            print(f"  -> Warning: '{remote[run]}/{run}/' not found.")


if __name__ == "__main__":
    main()

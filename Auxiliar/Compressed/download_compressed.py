"""
Download compressed models from Hugging Face into Compressed_models/<base>/<model>/,
or list what the repo holds. They come from their own repo, hf_hub.COMPRESSED
(layout in upload_compressed.py).

Usage examples
--------------
# Show every model on the repo with its metrics (from compressed_index.json), no zip downloaded
python Auxiliar/Compressed/download_compressed.py --list

# The same list, narrowed to one group (--base and --run narrow it too)
python Auxiliar/Compressed/download_compressed.py --list --group A_192_PTF

# These models, by name
python Auxiliar/Compressed/download_compressed.py --folders A_192_PTF_1_fold0_192px_PTQ

# Every compressed version of these trained models (a final model, a fold)
python Auxiliar/Compressed/download_compressed.py --base A_PTF_final A_192_PTF_1_fold0

# Every compressed model of a trained run (all its folds)
python Auxiliar/Compressed/download_compressed.py --run A_192_PTF_1

# A whole group, skipping the models already in Compressed_models/ instead of replacing them
python Auxiliar/Compressed/download_compressed.py --group A_192_PTF --keep-existing

# Every model of the repo that is not local yet (--keep-existing is implied)
python Auxiliar/Compressed/download_compressed.py --all

# Every model of the repo, re-downloading the ones already present too
python Auxiliar/Compressed/download_compressed.py --all --overwrite

Notes
-----
Without --keep-existing, --folders/--base/--run/--group REPLACE the local copy
of every model they download. --list combines only with --base/--run/--group;
--overwrite only with --all.

Requires:
    - huggingface_hub installed (pip install huggingface_hub)
    - A token (HF_TOKEN or `hf auth login`) while the repo is private

Models land in Compressed_models/<base>/<model>/ (compressed_store.py), where
deploy_to_arduino.py and board_check.py look for them, with their original
file dates: --latest in deploy_to_arduino.py sorts by them, and the download
date would put whatever was downloaded last first.
"""

import argparse
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compressed_store as store  # noqa: E402  (next to this file)
import hf_hub as hub  # noqa: E402
from upload_compressed import INDEX  # noqa: E402

REPO = hub.COMPRESSED
COMPRESSED_DIR = store.COMPRESSED_DIR
STAGING_DIR = COMPRESSED_DIR / ".hf_download"


def parse_args():
    """Parse and cross-check the command line (one selection, or --list)."""
    parser = argparse.ArgumentParser(
        description="Download compressed models from Hugging Face")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--folders", nargs="+",
                       help="Specific models (e.g. A_192_PTF_1_fold0_192px_PTQ)")
    group.add_argument("--base", nargs="+",
                       help="Every compressed version of these trained models "
                            "(e.g. A_192_PTF_1_fold0 A_PTF_final)")
    group.add_argument("--run", nargs="+",
                       help="Every compressed model of these trained runs (e.g. A_192_PTF_1)")
    group.add_argument("--group", nargs="+",
                       help="Every compressed model of these groups (e.g. A_192_PTF)")
    group.add_argument("--all", action="store_true",
                       help="Download every model in the repo that is not already "
                            "in Compressed_models/")
    parser.add_argument("--list", action="store_true",
                        help="Only show what the repo holds, downloading no zip")
    parser.add_argument("--keep-existing", action="store_true",
                        help="Skip models already in Compressed_models/ instead of "
                             "replacing them (the default with --all)")
    parser.add_argument("--overwrite", action="store_true",
                        help="With --all, also re-download the models already present locally")
    args = parser.parse_args()
    if not args.list and not (args.folders or args.base or args.run or args.group or args.all):
        parser.error("pass --list, --folders, --base, --run, --group or --all")
    if args.list and (args.folders or args.all):
        parser.error("--list only combines with --base, --run or --group")
    if args.overwrite and not args.all:
        parser.error("--overwrite only applies to --all (the other selections "
                     "replace what they download unless --keep-existing)")
    if args.overwrite and args.keep_existing:
        parser.error("--overwrite and --keep-existing are opposites")
    return args


def local_dir(remote, name):
    """Where the model goes: Compressed_models/<base>/<name>/."""
    return COMPRESSED_DIR / remote[name][1] / name


def is_local(remote, name):
    """Whether the model is already extracted (non-empty) in its local folder."""
    dst = local_dir(remote, name)
    return dst.is_dir() and any(f.is_file() for f in dst.rglob("*"))


def select(remote, args):
    """The model names to download (or list), or exit naming what is missing."""
    if args.folders is not None:
        selected = []
        for f in args.folders:
            if f in remote:
                selected.append(f)
            else:
                print(f"Warning: '{f}' not found in the repo, skipping")
        return selected
    if args.group is not None:
        groups = {g for g, _ in remote.values()}
        unknown = [g for g in args.group if g not in groups]
        if unknown:
            print(f"Error: group(s) not in the repo: {', '.join(unknown)}. "
                  f"Available: {', '.join(sorted(groups)) or '(none)'}")
            sys.exit(1)
        return sorted(n for n, (g, _) in remote.items() if g in args.group)
    for flag, wanted, key in (("--base", args.base, lambda b: b),
                              ("--run", args.run, store.base_run)):
        if wanted is not None:
            selected = sorted(n for n, (_, b) in remote.items() if key(b) in wanted)
            found = {key(remote[n][1]) for n in selected}
            missing = [w for w in wanted if w not in found]
            if missing:
                print(f"Warning: {flag}: no compressed model of {', '.join(missing)} "
                      f"in the repo")
            return selected
    return sorted(remote)


def show_list(remote, names):
    """One row per model with the metrics its group's index carries."""
    if not names:
        print("Nothing to list.")
        return
    header = (f"{'group':<14}{'base':<22}{'model':<46}{'px':>5}{'mAP50':>8}{'corr':>8}"
              f"{'model KB':>11}  work  local")
    print(header)
    print("-" * len(header))
    for group in sorted({remote[n][0] for n in names}):
        index = (hub.remote_json(REPO, f"{group}/{INDEX}") or {}).get("models", {})
        for name in sorted((n for n in names if remote[n][0] == group),
                           key=lambda n: (remote[n][1], n)):
            rec = index.get(name, {})
            report = rec.get("report", {})
            map50 = ((report.get("final") or {}).get("metrics") or {}).get("mAP50")
            # Keys of models from before the move to ESP-DL are still read.
            corr = report.get("espdl_corr", report.get("litert_corr"))
            size = rec.get("artifact_bytes", rec.get("tflite_bytes"))
            print(f"{group:<14}{remote[name][1]:<22}{name:<46}{report.get('imgsz', '-'):>5}"
                  f"{f'{map50:.4f}' if map50 is not None else '-':>8}"
                  f"{f'{corr:.4f}' if corr is not None else '-':>8}"
                  f"{f'{size / 1024:.0f}' if size else '-':>11}"
                  f"  {'yes' if rec.get('work_included') else 'no ' if rec else '?  '}"
                  f"   {'yes' if local_dir(remote, name).is_dir() else 'no'}")
    print(f"\n{len(names)} model(s). mAP50 is the final stage's (the .espdl itself, "
          f"simulated by esp-ppq, when there is one); corr is the int8 model vs its "
          f"checkpoint, worst raw map: a diagnostic, it decides nothing.")


def restore_dates(zip_path, dst):
    """Give the extracted files the dates they had when they were zipped,
    and the folder the date of its newest file."""
    newest = 0.0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            path = dst.parent / info.filename
            if path.is_file():
                t = time.mktime(info.date_time + (0, 0, -1))
                os.utime(path, (t, t))
                newest = max(newest, t)
    if newest:
        os.utime(dst, (newest, newest))


def main():
    """List the repo, or download and extract the selected models."""
    args = parse_args()

    try:
        remote = hub.list_compressed_zips(REPO)
    except hub.ModelLayoutError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        print(f"Error listing '{REPO.id}': {e}")
        print("If the repo is private, log in first (`hf auth login`) or set HF_TOKEN.")
        sys.exit(1)

    selected = select(remote, args)

    if args.list:
        print(f"Compressed models in '{REPO.id}':\n")
        show_list(remote, selected)
        return

    if not selected:
        print("Error: no models to download")
        sys.exit(1)

    if args.keep_existing or (args.all and not args.overwrite):
        present = [n for n in selected if is_local(remote, n)]
        if args.all:
            print(f"{len(selected)} model(s) in the repo: {len(present)} already local "
                  f"(skipped, --overwrite re-downloads them), "
                  f"{len(selected) - len(present)} to download.")
        else:
            for n in present:
                print(f"Skipping '{n}': already in {local_dir(remote, n).parent}")
        selected = [n for n in selected if n not in present]
        if not selected:
            print(f"Nothing to download: every selected model is already in {COMPRESSED_DIR}")
            return

    print(f"Downloading {len(selected)} compressed model(s) from '{REPO.id}'...")
    patterns = [f"{remote[n][0]}/{remote[n][1]}/{n}.zip" for n in selected]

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

    for name, pattern in zip(selected, patterns):
        dst = local_dir(remote, name)
        zip_path = STAGING_DIR / pattern
        if not zip_path.exists():
            print(f" -> Warning: Expected '{pattern}' but it was not found.")
            continue

        if dst.exists():
            print(f" -> Removing existing local '{dst.parent.name}/{name}/'...")
            shutil.rmtree(dst)

        hub.extract_zip(zip_path, name, dst)
        restore_dates(zip_path, dst)
        print(f" -> '{zip_path.name}' extracted.")

    # Clean up staging dir (zips + huggingface_hub metadata)
    shutil.rmtree(STAGING_DIR, ignore_errors=True)

    print(f"\nModels ready at: {COMPRESSED_DIR}")
    for name in selected:
        dst = local_dir(remote, name)
        if dst.exists():
            files = [f for f in dst.rglob("*") if f.is_file()]
            art = next((f".{s}" for s in ("espdl", "tflite") if any(dst.glob(f"*.{s}"))), None)
            print(f"  -> '{dst.parent.name}/{name}/': {len(files)} files, "
                  f"{f'with {art}' if art else 'no board model'}")
        else:
            print(f"  -> Warning: '{dst.parent.name}/{name}/' not found.")
    print("\nNext step, with the board plugged in:")
    print("  python Auxiliar/Compressed/deploy_to_arduino.py --list")


if __name__ == "__main__":
    main()

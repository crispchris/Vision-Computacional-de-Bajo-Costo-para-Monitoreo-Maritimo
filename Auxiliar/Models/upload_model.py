"""
Upload trained runs (Trained_models/<group>/<run>/) to the Hugging Face model
repo as '<section>/<group>/<run>.zip', together with each group's
group_config.json.

Usage examples
--------------
# Upload two specific runs (a k-fold run and a final model)
python Auxiliar/Models/upload_model.py --folders NA_PTF_1 A_PTF_final

# Upload every local run of two groups
python Auxiliar/Models/upload_model.py --group NA_PTF A_PTF

# Upload a group that is not on the repo yet into PT/ instead of its default PTF/
python Auxiliar/Models/upload_model.py --group A_320_PTF --section PT

# Upload every local run (the Q_* groups are skipped)
python Auxiliar/Models/upload_model.py --all

# The same over plain HTTP (if the upload hangs), 8 workers, zips stored uncompressed
python Auxiliar/Models/upload_model.py --all --no-xet --workers 8 --no-compress

Notes
-----
--folders, --group and --all are mutually exclusive and one is required.
If an upload is interrupted, re-run the same command to resume it.

Requires:
    - huggingface_hub installed (pip install huggingface_hub)
    - HF_TOKEN env var set (or `hf auth login`) with a write access token

What it does:
    - Compresses each selected run, Trained_models/<group>/<run>/, into '<run>.zip'
    - Uploads it as '<section>/<group>/<run>.zip' to hf_hub.MODELS (creates the
      repo if it doesn't exist; the repo is private by default)
    - Uploads '<section>/<group>/group_config.json': the group's records on the
      repo, updated with the train_config.json of the local runs, so uploading
      some runs of a group never drops the records of the others

The section is a level only the repo has (Trained_models/ stays
<group>/<run>/): a group already on the repo stays where it is; a new one goes
to --section, or else PTF/ if its name ends in _PTF and PT/ otherwise.

The QAT groups (Q_*) were removed from the repo when QAT moved to
Auxiliar/Compressed/compress_model.py; they are never uploaded again.
"""

import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import hf_hub as hub  # noqa: E402
import model_store as ms  # noqa: E402

REPO = hub.MODELS
TRAINED_DIR = ms.TRAINED_MODELS_DIR
STAGING_DIR = TRAINED_DIR / ".hf_upload"
RETIRED_PREFIX = "Q_"


def parse_args():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Upload trained models to Hugging Face")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--folders", nargs="+",
                       help="Specific runs to upload (e.g. NA_PTF_1 A_PTF_final)")
    group.add_argument("--group", nargs="+",
                       help="Every local run of these groups (e.g. NA_PTF A_PTF)")
    group.add_argument("--all", action="store_true",
                       help="Upload every local run")
    parser.add_argument("--section", choices=hub.MODEL_SECTIONS, default=None,
                        help="Repo folder for groups that are not on the repo yet "
                             "(default: PTF for names ending in _PTF, PT otherwise). "
                             "A group already on the repo is never moved")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel upload workers (default: 4)")
    parser.add_argument("--no-xet", action="store_true",
                        help="Disable the Xet backend and upload over plain HTTP (use if uploads hang)")
    parser.add_argument("--no-compress", action="store_true",
                        help="Store files in the .zip without compression (faster; .pt weights "
                             "barely compress anyway)")
    return parser.parse_args()


def is_retired(group: str) -> bool:
    """Whether `group` is a retired QAT group (Q_*), never uploaded again."""
    return group.startswith(RETIRED_PREFIX)


def select_runs(args):
    """The run directories to upload, or exit naming what is missing."""
    if args.all:
        runs = ms.run_dirs(TRAINED_DIR)
        retired = sorted({run.parent.name for run in runs if is_retired(run.parent.name)})
        if retired:
            print(f"Skipping the retired QAT groups: {', '.join(retired)}")
        return [run for run in runs if not is_retired(run.parent.name)]
    if args.group is not None:
        retired = [g for g in args.group if is_retired(g)]
        if retired:
            print(f"Error: {', '.join(retired)}: the QAT groups ({RETIRED_PREFIX}*) "
                  f"are no longer uploaded")
            sys.exit(1)
        missing = [g for g in args.group if not (TRAINED_DIR / g).is_dir()]
        if missing:
            print(f"Error: group(s) not found in {TRAINED_DIR}: {', '.join(missing)}")
            sys.exit(1)
        return [run for g in args.group for run in ms.run_dirs(TRAINED_DIR, g)]
    selected = []
    for name in args.folders:
        run = ms.find_run(name, TRAINED_DIR)
        if run is None:
            print(f"Warning: '{name}' not found in {TRAINED_DIR}/<group>/, skipping")
        elif is_retired(run.parent.name):
            print(f"Error: {name} belongs to {run.parent.name}: the QAT groups "
                  f"({RETIRED_PREFIX}*) are no longer uploaded")
            sys.exit(1)
        else:
            selected.append(run)
    return selected


def resolve_sections(groups: list[str], remote: dict[str, str],
                     requested: str | None) -> dict[str, str]:
    """{group: section}: where it already is on the repo, else --section or the default.

    Moving a group that is already on the repo would leave its other runs
    behind, so asking for another section for it is an error.
    """
    conflicts = [f"{g} (in {remote[g]}/)" for g in groups
                 if requested and g in remote and remote[g] != requested]
    if conflicts:
        print(f"Error: --section {requested}, but these groups are already in another "
              f"section of the repo: {', '.join(conflicts)}. A group stays in one section.")
        sys.exit(1)
    return {g: remote.get(g) or requested or hub.default_section(g) for g in groups}


def main():
    """Zips the selected runs, updates their group configs and uploads both."""
    args = parse_args()
    if args.no_xet:
        hub.disable_xet()

    api = HfApi()

    if not TRAINED_DIR.is_dir():
        print(f"Error: directory not found: {TRAINED_DIR}")
        sys.exit(1)

    try:
        selected = select_runs(args)
    except ms.LayoutError as e:
        print(f"Error: {e}")
        sys.exit(1)
    if not selected:
        print("Error: no valid runs to upload")
        sys.exit(1)

    hub.authenticate(api)
    is_new = hub.ensure_repo(api, REPO)
    try:
        remote_sections = {} if is_new else hub.list_model_runs(REPO)[1]
    except hub.ModelLayoutError as e:
        print(f"Error: {e}")
        sys.exit(1)
    groups = sorted({run.parent.name for run in selected})
    sections = resolve_sections(groups, remote_sections, args.section)

    print(f"\nRuns to upload to '{REPO.id}' ({len(selected)}):")
    for run in selected:
        files = [f for f in run.rglob("*") if f.is_file()]
        size = sum(f.stat().st_size for f in files)
        missing = "" if (run / ms.TRAIN_CONFIG).exists() else f"  [no {ms.TRAIN_CONFIG}]"
        print(f"  - {run.parent.name}/{run.name}/ -> {sections[run.parent.name]}/  "
              f"({len(files)} files, {size / 1024**2:.1f} MB){missing}")

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    patterns = []

    for group in groups:
        prefix = f"{sections[group]}/{group}"
        remote = None if group not in remote_sections else hub.remote_json(
            REPO, f"{prefix}/{ms.GROUP_CONFIG}")
        config = ms.write_group_config(TRAINED_DIR / group, (remote or {}).get("runs"),
                                       (remote or {}).get("selection"))
        (STAGING_DIR / prefix).mkdir(parents=True, exist_ok=True)
        ms.write_json(STAGING_DIR / prefix / ms.GROUP_CONFIG, config)
        patterns.append(f"{prefix}/{ms.GROUP_CONFIG}")
        print(f"\n'{prefix}/{ms.GROUP_CONFIG}': {len(config['runs'])} run record(s)")

    for run in selected:
        prefix = f"{sections[run.parent.name]}/{run.parent.name}"
        zip_file_path = STAGING_DIR / prefix / f"{run.name}.zip"
        patterns.append(f"{prefix}/{zip_file_path.name}")

        # Reuse the zip from an interrupted run if the folder didn't change,
        # so upload_large_folder can resume instead of re-hashing everything
        if (zip_file_path.exists()
                and zip_file_path.stat().st_mtime > hub.latest_mtime(run.rglob("*"))):
            print(f"\nReusing '{zip_file_path.name}' from a previous run.")
            continue

        print(f"\nCompressing '{run.parent.name}/{run.name}/' into a .zip file...")
        hub.make_zip(run, zip_file_path, compress=not args.no_compress)
        print(f" Compression finished: {zip_file_path.name} "
              f"({zip_file_path.stat().st_size / 1024**2:.1f} MB)")

    print(f"\nUploading {len(selected)} .zip file(s) and {len(groups)} group config(s) "
          f"to Hugging Face...")
    hub.upload_staged(api, REPO, STAGING_DIR, patterns, args.workers)

    shutil.rmtree(STAGING_DIR, ignore_errors=True)

    print("\nUpload complete!")
    print(f"Models: {REPO.url}")

    if is_new:
        hub.print_private_notice(REPO)

    print("\nDone!")


if __name__ == "__main__":
    main()

"""
Upload compressed models (the output of compress_model.py) to Hugging Face,
one zip per model plus a per-group index, to their own repo (hf_hub.COMPRESSED),
separate from the trained models.

Usage examples
--------------
# List what a selection would upload, without a token and without uploading
python Auxiliar/Compressed/upload_compressed.py --group A_PTF --finals-only --dry-run

# Upload specific model folders (names, or quoted shell patterns)
python Auxiliar/Compressed/upload_compressed.py --folders A_192_PTF_1_fold0_192px_PTQ 'A_PTF_final_*'

# Every compressed version of these trained models (<base> folders: a fold or a final model)
python Auxiliar/Compressed/upload_compressed.py --base A_192_PTF_1_fold0 A_PTF_final

# Every compressed model of these trained runs (all folds, recipes and resolutions)
python Auxiliar/Compressed/upload_compressed.py --run A_192_PTF_1 NA_PT_3

# Every compressed model whose source run belongs to this group
python Auxiliar/Compressed/upload_compressed.py --group A_192_PTF

# Narrow a selection: only these recipes and resolution, only fold 0, only deployable models
python Auxiliar/Compressed/upload_compressed.py --group A_192_PTF --techniques PTQ QAT_P_KD \
    --imgsz 192 --folds 0 --deployable-only

# Only the final models' PTQ and QAT recipes at 640 px
python Auxiliar/Compressed/upload_compressed.py --group A_PTF --finals-only \
    --techniques PTQ QAT --imgsz 640

# Everything local, leaving work/ out of the zips (every top-level file is kept)
python Auxiliar/Compressed/upload_compressed.py --all --no-work

# Everything, over plain HTTP (if the upload hangs), 8 workers, zips stored uncompressed
python Auxiliar/Compressed/upload_compressed.py --all --no-xet --workers 8 --no-compress

Notes
-----
--run, --group and --all take EVERY recipe, fold and resolution; --techniques
(the folder's codes, BASE = no technique), --imgsz, --folds/--finals-only
and --deployable-only narrow them down, and combine. Run with --dry-run first.

If an upload is interrupted, re-run the same command to resume it.

Requires:
    - huggingface_hub installed (pip install huggingface_hub)
    - HF_TOKEN env var set (or `hf auth login`) with a write access token

Layout (compressed_store.py). compress_model.py writes one folder per recipe,
inside the folder of the trained model it compressed (<base>):

    Compressed_models/<base>/<model>/   e.g. A_192_PTF_1_fold0/A_192_PTF_1_fold0_192px_QAT_P_KD/
        compression.json     base model, techniques and every setting (written first)
        model_int8.espdl     the board artifact, ESP-DL (only if the recipe quantizes)
        model_int8.native    the same quantized graph for esp-ppq (deploy, board_check)
        model_int8.onnx/.info/.json   esp-ppq's input and its quantization record
        work/                intermediate checkpoints, data yamls

    Models from before the move to ESP-DL carry model_int8.tflite instead.

On the repo the same tree goes under the group of the run it came from
(A_192_PTF_1 -> A_192_PTF, see Trainings/model_store.py):

    <group>/<base>/<model>.zip       '<model>/' is the archive root
    <group>/compressed_index.json    one record per uploaded model (its base,
                                     artifact size and full report.json)

What it does:
    - Compresses each selected model into '<model>.zip'. With --no-work, work/
      is left out: the zip then holds every top-level file (compression.json,
      report.json, .espdl, .native, ...), what deploy_to_arduino.py needs,
      but not the intermediate checkpoints
    - Uploads it as '<group>/<base>/<model>.zip' (creates the repo if it doesn't
      exist; private by default)
    - Uploads '<group>/compressed_index.json': the group's index on the repo
      with the uploaded models' records added or replaced, so uploading some
      models never drops the records of the others. download_compressed.py
      --list reads it to show the metrics without downloading any zip
    - Folders without report.json are skipped: compress_model.py writes it
      last, so they are runs that are still going or that crashed
"""

import argparse
import fnmatch
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import compressed_store as store  # noqa: E402  (next to this file)
import hf_hub as hub  # noqa: E402
import model_store as ms  # noqa: E402

REPO = hub.COMPRESSED
COMPRESSED_DIR = store.COMPRESSED_DIR
STAGING_DIR = COMPRESSED_DIR / ".hf_upload"
REPORT = store.REPORT
COMPRESSION = store.COMPRESSION
WORK_DIR = "work"
INDEX = "compressed_index.json"
#: 2: each record carries its "base"; zips sit at <group>/<base>/<model>.zip.
INDEX_SCHEMA = 2


def source_run(name, report=None):
    """The trained run a compressed model came from (report.json first; the
    name, <base>_<imgsz>px_<codes>, is the fallback)."""
    if report and report.get("folder_id"):
        return report["folder_id"]
    m = store.MODEL_RE.fullmatch(name)
    return store.base_run(m["base"]) if m else name


def model_group(name, report=None):
    """The repo group a compressed model goes to: its source run's group."""
    return ms.run_group(source_run(name, report))


def read_report(model_dir):
    """The folder's report.json, or None if compress_model.py did not finish it."""
    try:
        return json.loads((model_dir / REPORT).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def read_compression(model_dir, report):
    """The folder's compression.json (its copy in report.json as a fallback),
    or None for folders from before it existed (migrate_compressed.py)."""
    try:
        return json.loads((model_dir / COMPRESSION).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return (report or {}).get("compression")


def model_traits(model_dir, report):
    """What the filters look at: recipe codes, imgsz, fold, final, deployable.
    The recipe is None without compression.json: --techniques cannot tell it."""
    comp = read_compression(model_dir, report)
    base = (comp or {}).get("base_model", {})
    if comp:
        recipe = "_".join(comp["settings"]["techniques"]) or "BASE"
        final, fold = base.get("final", False), base.get("fold")
    else:
        # report["final"] ends up as the final stage's dict, so a final model
        # is told by its eval_sets (only final models have them).
        recipe = None
        final, fold = "eval_sets" in report, report.get("fold")
    return {"recipe": recipe, "imgsz": report.get("imgsz"), "final": final, "fold": fold,
            "deployable": bool(report.get("deployable")) and not report.get("missing")}


def parse_args():
    """Parse the command line: one selection, optional filters, upload options."""
    parser = argparse.ArgumentParser(
        description="Upload compressed models to Hugging Face")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--folders", nargs="+",
                       help="Folders under Compressed_models/, or shell-style patterns "
                            "(quote them): e.g. A_192_PTF_1_fold0_192px_PTQ 'A_PTF_final_*'")
    group.add_argument("--base", nargs="+",
                       help="Every compressed version of these trained models, the "
                            "<base> folders (e.g. A_192_PTF_1_fold0 A_PTF_final)")
    group.add_argument("--run", nargs="+",
                       help="Every compressed model of these trained runs (e.g. A_192_PTF_1)")
    group.add_argument("--group", nargs="+",
                       help="Every compressed model of these groups (e.g. A_192_PTF NA_PT)")
    group.add_argument("--all", action="store_true",
                       help="Upload every local compressed model")

    filters = parser.add_argument_group(
        "filters (narrow the selection above; they combine)")
    filters.add_argument("--techniques", nargs="+", metavar="RECIPE",
                         help="Only these exact recipes, as the folder names spell them: "
                              "e.g. PTQ QAT_P_KD BASE. Folders without compression.json "
                              "(run migrate_compressed.py) are left out")
    filters.add_argument("--imgsz", nargs="+", type=int, help="Only these resolutions")
    which = filters.add_mutually_exclusive_group()
    which.add_argument("--folds", nargs="+", type=int,
                       help="Only these folds (leaves final models out)")
    which.add_argument("--finals-only", action="store_true",
                       help="Only final models (train_final.py), no folds")
    filters.add_argument("--deployable-only", action="store_true",
                         help="Only models with a usable .espdl and nothing missing")
    parser.add_argument("--dry-run", action="store_true",
                        help="List what would be uploaded and exit: no token, no upload")
    parser.add_argument("--no-work", action="store_true",
                        help="Leave work/ out of the zip (intermediate checkpoints); "
                             "keeps report.json and the .espdl/.native")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel upload workers (default: 4)")
    parser.add_argument("--no-xet", action="store_true",
                        help="Disable the Xet backend and upload over plain HTTP (use if uploads hang)")
    parser.add_argument("--no-compress", action="store_true",
                        help="Store files in the .zip without compression (faster; .pt and "
                             ".espdl barely compress anyway)")
    return parser.parse_args()


def select_models(args):
    """[(model_dir, report)] to upload, or exit naming what is missing."""
    local = store.model_dirs(COMPRESSED_DIR)
    legacy = store.legacy_dirs(COMPRESSED_DIR)
    if legacy:
        print(f"Warning: {len(legacy)} folder(s) straight in {COMPRESSED_DIR}, from "
              f"before <base>/ folders, are not uploaded: run migrate_compressed.py "
              f"--apply ({', '.join(d.name for d in legacy)})")
    if not local:
        print(f"Error: no compressed models in {COMPRESSED_DIR}")
        sys.exit(1)

    if args.folders is not None:
        candidates = []
        for pattern in args.folders:
            matched = [d for d in local if fnmatch.fnmatchcase(d.name, pattern)]
            if not matched:
                print(f"Warning: '{pattern}' matches nothing in {COMPRESSED_DIR}, skipping")
            candidates.extend(d for d in matched if d not in candidates)
    else:
        candidates = local

    selected, no_recipe = [], []
    for d in candidates:
        report = read_report(d)
        if args.base is not None and d.parent.name not in args.base:
            continue
        if args.run is not None and source_run(d.name, report) not in args.run:
            continue
        if args.group is not None and model_group(d.name, report) not in args.group:
            continue
        if report is None:
            print(f"Warning: '{d.name}' has no readable {REPORT} "
                  f"(unfinished or crashed run), skipping")
            continue
        traits = model_traits(d, report)
        if args.techniques is not None:
            if traits["recipe"] is None:
                no_recipe.append(d.name)
                continue
            if traits["recipe"] not in args.techniques:
                continue
        if args.imgsz is not None and traits["imgsz"] not in args.imgsz:
            continue
        if args.folds is not None and (traits["final"] or traits["fold"] not in args.folds):
            continue
        if args.finals_only and not traits["final"]:
            continue
        if args.deployable_only and not traits["deployable"]:
            continue
        selected.append((d, report))
    if no_recipe:
        print(f"Warning: --techniques left out {len(no_recipe)} folder(s) without "
              f"{COMPRESSION} (run migrate_compressed.py): {', '.join(no_recipe)}")

    # A --base/--run/--group name that matched nothing is most likely a typo
    for flag, names, key in (("--base", args.base, lambda d, r: d.parent.name),
                             ("--run", args.run, lambda d, r: source_run(d.name, r)),
                             ("--group", args.group, lambda d, r: model_group(d.name, r))):
        if names:
            found = {key(d, r) for d, r in selected}
            missing = [n for n in names if n not in found]
            if missing:
                print(f"Warning: {flag} {' '.join(missing)} matched no finished "
                      f"compressed model")
    return selected


def included_files(model_dir, with_work):
    """The files that go into the zip, in a stable order."""
    files = sorted(p for p in model_dir.rglob("*") if p.is_file())
    if not with_work:
        files = [p for p in files if p.parent == model_dir]
    return files


def zip_has_work(zip_path, model_name):
    """Whether an existing zip contains the model's work/ folder."""
    with zipfile.ZipFile(zip_path) as zf:
        prefix = f"{model_name}/{WORK_DIR}/"
        return any(n.startswith(prefix) for n in zf.namelist())


def index_record(model_dir, report, with_work):
    """The entry of one model in its group's compressed_index.json."""
    # The board artifact: an .espdl, or the .tflite of models from before ESP-DL.
    found = sorted(model_dir.glob("*.espdl")) or sorted(model_dir.glob("*.tflite"))
    return {
        "source_run": source_run(model_dir.name, report),
        "base": model_dir.parent.name,
        "artifact": found[0].name if found else None,
        "artifact_bytes": found[0].stat().st_size if found else None,
        "work_included": with_work,
        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "report": report,
    }


def main():
    """Select, zip and upload the models and their groups' indexes."""
    args = parse_args()
    if args.no_xet:
        hub.disable_xet()

    with_work = not args.no_work
    api = HfApi()

    selected = select_models(args)
    if not selected:
        print("Error: no valid compressed models to upload")
        sys.exit(1)

    print(f"Preparing compressed model repo '{REPO.id}' for upload...\n")
    print(f"Compressed models to upload ({len(selected)})"
          f"{'' if with_work else ', without work/'}:")
    for d, report in selected:
        files = included_files(d, with_work)
        size = sum(f.stat().st_size for f in files)
        notes = []
        if not report.get("deployable"):
            notes.append("no deployable artifact")
        if report.get("missing"):
            notes.append("incomplete: " + "; ".join(report["missing"]))
        note = f"  [{', '.join(notes)}]" if notes else ""
        print(f"  - {model_group(d.name, report)}/{d.parent.name}/{d.name}/  "
              f"({len(files)} files, "
              f"{size / 1024**2:.1f} MB){note}")

    if args.dry_run:
        print("\n--dry-run: nothing uploaded. The same command without --dry-run "
              "uploads exactly this list.")
        return

    hub.authenticate(api)
    is_new = hub.ensure_repo(api, REPO)

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    patterns = []

    by_group = {}
    for d, report in selected:
        by_group.setdefault(model_group(d.name, report), []).append((d, report))

    for group, models in sorted(by_group.items()):
        remote = None if is_new else hub.remote_json(REPO, f"{group}/{INDEX}")
        records = dict((remote or {}).get("models", {}))
        for d, report in models:
            records[d.name] = index_record(d, report, with_work)
        (STAGING_DIR / group).mkdir(exist_ok=True)
        ms.write_json(STAGING_DIR / group / INDEX,
                      {"schema": INDEX_SCHEMA, "group": group,
                       "models": {name: records[name] for name in sorted(records)}})
        patterns.append(f"{group}/{INDEX}")
        print(f"\n'{group}/{INDEX}': {len(records)} model record(s)")

    for d, report in selected:
        group, base = model_group(d.name, report), d.parent.name
        zip_file_path = STAGING_DIR / group / base / f"{d.name}.zip"
        zip_file_path.parent.mkdir(parents=True, exist_ok=True)
        patterns.append(f"{group}/{base}/{zip_file_path.name}")
        files = included_files(d, with_work)

        # Reuse the zip from an interrupted run if the folder didn't change and
        # it was built with the same --no-work, so upload_large_folder can
        # resume instead of re-hashing everything
        if (zip_file_path.exists() and zip_file_path.stat().st_mtime > hub.latest_mtime(files)
                and zip_has_work(zip_file_path, d.name) == with_work):
            print(f"\nReusing '{zip_file_path.name}' from a previous run.")
            continue

        print(f"\nCompressing '{d.name}/' into a .zip file...")
        hub.make_zip(d, zip_file_path, compress=not args.no_compress, files=files)
        print(f" Compression finished: {zip_file_path.name} "
              f"({zip_file_path.stat().st_size / 1024**2:.1f} MB)")

    print(f"\nUploading {len(selected)} .zip file(s) and {len(by_group)} index(es) "
          f"to Hugging Face...")
    hub.upload_staged(api, REPO, STAGING_DIR, patterns, args.workers)

    shutil.rmtree(STAGING_DIR, ignore_errors=True)

    print("\nUpload complete!")
    print(f"Compressed models: {REPO.url}")

    if is_new:
        hub.print_private_notice(REPO)

    print("\nDone!")


if __name__ == "__main__":
    main()

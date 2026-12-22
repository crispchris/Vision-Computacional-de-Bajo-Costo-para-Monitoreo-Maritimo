#!/usr/bin/env python3
"""
Bring compressed models from the old layout to the current one.

Moves every model folder still straight in Compressed_models/ into its <base>/
folder, renaming old-style recipe folders and writing their compression.json.

Usage examples
--------------
# Dry run: print what would be moved and renamed, change nothing
python Auxiliar/Compressed/migrate_compressed.py

# Apply the plan in the default Compressed_models/ folder
python Auxiliar/Compressed/migrate_compressed.py --apply

# Apply it to another compressed models folder
python Auxiliar/Compressed/migrate_compressed.py --apply --dir /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/Compressed_models

Notes
-----
compress_model.py used to write one flat folder per recipe, with every setting
in its name: Compressed_models/A_PTF_final_640px_espdlmix/. Now each sits in
the folder of the trained model it compressed, and its name only carries the
techniques; the settings live in compression.json (compressed_store.py):

    Compressed_models/A_PTF_final/A_PTF_final_640px_PTQ/

For every folder still straight in Compressed_models/ this script:
  - with no compression.json (old name): reads the old recipe out of
    report.json, writes compression.json, renames the folder,
  - and in any case moves it into its <base>/ folder and points the paths in
    report.json at the new place.

It only PRINTS what it would do unless --apply is given. Run it where the
folders are (the cluster). It leaves alone:
  - folders already in a <base>/ folder,
  - folders without report.json (a run still going, or one that crashed).
A recipe it cannot read (the old LiteRT/.tflite exports) keeps its name and
gets no compression.json, but still moves into its <base>/; it says so.

restructure_compressed_hub.py applies the same plan() to the zips already on
Hugging Face.

Settings the old reports never recorded (the training batch, and pruning
steps/round_to when the old name lacks them) are filled with
the defaults of the time and listed under "assumed" in compression.json.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import compress_model as cm
import compressed_store as store

COMPRESSION = store.COMPRESSION

#: <imgsz>px, then the old parts, in the order recipe_name() wrote them.
OLD_RECIPE = re.compile(
    r"(?P<imgsz>\d+)px"
    r"(?:_kd-(?P<student>.+?)(?P<kd_epochs>\d+))?"
    r"(?:_prune(?P<ratio>[\d.]+)(?:-s(?P<steps>\d+)e(?P<prune_epochs>\d+)"
    r"(?:r(?P<round_to>\d+))?)?)?"
    r"(?:_qat(?P<qat_epochs>\d+)(?:-(?P<qat_opt>[a-z]+))?(?:-lr(?P<qat_lr>[\d.e+-]+))?)?"
    r"(?:_(?P<precision>espdlmix|espdl8))?"
    r"(?:_(?P<calib>caliball|calib\d+))?"
    r"(?:_(?P<base>base))?")


def old_args(recipe: str, report: dict):
    """The compress_model.py args the old recipe name stands for, plus the
    settings that had to be assumed. None if the name is not an ESP-DL recipe."""
    m = OLD_RECIPE.fullmatch(recipe)
    if not m:
        return None, None
    # Every default, as parse_args leaves them with no technique on (quietly:
    # it logs "No techniques" otherwise).
    level = cm.logger.level
    cm.logger.setLevel("WARNING")
    try:
        args = cm.parse_args(["--final", "X", "--holdout-groups", "X", "--techniques", "none"])
    finally:
        cm.logger.setLevel(level)
    args.final = None
    assumed = []
    args.imgsz = int(m["imgsz"])
    if m["student"]:
        stem = m["student"]
        args.student = (cm.DEFAULT_STUDENT if stem == cm.DEFAULT_STUDENT.stem
                        else Path(f"{stem}.yaml"))
        args.distill_epochs = int(m["kd_epochs"])
    if m["ratio"]:
        args.prune = float(m["ratio"])
        if m["steps"]:
            args.prune_steps, args.prune_epochs = int(m["steps"]), int(m["prune_epochs"])
        else:
            assumed += ["pruning.steps", "pruning.fine_tune_epochs_per_step"]
        if m["round_to"]:
            args.prune_round_to = int(m["round_to"])
        else:
            assumed.append("pruning.round_to")
    if m["qat_epochs"]:
        args.quantize = "qat"
        args.qat_epochs = int(m["qat_epochs"])
        opt = {o.lower(): o for o in cm.ESPDL_QAT_OPTIMIZERS}.get(m["qat_opt"] or "")
        args.qat_optimizer = opt or cm.QAT_DEFAULTS["qat_optimizer"]
        args.qat_lr0 = float(m["qat_lr"]) if m["qat_lr"] else cm.QAT_DEFAULTS["qat_lr0"]
    elif m["precision"]:
        args.quantize = "ptq"
    if args.quantize:
        args.espdl_precision = "mixed" if m["precision"] == "espdlmix" else "int8"
        args.calib = (None if m["calib"] == "caliball" else
                      int(m["calib"][5:]) if m["calib"] else 256)
    if args.distill_epochs or args.prune or args.quantize == "qat":
        assumed.append("training_batch")
    stages = report.get("stages", {})
    args.no_eval = not any(s.get("metrics") for s in stages.values())
    args.no_camera_eval = "espdl_camera" not in stages
    return args, assumed


def rewrite_paths(value, old: str, new_rel: str):
    """Every string in report.json that points into the old folder, pointed at
    <root>/<new_rel>/ (new_rel = '<base>/<model>')."""
    if isinstance(value, str):
        # Both separators: the paths were written on Linux or on Windows.
        for sep in ("/", "\\"):
            value = value.replace(sep + old + sep, sep + new_rel.replace("/", sep) + sep)
        return value
    if isinstance(value, dict):
        return {k: rewrite_paths(v, old, new_rel) for k, v in value.items()}
    if isinstance(value, list):
        return [rewrite_paths(v, old, new_rel) for v in value]
    return value


def local_weights(path: Path) -> Path | None:
    """The base model's weights on this machine: the report's path, or the same
    path under this project's Trained_models/ (reports carry the absolute path
    of the machine that compressed them)."""
    if path.exists():
        return path
    parts = Path(str(path).replace("\\", "/")).parts
    if "Trained_models" in parts:
        local = cm.MODELS_DIR.joinpath(*parts[parts.index("Trained_models") + 1:])
        if local.exists():
            return local
    return None


def _rel(path: Path) -> str:
    """'<parent>/<name>' of a path, for messages."""
    return f"{path.parent.name}/{path.name}"


def plan(folder: Path, root: Path):
    """Where a flat model folder goes under `root`, and the files to write there.

    Returns (new folder, (compression.json or None to keep it, new report.json)),
    or (None, reason) when it is left alone.
    """
    try:
        report = json.loads((folder / store.REPORT).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None, "no readable report.json (still running, or crashed)"

    args, assumed = (None, None) if (folder / COMPRESSION).exists() else \
        old_args(report.get("recipe", ""), report)
    if args is None:
        # Already named the current way, or an old recipe this cannot read (the
        # LiteRT exports): it keeps its name and only moves into its <base>/.
        new = root / store.model_base(folder) / folder.name
        if new.exists():
            return None, f"{_rel(new)} already exists"
        return new, (None, rewrite_paths(report, folder.name, _rel(new)))

    final = "eval_sets" in report
    folder_id = report["folder_id"]
    index = -1 if final else int(report["fold"])
    if final:
        args.final = folder_id
    args.output_dir = root
    fold = cm.Fold(folder_id=folder_id, index=index,
                   weights=Path(report["original_weights"]), train_list=None,
                   val_list=None, n_train=None, n_val=report.get("n_val"),
                   eval_lists={} if final else None,
                   eval_info=report.get("eval_sets") if final else None)
    train_args, recipe = {}, {}
    weights = local_weights(fold.weights)
    if weights is not None:
        import torch
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        train_args = ckpt.get("train_args") or {}
        recipe = {k: train_args[k] for k in cm.RECIPE_KEYS if k in train_args}
    elif "training_batch" in assumed:   # only a recipe that trains uses it
        assumed.append("fine_tuning.recipe_from_base_model (base weights not found)")

    new = cm.output_dir_for(args, folder_id, index)
    if new.exists():
        return None, f"{_rel(new)} already exists with the same settings"
    info = cm.compression_info(args, new, fold, train_args, recipe)
    info["created_at"] = time.strftime(
        "%Y-%m-%dT%H:%M:%S%z", time.localtime((folder / store.REPORT).stat().st_mtime))
    info["commit"] = info["command"] = None
    info["migrated_from"] = folder.name
    info["assumed"] = assumed
    new_report = rewrite_paths(report, folder.name, _rel(new))
    new_report["recipe_legacy"] = report.get("recipe")
    new_report["recipe"] = cm.recipe_name(args)
    new_report["compression"] = info
    return new, (info, new_report)


def apply(folder: Path, new: Path, info: dict | None, new_report: dict) -> None:
    """Move the folder to `new` and write its JSON files there."""
    new.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(new)
    if info is not None:
        (new / COMPRESSION).write_text(json.dumps(info, indent=2), encoding="utf-8")
    (new / store.REPORT).write_text(json.dumps(new_report, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    """Print the migration plan of every legacy folder and, with --apply, run it."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--apply", action="store_true",
                    help="Move and write the files (without it: only print the plan)")
    ap.add_argument("--dir", type=Path, default=store.COMPRESSED_DIR,
                    help=f"Compressed models folder (default {store.COMPRESSED_DIR})")
    args = ap.parse_args(argv)

    folders = store.legacy_dirs(args.dir)
    if not folders:
        print(f"Nothing to migrate: every model in {args.dir} is in a <base>/ folder.")
        return 0
    todo = 0
    for folder in folders:
        new, result = plan(folder, args.dir)
        if new is None:
            print(f"  skip  {folder.name}: {result}")
            continue
        todo += 1
        info, new_report = result
        if info is None and not (folder / COMPRESSION).exists():
            assumed = (f"  (keeps its name, no compression.json: recipe "
                       f"'{new_report.get('recipe')}' is not one this can read)")
        else:
            assumed = (f"  (assumed: {', '.join(info['assumed'])})"
                       if info and info["assumed"] else "")
        print(f"  move  {folder.name}\n     -> {_rel(new)}{assumed}")
        if args.apply:
            apply(folder, new, info, new_report)
    if not args.apply and todo:
        print(f"\n{todo} folder(s) to migrate. Nothing changed: run again with --apply.")
    elif args.apply:
        print(f"\n{todo} folder(s) migrated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

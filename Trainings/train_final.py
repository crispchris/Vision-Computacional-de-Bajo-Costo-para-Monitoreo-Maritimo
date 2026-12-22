#!/usr/bin/env python3
"""
Retrains the configuration chosen by cross-validation on all of its data: one
more model of a group, trained with train_YOLO.py --full-train on the curated
set of one of its runs and stopped at the median best epoch of its folds.

Usage examples
--------------
# Final model of A_PTF on the curated set of A_PTF_2 (run from Trainings/, as
# job_train_final.sh does); the training args must be the group's own
cd Trainings
python train_final.py --group A_PTF --data-from A_PTF_2 --epochs 300 --workers 8 --background-ratio 0.2 --online-augment

# Fixed stop epoch instead of the folds' median best epoch
python train_final.py --group A_PTF --data-from A_PTF_2 --stop-epoch 120 --epochs 300 --background-ratio 0.2 --online-augment

# Another output name (default <group>_final; it must not end in _<number>)
python train_final.py --group A_192_PTF --data-from A_192_PTF_1 --training-id A_192_PTF_final_b --imgsz 192 --epochs 300 --background-ratio 0.2 --online-augment

# A v1 group only reproduces its curated set under PYTHONHASHSEED=0
PYTHONHASHSEED=0 python train_final.py --group A_PT --data-from A_PT_1 --preprocessing v1 --epochs 300

# Continue a final model that was cut off
python train_final.py --group A_PTF --data-from A_PTF_2 --epochs 300 --workers 8 --background-ratio 0.2 --online-augment --resume

Notes
-----
Cross-validation picks a configuration, not a model: every fold model saw only
(n_folds - 1) / n_folds of the curated set. This script trains one more model
of a group, with the same arguments, on the whole curated set of one of its
runs, and stops it at a fixed epoch, since without a validation set there is
no early stopping:

* Stop epoch: the median, over every fold of the group, of the epoch with the
  best mAP50-95, the fitness Ultralytics chose best.pt with.
* Schedule: the run keeps --epochs and stops at that epoch (train_YOLO.py
  --stop-epoch), so the learning rate and close_mosaic follow the trajectory
  the folds trained through. A run of --epochs N would instead decay the
  learning rate to lrf within N epochs and close mosaic in its last
  close_mosaic epochs, which no early-stopped fold ever did.
* Data: the seed of --data-from, which reproduces that run's curated set
  (source balancing draws a different subset for every seed). It is checked
  against the run's train/val lists before training, so the model sees exactly
  the images that run split into folds, and the common holdout of
  compare_models.py, which excludes them, stays unseen.

The training arguments must be the ones the group was trained with; they are
checked against the folds' args.yaml. Every argument not listed by --help is
forwarded to train_YOLO.py; --seed and --full-train are set by this script and
must not be passed. The model lands in
<output-dir>/<group>/<training-id>/full_train, with final_train.yaml next to
it, and is verified on the common holdout with
Auxiliar/Models/compare_models.py --compare ... --final <training-id>.
"""

import argparse
import csv
import logging
import math
import re
import statistics
import sys
from pathlib import Path

import yaml

import fold_pipeline as fp
import project_paths as paths
import train_YOLO  # also configures logging

logger = logging.getLogger(__name__)

# Written next to the run; compare_models.py --final reads the group from it.
FINAL_INFO = "final_train.yaml"
MAP_COLUMN = "metrics/mAP50-95(B)"
# train() kwargs that legitimately differ between a fold and the final model:
# the per-run paths, the machine's resources, the seed (set from --data-from)
# and the two that full-train mode turns off.
NOT_COMPARED = train_YOLO.RESUME_UNCHECKED | {"seed", "patience", "val"}
# Set by this script; passing them would contradict what it verifies.
RESERVED = ("--seed", "--full-train")


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """This script's own arguments, and the rest to forward to train_YOLO.py."""
    parser = argparse.ArgumentParser(
        description="Retrain a cross-validated configuration on all its data. Every "
                    "argument not listed here is forwarded to train_YOLO.py and must "
                    "match the ones the group was trained with.",
        allow_abbrev=False,   # an abbreviation of a train_YOLO.py flag must reach it
    )
    parser.add_argument(
        "--group", required=True,
        help="Group whose folds set the stop epoch and the arguments to match (e.g. A_PTF)",
    )
    parser.add_argument(
        "--data-from", required=True, metavar="RUN",
        help="Run of --group whose seed, and so whose curated set, the model trains on "
             "(e.g. A_PTF_2)",
    )
    parser.add_argument(
        "--stop-epoch", type=int,
        help="Epoch to stop at, instead of the median best epoch of the group's folds",
    )
    parser.add_argument(
        "--training-id",
        help="Output run name (default: <group>_final). It must not end in _<number>, "
             "or compare_models.py would take it for a run of the group.",
    )
    return parser.parse_known_args(argv)


def group_runs(base: Path, group: str) -> list[Path]:
    """The numbered runs of <base>/<group>/, sorted by number."""
    pattern = re.compile(rf"{re.escape(group)}_(\d+)")
    group_dir = base / group
    runs = [d for d in (group_dir.iterdir() if group_dir.is_dir() else [])
            if d.is_dir() and pattern.fullmatch(d.name)]
    return sorted(runs, key=lambda d: int(pattern.fullmatch(d.name).group(1)))


def fold_dirs(run: Path) -> list[Path]:
    """The fold_<k> directories of a run, sorted by k."""
    folds = [d for d in run.iterdir() if d.is_dir() and re.fullmatch(r"fold_\d+", d.name)]
    return sorted(folds, key=lambda d: int(d.name.split("_")[1]))


def read_args(fold: Path) -> dict:
    """The Ultralytics args.yaml a fold was trained with."""
    return yaml.safe_load((fold / "args.yaml").read_text(encoding="utf-8"))


def best_epoch(fold: Path) -> int:
    """Epoch with the highest mAP50-95; the first one on ties, as Ultralytics keeps it."""
    with (fold / "results.csv").open(encoding="utf-8") as f:
        # Some Ultralytics versions pad the column names with spaces.
        rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]
    best = max(rows, key=lambda row: float(row[MAP_COLUMN]))
    return int(float(best["epoch"]))


def argument_mismatches(targs: argparse.Namespace, folds: list[Path]) -> list[str]:
    """How the folds' training arguments differ from the final model's, as strings."""
    expected = train_YOLO.run_train_kwargs(targs, Path("data.yaml"), Path("."),
                                           train_YOLO.FULL_TRAIN_RUN)
    expected.setdefault("quantize", None)   # never passed: args.yaml says None (8 in old Q_* runs)
    by_change: dict[str, list[str]] = {}
    for fold in folds:
        stored = read_args(fold)
        changed = [f"{k}: {stored[k]!r} -> {v!r}" for k, v in expected.items()
                   if k not in NOT_COMPARED and k in stored and stored[k] != v]
        if not targs.retrain_model_ID and Path(stored["model"]).name != targs.pretrained_model:
            changed.append(f"pretrained model: {Path(stored['model']).name!r} -> "
                           f"{targs.pretrained_model!r}")
        if changed:
            by_change.setdefault("; ".join(changed), []).append(f"{fold.parent.name}/{fold.name}")
    # Usually every fold differs the same way: one line per difference.
    return [f"{len(names)} of {len(folds)} folds"
            f"{'' if len(names) == len(folds) else ' (' + ', '.join(names) + ')'}: {change}"
            for change, names in by_change.items()]


def run_images(run: Path) -> set[str]:
    """File names of every image a k-fold run trained or validated on."""
    names = set()
    for txt in run.glob("*_fold_*.txt"):
        names.update(Path(line.strip()).name
                     for line in txt.read_text(encoding="utf-8").splitlines() if line.strip())
    return names


def check_final_info(path: Path, info: dict) -> None:
    """Fails if a previous training of this id was set up differently."""
    if not path.exists():
        return
    previous = yaml.safe_load(path.read_text(encoding="utf-8"))
    changed = [f"{k}: {previous.get(k)!r} -> {info[k]!r}"
               for k in ("group", "data_from", "seed", "stop_epoch") if previous.get(k) != info[k]]
    if changed:
        raise fp.PipelineError(
            f"{path.parent.name} was already set up with other settings "
            f"({'; '.join(changed)}). Use another --training-id or delete {path.parent}."
        )


def main(argv: list[str] | None = None) -> int:
    """Checks the group and the data, then trains the final model; returns the exit code."""
    args, forwarded = parse_args(argv)
    if args.stop_epoch is not None and args.stop_epoch < 1:
        logger.error(f"--stop-epoch must be at least 1, got {args.stop_epoch}.")
        return 1
    reserved = [a for a in forwarded if a.split("=")[0] in RESERVED]
    if reserved:
        logger.error(f"{', '.join(reserved)}: set by train_final.py, do not pass it.")
        return 1
    training_id = args.training_id or f"{args.group}_final"
    if re.fullmatch(r".+_\d+", training_id):
        logger.error(f"--training-id {training_id} ends in _<number>: compare_models.py "
                     f"would count it as one more cross-validation run.")
        return 1
    forwarded += ["--full-train", "--training-id", training_id]
    targs = train_YOLO.parse_args(forwarded)

    base = Path(targs.output_dir).resolve()
    runs = group_runs(base, args.group)
    if not runs:
        logger.error(f"No runs of group {args.group} in {base / args.group}.")
        return 1
    data_from = base / args.group / args.data_from
    if data_from not in runs:
        logger.error(f"--data-from {args.data_from} is not a run of {args.group} "
                     f"({', '.join(r.name for r in runs)}).")
        return 1
    folds = [fold for run in runs for fold in fold_dirs(run)]
    incomplete = [f"{f.parent.name}/{f.name}" for f in folds
                  if not (f / "results.csv").exists() or not (f / "args.yaml").exists()]
    if not folds or incomplete:
        logger.error(f"{args.group}: folds without results.csv or args.yaml: "
                     f"{', '.join(incomplete) or 'no fold_* directories'}.")
        return 1

    # Stop epoch.
    best = {run.name: [best_epoch(fold) for fold in fold_dirs(run)] for run in runs}
    every = [epoch for epochs in best.values() for epoch in epochs]
    median = statistics.median(every)
    for run, epochs in best.items():
        logger.info(f"Best epochs {run}: {epochs}")
    logger.info(f"Median best epoch over the {len(every)} folds of {args.group}: {median:g} "
                f"(range {min(every)}-{max(every)})")
    if args.stop_epoch is not None:
        stop_epoch = args.stop_epoch
        logger.info(f"--stop-epoch {stop_epoch} overrides the median.")
    else:
        stop_epoch = math.floor(median + 0.5)
    if not 1 <= stop_epoch <= targs.epochs:
        logger.error(f"Stop epoch {stop_epoch} is outside the --epochs {targs.epochs} schedule.")
        return 1

    # Seed and training arguments.
    seeds = {read_args(fold)["seed"] for fold in fold_dirs(data_from)}
    if len(seeds) != 1:
        logger.error(f"{data_from.name}: its folds do not share one seed ({sorted(seeds)}).")
        return 1
    targs.seed = seeds.pop()
    problems = argument_mismatches(targs, folds)
    if problems:
        for problem in problems:
            logger.error(problem)
        logger.error(f"Pass the train_YOLO.py arguments {args.group} was trained with "
                     f"(listed as old -> new above).")
        return 1

    try:
        # The curated set must be the one data_from split into its folds.
        fp.out.enabled = False
        try:
            _, curated = fp.prepare(paths.resolve_dataset_dir(Path(targs.dataset_dir).resolve()),
                                    fp.PreprocessConfig.from_args(targs))
        finally:
            fp.out.enabled = True
        expected = run_images(data_from)
        now = {p.name for p in curated.images}
        if now != expected:
            raise fp.PipelineError(
                f"Seed {targs.seed} does not reproduce the curated set of {data_from.name}: "
                f"{len(expected - now)} of its {len(expected)} images are missing and "
                f"{len(now - expected)} others joined. The dataset or the preprocessing "
                f"arguments differ (--background-ratio, --preprocessing, --strata, "
                f"--no-preprocessing, --exclude-sources; for v1 also PYTHONHASHSEED)."
            )
        logger.info(f"Seed {targs.seed} reproduces the {len(now)} images of {data_from.name}.")

        output_dir = base / args.group / training_id
        info = {
            "group": args.group,
            "data_from": data_from.name,
            "seed": targs.seed,
            "stop_epoch": stop_epoch,
            "median_best_epoch": float(median),
            "best_epochs": best,
            "images": len(now),
        }
        check_final_info(output_dir / FINAL_INFO, info)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / FINAL_INFO).write_text(yaml.safe_dump(info, sort_keys=False),
                                             encoding="utf-8")
    except fp.PipelineError as exc:
        logger.error(str(exc))
        return 1

    logger.info(f"Training {training_id}: {len(now)} images of {data_from.name}, "
                f"epoch {stop_epoch} of a {targs.epochs}-epoch schedule.")
    return train_YOLO.main(forwarded + ["--seed", str(targs.seed),
                                        "--stop-epoch", str(stop_epoch)], final=info)


if __name__ == "__main__":
    sys.exit(main())

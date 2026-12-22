#!/usr/bin/env python3
"""
Trains one YOLO run for aerial ship detection: k-fold cross-validation (one
model per fold) or a single --full-train model, on the curated train split.
It balances sources and backgrounds and splits without leakage (augmentations
of one frame never straddle a fold, e.g. StratifiedGroupKFold).

Usage examples
--------------
# Run from Trainings/: --dataset-dir and --output-dir default to paths
# relative to the working directory (../Dataset/..., ../Trained_models)
cd Trainings

# Five folds of A_PTF_1 with on-the-fly augmentation (multi_train.py usually
# drives this, adding --seed and --training-id)
python train_YOLO.py --training-id A_PTF_1 --seed 1234 --epochs 300 --patience 10 --workers 8 --background-ratio 0.2 --online-augment

# Every path, model and resource flag explicit
python train_YOLO.py --training-id A_192_PTF_1 --dataset-dir ../Dataset/labeled/correct-labels/train --output-dir ../Trained_models --pretrained-model yolo26n.pt --imgsz 192 --batch 32 --device 0 --workers 4 --cache disk

# Raw dataset (no source balancing or background thinning), still stratified
# by source and density, with the per-group detail in the report
python train_YOLO.py --training-id NA_PTF_1 --epochs 300 --no-preprocessing --strata source_density -v

# Without the public datasets and one video source, 10 folds, background
# share of the raw dataset, deterministic balanced split
python train_YOLO.py --training-id A_noP_PTF_1 --exclude-sources dsP dsY5 --n-folds 10 --background-ratio auto --split-method balanced --online-augment

# Regenerate the folds of an older preprocessing (v1 needs PYTHONHASHSEED=0);
# --legacy-preprocessing is an alias of --preprocessing v2
PYTHONHASHSEED=0 python train_YOLO.py --training-id A_PT_1 --preprocessing v1 --strata auto
python train_YOLO.py --training-id A_PTv2_1 --legacy-preprocessing

# Fine-tune fold k of NA_PTF_3 into fold k of FT_NA_PTF_3, with an explicit
# optimizer and learning rate and no warmup
python train_YOLO.py --training-id FT_NA_PTF_3 --retrain-model-ID NA_PTF --retrain-model-fold same --optimizer SGD --lr0 0.001 --warmup-epochs 0

# Loss weights and validation with the one-to-many head plus NMS
# (--obj is deprecated and has no effect)
python train_YOLO.py --training-id A_PTF_1 --box 7.5 --cls 0.5 --obj 1.0 --one2many-head

# One model on the whole curated set, stopped at epoch 120 of a 300-epoch
# schedule (what train_final.py runs)
python train_YOLO.py --training-id A_PTF_final --full-train --epochs 300 --stop-epoch 120 --background-ratio 0.2 --online-augment

# Finish an interrupted run with the command that started it plus --resume
python train_YOLO.py --training-id A_PTF_1 --seed 1234 --epochs 300 --patience 10 --workers 8 --background-ratio 0.2 --online-augment --resume

Notes
-----
Dataset preparation and composition reporting both live in ``fold_pipeline.py``.
This script only trains; to inspect the folds a configuration would produce
without spending GPU time, use ``Auxiliar/Models/simulate_folds.py``, which
drives the very same pipeline.

It trains float base models only. Everything aimed at the board (distillation,
pruning, int8 quantization including QAT) is ``Auxiliar/Compressed/compress_model.py``,
which starts from a fold this script trained.

Layout: Trained_models/<group>/<training-id>/ holds train_config.json, the
train/val_fold_<k>.txt lists, folds_split/ and one fold_<k>/ per fold (or
train_full.txt, data_full.yaml and full_train/). A new run's group is the
training id without its _<number> or _final suffix; the group's
group_config.json is rewritten.
--pretrained-model is looked up in Pre_trained_models/. --seed 0 (default)
derives a seed from the clock. --lr0 needs an explicit --optimizer: 'auto'
picks its own learning rate, and the script refuses the combination.
--retrain-model-ID and --retrain-model-fold must be given together.
"""

import argparse
import json
import logging
import os
import shlex
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import fold_pipeline as fp
import model_store as ms
import project_paths as paths

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINED_MODELS_DIR = ms.TRAINED_MODELS_DIR

# Augmentation presets applied to Ultralytics' on-the-fly pipeline.
AUGMENT_ON = {
    "degrees": 10.0, "fliplr": 0.5, "scale": 0.4,
    "hsv_h": 0.11, "hsv_s": 0.16, "hsv_v": 0.25,
    "mosaic": 0.5, "translate": 0.1, "flipud": 0.0, "mixup": 0.0, 
    "close_mosaic": 20, "erasing" : 0.2, "perspective" : 0.0005,
    "shear" : 2.0,
}
AUGMENT_OFF = {
    "degrees": 0.0, "translate": 0.0, "scale": 0.0, "fliplr": 0.0,
    "flipud": 0.0, "mosaic": 0.0, "mixup": 0.0,
    "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "erasing" : 0.0, 
    "perspective": 0.0, "shear" : 0.0,
}

# Written next to best.pt by the QAT runs this script trained before QAT moved
# to compress_model.py (the Q_* groups): best.pt without the ModelOpt state.
QAT_FLOAT_WEIGHTS = "best_float.pt"

# --retrain-model-fold value that starts fold k from fold k of the source run.
SAME_FOLD = "same"

# What Ultralytics' build_optimizer accepts. Under 'auto' it ignores lr0 and
# picks by schedule length: MuSGD at lr 0.01 (x3 on the classification head)
# past 10k iterations, as on the 300-epoch runs, AdamW at 0.002 below it. A
# shorter --epochs can therefore switch the optimizer without saying so.
OPTIMIZERS = ("auto", "SGD", "MuSGD", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSprop")
# Ultralytics' defaults, which every run before these flags trained with and
# recorded in its args.yaml; --resume and train_final.py compare against them.
DEFAULT_LR0 = 0.01
DEFAULT_WARMUP_EPOCHS = 3.0

# Written in every run directory before it trains, and gathered into its
# group's group_config.json; check_model.py --inventory reads the
# configuration from them instead of guessing it from the run name.
TRAIN_CONFIG = ms.TRAIN_CONFIG
TRAIN_CONFIG_SCHEMA = 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def retrain_fold(value: str) -> int | str:
    """argparse type of --retrain-model-fold: a fold number or SAME_FOLD."""
    if value == SAME_FOLD:
        return value
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a fold number or '{SAME_FOLD}', got {value!r}") from None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the training command line (also used by train_final.py)."""
    parser = argparse.ArgumentParser(
        description="Train YOLO models for aerial ship detection with robust K-Fold cross validation."
    )

    # Path configuration
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="../Dataset/labeled/correct-labels/train",
        help="Path to the consolidated dataset directory containing images/ and labels/ "
             "(the train split; the test split is never trained on). A path to "
             "correct-labels itself, as runs before the split recorded, means its train/",
    )
    parser.add_argument(
        "--pretrained-model",
        type=str,
        default=str("yolo26n.pt"),
        help="Pretrained YOLO weights to start from, a file name (or path) relative to "
             "Pre_trained_models/",
    )
    parser.add_argument("--retrain-model-ID",
        type=str,
        help="Run in Trained_models/<group>/ to start from instead of --pretrained-model "
             "(its best.pt, or best_float.pt for an old QAT run). A group name "
             "pairs runs by number: with --base-name FT_NA_PTF and "
             "--retrain-model-ID NA_PTF, FT_NA_PTF_3 starts from NA_PTF_3.",
    )
    parser.add_argument("--retrain-model-fold",
        type=retrain_fold,
        help=(
            "Fold of --retrain-model-ID to start from. A number starts every "
            "fold from that one fold, which is only sound when that run trained "
            f"on other data. '{SAME_FOLD}' starts fold k from fold k of that run, "
            "on its seed, and aborts unless the folds come out identical to its "
            "train/val lists: no fold then validates on images its starting "
            "model trained on. Use it when the source run trained on this same "
            "dataset: a fixed fold number would then validate on images its "
            "starting model already saw."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="../Trained_models",
        help="Base directory to save training runs and models",
    )
    parser.add_argument(
        "--training-id",
        type=str,
        default="training_1",
        help="Subdirectory ID name for this training run",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Finish an interrupted --training-id instead of starting it over: "
            "finished folds are skipped, an interrupted fold continues from its "
            "weights/last.pt and folds never started are trained. The seed is "
            "read back from the run, so --seed is ignored, and the run aborts "
            "if the training arguments or the regenerated folds differ from "
            "the ones it trained with. Without a previous run it trains from "
            "scratch, so it is safe to pass to every run of multi_train.py."
        ),
    )

    # Model configuration & Hyperparameters
    parser.add_argument("--epochs",   type=int, default=10,    help="Number of epochs per fold")
    parser.add_argument("--patience", type=int, default=5,     help="Early stopping patience")
    parser.add_argument(
        "--stop-epoch",
        type=int,
        help=(
            "End training after this epoch while keeping the --epochs schedule: "
            "the learning rate decays and close_mosaic triggers as in a run of "
            "--epochs, but the run stops at epoch N. Used by train_final.py to "
            "replay the stretch of the schedule the k-fold runs trained through."
        ),
    )
    parser.add_argument(
        "--optimizer",
        choices=OPTIMIZERS,
        default="auto",
        help=(
            "Ultralytics optimizer. 'auto' (default) ignores --lr0 and picks the "
            "optimizer and learning rate itself; pass one explicitly for --lr0 "
            "to take effect, e.g. a low-rate fine-tune."
        ),
    )
    parser.add_argument("--lr0", type=float, default=DEFAULT_LR0,
        help="Initial learning rate. Has no effect with --optimizer auto.")
    parser.add_argument("--warmup-epochs", type=float, default=DEFAULT_WARMUP_EPOCHS,
        help="Epochs of learning-rate warmup (0 = start at --lr0)")
    parser.add_argument("--batch",    type=int, default=64,    help="Batch size")
    parser.add_argument("--imgsz",   type=int, default=640,    help="Input image resolution")
    parser.add_argument("--device",  type=str, default="cuda", help="Compute device: cuda / cpu / mps / '0'")
    parser.add_argument("--workers", type=int, default=14,    help="Dataloader workers (0 = main thread)")
    parser.add_argument(
        "--cache",
        type=str,
        choices=["ram", "disk", "false"],
        default="ram",
        help=(
            "Image caching strategy. 'ram' is fastest but needs enough memory "
            "for the full dataset (~4GB for 4000 images at 640px). 'disk' caches "
            "to disk after the first epoch. 'false' disables caching."
        ),
    )

    # Split & Balancing configuration
    parser.add_argument("--n-folds", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument(
        "--full-train",
        action="store_true",
        help=(
            "Train a single model on the ENTIRE curated dataset (no validation split). "
            "Use this after validating your approach with k-fold to produce a final "
            "production model trained on all available data."
        ),
    )
    parser.add_argument(
        "--split-method",
        type=str,
        choices=["stratified", "group", "stratified_group", "balanced"],
        default="stratified_group",
        help=(
            "Data split method. 'stratified_group' (default) prevents augmentation "
            "leakage. 'balanced' assigns whole groups deterministically to even out "
            "source, density and background across folds, and ignores --seed."
        ),
    )
    parser.add_argument(
        "--background-ratio",
        type=str,
        default="auto",
        help=(
            "Ratio of empty background images relative to the total. "
            "Use a float (e.g. 0.1) for a fixed target, or 'auto' (default) to "
            "reproduce the background proportion of the raw dataset (after "
            "--exclude-sources), which source balancing would otherwise distort. "
            "Under --preprocessing v1, 'auto' is measured after source balancing, "
            "so it keeps the balanced share and effectively thins no backgrounds."
        ),
    )
    parser.add_argument(
        "--no-preprocessing",
        action="store_true",
        help=(
            "Skip source balancing and background thinning and train on the raw "
            "dataset. The split stays grouped, so augmentations of one frame "
            "never straddle a fold, and stratifies ship vs background only "
            "unless --strata source_density. Ignores --background-ratio."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for reproducibility. 0 = auto-generated from timestamp",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Show per-group and per-stratum detail in the dataset report.",
    )
    fp.add_preprocessing_version_args(parser)

    # Loss weights
    parser.add_argument("--obj", type=float, default=1.0,
        help="DEPRECATED: has no effect. YOLO detection loss has no objectness term.")
    parser.add_argument("--cls", type=float, default=0.5,
        help="Classification loss weight. Little effect with one class. Range: 0.2-1.0.")
    parser.add_argument("--box", type=float, default=7.5,
        help="Box regression loss weight. Range: 5.0-10.0.")

    # Augmentation
    parser.add_argument(
        "--online-augment",
        action="store_true",
        help="Activate on-the-fly augmentation pipeline",
    )

    # No quantization here: PTQ and QAT (esp-ppq, for ESP-DL) are
    # compress_model.py --quantize, starting from one of this script's folds.

    # Validation head
    parser.add_argument(
        "--one2many-head",
        action="store_true",
        help=(
            "Validate with the one-to-many head plus NMS instead of YOLO26's "
            "NMS-free head. YOLO26 trains both at once and the choice is made "
            "at validation time, so this changes which checkpoint is kept as "
            "best.pt, not what the model learns. Scores "
            "higher, which makes the run incomparable with the existing "
            "A_PT_* and NA_PT_* folds -- hence off by default."
        ),
    )

    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def build_train_kwargs(
    args: argparse.Namespace,
    yaml_file: Path,
    output_dir: Path,
    run_name: str,
    patience: int,
    extra: dict | None = None,
) -> dict:
    """Assembles the Ultralytics train() kwargs shared by both training modes."""
    train_kwargs: dict = {
        "data":      yaml_file.resolve().as_posix(),
        "epochs":    args.epochs,
        "patience":  patience,
        "imgsz":     args.imgsz,
        "device":    args.device,
        "batch":     args.batch,
        "save":      True,
        "save_json": True,
        "workers":   args.workers,
        "project":   output_dir.resolve().as_posix(),
        "name":      run_name,
        "verbose":   True,
        "exist_ok":  True,
        "cache":     False if args.cache == "false" else args.cache,
        "seed":      args.seed,
        "cls":       args.cls,
        "box":       args.box,
        "optimizer": args.optimizer,
        "lr0":       args.lr0,
        "warmup_epochs": args.warmup_epochs,
        # YOLO26 trains two heads at once and `nms` picks which one validates:
        # False -> one-to-one, no NMS; None -> one-to-many plus NMS.
        # Ultralytics resolves it as `model.end2end = (nms is False)`.
        # It matters because each epoch's fitness comes from that validation,
        # and from it come the early stopping and the best.pt that gets saved.
        #
        # It is set explicitly instead of inheriting the Ultralytics default,
        # which HAS changed once already: up to 8.4.54 it validated NMS-free and
        # since 8.4.157 it validates one-to-many. Without pinning it, upgrading
        # the library moved the metrics with nothing saying so.
        #
        # The default is NMS-free: it is the head the A_PT_* and NA_PT_* folds
        # were measured with, and the one that makes YOLO26 an end-to-end model.
        # It does not constrain deployment: compress_model.py sets the head
        # itself for the ESP-DL export (YOLO26 keeps its one-to-one branch).
        "nms":       None if args.one2many_head else False,
    }
    if extra:
        train_kwargs.update(extra)

    if args.online_augment:
        logger.info("Applying on-the-fly augmentations...")
        train_kwargs.update(AUGMENT_ON)
    else:
        logger.info("Disabling all on-the-fly augmentations.")
        train_kwargs.update(AUGMENT_OFF)

    return train_kwargs


FULL_TRAIN_RUN = "full_train"


def run_train_kwargs(args: argparse.Namespace, yaml_file: Path, output_dir: Path,
                     run_name: str) -> dict:
    """The train() kwargs of one run (a fold, or the full-train model)."""
    if args.full_train:
        return build_train_kwargs(
            args, yaml_file, output_dir, run_name,
            patience=0,          # no early stopping without a validation set
            extra={"val": False},
        )
    return build_train_kwargs(args, yaml_file, output_dir, run_name, patience=args.patience)


def run_names(args: argparse.Namespace) -> list[str]:
    """The run directories a training id ends up with."""
    if args.full_train:
        return [FULL_TRAIN_RUN]
    return [f"fold_{i}" for i in range(args.n_folds)]


def _clear_cuda_cache() -> None:
    """Frees PyTorch's cached GPU memory, if torch and CUDA are available."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("CUDA cache cleared.")
    except ImportError:
        pass


def retrain_weights(run_dir: Path, fold: int) -> Path:
    """The weights a --retrain-model-ID run hands on from one of its folds.

    best_float.pt first: the best.pt of an old QAT run re-applies its
    quantizers on load, which needs ModelOpt and would keep them in training.
    """
    weights_dir = run_dir / f"fold_{fold}" / "weights"
    for name in (QAT_FLOAT_WEIGHTS, "best.pt"):
        if (weights_dir / name).exists():
            return weights_dir / name
    raise fp.PipelineError(f"--retrain-model-ID: {weights_dir} has no best.pt.")


def retrain_seed(run_dir: Path, n_folds: int) -> int:
    """The seed of a run with `n_folds` folds, the one its folds were split with."""
    import yaml

    fold_dirs = sorted(run_dir.glob("fold_*"))
    if len(fold_dirs) != n_folds:
        raise fp.PipelineError(
            f"--retrain-model-fold {SAME_FOLD}: {run_dir.name} has {len(fold_dirs)} "
            f"folds, this run {n_folds} (--n-folds).")
    seeds = {yaml.safe_load((d / "args.yaml").read_text(encoding="utf-8"))["seed"]
             for d in fold_dirs}
    if len(seeds) != 1:
        raise fp.PipelineError(f"--retrain-model-fold {SAME_FOLD}: the folds of "
                               f"{run_dir.name} do not share one seed ({sorted(seeds)}).")
    return seeds.pop()


def resolve_retrain_run(args: argparse.Namespace) -> None:
    """Turns a group name in --retrain-model-ID into the run this one pairs with.

    multi_train.py names runs <base-name>_<i>, so with --retrain-model-ID
    NA_PTF the run FT_NA_PTF_3 starts from NA_PTF_3. A run ID is kept as is.
    """
    if ms.find_run(args.retrain_model_ID) is not None:
        return
    group = args.retrain_model_ID
    run = args.training_id.rpartition("_")[2]
    paired = f"{group}_{run}"
    if not run.isdigit() or ms.find_run(paired) is None:
        raise fp.PipelineError(
            f"--retrain-model-ID: {group} is neither a run in {TRAINED_MODELS_DIR} nor "
            f"a group with a run paired with {args.training_id}"
            + (f" ({paired} does not exist)." if run.isdigit() else
               " (a group needs a --training-id ending in _<run number>)."))
    logger.info(f"--retrain-model-ID {group}: {args.training_id} starts from {paired}.")
    args.retrain_model_ID = paired


def resolve_start_weights(args: argparse.Namespace, pretrained_dir: Path) -> Callable[[int], Path]:
    """Maps a fold index to the weights that fold starts from.

    Under --retrain-model-fold same it also sets args.seed to the source run's,
    so the folds come out as that run's folds; run_kfold verifies the lists.
    """
    if not args.retrain_model_ID:
        pretrained = (pretrained_dir / args.pretrained_model).resolve()
        return lambda fold: pretrained
    source_dir = ms.require_run(args.retrain_model_ID)
    if args.retrain_model_fold != SAME_FOLD:
        fixed = retrain_weights(source_dir, args.retrain_model_fold)
        return lambda fold: fixed

    seed = retrain_seed(source_dir, args.n_folds)
    if seed != args.seed:
        logger.info(f"--retrain-model-fold {SAME_FOLD}: using the seed of "
                    f"{source_dir.name}, {seed}, instead of {args.seed}.")
        args.seed = seed
    for fold in range(args.n_folds):   # every fold has weights, before any trains
        retrain_weights(source_dir, fold)
    return lambda fold: retrain_weights(source_dir, fold)


def _train(model_path: Path, train_kwargs: dict, resume: bool = False,
           stop_epoch: int | None = None) -> Path:
    """Trains one model, or continues it from its last.pt, and returns its run directory."""
    from ultralytics import YOLO  # lazy: keeps torch out of analysis tooling
    _clear_cuda_cache()
    model = YOLO(model_path.resolve().as_posix())
    if stop_epoch:
        def stop_at(trainer):
            """Asks the trainer to stop once epoch `stop_epoch` is done."""
            # Runs after the epoch's last.pt is saved and before the loop
            # checks trainer.stop, so the run ends holding epoch N.
            if trainer.epoch + 1 >= stop_epoch:
                trainer.stop = True
        model.add_callback("on_fit_epoch_end", stop_at)
    if resume:
        # Ultralytics restores everything else from the checkpoint: the
        # hyperparameters, epoch, optimizer, EMA and early-stopping counter.
        # save_dir keeps it writing into this run even if the
        # run was moved since, as the checkpoint stores an absolute path.
        model.train(
            resume=True,
            save_dir=(Path(train_kwargs["project"]) / train_kwargs["name"]).as_posix(),
            **{k: train_kwargs[k] for k in RESUME_OVERRIDES},
        )
    else:
        model.train(**train_kwargs)
    return Path(model.trainer.save_dir)


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------

# train() kwargs handed to a resumed fold. Ultralytics takes every other
# setting from the checkpoint, and these may legitimately differ from the
# original run: the dataset yaml is rewritten each time, and the rest are
# resources of the machine the resume runs on.
RESUME_OVERRIDES = ("data", "device", "workers", "cache")
# Not compared against the original run: the above plus the per-run paths.
RESUME_UNCHECKED = set(RESUME_OVERRIDES) | {"project", "name"}


def run_state(run_dir: Path) -> str:
    """'done', 'interrupted' or 'missing', judged from the run's weights/last.pt.

    Ultralytics strips the optimizer from last.pt when a run ends, early stop
    included, so a last.pt that still has one was cut off mid-training. The
    distinction cannot be left to Ultralytics: asked to resume a finished
    checkpoint, it does not fail but starts a new training over the run.
    """
    last = run_dir / "weights" / "last.pt"
    if not last.exists():
        # Killed before its first epoch ended: nothing to keep.
        return "missing"
    import torch
    try:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise fp.PipelineError(
            f"Cannot read {last} ({exc}). It was probably cut off while being "
            f"written; delete {run_dir} to train that run again from scratch."
        ) from exc
    return "interrupted" if ckpt.get("optimizer") is not None else "done"


def prepare_resume(args, output_dir: Path, runs: list[str]) -> dict[str, str]:
    """Inspects a previous run for --resume and returns the state of each fold.

    Sets args.seed to the seed the run was started with, so the folds are
    regenerated identically, and refuses to go on if the current arguments
    would train the remaining folds differently from the finished ones.
    """
    import yaml

    states = {name: run_state(output_dir / name) for name in runs}
    stored = {
        name: yaml.safe_load((output_dir / name / "args.yaml").read_text(encoding="utf-8"))
        for name in runs if (output_dir / name / "args.yaml").exists()
    }
    if all(state == "missing" for state in states.values()) and not stored:
        logger.info(f"--resume: no previous run in {output_dir}, training from scratch.")
        return states

    seeds = {run_args["seed"] for run_args in stored.values()}
    if len(seeds) != 1:
        raise fp.PipelineError(
            f"--resume: cannot tell which seed {output_dir.name} used "
            f"(found {sorted(seeds) or 'none'} in its args.yaml files)."
        )
    seed = seeds.pop()
    if seed != args.seed:
        logger.info(f"--resume: using the run's own seed {seed} instead of {args.seed}.")
        args.seed = seed

    expected = run_train_kwargs(args, output_dir / "data.yaml", output_dir, runs[0])
    expected.setdefault("quantize", None)   # never passed: args.yaml says None (8 in old Q_* runs)
    for name, run_args in stored.items():
        changed = [
            f"{k}: {run_args[k]!r} -> {v!r}" for k, v in expected.items()
            if k not in RESUME_UNCHECKED and k in run_args and run_args[k] != v
        ]
        if changed:
            raise fp.PipelineError(
                f"--resume: {output_dir.name}/{name} was trained with different "
                f"arguments ({'; '.join(changed)}). Resume with the same command "
                f"the run was started with."
            )

    summary = ", ".join(f"{name} {state}" for name, state in states.items())
    logger.info(f"--resume: {output_dir.name}: {summary}.")
    return states


def split_changes(images: list[Path], txt_path: Path) -> tuple[int, int]:
    """(images that left, images that joined) the split listed in `txt_path`.

    Compares file names rather than absolute paths, so a run copied to another
    machine still matches."""
    before = {Path(line).name for line in txt_path.read_text(encoding="utf-8").splitlines()}
    now = {p.name for p in images}
    return len(before - now), len(now - before)


def check_split_unchanged(images: list[Path], txt_path: Path) -> None:
    """Fails if a resumed run regenerated a different split than it trained on."""
    if not txt_path.exists():
        return
    left, joined = split_changes(images, txt_path)
    if left or joined:
        raise fp.PipelineError(
            f"--resume: {txt_path.name} no longer matches the split this run "
            f"trained on ({left} images left it, {joined} joined it). The "
            f"dataset or the split arguments changed; for --preprocessing v1 "
            f"also check PYTHONHASHSEED."
        )


def check_same_folds(folds: list[tuple[list[Path], list[Path]]], source_dir: Path) -> None:
    """Fails unless every fold is the one of the same index in `source_dir`.

    Under --retrain-model-fold same, fold k starts from a model that trained
    on the source run's train_fold_k: any other image in its val set would
    have been seen in training, and the fold's metrics would be inflated.
    Checked for every fold before the first one trains."""
    for fold_idx, (train_images, val_images) in enumerate(folds):
        for key, images in (("train", train_images), ("val", val_images)):
            txt = source_dir / f"{key}_fold_{fold_idx}.txt"
            if not txt.exists():
                raise fp.PipelineError(f"--retrain-model-fold {SAME_FOLD}: "
                                       f"{source_dir.name} has no {txt.name}.")
            left, joined = split_changes(images, txt)
            if left or joined:
                raise fp.PipelineError(
                    f"--retrain-model-fold {SAME_FOLD}: fold {fold_idx} does not match "
                    f"{source_dir.name}/{txt.name} ({left} images left it, {joined} "
                    f"joined it), so it would validate on images its starting model "
                    f"trained on. Pass the dataset arguments {source_dir.name} was "
                    f"trained with (--background-ratio, --preprocessing, --strata, "
                    f"--no-preprocessing, --exclude-sources, --split-method, --n-folds; "
                    f"for v1 also "
                    f"PYTHONHASHSEED)."
                )
    logger.info(f"--retrain-model-fold {SAME_FOLD}: the {len(folds)} folds match "
                f"{source_dir.name}'s train/val lists.")


def trim_results_csv(run_dir: Path) -> None:
    """Drops the results.csv rows of epochs that weights/last.pt does not hold.

    Ultralytics appends an epoch's row before it saves last.pt, and a resume
    appends again from the checkpoint's epoch on, so a job killed between the
    two would list that epoch twice."""
    import torch

    csv = run_dir / "results.csv"
    if not csv.exists():
        return
    ckpt = torch.load(run_dir / "weights" / "last.pt", map_location="cpu", weights_only=False)
    last_epoch = ckpt["epoch"] + 1   # checkpoints count from 0, results.csv from 1

    def epoch_of(row: str) -> float:
        """The epoch in a results.csv row (inf for a truncated row)."""
        try:
            return float(row.split(",")[0])
        except ValueError:          # a row cut off mid-write
            return float("inf")

    header, *rows = csv.read_text(encoding="utf-8").splitlines()
    kept = [row for row in rows if epoch_of(row) <= last_epoch]
    if len(kept) < len(rows):
        logger.info(f"--resume: dropping {len(rows) - len(kept)} row(s) of {run_dir.name}/"
                    f"results.csv past epoch {last_epoch}, the one last.pt was saved at.")
        csv.write_text("\n".join([header, *kept]) + "\n", encoding="utf-8")


def _train_run(pretrained_model_path: Path, train_kwargs: dict, state: str,
               stop_epoch: int | None = None) -> None:
    """Trains one run, or under --resume skips or finishes it."""
    run_dir = Path(train_kwargs["project"]) / train_kwargs["name"]
    if state == "interrupted" and stop_epoch:
        import torch
        last = run_dir / "weights" / "last.pt"
        if torch.load(last, map_location="cpu", weights_only=False)["epoch"] + 1 >= stop_epoch:
            # Cut off after saving epoch N but before Ultralytics finalized
            # it: resuming would train one epoch past --stop-epoch.
            from ultralytics.utils.torch_utils import strip_optimizer
            logger.info(f"--resume: {run_dir.name} already reached epoch {stop_epoch}, "
                        f"finalizing its checkpoints.")
            for ckpt in (last, run_dir / "weights" / "best.pt"):
                if ckpt.exists():
                    strip_optimizer(ckpt)
            state = "done"
    if state == "done":
        logger.info(f"--resume: {run_dir.name} already finished, skipping it.")
    elif state == "interrupted":
        logger.info(f"--resume: continuing {run_dir.name} from weights/last.pt.")
        trim_results_csv(run_dir)
        _train(run_dir / "weights" / "last.pt", train_kwargs, resume=True, stop_epoch=stop_epoch)
    else:
        _train(pretrained_model_path, train_kwargs, stop_epoch=stop_epoch)


def run_full_train(args, curated: fp.CuratedDataset, output_dir: Path,
                   pretrained_model_path: Path, states: dict[str, str]) -> None:
    """Trains one model on the whole curated set, without validation."""
    logger.info(
        f"\n{'=' * 40}\n"
        f"FULL-TRAIN MODE - no validation split\n"
        f"Training on ALL {len(curated)} images\n"
        f"{'=' * 40}"
    )

    train_txt = output_dir / "train_full.txt"
    if args.resume:
        check_split_unchanged(curated.images, train_txt)
    fp.write_split(curated.images, train_txt)
    yaml_file = fp.write_data_yaml(train_txt, None, output_dir / "data_full.yaml")

    train_kwargs = run_train_kwargs(args, yaml_file, output_dir, FULL_TRAIN_RUN)
    _train_run(pretrained_model_path, train_kwargs, states.get(FULL_TRAIN_RUN, "missing"),
               args.stop_epoch)
    logger.info("\nFull training completed successfully!")


def run_kfold(args, curated: fp.CuratedDataset, cfg: fp.PreprocessConfig,
              output_dir: Path, start_weights: Callable[[int], Path],
              states: dict[str, str]) -> None:
    """Trains every fold; fold k starts from start_weights(k)."""
    folds_split_dir = output_dir / "folds_split"
    folds_split_dir.mkdir(exist_ok=True)

    folds = [([curated.images[i] for i in train_idx], [curated.images[i] for i in val_idx])
             for _, train_idx, val_idx in fp.iter_folds(curated, cfg)]
    if args.retrain_model_fold == SAME_FOLD:
        check_same_folds(folds, ms.require_run(args.retrain_model_ID))

    for fold_idx, (train_images, val_images) in enumerate(folds):
        logger.info(
            f"\n{'=' * 40}\n"
            f"PROCESSING FOLD {fold_idx + 1}/{cfg.n_folds}\n"
            f"{'=' * 40}"
        )

        train_txt = output_dir / f"train_fold_{fold_idx}.txt"
        val_txt = output_dir / f"val_fold_{fold_idx}.txt"
        if args.resume:
            check_split_unchanged(train_images, train_txt)
            check_split_unchanged(val_images, val_txt)
        fp.write_split(train_images, train_txt)
        fp.write_split(val_images, val_txt)
        yaml_file = fp.write_data_yaml(train_txt, val_txt,
                                       folds_split_dir / f"data_fold_{fold_idx}.yaml")

        run_name = f"fold_{fold_idx}"
        train_kwargs = run_train_kwargs(args, yaml_file, output_dir, run_name)
        _train_run(start_weights(fold_idx), train_kwargs, states.get(run_name, "missing"),
                   args.stop_epoch)
        logger.info(f"Fold {fold_idx + 1} finished successfully.")

    logger.info("\nAll training folds completed successfully!")


# ---------------------------------------------------------------------------
# Configuration record
# ---------------------------------------------------------------------------

def train_config(args: argparse.Namespace, cfg: fp.PreprocessConfig, command: list[str], *,
                 group: str, final: dict | None = None) -> dict:
    """The TRAIN_CONFIG record of a run, from its resolved arguments.

    Everything that tells two groups apart: the dataset preprocessing, which
    Ultralytics' args.yaml does not record, next to the training settings,
    which it does. Runs that predate this record got one reconstructed by
    backfill_train_config.py (since removed): those say source "backfilled".
    """
    if args.retrain_model_ID:
        start = {"pretrained_model": None,
                 "retrain_from": {"run": args.retrain_model_ID, "fold": args.retrain_model_fold}}
    else:
        start = {"pretrained_model": Path(args.pretrained_model).name, "retrain_from": None}
    record = {
        "schema": TRAIN_CONFIG_SCHEMA,
        "training_id": args.training_id,
        "group": group,
        "kind": "final" if final else ("full_train" if args.full_train else "kfold"),
        "source": "recorded",
        "written": datetime.now().isoformat(timespec="seconds"),
        "command": shlex.join(command),
        "config": {
            # 'correct-labels/train'; runs before the train/test split say 'correct-labels'
            "dataset": paths.dataset_label(paths.resolve_dataset_dir(args.dataset_dir)),
            **start,
            "imgsz": args.imgsz,
            "online_augment": args.online_augment,
            "preprocessing": cfg.preprocess,
            "preprocessing_version": cfg.version,
            "excluded_sources": list(cfg.exclude_sources) or None,
            "background_ratio": cfg.background_ratio if cfg.preprocess else None,
            "strata": cfg.resolved_strata,
            "split_method": cfg.split_method,
            "n_folds": None if cfg.full_train else cfg.n_folds,
            "seed": args.seed,
            # v1 folds only reproduce under the hash seed they were made with.
            "pythonhashseed": os.environ.get("PYTHONHASHSEED") if cfg.version == "v1" else None,
            "epochs": args.epochs,
            "stop_epoch": args.stop_epoch,
            "patience": 0 if cfg.full_train else args.patience,
            "batch": args.batch,
            "optimizer": args.optimizer,
            "lr0": args.lr0,
            "warmup_epochs": args.warmup_epochs,
            "cls": args.cls,
            "box": args.box,
            "one2many_head": args.one2many_head,
        },
        "augmentation": dict(AUGMENT_ON if args.online_augment else AUGMENT_OFF),
    }
    if final:
        record["final"] = final
    return record


def write_train_config(output_dir: Path, record: dict, keep_existing: bool = False) -> None:
    """Writes the run's train_config.json (kept as is under keep_existing)."""
    path = output_dir / TRAIN_CONFIG
    if keep_existing and path.exists():
        # A resumed run keeps the record of the command that started it.
        return
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    logger.info(f"Training configuration written: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None, final: dict | None = None) -> int:
    """Trains a run. `final` is train_final.py's record of a final model."""
    args = parse_args(argv)
    args.seed = fp.resolve_seed(args.seed)
    fp.out.verbose = args.verbose
    if (args.retrain_model_ID is None) != (args.retrain_model_fold is None):
        logger.error("--retrain-model-ID and --retrain-model-fold must be used together.")
        return 1
    if args.retrain_model_fold == SAME_FOLD and args.full_train:
        logger.error(f"--retrain-model-fold {SAME_FOLD} pairs folds, and --full-train has none.")
        return 1
    if args.stop_epoch is not None and not 1 <= args.stop_epoch <= args.epochs:
        logger.error(f"--stop-epoch must be between 1 and --epochs ({args.epochs}).")
        return 1
    if args.optimizer == "auto" and args.lr0 != DEFAULT_LR0:
        logger.error("--lr0 has no effect with --optimizer auto, which picks its own "
                     "learning rate. Name the optimizer too, e.g. --optimizer SGD.")
        return 1
    if args.obj != 1.0:
        logger.warning(
            "--obj has no effect and is deprecated: it used to be forwarded as "
            "Ultralytics' 'kobj' (keypoint objectness, pose models only), while "
            "YOLO detection loss is box + cls + dfl and has no objectness term."
        )
    if args.one2many_head:
        logger.warning(
            "Validating with the one-to-many head: metrics run "
            "above the existing A_PT_* and NA_PT_* runs, so this run is "
            "NOT directly comparable with them, and early stopping and best.pt "
            "follow a different curve."
        )
    try:
        preprocessing = fp.resolve_preprocessing_version(args)
        fp.check_strata(args.strata, preprocessing)
    except fp.PipelineError as exc:
        logger.error(str(exc))
        return 1
    if preprocessing == "v1":
        logger.warning(
            "Preprocessing v1 (pre-refactor): folds depend on filesystem order and "
            "PYTHONHASHSEED, so the same --seed may not reproduce."
        )
    elif preprocessing != fp.DEFAULT_PREPROCESSING:
        logger.info(f"Preprocessing {preprocessing}: folds are not comparable with "
                    f"{fp.DEFAULT_PREPROCESSING} runs for the same --seed.")
    if args.no_preprocessing:
        logger.warning(
            "Preprocessing disabled: training on the raw dataset, without source "
            "balancing or background thinning. The folds are not comparable with "
            "runs that used them."
        )
    if args.exclude_sources:
        logger.warning(
            f"Sources left out: {' '.join(args.exclude_sources)}. The folds are not "
            f"comparable with runs that kept them; see 'excluded sources' below.")
    if args.strata != "auto":
        logger.info(f"Strata forced to '{args.strata}': the folds are not comparable "
                    f"with runs that left --strata on auto.")
    if args.optimizer != "auto" and args.warmup_epochs > 0:
        # Ultralytics zeroes warmup_bias_lr only under 'auto'.
        logger.warning(
            f"--optimizer {args.optimizer} with a warmup: biases start at "
            f"warmup_bias_lr 0.1 and fall to --lr0 {args.lr0}. On a model that "
            f"is already trained, consider --warmup-epochs 0."
        )

    try:
        import ultralytics.utils
        from ultralytics import settings
        weights_dir = paths.PRETRAINED_MODELS_DIR
        settings.update({"weights_dir": str(weights_dir)})
        # WEIGHTS_DIR is copied from the settings when ultralytics is imported,
        # so the update above only reaches the next process. The AMP check
        # reads WEIGHTS_DIR, not the settings, and without this it downloads
        # its own yolo26n.pt into <repo>/weights/ on a fresh config.
        ultralytics.utils.WEIGHTS_DIR = weights_dir
        for stray in SCRIPT_DIR.glob("yolo*.pt"):
            stray.unlink()
        if args.retrain_model_ID:
            resolve_retrain_run(args)
        start_weights = resolve_start_weights(args, weights_dir)
        # Trained_models/<group>/<training-id>; a final model goes to the group
        # it was retrained from (train_final.py), any other run to its base name.
        output_dir = ms.run_dir(args.training_id, Path(args.output_dir).resolve(),
                                group=final["group"] if final else None)
        output_dir.mkdir(parents=True, exist_ok=True)

        states: dict[str, str] = {}
        if args.resume:
            # Before the dataset is prepared: the folds depend on the run's seed.
            states = prepare_resume(args, output_dir, run_names(args))
            if all(state == "done" for state in states.values()):
                logger.info(f"--resume: {args.training_id} is already complete, nothing to do.")
                return 0

        cfg = fp.PreprocessConfig.from_args(args)
        command = [Path(sys.argv[0]).name, *sys.argv[1:]]
        write_train_config(output_dir, train_config(args, cfg, command, final=final,
                                                    group=output_dir.parent.name),
                           keep_existing=args.resume)
        ms.write_group_config(output_dir.parent)
        _, curated = fp.prepare(paths.resolve_dataset_dir(Path(args.dataset_dir).resolve()), cfg)
        # Document the exact split this run trains on, in the same format the
        # simulator prints, so a training log is self-contained.
        fp.simulate_and_report(curated, cfg, verbose=True)
        fp.out.line()

        if cfg.full_train:
            run_full_train(args, curated, output_dir, start_weights(0), states)
        else:
            run_kfold(args, curated, cfg, output_dir, start_weights, states)
        return 0

    except (fp.PipelineError, ms.LayoutError) as exc:
        logger.error(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())

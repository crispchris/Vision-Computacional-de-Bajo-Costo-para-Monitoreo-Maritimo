#!/usr/bin/env python3
"""
Fold Inspector: rebuilds the K-fold split of a training run and prints the
composition of each fold's validation set (per source, per group, per stratum).
Optionally exports each validation set as images/ + labels/ folders that
Auxiliar/Datasets/bbox_viewer.py can open.

Usage examples
--------------
# Report every fold of the split a run with seed 409150 used (default v3 pipeline)
python Auxiliar/Models/inspect_fold.py --seed 409150

# Only fold 1, with the per-group detail, exported as copies (no symlinks on Windows)
python Auxiliar/Models/inspect_fold.py --seed 409150 --fold 1 -v --export --copy --output ./fold_inspection

# Reproduce the split of a v2 run (A_PTv2_*): 5 folds, fixed density bins
python Auxiliar/Models/inspect_fold.py --seed 409150 --preprocessing v2 --n-folds 5 --bg-ratio auto

# Same as --preprocessing v2, through its alias
python Auxiliar/Models/inspect_fold.py --seed 409150 --legacy-preprocessing

# Raw dataset (no source balancing or background thinning), ship-vs-background strata
python Auxiliar/Models/inspect_fold.py --seed 409150 --no-preprocessing --strata ship_bg --split-method stratified_group

# Another dataset folder, leaving the public dsP sources and dsY5 out of the pool
python Auxiliar/Models/inspect_fold.py --dataset <path/to/dataset> --seed 409150 --exclude-sources dsP dsY5

Notes
-----
- The folds come from Trainings/fold_pipeline.py, the same code train_YOLO.py
  runs, so what is inspected here is what the model actually validated on.
  The flags must match the run's (seed, --n-folds, --background-ratio as
  --bg-ratio, --preprocessing, --strata, --split-method, --exclude-sources).
  (Before the pipeline was unified this script carried its own, older
  background-balancing algorithm and produced different folds than the trainer.)
- --seed 0 (the default) draws a new seed from the clock, i.e. a random split.
- --dataset defaults to the train split (project_paths.TRAIN_POOL_DIR).
- Output structure with --export:
    {output}/fold_{N}/images/   <- symlinks (or copies) of the original images
    {output}/fold_{N}/labels/   <- symlinks (or copies) of the original labels
"""

import argparse
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

# The shared pipeline lives next to the training script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import fold_pipeline as fp  # noqa: E402
import project_paths as paths  # noqa: E402



# ===========================================================================
# Report + export
# ===========================================================================

def print_fold_report(
    fold_idx: int,
    val_imgs: list[Path],
    val_labels: list[Path],
    val_strata: list[str],
    stats: dict[str, fp.LabelStat],
) -> None:
    """Prints a detailed composition report for one fold's val set."""
    fp.out.section(f"fold {fold_idx} validation set", f"{len(val_imgs)} images")

    by_source: dict[str, list[int]] = {}
    for i, img in enumerate(val_imgs):
        by_source.setdefault(fp.get_source_id(img.stem), []).append(i)

    fp.out.item(f"{'source':<8}{'images':>8}{'ship':>7}{'bg':>6}{'groups':>8}")
    for src in sorted(by_source, key=fp.sort_source_key):
        indices = by_source[src]
        n_bg = sum(1 for i in indices if stats[val_labels[i].stem].is_empty)

        by_group: dict[str, list[Path]] = {}
        for i in indices:
            by_group.setdefault(fp.get_base_image_id(val_imgs[i].stem), []).append(val_imgs[i])

        fp.out.item(f"{src:<8}{len(indices):>8}{len(indices) - n_bg:>7}{n_bg:>6}{len(by_group):>8}")
        for gid in sorted(by_group):
            fp.out.detail(f"{gid:<32}{len(by_group[gid]):>4} images")

    fp.out.line()
    fp.out.item(f"{'stratum':<28}{'images':>8}")
    for stratum, count in sorted(Counter(val_strata).items()):
        fp.out.item(f"{stratum:<28}{count:>8}")


def export_fold(
    fold_idx: int,
    val_imgs: list[Path],
    val_labels: list[Path],
    output_dir: Path,
    use_copy: bool = False,
) -> None:
    """Creates a bbox-viewer-compatible directory with symlinks or copies."""
    fold_dir = output_dir / f"fold_{fold_idx}"
    img_out = fold_dir / "images"
    lbl_out = fold_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    link_fn = shutil.copy2 if use_copy else os.symlink

    for img, lbl in zip(val_imgs, val_labels):
        img_dst = img_out / img.name
        lbl_dst = lbl_out / lbl.name
        if not img_dst.exists():
            link_fn(str(img.resolve()), str(img_dst))
        if not lbl_dst.exists():
            link_fn(str(lbl.resolve()), str(lbl_dst))

    fp.out.note(f"exported {len(val_imgs)} images -> {fold_dir}")


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: list[str] | None = None) -> int:
    """Parses the CLI, rebuilds the folds, reports (and exports) them; returns the exit code."""
    parser = argparse.ArgumentParser(
        description="Inspect fold composition from the shared train_YOLO.py pipeline."
    )
    parser.add_argument("--dataset", type=str, default=str(paths.TRAIN_POOL_DIR),
                        help="Path to the dataset (default: the train split)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed to reproduce a specific split. 0 = random (default).")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--bg-ratio", type=str, default="auto",
                        help="Background ratio, matching train_YOLO.py --background-ratio")
    parser.add_argument("--split-method", type=str, default="stratified_group",
                        choices=["stratified", "group", "stratified_group", "balanced"])
    parser.add_argument("--fold", type=int, default=None,
                        help="Inspect only this fold (0-indexed). Default: all folds.")
    parser.add_argument("--output", type=str, default="./fold_inspection",
                        help="Output directory for exported fold images")
    parser.add_argument("--copy", action="store_true",
                        help="Copy files instead of symlinking (use on Windows)")
    parser.add_argument("--export", action="store_true",
                        help="Export val images to output dir for bbox viewer")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show per-group and per-stratum detail.")
    fp.add_preprocessing_version_args(parser)
    parser.add_argument("--no-preprocessing", action="store_true",
                        help="Skip source balancing and background thinning (see train_YOLO.py).")

    args = parser.parse_args(argv)
    fp.out.verbose = args.verbose
    try:
        version = fp.resolve_preprocessing_version(args)
        fp.check_strata(args.strata, version)
    except fp.PipelineError as exc:
        parser.error(str(exc))

    cfg = fp.PreprocessConfig(
        n_folds=args.n_folds,
        background_ratio=args.bg_ratio,
        seed=fp.resolve_seed(args.seed),
        split_method=args.split_method,
        preprocess=not args.no_preprocessing,
        strata=args.strata,
        version=version,
    )

    try:
        _, curated = fp.prepare(paths.resolve_dataset_dir(Path(args.dataset).resolve()), cfg)
    except fp.PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output_dir = Path(args.output).resolve()

    for fold_idx, _train_idx, val_idx in fp.iter_folds(curated, cfg):
        if args.fold is not None and fold_idx != args.fold:
            continue

        val_imgs = [curated.images[i] for i in val_idx]
        val_labels = [curated.labels[i] for i in val_idx]
        val_strata = [curated.Y[i] for i in val_idx]

        print_fold_report(fold_idx, val_imgs, val_labels, val_strata, curated.stats)

        if args.export:
            export_fold(fold_idx, val_imgs, val_labels, output_dir, args.copy)

    if args.export:
        print("\nDone! Open fold directories with the BBox Viewer:")
        print(f"  Dataset path: {output_dir / 'fold_N'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

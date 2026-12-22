#!/usr/bin/env python3
"""
K-fold simulation: reports what the preprocessing does to the data, before it
(raw sources and group sizes), during it (source balancing, background
thinning, stratum collapse) and after it (how each fold ends up composed).
It never trains.

Usage examples
--------------
# One simulation with a fixed 20% background target, full report
python Auxiliar/Models/simulate_folds.py --seed 12345 --bg-ratio 0.2

# How stable is the distribution across 200 splits (replayable with --seed)?
python Auxiliar/Models/simulate_folds.py --trials 200 --seed 99

# Seed-free deterministic split, 10 folds, with the per-group/per-stratum detail
python Auxiliar/Models/simulate_folds.py --split-method balanced --n-folds 10 -v

# Also write the train/val lists and data yamls into Trained_models/check/check/
python Auxiliar/Models/simulate_folds.py --seed 12345 --write-splits --training-id check

# Raw dataset, ship-vs-background strata, without the public dsP sources
python Auxiliar/Models/simulate_folds.py --seed 12345 --no-preprocessing --strata ship_bg --exclude-sources dsP

# An older preprocessing (v1 is only reproducible with PYTHONHASHSEED=0); the alias of v2
PYTHONHASHSEED=0 python Auxiliar/Models/simulate_folds.py --seed 12345 --preprocessing v1
python Auxiliar/Models/simulate_folds.py --seed 12345 --legacy-preprocessing

# Another dataset folder (with images/ and labels/)
python Auxiliar/Models/simulate_folds.py --dataset <path/to/dataset> --seed 12345

Notes
-----
- It drives Trainings/fold_pipeline.py, the same module train_YOLO.py uses,
  so what you see here is exactly what a training run would get. The pipeline
  used to be copy-pasted into this file and kept in sync by hand, which is how
  it silently drifted apart from the trainer.
- --seed 0 (the default) draws a random seed from the clock; with --trials > 1
  the seed drives the generator of the per-trial seeds instead.
- --write-splits needs a single simulation (no --trials). --output-dir
  defaults to the project's Trained_models/ (project_paths.TRAINED_MODELS_DIR),
  wherever the script is run from. The files go to
  <output-dir>/<group>/<training-id>/.
- --dataset defaults to the train split (project_paths.TRAIN_POOL_DIR).
"""

import argparse
import random
import sys
from pathlib import Path

from tqdm import tqdm

# The shared pipeline lives next to the training script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import fold_pipeline as fp  # noqa: E402
import model_store as ms  # noqa: E402
import project_paths as paths  # noqa: E402

DEFAULT_DATASET = str(paths.TRAIN_POOL_DIR)


def _config(args, seed: int) -> fp.PreprocessConfig:
    """The pipeline configuration of the CLI arguments, with `seed`."""
    return fp.PreprocessConfig(
        n_folds=args.n_folds,
        background_ratio=str(args.bg_ratio),
        seed=seed,
        split_method=args.split_method,
        preprocess=not args.no_preprocessing,
        strata=args.strata,
        version=args.version,
        exclude_sources=tuple(args.exclude_sources or ()),
    )


def simulate_folds(
    dataset_dir: str,
    n_folds: int = 5,
    bg_ratio: str = "auto",
    seed: int | None = None,
    verbose: bool = True,
) -> dict[str, str] | None:
    """Runs one simulation.

    Returns ``{source: "Balanced" | "Unbalanced" | "Block"}``, or None on error.
    """
    cfg = fp.PreprocessConfig(
        n_folds=n_folds, background_ratio=str(bg_ratio),
        seed=fp.resolve_seed(seed or 0),
    )
    try:
        _, curated = fp.prepare(Path(dataset_dir).resolve(), cfg)
    except fp.PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    return fp.simulate_and_report(curated, cfg, verbose=verbose).source_statuses


def _run_trials(args) -> int:
    """Repeats the simulation N times to study how stable the distribution is.

    This is a variance study, not a seed hunt: what matters is whether a source
    reliably gets a fair share of validation across runs, and how much of any
    instability is even avoidable.  The dataset is scanned once and reused,
    which is RNG-neutral because scanning consumes no randomness.
    """
    try:
        scan = fp.scan_dataset(args.dataset, sort_files=_config(args, 0).sort_files)
    except fp.PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Per-trial stage output would be N copies of the same thing; the aggregate
    # is the point here.
    fp.out.enabled = False

    # A dedicated stream, so the candidate seeds do not depend on how much
    # randomness the pipeline itself consumed. Makes the study replayable.
    seed_rng = random.Random(args.seed or None)

    per_source: dict[str, fp.TrialStats] = {}
    curated_sizes: list[int] = []
    bg_shares: list[float] = []
    target_bg_ratio: float | None = None
    bg_ratio_origin = ""
    best_seed: int | None = None
    max_balanced = -1

    for _ in tqdm(range(args.trials), desc=f"Simulating {args.trials} splits"):
        trial_seed = seed_rng.randint(0, 1_000_000)
        cfg = _config(args, trial_seed)
        _, curated = fp.prepare(args.dataset, cfg, scan=scan)
        result = fp.simulate_and_report(curated, cfg, verbose=False)

        curated_sizes.append(result.n_images)
        bg_shares.append(int(curated.is_bg.sum()) / max(len(curated), 1))
        target_bg_ratio = curated.effective_bg_ratio
        bg_ratio_origin = curated.bg_ratio_origin
        group_sizes = curated.group_sizes_by_source
        balanced = 0
        for src, status in result.source_statuses.items():
            per_source.setdefault(src, fp.TrialStats()).add(
                result.source_history.get(src, []),
                fp.structural_floor(group_sizes.get(src, []), args.n_folds),
                status,
            )
            if status == "Balanced":
                balanced += 1

        if balanced > max_balanced:
            max_balanced, best_seed = balanced, trial_seed

    fp.out.enabled = True

    fp.print_trials_summary(
        per_source, args.trials, args.n_folds,
        curated_sizes=curated_sizes, bg_shares=bg_shares,
        target_bg_ratio=target_bg_ratio, bg_ratio_origin=bg_ratio_origin,
        best_seed=best_seed, max_balanced=max_balanced,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parses the CLI and runs one simulation (or --trials of them); returns the exit code."""
    parser = argparse.ArgumentParser(
        description="Report how the preprocessing composes the cross-validation folds."
    )
    parser.add_argument(
        "--dataset", type=str, default=DEFAULT_DATASET,
        help="Path to the dataset (containing 'images' and 'labels' folders)",
    )
    parser.add_argument(
        "--bg-ratio", type=str, default="auto",
        help=(
            "Target proportion of background images. Use a float (e.g. 0.1) for "
            "a fixed target, or 'auto' (default) to reproduce the raw dataset's "
            "background proportion."
        ),
    )
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Number of cross-validation folds")
    parser.add_argument(
        "--split-method", type=str, default="stratified_group",
        choices=["stratified", "group", "stratified_group", "balanced"],
        help="Data split method, matching train_YOLO.py",
    )
    parser.add_argument(
        "--trials", type=int, default=1,
        help="Repeat the simulation N times and report distribution stability.",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help=(
            "Seed for a single simulation (0 = random). With --trials > 1 it "
            "seeds the candidate-seed generator, making the study replayable."
        ),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Show per-group and per-stratum detail instead of just the summaries.",
    )
    fp.add_preprocessing_version_args(parser)
    parser.add_argument(
        "--no-preprocessing", action="store_true",
        help="Skip source balancing and background thinning (see train_YOLO.py).",
    )
    parser.add_argument(
        "--write-splits", action="store_true",
        help="Also write the train/val lists and data yaml this config would produce.",
    )
    parser.add_argument("--output-dir", type=str, default=str(paths.TRAINED_MODELS_DIR))
    parser.add_argument("--training-id", type=str, default="simulated_folds")

    args = parser.parse_args(argv)
    args.dataset = str(paths.resolve_dataset_dir(Path(args.dataset).resolve()))
    fp.out.verbose = args.verbose
    try:
        args.version = fp.resolve_preprocessing_version(args)
        fp.check_strata(args.strata, args.version)
    except fp.PipelineError as exc:
        parser.error(str(exc))

    if args.trials > 1:
        if args.write_splits:
            parser.error("--write-splits needs a single simulation; drop --trials.")
        return _run_trials(args)

    seed = fp.resolve_seed(args.seed)
    cfg = _config(args, seed)
    try:
        _, curated = fp.prepare(args.dataset, cfg)
    except fp.PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    fp.simulate_and_report(curated, cfg, verbose=True)

    if args.write_splits:
        output_dir = ms.run_dir(args.training_id, Path(args.output_dir).resolve())
        fp.write_split_files(curated, cfg, output_dir)
        fp.out.section("wrote", str(output_dir))
    fp.out.line()
    return 0


if __name__ == "__main__":
    sys.exit(main())

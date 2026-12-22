#!/usr/bin/env python3
"""
Compare the cross-validated YOLO runs of one group, of several groups, or the
final models of Trainings/train_final.py: per-fold metrics on each fold's own
validation set, on a holdout common to everything compared and, optionally,
on the test set, with tests between groups and a verdict on the best fold.

Usage examples
--------------
# List the groups (and their numbered runs) found under Trained_models/
python Auxiliar/Models/compare_models.py --list

# Rank the runs of one group on the holdout and write the choice into its group_config.json
python Auxiliar/Models/compare_models.py --group A_PTF

# The same, setting a final model against the group's folds, then measuring all on the test set
python Auxiliar/Models/compare_models.py --group A_PTF --final A_PTF_final --test

# Compare some runs of a group on their own validation sets only (nothing is written)
python Auxiliar/Models/compare_models.py --ids A_PTF_1 A_PTF_3 --no-holdout

# Compare two groups on one common holdout, verdict by number of metrics won
python Auxiliar/Models/compare_models.py --compare A_PTF NA_PTF --rank-by wins

# Compare two groups and their final models, at most 100 holdout images per source
python Auxiliar/Models/compare_models.py --compare A_PTF NA_PTF --final A_PTF_final NA_PTF_final --holdout-per-source 100

# Only the test-set half of the call above (can run at the same time as it)
python Auxiliar/Models/compare_models.py --compare A_PTF NA_PTF --final A_PTF_final NA_PTF_final --test-only

# Compare every local group but two, also logging to the default MLflow store
python Auxiliar/Models/compare_models.py --compare-all --exclude NA_NdsP0_224_PTF NANP_NdsP0_224_PTF --mlflow

# Compare final models among themselves on the images none trained on, then on the test set
python Auxiliar/Models/compare_models.py --finals A_PTF_final NA_PTF_final --test

# Validate everything again (ignore the cache), with another models dir, workbook and MLflow server
python Auxiliar/Models/compare_models.py --group NA_PTF --force --base-path Trained_models --excel Excel/Original/model_metrics_copy.xlsx --mlflow http://localhost:5000 --mlflow-experiment compare_models_test

Notes
-----
Every evaluation inserts or updates its per-fold metrics in an Excel workbook
(default Excel/Original/model_metrics.xlsx, see metrics_excel.py) together with the
SHA of the weights it measured. A later run reuses those rows instead of
validating again while the weights are unchanged; --force validates
everything again and --excel changes the workbook location.

An old QAT run (Q_*, from train_YOLO.py --qat, before QAT moved to
Auxiliar/Compressed/compress_model.py) is measured on its best_float.pt: the
same weights as its best.pt without the ModelOpt quantizers, so it is
evaluated in float like every other group. What int8 costs each group is
measured on the exported model by Auxiliar/Compressed/compress_model.py.

--compare takes two or more groups and validates every fold twice. First on
its own validation set, which is what training reported, but every run was
split with its own seed, so no two folds (not even run k of each group) share
images. Then on one holdout set common to every compared group: images of the
shared pool that no compared fold used for training or validation. The groups
are compared on both, and the verdict ranks the folds on the holdout, the only
set where they are measured on the same images and none of them chose its
best.pt on it. Compare all the groups you want to rank in a single call: the
holdout depends on which groups take part, so two separate comparisons are
measured on different images and their results cannot be chained.

--test measures every fold and every --final model, after the verdict, on
the test set, Dataset/labeled/correct-labels/test: sources
no run ever trained or validated on. It is reported apart and never decides
anything; choosing a model by its test score would make the test set one
more validation set and its numbers optimistic. Its results go to the Test
sheet of the workbook, which keeps only the latest test set: a fold measured
on an older one (before a dsT source was added) is measured again.

--test-only measures the test set alone, exactly as --test does, without the
own val sets, the holdout or the verdict: nothing on the test set depends on
them (the --final models are set against their group's folds on the test set
too). It splits a --test call in two that can run at the same time, the same
call without --test and the same call with --test-only.

--group (and --ids) works the same way with a single group: the folds on
their own validation sets, then on the holdout of that group alone (images
none of its folds used), a ranking of the runs by their fold mean and the
verdict on the best fold. The best run is the one to pass to
Trainings/train_final.py --data-from; the gap to the second is set against
the spread of the run means, since the runs of a group differ only by their
seed. --group writes that choice into the group's group_config.json, under
'selection', with the holdout, the criterion and the weights it was decided
on (see model_store.write_group_config). --no-holdout ranks on the own
validation sets instead and writes nothing.

--final adds to a --group or a --compare the final models
Trainings/train_final.py retrains on all the data of one run. They are
validated on the same holdout and set against the folds of the group they
came from: a final model should do at least as well as that group's fold mean.

--finals compares final models among themselves, without their groups, on
the pool images none of them trained on. Each final trains on the curated set
of a single run, so far more of the pool stays unseen than when whole groups
are compared. It also reports the dsY and dsP images apart. Like --compare,
the holdout depends on which finals take part: compare every final you want
to rank in one call, and call again with all of them after training a new one.

--mlflow also copies everything measured, the tests between groups, the
verdict and the printed report into MLflow (see mlflow_tracking.py).
"""

import argparse
import hashlib
import logging
import random
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from cv_stats import fmt_pm, holm, mean_sd, welch
from metrics_excel import (
    load_holdout_metrics, load_metrics, load_test_metrics, save_holdout_metrics,
    save_metrics, save_test_metrics, weights_sha,
)
from mlflow_tracking import DEFAULT_EXPERIMENT, DEFAULT_TRACKING_URI, open_tracker

# The fold grouping and source IDs come from the training pipeline itself.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import fold_pipeline as fp  # noqa: E402
import model_store as ms  # noqa: E402
import project_paths as paths  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = paths.PROJECT_ROOT
DEFAULT_BASE_PATH = ms.TRAINED_MODELS_DIR
DEFAULT_EXCEL_PATH = paths.EXCEL_ORIGINAL_DIR / "model_metrics.xlsx"
LABELS = ['ship']
METRICS = [
    ('map50', 'mAP50'),
    ('map50-95', 'mAP50-95'),
    ('precision', 'Precision'),
    ('recall', 'Recall'),
]
METRIC_TITLES = dict(METRICS)
PROJECT_NAME = "Tiny_Machine_Learning_For_Aereal_Ship_Detecion"
# The pipeline's suffixes plus .bmp: a .bmp in the pool is never in a fold, so
# it is always a holdout candidate.
IMAGE_SUFFIXES = {*fp.IMAGE_SUFFIXES, '.bmp'}
# Written by Trainings/train_final.py next to the final model it trains.
FINAL_INFO = "final_train.yaml"
# Written next to best.pt by the old train_YOLO.py --qat runs (Q_*): the same
# weights without the ModelOpt quantizers. Measuring it keeps a QAT fold in
# float like every other group, instead of under ModelOpt's simulated int8,
# which the LiteRT export discards anyway when it recalibrates.
QAT_FLOAT_WEIGHTS = "best_float.pt"
# Fixed so the same comparison always draws the same holdout sample.
HOLDOUT_SEED = 0
DEFAULT_HOLDOUT_PER_SOURCE = 200


def parse_args():
    """Parse the command line; --test-only also sets args.test."""
    parser = argparse.ArgumentParser(
        description="Compare metrics across multiple trained models of the same group."
    )
    parser.add_argument(
        "--base-path", type=str, default=str(DEFAULT_BASE_PATH),
        help="Base directory containing trained model folders",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--group", type=str,
        help="Group prefix to compare (e.g. 'NA_PTF' matches NA_PTF_1, NA_PTF_2, ...)",
    )
    group.add_argument(
        "--ids", nargs="+", type=str,
        help="Specific model IDs to compare (e.g. NA_PTF_1 NA_PTF_3)",
    )
    group.add_argument(
        "--compare", nargs="+", type=str, metavar="GROUP",
        help="Compare two or more groups (e.g. A_PTF NA_PTF ANP_PTF) on one common "
             "holdout: per-group reports, tests of the differences between "
             "groups and a verdict on the best fold",
    )
    group.add_argument(
        "--compare-all", action="store_true",
        help="Like --compare, with every group under --base-path (minus --exclude)",
    )
    group.add_argument(
        "--finals", nargs="+", type=str, metavar="RUN",
        help="Compare final models of Trainings/train_final.py among themselves "
             "(e.g. A_PTF_final NA_PTF_final) on their common holdout: images "
             "none of them trained on",
    )
    group.add_argument(
        "--list", action="store_true",
        help="List available model groups and exit",
    )
    parser.add_argument(
        "--exclude", nargs="+", type=str, default=[], metavar="GROUP",
        help="--compare-all only: groups to leave out (e.g. NA_NdsP0_224_PTF NANP_NdsP0_224_PTF)",
    )
    parser.add_argument(
        "--final", nargs="+", type=str, default=[], metavar="RUN",
        help="--group/--compare/--compare-all only: final models trained by "
             "Trainings/train_final.py (e.g. A_PTF_final), validated on the "
             "holdout and set against the folds of their group, which must be the "
             "--group or one of the compared ones",
    )
    parser.add_argument(
        "--excel", type=str, default=str(DEFAULT_EXCEL_PATH),
        help="Excel workbook where the per-fold metrics are inserted or updated "
             f"(default: Excel/Original/{DEFAULT_EXCEL_PATH.name} at the project root)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Validate every fold again instead of reusing the metrics stored "
             "in the Excel workbook for unchanged weights",
    )
    test = parser.add_mutually_exclusive_group()
    test.add_argument(
        "--test", action="store_true",
        help="Also measure every fold (and --final model) on the test set, "
             "correct-labels/test, saved to the Test sheet. With --compare it runs "
             "after the verdict and never changes it",
    )
    test.add_argument(
        "--test-only", action="store_true",
        help="Measure only the test set, as --test does, skipping the own val "
             "sets, the holdout and the verdict, so it can run at the same time as "
             "the same call without --test",
    )
    parser.add_argument(
        "--no-holdout", action="store_true",
        help="--group/--ids/--compare: skip the holdout set and rank the runs and "
             "folds on their own validation sets",
    )
    parser.add_argument(
        "--holdout-per-source", type=int, default=DEFAULT_HOLDOUT_PER_SOURCE,
        help="Maximum holdout images per source (dsP0, dsY5, ...), so the large "
             f"public sources do not set the result alone; 0 = no cap "
             f"(default: {DEFAULT_HOLDOUT_PER_SOURCE})",
    )
    parser.add_argument(
        "--rank-by", choices=[key for key, _ in METRICS] + ['wins'], default='map50-95',
        help="Verdict criterion: one metric (ties broken by mean rank across "
             "metrics), or 'wins' = most metrics where the fold is the best "
             "(default: map50-95, the fitness Ultralytics chose best.pt with)",
    )
    parser.add_argument(
        "--mlflow", nargs="?", const=DEFAULT_TRACKING_URI, default=None, metavar="URI",
        help="Also log the evaluation to MLflow: to the SQLite store under "
             "Auxiliar/Models/mlflow/, or to URI when given (e.g. http://host:5000)",
    )
    parser.add_argument(
        "--mlflow-experiment", type=str, default=DEFAULT_EXPERIMENT,
        help=f"MLflow experiment to log to (default: {DEFAULT_EXPERIMENT})",
    )
    args = parser.parse_args()
    if args.test_only and args.no_holdout:
        parser.error("--no-holdout does nothing with --test-only, which skips the holdout")
    # --test-only is --test without everything before it.
    args.test = args.test or args.test_only
    return args


def adapt_path(raw_line):
    """A path a run recorded on another machine, made local and current.

    Current twice over: runs moved into group folders (ms.relocate) and the
    pool moved into correct-labels/train (paths.relocate_dataset_path).
    """
    raw_line = paths.relocate_dataset_path(ms.relocate(raw_line))
    if PROJECT_NAME not in raw_line:
        return raw_line
    start_index = raw_line.find(PROJECT_NAME)
    path_remainder = raw_line[start_index + len(PROJECT_NAME):]
    if path_remainder.startswith('/'):
        path_remainder = path_remainder[1:]
    prefix = raw_line[:start_index]
    if ": " in prefix:
        key_part = prefix.split(": ")[0] + ": "
        return key_part + str(PROJECT_ROOT) + "/" + path_remainder
    return str(PROJECT_ROOT) + "/" + path_remainder


def run_key(model_id):
    """Sort key that puts NA_PT_2 before NA_PT_10."""
    prefix, _, suffix = model_id.rpartition("_")
    if prefix and suffix.isdigit():
        return prefix, int(suffix)
    return model_id, -1


def find_groups(base_path):
    """{group: its numbered runs}, from <base_path>/<group>/<run> (finals left out)."""
    groups = {}
    for run in ms.run_dirs(base_path):
        if run_key(run.name)[1] >= 0:   # finals are compared through --final
            groups.setdefault(run.parent.name, []).append(run.name)
    for ids in groups.values():
        ids.sort(key=run_key)
    return groups


def resolve_group(groups, prefix):
    """The run IDs of group `prefix`, or exit listing the available groups."""
    if prefix not in groups:
        logger.error(
            f"Group '{prefix}' not found. Available: {', '.join(sorted(groups.keys()))}"
        )
        sys.exit(1)
    return groups[prefix]


def get_models(args):
    """The runs to evaluate after checking the flag combinations.

    {group: [(run ID, dir)]} for --compare/--compare-all, [(run ID, dir)] for
    --group/--ids, None for --finals; --list prints the groups and exits.
    """
    base_path = Path(args.base_path)
    if args.list:
        groups = find_groups(base_path)
        print("Available model groups:")
        for prefix, ids in sorted(groups.items()):
            print(f"  {prefix}: {', '.join(ids)}")
        sys.exit(0)

    if args.exclude and not args.compare_all:
        logger.error("--exclude only applies to --compare-all")
        sys.exit(1)
    if args.final and not (args.group or args.compare or args.compare_all):
        logger.error("--final only applies to --group, --compare and --compare-all "
                     "(--finals compares final models among themselves)")
        sys.exit(1)
    if args.final and args.no_holdout:
        logger.error("--final needs the holdout: drop --no-holdout")
        sys.exit(1)
    if args.finals:
        repeated = sorted({r for r in args.finals if args.finals.count(r) > 1})
        if repeated:
            logger.error(f"--finals got the same model more than once: {', '.join(repeated)}")
            sys.exit(1)
        if args.no_holdout:
            logger.error("--finals are measured on their common holdout: drop --no-holdout")
            sys.exit(1)
        return None
    if args.compare_all:
        groups = find_groups(base_path)
        unknown = sorted(set(args.exclude) - set(groups))
        if unknown:
            logger.error(f"--exclude: group(s) not found: {', '.join(unknown)}. "
                         f"Available: {', '.join(sorted(groups))}")
            sys.exit(1)
        # From here on --compare-all is a --compare with every group.
        args.compare = [g for g in sorted(groups) if g not in args.exclude]
        logger.info(f"Comparing all groups: {', '.join(args.compare)}"
                    + (f" (excluded: {', '.join(args.exclude)})" if args.exclude else ""))

    if args.compare:
        repeated = sorted({g for g in args.compare if args.compare.count(g) > 1})
        if repeated:
            logger.error(f"--compare got the same group more than once: {', '.join(repeated)}")
            sys.exit(1)
        if len(args.compare) < 2:
            logger.error("--compare needs at least two groups")
            sys.exit(1)
        groups = find_groups(base_path)
        return {
            prefix: [(mid, base_path / prefix / mid) for mid in resolve_group(groups, prefix)]
            for prefix in args.compare
        }

    if args.group:
        groups = find_groups(base_path)
        model_ids = resolve_group(groups, args.group)
    else:
        model_ids = sorted(args.ids, key=run_key)
        for mid in model_ids:
            if ms.find_run(mid, base_path) is None:
                logger.error(f"Model directory not found: {ms.run_dir(mid, base_path)}")
                sys.exit(1)

    return [(mid, ms.run_dir(mid, base_path)) for mid in model_ids]


def data_yaml(model_dir, fold):
    """Path of the data yaml of `fold` in folds_split/."""
    return model_dir / "folds_split" / f"data_fold_{fold}.yaml"


def weights_path(model_dir, fold):
    """The best_float.pt of a QAT fold, the best.pt of any other."""
    weights_dir = model_dir / f"fold_{fold}" / "weights"
    float_copy = weights_dir / QAT_FLOAT_WEIGHTS
    return float_copy if float_copy.exists() else weights_dir / "best.pt"


def split_txt(model_dir, fold, key):
    """The train or val list a fold's data yaml points to, on this machine."""
    with data_yaml(model_dir, fold).open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return Path(adapt_path(data[key]))


def read_list(txt):
    """Image paths of a split list, on this machine."""
    lines = Path(txt).read_text(encoding='utf-8').splitlines()
    return [adapt_path(line.strip()) for line in lines if line.strip()]


def read_split(model_dir, fold, key):
    """Image paths of the `key` ('train' or 'val') split of `fold`, on this machine."""
    return read_list(split_txt(model_dir, fold, key))


def fold_problems(model_dir, n_folds):
    """What is missing for the folds of a run (weights, yamls, split lists, val images)."""
    problems = []
    if not (model_dir / "folds_split").is_dir():
        problems.append("no folds_split/ directory (not a YOLO cross-validation run)")
        return problems
    for i in range(n_folds):
        for path in (weights_path(model_dir, i), data_yaml(model_dir, i)):
            if not path.exists():
                problems.append(f"missing {path.relative_to(model_dir)}")
        if data_yaml(model_dir, i).exists():
            for key in ('train', 'val'):
                txt = split_txt(model_dir, i, key)
                if not txt.exists():
                    problems.append(f"fold {i}: {key} list not found: {txt}")
            val_txt = split_txt(model_dir, i, 'val')
            if val_txt.exists():
                images = read_split(model_dir, i, 'val')
                missing = [p for p in images if not Path(p).exists()]
                if missing:
                    problems.append(f"fold {i}: {len(missing)} of {len(images)} val images "
                                    f"not found on this machine, e.g. {missing[0]}")
    return problems


def check_models(models):
    """Return [(model_id, model_dir, n_folds)] or exit listing what is missing.

    Everything is checked before the first validation, so a run that stopped
    halfway through training fails here instead of in the middle of a long
    comparison.
    """
    checked, errors = [], []
    for model_id, model_dir in models:
        folds = sorted(
            int(m.group(1)) for d in model_dir.iterdir()
            if d.is_dir() and (m := re.fullmatch(r"fold_(\d+)", d.name))
        )
        problems = []
        if not folds:
            problems.append("no fold_* directories")
        elif folds != list(range(len(folds))):
            problems.append(f"fold directories are not fold_0..fold_{len(folds) - 1}: {folds}")
        else:
            problems.extend(fold_problems(model_dir, len(folds)))
        errors.extend(f"{model_id}: {p}" for p in problems)
        checked.append((model_id, model_dir, len(folds)))

    if errors:
        for error in errors:
            logger.error(error)
        sys.exit(1)
    return checked


def validate(weights, image_paths):
    """Validate `weights` on `image_paths` and return the 'ship' metrics."""
    from ultralytics import YOLO

    # Everything the validation writes (the list, its yaml, Ultralytics' own
    # save_dir) goes to a temporary directory, so nothing piles up in runs/.
    with tempfile.TemporaryDirectory(prefix="compare_models_", ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        txt_path = tmp / "images.txt"
        txt_path.write_text("\n".join(image_paths) + "\n", encoding='utf-8')
        yaml_path = tmp / "data.yaml"
        with yaml_path.open('w', encoding='utf-8') as f:
            yaml.safe_dump({
                'names': dict(enumerate(LABELS)),
                'train': txt_path.as_posix(),
                'val': txt_path.as_posix(),
            }, f)
        result = YOLO(str(weights)).val(
            data=str(yaml_path), verbose=False, plots=False,
            project=str(tmp), name="val", exist_ok=True,
        )

    metrics = result.box
    for j, label_id in enumerate(metrics.ap_class_index):
        if LABELS[label_id] == 'ship':
            p, r, map50, map95 = metrics.class_result(j)
            return {'map50': float(map50), 'map50-95': float(map95),
                    'precision': float(p), 'recall': float(r)}
    # No ship was predicted or labelled at all.
    return {key: 0.0 for key, _ in METRICS}


def eval_set_name(set_id):
    """'test set' for the --test set (its ID starts with 'test-'), else 'holdout'."""
    return "test set" if set_id.startswith("test-") else "holdout"


def is_test(holdout):
    """Whether `holdout` is the test set (kind 'test')."""
    return bool(holdout) and holdout.get('kind') == 'test'


def load_cached(args, holdout):
    """The workbook rows an evaluation on `holdout` (None = own val sets) can reuse."""
    if args.force:
        return {}
    if is_test(holdout):
        return load_test_metrics(args.excel)
    return load_holdout_metrics(args.excel) if holdout else load_metrics(args.excel)


def cache_key(model_id, fold, holdout):
    """Workbook key of a fold: the Test sheet keeps one test set, so its key has no set ID."""
    if holdout and not is_test(holdout):
        return model_id, fold, holdout['id']
    return model_id, fold


def reusable(row, sha, holdout):
    """Whether a cached row was measured with these weights (and this test set)."""
    if not row or row.get('weights') != sha:
        return False
    return not is_test(holdout) or row.get('test') == holdout['id']


def set_rows(values, n_images, sha, holdout):
    """The workbook row of a fold measured on `holdout`."""
    row = {**values, 'images': n_images, 'weights': sha}
    if is_test(holdout):
        row['test'] = holdout['id']
    return row


def save_set_rows(rows, args, holdout):
    """Save rows measured on `holdout` to the Test or the Holdout sheet."""
    if is_test(holdout):
        save_test_metrics(rows, args.excel)
    else:
        save_holdout_metrics(rows, args.excel)


def as_fold_metrics(folds):
    """List of per-fold {metric: value} -> {'ship': {metric: [per fold]}}."""
    return {'ship': {key: [f[key] for f in folds] for key, _ in METRICS}}


def evaluate_models(models, args, holdout=None):
    """Validate every fold of `models`, reusing the Excel rows of unchanged weights.

    Without `holdout` each fold is validated on its own val set (sheet
    Metrics); with holdout = {'id', 'images'} every fold is validated on those
    images (sheet Holdout, or sheet Test for the test set, kind 'test'). The
    workbook is saved after each model, so an interrupted comparison keeps
    what it already measured.
    """
    cached = load_cached(args, holdout)

    all_results = []
    for model_id, model_dir, n_folds in models:
        target = f"{eval_set_name(holdout['id'])} {holdout['id']}" if holdout else "own val sets"
        print(f"\n{'=' * 60}")
        print(f"Evaluating {model_id} ({n_folds} folds, {target})")
        print(f"{'=' * 60}")

        folds, new_shas, new_holdout_rows = [], {}, {}
        for i in range(n_folds):
            weights = weights_path(model_dir, i)
            sha = weights_sha(weights)
            key = cache_key(model_id, i, holdout)
            row = cached.get(key)
            if reusable(row, sha, holdout):
                logger.info(f"  Fold {i}: reused from {Path(args.excel).name} (weights unchanged)")
                folds.append({k: row[k] for k, _ in METRICS})
                continue

            logger.info(f"  Fold {i}: evaluating")
            images = holdout['images'] if holdout else read_split(model_dir, i, 'val')
            values = validate(weights, images)
            folds.append(values)
            if holdout:
                new_holdout_rows[key] = set_rows(values, len(images), sha, holdout)
            else:
                new_shas[key] = sha

        fold_metrics = as_fold_metrics(folds)
        all_results.append((model_id, fold_metrics))
        if new_holdout_rows:
            save_set_rows(new_holdout_rows, args, holdout)
        elif new_shas:
            save_metrics([(model_id, fold_metrics)], args.excel, new_shas)
    return all_results


def fold_weights(models):
    """{model_id: [weights path of every fold]} of `models`."""
    return {model_id: [weights_path(model_dir, i) for i in range(n_folds)]
            for model_id, model_dir, n_folds in models}


def used_images(models):
    """Paths of every image the folds of `models` trained or validated on."""
    return {Path(p) for _, model_dir, n_folds in models for i in range(n_folds)
            for key in ('train', 'val') for p in read_split(model_dir, i, key)}


def build_holdout(models, per_source, extra_used=frozenset()):
    """Common holdout set for a comparison: images no compared fold has seen.

    Returns ({'id', 'images', 'description'}, None) or (None, reason).
    `extra_used` are further images to keep out, those of the --final models.

    The candidates come from one pool (Dataset/labeled/correct-labels/train) that
    source balancing caps per source, so most of the pool - nearly all of it
    the public dsP0 - is left out of every run. The holdout takes the images
    that no compared fold used for training or validation, and also drops any
    image whose group (augmentations of one frame, or one video clip; see
    dataset_names.get_base_image_id, used through fold_pipeline) has a used member, so no near-duplicate
    of a training image slips in. Each source is capped at `per_source`
    images, as training does, so dsP0 does not set the result alone.
    """
    used = used_images(models) | set(extra_used)

    image_dirs = {p.parent for p in used}
    if len(image_dirs) != 1:
        return None, (f"the compared models draw from {len(image_dirs)} image "
                      "directories instead of one shared pool")
    image_dir = image_dirs.pop()
    label_dir = image_dir.parent / "labels"
    if not image_dir.is_dir():
        return None, f"image pool not found: {image_dir}"

    used_stems = {p.stem for p in used}
    used_groups = {fp.get_base_image_id(stem) for stem in used_stems}
    by_source = {}
    # By name, not by Path, as fold_pipeline.scan_dataset does: WindowsPath
    # compares case-insensitively, so sorted(paths) ordered dsP1 (mixed-case
    # YouTube ids) differently than on Linux, and the same seed drew other
    # images. The cluster, where every artifact is produced, is the reference:
    # until 2026-11-23 this PC built 65d366efba4c where the cluster built
    # 0a76cfbeec34 (A_PTF vs NA_PTF, 200 per source; 17 dsP1 images apart).
    for img in sorted(image_dir.iterdir(), key=lambda p: p.name):
        if img.suffix.lower() not in IMAGE_SUFFIXES or not (label_dir / f"{img.stem}.txt").exists():
            continue
        if img.stem in used_stems or fp.get_base_image_id(img.stem) in used_groups:
            continue
        by_source.setdefault(fp.get_source_id(img.stem), []).append(img)
    if not by_source:
        return None, ("every image of the pool (or of its groups) was used by some "
                      "compared fold, e.g. a run trained without source balancing")

    rng = random.Random(HOLDOUT_SEED)
    selected, composition = [], []
    for source in sorted(by_source, key=fp.sort_source_key):
        imgs = by_source[source]
        if per_source and len(imgs) > per_source:
            imgs = sorted(rng.sample(imgs, per_source), key=lambda p: p.name)
        selected.extend(imgs)
        composition.append(f"{source} {len(imgs)}")

    n_ships = sum(1 for img in selected if (label_dir / f"{img.stem}.txt").stat().st_size > 0)
    holdout_id = hashlib.sha256(
        "\n".join(sorted(img.name for img in selected)).encode('utf-8')
    ).hexdigest()[:12]
    description = (
        f"{len(selected)} images ({n_ships} with ships) unseen by every compared fold, "
        f"at most {per_source or 'all'} per source: {', '.join(composition)}"
    )
    return {'id': holdout_id, 'images': [img.as_posix() for img in selected],
            'description': description}, None


def build_test_set(used):
    """The test set, correct-labels/test, as a holdout of kind 'test'.

    Returns ({'id', 'kind', 'images', 'description'}, None) or (None, reason).
    All of it, with no per-source cap: it is fixed, so every comparison
    measures on the same images. `used` are the images the compared runs
    trained or validated on; none of them may be in it.
    """
    image_dir = paths.TEST_SET_DIR / "images"
    label_dir = paths.TEST_SET_DIR / "labels"
    if not image_dir.is_dir():
        return None, f"test set not found: {image_dir}"
    selected = sorted(img for img in image_dir.iterdir()
                      if img.suffix.lower() in IMAGE_SUFFIXES
                      and (label_dir / f"{img.stem}.txt").exists())
    if not selected:
        return None, f"the test set has no image/label pairs in {paths.TEST_SET_DIR}"
    leaked = {p.name for p in used} & {img.name for img in selected}
    if leaked:
        return None, (f"{len(leaked)} test images were used by a compared run, "
                      f"e.g. {sorted(leaked)[0]}: the test set is not clean")

    by_source = Counter(fp.get_source_id(img.stem) for img in selected)
    n_ships = sum(1 for img in selected if (label_dir / f"{img.stem}.txt").stat().st_size > 0)
    test_id = "test-" + hashlib.sha256(
        "\n".join(img.name for img in selected).encode('utf-8')
    ).hexdigest()[:12]
    composition = ", ".join(f"{s} {by_source[s]}" for s in sorted(by_source, key=fp.sort_source_key))
    description = (f"{len(selected)} images ({n_ships} with ships) of the test set, "
                   f"never trained or validated on: {composition}")
    return {'id': test_id, 'kind': 'test', 'images': [img.as_posix() for img in selected],
            'description': description}, None


def evaluate_test_set(checked, names, finals, args, tracker, primary):
    """--test: every compared fold and --final model on the test set, reported
    after the verdict and apart from it."""
    all_models = [model for name in names for model in checked[name]]
    used = used_images(all_models).union(*(final['images'] for final in finals))
    test, reason = build_test_set(used)
    if test is None:
        logger.error(f"--test: {reason}")
        return

    print(f"\n{'#' * 60}")
    print(f"# TEST SET {test['id']}")
    print(f"# {test['description']}")
    print("# Reported apart: the verdict is always decided without it.")
    print(f"{'#' * 60}")
    tracker.log_holdout(test)
    on_test = [(name, evaluate_models(checked[name], args, holdout=test)) for name in names]
    for name, group_results in on_test:
        print_group_report(f"{name} on test set {test['id']}", group_results)
        tracker.log_group(name, group_results, fold_weights(checked[name]), test)
    if len(names) > 1:
        tracker.log_tests(print_group_comparison(on_test, f"test set {test['id']}", primary),
                          test)

    by_group = dict(on_test)
    for final, values in evaluate_finals(finals, args, test):
        rows = print_final_report(final, values, by_group[final['info']['group']],
                                  test['id'], primary)
        tracker.log_final(final, values, rows, test)


def holdout_blockers(checked):
    """Groups that leave no common holdout, as 'NAME (why)' strings.

    A group blocks it when it reads images from another directory than the
    shared pool, or when its runs used every image of the pool (a run
    trained without source balancing).
    """
    used_by_group = {name: used_images(models) for name, models in checked.items()}
    pool = Counter(p.parent for used in used_by_group.values() for p in used).most_common(1)[0][0]
    pool_size = sum(1 for img in pool.iterdir() if img.suffix.lower() in IMAGE_SUFFIXES)
    blockers = []
    for name, used in used_by_group.items():
        if any(p.parent != pool for p in used):
            blockers.append(f"{name} (reads another image directory)")
        elif len({p.stem for p in used}) >= pool_size:
            blockers.append(f"{name} (used the whole pool)")
    return blockers


def check_finals(run_ids, base_path, flag="--final", groups=None):
    """Return the final models `run_ids` as dicts, or exit listing what is missing.

    Each one is {'id', 'weights', 'images', 'info'}: its full_train weights
    (best_float.pt, else best.pt, else last.pt),
    the images it trained on and the final_train.yaml train_final.py wrote.
    With `groups`, each final must come from one of them (its folds are what
    it is set against); without, from any group (--finals).
    """
    finals, errors = [], []
    for run_id in run_ids:
        run_dir = ms.run_dir(run_id, Path(base_path))
        info_path = run_dir / FINAL_INFO
        weights = next((w for w in (run_dir / "full_train" / "weights" / name
                                    for name in (QAT_FLOAT_WEIGHTS, "best.pt", "last.pt"))
                        if w.exists()), None)
        train_txt = run_dir / "train_full.txt"
        problems = [f"missing {path.relative_to(run_dir)}"
                    for path in (info_path, train_txt) if not path.exists()]
        if weights is None:
            problems.append(f"no full_train/weights/{QAT_FLOAT_WEIGHTS}, best.pt or last.pt")
        if not problems:
            info = yaml.safe_load(info_path.read_text(encoding='utf-8'))
            if groups is not None and info['group'] not in groups:
                problems.append(f"its group {info['group']} is not among the compared "
                                f"ones ({', '.join(groups)})")
        if problems:
            errors.extend(f"{flag} {run_id}: {p}" for p in problems)
            continue
        finals.append({'id': run_id, 'weights': weights, 'info': info,
                       'images': {Path(p) for p in read_list(train_txt)}})
    if errors:
        for error in errors:
            logger.error(error)
        sys.exit(1)
    return finals


def evaluate_finals(finals, args, holdout):
    """Validate every final model on the holdout, reusing unchanged Excel rows.

    They go to the Holdout sheet (Test sheet for the test set) as fold 0 of
    their run ID."""
    cached = load_cached(args, holdout)
    results, new_rows = [], {}
    for final in finals:
        sha = weights_sha(final['weights'])
        key = cache_key(final['id'], 0, holdout)
        row = cached.get(key)
        if reusable(row, sha, holdout):
            logger.info(f"Final {final['id']}: reused from {Path(args.excel).name} "
                        "(weights unchanged)")
            values = {k: row[k] for k, _ in METRICS}
        else:
            logger.info(f"Final {final['id']}: evaluating on "
                        f"{eval_set_name(holdout['id'])} {holdout['id']}")
            values = validate(final['weights'], holdout['images'])
            new_rows[key] = set_rows(values, len(holdout['images']), sha, holdout)
        results.append((final, values))
    if new_rows:
        save_set_rows(new_rows, args, holdout)
    return results


def print_final_report(final, values, group_results, holdout_id, primary):
    """A final model against the folds of its group, all on the same holdout."""
    info = final['info']
    group = info['group']
    folds = [(model_id, i, {key: float(fold_metrics['ship'][key][i]) for key, _ in METRICS})
             for model_id, fold_metrics in group_results
             for i in range(len(fold_metrics['ship']['map50']))]
    n = len(folds)

    print(f"\n{'#' * 60}")
    print(f"# Final model {final['id']} on {eval_set_name(holdout_id)} {holdout_id}")
    print(f"{'#' * 60}")
    print(f"Trained on the {len(final['images'])} images of {info['data_from']} up to "
          f"epoch {info['stop_epoch']} (median best epoch {info['median_best_epoch']:g} "
          f"of the {group} folds).")
    print(f"Weights: {final['weights']}")

    header = (f"\n{'Metric':<10} | {'Final':>6} | {f'{group} folds (n={n})':^18} "
              f"| {'delta':>7} | {'Rank':>7}")
    print(header)
    print("-" * (len(header) - 1))
    rows = []
    for key, title in METRICS:
        column = [v[key] for _, _, v in folds]
        mean, sd = mean_sd(column)
        rank = 1 + sum(1 for x in column if x > values[key])
        rows.append({'metric': key, 'delta': values[key] - mean, 'rank': rank})
        print(f"{title:<10} | {values[key]:>6.3f} | {fmt_pm(mean, sd, sep=' +- '):^18} "
              f"| {values[key] - mean:+7.3f} | {f'{rank}/{n + 1}':>7}")
    print(f"mean +- sample std over the {n} folds of {group}; Rank = position of the "
          f"final model among them (1 = above every fold).")

    best_id, best_fold, best_values = max(folds, key=lambda f: f[2][primary])
    mean = mean_sd([v[primary] for _, _, v in folds])[0]
    title = METRIC_TITLES[primary]
    print(f"Best {group} fold: {best_id} fold {best_fold}, {title} {best_values[primary]:.3f}")
    if values[primary] >= mean:
        print(f"Verdict: {title} {values[primary]:.3f} reaches the {group} fold mean "
              f"({mean:.3f}): retraining on all the data held up.")
    else:
        print(f"Verdict: {title} {values[primary]:.3f} is BELOW the {group} fold mean "
              f"({mean:.3f}): check the stop epoch before preferring it over "
              f"{best_id} fold {best_fold}.")
    return rows


def print_summary_table(all_results):
    """Print the mean and sample std over the folds of each run, per metric."""
    print(f"\n{'Model':<10} | {'mAP50':^13} | {'mAP50-95':^13} | {'Precision':^13} | {'Recall':^13}")
    print(f"{'':<10} | {'avg':^6} {'std':^6} | {'avg':^6} {'std':^6} | {'avg':^6} {'std':^6} | {'avg':^6} {'std':^6}")
    print("-" * 80)

    for model_id, fold_metrics in all_results:
        mean, std = run_stats(fold_metrics)
        print(
            f"{model_id:<10} | "
            + " | ".join(f"{fmt_pm(mean[key], std[key], sep=' '):<13}" for key, _ in METRICS)
        )
    print("std = sample std over the folds of each run (n/a with a single fold)")


def print_fold_details(all_results):
    """Print the metrics of every fold of every run."""
    for model_id, fold_metrics in all_results:
        print(f"\n--- {model_id} ---")
        print(f"{'Fold':<4} | {'mAP50':>7} | {'mAP50-95':>8} | {'Precision':>9} | {'Recall':>7}")
        d = fold_metrics['ship']
        n_folds = len(d['map50'])
        for i in range(n_folds):
            print(
                f"{i:4d} | {d['map50'][i]:7.3f} | {d['map50-95'][i]:8.3f} "
                f"| {d['precision'][i]:9.3f} | {d['recall'][i]:7.3f}"
            )


def run_stats(fold_metrics):
    """Run value (mean over the folds) and sample std over the folds, per metric."""
    d = fold_metrics['ship']
    stats = {key: mean_sd(d[key]) for key, _ in METRICS}
    return ({key: m for key, (m, _) in stats.items()},
            {key: s for key, (_, s) in stats.items()})


def run_means(all_results):
    """[{metric: run value}] of every run, the run value being its fold mean."""
    return [run_stats(fold_metrics)[0] for _, fold_metrics in all_results]


def print_group_comparison(grouped_results, measured_on, primary):
    """Differences between groups, tested over their run averages.

    Runs are not paired: every run was split with its own seed, so run k of
    one group shares neither seed nor folds with run k of another. The unit
    of comparison is therefore the run average (mean over its folds), and
    every pair of groups is compared with Welch's t-test, which assumes
    neither equal sizes nor equal variances. With more than two groups the
    p-values of each metric are Holm-adjusted for the number of pairs.

    Returns one row per (metric, pair) with its delta, CI and p-values.
    """
    names = [name for name, _ in grouped_results]
    print(f"\n{'#' * 60}")
    print(f"# Comparison: {', '.join(names)}, measured on {measured_on}")
    print(f"{'#' * 60}")

    means = {name: run_means(results) for name, results in grouped_results}
    values = {name: {key: [m[key] for m in means[name]] for key, _ in METRICS}
              for name in names}
    # Best group first on the primary metric, so the deltas of that metric
    # read as "how far behind" each pair is.
    names.sort(key=lambda name: -mean_sd(values[name][primary])[0])

    name_width = max(len("Group"), *(len(name) for name in names))
    header = (f"{'Group':<{name_width}} | {'n':>2} | "
              + " | ".join(f"{title:^14}" for _, title in METRICS))
    print(header)
    print("-" * len(header))
    for name in names:
        print(
            f"{name:<{name_width}} | {len(means[name]):>2} | "
            + " | ".join(f"{fmt_pm(*mean_sd(values[name][key]), sep=' +- '):^14}"
                         for key, _ in METRICS)
        )
    print(f"mean +- sample std of the run averages; sorted by {METRIC_TITLES[primary]}")

    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    adjust = len(pairs) > 1
    rows = []
    pair_width = max(len(f"{a} - {b}") for a, b in pairs)
    print(f"\n{'Pair':<{pair_width}} | {'delta':>7} | {'95% CI of delta':^17} | {'p':>6}"
          + (f" | {'p Holm':>6}" if adjust else ""))
    for key, title in METRICS:
        tests = [welch(values[a][key], values[b][key]) for a, b in pairs]
        adjusted = holm([p for _, p in tests])
        print(f"{title}:")
        for (a, b), (ci, p), p_holm in zip(pairs, tests, adjusted):
            delta = mean_sd(values[a][key])[0] - mean_sd(values[b][key])[0]
            rows.append({'metric': key, 'first': a, 'second': b, 'delta': delta,
                         'ci_low': ci[0] if ci else None, 'ci_high': ci[1] if ci else None,
                         'p': p, 'p_holm': p_holm if adjust else None})
            ci_text = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-"
            p_text = f"{p:.3f}" if p is not None else "-"
            line = f"{f'{a} - {b}':<{pair_width}} | {delta:+7.3f} | {ci_text:^17} | {p_text:>6}"
            if adjust:
                line += f" | {f'{p_holm:.3f}' if p_holm is not None else '-':>6}"
            print(line)
    print(
        "delta = first - second; CI (unadjusted) and p from Welch's t-test over the "
        "run averages" + ("; p Holm adjusts each metric for the number of pairs" if adjust else "")
        + ".\nRuns are not paired: each one was split with its own seed. With so few "
        "runs per group, a CI that crosses 0 means the difference is not resolved."
    )
    return rows


def rank_folds(grouped_results, rank_by):
    """Rank every (run, fold) of every group against all the others.

    `rank_by` is a metric key (highest wins, ties go to the lowest mean rank
    across metrics) or 'wins': most metrics where the fold is the best, ties
    to the lowest mean rank and then to the highest mAP50-95. Precision and
    recall are read at each fold's max-F1 threshold and trade against each
    other, which is why a single metric is the default criterion.
    """
    candidates = []
    for group_name, all_results in grouped_results:
        for model_id, fold_metrics in all_results:
            d = fold_metrics['ship']
            for i in range(len(d['map50'])):
                candidates.append({
                    'group': group_name, 'model_id': model_id, 'fold': i,
                    'values': {key: float(d[key][i]) for key, _ in METRICS},
                })

    for key, _ in METRICS:
        column = np.array([c['values'][key] for c in candidates])
        for c in candidates:
            # Competition ranking: equal values share the same rank.
            c.setdefault('ranks', {})[key] = 1 + int(np.sum(column > c['values'][key]))

    for c in candidates:
        c['wins'] = sum(1 for key, _ in METRICS if c['ranks'][key] == 1)
        c['mean_rank'] = float(np.mean(list(c['ranks'].values())))

    if rank_by == 'wins':
        candidates.sort(key=lambda c: (-c['wins'], c['mean_rank'], -c['values']['map50-95']))
    else:
        candidates.sort(key=lambda c: (c['ranks'][rank_by], c['mean_rank']))
    return candidates


def decided_by(best, runner_up, rank_by):
    """Text saying what put `best` ahead of `runner_up` under `rank_by`."""
    if runner_up is None:
        return "only candidate"
    if rank_by == 'wins':
        if best['wins'] != runner_up['wins']:
            return f"metric wins ({best['wins']} vs {runner_up['wins']})"
        if best['mean_rank'] != runner_up['mean_rank']:
            return (f"mean rank ({best['mean_rank']:.2f} vs {runner_up['mean_rank']:.2f}), "
                    f"both with {best['wins']} wins")
        return "mAP50-95, wins and mean rank were tied"

    title = METRIC_TITLES[rank_by]
    a, b = best['values'][rank_by], runner_up['values'][rank_by]
    if a != b:
        return f"{title} ({a:.4f} vs {b:.4f} for the runner-up)"
    if best['mean_rank'] != runner_up['mean_rank']:
        return (f"mean rank ({best['mean_rank']:.2f} vs {runner_up['mean_rank']:.2f}), "
                f"{title} tied")
    return f"{title} and mean rank were tied"


def print_verdict(grouped_results, base_path, rank_by, on_holdout, top_n=5):
    """Print the top `top_n` folds and the best one; return every fold ranked."""
    names = ", ".join(name for name, _ in grouped_results)
    print(f"\n{'#' * 60}")
    print(f"# Verdict: best fold across {names}")
    print(f"{'#' * 60}")

    ranked = rank_folds(grouped_results, rank_by)
    if not ranked:
        logger.warning("No folds to rank.")
        return ranked
    n = len(ranked)
    if rank_by == 'wins':
        criterion = (f"most metrics where the fold is the best of all {n} folds; "
                     "ties broken by mean rank across metrics, then by mAP50-95")
    else:
        criterion = (f"highest {METRIC_TITLES[rank_by]} of all {n} folds; "
                     "ties broken by mean rank across metrics")
    print(f"Criterion: {criterion}.")
    if on_holdout:
        print("Measured on the common holdout set: same images for every fold, "
              "none of them trained or chose best.pt on it.")
    else:
        print("Measured on each fold's OWN validation set: the folds saw different "
              "images, and each chose its best.pt on that same set, so the ranking "
              "is indicative and the numbers optimistic.")

    id_width = max(len("Model"), *(len(c['model_id']) for c in ranked))
    group_width = max(len("Group"), *(len(c['group']) for c in ranked))
    header = (
        f"{'Pos':>3} | {'Model':<{id_width}} | {'Fold':>4} | {'Group':<{group_width}} "
        f"| {'Wins':>4} | {'MeanRank':>8} | "
        + " | ".join(f"{title:>9}" for _, title in METRICS)
    )
    print(f"\n{header}")
    print("-" * len(header))
    for pos, c in enumerate(ranked[:top_n], start=1):
        print(
            f"{pos:>3} | {c['model_id']:<{id_width}} | {c['fold']:>4} | {c['group']:<{group_width}} "
            f"| {c['wins']:>4} | {c['mean_rank']:>8.2f} | "
            + " | ".join(f"{c['values'][key]:>9.3f}" for key, _ in METRICS)
        )

    best = ranked[0]
    runner_up = ranked[1] if n > 1 else None
    weights = weights_path(ms.run_dir(best['model_id'], Path(base_path)), best['fold'])
    print(f"\nBest model: {best['model_id']} fold {best['fold']} (group {best['group']})")
    print(f"  Decided by: {decided_by(best, runner_up, rank_by)}")
    print(f"  Weights:    {weights}")
    for key, title in METRICS:
        rank = best['ranks'][key]
        mark = "  <- best" if rank == 1 else ""
        print(f"  {title:<10} {best['values'][key]:.3f}  (rank {rank}/{n}){mark}")
    return ranked


def print_group_report(group_name, all_results):
    """Print the run summary table and the per-fold details of one group."""
    print(f"\n{'#' * 60}")
    print(f"# Group: {group_name}")
    print(f"{'#' * 60}")
    print_summary_table(all_results)
    print_fold_details(all_results)


def rank_runs(all_results, primary):
    """Runs sorted by their mean over the folds of `primary`, the other metrics
    in order breaking ties. Each is {'run', 'n_folds', 'mean', 'sd'}."""
    rows = []
    for model_id, fold_metrics in all_results:
        mean, sd = run_stats(fold_metrics)
        rows.append({'run': model_id, 'n_folds': len(fold_metrics['ship'][primary]),
                     'mean': mean, 'sd': sd})
    order = [primary] + [key for key, _ in METRICS if key != primary]
    rows.sort(key=lambda r: tuple(-r['mean'][key] for key in order))
    return rows


def run_gap(ranked_runs, primary):
    """(gap between the two best runs, sample sd of the run means) on `primary`.

    The sd needs three runs or more: with two it is just the gap over sqrt(2).
    """
    if len(ranked_runs) < 2:
        return None, None
    gap = ranked_runs[0]['mean'][primary] - ranked_runs[1]['mean'][primary]
    if len(ranked_runs) < 3:
        return gap, None
    return gap, mean_sd([r['mean'][primary] for r in ranked_runs])[1]


def print_run_ranking(group_name, ranked_runs, primary, on_holdout):
    """The runs of one group by their fold mean: which one train_final.py should use.

    The runs of a group share every setting but the seed, so the gap between
    the two best is set against the spread of the run means, which is the
    seed-to-seed variation: a gap smaller than it is within that noise
    (Bouthillier et al., 2021, "Accounting for variance in machine learning
    benchmarks"). Returns whether the choice is resolved (None when it cannot
    be told, with fewer than three runs).
    """
    title = METRIC_TITLES[primary]
    print(f"\n{'#' * 60}")
    print(f"# Best run of {group_name}: the base for Trainings/train_final.py")
    print(f"{'#' * 60}")
    where = ("the holdout (same images for every fold)" if on_holdout else
             "each fold's OWN validation set (different images per fold, and "
             "optimistic: each fold chose its best.pt on it)")
    print(f"Criterion: highest mean {title} over the folds of each run, measured on {where}.")

    id_width = max(len("Run"), *(len(r['run']) for r in ranked_runs))
    header = (f"{'Pos':>3} | {'Run':<{id_width}} | {'Folds':>5} | "
              + " | ".join(f"{t:^15}" for _, t in METRICS))
    print(f"\n{header}")
    print("-" * len(header))
    for pos, r in enumerate(ranked_runs, start=1):
        print(f"{pos:>3} | {r['run']:<{id_width}} | {r['n_folds']:>5} | "
              + " | ".join(f"{fmt_pm(r['mean'][k], r['sd'][k], sep=' +- '):^15}"
                           for k, _ in METRICS))
    print("mean +- sample std over the folds of each run")

    best = ranked_runs[0]
    print(f"\nBest run: {best['run']} ({title} {best['mean'][primary]:.3f})")
    print(f"  python Trainings/train_final.py --group {ms.run_group(best['run'])} "
          f"--data-from {best['run']} <the group's training arguments>")
    gap, spread = run_gap(ranked_runs, primary)
    if gap is None:
        print("  Only one run: nothing to choose between.")
        return None
    if spread is None or np.isnan(spread):
        print(f"  Gap to {ranked_runs[1]['run']}: {gap:.4f}. With fewer than three runs "
              "the seed-to-seed spread cannot be estimated, so whether the gap is real "
              "cannot be told.")
        return None
    resolved = gap >= spread
    print(f"  Gap to {ranked_runs[1]['run']}: {gap:.4f}; spread of the run means "
          f"(sample std): {spread:.4f}.")
    if resolved:
        print("  The gap is larger than the seed-to-seed spread: the choice stands out.")
    else:
        print("  The gap is SMALLER than the seed-to-seed spread: the runs differ only "
              "by their seed, so the ranking is within that noise and any of the top "
              "runs is about as good a base for the final model.")
    return resolved


def _json_ready(value):
    """Floats rounded and nan as None, so group_config.json stays valid JSON."""
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else round(float(value), 6)
    return value


def save_selection(group_name, args, holdout, ranked_runs, resolved, ranked_folds,
                   checked, final_results):
    """Write the best run and fold of `group_name` into its group_config.json.

    Kept under 'selection' (see model_store.write_group_config), with what it
    was decided on: the holdout, the criterion and the weights of every fold,
    so a later run or retrained fold shows the selection is stale.
    """
    primary = 'map50-95' if args.rank_by == 'wins' else args.rank_by
    gap, spread = run_gap(ranked_runs, primary)
    best_fold = ranked_folds[0]
    dirs = {model_id: model_dir for model_id, model_dir, _ in checked}
    selection = {
        'schema': 1,
        'written': datetime.now().replace(microsecond=0).isoformat(),
        'command': "compare_models.py " + " ".join(sys.argv[1:]),
        'rank_by': args.rank_by,
        'holdout': {'id': holdout['id'], 'images': len(holdout['images']),
                    'per_source': args.holdout_per_source,
                    'description': holdout['description']},
        'best_run': {'run': ranked_runs[0]['run'], 'metric': primary,
                     'gap_to_second': gap, 'run_spread': spread, 'resolved': resolved},
        'best_fold': {'run': best_fold['model_id'], 'fold': best_fold['fold'],
                      'decided_by': args.rank_by, **best_fold['values']},
        'run_ranking': [{'run': r['run'], 'n_folds': r['n_folds'],
                         'mean': r['mean'], 'sd': r['sd']} for r in ranked_runs],
        'weights': {model_id: [weights_sha(weights_path(dirs[model_id], i))
                               for i in range(n_folds)]
                    for model_id, _, n_folds in checked},
    }
    if final_results:
        selection['finals'] = {
            final['id']: {'data_from': final['info']['data_from'],
                          'weights': weights_sha(final['weights']), **values}
            for final, values in final_results}
    group_dir = Path(args.base_path) / group_name
    ms.write_group_config(group_dir, selection=_json_ready(selection))
    print(f"\nSelection saved to {group_dir / ms.GROUP_CONFIG} (key 'selection'); "
          "upload_model.py takes it to the Hub with the group.")


def evaluate_group(models, args, tracker):
    """--group / --ids: the runs on their own val sets, then on the holdout of
    those runs, the best run (for train_final.py) and the best fold.

    The holdout holds the pool images none of these folds used, so it depends
    only on this group: comparing it against another group needs --compare.
    With --group the selection goes into the group's group_config.json.
    """
    name = args.group or "Custom"
    checked = check_models(models)
    finals = (check_finals(args.final, args.base_path, groups=[args.group])
              if args.final else [])
    primary = 'map50-95' if args.rank_by == 'wins' else args.rank_by

    if args.test_only:
        evaluate_test_set({name: checked}, [name], finals, args, tracker, primary)
        return

    all_results = evaluate_models(checked, args)
    print_group_report(name, all_results)
    tracker.log_group(name, all_results, fold_weights(checked))

    holdout = None
    if args.no_holdout:
        logger.info("Holdout skipped (--no-holdout).")
    else:
        final_images = set().union(*(final['images'] for final in finals))
        unseen = final_images - used_images(checked)
        if unseen:
            logger.warning(f"The --final models trained on {len(unseen)} images no fold "
                           f"of {name} used: the holdout leaves them out too.")
        holdout, reason = build_holdout(checked, args.holdout_per_source, final_images)
        if holdout is None:
            logger.warning(f"No holdout for {name}: {reason}. The ranking falls back "
                           "to each fold's own validation set.")
            if finals:
                logger.error("--final needs the holdout; the final models were not "
                             "evaluated.")

    ranked_on = all_results
    if holdout:
        print(f"\nHoldout {holdout['id']}: {holdout['description']}")
        tracker.log_holdout(holdout)
        ranked_on = evaluate_models(checked, args, holdout=holdout)
        print_group_report(f"{name} on holdout {holdout['id']}", ranked_on)
        tracker.log_group(name, ranked_on, fold_weights(checked), holdout)

    ranked_runs = rank_runs(ranked_on, primary)
    resolved = print_run_ranking(name, ranked_runs, primary, holdout is not None)
    ranked = print_verdict([(name, ranked_on)], args.base_path, args.rank_by,
                           holdout is not None)
    tracker.log_verdict(ranked, args.rank_by, holdout)

    final_results = []
    if finals and holdout:
        for final, values in evaluate_finals(finals, args, holdout):
            rows = print_final_report(final, values, ranked_on, holdout['id'], primary)
            tracker.log_final(final, values, rows, holdout)
            final_results.append((final, values))

    if args.group and holdout and ranked:
        save_selection(name, args, holdout, ranked_runs, resolved, ranked, checked,
                       final_results)
    elif args.group:
        logger.info(f"No selection written to {ms.GROUP_CONFIG}: it is only decided "
                    "on the holdout.")

    if args.test:
        evaluate_test_set({name: checked}, [name], finals, args, tracker, primary)


def source_kind(stem):
    """'dsY' for dsY5-..., 'dsP' for dsP0-...: the kind of source of an image."""
    return re.match(r"\D+", fp.get_source_id(stem)).group(0)


def kind_subsets(holdout):
    """The holdout split by kind of source, as holdouts of their own (ID
    '<holdout ID>-<kind>'); empty when it holds a single kind."""
    by_kind = {}
    for image in holdout['images']:
        by_kind.setdefault(source_kind(Path(image).stem), []).append(image)
    if len(by_kind) < 2:
        return []
    return [(kind, {'id': f"{holdout['id']}-{kind}", 'images': images,
                    'description': f"the {len(images)} {kind} images of {holdout['id']}"})
            for kind, images in sorted(by_kind.items())]


def print_finals_ranking(results, by_kind, eval_set, rank_by):
    """Rank final models measured on one set; `by_kind` = {kind: {final ID: values}}.

    Returns the ranked candidates (as rank_folds builds them).
    """
    grouped = [(final['info']['group'], [(final['id'], as_fold_metrics([values]))])
               for final, values in results]
    ranked = rank_folds(grouped, rank_by)
    info = {final['id']: final for final, _ in results}

    print(f"\n{'#' * 60}")
    print(f"# Final models on {eval_set_name(eval_set['id'])} {eval_set['id']}")
    print(f"# {eval_set['description']}")
    print(f"{'#' * 60}")
    id_width = max(len("Final"), *(len(c['model_id']) for c in ranked))
    src_width = max(len("Data from"), *(len(info[c['model_id']]['info']['data_from'])
                                        for c in ranked))
    header = (f"{'Pos':>3} | {'Final':<{id_width}} | {'Data from':<{src_width}} "
              f"| {'Train imgs':>10} | {'Wins':>4} | "
              + " | ".join(f"{t:>9}" for _, t in METRICS))
    print(f"\n{header}")
    print("-" * len(header))
    for pos, c in enumerate(ranked, start=1):
        final = info[c['model_id']]
        print(f"{pos:>3} | {c['model_id']:<{id_width}} | "
              f"{final['info']['data_from']:<{src_width}} | {len(final['images']):>10} | "
              f"{c['wins']:>4} | "
              + " | ".join(f"{c['values'][k]:>9.3f}" for k, _ in METRICS))

    for kind, values in by_kind.items():
        print(f"\nOnly the {kind} images:")
        for c in ranked:
            print(f"    {c['model_id']:<{id_width}} | "
                  + " | ".join(f"{t} {values[c['model_id']][k]:.3f}" for k, t in METRICS))

    best = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    print(f"\nBest final model: {best['model_id']} (group {best['group']})")
    print(f"  Decided by: {decided_by(best, runner_up, rank_by)}")
    print(f"  Weights:    {info[best['model_id']]['weights']}")
    print("One model per final, so there is no spread to test the gaps against: a "
          "gap of a few thousandths is within the noise of the image sample.")
    return ranked


def compare_finals(args, tracker):
    """--finals: final models against one another on the images none trained on.

    The holdout depends on which finals take part, like the one of --compare:
    compare every final you want to rank in a single call, and call again
    with all of them when a new one is trained.
    """
    finals = check_finals(args.finals, args.base_path, flag="--finals")
    used = set().union(*(final['images'] for final in finals))

    if not args.test_only:
        holdout, reason = build_holdout([], args.holdout_per_source, used)
        if holdout is None:
            logger.error(f"--finals: no common holdout: {reason}")
            sys.exit(1)
        print(f"\nHoldout {holdout['id']}: {holdout['description']}")
        tracker.log_holdout(holdout)
        results = evaluate_finals(finals, args, holdout)
        by_kind = {kind: {final['id']: values
                          for final, values in evaluate_finals(finals, args, subset)}
                   for kind, subset in kind_subsets(holdout)}
        ranked = print_finals_ranking(results, by_kind, holdout, args.rank_by)
        for final, values in results:
            tracker.log_final(final, values, [], holdout)
        tracker.log_verdict(ranked, args.rank_by, holdout)

    if args.test:
        test, reason = build_test_set(used)
        if test is None:
            logger.error(f"--test: {reason}")
            return
        tracker.log_holdout(test)
        results = evaluate_finals(finals, args, test)
        print_finals_ranking(results, {}, test, args.rank_by)
        print("Reported apart: the test set never decides anything.")
        for final, values in results:
            tracker.log_final(final, values, [], test)


def compare(models, args, tracker):
    """--compare / --compare-all: the groups on their own val sets, then on one
    common holdout, the tests between groups, the verdict and the --final models."""
    names = args.compare
    # Every group is checked before anything is validated.
    checked = {name: check_models(models[name]) for name in names}
    finals = check_finals(args.final, args.base_path, groups=names)
    # 'wins' is not a metric, so the tables are sorted by mAP50-95 then.
    primary = 'map50-95' if args.rank_by == 'wins' else args.rank_by

    if args.test_only:
        # The test set needs only the split lists, not anything measured before it.
        evaluate_test_set(checked, names, finals, args, tracker, primary)
        return

    results = [(name, evaluate_models(checked[name], args)) for name in names]
    for name, group_results in results:
        print_group_report(name, group_results)
        tracker.log_group(name, group_results, fold_weights(checked[name]))
    tracker.log_tests(print_group_comparison(results, "each fold's own validation set", primary))

    ranked_on = results
    on_holdout = False
    if args.no_holdout:
        logger.info("Holdout skipped (--no-holdout).")
    else:
        # One holdout for all the compared groups at once.
        all_models = [model for name in names for model in checked[name]]
        final_images = set().union(*(final['images'] for final in finals))
        unseen = final_images - used_images(all_models)
        if unseen:
            logger.warning(f"The --final models trained on {len(unseen)} images no compared "
                           "fold used: the holdout leaves them out too, so it differs from "
                           "the one of this comparison without --final.")
        holdout, reason = build_holdout(all_models, args.holdout_per_source, final_images)
        if holdout is None:
            logger.warning(f"No common holdout set: {reason}. The verdict falls back "
                           "to each fold's own validation set.")
            blockers = holdout_blockers(checked)
            if blockers:
                how = "--exclude" if args.compare_all else "leaving them out of --compare"
                logger.warning(f"Groups that prevent it: {', '.join(blockers)}. "
                               f"Compare them separately ({how}).")
            if finals:
                logger.error("--final needs the common holdout; the final models were "
                             "not evaluated.")
        else:
            print(f"\nHoldout {holdout['id']}: {holdout['description']}")
            tracker.log_holdout(holdout)
            ranked_on = [(name, evaluate_models(checked[name], args, holdout=holdout))
                         for name in names]
            on_holdout = True
            for name, group_results in ranked_on:
                print_group_report(f"{name} on holdout {holdout['id']}", group_results)
                tracker.log_group(name, group_results, fold_weights(checked[name]), holdout)
            tracker.log_tests(print_group_comparison(ranked_on, f"holdout {holdout['id']}",
                                                     primary), holdout)

    ranked = print_verdict(ranked_on, args.base_path, args.rank_by, on_holdout)
    tracker.log_verdict(ranked, args.rank_by, holdout if on_holdout else None)

    if finals and on_holdout:
        by_group = dict(ranked_on)
        for final, values in evaluate_finals(finals, args, holdout):
            rows = print_final_report(final, values, by_group[final['info']['group']],
                                      holdout['id'], primary)
            tracker.log_final(final, values, rows, holdout)

    if args.test:
        evaluate_test_set(checked, names, finals, args, tracker, primary)


def main():
    """Dispatch to --compare, --finals or --group/--ids inside an MLflow tracker."""
    args = parse_args()
    models = get_models(args)

    if args.compare:
        params = {'groups': ",".join(args.compare), 'exclude': ",".join(args.exclude),
                  'final': ",".join(args.final), 'rank_by': args.rank_by,
                  'holdout': not (args.no_holdout or args.test_only),
                  'holdout_per_source': args.holdout_per_source, 'test': args.test,
                  'test_only': args.test_only, 'force': args.force}
        with open_tracker(args, f"compare {' '.join(args.compare)}", params) as tracker:
            compare(models, args, tracker)
        return

    if args.finals:
        params = {'finals': ",".join(args.finals), 'rank_by': args.rank_by,
                  'holdout_per_source': args.holdout_per_source, 'test': args.test,
                  'test_only': args.test_only, 'force': args.force}
        with open_tracker(args, f"finals {' '.join(args.finals)}", params) as tracker:
            compare_finals(args, tracker)
        return

    if not models:
        logger.error("No models found.")
        sys.exit(1)

    name = args.group or "Custom"
    params = {'groups': name, 'ids': ",".join(args.ids or []),
              'final': ",".join(args.final), 'rank_by': args.rank_by,
              'holdout': not (args.no_holdout or args.test_only),
              'holdout_per_source': args.holdout_per_source, 'test': args.test,
              'test_only': args.test_only, 'force': args.force}
    with open_tracker(args, f"group {name}", params) as tracker:
        evaluate_group(models, args, tracker)


if __name__ == "__main__":
    main()

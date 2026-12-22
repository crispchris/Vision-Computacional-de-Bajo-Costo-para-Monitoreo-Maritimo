"""
Compare the trained models on the Hugging Face repo against the local
Trained_models folder, and print what is recorded about local and remote
groups and runs (configuration, fold models, best epochs, metrics).

Usage examples
--------------
# How many of the repo's runs are downloaded, and which are missing
python Auxiliar/Models/check_model.py --downloaded

# Local runs that are not on the repo yet
python Auxiliar/Models/check_model.py --not-uploaded

# Every local group with its configuration and model counts, then the runs only on the repo
python Auxiliar/Models/check_model.py --inventory

# Everything recorded about two groups
python Auxiliar/Models/check_model.py --group A_PTF NA_PTF

# Everything recorded about a k-fold run and a final model
python Auxiliar/Models/check_model.py --id A_PTF_3 A_PTF_final

Notes
-----
Requires:
    - huggingface_hub installed (pip install huggingface_hub)

Modes:
    --downloaded    How many of the repo's runs are in Trained_models, and which are missing
    --not-uploaded  Local runs in Trained_models that are not in the repo yet (the
                    retired QAT groups, Q_*, are left out: upload_model.py refuses them)
    --inventory     Every local group of runs with its training configuration, how many
                    runs and fold models it has, and the total of trained models; then
                    the runs that are only on the repo, with their group's configuration
    --group         Everything recorded about one or more groups: the configuration and
                    augmentation their runs share, one row per run (seed, fold models,
                    best epochs, mean mAP50-95) and then each run in detail
    --id            The same detail for one or more runs, with their full configuration

The detail of a run is its train_config.json (seed, command, configuration,
augmentation, backfill, notes and, for a final model, how its stop epoch was
chosen) and, if it is downloaded, one row per fold model from its results.csv:
the seed in its args.yaml, the weights it has, the epochs it trained, how it
ended (early stop, all epochs, stop epoch or incomplete) and the precision,
recall, mAP50 and mAP50-95 of its best epoch on its own validation set. The best
epoch is the one with the highest mAP50-95, the fitness best.pt is chosen by.
Runs that are only on the repo are read from their group's group_config.json,
so they show their configuration but no per-fold results.

Note: A run counts as present locally if 'Trained_models/<group>/<run>/' exists
and contains at least one file. Hidden folders (e.g. '.hf_download') are ignored.
The inventory reads each run's train_config.json, written by train_YOLO.py
(reconstructed afterwards, source "backfilled", for runs that predate it), and for
runs only on the repo their group's group_config.json; runs without a record
show their configuration as '?'.
"""

import argparse
import csv
import functools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

import cv_stats
from download_model import REPO, TRAINED_DIR, list_remote_runs
from upload_model import is_retired
import model_store as ms  # on sys.path via download_model

REPO_ID = REPO.id

TRAIN_CONFIG = ms.TRAIN_CONFIG
PER_RUN = ms.PER_RUN_KEYS


def parse_args():
    """Parse the command line (exactly one mode)."""
    parser = argparse.ArgumentParser(
        description="Compare Hugging Face models against Trained_models")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--downloaded", action="store_true",
                       help="Count how many repo runs are downloaded locally")
    group.add_argument("--not-uploaded", action="store_true",
                       help="List local runs that are not in the repo")
    group.add_argument("--inventory", action="store_true",
                       help="Local groups, their configuration and the total of trained models")
    group.add_argument("--group", nargs="+", metavar="GROUP",
                       help="Full detail of these groups (e.g. A_PTF NA_PTF)")
    group.add_argument("--id", nargs="+", metavar="ID",
                       help="Full detail of these runs (e.g. A_PTF_3 A_PTF_final)")
    return parser.parse_args()


def has_files(path):
    """Whether `path` is a directory with at least one file anywhere below it."""
    return path.is_dir() and any(f.is_file() for f in path.rglob("*"))


def list_local_runs():
    """{run: group} of every local run that has files."""
    return {run.name: run.parent.name for run in ms.run_dirs(TRAINED_DIR) if has_files(run)}


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

def read_record(run_dir):
    """The run's train_config.json, or None."""
    return ms.read_json(run_dir / TRAIN_CONFIG)


def trained_models(run_dir):
    """(models with weights, model directories) of a run: its folds, or full_train."""
    dirs = [d for d in run_dir.iterdir()
            if d.is_dir() and (re.fullmatch(r"fold_\d+", d.name) or d.name == "full_train")]
    done = [d for d in dirs
            if (d / "weights" / "best.pt").exists() or (d / "weights" / "last.pt").exists()]
    return len(done), len(dirs)


def describe(cfg):
    """The configuration columns of a run, from its record's 'config'."""
    if cfg is None:
        return {"Aug": "?", "Preprocessing": "?", "Excluded": "?", "Strata": "?",
                "imgsz": "?", "Starts from": "?"}
    if cfg["preprocessing"] is None:
        preprocessing = "external"
    elif cfg["preprocessing"]:
        preprocessing = f"{cfg['preprocessing_version']}, bg {cfg['background_ratio']}"
    else:
        preprocessing = f"none ({cfg['preprocessing_version']})"
    retrain = cfg["retrain_from"]
    return {
        "Aug": "yes" if cfg["online_augment"] else "no",
        "Preprocessing": preprocessing,
        # Records written before --exclude-sources existed have no such key.
        "Excluded": " ".join(cfg.get("excluded_sources") or []) or "-",
        "Strata": cfg["strata"] or "-",
        "imgsz": str(cfg["imgsz"]),
        "Starts from": (f"{retrain['run']} fold {retrain['fold']}" if retrain
                        else cfg["pretrained_model"]),
    }


# Settings the summary counts groups by: (title, value of a group's config).
SUMMARY = (
    ("Preprocessing", lambda c: ("external" if c["preprocessing"] is None
                                 else "yes" if c["preprocessing"] else "no")),
    ("Augmentation", lambda c: "yes" if c["online_augment"] else "no"),
    ("Preprocessing version", lambda c: c["preprocessing_version"] or "external"),
    ("Excluded sources", lambda c: " ".join(c.get("excluded_sources") or []) or "none"),
    ("imgsz", lambda c: str(c["imgsz"])),
    ("Starts from", lambda c: (f"{c['retrain_from']['run']} (trained run)" if c["retrain_from"]
                               else c["pretrained_model"])),
)


def summary_order(value, n_groups):
    """yes before no, larger imgsz first, then the most common; external/unknown last."""
    return (value in ("external", "unknown"), {"yes": 0, "no": 1}.get(value, 2),
            -int(value) if value.isdigit() else 0, -n_groups, value)


def summary_rows(groups):
    """Rows counting groups and fold models per value of each SUMMARY setting.

    `groups` is [(config or None, models)]; a group whose runs have no record,
    or disagree, counts as 'unknown'. A None row separates two settings.
    """
    rows = []
    for title, value_of in SUMMARY:
        if rows:
            rows.append(None)
        counts = {}
        for config, models in groups:
            value = value_of(config) if config else "unknown"
            n_groups, n_models = counts.get(value, (0, 0))
            counts[value] = (n_groups + 1, n_models + models)
        order = sorted(counts, key=lambda v: summary_order(v, counts[v][0]))
        for i, value in enumerate(order):
            rows.append({"Setting": title if i == 0 else "", "Value": value,
                         "Groups": counts[value][0], "Models": counts[value][1]})
    return rows


def print_table(rows, columns):
    """Prints rows as aligned columns; a None row is printed as a separator line."""
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows if r is not None))
              for c in columns}
    right = {"Runs", "Folds/run", "Models", "imgsz", "Stop epoch", "Groups", "Seed",
             "Epochs", "Best epoch", "P", "R", "mAP50", "mAP50-95"}

    def fmt(row):
        """One row as padded columns."""
        return "  ".join(str(row[c]).rjust(widths[c]) if c in right
                         else str(row[c]).ljust(widths[c]) for c in columns)

    separator = "  " + "  ".join("-" * widths[c] for c in columns)
    print("  " + fmt({c: c for c in columns}))
    print(separator)
    for row in rows:
        print(separator if row is None else "  " + fmt(row))


def collect_local():
    """{group: [(run name, record or None, models done, model dirs)]}, finals apart."""
    groups, finals = {}, []
    for run_dir in ms.run_dirs(TRAINED_DIR):
        if not has_files(run_dir):
            continue
        record = read_record(run_dir)
        done, total = trained_models(run_dir)
        entry = (run_dir.name, record, done, total)
        if (record and record["kind"] == "final") or (run_dir / "final_train.yaml").exists():
            finals.append(entry)
        else:
            groups.setdefault(run_dir.parent.name, []).append(entry)
    return groups, finals


def print_inventory(local_groups, finals):
    """Print the local k-fold groups, the final models, a summary, warnings and totals."""
    print(f"\nInventory of {TRAINED_DIR}")
    rows, warnings, notes, summary = [], [], {}, []
    for group, runs in sorted(local_groups.items()):
        records = [r for _, r, _, _ in runs]
        configs = [r["config"] if r else None for r in records]
        known = [c for c in configs if c is not None]
        missing = [name for name, r, _, _ in runs if r is None]
        if missing:
            warnings.append(f"{group}: no {TRAIN_CONFIG} in {', '.join(missing)}")
        differing = sorted({k for c in known for k in c
                            if k not in PER_RUN and c.get(k) != known[0].get(k)})
        if differing:
            warnings.append(f"{group}: its runs differ in {', '.join(differing)}")
        unverified = [name for name, r, _, _ in runs
                      if r and r.get("backfill", {}).get("folds_verified") is False]
        if unverified:
            warnings.append(f"{group}: backfilled configuration whose folds were not "
                            f"regenerated, in {', '.join(unverified)}")
        incomplete = [f"{name} ({done}/{total})" for name, _, done, total in runs if done < total]
        if incomplete:
            warnings.append(f"{group}: folds without weights in {', '.join(incomplete)}")
        for r in records:
            for note in (r or {}).get("notes", []):
                notes.setdefault(group, note)

        folds = Counter(done for _, _, done, _ in runs)
        config = known[0] if len(known) == len(configs) and not differing else None
        rows.append({
            "Group": group + ("*" if differing or missing else "") + (" (!)" if group in notes else ""),
            "Runs": len(runs),
            "Folds/run": "/".join(str(n) for n in sorted(folds)),
            "Models": sum(done for _, _, done, _ in runs),
            **describe(config),
        })
        summary.append((config, rows[-1]["Models"]))

    kfold_models = sum(r["Models"] for r in rows)
    kfold_runs = sum(r["Runs"] for r in rows)
    print(f"\nK-fold groups ({len(rows)}):\n")
    print_table(rows, ["Group", "Runs", "Folds/run", "Models", "Aug", "Preprocessing",
                       "Excluded", "Strata", "imgsz", "Starts from"])

    final_rows = []
    for name, record, done, _ in finals:
        final = (record or {}).get("final", {})
        final_rows.append({
            "Training id": name,
            "Group": final.get("group", "?"),
            "Data from": final.get("data_from", "?"),
            "Stop epoch": final.get("stop_epoch", "?"),
            "Models": done,
            **describe(record["config"] if record else None),
        })
    if final_rows:
        print(f"\nFinal models ({len(final_rows)}):\n")
        print_table(final_rows, ["Training id", "Group", "Data from", "Stop epoch", "Models",
                                 "Aug", "Preprocessing", "Excluded", "imgsz", "Starts from"])
    final_models = sum(r["Models"] for r in final_rows)

    if summary:
        print(f"\nSummary of the {len(summary)} k-fold groups (final models not included):\n")
        print_table(summary_rows(summary), ["Setting", "Value", "Groups", "Models"])

    if notes:
        print("\n(!) Notes:")
        for group, note in notes.items():
            print(f"  {group}: {note}")
    if warnings:
        print("\n* Warnings:")
        for warning in warnings:
            print(f"  {warning}")

    print("\nTotal:")
    print(f"  {len(rows)} k-fold groups, {kfold_runs} runs, {kfold_models} fold models")
    print(f"  {len(final_rows)} final model{'' if len(final_rows) == 1 else 's'}")
    print(f"  {kfold_models + final_models} trained models")


def remote_group_config(group, section):
    """The group's group_config.json on the repo, or None."""
    try:
        return ms.read_json(Path(hf_hub_download(
            repo_id=REPO_ID, repo_type="model",
            filename=f"{section}/{group}/{ms.GROUP_CONFIG}")))
    except EntryNotFoundError:
        return None


def print_remote_only(local_groups, finals, remote, sections):
    """Print the runs only on the repo, by group, with their group's configuration."""
    local = {name for runs in local_groups.values() for name, *_ in runs}
    local |= {name for name, *_ in finals}
    remote_only = {}
    for name in sorted(set(remote) - local, key=ms.run_sort_key):
        remote_only.setdefault(remote[name], []).append(name)
    if not remote_only:
        print("\nEvery run on the repo is downloaded.")
        return
    total = sum(len(names) for names in remote_only.values())
    print(f"\nOnly on '{REPO_ID}' ({total} runs, not downloaded, so not in the totals):\n")
    rows = []
    for group, names in remote_only.items():
        config = remote_group_config(group, sections[group]) or {}
        records = config.get("runs", {})
        known = [records[n]["config"] for n in names if n in records]
        rows.append({
            "Group": (f"{sections[group]}/{group}"
                      + (" (partly local)" if group in local_groups else "")),
            "Runs": len(names),
            "Runs not downloaded": ", ".join(names),
            **describe(known[0] if len(known) == len(names) and not config.get("differs")
                       else None),
        })
    print_table(rows, ["Group", "Runs", "Aug", "Preprocessing", "Excluded", "Strata", "imgsz",
                       "Starts from", "Runs not downloaded"])


# ---------------------------------------------------------------------------
# Detail of groups and runs (--group, --id)
# ---------------------------------------------------------------------------

FOLD_DIR = re.compile(r"fold_(\d+)")
FITNESS = "metrics/mAP50-95(B)"
METRICS = (("P", "metrics/precision(B)"), ("R", "metrics/recall(B)"),
           ("mAP50", "metrics/mAP50(B)"), ("mAP50-95", FITNESS))
MODEL_COLUMNS = ["Model", "Seed", "Weights", "Epochs", "Best epoch", "Ended",
                 *(name for name, _ in METRICS)]
# Record keys print_run() shows on their own; any other one is printed as it is.
SHOWN_KEYS = {"schema", "training_id", "group", "kind", "source", "written", "command",
              "config", "augmentation", "backfill", "notes", "final"}


@functools.cache
def remote_index():
    """({run: group}, {group: section}) of the repo, or two empty dicts if it cannot be listed."""
    try:
        return list_remote_runs()
    except Exception as e:  # noqa: BLE001
        print(f"\nCould not list '{REPO_ID}' ({e}); runs only on the repo not shown.")
        return {}, {}


@functools.cache
def remote_records(group):
    """{run: record} of the group's group_config.json on the repo."""
    _, sections = remote_index()
    if group not in sections:
        return {}
    try:
        return (remote_group_config(group, sections[group]) or {}).get("runs", {})
    except Exception as e:  # noqa: BLE001
        print(f"\nCould not read {sections[group]}/{group}/{ms.GROUP_CONFIG} from "
              f"'{REPO_ID}' ({e}).")
        return {}


def number(value):
    """`value` as a float, or nan."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def show(value):
    """`value` as printable text: strings as they are, anything else as JSON."""
    return value if isinstance(value, str) else json.dumps(value)


def print_fields(fields, indent="  "):
    """Print a dict as aligned 'key  value' lines."""
    if not fields:
        return
    width = max(len(k) for k in fields)
    for key, value in fields.items():
        print(f"{indent}{key.ljust(width)}  {show(value)}")


def read_results(model_dir):
    """The rows of a model's results.csv, or None."""
    path = model_dir / "results.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as f:
        # Some Ultralytics versions pad the column names with spaces.
        rows = [{k.strip(): v for k, v in row.items() if k} for row in csv.DictReader(f)]
    return rows or None


def args_seed(model_dir):
    """The seed in a model's args.yaml, the one Ultralytics trained it with."""
    path = model_dir / "args.yaml"
    if not path.exists():
        return None
    match = re.search(r"^seed:\s*(\S+)", path.read_text(encoding="utf-8"), re.MULTILINE)
    return match.group(1) if match else None


def model_dirs(run_dir):
    """A run's fold models in fold order, then its full_train model."""
    folds = sorted((d for d in run_dir.iterdir() if d.is_dir() and FOLD_DIR.fullmatch(d.name)),
                   key=lambda d: int(FOLD_DIR.fullmatch(d.name).group(1)))
    full = run_dir / "full_train"
    return folds + ([full] if full.is_dir() else [])


def how_it_ended(last, best, cfg):
    """Why a model stopped training at epoch `last`, from the run's configuration."""
    if cfg is None:
        return "?"
    if cfg.get("stop_epoch"):
        return "stop epoch" if last >= cfg["stop_epoch"] else "incomplete"
    if cfg.get("epochs") and last >= cfg["epochs"]:
        return "all epochs"
    # Ultralytics stops once `patience` epochs went by without a better fitness.
    if cfg.get("patience") and best is not None and last - best >= cfg["patience"]:
        return "early stop"
    return "incomplete"


def model_summary(model_dir, cfg):
    """(table row, {metric: value of the best epoch} or None, best epoch or None, has weights)."""
    weights = [w for w in ("best.pt", "last.pt") if (model_dir / "weights" / w).exists()]
    row = {"Model": model_dir.name, "Seed": args_seed(model_dir) or "?",
           "Weights": " ".join(weights) or "none",
           **{c: "-" for c in MODEL_COLUMNS[3:]}}
    rows = read_results(model_dir)
    if not rows:
        row["Ended"] = "no results.csv"
        return row, None, None, bool(weights)

    epochs = [number(r.get("epoch")) for r in rows]
    last = int(epochs[-1]) if not math.isnan(epochs[-1]) else len(rows)
    fitness = [number(r.get(FITNESS)) for r in rows]
    best, values = None, None
    # full_train trains without a validation set, so its metric columns mean nothing.
    if model_dir.name != "full_train" and not all(math.isnan(f) for f in fitness):
        # max() keeps the first of equal values, as Ultralytics keeps best.pt.
        i = max(range(len(rows)), key=lambda i: -math.inf if math.isnan(fitness[i]) else fitness[i])
        best = int(epochs[i]) if not math.isnan(epochs[i]) else i + 1
        values = {name: number(rows[i].get(column)) for name, column in METRICS}
        row.update({name: cv_stats.fmt_num(v) for name, v in values.items()})
        row["Best epoch"] = best
    row["Epochs"] = last
    row["Ended"] = how_it_ended(last, best, cfg)
    return row, values, best, bool(weights)


def run_models(run_dir, cfg):
    """The model_summary() of every model of a local run; [] for a run only on the repo."""
    return [model_summary(d, cfg) for d in model_dirs(run_dir)] if run_dir else []


def mean_metrics(models):
    """{metric: mean over the run's validated models}."""
    return {name: cv_stats.run_value([v[name] for _, v, _, _ in models if v])
            for name, _ in METRICS}


def print_models(name, models, run_dir, record):
    """Print the table of a run's models, and warn if their seeds differ from the run's."""
    if run_dir is None:
        print(f"\n  Not downloaded, so no per-fold results "
              f"(python Auxiliar/Models/download_model.py --folders {name}).")
        return
    if not models:
        print("\n  No fold or full_train models.")
        return
    rows = [row for row, *_ in models]
    validated = [m for m in models if m[1]]
    if len(validated) > 1:
        means = mean_metrics(models)
        rows += [None, {"Model": "mean", **{c: "" for c in MODEL_COLUMNS[1:]},
                        **{n: cv_stats.fmt_num(v) for n, v in means.items()}}]
    print("\n  Models (metrics of the best epoch, on each fold's own validation set):\n")
    print_table(rows, MODEL_COLUMNS)

    seed = (record or {}).get("config", {}).get("seed")
    seeds = {row["Seed"] for row, *_ in models} - {"?"}
    if seed is not None and seeds - {str(seed)}:
        print(f"\n  Warning: the run's seed is {seed} but its args.yaml files have "
              f"{', '.join(sorted(seeds))}.")


def print_run(name, record, run_dir, where, models, shared=None):
    """Everything recorded about one run.

    With `shared` (the group's {'config', 'augmentation'}) only what differs
    from it is printed; without it, the full configuration.
    """
    print(f"\n==== {name}  ({where})")
    if record is None:
        print(f"  No {TRAIN_CONFIG}: its configuration is unknown.")
        print_models(name, models, run_dir, record)
        return

    cfg = record.get("config", {})
    fields = {"Group": record.get("group"), "Kind": record.get("kind"), "Seed": cfg.get("seed")}
    if cfg.get("pythonhashseed") is not None:
        fields["PYTHONHASHSEED"] = cfg["pythonhashseed"]
    fields.update({"Source": record.get("source"), "Written": record.get("written"),
                   "Command": record.get("command")})
    print_fields(fields)

    config = {k: v for k, v in cfg.items() if k not in PER_RUN}
    augmentation = record.get("augmentation") or {}
    if shared is None:
        print("\n  Configuration:")
        print_fields(config, "    ")
        if augmentation:
            print("\n  Augmentation:")
            print_fields(augmentation, "    ")
    else:
        own = {k: v for k, v in config.items()
               if k not in shared["config"] or shared["config"][k] != v}
        if own:
            print("\n  Configuration that differs from the group's:")
            print_fields(own, "    ")
        if augmentation and augmentation != shared["augmentation"]:
            print("\n  Augmentation (differs from the group's):")
            print_fields(augmentation, "    ")

    if record.get("backfill"):
        print("\n  Backfilled (record reconstructed after training):")
        print_fields(record["backfill"], "    ")
    for note in record.get("notes", []):
        print(f"\n  Note: {note}")

    final = record.get("final")
    if final:
        print("\n  Final model:")
        print_fields({k: v for k, v in final.items() if k != "best_epochs"}, "    ")
        if final.get("best_epochs"):
            print("    best epochs of the group's folds:")
            print_fields({run: " ".join(map(str, epochs))
                          for run, epochs in final["best_epochs"].items()}, "      ")

    extra = {k: v for k, v in record.items() if k not in SHOWN_KEYS}
    if extra:
        print("\n  Other fields:")
        print_fields(extra, "    ")

    print_models(name, models, run_dir, record)


def collect_group(group):
    """[(run, record or None, run dir or None, where)] of a group, local runs first.

    A local run without its own train_config.json takes the record its
    group_config.json keeps; runs only on the repo take the repo's.
    """
    runs = {}
    group_dir = TRAINED_DIR / group
    if group_dir.is_dir():
        kept = (ms.read_json(group_dir / ms.GROUP_CONFIG) or {}).get("runs", {})
        for run_dir in ms.run_dirs(TRAINED_DIR, group):
            if has_files(run_dir):
                record = read_record(run_dir) or kept.get(run_dir.name)
                runs[run_dir.name] = (record, run_dir, "local")
    remote, sections = remote_index()
    only_remote = [run for run, g in remote.items() if g == group and run not in runs]
    if only_remote:
        records = remote_records(group)
        for run in only_remote:
            runs[run] = (records.get(run), None, f"only on the repo, {sections[group]}/{group}")
    return [(run, *runs[run]) for run in sorted(runs, key=ms.run_sort_key)]


def print_group(group):
    """Everything recorded about a group; False if it is neither local nor on the repo."""
    runs = collect_group(group)
    if not runs:
        return False

    records = {run: record for run, record, *_ in runs if record}
    built = ms.build_group_config(group, records)
    kfold = [r for r in records.values() if r.get("kind") == "kfold"]
    augs = [r.get("augmentation") or {} for r in kfold]
    shared = {"config": built["config"],
              "augmentation": augs[0] if augs and all(a == augs[0] for a in augs) else None}

    n_local = sum(1 for *_, where in runs if where == "local")
    print(f"\n{'#' * 70}\nGroup {group}: {len(runs)} runs ({n_local} local, "
          f"{len(runs) - n_local} only on the repo)")
    missing = [run for run, record, *_ in runs if record is None]
    if missing:
        print(f"  No {TRAIN_CONFIG} for {', '.join(missing)}: their configuration is unknown.")

    if shared["config"]:
        print("\nConfiguration shared by its k-fold runs:")
        print_fields(shared["config"])
    if built["differs"]:
        print(f"\n  Warning: its k-fold runs differ in {', '.join(built['differs'])} "
              f"(shown in each run).")
    if shared["augmentation"]:
        print("\nAugmentation:")
        print_fields(shared["augmentation"])
    elif augs:
        print("\nAugmentation: differs between its k-fold runs (shown in each run).")

    summaries = {run: run_models(run_dir, (record or {}).get("config"))
                 for run, record, run_dir, _ in runs}
    rows, folds_by_run = [], []
    for run, record, run_dir, where in runs:
        models = summaries[run]
        maps = [v["mAP50-95"] for _, v, _, _ in models if v]
        if maps and (record or {}).get("kind") != "final":
            folds_by_run.append(maps)
        rows.append({
            "Run": run,
            "Where": "local" if run_dir else "repo",
            "Kind": (record or {}).get("kind", "?"),
            "Seed": (record or {}).get("config", {}).get("seed", "?"),
            "Models": f"{sum(1 for *_, w in models if w)}/{len(models)}" if run_dir else "-",
            "Best epochs": " ".join(str(b) for _, _, b, _ in models if b is not None) or "-",
            "mAP50-95": cv_stats.fmt_num(cv_stats.run_value(maps)) if maps else "-",
        })
    print("\nRuns (mAP50-95: mean over the folds of the best epoch on their own validation "
          "set):\n")
    print_table(rows, ["Run", "Where", "Kind", "Seed", "Models", "Best epochs", "mAP50-95"])
    if folds_by_run:
        stats = cv_stats.group_stats(folds_by_run)
        print(f"\n  Group mAP50-95: {cv_stats.fmt_pm(stats['mean'], stats['sd'])} "
              f"(mean ± sd over {stats['n_runs']} k-fold runs)")

    for run, record, run_dir, where in runs:
        print_run(run, record, run_dir, where, summaries[run], shared)
    return True


def print_id(name):
    """Everything recorded about a run; False if it is neither local nor on the repo."""
    run_dir = ms.find_run(name, TRAINED_DIR)
    if run_dir is not None and has_files(run_dir):
        kept = (ms.read_json(run_dir.parent / ms.GROUP_CONFIG) or {}).get("runs", {})
        record = read_record(run_dir) or kept.get(name)
        where = f"local, {run_dir.parent.name}/{name}"
    else:
        remote, sections = remote_index()
        if name not in remote:
            return False
        group = remote[name]
        run_dir, record = None, remote_records(group).get(name)
        where = f"only on the repo, {sections[group]}/{group}"
    models = run_models(run_dir, (record or {}).get("config"))
    print_run(name, record, run_dir, where, models)
    return True


def print_details(names, printer, kind):
    """Print each of `names` with `printer`; exit listing the known ones if any is not found."""
    not_found = [name for name in names if not printer(name)]
    if not not_found:
        return
    remote, _ = remote_index()
    runs = {**remote, **list_local_runs()}   # {run: group}, local or on the repo
    print(f"\nError: {kind} not found locally nor on '{REPO_ID}': {', '.join(not_found)}")
    for name in not_found:
        # A run whose group exists is most likely a typo of one of its runs.
        siblings = sorted((r for r, g in runs.items() if g == ms.run_group(name)),
                          key=ms.run_sort_key)
        if kind == "run" and siblings:
            print(f"  Runs of {ms.run_group(name)}: {', '.join(siblings)}")
    print(f"Known groups: {', '.join(sorted(set(runs.values()))) or 'none'}")
    sys.exit(1)


def main():
    """Check the Trained_models layout and run the chosen mode."""
    args = parse_args()

    try:
        ms.check_layout(TRAINED_DIR)
    except ms.LayoutError as e:
        print(f"Error: {e}")
        sys.exit(1)

    if args.inventory:
        local_groups, finals = collect_local()
        print_inventory(local_groups, finals)
        try:
            remote, sections = list_remote_runs()
        except Exception as e:  # noqa: BLE001
            print(f"\nCould not list '{REPO_ID}' ({e}); runs only on the repo not shown.")
            return
        print_remote_only(local_groups, finals, remote, sections)
        return

    if args.group:
        print_details(args.group, print_group, "group")
        return
    if args.id:
        print_details(args.id, print_id, "run")
        return

    print(f"Checking models from '{REPO_ID}'...")

    try:
        remote, sections = list_remote_runs()
    except Exception as e:  # noqa: BLE001
        print(f"Error listing repo files: {e}")
        sys.exit(1)

    local = list_local_runs()

    if args.downloaded:
        missing = [r for r in sorted(remote, key=ms.run_sort_key) if r not in local]
        print(f"\nDownloaded: {len(remote) - len(missing)}/{len(remote)} (in {TRAINED_DIR})")
        if missing:
            print(f"\nMissing ({len(missing)}):")
            for run in missing:
                print(f"  -> {sections[remote[run]]}/{remote[run]}/{run}")
    else:
        # The QAT groups stay local on purpose: upload_model.py refuses them.
        retired = [r for r in local if is_retired(local[r])]
        local = {r: g for r, g in local.items() if not is_retired(g)}
        not_uploaded = [r for r in sorted(local, key=ms.run_sort_key) if r not in remote]
        print(f"\nNot uploaded: {len(not_uploaded)}/{len(local)} local runs (in {TRAINED_DIR})")
        for run in not_uploaded:
            print(f"  -> {local[run]}/{run}")
        if retired:
            print(f"\n{len(retired)} runs of the retired QAT groups are local only, "
                  f"on purpose (upload_model.py no longer uploads them).")


if __name__ == "__main__":
    main()

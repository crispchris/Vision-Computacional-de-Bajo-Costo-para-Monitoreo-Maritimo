"""
Where trained runs live, locally and on Hugging Face.

    Trained_models/<group>/group_config.json
    Trained_models/<group>/<run>/train_config.json   + fold_*/ or full_train/
    <repo>/<section>/<group>/group_config.json
    <repo>/<section>/<group>/<run>.zip

(<section> is PTF/ or PT/, see Auxiliar/hf_hub.py.)

A group is what multi_train.py trains under one --base-name (NA_PTF_1 ...
NA_PTF_5); the final model train_final.py retrains from it (NA_PTF_final)
lives in the same group. train_YOLO.py writes each run's train_config.json,
and group_config.json gathers those records, so a group's configuration can
be read on the Hub without downloading it. The zips on the Hub do not always
hold their train_config.json (the early runs were uploaded before it
existed); download_model.py restores it from group_config.json.

Standard library only: the upload and download scripts import it too.
"""

import json
import re
from pathlib import Path

from project_paths import TRAINED_MODELS_DIR  # noqa: F401  (re-exported as ms.TRAINED_MODELS_DIR)
TRAIN_CONFIG = "train_config.json"
GROUP_CONFIG = "group_config.json"
GROUP_CONFIG_SCHEMA = 1
# Config keys that differ between the runs of one group by design.
PER_RUN_KEYS = ("seed", "pythonhashseed")


class LayoutError(RuntimeError):
    """Trained_models/ is not in the <group>/<run>/ layout, or a run is ambiguous."""
    pass


def run_group(training_id: str) -> str:
    """NA_PTF_3 and NA_PTF_final belong to NA_PTF; any other name is its own group."""
    match = re.fullmatch(r"(.+)_(?:\d+|final)", training_id)
    return match.group(1) if match else training_id


def run_sort_key(name: str) -> tuple:
    """Numbered runs by number, then any other run (finals) by name."""
    prefix, _, suffix = name.rpartition("_")
    return (0, prefix, int(suffix), "") if suffix.isdigit() else (1, "", 0, name)


def _visible_dirs(path: Path) -> list[Path]:
    """The non-hidden subdirectories of `path` ([] if it is not a directory)."""
    if not path.is_dir():
        return []
    # Hidden ones are staging areas (.hf_upload, .hf_download).
    return [d for d in path.iterdir() if d.is_dir() and not d.name.startswith(".")]


def is_run_dir(path: Path) -> bool:
    """Whether `path` is a run: it has fold_*/, full_train/ or a train_config.json."""
    return path.is_dir() and (any(path.glob("fold_*")) or (path / "full_train").is_dir()
                              or (path / TRAIN_CONFIG).exists())


def check_layout(base: Path = TRAINED_MODELS_DIR) -> None:
    """Fails on runs still stored as Trained_models/<run>, the layout before groups."""
    flat = sorted(d.name for d in _visible_dirs(base) if is_run_dir(d))
    if flat:
        raise LayoutError(
            f"{base} still has runs outside a group folder ({', '.join(flat[:5])}"
            f"{', ...' if len(flat) > 5 else ''}). Move them with "
            f"'python Auxiliar/Models/reorganize_models.py --local'.")


def group_dirs(base: Path = TRAINED_MODELS_DIR) -> list[Path]:
    """Every local group folder, sorted; fails on the pre-group layout."""
    check_layout(base)
    return sorted(_visible_dirs(base))


def run_dirs(base: Path = TRAINED_MODELS_DIR, group: str | None = None) -> list[Path]:
    """Every local run, or those of one group, sorted by group and run number."""
    groups = [base / group] if group else group_dirs(base)
    return [run for g in groups
            for run in sorted(_visible_dirs(g), key=lambda d: run_sort_key(d.name))]


def find_run(training_id: str, base: Path = TRAINED_MODELS_DIR) -> Path | None:
    """The directory of an existing run, whatever group it is in, or None."""
    guess = base / run_group(training_id) / training_id
    if guess.is_dir():
        return guess
    check_layout(base)
    found = [g / training_id for g in _visible_dirs(base) if (g / training_id).is_dir()]
    if len(found) > 1:
        raise LayoutError(f"{training_id} is in more than one group: "
                          f"{', '.join(d.parent.name for d in found)}")
    return found[0] if found else None


def run_dir(training_id: str, base: Path = TRAINED_MODELS_DIR, group: str | None = None) -> Path:
    """Where a run is, or will be created: <base>/<group>/<training_id>.

    Without `group`, an existing run is found wherever it is and a new one
    goes to run_group(training_id).
    """
    if group:
        return base / group / training_id
    return find_run(training_id, base) or base / run_group(training_id) / training_id


def relocate(path: str) -> str:
    """A path into a run written before runs moved into group folders, made current.

    Every run's data yaml points at its train/val lists by absolute path, and
    the zips keep the old ones: '.../Trained_models/NA_PTF_1/train_fold_0.txt'
    becomes '.../Trained_models/NA_PTF/NA_PTF_1/train_fold_0.txt'. Any other
    path, current ones included, is returned unchanged.
    """
    match = re.search(r"Trained_models[/\\]([^/\\]+)[/\\]", path)
    if not match or run_group(match.group(1)) == match.group(1):
        return path   # not under Trained_models, or already <group>/<run>
    run = match.group(1)
    return f"{path[:match.start(1)]}{run_group(run)}/{path[match.start(1):]}"


def require_run(training_id: str, base: Path = TRAINED_MODELS_DIR) -> Path:
    """find_run() for runs that must exist, with an error naming where it looked."""
    found = find_run(training_id, base)
    if found is None:
        raise LayoutError(f"Run {training_id} not found in {base}/<group>/ "
                          f"(expected {base / run_group(training_id) / training_id}).")
    return found


# ---------------------------------------------------------------------------
# Configuration records
# ---------------------------------------------------------------------------

def read_json(path: Path) -> dict | None:
    """The JSON content of `path`, or None if it does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_json(path: Path, data: dict) -> None:
    """Writes `data` to `path` as indented JSON."""
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def build_group_config(group: str, records: dict[str, dict]) -> dict:
    """group_config.json of a group from its runs' train_config.json records.

    'config' holds the settings every k-fold run shares and 'differs' the ones
    they do not (besides PER_RUN_KEYS), which a group should not have.
    """
    kfold = [r["config"] for r in records.values() if r.get("kind") == "kfold"]
    keys = [k for k in (kfold[0] if kfold else {}) if k not in PER_RUN_KEYS]
    shared = {k: kfold[0][k] for k in keys if all(c.get(k) == kfold[0][k] for c in kfold)}
    return {
        "schema": GROUP_CONFIG_SCHEMA,
        "group": group,
        "config": shared,
        "differs": [k for k in keys if k not in shared],
        "runs": {name: records[name] for name in sorted(records, key=run_sort_key)},
    }


def local_records(group_dir: Path) -> dict[str, dict]:
    """{run name: train_config.json} of the local runs of a group that have one."""
    return {run.name: record for run in sorted(_visible_dirs(group_dir))
            if (record := read_json(run / TRAIN_CONFIG)) is not None}


def newest_selection(*selections: dict | None) -> dict | None:
    """The most recently written of some 'selection' entries, None if there is none.

    'written' is an ISO timestamp, so its text sorts in time order.
    """
    present = [s for s in selections if s]
    return max(present, key=lambda s: s.get("written", "")) if present else None


def write_group_config(group_dir: Path, extra: dict[str, dict] | None = None,
                       selection: dict | None = None) -> dict:
    """Rewrites <group_dir>/group_config.json and returns it.

    Keeps the records it already had, of runs that may not be downloaded, then
    adds `extra` (e.g. the ones on the Hub) and the local runs' records, each
    overriding the previous: a run's own train_config.json always wins.

    'selection' is the best run and fold that compare_models.py --group chose
    on the group's holdout. It is not built from the runs, so it is carried
    over: the newer of the one already there and `selection` (e.g. the one on
    the Hub, or a new one) is kept.
    """
    previous = read_json(group_dir / GROUP_CONFIG) or {}
    records = {**previous.get("runs", {}), **(extra or {}), **local_records(group_dir)}
    config = build_group_config(group_dir.name, records)
    chosen = newest_selection(previous.get("selection"), selection)
    if chosen:
        config["selection"] = chosen
    write_json(group_dir / GROUP_CONFIG, config)
    return config


def restore_run_configs(group_dir: Path, config: dict) -> list[str]:
    """Writes the train_config.json of local runs that lack one, from a group config."""
    restored = []
    for name, record in config.get("runs", {}).items():
        run = group_dir / name
        if run.is_dir() and not (run / TRAIN_CONFIG).exists():
            write_json(run / TRAIN_CONFIG, record)
            restored.append(name)
    return restored

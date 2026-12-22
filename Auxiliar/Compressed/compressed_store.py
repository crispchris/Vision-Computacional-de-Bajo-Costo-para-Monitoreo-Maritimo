"""
The layout of Compressed_models/, in one place for every script that reads it.

    Compressed_models/<base>/<model>/

<base> is the trained model that was compressed: the fold of a run
(A_192_PTF_1_fold0) or a final model (A_PTF_final). Every compressed version
of it sits inside, one folder each, <model> = <base>_<imgsz>px_<codes>
(A_192_PTF_1_fold0_192px_QAT_P_KD), as compress_model.py names them. Model
names stay unique across bases, so scripts still refer to a model by its
name alone and find() locates it.

On Hugging Face (hf_hub.COMPRESSED) the same tree sits under the group of its
run: '<group>/<base>/<model>.zip', plus one '<group>/compressed_index.json'.

Folders from before this layout sit straight in Compressed_models/<model>/;
legacy_dirs() finds them and migrate_compressed.py moves them into place.

Light on purpose (no torch, no Ultralytics): the scripts of
Auxiliar/Compressed/ import it, deploy_to_arduino.py, upload_compressed.py and
download_compressed.py among them.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import project_paths as paths  # noqa: E402

COMPRESSED_DIR = paths.COMPRESSED_MODELS_DIR
REPORT = "report.json"
COMPRESSION = "compression.json"

#: Files that only a model folder holds, never a <base>/ folder.
_MODEL_MARKERS = (REPORT, COMPRESSION, "work")

#: <base>_<imgsz>px_<codes>: the fallback when a folder has no JSON to read.
MODEL_RE = re.compile(r"(?P<base>.+?)_(?P<imgsz>\d+)px_(?P<recipe>.+)")
FOLD_RE = re.compile(r"(?P<run>.+)_fold(?P<fold>\d+)")


def base_name(run: str, fold: int | None) -> str:
    """The <base> folder of a trained model: '<run>_fold<k>', or the run itself
    for a final model (fold None)."""
    return run if fold is None or fold < 0 else f"{run}_fold{fold}"


def base_run(base: str) -> str:
    """The trained run of a <base>: A_192_PTF_1_fold0 -> A_192_PTF_1."""
    m = FOLD_RE.fullmatch(base)
    return m["run"] if m else base


def _is_model_dir(path: Path) -> bool:
    """Whether `path` is a model folder (holds report.json, compression.json or work/)."""
    return any((path / marker).exists() for marker in _MODEL_MARKERS)


def _visible_dirs(path: Path) -> list[Path]:
    """The non-hidden subfolders of `path`, sorted ([] if it is not a folder)."""
    # Hidden folders are staging areas (.hf_upload, .hf_download)
    if not path.is_dir():
        return []
    return sorted(d for d in path.iterdir() if d.is_dir() and not d.name.startswith("."))


def model_dirs(root: Path = COMPRESSED_DIR) -> list[Path]:
    """Every compressed model folder, <root>/<base>/<model>/, sorted by name."""
    found = [m for base in _visible_dirs(root) if not _is_model_dir(base)
             for m in _visible_dirs(base)]
    return sorted(found, key=lambda d: d.name)


def legacy_dirs(root: Path = COMPRESSED_DIR) -> list[Path]:
    """Model folders still straight in <root>/ (the layout before <base>/)."""
    return [d for d in _visible_dirs(root) if _is_model_dir(d)]


def find(name: str, root: Path = COMPRESSED_DIR) -> Path | None:
    """The folder of the model called `name`, wherever its <base> is."""
    return next((d for d in model_dirs(root) if d.name == name), None)


def model_base(model_dir: Path) -> str:
    """The <base> a model folder belongs in, read from its compression.json or
    report.json (the name is only the fallback)."""
    for filename in (COMPRESSION, REPORT):
        try:
            data = json.loads((model_dir / filename).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if filename == COMPRESSION:
            base = data.get("base_model", {})
            return base_name(base["run"], base.get("fold"))
        # report.json: a final model has eval_sets and no fold
        if data.get("folder_id"):
            fold = None if "eval_sets" in data else data.get("fold")
            return base_name(data["folder_id"], fold)
    m = MODEL_RE.fullmatch(model_dir.name)
    return m["base"] if m else model_dir.name

"""
Where everything lives in the project, in one place.

Every path is derived from this file's location (Trainings/ sits at the
project root), never from the working directory, so a script finds the same
folders wherever it is run from.

From Trainings/ (already on sys.path):
    import project_paths as paths

From Auxiliar/<Datasets|Models|Compressed>/:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
    import project_paths as paths

The labeled dataset is split in two, train and test:

    Dataset/labeled/correct-labels/<split>/images + labels   what the code reads
    Dataset/labeled/uncorrect-labels/<split>/<source folder> raw sources
        train: 'video N' (dsY) and 'public N' (dsP)
        test:  'source N' (dsT)

Training only ever reads correct-labels/train. Runs trained before the split
recorded paths into correct-labels/images|labels: relocate_dataset_path()
and resolve_dataset_dir() translate them.
"""

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---- dataset -------------------------------------------------------------
DATASET_DIR = PROJECT_ROOT / "Dataset"
LABELED_DIR = DATASET_DIR / "labeled"
CORRECT_LABELS_ROOT = LABELED_DIR / "correct-labels"      # <split>/images + labels
UNCORRECT_LABELS_ROOT = LABELED_DIR / "uncorrect-labels"  # <split>/<one folder per source>
MERGED_OUTPUT_DIR = LABELED_DIR / "merged_output"
UNLABELED_DIR = DATASET_DIR / "unlabeled"                # frames pending annotation (train videos)

SPLITS = ("train", "test")


def _check_split(split: str) -> str:
    """Returns `split` if it is 'train' or 'test'; ValueError otherwise."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    return split


def correct_labels_dir(split: str) -> Path:
    """correct-labels/<split>: its images/ and labels/."""
    return CORRECT_LABELS_ROOT / _check_split(split)


def uncorrect_labels_dir(split: str) -> Path:
    """uncorrect-labels/<split>: one folder per source."""
    return UNCORRECT_LABELS_ROOT / _check_split(split)


TRAIN_POOL_DIR = correct_labels_dir("train")   # the pool training splits into folds
TEST_SET_DIR = correct_labels_dir("test")      # never trained on, evaluated at the end

# ---- videos --------------------------------------------------------------
VIDEOS_DIR = PROJECT_ROOT / "Videos"                     # video N, the dsY sources
PREDICT_VIDEOS_DIR = VIDEOS_DIR / "Predict"              # videos kept out of training

# ---- models --------------------------------------------------------------
PRETRAINED_MODELS_DIR = PROJECT_ROOT / "Pre_trained_models"
TRAINED_MODELS_DIR = PROJECT_ROOT / "Trained_models"     # <group>/<run>/, see model_store.py
COMPRESSED_MODELS_DIR = PROJECT_ROOT / "Compressed_models"  # <base>/<model>/ (Auxiliar/Compressed/compressed_store.py)

# ---- results and deployment ---------------------------------------------
RESULTS_REALTIME_DIR = PROJECT_ROOT / "Results_realtime"
PREDICTS_DIR = PROJECT_ROOT / "Auxiliar" / "predicts"
SKETCH_DIR = PROJECT_ROOT / "Arduino" / "ship_detector"
EXCEL_DIR = PROJECT_ROOT / "Excel"                       # every workbook of the project
EXCEL_ORIGINAL_DIR = EXCEL_DIR / "Original"              # trained models (compare_models.py)
EXCEL_COMPRESSED_DIR = EXCEL_DIR / "Compressed"          # compressed models (deployment_metrics.py)


# ---------------------------------------------------------------------------
# Paths recorded before the train/test split
# ---------------------------------------------------------------------------

_LEGACY_POOL = re.compile(r"(Dataset[/\\]labeled[/\\]correct-labels)([/\\])(images|labels)(?=[/\\]|$)")


def relocate_dataset_path(path: str) -> str:
    """A pool path recorded before the split, made current.

    The train/val lists of every run trained before it point at
    '.../Dataset/labeled/correct-labels/images/<name>'; the same file now
    lives in '.../correct-labels/train/images/<name>'. File names did not
    change, only the folder. Any other path is returned unchanged.
    """
    return _LEGACY_POOL.sub(r"\1\2train\2\3", path)


def resolve_dataset_dir(path) -> Path:
    """A --dataset-dir from before the split ('.../correct-labels'), made current.

    It now holds train/ and test/ instead of images/ and labels/, and the
    pool those runs read is its train/. Any other directory is returned as is.
    """
    path = Path(path)
    if (path.name == CORRECT_LABELS_ROOT.name and not (path / "images").is_dir()
            and (path / "train").is_dir()):
        return path / "train"
    return path


def dataset_label(path) -> str:
    """How train_config.json names a dataset directory: relative to
    Dataset/labeled when it is inside ('correct-labels/train'), else its name."""
    path = Path(path).resolve()
    try:
        return path.relative_to(LABELED_DIR.resolve()).as_posix()
    except ValueError:
        return path.name

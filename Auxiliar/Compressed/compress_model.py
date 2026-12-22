#!/usr/bin/env python3
"""
Model compression for embedded hardware (ESP32-S3).

Takes an already-trained model from ``Trained_models/`` (a fold of a k-fold
run, or a final model of train_final.py) and applies the three techniques of
this thesis (distillation, pruning, quantization), isolated or combined,
without ever touching the original: every run writes a fresh folder under
``Compressed_models/``. The board runs the resulting .espdl with ESP-DL.

Usage examples
--------------
# What the model would cost on the S3 (flash, ms per frame), compressing nothing
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --audit

# Sweep resolutions over the original weights of every fold, without
# retraining (default ladder 640 320 192 160 128 96): for a model trained at
# 640, 640 gives the project ceiling and lower sizes a pessimistic floor
python Auxiliar/Compressed/compress_model.py --folder-id A_PTF_1 NA_PTF_1 --sweep --device 0

# Sweep only some resolutions and folds into another CSV, re-measuring the rows it already holds
python Auxiliar/Compressed/compress_model.py --folder-id A_PTF_1 --sweep 640 320 192 --folds 0 1 --sweep-csv Auxiliar/Compressed/sweep_A_PTF.csv --force

# The baseline row: no technique, the original only measured at --imgsz
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques none

# The trained YOLO26n itself quantized with PTQ (mixed INT8/INT16, the default precision)
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --device 0

# The same, pruned first (0.3 of the channels in 3 steps, the defaults)
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques pruning quantization --device 0

# Distil into ESPDet-Pico (200 epochs by default) and quantize it with PTQ
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques distillation quantization --device 0

# The same with QAT (esp-ppq, SGD lr 1e-6 as Espressif's YOLO QAT, up to 10
# epochs, the one kept chosen on the fold's validation split) and its float control
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques distillation quantization --quantize qat --device 0

# All three together: distil into the student, prune it, PTQ, QAT
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques all --quantize qat --device 0

# Every fold of every run of a group, then mean +- sd over the runs
# (cv_stats.py's rule). Folds already done are skipped, so a job cut off by
# --time is resubmitted with the same command; --force redoes them.
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF --folds --imgsz 192 --techniques all --quantize qat --device 0

# --techniques picks WHICH stages run; the individual flags still set each
# value. Here it prunes 0.5 (not the 0.3 default) one-shot, by L2 magnitude,
# without rounding channels to multiples of 16, with 20 recovery epochs
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques pruning quantization --prune 0.5 --importance magnitude --prune-steps 1 --prune-round-to 1 --prune-epochs 20 --device 0

# Distillation settings: 300 epochs, the student YAML given explicitly, another distillation loss weight
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques distillation quantization --distill-epochs 300 --student Auxiliar/Compressed/third_party/esp-detection/cfg/models/espdet_pico.yaml --dis 2.0 --device 0

# QAT settings on the all-int8 ablation: 5 epochs of AdamW at lr 1e-5, without the float control
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --quantize qat --espdl-precision int8 --qat-epochs 5 --qat-optimizer AdamW --qat-lr0 1e-5 --no-qat-control --device 0

# Calibrate on 512 training images instead of 256 and print esp-ppq's quantization error report
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --calib 512 --espdl-report --device 0

# The ESPDet student calibrated with KL divergence (ESP-DL's default), as every
# model was before 2026-11-23, instead of the 99.99th percentile
python Auxiliar/Compressed/compress_model.py --final NA_PTF_final --holdout-groups A_PTF NA_PTF --imgsz 640 --techniques quantization distillation --espdl-calib kl --device 0

# Calibrate on 100% of the training split; its settings differ from the
# default run's, so it gets its own folder (..._192px_PTQ_v2 if that one exists)
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --calib-all --device 0

# A final model of train_final.py with QAT at 640 px: its QAT epochs are the
# median of those kept by the folds of A_PTF compressed with the same settings
# (compress them first); it is reported on the common holdout of the
# A_PTF vs NA_PTF comparison (100 images per source). The test set is only
# measured with --test-set (off by default: that split is not ready yet)
python Auxiliar/Compressed/compress_model.py --final A_PTF_final --holdout-groups A_PTF NA_PTF --holdout-per-source 100 --imgsz 640 --techniques quantization --quantize qat --device 0

# Everything measured except the camera-view rows
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --no-camera-eval --device 0

# CPU smoke test without mAP: another output folder, a copy of the image pool
# on another disk, and the fold cache ignored
python Auxiliar/Compressed/compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --device cpu --batch 4 --workers 2 --no-eval --no-cache --output-dir Compressed_models_smoke --images-dir D:/Dataset/labeled/correct-labels/train/images

Notes
-----
Every step is a library's own method, not a reimplementation.

The model being compressed is the trained one (YOLO26n). Distillation is the
only technique that changes it for another network, the student; the other
two act on whatever model they receive, the trained one or the student.

  - **Distillation** (``--distill-epochs``) trains a smaller student from
    scratch with Ultralytics' ``model.train(distill_model=<fold model>)``. The
    default student is Espressif's ESPDet-Pico, as esp-detection defines it;
    espdet.py fetches esp-detection at a pinned commit and registers its
    modules with Ultralytics.

  - **Pruning** (``--prune``) removes whole channels with torch-pruning,
    iteratively: ``--prune-steps`` cycles of pruning a share and recovering
    with a fine-tune (``--prune-epochs`` each), distilling when distillation
    is on. Channels stay a multiple of 16 (``--prune-round-to``), what ESP-DL's
    S3 kernels need for their fast path. Unstructured pruning is of no use
    here: ESP-DL has no sparse kernels, so a zeroed weight costs the same as a
    normal one. Attention modules are left unpruned, as the
    YOLO-Pruning-RKNN fork of Torch-Pruning does; see make_pruner().

  - **Quantization** (``--quantize``) with esp-ppq into an .espdl that
    ESP-DL runs on the S3's SIMD (per-tensor, power-of-two scales). It does
    not reduce compute (the MACs are the same); it cuts memory. YOLO26
    follows Espressif's documented YOLO26 export: its NMS-free one-to-one
    head, INT16 for the neck exits and that head with LUT activations, the
    rest int8 (``--espdl-precision mixed``; ``int8`` is the ablation). The
    ESPDet student is int8 with layerwise equalization, as esp-detection
    quantizes it. Every export calibrates its activations at the 99.99th
    percentile (``--espdl-calib``; see ESPDL_DEFAULT_CALIB for why not KL,
    ESP-DL's default). ``ptq`` calibrates; ``qat`` then trains that quantized graph
    with esp-ppq (qat_espdl(), lr 1e-6) and scores a float control trained the
    same way. See the ESP-DL section. QAT lives only here:
    ``Trainings/train_YOLO.py`` trains the float models.

Each stage leaves an Ultralytics checkpoint under ``work/`` and the .espdl is
exported from the LAST one, so it carries every technique the recipe applied.
The order is distillation -> pruning -> PTQ -> QAT -> LUT fusion and export.

Choosing and reporting use different images, as for the float models. A
fold's validation split only CHOOSES (the epoch every training stage keeps:
best.pt, QAT's epoch, its float control's); every stage is REPORTED on the
holdout of the fold's group, the images compare_models.py --group ranks the
runs on and none of the group's folds trained or validated on. Reporting on
the split that chose the epoch would be optimistic (Cawley & Talbot 2010,
JMLR 11, sec. 4.2 and 5.1; Goodfellow et al. 2016, Deep Learning, sec. 5.3),
and more for QAT, which picks the best of its epochs, than for PTQ, which
picks nothing. A final model has no validation split: its QAT runs the
median of the best QAT epochs of its group's folds (qat_epochs_from_folds),
the rule train_final.py follows for its stop epoch (Goodfellow et al. 2016,
sec. 7.8, algorithm 7.2).

Output folder: ``Compressed_models/<base>/<base>_<imgsz>px_<codes>/``, where
<base> is the compressed trained model (A_192_PTF_1_fold0, or A_PTF_final),
which gathers all its compressed versions, and <codes> the techniques: PTQ or
QAT first, then P (pruning), then KD (distillation), joined by '_' (BASE when
none runs), e.g. A_PTF_final/A_PTF_final_640px_PTQ or
A_192_PTF_1_fold0/A_192_PTF_1_fold0_192px_QAT_P_KD (compressed_store.py).
Every setting (pruning ratio, epochs, student, precision, calibration, the
base model...) is in its
``compression.json``, written first. Two runs whose settings differ never
share a folder: the second goes to <name>_v2. The resolution sweep (--sweep)
appends to Auxiliar/Compressed/resolution_sweep.csv by default (--sweep-csv).

Distillation, pruning recovery and QAT train, so they need a GPU (--device 0);
on the cluster, job_compress.sh submits this script.

Deployment lives elsewhere. This script only PRODUCES compressed models under
``Compressed_models/``; writing the Arduino headers for one of them, and
flashing it, is ``Auxiliar/Compressed/deploy_to_arduino.py``:

  python Auxiliar/Compressed/deploy_to_arduino.py --list
  python Auxiliar/Compressed/deploy_to_arduino.py --latest --upload

Runs in the project's single .venv (requirements.txt). Before a distillation
job on a node without internet, fetch esp-detection once:
python Auxiliar/Compressed/espdet.py.
"""

import argparse
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

os.environ.setdefault("YOLO_VERBOSE", "False")

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

# ===========================================================================
# Paths
# ===========================================================================

# From project_paths.py, which derives them from where the code lives, not from
# the working directory. deploy_to_arduino.py, board_check.py and
# deploy_table.py read OUTPUT_DIR from here.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
# compare_models and cv_stats, the scripts of the trained models, live in
# Auxiliar/Models; appended, so a module next to this file always wins.
sys.path.append(str(Path(__file__).resolve().parents[1] / "Models"))
import model_store as ms  # noqa: E402
import project_paths as paths  # noqa: E402

import compressed_store as store  # noqa: E402  (next to this file)
import espdet  # noqa: E402  (next to this file)

PROJECT_ROOT = paths.PROJECT_ROOT
MODELS_DIR = paths.TRAINED_MODELS_DIR
LOCAL_IMAGES = paths.TRAIN_POOL_DIR / "images"
OUTPUT_DIR = paths.COMPRESSED_MODELS_DIR
CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "folds"


# ===========================================================================
# Fold cache
# ===========================================================================
# The train/val_fold_*.txt files hold absolute paths from the training machine
# (/path/to/...). Re-rooting them by file name costs one stat() per image,
# and there are ~3,200 per fold; repeating that on every run and every
# resolution sweep adds up. The re-rooted version is cached and reused as long
# as the source .txt has not changed.

@dataclass(frozen=True)
class Fold:
    """A fold: its teacher model and its two image lists, already local."""
    folder_id: str
    index: int
    weights: Path
    train_list: Path
    val_list: Path | None
    n_train: int
    n_val: int
    #: A final model (train_final.py): no validation split; it is measured on
    #: these {name: image list} instead, none of which decides anything.
    eval_lists: dict | None = None
    eval_info: dict | None = None
    #: A fold: the holdout of its group (group_holdout), where it is reported.
    #: Its validation split only chooses epochs.
    holdout_list: Path | None = None
    holdout_info: dict | None = None

    @property
    def final(self) -> bool:
        """Whether this is a final model (it has eval_lists, no validation split)."""
        return self.eval_lists is not None

    @property
    def name(self) -> str:
        """<run>_fold<k>, or the run itself for a final model."""
        return self.folder_id if self.final else f"{self.folder_id}_fold{self.index}"


def _cache_signature(src: Path) -> str:
    """Size and mtime of `src`: the cache key of a re-rooted list."""
    st = src.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def reroot_list(src_txt: Path, dest_txt: Path, images_dir: Path = LOCAL_IMAGES,
                use_cache: bool = True) -> int:
    """Re-root a split list onto the local dataset. Returns the count.

    Only the file name is kept, which is safe because ``fold_pipeline`` always
    emits a flat ``images/`` directory.
    """
    manifest = dest_txt.with_suffix(".json")
    signature = _cache_signature(src_txt)

    if use_cache and dest_txt.exists() and manifest.exists():
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if meta.get("signature") == signature and meta.get("images_dir") == str(images_dir):
                return meta["n_images"]
        except (json.JSONDecodeError, KeyError):
            pass    # corrupt cache: regenerate it

    kept, missing = [], 0
    for line in src_txt.read_text(encoding="utf-8").splitlines():
        name = line.strip().replace("\\", "/").rsplit("/", 1)[-1]
        if not name:
            continue
        local = images_dir / name
        if local.exists():
            kept.append(local)
        else:
            missing += 1

    if not kept:
        raise SystemExit(
            f"None of the {missing} images listed in {src_txt.name} exist in "
            f"{images_dir}. Is that the right dataset directory?"
        )
    if missing:
        logger.warning(
            "%s: %d of %d images are missing; the remaining %d are used. "
            "Scores are not comparable with the original run.",
            src_txt.name, missing, missing + len(kept), len(kept),
        )

    dest_txt.parent.mkdir(parents=True, exist_ok=True)
    dest_txt.write_text("\n".join(p.resolve().as_posix() for p in kept) + "\n",
                        encoding="utf-8")
    manifest.write_text(json.dumps({
        "signature": signature, "images_dir": str(images_dir),
        "n_images": len(kept), "n_missing": missing, "source": str(src_txt),
    }, indent=2), encoding="utf-8")
    logger.info("Fold cache written: %s (%d images)", dest_txt.name, len(kept))
    return len(kept)


def load_fold(folder_id: str, index: int, images_dir: Path = LOCAL_IMAGES,
              models_dir: Path = MODELS_DIR, cache_dir: Path = CACHE_DIR,
              weights_name: str | None = None, use_cache: bool = True) -> Fold:
    """Build a fold, re-rooting (or reusing from cache) its split lists.

    Without ``weights_name`` it takes ``best_float.pt`` when the run has one
    (the old ``train_YOLO.py --qat`` runs, Q_*, have it) and ``best.pt``
    otherwise. The best.pt of those runs re-applies NVIDIA ModelOpt's
    quantizers on load, and ModelOpt is no longer installed; the float copy
    carries the same weights without them.
    """
    run_dir = ms.run_dir(folder_id, models_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"Run {run_dir} does not exist")

    names = (weights_name,) if weights_name else ("best_float.pt", "best.pt")
    candidates = [run_dir / sub / "weights" / name
                  for sub in (f"fold_{index}", "full_train") for name in names]
    weights = next((w for w in candidates if w.exists()), None)
    if weights is None:
        raise SystemExit(f"No weights found for {folder_id} fold {index}")
    if weights.name == "best_float.pt":
        logger.info("%s fold %d is a QAT run: using %s", folder_id, index, weights.name)

    resolved = {}
    for split in ("train", "val"):
        src = run_dir / f"{split}_fold_{index}.txt"
        if not src.exists():
            raise SystemExit(f"{src.name} is missing from {run_dir}")
        dest = cache_dir / f"{folder_id}_{split}_fold_{index}.txt"
        resolved[split] = (dest, reroot_list(src, dest, images_dir, use_cache))

    return Fold(folder_id=folder_id, index=index, weights=weights,
                train_list=resolved["train"][0], val_list=resolved["val"][0],
                n_train=resolved["train"][1], n_val=resolved["val"][1])


def load_final(run_id: str, holdout_groups: list[str], per_source: int,
               images_dir: Path = LOCAL_IMAGES, models_dir: Path = MODELS_DIR,
               cache_dir: Path = CACHE_DIR, use_cache: bool = True,
               include_test: bool = False) -> Fold:
    """A final model of train_final.py, with the sets compare_models.py
    measures final models on, built by compare_models.py's own functions:

      * "holdout", the PRIMARY set (metrics_on, the "final" metrics, what
        tables read by default): the common holdout of a comparison of
        `holdout_groups`, images of the shared pool that no fold of those
        groups and not the final model saw (build_holdout, per-source cap and
        seed as there). Same distribution as the folds' holdouts, so the
        final compares with them. It depends on the compared groups: pass the
        same groups and cap as the compare_models.py --final call it should
        match; its id is reported. Required.
      * "test", only with `include_test` (--test-set), reported apart:
        correct-labels/test, sources no run trained or validated on
        (build_test_set; it also checks none of them leaked into training).
        Other sources, other domains (dsT1 is synthetic), so never the primary
        row. Off by default since 2026-11-23: the test split is not ready to
        be used yet, and without the flag it is not even read. Before that it
        was measured whenever the machine had it (the PC, not the cluster:
        no compressed model of the thesis was measured on it).

    The model trains (distillation, pruning recovery, QAT) and calibrates on
    its own train_full.txt. Neither set chooses anything.
    """
    import compare_models as cmpm

    if not holdout_groups:
        raise SystemExit("--final needs --holdout-groups: the groups of the compare_models.py "
                         "comparison whose common holdout to measure on")
    final = cmpm.check_finals([run_id], str(models_dir), groups=list(holdout_groups))[0]
    groups = cmpm.find_groups(models_dir)
    compared = cmpm.check_models([(mid, models_dir / g / mid)
                                  for g in holdout_groups for mid in cmpm.resolve_group(groups, g)])
    used = cmpm.used_images(compared) | set(final["images"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    eval_lists, eval_info = {}, {}
    holdout, why_holdout = cmpm.build_holdout(compared, per_source, final["images"])
    if holdout is None:
        raise SystemExit(f"Final model {run_id}: no common holdout ({why_holdout}), the set it "
                         "is reported on")
    sets = [("holdout", holdout, why_holdout)]
    if include_test:
        sets.append(("test", *cmpm.build_test_set(used)))
    # The holdout first: the first set is the primary one (compress_fold).
    for name, built, why in sets:
        if built is None:
            logger.warning("Final model %s: no %s set (%s); measured on the holdout only",
                           run_id, name, why)
            continue
        txt = cache_dir / f"{run_id}_{name}_{built['id']}.txt"
        txt.write_text("\n".join(built["images"]) + "\n", encoding="utf-8")
        eval_lists[name] = txt
        eval_info[name] = {"id": built["id"], "description": built["description"],
                           "n_images": len(built["images"])}
        logger.info("%s set %s: %s", name, built["id"], built["description"])
    eval_info["holdout_groups"] = list(holdout_groups)
    eval_info["holdout_per_source"] = per_source

    src = ms.run_dir(run_id, models_dir) / "train_full.txt"
    dest = cache_dir / f"{run_id}_train_full.txt"
    n_train = reroot_list(src, dest, images_dir, use_cache)
    first = next(iter(eval_lists))
    return Fold(folder_id=run_id, index=-1, weights=Path(final["weights"]), train_list=dest,
                val_list=None, n_train=n_train, n_val=eval_info[first]["n_images"],
                eval_lists=eval_lists, eval_info=eval_info)


#: Built once per (group, per_source) and process: --folds compresses every
#: fold of a group, and they all share it.
_GROUP_HOLDOUTS: dict = {}


def group_holdout(folder_id: str, per_source: int, models_dir: Path = MODELS_DIR,
                  cache_dir: Path = CACHE_DIR) -> tuple[Path, dict]:
    """The holdout of the fold's group, where its compressed models are
    reported: (image list, info). The same set compare_models.py --group
    ranks the runs on, built with its own functions: images of the shared
    pool that no fold of any run of the group trained or validated on (nor a
    near-duplicate of one, build_holdout), at most `per_source` per source.

    The fold's validation split chooses the epochs; this set chooses nothing
    in compression, so what is reported on it is not selection-biased.
    """
    import compare_models as cmpm

    group = ms.run_group(folder_id)
    key = (group, per_source)
    if key not in _GROUP_HOLDOUTS:
        groups = cmpm.find_groups(models_dir)
        compared = cmpm.check_models([(mid, models_dir / group / mid)
                                      for mid in cmpm.resolve_group(groups, group)])
        built, why = cmpm.build_holdout(compared, per_source)
        if built is None:
            raise SystemExit(f"{folder_id}: no holdout for group {group} ({why}); the "
                             "fold would only be measured on the split that chose its epochs")
        cache_dir.mkdir(parents=True, exist_ok=True)
        txt = cache_dir / f"{group}_holdout_{built['id']}.txt"
        txt.write_text("\n".join(built["images"]) + "\n", encoding="utf-8")
        info = {"id": built["id"], "description": built["description"],
                "n_images": len(built["images"]), "group": group, "per_source": per_source}
        logger.info("Holdout of group %s, %s: %s", group, built["id"], built["description"])
        _GROUP_HOLDOUTS[key] = (txt, info)
    return _GROUP_HOLDOUTS[key]


def expand_runs(names: list[str], models_dir: Path = MODELS_DIR) -> list[str]:
    """Run names, with a group name (Trained_models/<group>/) replaced by its k-fold runs."""
    runs = []
    for name in names:
        if ms.find_run(name, models_dir) is None and (models_dir / name).is_dir():
            members = [d.name for d in ms.run_dirs(models_dir, group=name)
                       if any(d.glob("fold_*"))]
            if not members:
                raise SystemExit(f"Group {name} has no k-fold runs in {models_dir / name}")
            logger.info("%s is a group: %s", name, ", ".join(members))
            runs.extend(members)
        else:
            runs.append(name)
    return runs


def fold_indices(folder_id: str, models_dir: Path = MODELS_DIR) -> list[int]:
    """The fold numbers a k-fold run has, in order."""
    run_dir = ms.run_dir(folder_id, models_dir)
    return sorted(int(d.name.split("_")[1]) for d in run_dir.glob("fold_*")
                  if d.name.split("_")[-1].isdigit())


def write_data_yaml(dest: Path, train_list: Path, val_list: Path | None = None) -> Path:
    """Single-class data YAML. Ultralytics requires `train` even unread."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        "names:\n  0: ship\n"
        f"train: {train_list.resolve().as_posix()}\n"
        f"val: {(val_list or train_list).resolve().as_posix()}\n",
        encoding="utf-8")
    return dest


def camera_view_set(image_list: Path, imgsz: int, out_dir: Path) -> Path:
    """The images of `image_list` as the board's model receives them from the
    camera, written as a dataset; returns its image list.

    Each image goes through what board_check.py reproduces of the board:
    fitted inside QVGA and JPEG-encoded as the OV2640 delivers it
    (to_camera_jpeg), decoded, then ESP-DL's ImagePreprocessor letterbox to
    imgsz x imgsz with nearest neighbour (board_letterbox; checked against the
    board's own input tensor: mean |diff| < 1 grey level). It is saved as PNG,
    lossless, at exactly imgsz, so Ultralytics' val() letterbox leaves it
    untouched and the model sees those very pixels. The labels are moved into
    the same frame: the letterbox is a uniform scale plus a shift, which
    preserves IoU, so the mAP stays comparable with the other rows.
    """
    import cv2
    import board_check as bc
    from ultralytics.data.utils import img2label_paths

    images_dir, labels_dir = out_dir / "images", out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    sources = [Path(p) for p in image_list.read_text(encoding="utf-8").split() if p]
    written = []
    for src, label in zip(sources, img2label_paths([str(p) for p in sources])):
        dest = images_dir / f"{src.stem}.png"
        written.append(dest)
        if dest.exists():
            continue
        rgb = bc.decode_jpeg_rgb(bc.to_camera_jpeg(cv2.imread(str(src))))
        h, w = rgb.shape[:2]
        left, top, cw, ch = bc.letterbox_geometry(w, h, imgsz)
        cv2.imwrite(str(dest), cv2.cvtColor(bc.board_letterbox(rgb, imgsz), cv2.COLOR_RGB2BGR))
        rows = []
        if Path(label).exists():
            for line in Path(label).read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, cx, cy, bw, bh = parts[0], *map(float, parts[1:])
                rows.append(f"{c} {(left + cx * cw) / imgsz:.6f} {(top + cy * ch) / imgsz:.6f} "
                            f"{bw * cw / imgsz:.6f} {bh * ch / imgsz:.6f}")
        (labels_dir / f"{src.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""),
                                                   encoding="utf-8")
    listing = out_dir / "images.txt"
    listing.write_text("\n".join(p.resolve().as_posix() for p in written) + "\n", encoding="utf-8")
    logger.info("Camera view of %s: %d images in %s", image_list.name, len(written), out_dir)
    return listing


def calibration_images(fold: Fold, n: int | None = 256, seed: int = 0) -> list[Path]:
    """Deterministic subset of the TRAINING split, used for calibration.

    Calibrating with validation images would tune the quantizer on the very
    data it is later scored against. ``n=None`` takes the whole split.
    """
    paths = [Path(p) for p in fold.train_list.read_text(encoding="utf-8").splitlines() if p.strip()]
    random.Random(seed).shuffle(paths)
    return paths[:n]


# ===========================================================================
# Hardware cost model
# ===========================================================================
# MEASURED on this XIAO ESP32-S3 Sense with ESP-DL as the Arduino esp32 core
# 3.3.12 ships it (ESP-DL 3.3.11, built -Os), not taken from Espressif's tables:
# those use an IDF build with -O2 and 64 KB of data cache, and run 1.3-1.4x
# faster than this board (ESPDet-Pico 224 px: 120 ms in their table, 156 ms
# here).
#
# The TFLite Micro model this file used to carry (an "arena" that had to fit a
# ~225 KB block of internal SRAM or fall to PSRAM at a third of the speed) does
# not apply: ESP-DL plans its own memory, and with max_internal_size = 0 -- the
# value Espressif's examples use, and the only one that worked here -- the
# feature maps live in PSRAM. Its git history keeps the TFLM measurements.
#
# What the board measured (2026-11-11), Model::run() on both cores:
#
#   model                     px    MMAC    run()    MMAC/s
#   ESPDet-Pico (ship, 1 ep) 192    63.7    121 ms    ~530
#   ESPDet-Pico (cat, Esp.)  224    86.7    156 ms    ~556
#   ESPDet-Pico (cat, Esp.)  416   ~299     526 ms    ~569
#   YOLO26n int8 (2026-11-12) 192  260.1   1191 ms    ~218
#   YOLO26n INT8/INT16 + LUT  192  260.1   1396 ms    ~186
#
# The throughput belongs to each operator mix: ESPDet-Pico's depthwise-separable
# convolutions with ReLU run ~2.5x faster per MAC than YOLO26n (SiLU, attention,
# and in the mixed export 48 INT16 layers), so the estimate keeps one rate per
# architecture (ESPDL_MMAC_PER_S).
#
# The goal is not "as fast as possible" but the camera's pace: the OV2640
# takes ~70 ms per frame whatever the format, and with fb_count=2 its capture
# overlaps the inference. What the board does per frame on top of run():
# decoding the QVGA JPEG and preprocessing it (~26.5 ms, ESP-DL's
# sw_decode_jpeg + ImagePreprocessor) and postprocessing (~1.5 ms with a trained
# model; ESPDetPostProcessor + NMS).

# --- Flash: where the file lives -----------------------------------------
# 8_257_536 B is what the Arduino IDE reports as the maximum for this setup
# ("El maximo es 8257536 bytes", upload of 2026-09-30). It depends on the board
# and partition scheme SELECTED IN THE IDE, so it is not a property of the chip.
# If a build ever reports a smaller maximum, put THAT number here rather than
# inferring one.
FLASH_APP_BYTES = 8_257_536      # reported by the IDE for the selected scheme
FLASH_CODE_RESERVE = 1_188_985   # measured from a real build
FLASH_FOR_MODEL = FLASH_APP_BYTES - FLASH_CODE_RESERVE     # ~6.7 MB

# --- Time ------------------------------------------------------------------
ESPDL_MMAC_PER_S = {                 # both cores, measured (table above); (slow, fast)
    "espdet": (500.0, 570.0),
    "yolo26": (186.0, 218.0),        # mixed INT8/INT16 export .. pure int8 export
}
PREPROCESS_MS = 26.5                # QVGA JPEG decode + letterbox + quantize, measured
POSTPROCESS_MS = 1.5                # ESPDetPostProcessor + NMS, measured
CAMERA_FLOOR_MS = 70.0              # the OV2640 never goes below this, in any format


@dataclass(frozen=True)
class ModelCost:
    """Parameters and MMAC of a model at one input size, with the board estimates."""
    params: int
    mmac: float
    imgsz: int
    arch: str = "espdet"              # key of ESPDL_MMAC_PER_S

    @property
    def int8_mb(self) -> float:
        """Size of the weights at int8, in MB."""
        return self.params / 1024 / 1024      # one byte per weight

    def run_ms(self) -> tuple[float, float]:
        """Estimated Model::run() on the board, in ms. Fastest first."""
        lo, hi = ESPDL_MMAC_PER_S.get(self.arch, ESPDL_MMAC_PER_S["espdet"])
        return (self.mmac / hi * 1000, self.mmac / lo * 1000)

    def frame_ms(self) -> tuple[float, float]:
        """Preprocess + run + postprocess: what one frame costs the CPU."""
        fast, slow = self.run_ms()
        extra = PREPROCESS_MS + POSTPROCESS_MS
        return (fast + extra, slow + extra)

    def fits_flash(self) -> bool:
        """Whether the int8 weights fit the flash left for the model."""
        return self.params <= FLASH_FOR_MODEL

    def verdict(self) -> str:
        """Against the sensor floor, which is the real target."""
        if not self.fits_flash():
            return "does-not-fit"
        fast, slow = self.frame_ms()
        if slow <= CAMERA_FLOOR_MS:
            return "ok"                      # hidden behind the camera
        if fast <= CAMERA_FLOOR_MS:
            return "borderline"
        return f"{slow / CAMERA_FLOOR_MS:.1f}x-the-camera"


def measure(model, imgsz: int) -> ModelCost:
    """The ModelCost of an Ultralytics model (or its nn.Module) at `imgsz`."""
    from ultralytics.utils.torch_utils import get_flops
    net = model.model if hasattr(model, "model") else model
    gflops = get_flops(net, imgsz=imgsz)     # counts multiply and accumulate separately
    return ModelCost(params=sum(p.numel() for p in net.parameters()),
                     mmac=gflops / 2 * 1000, imgsz=imgsz, arch=_head_kind(net.model[-1]))


def budget_report(cost: ModelCost) -> str:
    """Printable flash and time budget of `cost` on the XIAO ESP32-S3."""
    fast, slow = cost.run_ms()
    f_fast, f_slow = cost.frame_ms()
    lo, hi = ESPDL_MMAC_PER_S.get(cost.arch, ESPDL_MMAC_PER_S["espdet"])
    return "\n".join([
        "XIAO ESP32-S3 Sense, ESP-DL (measured budgets)",
        f"  input          {cost.imgsz}x{cost.imgsz}",
        f"  parameters     {cost.params:,}",
        f"  compute        {cost.mmac:,.1f} MMAC/frame",
        "",
        "  FLASH (the file)",
        f"    int8 weights {cost.int8_mb:.2f} MB of "
        f"{FLASH_FOR_MODEL / 1024 / 1024:.2f} MB usable "
        f"({100 * cost.params / FLASH_FOR_MODEL:.0f}%)",
        "",
        f"  TIME (ESP-DL on both cores, {lo:.0f}-{hi:.0f} MMAC/s measured on {cost.arch})",
        f"    run()        {fast:,.0f}-{slow:,.0f} ms",
        f"    + pre/post   {PREPROCESS_MS + POSTPROCESS_MS:.0f} ms  ->  "
        f"{f_fast:,.0f}-{f_slow:,.0f} ms per frame, "
        f"{1000 / f_slow:.1f}-{1000 / f_fast:.1f} FPS",
        f"    camera floor {CAMERA_FLOOR_MS:.0f} ms   [{cost.verdict()}]",
        "  RAM is not estimated: ESP-DL reports it at boot (get_memory_info()).",
    ])


# ===========================================================================
# Structured pruning
# ===========================================================================

def _flatten_outputs(out):
    """Flatten the YOLO26 output down to tensors carrying an autograd graph.

    The head returns nested dicts and tuples; torch_pruning needs the tensors
    connected to the graph in order to discover the dependencies between layers.
    """
    import torch
    tensors = []

    def walk(o):
        """Collect the graph-connected tensors of `o`, recursively."""
        if torch.is_tensor(o):
            if o.grad_fn is not None:
                tensors.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)

    walk(out)
    return tensors


#: Blocks torch-pruning 1.6.1 cannot trace. On YOLO26n's C2PSA the dependency
#: search never returns (measured: > 50 min, and again > 3 min on 2026-11-02),
#: so a run that hits one stops here instead of sitting until the SLURM limit.
def _attention_modules(net) -> list:
    """Every attention module of the model (YOLO26n: one in C2PSA, layer 10,
    and one in the PSABlock of the C3k2 at layer 22)."""
    from ultralytics.nn.modules.block import Attention
    return [m for m in net.modules() if isinstance(m, Attention)]


def make_pruner(model, ratio: float, imgsz: int, importance: str = "group_norm",
                steps: int = 1, round_to: int | None = None):
    """torch-pruning's MetaPruner over `model`, reaching `ratio` in `steps` steps.

    `ratio` is a fraction of CHANNELS, not of compute: removing half the
    channels of every layer cuts the MACs roughly 4x, because it shrinks both
    dimensions of each convolution.

    Iterative pruning is the library's own `iterative_steps`: its linear
    scheduler sets step k's target to k/steps * ratio of each layer's ORIGINAL
    channels, which it records against these very module objects. So the
    model has to stay the same object across steps: prune_step() prunes it and
    the caller fine-tunes in between, copying the weights back into it.

    What it takes for the library to see the whole model:

      - The head is traced for real, in eval mode with end2end off: that runs
        both of its branches without the TopK of the NMS-free decode and
        without the detach() the training forward puts on the one-to-one
        branch. Bypassing the head (as this function used to) hides that it
        consumes the neck's outputs, and those got pruned under it.
      - Its convolutions are `ignored_layers`: their outputs are fixed by the
        task. Their inputs still follow whatever feeds them.
      - Every Attention module is `ignored_layers`, the rule of
        heyongxin233/YOLO-Pruning-RKNN (ultralytics/engine/trainer.py,
        _setup_train: `isinstance(m, (Detect, Attention))`), a Torch-Pruning
        fork that prunes YOLOv5 to YOLO12. Inside it the qkv convolution is
        cut into q, k and v by view() and split(), and v feeds a depthwise
        convolution: with any attention left as a pruning root, torch-pruning
        1.6.1 composes index mappings through those reshapes without end
        (measured on YOLO26n with only C2PSA's ignored: get_all_groups() past
        4 GB of RAM and growing; Torch-Pruning issue #454 reports the same
        hang on YOLO11, open and unanswered). With both attentions ignored the
        graph builds in about 1 s.
      - In C2f-style blocks (C3k2, ESPDet-Pico's DSC3k2) the convolution
        whose output is split by chunk() is in `ignored_layers` too:
        torch-pruning 1.6.1 maps channel indices across that split wrongly
        (measured on ESPDet-Pico: IndexError, index 192 out of bounds for
        size 128). The rest of each block still prunes. Not protecting cv1 fails on YOLO26n
        too (IndexError, index 384 out of bounds for size 256). Torch-Pruning's
        own YOLOv8 example works around the same split by rewriting C2f into
        two convolutions (C2f_v2); ignoring cv1 keeps the trained model as is.

    `round_to` makes every pruned layer keep a multiple of that many channels
    (the library's own option): ESP-DL's int8 kernels on the S3 take their
    fast path only when input and output channels are multiples of 16, the
    SIMD lane count (`c_align` in esp-dl's dl_base_conv_select.hpp).
    """
    import torch
    import torch_pruning as tp
    from ultralytics.nn.modules import C2f, Detect

    net = model.model if hasattr(model, "model") else model

    # Without this torch_pruning prunes ZERO layers and does not say so:
    # best.pt comes from strip_optimizer with requires_grad=False, and then the
    # forward pass builds no autograd graph to deduce the dependencies from.
    for p in net.parameters():
        p.requires_grad_(True)

    strategies = {
        "group_norm": lambda: tp.importance.GroupMagnitudeImportance(p=2),
        "magnitude": lambda: tp.importance.MagnitudeImportance(p=2),
        "random": lambda: tp.importance.RandomImportance(),
    }
    if importance not in strategies:
        raise SystemExit(f"Unknown importance {importance!r}; use {sorted(strategies)}")

    heads = [m for m in net.modules() if isinstance(m, Detect)]
    ignored = [m for d in heads for m in d.modules() if isinstance(m, torch.nn.Conv2d)]
    logger.info("Protecting %d convolutions of the detection head", len(ignored))
    split = [b.cv1 for b in net.modules() if isinstance(b, C2f)]
    if split:
        ignored += split
        logger.info("Protecting the chunk() input of %d C2f-style blocks", len(split))
    attention = _attention_modules(net)
    if attention:
        ignored += attention
        logger.info("Protecting %d attention modules", len(attention))

    t0 = time.perf_counter()
    with _traceable_head(net):
        pruner = tp.pruner.MetaPruner(
            net, example_inputs=torch.randn(1, 3, imgsz, imgsz),
            importance=strategies[importance](), pruning_ratio=ratio,
            iterative_steps=steps, round_to=round_to,
            ignored_layers=ignored, output_transform=_flatten_outputs,
            global_pruning=False,
        )
    logger.info("Dependency graph built in %.1fs (%d pruning step%s)",
                time.perf_counter() - t0, steps, "" if steps == 1 else "s")
    return pruner


class _traceable_head:
    """Eval mode with end2end off; end2end is restored on exit, the mode is not
    (see make_pruner)."""

    def __init__(self, net):
        """Remember `net` and its Detect heads."""
        from ultralytics.nn.modules import Detect
        self.net = net
        self.heads = [m for m in net.modules() if isinstance(m, Detect)]

    def __enter__(self):
        """Switch to eval mode and turn end2end off, saving each head's value."""
        self.end2end = [h.end2end for h in self.heads]
        self.net.eval()
        for h in self.heads:
            h.end2end = False

    def __exit__(self, *exc):
        """Restore each head's end2end (the train/eval mode is not restored)."""
        for h, e in zip(self.heads, self.end2end):
            h.end2end = e
        return False


def prune_step(model, pruner, imgsz: int) -> None:
    """One step of `pruner` on `model`, checked: it has to remove something and still run."""
    import torch

    net = model.model if hasattr(model, "model") else model
    before = sum(p.numel() for p in net.parameters())
    with _traceable_head(net):
        pruner.step()
    after = sum(p.numel() for p in net.parameters())

    if after == before:
        raise SystemExit(
            "Pruning removed no parameter at all. That usually means the "
            "dependency graph came out empty: check that the parameters have "
            "requires_grad and that the output keeps its grad_fn."
        )
    # The pruned model has to run both ways before anything trains or exports it.
    with torch.no_grad():
        net(torch.zeros(1, 3, imgsz, imgsz))
    logger.info("Pruning step %d/%d: %s -> %s parameters (%.1f%% fewer)",
                pruner.current_step, pruner.iterative_steps, f"{before:,}", f"{after:,}",
                100 * (1 - after / before))


# ===========================================================================
# Calibration images, as validation preprocesses them
# ===========================================================================

def preprocess_image(path: Path, imgsz: int) -> np.ndarray:
    """Letterbox to NCHW float32, with the same code validation uses.

    A mismatch here silently biases every activation range the quantizer
    picks.
    """
    import cv2
    from ultralytics.data.augment import LetterBox

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read {path}")
    img = LetterBox((imgsz, imgsz), auto=False)(image=img)
    img = img[..., ::-1].transpose(2, 0, 1)          # BGR->RGB, HWC->CHW
    return np.ascontiguousarray(img, dtype=np.float32)[None] / 255.0


# ===========================================================================
# Training stages: distillation, recovery after pruning, QAT
# ===========================================================================
# Distillation and the recovery after pruning are Ultralytics' own
# model.train(): distillation is its `distill_model=` (teacher features + a
# projector, DistillationModel). The only addition is KeepModelTrainer,
# through the `trainer=` hook train() offers for this. QAT is esp-ppq's, on the
# quantized graph: see qat_espdl() in the ESP-DL section.

def keep_model_trainer():
    """A DetectionTrainer that trains the model it is handed as it is.

    The stock trainer rebuilds the network from its YAML and copies the weights
    that still fit: for a pruned model that silently undoes the pruning
    (measured: 262,808 parameters in, 411,782 trained). Ultralytics passes the
    loaded model to get_model() as `weights`; returning it keeps the pruned
    architecture through its fine-tune, distilled or not.
    """
    from ultralytics.models.yolo.detect import DetectionTrainer

    class KeepModelTrainer(DetectionTrainer):
        """DetectionTrainer whose get_model() returns the loaded model untouched."""

        def get_model(self, cfg=None, weights=None, verbose=True):
            """The loaded model as it is, or a new one from `cfg` when none was loaded."""
            if weights is None:
                return super().get_model(cfg, weights, verbose)
            return self.set_model_names_for_load(weights)

    return KeepModelTrainer


#: Training arguments a stage inherits from the teacher's own checkpoint, so a
#: student or a fine-tune trains with the recipe the teacher was trained with
#: (augmentation and optimiser), not with Ultralytics' defaults.
RECIPE_KEYS = ("optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
               "cos_lr", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale",
               "shear", "perspective", "flipud", "fliplr", "bgr", "mosaic", "mixup",
               "cutmix", "copy_paste", "erasing", "close_mosaic", "auto_augment")


def teacher_recipe(weights: Path) -> dict:
    """The RECIPE_KEYS of the run that produced `weights`, as it recorded them."""
    import torch
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    train_args = ckpt.get("train_args") or {}
    recipe = {k: train_args[k] for k in RECIPE_KEYS if k in train_args}
    if not recipe:
        logger.warning("%s records no train_args: the stages train with Ultralytics' "
                       "defaults", weights.name)
    return recipe


def train_stage(source: Path | str, name: str, data_yaml: Path, work_dir: Path, args,
                epochs: int, recipe: dict, teacher: Path | None = None,
                final: bool = False) -> Path:
    """One Ultralytics training run; returns the checkpoint it chose.

    `source` is a YAML (a student from scratch) or a .pt (a model to fine-tune,
    kept as it is). With `teacher` it distils from it. With `final` (a final
    model, no validation split) nothing is chosen by validation: val=False and
    the last epoch is kept, as train_final.py stops at a fixed epoch.
    """
    from ultralytics import YOLO

    source = Path(source)
    model = YOLO(str(source))
    kind = _head_kind(model.model.model[-1])
    kwargs = {**recipe,
              "data": str(data_yaml.resolve()), "epochs": epochs,
              "imgsz": args.imgsz, "batch": args.batch, "workers": args.workers,
              "device": args.device, "project": str(work_dir), "name": name,
              "exist_ok": True, "plots": False, "verbose": False,
              # The head each epoch is validated with, and so the one best.pt
              # is chosen by: the one the board runs. YOLO26's NMS-free
              # one-to-one branch (nms=False, as train_YOLO.py trained the
              # teacher), ESPDet's only head plus NMS (None). Pinned because
              # Ultralytics' default has changed once already.
              "nms": False if kind == "yolo26" else None}
    if teacher is not None:
        kwargs["distill_model"] = str(teacher)
        if args.dis is not None:
            kwargs["dis"] = args.dis
    if final:
        kwargs["val"] = False
    logger.info("Training stage '%s': %d epochs from %s%s", name, epochs, source.name,
                f", distilling from {teacher.name}" if teacher else "")
    model.train(trainer=keep_model_trainer() if source.suffix == ".pt" else None, **kwargs)

    best, last = Path(model.trainer.best), Path(model.trainer.last)
    if final:
        return last
    return best if best.exists() else last


#: The QAT fine-tune when no --qat-* flag says otherwise: SGD with lr 1e-6,
#: what Espressif's own YOLO QAT uses (esp-dl quantize_yolo11n/trainer.py:
#: torch.optim.SGD(..., lr=1e-6, momentum=0.937, weight_decay=5e-4)).
#: Krishnamoorthi (2018, sec. 3.2.3) fine-tunes ImageNet classifiers at 1e-5,
#: but on YOLO26n that step made QAT diverge.
QAT_DEFAULTS = {"qat_optimizer": "SGD", "qat_lr0": 1e-6}

#: QAT epochs of a fold when --qat-epochs is not given: the most it may run;
#: the epoch kept is chosen on its validation split. A final model runs the
#: median of those kept epochs instead (qat_epochs_from_folds).
QAT_FOLD_EPOCHS = 10


# ===========================================================================
# Evaluation
# ===========================================================================

def evaluate(model_path: Path, data_yaml: Path, imgsz: int, device: str = "cpu",
             batch: int = 8, workers: int = 0) -> dict:
    """Score a checkpoint with Ultralytics' own val().

    The .espdl is scored by evaluate_espdl(), which runs esp-ppq's simulation
    of it through this same val().
    """
    from ultralytics import YOLO
    m = YOLO(str(model_path), task="detect")
    # The head the board runs: YOLO26's one-to-one branch without NMS, as the
    # .espdl exports it; ESPDet's head with NMS.
    kind = _head_kind(m.model.model[-1])
    metrics = m.val(data=str(data_yaml.resolve()), imgsz=imgsz, batch=batch,
                    workers=workers, rect=False, plots=False, save_json=False,
                    verbose=False, device=device, nms=False if kind == "yolo26" else None)
    return {"mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4)}


# ===========================================================================
# Resolution sweep
# ===========================================================================
# Evaluates already-trained weights at several resolutions WITHOUT retraining.
# For a model trained at 640 px it gives the real project ceiling at 640, and
# at low resolutions a pessimistic FLOOR: the model never saw a 160 input,
# so what is measured there is domain mismatch. A student trained at that
# resolution beats those numbers.

SWEEP_FIELDS = ["folder_id", "fold", "imgsz", "n_images",
                "mAP50", "mAP50-95", "precision", "recall", "mmac", "seconds"]
DEFAULT_LADDER = [640, 320, 192, 160, 128, 96]


def _sweep_done(csv_path: Path) -> set[tuple[str, str, str]]:
    """Combinations already measured, so the sweep can be stopped and resumed."""
    if not csv_path.exists():
        return set()
    import csv as csv_mod
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return {(r["folder_id"], r["fold"], r["imgsz"])
                for r in csv_mod.DictReader(fh) if r.get("mAP50")}


def _sweep_append(csv_path: Path, row: dict) -> None:
    """Append one measurement to the sweep CSV, writing the header if it is new."""
    import csv as csv_mod
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv_mod.DictWriter(fh, fieldnames=SWEEP_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def sweep_summary(csv_path: Path) -> None:
    """Print the sweep CSV's mean metrics per resolution, against the largest one."""
    import csv as csv_mod
    if not csv_path.exists():
        return
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv_mod.DictReader(fh))
    if not rows:
        return

    by_size: dict[int, list[dict]] = {}
    for r in rows:
        by_size.setdefault(int(r["imgsz"]), []).append(r)

    def mean(items, key):
        """Mean of `key` over the rows that have it (nan if none)."""
        vals =[float(i[key]) for i in items if i.get(key)]
        return sum(vals) / len(vals) if vals else float("nan")

    ladder = sorted(by_size, reverse=True)
    base = mean(by_size[ladder[0]], "mAP50")

    print()
    print(f"{'imgsz':>6}{'folds':>7}{'MMAC':>10}{'mAP50':>9}{'mAP50-95':>10}{'% base':>9}")
    print("-" * 51)
    for size in ladder:
        m50 = mean(by_size[size], "mAP50")
        print(f"{size:>6}{len(by_size[size]):>7}{mean(by_size[size], 'mmac'):>10.1f}"
              f"{m50:>9.4f}{mean(by_size[size], 'mAP50-95'):>10.4f}"
              f"{100 * m50 / base:>8.1f}%")


def run_sweep(args) -> int:
    """Measure every fold (or the --folds) of every run, on its validation
    split, at all the resolutions in the ladder."""
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    ladder = args.sweep or DEFAULT_LADDER      # --sweep with no values -> ladder
    done = set() if args.force else _sweep_done(args.sweep_csv)
    if done:
        logger.info("%d combinations are already in %s; they are skipped.",
                    len(done), args.sweep_csv.name)

    work_dir = args.sweep_csv.parent / ".cache" / "sweep"
    work_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for folder_id in args.folder_id:
        run_dir = ms.run_dir(folder_id, MODELS_DIR)
        if not run_dir.is_dir():
            logger.error("Run %s does not exist", run_dir)
            return 1

        indices = args.folds or fold_indices(folder_id)

        for index in indices:
            try:
                fold = load_fold(folder_id, index, images_dir=args.images_dir,
                                 use_cache=not args.no_cache)
            except SystemExit as exc:
                logger.warning("Skipping %s fold %d: %s", folder_id, index, exc)
                continue

            data_yaml = write_data_yaml(work_dir / f"{fold.name}.yaml",
                                        fold.val_list, fold.val_list)
            for imgsz in ladder:
                if (folder_id, str(index), str(imgsz)) in done:
                    continue
                logger.info("%s fold %d @ %d px (%d images)...",
                            folder_id, index, imgsz, fold.n_val)
                start = time.perf_counter()
                metrics = evaluate(fold.weights, data_yaml, imgsz, args.device,
                                   args.batch, args.workers)
                mmac = get_flops(YOLO(str(fold.weights)).model, imgsz=imgsz) / 2 * 1000
                _sweep_append(args.sweep_csv, {
                    "folder_id": folder_id, "fold": index, "imgsz": imgsz,
                    "n_images": fold.n_val, **metrics, "mmac": round(mmac, 1),
                    "seconds": round(time.perf_counter() - start, 1),
                })
                written += 1
                logger.info("  mAP50=%.4f  mAP50-95=%.4f  %.1f MMAC",
                            metrics["mAP50"], metrics["mAP50-95"], mmac)

    logger.info("%d new evaluations in %s", written, args.sweep_csv)
    sweep_summary(args.sweep_csv)
    print()
    print("At 640 px the number is the real project ceiling. At low resolutions")
    print("it is a floor: the model trained at 640 never saw that input.")
    return 0


# ===========================================================================
# ESP-DL int8 export (esp-ppq)
# ===========================================================================
# The ESP-DL route: Espressif's own toolchain end to end. Two heads reach it,
# and each follows what Espressif documents for it:
#
#   * YOLO26 (the trained model, pruned or not): esp-dl's quantize_yolo26
#     tutorial and models/yolo26 (both read in full, 2026-11-12). The head
#     exports its NMS-free ONE-TO-ONE branch as six maps named as yolo26.cpp
#     reads them (one2one_p3_box, one2one_p3_cls, ..., p5); the attention is
#     traced with Espressif's ESP_Attention forward (view(-1, ...)), the same
#     math as Ultralytics' but without the batch size frozen into the graph.
#     That is the branch the teacher was trained and selected with (nms=False
#     in train_YOLO.py) and the one Ultralytics makes default (YOLO26 paper,
#     arXiv 2606.03748, sec. 3.2.1). Precision "mixed" (default): INT16 for
#     the neck exits (model.16/19/22 cv2) and the whole one2one head, Conv and
#     its Swish, the rest int8 -- Espressif's int16_layers list, chosen in
#     esp-dl PR #286 with esp-ppq's layer-wise error analysis; percentile
#     activation calibration, as their notebooks set it. The INT16 Swish
#     become LUT ops (esp-ppq's EspdlLUTFusionPass), and the INT16 layers use
#     esp-ppq's high-precision INT16 simulation (get_target_platform(...,
#     "w16a16", debug=True)): measured on the board, only that combination
#     makes Model::test() pass. Precision "int8": every layer int8, the
#     ablation that measures what INT16 buys.
#   * ESPDet (the distillation student): esp-detection's deploy/quantize.py,
#     int8 with layerwise equalization (CLE), its one head (box0 .. score2)
#     decoded on the board by ESP-DL's ESPDetPostProcessor with NMS. Its
#     activations are calibrated at the 99.99th percentile, not with
#     deploy/quantize.py's KL (ESPDL_DEFAULT_CALIB says why).
#
# Common to both: ONNX through Ultralytics' torch2onnx (TorchScript exporter,
# dynamo off; esp-detection's own exporter breaks on Ultralytics 8.4 and torch
# 2.13), esp-ppq's espdl_quantize_onnx for the ESP32-S3 (symmetric, per-tensor,
# power-of-two scales), activations calibrated by --espdl-calib (99.99th
# percentile by default), calibration images letterboxed as validation does, and
# the quantized graph scored with Ultralytics' own val() over esp-ppq's
# simulation of ESP-DL's integer arithmetic.

#: The six maps each head exports, in board order (box, score per level).
ESPDL_HEAD_OUTPUTS = {
    "espdet": ["box0", "score0", "box1", "score1", "box2", "score2"],
    "yolo26": ["one2one_p3_box", "one2one_p3_cls", "one2one_p4_box", "one2one_p4_cls",
               "one2one_p5_box", "one2one_p5_cls"],
}
#: The ESPDet head's outputs. No other file imports it any more: they read
#: ESPDL_HEAD_OUTPUTS.
ESPDL_OUTPUTS = ESPDL_HEAD_OUTPUTS["espdet"]
ESPDL_TARGET = "esp32s3"
ESPDL_PRECISIONS = ("mixed", "int8")

#: esp-ppq's activation calibration algorithms (its observers). The weights
#: are calibrated by EspdlQuantizer's own observer whatever this says.
ESPDL_CALIB_ALGORITHMS = ("percentile", "kl", "minmax", "mse")
#: Every export calibrates its activations at the 99.99th percentile
#: (esp-ppq's OBSERVER_PERCENTILE), the YOLO26 route's setting from Espressif's
#: notebooks, now for the ESPDet student and the int8 ablation too. Until
#: 2026-11-23 those two used KL divergence, ESP-DL's default (espdl_setting),
#: and KL could collapse a model:
#: the grey letterbox padding gives one constant value per channel, those
#: values spike the 4096-bin histogram, and a spike on the last bin of KL's
#: first candidate (128 bins) made it choose int8 limits of 0.496 for
#: activations reaching ~12. Neither
#: is better in general: Wu et al. 2020 (arXiv:2004.09602, sec. 4.2, Table 5)
#: find "no single calibration is best for all networks", the best being
#: "entropy, 99.99%, or 99.999% percentile"; KL is the one with a failure
#: mode every letterboxed input of this deployment triggers. One setting for
#: every model, not the best per model: choosing it by each model's holdout
#: mAP would make the holdout a selection set.
ESPDL_DEFAULT_CALIB = "percentile"
#: What compression.json records for a run written before --espdl-calib
#: existed (its settings lack "activation_calibration"): the mixed YOLO26
#: export already used the percentile, every int8 export KL.
_LEGACY_CALIB = {"mixed INT8/INT16": "percentile", "int8": "kl"}

#: Deployable means the board can run it: esp-ppq wrote the .espdl and it fits
#: the flash left for the model (FLASH_FOR_MODEL). Quality is not part of it.
#: Until 2026-11-20 a correlation floor (0.75, worst raw map against the float
#: model) also decided it, and it was wrong both ways: the raw maps are mostly
#: background class logits (down to -213), and the float side depends on the
#: Ultralytics version. The correlation is
#: still logged (verify_espdl) as a diagnostic.
#:
#: What the .espdl loses is reported instead (quantization_quality): its mAP
#: against the float weights it was quantized from, on the same images. A
#: broken export shows there as a collapse,
#: and on the board Model::test() checks it computes what esp-ppq simulated.
#: No threshold decides: the published ones are benchmark rules for their own
#: models (MLPerf Inference, Reddi et al. 2020, ISCA: 99% of FP32, sec. III-B;
#: MLPerf Tiny, Banbury et al. 2021: absolute targets just below each
#: reference, sec. 4), not a deployability test for this task.
#: MLPerf Inference's target, carried in the report as a REFERENCE only: at
#: least 99% of the FP32 model's mAP (sec. III-B; Table I, the SSD detectors).
MLPERF_QUALITY_TARGET = 0.99

#: INT16 Swish -> LUT sub-sampling step, as Espressif's YOLO26 notebooks use it.
ESPDL_LUT_STEP = 32


def _espdl_device(device: str) -> str:
    """esp-ppq takes 'cpu' or 'cuda'; this script's --device also takes '0'."""
    return "cpu" if str(device).lower() == "cpu" else "cuda"


def _head_kind(head) -> str:
    """'yolo26' for a head with a one-to-one branch, 'espdet' otherwise."""
    return "yolo26" if getattr(head, "one2one_cv2", None) is not None else "espdet"


def _espdet_maps(self, x):
    """ESPDet's head, level by level: (box0, score0, ..., box2, score2).

    The forward of esp-detection's ESPDetect.export_onnx_forward.
    """
    outs = []
    for i in range(self.nl):
        outs += [self.cv2[i](x[i]), self.cv3[i](x[i])]
    return tuple(outs)


def _one2one_maps(self, x):
    """YOLO26's one-to-one branch, box and class maps kept apart per level:
    what esp-dl's models/yolo26/yolo26.cpp reads."""
    outs = []
    for i in range(self.nl):
        outs += [self.one2one_cv2[i](x[i]), self.one2one_cv3[i](x[i])]
    return tuple(outs)


def _esp_attention_forward(self, x):
    """Espressif's ESP_Attention.forward (esp-dl quantize_yolo26/scripts/export.py),
    verbatim: Ultralytics' Attention with view(-1, ...) instead of view(B, ...),
    so the batch size is not frozen into the traced graph."""
    B, C, H, W = x.shape
    N = H * W
    qkv = self.qkv(x)
    q, k, v = qkv.view(
        -1, self.num_heads, self.key_dim * 2 + self.head_dim, N
    ).split([self.key_dim, self.key_dim, self.head_dim], dim=2)
    attn = (q.transpose(-2, -1) @ k) * self.scale
    attn = attn.softmax(dim=-1)
    x = (v @ attn.transpose(-2, -1)).view(-1, C, H, W) + self.pe(
        v.reshape(-1, C, H, W)
    )
    x = self.proj(x)
    return x


def _espdl_net(weights: Path):
    """The model at `weights`, fused, in eval mode, its head returning the six
    maps of its ESP-DL export. Returns (net, kind)."""
    import types

    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules import Attention, Detect

    espdet.register()      # an ESPDet checkpoint pickles esp-detection's modules
    model = YOLO(str(weights))
    net = model.model.float().eval()
    head = net.model[-1]
    if not isinstance(head, Detect) or head.reg_max != 1 or head.nl != 3:
        raise SystemExit(
            f"The ESP-DL route needs a three-level detection head without DFL (reg_max 1, "
            f"as YOLO26 and ESPDet have); {Path(weights).name} ends in "
            f"{type(head).__name__} (reg_max {getattr(head, 'reg_max', '?')}).")
    kind = _head_kind(head)
    # fuse() drops the branch the head is not using: end2end on keeps YOLO26's
    # one-to-one branch; ESPDet has only one.
    net.end2end = kind == "yolo26"
    net = net.fuse(verbose=False)
    head = net.model[-1]
    for m in net.modules():
        if isinstance(m, Attention):
            m.forward = types.MethodType(_esp_attention_forward, m)
    head.forward = types.MethodType(_one2one_maps if kind == "yolo26" else _espdet_maps, head)
    with torch.no_grad():
        net(torch.zeros(1, 3, 32, 32))     # builds whatever the head builds lazily
    return net, kind


class _CalibrationImages:
    """Calibration images as validation preprocesses them (letterbox, RGB, 0..1)."""

    def __init__(self, paths: list[Path], imgsz: int):
        """The image paths and the side they are letterboxed to."""
        self.paths, self.imgsz = paths, imgsz

    def __len__(self):
        """Number of calibration images."""
        return len(self.paths)

    def __getitem__(self, i):
        """Image i as a CHW float tensor."""
        import torch
        return torch.from_numpy(preprocess_image(self.paths[i], self.imgsz)[0])


def _yolo26_int16_layers(node_names: list[str]) -> list[str]:
    """Espressif's int16_layers rule for YOLO26n (quantize_yolo26 notebooks, cell 7):
    the neck exits model.16/19/22 cv2 and the whole one2one head, each Conv
    with the Swish esp-ppq fuses after it ("<conv>/Swish")."""
    picked = []
    for n in node_names:
        if (n.startswith(("/model.16/cv2/conv/Conv", "/model.19/cv2/conv/Conv",
                          "/model.22/cv2/conv/Conv"))
                or n.startswith(("/model.23/one2one_cv2", "/model.23/one2one_cv3"))):
            picked.append(n)
            if n.endswith("/conv/Conv"):
                picked.append(n + "/Swish")
    return picked


def export_espdl(weights: Path, dest: Path, calib_paths: list[Path], imgsz: int,
                 device: str = "cpu", precision: str = "mixed", error_report: bool = False,
                 calib_algorithm: str = ESPDL_DEFAULT_CALIB):
    """ONNX -> post-training quantized esp-ppq graph for the ESP32-S3.

    `calib_algorithm` is esp-ppq's activation calibration (ESPDL_CALIB_ALGORITHMS),
    the same for both heads. Returns (graph, kind, info). Nothing is written
    but the ONNX: the graph still has to go through QAT if the recipe asks
    for it, and then finish_espdl() fuses the LUTs and writes the .espdl.
    """
    if calib_algorithm not in ESPDL_CALIB_ALGORITHMS:
        raise ValueError(f"calib_algorithm must be one of {ESPDL_CALIB_ALGORITHMS}, "
                         f"not {calib_algorithm!r}")
    import torch
    from esp_ppq.api import QuantizationSettingFactory, espdl_quantize_onnx, get_target_platform
    from torch.utils.data import DataLoader
    from ultralytics.utils.export.engine import torch2onnx

    dest.parent.mkdir(parents=True, exist_ok=True)
    net, kind = _espdl_net(weights)
    names = ESPDL_HEAD_OUTPUTS[kind]
    onnx_path = dest.with_suffix(".onnx")
    with torch.no_grad():
        torch2onnx(net, torch.zeros(1, 3, imgsz, imgsz), onnx_path, opset=13,
                   input_names=["images"], output_names=names)
    if kind == "yolo26":
        # Espressif exports YOLO26 with simplify=True (onnxsim).
        import onnx
        import onnxsim
        simplified, _ = onnxsim.simplify(onnx.load(str(onnx_path)))
        onnx.save(simplified, str(onnx_path))
    import onnx
    node_names = [n.name for n in onnx.load(str(onnx_path)).graph.node]
    logger.info("ONNX for esp-ppq: %s (%s head)", onnx_path.name, kind)

    setting = QuantizationSettingFactory.espdl_setting()
    override = {}
    if kind == "espdet" or precision == "int8":
        precision = "int8"
        # esp-detection's deploy/quantize.py settings: ESP-DL's defaults plus
        # layerwise equalization. At int8 those defaults calibrate the weights
        # by the 99.99th percentile of |w| (EspdlQuantizer's observer) and the
        # activations by KL divergence (espdl_setting's calib_algorithm 'kl'),
        # which calib_algorithm below replaces (ESPDL_DEFAULT_CALIB).
        setting.equalization = True
        setting.equalization_setting.iterations = 4
        setting.equalization_setting.value_threshold = 0.4
        setting.equalization_setting.opt_level = 2
        setting.equalization_setting.interested_layers = None
    else:
        int16 = get_target_platform(ESPDL_TARGET, "w16a16", debug=True)
        override = {n: int16 for n in _yolo26_int16_layers(node_names)}
    setting.quantize_activation_setting.calib_algorithm = calib_algorithm

    dev = _espdl_device(device)
    loader = DataLoader(_CalibrationImages(calib_paths, imgsz), batch_size=16, shuffle=False)
    logger.info("esp-ppq: %s quantization for %s on %d calibration images (%s), "
                "activations calibrated by %s%s...",
                precision, ESPDL_TARGET, len(calib_paths), dev, calib_algorithm,
                f", {len(override)} INT16 ops" if override else "")
    graph = espdl_quantize_onnx(
        onnx_import_file=str(onnx_path), espdl_export_file=str(dest),
        calib_dataloader=loader, calib_steps=len(loader),
        input_shape=[1, 3, imgsz, imgsz], target=ESPDL_TARGET, num_of_bits=8,
        collate_fn=lambda batch: batch.float().to(dev), setting=setting,
        dispatching_override=override or None, device=dev, error_report=error_report,
        verbose=0, skip_export=True)
    return graph, kind, {"head": kind, "precision": precision, "int16_ops": len(override),
                         "calib_algorithm": calib_algorithm}


def finish_espdl(graph, dest: Path, test_image: Path, imgsz: int, device: str = "cpu") -> int:
    """Fuse the INT16 Swish into LUT ops and write the .espdl (with one real
    test image inside, for Model::test() on the board) and its .native graph.

    The fusion runs here and not inside espdl_quantize_onnx because esp-ppq
    only appends it by itself to an all-16-bit model
    (EspdlQuantizer.build_quant_pipeline); it is a no-op on an int8 graph.
    Returns the number of LUT ops.
    """
    import torch
    import esp_ppq.lib as PFL
    from esp_ppq.api import get_target_platform
    from esp_ppq.api.espdl_interface import generate_test_value
    from esp_ppq.parser import NativeExporter
    from esp_ppq.quantization.optim import EspdlLUTFusionPass

    lut = EspdlLUTFusionPass(target_ops=["Swish"], lut_step=ESPDL_LUT_STEP)
    lut.optimize(graph=graph)
    x = torch.from_numpy(preprocess_image(test_image, imgsz)).to(_espdl_device(device))
    PFL.Exporter(platform=get_target_platform(ESPDL_TARGET, 8)).export(
        file_path=str(dest), graph=graph, export_config=True,
        values_for_test=generate_test_value(graph, _espdl_device(device), [x], None),
        int16_lut_step=ESPDL_LUT_STEP)
    NativeExporter().export(file_path=str(dest.with_suffix(".native")), graph=graph)
    logger.info("ESP-DL: %s (%.2f MB, %d LUT ops)", dest.name, dest.stat().st_size / 1e6,
                lut.lut_count)
    return lut.lut_count


def _espdl_executor(graph, device: str):
    """An esp-ppq TorchExecutor over `graph` (the simulation of ESP-DL)."""
    from esp_ppq.executor import TorchExecutor
    return TorchExecutor(graph=graph, device=_espdl_device(device))


def _espdl_preds(outs: list, nc: int) -> dict:
    """The six maps as the dict an Ultralytics Detect head produces."""
    import torch
    bs = outs[0].shape[0]
    return {"boxes": torch.cat([outs[2 * i].reshape(bs, 4, -1) for i in range(3)], -1),
            "scores": torch.cat([outs[2 * i + 1].reshape(bs, nc, -1) for i in range(3)], -1),
            "feats": [outs[2 * i] for i in range(3)]}


def _val_maps(forward_maps, kind: str, weights: Path, data_yaml: Path, imgsz: int,
              workers: int = 0) -> dict:
    """mAP of a six-map forward through Ultralytics' own val().

    The model's forward is swapped for `forward_maps`; its own head then turns
    the maps into detections exactly as Detect.forward does in eval mode:
    YOLO26's one-to-one branch with its top-k and no NMS (val(nms=False)),
    ESPDet's head through NMS. Checked 2026-11-12: with the float maps this
    gives exactly Ultralytics' native val (0.5472 / 0.3250 on A_192_PTF_1 fold 0).
    Batch 1, as the board runs.
    """
    import types

    import torch
    from ultralytics import YOLO

    espdet.register()
    model = YOLO(str(weights))
    net = model.model
    head = net.model[-1]
    if kind == "yolo26":
        # The maps are the one-to-one branch's, so the head must decode them
        # as such (xyxy boxes, then top-k). A checkpoint keeps whichever mode
        # its last validation set; a final model trains with val=False, never
        # gets it set, and loads as one-to-many: the maps then decode as xywh
        # with no top-k and every metric reads 0 (A_PTF_final, 2026-11-19).
        head.end2end = True

    def simulated(self, x, *args, **kwargs):
        """The model's forward with `forward_maps` in place of its layers."""
        outs =[o.to(x.device).float() for o in forward_maps(x.float())]
        preds = _espdl_preds(outs, head.nc)
        y = head._inference(preds)
        if getattr(head, "end2end", False):
            y = head.postprocess(y.permute(0, 2, 1))
        return y, preds

    net.forward = types.MethodType(simulated, net)
    with torch.no_grad():
        metrics = model.val(data=str(data_yaml.resolve()), imgsz=imgsz, batch=1, workers=workers,
                            rect=False, plots=False, save_json=False, verbose=False, device="cpu",
                            nms=False if kind == "yolo26" else None)
    return {"mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4)}


def evaluate_espdl(graph, kind: str, weights: Path, data_yaml: Path, imgsz: int,
                   device: str = "cpu", workers: int = 0) -> dict:
    """mAP of the quantized graph itself: esp-ppq's simulation of ESP-DL
    through _val_maps(). With LUT ops the simulation is bit-exact with the
    board (Model::test() ESP_OK)."""
    executor = _espdl_executor(graph, device)
    dev = _espdl_device(device)
    names = ESPDL_HEAD_OUTPUTS[kind]
    return _val_maps(lambda x: executor.forward(inputs=x.to(dev), output_names=names),
                     kind, weights, data_yaml, imgsz, workers)


#: torch optimizers the ESP-DL QAT accepts (Ultralytics' 'auto' needs its trainer).
ESPDL_QAT_OPTIMIZERS = ("SGD", "Adam", "AdamW")


def _finetune_maps(forward_maps, params, kind: str, weights: Path, train_list: Path,
                   train_yaml: Path, imgsz: int, args, recipe: dict, on_epoch) -> list[dict]:
    """The QAT training loop, shared by QAT and its float control.

    `forward_maps(img)` returns the six maps with gradients. The loss is the
    detection loss Ultralytics trains that branch with: for YOLO26's
    one-to-one maps the one2one term of E2ELoss, v8DetectionLoss(model,
    tal_topk=7, tal_topk2=1); for ESPDet, v8DetectionLoss(model). Images are
    letterboxed without augmentation, as Espressif's QAT tutorial does.
    `on_epoch(epoch, loss)` scores the epoch and returns its metrics.
    """
    import torch
    from torch.utils.data import DataLoader
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.utils.loss import v8DetectionLoss

    espdet.register()
    dev = _espdl_device(args.device)
    momentum = recipe.get("momentum", DEFAULT_CFG_DICT["momentum"])
    decay = recipe.get("weight_decay", DEFAULT_CFG_DICT["weight_decay"])
    if args.qat_optimizer == "SGD":
        optimizer = torch.optim.SGD(params, lr=args.qat_lr0, momentum=momentum, weight_decay=decay)
    else:
        optimizer = getattr(torch.optim, args.qat_optimizer)(
            params, lr=args.qat_lr0, betas=(momentum, 0.999), weight_decay=decay)

    model = YOLO(str(weights)).model.float().to(dev)
    margs = model.args if isinstance(model.args, dict) else vars(model.args)
    model.args = IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, **margs})
    criterion = (v8DetectionLoss(model, tal_topk=7, tal_topk2=1) if kind == "yolo26"
                 else v8DetectionLoss(model))
    nc = model.model[-1].nc

    dataset = YOLODataset(img_path=str(train_list), imgsz=imgsz, batch_size=args.batch,
                          augment=False, rect=False, cache=None, task="detect",
                          data=check_det_dataset(str(train_yaml)))
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        collate_fn=YOLODataset.collate_fn,
                        generator=torch.Generator().manual_seed(0))
    history = []
    for epoch in range(1, args.qat_epochs + 1):
        t0, total = time.perf_counter(), 0.0
        for batch in loader:
            img = batch["img"].to(dev).float() / 255
            loss, _ = criterion(_espdl_preds(forward_maps(img), nc), batch)
            loss = loss.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        metrics = on_epoch(epoch, total / len(loader))
        history.append({"epoch": epoch, "loss": round(total / len(loader), 4), **metrics,
                        "seconds": round(time.perf_counter() - t0, 1)})
        logger.info("  epoch %d/%d: loss %.4f%s", epoch, args.qat_epochs, history[-1]["loss"],
                    f", mAP50 {metrics['mAP50']:.4f}, mAP50-95 {metrics['mAP50-95']:.4f}"
                    if metrics else "")
    return history


def qat_espdl(graph, kind: str, weights: Path, train_list: Path, train_yaml: Path,
              val_yaml: Path | None, imgsz: int, args, recipe: dict, work_dir: Path):
    """Quantization-aware training of the quantized graph itself, with esp-ppq.

    esp-ppq's own QAT, as Espressif's YOLO11n tutorial runs it
    (esp-dl/examples/tutorial/how_to_quantize_model/quantize_yolo11n,
    trainer.py): the PTQ graph is trained directly through TrainableGraph and
    TorchExecutor.forward_with_gradient. Its forward simulates ESP-DL's
    integer arithmetic, the backward goes through the quantizers with the
    straight-through estimator, and the weights are kept and updated in
    float. The scales stay those of the PTQ calibration and BatchNorm is
    already folded (Nagel et al. 2021, sec. 4.2), so the exported model is
    exactly what was trained. It runs before the LUT fusion (finish_espdl),
    the PTQ -> QAT -> LUT order of the esp-dl PR #286 thread. There is no
    distillation here: the teacher's features are hooked inside an
    Ultralytics model, not inside an esp-ppq graph. The epoch kept is the one
    with the best mAP50-95 on the fold's validation split, the rule
    Ultralytics' best.pt follows; with no `val_yaml` (a final model) it is
    the last one. Returns the trained graph and the history.
    """
    from esp_ppq.api import load_native_graph
    from esp_ppq.IR import TrainableGraph
    from esp_ppq.parser import NativeExporter

    executor = _espdl_executor(graph, args.device)
    params = TrainableGraph(graph).parameters()
    for p in params:
        p.requires_grad = True
    names = ESPDL_HEAD_OUTPUTS[kind]
    best_path = work_dir / "qat_espdl_best.native"
    best = [-1.0]

    def on_epoch(epoch, loss):
        """Score the graph on the validation split, saving it when it is the best."""
        if val_yaml is None:
            return {}
        metrics = evaluate_espdl(graph, kind, weights, val_yaml, imgsz, args.device, args.workers)
        if metrics["mAP50-95"] > best[0]:
            best[0] = metrics["mAP50-95"]
            NativeExporter().export(file_path=str(best_path), graph=graph)
        return metrics

    logger.info("esp-ppq QAT: %d epochs, %s lr %g", args.qat_epochs, args.qat_optimizer,
                args.qat_lr0)
    history = _finetune_maps(
        lambda img: executor.forward_with_gradient(img, output_names=names), params, kind,
        weights, train_list, train_yaml, imgsz, args, recipe, on_epoch)
    if val_yaml is None:
        return graph, history
    return load_native_graph(str(best_path)), history


def qat_float_control(weights: Path, train_list: Path, train_yaml: Path, val_yaml: Path | None,
                      imgsz: int, args, recipe: dict,
                      eval_yamls: dict) -> tuple[list[dict], dict, int]:
    """The QAT run's control: the same loop, data, loss and optimiser on the
    FLOAT network the graph was quantized from (fused, same head).

    QAT trains with labels, so part of what it gains can be plain extra
    training rather than recovered quantization error. QAT is
    read against this row.

    The epoch is chosen as QAT's: with `val_yaml` (a fold's validation split)
    each epoch is scored there and the best mAP50-95 is kept; a final model
    has none and keeps its last epoch. The kept network is then scored on
    each of `eval_yamls`, the sets the run reports on. Returns (history,
    {set: metrics} of the kept epoch, the kept epoch).
    """
    net, kind = _espdl_net(weights)
    dev = _espdl_device(args.device)
    net = net.to(dev)
    params = list(net.parameters())
    for p in params:
        p.requires_grad_(True)
    best = {"score": -1.0, "epoch": None, "state": None}

    def on_epoch(epoch, loss):
        """Score the float net on the validation split, keeping the best state."""
        if val_yaml is None:
            return {}
        metrics = _val_maps(lambda x: net(x.to(dev)), kind, weights, val_yaml, imgsz,
                            args.workers)
        if metrics["mAP50-95"] > best["score"]:
            best.update(score=metrics["mAP50-95"], epoch=epoch,
                        state={k: v.detach().clone() for k, v in net.state_dict().items()})
        return metrics

    logger.info("QAT control: the float network, same fine-tune")
    history = _finetune_maps(lambda img: net(img), params, kind, weights, train_list, train_yaml,
                             imgsz, args, recipe, on_epoch)
    if best["state"] is not None:
        net.load_state_dict(best["state"])
    kept = best["epoch"] or len(history)
    measured = {name: _val_maps(lambda x: net(x.to(dev)), kind, weights, y, imgsz, args.workers)
                for name, y in eval_yamls.items()}
    return history, measured, kept


def verify_espdl(graph, kind: str, weights: Path, samples: list[Path], imgsz: int,
                 device: str = "cpu") -> float | None:
    """Correlation of the quantized graph's raw maps with the float model's,
    map by map; returns the worst. A DIAGNOSTIC, logged and reported: it no
    longer decides anything (see MLPERF_QUALITY_TARGET for why). Read it with
    care: the maps are mostly background logits, and the float side moves
    with the Ultralytics version.
    """
    import numpy as np
    import torch

    net, _ = _espdl_net(weights)
    names = ESPDL_HEAD_OUTPUTS[kind]
    executor = _espdl_executor(graph, device)
    dev = _espdl_device(device)
    expect = {k: [] for k in names}
    got = {k: [] for k in names}
    for sample in samples:
        x = torch.from_numpy(preprocess_image(sample, imgsz))
        with torch.no_grad():
            ref = net(x)
        out = executor.forward(inputs=x.to(dev), output_names=names)
        for name, r, q in zip(names, ref, out):
            expect[name].append(r.numpy().ravel())
            got[name].append(q.detach().cpu().float().numpy().ravel())

    def agreement(ref: np.ndarray, q: np.ndarray) -> float:
        """Pearson correlation of two flattened maps."""
        # A constant map has no correlation (numpy returns nan, and nan slips
        # through min()): it counts as reproduced only if the values match.
        if ref.std() == 0 or q.std() == 0:
            return 1.0 if np.allclose(ref, q, atol=1e-2 * max(1.0, float(np.abs(ref).max()))) else 0.0
        return float(np.corrcoef(ref, q)[0, 1])

    per_map = {k: agreement(np.concatenate(expect[k]), np.concatenate(got[k])) for k in names}
    logger.info("esp-ppq vs float, correlation per map: %s",
                ", ".join(f"{k} {v:.4f}" for k, v in per_map.items()))
    corr = min(per_map.values())
    logger.info("Correlation with the float model, worst map %.4f (diagnostic only)", corr)
    return corr


def quantization_quality(report: dict, float_stage: str) -> dict | None:
    """What the .espdl loses against the float weights it was quantized from
    (`float_stage`: original, pruned or distilled), on the same images. Per
    evaluation set: both metrics, the absolute drop and the share the .espdl
    keeps; and whether it meets MLPerf Inference's 99%-of-FP32 target on
    mAP50-95 (COCO mAP, the metric MLPerf uses), as a reference only.

    The camera rows (espdl_camera against original_camera) are the same
    comparison on the camera's view when the quantized model is the original
    one; with pruning or distillation original_camera is the unpruned
    teacher, so that row is the whole recipe's cost, labelled as such.
    None when nothing was measured (--no-eval).
    """
    stages = report["stages"]

    def by_set(stage: str) -> dict:
        """{set: metrics} of a stage ({} if it was not measured)."""
        s =stages.get(stage) or {}
        return s.get("metrics_by_set") or ({report["metrics_on"]: s["metrics"]}
                                           if s.get("metrics") else {})

    def compare(ref: dict, got: dict) -> dict:
        """Float vs .espdl mAP: drop, share kept and the MLPerf reference check."""
        row = {}
        for k in ("mAP50", "mAP50-95"):
            row[k] = {"float": ref[k], "espdl": got[k], "drop": round(ref[k] - got[k], 4),
                      "kept": round(got[k] / ref[k], 4) if ref[k] else None}
        kept = row["mAP50-95"]["kept"]
        row["meets_mlperf_99pct"] = None if kept is None else kept >= MLPERF_QUALITY_TARGET
        return row

    ref, got = by_set(float_stage), by_set("espdl")
    if not got:
        return None
    quality = {"reference_stage": float_stage,
               "sets": {name: compare(ref[name], got[name]) for name in got if name in ref},
               "note": "reported, never a gate; meets_mlperf_99pct: mAP50-95 kept >= "
                       f"{MLPERF_QUALITY_TARGET:.0%} of float (MLPerf Inference, Reddi et al. "
                       "2020, sec. III-B), a reference only"}
    cam_ref, cam_got = by_set("original_camera"), by_set("espdl_camera")
    if cam_got:
        quality["camera_reference_stage"] = "original"
        quality["camera"] = {name: compare(cam_ref[name], cam_got[name])
                             for name in cam_got if name in cam_ref}
    return quality

# ===========================================================================
# Deployment lives in another file
# ===========================================================================
# Generating model_config.h and model_data.h is deploy_to_arduino.py's job.
# They are two jobs with different timings and machines: compressing runs on
# the cluster, takes minutes and produces several candidates; deploying runs on
# the PC with the board and picks ONE. It reads the .espdl through the
# .native graph esp-ppq saved next to it; from this file it takes the ESP-DL
# contract (ESPDL_HEAD_OUTPUTS, FLASH_FOR_MODEL) and OUTPUT_DIR, and from each
# model folder its report.json.

# ===========================================================================
# CLI
# ===========================================================================

# The three techniques, and how each one is switched on. The table exists so
# that --techniques can be authoritative: walking it switches off, with no
# omissions, everything that was not asked for. With loose ifs, adding a
# technique would mean remembering to switch it off too, and that slip does not
# fail -- it contaminates the measurement.
#
#   name -> (args attribute, default value when on, value when off)
TECHNIQUES = {
    "quantization": ("quantize", "ptq", None),
    "pruning": ("prune", 0.3, None),
    "distillation": ("distill_epochs", 200, 0),
}

SELECTORS = sorted(TECHNIQUES) + ["all", "none"]

#: ESPDet-Pico from esp-detection itself (espdet.py fetches it when needed).
DEFAULT_STUDENT = espdet.YAML


def resolve_techniques(args) -> None:
    """Translate ``--techniques`` into the individual flags of each stage.

    Without ``--techniques`` it touches nothing: the loose flags still stand on
    their own.

    With ``--techniques`` the list rules. Whatever is absent gets switched off
    **even if its flag is present**, which is exactly the point: to be able to
    claim "this measurement is int8 only" it is not enough to leave out
    --prune, it takes a --prune inherited from another recipe not slipping in.
    """
    if args.techniques is None:
        return

    requested = set(args.techniques)
    if "none" in requested and len(requested) > 1:
        raise SystemExit("--techniques none does not combine with other techniques")
    if "all" in requested:
        requested = set(TECHNIQUES)
    elif "none" in requested:
        requested = set()

    for name, (attr, on_value, off_value) in TECHNIQUES.items():
        flag = "--" + attr.replace("_", "-")
        actual = getattr(args, attr)
        if name in requested:
            # The detailed flag still rules over the VALUE; --techniques only
            # decides which stages run. So `--techniques pruning --prune 0.5`
            # prunes 0.5 and not the table default.
            if actual in (None, 0, False):
                setattr(args, attr, on_value)
        else:
            if actual not in (None, 0, False):
                logger.warning("--techniques does not include %s: ignoring %s=%s",
                               name, flag, actual)
            setattr(args, attr, off_value)

    if not requested:
        logger.info("No techniques: the original is only measured at %d px.", args.imgsz)


def parse_args(argv=None):
    """Parse and check the CLI, resolving --techniques, --calib-all and the QAT defaults."""
    ap =argparse.ArgumentParser(
        description="Compress a trained model for the ESP32-S3 without touching the original.",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    ap.add_argument("--folder-id", nargs="+", default=None,
                    help="Run(s) inside Trained_models/<group>/ (e.g. NA_PT_1), or a "
                         "group name (e.g. NA_PT) for all its k-fold runs")
    ap.add_argument("--final", default=None, metavar="RUN",
                    help="Compress a final model of train_final.py (e.g. A_PTF_final) "
                         "instead of a fold. It has no validation split: its training "
                         "stages keep their last epoch (take the epochs from the folds; "
                         "QAT's are by default the median of its folds' kept epochs) "
                         "and every stage is measured on the common holdout of "
                         "--holdout-groups (and, with --test-set, on the test set), as "
                         "compare_models.py --final does; neither decides anything")
    ap.add_argument("--test-set", action="store_true",
                    help="With --final: also measure every stage on the test set "
                         "(correct-labels/test), reported apart. Off by default: the test "
                         "split is not ready to be used yet, and without this flag it is "
                         "not even read")
    ap.add_argument("--holdout-groups", nargs="+", default=None, metavar="GROUP",
                    help="With --final: the groups of the compare_models.py comparison "
                         "whose common holdout to measure on (the holdout depends on them; "
                         "its id is reported to match it). Must include the final's group")
    ap.add_argument("--holdout-per-source", type=int, default=200,
                    help="Holdout images per source, as compare_models.py's "
                         "--holdout-per-source (default 200): the common holdout of a "
                         "--final, or the holdout of the group a fold is reported on")
    ap.add_argument("--fold", type=int, default=0,
                    help="Fold to compress of each run, unless --folds is given")
    ap.add_argument("--imgsz", type=int, default=192, help="Input resolution of the compressed model")

    ap.add_argument("--audit", action="store_true",
                    help="Only report what the model would cost on the board; compress nothing")
    ap.add_argument("--sweep", nargs="*", type=int, default=None, metavar="PX",
                    help="Measure the original weights at several resolutions "
                         "without retraining, then exit. With no values it uses "
                         "the default ladder (640 320 192 160 128 96).")
    ap.add_argument("--folds", nargs="*", type=int, default=None,
                    help="Folds to compress (or sweep) of each run; with no values, all "
                         "of them. Compressing several folds skips those that already "
                         "have a report.json and ends with mean +- sd over the runs. "
                         "--sweep takes every fold without it")
    ap.add_argument("--sweep-csv", type=Path,
                    default=Path(__file__).resolve().parent / "resolution_sweep.csv",
                    help="Cumulative sweep CSV; rows already measured are skipped")
    ap.add_argument("--force", action="store_true",
                    help="Redo the combinations already present in the sweep CSV, and "
                         "the folds already compressed with --folds")
    ap.add_argument("--techniques", dest="techniques", nargs="+",
                    default=None, choices=SELECTORS, metavar="TECHNIQUE",
                    help="Which techniques to apply, isolated or combined: "
                         + ", ".join(SELECTORS) + ". It is authoritative: whatever "
                         "is not named stays off even if its flag is passed.")

    g = ap.add_argument_group("distillation (Ultralytics distill_model=)")
    g.add_argument("--distill-epochs", type=int, default=0,
                   help="Train the student from scratch for this many epochs, distilling "
                        "from the fold's model (needs a GPU). With --techniques "
                        "distillation and no value here, 200")
    g.add_argument("--student", type=Path, default=DEFAULT_STUDENT,
                   help="The distillation student: an Ultralytics YAML trained from "
                        f"scratch, or a .pt to start from (default: {DEFAULT_STUDENT.name}). "
                        "Without distillation it is not used: pruning and quantization "
                        "act on the fold's trained model")
    g.add_argument("--dis", type=float, default=None,
                   help="Distillation loss weight (Ultralytics `dis`; its default if omitted)")

    g = ap.add_argument_group("pruning (torch-pruning)")
    g.add_argument("--prune", type=float, default=None, metavar="RATIO",
                   help="Fraction of channels to remove. With --techniques pruning "
                        "and no value here, 0.3")
    g.add_argument("--importance", default="group_norm",
                   choices=["group_norm", "magnitude", "random"])
    g.add_argument("--prune-steps", type=int, default=3,
                   help="Prune-and-fine-tune cycles that reach --prune (torch-pruning's "
                        "iterative_steps): step k removes up to k/steps of it. 1 = one-shot")
    g.add_argument("--prune-round-to", type=int, default=16, metavar="N",
                   help="Keep every pruned layer at a multiple of N channels (torch-pruning's "
                        "round_to). 16 = the int8 SIMD lanes ESP-DL's S3 kernels need for "
                        "their fast path; 1 turns it off")
    g.add_argument("--prune-epochs", type=int, default=10,
                   help="Recovery fine-tune after EACH pruning step (distilling from the "
                        "fold's model when distillation is on too)")

    g = ap.add_argument_group("quantization (int8, or mixed INT8/INT16, for ESP-DL with esp-ppq)")
    g.add_argument("--quantize", choices=["ptq", "qat"], default=None,
                   help="ptq: esp-ppq calibration into an .espdl. qat: that, then esp-ppq's "
                        "quantization-aware training of the quantized graph, and the .espdl "
                        "written again. Needs a head without DFL (YOLO26, ESPDet). With --techniques "
                        "quantization and no value here, ptq")
    g.add_argument("--espdl-precision", choices=ESPDL_PRECISIONS, default="mixed",
                   help="YOLO26 only (ESPDet is always int8). mixed: Espressif's YOLO26 "
                        "export, INT16 neck exits and one2one head with LUT activations, the "
                        "rest int8. int8: every layer int8, the ablation")
    g.add_argument("--espdl-calib", choices=ESPDL_CALIB_ALGORITHMS, default=ESPDL_DEFAULT_CALIB,
                   help="esp-ppq's activation calibration, for every head (default: "
                        "percentile, the 99.99th). kl is ESP-DL's default and what the ESPDet "
                        "student and the int8 ablation used before 2026-11-23; the grey "
                        "letterbox padding can fool it (see ESPDL_DEFAULT_CALIB)")
    g.add_argument("--no-qat-control", action="store_true",
                   help="Skip the QAT control (the same fine-tune on the float network), "
                        "which QAT's gain has to be read against")
    g.add_argument("--qat-epochs", type=int, default=None,
                   help=f"Epochs of the QAT fine-tune. A fold runs {QAT_FOLD_EPOCHS} by default "
                        "and keeps the best on its validation split; a final model runs, by "
                        "default, the median of those kept epochs over its group's folds "
                        "compressed with the same settings (train_final.py's rule), and "
                        "giving it here overrides that")
    g.add_argument("--qat-optimizer", choices=ESPDL_QAT_OPTIMIZERS, default=None,
                   help="Optimizer of the QAT fine-tune (default: SGD, as Espressif's "
                        "YOLO QAT tutorial)")
    g.add_argument("--qat-lr0", type=float, default=None,
                   help="Learning rate of the QAT fine-tune (default: 1e-6, same source; "
                        "1e-5 diverged on YOLO26n)")
    g.add_argument("--espdl-report", action="store_true",
                   help="Print esp-ppq's graph- and layer-wise quantization error report "
                        "(slow on CPU: minutes)")
    g.add_argument("--calib", type=int, default=256,
                   help="Calibration images, taken from the fold's TRAINING split")
    g.add_argument("--calib-all", action="store_true",
                   help="Calibrate with 100%% of the fold's training images "
                        "(overrides --calib). Slower, and not guaranteed to be "
                        "better: the activation ranges (KL or percentile) are fitted "
                        "to a histogram that more images only reshape")

    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="0", help="cpu / cuda / '0'")

    ap.add_argument("--no-eval", action="store_true", help="Do not measure mAP (much faster)")
    ap.add_argument("--no-camera-eval", action="store_true",
                    help="Skip the rows measured on the camera's view (each evaluation "
                         "image as a QVGA JPEG letterboxed by ESP-DL, what the board sees)")
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--images-dir", type=Path, default=LOCAL_IMAGES)
    ap.add_argument("--no-cache", action="store_true", help="Ignore the fold cache")

    args = ap.parse_args(argv)
    if args.sweep is None and (args.folder_id is None) == (args.final is None):
        ap.error("give --folder-id (folds) or --final (a final model), not both")
    if args.final is not None and (args.folds is not None or args.sweep is not None):
        ap.error("--final compresses one final model: --folds and --sweep do not apply")
    if args.sweep is not None and args.folder_id is None:
        ap.error("--sweep measures the folds of runs: give --folder-id (it does not "
                 "apply to --final)")
    if args.test_set and args.final is None:
        ap.error("--test-set measures a final model on the test set: it needs --final")
    if args.final is not None and not args.holdout_groups and not args.audit:
        ap.error("--final needs --holdout-groups (the compare_models.py comparison whose "
                 "common holdout to measure on)")
    # Resolved here and not in main() so that everything reading args -- including
    # recipe_name(), which decides the folder name -- already sees the final
    # flags and not the raw ones.
    resolve_techniques(args)
    # None means "the whole training split": calibration_images() slices [:None].
    if args.calib_all:
        args.calib = None

    if args.prune_steps < 1:
        ap.error("--prune-steps must be at least 1")
    if args.prune_round_to < 1:
        ap.error("--prune-round-to must be at least 1 (1 = no rounding)")

    qat_flags = {"--qat-optimizer": "qat_optimizer", "--qat-lr0": "qat_lr0",
                 "--qat-epochs": "qat_epochs"}
    #: Where a final model's QAT epochs came from (qat_epochs_from_folds).
    args.qat_epochs_source = None
    if args.quantize == "qat":
        # QAT_DEFAULTS fill what was not passed.
        for attr, value in QAT_DEFAULTS.items():
            if getattr(args, attr) is None:
                setattr(args, attr, value)
        # A final model's epochs come from its folds, resolved in main(),
        # where the folds' reports are read.
        if args.qat_epochs is None and args.final is None:
            args.qat_epochs = QAT_FOLD_EPOCHS
        elif args.qat_epochs is not None and args.final is not None:
            args.qat_epochs_source = {"rule": "--qat-epochs given explicitly"}
    else:
        # Same rule as --techniques: a stage that does not run takes no
        # settings, so they cannot leak into the recipe name either.
        for flag, attr in qat_flags.items():
            if getattr(args, attr) is not None:
                logger.warning("No QAT stage: ignoring %s", flag)
                setattr(args, attr, None)

    if args.folder_id is not None:
        args.folder_id = expand_runs(args.folder_id)
    return args


#: Written first into every output folder: the base model, the techniques and
#: every setting of the run. The folder name only carries the technique codes.
COMPRESSION_JSON = store.COMPRESSION


def technique_codes(args) -> list[str]:
    """The techniques of the recipe as codes, in the order the folder name
    lists them: the quantization (PTQ or QAT), then P (pruning), then KD
    (knowledge distillation). Not the order they are applied in, which is
    distillation -> pruning -> quantization (compression.json, "order")."""
    codes = []
    if args.quantize:
        codes.append(args.quantize.upper())
    if args.prune:
        codes.append("P")
    if args.distill_epochs:
        codes.append("KD")
    return codes


def recipe_name(args) -> str:
    """The recipe as the folder name shows it: e.g. QAT_P_KD, or BASE when no
    technique runs (the original only measured at --imgsz)."""
    return "_".join(technique_codes(args)) or "BASE"


def compression_settings(args) -> dict:
    """Every setting that makes two runs of the same base model produce
    different artifacts. Two runs with equal settings share a folder (a
    resubmitted job finds its own); any difference gets a folder of its own
    (output_dir_for). Device, workers and evaluation flags are left out:
    they change how a run is measured, not what it produces."""
    trains = bool(args.distill_epochs or args.prune or args.quantize == "qat")
    # The precision that is actually exported: the ESPDet student is always
    # int8; the YOLO26 model follows --espdl-precision.
    mixed = not args.distill_epochs and args.espdl_precision == "mixed"
    settings = {
        "imgsz": args.imgsz,
        "techniques": technique_codes(args),
        "distillation": None if not args.distill_epochs else {
            "student": args.student.name, "epochs": args.distill_epochs,
            "dis": args.dis},
        "pruning": None if not args.prune else {
            "library": "torch-pruning", "ratio": args.prune, "importance": args.importance,
            "steps": args.prune_steps, "fine_tune_epochs_per_step": args.prune_epochs,
            "round_to": args.prune_round_to,
            "fine_tune_distils_from_base": bool(args.distill_epochs)},
        "quantization": None if not args.quantize else {
            "method": args.quantize, "runtime": "ESP-DL (esp-ppq)", "target": ESPDL_TARGET,
            "precision": "mixed INT8/INT16" if mixed else "int8",
            "calibration_images": "all" if args.calib is None else args.calib,
            "activation_calibration": args.espdl_calib,
            "qat": None if args.quantize != "qat" else {
                "epochs": args.qat_epochs, "optimizer": args.qat_optimizer,
                "lr0": args.qat_lr0}},
        "training_batch": args.batch if trains else None,
    }
    # Through JSON, so it compares equal to what compression.json holds.
    return json.loads(json.dumps(settings))


def recorded_settings(compression: dict) -> dict:
    """The "settings" of a compression.json, as compression_settings() would
    write them today: a run from before --espdl-calib gets the activation
    calibration it actually used (_LEGACY_CALIB), and requantize_espdl.py's
    early "calib_algorithm" key is read as "activation_calibration". Without
    this, every older folder would stop matching a resubmitted run of the same
    recipe, and a final QAT model would no longer find its folds."""
    settings = json.loads(json.dumps(compression.get("settings") or {}))
    quant = settings.get("quantization")
    if isinstance(quant, dict) and "activation_calibration" not in quant:
        quant["activation_calibration"] = (quant.pop("calib_algorithm", None)
                                           or _LEGACY_CALIB.get(quant.get("precision")))
    return settings


def output_dir_for(args, folder_id: str, index: int) -> Path:
    """<base>/<base>_<imgsz>px_<codes>: the folder of this run under
    --output-dir, next to every other compressed version of the same trained
    model (compressed_store.py has the layout).

    The codes do not tell e.g. --prune 0.3 from 0.5, so a folder of that name
    whose compression.json holds other settings is not reused: the run goes
    to <name>_v2, _v3, ... The folder whose settings match is reused, so a
    resubmitted job lands where it left off.
    """
    base = store.base_name(folder_id, None if args.final is not None else index)
    name = f"{base}_{args.imgsz}px_{recipe_name(args)}"
    settings = compression_settings(args)
    n = 1
    while True:
        out = args.output_dir / base / (name if n == 1 else f"{name}_v{n}")
        if not out.exists():
            return out
        try:
            existing = json.loads((out / COMPRESSION_JSON).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
        if recorded_settings(existing) == settings:
            return out
        n += 1


def _without_qat_epochs(settings: dict) -> dict:
    """compression_settings with QAT's epoch count blanked: a fold's is the
    most it may run, a final's the median its folds kept, and the rest has to
    match for the folds to speak for the final."""
    settings = json.loads(json.dumps(settings))
    qat = (settings.get("quantization") or {}).get("qat")
    if qat:
        qat["epochs"] = None
    return settings


def qat_epochs_from_folds(args) -> tuple[int, dict]:
    """A final model's QAT epochs: the median, over the folds of its group
    compressed with the same settings (but for the epoch count), of the epoch
    each one kept, the best mAP50-95 on its validation split. Returns
    (epochs, provenance for compression.json and report.json).

    It is train_final.py's rule for its stop epoch, applied to QAT: a final
    model has no validation split to choose an epoch on, so it takes the one
    the cross-validation chose, and none of its own sets decides anything
    (Goodfellow et al. 2016, Deep Learning, sec. 7.8, algorithm 7.2: retrain
    on all the data for the number of steps early stopping found). Keeping
    the last epoch instead made two identical runs of A_PTF_final 640 differ
    by 0.05 holdout mAP50 (0.757 vs 0.706, 2026-11-19).
    """
    import statistics

    group = ms.run_group(args.final)
    target = _without_qat_epochs(compression_settings(args))
    kept, max_epochs = {}, set()
    for comp in sorted(args.output_dir.glob(f"*/*/{COMPRESSION_JSON}")):
        try:
            info = json.loads(comp.read_text(encoding="utf-8"))
            report = json.loads((comp.parent / "report.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        base = info.get("base_model") or {}
        if base.get("final") or base.get("group") != group:
            continue
        if _without_qat_epochs(recorded_settings(info)) != target:
            continue
        history = [h for h in (report.get("qat_espdl") or {}).get("history", [])
                   if "mAP50-95" in h]
        if not history:
            continue
        # The first epoch with the best score: the one qat_espdl() kept.
        best = max(history, key=lambda h: h["mAP50-95"])
        kept[f"{base['run']}_fold{base['fold']}"] = best["epoch"]
        max_epochs.add(info["settings"]["quantization"]["qat"]["epochs"])
    if not kept:
        raise SystemExit(
            f"--final {args.final} --quantize qat takes its QAT epochs from the folds of "
            f"{group} compressed with the same settings, and {args.output_dir} has none. "
            f"Compress them first (--folder-id {group} --folds, same --imgsz and "
            "techniques), or pass --qat-epochs N")
    if len(max_epochs) > 1:
        raise SystemExit(f"The folds of {group} ran QAT with different epoch counts "
                         f"({sorted(max_epochs)}); pass --qat-epochs N")
    median = statistics.median(kept.values())
    epochs = max(1, math.floor(median + 0.5))     # train_final.py's rounding
    n_folds = sum(len(fold_indices(run)) for run in expand_runs([group]))
    logger.info("QAT epochs of %s: %d, the median epoch kept by %d of the %d folds of %s "
                "(each run up to %d)", args.final, epochs, len(kept), n_folds, group,
                next(iter(max_epochs)))
    if len(kept) < n_folds:
        logger.warning("Only %d of the %d folds of %s are compressed with these settings",
                       len(kept), n_folds, group)
    return epochs, {"rule": "median of the epoch each fold kept (best mAP50-95 on its "
                            "validation split), rounded half up",
                    "group": group, "median": float(median), "fold_max_epochs":
                    next(iter(max_epochs)), "kept_epochs": kept,
                    "folds_used": len(kept), "folds_in_group": n_folds}


def _git_commit() -> str | None:
    """The repo's short HEAD commit, or None when git is not available."""
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def compression_info(args, out_dir: Path, fold: Fold, train_args: dict,
                     recipe: dict) -> dict:
    """The content of compression.json: what was compressed, with what and how."""
    settings = compression_settings(args)
    order = []
    if settings["distillation"]:
        order.append("distillation")
    if settings["pruning"]:
        order.append("pruning")
    if settings["quantization"]:
        order.append("ptq")
        if settings["quantization"]["method"] == "qat":
            order.append("qat")
        order.append("lut_fusion_and_export")
    trains = bool(settings["training_batch"])
    try:
        weights = fold.weights.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        weights = fold.weights.as_posix()
    # train_args["model"] is the path on the machine that trained it.
    architecture = train_args.get("model")
    if architecture:
        architecture = Path(str(architecture).replace("\\", "/")).name
    return {
        "name": out_dir.name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": _git_commit(),
        "command": "compress_model.py " + " ".join(sys.argv[1:]),
        "base_model": {
            "run": fold.folder_id, "group": ms.run_group(fold.folder_id),
            "fold": None if fold.final else fold.index, "final": fold.final,
            "weights": weights, "architecture": architecture,
            "train_imgsz": train_args.get("imgsz"), "train_images": fold.n_train,
        },
        "settings": settings,
        "order": order,
        # The training stages (distillation, pruning fine-tunes, QAT) inherit
        # the base model's own training recipe (teacher_recipe).
        "fine_tuning": None if not trains else {
            "recipe_from_base_model": recipe,
            "checkpoint": ("last epoch (final model: no validation split)" if fold.final
                           else "best epoch on the fold's validation split, which only "
                                "chooses; reported on the group's holdout"),
            "qat_epochs_from": getattr(args, "qat_epochs_source", None),
        },
        "evaluation": {
            "measured": not args.no_eval,
            "sets": (fold.eval_info if fold.final
                     else {"holdout": fold.holdout_info,
                           "selection": {"val": {"n_images": fold.n_val}}}
                     if fold.holdout_info else {"val": {"n_images": fold.n_val}}),
            "camera_view": not args.no_eval and not args.no_camera_eval
                           and bool(args.quantize),
            "letterbox": "square (rect=False)",
        },
    }


def print_final(report: dict, args) -> None:
    """The compressed model's metrics against the original, whatever the recipe."""
    final = report.get("final")
    print("FINAL MODEL")
    if final is None:
        print("  not measured (--no-eval)")
        return

    stage = final["stage"]
    print(f"  {Path(final['artifact']).name}  (stage '{stage}', {args.imgsz} px, "
          f"{report.get('n_eval', report.get('n_val', '?'))} images of the "
          f"{report.get('metrics_on', 'val')} set)")
    if "calib_images" in report:
        print(f"  calibrated on {report['calib_images']} training images"
              f"{' (100% of the split)' if report.get('calib_all') else ''}")

    keys = ("mAP50", "mAP50-95", "precision", "recall")
    stages = report["stages"]
    trained = stages.get("trained", {})
    original = stages.get("original", {}).get("metrics", {})
    print(f"  {'':<22}" + "".join(f"{k:>11}" for k in keys))
    rows = []
    if trained.get("metrics"):
        rows.append((f"trained ({trained['cost']['imgsz']} px)", trained["metrics"]))
    if stage != "original":
        rows.append((f"original ({args.imgsz} px)", original))
    if stages.get("espdl_ptq", {}).get("metrics"):
        rows.append(("PTQ (before QAT)", stages["espdl_ptq"]["metrics"]))
    control = stages.get("qat_float_control", {}).get("metrics")
    if control:
        # QAT trains with labels: its gain over "original" is partly plain
        # extra training. This float net got the very same fine-tune.
        rows.append(("float + QAT fine-tune", control))
    rows.append(("final", final["metrics"]))
    # The camera's view (camera_view_set): what the board's model receives.
    for stage_name, label in (("original_camera", "original, camera view"),
                              ("espdl_camera", "final, camera view")):
        if stages.get(stage_name, {}).get("metrics"):
            rows.append((label, stages[stage_name]["metrics"]))
    for label, m in rows:
        print(f"  {label:<22}" + "".join(f"{m.get(k, float('nan')):>11.4f}" for k in keys))

    # Two different costs: compressing (against the same weights at the same
    # resolution) and everything together (against the model as trained).
    deltas = []
    if stage != "original" and original:
        deltas.append(("vs original", original))
    if control:
        deltas.append(("vs float + fine-tune", control))
    if trained.get("metrics"):
        deltas.append(("vs trained", trained["metrics"]))
    for label, ref in deltas:
        print(f"  {label:<22}" + "".join(
            f"{final['metrics'][k] - ref[k]:>+11.4f}" for k in keys))

    # What quantizing cost (reported, never a gate): the .espdl against the
    # float weights it was quantized from, on the same images.
    quality = report.get("quantization_quality")
    if quality:
        print(f"\n  Quantization cost, .espdl vs {quality['reference_stage']} (float); "
              f"MLPerf reference: >= {MLPERF_QUALITY_TARGET:.0%} of float mAP50-95")
        rows = [(name, row) for name, row in quality["sets"].items()]
        rows += [(f"{name}, camera", row) for name, row in (quality.get("camera") or {}).items()]
        for name, row in rows:
            m50, m95 = row["mAP50"], row["mAP50-95"]
            mlperf = {True: "meets it", False: "below it", None: "-"}[row["meets_mlperf_99pct"]]
            kept = "-" if m95["kept"] is None else f"{m95['kept']:.1%}"
            print(f"    {name:<16} mAP50 {m50['float']:.4f} -> {m50['espdl']:.4f} "
                  f"(-{m50['drop']:.4f})   mAP50-95 {m95['float']:.4f} -> {m95['espdl']:.4f} "
                  f"({kept} kept, {mlperf})")
        if quality.get("camera") and quality.get("reference_stage") != "original":
            print("    (camera rows: against the original model, so the whole recipe's cost)")

    # A final model: every stage on each set (common holdout; test set with --test-set).
    for name, info in (report.get("eval_sets") or {}).items():
        if not isinstance(info, dict) or "id" not in info:
            continue
        print(f"\n  on the {name} set {info['id']}: {info['description']}")
        print(f"  {'':<22}" + "".join(f"{k:>11}" for k in keys))
        for label, st in stages.items():
            m = (st.get("metrics_by_set") or {}).get(name)
            if m:
                print(f"  {label:<22}" + "".join(f"{m.get(k, float('nan')):>11.4f}" for k in keys))


def compress_targets(args) -> list[tuple[str, int]]:
    """(run, fold) pairs to compress: --fold of each run, or its --folds."""
    if args.final is not None:
        return [(args.final, -1)]
    targets = []
    for folder_id in args.folder_id:
        if args.folds is None:
            indices = [args.fold]
        else:
            indices = args.folds or fold_indices(folder_id)
        targets.extend((folder_id, index) for index in indices)
    return targets


def print_cv_summary(results: list[tuple[str, int, int, dict | None]], args) -> None:
    """Every fold's final model, then mean +- sd over the runs of each group.

    The aggregation is cv_stats.py's, the one every other comparison uses: a
    run's value is the mean of its folds, a group's the mean of its runs, its
    sd the sample sd over the runs.

    A QAT recipe also scores PTQ on every fold (espdl_ptq, the same
    calibrated graph before QAT, on the same images), so QAT - PTQ is a
    paired difference per fold. Besides its mean +- sd it reports in how many
    folds QAT beat PTQ, the share Bouthillier et al. (2021, MLSys, sec. 4.1)
    read as P(QAT > PTQ) instead of the mean alone.
    """
    import cv_stats

    keys = ("mAP50", "mAP50-95")
    paired = ("QAT-PTQ mAP50", "QAT-PTQ mAP50-95")
    print()
    print(f"Recipe {recipe_name(args)}: {len(results)} folds")
    header = (f"{'run':<22}{'fold':>5}  {'stage':<9}" + "".join(f"{k:>10}" for k in keys)
              + f"{'d mAP50':>10}{'vs PTQ':>10}")
    print(header)
    print("-" * len(header))
    by_group: dict[str, dict[str, dict[str, list]]] = {}
    wins: dict[str, list[int]] = {}
    missing: dict[str, int] = {}
    sets = set()
    for folder_id, index, rc, report in results:
        final = (report or {}).get("final")
        if final is None:
            status = "failed" if rc else "not measured"
            print(f"{folder_id:<22}{index:>5}  {status}")
            group = ms.run_group(folder_id)
            missing[group] = missing.get(group, 0) + 1
            continue
        sets.add(report.get("metrics_on", "val"))
        metrics = dict(final["metrics"])
        original = report["stages"].get("original", {}).get("metrics", {})
        # The cost of compressing: same weights, same --imgsz, before and after.
        metrics["d mAP50"] = (metrics["mAP50"] - original["mAP50"]) if original else None
        ptq = report["stages"].get("espdl_ptq", {}).get("metrics")
        if ptq and final["stage"] == "espdl":
            for key, name in zip(keys, paired):
                metrics[name] = metrics[key] - ptq[key]
        print(f"{folder_id:<22}{index:>5}  {final['stage']:<9}"
              + "".join(f"{metrics[k]:>10.4f}" for k in keys)
              + f"{cv_stats.fmt_num(metrics['d mAP50'], 4):>10}"
              + f"{cv_stats.fmt_num(metrics.get(paired[0]), 4):>10}")
        group = ms.run_group(folder_id)
        runs = by_group.setdefault(group, {})
        for key in (*keys, "d mAP50", *paired):
            if metrics.get(key) is not None:
                runs.setdefault(key, {}).setdefault(folder_id, []).append(metrics[key])
        if metrics.get(paired[0]) is not None:
            tally = wins.setdefault(group, [0, 0])
            tally[0] += metrics[paired[0]] > 0
            tally[1] += 1

    print()
    print(f"Measured on: {', '.join(sorted(sets)) or '-'}")
    if sets - {"holdout"}:
        print("  WARNING: some folds were measured on their validation split (an older "
              "version), which also chose their epochs: optimistic, and not comparable")
    print("mean +- sd over the runs (each run = the mean of its folds); "
          "d mAP50 = final - original, both at --imgsz; vs PTQ = QAT - PTQ on the same fold")
    for group, per_key in by_group.items():
        cells = []
        for key, per_run in per_key.items():
            stats = cv_stats.group_stats(per_run.values())
            cells.append(f"{key} {cv_stats.fmt_pm(stats['mean'], stats['sd'], 4)}")
        n_runs = len(next(iter(per_key.values())))
        print(f"  {group} ({n_runs} runs): " + "   ".join(cells))
        if group in wins:
            won, n = wins[group]
            print(f"    QAT beat PTQ (mAP50) in {won} of {n} folds ({won / n:.0%})")
        if missing.get(group):
            print(f"    INCOMPLETE: {missing[group]} folds without a final model; "
                  f"their runs are averaged over the folds that have one")


def main(argv=None) -> int:
    """Run the sweep, the audit, or compress every target; returns the exit code."""
    args = parse_args(argv)

    if args.sweep is not None:
        return run_sweep(args)

    targets = compress_targets(args)

    # ---- audit only -------------------------------------------------------
    if args.audit:
        from ultralytics import YOLO
        folder_id, index = targets[0]
        if args.final is not None:
            weights = ms.run_dir(args.final, MODELS_DIR) / "full_train" / "weights" / "best.pt"
        else:
            weights = load_fold(folder_id, index, images_dir=args.images_dir,
                                use_cache=not args.no_cache).weights
        model = YOLO(str(weights))
        for size in (640, 320, args.imgsz):
            print(budget_report(measure(model, size)))
            print()
        return 0

    # A final model's QAT epochs, from its folds: before the output folder is
    # chosen, since they are part of its settings.
    if args.final is not None and args.quantize == "qat" and args.qat_epochs is None:
        args.qat_epochs, args.qat_epochs_source = qat_epochs_from_folds(args)

    if len(targets) == 1:
        return compress_fold(args, *targets[0])[0]

    # ---- several folds ----------------------------------------------------
    # One failed fold does not stop the rest: on the cluster that would waste
    # the job. It still makes the process return 1.
    logger.info("Compressing %d folds of %d runs with recipe %s", len(targets),
                len(args.folder_id), recipe_name(args))
    results = []
    for i, (folder_id, index) in enumerate(targets, 1):
        logger.info("===== [%d/%d] %s fold %d =====", i, len(targets), folder_id, index)
        try:
            rc, report = compress_fold(args, folder_id, index, skip_done=not args.force)
        except SystemExit as exc:
            logger.error("%s fold %d not compressed: %s", folder_id, index, exc)
            rc, report = 1, None
        except Exception:
            logger.exception("%s fold %d failed", folder_id, index)
            rc, report = 1, None
        results.append((folder_id, index, rc, report))

    print_cv_summary(results, args)
    failed = [f"{folder_id} fold {index}" for folder_id, index, rc, _ in results if rc]
    if failed:
        print(f"\nNOT COMPLETED ({len(failed)}): {', '.join(failed)}. The process "
              f"returns 1 so that SLURM does not mark it as completed.")
        return 1
    return 0


def compress_fold(args, folder_id: str, index: int,
                  skip_done: bool = False) -> tuple[int, dict | None]:
    """Compress one fold with the recipe in `args`: (exit code, its report).

    With `skip_done`, a fold whose output already holds a report.json (written
    last, so the fold finished) is not compressed again and its report is
    returned as it is.
    """
    from ultralytics import YOLO

    final = args.final is not None
    out_dir = output_dir_for(args, folder_id, index)
    if skip_done and (out_dir / "report.json").exists():
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        if final or report.get("metrics_on") == "holdout":
            logger.info("%s already done, skipped (--force redoes it)", out_dir.name)
            return (1 if report.get("missing") else 0), report
        # Before 2026-11-20 a fold was reported on the validation split that
        # also chose its epochs: compressed again, reported on the holdout.
        logger.info("%s was measured on its validation split by an older version: "
                    "compressed again, reported on the group's holdout", out_dir.name)

    if final:
        fold = load_final(folder_id, args.holdout_groups, args.holdout_per_source,
                          images_dir=args.images_dir, use_cache=not args.no_cache,
                          include_test=args.test_set)
        logger.info("%s (final model): %d training images; measured on %s, which decide "
                    "nothing", fold.name, fold.n_train,
                    ", ".join(f"{k} ({fold.eval_info[k]['n_images']} images)"
                              for k in fold.eval_lists))
    else:
        import dataclasses
        fold = load_fold(folder_id, index, images_dir=args.images_dir,
                         use_cache=not args.no_cache)
        holdout_list, holdout_info = group_holdout(folder_id, args.holdout_per_source)
        fold = dataclasses.replace(fold, holdout_list=holdout_list, holdout_info=holdout_info)
        logger.info("%s: %d training images, %d validation images (they only choose epochs); "
                    "reported on the holdout of %s (%d images)", fold.name, fold.n_train,
                    fold.n_val, holdout_info["group"], holdout_info["n_images"])
    logger.info("Original model (NOT modified): %s", fold.weights)

    # ---- prepare the output -----------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(exist_ok=True)
    logger.info("Output: %s", out_dir)

    # compression.json goes first: it is how a resubmitted job recognises its
    # folder (output_dir_for), even when this run dies halfway.
    train_args = (YOLO(str(fold.weights)).ckpt or {}).get("train_args", {}) or {}
    teacher = fold.weights
    recipe = teacher_recipe(teacher)
    compression = compression_info(args, out_dir, fold, train_args, recipe)
    (out_dir / COMPRESSION_JSON).write_text(json.dumps(compression, indent=2),
                                            encoding="utf-8")
    logger.info("Recipe %s; its settings in %s", recipe_name(args), COMPRESSION_JSON)

    # Training and calibration use the train split; calibrating on an
    # evaluation set would tune the quantizer on the very images it is scored
    # against. Choosing and reporting use different images:
    # * A fold: its validation split CHOOSES (each training stage's best.pt,
    #   as the val entry of train_yaml; QAT's epoch and its control's, through
    #   select_yaml) and every stage is REPORTED on its group's holdout, which
    #   chooses nothing.
    # * A final model has no validation split: its training stages keep their
    #   last epoch (QAT's count comes from the folds), and it is reported on
    #   the common holdout and, with --test-set, the test set (load_final). Nothing chooses.
    if fold.final:
        eval_lists = fold.eval_lists
        train_yaml = write_data_yaml(work_dir / f"{fold.name}_train.yaml",
                                     fold.train_list, fold.train_list)
        select_yaml = None
    else:
        eval_lists = {"holdout": fold.holdout_list}
        train_yaml = write_data_yaml(work_dir / f"{fold.name}_train.yaml",
                                     fold.train_list, fold.val_list)
        select_yaml = write_data_yaml(work_dir / f"{fold.name}.yaml",
                                      fold.val_list, fold.val_list)
    eval_yamls = {name: write_data_yaml(work_dir / f"{fold.name}_{name}.yaml",
                                        fold.train_list, lst)
                  for name, lst in eval_lists.items()}
    primary = next(iter(eval_yamls))
    camera_yamls: dict[str, Path] = {}

    def camera_yamls_get() -> dict[str, Path]:
        """Each evaluation set as the camera feeds the board (camera_view_set)."""
        if not camera_yamls:
            for name, lst in eval_lists.items():
                cam = camera_view_set(lst, args.imgsz, work_dir / "camera_view" / name)
                camera_yamls[name] = write_data_yaml(
                    work_dir / f"{fold.name}_{name}_camera.yaml", cam, cam)
        return camera_yamls
    report = {"folder_id": folder_id, "fold": None if fold.final else index,
              "final": fold.final, "imgsz": args.imgsz,
              "original_weights": str(fold.weights), "recipe": recipe_name(args),
              "n_val": fold.n_val, "metrics_on": primary,
              "n_eval": (fold.eval_info[primary]["n_images"] if fold.final
                         else fold.holdout_info["n_images"]),
              "stages": {},
              # A copy of compression.json, so the Hugging Face index (which
              # stores report.json) carries the settings too.
              "compression": compression}
    # eval_sets marks a final model for compressed_store.py, upload_compressed.py
    # and migrate_compressed.py; a fold's holdout goes under its own key.
    if fold.final:
        report["eval_sets"] = fold.eval_info
    else:
        report["holdout_set"] = fold.holdout_info

    def measure_sets(stage: dict, score, yamls: dict | None = None) -> None:
        """stage["metrics"] on the primary set and, for a final model, every
        set under stage["metrics_by_set"]. `score(yaml)` returns metrics."""
        by_set = {name: score(y) for name, y in (yamls or eval_yamls).items()}
        stage["metrics"] = by_set[primary]
        if fold.final:
            stage["metrics_by_set"] = by_set

    def record(stage: str, weights: Path, **extra) -> None:
        """Cost and, unless --no-eval, mAP of one stage's checkpoint."""
        report["stages"][stage] = {"weights": str(weights), **extra,
                                   "cost": asdict(measure(YOLO(str(weights)), args.imgsz))}
        if not args.no_eval:
            logger.info("Measuring stage '%s' at %d px...", stage, args.imgsz)
            measure_sets(report["stages"][stage], lambda y: evaluate(
                weights, y, args.imgsz, args.device, args.batch, args.workers))

    # "trained": the untouched model at the resolution it was TRAINED at, read
    # from the checkpoint. Without it the table had no row matching the
    # validation people know (compare_models.py, the training logs): "original"
    # is the same model already shrunk to --imgsz.
    # The gap between the two rows is the
    # cost of the resolution; the gap from "original" down is the cost of
    # compressing. Measured BEFORE "original" so the table reads top to bottom.
    train_imgsz = int(train_args.get("imgsz") or 0)
    if train_imgsz and train_imgsz != args.imgsz:
        report["stages"]["trained"] = {
            "cost": asdict(measure(YOLO(str(fold.weights)), train_imgsz))}
        if not args.no_eval:
            logger.info("Measuring the original at its training resolution, %d px...",
                        train_imgsz)
            measure_sets(report["stages"]["trained"], lambda y: evaluate(
                fold.weights, y, train_imgsz, args.device, args.batch, args.workers))

    record("original", fold.weights)
    t0 = time.perf_counter()

    # ---- compress ---------------------------------------------------------
    # Each stage leaves an Ultralytics checkpoint, the input of the next one
    # and, in the end, of the export: the .espdl carries every technique.
    current = teacher
    if args.distill_epochs:
        # Before the student is built: its YAML uses esp-detection's modules,
        # and its checkpoints pickle them.
        espdet.register()
    if args.device == "cpu" and (args.distill_epochs or args.prune or args.quantize == "qat"):
        logger.warning("Training on CPU: fine for a smoke test, far too slow for a real "
                       "run. Use --device 0 on the cluster.")

    if args.distill_epochs:
        current = train_stage(args.student, "distilled", train_yaml, work_dir, args,
                              args.distill_epochs, recipe, teacher=teacher, final=fold.final)
        record("distilled", current, student=str(args.student))

    if args.prune:
        # Han et al.'s cycle, --prune-steps times: prune a share, fine-tune to
        # recover, prune again. Step k reaches k/steps of --prune.
        model = YOLO(str(current))
        pruner = make_pruner(model, args.prune, args.imgsz, args.importance, args.prune_steps,
                             round_to=args.prune_round_to if args.prune_round_to > 1 else None)
        for step in range(1, args.prune_steps + 1):
            prune_step(model, pruner, args.imgsz)
            pruned = work_dir / f"pruned_{step}.pt"
            model.save(str(pruned))
            raw_cost = asdict(measure(model, args.imgsz))
            # Recovery: fine-tune the pruned network as it is, distilling from
            # the original when distillation is part of the recipe.
            name = "pruned" if step == args.prune_steps else f"pruned_{step}"
            current = train_stage(pruned, name, train_yaml, work_dir, args, args.prune_epochs,
                                  recipe, teacher=teacher if args.distill_epochs else None,
                                  final=fold.final)
            record(name, current, ratio=round(args.prune * step / args.prune_steps, 4),
                   step=step, raw_cost=raw_cost)
            if step < args.prune_steps:
                # The next step scores the FINE-TUNED weights. They go back into
                # the same module objects the pruner holds; a strict load also
                # proves the fine-tune kept the pruned architecture.
                model.model.load_state_dict(YOLO(str(current)).model.state_dict())

    compressed_cost = measure(YOLO(str(current)), args.imgsz)
    report["compressed_weights"] = str(current)
    report["compressed_cost"] = asdict(compressed_cost)

    # ---- export -----------------------------------------------------------
    deployable = None
    if args.quantize:
        report["calib_images"] = len(calibration_images(fold, args.calib))
        report["calib_all"] = args.calib is None
        report["runtime"] = "espdl"
        produced = out_dir / "model_int8.espdl"
        graph, kind, info = export_espdl(current, produced, calibration_images(fold, args.calib),
                                         args.imgsz, args.device, args.espdl_precision,
                                         error_report=args.espdl_report,
                                         calib_algorithm=args.espdl_calib)
        report["espdl"] = info
        if args.quantize == "qat":
            # PTQ first, scored: the row QAT has to beat (before the LUT
            # fusion, which finish_espdl() applies to the trained graph). Then QAT from it,
            # and its float control, the same fine-tune without quantization.
            if not args.no_eval:
                report["stages"]["espdl_ptq"] = {"cost": asdict(compressed_cost)}
                measure_sets(report["stages"]["espdl_ptq"], lambda y: evaluate_espdl(
                    graph, kind, current, y, args.imgsz, args.device, args.workers))
            graph, history = qat_espdl(graph, kind, current, fold.train_list, train_yaml,
                                       select_yaml, args.imgsz, args, recipe, work_dir)
            scored = [h for h in history if "mAP50-95" in h]
            report["qat_espdl"] = {
                "epochs": args.qat_epochs, "optimizer": args.qat_optimizer,
                "lr0": args.qat_lr0, "history": history,
                # The epoch the .espdl carries: the best on the fold's
                # validation split, or a final model's last.
                "epoch_kept": (max(scored, key=lambda h: h["mAP50-95"])["epoch"] if scored
                               else len(history)),
                "epochs_from": args.qat_epochs_source}
            if not args.no_eval and not args.no_qat_control:
                # Its epoch chosen as QAT's, then scored on the sets QAT is.
                control, measured, kept = qat_float_control(
                    current, fold.train_list, train_yaml, select_yaml, args.imgsz, args,
                    recipe, eval_yamls)
                stage = {"cost": asdict(compressed_cost), "history": control,
                         "epoch_kept": kept, "metrics": measured[primary]}
                if fold.final:
                    stage["metrics_by_set"] = measured
                report["stages"]["qat_float_control"] = stage
        report["espdl"]["lut_ops"] = finish_espdl(graph, produced, calibration_images(fold, 1)[0],
                                                  args.imgsz, args.device)
        # A diagnostic only: it decides nothing (MLPERF_QUALITY_TARGET's note).
        report["espdl_corr"] = verify_espdl(graph, kind, current, calibration_images(fold, 16),
                                            args.imgsz, args.device)
        # Deployable = the board can run it: written, and it fits the flash.
        size = produced.stat().st_size if produced.exists() else None
        report["deployment"] = {"espdl_bytes": size, "flash_for_model": FLASH_FOR_MODEL,
                                "fits_flash": size is not None and size <= FLASH_FOR_MODEL}
        if size is None:
            logger.error("esp-ppq wrote no .espdl")
        elif size > FLASH_FOR_MODEL:
            logger.error("The .espdl (%s B) does not fit the %s B of flash left for the model",
                         f"{size:,}", f"{FLASH_FOR_MODEL:,}")
        else:
            deployable = produced
        # The board's model, scored on the PC: esp-ppq simulating ESP-DL.
        if not args.no_eval:
            logger.info("Measuring the .espdl itself (esp-ppq simulation) with Ultralytics val()...")
            report["stages"]["espdl"] = {"cost": asdict(compressed_cost)}
            measure_sets(report["stages"]["espdl"], lambda y: evaluate_espdl(
                graph, kind, current, y, args.imgsz, args.device, args.workers))
            if not args.no_camera_eval:
                # The board's view: the same sets as the camera delivers them
                # (QVGA JPEG) and ESP-DL letterboxes them. The float model
                # first, so the drop splits into camera and quantization.
                logger.info("Measuring on the camera's view (QVGA JPEG + ESP-DL letterbox)...")
                cams = camera_yamls_get()
                report["stages"]["original_camera"] = {"weights": str(fold.weights)}
                measure_sets(report["stages"]["original_camera"], lambda y: evaluate(
                    fold.weights, y, args.imgsz, args.device, args.batch, args.workers), cams)
                report["stages"]["espdl_camera"] = {"cost": asdict(compressed_cost)}
                measure_sets(report["stages"]["espdl_camera"], lambda y: evaluate_espdl(
                    graph, kind, current, y, args.imgsz, args.device, args.workers), cams)

    # What was asked for and did not come out. This used to be logged as an
    # ERROR while the run still returned 0: in SLURM the job showed up as
    # COMPLETED and you had to notice by the absence of the files.
    missing: list[str] = []
    if args.quantize and deployable is None:
        size = (report.get("deployment") or {}).get("espdl_bytes")
        missing.append("esp-ppq wrote no .espdl" if size is None else
                       f"the .espdl ({size:,} B) does not fit the {FLASH_FOR_MODEL:,} B of "
                       "flash left for the model")

    report["deployable"] = str(deployable) if deployable else None
    report["missing"] = missing
    # What quantizing cost, reported and never a gate.
    if args.quantize:
        report["quantization_quality"] = quantization_quality(
            report, "pruned" if args.prune else "distilled" if args.distill_epochs
            else "original")
        if report["quantization_quality"] is None:
            logger.warning("No mAP was measured (--no-eval): the .espdl is deployable, but "
                           "what quantizing cost is unknown")

    # The final model: the last stage this recipe measured.
    final_stage = next((s for s in ("espdl", "pruned", "distilled", "original")
                        if report["stages"].get(s, {}).get("metrics")), None)
    artifact = (out_dir / "model_int8.espdl" if final_stage == "espdl"
                else report["stages"].get(final_stage, {}).get("weights"))
    report["final"] = None if final_stage is None else {
        "stage": final_stage, "artifact": str(artifact),
        "metrics": report["stages"][final_stage]["metrics"],
    }

    report["seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- summary ----------------------------------------------------------
    print()
    print(f"{fold.name} — recipe: {recipe_name(args)}")
    header = (f"{'stage':<14}{'px':>5}{'params':>12}{'MMAC':>9}{'int8 MB':>10}"
              f"{'mAP50':>9}{'recall':>9}")
    print(header)
    print("-" * len(header))
    for stage, data in report["stages"].items():
        cost = data.get("cost")
        metrics = data.get("metrics", {})
        px = cost["imgsz"] if cost else "-"
        params = f"{cost['params']:,}" if cost else "-"
        mmac = f"{cost['mmac']:.1f}" if cost else "-"
        size = f"{cost['params'] / 1024 / 1024:.2f}" if cost else "-"
        print(f"{stage:<14}{px:>5}{params:>12}{mmac:>9}{size:>10}"
              f"{metrics.get('mAP50', '-'):>9}{metrics.get('recall', '-'):>9}")
    print("  trained = original at its training resolution; original = the same "
          "weights at --imgsz; pruned_k = after pruning step k and its fine-tune "
          "(pruned = the last step; each records its raw_cost before recovering).")
    print("  Every row uses square letterbox (rect=False), as Ultralytics forces for "
          "exported models and as the board sees the camera; compare_models.py "
          "validates with rect=True, so its numbers differ by a few hundredths.")
    print()
    print_final(report, args)
    print()
    print(budget_report(compressed_cost))
    print()
    print(f"Artifacts in {out_dir}")
    print(f"The original is still intact at {fold.weights}")

    if missing:
        print()
        print("WHAT WAS ASKED FOR WAS NOT COMPLETED:")
        for f in missing:
            print(f"  - {f}")
        print("Check the ERRORs above. The process returns 1 so that SLURM "
              "does not mark it as completed.")
        return 1, report
    return 0, report


if __name__ == "__main__":
    sys.exit(main())

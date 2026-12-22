#!/usr/bin/env python3
"""
The deployment metrics of the compressed models, in Excel. Two modes:

  * Default: the deployment table, in two workbooks joined by the Model and
    .espdl SHA columns: Excel/Compressed/sim_metrics.xlsx, the size and the mAP
    before/after quantization from esp-ppq's SIMULATION on the PC (a
    diagnostic: reported .espdl accuracy comes from --on-device), and
    Excel/Compressed/bench_metrics.xlsx, the latency and memory MEASURED on the board
    (camera benchmark). compare_models.py's counterpart for what runs on the
    ESP32-S3.
  * --on-device: the mAP of the whole deployed pipeline MEASURED on the
    board, image by image (Excel/Compressed/on_device_metrics.xlsx), instead of the table.

Usage examples
--------------
# The table for every compressed model (benchmarks on the board those without a valid bench.json)
python Auxiliar/Compressed/deployment_metrics.py

# Only some models; say what would be measured and how long it would take, changing nothing
python Auxiliar/Compressed/deployment_metrics.py --models "A_PTF_final_*" --dry-run

# Rebuild the workbook from the existing bench.json files, without touching the board
python Auxiliar/Compressed/deployment_metrics.py --no-bench

# Benchmark again even with a valid bench.json (200 frames), on a given port and board,
# then flash the normal sketch back
python Auxiliar/Compressed/deployment_metrics.py --rebench --frames 200 --port COM7 --fqbn "esp32:esp32:XIAO_ESP32S3:PSRAM=opi,PartitionScheme=max_app_8MB" --baud 115200 --restore

# Every model on one common holdout of these groups (float + .espdl evaluated on the PC if needed)
python Auxiliar/Compressed/deployment_metrics.py --holdout-groups A_PTF NA_PTF --holdout-per-source 200 --device 0 --workers 4

# The Simulation sheet's mAP on the report's "test" set instead; another models root and workbooks
python Auxiliar/Compressed/deployment_metrics.py --set test --dir Compressed_models --sim-excel Excel/Compressed/sim_metrics_test.xlsx --bench-excel Excel/Compressed/bench_metrics_test.xlsx

# Also the model alone on the board on 100 images of the common holdout (raw output maps)
python Auxiliar/Compressed/deployment_metrics.py --models "A_PTF_final_640px_*" --holdout-groups A_PTF NA_PTF --raw-maps

# The same on 50 images
python Auxiliar/Compressed/deployment_metrics.py --models "A_PTF_final_640px_*" --holdout-groups A_PTF NA_PTF --raw-maps 50

# --on-device: plan of the whole pipeline on the board, nothing flashed
python Auxiliar/Compressed/deployment_metrics.py --models "A_PTF_final_640px_*" --holdout-groups A_PTF NA_PTF --on-device --dry-run

# --on-device with the float reference on the camera view, then flash the normal sketch back
python Auxiliar/Compressed/deployment_metrics.py --models "A_PTF_final_640px_*" --holdout-groups A_PTF NA_PTF --on-device --float --restore

# --on-device on another holdout of the same models: reuse the images their other
# caches already measured (same .espdl and settings), measure the rest, and measure
# 30 of the reused ones again to check the board answers the same
python Auxiliar/Compressed/deployment_metrics.py --models "A_PTF_final_640px_*" --holdout-groups A_PTF NA_PTF --on-device --float --reuse-images --reuse-verify 30 --restore

# --on-device on a fixed subset of 100 images, JPEG quality 80, no PC simulation, no camera benchmark
python Auxiliar/Compressed/deployment_metrics.py --models A_PTF_final_640px_PTQ_KD --holdout-groups A_PTF NA_PTF --on-device --images 100 --jpeg-quality 80 --no-sim --no-bench

Notes
-----
--raw-maps and --on-device need --holdout-groups; --on-device needs --models
and cannot be combined with --raw-maps; --images, --jpeg-quality, --no-sim
and --float only go with --on-device (--float is skipped, with a note, unless
--jpeg-quality is 90, the default); --no-bench and --rebench exclude each other; --frames takes 1..500.

The deployment table
--------------------

For each compressed model under Compressed_models/<base>/<model>/:

  1. On the board (the slow part): if it has no valid bench.json, flash the
     sketch in benchmark mode with that model and read the result, as
     deploy_to_arduino.py --model NAME --upload --bench N does. One model
     takes the compile and upload (a few minutes) plus N frames at its
     latency: ~25 min for 640 px PTQ at 100 frames (14.8 s/frame). A
     bench.json is reused when it measured this same .espdl (SHA-256, or the
     size for one written before the SHA was stored) with at least N frames;
     --rebench measures again anyway. A model that does not fit the flash
     is not flashed.
  2. From report.json (compress_model.py): the .espdl's size, whether it fits,
     and the mAP of the float weights it was quantized from and of the .espdl
     (esp-ppq simulating ESP-DL) on the same images, on every evaluation set
     the report has. A model compressed with --no-eval has no mAP there.
  3. With --holdout-groups, on ONE common holdout for every selected model,
     so they compare with one another: the images of the shared pool that no
     fold of those groups trained or validated on (compare_models.py's
     build_holdout, same seed and --holdout-per-source cap), and that no
     selected model's base saw either (a final's train_full.txt, a fold's
     train and val split), as compare_models.py --finals does. Like there, its
     ID depends on which models take part: select every model you will
     compare in one call. With a single final and the groups it was
     compressed with, it is the very holdout compress_model.py --final built
     (same ID), and the report's mAP is reused. Otherwise the float weights
     the .espdl was quantized from and the .espdl (esp-ppq simulating
     ESP-DL, as compress_model.py does) are evaluated here on the PC, and the
     result is cached in the model folder (common_holdout.json, by holdout ID
     and .espdl SHA-256). That needs the float weights on this machine: the
     base model's best.pt for PTQ, work/ of the model folder for pruning or
     distillation (upload_compressed.py --no-work leaves it out).
  4. With --raw-maps N, the model alone on the board, on N images of the
     common holdout (default 100, seed 0): the PC sends each int8 input
     tensor, preprocessed as the esp-ppq simulation receives it, the board
     runs Model::run() and sends its raw output maps back, and val() scores
     them; the same N images go through the simulation, and the largest
     difference between the maps is kept in LSB. Cached in on_device.json; it
     fills the Simulation sheet's "Raw maps" columns.

Two workbooks, apart because one is simulated on the PC and the other
measured on the board; their rows join by Model (and .espdl SHA, the first
16 hex digits of the file each row describes):

  * --sim-excel (default Excel/Compressed/sim_metrics.xlsx), the PC simulation:
      - Simulation: one row per model: size, whether it fits the flash, mAP50
        and mAP50-95 before/after on the common holdout with
        --holdout-groups, else on the set the report is measured on (--set
        picks another), precision, recall and the --raw-maps columns.
      - Quality: one row per (model, evaluation set, view): every set the
        report has (and "common_holdout"), the dataset images and, when
        measured, the camera's view.
  * --bench-excel (default Excel/Compressed/bench_metrics.xlsx), the camera benchmark on
    the board:
      - Bench: one row per model: size, internal RAM and PSRAM, the latency
        of the whole frame (median, p95, mean, sd) and of the inference alone
        (median, p95), with FPS = 1000 / frame median.
      - Latency: one row per (model, stage) of the benchmark: camera wait,
        decode + preprocess, run, postprocess and the whole frame.

A row is replaced when its model is processed again; the rows of models not
processed in this run (or no longer on disk) are kept, so rows of different
runs can be on different sets: the Eval set ID column says which, and a
warning names a workbook whose Simulation rows mix them. Close the workbooks
in Excel before running: an open file cannot be written.

The board stays in benchmark or evaluation mode after measuring; --restore
flashes the normal sketch (camera server) with the last model flashed in the
run, and leaves the board alone if nothing was flashed.

The whole pipeline on the board (--on-device)
---------------------------------------------

What runs where, for each image of the common holdout (--holdout-groups, the
same one as the table's; --images N takes a fixed random subset of it):

  * PC (the only simulated step): the camera's capture. The image is fitted
    inside QVGA and JPEG-encoded (board_check.to_camera_jpeg, --jpeg-quality),
    as the OV2640 would deliver it.
  * Board, everything else, exactly as deployed: the JPEG is sent over USB
    (ship_detector.ino built with EVAL_SERIAL), decoded with ESP-DL's
    sw_decode_jpeg, letterboxed and quantized by ImagePreprocessor, run by
    Model::run() and postprocessed by the sketch's own decoder (YOLO26: top-k,
    no NMS; ESPDet: ESPDetPostProcessor with NMS). The board answers with its
    detections, in the JPEG's pixels, and the time of each stage (esp_timer).
  * PC: the mAP of those detections against the labels, with Ultralytics'
    own matching (DetectionValidator.match_predictions, reproduced) and its
    ap_per_class, so mAP50 and mAP50-95 mean what they mean in val(). The
    board keeps, for this, what val() keeps: confidence >= 0.001, at most 300
    boxes, NMS IoU 0.7 for ESPDet (EVAL_CONF, EVAL_MAX_DET, EVAL_NMS_IOU).

Also, per model:

  * Model::test() (the .espdl's stored test input, run at boot) and the
    model's memory as ESP-DL reports it, asked to the board (INFO).
  * The same JPEGs through the PC's replica of that pipeline (OpenCV decode,
    board_check's ImagePreprocessor replica, esp-ppq's simulation, the same
    decoder), unless --no-sim: the simulated mAP on the very same images and
    how many images got the same detections. It runs while the board works.
  * The camera benchmark, as for the table (bench.json, --frames frames of
    the real camera), unless --no-bench or a valid bench.json exists.
  * With --float, the float weights each .espdl was quantized from, on the
    same images seen the same way (compress_model.camera_view_set: QVGA JPEG
    + ESP-DL letterbox, PNG at the model's size), scored on the PC by val().
    It is the "before" that matches this "after"; the dataset-view mAP of
    the thesis' other tables used Ultralytics' own letterbox instead.

Each image is appended to <model>/on_device/<holdout>_q<quality>_n<images>.jsonl
as soon as the board answers: an interrupted run resumes where it stopped
(the file is restarted only if the .espdl or the settings changed).

With --reuse-images, a holdout measured for the first time starts from the
images the model's other caches already measured with the same .espdl and
settings (same SHA-256, JPEG quality, confidence, boxes and NMS IoU): each
image is measured on its own and the board is deterministic, so the answer
does not depend on which holdout the image is in. --reuse-verify of them
(20, a fixed draw) are measured again; how many came back identical goes to
the summary ("reuse") and the Notes column, with a warning if any did not.
Each reused record keeps the file it came from ("reused_from"). Made for the
switch from the PC's Windows-ordered holdout 65d366efba4c to the cluster's
0a76cfbeec34 (2026-11-23): 648 of their 665 images are shared. What the
board said to INFO goes to <...>_info.json, so a run with every image
already measured, which never touches the board, keeps Model::test()'s
verdict. The summary goes to <model>/on_device/<...>_summary.json and to one
row per model and image set (holdout, images, JPEG quality) of the
workbook's sheet OnDevice (default Excel/Compressed/on_device_metrics.xlsx; --excel
picks another). Every holdout lives in that one workbook: measuring a model
on another holdout adds its row and keeps the earlier ones, so the Holdout ID
column says which rows compare (rows measured on another .espdl than the
model's current one are dropped as stale).

95% intervals: the board's mAP50 and mAP50-95 of each model, the board minus
the simulation, and (sheet OnDevicePairs) the difference between every two
models measured on the same images in one call (select together the models
you compare, as for the common holdout). They come from a bootstrap
that resamples whole groups of images (the frames of one video scene, or one
photo and its augmented copies: dataset_names.get_base_image_id) within each
source, BOOT_N times, and takes the 2.5 and 97.5 percentiles. Groups, not
images, because frames of one scene are not independent cases: resampling
images would give intervals that are too narrow. Within each source, because
the holdout takes a fixed number of images per source. Every model is
resampled with the same draws, so the differences are paired. A source with a
single group (one scene) always comes in whole, so the interval cannot see
how much another scene of that source would have changed the result.

A board that stops answering (no byte in 120 s, or a reply unfinished after
300 s) is reset and the image sent again, ATTEMPTS tries in all; the error
shows the board's last lines (a panic, a reboot). If the reset does not bring
it back, the evaluation build is flashed again. When an image still fails,
that model is left unfinished (run the same command again to resume it) and
the next one starts.

Time: the board's inference per image, ~0.2 s of transfer and the flashes
(two per model, a few minutes each). --dry-run says it.
The intervals add ~15-30 s per model on the PC.
"""

import argparse
import fnmatch
import hashlib
import json
import logging
import math
import random
import re
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import serial
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "Models"))  # compare_models
import board_check as bc  # noqa: E402
import compressed_store as store  # noqa: E402
import deploy_to_arduino as deploy  # noqa: E402
from compress_model import (CACHE_DIR, FLASH_FOR_MODEL, MLPERF_QUALITY_TARGET,  # noqa: E402
                            MODELS_DIR, OUTPUT_DIR, ModelCost, write_data_yaml)
import dataset_names as dn  # noqa: E402  (Trainings/, on sys.path through compress_model)
from project_paths import EXCEL_COMPRESSED_DIR  # noqa: E402  (Trainings/, as above)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stderr)])
logger = logging.getLogger(__name__)

#: Workbooks of the table: the mAP simulated on the PC, and the latency and
#: memory measured on the board (camera benchmark).
SIM_EXCEL = EXCEL_COMPRESSED_DIR / "sim_metrics.xlsx"
BENCH_EXCEL = EXCEL_COMPRESSED_DIR / "bench_metrics.xlsx"
#: Workbook of --on-device.
PIPELINE_EXCEL = EXCEL_COMPRESSED_DIR / "on_device_metrics.xlsx"
DEFAULT_FRAMES = 100
#: Images of the common holdout a bare --raw-maps measures on the board.
RAW_MAPS_IMAGES = 100
#: Compile + upload + boot, for the time estimate only.
FLASH_S = 300
BENCH_STAGES = [("camera_wait", "Camera wait"), ("decode_preprocess", "Decode + preprocess"),
                ("run", "Inference (run)"), ("postprocess", "Postprocess"),
                ("pipeline", "Whole frame")]
STATS = ["p50", "p95", "mean", "sd", "min", "max"]

# Each sheet: its columns as (header, key, number format), and the key
# columns that order its rows. Rows are replaced per model: every row of a
# model processed again is dropped and written anew (save()).
SIMULATION = [
    ("Model", "model", None), ("Base", "base", None), ("Recipe", "recipe", None),
    ("Image size (px)", "imgsz", "0"),
    ("Eval set", "set", None), ("Eval set ID", "set_id", None), ("Images", "images", "0"),
    ("Holdout groups", "groups", None), (".espdl (KB)", "kb", "0"), ("Fits flash", "fits", None),
    ("mAP50 float", "m50_float", "0.0000"), ("mAP50 .espdl", "m50_espdl", "0.0000"),
    ("mAP50 drop", "m50_drop", "0.0000"),
    ("mAP50-95 float", "m95_float", "0.0000"), ("mAP50-95 .espdl", "m95_espdl", "0.0000"),
    ("mAP50-95 drop", "m95_drop", "0.0000"), ("mAP50-95 kept", "m95_kept", "0.0%"),
    ("MLPerf 99%", "mlperf", None),
    ("Precision .espdl", "precision", "0.0000"), ("Recall .espdl", "recall", "0.0000"),
    ("Raw maps: images", "board_n", "0"),
    ("Raw maps: mAP50 board", "m50_board", "0.0000"),
    ("Raw maps: mAP50-95 board", "m95_board", "0.0000"),
    ("Raw maps: mAP50 sim", "m50_sim", "0.0000"),
    ("Raw maps: mAP50-95 sim", "m95_sim", "0.0000"),
    ("Raw maps: max diff (LSB)", "lsb_max", "0"),
    ("Raw maps: s/image", "board_s", "0.0"),
    ("Compressed", "compressed", None),
    ("Commit", "commit", None), (".espdl SHA", "sha", None), ("Notes", "notes", None),
    ("Updated", "updated", None),
]
BENCH = [
    ("Model", "model", None), ("Base", "base", None), ("Recipe", "recipe", None),
    ("Image size (px)", "imgsz", "0"), (".espdl (KB)", "kb", "0"), ("Fits flash", "fits", None),
    ("Internal RAM (KB)", "ram_kb", "0"), ("PSRAM (KB)", "psram_kb", "0"),
    ("Frame median (ms)", "frame_p50", "0.0"), ("Frame p95 (ms)", "frame_p95", "0.0"),
    ("Frame mean (ms)", "frame_mean", "0.0"), ("Frame sd (ms)", "frame_sd", "0.0"),
    ("Inference median (ms)", "run_p50", "0.0"), ("Inference p95 (ms)", "run_p95", "0.0"),
    ("FPS", "fps", "0.000"), ("Frames", "frames", "0"), ("Runtime", "runtime", None),
    ("Benchmarked", "measured", None), (".espdl SHA", "sha", None), ("Notes", "notes", None),
    ("Updated", "updated", None),
]
QUALITY = [
    ("Model", "model", None), ("Eval set", "set", None), ("View", "view", None),
    ("Eval set ID", "set_id", None), ("Images", "images", "0"),
    ("Float stage", "reference", None),
    ("mAP50 float", "m50_float", "0.0000"), ("mAP50 .espdl", "m50_espdl", "0.0000"),
    ("mAP50 drop", "m50_drop", "0.0000"), ("mAP50 kept", "m50_kept", "0.0%"),
    ("mAP50-95 float", "m95_float", "0.0000"), ("mAP50-95 .espdl", "m95_espdl", "0.0000"),
    ("mAP50-95 drop", "m95_drop", "0.0000"), ("mAP50-95 kept", "m95_kept", "0.0%"),
    ("MLPerf 99%", "mlperf", None), ("Updated", "updated", None),
]
LATENCY = ([("Model", "model", None), ("Stage", "stage", None)]
           + [(f"{s} (ms)", s, "0.00") for s in STATS]
           + [("Frames", "frames", "0"), ("Runtime", "runtime", None),
              ("Benchmarked", "measured", None), ("Updated", "updated", None)])
#: The sheets of each workbook of the table.
SIM_SHEETS = {"Simulation": (SIMULATION, ("model",)),
              "Quality": (QUALITY, ("model", "set", "view"))}
BENCH_SHEETS = {"Bench": (BENCH, ("model",)),
                "Latency": (LATENCY, ("model", "stage"))}

#: Excel format of a difference: its sign always shown.
SIGNED = "+0.0000;-0.0000;0.0000"

#: Sheet OnDevice (--on-device): one row per model and image set (holdout,
#: images, JPEG quality), sorted by holdout.
PIPELINE_COLUMNS = [
    ("Model", "model", None), ("Recipe", "recipe", None), ("Image size (px)", "imgsz", "0"),
    ("Holdout ID", "holdout", None), ("Images", "images", "0"),
    ("JPEG quality", "jpeg_quality", "0"), ("Model::test()", "model_test", None),
    (".espdl (KB)", "kb", "0"), (".espdl SHA-256", "sha", None),
    ("Internal RAM (KB)", "ram_kb", "0"), ("PSRAM (KB)", "psram_kb", "0"),
    ("mAP50 board", "m50_board", "0.0000"),
    ("mAP50 board 95% CI low", "m50_board_lo", "0.0000"),
    ("mAP50 board 95% CI high", "m50_board_hi", "0.0000"),
    ("mAP50-95 board", "m95_board", "0.0000"),
    ("mAP50-95 board 95% CI low", "m95_board_lo", "0.0000"),
    ("mAP50-95 board 95% CI high", "m95_board_hi", "0.0000"),
    ("Precision board", "p_board", "0.0000"), ("Recall board", "r_board", "0.0000"),
    ("mAP50 sim (same JPEGs)", "m50_sim", "0.0000"),
    ("mAP50-95 sim (same JPEGs)", "m95_sim", "0.0000"),
    ("mAP50 board - sim", "d50_sim", SIGNED),
    ("mAP50 board - sim 95% CI low", "d50_sim_lo", SIGNED),
    ("mAP50 board - sim 95% CI high", "d50_sim_hi", SIGNED),
    ("Images with identical detections", "identical", "0.0%"),
    ("mAP50 float (camera view)", "m50_float", "0.0000"),
    ("mAP50-95 float (camera view)", "m95_float", "0.0000"),
    ("Frame median (ms)", "frame_p50", "0.0"), ("Frame p95 (ms)", "frame_p95", "0.0"),
    ("Inference median (ms)", "run_p50", "0.0"), ("Inference p95 (ms)", "run_p95", "0.0"),
    ("Decode + preprocess median (ms)", "dec_p50", "0.0"), ("Postprocess median (ms)", "post_p50", "0.0"),
    ("Camera bench frame median (ms)", "bench_p50", "0.0"),
    ("Camera bench frame p95 (ms)", "bench_p95", "0.0"), ("Camera bench frames", "bench_n", "0"),
    ("Board hours", "hours", "0.00"), ("Notes", "notes", None), ("Updated", "updated", None),
]

#: Sheet OnDevicePairs: board mAP of model A minus model B, on the same images.
PAIR_COLUMNS = [
    ("Model A", "model", None), ("Model B", "model_b", None), ("Holdout ID", "holdout", None),
    ("Images", "images", "0"), ("JPEG quality", "jpeg_quality", "0"),
    ("mAP50 board A", "m50_a", "0.0000"), ("mAP50 board B", "m50_b", "0.0000"),
    ("mAP50 A - B", "d50", SIGNED), ("mAP50 A - B 95% CI low", "d50_lo", SIGNED),
    ("mAP50 A - B 95% CI high", "d50_hi", SIGNED),
    ("mAP50: interval excludes 0", "d50_excl", None),
    ("mAP50-95 board A", "m95_a", "0.0000"), ("mAP50-95 board B", "m95_b", "0.0000"),
    ("mAP50-95 A - B", "d95", SIGNED), ("mAP50-95 A - B 95% CI low", "d95_lo", SIGNED),
    ("mAP50-95 A - B 95% CI high", "d95_hi", SIGNED),
    ("mAP50-95: interval excludes 0", "d95_excl", None),
    ("A .espdl SHA-256", "sha_a", None), ("B .espdl SHA-256", "sha_b", None),
    ("Updated", "updated", None),
]

THIN = Side(style="thin")
THICK = Side(style="thick")
HEADER_FONT = Font(bold=True)
HEADER_FILL = PatternFill("solid", start_color="D9D9D9")


def parse_args(argv=None):
    """Command-line arguments, with the default workbook of the chosen mode."""
    p = argparse.ArgumentParser(description="Deployment metrics of the compressed models: the "
                                            "deployment table, or with --on-device the mAP of "
                                            "the whole pipeline measured on the ESP32-S3")
    p.add_argument("--models", nargs="+", metavar="PATTERN",
                   help="Model folder names or shell patterns (A_PTF_final_*); default: all "
                        "(--on-device needs them)")
    p.add_argument("--dir", type=Path, default=OUTPUT_DIR, help="Compressed models root")
    p.add_argument("--excel", type=Path, default=PIPELINE_EXCEL,
                   help=f"Workbook of --on-device (default {PIPELINE_EXCEL.name})")
    p.add_argument("--sim-excel", type=Path, default=SIM_EXCEL,
                   help=f"Workbook of the table's PC simulation (default {SIM_EXCEL.name})")
    p.add_argument("--bench-excel", type=Path, default=BENCH_EXCEL,
                   help=f"Workbook of the table's board benchmark (default {BENCH_EXCEL.name})")
    p.add_argument("--frames", type=int, default=DEFAULT_FRAMES,
                   help="Benchmark frames per model (default 100, for a meaningful p95)")
    p.add_argument("--set", default=None,
                   help="Evaluation set of the Simulation sheet's mAP (holdout, test); "
                        "default: the common holdout with --holdout-groups, else the one "
                        "each report is measured on (metrics_on)")
    p.add_argument("--holdout-groups", nargs="+", default=None, metavar="GROUP",
                   help="Measure every selected model on one common holdout: images no fold "
                        "of these groups (as compress_model.py / compare_models.py) and no "
                        "selected model's base saw")
    p.add_argument("--holdout-per-source", type=int, default=200,
                   help="Holdout images per source, as compress_model.py (default 200)")
    p.add_argument("--device", default="cpu", help="Device for the evaluation on the PC")
    p.add_argument("--workers", type=int, default=0, help="Dataloader workers of val()")
    p.add_argument("--raw-maps", type=int, nargs="?", const=RAW_MAPS_IMAGES, default=0,
                   metavar="N",
                   help=f"Also run the model alone on the board on N images of the common "
                        f"holdout (default N: {RAW_MAPS_IMAGES}; needs --holdout-groups): the "
                        "PC sends each input tensor, the board returns its raw output maps, and "
                        "the same N images go through the esp-ppq simulation to compare (mAP "
                        "and largest difference in LSB). About the model's inference time per "
                        "image plus the transfer")
    pipe = p.add_argument_group("the whole pipeline on the board (--on-device)")
    pipe.add_argument("--on-device", action="store_true",
                      help="Instead of the table, measure the mAP of the whole deployed pipeline "
                           "on the board, image by image (needs --models and --holdout-groups): "
                           "the PC sends each image as the camera's JPEG, the board decodes, "
                           "preprocesses, runs and postprocesses it. Hours per model; an "
                           "interrupted run resumes where it stopped")
    pipe.add_argument("--images", type=int, default=0,
                      help="Measure a fixed random subset of this many holdout images (0: all)")
    pipe.add_argument("--jpeg-quality", type=int, default=90,
                      help="Quality of the simulated camera JPEG (90, as compress_model.py's "
                           "camera view; --float needs 90)")
    pipe.add_argument("--no-sim", action="store_true",
                      help="Skip the PC simulation of the same JPEGs")
    pipe.add_argument("--reuse-images", action="store_true",
                      help="Start a holdout's measurement from the images another holdout's "
                           "cache of the same model already measured with the same .espdl and "
                           "settings (same .espdl and JPEG, same answer: the board is "
                           "deterministic); --reuse-verify of them are measured again to show it")
    pipe.add_argument("--reuse-verify", type=int, default=REUSE_VERIFY, metavar="N",
                      help="With --reuse-images: how many of the reused images are measured "
                           f"again and compared with the reused answer (default {REUSE_VERIFY})")
    pipe.add_argument("--float", action="store_true",
                      help="Also score, on the PC, the float weights each .espdl comes from on "
                           "the same images seen the same way")
    bench = p.add_mutually_exclusive_group()
    bench.add_argument("--no-bench", action="store_true",
                       help="Skip the camera benchmark: the latency comes from the existing "
                            "bench.json")
    bench.add_argument("--rebench", action="store_true",
                       help="Measure on the board even when a valid bench.json exists")
    p.add_argument("--dry-run", action="store_true",
                   help="Say what would be measured and how long it would take; change nothing")
    p.add_argument("--restore", action="store_true",
                   help="At the end, flash the normal sketch with the last model flashed "
                        "in this run (nothing if the board was not flashed)")
    p.add_argument("--port", help="Serial port (default: the only board connected)")
    p.add_argument("--fqbn", default=deploy.DEFAULT_FQBN)
    p.add_argument("--baud", type=int, default=115200)
    args = p.parse_args(argv)
    # --excel used to name the table's single workbook too: say where it went.
    if not args.on_device and args.excel != PIPELINE_EXCEL:
        p.error("--excel is the --on-device workbook; the table writes --sim-excel and "
                "--bench-excel")
    return args


# ---------------------------------------------------------------------------
# Models and their files
# ---------------------------------------------------------------------------

def read_json(path: Path) -> dict | None:
    """The JSON file's content, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def select(root: Path, patterns: list[str] | None) -> list[Path]:
    """Model folders with a report.json, in the order the patterns name them."""
    legacy = store.legacy_dirs(root)
    if legacy:
        logger.warning(f"{len(legacy)} model folder(s) straight in {root} are skipped: run "
                       "migrate_compressed.py --apply")
    folders = [d for d in store.model_dirs(root) if (d / "report.json").exists()]
    if not patterns:
        return sorted(folders, key=lambda d: (store.model_base(d), d.name))
    chosen = []
    for pattern in patterns:
        hits = sorted(d for d in folders if fnmatch.fnmatch(d.name, pattern) and d not in chosen)
        if not hits:
            logger.warning(f"No compressed model matches {pattern!r} in {root}")
        chosen += hits
    return chosen


def artifact_of(folder: Path) -> Path | None:
    """The model folder's .espdl, or None."""
    found = sorted(p for p in folder.glob("*") if p.suffix in deploy.BOARD_FORMATS)
    return found[0] if found else None


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    h =hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bench_status(folder: Path, artifact: Path, frames: int) -> tuple[dict | None, str | None]:
    """(bench.json, None) when it measured this .espdl with >= `frames` frames,
    else (it or None, why it must be measured again)."""
    bench = read_json(folder / "bench.json")
    if not bench:
        return None, "no bench.json"
    if bench.get("artifact_sha256"):
        if bench["artifact_sha256"] != sha256(artifact):
            return bench, "the .espdl changed since it was measured"
    elif bench.get("artifact_bytes") != artifact.stat().st_size:
        return bench, "the .espdl changed since it was measured (size)"
    if (bench.get("frames") or 0) < frames:
        return bench, f"measured with {bench.get('frames')} frames, {frames} asked"
    return bench, None


def estimate_s(report: dict, frames: int) -> float:
    """Rough seconds to flash and benchmark one model (compress_model's cost model)."""
    cost = report.get("compressed_cost")
    frame_s = ModelCost(**cost).frame_ms()[1] / 1000 if cost else 3.0
    return FLASH_S + (frames + 3) * frame_s


def fits(report: dict, artifact: Path) -> bool:
    """Whether the .espdl fits the flash: the report's verdict, else its size."""
    dep =report.get("deployment") or {}
    if "fits_flash" in dep:
        return bool(dep["fits_flash"])
    return artifact.stat().st_size <= FLASH_FOR_MODEL


# ---------------------------------------------------------------------------
# On the board
# ---------------------------------------------------------------------------

def run_bench(name: str, args) -> bool:
    """Flash `name` in benchmark mode and write its bench.json (deploy_to_arduino)."""
    argv = ["--model", name, "--models-dir", str(args.dir), "--upload",
            "--bench", str(args.frames), "--fqbn", args.fqbn, "--baud", str(args.baud)]
    if args.port:
        argv += ["--port", args.port]
    try:
        return deploy.main(argv) == 0
    except SystemExit as e:
        logger.error(f"{name}: {e}")
        return False


def restore(name: str, args) -> None:
    """Flash the normal sketch (camera server) with `name` (deploy_to_arduino)."""
    logger.info(f"Flashing the normal sketch (camera server) with {name}...")
    argv = ["--model", name, "--models-dir", str(args.dir), "--upload", "--fqbn", args.fqbn]
    if args.port:
        argv += ["--port", args.port]
    try:
        deploy.main(argv)
    except SystemExit as e:
        logger.error(f"Could not restore the normal sketch: {e}")


# ---------------------------------------------------------------------------
# Common holdout (--holdout-groups)
# ---------------------------------------------------------------------------

COMMON = "common_holdout"
COMMON_CACHE = "common_holdout.json"


def base_images(folder: Path) -> set[Path]:
    """Images the model's base saw: a final's train_full.txt, a fold's train
    and val split (compression.json base_model)."""
    import compare_models as cmpm
    import model_store as ms

    comp = read_json(folder / "compression.json") or {}
    base = comp.get("base_model") or {}
    run = base.get("run")
    if not run:
        raise SystemExit(f"{folder.name}: compression.json names no base model, so its "
                         "training images cannot be kept out of the common holdout")
    if base.get("final"):
        return set(cmpm.check_finals([run], str(MODELS_DIR))[0]["images"])
    run_dir = ms.run_dir(run, MODELS_DIR)
    return {Path(p) for key in ("train", "val")
            for p in cmpm.read_split(run_dir, int(base.get("fold") or 0), key)}


def common_holdout(folders: list[Path], args) -> dict:
    """The holdout every selected model is measured on: {id, description,
    n_images, groups, yaml}. Built with compare_models.py's own functions."""
    import compare_models as cmpm

    groups = cmpm.find_groups(MODELS_DIR)
    compared = cmpm.check_models([(mid, MODELS_DIR / g / mid) for g in args.holdout_groups
                                  for mid in cmpm.resolve_group(groups, g)])
    used = set().union(*(base_images(d) for d in folders))
    built, why = cmpm.build_holdout(compared, args.holdout_per_source, used)
    if built is None:
        raise SystemExit(f"No common holdout for {', '.join(args.holdout_groups)}: {why}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    txt = CACHE_DIR / f"common_holdout_{built['id']}.txt"
    txt.write_text("\n".join(built["images"]) + "\n", encoding="utf-8")
    logger.info(f"Common holdout {built['id']}: {built['description']}")
    return {"id": built["id"], "description": built["description"], "images": built["images"],
            "n_images": len(built["images"]), "groups": " ".join(args.holdout_groups),
            "yaml": write_data_yaml(CACHE_DIR / f"common_holdout_{built['id']}.yaml", txt)}


def local_file(raw: str | None, folder: Path) -> Path | None:
    """A path a report recorded, on this machine: as written, inside this
    model folder (work/...), or under this project's Trained_models/."""
    if not raw:
        return None
    path = Path(raw)
    if path.exists():
        return path
    parts = Path(raw.replace("\\", "/")).parts
    for anchor, root in ((folder.name, folder), ("Trained_models", MODELS_DIR)):
        if anchor in parts:
            local = root.joinpath(*parts[parts.index(anchor) + 1:])
            if local.exists():
                return local
    return None


def compare(ref: dict, got: dict) -> dict:
    """As compress_model.quantization_quality compares two stages."""
    row = {}
    for k in ("mAP50", "mAP50-95"):
        row[k] = {"float": ref[k], "espdl": got[k], "drop": round(ref[k] - got[k], 4),
                  "kept": round(got[k] / ref[k], 4) if ref[k] else None}
    kept = row["mAP50-95"]["kept"]
    row["meets_mlperf_99pct"] = None if kept is None else kept >= MLPERF_QUALITY_TARGET
    return row


def on_common(folder: Path, artifact: Path, report: dict, holdout: dict) -> tuple[dict, str]:
    """(float and .espdl metrics on the common holdout, or {}, where they came
    from): the report when it measured this very set, the cache, or measured now."""
    for name, info in (report.get("eval_sets") or {}).items():
        if isinstance(info, dict) and info.get("id") == holdout["id"]:
            row = (quality_of(report).get("sets") or {}).get(name)
            got = espdl_metrics(report, name)
            if row and got:
                ref = {k: row[k]["float"] for k in ("mAP50", "mAP50-95")}
                return {"float": ref, "espdl": got}, f"report.json ({name})"
    cache = read_json(folder / COMMON_CACHE) or {}
    sha = sha256(artifact)
    hit = cache.get(holdout["id"])
    if hit and hit.get("espdl_sha256") == sha:
        return hit, "common_holdout.json"
    return {}, "to measure"


def measure_common(folder: Path, artifact: Path, report: dict, holdout: dict,
                   args) -> tuple[dict, str | None]:
    """Evaluate the float weights and the .espdl on the common holdout; cache it."""
    from compress_model import evaluate, evaluate_espdl
    from esp_ppq.api import load_native_graph

    weights = local_file(report.get("compressed_weights"), folder)
    if weights is None:
        return {}, (f"float weights not on this machine ({report.get('compressed_weights')}): "
                    "no mAP on the common holdout")
    native = artifact.with_suffix(".native")
    if not native.exists():
        return {}, f"no {native.name}: the .espdl cannot be simulated"
    kind = (report.get("espdl") or {}).get("head") or deploy.read_espdl(artifact)["head"]
    imgsz = int(report.get("imgsz") or 0)
    t0 = time.time()
    logger.info(f"{folder.name}: float weights on the common holdout ({holdout['n_images']} "
                f"images, {imgsz} px)...")
    ref = evaluate(weights, holdout["yaml"], imgsz, args.device, 8, args.workers)
    logger.info(f"{folder.name}: the .espdl (esp-ppq simulation) on the common holdout...")
    got = evaluate_espdl(load_native_graph(str(native)), kind, weights, holdout["yaml"],
                         imgsz, args.device, args.workers)
    result = {"float": ref, "espdl": got, "espdl_sha256": sha256(artifact),
              "float_weights": str(weights), "description": holdout["description"],
              "groups": holdout["groups"], "measured": datetime.now().isoformat(timespec="seconds"),
              "seconds": round(time.time() - t0, 1)}
    cache = read_json(folder / COMMON_CACHE) or {}
    cache[holdout["id"]] = result
    (folder / COMMON_CACHE).write_text(json.dumps(cache, indent=2), encoding="utf-8")
    logger.info(f"{folder.name}: mAP50 {ref['mAP50']} -> {got['mAP50']}, mAP50-95 "
                f"{ref['mAP50-95']} -> {got['mAP50-95']} ({fmt_s(result['seconds'])})")
    return result, None


# ---------------------------------------------------------------------------
# The model alone on the board (--raw-maps)
# ---------------------------------------------------------------------------

#: --raw-maps results. Named when the flag was --on-device; the name is kept so
#: what was cached before still counts.
ON_DEVICE_CACHE = "on_device.json"
#: Seed of the fixed subsets of the common holdout (--raw-maps N, --images N).
SUBSET_SEED = 0


def fixed_subset(images: list[str], n: int) -> list[str]:
    """A fixed random subset of `n` images (all of them for n = 0 or n >= len)."""
    if not n or n >= len(images):
        return list(images)
    return sorted(random.Random(SUBSET_SEED).sample(list(images), n))


def board_subset(holdout: dict, n: int) -> tuple[Path, list[str]]:
    """A fixed subset of `n` images of the common holdout, as a data YAML."""
    chosen = fixed_subset(holdout["images"], n)
    txt = CACHE_DIR / f"common_holdout_{holdout['id']}_board{len(chosen)}.txt"
    txt.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    return write_data_yaml(txt.with_suffix(".yaml"), txt), chosen


class BoardError(RuntimeError):
    """The board stopped answering, or answered something else. The message
    carries its last lines: a panic or a reboot shows there."""


class Board:
    """The board in serial evaluation mode (ship_detector.ino, EVAL_SERIAL).

    Every wait is bounded and ends in BoardError: a read after `timeout_s`
    without a byte, a write after WRITE_TIMEOUT_S, a whole reply after
    `reply_s` (a board that keeps printing, e.g. rebooting in a loop, never
    goes silent). On 2026-11-21 a board that stopped in the middle of a reply
    left the --on-device evaluation waiting 7.5 h for an EVAL_END that never
    came.
    """

    #: kEvalChunk in ship_detector.ino.
    CHUNK = 8192
    #: Seconds a read waits for the board's next byte.
    timeout_s = 60
    #: Seconds a whole reply may take (the slowest model here runs ~15 s).
    reply_s = 300
    WRITE_TIMEOUT_S = 30

    def __init__(self, port: str, baud: int, input_bytes: int):
        """Open `port` without resetting the board and wait for EVAL_READY."""
        import serial
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate = port, baud
        self.ser.write_timeout = self.WRITE_TIMEOUT_S
        # DTR/RTS low: opening the port must not reset the ESP32-S3 into its bootloader.
        self.ser.dtr = self.ser.rts = False
        self.input_bytes = input_bytes
        self.tail = deque(maxlen=20)       # the board's last lines, for the error messages
        try:
            self._connect()
        except (BoardError, serial.SerialException) as e:
            raise SystemExit(str(e)) from None

    def _connect(self) -> None:
        """Open the port and wait until the sketch answers PING with EVAL_READY."""
        import serial
        deadline = time.time() + 30
        while True:
            try:
                self.ser.open()
                break
            except serial.SerialException:
                if time.time() > deadline:
                    raise BoardError(f"Could not open {self.ser.port}")
                time.sleep(0.5)
        # After an upload or a reset the board reboots, loads the model and
        # runs Model::test(): an image sent before it listens is lost. PING
        # until it answers EVAL_READY.
        self.ser.timeout = 2
        end = time.time() + 90
        while True:
            self.ser.write(b"\nPING\n")
            line = self.ser.readline().decode(errors="replace").strip()
            while line and time.time() < end:
                if line.startswith("EVAL_READY"):
                    break
                self.tail.append(line)
                if "cannot run inference" in line or "FAIL" in line:
                    logger.warning(f"board: {line}")
                line = self.ser.readline().decode(errors="replace").strip()
            if line.startswith("EVAL_READY"):
                break
            if time.time() > end:
                raise BoardError(f"The board on {self.ser.port} never answered PING (serial "
                                 "evaluation mode not flashed, or it failed to boot: see its "
                                 "monitor)" + self._last_lines())
        if int(line.split()[1]) != self.input_bytes:
            raise BoardError(f"The board's input tensor is {line.split()[1]} B, the model's "
                             f"{self.input_bytes} B: another model is flashed")
        time.sleep(0.5)
        self.ser.reset_input_buffer()
        self.ser.timeout = self.timeout_s

    def reset(self) -> None:
        """Reboot the board and wait for EVAL_READY again; the build stays flashed.

        esptool's hard reset over the ESP32-S3's USB-Serial-JTAG: RTS pulsed
        with DTR low (a normal boot, not the bootloader), each RTS change sent
        along with DTR, which Windows' usbser.sys needs to apply it.
        """
        import serial
        try:
            self.ser.rts = True
            self.ser.dtr = False
            time.sleep(0.2)
            self.ser.rts = False
            self.ser.dtr = False
            time.sleep(0.2)
        except (serial.SerialException, OSError):
            pass                            # the port may already be gone
        self.ser.close()
        time.sleep(1)
        self.tail.clear()
        self._connect()

    def _last_lines(self) -> str:
        """The board's last lines, as a suffix for error messages."""
        return f"; the board's last lines: {' | '.join(self.tail)}" if self.tail else ""

    def _line(self, deadline: float | None = None) -> str:
        """The board's next line (stripped; '' for an empty one). BoardError if
        it stays silent `timeout_s` or `deadline` has passed."""
        if deadline is not None and time.time() > deadline:
            raise BoardError("the board's reply did not finish in time" + self._last_lines())
        raw = self.ser.readline()
        if not raw:
            raise BoardError(f"the board went silent for {self.ser.timeout:.0f} s"
                             + self._last_lines())
        line = raw.decode(errors="replace").strip()
        if line:
            self.tail.append(line)
        return line

    def _expect(self, word: str) -> None:
        """Read lines until one is exactly `word`; BoardError on EVAL_ERR or timeout."""
        deadline = time.time() + self.timeout_s
        while True:
            line = self._line(deadline)
            if line.startswith("EVAL_ERR"):
                raise BoardError(f"board: {line}")
            if line == word:
                return

    def run(self, q) -> tuple[list, dict]:
        """int8 NHWC input bytes -> ([(bytes per value, exponent, h, w, c, raw)], timings)."""
        if len(q) != self.input_bytes:
            raise RuntimeError(f"input of {len(q)} B for a {self.input_bytes} B tensor")
        t0 = time.time()
        self.ser.write(f"EVAL {len(q)}\n".encode())
        # One block per "ACK" from the board (EVAL_SERIAL in ship_detector.ino):
        # sent at once, the USB CDC receive buffer overflowed and dropped bytes.
        for start in range(0, len(q), self.CHUNK):
            self._expect("ACK")
            self.ser.write(q[start:start + self.CHUNK])
        self.ser.flush()
        deadline = time.time() + self.reply_s
        while True:
            line = self._line(deadline)
            if line.startswith("EVAL_ERR"):
                raise BoardError(f"board: {line}")
            if line.startswith("EVAL_OUT"):
                break
        _, recv_us, run_us, n_maps = line.split()
        maps = []
        for _ in range(int(n_maps)):
            head = self._line(deadline).split()
            if not head or head[0] != "MAP":
                raise BoardError(f"expected a MAP line, got {head}" + self._last_lines())
            nb, exp, h, w, c = (int(v) for v in head[2:7])
            raw = self.ser.read(nb * h * w * c)
            if len(raw) != nb * h * w * c:
                raise BoardError("a map arrived incomplete (timeout)")
            maps.append((nb, exp, h, w, c, raw))
        while "EVAL_END" not in self._line(deadline):
            pass
        return maps, {"receive_s": int(recv_us) / 1e6, "run_s": int(run_us) / 1e6,
                      "round_trip_s": time.time() - t0}

    def close(self):
        """Close the serial port."""
        self.ser.close()


def measure_raw_maps(folder: Path, artifact: Path, report: dict, holdout: dict,
                     args) -> tuple[dict, str | None]:
    """Flash the serial evaluation mode, score N images on the board and the
    same N through the esp-ppq simulation; cached in on_device.json."""
    import numpy as np
    import torch
    from compress_model import ESPDL_HEAD_OUTPUTS, _espdl_executor, _val_maps
    from esp_ppq.api import load_native_graph

    sha = sha256(artifact)
    key = f"{holdout['id']}:{min(args.raw_maps, holdout['n_images'])}"
    cache = read_json(folder / ON_DEVICE_CACHE) or {}
    if cache.get(key, {}).get("espdl_sha256") == sha:
        return cache[key], None
    weights = local_file(report.get("compressed_weights"), folder)
    if weights is None:
        return {}, "float weights not on this machine: no mAP on the board"
    info = deploy.read_espdl(artifact)
    kind, size, in_exp = info["head"], info["size"], info["inputs"][0][2]
    names = ESPDL_HEAD_OUTPUTS[kind]
    yaml, chosen = board_subset(holdout, args.raw_maps)

    logger.info(f"{folder.name}: flashing the serial evaluation mode...")
    argv = ["--model", folder.name, "--models-dir", str(args.dir), "--upload", "--eval-serial",
            "--fqbn", args.fqbn] + (["--port", args.port] if args.port else [])
    try:
        if deploy.main(argv) != 0:
            return {}, "could not flash the serial evaluation mode"
    except SystemExit as e:
        return {}, f"could not flash the serial evaluation mode: {e}"
    port = args.port or deploy.find_port(deploy.find_arduino_cli())
    board = Board(port, args.baud, size * size * 3)

    executor = _espdl_executor(load_native_graph(str(artifact.with_suffix(".native"))), "cpu")
    sim_maps, timings, lsb_max = [], [], 0.0
    scale = 2.0 ** in_exp

    def board_forward(x):
        """val()'s forward: the board's maps for batch `x`, simulated ones kept aside."""
        # The int8 tensor the simulation quantizes x to (round half to even,
        # power-of-two scale), NHWC as ESP-DL stores it.
        q = torch.clamp(torch.round(x.float().cpu() / scale), -128, 127)
        raw = q[0].permute(1, 2, 0).contiguous().numpy().astype(np.int8).tobytes()
        got, t = board.run(raw)
        timings.append(t)
        sim = executor.forward(inputs=q * scale, output_names=names)
        sim_maps.append([s.detach().cpu().float() for s in sim])
        outs = []
        nonlocal lsb_max
        for (nb, exp, h, w, c, data), s in zip(got, sim_maps[-1]):
            v = np.frombuffer(data, np.int8 if nb == 1 else np.int16).reshape(h, w, c)
            o = torch.from_numpy(v.astype(np.float32) * np.float32(2.0 ** exp))
            o = o.permute(2, 0, 1)[None]
            if tuple(o.shape) != tuple(s.shape):
                raise RuntimeError(f"board map {tuple(o.shape)} against simulated {tuple(s.shape)}")
            lsb_max = max(lsb_max, float(((o - s).abs() / 2.0 ** exp).max()))
            outs.append(o)
        if len(timings) % 5 == 0 or len(timings) == len(chosen):
            done = len(timings)
            mean = sum(t["round_trip_s"] for t in timings) / done
            logger.info(f"  board: {done}/{len(chosen)} images, {mean:.1f} s/image, "
                        f"~{fmt_s(mean * (len(chosen) - done))} left")
        return outs

    t0 = time.time()
    try:
        logger.info(f"{folder.name}: {len(chosen)} images of the common holdout on the board...")
        on_board = _val_maps(board_forward, kind, weights, yaml, size, args.workers)
    finally:
        board.close()
    elapsed = time.time() - t0
    replay = iter(sim_maps)
    simulated = _val_maps(lambda x: next(replay), kind, weights, yaml, size, args.workers)

    def mean_of(k):
        """Mean of timing `k` over the images, in s."""
        return round(sum(t[k] for t in timings) / len(timings), 3)

    result = {"board": on_board, "simulation": simulated, "images": len(chosen),
              "subset_seed": SUBSET_SEED, "holdout_id": holdout["id"], "espdl_sha256": sha,
              "max_diff_lsb": lsb_max, "seconds": round(elapsed, 1),
              "per_image_s": {"round_trip": mean_of("round_trip_s"), "run": mean_of("run_s"),
                              "receive": mean_of("receive_s")},
              "measured": datetime.now().isoformat(timespec="seconds")}
    cache[key] = result
    (folder / ON_DEVICE_CACHE).write_text(json.dumps(cache, indent=2), encoding="utf-8")
    logger.info(f"{folder.name}: board mAP50 {on_board['mAP50']} / mAP50-95 "
                f"{on_board['mAP50-95']}, simulation {simulated['mAP50']} / "
                f"{simulated['mAP50-95']} on the same {len(chosen)} images; max diff "
                f"{lsb_max:.0f} LSB; {result['per_image_s']['round_trip']} s/image "
                f"(run {result['per_image_s']['run']} s, receive "
                f"{result['per_image_s']['receive']} s)")
    return result, None


# ---------------------------------------------------------------------------
# The whole deployed pipeline on the board (--on-device)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
#: EVAL_CONF, EVAL_MAX_DET, EVAL_NMS_IOU in ship_detector.ino (val()'s defaults).
CONF, MAX_DET, NMS_IOU = 0.001, 300, 0.7
IOUV = np.linspace(0.5, 0.95, 10)
#: Tries per image: the first one and two after a reset of the board.
ATTEMPTS = 3
#: What a board that stopped answering raises.
BOARD_ERRORS = (BoardError, serial.SerialException)
#: Bootstrap of the 95% intervals: resamples and seed (the same images give
#: the same draws in any run, so intervals of separate runs are paired too).
BOOT_N, BOOT_SEED = 1000, 0


class BoardGaveUp(RuntimeError):
    """The board failed ATTEMPTS times on one image: the model is left unfinished."""


def labels_of(img: Path, w: int, h: int) -> np.ndarray:
    """YOLO labels of an image as (n, 4) xyxy in the pixels of a w x h frame."""
    txt = img.parent.parent / "labels" / f"{img.stem}.txt"
    boxes = []
    if txt.exists():
        for line in txt.read_text().split("\n"):
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h))
    return np.array(boxes, dtype=np.float64).reshape(-1, 4)


def swap_red_blue() -> bool:
    """Whether ship_detector.ino sets kSwapRedBlue = true."""
    ino = (ROOT / "Arduino" / "ship_detector" / "ship_detector.ino").read_text(encoding="utf-8")
    return bool(re.search(r"kSwapRedBlue\s*=\s*true", ino))


# ---------------------------------------------------------------------------
# mAP exactly as Ultralytics' val() computes it
# ---------------------------------------------------------------------------

def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) IoU of xyxy boxes."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).clip(0).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).clip(0).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """(n_pred, 10) correct flags: DetectionValidator.match_predictions
    (greedy, use_scipy=False) with a single class."""
    correct = np.zeros((len(pred), len(IOUV)), dtype=bool)
    if not len(pred) or not len(gt):
        return correct
    iou = box_iou(gt, pred[:, :4])
    for i, thr in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= thr)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def map_of(records: list[dict], key: str, gts: dict) -> dict | None:
    """mAP50, mAP50-95, precision and recall of the detections under `key`."""
    from ultralytics.utils.metrics import ap_per_class
    tp, conf, n_gt = [], [], 0
    for r in records:
        if r.get(key) is None:
            return None
        det = np.array(r[key], dtype=np.float64).reshape(-1, 5)
        gt = gts[r["image"]]
        n_gt += len(gt)
        tp.append(match(det, gt))
        conf.append(det[:, 4])
    if not n_gt:
        return None
    tp, conf = np.concatenate(tp), np.concatenate(conf)
    out = ap_per_class(tp, conf, np.zeros(len(conf)), np.zeros(n_gt))
    p, r, ap = out[2], out[3], out[5]
    return {"mAP50": round(float(ap[:, 0].mean()), 4), "mAP50-95": round(float(ap.mean()), 4),
            "precision": round(float(p.mean()), 4), "recall": round(float(r.mean()), 4)}


# ---------------------------------------------------------------------------
# 95% intervals: bootstrap over groups within source (module docstring)
# ---------------------------------------------------------------------------

def groups_by_source(names: list[str]) -> dict[str, dict[str, list[int]]]:
    """source -> group -> indices into `names`."""
    strata = {}
    for i, name in enumerate(names):
        stem = Path(name).stem
        strata.setdefault(dn.get_source_id(stem), {}).setdefault(
            dn.get_base_image_id(stem), []).append(i)
    return strata


def resamples(names: list[str]) -> list[np.ndarray]:
    """BOOT_N draws of indices into `names`: in each source, as many groups as
    it has, drawn with replacement, each with all its images. The same names
    give the same draws."""
    strata = groups_by_source(names)
    groups = [list(strata[s].values()) for s in sorted(strata)]
    rng = np.random.default_rng(BOOT_SEED)
    draws = []
    for _ in range(BOOT_N):
        sel = []
        for in_source in groups:
            for j in rng.integers(0, len(in_source), size=len(in_source)):
                sel.extend(in_source[j])
        draws.append(np.array(sel, dtype=np.int64))
    return draws


def matched(records: list[dict], key: str, gts: dict, names: list[str]) -> list | None:
    """Per image of `names`: correct flags, confidences and number of labels
    of the detections under `key` (None if an image has none: --no-sim)."""
    by_image = {r["image"]: r for r in records}
    out = []
    for name in names:
        dets = by_image[name].get(key)
        if dets is None:
            return None
        det = np.array(dets, dtype=np.float64).reshape(-1, 5)
        out.append((match(det, gts[name]), det[:, 4], len(gts[name])))
    return out


def boot_maps(per_image: list, draws: list[np.ndarray]) -> np.ndarray:
    """(draws, 2): mAP50 and mAP50-95 of each draw, as map_of computes them
    (NaN for a draw without labels)."""
    from ultralytics.utils.metrics import ap_per_class
    tps = [t for t, _, _ in per_image]
    confs = [c for _, c, _ in per_image]
    n_labels = np.array([n for _, _, n in per_image])
    out = np.full((len(draws), 2), np.nan)
    for b, sel in enumerate(draws):
        n_gt = int(n_labels[sel].sum())
        if not n_gt:
            continue
        conf = np.concatenate([confs[i] for i in sel])
        ap = ap_per_class(np.concatenate([tps[i] for i in sel]), conf, np.zeros(len(conf)),
                          np.zeros(n_gt))[5]
        out[b] = ap[:, 0].mean(), ap.mean()
    return out


def interval(values: np.ndarray) -> tuple[float, float]:
    """95% percentile interval of the draws."""
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def pair_rows(rows: list[dict], boots: dict) -> list[dict]:
    """Board mAP of every two models measured on the same images: A - B and
    its 95% interval, from the same draws (paired)."""
    by_model = {r["model"]: r for r in rows}
    models = sorted(boots)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            if boots[a]["names"] != boots[b]["names"]:
                continue
            ra, rb = by_model[a], by_model[b]
            diff = boots[a]["board"] - boots[b]["board"]
            pair = {"model": a, "model_b": b, "holdout": ra["holdout"], "images": ra["images"],
                    "jpeg_quality": ra["jpeg_quality"], "m50_a": ra["m50_board"],
                    "m50_b": rb["m50_board"], "m95_a": ra["m95_board"], "m95_b": rb["m95_board"],
                    "sha_a": ra["sha"], "sha_b": rb["sha"], "updated": now}
            for col, k, key in (("d50", 0, "m50_board"), ("d95", 1, "m95_board")):
                lo, hi = interval(diff[:, k])
                pair[col] = round(ra[key] - rb[key], 4)
                pair[f"{col}_lo"], pair[f"{col}_hi"] = lo, hi
                pair[f"{col}_excl"] = "yes" if lo > 0 or hi < 0 else "no"
            out.append(pair)
    return out


def latency_stats(values: list[float]) -> dict:
    """Milliseconds: median and p95 as the board's benchmark computes them,
    plus mean, sd, min, max and n."""
    v = sorted(values)
    n = len(v)
    if not n:
        return {}
    mean = sum(v) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    return {"p50": v[(n - 1) // 2], "p95": v[math.ceil(0.95 * n) - 1], "mean": mean, "sd": sd,
            "min": v[0], "max": v[-1], "n": n}


def same_detections(a, b) -> bool:
    """Same number of detections, boxes within 0.5 px and scores within 1e-3."""
    a, b = np.array(a).reshape(-1, 5), np.array(b).reshape(-1, 5)
    return a.shape == b.shape and (not len(a) or (np.abs(a[:, :4] - b[:, :4]).max() <= 0.5
                                                 and np.abs(a[:, 4] - b[:, 4]).max() <= 1e-3))


# ---------------------------------------------------------------------------
# --on-device: the board's answer to a JPEG
# ---------------------------------------------------------------------------

class PipelineBoard(Board):
    """ship_detector.ino with EVAL_SERIAL: JPEG in, detections out."""

    timeout_s = 120

    def info(self) -> dict:
        """The board's EVAL_INFO answer (test, mem_internal, mem_psram, ...) as ints."""
        self.ser.write(b"INFO\n")
        self.ser.flush()
        deadline = time.time() + self.timeout_s
        while True:
            try:
                line = self._line(deadline)
            except BoardError as e:
                raise BoardError(f"no answer to INFO (an older sketch?): {e}") from None
            if line.startswith("EVAL_INFO"):
                return {k: int(v) for k, v in (kv.split("=") for kv in line.split()[1:])}

    def send_jpeg(self, data: bytes) -> float:
        """Send a JPEG in ACKed blocks; returns the time it started."""
        t0 = time.time()
        self.ser.write(f"JPEG {len(data)}\n".encode())
        for start in range(0, len(data), self.CHUNK):
            self._expect("ACK")
            self.ser.write(data[start:start + self.CHUNK])
        self.ser.flush()
        return t0

    def receive_detections(self) -> tuple[list, dict]:
        """The board's reply to one JPEG; BoardError if it does not arrive whole."""
        deadline = time.time() + self.reply_s
        while True:
            line = self._line(deadline)
            if line.startswith("EVAL_ERR"):
                raise BoardError(f"board: {line}")
            if line.startswith("DETS"):
                break
        try:
            _, n, w, h, rx, dec, run, post = line.split()
            dets = []
            for _ in range(int(n)):
                values = self._line(deadline).split()
                if len(values) != 5:
                    raise ValueError(f"a detection line with {len(values)} values")
                dets.append([round(float(x), 5) for x in values])
            timing = {"w": int(w), "h": int(h), "receive_ms": int(rx) / 1e3,
                      "decode_pre_ms": int(dec) / 1e3, "run_ms": int(run) / 1e3,
                      "post_ms": int(post) / 1e3}
        except ValueError as e:
            raise BoardError(f"a garbled reply ({e})" + self._last_lines()) from None
        while "EVAL_END" not in self._line(deadline):
            pass
        return dets, timing


def simulate(m, rgb: np.ndarray, swap: bool) -> list:
    """The PC's replica of the board's pipeline from a decoded frame: its
    detections [x1, y1, x2, y2, score] in the frame's pixels."""
    h, w = rgb.shape[:2]
    q = bc.board_preprocess(rgb, m.size, m.in_exp, swap)
    dets, _ = bc.decode(m.run(q), CONF, NMS_IOU, m, MAX_DET)
    left, top, cw, ch = bc.letterbox_geometry(w, h, m.size)
    fx, fy = w / cw, h / ch
    out = []
    for x1, y1, x2, y2, s in dets:
        out.append([round(float(np.clip((x1 - left) * fx, 0, w)), 2),
                    round(float(np.clip((y1 - top) * fy, 0, h)), 2),
                    round(float(np.clip((x2 - left) * fx, 0, w)), 2),
                    round(float(np.clip((y2 - top) * fy, 0, h)), 2), round(float(s), 5)])
    return out


# ---------------------------------------------------------------------------
# --on-device: one model
# ---------------------------------------------------------------------------

def cache_path(folder: Path, holdout: dict, args, n: int) -> Path:
    """<model>/on_device/<holdout>_q<quality>_n<images>.jsonl."""
    return folder / "on_device" / f"{holdout['id']}_q{args.jpeg_quality}_n{n}.jsonl"


#: --reuse-images: the reused images measured again, to show the reuse is sound.
REUSE_VERIFY = 20
#: The cache header fields that decide the board's answer to one image: a
#: record of another cache is reused only when all of them match. The holdout
#: and its size do not: each image is measured on its own.
REUSE_KEYS = ("espdl_sha256", "jpeg_quality", "conf", "max_det", "nms_iou")


def reuse_path(cache: Path) -> Path:
    """The <...>_reuse.json next to a cache: what --reuse-images copied, and the
    reused answers of the images it measures again."""
    return cache.with_name(f"{cache.stem}_reuse.json")


def reusable_records(path: Path, header: dict, images: list[str]) -> tuple[dict, list[str]]:
    """Records of `images` that the model's other caches measured with the same
    .espdl and settings (REUSE_KEYS), the newest cache first:
    ({image name: record tagged "reused_from"}, one description per source)."""
    wanted = {Path(p).name for p in images}
    found, sources = {}, []
    others = sorted((p for p in path.parent.glob("*.jsonl") if p != path),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    for other in others:
        lines = other.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        head = json.loads(lines[0])
        if any(head.get(k) != header.get(k) for k in REUSE_KEYS):
            continue
        n = 0
        for line in lines[1:]:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["image"] in wanted and rec["image"] not in found:
                found[rec["image"]] = {**rec, "reused_from": other.name}
                n += 1
        if n:
            sources.append(f"{other.name} ({n} images, holdout {head.get('holdout')})")
    return found, sources


def start_from_reuse(path: Path, header: dict, images: list[str], args) -> list[dict]:
    """--reuse-images on a cache that does not exist yet: write it with the
    reusable records but --reuse-verify of them, chosen with a fixed seed,
    which are left to measure again. Returns the records written."""
    found, sources = reusable_records(path, header, images)
    if not found:
        return []
    rng = random.Random(f"{header['espdl_sha256']}:{header['holdout']}")
    verify = sorted(rng.sample(sorted(found), min(args.reuse_verify, len(found))))
    records = [found[n] for n in sorted(found) if n not in verify]
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    reuse_path(path).write_text(json.dumps(
        {"sources": sources, "reused": len(records),
         "verify": {n: found[n]["board"] for n in verify}}, indent=2), encoding="utf-8")
    logger.info(f"{path.parent.parent.name}: {len(records)} images reused from "
                f"{'; '.join(sources)}; {len(verify)} of them measured again to check")
    return records


def reuse_check(path: Path, records: list[dict]) -> dict | None:
    """The reuse of this cache (reuse_path) with its check: how many of the
    re-measured images got exactly the reused board detections. None without reuse."""
    reuse = read_json(reuse_path(path)) if reuse_path(path).exists() else None
    if not reuse:
        return None
    now = {r["image"]: r["board"] for r in records if "reused_from" not in r}
    checked = [n for n in reuse["verify"] if n in now]
    exact = sum(bool(now[n] == reuse["verify"][n]) for n in checked)
    # bool(): same_detections returns numpy's bool, whose sum is an int64 that
    # json cannot write into the summary.
    close = sum(bool(same_detections(now[n], reuse["verify"][n])) for n in checked)
    return {"sources": reuse["sources"], "reused": reuse["reused"], "checked": len(checked),
            "identical": exact, "within_tolerance": close}


def load_cache(path: Path, header: dict) -> list[dict]:
    """The per-image records already measured; a cache with another header is
    set aside as .old and [] returned."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or json.loads(lines[0]) != header:
        old = path.with_suffix(f".{int(time.time())}.old")
        path.rename(old)
        logger.warning(f"{path.name}: another .espdl or other settings; kept as {old.name}, "
                       "measuring again")
        return []
    return [json.loads(x) for x in lines[1:] if x.strip()]


def info_path(cache: Path) -> Path:
    """The <...>_info.json next to a cache file."""
    return cache.with_name(f"{cache.stem}_info.json")


def save_info(cache: Path, sha: str, info: dict) -> None:
    """Keep what the board answered to INFO (Model::test(), memory) for this .espdl."""
    info_path(cache).write_text(json.dumps(
        {"espdl_sha256": sha, "info": info, "asked": datetime.now().isoformat(timespec="seconds")},
        indent=2), encoding="utf-8")


def load_info(cache: Path, sha: str) -> dict:
    """The board's last INFO for this .espdl: the info file, or, for a run made
    before that file existed, its summary."""
    for f in (info_path(cache), cache.with_name(f"{cache.stem}_summary.json")):
        d = read_json(f) or {}
        if d.get("espdl_sha256") == sha and d.get("info"):
            return d["info"]
    return {}


def flash_eval(name: str, size: int, args) -> PipelineBoard:
    """Flash the serial evaluation build of `name` and connect to it."""
    argv = ["--model", name, "--models-dir", str(args.dir), "--upload", "--eval-serial",
            "--fqbn", args.fqbn] + (["--port", args.port] if args.port else [])
    if deploy.main(argv) != 0:
        raise SystemExit(f"{name}: could not flash the serial evaluation mode")
    port = args.port or deploy.find_port(deploy.find_arduino_cli())
    return PipelineBoard(port, args.baud, size * size * 3)


def recover(board: PipelineBoard, name: str, size: int, args) -> PipelineBoard:
    """A board that stopped answering: reset it (its build stays flashed) or,
    if that does not bring it back, flash the evaluation build again."""
    logger.info(f"  {name}: resetting the board...")
    try:
        board.reset()
        return board
    except BOARD_ERRORS as e:
        logger.warning(f"  {name}: the reset did not bring it back ({e}); flashing it again")
    board.close()
    return flash_eval(name, size, args)


def ask_info(board: PipelineBoard, cache: Path, sha: str, notes: list[str]) -> dict:
    """INFO after a boot: Model::test()'s verdict at that boot and the memory."""
    info = board.info()
    save_info(cache, sha, info)
    if not info.get("test"):
        logger.warning("  Model::test() FAILED at this boot")
        if "Model::test() FAILED at boot" not in notes:
            notes.append("Model::test() FAILED at boot")
    return info


def float_reference(folder: Path, report: dict, images: list[str], holdout: dict, args):
    """val() of the float weights the .espdl comes from, on the camera view:
    (metrics, None) or (None, why not)."""
    import espdet
    from compress_model import camera_view_set, evaluate, write_data_yaml
    # A distilled student's checkpoint pickles esp-detection's modules: they
    # must be importable before Ultralytics loads it (compress_model.py
    # registers them in its own process; this one did not, and every KD
    # recipe's float reference died with "No module named 'nn'").
    espdet.register()
    weights = local_file(report.get("compressed_weights"), folder)
    if weights is None:
        return None, "float weights not on this machine: no float reference"
    imgsz = int(report["imgsz"])
    key = f"{holdout['id']}_n{len(images)}"
    lst = CACHE_DIR / f"on_device_{key}.txt"
    lst.write_text("\n".join(images) + "\n", encoding="utf-8")
    view = camera_view_set(lst, imgsz, CACHE_DIR / f"on_device_camview_{key}_{imgsz}")
    yaml = write_data_yaml(CACHE_DIR / f"on_device_camview_{key}_{imgsz}.yaml", view, view)
    logger.info(f"{folder.name}: float reference ({weights.name}) on the camera view...")
    return evaluate(weights, yaml, imgsz, args.device, 8, args.workers), None


def measure_pipeline(folder: Path, artifact: Path, report: dict, bench: dict | None,
                     bench_why: str | None, holdout: dict, images: list[str], gts_cache: dict,
                     args) -> tuple[dict, dict | None, bool]:
    """One model's whole pipeline on the board: (its OnDevice row, its draws
    for OnDevicePairs or None, whether the board was flashed for it)."""
    name = folder.name
    notes = [f"camera benchmark: {bench_why}"] if bench_why else []
    sha = sha256(artifact)
    header = {"espdl_sha256": sha, "holdout": holdout["id"], "jpeg_quality": args.jpeg_quality,
              "images": len(images), "conf": CONF, "max_det": MAX_DET, "nms_iou": NMS_IOU}
    path = cache_path(folder, holdout, args, len(images))
    path.parent.mkdir(exist_ok=True)
    records = load_cache(path, header)
    if args.reuse_images and not records:
        records = start_from_reuse(path, header, images, args)
    done = {r["image"] for r in records}
    todo = [p for p in images if Path(p).name not in done]

    # 1. The deployed pipeline on every image.
    info = load_info(path, sha)          # kept from an earlier run, if the board is not asked
    if todo:
        logger.info(f"{name}: flashing the serial evaluation mode ({len(done)} images "
                    f"already measured, {len(todo)} to go)...")
        size = deploy.read_espdl(artifact)["size"]
        board = flash_eval(name, size, args)
        sim_model = None if args.no_sim else bc.Model(artifact)
        swap = swap_red_blue()
        try:
            info = ask_info(board, path, sha, notes)
            t_loop = time.time()
            with path.open("a", encoding="utf-8") as f:
                if not records:
                    f.write(json.dumps(header) + "\n")
                for i, img_path in enumerate(todo, start=1):
                    jpeg = bc.to_camera_jpeg(cv2.imread(img_path), args.jpeg_quality)
                    sim = None
                    for attempt in range(1, ATTEMPTS + 1):
                        try:
                            t0 = board.send_jpeg(jpeg)
                            if sim is None and sim_model is not None:   # while the board works
                                sim = simulate(sim_model, bc.decode_jpeg_rgb(jpeg), swap)
                            dets, t = board.receive_detections()
                            break
                        except BOARD_ERRORS as e:
                            logger.warning(f"  {name}: the board failed on {Path(img_path).name} "
                                           f"(attempt {attempt} of {ATTEMPTS}): {e}")
                            if attempt == ATTEMPTS:
                                raise BoardGaveUp(
                                    f"the board failed {ATTEMPTS} times on {Path(img_path).name}; "
                                    f"the {len(records)} images measured are kept, run the same "
                                    "command again to resume") from None
                            board = recover(board, name, size, args)
                            info = ask_info(board, path, sha, notes)
                    t["round_trip_ms"] = round((time.time() - t0) * 1e3, 1)
                    rec = {"image": Path(img_path).name, "board": dets, "sim": sim, **t}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    records.append(rec)
                    if i % 10 == 0 or i == len(todo):
                        el = time.time() - t_loop
                        logger.info(f"  {name}: {len(records)}/{len(images)} images, "
                                    f"{el / i:.1f} s/image, ~{(len(todo) - i) * el / i / 60:.0f} "
                                    "min left")
        finally:
            board.close()
    # The board's time on the images (their round trips), from the cache: a
    # resumed or repeated run reports the whole measurement, not its own share.
    hours = sum(r.get("round_trip_ms", 0) for r in records) / 3.6e6
    reuse = reuse_check(path, records)
    if reuse:
        notes.append(f"{reuse['reused']} images reused from {'; '.join(reuse['sources'])}; "
                     f"{reuse['identical']}/{reuse['checked']} measured again gave identical "
                     "board detections")
        if reuse["identical"] < reuse["checked"]:
            logger.warning(f"{name}: only {reuse['identical']} of {reuse['checked']} re-measured "
                           "images match their reused answer: the reuse is NOT verified")

    # 2. Metrics.
    for r in records:
        if r["image"] not in gts_cache:
            src = next(p for p in images if Path(p).name == r["image"])
            gts_cache[r["image"]] = labels_of(Path(src), r["w"], r["h"])
    on_board = map_of(records, "board", gts_cache)
    simulated = map_of(records, "sim", gts_cache)
    identical = (sum(same_detections(r["board"], r["sim"]) for r in records) / len(records)
                 if records and simulated else None)
    boot, intervals = None, None
    if on_board:
        logger.info(f"{name}: 95% intervals ({BOOT_N} resamples of the groups)...")
        names = sorted(r["image"] for r in records)
        draws = resamples(names)
        board_boot = boot_maps(matched(records, "board", gts_cache, names), draws)
        boot = {"names": tuple(names), "board": board_boot}
        intervals = {"method": "bootstrap of whole groups within each source, percentile",
                     "resamples": BOOT_N, "seed": BOOT_SEED,
                     "groups": sum(len(g) for g in groups_by_source(names).values()),
                     "board": {"mAP50": interval(board_boot[:, 0]),
                               "mAP50-95": interval(board_boot[:, 1])}}
        sim_images = matched(records, "sim", gts_cache, names) if simulated else None
        if sim_images:
            diff = board_boot[:, 0] - boot_maps(sim_images, draws)[:, 0]
            intervals["board_minus_sim"] = {
                "mAP50": round(on_board["mAP50"] - simulated["mAP50"], 4),
                "interval": interval(diff)}
    frame = latency_stats([r["decode_pre_ms"] + r["run_ms"] + r["post_ms"] for r in records])
    run = latency_stats([r["run_ms"] for r in records])
    dec = latency_stats([r["decode_pre_ms"] for r in records])
    post = latency_stats([r["post_ms"] for r in records])
    flt = None
    if args.float:
        if args.jpeg_quality != 90:
            notes.append("--float skipped: the camera view is built at JPEG quality 90")
        else:
            flt, problem = float_reference(folder, report, images, holdout, args)
            if problem:
                notes.append(problem)
    if info and not info.get("test") and "Model::test() FAILED at boot" not in notes:
        notes.append("Model::test() FAILED at boot")
    if not info:
        notes.append("Model::test() never asked to the board for this .espdl")
    bench = bench or {}
    summary = {"model": name, "holdout": holdout["id"], "images": len(records),
               "jpeg_quality": args.jpeg_quality, "espdl_sha256": sha, "board": on_board,
               "simulation": simulated, "intervals_95": intervals,
               "identical_detections": identical, "float": flt, "reuse": reuse,
               "info": info, "latency_ms": {"frame": frame, "run": run, "decode_pre": dec,
                                            "post": post},
               "camera_bench": {k: bench.get(k) for k in ("pipeline", "run", "frames")},
               "notes": notes, "measured": datetime.now().isoformat(timespec="seconds")}
    (path.parent / f"{path.stem}_summary.json").write_text(json.dumps(summary, indent=2),
                                                           encoding="utf-8")
    ci = (intervals or {}).get("board", {})
    vs_sim = (intervals or {}).get("board_minus_sim", {})

    def with_ci(value, bounds, fmt=".4f"):
        """`value` formatted, with its [low, high] interval if there is one."""
        if value is None:
            return "-"
        return f"{value:{fmt}}" + (f" [{bounds[0]:{fmt}}, {bounds[1]:{fmt}}]" if bounds else "")

    logger.info(f"{name}: board mAP50 {with_ci((on_board or {}).get('mAP50'), ci.get('mAP50'))}, "
                f"mAP50-95 {with_ci((on_board or {}).get('mAP50-95'), ci.get('mAP50-95'))}; "
                f"simulation mAP50 {with_ci((simulated or {}).get('mAP50'), None)}, board - sim "
                f"{with_ci(vs_sim.get('mAP50'), vs_sim.get('interval'), '+.4f')}; "
                f"frame median {frame.get('p50')} ms")
    pb = bench.get("pipeline") or {}
    m50_ci, m95_ci = ci.get("mAP50") or (None, None), ci.get("mAP50-95") or (None, None)
    sim_ci = vs_sim.get("interval") or (None, None)
    row = {"model": name, "recipe": report.get("recipe"), "imgsz": report.get("imgsz"),
           "holdout": holdout["id"], "images": len(records), "jpeg_quality": args.jpeg_quality,
           "model_test": None if not info else ("OK" if info.get("test") else "FAIL"),
           "kb": artifact.stat().st_size / 1024, "sha": sha[:12],
           "ram_kb": (info.get("mem_internal") or bench.get("mem_internal") or 0) / 1024 or None,
           "psram_kb": (info.get("mem_psram") or bench.get("mem_psram") or 0) / 1024 or None,
           "m50_board": (on_board or {}).get("mAP50"), "m95_board": (on_board or {}).get("mAP50-95"),
           "m50_board_lo": m50_ci[0], "m50_board_hi": m50_ci[1],
           "m95_board_lo": m95_ci[0], "m95_board_hi": m95_ci[1],
           "p_board": (on_board or {}).get("precision"), "r_board": (on_board or {}).get("recall"),
           "m50_sim": (simulated or {}).get("mAP50"), "m95_sim": (simulated or {}).get("mAP50-95"),
           "d50_sim": vs_sim.get("mAP50"), "d50_sim_lo": sim_ci[0], "d50_sim_hi": sim_ci[1],
           "identical": identical, "m50_float": (flt or {}).get("mAP50"),
           "m95_float": (flt or {}).get("mAP50-95"),
           "frame_p50": frame.get("p50"), "frame_p95": frame.get("p95"),
           "run_p50": run.get("p50"), "run_p95": run.get("p95"),
           "dec_p50": dec.get("p50"), "post_p50": post.get("p50"),
           "bench_p50": pb.get("p50"), "bench_p95": pb.get("p95"), "bench_n": bench.get("frames"),
           "hours": hours, "notes": "; ".join(notes) or None,
           "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    return row, boot, bool(todo)


def image_set(row: dict) -> tuple:
    """What a row or pair was measured on: (holdout ID, images, JPEG quality).
    Images are compared as int: openpyxl may read them back as float."""
    images = row.get("images")
    return (row.get("holdout"), None if images is None else int(images), row.get("jpeg_quality"))


def save_pipeline(path: Path, rows: list[dict], pairs: list[dict] | None = None) -> None:
    """One workbook for every holdout: a row is one model on one image set
    (holdout, images, JPEG quality). A row of this call replaces only the
    model's row on the same set; its rows on other sets are kept, unless they
    measured another .espdl than the one measured now (stale). With `pairs`,
    the sheet OnDevicePairs likewise: an earlier pair is kept unless both of
    its models were measured in this call on its set (it is recomputed) or
    one of them now has another .espdl (stale). Pairs only ever join two
    models measured on the same images; compare models through the rows of
    one holdout."""
    wb = load_workbook(path) if path.exists() else Workbook()
    now = {(r["model"], image_set(r)) for r in rows}
    sha = {r["model"]: r.get("sha") for r in rows}

    def current(model, measured_sha) -> bool:
        """Whether a row of `model` is not stale (same .espdl, or not measured now)."""
        return sha.get(model) in (None, measured_sha)

    kept = [r for r in read_sheet(wb, "OnDevice", PIPELINE_COLUMNS)
            if (r.get("model"), image_set(r)) not in now and current(r.get("model"), r.get("sha"))]
    write_sheet(wb, "OnDevice", PIPELINE_COLUMNS, ("holdout", "model"), kept + rows)
    if pairs is not None:
        measured = {(m, s) for m, s in now}

        def still_valid(p: dict) -> bool:
            """Whether an earlier pair is kept (not recomputed, not stale)."""
            s = image_set(p)
            if (p.get("model"), s) in measured and (p.get("model_b"), s) in measured:
                return False
            return current(p.get("model"), p.get("sha_a")) and current(p.get("model_b"), p.get("sha_b"))

        old = [p for p in read_sheet(wb, "OnDevicePairs", PAIR_COLUMNS) if still_valid(p)]
        write_sheet(wb, "OnDevicePairs", PAIR_COLUMNS, ("holdout", "model", "model_b"), old + pairs)
    if "Sheet" in wb.sheetnames and len(wb.sheetnames) > 1:
        del wb["Sheet"]
    try:
        wb.save(path)
    except PermissionError:
        logger.error(f"Could not write {path}: close it in Excel (the per-image results are "
                     "saved; running again rebuilds the row from them)")


def pipeline_estimate_s(folder: Path, report: dict, n: int) -> float:
    """Rough seconds for --on-device on `n` images: two flashes plus a frame
    (bench.json, else the cost model) and 0.3 s per image."""
    if n <= 0:
        return 0.0                       # every image measured: the board is not touched
    bench = read_json(folder / "bench.json") or {}
    run_ms = (bench.get("pipeline") or {}).get("p50")
    if not run_ms:
        cost = report.get("compressed_cost")
        run_ms = ModelCost(**cost).frame_ms()[1] if cost else 3000
    return 2 * FLASH_S + n * (run_ms / 1000 + 0.3)


def load_cache_lines(path: Path) -> list[str]:
    """Measured image lines of a cache file (its header excluded), for --dry-run."""
    if not path.exists():
        return []
    return [x for x in path.read_text(encoding="utf-8").splitlines()[1:] if x.strip()]


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

def quality_of(report: dict) -> dict:
    """quantization_quality, or computed from the stages of an older report."""
    if report.get("quantization_quality"):
        return report["quantization_quality"]
    from compress_model import quantization_quality
    codes = (report.get("recipe") or "").split("_")
    ref = "pruned" if "P" in codes else "distilled" if "KD" in codes else "original"
    try:
        return quantization_quality(report, ref) or {}
    except (KeyError, TypeError):
        return {}


def set_info(report: dict, name: str) -> tuple[str | None, int | None]:
    """(ID, images) of an evaluation set of the report."""
    info = (report.get("eval_sets") or {}).get(name)
    if isinstance(info, dict):
        return info.get("id"), info.get("n_images")
    if name == report.get("metrics_on"):
        return None, report.get("n_eval")
    return None, None


def compare_cells(row: dict | None) -> dict:
    """A compare()/quantization_quality row as the sheets' float/.espdl cells."""
    row =row or {}
    m50, m95 = row.get("mAP50") or {}, row.get("mAP50-95") or {}
    return {"m50_float": m50.get("float"), "m50_espdl": m50.get("espdl"),
            "m50_drop": m50.get("drop"), "m50_kept": m50.get("kept"),
            "m95_float": m95.get("float"), "m95_espdl": m95.get("espdl"),
            "m95_drop": m95.get("drop"), "m95_kept": m95.get("kept"),
            "mlperf": None if row.get("meets_mlperf_99pct") is None
            else ("yes" if row["meets_mlperf_99pct"] else "no")}


def espdl_metrics(report: dict, name: str) -> dict:
    """The .espdl stage's metrics on evaluation set `name` ({} if not measured)."""
    stage =(report.get("stages") or {}).get("espdl") or {}
    by_set = stage.get("metrics_by_set") or {}
    if name in by_set:
        return by_set[name]
    return (stage.get("metrics") or {}) if name == report.get("metrics_on") else {}


def rows_for(folder: Path, artifact: Path, bench: dict | None, notes: list[str],
             bench_notes: list[str], args, now: str, holdout: dict | None = None,
             common: dict | None = None, board: dict | None = None) -> dict[str, list[dict]]:
    """The model's rows of each sheet of both workbooks (`notes` go to the
    Simulation row, `bench_notes` to the Bench row). With `holdout`
    (--holdout-groups), `common` are its float and .espdl metrics there ({}
    if not measured)."""
    report = read_json(folder / "report.json") or {}
    comp = report.get("compression") or {}
    quality = quality_of(report)
    name = folder.name
    size = artifact.stat().st_size

    common_row = compare(common["float"], common["espdl"]) if common else None
    if holdout is not None and not args.set:
        eval_set, primary = COMMON, common_row
        set_id, images = holdout["id"], holdout["n_images"]
        m = (common or {}).get("espdl") or {}
        if primary is None:
            notes.append("no mAP on the common holdout")
    else:
        eval_set = args.set or report.get("metrics_on")
        primary = (quality.get("sets") or {}).get(eval_set)
        if primary is None:
            notes.append(f"no mAP on '{eval_set}' (compressed with --no-eval?)")
        set_id, images = set_info(report, eval_set)
        m = espdl_metrics(report, eval_set)
    bench = bench or {}
    frame, run = bench.get("pipeline") or {}, bench.get("run") or {}
    # What both workbooks repeat, so that each reads on its own and their rows join.
    ident = {"model": name, "base": store.model_base(folder), "recipe": report.get("recipe"),
             "imgsz": report.get("imgsz"), "kb": size / 1024,
             "fits": "yes" if fits(report, artifact) else "no", "sha": sha256(artifact)[:16],
             "updated": now}
    simulation = {
        **ident, "set": eval_set, "set_id": set_id, "images": images,
        "groups": (holdout["groups"] if eval_set == COMMON
                   else " ".join((report.get("eval_sets") or {}).get("holdout_groups") or [])
                   or None),
        **compare_cells(primary),
        "precision": m.get("precision"), "recall": m.get("recall"),
        "board_n": (board or {}).get("images"),
        "m50_board": ((board or {}).get("board") or {}).get("mAP50"),
        "m95_board": ((board or {}).get("board") or {}).get("mAP50-95"),
        "m50_sim": ((board or {}).get("simulation") or {}).get("mAP50"),
        "m95_sim": ((board or {}).get("simulation") or {}).get("mAP50-95"),
        "lsb_max": (board or {}).get("max_diff_lsb"),
        "board_s": ((board or {}).get("per_image_s") or {}).get("round_trip"),
        "compressed": comp.get("created_at"), "commit": comp.get("commit"),
        "notes": "; ".join(notes) or None,
    }
    bench_row = {
        **ident,
        "ram_kb": None if bench.get("mem_internal") is None else bench["mem_internal"] / 1024,
        "psram_kb": None if bench.get("mem_psram") is None else bench["mem_psram"] / 1024,
        "frame_p50": frame.get("p50"), "frame_p95": frame.get("p95"),
        "frame_mean": frame.get("mean"), "frame_sd": frame.get("sd"),
        "run_p50": run.get("p50"), "run_p95": run.get("p95"),
        "fps": 1000 / frame["p50"] if frame.get("p50") else None,
        "frames": bench.get("frames"), "runtime": bench.get("runtime_mode"),
        "measured": bench.get("measured"), "notes": "; ".join(bench_notes) or None,
    }

    quality_rows = []
    for view, key in (("dataset", "sets"), ("camera", "camera")):
        ref = quality.get("reference_stage" if view == "dataset" else "camera_reference_stage")
        for set_name, row in (quality.get(key) or {}).items():
            sid, n = set_info(report, set_name)
            quality_rows.append({"model": name, "set": set_name, "view": view, "set_id": sid,
                                 "images": n, "reference": ref, **compare_cells(row),
                                 "updated": now})
    if common_row:
        quality_rows.append({"model": name, "set": COMMON, "view": "dataset",
                             "set_id": holdout["id"], "images": holdout["n_images"],
                             "reference": quality.get("reference_stage") or "compressed_weights",
                             **compare_cells(common_row), "updated": now})

    latency_rows = [{"model": name, "stage": title, **{s: (bench.get(key) or {}).get(s)
                                                        for s in STATS},
                     "frames": bench.get("frames"), "runtime": bench.get("runtime_mode"),
                     "measured": bench.get("measured"), "updated": now}
                    for key, title in BENCH_STAGES if bench.get(key)]
    return {"Simulation": [simulation], "Quality": quality_rows,
            "Bench": [bench_row], "Latency": latency_rows}


# ---------------------------------------------------------------------------
# Workbook
# ---------------------------------------------------------------------------

def read_sheet(wb, title: str, columns) -> list[dict]:
    """The sheet's rows as dicts by column key (unknown headers are dropped)."""
    if title not in wb.sheetnames:
        return []
    ws = wb[title]
    by_header = {h: k for h, k, _ in columns}
    headers = [c.value for c in ws[1]] if ws.max_row else []
    rows = []
    for values in ws.iter_rows(min_row=2, values_only=True):
        if not any(v is not None for v in values):
            continue
        rows.append({by_header[h]: v for h, v in zip(headers, values) if h in by_header})
    return rows


def write_sheet(wb, title: str, columns, keys, rows: list[dict]) -> None:
    """Rewrite a sheet with `rows`, sorted by `keys`, with headers and formats."""
    if title in wb.sheetnames:
        ws = wb[title]
        ws.delete_rows(1, ws.max_row)
    else:
        ws = wb.create_sheet(title)
    headers = [h for h, _, _ in columns]
    ws.append(headers)
    for col in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col)
        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
        cell.border = Border(left=THIN, right=THIN, top=THIN, bottom=THICK)
    ws.freeze_panes = "B2"
    order = {title: i for i, (_, title) in enumerate(BENCH_STAGES)}
    rows = sorted(rows, key=lambda r: tuple(
        order.get(r.get(k), 99) if k == "stage" else str(r.get(k) or "") for k in keys))
    for idx, row in enumerate(rows):
        ws.append([row.get(k) for _, k, _ in columns])
        last = idx + 1 == len(rows) or rows[idx + 1]["model"] != row["model"]
        for col, (_, _, fmt) in enumerate(columns, start=1):
            cell = ws.cell(row=idx + 2, column=col)
            cell.border = Border(left=THIN, right=THIN, top=THIN, bottom=THICK if last else THIN)
            if fmt:
                cell.number_format = fmt
    for col, (header, key, _) in enumerate(columns, start=1):
        width = max([len(header) if key not in ("model", "notes") else len(header)]
                    + [min(60, len(str(r.get(key) or ""))) for r in rows])
        ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = min(62, width + 3)


def save(path: Path, sheets: dict, new: dict[str, list[dict]], processed: set[str]) -> bool:
    """Write one workbook of the table (`sheets`: SIM_SHEETS or BENCH_SHEETS),
    replacing the rows of the `processed` models; False if it could not be
    written (open in Excel)."""
    wb = load_workbook(path) if path.exists() else Workbook()
    for title, (columns, keys) in sheets.items():
        kept = [r for r in read_sheet(wb, title, columns) if r.get("model") not in processed]
        write_sheet(wb, title, columns, keys, kept + new[title])
    if "Sheet" in wb.sheetnames and len(wb.sheetnames) > 1:
        del wb["Sheet"]
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(path)
    except PermissionError:
        logger.error(f"Could not write {path}: close it in Excel and run again "
                     "(the bench.json files are saved; --no-bench rebuilds the workbook)")
        return False
    return True


# ---------------------------------------------------------------------------

def warn_mixed_sets(path: Path) -> None:
    """Warn when the Simulation rows are not all on the same evaluation set."""
    try:
        rows = read_sheet(load_workbook(path, read_only=True), "Simulation", SIMULATION)
    except OSError:
        return
    ids = {}
    for r in rows:
        ids.setdefault(r.get("set_id") or f"{r.get('set')} (no ID)", []).append(r["model"])
    if len(ids) > 1:
        logger.warning("The Simulation rows are on %d different evaluation sets, so their mAP "
                       "do not compare: %s. Measure them together with --holdout-groups.",
                       len(ids), "; ".join(f"{k}: {len(v)} model(s)" for k, v in ids.items()))


def fmt_s(s: float) -> str:
    """Seconds as '1.5 h' or '25 min'."""
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def main_on_device(args) -> int:
    """--on-device: the whole deployed pipeline on the board, model by model,
    into its own workbook (the table is not rebuilt)."""
    folders = select(args.dir, args.models)
    if not folders:
        raise SystemExit(f"No compressed model matches {args.models} in {args.dir}")
    holdout = common_holdout(folders, args)
    images = fixed_subset(holdout["images"], args.images)
    print(f"\nCommon holdout {holdout['id']}: {holdout['description']}")
    print(f"Images measured: {len(images)}" + (f" (fixed subset, seed {SUBSET_SEED})"
                                               if len(images) < holdout["n_images"] else ""))
    plan = []
    for folder in folders:
        artifact = artifact_of(folder)
        report = read_json(folder / "report.json") or {}
        if artifact is None or not fits(report, artifact):
            print(f"  {folder.name:<44} skipped: no .espdl or it does not fit the flash")
            continue
        path = cache_path(folder, holdout, args, len(images))
        done = len(load_cache_lines(path))
        reused = 0
        if args.reuse_images and not done:
            found, _ = reusable_records(
                path, {"espdl_sha256": sha256(artifact), "jpeg_quality": args.jpeg_quality,
                       "conf": CONF, "max_det": MAX_DET, "nms_iou": NMS_IOU}, images)
            reused = len(found) - min(args.reuse_verify, len(found))
        _, why = bench_status(folder, artifact, args.frames)
        bench_s = (estimate_s(report, args.frames)
                   if (why or args.rebench) and not args.no_bench else 0)
        left = pipeline_estimate_s(folder, report, len(images) - done - reused)
        print(f"  {folder.name:<44} ~{fmt_s(bench_s + left)}"
              + (f" ({done} images already measured)" if done else "")
              + (f" ({reused} images reused, {len(images) - reused} to measure)"
                 if reused else "")
              + (" (with the camera benchmark)" if bench_s else ""))
        plan.append((folder, artifact, report))
    if args.dry_run:
        print("\n--dry-run: nothing was flashed or written.")
        return 0

    rows, gts, boots, unfinished, flashed = [], {}, {}, [], []
    for folder, artifact, report in plan:
        bench, why = bench_status(folder, artifact, args.frames)
        if args.rebench:
            why = "--rebench"
        if why and not args.no_bench:
            logger.info(f"{folder.name}: camera benchmark, {args.frames} frames ({why})")
            flashed.append(folder.name)
            if run_bench(folder.name, args):
                bench, why = read_json(folder / "bench.json"), None
            else:
                why = f"failed ({why})"
        try:
            row, boot, used_board = measure_pipeline(folder, artifact, report, bench, why,
                                                     holdout, images, gts, args)
        except BoardGaveUp as e:
            logger.error(f"{folder.name}: {e}")
            unfinished.append(folder.name)
            flashed.append(folder.name)
            continue
        if used_board:
            flashed.append(folder.name)
        rows.append(row)
        if boot:
            boots[folder.name] = boot
        save_pipeline(args.excel, rows)       # after every model: a long run keeps its rows
    pairs = pair_rows(rows, boots)
    save_pipeline(args.excel, rows, pairs)
    if pairs:
        print("\nBoard mAP50, model A - model B [95% interval]:")
        for p in pairs:
            print(f"  {p['model']} - {p['model_b']}: {p['d50']:+.4f} "
                  f"[{p['d50_lo']:+.4f}, {p['d50_hi']:+.4f}]"
                  + ("" if p["d50_excl"] == "yes" else "  (interval includes 0)"))
    print(f"\nWorkbook: {args.excel}")
    if unfinished:
        print(f"Unfinished (run the same command again to resume): {', '.join(unfinished)}")
    if flashed:                           # untouched board: nothing to restore
        if args.restore:
            restore(flashed[-1], args)
        else:
            print("The board is still in benchmark or evaluation mode: flash the normal "
                  "sketch with deploy_to_arduino.py --model NAME --upload (or run with "
                  "--restore).")
    return 1 if unfinished else 0


def main(argv=None) -> int:
    """Build the deployment table (or hand over to --on-device); 1 if anything failed."""
    args = parse_args(argv)
    if (args.raw_maps or args.on_device) and not args.holdout_groups:
        raise SystemExit("--raw-maps and --on-device measure on the common holdout: pass "
                         "--holdout-groups")
    if not 1 <= args.frames <= 500:
        raise SystemExit("--frames takes 1..500 (each frame is kept in the chip's RAM)")
    if args.on_device:
        if not args.models:
            raise SystemExit("--on-device takes hours per model: name them with --models")
        if args.raw_maps:
            raise SystemExit("--raw-maps goes with the table and --on-device replaces it: run "
                             "them separately")
        return main_on_device(args)
    if args.images or args.no_sim or args.float or args.jpeg_quality != 90:
        raise SystemExit("--images, --jpeg-quality, --no-sim and --float go with --on-device")
    folders = select(args.dir, args.models)
    if not folders:
        raise SystemExit(f"No compressed models with a report.json in {args.dir}")

    plan = []          # (folder, artifact, report, bench, why it must be measured)
    for folder in folders:
        artifact = artifact_of(folder)
        if artifact is None:
            logger.warning(f"{folder.name}: no .espdl, skipped")
            continue
        report = read_json(folder / "report.json") or {}
        bench, why = bench_status(folder, artifact, args.frames)
        if args.rebench:
            why = "--rebench"
        if why and not fits(report, artifact):
            why = None
            bench = None
        plan.append((folder, artifact, report, bench, why))

    holdout, sources = None, {}
    if args.holdout_groups:
        holdout = common_holdout([p[0] for p in plan], args)
        for folder, artifact, report, _, _ in plan:
            sources[folder.name] = on_common(folder, artifact, report, holdout)
        n_eval = sum(1 for _, how in sources.values() if how == "to measure")
        print()
        print(f"Common holdout {holdout['id']} ({holdout['groups']}): "
              f"{holdout['description']}")
        print(f"{n_eval} model(s) to evaluate on it here (float + .espdl simulation, "
              "minutes to tens of minutes each):")
        for name, (_, how) in sources.items():
            print(f"  {name:<44} {how}")
        if args.raw_maps:
            n = min(args.raw_maps, holdout["n_images"])
            print(f"\n--raw-maps: the model alone on the board on {n} of its images, per "
                  "model: the flash plus roughly n x (inference + transfer):")
            for folder, artifact, report, _, _ in plan:
                key = f"{holdout['id']}:{n}"
                cached = (read_json(folder / ON_DEVICE_CACHE) or {}).get(key, {})
                if cached.get("espdl_sha256") == sha256(artifact):
                    state = f"on_device.json reused ({cached.get('measured')})"
                elif not fits(report, artifact):
                    state = "does not fit the flash"
                else:
                    # Transfer measured 2026-11-20: 5.26 s for 640x640x3 B (~4.3 us/B).
                    px = int(report.get("imgsz") or 640)
                    per_image = (estimate_s(report, 0) - FLASH_S) / 3 + px * px * 3 * 4.3e-6
                    state = f"~{fmt_s(FLASH_S + n * per_image)}"
                print(f"  {folder.name:<44} {state}")

    to_measure = [p for p in plan if p[4] and not args.no_bench]
    total = sum(estimate_s(p[2], args.frames) for p in to_measure)
    print(f"\n{len(plan)} model(s); {len(to_measure)} to measure on the board "
          f"({args.frames} frames each), roughly {fmt_s(total)}:")
    for folder, artifact, report, bench, why in plan:
        if not fits(report, artifact):
            state = "does not fit the flash: not flashed"
        elif why and args.no_bench:
            state = f"not measured ({why}; --no-bench)"
        elif why:
            state = f"measure, ~{fmt_s(estimate_s(report, args.frames))} ({why})"
        else:
            state = f"bench.json reused ({bench.get('measured')})"
        print(f"  {folder.name:<44} {state}")
    print()
    if args.dry_run:
        print("--dry-run: nothing was flashed or written.")
        return 0

    new = {title: [] for title in (*SIM_SHEETS, *BENCH_SHEETS)}
    processed, measured, failed = set(), [], []
    started = time.time()
    since = datetime.now().isoformat(timespec="seconds")
    flashed = []           # models the board was left running (benchmark or evaluation mode)
    for i, (folder, artifact, report, bench, why) in enumerate(plan, start=1):
        notes, bench_notes = [], []      # the Simulation row's and the Bench row's
        common = board_eval = None
        if holdout is not None:
            common, how = sources[folder.name]
            if how == "to measure":
                common, problem = measure_common(folder, artifact, report, holdout, args)
                if problem:
                    logger.warning(f"{folder.name}: {problem}")
                    notes.append(problem)
        if args.raw_maps and fits(report, artifact):
            board_eval, problem = measure_raw_maps(folder, artifact, report, holdout, args)
            if problem:
                logger.warning(f"{folder.name}: {problem}")
                notes.append(problem)
                failed.append(folder.name)
            elif board_eval.get("measured", "") >= since:
                flashed.append(folder.name)
        if not fits(report, artifact):
            notes.append("does not fit the flash")
            bench_notes.append("does not fit the flash")
        elif why and not args.no_bench:
            logger.info(f"[{i}/{len(plan)}] {folder.name}: measuring on the board "
                        f"({fmt_s(time.time() - started)} elapsed)")
            if run_bench(folder.name, args):
                measured.append(folder.name)
                flashed.append(folder.name)
                bench = read_json(folder / "bench.json")
            else:
                failed.append(folder.name)
                bench_notes.append("benchmark failed: " + ("old bench.json kept in the row"
                                                           if bench else "no latency"))
        elif why:
            bench_notes.append(f"not benchmarked ({why})")
        if bench and "mem_internal" not in bench:
            bench_notes.append("bench.json without memory (from before 2026-11-20)")
        rows = rows_for(folder, artifact, bench, notes, bench_notes, args,
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"), holdout, common,
                        board_eval)
        for title in new:
            new[title] += rows[title]
        processed.add(folder.name)
        # Saved after every model: a long run that stops halfway keeps what it measured.
        save(args.sim_excel, SIM_SHEETS, new, processed)
        save(args.bench_excel, BENCH_SHEETS, new, processed)

    print()
    print(f"Workbooks: {args.sim_excel} (PC simulation), {args.bench_excel} (board benchmark)")
    warn_mixed_sets(args.sim_excel)
    print(f"Measured on the board: {len(measured)}; failed: {len(failed)}"
          + (f" ({', '.join(failed)})" if failed else "")
          + f"; total time {fmt_s(time.time() - started)}")
    if flashed:
        if args.restore:
            restore(flashed[-1], args)
        else:
            print("The board is still in benchmark or evaluation mode: flash the normal "
                  "sketch with deploy_to_arduino.py --model NAME --upload (or run with "
                  "--restore).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/bin/bash
# Submits compress_model.py as a SLURM job: compresses a trained model for the
# XIAO ESP32-S3 (distillation, pruning and/or esp-ppq quantization into an
# .espdl that ESP-DL runs) without touching the original, and lists what came out.
#
# Usage examples (run with bash, NOT sbatch: the script submits itself)
#   bash job_compress.sh <job_suffix> [compress_model.py args...]
#
#   # The reference row: the teacher, uncompressed, at the board's resolution
#   bash job_compress.sh base192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques none --device 0
#
#   # Distil into ESPDet-Pico and quantize it (PTQ); then the same with QAT
#   # (SGD, lr0 1e-6, as Espressif's YOLO QAT tutorial; 1e-5 diverged on YOLO26n)
#   bash job_compress.sh kdptq192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques distillation quantization --device 0
#   bash job_compress.sh kdqat192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques distillation quantization --quantize qat --device 0
#
#   # All three: distil into the student, prune it iteratively, PTQ, QAT
#   bash job_compress.sh all192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques all --quantize qat --device 0
#
#   # Without distillation the techniques act on the trained YOLO26n itself:
#   # quantized (PTQ or QAT), or pruned (attention modules left unpruned) and quantized
#   bash job_compress.sh qat192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --quantize qat --device 0
#   bash job_compress.sh pptq192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques pruning quantization --device 0
#   # the all-int8 ablation of the same YOLO26 export
#   bash job_compress.sh qat8_192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --quantize qat --espdl-precision int8 --device 0
#
#   # Every fold of every run of the group, ending with mean +- sd over the
#   # runs (and, with QAT, QAT - PTQ paired per fold). Each fold chooses its
#   # epochs on its validation split and is reported on the group's holdout.
#   # Folds already done are skipped, so a job cut off by --time is
#   # resubmitted with the same command.
#   bash job_compress.sh allfolds192 --folder-id A_192_PTF --folds --imgsz 192 --techniques all --quantize qat --device 0
#
#   # A final model of train_final.py (no folds, no validation split): the
#   # recipe chosen on the folds, run with the epochs the folds settled on (its
#   # training stages keep their last epoch; QAT's epoch count is the median of
#   # the epochs its group's folds kept, so compress those folds first with the
#   # same --imgsz and techniques), measured on the test set and on the common
#   # holdout of the compare_models.py comparison of --holdout-groups (pass the
#   # same groups as that call; the holdout id is reported to match it)
#   bash job_compress.sh qatfolds640 --folder-id A_PTF --folds --imgsz 640 --techniques quantization --quantize qat --device 0
#   bash job_compress.sh afqat640 --final A_PTF_final --holdout-groups A_PTF NA_PTF --imgsz 640 \
#       --techniques quantization --quantize qat --device 0
#
#   # The board budget only, compressing nothing
#   bash job_compress.sh audit192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --audit
#
#   # Resolution sweep over the original weights, without retraining. At 640 it
#   # gives the project's ceiling; lower down, a pessimistic floor.
#   bash job_compress.sh sweep --folder-id NA_PT_1 A_PT_1 --sweep --device 0
#
#   # Calibration with 100% of the fold's training images instead of 256. Its
#   # settings differ from the default run's, so it gets its own folder
#   # (..._192px_PTQ_KD_v2), comparable side by side with it.
#   bash job_compress.sh kdcal192 --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques distillation quantization --calib-all --device 0
#
# Notes
#   The job is named tmls_comp_<job_suffix>, and so are its logs
#   (logs/compress/out/tmls_comp_<job_suffix>_out_<jobid>.txt). Everything after
#   the suffix goes straight to compress_model.py (--folder-id, or --final for a
#   final model, is required unless --sweep). Any other compress_model.py flag
#   (--prune, --qat-epochs, --calib, --no-eval, ...) is passed the same way.
#
#   Three techniques, isolated or combined, all through their libraries, over
#   the fold's trained model: distillation (Ultralytics distill_model=, into
#   Espressif's ESPDet-Pico, the only technique that swaps the model), pruning
#   (torch-pruning, iterative) and quantization with esp-ppq into an .espdl,
#   PTQ or QAT (esp-ppq trains the quantized graph, lr 1e-6, plus a float
#   control trained the same way). YOLO26 is exported as Espressif documents it:
#   one-to-one head, mixed INT8/INT16 with LUT activations (--espdl-precision
#   int8 for the ablation); the ESPDet student is int8.
#
#   ESPDet-Pico comes from esp-detection, fetched by Auxiliar/Compressed/espdet.py.
#   Compute nodes may have no internet: run `python Auxiliar/Compressed/espdet.py`
#   once on the login node before a distillation job.
#
#   The original model is never touched: each recipe writes a new folder
#   Compressed_models/<base>/<base>_<imgsz>px_<PTQ|QAT>_P_KD (only the codes of
#   the techniques that ran; BASE when none ran), <base> being the trained model
#   (A_192_PTF_1_fold0, A_PTF_final). Its .espdl carries every technique of the
#   recipe; how they ran (ratio, epochs, student, precision, calibration, base
#   model) is in its compression.json.
#
#   --techniques is authoritative: whatever is not named stays off even if its
#   flag is passed (none | quantization | pruning | distillation | all).
#   For the board, the recipe must include quantization: ESP-DL runs integer models.
#
#   No sketch update here: that step lives in deploy_to_arduino.py, which runs on
#   the PC with the board plugged in. The cluster only produces models; which one
#   gets flashed is a separate decision, and changing it needs no re-export.
#SBATCH --job-name=tmls_comp
#SBATCH --chdir=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/
#SBATCH --output=logs/compress/out/%x_out_%j.txt
#SBATCH --error=logs/compress/err/%x_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8         # Calibration and validation load images
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --partition=student
#SBATCH --gres=gpu:1              # Distillation, pruning recovery, esp-ppq and its QAT use it

# #SBATCH lines cannot take variables, so the job name has to be passed to
# sbatch on the command line: outside a job, validate and resubmit this script.
if [ -z "$SLURM_JOB_ID" ]; then
    JOB_SUFFIX="$1"
    if [ -z "$JOB_SUFFIX" ] || [[ "$JOB_SUFFIX" == -* ]]; then
        echo "Error: the first argument must be the job suffix (e.g. 'a640ptq' -> tmls_comp_a640ptq)." >&2
        echo "Usage: bash $0 <job_suffix> [compress_model.py args...]" >&2
        exit 1
    fi
    shift
    if [[ $# -eq 0 ]]; then
        echo "Error: no arguments for compress_model.py (e.g. --folder-id A_192_PTF_1 --fold 0 --imgsz 192 --techniques quantization --device 0)." >&2
        exit 1
    fi
    sbatch --job-name="tmls_comp_${JOB_SUFFIX}" "$0" "$JOB_SUFFIX" "$@"
    exit $?
fi

# Inside the job: drop the suffix, the rest are compress_model.py args
shift

START_TIME=$(date +%s)
echo "=========================================="
echo "Start Time: $(date)"
echo "=========================================="

export MPLCONFIGDIR=/path/to/tmp/matplotlib
mkdir -p $MPLCONFIGDIR

export YOLO_CONFIG_DIR="/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/.ultralytics_config"
mkdir -p $YOLO_CONFIG_DIR

# FORCE SLURM TO USE UTF-8
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export PYTHONIOENCODING=utf-8

# The project's single environment (requirements.txt).
source /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/.venv/bin/activate

# --- Pre-flight check -----------------------------------------------------
# Compute nodes often have no internet access, so a missing package -- or
# esp-detection not fetched yet -- fails the job after it waited in the
# queue. Better to know beforehand. It STOPS the job on a wrong environment
# (missing package, broken import); esp-detection not fetched only prints a
# warning, since only distillation needs it.
echo ""
echo "--- Compression dependencies ---"
# stderr goes to the out log too: a traceback here (wrong interpreter, venv
# not activated, broken install) must be visible next to "Aborting".
echo "venv: ${VIRTUAL_ENV:-NOT ACTIVATED}   python3: $(command -v python3)"
# The check imports Auxiliar/Compressed/espdet.py by a relative path, so it runs
# from the project root explicitly instead of trusting --chdir.
echo "cwd at start: $PWD"
cd /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion \
    || { echo "Aborting: the project is not at /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion on $(hostname)."; exit 1; }
echo "project: $PWD on $(hostname)   commit: $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
ls -l Auxiliar/Compressed/espdet.py 2>&1
python3 - 2>&1 <<'PY' || { echo "Aborting: fix the environment first (see the lines above)."; exit 1; }
import importlib.util as u
import sys
print(f"python {sys.executable} ({sys.version.split()[0]})", flush=True)
sys.path.insert(0, "Auxiliar/Compressed")
import espdet
missing = [m for m in ("torch", "ultralytics", "torch_pruning", "esp_ppq", "onnxsim")
           if u.find_spec(m) is None]
if missing:
    print("MISSING:", ", ".join(missing))
    print("Install them from the login node (compute nodes may have no internet):")
    print("  pip install --only-binary=:all: -r requirements.txt")
    sys.exit(1)
if not espdet.MARKER.exists():
    print("esp-detection is not fetched: run `python Auxiliar/Compressed/espdet.py` on the "
          "login node (a distillation job needs ESPDet-Pico).")
print("OK: Ultralytics, torch-pruning and esp-ppq are installed.")
PY
echo ""

cd /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/Auxiliar/Compressed

# The exit code is kept: compress_model.py returns 1 if what was asked for was
# not produced. Without this SLURM marked the job as COMPLETED even when no
# model came out.
echo "Command: python3 compress_model.py $*"
python3 compress_model.py "$@"
STATUS=$?

# --- What came out --------------------------------------------------------
echo ""
echo "--- Artifacts ---"
# Compressed_models/<base>/<model>/: one line per compressed model
(cd /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/Compressed_models 2>/dev/null \
    && find . -mindepth 2 -maxdepth 2 -type d -not -path './.*' | sed 's|^\./||' | sort) \
    || echo "(none)"
echo ""
echo "Next step, on the PC with the board:"
echo "  python Auxiliar/Compressed/deploy_to_arduino.py --list"

# Capture the end time and compute the duration
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo ""
echo "=========================================="
echo "End time: $(date)"
printf "Total duration : %02d hours, %02d minutes, %02d seconds\n" $HOURS $MINUTES $SECONDS
if [ "${STATUS:-0}" -ne 0 ]; then
    echo "RESULT: compress_model.py failed (exit code $STATUS). Look for ERROR above."
else
    echo "RESULT: OK"
fi
echo "=========================================="

exit ${STATUS:-0}

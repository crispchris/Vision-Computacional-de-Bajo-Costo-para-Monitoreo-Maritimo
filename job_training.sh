#!/bin/bash
# Submits a k-fold training group as a SLURM job: Trainings/multi_train.py runs
# train_YOLO.py --n-runs times (default 5) with different seeds, as runs
# <base-name>_1 ... <base-name>_N under Trained_models/<base-name>/.
#
# Usage examples (run with bash, NOT sbatch: the script submits itself)
#   bash job_training.sh <job_suffix> --base-name <NAME> [training args...]
#
#   # The reference configuration with online augmentation
#   bash job_training.sh af --base-name A_PTF --online-augment
#
#   # Augment v3 and no preprocessing
#   bash job_training.sh anp --base-name ANP_PT --online-augment --no-preprocessing
#
#   # Raw dataset, without source balancing or background thinning
#   bash job_training.sh raw --base-name RAW_PT --workers 6 --no-preprocessing
#
#   # Raw dataset, but still stratified by source and density
#   bash job_training.sh raws --base-name RAWS_PT --workers 6 --no-preprocessing --strata source_density
#
#   # Without the public datasets (dsP), or without single sources. A name
#   # ending in _PTF lands in PTF/ on Hugging Face.
#   bash job_training.sh nop --base-name A_noP_PTF --online-augment --exclude-sources dsP
#   bash job_training.sh nop0 --base-name A_noP0Y5_PTF --online-augment --exclude-sources dsP0 dsY5
#
#   # Fewer runs, a shorter schedule (overrides DEFAULT_ARGS)
#   bash job_training.sh short --base-name TEST_PT --n-runs 2 --epochs 100 --patience 20
#
#   # Job cut off by --time: resubmit the SAME command plus --resume. Finished
#   # runs and folds are skipped, the interrupted fold continues from its
#   # last.pt with its original seed, and the missing runs are trained.
#   bash job_training.sh anp --base-name ANP_PT --online-augment --no-preprocessing --resume
#
# Notes
#   The job is named tmls_<job_suffix>. Everything after the suffix goes to
#   multi_train.py / train_YOLO.py, after the defaults in DEFAULT_ARGS, so any
#   of those defaults can be overridden from the command line (last one wins).
#
#   Only float base models are trained here. Distillation, pruning and
#   quantization (PTQ or esp-ppq's QAT) start from one of these folds:
#   job_compress.sh (compress_model.py), in this same .venv. The final model
#   of a group (all its data, no folds) is job_train_final.sh.
#SBATCH --job-name=tmls
#SBATCH --chdir=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/
#SBATCH --output=logs/training/out/%x_out_%j.txt
#SBATCH --error=logs/training/err/%x_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16        # Important for the image dataloaders
#SBATCH --mem=90G                  # RAM to load image batches
#SBATCH --time=12:00:00            # Adjust to how long the model takes
#SBATCH --partition=student       # Make sure it goes to the partition with GPUs
#SBATCH --gres=gpu:1               # Request 1 GPU (vital for computer vision)

DEFAULT_ARGS=(--n-runs 5 --epochs 300 --patience 10 --workers 8 --background-ratio 0.2)

# #SBATCH lines cannot take variables, so the job name has to be passed to
# sbatch on the command line: outside a job, validate and resubmit this script.
if [ -z "$SLURM_JOB_ID" ]; then
    JOB_SUFFIX="$1"
    if [ -z "$JOB_SUFFIX" ] || [[ "$JOB_SUFFIX" == -* ]]; then
        echo "Error: the first argument must be the job suffix (e.g. 'af' -> tmls_af)." >&2
        echo "Usage: bash $0 <job_suffix> --base-name <NAME> [training args...]" >&2
        exit 1
    fi
    shift
    HAS_BASE_NAME=0
    for arg in "$@"; do
        if [[ "$arg" == "--base-name" || "$arg" == --base-name=* ]]; then
            HAS_BASE_NAME=1
        fi
    done
    if [ "$HAS_BASE_NAME" -eq 0 ]; then
        echo "Error: --base-name is required (it has no default on purpose)." >&2
        exit 1
    fi
    sbatch --job-name="tmls_${JOB_SUFFIX}" "$0" "$JOB_SUFFIX" "$@"
    exit $?
fi

# Inside the job: drop the suffix, the rest are training args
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

source /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/.venv/bin/activate

cd /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/Trainings

echo "Command: python3 multi_train.py train_YOLO.py ${DEFAULT_ARGS[*]} $*"
python3 multi_train.py train_YOLO.py "${DEFAULT_ARGS[@]}" "$@"
STATUS=$?

# Full train (one model on all the data): job_train_final.sh (train_final.py)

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
echo "=========================================="

exit $STATUS

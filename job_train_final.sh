#!/bin/bash
# Submits Trainings/train_final.py as a SLURM job: retrains a cross-validated
# group's configuration on all its data (one final model, <group>_final by
# default), stopping at the median best epoch of the group's folds.
#
# Usage examples (run with bash, NOT sbatch: the script submits itself)
#   bash job_train_final.sh <job_suffix> --group <GROUP> --data-from <RUN> [training args...]
#
#   # Final model of A_PTF, on the curated set (seed) of A_PTF_2
#   bash job_train_final.sh af --group A_PTF --data-from A_PTF_2 --online-augment
#
#   # Fixed stop epoch instead of the median best epoch of the folds
#   bash job_train_final.sh af --group A_PTF --data-from A_PTF_2 --online-augment --stop-epoch 120
#
#   # Groups trained with --preprocessing v1 only reproduce their curated set with
#   # PYTHONHASHSEED=0; sbatch passes the submitting environment to the job.
#   PYTHONHASHSEED=0 bash job_train_final.sh apt --group A_PT --data-from A_PT_1 --preprocessing v1
#
#   # Another output run name (must not end in _<number>)
#   bash job_train_final.sh af2 --group A_PTF --data-from A_PTF_2 --online-augment --training-id A_PTF_final_b
#
#   # Job cut off by --time: resubmit the SAME command plus --resume, it
#   # continues from last.pt (or skips it if it already reached the stop epoch).
#   bash job_train_final.sh af --group A_PTF --data-from A_PTF_2 --online-augment --resume
#
# Notes
#   The job is named tmlf_<job_suffix>. Everything after the suffix goes to
#   train_final.py, after the defaults in DEFAULT_ARGS, so any of those defaults
#   can be overridden from the command line (last one wins). Arguments that
#   train_final.py does not define are forwarded to train_YOLO.py and must be
#   the ones the group was trained with: train_final.py checks them against
#   the folds' args.yaml and aborts before training if they differ.
#   --seed and --full-train are set by train_final.py, do not pass them.
#SBATCH --job-name=tmlf
#SBATCH --chdir=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/
#SBATCH --output=logs/training/out/%x_out_%j.txt
#SBATCH --error=logs/training/err/%x_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16        # Important for the image dataloaders
#SBATCH --mem=90G                  # RAM to load image batches
#SBATCH --time=12:00:00            # One model, stopped at the group's median best epoch
#SBATCH --partition=student       # Make sure it goes to the partition with GPUs
#SBATCH --gres=gpu:1               # Request 1 GPU (vital for computer vision)

DEFAULT_ARGS=(--epochs 300 --workers 8 --background-ratio 0.2)

# #SBATCH lines cannot take variables, so the job name has to be passed to
# sbatch on the command line: outside a job, validate and resubmit this script.
if [ -z "$SLURM_JOB_ID" ]; then
    JOB_SUFFIX="$1"
    if [ -z "$JOB_SUFFIX" ] || [[ "$JOB_SUFFIX" == -* ]]; then
        echo "Error: the first argument must be the job suffix (e.g. 'af' -> tmlf_af)." >&2
        echo "Usage: bash $0 <job_suffix> --group <GROUP> --data-from <RUN> [training args...]" >&2
        exit 1
    fi
    shift
    HAS_GROUP=0
    HAS_DATA_FROM=0
    for arg in "$@"; do
        if [[ "$arg" == "--group" || "$arg" == --group=* ]]; then
            HAS_GROUP=1
        fi
        if [[ "$arg" == "--data-from" || "$arg" == --data-from=* ]]; then
            HAS_DATA_FROM=1
        fi
    done
    if [ "$HAS_GROUP" -eq 0 ] || [ "$HAS_DATA_FROM" -eq 0 ]; then
        echo "Error: --group and --data-from are required (they have no default on purpose)." >&2
        exit 1
    fi
    sbatch --job-name="tmlf_${JOB_SUFFIX}" "$0" "$JOB_SUFFIX" "$@"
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

echo "PYTHONHASHSEED: ${PYTHONHASHSEED:-<unset>}"
echo "Command: python3 train_final.py ${DEFAULT_ARGS[*]} $*"
python3 train_final.py "${DEFAULT_ARGS[@]}" "$@"
STATUS=$?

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

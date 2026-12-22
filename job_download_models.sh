#!/bin/bash
# Downloads TRAINED MODELS from Hugging Face into Trained_models/<group>/<run>/
# by running Auxiliar/Models/download_model.py, then lists what is there. For
# the dataset, use job_download_dataset.sh instead.
#
# Usage examples (submit with sbatch; arguments go straight to download_model.py)
#   # Every run of the repo that is not local yet
#   sbatch job_download_models.sh --all
#
#   # Every run of the repo, re-downloading the ones already present too
#   sbatch job_download_models.sh --all --overwrite
#
#   # Whole groups (exact names)
#   sbatch job_download_models.sh --group NA_PTF A_PTF
#
#   # Every group of a repo section (PTF: the *_PTF groups; PT: the rest)
#   sbatch job_download_models.sh --section PTF
#
#   # Specific runs, including a final model
#   sbatch job_download_models.sh --folders NA_PT_3 A_PTF_final
#
# Notes
#   --folders, --group and --section REPLACE the local copy of each selected run,
#   so any local-only changes inside Trained_models/<group>/<run>/ are lost
#   (--all skips the runs already present unless --overwrite). That is why
#   there is no default: an empty call does not download anything.
#SBATCH --job-name=tmls_d_m
#SBATCH --chdir=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/
#SBATCH --output=logs/download_models/out/%x_out_%j.txt
#SBATCH --error=logs/download_models/err/%x_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2        # Network + unzip only, no training
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --partition=student
# No --gres: downloading models does not need a GPU.

if [[ $# -eq 0 ]]; then
    echo "Error: no arguments for download_model.py (e.g. --all, --group NA_PTF)." >&2
    exit 1
fi

START_TIME=$(date +%s)
echo "=========================================="
echo "Start Time: $(date)"
echo "=========================================="

# FORCE SLURM TO USE UTF-8
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export PYTHONIOENCODING=utf-8

source /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/.venv/bin/activate

cd /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/Auxiliar/Models

echo "Command: python3 download_model.py $*"
python3 download_model.py "$@"
STATUS=$?

# --- What was left --------------------------------------------------------
echo ""
echo "--- Trained_models ---"
ls -la /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/Trained_models/*/ 2>/dev/null || echo "(does not exist)"

# Capture end time and compute duration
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
    echo "RESULT: download_model.py failed (exit code $STATUS). Look for 'Error' above."
else
    echo "RESULT: OK"
fi
echo "=========================================="

exit ${STATUS:-0}

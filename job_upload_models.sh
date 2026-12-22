#!/bin/bash
# SLURM job that uploads trained models (Trained_models/<group>/<run>) to
# Hugging Face by running Auxiliar/Models/upload_model.py. For compressed
# models: job_upload_compressed.sh.
#
# Usage examples (from Windows, through submit_upload.ps1; the -JobArgs go
# straight to upload_model.py)
#   # Whole groups
#   .\submit_upload.ps1 -JobArgs "--group NA_PTF A_PTF"
#
#   # Specific runs, including a final model
#   .\submit_upload.ps1 -JobArgs "--folders NA_PTF_1 A_PTF_final"
#
#   # Everything, over plain HTTP if the Xet upload hangs
#   .\submit_upload.ps1 -JobArgs "--all --no-xet"
#
#   # A new group into PTF/ despite its name
#   .\submit_upload.ps1 -JobArgs "--group FT_NA --section PTF"
#
#   # More upload workers, zips stored without compression
#   .\submit_upload.ps1 -JobArgs "--group A_PTF --workers 8 --no-compress"
#
# Notes
#   Do NOT submit this file directly with sbatch: submit_upload.ps1 sends
#   HF_TOKEN over SSH without writing it to the cluster, and this job exits
#   if HF_TOKEN is missing or no arguments are given.
#
#   On the repo each group sits in PTF/ (*_PTF) or PT/ (the rest); a group
#   already there stays in its section. The QAT groups (Q_*) are never uploaded.
#
#   Never add `set -x` here: it would print the token into the logs.
#SBATCH --job-name=tmls_upload
#SBATCH --chdir=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/
#SBATCH --output=logs/upload_models/out/%x_out_%j.txt
#SBATCH --error=logs/upload_models/err/%x_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4        # Zipping + parallel upload workers
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --partition=student
# No GPU needed for uploading. If the partition requires one, uncomment:
# #SBATCH --gres=gpu:1

set -eo pipefail

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "Error: HF_TOKEN is not set in the job environment." >&2
    echo "Submit this job with submit_upload.ps1 from Windows." >&2
    exit 1
fi

if [[ $# -eq 0 ]]; then
    echo "Error: no arguments for upload_model.py (e.g. --group NA_PTF)." >&2
    exit 1
fi

PROJECT_DIR=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion

# FORCE SLURM TO USE UTF-8
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export PYTHONIOENCODING=utf-8

# Avoid flooding the log with progress bars (upload_large_folder still
# prints a status report every 30 s)
export HF_HUB_DISABLE_PROGRESS_BARS=1

source "$PROJECT_DIR/.venv/bin/activate"

cd "$PROJECT_DIR/Auxiliar/Models"

python3 -u upload_model.py "$@"

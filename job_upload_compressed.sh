#!/bin/bash
# SLURM job that uploads compressed models (Compressed_models/<base>/<model>) to
# Hugging Face, to their own repo (hf_hub.COMPRESSED), by running
# Auxiliar/Compressed/upload_compressed.py. For trained models: job_upload_models.sh.
#
# Usage examples (from Windows, through submit_upload.ps1 -Compressed; the
# -JobArgs go straight to upload_compressed.py)
#   # Check the selection first on the login node (no token, nothing uploaded)
#   cd Auxiliar/Compressed && python upload_compressed.py --group A_PTF --finals-only --dry-run
#
#   # Every compressed model of one trained run
#   .\submit_upload.ps1 -Compressed -JobArgs "--run A_192_PTF_1"
#
#   # A whole group, leaving the work/ checkpoints out of the zips
#   .\submit_upload.ps1 -Compressed -JobArgs "--group A_192_PTF --no-work"
#
#   # Everything, over plain HTTP if the Xet upload hangs
#   .\submit_upload.ps1 -Compressed -JobArgs "--all --no-xet"
#
#   # Only the final models' PTQ and QAT recipes at 640 px
#   .\submit_upload.ps1 -Compressed -JobArgs "--group A_PTF --finals-only --techniques PTQ QAT --imgsz 640"
#
# Notes
#   Do NOT submit this file directly with sbatch: submit_upload.ps1 sends
#   HF_TOKEN over SSH without writing it to the cluster, and this job exits
#   if HF_TOKEN is missing or no arguments are given.
#
#   --run/--group/--all take every recipe, fold and resolution; --techniques,
#   --imgsz, --folds/--finals-only and --deployable-only narrow them down.
#   submit_upload.ps1 only lets letters, digits, spaces, '_', '-' and '.'
#   through, so shell patterns for --folders ('A_PTF_final_*') cannot be sent.
#
#   Never add `set -x` here: it would print the token into the logs.
#SBATCH --job-name=tmls_up_comp
#SBATCH --chdir=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/
#SBATCH --output=logs/upload_models/out/%x_out_%j.txt
#SBATCH --error=logs/upload_models/err/%x_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4        # Zipping + parallel upload workers
#SBATCH --mem=8G
#SBATCH --time=04:00:00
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
    echo "Error: no arguments for upload_compressed.py (e.g. --run A_192_PTF_1)." >&2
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

cd "$PROJECT_DIR/Auxiliar/Compressed"

python3 -u upload_compressed.py "$@"

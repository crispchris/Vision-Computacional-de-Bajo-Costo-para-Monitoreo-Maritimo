#!/bin/bash
# Downloads the DATASET (images + labels) from Hugging Face into
# Dataset/labeled/correct-labels/<train|test>/ by running
# Auxiliar/Datasets/download_dataset.py. For trained models, use
# job_download_models.sh instead.
#
# Usage examples (submit with sbatch; arguments go to download_dataset.py)
#   # Both splits, train and test (the default, --split both)
#   sbatch job_download_dataset.sh
#
#   # Only the train split: training only needs train
#   sbatch job_download_dataset.sh --split train
#
# Notes
#   A cluster that already has the dataset in the old layout (correct-labels/
#   images + labels) does not need to download it again: run, from the login node,
#     python3 Auxiliar/Datasets/migrate_test_split.py
#SBATCH --job-name=tmls_d_d
#SBATCH --chdir=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/
#SBATCH --output=logs/download_dataset/out/%x_out_%j.txt
#SBATCH --error=logs/download_dataset/err/%x_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8        # Unzipping thousands of images
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --partition=student
#SBATCH --gres=gpu:1

export YOLO_CONFIG_DIR="/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/.ultralytics_config"
mkdir -p $YOLO_CONFIG_DIR

# FORCE SLURM TO USE UTF-8
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export PYTHONIOENCODING=utf-8

source /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/.venv/bin/activate

cd /path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/Auxiliar/Datasets

python3 download_dataset.py "$@"

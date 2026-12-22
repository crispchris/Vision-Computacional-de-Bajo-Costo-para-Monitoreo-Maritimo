#!/bin/bash
# Deletes the hub/ and datasets/ folders of the Hugging Face cache on the
# cluster (${HF_HOME:-$HOME/.cache/huggingface}), after checking that the
# cache belongs to the user running the job.
#
# Usage examples
#   # Free the space taken by downloaded model/dataset snapshots (takes no arguments)
#   sbatch job_del_cache.sh
#
# Notes
#   Only the cache is touched: Trained_models/, Compressed_models/ and Dataset/
#   are left as they are. A missing cache folder is not an error (exit 0).
#SBATCH --job-name=tmls_del_c
#SBATCH --chdir=/path/to/Tiny_Machine_Learning_For_Aereal_Ship_Detecion/
#SBATCH --output=logs/del_cache/out/%x_out_%j.txt
#SBATCH --error=logs/del_cache/err/%x_err_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1        
#SBATCH --mem=512M                
#SBATCH --time=00:05:00          
#SBATCH --partition=student       

echo "Starting Hugging Face cache cleanup..."
echo "Current user detected: $USER"

CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"

if [ ! -d "$CACHE_DIR" ]; then
    echo "The cache directory does not exist: $CACHE_DIR"
    exit 0
fi

DIR_OWNER=$(stat -c '%U' "$CACHE_DIR")
echo "Directory owner detected: $DIR_OWNER"

if [ "$DIR_OWNER" != "$USER" ]; then
    echo "SECURITY ERROR: $CACHE_DIR belongs to '$DIR_OWNER', not '$USER'. Aborting."
    exit 1
fi

echo "Verification passed. Deleting cache..."

for subdir in hub datasets; do
    target="$CACHE_DIR/$subdir"
    if [ -d "$target" ]; then
        du -sh "$target"
        rm -rf "$target"
        echo "  Deleted: $target"
    else
        echo "  Skipped (not found): $target"
    fi
done

echo "Cache cleanup complete."
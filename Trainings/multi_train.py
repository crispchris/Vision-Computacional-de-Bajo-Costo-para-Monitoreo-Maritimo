"""
Run a training script N times in a row, each run with its own random seed and
the training id <base-name>_<i>, so the runs form one group (A_PTF_1 ... A_PTF_5).

Usage examples
--------------
# Five runs of train_YOLO.py named A_PTF_1 ... A_PTF_5 (run from Trainings/,
# as job_training.sh does); every other argument is forwarded to each run
cd Trainings
python multi_train.py train_YOLO.py --n-runs 5 --base-name A_PTF --epochs 300 --patience 10 --background-ratio 0.2 --online-augment

# Three runs at 192 px, with the default number of runs overridden
python multi_train.py train_YOLO.py --n-runs 3 --base-name A_192_PTF --imgsz 192 --online-augment

# Finish a job that was cut off: the same command plus --resume
python multi_train.py train_YOLO.py --n-runs 5 --base-name A_PTF --epochs 300 --patience 10 --background-ratio 0.2 --online-augment --resume

Notes
-----
Each run gets a fresh random seed (random.randint(1, 1_000_000)) passed as
--seed, plus --training-id <base-name>_<i>; all runs share the forwarded args.
A --seed among the forwarded args is rejected, since it would override the
per-run seed and give every run the same one.
Defaults: --n-runs 5, --base-name training. The script stops at the first run
that fails.

If a job was cut off (e.g. by the SLURM time limit), rerun the exact same
command with --resume: every run gets it, so finished runs are skipped, the
interrupted one continues from its last epoch with its original seed, and the
runs that never started are trained with fresh seeds. The training script must
support --resume, as train_YOLO.py does.
"""

import argparse
import subprocess
import sys
import random


def main():
    """Parses the arguments and trains the runs one after another."""
    parser = argparse.ArgumentParser(
        description="Run training N times with different random seeds")
    parser.add_argument("script", type=str,
                        help="Training script to execute (e.g. Trainings/train_YOLO.py)")
    parser.add_argument("--n-runs", type=int, default=5,
                        help="Number of sequential runs (default: 5)")
    parser.add_argument("--base-name", type=str, default="training",
                        help="Base name for training-id folders (default: training)")
    parser.add_argument("--resume", action="store_true",
                        help="Finish the runs of an interrupted call instead of "
                             "starting over; forwarded to every run (the script "
                             "must support --resume, as train_YOLO.py does)")

    known, forwarded = parser.parse_known_args()
    # Forwarded args come after the per-run --seed, so a user --seed would win
    # and give every run the same seed.
    if any(arg == "--seed" or arg.startswith("--seed=") for arg in forwarded):
        parser.error("--seed is set per run by multi_train.py (a fresh random seed "
                     "for each run); remove it from the command.")

    for i in range(1, known.n_runs + 1):
        seed = random.randint(1, 1_000_000)
        training_id = f"{known.base_name}_{i}"
        cmd = [
            sys.executable, known.script,
            "--seed", str(seed),
            f"--training-id={training_id}",
        ] + (["--resume"] if known.resume else []) + forwarded

        print(f"\n{'='*60}")
        if known.resume:
            # The script keeps the seed a started run already has.
            print(f"Run {i}/{known.n_runs} — {training_id} | resume (new runs get seed {seed})")
        else:
            print(f"Run {i}/{known.n_runs} — {training_id} | seed: {seed}")
        print(f"{'='*60}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"ERROR: {training_id} failed (exit code {result.returncode})")
            sys.exit(1)

    print(f"\n✓ {known.n_runs} runs completed successfully")


if __name__ == "__main__":
    main()

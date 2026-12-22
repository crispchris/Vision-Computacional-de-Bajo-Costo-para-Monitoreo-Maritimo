"""
One-off layout migrations: move trained runs from the flat layout into group
folders (locally or in the Hugging Face model repo), and the repo's groups
into its PTF/ and PT/ sections.

Usage examples
--------------
# Show how the local flat runs would be grouped, without moving anything
python Auxiliar/Models/reorganize_models.py --local --dry-run

# Move the local runs into Trained_models/<group>/<run>/ and write each group_config.json
python Auxiliar/Models/reorganize_models.py --local

# Move the repo's root-level <run>.zip into <group>/<run>.zip (server-side copies)
python Auxiliar/Models/reorganize_models.py --remote

# Show the plan for moving the repo's groups into PTF/ and PT/
python Auxiliar/Models/reorganize_models.py --sections --dry-run

# Move them, and also delete the retired QAT groups (Q_*) from the repo
python Auxiliar/Models/reorganize_models.py --sections --delete-retired

Notes
-----
--local, --remote and --sections are mutually exclusive and one is required;
--delete-retired only goes with --sections.

Before:  Trained_models/<run>/              repo: <run>.zip
After:   Trained_models/<group>/<run>/      repo: <group>/<run>.zip
         Trained_models/<group>/group_config.json   repo: <group>/group_config.json
(--sections then adds the section level in the repo only:
 <PTF|PT>/<group>/<run>.zip, the current layout.)

--local renames the folders in place (nothing is downloaded) and writes each
group's group_config.json from its runs' train_config.json. Run it on every
machine with a Trained_models in the old layout (this PC, the cluster).

--remote moves the repo's zips with server-side copies, so nothing is
uploaded again, and uploads each group's group_config.json from the local
Trained_models, which therefore has to be reorganized first and hold the
train_config.json of every run. The old root-level zips are deleted in a
second commit, and only those whose copy has the same size and hash.

A run's group is the 'group' of its train_config.json (for a final model, the
group it was retrained from), or else its name without the _<number> or
_final suffix (Trainings/model_store.py).

--sections moves every '<group>/...' of the repo into '<section>/<group>/...'
(PTF/ for *_PTF groups, PT/ for the rest; hf_hub.default_section), the same
way: server-side copies, then a second commit that deletes only the originals
whose copy has the same size and hash. Trained_models/ is not touched; it
keeps <group>/<run>/. The retired QAT groups (Q_*) are not moved: with
--delete-retired a third commit deletes them, and only if every one of their
runs is in the local Trained_models (they stay in the repo's history). While
the repo still has them, --sections refuses to run without --delete-retired:
left outside any section, they would make hf_hub.list_model_runs fail, and
with it every download and upload. A commit with nothing to delete is skipped.

Requires:
    - huggingface_hub; --remote and --sections also need a write token
      (HF_TOKEN or `hf auth login`)
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import hf_hub as hub  # noqa: E402
import model_store as ms  # noqa: E402
from upload_model import is_retired  # noqa: E402

TRAINED_DIR = ms.TRAINED_MODELS_DIR
REPO_ID = hub.MODELS.id


def parse_args():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description="Move trained runs into group folders")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--local", action="store_true", help="Reorganize Trained_models/")
    where.add_argument("--remote", action="store_true", help="Reorganize the Hugging Face repo")
    where.add_argument("--sections", action="store_true",
                       help="Move the repo's groups into its PTF/ and PT/ sections")
    parser.add_argument("--delete-retired", action="store_true",
                        help="With --sections: delete the QAT groups (Q_*) from the repo, "
                             "if every one of their runs is local (required while the "
                             "repo still has them)")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan, change nothing")
    return parser.parse_args()


def group_of(run_dir: Path) -> str:
    """The run's group: from its train_config.json, else from its name."""
    record = ms.read_json(run_dir / ms.TRAIN_CONFIG)
    return record["group"] if record else ms.run_group(run_dir.name)


def reorganize_local(dry_run: bool) -> int:
    """--local: moves flat runs into group folders and writes group configs; returns the exit code."""
    flat = sorted((d for d in TRAINED_DIR.iterdir()
                   if not d.name.startswith(".") and ms.is_run_dir(d)),
                  key=lambda d: ms.run_sort_key(d.name))
    if not flat:
        print(f"{TRAINED_DIR} has no runs outside a group folder.")
        return 0
    moves = [(run, TRAINED_DIR / group_of(run) / run.name) for run in flat]
    clashes = [str(dst) for _, dst in moves if dst.exists()]
    if clashes:
        print(f"Error: these already exist, nothing was moved: {', '.join(clashes)}")
        return 1
    groups = sorted({dst.parent for _, dst in moves})
    print(f"{len(moves)} runs into {len(groups)} groups:")
    for group in groups:
        runs = [src.name for src, dst in moves if dst.parent == group]
        print(f"  {group.name}/: {', '.join(runs)}")
    if dry_run:
        return 0
    for src, dst in moves:
        dst.parent.mkdir(exist_ok=True)
        src.rename(dst)
    for group in groups:
        config = ms.write_group_config(group)
        missing = [run.name for run in ms.run_dirs(TRAINED_DIR, group.name)
                   if run.name not in config["runs"]]
        note = f" (no {ms.TRAIN_CONFIG}: {', '.join(missing)})" if missing else ""
        print(f"  {group.name}/{ms.GROUP_CONFIG}: {len(config['runs'])} runs{note}")
    print("Done.")
    return 0


def reorganize_remote(dry_run: bool) -> int:
    """--remote: copies root-level zips into group folders, then deletes the verified originals."""
    from huggingface_hub import (CommitOperationAdd, CommitOperationCopy,
                                 CommitOperationDelete, HfApi)

    api = HfApi()
    ms.check_layout(TRAINED_DIR)
    files = {f.path: f for f in api.list_repo_tree(REPO_ID, recursive=True, repo_type="model")
             if hasattr(f, "size")}
    root_zips = sorted((p for p in files if re.fullmatch(r"[^/]+\.zip", p)),
                       key=lambda p: ms.run_sort_key(p[:-4]))
    if not root_zips:
        print("The repo has no zips at its root: already reorganized.")
        return 0

    moves = {}
    for path in root_zips:
        run = path[:-len(".zip")]
        local = ms.find_run(run, TRAINED_DIR)
        moves[path] = f"{local.parent.name if local else ms.run_group(run)}/{path}"
    groups = sorted({dst.split("/")[0] for dst in moves.values()})
    configs = {g: TRAINED_DIR / g / ms.GROUP_CONFIG for g in groups}
    missing = [g for g, path in configs.items() if not path.exists()]

    print(f"{len(moves)} zips into {len(groups)} group folders of '{REPO_ID}':")
    for group in groups:
        runs = [src[:-4] for src, dst in moves.items() if dst.startswith(group + "/")]
        records = len((ms.read_json(configs[group]) or {}).get("runs", {}))
        print(f"  {group}/: {', '.join(runs)}  [{ms.GROUP_CONFIG}: {records} records]")
    if missing:
        print(f"Error: no local {ms.GROUP_CONFIG} for {', '.join(missing)}. Download those "
              f"runs and run --local first.")
        return 1
    if dry_run:
        return 0

    print("\nCommit 1: copying the zips and adding the group configs...")
    api.create_commit(
        repo_id=REPO_ID, repo_type="model",
        commit_message="Move runs into group folders (copy) and add group_config.json",
        operations=[CommitOperationCopy(src_path_in_repo=src, path_in_repo=dst)
                    for src, dst in moves.items()]
                   + [CommitOperationAdd(path_in_repo=f"{g}/{ms.GROUP_CONFIG}",
                                         path_or_fileobj=str(configs[g])) for g in groups],
    )

    after = {f.path: f for f in api.list_repo_tree(REPO_ID, recursive=True, repo_type="model")
             if hasattr(f, "size")}

    def same(src, dst):
        """Whether the copy at `dst` has the size and LFS hash of `src`."""
        a, b = files[src], after.get(dst)
        return (b is not None and a.size == b.size
                and getattr(a.lfs, "sha256", None) == getattr(b.lfs, "sha256", None))

    verified = [src for src, dst in moves.items() if same(src, dst)]
    failed = sorted(set(moves) - set(verified))
    if failed:
        print(f"Warning: copies that do not match their source, kept at the root: "
              f"{', '.join(failed)}")

    if verified:
        print(f"Commit 2: deleting the {len(verified)} root zips whose copy matches...")
        api.create_commit(
            repo_id=REPO_ID, repo_type="model",
            commit_message="Remove root-level zips, now in their group folders",
            operations=[CommitOperationDelete(path_in_repo=src) for src in verified],
        )
    else:
        print("Commit 2 skipped: no root zip has a matching copy to delete.")
    print("Done.")
    return 1 if failed else 0


def same_file(a, b) -> bool:
    """Two entries of list_repo_tree with the same content (LFS hash, or git blob)."""
    if b is None or a.size != b.size:
        return False
    if a.lfs is not None or b.lfs is not None:
        return getattr(a.lfs, "sha256", None) == getattr(b.lfs, "sha256", None)
    return a.blob_id == b.blob_id


def sectionize_remote(dry_run: bool, delete_retired: bool) -> int:
    """--sections: moves the repo's groups into PTF/ or PT/ (optionally deleting Q_*); returns the exit code."""
    from huggingface_hub import CommitOperationCopy, CommitOperationDelete, HfApi

    api = HfApi()

    def tree():
        """{path: entry} of every file in the repo."""
        return {f.path: f for f in api.list_repo_tree(REPO_ID, recursive=True,
                                                      repo_type="model")
                if hasattr(f, "size")}

    files = tree()
    by_group: dict[str, list[str]] = {}
    for path in files:
        top, _, rest = path.partition("/")
        if rest and top not in hub.MODEL_SECTIONS:
            by_group.setdefault(top, []).append(path)
    if not by_group:
        print(f"Every group of '{REPO_ID}' is already in a section.")
        return 0

    retired = sorted(g for g in by_group if is_retired(g))
    moving = sorted(g for g in by_group if not is_retired(g))
    # A group some of whose files are already in a section stays in that one.
    placed = {}
    for path in files:
        parts = path.split("/")
        if len(parts) >= 3 and parts[0] in hub.MODEL_SECTIONS:
            placed.setdefault(parts[1], parts[0])
    section = {g: placed.get(g, hub.default_section(g)) for g in moving}
    moves = {path: f"{section[g]}/{path}" for g in moving for path in by_group[g]}
    differ = [dst for src, dst in moves.items() if dst in files
              and not same_file(files[src], files[dst])]
    if differ:
        print(f"Error: these already exist with other contents, nothing was changed: "
              f"{', '.join(differ)}")
        return 1
    to_copy = {src: dst for src, dst in moves.items() if dst not in files}

    def size(paths):
        """Total size of `paths` in GB."""
        return sum(files[p].size for p in paths) / 1024**3

    print(f"'{REPO_ID}': {len(moving)} groups into sections, {len(moves)} files "
          f"({size(moves):.2f} GB, copied server side):")
    for name in hub.MODEL_SECTIONS:
        groups = [g for g in moving if section[g] == name]
        if groups:
            print(f"  {name}/: {', '.join(groups)}")
    if len(to_copy) < len(moves):
        print(f"  ({len(moves) - len(to_copy)} already copied by an earlier run)")

    if retired:
        print(f"\nRetired QAT groups ({len(retired)}, "
              f"{size(p for g in retired for p in by_group[g]):.2f} GB):")
        not_local = []
        for g in retired:
            runs = sorted(p.split("/")[1][:-4] for p in by_group[g] if p.endswith(".zip"))
            missing = [r for r in runs if not ms.is_run_dir(TRAINED_DIR / g / r)]
            not_local += missing
            note = f"  NOT LOCAL: {', '.join(missing)}" if missing else "  (all local)"
            print(f"  {g}/: {len(runs)} runs{note}")
        if not delete_retired:
            print("Error: they are not moved into a section, and a group left outside "
                  "the sections makes every download and upload fail "
                  "(hf_hub.list_model_runs). Pass --delete-retired to delete them, after "
                  "downloading any run listed as NOT LOCAL (download_model.py --group ...).")
            return 1
        if not_local:
            print(f"Error: --delete-retired, but {len(not_local)} of their runs are not in "
                  f"{TRAINED_DIR}. Download them first (download_model.py --group ...).")
            return 1
    if dry_run:
        return 0

    if to_copy:
        print(f"\nCommit 1: copying {len(to_copy)} files into the sections...")
        api.create_commit(
            repo_id=REPO_ID, repo_type="model",
            commit_message="Move the groups into the PTF/ and PT/ sections (copy)",
            operations=[CommitOperationCopy(src_path_in_repo=src, path_in_repo=dst)
                        for src, dst in to_copy.items()])

    after = tree()
    verified = [src for src, dst in moves.items() if same_file(files[src], after.get(dst))]
    failed = sorted(set(moves) - set(verified))
    if failed:
        print(f"Warning: copies that do not match their source, originals kept: "
              f"{', '.join(failed)}")

    if verified:
        print(f"Commit 2: deleting the {len(verified)} originals whose copy matches...")
        api.create_commit(
            repo_id=REPO_ID, repo_type="model",
            commit_message="Remove the group folders outside the sections, now copied",
            operations=[CommitOperationDelete(path_in_repo=src) for src in verified])
    else:
        print("Commit 2 skipped: no original has a matching copy to delete.")

    if retired and delete_retired:
        doomed = [p for g in retired for p in by_group[g]]
        print(f"Commit 3: deleting the {len(retired)} retired QAT groups "
              f"({len(doomed)} files)...")
        api.create_commit(
            repo_id=REPO_ID, repo_type="model",
            commit_message="Remove the QAT groups (Q_*): QAT moved to compress_model.py",
            operations=[CommitOperationDelete(path_in_repo=p) for p in doomed])
    print("Done.")
    return 1 if failed else 0


def main():
    """Runs the chosen migration and exits with its code."""
    args = parse_args()
    if args.delete_retired and not args.sections:
        print("Error: --delete-retired goes with --sections")
        sys.exit(2)
    try:
        if args.local:
            sys.exit(reorganize_local(args.dry_run))
        if args.sections:
            sys.exit(sectionize_remote(args.dry_run, args.delete_retired))
        sys.exit(reorganize_remote(args.dry_run))
    except ms.LayoutError as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

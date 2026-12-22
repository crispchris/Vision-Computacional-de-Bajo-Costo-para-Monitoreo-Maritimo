#!/usr/bin/env python3
"""
TEMPORARY: move the compressed models already on Hugging Face to the new layout.

Rewrites every '<group>/<model>.zip' of hf_hub.COMPRESSED as
'<group>/<base>/<model>.zip' (migrated like a local folder) in one commit.

Usage examples
--------------
# Print the plan, read from the indexes (no zip downloaded, nothing changed)
python Auxiliar/Compressed/restructure_compressed_hub.py

# Download, migrate and rezip every old zip, then commit the move at once
python Auxiliar/Compressed/restructure_compressed_hub.py --apply

Notes
-----
    before   <group>/<old name>.zip               (archive root '<old name>/')
    after    <group>/<base>/<new name>.zip        (archive root '<new name>/')

Each model goes through migrate_compressed.plan(), the same as a local folder:
an old name (A_PTF_final_640px_espdlmix) gets its compression.json and the
current name (A_PTF_final_640px_PTQ); a current name only moves into <base>/.
The group's compressed_index.json follows: records renamed, report updated,
"base" added, schema 2.

Without --apply it only prints the plan, read from the indexes (no zip is
downloaded). With --apply it downloads each zip, rebuilds it, and makes ONE
commit that adds the new zips and indexes and deletes the old zips: the repo
is never half moved.

--apply needs a token with write access (HF_TOKEN or `hf auth login`). Delete this
script once the repo is migrated: download_compressed.py refuses the old
layout and names it.
"""

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compressed_store as store  # noqa: E402
import hf_hub as hub  # noqa: E402
import migrate_compressed as mig  # noqa: E402
from upload_compressed import INDEX, INDEX_SCHEMA  # noqa: E402

REPO = hub.COMPRESSED


def old_zips(files: list[str]) -> dict[str, list[str]]:
    """{group: [old model name]} for every '<group>/<name>.zip'."""
    found: dict[str, list[str]] = {}
    for name in files:
        m = re.fullmatch(r"([^/]+)/([^/]+)\.zip", name)
        if m:
            found.setdefault(m.group(1), []).append(m.group(2))
    return found


def plan_model(old: str, report: dict | None, workdir: Path, model_dir: Path | None = None):
    """(new folder under workdir/new, info, new report, note or None) for one model.

    `model_dir` is the extracted model; without it (the plan), a stand-in folder
    is built from the index record's report, which is all plan() reads.
    """
    if model_dir is None:
        model_dir = workdir / "plan" / old
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / store.REPORT).write_text(json.dumps(report or {}), encoding="utf-8")
        if (report or {}).get("compression"):
            (model_dir / store.COMPRESSION).write_text(
                json.dumps(report["compression"]), encoding="utf-8")
    new, result = mig.plan(model_dir, workdir / "new")
    if new is None:
        raise SystemExit(f"{old}: {result}. Nothing was changed on the repo.")
    info, new_report = result
    # info None without a compression.json: a recipe plan() cannot read (the
    # old LiteRT exports), which keeps its name and only moves into <base>/.
    note = (f"keeps its name, recipe '{new_report.get('recipe')}' unreadable"
            if info is None and not (model_dir / store.COMPRESSION).exists() else None)
    return new, info, new_report, note


def main(argv=None) -> int:
    """Print the move plan of every old zip and, with --apply, commit it."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--apply", action="store_true",
                    help="Download, rebuild and commit (without it: only print the plan)")
    args = ap.parse_args(argv)

    api = HfApi()
    files = api.list_repo_files(repo_id=REPO.id, repo_type=REPO.repo_type)
    by_group = old_zips(files)
    if not by_group:
        print(f"Nothing to move: '{REPO.id}' has no zip at <group>/<model>.zip.")
        return 0
    if args.apply:
        hub.authenticate(api)

    workdir = Path(tempfile.mkdtemp(prefix="restructure_compressed_"))
    operations, total = [], 0
    try:
        for group, names in sorted(by_group.items()):
            index = hub.remote_json(REPO, f"{group}/{INDEX}") or {"models": {}}
            records = dict(index.get("models", {}))
            print(f"{group}/")
            for old in sorted(names):
                record = records.get(old, {})
                new, info, new_report, note = plan_model(old, record.get("report"), workdir)
                base = new.parent.name
                total += 1
                extra = f"  ({note})" if note else ""
                if info and info.get("assumed"):
                    extra += f"  (assumed: {', '.join(info['assumed'])})"
                print(f"  {old}.zip\n    -> {group}/{base}/{new.name}.zip{extra}")
                if not args.apply:
                    continue

                # The real zip: extract, migrate exactly as a local folder, rezip.
                zip_path = Path(hf_hub_download(repo_id=REPO.id, repo_type=REPO.repo_type,
                                                filename=f"{group}/{old}.zip",
                                                local_dir=workdir / "download"))
                extracted = workdir / "old" / old
                hub.extract_zip(zip_path, old, extracted)
                shutil.rmtree(workdir / "new", ignore_errors=True)
                new, info, new_report, _ = plan_model(old, None, workdir, extracted)
                base = new.parent.name
                mig.apply(extracted, new, info, new_report)
                out_zip = workdir / "staging" / group / base / f"{new.name}.zip"
                out_zip.parent.mkdir(parents=True, exist_ok=True)
                hub.make_zip(new, out_zip)
                operations.append(CommitOperationAdd(
                    path_in_repo=f"{group}/{base}/{new.name}.zip", path_or_fileobj=str(out_zip)))
                operations.append(CommitOperationDelete(path_in_repo=f"{group}/{old}.zip"))

                record = records.pop(old, {})
                record.update({"base": base, "report": new_report})
                records[new.name] = record
                shutil.rmtree(new)
                zip_path.unlink()

            if args.apply:
                index_path = workdir / "staging" / group / INDEX
                index_path.write_text(json.dumps(
                    {"schema": INDEX_SCHEMA, "group": group,
                     "models": {n: records[n] for n in sorted(records)}}, indent=2),
                    encoding="utf-8")
                operations.append(CommitOperationAdd(path_in_repo=f"{group}/{INDEX}",
                                                     path_or_fileobj=str(index_path)))

        if not args.apply:
            print(f"\n{total} zip(s) to move. Nothing changed: run again with --apply.")
            return 0
        print(f"\nCommitting {total} moved zip(s) to '{REPO.id}' in one commit...")
        api.create_commit(repo_id=REPO.id, repo_type=REPO.repo_type, operations=operations,
                          commit_message="Move compressed models to <group>/<base>/<model>.zip")
        print("Done. download_compressed.py --list shows the new layout.")
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

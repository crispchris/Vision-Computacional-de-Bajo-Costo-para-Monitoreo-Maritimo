"""
The project's Hugging Face repos, and what every upload/download script shares.

Three repos, one per kind of data, all under the same user:

    DATASET     Dataset/labeled/correct-labels/<split>/ -> 'correct-labels-<split>.zip'
    MODELS      Trained_models/<group>/<run>/   -> '<section>/<group>/<run>.zip' + group_config.json
    COMPRESSED  Compressed_models/<base>/<model>/ -> '<group>/<base>/<model>.zip' + compressed_index.json

MODELS adds a level that Trained_models/ does not have: each group sits in one
of MODEL_SECTIONS, PTF/ for the *_PTF groups and PT/ for the rest unless it was
uploaded with upload_model.py --section (see default_section()).

Each script picks its repo from here:

    upload_dataset.py / download_dataset.py         -> DATASET
    upload_model.py / download_model.py             -> MODELS
    upload_compressed.py / download_compressed.py   -> COMPRESSED

(also reorganize_models.py, restructure_compressed_hub.py and latex_table.py),
so the user and the repo names live in this file only. The scripts keep what
is specific to their data (what goes into each zip, the group records); the
mechanics they all repeat (credentials, creating the repo, zipping,
extracting, listing the zips) are the functions below.

Import it from a script one level down (Auxiliar/Datasets, Auxiliar/Models,
Auxiliar/Compressed):

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import hf_hub as hub
"""

import json
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, constants, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

HF_USERNAME = "MatiasDiazCastro21"


@dataclass(frozen=True)
class HubRepo:
    """One Hugging Face repo of the project: its name, type and display label."""
    name: str
    repo_type: str  # "model" or "dataset"
    label: str      # how the messages call it

    @property
    def id(self) -> str:
        """'<user>/<name>', the repo id the Hub API takes."""
        return f"{HF_USERNAME}/{self.name}"

    @property
    def url(self) -> str:
        """The repo's web page."""
        prefix = "datasets/" if self.repo_type == "dataset" else ""
        return f"https://huggingface.co/{prefix}{self.id}"


DATASET = HubRepo("aerial-ship-detection-dataset", "dataset", "Dataset")
MODELS = HubRepo("aerial-ship-detection-models", "model", "Model repo")
COMPRESSED = HubRepo("aerial-ship-detection-compressed-models", "model",
                     "Compressed model repo")


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

def disable_xet() -> None:
    """Upload over plain HTTP instead of the Xet backend (when uploads hang).

    huggingface_hub reads HF_HUB_DISABLE_XET when it is imported, so setting
    only the environment variable afterwards does nothing; the constant it
    checks at upload time is set as well.
    """
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    constants.HF_HUB_DISABLE_XET = True


def authenticate(api: HfApi) -> str:
    """Fail fast on a missing/invalid token, before zipping anything."""
    print("\nChecking Hugging Face credentials...")
    try:
        user = api.whoami()
    except Exception as e:  # noqa: BLE001
        status = getattr(getattr(e, "response", None), "status_code", None)
        print(f"Error: could not authenticate with Hugging Face "
              f"({type(e).__name__}, HTTP {status}):\n{e}")
        sys.exit(1)
    name = user.get("name", "?")
    print(f" Authenticated as: {name}")
    return name


def ensure_repo(api: HfApi, repo: HubRepo) -> bool:
    """Create the repo (private) if it does not exist. True if it was created."""
    print(f"\nChecking if {repo.label.lower()} exists...")
    try:
        api.repo_info(repo.id, repo_type=repo.repo_type)
    except RepositoryNotFoundError:
        print(f"{repo.label} '{repo.id}' is new, creating repository...")
        api.create_repo(repo_id=repo.id, repo_type=repo.repo_type, private=True,
                        exist_ok=True)
        return True
    print(f"{repo.label} '{repo.id}' already exists.")
    return False


def print_private_notice(repo: HubRepo) -> None:
    """Tell the user a new repo is private and how to make it public."""
    print()
    print("=" * 60)
    print(f"IMPORTANT: The {repo.label.lower()} was created as PRIVATE.")
    print("For others to download it without a token:")
    print(f"  1. Go to: {repo.url}/settings")
    print("  2. Change visibility to Public")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Remote contents
# ---------------------------------------------------------------------------

def list_compressed_zips(repo: HubRepo = COMPRESSED) -> dict[str, tuple[str, str]]:
    """{model: (group, base)} for every '<group>/<base>/<model>.zip'.

    Fails on zips still at '<group>/<model>.zip', the layout before <base>/
    folders: Auxiliar/Compressed/restructure_compressed_hub.py moves them.
    """
    files = HfApi().list_repo_files(repo_id=repo.id, repo_type=repo.repo_type)
    flat = sorted(name for name in files if re.fullmatch(r"[^/]+/[^/]+\.zip", name))
    if flat:
        raise ModelLayoutError(
            f"'{repo.id}' still has {len(flat)} zip(s) at <group>/<model>.zip "
            f"({', '.join(flat[:3])}{', ...' if len(flat) > 3 else ''}). Run "
            f"Auxiliar/Compressed/restructure_compressed_hub.py --apply.")
    return {m.group(3): (m.group(1), m.group(2)) for name in files
            if (m := re.fullmatch(r"([^/]+)/([^/]+)/([^/]+)\.zip", name))}


#: Top-level folders of the MODELS repo. A group is in exactly one of them.
MODEL_SECTIONS = ("PTF", "PT")


class ModelLayoutError(RuntimeError):
    """A repo whose files do not follow the layout the scripts expect."""
    pass


def default_section(group: str) -> str:
    """Where a group goes unless told otherwise: PTF/ for *_PTF, PT/ for the rest.

    A final model (A_PTF_final) is in its group's folder, so it follows it.
    """
    return "PTF" if group.endswith("_PTF") else "PT"


def list_model_runs(repo: HubRepo = MODELS) -> tuple[dict[str, str], dict[str, str]]:
    """({run: group}, {group: section}) for every '<section>/<group>/<run>.zip'.

    Fails on what does not fit that layout: a group in two sections, or files
    still at '<group>/...', from before the sections existed.
    """
    files = HfApi().list_repo_files(repo_id=repo.id, repo_type=repo.repo_type)
    unsorted = sorted({name.split("/")[0] for name in files
                       if "/" in name and name.split("/")[0] not in MODEL_SECTIONS})
    if unsorted:
        raise ModelLayoutError(
            f"'{repo.id}' still has groups outside {'/, '.join(MODEL_SECTIONS)}/: "
            f"{', '.join(unsorted)}. Run Auxiliar/Models/reorganize_models.py --sections.")
    runs, sections = {}, {}
    for name in files:
        m = re.fullmatch(r"([^/]+)/([^/]+)/([^/]+)\.zip", name)
        if m is None:
            continue
        section, group, run = m.groups()
        if sections.setdefault(group, section) != section:
            raise ModelLayoutError(f"Group {group} is in both {sections[group]}/ and "
                                   f"{section}/ of '{repo.id}'")
        runs[run] = group
    return runs, sections


def remote_json(repo: HubRepo, filename: str) -> dict | None:
    """A JSON file of the repo, or None if it is not there."""
    try:
        path = hf_hub_download(repo_id=repo.id, filename=filename,
                               repo_type=repo.repo_type)
    except EntryNotFoundError:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def upload_staged(api: HfApi, repo: HubRepo, staging: Path, patterns: list[str],
                  workers: int) -> None:
    """Upload the files of `staging` matching `patterns`, keeping their paths.

    upload_large_folder uploads in parallel, retries failed files and can be
    resumed by re-running the script (its state is kept in staging/.cache).
    """
    api.upload_large_folder(
        repo_id=repo.id,
        folder_path=staging,
        repo_type=repo.repo_type,
        allow_patterns=patterns,
        num_workers=workers,
        print_report_every=30,
    )


# ---------------------------------------------------------------------------
# Zips
# ---------------------------------------------------------------------------

def latest_mtime(files) -> float:
    """The newest modification time among `files` (0 if none exists)."""
    return max((f.stat().st_mtime for f in files if f.is_file()), default=0)


def make_zip(src_dir: Path, zip_path: Path, compress: bool = True,
             files: list[Path] | None = None) -> None:
    """Zip `src_dir` keeping '<src_dir name>/' as the archive root
    (extract_zip() relies on that layout). `files` limits what goes in;
    by default, everything under it.

    Writes to a temporary file first and renames it at the end, so an
    interrupted run never leaves a partial .zip that a later run would
    mistake for a finished one and reuse.
    """
    if files is None:
        files = sorted(src_dir.rglob("*"))
    method = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    tmp_path = zip_path.with_name(zip_path.name + ".tmp")

    with zipfile.ZipFile(tmp_path, "w", compression=method, allowZip64=True) as zf:
        zf.write(src_dir, arcname=src_dir.name)  # root directory entry '<name>/'
        for path in files:
            zf.write(path, arcname=path.relative_to(src_dir.parent).as_posix())

    tmp_path.replace(zip_path)


def extract_zip(zip_path: Path, root_name: str, dst: Path) -> None:
    """Verify '<root_name>.zip' and extract it so its contents end up in `dst`.

    Accepts both layouts: a zip whose single root is '<root_name>/' (what
    make_zip() writes) and one with loose files (older dataset zips).
    """
    try:
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            bad = zip_ref.testzip()
            if bad:
                print(f" -> ERROR: Corrupt file inside zip: {bad}")
                sys.exit(1)

            # Never write outside dst, whatever the archive says
            for name in zip_ref.namelist():
                parts = Path(name).parts
                if name.startswith(("/", "\\")) or ".." in parts or ":" in name:
                    print(f" -> ERROR: '{zip_path.name}' has an unsafe path: {name}")
                    sys.exit(1)

            # Detect if the zip has a redundant root directory
            # e.g. NA_PT_1.zip containing NA_PT_1/fold_0/...
            top_level = {name.split("/")[0] for name in zip_ref.namelist() if "/" in name}

            if top_level == {root_name}:
                print(f" -> Extracting '{zip_path.name}' (root dir detected)...")
                dst.parent.mkdir(parents=True, exist_ok=True)
                zip_ref.extractall(dst.parent)
            else:
                print(f" -> Extracting '{zip_path.name}' into '{root_name}/'...")
                dst.mkdir(parents=True, exist_ok=True)
                zip_ref.extractall(dst)

    except zipfile.BadZipFile:
        print(f" -> ERROR: '{zip_path.name}' is corrupted. Re-run the download.")
        sys.exit(1)

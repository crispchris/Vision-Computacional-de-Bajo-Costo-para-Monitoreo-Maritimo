"""
What a dataset file name says about the image: its source and its group.

Names follow the scheme label_converter.py writes:

    dsY<n>-<m>_<frame>   train: frame of scene <m> of video source n (YouTube)
    dsP<n>-<m>_<photo>   train: photo of public dataset n (Roboflow)
    dsT<n>-<m>_<photo>   test:  source n of the test set, whatever its origin
    ds<n>...             old scheme, before the Y/P split

and the uncorrect-labels folders they come from are 'video N' / 'public N'
(uncorrect-labels/train) and 'source N' (uncorrect-labels/test).

The k-fold grouping depends on these rules (fold_pipeline.py groups images by
get_base_image_id and balances by get_source_id), so every script reads them
from here: a dataset script that parsed a name differently would count,
move or delete a different set of files than the one training uses.
"""

import re

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

TRAIN_PREFIXES = ("dsY", "dsP")   # video and public sources of the train split
TEST_PREFIX = "dsT"               # every source of the test split

# The source ID at the start of a name ('dsY3', 'dsT0', 'ds4')
_SOURCE_RE = r'ds[YPT]?\d+'


def get_base_image_id(file_stem: str) -> str:
    """Extracts the unique group ID used to keep augmentations together.

    A video frame groups with its scene (dsY3-1); a photo (dsP, dsT) is its
    own group, augmented copies included. A Roboflow name ('.rf.') groups by
    the part before '.rf.', so such dsY frames group per frame, not per scene.
    """
    stem = re.sub(r'_k\d+$', '', file_stem)
    if ".rf." in stem:
        return stem.split(".rf.")[0]
    if stem.startswith(('dsP', TEST_PREFIX)):
        return stem
    m = re.match(r'(ds[Y]?\d+-\d+)', stem)
    if m:
        return m.group(1)
    return stem


def get_source_id(file_stem: str) -> str:
    """Extracts the base dataset source identifier (e.g. dsY16, dsP3, dsT0, ds16).

    Only the start of the name is read, so a full file name ('dsY3-1_x.jpg')
    gives the same answer as its stem. 'other' if it has no source prefix.
    """
    m = re.match(f'({_SOURCE_RE})', file_stem)
    if m:
        return m.group(1)
    return "other"


def is_test_source(source_id: str) -> bool:
    """Whether a source ID belongs to the test split (dsT)."""
    return source_id.startswith(TEST_PREFIX)


def parse_source_spec(spec: str) -> str:
    """A train source selector in canonical case: a kind, 'dsY' or 'dsP' (every
    source of it), or one source ID, 'dsY5' or 'dsP0'. ValueError otherwise."""
    m = re.fullmatch(r'ds([yp])(\d*)', spec.strip(), re.IGNORECASE)
    if m is None:
        raise ValueError(f"'{spec}' is not a train source: use dsY or dsP for every "
                         f"source of that kind, or an ID such as dsY5 or dsP0")
    return f"ds{m.group(1).upper()}{m.group(2)}"


def matches_source_spec(source_id: str, spec: str) -> bool:
    """Whether a source ID ('dsP0') falls under a selector ('dsP' or 'dsP0')."""
    if spec in TRAIN_PREFIXES:
        return re.fullmatch(rf'{spec}\d+', source_id) is not None
    return source_id == spec


def sort_source_spec_key(spec: str) -> tuple:
    """Sort key for selectors: the kinds first (dsY, dsP), then the IDs."""
    if spec in TRAIN_PREFIXES:
        return (0, TRAIN_PREFIXES.index(spec), 0)
    return (1, *sort_source_key(spec))


def has_source_prefix(name: str, prefix: str) -> bool:
    """Whether `name` starts with the ID `prefix` and not with a longer one:
    'dsY1-0_x' and 'dsY1_x' have 'dsY1', 'dsY10-0_x' does not. Works for
    temporary prefixes too ('__tmp_dsY1')."""
    return name.startswith(prefix) and not name[len(prefix):len(prefix) + 1].isdigit()


SPLIT_OF_PREFIX = {"dsY": "train", "dsP": "train", TEST_PREFIX: "test"}
FOLDER_TYPE_OF_PREFIX = {"dsY": "video", "dsP": "public", TEST_PREFIX: "source"}


def sort_source_key(src: str) -> tuple:
    """Sort key: dsY < dsP < ds < dsT (numeric within each prefix), 'other' last."""
    if src == "other":
        return (99, 999999)
    m = re.match(r'ds([YPT]?)(\d+)', src)
    if m:
        prefix_weight = {"Y": 0, "P": 1, "": 2, "T": 3}.get(m.group(1), 2)
        return (prefix_weight, int(m.group(2)))
    return (99, 999999)


def source_folder_number(folder) -> int:
    """N of an uncorrect-labels 'video N' / 'public N' / 'source N' folder
    (0 if it has none).

    Takes a Path (or anything with .name); sorts the folders of one kind.
    """
    match = re.search(r'(?:video|public|source)\s*(\d+)', folder.name, re.IGNORECASE)
    return int(match.group(1)) if match else 0


def uncorrect_label_sources(split_dir, split="train"):
    """[(source_id, folder)] of the folders of uncorrect-labels/<split>, as
    label_converter.py names them, by POSITION:

      train: the video folders sorted by N are dsY0, dsY1, ... and every other
             folder, sorted by N, is dsP0, dsP1, ... ('video 3' is dsY2 only
             while video 1 and video 2 exist)
      test:  every folder sorted by N is dsT0, dsT1, ... ('source 1' is dsT0)
    """
    folders = [d for d in split_dir.iterdir() if d.is_dir()]
    if split == "test":
        return [(f"{TEST_PREFIX}{i}", d)
                for i, d in enumerate(sorted(folders, key=source_folder_number))]
    videos = sorted((d for d in folders if "video" in d.name.lower()), key=source_folder_number)
    publics = sorted((d for d in folders if "video" not in d.name.lower()), key=source_folder_number)
    return ([(f"dsY{i}", d) for i, d in enumerate(videos)]
            + [(f"dsP{i}", d) for i, d in enumerate(publics)])


def select_sources(sources, wanted):
    """The source IDs in `wanted`, each given as an ID ('dsY2') or as its
    uncorrect-labels folder name ('video 3'). Exits listing the valid ones if
    one does not exist."""
    by_name = {}
    for source_id, folder in sources:
        by_name[source_id.lower()] = source_id
        by_name[folder.name.lower()] = source_id
    selected, unknown = [], []
    for w in wanted:
        source_id = by_name.get(w.strip().lower())
        if source_id is None:
            unknown.append(w)
        elif source_id not in selected:
            selected.append(source_id)
    if unknown:
        valid = ", ".join(f"{s} ('{f.name}')" for s, f in sources)
        raise SystemExit(f"Unknown source(s): {', '.join(unknown)}. Valid: {valid}")
    return selected

#!/usr/bin/env python3
"""
Find copies of images across the dataset, so the test set never holds a
picture the models trained on (and the other way round).

Usage examples
--------------
# Check every test source against train (and the other test sources)
python Auxiliar/Datasets/duplicates.py

# Check every train source against test
python Auxiliar/Datasets/duplicates.py --split train

# One test source, by folder name, with a looser near-copy threshold
python Auxiliar/Datasets/duplicates.py --split test --source "source 2" --min-similarity 0.85

# Two train sources, by ID, on a dataset root other than Dataset/
python Auxiliar/Datasets/duplicates.py --split train --source dsY2 dsP0 --dataset-dir D:/Dataset

Notes
-----
Every pair found is written to Dataset/labeled/duplicates_<split>.tsv (under
--dataset-dir/labeled). The exit code is 1 when some image is also in the
other split, else 0. label_converter.py runs the same check on the sources it
is about to convert, before touching any file.

Two kinds of copy:

  - exact: the same file bytes (md5);
  - near:  the same picture re-encoded, resized, flipped or rotated by 90°.
    Each image is reduced to a 32x32 grayscale thumbnail with its smooth
    background removed (the thumbnail minus a 4x4 copy of itself scaled back
    up) and averaged down to 16x16 values, so what remains is the structure
    (ships, wakes, coast) and not the lighting gradient of the sea, which
    makes unrelated aerial shots look alike. Two images are near copies when
    the cosine similarity of those fingerprints, under the best of the 8
    flips/rotations, is at least --min-similarity (0.95; see
    DEFAULT_MIN_SIMILARITY for how it was calibrated). A re-encoded, resized
    or flipped copy scores about 0.99; the closest pair of different pictures
    found scored 0.932 (two ships photographed the same way).
    Near matches just above the threshold deserve a look before acting.

It does not catch crops, small-angle rotations or strong color edits, so
finding nothing is evidence, not proof. Images with no structure left once the
background is removed (open sea, a plain gradient) cannot be compared this way
and are only checked for exact copies; they are counted as 'flat'.

What is compared, for the sources being checked:
  - against the OTHER split (the leak that matters): its correct-labels and
    its uncorrect-labels source folders;
  - against the other sources of the SAME split (converted or not);
  - within each source (test sources only): repeated pictures weigh more in
    the test metrics. Copies Roboflow made of one original ('.rf.' names
    sharing the part before it) are counted apart.

Every image is compared with every other one (a matrix product, no index
that could miss a pair). Fingerprints are cached in
Auxiliar/Datasets/.cache/image_fingerprints.npz (per path, size and
modification time), so only new or changed images are read again.
"""

import argparse
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import project_paths as paths  # noqa: E402
from dataset_names import (  # noqa: E402
    IMAGE_SUFFIXES, get_source_id, select_sources, uncorrect_label_sources,
)

# Calibrated on the train pool (16,024 images, 2026-11-09). Copies of 1,000
# pool images searched among the whole pool came out at >= 0.988 when
# re-encoded (JPEG q=30), resized to 25-50%, flipped, rotated by 90/270 or
# desaturated, and >= 0.921 (1st percentile 0.948; 97.5% >= 0.95) with +30%
# brightness. Pairs of different pictures reached 0.895 between
# YouTube frames (dsY) and Roboflow photos (dsP) -- one bright compact object
# on a plain background -- and 0.932 between the first test source and dsP0:
# two different ships photographed side-on across the horizon (checked by
# eye). Same-composition photos are the false matches to expect; 0.95 leaves
# them out.
DEFAULT_MIN_SIMILARITY = 0.95
FLAT_STD = 2.0               # std (gray levels) of the background-free thumbnail below which it is 'flat'
SIDE = 16                    # fingerprint: SIDE x SIDE values
CACHE_PATH = Path(__file__).resolve().parent / ".cache" / "image_fingerprints.npz"
REPORT_NAME = "duplicates_{split}.tsv"


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------

def fingerprint(path):
    """(md5, unit vector of SIDE*SIDE float32, flat). Unreadable files are flat."""
    data = path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    try:
        with Image.open(path) as im:
            im.draft("L", (128, 128))      # JPEG: decode at reduced size, much faster
            thumb = im.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    except (OSError, ValueError):
        return md5, np.zeros(SIDE * SIDE, np.float32), True
    t = np.asarray(thumb, dtype=np.float32)
    # The smooth background: down to 4x4 and back up
    low = np.asarray(Image.fromarray(t).resize((4, 4), Image.Resampling.BILINEAR)
                     .resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    hp = t - low
    v = hp.reshape(SIDE, 32 // SIDE, SIDE, 32 // SIDE).mean(axis=(1, 3)).ravel()
    v = v - v.mean()
    std = float(v.std())
    if std < FLAT_STD:
        return md5, np.zeros(SIDE * SIDE, np.float32), True
    return md5, (v / np.linalg.norm(v)).astype(np.float32), False


class FingerprintCache:
    """Fingerprints by path + size + mtime, kept in one .npz."""

    def __init__(self, path=CACHE_PATH):
        """Load the cache at `path` (empty if missing, unreadable or of another SIDE)."""
        self.path = path
        self.index, self.md5, self.vecs, self.flat = {}, [], [], []
        try:
            with np.load(path, allow_pickle=False) as z:
                if int(z["side"]) == SIDE:
                    keys = z["keys"].tolist()
                    self.md5 = z["md5"].tolist()
                    self.vecs = list(z["vecs"].astype(np.float32))
                    self.flat = z["flat"].tolist()
                    self.index = {k: i for i, k in enumerate(keys)}
        except (FileNotFoundError, KeyError, ValueError, OSError):
            pass
        self.keys = list(self.index)
        self.dirty = False

    def get(self, img):
        """(md5, vector, flat) of an image, computed only if not cached."""
        st = img.stat()
        key = f"{img.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        i = self.index.get(key)
        if i is None:
            m, v, f = fingerprint(img)
            i = len(self.keys)
            self.index[key] = i
            self.keys.append(key)
            self.md5.append(m)
            self.vecs.append(v)
            self.flat.append(f)
            self.dirty = True
        return self.md5[i], self.vecs[i], self.flat[i]

    def save(self):
        """Write the .npz atomically if anything new was added."""
        if not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez_compressed(tmp, side=SIDE, keys=np.array(self.keys), md5=np.array(self.md5),
                            vecs=np.array(self.vecs, dtype=np.float16), flat=np.array(self.flat))
        tmp.replace(self.path)
        self.dirty = False


@dataclass
class ImageSet:
    """Images with their md5s, fingerprints (N, SIDE*SIDE) and flat flags."""
    paths: list
    md5: list
    vecs: np.ndarray
    flat: np.ndarray

    @classmethod
    def build(cls, images, cache, label=""):
        """Fingerprint `images` through the cache (saving it every 2000 new reads)."""
        images = list(images)
        md5, vecs, flat = [], [], []
        new = 0
        for img in images:
            known = len(cache.keys)
            m, v, f = cache.get(img)
            md5.append(m)
            vecs.append(v)
            flat.append(f)
            if len(cache.keys) > known:          # read from disk, not from the cache
                new += 1
                if new % 2000 == 0:
                    print(f"    read {new} new images ({len(images)} {label})".rstrip())
                    cache.save()
        cache.save()
        arr = np.array(vecs, dtype=np.float32).reshape(-1, SIDE * SIDE)
        return cls(images, md5, arr, np.array(flat, dtype=bool))


def images_in(folder):
    """Sorted image files directly in `folder` ([] if it does not exist)."""
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def _variants(vecs):
    """(M, 8, D): each fingerprint under the 8 flips/rotations of the square."""
    sq = vecs.reshape(-1, SIDE, SIDE)
    out = []
    for k in range(4):
        r = np.rot90(sq, k, axes=(1, 2))
        out += [r, r[:, :, ::-1]]
    return np.stack(out, axis=1).reshape(len(vecs), 8, SIDE * SIDE)


def most_similar(query, ref, same=False, q_chunk=256, r_chunk=8192):
    """For each query image: (similarity, index) of its closest ref image,
    over the 8 flips/rotations of the query. Flat images on either side never
    match (similarity -1). With same=True (query is ref) an image does not
    match itself."""
    m, n = len(query.paths), len(ref.paths)
    best = np.full(m, -1.0, dtype=np.float32)
    arg = np.full(m, -1, dtype=np.int64)
    if not m or not n:
        return best, arg
    for i in range(0, m, q_chunk):
        q = _variants(query.vecs[i:i + q_chunk])                 # (qc, 8, D)
        qc = len(q)
        for j in range(0, n, r_chunk):
            r = ref.vecs[j:j + r_chunk]                          # (rc, D)
            s = (q.reshape(qc * 8, -1) @ r.T).reshape(qc, 8, len(r)).max(axis=1)
            s[:, ref.flat[j:j + r_chunk]] = -1.0
            if same:
                rows = np.arange(i, i + qc)
                cols = rows - j
                ok = (cols >= 0) & (cols < len(r))
                s[ok.nonzero()[0], cols[ok]] = -1.0
            k = s.argmax(axis=1)
            sk = s[np.arange(qc), k]
            better = sk > best[i:i + qc]
            best[i:i + qc][better] = sk[better]
            arg[i:i + qc][better] = k[better] + j
    best[query.flat] = -1.0
    return best, arg


def matches(query, ref, min_similarity, same=False):
    """[(query index, ref index, similarity, 'exact'|'near')], one per query
    image with a copy in ref (exact if there is one, else the most similar)."""
    found = {}
    by_md5 = {}
    for k, m in enumerate(ref.md5):
        by_md5.setdefault(m, []).append(k)
    for i, m in enumerate(query.md5):
        # another file with the same bytes (not the image itself when same=True)
        k = next((j for j in by_md5.get(m, ()) if not (same and j == i)), None)
        if k is not None:
            found[i] = (i, k, 1.0, "exact")
    sim, arg = most_similar(query, ref, same=same)
    for i in np.nonzero(sim >= min_similarity)[0]:
        if int(i) not in found:
            found[int(i)] = (int(i), int(arg[i]), float(sim[i]), "near")
    return [found[i] for i in sorted(found)]


def rf_original(path):
    """The original name Roboflow's augmented copies share: 'x_jpg' of
    'x_jpg.rf.abc.jpg', with any dataset ID prefix ('dsT0-0_') removed."""
    stem = path.stem
    if ".rf." not in stem:
        return None
    base = stem.split(".rf.")[0]
    sid = get_source_id(base)
    if sid != "other" and base.startswith(sid):
        base = base[len(sid):].lstrip("-0123456789").lstrip("_")
    return base


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

@dataclass
class SourceFindings:
    """The copies found for one source, by where the copy is."""
    source_id: str
    folder: str
    images: int
    flat: int
    other_split: list = field(default_factory=list)
    same_split: list = field(default_factory=list)
    within: list = field(default_factory=list)
    within_rf: int = 0


@dataclass
class Report:
    """The result of check_sources(): findings per source and the .tsv rows."""
    split: str
    min_similarity: float
    sources: list
    rows: list          # (category, source, kind, similarity, image, copy) for the .tsv
    path: Path = None

    @property
    def other_split_total(self):
        """How many checked images also appear in the other split."""
        return sum(len(s.other_split) for s in self.sources)


def _rel(p, labeled):
    """`p` relative to Dataset/labeled when inside it, else as given."""
    try:
        return Path(p).resolve().relative_to(labeled.resolve()).as_posix()
    except ValueError:
        return str(p)


def check_sources(labeled, split, sources, selected, min_similarity=DEFAULT_MIN_SIMILARITY,
                  cache=None, write=True):
    """Look for copies of the images of sources[i] (i in selected) of `split`.

    `labeled` is Dataset/labeled; `sources` = uncorrect_label_sources() of
    the split. Reads files only; writes the fingerprint cache and, with
    write=True, the report Dataset/labeled/duplicates_<split>.tsv.
    """
    cache = cache or FingerprintCache()
    other = "train" if split == "test" else "test"
    sel_ids = {sources[i][0] for i in selected}

    print(f"\nLooking for copies of {len(selected)} {split} source(s) "
          f"(exact, and near with similarity >= {min_similarity:g})...")
    other_imgs = images_in(labeled / "correct-labels" / other / "images")
    other_ul = labeled / "uncorrect-labels" / other
    if other_ul.is_dir():
        for _, folder in uncorrect_label_sources(other_ul, other):
            other_imgs += images_in(folder / "images")
    converted = images_in(labeled / "correct-labels" / split / "images")
    same_imgs = [p for p in converted if get_source_id(p.stem) not in sel_ids]
    for k, (sid, folder) in enumerate(sources):
        if k not in selected:
            same_imgs += images_in(folder / "images")

    ref_other = ImageSet.build(other_imgs, cache, f"{other} images")
    ref_same = ImageSet.build(same_imgs, cache, f"other {split} images")

    findings, rows = [], []
    for i in selected:
        sid, folder = sources[i]
        # A source's images: still in its folder, or already converted into
        # correct-labels/<split> (named after its ID)
        own = images_in(folder / "images") + [p for p in converted if get_source_id(p.stem) == sid]
        q = ImageSet.build(own, cache, f"{sid} images")
        f = SourceFindings(sid, folder.name, len(q.paths), int(q.flat.sum()))
        checks = [(f"in {other}", ref_other, False, f.other_split),
                  (f"other {split} sources", ref_same, False, f.same_split)]
        if split == "test":
            checks.append(("within the source", q, True, f.within))
        for category, ref, same, bucket in checks:
            for qi, ri, s, kind in matches(q, ref, min_similarity, same=same):
                a, b = q.paths[qi], ref.paths[ri]
                if same and rf_original(a) is not None and rf_original(a) == rf_original(b):
                    f.within_rf += 1
                    continue
                bucket.append((a, b, s, kind))
                rows.append((category, sid, kind, f"{s:.3f}", _rel(a, labeled), _rel(b, labeled)))
        findings.append(f)

    report = Report(split, min_similarity, findings, rows)
    if write:
        report.path = labeled / REPORT_NAME.format(split=split)
        lines = ["category\tsource\tkind\tsimilarity\timage\tcopy"]
        lines += ["\t".join(map(str, r)) for r in rows]
        report.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print_report(report, labeled)
    return report


def print_report(report, labeled, examples=3):
    """Print per source the copy counts and the `examples` most similar pairs."""
    other = "train" if report.split == "test" else "test"
    for f in report.sources:
        flat = f", {f.flat} flat or unreadable (only exact copies checked)" if f.flat else ""
        print(f"\n  {f.source_id} ('{f.folder}'): {f.images} images{flat}")
        buckets = [(f"also in {other}", f.other_split),
                   (f"also in other {report.split} sources", f.same_split)]
        if report.split == "test":
            buckets.append(("repeated within the source", f.within))
        for label, bucket in buckets:
            exact = sum(1 for b in bucket if b[3] == "exact")
            mark = "  <-- LEAK" if bucket and label == f"also in {other}" else ""
            print(f"    {label}: {len(bucket)} ({exact} exact, {len(bucket) - exact} near){mark}")
            for a, b, s, kind in sorted(bucket, key=lambda x: -x[2])[:examples]:
                print(f"      {kind} {s:.3f}: {_rel(a, labeled)}  ~  {_rel(b, labeled)}")
            if len(bucket) > examples:
                print(f"      ... {len(bucket) - examples} more")
        if f.within_rf:
            print(f"    Roboflow copies of one original inside the source: {f.within_rf}")
    if report.path:
        print(f"\n  Every pair: {report.path}")


def main():
    """Check the selected sources; returns 1 if any image is in the other split."""
    ap =argparse.ArgumentParser(description="Find copies of images between the dataset's splits.")
    ap.add_argument("--split", choices=paths.SPLITS, default="test",
                    help="Whose sources to check (default: test, against train)")
    ap.add_argument("--source", nargs="+", default=None,
                    help="Only these sources of the split (ID or folder name)")
    ap.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY,
                    help=f"Similarity (-1..1) from which two images are near copies "
                         f"(default {DEFAULT_MIN_SIMILARITY}); lower it to catch more, at the "
                         "cost of more false matches")
    ap.add_argument("--dataset-dir", type=Path, default=paths.DATASET_DIR)
    args = ap.parse_args()

    labeled = args.dataset_dir / "labeled"
    split_dir = labeled / "uncorrect-labels" / args.split
    if not split_dir.is_dir():
        raise SystemExit(f"{split_dir} does not exist")
    sources = uncorrect_label_sources(split_dir, args.split)
    if args.source:
        wanted = select_sources(sources, args.source)
        selected = [i for i, (s, _) in enumerate(sources) if s in wanted]
    else:
        selected = list(range(len(sources)))
    if not selected:
        raise SystemExit(f"No sources in {split_dir}")
    report = check_sources(labeled, args.split, sources, selected, args.min_similarity)
    return 1 if report.other_split_total else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Shared dataset preparation pipeline for aerial ship detection
=============================================================
Single source of truth for the preprocessing that turns the train pool
``Dataset/labeled/correct-labels/train`` into cross-validation folds.
Library only (no CLI): train_YOLO.py, train_final.py and
Auxiliar/Models/simulate_folds.py, inspect_fold.py, compare_models.py and
inspect_unseen.py import it, as does Auxiliar/Datasets/eda_dataset.ipynb.

Previously this logic was copy-pasted into three files (``train_YOLO.py``,
``simulate_folds.py``, ``inspect_fold.py``) and had already drifted apart.
Every consumer now imports from here, so a simulation is guaranteed to
reproduce a real training run for the same seed.

Stages, in order (the order matters — each consumes the global RNG):
  1.   scan_dataset        pair images with labels, cache label stats
       exclude_sources     drop the --exclude-sources sources (no RNG used)
  1.5  balance_sources     cap over-represented sources, keeping groups intact
  2.   thin_backgrounds    two-phase background thinning
       (1.5 and 2 are skipped when PreprocessConfig.preprocess is False)
  3.   build_strata        density strata + rare-stratum collapse
       (density bins adapted per source in v3, fixed in v1/v2; with
       PreprocessConfig.strata resolving to 'ship_bg', build_plain_strata
       instead: ship vs background only)
  4.   make_splitter       StratifiedGroupKFold / GroupKFold / StratifiedKFold
       (or balanced_group_assignment for split_method 'balanced', no RNG)

PreprocessConfig.version selects the pipeline revision; older revisions are
kept so the folds of runs trained with them can be regenerated.

The second half of the file is the reporting layer: composition diagnostics
that describe a split without ever altering it.

This module deliberately imports **no** torch/ultralytics, so analysis tools
can use it without paying for a deep-learning stack.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

# The naming rules live in dataset_names.py so the dataset scripts share them;
# they are re-exported here (fp.get_source_id, ...) for the code that reads them from fp.
from dataset_names import (  # noqa: F401
    IMAGE_SUFFIXES, TEST_PREFIX, get_base_image_id, get_source_id, is_test_source,
    matches_source_spec, parse_source_spec, sort_source_key, sort_source_spec_key,
)


class PipelineError(RuntimeError):
    """Raised instead of sys.exit() so callers decide how to fail."""


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

class _Out:
    """Plain-text reporting in the style of git's own output.

    No timestamps and no level prefixes: this is a report meant to be read, not
    a log meant to be grepped.  Sections are flush left, their contents indented,
    and per-item detail (one line per group, per stratum) is hidden unless
    ``verbose`` is on, because the interesting datasets have hundreds of groups.
    """

    def __init__(self) -> None:
        """Starts enabled, with per-item detail hidden."""
        self.verbose = False
        self.enabled = True

    def line(self, text: str = "") -> None:
        """Prints one line, unless output is disabled."""
        if self.enabled:
            print(text)

    def section(self, title: str, note: str = "") -> None:
        """Starts a section: a blank line, then its title and optional note."""
        if not self.enabled:
            return
        print()
        print(f"{title}{'  ' + note if note else ''}")

    def item(self, text: str) -> None:
        """One indented line of a section."""
        self.line(f"  {text}".rstrip())

    def detail(self, text: str) -> None:
        """One line per group/stratum. Only shown with --verbose."""
        if self.verbose:
            self.line(f"    {text}")

    def note(self, text: str) -> None:
        """Closing summary of a section."""
        self.line(f"  {text}")

    def warn(self, text: str) -> None:
        """An indented 'warning:' line."""
        self.line(f"  warning: {text}")

    def table(self, header: str, rows: list[str]) -> None:
        """An indented header line followed by its rows."""
        if not self.enabled:
            return
        self.line(f"  {header}")
        for r in rows:
            self.line(f"  {r}")


out = _Out()


# ---------------------------------------------------------------------------
# Tunables (previously magic numbers scattered across three files)
# ---------------------------------------------------------------------------

DENSITY_LOW_MAX = 2       # 1-2 ships   -> _low
DENSITY_MEDIUM_MAX = 6    # 3-6 ships   -> _medium
                          # 7+  ships   -> _high

COARSE_BIN_FACTOR = 3     # a density bin needs >= n_folds * 3 members to stay fine-grained
SEARCH_ITERS = 1000       # shuffles in the combinatorial group search
SEARCH_TOLERANCE_PCT = 0.05
MAX_SHIP_LOSS_PCT = 0.05  # phase 2 aborts if it would drop more ships than this
MIN_BOX_AREA = 1e-5       # normalised w*h below this is reported as degenerate
MIN_BG_PER_GROUP = 2      # never thin a group below this many backgrounds
MAX_REBALANCE_PASSES = 50 # local-search passes in the balanced assigner
BG_RATIO_SANE_LOW = 0.05
BG_RATIO_SANE_HIGH = 0.60

POOLED_BG = "__pooled_bg"

PREPROCESSING_VERSIONS = ("v1", "v2", "v3")
DEFAULT_PREPROCESSING = "v3"

STRATA_MODES = ("auto", "source_density", "ship_bg")


# ---------------------------------------------------------------------------
# Filesystem scan (done once; every later stage reads the cache)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LabelStat:
    """Cached facts about one label file.

    ``is_empty`` mirrors the original ``stat().st_size == 0`` test and is kept
    separate from ``n_ships`` on purpose: a whitespace-only label file has a
    non-zero size but zero annotation lines, and the original code treats it as
    ship-bearing.  Collapsing the two would silently change the strata.
    """
    is_empty: bool
    n_ships: int


@dataclass
class LabelIssues:
    """Data-quality counters collected during the scan.

    Nothing in the pipeline used to validate the annotations at all.  These are
    warnings, not errors: the point is that a future dataset regeneration cannot
    introduce malformed labels silently.
    """
    malformed_lines: int = 0
    bad_class: Counter = field(default_factory=Counter)
    out_of_range: int = 0
    degenerate: int = 0
    duplicate_boxes: int = 0
    total_boxes: int = 0

    @property
    def any(self) -> bool:
        """Whether any issue was found."""
        return bool(
            self.malformed_lines or self.bad_class or self.out_of_range
            or self.degenerate or self.duplicate_boxes
        )

    def log(self) -> None:
        """Reports the issues as one 'labels:' line (or 'labels: clean')."""
        problems = []
        if self.malformed_lines:
            problems.append(f"{self.malformed_lines} malformed")
        if self.bad_class:
            problems.append(f"{sum(self.bad_class.values())} wrong class")
        if self.out_of_range:
            problems.append(f"{self.out_of_range} out of range")
        if self.degenerate:
            problems.append(f"{self.degenerate} near-zero area")
        if self.duplicate_boxes:
            problems.append(f"{self.duplicate_boxes} duplicate")
        if problems:
            out.item(f"labels: {', '.join(problems)}")
        else:
            out.item("labels: clean")


@dataclass
class DatasetScan:
    """Immutable-by-convention result of one pass over the dataset."""
    root: Path
    images: list[Path]
    labels: list[Path]
    stats: dict[str, LabelStat]
    issues: LabelIssues = field(default_factory=LabelIssues)

    def __len__(self) -> int:
        """Number of image/label pairs."""
        return len(self.images)


def _inspect_label(text: str, issues: LabelIssues) -> int:
    """Counts annotation lines and accumulates data-quality issues.

    Returns the number of annotation lines, matching the original
    ``len(read_text().strip().splitlines())`` exactly so the strata do not move.
    """
    lines = text.strip().splitlines()
    seen: set[tuple] = set()
    for line in lines:
        parts = line.split()
        issues.total_boxes += 1
        if len(parts) != 5:
            issues.malformed_lines += 1
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = (float(p) for p in parts[1:])
        except ValueError:
            issues.malformed_lines += 1
            continue
        if cls != 0:
            issues.bad_class[cls] += 1
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            issues.out_of_range += 1
        if w * h < MIN_BOX_AREA:
            issues.degenerate += 1
        key = (cls, round(x, 5), round(y, 5), round(w, 5), round(h, 5))
        if key in seen:
            issues.duplicate_boxes += 1
        seen.add(key)
    return len(lines)


def scan_dataset(dataset_dir: Path, *, sort_files: bool = False) -> DatasetScan:
    """Pairs every image with its label, caches label facts and validates them.

    Replaces the four independent ``stat()`` sweeps and two ``read_text()``
    sweeps the original code performed per run.

    ``sort_files`` makes the traversal order independent of the filesystem.
    It defaults to False because it changes which groups each ``random.shuffle``
    touches, i.e. it changes the folds for a given seed.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise PipelineError(f"Dataset directory '{dataset_dir}' does not exist.")

    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    if not images_dir.is_dir():
        raise PipelineError(f"Missing images directory: {images_dir}")

    entries = images_dir.iterdir()
    if sort_files:
        # By name, not by Path: WindowsPath compares case-insensitively, so
        # sorted(paths) put dsP0/dsY files in another order than on Linux,
        # where every run was trained, and the same seed drew other images.
        entries = sorted(entries, key=lambda p: p.name)

    images: list[Path] = []
    labels: list[Path] = []
    stats: dict[str, LabelStat] = {}
    issues = LabelIssues()
    missing: list[str] = []

    for img_path in entries:
        if img_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing.append(img_path.name)
            continue

        is_empty = lbl_path.stat().st_size == 0
        n_ships = 0 if is_empty else _inspect_label(lbl_path.read_text(), issues)

        images.append(img_path)
        labels.append(lbl_path)
        stats[img_path.stem] = LabelStat(is_empty=is_empty, n_ships=n_ships)

    if not images:
        raise PipelineError("No image/label pairs found.")

    # The test set is never trained on. It lives in another folder
    # (correct-labels/test), so this only fires on a wrong --dataset-dir or a
    # test file copied into the pool by hand.
    test_files = [p.name for p in images if is_test_source(get_source_id(p.stem))]
    if test_files:
        raise PipelineError(
            f"{len(test_files)} test-set images ({TEST_PREFIX}*) in the training pool "
            f"{dataset_dir}, e.g. {test_files[0]}. Training reads correct-labels/train only.")

    n_bg = sum(1 for st in stats.values() if st.is_empty)
    out.section("dataset", str(dataset_dir))
    out.item(f"{len(images)} image/label pairs, {issues.total_boxes} boxes")
    out.item(f"background: {n_bg} of {len(images)} ({n_bg / len(images):.1%})")
    issues.log()
    if missing:
        out.warn(f"{len(missing)} images have no label file and were skipped")
        for name in missing[:20]:
            out.detail(name)
    return DatasetScan(root=dataset_dir, images=images, labels=labels, stats=stats, issues=issues)


def density_bin(n_ships: int) -> str:
    """Fixed density bin of a ship count: 'low' (1-2), 'medium' (3-6) or 'high' (7+)."""
    if n_ships <= DENSITY_LOW_MAX:
        return "low"
    if n_ships <= DENSITY_MEDIUM_MAX:
        return "medium"
    return "high"


def get_stratum(stat: LabelStat, source: str, coarse_sources: set[str] | None = None) -> str:
    """Stratification label encoding source + ship-density bin.

    Density bins (fine-grained):
      _bg     : empty label file (background)
      _low    : 1-2 ships
      _medium : 3-6 ships
      _high   : 7+ ships

    Coarse bins (sources too small to fill every density bin):
      _bg / _ship
    """
    if stat.is_empty:
        return f"{source}_bg"
    if coarse_sources and source in coarse_sources:
        return f"{source}_ship"
    return f"{source}_{density_bin(stat.n_ships)}"


# ---------------------------------------------------------------------------
# Rare-stratum collapse
# ---------------------------------------------------------------------------

def is_background_stratum(stratum: str) -> bool:
    """True for background strata, including the cross-source pool.

    Reporting used to test ``"_bg" in label`` inline in several places; naming
    the rule once keeps the bg/ship boundary defined in exactly one spot.
    """
    return stratum == POOLED_BG or stratum.endswith("_bg")


def collapse_rare_strata(
    Y_list: list[str],
    n_folds: int,
    *,
    stable_order: bool = False,
    allow_bg_merge: bool = False,
    transitive: bool = False,
) -> list[str]:
    """
    Merges strata with fewer than n_folds members into coarser labels to
    prevent StratifiedGroupKFold warnings and degenerate splits.

    Collapse order for ship-density strata:
      {source}_high   -> {source}_medium
      {source}_low    -> {source}_medium
      {source}_medium -> {source}_ship   (catch-all for that source)

    For background strata:
      {source}_bg     -> __pooled_bg     (cross-source background pool)

    ``stable_order`` iterates the sources sorted instead of in set order.  Set
    iteration of strings depends on PYTHONHASHSEED, which makes the final
    safety-net tie-break vary between processes for the same seed.

    ``allow_bg_merge`` restores the legacy behaviour where a collapse could move
    a stratum across the background/ship boundary.

    ``transitive`` follows chains of merges to their end.  Without it a label
    is remapped one hop only, so ``{source}_bg -> __pooled_bg -> {other}_bg``
    leaves the images on ``__pooled_bg`` even though the safety net reported
    merging it away.
    """
    counts = Counter(Y_list)
    remap: dict[str, str] = {}

    # Collect unique sources from all labels
    sources: set[str] = set()
    for label in counts:
        src = label.rsplit("_", 1)[0]
        sources.add(src)

    source_iter = sorted(sources) if stable_order else sources

    for src in source_iter:
        if src == "_":
            continue  # defensive: never produced by get_stratum
        high = f"{src}_high"
        medium = f"{src}_medium"
        low = f"{src}_low"
        ship = f"{src}_ship"
        bg = f"{src}_bg"

        # --- Ship-density collapses ---

        # Step 1: high -> medium
        if 0 < counts.get(high, 0) < n_folds:
            remap[high] = medium
            counts[medium] = counts.get(medium, 0) + counts[high]
            out.detail(f"{high:<24} {counts[high]:>4}  ->  {medium}")
            counts[high] = 0

        # Step 2: low -> medium
        if 0 < counts.get(low, 0) < n_folds:
            remap[low] = medium
            counts[medium] = counts.get(medium, 0) + counts[low]
            out.detail(f"{low:<24} {counts[low]:>4}  ->  {medium}")
            counts[low] = 0

        # Step 3: medium -> ship (if still rare after absorbing)
        if 0 < counts.get(medium, 0) < n_folds:
            remap[medium] = ship
            counts[ship] = counts.get(ship, 0) + counts[medium]
            out.detail(f"{medium:<24} {counts[medium]:>4}  ->  {ship}")
            counts[medium] = 0
            # Redirect anything already pointing at medium
            for k, v in list(remap.items()):
                if v == medium:
                    remap[k] = ship

        # Step 4: ship -> largest ship stratum of this source (last resort).
        # 'bg' is deliberately NOT a candidate: merging a ship stratum into a
        # background one would stratify annotated images as background and
        # corrupt every ship/bg diagnostic downstream.
        if 0 < counts.get(ship, 0) < n_folds:
            ship_side = [high, medium, low] if not allow_bg_merge else [high, medium, low, bg]
            candidates = [
                (s, counts.get(s, 0))
                for s in ship_side
                if counts.get(s, 0) >= n_folds
            ]
            if candidates:
                target_label = max(candidates, key=lambda x: x[1])[0]
                remap[ship] = target_label
                counts[target_label] += counts[ship]
                out.detail(f"{ship:<24} {counts[ship]:>4}  ->  {target_label}")
                counts[ship] = 0
                for k, v in list(remap.items()):
                    if v == ship:
                        remap[k] = target_label

        # --- Background collapse: rare bg -> cross-source pool ---
        if 0 < counts.get(bg, 0) < n_folds:
            remap[bg] = POOLED_BG
            counts[POOLED_BG] = counts.get(POOLED_BG, 0) + counts[bg]
            out.detail(f"{bg:<24} {counts[bg]:>4}  ->  {POOLED_BG}")
            counts[bg] = 0

    # Final safety net: catch any stratum still below threshold.  It absorbs
    # into the largest stratum on the SAME side of the bg/ship boundary, so a
    # leftover background pool never lands in a ship stratum (and vice versa).
    remaining_rare = {s: c for s, c in counts.items() if 0 < c < n_folds}
    if remaining_rare:
        def _absorber(stratum: str) -> str | None:
            """The largest stratum that can take `stratum`, or None."""
            if allow_bg_merge:
                return max(counts, key=lambda s: counts[s])
            same_side = [
                s for s, c in counts.items()
                if c >= n_folds and is_background_stratum(s) == is_background_stratum(stratum)
            ]
            if same_side:
                return max(same_side, key=lambda s: counts[s])
            return None

        for s in remaining_rare:
            target = _absorber(s)
            if target is None or target == s:
                out.warn(f"{s} ({counts[s]}) has no same-side stratum to merge into; "
                         f"left as is")
                continue
            remap[s] = target
            out.detail(f"{s:<24} {counts[s]:>4}  ->  {target}  (safety net)")
            counts[target] += counts[s]
            counts[s] = 0

    if remap:
        out.note(f"{len(remap)} strata below {n_folds} members merged into coarser ones")
        if transitive:
            def _final(label: str) -> str:
                """Where `label` ends after following every merge."""
                seen: set[str] = set()
                while label in remap and label not in seen:
                    seen.add(label)
                    label = remap[label]
                return label
            return [_final(label) for label in Y_list]
        return [remap.get(label, label) for label in Y_list]

    out.note("no strata needed collapsing")
    return Y_list


# ---------------------------------------------------------------------------
# Background ratio
# ---------------------------------------------------------------------------

def estimate_background_ratio(labels: list[Path], stats: dict[str, LabelStat]) -> float:
    """Empirical background proportion of a label list."""
    n_total = len(labels)
    if n_total == 0:
        return 0.0
    n_bg = sum(1 for lbl in labels if stats[lbl.stem].is_empty)
    ratio = n_bg / n_total
    if ratio < BG_RATIO_SANE_LOW:
        out.warn(f"background is only {ratio:.1%} of the raw data; "
                 f"the model may produce false positives in empty scenes")
    elif ratio > BG_RATIO_SANE_HIGH:
        out.warn(f"background is {ratio:.1%} of the raw data and dominates it; "
                 f"consider a fixed background ratio")
    return ratio


def resolve_background_ratio(
    spec: str,
    labels: list[Path],
    stats: dict[str, LabelStat],
    basis: str = "the dataset",
) -> tuple[float, str]:
    """Parses a background-ratio spec ('auto' or a float in (0,1)).

    Returns the ratio and a sentence saying where it came from, so the report
    can state whether the target was chosen by the user or derived from the data.
    """
    if str(spec).strip().lower() == "auto":
        ratio = estimate_background_ratio(labels, stats)
        n_bg = sum(1 for lbl in labels if stats[lbl.stem].is_empty)
        return ratio, (f"auto: {ratio:.1%}, the background share of {basis} "
                       f"({n_bg} of {len(labels)})")
    try:
        value = float(spec)
    except ValueError:
        raise PipelineError(f"Invalid background ratio '{spec}'. Use a float or 'auto'.")
    if not 0.0 < value < 1.0:
        raise PipelineError(f"Background ratio must be in (0, 1), got {value}.")
    return value, f"fixed: {value:.1%}, requested as '{spec}'"


# ---------------------------------------------------------------------------
# Configuration & seeding
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PreprocessConfig:
    """Every setting that decides the curated set and its folds."""
    n_folds: int = 5
    background_ratio: str = "auto"
    seed: int = 0
    split_method: str = "stratified_group"
    full_train: bool = False
    preprocess: bool = True
    """Run source balancing and background thinning (stages 1.5 and 2).

    False trains on the raw dataset as scanned; background_ratio is ignored.
    The grouped split still runs, because it is what keeps augmentations of
    one frame on the same side of a fold.  Which strata it uses is ``strata``.
    """
    strata: str = "auto"
    """What the split stratifies by.

      source_density  {source}_{density} strata (build_strata)
      ship_bg         ship vs background only (build_plain_strata), v3 only
      auto            source_density with preprocessing, ship_bg without it
                      in v3.  v1/v2 always used source_density, as the
                      NANP_PT_* runs were split.
    """
    version: str = DEFAULT_PREPROCESSING
    """Pipeline revision.  Each one changes which images land in which fold.

      v1  the pre-refactor behaviour, bit-for-bit.  Only reproducible with
          PYTHONHASHSEED=0.
      v2  three corrections over v1:
            * 'auto' background ratio measured on the raw dataset (it was an identity)
            * filesystem traversal sorted (seeds were not portable across machines)
            * rare-stratum collapse iterated in sorted order (PYTHONHASHSEED-dependent)
      v3  v2 with density strata adapted per source (adaptive_density_strata)
          instead of the fixed 1-2/3-6/7+ bins and the n_folds * 3 coarse rule,
          and stratum merges followed to their end.  strata='auto' without
          preprocessing stratifies ship vs background only.
    """
    exclude_sources: tuple[str, ...] = ()
    """Train sources left out before anything else (exclude_sources()): a kind,
    'dsY' or 'dsP', or a source ID such as 'dsP0'.  Stored canonical and sorted,
    so the same selection always reads the same in the records."""

    def __post_init__(self) -> None:
        """Validates version and strata and canonicalises exclude_sources."""
        if self.version not in PREPROCESSING_VERSIONS:
            raise PipelineError(f"Unknown preprocessing version '{self.version}'. "
                                f"Use one of {', '.join(PREPROCESSING_VERSIONS)}.")
        check_strata(self.strata, self.version)
        try:
            specs = {parse_source_spec(s) for s in self.exclude_sources}
        except ValueError as exc:
            raise PipelineError(f"--exclude-sources: {exc}") from None
        object.__setattr__(self, "exclude_sources",
                           tuple(sorted(specs, key=sort_source_spec_key)))

    @property
    def sort_files(self) -> bool:
        """Scan the images sorted by name (v2+), not in filesystem order."""
        return self.version != "v1"

    @property
    def stable_order(self) -> bool:
        """Iterate sets in a defined order so results do not depend on PYTHONHASHSEED."""
        return self.version != "v1"

    @property
    def auto_ratio_from_raw(self) -> bool:
        """Measure the 'auto' background ratio on the raw dataset (v2+)."""
        return self.version != "v1"

    @property
    def adaptive_density(self) -> bool:
        """Use the per-source adaptive density strata (v3)."""
        return self.version == "v3"

    @property
    def resolved_strata(self) -> str:
        """``strata`` with 'auto' resolved: 'source_density' or 'ship_bg'."""
        if self.strata != "auto":
            return self.strata
        return "ship_bg" if not self.preprocess and self.version == "v3" else "source_density"

    @property
    def plain_strata(self) -> bool:
        """Stratify ship vs background only."""
        return self.resolved_strata == "ship_bg"

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PreprocessConfig":
        """The config of a parsed command line (missing optional flags take their defaults)."""
        return cls(
            n_folds=args.n_folds,
            background_ratio=str(args.background_ratio),
            seed=args.seed,
            split_method=args.split_method,
            full_train=bool(getattr(args, "full_train", False)),
            preprocess=not bool(getattr(args, "no_preprocessing", False)),
            strata=getattr(args, "strata", "auto"),
            version=resolve_preprocessing_version(args),
            exclude_sources=tuple(getattr(args, "exclude_sources", None) or ()),
        )


def check_strata(strata: str, version: str) -> None:
    """Rejects strata modes the version does not have, before any work is done."""
    if strata not in STRATA_MODES:
        raise PipelineError(f"Unknown strata mode '{strata}'. "
                            f"Use one of {', '.join(STRATA_MODES)}.")
    if strata == "ship_bg" and version != "v3":
        raise PipelineError(f"--strata ship_bg exists only in v3; preprocessing "
                            f"{version} always stratified by source and density.")


def _source_spec_arg(text: str) -> str:
    """argparse type of --exclude-sources: a canonical source selector."""
    try:
        return parse_source_spec(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def add_preprocessing_version_args(parser: argparse.ArgumentParser) -> None:
    """The version, strata and source flags, shared by every CLI that drives the pipeline."""
    parser.add_argument(
        "--exclude-sources",
        nargs="+",
        type=_source_spec_arg,
        default=None,
        metavar="SOURCE",
        help=(
            "Leave train sources out of the pool before anything else: a whole "
            "kind, dsY (video) or dsP (public), and/or single sources such as "
            "dsP0 dsY5. The folds are not comparable with runs that kept them. "
            "Without dsY nothing is capped (the cap is the dsY mean) and no "
            "background image is left (dsP has none); both are allowed, with a warning."
        ),
    )
    parser.add_argument(
        "--preprocessing",
        choices=PREPROCESSING_VERSIONS,
        default=None,
        help=(
            f"Preprocessing version (default {DEFAULT_PREPROCESSING}). "
            "v3: density strata adapted per source to what a grouped split can "
            "spread. v2: fixed density bins (1-2/3-6/7+), as in the A_PTv2_* runs. "
            "v1: the pre-refactor pipeline (A_PT_*, NA_PT_*, A_PTv3_*), only "
            "reproducible with PYTHONHASHSEED=0."
        ),
    )
    parser.add_argument(
        "--legacy-preprocessing",
        action="store_true",
        help="Alias for --preprocessing v2, the pipeline that preceded v3.",
    )
    parser.add_argument(
        "--strata",
        choices=STRATA_MODES,
        default="auto",
        help=(
            "What the split stratifies by. 'source_density': {source}_{density} "
            "strata. 'ship_bg': ship vs background only (v3). 'auto' (default): "
            "source_density with preprocessing, ship_bg with --no-preprocessing "
            "(v1/v2 always source_density). '--no-preprocessing --strata "
            "source_density' keeps the strata on the raw dataset."
        ),
    )


def resolve_preprocessing_version(args: argparse.Namespace) -> str:
    """The version --preprocessing / --legacy-preprocessing select (default v3)."""
    version = getattr(args, "preprocessing", None)
    if getattr(args, "legacy_preprocessing", False):
        if version not in (None, "v2"):
            raise PipelineError(f"--legacy-preprocessing means --preprocessing v2, "
                                f"which contradicts --preprocessing {version}.")
        return "v2"
    return version or DEFAULT_PREPROCESSING


def resolve_seed(seed: int) -> int:
    """0 means 'derive one from the clock'."""
    if seed == 0:
        return int(time.time()) % 2 ** 31
    return seed


def seed_everything(seed: int) -> None:
    """Seeds Python's and NumPy's global RNGs."""
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Stage 1.5 — Smart source balancing (combinatorial group search)
# ---------------------------------------------------------------------------

def balance_sources(scan: DatasetScan) -> tuple[list[Path], list[Path]]:
    """Caps over-represented sources at the mean dsY size, keeping groups intact.

    The target is the mean of the **dsY** (YouTube video) sources only, and every
    source — dsP included — is then capped to it.  Excluding dsP is deliberate:
    the public datasets are an order of magnitude larger (dsP0 has 9798 images
    against a dsY mean of 264), so letting them into the average would set the
    scale by the very sources the cap exists to hold back.  The goal is that no
    single source can dominate training and be overfitted to.

    Groups are never split, which is what prevents augmentations of one frame
    from landing on both sides of a fold.

    Consumes the global RNG: SEARCH_ITERS shuffles per oversized source.
    """
    imgs_by_source: dict[str, list[Path]] = {}
    labels_by_source: dict[str, list[Path]] = {}
    for img, lbl in zip(scan.images, scan.labels):
        src = get_source_id(img.stem)
        imgs_by_source.setdefault(src, []).append(img)
        labels_by_source.setdefault(src, []).append(lbl)

    dsY_counts = [len(v) for k, v in imgs_by_source.items() if k.startswith("dsY")]
    avg_dsY = sum(dsY_counts) // len(dsY_counts) if dsY_counts else 0
    if avg_dsY:
        # The median is shown for comparison only: the mean is pulled up by the
        # few large dsY sources, so it sets a more permissive cap than the median
        # would.  Informational - changing the statistic would change every fold.
        median_dsY = int(statistics.median(dsY_counts))
        out.section("source balancing", f"cap {avg_dsY} images/source")
        out.item(f"mean of {len(dsY_counts)} dsY sources (median {median_dsY}); "
                 f"dsP excluded from the mean by design")
    else:
        out.section("source balancing", "no dsY sources to average; nothing capped")

    balanced_imgs: list[Path] = []
    balanced_labels: list[Path] = []
    capped: list[tuple[str, int, int, int]] = []
    kept_whole = 0

    for src, imgs in imgs_by_source.items():
        if avg_dsY > 0 and len(imgs) > avg_dsY:
            src_groups: dict[str, list[tuple[Path, Path]]] = {}
            for img, lbl in zip(imgs, labels_by_source[src]):
                g_id = get_base_image_id(img.stem)
                src_groups.setdefault(g_id, []).append((img, lbl))

            groups_list = list(src_groups.items())
            target = avg_dsY
            tolerance = max(1, int(target * SEARCH_TOLERANCE_PCT))
            best_combo: list | None = None
            best_score: tuple | None = None

            for _ in range(SEARCH_ITERS):
                random.shuffle(groups_list)
                current_size = 0
                current_combo: list = []

                for g_id, items in groups_list:
                    if current_size + len(items) > target:
                        diff_under = abs(target - current_size)
                        score_under = (
                            (float('inf'), 0, diff_under) if not current_combo
                            else (diff_under // tolerance, -len(current_combo), diff_under)
                        )
                        if best_score is None or score_under < best_score:
                            best_score = score_under
                            best_combo = list(current_combo)

                        current_combo.append((g_id, items))
                        current_size += len(items)
                        diff_over = abs(target - current_size)
                        score_over = (diff_over // tolerance, -len(current_combo), diff_over)
                        if score_over < best_score:
                            best_score = score_over
                            best_combo = list(current_combo)
                        break
                    else:
                        current_combo.append((g_id, items))
                        current_size += len(items)

                    if current_size == target:
                        score = (0, -len(current_combo), 0)
                        if best_score is None or score < best_score:
                            best_score = score
                            best_combo = list(current_combo)
                        break

            s_imgs, s_labels = [], []
            for _, items in best_combo:
                for img, lbl in items:
                    s_imgs.append(img)
                    s_labels.append(lbl)

            balanced_imgs.extend(s_imgs)
            balanced_labels.extend(s_labels)
            capped.append((src, len(imgs), len(s_imgs), len(best_combo)))
        else:
            balanced_imgs.extend(imgs)
            balanced_labels.extend(labels_by_source[src])
            kept_whole += 1

    if capped:
        out.line()
        out.item(f"{'source':<8}{'before':>8}{'after':>8}{'groups':>8}")
        for src, before, after, groups in sorted(capped, key=lambda c: -c[1]):
            out.item(f"{src:<8}{before:>8}{after:>8}{groups:>8}")
    out.note(f"{kept_whole} sources kept whole, {len(capped)} capped "
             f"-> {len(balanced_imgs)} images")

    # Capping removes mostly ship images, so it inflates the background share.
    # Printing it here and after thinning makes that distortion auditable.
    raw_bg = sum(1 for lbl in scan.labels if scan.stats[lbl.stem].is_empty)
    bal_bg = sum(1 for lbl in balanced_labels if scan.stats[lbl.stem].is_empty)
    raw_share = raw_bg / max(len(scan.labels), 1)
    bal_share = bal_bg / max(len(balanced_labels), 1)
    drift = "" if abs(bal_share - raw_share) < 0.005 else             f"  <- was {raw_share:.1%}; capping drops mostly ship images"
    out.note(f"background: {bal_bg} of {len(balanced_imgs)} ({bal_share:.1%}){drift}")
    return balanced_imgs, balanced_labels


# ---------------------------------------------------------------------------
# Stage 2 — Two-phase background thinning
# ---------------------------------------------------------------------------

def thin_backgrounds(
    imgs: list[Path],
    labels: list[Path],
    stats: dict[str, LabelStat],
    effective_bg_ratio: float,
    n_folds: int,
    *,
    ratio_origin: str = "",
    stable_order: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Reduces background images toward the target ratio.

    Phase 1 scales down groups that are 100% background — they absorb the bulk
    of the reduction without touching any group's internal ship/bg ratio.
    Phase 2 only runs if Phase 1 was not enough, and scales composite groups
    (ship+bg) proportionally so their internal balance is preserved; it falls
    back to bg-only removal when the ship cost would exceed MAX_SHIP_LOSS_PCT.

    Consumes the global RNG via random.sample.
    """
    background_stems = {lbl.stem for lbl in labels if stats[lbl.stem].is_empty}
    n_ship = sum(1 for img in imgs if img.stem not in background_stems)
    n_bg = len(background_stems)

    target_bg_total = int(n_ship * effective_bg_ratio / (1 - effective_bg_ratio))
    share = n_bg / max(n_bg + n_ship, 1)
    out.section("background thinning", f"target {effective_bg_ratio:.1%} background")
    if ratio_origin:
        out.item(f"target {ratio_origin}")
    out.item(f"{n_ship} ship, {n_bg} background ({share:.1%}) -> target {target_bg_total} background")

    phase2_ship_removals: set[str] = set()

    if n_bg <= target_bg_total:
        out.note("already within target, nothing dropped")
        selected_bg_stems: set[str] = set(background_stems)
    else:
        ship_stems = {img.stem for img in imgs if img.stem not in background_stems}

        # These per-group lists are fed straight to random.sample(), so their
        # order decides which backgrounds survive.  Iterating the stem *set*
        # (the original behaviour) makes that order depend on PYTHONHASHSEED,
        # i.e. the same --seed picks different backgrounds in every process.
        # Walking the label list instead keeps it tied to the dataset order.
        bg_by_group: dict[str, list[str]] = {}
        if stable_order:
            for lbl in labels:
                if stats[lbl.stem].is_empty:
                    bg_by_group.setdefault(get_base_image_id(lbl.stem), []).append(lbl.stem)
        else:
            for stem in background_stems:
                bg_by_group.setdefault(get_base_image_id(stem), []).append(stem)

        group_has_ships: dict[str, bool] = {}
        for stem in ship_stems:
            gid = get_base_image_id(stem)
            group_has_ships[gid] = True

        pure_bg_groups: dict[str, list[str]] = {}
        composite_groups: dict[str, list[str]] = {}
        for gid, stems in bg_by_group.items():
            if group_has_ships.get(gid, False):
                composite_groups[gid] = stems
            else:
                pure_bg_groups[gid] = stems

        pure_bg_total = sum(len(s) for s in pure_bg_groups.values())
        composite_bg_total = sum(len(s) for s in composite_groups.values())
        to_remove = n_bg - target_bg_total
        # Floor on backgrounds kept per group.  The historical docstring claimed
        # max(2, n_folds) while the code did min(n_folds, 2); the intent was
        # simply "never strip a group bare", so it is a constant. (The old form
        # silently dropped to 1 under --n-folds 1.)
        min_keep = MIN_BG_PER_GROUP if stable_order else min(n_folds, 2)

        out.item(f"{len(pure_bg_groups)} pure-background groups ({pure_bg_total} images), "
                 f"{len(composite_groups)} mixed groups ({composite_bg_total} background images)")

        selected_bg_stems = set()
        removable_from_pure = max(0, pure_bg_total - (len(pure_bg_groups) * min_keep))

        # --- PHASE 1: Thin pure-bg groups ---
        if removable_from_pure >= to_remove:
            phase1_target = pure_bg_total - to_remove
            scale_pure = phase1_target / pure_bg_total if pure_bg_total > 0 else 1.0
            out.item(f"pure-background groups absorb all of it "
                     f"(scale {scale_pure:.3f}); mixed groups untouched")

            for gid in sorted(pure_bg_groups.keys()):
                stems = pure_bg_groups[gid]
                keep = max(min_keep, round(len(stems) * scale_pure))
                keep = min(keep, len(stems))
                kept = random.sample(stems, keep)
                selected_bg_stems.update(kept)
                if len(stems) != keep:
                    out.detail(f"{gid:<28} {len(stems):>4} bg -> {keep:>4}")

            for stems in composite_groups.values():
                selected_bg_stems.update(stems)

        else:
            out.item(f"pure-background groups cut to the {min_keep}/group floor, "
                     f"covering {removable_from_pure} of {to_remove}")

            for gid in sorted(pure_bg_groups.keys()):
                stems = pure_bg_groups[gid]
                keep = min(min_keep, len(stems))
                kept = random.sample(stems, keep)
                selected_bg_stems.update(kept)
                if len(stems) != keep:
                    out.detail(f"{gid:<28} {len(stems):>4} bg -> {keep:>4}")

            # --- PHASE 2: Scale composite groups proportionally ---
            still_to_remove = to_remove - removable_from_pure

            if still_to_remove > 0 and composite_bg_total > 0:
                scale_comp = max(0.1, 1.0 - still_to_remove / composite_bg_total)

                non_bg_stems_temp = {img.stem for img in imgs if img.stem not in background_stems}

                # Index ship stems by group once (the original rescanned every
                # image for every composite group: O(groups x images)).
                ships_by_group: dict[str, list[str]] = {}
                for img in imgs:
                    if img.stem in non_bg_stems_temp:
                        ships_by_group.setdefault(get_base_image_id(img.stem), []).append(img.stem)

                total_ship_loss = 0
                comp_ship_counts: dict[str, list[str]] = {}
                for gid in composite_groups:
                    ship_stems_in_group = ships_by_group.get(gid, [])
                    comp_ship_counts[gid] = ship_stems_in_group
                    keep_ship = max(1, round(len(ship_stems_in_group) * scale_comp))
                    total_ship_loss += len(ship_stems_in_group) - keep_ship

                ship_loss_pct = total_ship_loss / len(non_bg_stems_temp) if non_bg_stems_temp else 0

                if ship_loss_pct <= MAX_SHIP_LOSS_PCT:
                    out.item(f"mixed groups scaled proportionally (scale {scale_comp:.3f}), "
                             f"costing {total_ship_loss} ship images ({ship_loss_pct:.1%})")

                    for gid in sorted(composite_groups.keys()):
                        bg_stems_list = composite_groups[gid]
                        ship_stems_list = comp_ship_counts[gid]

                        keep_bg = max(min_keep, round(len(bg_stems_list) * scale_comp))
                        keep_bg = min(keep_bg, len(bg_stems_list))
                        keep_ship = max(1, round(len(ship_stems_list) * scale_comp))
                        keep_ship = min(keep_ship, len(ship_stems_list))

                        kept_bg = random.sample(bg_stems_list, keep_bg)
                        selected_bg_stems.update(kept_bg)

                        if keep_ship < len(ship_stems_list):
                            to_drop = set(random.sample(ship_stems_list, len(ship_stems_list) - keep_ship))
                            phase2_ship_removals.update(to_drop)

                        old_total = len(bg_stems_list) + len(ship_stems_list)
                        new_total = keep_bg + keep_ship
                        if new_total < old_total:
                            out.detail(
                                f"{gid:<28} {old_total:>4} -> {new_total:>4} "
                                f"(ship {len(ship_stems_list)}->{keep_ship}, "
                                f"bg {len(bg_stems_list)}->{keep_bg})"
                            )
                else:
                    out.item(f"proportional scaling would cost {total_ship_loss} ship images "
                             f"({ship_loss_pct:.1%} > {MAX_SHIP_LOSS_PCT:.0%}); "
                             f"dropping background only")
                    bg_scale = max(0.1, 1.0 - still_to_remove / composite_bg_total)
                    for gid in sorted(composite_groups.keys()):
                        stems = composite_groups[gid]
                        keep = max(min_keep, round(len(stems) * bg_scale))
                        keep = min(keep, len(stems))
                        kept = random.sample(stems, keep)
                        selected_bg_stems.update(kept)
                        if len(stems) != keep:
                            out.detail(f"{gid:<28} {len(stems):>4} bg -> {keep:>4}")
            else:
                if still_to_remove > 0:
                    out.warn(f"no mixed-group background left to thin; the effective "
                             f"ratio stays above {effective_bg_ratio:.3f}")
                for stems in composite_groups.values():
                    selected_bg_stems.update(stems)

        out.note(f"{len(selected_bg_stems)} of {n_bg} background images kept")

    # Build curated dataset
    non_background_stems = {img.stem for img in imgs if img.stem not in background_stems}
    if phase2_ship_removals:
        non_background_stems -= phase2_ship_removals
        out.note(f"{len(phase2_ship_removals)} ship images dropped with their groups")

    curated_imgs: list[Path] = []
    curated_labels: list[Path] = []
    for img, lbl in zip(imgs, labels):
        if img.stem in non_background_stems or img.stem in selected_bg_stems:
            curated_imgs.append(img)
            curated_labels.append(lbl)

    final_bg = sum(1 for lbl in curated_labels if stats[lbl.stem].is_empty)
    final_share = final_bg / max(len(curated_imgs), 1)
    out.note(f"{len(curated_imgs)} images after thinning")
    mode = ratio_origin.split(":")[0] if ratio_origin else ""
    out.note(f"background: {final_bg} of {len(curated_imgs)} ({final_share:.1%}), "
             f"target {effective_bg_ratio:.1%}" + (f" ({mode})" if mode else ""))
    return curated_imgs, curated_labels


# ---------------------------------------------------------------------------
# Stage 3 — Strata
# ---------------------------------------------------------------------------

def detect_coarse_sources(
    labels: list[Path],
    stats: dict[str, LabelStat],
    n_folds: int,
) -> set[str]:
    """Sources whose density bins are too small for fine-grained stratification.

    When a source has more than one populated bin and any of them has fewer
    than ``n_folds * COARSE_BIN_FACTOR`` members the splitter cannot distribute it evenly, and the source shows up
    as Unbalanced regardless of seed.  Coarse strata give it full freedom.
    """
    ship_bins_by_source: dict[str, dict[str, int]] = {}
    for lbl in labels:
        stat = stats[lbl.stem]
        if stat.is_empty:
            continue
        src = get_source_id(lbl.stem)
        binname = density_bin(stat.n_ships)
        ship_bins_by_source.setdefault(src, {})
        ship_bins_by_source[src][binname] = ship_bins_by_source[src].get(binname, 0) + 1

    coarse_sources: set[str] = set()
    for src, bins in ship_bins_by_source.items():
        populated_bins = {b: c for b, c in bins.items() if c > 0}
        if len(populated_bins) > 1:
            small_bins = {b: c for b, c in populated_bins.items() if c < n_folds * COARSE_BIN_FACTOR}
            if small_bins:
                coarse_sources.add(src)
                detail = ", ".join(f"{b}={c}" for b, c in sorted(small_bins.items()))
                out.detail(f"{src:<8} coarse: bins too small for {n_folds} folds ({detail})")

    return coarse_sources


def adaptive_density_strata(
    labels: list[Path],
    stats: dict[str, LabelStat],
    n_folds: int,
) -> tuple[dict[str, str], set[str]]:
    """v3 density strata: per-source bins sized to what a grouped split can spread.

    Starts from one bin per ship count and merges adjacent counts, lowest
    first, until each bin can be spread over every fold: it needs at least
    ``n_folds`` groups, and no single group may hold more than
    ``VAL_SHARE_HIGH_FACTOR / n_folds`` of its images, the same limit the
    report uses to call a source balanced.  A tail that never qualifies joins
    the bin before it; a source with no qualifying bin gets a single
    ``{source}_ship`` stratum.

    It replaces the fixed 1-2/3-6/7+ bins and the n_folds * COARSE_BIN_FACTOR
    rule, which counted images when what the splitter moves is groups: a
    17-image bin made of 2 groups passed that rule, 7 images in 7 groups did not.

    Returns ({stem: stratum} for every annotated image, sources left with a
    single ship stratum).
    """
    by_source: dict[str, dict[int, list[str]]] = {}
    for lbl in labels:
        stat = stats[lbl.stem]
        if not stat.is_empty:
            src = get_source_id(lbl.stem)
            by_source.setdefault(src, {}).setdefault(stat.n_ships, []).append(lbl.stem)

    max_group_share = VAL_SHARE_HIGH_FACTOR / n_folds

    def spreadable(stems: list[str]) -> bool:
        """Whether a bin has enough groups, none too large, to cover every fold."""
        sizes = Counter(get_base_image_id(s) for s in stems)
        return len(sizes) >= n_folds and max(sizes.values()) / len(stems) <= max_group_share

    strata: dict[str, str] = {}
    single: set[str] = set()
    for src, by_count in by_source.items():
        counts = sorted(by_count)
        bins: list[tuple[int, int, list[str]]] = []
        lo: int | None = None
        acc: list[str] = []
        for n in counts:
            lo = n if lo is None else lo
            acc = acc + by_count[n]
            if spreadable(acc):
                bins.append((lo, n, acc))
                lo, acc = None, []
        if acc:
            if bins:
                first, _, prev = bins.pop()
                bins.append((first, counts[-1], prev + acc))
            else:
                bins.append((counts[0], counts[-1], acc))

        if len(bins) == 1:
            single.add(src)
            names = [f"{src}_ship"]
        else:
            names = [
                f"{src}_{a}+" if i == len(bins) - 1 else f"{src}_{a}" if a == b else f"{src}_{a}-{b}"
                for i, (a, b, _) in enumerate(bins)
            ]
        for name, (_, _, stems) in zip(names, bins):
            for stem in stems:
                strata[stem] = name
    return strata, single


def build_strata(
    labels: list[Path],
    stats: dict[str, LabelStat],
    coarse_sources: set[str],
    n_folds: int,
    *,
    stable_collapse: bool = False,
    density: dict[str, str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Returns (collapsed strata, raw strata, group ids).

    ``density`` maps annotated stems to the v3 adaptive strata; without it the
    fixed bins of get_stratum() are used.
    """
    Y_raw: list[str] = []
    groups: list[str] = []
    for lbl_file in labels:
        source = get_source_id(lbl_file.stem)
        stat = stats[lbl_file.stem]
        groups.append(get_base_image_id(lbl_file.stem))
        if density is None or stat.is_empty:
            Y_raw.append(get_stratum(stat, source, coarse_sources))
        else:
            Y_raw.append(density[lbl_file.stem])

    before = Counter(Y_raw)
    rare = sum(1 for v in before.values() if v < n_folds)
    if density is None:
        out.section("strata",
                    "{source}_{density}; density by ship count: bg=0, low=1-2, medium=3-6, high=7+")
    else:
        out.section("strata",
                    "{source}_{ships per image}; bins adapted per source to what the split can spread")
        n_sources = len({get_source_id(stem) for stem in density})
        out.item(f"{n_sources - len(coarse_sources)} sources split by density, "
                 f"{len(coarse_sources)} kept as a single ship stratum")
    out.item(f"{len(before)} strata, {rare} with fewer than {n_folds} members")
    for cls in sorted(before):
        out.detail(f"{cls:<28}{before[cls]:>6}" + ("  (will collapse)" if before[cls] < n_folds else ""))

    Y_collapsed = collapse_rare_strata(
        list(Y_raw), n_folds,
        stable_order=stable_collapse,
        allow_bg_merge=not stable_collapse,
        transitive=density is not None,
    )
    for cls, count in sorted(Counter(Y_collapsed).items()):
        if count < n_folds:
            out.warn(f"{cls} still has {count} members, below n_folds={n_folds}; "
                     f"the splitter cannot spread it over every fold")
    return Y_collapsed, Y_raw, groups


def build_plain_strata(
    labels: list[Path],
    stats: dict[str, LabelStat],
    n_folds: int,
) -> tuple[list[str], list[str], list[str]]:
    """Strata 'ship_bg': ship vs background, nothing else.

    The split only keeps the background share even across folds; sources and
    densities land wherever their groups fall.  Groups are the same as in
    build_strata, so augmentations of one frame stay together.  Same return
    shape as build_strata; there is nothing to collapse.
    """
    Y = ["bg" if stats[lbl.stem].is_empty else "ship" for lbl in labels]
    groups = [get_base_image_id(lbl.stem) for lbl in labels]

    out.section("strata", "ship / bg only, no source or density strata")
    counts = Counter(Y)
    out.item(", ".join(f"{cls} {counts[cls]}" for cls in ("ship", "bg") if counts[cls]))
    for cls, count in sorted(counts.items()):
        if count < n_folds:
            out.warn(f"{cls} has {count} members, below n_folds={n_folds}; "
                     f"the splitter cannot spread it over every fold")
    return Y, list(Y), groups


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

@dataclass
class CuratedDataset:
    """The images left after preprocessing, with their strata and groups."""
    images: list[Path]
    labels: list[Path]
    Y: np.ndarray
    Y_raw: list[str]
    groups: list[str]
    X: np.ndarray
    coarse_sources: set[str] = field(default_factory=set)
    effective_bg_ratio: float = 0.0
    bg_ratio_origin: str = ""
    stats: dict[str, LabelStat] = field(default_factory=dict)
    is_bg: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    """Ground truth for background-ness, taken straight from the label files.

    Reporting used to infer this from the collapsed stratum name ("_bg" in it),
    which only works as long as no collapse crosses the bg/ship boundary.  This
    array does not depend on the collapse at all.
    """

    def __len__(self) -> int:
        """Number of curated images."""
        return len(self.images)

    @property
    def sources(self) -> list[str]:
        """The source ID of every curated image, in order."""
        return [get_source_id(p.stem) for p in self.images]

    @property
    def group_sizes_by_source(self) -> dict[str, list[int]]:
        """Group sizes per source, largest first — the input to the structural floor."""
        per_source: dict[str, Counter] = {}
        for img in self.images:
            src = get_source_id(img.stem)
            per_source.setdefault(src, Counter())[get_base_image_id(img.stem)] += 1
        return {s: sorted(c.values(), reverse=True) for s, c in per_source.items()}


def exclude_sources(scan: DatasetScan, specs: tuple[str, ...],
                    preprocess: bool = True) -> DatasetScan:
    """The scan without the images of the sources `specs` selects.

    Runs before anything that consumes randomness, so without exclusions the
    folds are exactly the ones every earlier run got.  A selector that matches
    no source of the pool is an error: a typo would otherwise train on the
    whole pool and say it had not.
    """
    if not specs:
        return scan
    present = sorted({get_source_id(p.stem) for p in scan.images}, key=sort_source_key)
    unknown = [s for s in specs if not any(matches_source_spec(src, s) for src in present)]
    if unknown:
        raise PipelineError(f"--exclude-sources: {', '.join(unknown)} matches no source of "
                            f"{scan.root}. Its sources: {', '.join(present)}")

    def excluded(img: Path) -> bool:
        """Whether the image's source falls under one of `specs`."""
        src = get_source_id(img.stem)
        return any(matches_source_spec(src, s) for s in specs)

    kept = [i for i, img in enumerate(scan.images) if not excluded(img)]
    if not kept:
        raise PipelineError(f"--exclude-sources {' '.join(specs)} leaves no image to train on.")
    removed = Counter(get_source_id(img.stem) for img in scan.images if excluded(img))
    images = [scan.images[i] for i in kept]
    labels = [scan.labels[i] for i in kept]
    stats = {img.stem: scan.stats[img.stem] for img in images}

    out.section("excluded sources", " ".join(specs))
    for src in sorted(removed, key=sort_source_key):
        out.item(f"{src:<8}{removed[src]:>7} images")
    n_bg = sum(1 for st in stats.values() if st.is_empty)
    out.item(f"{sum(removed.values())} images of {len(removed)} sources left out; "
             f"{len(images)} remain, {n_bg} background ({n_bg / len(images):.1%})")
    if preprocess and not any(get_source_id(img.stem).startswith("dsY") for img in images):
        out.warn("no dsY source is left: source balancing caps nothing, since its cap is "
                 "the dsY mean, so the largest source dominates training")
    if n_bg == 0:
        out.warn("no background image is left: the model never sees an empty scene, "
                 "so expect false positives there, and --background-ratio has no effect")
    return DatasetScan(root=scan.root, images=images, labels=labels, stats=stats,
                       issues=scan.issues)


def build_curated_dataset(scan: DatasetScan, cfg: PreprocessConfig) -> CuratedDataset:
    """Runs the source exclusion and stages 1.5 -> 3: what training uses up to the split."""
    scan = exclude_sources(scan, cfg.exclude_sources, cfg.preprocess)
    raw_labels = scan.labels

    if cfg.preprocess:
        balanced_imgs, balanced_labels = balance_sources(scan)

        # 'auto' measured on the balanced set is a mathematical identity
        # (target == current bg), so it silently disabled thinning.  Measuring on
        # the raw set instead restores the documented intent: keep the background
        # proportion the dataset actually has, after source balancing distorted it.
        ratio_basis = raw_labels if cfg.auto_ratio_from_raw else balanced_labels
        basis_name = ("the raw dataset" if cfg.auto_ratio_from_raw
                      else "the dataset after source balancing")
        effective_bg_ratio, ratio_origin = resolve_background_ratio(
            cfg.background_ratio, ratio_basis, scan.stats, basis=basis_name
        )

        curated_imgs, curated_labels = thin_backgrounds(
            balanced_imgs, balanced_labels, scan.stats, effective_bg_ratio, cfg.n_folds,
            ratio_origin=ratio_origin, stable_order=cfg.stable_order,
        )
    else:
        # Nothing is dropped, so no randomness is consumed before the split:
        # the seed only reaches the splitter.
        curated_imgs, curated_labels = list(scan.images), list(raw_labels)
        n_bg = sum(1 for lbl in raw_labels if scan.stats[lbl.stem].is_empty)
        effective_bg_ratio = n_bg / max(len(raw_labels), 1)
        ratio_origin = (f"disabled: {effective_bg_ratio:.1%}, the raw background share "
                        f"({n_bg} of {len(raw_labels)})")
        out.section("preprocessing", "disabled: source balancing and background thinning skipped")
        out.item(f"{len(curated_imgs)} images, {n_bg} background ({effective_bg_ratio:.1%}), "
                 f"background ratio '{cfg.background_ratio}' ignored")

    if cfg.plain_strata:
        coarse_sources: set[str] = set()
        Y_collapsed, Y_raw, groups = build_plain_strata(curated_labels, scan.stats, cfg.n_folds)
    else:
        if cfg.adaptive_density:
            density, coarse_sources = adaptive_density_strata(curated_labels, scan.stats, cfg.n_folds)
        else:
            density = None
            coarse_sources = detect_coarse_sources(curated_labels, scan.stats, cfg.n_folds)
        Y_collapsed, Y_raw, groups = build_strata(
            curated_labels, scan.stats, coarse_sources, cfg.n_folds,
            stable_collapse=cfg.stable_order, density=density,
        )

    return CuratedDataset(
        images=curated_imgs,
        labels=curated_labels,
        Y=np.array(Y_collapsed),
        Y_raw=Y_raw,
        groups=groups,
        X=np.arange(len(curated_imgs)),
        coarse_sources=coarse_sources,
        effective_bg_ratio=effective_bg_ratio,
        bg_ratio_origin=ratio_origin,
        stats=scan.stats,
        is_bg=np.array([scan.stats[l.stem].is_empty for l in curated_labels], dtype=bool),
    )


def balanced_group_assignment(curated: CuratedDataset, n_folds: int) -> list[np.ndarray]:
    """Deterministically assigns whole groups to folds, balancing three axes.

    The seed search exists because a random split's quality varies; this removes
    the randomness instead.  Groups are placed largest-first (LPT) into the fold
    that is currently most starved along, jointly:

      * the group's **source**   - so no source is over-represented in one fold,
                                   which is the overfitting risk we care about;
      * the group's **density strata** - so crowded and sparse scenes spread out;
      * **background** images    - so the ship/bg ratio holds per fold;
      * total fold size          - as the final tie-break.

    Each term is normalised by its own total so they are comparable, and every
    tie falls back to the lowest fold index, so the result is fully
    deterministic: it consumes no randomness and ignores the seed.

    Returns one array of validation indices per fold (a partition of range(N)).
    """
    if n_folds < 2:
        raise PipelineError(f"balanced assignment needs at least 2 folds, got {n_folds}")

    members: dict[str, list[int]] = {}
    for idx, gid in enumerate(curated.groups):
        members.setdefault(gid, []).append(idx)

    sources = curated.sources
    strat_total = Counter(curated.Y_raw)
    bg_total = max(int(curated.is_bg.sum()), 1)
    n_total = max(len(curated), 1)

    # Groups bucketed by source. Each source is balanced across all folds on its
    # own, which is what keeps any one source from concentrating in a fold; the
    # other axes act as tie-breakers within that.
    by_source: dict[str, list[tuple[str, list[int]]]] = {}
    for gid, idxs in members.items():
        by_source.setdefault(sources[idxs[0]], []).append((gid, idxs))

    strat_load = [Counter() for _ in range(n_folds)]
    bg_load = [0] * n_folds
    size_load = [0] * n_folds
    assignment: list[list[int]] = [[] for _ in range(n_folds)]

    def secondary(f: int, idxs: list[int]) -> float:
        """Imbalance the other axes would take if this group went to fold f."""
        g_strat = Counter(curated.Y_raw[i] for i in idxs)
        g_bg = sum(1 for i in idxs if curated.is_bg[i])
        strat_term = sum(
            (strat_load[f][s] + c) / max(strat_total[s], 1) for s, c in g_strat.items()
        )
        return strat_term + (bg_load[f] + g_bg) / bg_total + 0.25 * (size_load[f] + len(idxs)) / n_total

    for src in sorted(by_source, key=sort_source_key):
        groups = sorted(by_source[src], key=lambda kv: (-len(kv[1]), kv[0]))
        placement: dict[str, int] = {}
        load = [0] * n_folds

        # LPT: largest group first into the emptiest fold for this source.
        for gid, idxs in groups:
            f = min(range(n_folds), key=lambda k: (load[k], round(secondary(k, idxs), 12), k))
            placement[gid] = f
            load[f] += len(idxs)

        # Deterministic local search: LPT alone leaves a few points on the table
        # (measured ~2 pp on the smaller sources).  Repeatedly move a single
        # group if that strictly lowers the source's worst fold, or keeps it and
        # improves the runner-up. Converges in a handful of passes.
        sizes = {gid: len(idxs) for gid, idxs in groups}
        for _ in range(MAX_REBALANCE_PASSES):
            improved = False
            for gid, _idxs in groups:
                src_f = placement[gid]
                for dst in range(n_folds):
                    if dst == src_f:
                        continue
                    before = sorted(load, reverse=True)
                    trial = list(load)
                    trial[src_f] -= sizes[gid]
                    trial[dst] += sizes[gid]
                    if sorted(trial, reverse=True) < before:
                        load = trial
                        placement[gid] = dst
                        improved = True
                        break
            if not improved:
                break

        for gid, idxs in groups:
            f = placement[gid]
            assignment[f].extend(idxs)
            strat_load[f].update(Counter(curated.Y_raw[i] for i in idxs))
            bg_load[f] += sum(1 for i in idxs if curated.is_bg[i])
            size_load[f] += len(idxs)

    return [np.array(sorted(a), dtype=int) for a in assignment]


def make_splitter(cfg: PreprocessConfig):
    """Returns (splitter, "groups" if .split() needs the groups else None).

    Any split_method other than stratified_group / group gets StratifiedKFold
    ('balanced' never reaches here: iter_folds handles it)."""
    if cfg.split_method == "stratified_group":
        return StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed), "groups"
    if cfg.split_method == "group":
        return GroupKFold(n_splits=cfg.n_folds), "groups"
    return StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed), None


def iter_folds(
    curated: CuratedDataset,
    cfg: PreprocessConfig,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yields (fold index, train indices, val indices) for every fold."""
    if cfg.split_method == "balanced":
        val_sets = balanced_group_assignment(curated, cfg.n_folds)
        all_idx = np.arange(len(curated))
        for fold_idx, val_idx in enumerate(val_sets):
            mask = np.ones(len(curated), dtype=bool)
            mask[val_idx] = False
            yield fold_idx, all_idx[mask], val_idx
        return

    splitter, groups_kw = make_splitter(cfg)
    split_args = {"groups": curated.groups} if groups_kw else {}
    with warnings.catch_warnings():
        # We report under-populated strata ourselves, with the stratum named;
        # sklearn's version of the same warning is duplicate noise.
        warnings.filterwarnings("ignore", message=".*least populated class.*")
        splits = list(splitter.split(curated.X, curated.Y, **split_args))
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        yield fold_idx, train_idx, val_idx


def prepare(
    dataset_dir: Path,
    cfg: PreprocessConfig,
    scan: DatasetScan | None = None,
) -> tuple[DatasetScan, CuratedDataset]:
    """Seed, scan (or reuse a scan), and curate.

    Seeding happens before scanning to match the original ordering.  Scanning
    consumes no randomness, so reusing a scan across trials is RNG-neutral.
    """
    seed_everything(cfg.seed)
    if scan is None:
        scan = scan_dataset(dataset_dir, sort_files=cfg.sort_files)
    return scan, build_curated_dataset(scan, cfg)



# ---------------------------------------------------------------------------
# Split materialisation
# ---------------------------------------------------------------------------

def write_split(images: list[Path], txt_path: Path) -> Path:
    """Writes a newline-delimited list of absolute POSIX image paths."""
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(
        "\n".join(p.resolve().as_posix() for p in images), encoding="utf-8"
    )
    return txt_path


def write_data_yaml(train_txt: Path, val_txt: Path | None, yaml_path: Path) -> Path:
    """Writes the minimal single-class Ultralytics dataset descriptor.

    Ultralytics rejects a dataset yaml without a 'val:' key even when training
    with val=False, so full-train mode points 'val' back at the training list.
    Validation is still disabled via the train() kwargs; this only satisfies the
    schema check. (Without it --full-train fails outright on ultralytics 8.4.x.)
    """
    data_yaml: dict = {
        "train": train_txt.resolve().as_posix(),
        "val": (val_txt or train_txt).resolve().as_posix(),
        "names": {0: "ship"},
    }

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f)
    return yaml_path


def write_split_files(curated: CuratedDataset, cfg: PreprocessConfig,
                      output_dir: Path) -> None:
    """Materialises a split as the .txt lists and data yaml Ultralytics reads.

    This is the pipeline's output format, so the trainer and the simulator
    produce byte-identical files from the same config."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.full_train:
        train_txt = write_split(curated.images, output_dir / "train_full.txt")
        write_data_yaml(train_txt, None, output_dir / "data_full.yaml")
        return

    folds_split_dir = output_dir / "folds_split"
    folds_split_dir.mkdir(exist_ok=True)
    for fold_idx, train_idx, val_idx in iter_folds(curated, cfg):
        train_txt = write_split([curated.images[i] for i in train_idx],
                                output_dir / f"train_fold_{fold_idx}.txt")
        val_txt = write_split([curated.images[i] for i in val_idx],
                              output_dir / f"val_fold_{fold_idx}.txt")
        write_data_yaml(train_txt, val_txt, folds_split_dir / f"data_fold_{fold_idx}.yaml")


# ===========================================================================
# REPORTING
# ===========================================================================
# Composition diagnostics. Nothing below consumes randomness, so reporting can
# never change a split; it only describes one.

# A source is "balanced" when every fold's validation share stays within these
# factors of the expected share (100 / n_folds). At n_folds=5 this reproduces
# the previously hardcoded 12% / 30% bounds exactly.
VAL_SHARE_LOW_FACTOR = 0.6
VAL_SHARE_HIGH_FACTOR = 1.5

DIVERGENCE_THRESHOLD = 0.30
LARGEST_GROUP_PCT_FLAG = 25.0
GROUP_SIZE_SPREAD_FLAG = 5

# Slack (observed peak - structural floor) below this counts as "at the limit":
# no assignment can do better, so the fix is upstream in the dataset.
STRUCTURAL_SLACK_PP = 1.5


def structural_floor(group_sizes: list[int], n_folds: int) -> float:
    """Lowest validation peak (%) any assignment can achieve for one source.

    Groups are never split - that is what keeps augmentations of the same frame
    on one side of a fold - so the fold receiving the largest group necessarily
    holds at least ``largest / total`` of the source.  The floor is therefore
    ``max(largest / total, 1 / n_folds)``.

    It is a lower bound, not a promise: packing whole groups evenly may be
    impossible even above it.  What it does tell you is when a source is beyond
    help from any splitter, and the fix has to be upstream in the dataset.
    """
    if not group_sizes:
        return 0.0
    total = sum(group_sizes)
    if total == 0:
        return 0.0
    return max(max(group_sizes) / total, 1.0 / n_folds) * 100.0


@dataclass
class SimulationResult:
    """Everything a caller might want from one simulated split."""
    seed: int
    n_images: int
    n_groups: int
    source_history: dict[str, list[float]] = field(default_factory=dict)
    source_statuses: dict[str, str] = field(default_factory=dict)
    fold_indices: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    curated: CuratedDataset | None = None


# ---------------------------------------------------------------------------
# Individual reports
# ---------------------------------------------------------------------------

def report_group_sizes(curated: CuratedDataset) -> None:
    """Flags sources dominated by one oversized group.

    The usual cause of a stubbornly unbalanced source is not the strata but the
    group sizes: if one group holds 30 of a source's 109 images, whichever fold
    receives it takes 27% of the source from that group alone.
    """
    groups_by_source = curated.group_sizes_by_source

    flagged = []
    for src in sorted(groups_by_source.keys(), key=sort_source_key):
        sizes = groups_by_source[src]
        total = sum(sizes)
        pct = sizes[0] / total * 100
        if pct > LARGEST_GROUP_PCT_FLAG or sizes[0] / max(sizes[-1], 1) > GROUP_SIZE_SPREAD_FLAG:
            flagged.append((src, len(sizes), total, sizes[0], pct, sizes))

    out.section("group sizes", "sources whose groups are uneven enough to constrain the split")
    if not flagged:
        out.item("none: every source has evenly sized groups")
        return
    out.item(f"{'source':<8}{'groups':>7}{'images':>8}{'largest':>9}{'share':>8}")
    for src, n, total, largest, pct, sizes in flagged:
        out.item(f"{src:<8}{n:>7}{total:>8}{largest:>9}{pct:>7.1f}%")
        out.detail("sizes: " + ", ".join(str(x) for x in sizes))


def report_fold_distribution(
    curated: CuratedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    fold_idx: int,
    n_folds: int,
    verbose: bool = True,
) -> list[dict]:
    """Per-source split of one fold, plus its ship/background balance.

    Returns the per-source metrics so callers can accumulate them.  With
    ``verbose=False`` the metrics are still computed but nothing is printed,
    which is what a multi-trial study needs.
    """
    val_sources = Counter(get_source_id(curated.images[i].stem) for i in val_idx)
    train_sources = Counter(get_source_id(curated.images[i].stem) for i in train_idx)

    metrics: list[dict] = []
    for src in set(train_sources) | set(val_sources):
        t, v = train_sources.get(src, 0), val_sources.get(src, 0)
        metrics.append({
            "src": src, "t_count": t, "v_count": v,
            "v_percent": (v / (t + v) * 100) if (t + v) else 0.0,
        })

    if not verbose:
        return metrics

    # Counted from the label files via curated.is_bg, not by sniffing "_bg" in
    # the collapsed stratum name: the collapse can rename strata, labels cannot lie.
    val_bg = int(curated.is_bg[val_idx].sum())
    train_bg = int(curated.is_bg[train_idx].sum())
    val_ship, train_ship = len(val_idx) - val_bg, len(train_idx) - train_bg
    train_ratio = train_ship / max(train_bg, 1)
    val_ratio = val_ship / max(val_bg, 1)

    train_share = train_bg / max(len(train_idx), 1)
    val_share = val_bg / max(len(val_idx), 1)
    out.item(
        f"{fold_idx + 1:>4}{len(train_idx):>8}{train_share:>9.1%}{len(val_idx):>7}"
        f"{val_ship:>10}{val_bg:>8}{val_share:>9.1%}"
    )
    for m in sorted(metrics, key=lambda x: (-x["v_percent"], x["src"])):
        out.detail(f"{m['src']:<8} train {m['t_count']:>5}  val {m['v_count']:>5}"
                   f"  ({m['v_percent']:.1f}% of the source)")

    if train_ratio > 0:
        drift = abs(train_ratio - val_ratio) / train_ratio
        if drift > DIVERGENCE_THRESHOLD:
            out.warn(f"fold {fold_idx + 1}: ship/bg ratio differs {drift:.0%} between "
                     f"train ({train_ratio:.2f}) and val ({val_ratio:.2f})")
    return metrics


def report_source_volume(
    curated: CuratedDataset,
    t_counts: dict[str, int],
    v_counts: dict[str, int],
    n_folds: int,
) -> None:
    """How much of the curated dataset each source contributes."""
    total = len(curated)
    out.section("source volume", "each image is validated once and trained on n_folds-1 times")
    out.item(f"{'source':<8}{'images':>8}{'share':>8}{'avg train/fold':>16}{'avg val/fold':>14}")
    for src in sorted(t_counts, key=lambda s: t_counts[s] + v_counts[s], reverse=True):
        images = (t_counts[src] + v_counts[src]) // n_folds
        pct = (images / total * 100) if total else 0.0
        out.item(f"{src:<8}{images:>8}{pct:>7.1f}%"
                 f"{t_counts[src] / n_folds:>16.1f}{v_counts[src] / n_folds:>14.1f}")


def summarize_sources(
    source_history: dict[str, list[float]],
    n_folds: int,
    verbose: bool = True,
    group_sizes: dict[str, list[int]] | None = None,
) -> dict[str, str]:
    """Classifies each source as balanced / unbalanced / missing from a fold.

    The verdict is driven by *slack* (observed peak minus structural floor), not
    by the raw peak: a source sitting on its floor cannot be improved by any
    splitter, while one well above it is the assignment's doing.
    """
    expected = 100.0 / n_folds
    low_bound, high_bound = VAL_SHARE_LOW_FACTOR * expected, VAL_SHARE_HIGH_FACTOR * expected
    group_sizes = group_sizes or {}

    if verbose:
        out.section("source distribution", f"even share would be {expected:.1f}% per fold")
        out.item(f"peak = the source's worst fold   floor = best any split could reach")
        out.item(f"slack = peak - floor, in percentage points (pp)")
        out.line()
        out.item(f"{'source':<8}{'folds':>7}{'peak':>8}{'floor':>8}{'slack':>8}  verdict")

    statuses: dict[str, str] = {}
    counts = Counter()
    for src in sorted(source_history, key=sort_source_key):
        history = source_history[src]
        present = sum(1 for p in history if p > 0)
        sizes = group_sizes.get(src, [])
        floor = structural_floor(sizes, n_folds) if sizes else expected
        peak = max(history) if history else 0.0
        slack = peak - floor

        if present < n_folds:
            statuses[src] = "Block"
            verdict = (f"MISSING from {n_folds - present} fold(s)"
                       + (f" - only {len(sizes)} groups for {n_folds} folds" if sizes and len(sizes) < n_folds else ""))
        elif peak > high_bound or min(history) < low_bound:
            statuses[src] = "Unbalanced"
            verdict = (f"UNBALANCED - at structural limit, largest group is {max(sizes)} of {sum(sizes)}"
                       if slack <= STRUCTURAL_SLACK_PP else
                       "UNBALANCED - recoverable, a better split would fix it")
        else:
            statuses[src] = "Balanced"
            verdict = "" if slack <= STRUCTURAL_SLACK_PP else "room to improve"
        counts[statuses[src]] += 1

        if verbose:
            folds_col = f"{present}/{n_folds}"
            out.item(f"{src:<8}{folds_col:>7}{peak:>7.1f}%{floor:>7.1f}%"
                     f"{slack:>8.1f}  {verdict}".rstrip())
            out.detail("per fold: " + ", ".join(f"{p:.1f}%" for p in history))

    if verbose:
        out.line()
        out.note(f"{len(statuses)} sources: {counts['Balanced']} balanced, "
                 f"{counts['Unbalanced']} unbalanced, {counts['Block']} missing from a fold")
    return statuses


@dataclass
class TrialStats:
    """What N repeated simulations say about one source."""
    peaks: list[float] = field(default_factory=list)      # worst fold's val share, per trial
    floors: list[float] = field(default_factory=list)     # structural floor, per trial
    status: Counter = field(default_factory=Counter)

    def add(self, history: list[float], floor: float, status: str) -> None:
        """Records one trial: its peak val share, floor and verdict."""
        self.peaks.append(max(history) if history else 0.0)
        self.floors.append(floor)
        self.status[status] += 1


def print_trials_summary(
    per_source: dict[str, TrialStats],
    trials: int,
    n_folds: int,
    curated_sizes: list[int] | None = None,
    bg_shares: list[float] | None = None,
    target_bg_ratio: float | None = None,
    bg_ratio_origin: str = "",
    best_seed: int | None = None,
    max_balanced: int = 0,
) -> None:
    """How stable the fold distribution is across N repeated simulations.

    A variance study, not a seed hunt: the question is how reliably each source
    lands on a fair share of validation, and how much of any instability is even
    avoidable.
    """
    if not per_source:
        out.warn("no trials produced a usable result")
        return

    out.section("distribution stability", f"over {trials} simulations")
    out.item("peak = the source's worst fold   floor = best any split could reach")
    out.item("sd   = how much the peak swings between runs, in percentage points (pp)")
    out.line()
    out.item(f"{'source':<8}{'peak':>8}{'sd':>7}{'min':>8}{'max':>8}{'floor':>8}{'slack':>7}"
             f"{'bal':>6}{'unbal':>7}{'miss':>6}")

    for src in sorted(per_source, key=sort_source_key):
        st = per_source[src]
        mean_peak = statistics.fmean(st.peaks)
        sd = statistics.pstdev(st.peaks) if len(st.peaks) > 1 else 0.0
        floor = statistics.fmean(st.floors) if st.floors else 100.0 / n_folds
        out.item(
            f"{src:<8}{mean_peak:>7.1f}%{sd:>7.1f}{min(st.peaks):>7.1f}%{max(st.peaks):>7.1f}%"
            f"{floor:>7.1f}%{mean_peak - floor:>7.1f}"
            f"{st.status['Balanced'] / trials * 100:>5.0f}%{st.status['Unbalanced'] / trials * 100:>6.0f}%"
            f"{st.status['Block'] / trials * 100:>5.0f}%"
        )

    out.line()
    volatile = sorted(((statistics.pstdev(s.peaks), src) for src, s in per_source.items()
                       if len(s.peaks) > 1 and statistics.pstdev(s.peaks) > 1.0), reverse=True)
    if volatile:
        out.note("most volatile: " + ", ".join(f"{src} (+-{sd:.1f} pp)" for sd, src in volatile[:3]))

    stuck = [src for src, s in per_source.items()
             if statistics.fmean(s.peaks) - statistics.fmean(s.floors) <= STRUCTURAL_SLACK_PP
             and s.status["Balanced"] < trials]
    if stuck:
        out.note("at their structural limit, no split can improve them: "
                 + ", ".join(sorted(stuck, key=sort_source_key)))

    if bg_shares:
        spread = ("" if max(bg_shares) - min(bg_shares) < 0.005
                  else f", varying {min(bg_shares):.1%}-{max(bg_shares):.1%} between runs")
        out.note(f"background share of the curated set: "
                 f"{statistics.fmean(bg_shares):.1%}{spread}")
        if bg_ratio_origin:
            out.note(f"background target {bg_ratio_origin}")
    if curated_sizes:
        sd = statistics.pstdev(curated_sizes) if len(curated_sizes) > 1 else 0.0
        out.note(f"curated size varies {min(curated_sizes)}-{max(curated_sizes)} "
                 f"(mean {statistics.fmean(curated_sizes):.0f}, sd {sd:.0f}) "
                 f"- noise from the source-balancing search")
    if best_seed is not None:
        out.note(f"most balanced seed seen: {best_seed} "
                 f"({max_balanced}/{len(per_source)} sources balanced); "
                 f"for a seed-free split use --split-method balanced")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def simulate_and_report(
    curated: CuratedDataset,
    cfg: PreprocessConfig,
    verbose: bool = True,
) -> SimulationResult:
    """Splits the curated dataset and reports its composition. Writes nothing."""
    result = SimulationResult(
        seed=cfg.seed,
        n_images=len(curated),
        n_groups=len(set(curated.groups)),
        curated=curated,
    )

    if verbose:
        report_group_sizes(curated)

    if cfg.full_train:
        if verbose:
            out.section("folds", "full-train mode: one model on everything, no validation split")
            out.item(f"{len(curated)} images, {result.n_groups} groups")
        return result

    all_sources = sorted(set(curated.sources), key=sort_source_key)
    history: dict[str, list[float]] = {src: [] for src in all_sources}
    t_counts = {src: 0 for src in all_sources}
    v_counts = {src: 0 for src in all_sources}

    if verbose:
        out.section("folds", f"{cfg.n_folds} x {cfg.split_method}"
                             + ("" if cfg.split_method == "balanced" else f", seed {cfg.seed}"))
        out.item(f"{'fold':>4}{'train':>8}{'train bg':>10}{'val':>7}{'val ship':>10}"
                 f"{'val bg':>8}{'val bg%':>9}")

    for fold_idx, train_idx, val_idx in iter_folds(curated, cfg):
        result.fold_indices.append((train_idx, val_idx))
        for m in report_fold_distribution(curated, train_idx, val_idx, fold_idx,
                                          cfg.n_folds, verbose=verbose):
            history.setdefault(m["src"], []).append(m["v_percent"])
            t_counts[m["src"]] = t_counts.get(m["src"], 0) + m["t_count"]
            v_counts[m["src"]] = v_counts.get(m["src"], 0) + m["v_count"]

    if verbose:
        total_bg = int(curated.is_bg.sum())
        mode = curated.bg_ratio_origin.split(":")[0] if curated.bg_ratio_origin else ""
        out.note(f"background across the curated set: {total_bg} of {len(curated)} "
                 f"({total_bg / max(len(curated), 1):.1%}), "
                 f"target {curated.effective_bg_ratio:.1%}" + (f" ({mode})" if mode else ""))
        report_source_volume(curated, t_counts, v_counts, cfg.n_folds)

    result.source_history = history
    result.source_statuses = summarize_sources(
        history, cfg.n_folds, verbose=verbose,
        group_sizes=curated.group_sizes_by_source,
    )
    return result

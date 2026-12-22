#!/usr/bin/env python3
"""
Qualitative examples of a compressed model ON THE BOARD: holdout images as
the camera delivers them, with the detections the ESP32-S3 itself returned,
sorted into correct detections, false positives and false negatives, drawn
as a figure grid.

Usage examples
--------------
# Defaults: A_PTF_final_640px_PTQ_KD (the Pareto knee), its board holdout,
# 2 examples per kind
python Auxiliar/Compressed/qualitative_examples.py

# Another model, 3 examples per kind, a stricter confidence threshold
python Auxiliar/Compressed/qualitative_examples.py --model NA_PTF_final_640px_PTQ --per-kind 3 --conf 0.35

# Another holdout the model was measured on, only false positives and negatives, from dsY only
python Auxiliar/Compressed/qualitative_examples.py --holdout 65d366efba4c --kinds fp fn --sources dsY

# Count smaller missed ships (shorter side >= 6 px) as false-negative examples
python Auxiliar/Compressed/qualitative_examples.py --min-fn-px 6

Notes
-----
Nothing is simulated (since 2026-11-25; before, esp-ppq simulated the
.espdl): the detections are the board's, read from the cache
deployment_metrics.py --on-device wrote while measuring the model,
Compressed_models/<base>/<model>/on_device/<holdout>_q<Q>_n<N>.jsonl. Its
header must carry the SHA-256 of the folder's current model_int8.espdl, or
the script stops (the cache would belong to another export). The image
order is the measured one (.cache/folds/on_device_<holdout>_n<N>.txt). No
board, esp-ppq or Ultralytics is needed.

The board measured with the evaluation settings (EVAL_CONF 0.001,
EVAL_MAX_DET 300, EVAL_NMS_IOU 0.7 for ESPDet), not the deployed ones. The
figure shows what the deployed sketch keeps: boxes with score >= --conf
(kConfThreshold 0.25), then, for ESPDet, greedy NMS at --nms-iou
(kIouThreshold 0.45) and, for every head, the best kMaxDetections (16). For
YOLO26 (one-to-one, no NMS) that equals the deployed output; for ESPDet it
does too except in a rare case (a box the 0.7 NMS removed in favour of a box
that the 0.45 NMS would remove in turn).

The frame drawn is the JPEG the board received, encoded again on the PC as
deployment_metrics.py encodes it (board_check.to_camera_jpeg: fitted inside
QVGA, the cache's JPEG quality); its size must match the cache's w x h. The
board's boxes are already in that frame's pixels. Detections are matched to
the labels at IoU >= 0.5:

  * correct: every ship found and nothing else;
  * false positive: a box that overlaps no labelled ship (IoU < 0.1), in an
    image with no missed ship;
  * false negative: a labelled ship with no box, at least --min-fn-px on its
    shorter side, in an image with no false positive.

The first --per-kind images of each kind (the measured order; at most one per
video or dataset clip) make a grid: green the detections that match a ship,
red the false positives, yellow dashed the missed ships. In English and
Spanish under Figures/qualitative_examples/<en|es>/ (ejemplos_<model>.pdf/
.png, gitignored), Times New Roman.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_check as bc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).resolve().parent / ".cache" / "folds"
FIG_DIR = ROOT / "Figures" / "qualitative_examples"
KINDS = ["correct", "fp", "fn"]
TITLES = {"es": {"correct": "Detección correcta", "fp": "Falso positivo", "fn": "Falso negativo"},
          "en": {"correct": "Correct detection", "fp": "False positive", "fn": "False negative"}}
#: kConfThreshold, kIouThreshold and kMaxDetections in ship_detector.ino.
DEPLOY_CONF, DEPLOY_NMS_IOU, DEPLOY_MAX_DET = 0.25, 0.45, 16


def parse_args(argv=None):
    """Parse the command line (model, holdout, kinds, thresholds)."""
    p = argparse.ArgumentParser(description="Qualitative examples of a compressed model, "
                                            "from its detections on the board")
    p.add_argument("--model", default="A_PTF_final_640px_PTQ_KD")
    p.add_argument("--holdout", default=None,
                   help="Holdout ID the model was measured on (default: the only one, or "
                        "the one in its report.json)")
    p.add_argument("--per-kind", type=int, default=2)
    p.add_argument("--conf", type=float, default=DEPLOY_CONF, help="kConfThreshold of the sketch")
    p.add_argument("--nms-iou", type=float, default=DEPLOY_NMS_IOU,
                   help="kIouThreshold of the sketch (ESPDet only)")
    p.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS,
                   help="Rows of the figure (a kind with no example is left out)")
    p.add_argument("--sources", nargs="+", default=["dsP1", "dsY"],
                   help="Source prefixes to draw from (default: the aerial ones; dsP0 "
                        "is shot from sea level)")
    p.add_argument("--min-fn-px", type=float, default=10,
                   help="A missed ship counts for the false-negative example only when "
                        "its shorter side is at least this many pixels of the camera frame")
    return p.parse_args(argv)


def iou(a, b) -> float:
    """IoU of two (x1, y1, x2, y2) boxes, as board_check computes it."""
    return bc._iou(a, b)


def labels_of(img: Path, w: int, h: int) -> list[tuple]:
    """The image's YOLO labels as pixel boxes on a w x h frame."""
    txt = img.parent.parent / "labels" / f"{img.stem}.txt"
    boxes = []
    if txt.exists():
        for line in txt.read_text().split("\n"):
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def deployed(dets: list, head: str, conf: float, nms_iou: float) -> list[tuple]:
    """The board's evaluation detections reduced to what the deployed sketch
    keeps: score >= conf, greedy NMS for ESPDet, the best DEPLOY_MAX_DET."""
    kept = sorted((tuple(d) for d in dets if d[4] >= conf), key=lambda d: -d[4])
    if head == "yolo26":
        return kept[:DEPLOY_MAX_DET]
    chosen = []
    for d in kept:
        if len(chosen) >= DEPLOY_MAX_DET:
            break
        if all(iou(d[:4], c[:4]) <= nms_iou for c in chosen):
            chosen.append(d)
    return chosen


def classify(dets, gts):
    """(matched dets, false positives, missed ground truths), greedy at IoU 0.5."""
    used, tp, fp = set(), [], []
    for d in sorted(dets, key=lambda d: -d[4]):
        best, j = 0.0, None
        for k, g in enumerate(gts):
            if k not in used and iou(d[:4], g) > best:
                best, j = iou(d[:4], g), k
        if j is not None and best >= 0.5:
            used.add(j)
            tp.append(d)
        else:
            fp.append(d)
    return tp, fp, [g for k, g in enumerate(gts) if k not in used]


def board_cache(folder: Path, wanted: str | None) -> Path:
    """The model's on-device cache for the holdout (stops when ambiguous)."""
    caches = sorted((folder / "on_device").glob("*_q*_n*.jsonl"))
    if wanted:
        caches = [c for c in caches if c.name.startswith(f"{wanted}_")]
    elif len(caches) > 1:
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        rid = ((report.get("eval_sets") or {}).get("holdout") or {}).get("id")
        caches = [c for c in caches if rid and c.name.startswith(f"{rid}_")] or caches
    if len(caches) != 1:
        raise SystemExit(f"{folder.name}: {len(caches)} board caches match "
                         f"({', '.join(c.name for c in caches) or 'none'}): pass --holdout")
    return caches[0]


def main(argv=None) -> int:
    """Find examples of each kind among the board's detections and save the grid."""
    args = parse_args(argv)
    folder = next(ROOT.glob(f"Compressed_models/*/{args.model}"), None)
    if folder is None:
        raise SystemExit(f"No compressed model {args.model}")
    cache = board_cache(folder, args.holdout)
    lines = cache.read_text(encoding="utf-8").splitlines()
    header, records = json.loads(lines[0]), {}
    for line in lines[1:]:
        r = json.loads(line)
        records[r["image"]] = r
    sha = hashlib.sha256((folder / "model_int8.espdl").read_bytes()).hexdigest()
    if header.get("espdl_sha256") != sha:
        raise SystemExit(f"{cache.name} was measured with another .espdl than the folder's "
                         "model_int8.espdl: measure it again with deployment_metrics.py --on-device")
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    head = (report.get("compressed_cost") or {}).get("arch")
    if head not in ("yolo26", "espdet"):
        raise SystemExit(f"{folder.name}: unknown head {head!r} in report.json")
    listing = CACHE / f"on_device_{header['holdout']}_n{header['images']}.txt"
    if not listing.exists():
        raise SystemExit(f"No image list {listing.name} (deployment_metrics.py writes it)")
    images = [Path(p) for p in listing.read_text(encoding="utf-8").split()]
    images = [p for p in images
              if re.split(r"[-_]", p.stem, 1)[0].startswith(tuple(args.sources))]
    print(f"{args.model} ({head}) on the board, holdout {header['holdout']}: "
          f"{len(images)} images from {', '.join(args.sources)}, conf {args.conf}")

    # Every image is classified first (no model runs here, so it is cheap);
    # the examples are picked afterwards, see below.
    candidates = {k: [] for k in KINDS}
    for i, img_path in enumerate(images):
        rec = records.get(img_path.name)
        if rec is None:
            raise SystemExit(f"{img_path.name} is not in {cache.name}: the measurement is incomplete")
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[WARN] cannot read {img_path}", file=sys.stderr)
            continue
        frame = bc.decode_jpeg_rgb(bc.to_camera_jpeg(bgr, header["jpeg_quality"]))
        h, w = frame.shape[:2]
        if (w, h) != (rec["w"], rec["h"]):
            raise SystemExit(f"{img_path.name}: the frame is {w}x{h} here but "
                             f"{rec['w']}x{rec['h']} on the board")
        gts = labels_of(img_path, w, h)
        tp, fp, fn = classify(deployed(rec["board"], head, args.conf, args.nms_iou), gts)
        # A clear example of each error: a false positive that touches no
        # labelled ship (not a duplicate box on one), a missed ship big enough
        # to be seen in the frame.
        pure_fp = [d for d in fp if all(iou(d[:4], g) < 0.1 for g in gts)]
        visible_fn = [g for g in fn if min(g[2] - g[0], g[3] - g[1]) >= args.min_fn_px]
        kind = ("fp" if pure_fp and not fn else "fn" if visible_fn and not fp else
                "correct" if tp and not fp and not fn else None)
        # One image per video or dataset (the name up to its frame number):
        # neighbouring frames of one clip would show the same scene twice.
        # Roboflow names (<video>-<frame>_jpg.rf.<hash>): the video; others: up to the frame.
        # The "-<k>" after the source ID (dsY5-0_, dsY5-12_) numbers chunks
        # of one video, so it is dropped: both are the same clip.
        stem = re.sub(r"^(ds[A-Za-z]+\d+)-\d+_", r"\1_", img_path.stem)
        clip = (re.sub(r"-\d+_(jpg|png|jpeg)\.rf\..*$", "", stem)
                if ".rf." in stem else stem.rsplit("_", 1)[0])
        if kind in args.kinds:
            candidates[kind].append((i, clip, img_path, frame, tp, fp, fn))
    # One image per clip across the whole figure. The scarcest kind picks
    # first, so a frequent kind (correct detections) does not take the only
    # clip a rare one (false positives) has; within a kind, measured order.
    found, seen_clips = {k: [] for k in KINDS}, set()
    for kind in sorted(args.kinds, key=lambda k: len({c[1] for c in candidates[k]})):
        for i, clip, img_path, frame, tp, fp, fn in candidates[kind]:
            if len(found[kind]) >= args.per_kind:
                break
            if clip in seen_clips:
                continue
            seen_clips.add(clip)
            found[kind].append((img_path, frame, tp, fp, fn))
            print(f"  [{i}] {kind}: {img_path.name} (TP {len(tp)}, FP {len(fp)}, FN {len(fn)})")
    print("Candidates (images / clips): " + ", ".join(
        f"{k} {len(candidates[k])}/{len({c[1] for c in candidates[k]})}" for k in args.kinds))
    for k in args.kinds:
        if len(found[k]) < args.per_kind:
            print(f"[WARN] only {len(found[k])} example(s) of '{k}'", file=sys.stderr)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    sys.path.insert(0, str(ROOT / "Auxiliar"))
    from slide_figures import save_slide_png, slide_path
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                         "font.size": 10})
    cols = args.per_kind
    rows_kinds = [k for k in args.kinds if found[k]]
    if not rows_kinds:
        raise SystemExit("No example of any kind: no figure")
    for lang, titles in TITLES.items():
        fig, axes = plt.subplots(len(rows_kinds), cols,
                                 figsize=(3.2 * cols, 2.0 * len(rows_kinds)), squeeze=False)
        for r, kind in enumerate(rows_kinds):
            for c in range(cols):
                ax = axes[r][c]
                ax.axis("off")
                if c >= len(found[kind]):
                    continue
                path, frame, tp, fp, fn = found[kind][c]
                ax.imshow(frame)
                for boxes, color, style in ((tp, "#2ca02c", "-"), (fp, "#d62728", "-"),
                                            (fn, "#ffbf00", "--")):
                    for b in boxes:
                        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                               fill=False, edgecolor=color, linewidth=1.8,
                                               linestyle=style))
                        if len(b) == 5:
                            ax.text(b[0], b[1], f"{b[4]:.2f}", color="white", fontsize=7,
                                    va="bottom", bbox={"facecolor": color, "edgecolor": "none",
                                                       "pad": 0.8, "alpha": 0.9})
                # The source (dsP1, dsY5), without the chunk number after it.
                source = re.match(r"ds[A-Za-z]+\d+", path.stem)
                ax.set_title(f"{titles[kind]} ({source[0] if source else path.stem})",
                             fontsize=9)
        fig.tight_layout()
        dest = FIG_DIR / lang
        dest.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(dest / f"ejemplos_{args.model}.{ext}", dpi=300)
        # Slide version: Roboto Light, #17365d, body text at 16 pt.
        save_slide_png(fig, slide_path(dest, f"ejemplos_{args.model}"),
                       base_size=plt.rcParams["font.size"])
        plt.close(fig)
        print(f"Figure: {dest / f'ejemplos_{args.model}.pdf'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

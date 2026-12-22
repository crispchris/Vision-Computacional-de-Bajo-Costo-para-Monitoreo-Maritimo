#!/usr/bin/env python3
"""
Unseen-image inspector: draws a model's predictions next to the ground truth on
the pool images its run never trained or validated on, tags each as unseen or
known (scene), writes an index.csv with TP/FP/FN per image and opens a window
to browse the result.

Usage examples
--------------
# Fold 1 of a k-fold run: 100 random images per source and status, then the viewer
python Auxiliar/Models/inspect_unseen.py --model A_PTF_2 --fold 1

# A final model of train_final.py, every leftover image (no sampling)
python Auxiliar/Models/inspect_unseen.py --model A_PTF_final --per-source 0

# Redo an existing export, unseen scenes only, another sample, without the window
python Auxiliar/Models/inspect_unseen.py --model A_PTF_2 --fold 1 --overwrite --only unseen --per-source 50 --seed 7 --no-view

# Stricter drawing and matching, explicit inference settings
python Auxiliar/Models/inspect_unseen.py --model A_192_PTF_1 --fold 0 --conf 0.4 --match-iou 0.3 --imgsz 192 --batch 32 --device 0

# Runs stored elsewhere, images written to another folder
python Auxiliar/Models/inspect_unseen.py --model NA_PT_1 --fold 2 --base-path Trained_models --output Auxiliar/predicts/unseen_tmp

Notes
-----
With preprocessing on, source balancing and background thinning leave most of
the pool (Dataset/labeled/correct-labels/train) out of a run: nearly all of dsP0 and
dsP1 and the surplus of the large dsY videos. Those images are the closest
thing to new data the model has, but not all of them are equally new. Each one
is tagged by its group (see scene_of):

  unseen  no image of its group was used: for dsY a video scene (dsY5-3) the
          model never saw, for dsP a public photo none of whose augmented
          copies it saw.
  known   other frames of the same scene (or copies of the same photo) were
          in train/val. A good prediction there may be memory rather than
          learning, so the image carries a KNOWN banner.

This is not a test set: it is dominated by dsP0, holds almost no background
and leaves out every source small enough to enter training whole. Metrics
belong to compare_models.py.

Output: {output}/{model}[_fold{k}]/{unseen|known}/{source}/{image}.jpg, each
one the image twice side by side: the ground truth on the left (green), the
model's predictions with their confidence on the right (red), and the
unseen/known banner across both. Plus an index.csv with per-image counts
(TP/FP/FN at --match-iou) to find the failures quickly. --output defaults to
Auxiliar/predicts/unseen and --base-path to Trained_models. Once the export is
written a window opens to browse it (see view_export; --no-view skips it).
Run again on a model already exported, the script only shows that export
again (as it was made); --overwrite redoes the inference.
"""

import argparse
import csv
import logging
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import compare_models as cm  # also configures logging
import fold_pipeline as fp   # on sys.path via compare_models
import model_store as ms     # on sys.path via compare_models

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT = cm.paths.PREDICTS_DIR / "unseen"
# BGR
GT_COLOR = (0, 200, 0)
PRED_COLOR = (0, 0, 230)
BANNER_COLORS = {'unseen': (90, 140, 0), 'known': (0, 120, 230)}


def parse_args():
    """Command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Draw a model's predictions on the pool images its run never "
                    "trained or validated on, tagging those of known scenes."
    )
    parser.add_argument("--model", required=True,
                        help="Run ID: a k-fold run (A_PTF_2, needs --fold) or a final "
                             "model of train_final.py (A_PTF_final)")
    parser.add_argument("--fold", type=int,
                        help="Fold whose best.pt predicts (k-fold runs only)")
    parser.add_argument("--base-path", default=str(cm.DEFAULT_BASE_PATH),
                        help="Directory with the trained runs")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help=f"Where the images go (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace a previous export of the same model and fold "
                             "(without it, that export is only shown)")
    parser.add_argument("--only", choices=["all", "unseen", "known"], default="all",
                        help="Export only unseen or only known-scene images")
    parser.add_argument("--per-source", type=int, default=100,
                        help="Random images per source and status, so dsP0's ~9500 "
                             "do not bury the rest; 0 = all (default: 100)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed of that sample (default: 0)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold of the drawn predictions")
    parser.add_argument("--match-iou", type=float, default=0.5,
                        help="IoU at which a prediction counts as a hit in index.csv")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="e.g. cpu, 0 (default: Ultralytics' choice)")
    parser.add_argument("--no-view", action="store_true",
                        help="Do not open the viewer window after the export")
    return parser.parse_args()


def scene_of(stem):
    """Group an image is judged by: its video scene for dsY, its photo for dsP.

    For dsY this is the dsY<n>-<m> prefix and not fold_pipeline's
    get_base_image_id: the videos exported through Roboflow (dsY14-dsY17)
    carry '.rf.' in their names, which that function groups frame by frame,
    so every frame of a trained scene would pass for unseen. The dsP sources
    have a single '-0' scene each, where the photo (augmented copies
    together) is the meaningful unit.
    """
    match = re.match(r'dsY\d+-\d+', stem)
    return match.group(0) if match else fp.get_base_image_id(stem)


def first_existing(paths):
    """The first path of `paths` that exists, or None."""
    return next((p for p in paths if p.exists()), None)


def resolve_model(run_dir, fold):
    """(weights, used images, export name) of a k-fold fold or a final model.

    best_float.pt comes first: the best.pt of an old QAT run (Q_*) needs
    ModelOpt to load.
    """
    if fold is None:
        weights = first_existing(run_dir / "full_train" / "weights" / name
                                 for name in ("best_float.pt", "best.pt", "last.pt"))
        train_txt = run_dir / "train_full.txt"
        if weights is None or not train_txt.exists():
            sys.exit(f"{run_dir.name}: no full_train model with train_full.txt; "
                     f"for a k-fold run pass --fold")
        return weights, {Path(p) for p in cm.read_list(train_txt)}, run_dir.name

    weights = first_existing(run_dir / f"fold_{fold}" / "weights" / name
                             for name in ("best_float.pt", "best.pt"))
    if weights is None or not cm.data_yaml(run_dir, fold).exists():
        sys.exit(f"{run_dir.name}: fold {fold} has no best.pt or data yaml")
    # train + val of any fold is the run's whole curated set.
    used = {Path(p) for key in ('train', 'val') for p in cm.read_split(run_dir, fold, key)}
    return weights, used, f"{run_dir.name}_fold{fold}"


def leftover_images(used):
    """Pool images the run did not use, as dicts with their status and group."""
    image_dirs = {p.parent for p in used}
    if len(image_dirs) != 1:
        sys.exit(f"The run reads from {len(image_dirs)} image directories instead of one pool")
    image_dir = image_dirs.pop()
    label_dir = image_dir.parent / "labels"
    if not image_dir.is_dir():
        sys.exit(f"Image pool not found: {image_dir}")

    used_stems = {p.stem for p in used}
    seen_per_group = Counter(scene_of(stem) for stem in used_stems)
    left = []
    for img in sorted(image_dir.iterdir(), key=lambda p: p.name):
        label = label_dir / f"{img.stem}.txt"
        if img.suffix.lower() not in cm.IMAGE_SUFFIXES or img.stem in used_stems or not label.exists():
            continue
        group = scene_of(img.stem)
        left.append({
            'image': img, 'label': label, 'group': group,
            'source': fp.get_source_id(img.stem),
            'status': 'known' if seen_per_group[group] else 'unseen',
            'seen_in_group': seen_per_group[group],
        })
    return left


def sample(items, per_source, seed):
    """At most `per_source` items per (status, source), in a stable order."""
    by_key = {}
    for item in items:
        by_key.setdefault((item['status'], item['source']), []).append(item)
    rng = random.Random(seed)
    chosen = []
    for key in sorted(by_key, key=lambda k: (k[0] != 'unseen', fp.sort_source_key(k[1]))):
        group = by_key[key]
        if per_source and len(group) > per_source:
            group = sorted(rng.sample(group, per_source), key=lambda it: it['image'].name)
        chosen.extend(group)
    return chosen


def read_ground_truth(label, width, height):
    """YOLO label -> list of pixel (x1, y1, x2, y2)."""
    boxes = []
    for line in label.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append(((cx - w / 2) * width, (cy - h / 2) * height,
                      (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def count_hits(preds, gts, threshold):
    """Greedy matching, most confident prediction first: number of TP."""
    free = list(gts)
    hits = 0
    for box, _ in sorted(preds, key=lambda p: -p[1]):
        best = max(free, key=lambda g: iou(box, g), default=None)
        if best is not None and iou(box, best) >= threshold:
            free.remove(best)
            hits += 1
    return hits


def banner_text(item, n_gt, n_pred, tp):
    """Banner line: unseen/known scene or photo, its group and the GT/pred/TP/FP/FN counts."""
    kind = "photo" if item["source"].startswith(("dsP", "dsT")) else "scene"
    if item['status'] == 'known':
        head = (f"KNOWN {kind.upper()} {item['group']} "
                f"({item['seen_in_group']} in train/val)")
    else:
        head = f"UNSEEN {kind.upper()} {item['group']}"
    return f"{head} | GT {n_gt} pred {n_pred} | TP {tp} FP {n_pred - tp} FN {n_gt - tp}"


def add_header(image, text, background, color, font, thick):
    """`image` with a strip of `text` on top, so it never hides a box."""
    import cv2

    width = image.shape[1]
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
    if tw > width - 10:   # long scene names: shrink to fit
        font *= (width - 10) / tw
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
    out = cv2.copyMakeBorder(image, th + base + 10, 0, 0, 0, cv2.BORDER_CONSTANT,
                             value=background)
    cv2.putText(out, text, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, font, color,
                thick, cv2.LINE_AA)
    return out


def draw(image, item, gts, preds, tp, conf):
    """Ground truth on the left, the model's predictions on the right."""
    import cv2

    height, width = image.shape[:2]
    scale = max(width, height) / 1000
    thick = max(1, round(2 * scale))
    font = 0.6 * scale

    truth = image.copy()
    for x1, y1, x2, y2 in gts:
        cv2.rectangle(truth, (int(x1), int(y1)), (int(x2), int(y2)), GT_COLOR, thick)
    predicted = image.copy()
    for (x1, y1, x2, y2), score in preds:
        cv2.rectangle(predicted, (int(x1), int(y1)), (int(x2), int(y2)), PRED_COLOR, thick)
        cv2.putText(predicted, f"{score:.2f}", (int(x1), max(int(y1) - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, PRED_COLOR, thick)

    dark = (40, 40, 40)
    truth = add_header(truth, f"Ground truth: {len(gts)} ships", dark, GT_COLOR, font, thick)
    predicted = add_header(predicted, f"Model: {len(preds)} detections (conf >= {conf:g})",
                           dark, (80, 80, 255), font, thick)
    gap = np.full((truth.shape[0], max(4, thick * 3), 3), 255, dtype=np.uint8)
    pair = np.hstack([truth, gap, predicted])
    return add_header(pair, banner_text(item, len(gts), len(preds), tp),
                      BANNER_COLORS[item['status']], (255, 255, 255), font, thick)


def view_export(out_dir, rows):
    """Window to browse the images just exported, like bbox_viewer.py.

    ←/→ (or a/d) step through the images of one status, ↑/↓ (or Tab, w/s)
    switch between unseen and known, each keeping its own position. The image
    is fitted to the window, so enlarging it enlarges the small ships.
    """
    if not rows:
        print(f"No images to show in {out_dir}.")
        return

    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageTk

    try:
        root = tk.Tk()
    except tk.TclError as exc:   # no display, e.g. over SSH
        logger.warning(f"No viewer ({exc}); the images are in {out_dir}")
        return

    lists = {status: [r for r in rows if r['status'] == status] for status in ('unseen', 'known')}
    lists = {status: part for status, part in lists.items() if part}
    status = tk.StringVar(value=next(iter(lists)))
    position = dict.fromkeys(lists, 0)
    shown = {'image': None, 'photo': None, 'pending': None}

    root.title(f"Unseen inspector - {out_dir.name}")
    root.geometry("1400x900")

    def render():
        """Draws the current image fitted to the canvas."""
        shown['pending'] = None
        image = shown['image']
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if image is None or width < 2 or height < 2:
            return
        scale = min(width / image.width, height / image.height)
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        shown['photo'] = ImageTk.PhotoImage(image.resize(size, Image.LANCZOS))
        canvas.delete("all")
        canvas.create_image(width // 2, height // 2, image=shown['photo'], anchor=tk.CENTER)

    def on_resize(_event):
        """Schedules a redraw after the window is resized."""
        # Resizing fires a burst of events: redraw once it settles.
        if shown['pending']:
            root.after_cancel(shown['pending'])
        shown['pending'] = root.after(50, render)

    def load():
        """Opens the image at the current position of the current status and shows it."""
        part, index = lists[status.get()], position[status.get()]
        row = part[index]
        shown['image'] = Image.open(out_dir / row['file']).convert('RGB')
        counter.config(text=f"{status.get()}  {index + 1} / {len(part)}  —  "
                            f"{row['source']}/{row['image']}  "
                            f"(TP {row['tp']}  FP {row['fp']}  FN {row['fn']})")
        render()

    def step(delta):
        """Moves `delta` images within the current status, clamped to its ends."""
        part =lists[status.get()]
        position[status.get()] = min(max(position[status.get()] + delta, 0), len(part) - 1)
        load()

    def switch(_event=None):
        """Switches to the other status (unseen/known), keeping each one's position."""
        names = list(lists)
        status.set(names[(names.index(status.get()) + 1) % len(names)])
        load()
        return "break"   # keep Tab from moving the focus

    top = ttk.Frame(root)
    top.pack(fill=tk.X, padx=5, pady=5)
    for name, part in lists.items():
        ttk.Radiobutton(top, text=f"{name} ({len(part)})", value=name, variable=status,
                        command=load).pack(side=tk.LEFT, padx=5)
    ttk.Label(top, text="←/→ image   ↑/↓ or Tab unseen/known").pack(side=tk.RIGHT, padx=10)

    canvas = tk.Canvas(root, bg="#333", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True, padx=5)
    canvas.bind("<Configure>", on_resize)

    bottom = ttk.Frame(root)
    bottom.pack(fill=tk.X, padx=5, pady=5)
    ttk.Button(bottom, text="←  Prev", command=lambda: step(-1)).pack(side=tk.LEFT, padx=5)
    ttk.Button(bottom, text="Next  →", command=lambda: step(1)).pack(side=tk.LEFT, padx=5)
    counter = ttk.Label(bottom, text="")
    counter.pack(side=tk.LEFT, padx=15)
    ttk.Button(bottom, text="Close", command=root.destroy).pack(side=tk.RIGHT, padx=5)

    for key, delta in (("<Left>", -1), ("a", -1), ("<Right>", 1), ("d", 1)):
        root.bind(key, lambda _e, d=delta: step(d))
    for key in ("<Up>", "<Down>", "<Tab>", "w", "s"):
        root.bind(key, switch)

    load()
    root.mainloop()


def main():
    """Exports (or re-shows) the unseen/known predictions of one model and opens the viewer."""
    args = parse_args()
    run_dir = ms.run_dir(args.model, Path(args.base_path))
    if not run_dir.is_dir():
        sys.exit(f"Run not found: {run_dir}")
    weights, used, export_name = resolve_model(run_dir, args.fold)

    # An earlier export is only shown again, as it was made (its own --only,
    # --per-source, --conf...); --overwrite runs the inference anew.
    out_dir = Path(args.output) / export_name
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            index = out_dir / "index.csv"
            if not index.exists():
                sys.exit(f"{out_dir} holds an unfinished export (no index.csv); "
                         f"pass --overwrite to redo it")
            with index.open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            print(f"{out_dir} already has an export ({len(rows)} images); pass "
                  f"--overwrite to run the inference again")
            if not args.no_view:
                view_export(out_dir, rows)
            return
        shutil.rmtree(out_dir)

    left = leftover_images(used)
    if not left:
        sys.exit(f"{args.model} used every image of the pool (trained without "
                 f"preprocessing?): nothing unseen to inspect.")
    if args.only != "all":
        left = [item for item in left if item['status'] == args.only]
    chosen = sample(left, args.per_source, args.seed)
    if not chosen:
        print(f"{args.model}: no images left to inspect with --only {args.only}; "
              f"nothing exported.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{export_name}: {len(used)} images used in train/val, weights {weights}")
    available = Counter((it['status'], it['source']) for it in left)
    exported = Counter((it['status'], it['source']) for it in chosen)
    print(f"{'Status':<7} | {'Source':<6} | {'Left':>5} | {'Export':>6} | Groups")
    for key in sorted(available, key=lambda k: (k[0] != 'unseen', fp.sort_source_key(k[1]))):
        groups = len({it['group'] for it in left if (it['status'], it['source']) == key})
        print(f"{key[0]:<7} | {key[1]:<6} | {available[key]:>5} | {exported[key]:>6} | {groups}")

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    rows = []
    for start in range(0, len(chosen), args.batch):
        batch = chosen[start:start + args.batch]
        results = model.predict([str(it['image']) for it in batch], conf=args.conf,
                                imgsz=args.imgsz, device=args.device, verbose=False)
        for item, result in zip(batch, results):
            image = result.orig_img.copy()
            height, width = image.shape[:2]
            gts = read_ground_truth(item['label'], width, height)
            preds = [(tuple(float(v) for v in box), float(conf)) for box, conf in
                     zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]
            tp = count_hits(preds, gts, args.match_iou)

            dest = out_dir / item['status'] / item['source'] / f"{item['image'].stem}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), draw(image, item, gts, preds, tp, args.conf))
            rows.append({
                'status': item['status'], 'source': item['source'], 'group': item['group'],
                'seen_in_group': item['seen_in_group'], 'image': item['image'].name,
                'gt': len(gts), 'pred': len(preds), 'tp': tp,
                'fp': len(preds) - tp, 'fn': len(gts) - tp,
                'max_conf': round(max((c for _, c in preds), default=0.0), 3),
                'file': dest.relative_to(out_dir).as_posix(),
            })
        logger.info(f"{min(start + args.batch, len(chosen))}/{len(chosen)} images")

    with (out_dir / "index.csv").open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for status in ('unseen', 'known'):
        part = [r for r in rows if r['status'] == status]
        if part:
            print(f"{status:<7}: {len(part)} images, {sum(r['fn'] for r in part)} missed ships "
                  f"(FN), {sum(r['fp'] for r in part)} false detections (FP), "
                  f"{sum(1 for r in part if r['fn'] or r['fp'])} images with some error")
    print(f"Images and index.csv in {out_dir}")
    if not args.no_view:
        view_export(out_dir, rows)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Real-time evaluation and false-alarm rate of a trained YOLO model (a fold of
a k-fold run, or a final model) on video of sea without ships: inference
throughput and latency, false-alarm rate per frame and per detection, and the
confidence distribution of the spurious detections.

Usage examples
--------------
# Fold 0 of A_PTF_1 on the first video of Videos/Predict
python Auxiliar/Models/evaluate_realtime.py --folder-id A_PTF_1 --fold 0 --video-idx 0

# Every video of Videos/Predict, 1 frame in 5, metrics only (no annotated video)
python Auxiliar/Models/evaluate_realtime.py --folder-id A_PTF_1 --fold 0 --all-videos --stride 5 --no-video

# The final model of A_PTF (read as A_PTF_final) on every video
python Auxiliar/Models/evaluate_realtime.py --folder-id A_PTF --final --all-videos

# Adverse case: only the frames with motion, with the motion thresholds spelled out
python Auxiliar/Models/evaluate_realtime.py --folder-id A_PTF_1 --fold 0 --video-idx 0 --sampling motion --pixel-threshold 30 --area-threshold 0.20 --max-gap 60

# A video given by path, at 224 px on the CPU, conf 0.6, saving a PNG of every false alarm under a custom name
python Auxiliar/Models/evaluate_realtime.py --folder-id A_224_PTF_1 --fold 2 --video "Videos/Predict/Ship leaving the port of Valparaíso, aerial view with drone. [agt4IikhV7Q].mp4" --imgsz 224 --device cpu --conf 0.6 --save-fp-frames --output-name A_224_PTF_1_fold2_valparaiso

# Quick check: every frame, at most 300, no warmup, with a live preview
python Auxiliar/Models/evaluate_realtime.py --folder-id A_PTF_final --final --video-idx 2 --sampling all --max-frames 300 --warmup 0 --show

Notes
-----
Every detection is counted as a false alarm, so the false-alarm figures only
mean something on videos without ships. Videos/Predict also holds videos with
ships, and --all-videos takes them all: every report and JSON carries this
warning (the "false_alarm_caveat" field).

Outputs go to Results_realtime/ (batch mode: Results_realtime/"ALL VIDEOS"),
named <model>_<video stem> (or --output-name, single video only): the
annotated .mp4, a _results.json with the metrics and, with --save-fp-frames, a
_FP/ folder of PNGs. <model> is <run>_fold<k> for a fold, the run name for a
final model.

Fixes with respect to the previous version:

  1. A SINGLE inference pass. It used to run twice (metrics, then video
     generation), doubling the compute and measuring different things on
     each pass.
  2. FPS computed as frames / total inference time (1000 / mean latency),
     plus a wall-clock FPS. The arithmetic mean of instantaneous FPS
     overweights the fast frames and overestimates the throughput
     (latencies of 10 and 50 ms give 60 FPS instead of 33).
  3. Warmup discarded. The first inference includes CUDA kernel compilation
     and is 10-50x slower; it contaminated the mean and the minimum.
  4. UNIFORM sampling by default. Change-detection sampling selects the
     frames with the most motion (waves, foam), which are precisely the
     ones most prone to triggering false positives: it measures an
     adversarial sample, not a representative one. It is kept as an
     optional mode so both figures can be reported.

Batch mode (--all-videos):

  Evaluates every video in Videos/Predict one by one and leaves the outputs
  in Results_realtime/"ALL VIDEOS". The model is loaded and warmed up ONCE
  for the whole batch, so no video carries the kernel-compilation cost in
  its latencies. At the end it writes a <model>_summary.json with the aggregated
  metrics (real percentiles, computed over the latencies of all videos
  pooled together, not by averaging averages) and prints a comparison
  table.

  If a video cannot be opened or fails during inference, the run aborts.
  Videos are validated before starting so the problem is not discovered
  halfway through the batch.

A note on terminology: what is reported as the "false-alarm rate" is the
fraction of frames with at least one detection on video without ships. It is
not the statistical FPR (FP/(FP+TN) at the detection level), which cannot be
computed without defined negatives; it is named this way to avoid the
confusion.

Model selection:

  A k-fold run is a folder Trained_models/<group>/<group>_<n> with one model
  per fold (fold_<k>/weights/best.pt), picked with --folder-id A_PTF_1 --fold 0.
  A final model of Trainings/train_final.py has neither folds nor executions:
  it is a single full_train model (full_train/weights/best.pt), picked with
  --final. Its --folder-id can be the group (A_PTF, read as A_PTF_final) or
  the run's own name (A_PTF_final, or whatever --training-id it was given).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import model_store as ms  # noqa: E402
import project_paths as paths  # noqa: E402

PROJECT_ROOT = paths.PROJECT_ROOT

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".webm"}

# Subfolder where the batch-mode outputs are grouped
BATCH_DIR_NAME = "ALL VIDEOS"

# Every detection is counted as a false alarm, so these figures are only valid
# on video without ships. Printed with each report and saved in every JSON.
FALSE_ALARM_CAVEAT = ("Every detection is counted as a false alarm: the false-alarm "
                      "figures are only valid on video without ships.")


# ===========================================================================
# Model
# ===========================================================================

class YOLOEvaluator:
    """Wrapper around an Ultralytics YOLO model."""

    def __init__(self, weights_path: Path, img_size: int = 640, device: str = "auto"):
        """Load `weights_path` on `device` ('auto' = cuda if available, else cpu)."""
        self.weights_path = weights_path
        self.img_size = img_size
        self.device = self._resolve_device(device)
        self.model = None
        self.is_warm = False
        self.load_model()

    @staticmethod
    def _resolve_device(device: str) -> str:
        """`device`, with 'auto' turned into 'cuda' or 'cpu'."""
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def load_model(self):
        """Load the Ultralytics YOLO model from the weights."""
        from ultralytics import YOLO
        self.model = YOLO(self.weights_path.resolve().as_posix())
        print(f"Model loaded: {self.weights_path}")
        print(f"Device:       {self.device}")

    def predict(self, frame: np.ndarray, conf_threshold: float) -> List[Dict]:
        """Detections of one frame as [{'bbox': xyxy, 'confidence'}]."""
        results = self.model.predict(
            source=frame,
            conf=conf_threshold,
            verbose=False,
            task="detect",
            imgsz=self.img_size,
            device=self.device,
        )
        detections = []
        for r in results:
            if r.boxes is not None and len(r.boxes) > 0:
                for box in r.boxes:
                    detections.append({
                        "bbox": box.xyxy[0].tolist(),
                        "confidence": float(box.conf[0]),
                    })
        return detections

    def warmup(self, frame: np.ndarray, n: int = 8, conf: float = 0.5):
        """
        Discard the first inferences. The first pass compiles CUDA kernels
        and moves the weights to the GPU; without this the mean latency and
        the minimum FPS are contaminated by a start-up outlier.

        In batch mode it runs only once: the warm state belongs to the
        model, not the video, and repeating it per video would only waste
        time.
        """
        if n <= 0:
            self.is_warm = True
            return
        print(f"Warmup ({n} inferences discarded)...", end=" ", flush=True)
        t0 = time.perf_counter()
        for _ in range(n):
            self.predict(frame, conf)
        print(f"{time.perf_counter() - t0:.2f}s")
        self.is_warm = True


# ===========================================================================
# Frame selection
# ===========================================================================

def select_frame_indices(video_path: Path, sampling: str, stride: int,
                         pixel_threshold: int, area_threshold: float,
                         max_gap: int, max_frames: Optional[int]) -> List[int]:
    """
    Return the frame indices to evaluate.

    sampling='uniform' : every `stride` frames. It is the right sampling for
                         estimating a false-alarm rate, because it does not
                         favour any kind of content.
    sampling='motion'  : only frames with visual change above the
                         threshold. It biases the sample towards waves and
                         foam; useful as an adverse case, NOT as the main
                         figure.
    sampling='all'     : every frame.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open the video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if sampling == "all":
        cap.release()
        idx = list(range(total))
    elif sampling == "uniform":
        cap.release()
        idx = list(range(0, total, max(1, stride)))
    elif sampling == "motion":
        idx = []
        prev_gray = None
        since_last = 0
        i = 0
        pbar = tqdm(total=total, desc="Selecting frames (motion)", unit="f")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is None:
                idx.append(i)
                prev_gray = gray
                since_last = 0
            else:
                since_last += 1
                diff = cv2.absdiff(prev_gray, gray)
                _, th = cv2.threshold(diff, pixel_threshold, 255, cv2.THRESH_BINARY)
                ratio = np.count_nonzero(th) / th.size
                if ratio > area_threshold or since_last >= max_gap:
                    idx.append(i)
                    since_last = 0
                prev_gray = gray
            i += 1
            pbar.update(1)
        pbar.close()
        cap.release()
    else:
        cap.release()
        raise ValueError(f"unknown sampling: {sampling}")

    if max_frames:
        idx = idx[:max_frames]
    return idx


# ===========================================================================
# Evaluation (a single pass)
# ===========================================================================

def run_evaluation(video_path: Path,
                   evaluator: YOLOEvaluator,
                   frame_indices: List[int],
                   conf_threshold: float,
                   output_video: Optional[Path],
                   fp_dir: Optional[Path],
                   show: bool = False,
                   warmup_iters: int = 8) -> Tuple[Dict, Dict]:
    """
    Walk the video ONCE: measure latency, count false alarms and, if asked,
    write the annotated video in the same pass.

    Returns (metrics, raw). The raw data (latencies, confidences and
    per-frame count) is not saved in the per-video JSON, but it allows real
    percentiles to be computed when several videos are aggregated.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open the video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nVideo:      {video_path.name}")
    print(f"Resolution: {width}x{height} @ {src_fps:.2f} FPS")
    print(f"Frames:     {total} total, {len(frame_indices)} to evaluate")

    writer = None
    if output_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        # The output video runs at the pace of the evaluated frames
        out_fps = src_fps if len(frame_indices) == total else max(1.0, src_fps / max(
            1, round(total / max(1, len(frame_indices)))))
        writer = cv2.VideoWriter(str(output_video), fourcc, out_fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise ValueError(f"Could not create the output video: {output_video}")

    if fp_dir:
        fp_dir.mkdir(parents=True, exist_ok=True)

    wanted = set(frame_indices)
    latencies: List[float] = []
    conf_all: List[float] = []
    per_frame_counts: List[int] = []
    frames_with_det = 0
    total_det = 0
    evaluated = 0

    COLOR_HIGH = (0, 255, 0)
    COLOR_MED = (0, 255, 255)
    COLOR_LOW = (0, 0, 255)

    # Warmup with a real frame before timing anything.
    # Only the first time: a model that is already warm stays warm.
    ok, first = cap.read()
    if not ok:
        cap.release()
        raise ValueError(f"The video has no readable frames: {video_path}")
    if not evaluator.is_warm:
        evaluator.warmup(first, n=warmup_iters, conf=conf_threshold)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    t_wall_start = time.perf_counter()
    pbar = tqdm(total=len(frame_indices), desc="Evaluating", unit="f")
    i = 0
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if i not in wanted:
                i += 1
                continue

            t0 = time.perf_counter()
            detections = evaluator.predict(frame, conf_threshold)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            latencies.append(latency_ms)
            per_frame_counts.append(len(detections))
            evaluated += 1

            if detections:
                frames_with_det += 1
                total_det += len(detections)
                conf_all.extend(d["confidence"] for d in detections)

            # Annotation (same pass, no re-inference)
            if writer is not None or show or (fp_dir and detections):
                canvas = frame.copy()
                for det in detections:
                    x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
                    conf = det["confidence"]
                    color = (COLOR_HIGH if conf > 0.7
                             else COLOR_MED if conf > 0.5 else COLOR_LOW)
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                    label = f"ship {conf:.2f}"
                    (tw, th), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    # If the box touches the top edge, draw the label inside
                    # instead of above it, so it does not get clipped
                    ty = y1 - 5 if y1 - th - 10 >= 0 else min(y2, height) - 5
                    ty_box = ty - th - 5
                    cv2.rectangle(canvas, (x1, max(0, ty_box)), (x1 + tw, ty),
                                  color, -1)
                    cv2.putText(canvas, label, (x1, ty - 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                inst_fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
                cv2.putText(canvas, f"{inst_fps:.1f} FPS  |  {latency_ms:.1f} ms",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)
                cv2.putText(canvas, f"Frame {i}/{total}   det={len(detections)}",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)

                if writer is not None:
                    writer.write(canvas)
                if fp_dir and detections:
                    cv2.imwrite(str(fp_dir / f"frame_{i:06d}.png"), canvas)
                if show:
                    try:
                        cv2.imshow("Detection (q to quit)", canvas)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        if evaluated == 1:
                            print("\nWARNING: cv2.imshow unavailable; continuing without preview.")
                        show = False

            i += 1
            pbar.update(1)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        pbar.close()

    wall = time.perf_counter() - t_wall_start
    metrics = compute_metrics(latencies, conf_all, per_frame_counts,
                              frames_with_det, total_det, evaluated, wall, src_fps)
    raw = {
        "latencies": latencies,
        "confidences": conf_all,
        "per_frame_counts": per_frame_counts,
    }
    return metrics, raw


def compute_metrics(latencies, confidences, per_frame_counts,
                    frames_with_det, total_det, n_frames, wall_time,
                    src_fps) -> Dict:
    """Performance and false-alarm metrics."""
    lat = np.asarray(latencies, dtype=float)
    conf = np.asarray(confidences, dtype=float)

    if lat.size == 0:
        return {"error": "no frame was evaluated"}

    # Correct throughput: total work / total time.
    # np.mean(1000/lat) overweights the fast frames and overestimates.
    fps_sustained = 1000.0 / lat.mean()
    fps_wall = n_frames / wall_time if wall_time > 0 else 0.0

    return {
        # ─── Performance ───────────────────────────────────────────
        "fps_sustained": float(fps_sustained),
        "fps_wall_clock": float(fps_wall),
        "fps_instant_mean_BIASED": float(np.mean(1000.0 / lat)),
        "latency_mean_ms": float(lat.mean()),
        "latency_std_ms": float(lat.std()),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "latency_p99_ms": float(np.percentile(lat, 99)),
        "latency_max_ms": float(lat.max()),
        "realtime_capable_at_source_fps": bool(fps_sustained >= src_fps),
        "source_fps": float(src_fps),
        # ─── False alarms ──────────────────────────────────────────
        "frames_evaluated": int(n_frames),
        "frames_with_false_alarm": int(frames_with_det),
        "false_alarm_rate_per_frame": float(frames_with_det / n_frames),
        "false_detections_total": int(total_det),
        "false_detections_per_frame": float(total_det / n_frames),
        "max_detections_in_one_frame": int(max(per_frame_counts)) if per_frame_counts else 0,
        "fp_conf_mean": float(conf.mean()) if conf.size else 0.0,
        "fp_conf_median": float(np.median(conf)) if conf.size else 0.0,
        "fp_conf_max": float(conf.max()) if conf.size else 0.0,
        "fp_conf_p90": float(np.percentile(conf, 90)) if conf.size else 0.0,
        "wall_time_s": float(wall_time),
    }


def aggregate_metrics(runs: List[Dict]) -> Dict:
    """
    Aggregate the runs of a batch by pooling the raw data, not by averaging
    the per-video metrics. This matters: the mean of the means overweights
    the short videos, and percentiles cannot be averaged at all.

    The real-time verdict is evaluated against the highest source FPS of the
    batch, which is the most demanding case.
    """
    all_lat: List[float] = []
    all_conf: List[float] = []
    all_counts: List[int] = []
    frames_with = 0
    total_det = 0
    n_frames = 0
    wall = 0.0
    src_fps_max = 0.0

    for run in runs:
        m, raw = run["metrics"], run["raw"]
        all_lat.extend(raw["latencies"])
        all_conf.extend(raw["confidences"])
        all_counts.extend(raw["per_frame_counts"])
        frames_with += m["frames_with_false_alarm"]
        total_det += m["false_detections_total"]
        n_frames += m["frames_evaluated"]
        wall += m["wall_time_s"]
        src_fps_max = max(src_fps_max, m["source_fps"])

    pooled = compute_metrics(all_lat, all_conf, all_counts, frames_with,
                             total_det, n_frames, wall, src_fps_max)
    pooled["n_videos"] = len(runs)
    pooled["source_fps_basis"] = (
        "The real-time verdict uses the highest source FPS of the batch "
        f"({src_fps_max:.2f}). Videos with a slower source may meet it even "
        "when the aggregate does not; see the per-video detail."
    )
    return pooled


# ===========================================================================
# Report
# ===========================================================================

def print_report(m: Dict, video_path: Path, conf_threshold: float, sampling: str):
    """Print the performance and false-alarm report of one video, with a reading of it."""
    print("\n" + "=" * 72)
    print("  REAL-TIME AND FALSE-ALARM EVALUATION")
    print("=" * 72)
    print(f"  Video:     {video_path.name}")
    print(f"  Sampling:  {sampling}")
    print(f"  Threshold: conf >= {conf_threshold}")
    print("-" * 72)

    print("\n  PERFORMANCE")
    print(f"    Sustained FPS            {m['fps_sustained']:>8.1f}   "
          f"(1000 / mean latency)")
    print(f"    Wall-clock FPS           {m['fps_wall_clock']:>8.1f}   "
          f"(includes reading and annotation)")
    print(f"    Mean latency             {m['latency_mean_ms']:>8.1f} ms "
          f"(sd {m['latency_std_ms']:.1f})")
    print(f"    Latency p50 / p95 / p99  "
          f"{m['latency_p50_ms']:>8.1f} / {m['latency_p95_ms']:.1f} / "
          f"{m['latency_p99_ms']:.1f} ms")
    print(f"    Max latency              {m['latency_max_ms']:>8.1f} ms")

    verdict = "YES" if m["realtime_capable_at_source_fps"] else "NO"
    print(f"\n    Real time at the video's {m['source_fps']:.0f} FPS?  {verdict}")
    if not m["realtime_capable_at_source_fps"]:
        print(f"      The model sustains {m['fps_sustained']:.1f} FPS; "
              f"the source delivers {m['source_fps']:.0f} FPS.")

    print("\n  FALSE ALARMS (video without ships)")
    print(f"    WARNING: {FALSE_ALARM_CAVEAT}")
    far = m["false_alarm_rate_per_frame"]
    print(f"    Frames with alarm        {m['frames_with_false_alarm']:>8} / "
          f"{m['frames_evaluated']}  ({100 * far:.2f}%)")
    print(f"    Spurious detections      {m['false_detections_total']:>8} "
          f"({m['false_detections_per_frame']:.3f} per frame)")
    print(f"    Max in one frame         {m['max_detections_in_one_frame']:>8}")
    if m["fp_conf_mean"] > 0:
        print(f"    Confidence mean/median   {m['fp_conf_mean']:>8.3f} / "
              f"{m['fp_conf_median']:.3f}")
        print(f"    Confidence p90 / max     {m['fp_conf_p90']:>8.3f} / "
              f"{m['fp_conf_max']:.3f}")

    # Reading the result
    print("\n  READING")
    if far == 0:
        print("    No false alarm in the evaluated sample.")
    elif far < 0.02:
        print(f"    Low rate ({100 * far:.2f}%). The model stays stable")
        print("    over empty sea.")
    elif far < 0.10:
        print(f"    Moderate rate ({100 * far:.2f}%). Check whether the alarms")
        print("    cluster in stretches of waves or are uniform over time.")
    else:
        print(f"    High rate ({100 * far:.2f}%): more than one in ten images")
        print("    of empty sea triggers a detection. At this threshold the model")
        print("    is not usable for continuous surveillance without post-filtering.")

    if m["fp_conf_mean"] > 0 and m["fp_conf_p90"] < conf_threshold + 0.15:
        print(f"\n    The false alarms cluster near the threshold "
              f"(p90={m['fp_conf_p90']:.2f}).")
        print(f"    Raising the threshold would remove most of them at little recall cost.")
    elif m["fp_conf_mean"] > 0 and m["fp_conf_max"] > 0.85:
        print(f"\n    There are very high-confidence false alarms "
              f"(max={m['fp_conf_max']:.2f}), which are not")
        print("    removed by raising the threshold: the model is genuinely")
        print("    confusing water texture with a hull.")

    if sampling == "motion":
        print("\n    NOTE: motion sampling. It selects the frames with the most")
        print("    visual change (waves, foam), which are the most prone to")
        print("    producing false positives. This figure is an adverse case, not")
        print("    a representative estimate; use --sampling uniform for that.")

    print("=" * 72)


def print_comparison_table(runs: List[Dict], pooled: Dict,
                           conf_threshold: float, sampling: str):
    """Comparison table of every video in the batch."""
    name_w = 30
    header = (f"  {'#':>2}  {'Video':<{name_w}} {'Frames':>7} {'Alarm%':>7} "
              f"{'Det/f':>7} {'ConfMx':>7} {'FPS':>7} {'p95ms':>7}  RT")
    line = "─" * len(header)

    print("\n" + "=" * len(header))
    print("  BATCH COMPARISON")
    print("=" * len(header))
    print(f"  Sampling: {sampling}   |   Threshold: conf >= {conf_threshold}   |   "
          f"{len(runs)} videos")
    print(line)
    print(header)
    print(line)

    for n, run in enumerate(runs):
        m = run["metrics"]
        name = run["video_name"]
        if len(name) > name_w:
            name = name[:name_w - 1] + "…"
        rt = "YES" if m["realtime_capable_at_source_fps"] else "NO"
        print(f"  {n:>2}  {name:<{name_w}} "
              f"{m['frames_evaluated']:>7} "
              f"{100 * m['false_alarm_rate_per_frame']:>7.2f} "
              f"{m['false_detections_per_frame']:>7.3f} "
              f"{m['fp_conf_max']:>7.3f} "
              f"{m['fps_sustained']:>7.1f} "
              f"{m['latency_p95_ms']:>7.1f}  {rt}")

    print(line)
    rt = "YES" if pooled["realtime_capable_at_source_fps"] else "NO"
    print(f"  {'':>2}  {'TOTAL (pooled data)':<{name_w}} "
          f"{pooled['frames_evaluated']:>7} "
          f"{100 * pooled['false_alarm_rate_per_frame']:>7.2f} "
          f"{pooled['false_detections_per_frame']:>7.3f} "
          f"{pooled['fp_conf_max']:>7.3f} "
          f"{pooled['fps_sustained']:>7.1f} "
          f"{pooled['latency_p95_ms']:>7.1f}  {rt}")
    print(line)

    # Where to look first
    worst_far = max(runs, key=lambda r: r["metrics"]["false_alarm_rate_per_frame"])
    slowest = min(runs, key=lambda r: r["metrics"]["fps_sustained"])
    far_values = [r["metrics"]["false_alarm_rate_per_frame"] for r in runs]

    print("\n  READING THE BATCH")
    print(f"    WARNING: {FALSE_ALARM_CAVEAT}")
    print("    The batch takes every video in Videos/Predict: a video with ships")
    print("    inflates its own rate and the pooled one.")
    print(f"    Pooled false-alarm rate: "
          f"{100 * pooled['false_alarm_rate_per_frame']:.2f}% "
          f"({pooled['frames_with_false_alarm']} of {pooled['frames_evaluated']} frames)")

    if max(far_values) > 0:
        print(f"    Worst video: {worst_far['video_name']} "
              f"({100 * worst_far['metrics']['false_alarm_rate_per_frame']:.2f}%)")
        spread = max(far_values) - min(far_values)
        if spread > 0.05:
            print("    The spread between videos is large: the pooled rate hides")
            print("    very different scenes. Look at the worst case, not only the total.")
    else:
        print("    No video produced false alarms in the evaluated sample.")

    print(f"    Slowest video: {slowest['video_name']} "
          f"({slowest['metrics']['fps_sustained']:.1f} sustained FPS)")

    n_not_rt = sum(1 for r in runs
                   if not r["metrics"]["realtime_capable_at_source_fps"])
    if n_not_rt:
        print(f"    {n_not_rt} of {len(runs)} videos do not reach their source FPS.")

    if sampling == "motion":
        print("\n    NOTE: motion sampling across the whole batch. The rates are")
        print("    an adverse case, not a representative estimate.")

    print("=" * len(header))


# ===========================================================================
# Path utilities
# ===========================================================================

def list_predict_videos(video_dir: Path) -> List[Path]:
    """The videos in `video_dir`, sorted by name; exits if there are none."""
    if not video_dir.exists():
        print(f"Error: {video_dir} does not exist")
        sys.exit(1)
    videos = sorted(f for f in video_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        print(f"Error: no videos in {video_dir}")
        sys.exit(1)
    return videos


def validate_videos(videos: List[Path]):
    """
    Check that every video opens and yields at least one frame BEFORE
    inference starts. Since the failure policy is to abort, it is better to
    catch the problem in seconds rather than halfway through a long batch.
    """
    print(f"\nValidating {len(videos)} videos...")
    bad = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        ok = cap.isOpened()
        if ok:
            ok, _ = cap.read()
        cap.release()
        if not ok:
            bad.append(v)
    if bad:
        print("\nError: the following videos cannot be read:")
        for v in bad:
            print(f"  {v}")
        print("\nRun aborted before starting; none was processed.")
        sys.exit(1)
    print("All videos are readable.")


# ===========================================================================
# Main
# ===========================================================================

def main():
    """Parse the arguments, pick the weights and videos, evaluate and write the JSONs."""
    ap = argparse.ArgumentParser(
        description="Real-time and false-alarm evaluation for ship detection."
    )
    ap.add_argument("--folder-id", type=str, required=True,
                    help="Run inside Trained_models/<group>/ (A_PTF_2). "
                         "With --final, the group (A_PTF) or the final run (A_PTF_final).")
    model_sel = ap.add_mutually_exclusive_group(required=True)
    model_sel.add_argument("--fold", type=int, default=None,
                           help="Fold number of a k-fold run")
    model_sel.add_argument("--final", action="store_true",
                           help="Evaluate a final model of train_final.py, which has "
                                "no folds or executions (its full_train model)")
    ap.add_argument("--video-idx", type=int, default=None,
                    help="Index of the video in Videos/Predict (from 0)")
    ap.add_argument("--video", type=str, default=None,
                    help="Direct path to a video (alternative to --video-idx)")
    ap.add_argument("--all-videos", action="store_true",
                    help="Evaluate EVERY video in Videos/Predict one by one. "
                         f"The outputs go to Results_realtime/'{BATCH_DIR_NAME}' and a "
                         "<model>_summary.json with the aggregated metrics is added.")

    ap.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", type=str, default="auto",
                    choices=["auto", "cuda", "cpu"])

    ap.add_argument("--sampling", type=str, default="uniform",
                    choices=["uniform", "motion", "all"],
                    help="uniform (recommended): every --stride frames. "
                         "motion: only frames with visual change, biases the rate "
                         "upwards. all: every frame.")
    ap.add_argument("--stride", type=int, default=1,
                    help="With --sampling uniform, evaluate 1 in every N frames")
    ap.add_argument("--pixel-threshold", type=int, default=30,
                    help="Only with --sampling motion")
    ap.add_argument("--area-threshold", type=float, default=0.20,
                    help="Only with --sampling motion")
    ap.add_argument("--max-gap", type=int, default=60,
                    help="Only with --sampling motion: max frames without saving")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="Cap on frames to evaluate PER VIDEO (for testing)")

    ap.add_argument("--warmup", type=int, default=8,
                    help="Inferences discarded before timing. In batch mode "
                         "it runs only once for the whole batch.")
    ap.add_argument("--no-video", action="store_true",
                    help="Do not generate the annotated video (metrics only)")
    ap.add_argument("--save-fp-frames", action="store_true",
                    help="Save a PNG of every frame with a false alarm")
    ap.add_argument("--show", action="store_true", help="Live preview")
    ap.add_argument("--output-name", type=str, default=None,
                    help="Base output name (by default, the video's). "
                         "Ignored with --all-videos.")

    args = ap.parse_args()

    # ─── Validating the selection arguments ──────────────────────────
    selectors = sum([args.all_videos, args.video_idx is not None,
                     args.video is not None])
    if selectors == 0:
        print("Error: pass --all-videos, --video-idx or --video")
        sys.exit(1)
    if selectors > 1:
        print("Error: --all-videos, --video-idx and --video are mutually exclusive.")
        sys.exit(1)
    if args.all_videos and args.output_name:
        print("WARNING: --output-name is ignored with --all-videos; each video uses its "
              "own name.")
    if args.all_videos and args.show:
        print("WARNING: --show with --all-videos will open one window per video in turn.")

    # ─── Weights ──────────────────────────────────────────────────────
    models_dir = ms.TRAINED_MODELS_DIR
    if args.final:
        # The group name (A_PTF) points to its default final run (A_PTF_final);
        # a run given by its own name is taken as is.
        candidates = [ms.run_dir(args.folder_id, models_dir),
                      ms.run_dir(f"{args.folder_id}_final", models_dir)]
        run_dir = next((d for d in candidates
                        if (d / "full_train" / "weights" / "best.pt").exists()),
                       candidates[-1])
        weights = run_dir / "full_train" / "weights" / "best.pt"
        model_tag = run_dir.name
    else:
        run_dir = ms.run_dir(args.folder_id, models_dir)
        weights = run_dir / f"fold_{args.fold}" / "weights" / "best.pt"
        model_tag = f"{run_dir.name}_fold{args.fold}"

    if not weights.exists():
        print(f"Error: no weights found at {weights}")
        if run_dir.exists():
            print("Available in this folder:")
            for d in sorted(run_dir.iterdir()):
                if (d / "weights" / "best.pt").exists():
                    print(f"  {d.name}")
        sys.exit(1)

    results_dir = paths.RESULTS_REALTIME_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    # ─── Video selection and output folder ───────────────────────────
    if args.all_videos:
        videos = list_predict_videos(paths.PREDICT_VIDEOS_DIR)
        out_dir = results_dir / BATCH_DIR_NAME
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nBatch mode: {len(videos)} videos in Videos/Predict")
        for n, v in enumerate(videos):
            print(f"  [{n}] {v.name}")
        print(f"Outputs in: {out_dir}")
        validate_videos(videos)
    elif args.video:
        video_path = Path(args.video)
        if not video_path.is_absolute():
            video_path = PROJECT_ROOT / video_path
        if not video_path.exists():
            print(f"Error: the video {video_path} does not exist")
            sys.exit(1)
        videos = [video_path]
        out_dir = results_dir
    else:
        all_videos = list_predict_videos(paths.PREDICT_VIDEOS_DIR)
        if not 0 <= args.video_idx < len(all_videos):
            print(f"Error: --video-idx out of range (0 to {len(all_videos) - 1}):")
            for i, v in enumerate(all_videos):
                print(f"  [{i}] {v.name}")
            sys.exit(1)
        videos = [all_videos[args.video_idx]]
        out_dir = results_dir

    # ─── Model (a single load and a single warmup for the whole batch) ──
    evaluator = YOLOEvaluator(weights, args.imgsz, args.device)

    runs: List[Dict] = []
    written_files: List[Path] = []
    t_batch = time.perf_counter()

    for n, video_path in enumerate(videos):
        if args.all_videos:
            print("\n" + "#" * 72)
            print(f"#  [{n + 1}/{len(videos)}]  {video_path.name}")
            print("#" * 72)

        if args.all_videos:
            base = f"{model_tag}_{video_path.stem}"
        else:
            base = args.output_name or f"{model_tag}_{video_path.stem}"

        out_video = None if args.no_video else out_dir / f"{base}.mp4"
        fp_dir = out_dir / f"{base}_FP" if args.save_fp_frames else None

        try:
            indices = select_frame_indices(
                video_path, args.sampling, args.stride,
                args.pixel_threshold, args.area_threshold,
                args.max_gap, args.max_frames,
            )
            if not indices:
                raise ValueError("the frame selection came out empty")

            metrics, raw = run_evaluation(
                video_path=video_path,
                evaluator=evaluator,
                frame_indices=indices,
                conf_threshold=args.conf,
                output_video=out_video,
                fp_dir=fp_dir,
                show=args.show,
                warmup_iters=args.warmup,
            )
            if "error" in metrics:
                raise ValueError(metrics["error"])
        except Exception as exc:
            print(f"\nError processing {video_path.name}: {exc}")
            if args.all_videos:
                print(f"\nRun aborted at video {n + 1} of {len(videos)}.")
                if runs:
                    print("Videos completed before the failure (their JSON was written):")
                    for r in runs:
                        print(f"  {r['video_name']}")
                else:
                    print("No video was completed.")
                print("The batch summary was not written.")
            sys.exit(1)

        print_report(metrics, video_path, args.conf, args.sampling)

        payload = {
            "video": str(video_path),
            "weights": str(weights),
            "folder_id": run_dir.name,
            "fold": args.fold,
            "final_model": args.final,
            "confidence_threshold": args.conf,
            "imgsz": args.imgsz,
            "device": evaluator.device,
            "sampling": args.sampling,
            "stride": args.stride if args.sampling == "uniform" else None,
            "warmup_iterations": args.warmup,
            "batch_mode": bool(args.all_videos),
            "false_alarm_caveat": FALSE_ALARM_CAVEAT,
            "metrics": metrics,
        }
        results_file = out_dir / f"{base}_results.json"
        results_file.write_text(json.dumps(payload, indent=2))
        written_files.append(results_file)

        print(f"\n  Metrics:  {results_file}")
        if out_video:
            print(f"  Video:    {out_video}")
        if fp_dir and fp_dir.exists():
            n_png = len(list(fp_dir.glob('*.png')))
            print(f"  FP frames: {fp_dir} ({n_png} images)")

        runs.append({
            "video_name": video_path.name,
            "video_path": str(video_path),
            "results_json": str(results_file),
            "output_video": str(out_video) if out_video else None,
            "fp_dir": str(fp_dir) if fp_dir else None,
            "metrics": metrics,
            "raw": raw,
        })

    # ─── Closing the batch ────────────────────────────────────────────
    if args.all_videos:
        batch_wall = time.perf_counter() - t_batch
        pooled = aggregate_metrics(runs)
        print_comparison_table(runs, pooled, args.conf, args.sampling)

        summary = {
            "weights": str(weights),
            "folder_id": run_dir.name,
            "fold": args.fold,
            "final_model": args.final,
            "confidence_threshold": args.conf,
            "imgsz": args.imgsz,
            "device": evaluator.device,
            "sampling": args.sampling,
            "stride": args.stride if args.sampling == "uniform" else None,
            "warmup_iterations": args.warmup,
            "n_videos": len(runs),
            "batch_wall_time_s": float(batch_wall),
            "false_alarm_caveat": FALSE_ALARM_CAVEAT,
            "aggregate_metrics": pooled,
            "per_video": [
                {k: r[k] for k in
                 ("video_name", "video_path", "results_json",
                  "output_video", "fp_dir", "metrics")}
                for r in runs
            ],
        }
        # Named after the model: every model's batch shares this folder
        summary_file = out_dir / f"{model_tag}_summary.json"
        summary_file.write_text(json.dumps(summary, indent=2))

        print(f"\n  Summary:  {summary_file}")
        print(f"  Folder:   {out_dir}")
        print(f"  Total batch time: {batch_wall / 60:.1f} min")

    print()


if __name__ == "__main__":
    main()
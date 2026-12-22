#!/usr/bin/env python3
"""
Re-quantize an existing compressed model with another activation calibration,
into a NEW model folder, without training anything again. The same float
weights, the same calibration images and compress_model.py's own export,
evaluation and report functions; only esp-ppq's activation calibration
changes (export_espdl(calib_algorithm=...), compress_model.py --espdl-calib).

Usage examples
--------------
# NA_PTF_final_640px_PTQ_KD (calibrated with KL) re-exported at the 99.99th
# percentile; writes Compressed_models/NA_PTF_final/NA_PTF_final_640px_PTQ_KD_percentile/
python Auxiliar/Compressed/requantize_espdl.py --model NA_PTF_final_640px_PTQ_KD --calib-algo percentile

# On the GPU, with minmax
python Auxiliar/Compressed/requantize_espdl.py --model NA_PTF_final_640px_PTQ_KD --calib-algo minmax --device 0

# Then, as any other compressed model (the folder name is the model name)
python Auxiliar/Compressed/deploy_to_arduino.py --model NA_PTF_final_640px_PTQ_KD_percentile --upload --bench 100

Notes
-----
Why it exists: until 2026-11-23 compress_model.py calibrated the ESPDet
student (and the int8 ablation) with KL divergence, ESP-DL's default, and KL
collapsed NA_PTF_final_640px_PTQ_KD (mAP50 0.3818 float -> 0.0005): the grey
letterbox padding spikes the KL histogram (compress_model.ESPDL_DEFAULT_CALIB
has the whole story). compress_model.py now calibrates every export at the
99.99th percentile. The models compressed before keep their KL .espdl; this
script re-exports them with the new calibration.

Why re-exporting is enough: a PTQ recipe trains only in floating point
(distillation, then pruning and its fine-tunes) and calibrates last, so the
calibration never reaches the float weights. Re-running the whole recipe would
only add run-to-run variance (new weights) to the calibration's effect. QAT is
the exception, since it trains from the calibrated graph: QAT recipes are
refused here and have to be compressed again with --espdl-calib.

What the new folder holds:

  * model_int8.espdl / .onnx / .json / .info / .native, as compress_model.py
    writes them.
  * compression.json and report.json copied from the source model, with the
    name, date and commit updated, the calibration under
    settings.quantization.activation_calibration (as compress_model.py
    records it), and "requantized_from" naming the source, its calibration and
    its .espdl SHA-256. report.json keeps "recipe" so the other scripts read
    the model as any model of that recipe; the float stages (original,
    distilled, pruned, original_camera) are the source's, and only the .espdl
    stages (espdl, espdl_camera), espdl_corr, deployment and
    quantization_quality are measured again.

The evaluation sets are rebuilt with compress_model.load_final() and checked
against the IDs the source report recorded. When this machine's pool builds
another set (the cluster's holdout and this PC's differ by a few images), the
source's own images are used instead, named by its camera_view listing.
"""

import argparse
import copy
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compress_model as cm  # noqa: E402  (also sets up the paths it imports from)
import compressed_store as store  # noqa: E402

logger = logging.getLogger("requantize_espdl")


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_path(recorded: str, src_dir: Path) -> Path:
    """A path recorded on another machine (the cluster), found inside the
    local copy of the same model folder: everything from 'work/' on."""
    p = Path(recorded)
    if p.exists():
        return p
    parts = Path(recorded.replace("\\", "/")).parts
    if "work" not in parts:
        raise SystemExit(f"Cannot locate {recorded} inside {src_dir}")
    local = src_dir.joinpath(*parts[parts.index("work"):])
    if not local.exists():
        raise SystemExit(f"{local} does not exist: download the model's work/ folder first")
    return local


def source_set(src_dir: Path, set_name: str, work_dir: Path) -> Path:
    """The images an evaluation set of the source model was measured on, as a
    list of local dataset images. Its camera_view/<set>/images.txt names them
    (one PNG per source image, same stem); every one must exist locally."""
    listing = src_dir / "work" / "camera_view" / set_name / "images.txt"
    if not listing.exists():
        raise SystemExit(f"{listing} is missing: cannot recover the source's '{set_name}' set")
    stems = [Path(line.strip().replace("\\", "/")).stem
             for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = {p.stem: p for p in cm.LOCAL_IMAGES.iterdir()}
    missing = [s for s in stems if s not in pool]
    if missing:
        raise SystemExit(f"{len(missing)} images of the source's '{set_name}' set are not in "
                         f"{cm.LOCAL_IMAGES} (e.g. {missing[0]})")
    dest = work_dir / f"source_{set_name}.txt"
    dest.write_text("\n".join(pool[s].resolve().as_posix() for s in stems) + "\n",
                    encoding="utf-8")
    return dest


def parse_args(argv=None):
    """The CLI."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Source model folder name, e.g. "
                   "NA_PTF_final_640px_PTQ_KD")
    p.add_argument("--calib-algo", required=True, choices=cm.ESPDL_CALIB_ALGORITHMS,
                   help="esp-ppq activation calibration (percentile is the 99.99th)")
    p.add_argument("--suffix", default=None,
                   help="Appended to the model name for the new folder (default: the algorithm)")
    p.add_argument("--dir", type=Path, default=cm.OUTPUT_DIR, help="Compressed models root")
    p.add_argument("--device", default="cpu", help="'cpu' or a CUDA device such as 0")
    p.add_argument("--workers", type=int, default=0, help="Dataloader workers of val()")
    p.add_argument("--no-camera-eval", action="store_true",
                   help="Skip the camera-view evaluation of the new .espdl")
    p.add_argument("--force", action="store_true", help="Overwrite an existing output folder")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Re-quantize one model; returns the exit code."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    matches = [d for d in store.model_dirs(args.dir) if d.name == args.model]
    if not matches:
        raise SystemExit(f"No model folder named {args.model} under {args.dir}")
    src_dir = matches[0]
    report_src = json.loads((src_dir / "report.json").read_text(encoding="utf-8"))
    comp_src = json.loads((src_dir / store.COMPRESSION).read_text(encoding="utf-8"))

    codes = (report_src.get("recipe") or "").split("_")
    if "QAT" in codes or "PTQ" not in codes:
        raise SystemExit(f"{args.model}: only post-training quantized models qualify (recipe "
                         f"{report_src.get('recipe')}); a QAT recipe trains from the "
                         "calibrated graph, so compress it again with --espdl-calib")
    if report_src.get("fold") is not None or "eval_sets" not in report_src:
        raise SystemExit(f"{args.model}: only final models are supported")
    quant_src = cm.recorded_settings(comp_src).get("quantization") or {}
    calib_src = quant_src.get("activation_calibration")
    if calib_src == args.calib_algo:
        raise SystemExit(f"{args.model} is already calibrated with {args.calib_algo}")
    precision = "mixed" if quant_src.get("precision") == "mixed INT8/INT16" else "int8"

    name = f"{args.model}_{args.suffix or args.calib_algo}"
    out_dir = src_dir.parent / name
    if out_dir.exists() and not args.force:
        raise SystemExit(f"{out_dir} already exists (--force overwrites it)")
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    imgsz = int(report_src["imgsz"])
    weights = local_path(report_src["compressed_weights"], src_dir)
    src_espdl = src_dir / "model_int8.espdl"
    logger.info("Source %s (.espdl %s, %s calibration), float weights %s", args.model,
                sha256(src_espdl)[:12] if src_espdl.exists() else "missing", calib_src, weights)

    # The same sets and calibration images compress_model.py used: rebuilt with
    # its own load_final(), checked against the IDs the source report recorded.
    eval_src = report_src["eval_sets"]
    fold = cm.load_final(report_src["folder_id"], eval_src["holdout_groups"],
                         eval_src["holdout_per_source"])
    eval_lists = {}
    for set_name, info in eval_src.items():
        if not isinstance(info, dict):
            continue
        got = fold.eval_info.get(set_name, {}).get("id")
        if got == info["id"]:
            eval_lists[set_name] = fold.eval_lists[set_name]
        else:
            eval_lists[set_name] = source_set(src_dir, set_name, work_dir)
            logger.warning("Set '%s' rebuilds here as %s, the source used %s: measured on the "
                           "source's own %s images instead", set_name, got, info["id"],
                           info["n_images"])
    n_calib = None if report_src.get("calib_all") else int(report_src["calib_images"])
    calib = cm.calibration_images(fold, n_calib)
    logger.info("Calibration: %d training images, activations by '%s'", len(calib), args.calib_algo)

    t0 = time.perf_counter()
    produced = out_dir / "model_int8.espdl"
    graph, kind, info = cm.export_espdl(weights, produced, calib, imgsz, args.device, precision,
                                        calib_algorithm=args.calib_algo)
    info["lut_ops"] = cm.finish_espdl(graph, produced, cm.calibration_images(fold, 1)[0],
                                      imgsz, args.device)
    corr = cm.verify_espdl(graph, kind, weights, cm.calibration_images(fold, 16), imgsz,
                           args.device)

    # ---- report: the source's, with the .espdl measured again ---------------
    created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    commit = cm._git_commit()
    origin = {"model": args.model, "espdl_sha256": sha256(src_espdl) if src_espdl.exists() else None,
              "source_calibration": calib_src, "calib_algorithm": args.calib_algo,
              "reason": f"the same float weights re-exported with {args.calib_algo} activation "
                        f"calibration instead of {calib_src} (compress_model.ESPDL_DEFAULT_CALIB)",
              "script": "requantize_espdl.py " + " ".join(sys.argv[1:] if argv is None else argv)}
    comp = copy.deepcopy(comp_src)
    comp.update(name=name, created_at=created, commit=commit, command=origin["script"])
    comp["settings"] = cm.recorded_settings(comp_src)
    comp["settings"]["quantization"]["activation_calibration"] = args.calib_algo
    comp["requantized_from"] = origin
    (out_dir / store.COMPRESSION).write_text(json.dumps(comp, indent=2), encoding="utf-8")

    report = copy.deepcopy(report_src)
    report["compression"] = comp
    report["requantized_from"] = origin
    # The float weights live in the SOURCE folder's work/, which this folder
    # does not copy: point at them, so deployment_metrics.py --float finds them.
    report["compressed_weights"] = str(weights)
    report["espdl"] = info
    report["espdl_corr"] = corr
    size = produced.stat().st_size if produced.exists() else None
    report["deployment"] = {"espdl_bytes": size, "flash_for_model": cm.FLASH_FOR_MODEL,
                            "fits_flash": size is not None and size <= cm.FLASH_FOR_MODEL}
    deployable = produced if report["deployment"]["fits_flash"] else None
    report["deployable"] = str(deployable) if deployable else None
    report["missing"] = [] if deployable else ["the .espdl was not written or does not fit"]
    for stage in ("espdl", "espdl_camera"):
        report["stages"].pop(stage, None)
    cost = report_src["stages"].get("espdl", {}).get("cost") or report_src.get("compressed_cost")

    def measure(yamls: dict) -> dict:
        """The .espdl's metrics on each set: {"metrics": primary, "metrics_by_set": all}."""
        by_set = {k: cm.evaluate_espdl(graph, kind, weights, y, imgsz, args.device, args.workers)
                  for k, y in yamls.items()}
        return {"cost": cost, "metrics": by_set[report["metrics_on"]], "metrics_by_set": by_set}

    eval_yamls = {k: cm.write_data_yaml(work_dir / f"{fold.name}_{k}.yaml", fold.train_list, lst)
                  for k, lst in eval_lists.items()}
    logger.info("Measuring the new .espdl (esp-ppq simulation) with Ultralytics val()...")
    report["stages"]["espdl"] = measure(eval_yamls)
    if not args.no_camera_eval:
        logger.info("Measuring on the camera's view (QVGA JPEG + ESP-DL letterbox)...")
        cams = {}
        for k, lst in eval_lists.items():
            cam = cm.camera_view_set(lst, imgsz, work_dir / "camera_view" / k)
            cams[k] = cm.write_data_yaml(work_dir / f"{fold.name}_{k}_camera.yaml", cam, cam)
        report["stages"]["espdl_camera"] = measure(cams)

    ref = "pruned" if "P" in codes else "distilled" if "KD" in codes else "original"
    report["quantization_quality"] = cm.quantization_quality(report, ref)
    report["final"] = {"stage": "espdl", "artifact": str(produced),
                       "metrics": report["stages"]["espdl"]["metrics"]}
    report["seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print()
    print(f"{name}: {args.model} re-quantized with '{args.calib_algo}' activation calibration "
          f"(was {calib_src})")
    print(f"  correlation with float, worst map: {report_src.get('espdl_corr')} -> {corr:.4f}")
    for stage in ("espdl", "espdl_camera"):
        new = report["stages"].get(stage, {}).get("metrics")
        old = report_src["stages"].get(stage, {}).get("metrics")
        if new:
            print(f"  {stage:<13} mAP50 {old and old.get('mAP50')} -> {new['mAP50']}   "
                  f"mAP50-95 {old and old.get('mAP50-95')} -> {new['mAP50-95']}")
    print(f"  .espdl {size:,} B, {'fits' if deployable else 'DOES NOT FIT'} the flash")
    print(f"Artifacts in {out_dir}; the source {src_dir.name} is untouched.")
    return 0 if deployable else 1


if __name__ == "__main__":
    sys.exit(main())

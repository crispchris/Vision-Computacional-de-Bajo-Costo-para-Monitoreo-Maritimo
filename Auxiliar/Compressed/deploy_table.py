#!/usr/bin/env python3
"""
Build the LaTeX deployment table of the compressed models: size, mAP before and
after quantization, memory and latency on the ESP32-S3.

Usage examples
--------------
# Every compressed model with a report.json, printed to the terminal
python Auxiliar/Compressed/deploy_table.py

# Chosen models (names or quoted patterns), with row labels, written to a .tex file
python Auxiliar/Compressed/deploy_table.py --models A_PTF_final_640px_PTQ NA_PTF_final_640px_PTQ \
    --labels "Con aumento" "Sin aumento" --output tabla_despliegue.tex

# mAP on the camera's view of the test set, latency of the inference alone
python Auxiliar/Compressed/deploy_table.py --models "A_PTF_final_*" --set test --camera --latency run

# Another models root, other decimals, caption and LaTeX label
python Auxiliar/Compressed/deploy_table.py --dir Compressed_models --decimals 2 \
    --latency-decimals 1 --caption "Modelos desplegados" --label tab:despliegue_640

Notes
-----
One row per compressed model under Compressed_models/<base>/<model>/, with:

  * .espdl (KB): the file flashed to the board (report.json "deployment", or
    bench.json "artifact_bytes", or the file itself).
  * mAP50 and mAP50-95 before and after: the float weights the .espdl was
    quantized from against the .espdl simulated by esp-ppq, on the same images
    (report.json "quantization_quality"; --set picks the evaluation set,
    --camera its camera-view version).
  * Internal RAM and PSRAM (KB): what ESP-DL reports for the loaded model
    (bench.json "mem_internal", "mem_psram").
  * Latency on the ESP32-S3, median and 95th percentile (ms), of the whole
    frame (decode + preprocess + run + postprocess) or, with --latency run,
    of the inference alone (bench.json, written by deploy_to_arduino.py
    --upload --bench N).

A value that was not measured is written "--" and named in a warning: the
mAP needs compress_model.py without --no-eval, the memory and latency a
benchmark on the board. Decimals use a comma, as latex_table.py. The table
needs \\usepackage{booktabs} and, for [H], \\usepackage{float}.
"""

import argparse
import fnmatch
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "Models"))  # latex_table
import compressed_store as store  # noqa: E402
from compress_model import OUTPUT_DIR, quantization_quality  # noqa: E402
from latex_table import MISSING, escape, fmt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stderr)])
logger = logging.getLogger(__name__)

DEFAULT_CAPTION = ("Modelos comprimidos desplegados en el ESP32-S3: tamaño, exactitud antes y "
                   "después de cuantizar, memoria y latencia")
DEFAULT_LABEL = "tab:despliegue"


def parse_args(argv=None):
    """Parse the command line (models, evaluation set, latency, LaTeX options)."""
    p = argparse.ArgumentParser(description="LaTeX deployment table of the compressed models")
    p.add_argument("--models", nargs="+", default=None, metavar="PATTERN",
                   help="Model folder names or shell patterns (A_PTF_final_*_PTQ); "
                        "default: every compressed model, sorted by base and name")
    p.add_argument("--labels", nargs="+", help="Row labels, one per model, in order")
    p.add_argument("--dir", type=Path, default=OUTPUT_DIR, help="Compressed models root")
    p.add_argument("--set", default=None,
                   help="Evaluation set of the mAP columns (holdout, test, ...); default: "
                        "the one each report is measured on (metrics_on)")
    p.add_argument("--camera", action="store_true",
                   help="mAP on the camera's view of that set (QVGA JPEG + ESP-DL letterbox)")
    p.add_argument("--latency", choices=("pipeline", "run"), default="pipeline",
                   help="pipeline: the whole frame (default); run: Model::run() only")
    p.add_argument("--decimals", type=int, default=3, help="Decimals of the mAP")
    p.add_argument("--latency-decimals", type=int, default=0)
    p.add_argument("--caption", default=DEFAULT_CAPTION)
    p.add_argument("--label", default=DEFAULT_LABEL)
    p.add_argument("--output", type=Path, help="Also write the table to this .tex file")
    return p.parse_args(argv)


def read_json(path: Path) -> dict | None:
    """The parsed JSON file, or None if it is missing or invalid."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def select(root: Path, patterns: list[str] | None) -> list[Path]:
    """The model folders, in the order the patterns name them (without patterns:
    every one, sorted by base and name)."""
    folders = [d for d in store.model_dirs(root) if (d / "report.json").exists()]
    if not patterns:
        return sorted(folders, key=lambda d: (store.model_base(d), d.name))
    chosen = []
    for pattern in patterns:
        hits = sorted(d for d in folders if fnmatch.fnmatch(d.name, pattern) and d not in chosen)
        if not hits:
            logger.warning(f"No compressed model matches {pattern!r} in {root}")
        chosen += hits
    return chosen


def quality_of(report: dict) -> dict | None:
    """report.json's quantization_quality, or computed from its stages for a
    report written before it existed."""
    if report.get("quantization_quality"):
        return report["quantization_quality"]
    codes = (report.get("recipe") or "").split("_")
    ref = "pruned" if "P" in codes else "distilled" if "KD" in codes else "original"
    try:
        return quantization_quality(report, ref)
    except (KeyError, TypeError):
        return None


def row_for(folder: Path, args) -> dict:
    """The table values of one model folder, warning about what is missing."""
    report = read_json(folder / "report.json") or {}
    bench = read_json(folder / "bench.json") or {}
    name = folder.name

    size = ((report.get("deployment") or {}).get("espdl_bytes")
            or bench.get("artifact_bytes"))
    if size is None and (folder / "model_int8.espdl").exists():
        size = (folder / "model_int8.espdl").stat().st_size

    quality = quality_of(report) or {}
    eval_set = args.set or report.get("metrics_on")
    sets = quality.get("camera" if args.camera else "sets") or {}
    q = sets.get(eval_set)
    if q is None:
        logger.warning(f"{name}: no mAP before/after on the "
                       f"{'camera view of the ' if args.camera else ''}{eval_set} set "
                       "(compress it without --no-eval)")
    lat = bench.get(args.latency) or {}
    if not bench:
        logger.warning(f"{name}: no bench.json (deploy_to_arduino.py --upload --bench N)")
    elif "mem_internal" not in bench:
        logger.warning(f"{name}: its bench.json has no memory (benchmark from before "
                       "2026-11-20: run it again)")
    return {
        "name": name,
        "kb": None if size is None else size / 1024,
        "map50": (q or {}).get("mAP50", {}),
        "map95": (q or {}).get("mAP50-95", {}),
        "ram_kb": None if bench.get("mem_internal") is None else bench["mem_internal"] / 1024,
        "psram_kb": None if bench.get("mem_psram") is None else bench["mem_psram"] / 1024,
        "p50": lat.get("p50"), "p95": lat.get("p95"),
    }


def build_table(rows: list[dict], labels: list[str], args) -> str:
    """The LaTeX table, one row per model."""
    what = "fotograma completo" if args.latency == "pipeline" else "inferencia"
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        rf"\caption{{{args.caption}}}",
        rf"\label{{{args.label}}}",
        r"\begin{tabular}{lccccccccc}",
        r"    \toprule",
        r"    \textbf{Modelo} & \textbf{.espdl} & \multicolumn{2}{c}{\textbf{mAP50}} & "
        r"\multicolumn{2}{c}{\textbf{mAP50-95}} & \textbf{RAM int.} & \textbf{PSRAM} & "
        rf"\multicolumn{{2}}{{c}}{{\textbf{{Latencia, {what} (ms)}}}} \\",
        r"    \cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){9-10}",
        r"    & \textbf{(KB)} & \textbf{Antes} & \textbf{Después} & \textbf{Antes} & "
        r"\textbf{Después} & \textbf{(KB)} & \textbf{(KB)} & \textbf{Mediana} & \textbf{p95} \\",
        r"    \midrule",
    ]
    for row, label in zip(rows, labels):
        cells = [label, fmt(row["kb"], 0),
                 fmt(row["map50"].get("float"), args.decimals),
                 fmt(row["map50"].get("espdl"), args.decimals),
                 fmt(row["map95"].get("float"), args.decimals),
                 fmt(row["map95"].get("espdl"), args.decimals),
                 fmt(row["ram_kb"], 0), fmt(row["psram_kb"], 0),
                 fmt(row["p50"], args.latency_decimals), fmt(row["p95"], args.latency_decimals)]
        lines.append("    " + " & ".join(cells) + r" \\")
    lines += [r"    \bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    """Select the models, build the table, print it and optionally write it."""
    args = parse_args(argv)
    folders = select(args.dir, args.models)
    if not folders:
        raise SystemExit(f"No compressed models with a report.json in {args.dir}")
    if args.labels and len(args.labels) != len(folders):
        raise SystemExit(f"--labels gives {len(args.labels)} labels for {len(folders)} models: "
                         + ", ".join(d.name for d in folders))
    rows = [row_for(d, args) for d in folders]
    labels = args.labels or [escape(r["name"]) for r in rows]
    table = build_table(rows, labels, args)
    sys.stdout.reconfigure(encoding="utf-8")
    print(table, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table, encoding="utf-8")
        logger.info(f"Table written to {args.output}")
    if any(row[k] is None or row[k] == {} for row in rows
           for k in ("kb", "map50", "ram_kb", "p50")):
        logger.warning(f"Some cells are '{MISSING}': see the warnings above")
    return 0


if __name__ == "__main__":
    sys.exit(main())

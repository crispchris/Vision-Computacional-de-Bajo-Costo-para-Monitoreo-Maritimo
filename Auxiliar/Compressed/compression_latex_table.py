#!/usr/bin/env python3
"""
LaTeX tables of the compressed final models, measured on the board, in two
modes (--mode). Each is a table of its own, on its own holdout: their values
do not compare with each other.

  * main (default): the compression results. A_PTF_final and NA_PTF_final at
    640 and 192 px with every recipe: size, mAP before quantizing and on the
    board, memory and latency. The Pareto figure of these same rows is drawn
    by compression_results.ipynb, next to this script (it reads them with
    collect_main).
  * training-size: the training resolution. The finals trained at 640 px
    (A_PTF_final, NA_PTF_final) against the ones trained at 192 px
    (A_192_PTF_final, NA_192_PTF_final), all compressed and run at 192 px,
    with the paired difference on the board. On a holdout that none of the
    four finals nor any fold of their groups saw.

Usage examples
--------------
# main: A_PTF_final and NA_PTF_final at 640 and 192 px (16 models),
# table to Auxiliar/Compressed/tabla_compresion.tex
python Auxiliar/Compressed/compression_latex_table.py

# main: only one base model and one resolution, table written elsewhere
python Auxiliar/Compressed/compression_latex_table.py --bases A_PTF_final --imgsz 640 --output tabla_A_PTF.tex

# main: with the 95% intervals next to the board mAP50, latency in seconds
python Auxiliar/Compressed/compression_latex_table.py --ci --seconds

# training-size: both conditions, the holdout every model was measured on,
# table to Auxiliar/Compressed/tabla_resolucion_entrenamiento.tex
python Auxiliar/Compressed/compression_latex_table.py --mode training-size

# training-size: one condition only, an explicit holdout, written elsewhere
python Auxiliar/Compressed/compression_latex_table.py --mode training-size \
    --pairs A_PTF_final:A_192_PTF_final --holdout 6248a03f8cd3 --output tabla_A.tex

Notes
-----
Both modes read, per model folder Compressed_models/<base>/<base>_<px>px_<recipe>/:

  * on_device/<holdout>_q<Q>_n<N>_summary.json (deployment_metrics.py
    --on-device): the mAP on the board over the holdout's JPEGs (the camera's
    view of the images, as the board receives them), and "float", the network
    the .espdl was quantized from (the original, the pruned or the distilled
    one) on the same JPEGs at the same size, on the PC ("Antes"). Reported
    accuracy of an .espdl comes from the board
    only (no PC simulation). Every row must share one image set, or the
    script stops: their mAP would not compare. A summary whose .espdl
    SHA-256 is not the folder's current model_int8.espdl is stale and stops
    the script too.
  * main only, bench.json (deploy_to_arduino.py / deployment_metrics.py on
    the board): .espdl size, internal RAM, PSRAM and the whole-frame latency
    over camera frames (median, p95). A recipe without its own bench.json
    borrows the one of a model with the same architecture (same parameters,
    MMAC and input size: A_PTF_final and NA_PTF_final only differ in the
    weights' values); the script warns so the thesis text can say it.

main: the holdout is the one in each model's report.json (--holdout
overrides it). The board mAP50 is printed alone; --ci adds its bootstrap 95%
interval from the summary in brackets (the default until 2026-11-25). The
original's row is the uncompressed
final model with the SAME value as the table of final models
(final_table.py): its row on the board's holdout in the Holdout sheet of
Excel/Original/model_metrics.xlsx (compare_models.py --final; --model-metrics
picks another workbook), checked against the local best.pt's SHA. It appears
only in the block at the model's training resolution (640 px), the only one
that table has. That value follows the training's validation protocol
(Ultralytics' val() defaults: one-to-many head with NMS, rectangular batches,
dataset images), while the "Antes" columns follow the board's (one-to-one
head without NMS, square letterbox, camera view). Since
2026-11-25: before, the row was report.json's stage "original", the board's
protocol on the dataset images, which on 0a76 differs from the final table
by -0.012 (A_PTF_final) and +0.030 (NA_PTF_final) mAP50.

training-size: the original's row is the PTQ summary's "float" (camera view):
those reports were not evaluated on this mode's holdout.

training-size: the holdout is the one every selected model has a summary on
(--holdout picks one when several are shared). The difference trained at 192
minus trained at 640 on the board is the summaries' difference, as the
workbook's OnDevicePairs, set in bold when its paired 95% interval excludes 0:
deployment_metrics' bootstrap of whole groups within each source (1000 draws,
seed 0), the same draws for both models. The interval itself is not printed
since 2026-11-25.

Neither table has notes under it since 2026-11-25: the thesis text that
introduces each one explains its columns (what "Antes" is per recipe, the
original's protocol, the bold); the script prints the holdout's size and the
bootstrap groups for that text. Measure first, all models in one call so they
share the holdout (PowerShell):

    $env:YOLO_AUTOINSTALL='false'
    python Auxiliar/Compressed/deployment_metrics.py --models "A_PTF_final_192px_PTQ*" \
        "NA_PTF_final_192px_PTQ*" "A_192_PTF_final_*" "NA_192_PTF_final_*" \
        --holdout-groups A_PTF NA_PTF A_192_PTF NA_192_PTF --on-device --float \
        --reuse-images --restore

Its rows go to Excel/Compressed/on_device_metrics.xlsx next to the other holdouts' (one
row per model and holdout: nothing measured on another holdout is replaced).

Numbers use a decimal comma and a dot between thousands (15.116; 0,552). The
tables need \\usepackage{booktabs}, {multirow} (the model names and the
resolutions span their rows, centred), {graphicx} (\\resizebox) and, for [H],
{float}.

The Pareto figure (latency vs board mAP50) moved on 2026-12-08 to
compression_results.ipynb, so it is saved and shown like the other figure
notebooks; --no-figure went with it.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Trainings"))
import model_store as ms  # noqa: E402
from project_paths import EXCEL_ORIGINAL_DIR, TRAINED_MODELS_DIR  # noqa: E402

#: The workbook of compare_models.py; its Holdout sheet feeds final_table.py.
MODEL_METRICS = EXCEL_ORIGINAL_DIR / "model_metrics.xlsx"
COMPRESSED = ROOT / "Compressed_models"
FOLDS_CACHE = HERE / ".cache" / "folds"
#: P = pruning (since 2026-11-25, as the folder codes; the thesis text says so).
RECIPES = [("PTQ", {"es": "PTQ", "en": "PTQ"}),
           ("PTQ_P", {"es": "P + PTQ", "en": "P + PTQ"}),
           ("PTQ_KD", {"es": "KD + PTQ", "en": "KD + PTQ"}),
           ("PTQ_P_KD", {"es": "P + KD + PTQ", "en": "P + KD + PTQ"})]
ORIGINAL = {"es": "Original (FP32)", "en": "Original (FP32)"}
MISSING = "--"
#: How the thesis names each final model (Table 7.5): by its training
#: condition, not by its run ID.
DISPLAY = {"A_PTF_final": {"es": "Con aumento de datos", "en": "With data augmentation"},
           "NA_PTF_final": {"es": "Sin aumento de datos", "en": "Without data augmentation"}}
#: The input size the training-size mode compares at.
TRAIN_SIZE_PX = 192
DEFAULT_OUTPUT = {"main": HERE / "tabla_compresion.tex",
                  "training-size": HERE / "tabla_resolucion_entrenamiento.tex"}


def display(base: str, lang: str) -> str:
    """The thesis name of a base model in `lang`, or the base itself."""
    return DISPLAY.get(base, {}).get(lang, base)


def parse_args(argv=None):
    """Parse the command line (mode, models, holdout, output .tex)."""
    p = argparse.ArgumentParser(description="LaTeX tables of the compressed models (board)")
    p.add_argument("--mode", choices=("main", "training-size"), default="main",
                   help="main: compression results at every resolution (default); "
                        "training-size: trained at 640 vs trained at 192 px")
    p.add_argument("--holdout", default=None,
                   help="Holdout ID of the board summaries (main: default each report's "
                        "holdout; training-size: default the one every model shares)")
    p.add_argument("--output", type=Path, default=None,
                   help="The .tex file (default: tabla_compresion.tex for main, "
                        "tabla_resolucion_entrenamiento.tex for training-size, next to "
                        "this script)")
    main = p.add_argument_group("main mode")
    main.add_argument("--bases", nargs="+", default=["A_PTF_final", "NA_PTF_final"])
    main.add_argument("--imgsz", nargs="+", type=int, default=[640, 192],
                      help="Resolutions, in the order of the table (default: 640 192)")
    main.add_argument("--ci", action="store_true",
                      help="Add the 95%% interval to the board mAP50 cells (left out by "
                           "default since 2026-11-25)")
    main.add_argument("--seconds", action="store_true",
                      help="Latency in seconds (2 decimals) instead of milliseconds")
    main.add_argument("--model-metrics", type=Path, default=MODEL_METRICS,
                      help="compare_models.py's workbook, read for the original's row "
                           f"(default: {MODEL_METRICS.relative_to(ROOT)})")
    ts = p.add_argument_group("training-size mode")
    ts.add_argument("--pairs", nargs="+", metavar="BASE640:BASE192",
                    default=["A_PTF_final:A_192_PTF_final", "NA_PTF_final:NA_192_PTF_final"],
                    help="Bases trained at 640 and at 192 px, one condition per pair")
    args = p.parse_args(argv)
    args.output = args.output or DEFAULT_OUTPUT[args.mode]
    return args


# ---------------------------------------------------------------------------
# Shared: reading the measurements, formatting
# ---------------------------------------------------------------------------

def read_json(path: Path) -> dict | None:
    """The parsed JSON file, or None if it is missing or invalid."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def fmt(v, d=3) -> str:
    """A number with `d` decimals, a decimal comma and a dot between thousands
    (15.116; 4.177; 0,552), or '--' for None."""
    if v is None:
        return MISSING
    # Python's ',' grouping, then swap the marks: 15,116.5 -> 15.116,5
    return f"{v:,.{d}f}".replace(",", "@").replace(".", ",").replace("@", ".")


def sha256(path: Path) -> str:
    """The file's SHA-256 (hex)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_folder(base: str, px: int, code: str) -> Path:
    """Compressed_models/<base>/<base>_<px>px_<code>."""
    return COMPRESSED / base / f"{base}_{px}px_{code}"


def board_summary(folder: Path, holdout: str) -> dict | None:
    """The folder's on-device summary on `holdout`; stops if there are several
    (other JPEG quality or image count) or if it measured another .espdl."""
    found = sorted((folder / "on_device").glob(f"{holdout}_q*_summary.json"))
    if len(found) > 1:
        raise SystemExit(f"{folder.name}: several summaries on {holdout} "
                         f"({', '.join(f.name for f in found)}): pass a single one")
    if not found:
        return None
    summary = read_json(found[0])
    espdl = folder / "model_int8.espdl"
    if espdl.exists() and summary.get("espdl_sha256") not in (None, sha256(espdl)):
        raise SystemExit(f"{folder.name}: {found[0].name} measured another .espdl than "
                         f"the folder's current one: run deployment_metrics.py --on-device again")
    return summary


def write_table(tex: str, output: Path) -> None:
    """Print the table and write it to `output`."""
    sys.stdout.reconfigure(encoding="utf-8")
    print(tex)
    output.write_text(tex, encoding="utf-8")
    print(f"Table: {output}")


# ---------------------------------------------------------------------------
# main mode: compression results
# ---------------------------------------------------------------------------

def collect_main(args) -> list[dict]:
    """One row per base, resolution and recipe found; stops if they were
    measured on different holdouts or image sets."""
    rows, benches = [], {}
    for base in args.bases:
        for px in args.imgsz:
            for code, label in RECIPES:
                folder = model_folder(base, px, code)
                report = read_json(folder / "report.json")
                if not report:
                    print(f"[WARN] no {folder.name}", file=sys.stderr)
                    continue
                holdout = args.holdout or (report.get("eval_sets") or {}).get(
                    "holdout", {}).get("id")
                summary = board_summary(folder, holdout)
                if summary is None:
                    print(f"[WARN] {folder.name}: not measured on the board on {holdout} "
                          f"(deployment_metrics.py --on-device)", file=sys.stderr)
                cost = report.get("compressed_cost") or {}
                arch = (cost.get("params"), round(cost.get("mmac") or 0, 1), px)
                bench = read_json(folder / "bench.json")
                if bench:
                    benches[arch] = bench
                size = (bench or {}).get("artifact_bytes") or (
                    report.get("deployment") or {}).get("espdl_bytes")
                rows.append({"base": base, "px": px, "code": code, "label": label,
                             "report": report, "summary": summary or {}, "arch": arch,
                             "bench": bench,
                             "kb": None if size is None else size / 1024,
                             "set": None if summary is None else
                             (summary["holdout"], summary["images"], summary["jpeg_quality"])})
    for r in rows:               # same architecture, same latency and memory
        if r["bench"] is None and r["arch"] in benches:
            r["bench"], r["borrowed"] = benches[r["arch"]], True
    sets = {r["set"] for r in rows if r["set"]}
    if len(sets) > 1:
        raise SystemExit(f"The models were measured on different image sets {sets}: "
                         "not comparable")
    return rows


def original_metrics(base: str, holdout: str | None, excel: Path) -> dict:
    """The uncompressed final model's mAP on `holdout` exactly as the table of
    final models reports it (final_table.py): its row in the Holdout sheet of
    compare_models.py's workbook. That is the training's validation protocol
    (Ultralytics' val() defaults: one-to-many head with NMS, rectangular
    batches) on the dataset images, not the one-to-one head, square letterbox
    and camera view the compressed models go through, so
    the two protocols do not give the same mAP50.

    Empty, with a warning, when the row is missing or was measured on other
    weights than the local best.pt (when there is one)."""
    def skip(why: str) -> dict:
        print(f"[WARN] {base}: {why}: original row left empty", file=sys.stderr)
        return {}

    if not holdout:
        return skip("no holdout")
    if not excel.exists():
        return skip(f"no {excel}")
    from openpyxl import load_workbook
    wb = load_workbook(excel, read_only=True, data_only=True)
    try:
        if "Holdout" not in wb.sheetnames:
            return skip(f"{excel.name} has no Holdout sheet")
        rows = list(wb["Holdout"].iter_rows(values_only=True))
    finally:
        wb.close()
    col = {h: i for i, h in enumerate(rows[0])}
    found = [r for r in rows[1:]
             if r[col["Model ID"]] == base and str(r[col["Holdout"]]) == holdout]
    if len(found) != 1:
        return skip(f"{len(found)} rows on {holdout} in {excel.name} (run compare_models.py "
                    f"--final {base} on that holdout)")
    row = found[0]
    weights = ms.run_dir(base, TRAINED_MODELS_DIR) / "full_train" / "weights" / "best.pt"
    if weights.exists() and sha256(weights)[:16] != row[col["Weights SHA"]]:
        return skip(f"{excel.name} measured other weights than {weights}")
    return {"mAP50": row[col["mAP50"]], "mAP50-95": row[col["mAP50-95"]]}


def ci_cell(value, interval, show: bool) -> str:
    """'0,552 [0,482; 0,638]', or the value alone."""
    if not show or value is None or not interval:
        return fmt(value)
    return f"{fmt(value)} [{fmt(interval[0])}; {fmt(interval[1])}]"


def table_main(rows: list[dict], args) -> str:
    """The compression table (in Spanish): per base and resolution, the
    original's row plus one row per recipe."""
    unit, dec, scale = ("s", 2, 1000) if args.seconds else ("ms", 0, 1)
    show_ci = args.ci
    sets = {r["set"] for r in rows if r["set"]}
    n_images = next(iter(sets))[1] if sets else None
    px_text = " y ".join(f"{px}" for px in args.imgsz)
    out = [r"\begin{table}[H]", r"\centering", r"\small",
           rf"\caption{{Modelos comprimidos a {px_text}~px medidos en el ESP32-S3, con su tamaño, "
           r"exactitud antes de cuantizar y en la placa, memoria y latencia por fotograma}",
           r"\label{tab:compresion}",
           r"\resizebox{\textwidth}{!}{%",
           # Every column centred; Modelo and Técnica span both header rows,
           # vertically centred (the others have a line in each row).
           r"\begin{tabular}{cccccccccccc}", r"    \toprule",
           r"    \multirow{2}{*}{\textbf{Modelo}} & \textbf{Entrada} & "
           r"\multirow{2}{*}{\textbf{Técnica}} & \textbf{.espdl} & "
           r"\multicolumn{2}{c}{\textbf{mAP50}} & \multicolumn{2}{c}{\textbf{mAP50-95}} & "
           rf"\textbf{{SRAM int.}} & \textbf{{PSRAM}} & \multicolumn{{2}}{{c}}{{\textbf{{Latencia ({unit})}}}} \\",
           r"    \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(lr){11-12}",
           r"    & \textbf{(px)} & & \textbf{(KB)} & \textbf{Antes} & "
           + (r"\textbf{Placa [IC 95\%]}" if show_ci else r"\textbf{Placa}")
           + r" & \textbf{Antes} & \textbf{Placa} & \textbf{(KB)} & \textbf{(KB)} & "
           r"\textbf{Mediana} & \textbf{p95} \\",
           r"    \midrule"]
    bases = list(dict.fromkeys(r["base"] for r in rows))
    for i, base in enumerate(bases):
        name = display(base, "es")
        sizes = [px for px in args.imgsz if any(r["base"] == base and r["px"] == px for r in rows)]
        groups_px = {px: [r for r in rows if r["base"] == base and r["px"] == px] for px in sizes}
        # The original's row goes only in the block at the resolution the model
        # was trained at (its report has no "trained" stage there): it is the
        # value of the table of final models, which has no other resolution.
        with_orig = {px for px, g in groups_px.items()
                     if any(r["code"] == "PTQ" and "trained" not in
                            (r["report"].get("stages") or {}) for r in g)}
        # The base's name spans all its rows, vertically centred.
        n_rows = len(with_orig) + sum(len(g) for g in groups_px.values())
        for j, px in enumerate(sizes):
            group = groups_px[px]
            first = rf"\multirow{{{n_rows}}}{{*}}{{{name}}}" if j == 0 else ""
            # The resolution spans its block's rows (original + recipes),
            # centred in both directions (multirow + the column's 'c').
            span = rf"\multirow{{{(px in with_orig) + len(group)}}}{{*}}{{{px}}}"
            lead = f"    {first} & {span} & "
            if px in with_orig:
                ptq = next(r for r in group if r["code"] == "PTQ")
                holdout = ptq["summary"].get("holdout") or args.holdout or (
                    (ptq["report"].get("eval_sets") or {}).get("holdout") or {}).get("id")
                o = original_metrics(base, holdout, args.model_metrics)
                # The table of final models' value: another protocol (the
                # thesis text says so, the table has no notes).
                out.append(f"{lead}{ORIGINAL['es']} & {MISSING} & "
                           f"{fmt(o.get('mAP50'))} & {MISSING} & {fmt(o.get('mAP50-95'))} & "
                           f"{MISSING} & {MISSING} & {MISSING} & {MISSING} & {MISSING} \\\\")
                lead = "     & & "
            for r in group:
                s, b = r["summary"], r["bench"] or {}
                f, bd = s.get("float") or {}, s.get("board") or {}
                ci = ((s.get("intervals_95") or {}).get("board") or {}).get("mAP50")
                lat = b.get("pipeline") or {}
                ram = None if b.get("mem_internal") is None else b["mem_internal"] / 1024
                ps = None if b.get("mem_psram") is None else b["mem_psram"] / 1024
                p50 = None if lat.get("p50") is None else lat["p50"] / scale
                p95 = None if lat.get("p95") is None else lat["p95"] / scale
                out.append(f"{lead}{r['label']['es']} & {fmt(r['kb'], 0)} & "
                           f"{fmt(f.get('mAP50'))} & {ci_cell(bd.get('mAP50'), ci, show_ci)} & "
                           f"{fmt(f.get('mAP50-95'))} & {fmt(bd.get('mAP50-95'))} & "
                           f"{fmt(ram, 0)} & {fmt(ps, 0)} & "
                           f"{fmt(p50, dec)} & {fmt(p95, dec)} \\\\")
                lead = "     & & "
            if j + 1 < len(sizes):
                out.append(r"    \cmidrule(lr){2-12}")
        if i + 1 < len(bases):
            out.append(r"    \midrule")
    groups = next((r["summary"].get("intervals_95", {}).get("groups") for r in rows
                   if r["summary"]), None)
    # No notes under the table (since 2026-11-25 the thesis text that
    # introduces it explains the columns): what the text needs is printed.
    print(f"For the text: holdout of {n_images if n_images else MISSING} images, "
          f"{groups if groups else MISSING} bootstrap groups")
    borrowed = [f"{r['base']} {r['px']} px {r['code']}" for r in rows if r.get("borrowed")]
    if borrowed:
        print("[WARN] memory/latency borrowed from the model with the same architecture "
              f"(say so in the text): {', '.join(borrowed)}", file=sys.stderr)
    out += [r"    \bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(out) + "\n"


def run_main(args) -> None:
    """The compression table (its Pareto figure: compression_results.ipynb)."""
    rows = collect_main(args)
    if not rows:
        raise SystemExit("No compressed model found")
    write_table(table_main(rows, args), args.output)


# ---------------------------------------------------------------------------
# training-size mode: trained at 640 vs trained at 192 px
# ---------------------------------------------------------------------------

def shared_holdout(pairs, wanted: str | None) -> str:
    """The holdout ID every model has a board summary on."""
    common = None
    for pair in pairs:
        for base in pair:
            for code, _ in RECIPES:
                ids = {f.name.split("_")[0] for f in
                       (model_folder(base, TRAIN_SIZE_PX, code) / "on_device").glob(
                           "*_q*_summary.json")}
                common = ids if common is None else common & ids
    common = common or set()
    if wanted:
        if wanted not in common:
            raise SystemExit(f"Not every model was measured on {wanted} (shared: {common or 'none'})")
        return wanted
    if len(common) != 1:
        raise SystemExit(f"The models share {len(common)} holdouts ({common or 'none'}): "
                         "pass one with --holdout")
    return next(iter(common))


def deployment_metrics():
    """deployment_metrics.py (its bootstrap), imported only when needed: it
    loads Ultralytics."""
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT / "Auxiliar" / "Models"))
    sys.path.insert(0, str(ROOT / "Trainings"))
    import deployment_metrics as dm
    return dm


def collect_training_size(pairs, holdout: str) -> tuple[dict, dict]:
    """({model: summary}, {model: bootstrap (draws, 2)}) of every model."""
    dm = deployment_metrics()
    summaries, records = {}, {}
    for pair in pairs:
        for base in pair:
            for code, _ in RECIPES:
                d = model_folder(base, TRAIN_SIZE_PX, code)
                s = board_summary(d, holdout)
                if s is None:
                    raise SystemExit(f"{d.name}: not measured on the board on {holdout}")
                summaries[d.name] = s
                cache = next((d / "on_device").glob(f"{holdout}_q*_n*.jsonl"))
                lines = cache.read_text(encoding="utf-8").splitlines()[1:]
                records[d.name] = {r["image"]: r for r in map(json.loads, lines)}
    sets = {(s["holdout"], s["images"], s["jpeg_quality"]) for s in summaries.values()}
    if len(sets) > 1:
        raise SystemExit(f"The models were measured on different image sets {sets}")
    n = next(iter(sets))[1]
    listing = FOLDS_CACHE / f"on_device_{holdout}_n{n}.txt"
    if not listing.exists():
        raise SystemExit(f"No image list {listing.name} (deployment_metrics.py writes it)")
    images = listing.read_text(encoding="utf-8").split()
    names = [Path(p).name for p in images]
    draws = dm.resamples(names)
    first = next(iter(records.values()))
    gts = {Path(p).name: dm.labels_of(Path(p), first[Path(p).name]["w"], first[Path(p).name]["h"])
           for p in images}
    boots = {m: dm.boot_maps(dm.matched([recs[x] for x in names], "board", gts, names), draws)
             for m, recs in records.items()}
    return summaries, boots


def diff_cell(d: float, lo: float, hi: float) -> str:
    """'+0,110', in bold when the 95% interval [lo, hi] excludes 0 (the
    interval itself is not printed since 2026-11-25)."""
    cell = ("+" if d >= 0 else "$-$") + fmt(abs(d))
    return rf"\textbf{{{cell}}}" if lo > 0 or hi < 0 else cell


def table_training_size(pairs, summaries: dict, boots: dict) -> str:
    """The training resolution table (in Spanish)."""
    dm = deployment_metrics()
    px = TRAIN_SIZE_PX
    some = next(iter(summaries.values()))
    out = [r"\begin{table}[H]", r"\centering", r"\small",
           rf"\caption{{Modelos comprimidos a {px}~px según la resolución de entrenamiento del "
           rf"modelo base (640 o {px}~px), medidos en el ESP32-S3}}",
           r"\label{tab:resolucion_entrenamiento}",
           r"\resizebox{\textwidth}{!}{%",
           # Every column centred; Modelo and Técnica span the three header
           # rows and the difference's metrics the last two, vertically centred.
           r"\begin{tabular}{cccccccccc}", r"    \toprule",
           r"    \multirow{3}{*}{\textbf{Modelo}} & \multirow{3}{*}{\textbf{Técnica}} & "
           r"\multicolumn{3}{c}{\textbf{Entrenado a 640~px}} & "
           rf"\multicolumn{{3}}{{c}}{{\textbf{{Entrenado a {px}~px}}}} & "
           rf"\multicolumn{{2}}{{c}}{{\textbf{{Diferencia {px} $-$ 640 en la placa}}}} \\",
           r"    \cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-10}",
           r"    & & \textbf{mAP50} & \textbf{mAP50} & \textbf{mAP50-95} & "
           r"\textbf{mAP50} & \textbf{mAP50} & \textbf{mAP50-95} & "
           r"\multirow{2}{*}{\textbf{mAP50}} & \multirow{2}{*}{\textbf{mAP50-95}} \\",
           r"    & & \textbf{Antes} & \textbf{Placa} & \textbf{Placa} & "
           r"\textbf{Antes} & \textbf{Placa} & \textbf{Placa} & & \\",
           r"    \midrule"]
    for i, (b640, b192) in enumerate(pairs):
        name = rf"\multirow{{{1 + len(RECIPES)}}}{{*}}{{{display(b640, 'es')}}}"
        o640 = summaries[model_folder(b640, px, "PTQ").name].get("float") or {}
        o192 = summaries[model_folder(b192, px, "PTQ").name].get("float") or {}
        out.append(f"    {name} & {ORIGINAL['es']} & {fmt(o640.get('mAP50'))} & {MISSING} & "
                   f"{MISSING} & {fmt(o192.get('mAP50'))} & {MISSING} & {MISSING} & "
                   f"{MISSING} & {MISSING} \\\\")
        for code, label in RECIPES:
            m640, m192 = model_folder(b640, px, code).name, model_folder(b192, px, code).name
            s640, s192 = summaries[m640], summaries[m192]
            diff = boots[m192] - boots[m640]
            cells = []
            for k, key in enumerate(("mAP50", "mAP50-95")):
                lo, hi = dm.interval(diff[:, k])
                cells.append(diff_cell(s192["board"][key] - s640["board"][key], lo, hi))
            out.append(f"     & {label['es']} & {fmt((s640.get('float') or {}).get('mAP50'))} & "
                       f"{fmt(s640['board']['mAP50'])} & {fmt(s640['board']['mAP50-95'])} & "
                       f"{fmt((s192.get('float') or {}).get('mAP50'))} & "
                       f"{fmt(s192['board']['mAP50'])} & {fmt(s192['board']['mAP50-95'])} & "
                       f"{cells[0]} & {cells[1]} \\\\")
        if i + 1 < len(pairs):
            out.append(r"    \midrule")
    groups = some["intervals_95"].get("groups")
    # No notes under the table (since 2026-11-25 the thesis text explains
    # it): what the text needs is printed.
    print(f"For the text: holdout {some['holdout']} of {some['images']} images, JPEG q"
          f"{some['jpeg_quality']}, {groups if groups else MISSING} bootstrap groups")
    out += [r"    \bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(out) + "\n"


def run_training_size(args) -> None:
    """Find the shared holdout, build and write the training resolution table."""
    pairs = [tuple(p.split(":")) for p in args.pairs]
    if any(len(p) != 2 for p in pairs):
        raise SystemExit("--pairs takes BASE640:BASE192")
    holdout = shared_holdout(pairs, args.holdout)
    summaries, boots = collect_training_size(pairs, holdout)
    write_table(table_training_size(pairs, summaries, boots), args.output)
    print(f"Holdout: {holdout}")


def main(argv=None) -> int:
    """Run the chosen mode."""
    args = parse_args(argv)
    if args.mode == "main":
        run_main(args)
    else:
        run_training_size(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Build a LaTeX table that sets each final model against the folds of its group,
all measured on the same holdout, printed and optionally written to a .tex file.

Usage examples
--------------
# Two final models with custom row labels, written to a .tex file as well
python Auxiliar/Models/final_table.py --finals A_PTF_final NA_PTF_final --labels "Con augmentación" "Sin augmentación" --output finales.tex

# One final model on a given holdout (when several hold every row)
python Auxiliar/Models/final_table.py --finals A_PTF_final --holdout 65d366efba4c

# Without the seed column, 4 decimals, wider columns, own caption and label
python Auxiliar/Models/final_table.py --finals A_PTF_final NA_PTF_final --no-seed --decimals 4 --tabcolsep 6 --caption "Modelos finales" --label tab:finales

# Records read only from Trained_models/, from another workbook
python Auxiliar/Models/final_table.py --finals NA_PTF_final --no-hub --excel Excel/Original/model_metrics.xlsx

Notes
-----
The values come from the "Holdout" sheet of Excel/Original/model_metrics.xlsx, which
compare_models.py --compare <groups> --final <finals> (or --group <group>
--final <final>) fills: the final models as fold 0 of their run ID and every
fold of their groups, on one holdout that none of them trained or validated
on. Nothing is measured here; when the workbook lacks a row the script stops
and prints the compare_models.py call that writes it.

Per group the table has two rows, told apart by the (centred) Ejecución
column; the caption stays short, so the text around the table explains them:
  - Folds (Ejecución "1--5"): mean and sample std over every fold of every
    run of the group (e.g. 5 runs x 5 folds), the reference compare_models.py
    prints for a final model. The std is the spread of single models, which
    is what a final model (one model) should be compared with.
  - Final (Ejecución = the run whose data it was retrained on): the final
    model's value (one model, so no std) and its seed, read from the local
    Trained_models/<group>/group_config.json, else the final's own
    train_config.json, else the group_config.json on the Hub (not with --no-hub).

The columns are set 4 pt apart (--tabcolsep) so the table fits the text width.

Every row of the table must come from the same holdout: with several holdouts
that hold all of them, pass --holdout. Decimals use a comma. The table needs
\\usepackage{booktabs, multirow} and, for [H], \\usepackage{float}.
"""

import argparse
import logging
import re
import sys
from pathlib import Path

from openpyxl import load_workbook

from cv_stats import mean_sd
from latex_table import MISSING, bold, escape, fmt, group_config
from metrics_excel import HOLDOUT_HEADERS, HOLDOUT_SHEET_NAME, METRICS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import model_store as ms  # noqa: E402
from project_paths import EXCEL_ORIGINAL_DIR  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_EXCEL_PATH = EXCEL_ORIGINAL_DIR / "model_metrics.xlsx"
DEFAULT_LABEL = "tab:modelos_finales"


def parse_args():
    """Command-line arguments; rejects non-final IDs and two finals of one group."""
    p = argparse.ArgumentParser(
        description="LaTeX table of final models against their group's folds on the holdout")
    p.add_argument("--finals", nargs="+", required=True,
                   help="Final models, in table order (e.g. A_PTF_final NA_PTF_final)")
    p.add_argument("--labels", nargs="+",
                   help="Row label of each final's group, same order as --finals "
                        "(default: the group name). Written as LaTeX, not escaped")
    p.add_argument("--holdout",
                   help="Holdout ID to read (needed only when several hold every row)")
    p.add_argument("--excel", type=Path, default=DEFAULT_EXCEL_PATH,
                   help=f"Metrics workbook (default: {DEFAULT_EXCEL_PATH.name})")
    p.add_argument("--decimals", type=int, default=3,
                   help="Decimals of every value (default: 3)")
    p.add_argument("--no-seed", action="store_true",
                   help="Leave out the seed column")
    p.add_argument("--tabcolsep", type=float, default=4,
                   help="Space between columns in pt (LaTeX default 6; default: 4)")
    p.add_argument("--no-hub", action="store_true",
                   help="Read the final models' records only from Trained_models/")
    p.add_argument("--caption", help="Table caption (default: names the holdout size)")
    p.add_argument("--label", default=DEFAULT_LABEL)
    p.add_argument("--output", type=Path,
                   help="Write the table to this .tex file (it is always printed)")
    args = p.parse_args()
    if args.labels and len(args.labels) != len(args.finals):
        p.error(f"--labels has {len(args.labels)} entries but --finals has "
                f"{len(args.finals)}")
    bad = [f for f in args.finals if not f.endswith("_final")]
    if bad:
        p.error(f"Not final models: {', '.join(bad)}")
    groups = [ms.run_group(f) for f in args.finals]
    if len(set(groups)) != len(groups):
        p.error("Two final models of the same group")
    return args


def read_holdout_rows(excel_path):
    """{holdout_id: {'images': n, 'rows': {(model_id, fold): {metric: value}}}}."""
    keys = [k for k, _ in METRICS]
    first = HOLDOUT_HEADERS.index(METRICS[0][1])
    wb = load_workbook(excel_path, read_only=True, data_only=True)
    try:
        if HOLDOUT_SHEET_NAME not in wb.sheetnames:
            raise SystemExit(f"{excel_path} has no '{HOLDOUT_SHEET_NAME}' sheet")
        rows = list(wb[HOLDOUT_SHEET_NAME].iter_rows(
            min_row=2, max_col=len(HOLDOUT_HEADERS), values_only=True))
    finally:
        wb.close()

    holdouts = {}
    for row in rows:
        if not row or row[0] is None or not isinstance(row[1], (int, float)):
            continue
        h = holdouts.setdefault(str(row[2]), {"images": row[3], "rows": {}})
        h["rows"][(str(row[0]), int(row[1]))] = dict(zip(keys, row[first:first + len(keys)]))
    return holdouts


def group_folds(rows, group):
    """Fold rows of the numbered runs of `group`, as {run number: [values per fold]}."""
    runs = {}
    for (model_id, fold), values in sorted(rows.items()):
        m = re.fullmatch(re.escape(group) + r"_(\d+)", model_id)
        if m:
            runs.setdefault(int(m.group(1)), []).append(values)
    return runs


def compare_command(finals, groups):
    """The compare_models.py call that measures these finals and their groups' folds."""
    if len(groups) == 1:
        return (f"python Auxiliar/Models/compare_models.py --group {groups[0]} "
                f"--final {finals[0]}")
    return (f"python Auxiliar/Models/compare_models.py --compare {' '.join(groups)} "
            f"--final {' '.join(finals)}")


def pick_holdout(holdouts, finals, groups, wanted):
    """The holdout ID that holds every final model and folds of every group."""
    def complete(h):
        """Whether holdout `h` has every final (fold 0) and folds of every group."""
        rows =holdouts[h]["rows"]
        return (all((f, 0) in rows for f in finals)
                and all(group_folds(rows, g) for g in groups))

    command = compare_command(finals, groups)
    if wanted:
        if wanted not in holdouts:
            raise SystemExit(f"Holdout {wanted} is not in the workbook")
        if not complete(wanted):
            raise SystemExit(f"Holdout {wanted} lacks some of {', '.join(finals)} or "
                             f"their groups' folds. Measure them with:\n  {command}")
        return wanted
    found = [h for h in holdouts if complete(h)]
    if not found:
        raise SystemExit(f"No holdout in the workbook holds {', '.join(finals)} together "
                         f"with the folds of {', '.join(groups)}. Measure them with:\n"
                         f"  {command}")
    if len(found) > 1:
        raise SystemExit(f"Several holdouts hold every row ({', '.join(found)}): "
                         "choose one with --holdout")
    return found[0]


def final_record(final, use_hub):
    """(base run number or None, seed or None) of a final model."""
    group = ms.run_group(final)
    local = ms.read_json(ms.TRAINED_MODELS_DIR / group / ms.GROUP_CONFIG) or {}
    record = (local.get("runs", {}).get(final)
              or ms.read_json(ms.TRAINED_MODELS_DIR / group / final / ms.TRAIN_CONFIG))
    if not record and use_hub:
        # A local group_config.json may predate the final model: ask the Hub.
        record = (group_config(group, use_hub=True, prefer_hub=True) or {}).get(
            "runs", {}).get(final)
    record = record or {}
    info = record.get("final") or {}
    seed = info.get("seed", (record.get("config") or {}).get("seed"))
    data_from = info.get("data_from")
    run = None
    if data_from:
        m = re.fullmatch(re.escape(group) + r"_(\d+)", data_from)
        run = int(m.group(1)) if m else None
    if run is None or seed is None:
        logger.warning(f"No base run or seed found for {final}; written '{MISSING}'")
    return run, seed


def build_table(args, holdout_id, holdout, groups, records):
    """The LaTeX source of the table: per group a Folds row and a Final row."""
    keys = [k for k, _ in METRICS]
    rows = holdout["rows"]
    # The header has two rows (metric names, then avg/std): the single-label
    # columns span both, vertically centred.
    head = [r"\multirow{2}{*}{\textbf{Condición}}", r"\multirow{2}{*}{\textbf{Ejecución}}"]
    spec = "lc"                              # the run column is centred
    if not args.no_seed:
        head.append(r"\multirow{2}{*}{\textbf{Semilla}}")
        spec += "l"
    lead = len(head)                         # columns before the metrics
    folds_by_group = {g: [v for run in group_folds(rows, g).values() for v in run]
                      for g in groups}
    caption = args.caption or (
        "Modelos finales frente a los \\textit{folds} de su grupo en el conjunto "
        f"\\textit{{holdout}} ({holdout['images']} imágenes)")

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        rf"\setlength{{\tabcolsep}}{{{args.tabcolsep:g}pt}}",
        rf"\caption{{{caption}}}",
        rf"\label{{{args.label}}}",
        rf"\begin{{tabular}}{{{spec}{'c' * 2 * len(METRICS)}}}",
        r"    \toprule",
        "    " + " & ".join(head + [
            rf"\multicolumn{{2}}{{c}}{{\textbf{{{title}}}}}" for _, title in METRICS])
        + r" \\",
        "    " + " ".join(
            rf"\cmidrule(lr){{{lead + 2 * i + 1}-{lead + 2 * i + 2}}}"
            for i in range(len(METRICS))),
        "    " + " & ".join([""] * lead + [r"\textbf{avg} & \textbf{std}"] * len(METRICS))
        .lstrip() + r" \\",
        r"    \midrule",
    ]

    labels = args.labels or [escape(g) for g in groups]
    for i, (final, group, label) in enumerate(zip(args.finals, groups, labels)):
        runs = group_folds(rows, group)
        folds = folds_by_group[group]
        cells = [rf"\multirow{{2}}{{*}}{{{label}}}", f"{min(runs)}--{max(runs)}"]
        if not args.no_seed:
            cells.append(MISSING)
        for k in keys:
            m, s = mean_sd(f[k] for f in folds)
            cells += [fmt(m, args.decimals), fmt(s, args.decimals)]
        lines.append("    " + " & ".join(cells) + r" \\")

        run, seed = records[final]
        cells = ["", MISSING if run is None else str(run)]
        if not args.no_seed:
            cells.append(MISSING if seed is None else str(seed))
        for k in keys:
            cells += [bold(fmt(rows[(final, 0)][k], args.decimals)), MISSING]
        lines.append("    " + " & ".join(cells) + r" \\")
        lines.append(r"    \bottomrule" if i == len(args.finals) - 1 else r"    \midrule")

    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    """Picks the holdout, builds the table, prints it and writes it to --output if given."""
    args = parse_args()
    groups = [ms.run_group(f) for f in args.finals]
    holdouts = read_holdout_rows(args.excel)
    holdout_id = pick_holdout(holdouts, args.finals, groups, args.holdout)
    logger.info(f"Holdout {holdout_id} ({holdouts[holdout_id]['images']} images)")
    records = {f: final_record(f, not args.no_hub) for f in args.finals}
    table = build_table(args, holdout_id, holdouts[holdout_id], groups, records)
    sys.stdout.reconfigure(encoding="utf-8")
    print(table, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table, encoding="utf-8")
        logger.info(f"Table written to {args.output}")


if __name__ == "__main__":
    main()

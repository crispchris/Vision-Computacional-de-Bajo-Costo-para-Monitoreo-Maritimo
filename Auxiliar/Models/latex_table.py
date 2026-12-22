#!/usr/bin/env python3
"""
Build a LaTeX table of the cross-validation metrics of the chosen groups: one
row per run (with its seed) and a "Promedio" row per group, printed and
optionally written to a .tex file.

Usage examples
--------------
# Table of two groups, printed to the terminal
python Auxiliar/Models/latex_table.py --groups A_PTF NA_PTF

# Custom row labels, written to a .tex file as well
python Auxiliar/Models/latex_table.py --groups A_PTF NA_PTF --labels "Con augmentación" "Sin augmentación" --output tabla.tex

# Resolution table without the seed column, with its own caption and label
python Auxiliar/Models/latex_table.py --groups A_192_PTF A_224_PTF A_320_PTF --caption "Resultados por resolución" --label tab:resolucion --no-seed

# Group std pooled over the folds, 4 decimals, seeds read only locally, another workbook
python Auxiliar/Models/latex_table.py --groups A_PTF --group-std folds --decimals 4 --no-hub --excel Excel/Original/model_metrics.xlsx

Notes
-----
The values come from the "Metrics" sheet of Excel/Original/model_metrics.xlsx (written
by compare_models.py), i.e. every fold measured on its own validation set. Nothing
is recomputed for the runs: each run row is the run's avg and std rows of the
workbook (mean and sample std over its folds), and the "Promedio" row of each
group is the group avg/std rows (mean of the run averages and the sample std
between runs, the rule in cv_stats.py). With --group-std folds the group std
is instead the pooled within-run std over the folds (cv_stats.fold_spread).

Each run row also carries the seed it was trained with, read from the group's
group_config.json: the local Trained_models/<group>/ copy first, then the one
on the Hugging Face model repo (not with --no-hub), then the run's own
train_config.json. A seed that cannot be found is written "--".

Decimals use a comma. The table needs \\usepackage{booktabs, multirow} and,
for [H], \\usepackage{float}.
"""

import argparse
import logging
import re
import sys
from pathlib import Path

from openpyxl import load_workbook

from cv_stats import fold_spread
from metrics_excel import METRICS, SHEET_NAME

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
import model_store as ms  # noqa: E402
from project_paths import EXCEL_ORIGINAL_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stderr)])
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

DEFAULT_EXCEL_PATH = EXCEL_ORIGINAL_DIR / "model_metrics.xlsx"
DEFAULT_CAPTION = ("Resultados promedios y desviación estándar de las métricas "
                   "de evaluación por ejecución de entrenamiento")
DEFAULT_LABEL = "tab:resultados_modelos"
MISSING = "--"
LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                 "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                 "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def parse_args():
    """Command-line arguments (--labels must match --groups in length)."""
    p = argparse.ArgumentParser(
        description="LaTeX table of the cross-validation metrics of chosen groups")
    p.add_argument("--groups", nargs="+", required=True,
                   help="Groups to include, in table order (e.g. A_PTF NA_PTF)")
    p.add_argument("--labels", nargs="+",
                   help="Row label of each group, same order as --groups "
                        "(default: the group name). Written as LaTeX, not escaped")
    p.add_argument("--excel", type=Path, default=DEFAULT_EXCEL_PATH,
                   help=f"Metrics workbook (default: {DEFAULT_EXCEL_PATH.name})")
    p.add_argument("--decimals", type=int, default=3,
                   help="Decimals of every value (default: 3)")
    p.add_argument("--group-std", choices=("runs", "folds"), default="runs",
                   help="std of the Promedio row: between runs (default, the "
                        "workbook's group std) or pooled within-run over folds")
    p.add_argument("--no-seed", action="store_true",
                   help="Leave out the seed column")
    p.add_argument("--no-hub", action="store_true",
                   help="Read seeds only from the local Trained_models/ copy")
    p.add_argument("--caption", default=DEFAULT_CAPTION)
    p.add_argument("--label", default=DEFAULT_LABEL)
    p.add_argument("--output", type=Path,
                   help="Write the table to this .tex file (it is always printed)")
    args = p.parse_args()
    if args.labels and len(args.labels) != len(args.groups):
        p.error(f"--labels has {len(args.labels)} entries but --groups has "
                f"{len(args.groups)}")
    return args


def escape(text):
    """`text` with the LaTeX special characters escaped."""
    return "".join(LATEX_SPECIAL.get(c, c) for c in text)


def run_number(model_id, group):
    """3 for NA_PTF_3 in group NA_PTF, None for anything else."""
    m = re.fullmatch(re.escape(group) + r"_(\d+)", model_id)
    return int(m.group(1)) if m else None


def read_groups(excel_path, groups):
    """{group: {'runs': {n: {'avg', 'std', 'folds'}}, 'avg', 'std'}} from the Metrics sheet.

    'folds' is the list of fold rows of the run, used by --group-std folds.
    """
    keys = [k for k, _ in METRICS]
    wb = load_workbook(excel_path, read_only=True, data_only=True)
    try:
        if SHEET_NAME not in wb.sheetnames:
            raise SystemExit(f"{excel_path} has no '{SHEET_NAME}' sheet")
        rows = list(wb[SHEET_NAME].iter_rows(min_row=2, max_col=2 + len(keys),
                                             values_only=True))
    finally:
        wb.close()

    data = {g: {"runs": {}} for g in groups}
    for row in rows:
        if not row or row[0] is None:
            continue
        model_id, fold = str(row[0]), row[1]
        values = dict(zip(keys, row[2:2 + len(keys)]))
        for group in groups:
            if model_id == f"{group} (group)" and fold in ("avg", "std"):
                data[group][fold] = values
                break
            n = run_number(model_id, group)
            if n is None:
                continue
            run = data[group]["runs"].setdefault(n, {"folds": []})
            if fold in ("avg", "std"):
                run[fold] = values
            elif isinstance(fold, (int, float)):
                run["folds"].append(values)
            break

    for group, d in data.items():
        if not d["runs"]:
            raise SystemExit(f"Group {group} is not in the '{SHEET_NAME}' sheet "
                             f"of {excel_path}")
        incomplete = [n for n, r in d["runs"].items() if "avg" not in r]
        if incomplete or "avg" not in d:
            raise SystemExit(f"Group {group} has no avg/std rows in {excel_path}; "
                             "run compare_models.py on it to rebuild the sheet")
    return data


def group_config(group, use_hub, prefer_hub=False):
    """The group's group_config.json: local copy first, then the Hub
    (the Hub first with `prefer_hub`, falling back to the local copy)."""
    local = ms.read_json(ms.TRAINED_MODELS_DIR / group / ms.GROUP_CONFIG)
    if local and local.get("runs") and not prefer_hub:
        return local
    if not use_hub:
        return local
    import hf_hub as hub
    for section in dict.fromkeys([hub.default_section(group), *hub.MODEL_SECTIONS]):
        try:
            remote = hub.remote_json(hub.MODELS, f"{section}/{group}/{ms.GROUP_CONFIG}")
        except Exception as e:  # no network, no token, missing repo...
            logger.warning(f"Could not read {group}'s {ms.GROUP_CONFIG} from the Hub: {e}")
            return local
        if remote:
            return remote
    return local


def read_seeds(group, runs, use_hub):
    """{run number: seed} for the runs of `group`; missing seeds are left out."""
    config = group_config(group, use_hub) or {}
    seeds = {}
    for n in runs:
        run_id = f"{group}_{n}"
        record = config.get("runs", {}).get(run_id) or ms.read_json(
            ms.TRAINED_MODELS_DIR / group / run_id / ms.TRAIN_CONFIG) or {}
        seed = (record.get("config") or {}).get("seed")
        if seed is None:
            logger.warning(f"No seed found for {run_id}; it is written '{MISSING}'")
        else:
            seeds[n] = seed
    return seeds


def fmt(value, decimals):
    """`value` with `decimals` decimals and a decimal comma, or MISSING."""
    if value is None or value != value:
        return MISSING
    return f"{float(value):.{decimals}f}".replace(".", ",")


def bold(text):
    """`text` in \\textbf, except the MISSING placeholder."""
    return text if text == MISSING else rf"\textbf{{{text}}}"


def build_table(args, data, seeds):
    """The LaTeX source of the table, from read_groups() data and read_seeds() seeds."""
    keys = [k for k, _ in METRICS]
    lead = 1 if args.no_seed else 2          # columns before the metrics
    ncols = lead + 2 * len(METRICS)
    seed_head = [] if args.no_seed else [r"\textbf{Semilla}"]

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\small",
        rf"\caption{{{args.caption}}}",
        rf"\label{{{args.label}}}",
        rf"\begin{{tabular}}{{{'l' * lead}{'c' * 2 * len(METRICS)}}}",
        r"    \toprule",
        "    " + " & ".join([r"\textbf{Condición}"] + seed_head + [
            rf"\multicolumn{{2}}{{c}}{{\textbf{{{title}}}}}" for _, title in METRICS])
        + r" \\",
        "    " + " ".join(
            rf"\cmidrule(lr){{{lead + 2 * i + 1}-{lead + 2 * i + 2}}}"
            for i in range(len(METRICS))),
        "    " + " & ".join([""] * lead + [r"\textbf{avg} & \textbf{std}"] * len(METRICS))
        .lstrip() + r" \\",
        r"    \midrule",
    ]

    labels = args.labels or [escape(g) for g in args.groups]
    for gi, (group, label) in enumerate(zip(args.groups, labels)):
        d = data[group]
        runs = sorted(d["runs"])
        for ri, n in enumerate(runs):
            run = d["runs"][n]
            first = rf"\multirow{{{len(runs)}}}{{*}}{{{label}}}" if ri == 0 else ""
            cells = [first]
            if not args.no_seed:
                cells.append(str(seeds[group].get(n, MISSING)))
            for k in keys:
                cells += [fmt(run["avg"][k], args.decimals), fmt(run["std"][k], args.decimals)]
            lines.append("    " + " & ".join(cells) + r" \\")

        if args.group_std == "folds":
            std = {k: fold_spread([[f[k] for f in d["runs"][n]["folds"]] for n in runs])
                   for k in keys}
        else:
            std = d["std"]
        cells = [r"\textbf{Promedio}"] + [""] * (lead - 1)
        for k in keys:
            cells += [bold(fmt(d["avg"][k], args.decimals)), bold(fmt(std[k], args.decimals))]
        lines.append(rf"    \cmidrule(lr){{1-{ncols}}}")
        lines.append("    " + " & ".join(cells) + r" \\")
        lines.append(r"    \bottomrule" if gi == len(args.groups) - 1 else r"    \midrule")

    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    """Builds the table, prints it and writes it to --output if given."""
    args = parse_args()
    data = read_groups(args.excel, args.groups)
    seeds = {} if args.no_seed else {
        g: read_seeds(g, data[g]["runs"], not args.no_hub) for g in args.groups}
    table = build_table(args, data, seeds)
    sys.stdout.reconfigure(encoding="utf-8")
    print(table, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table, encoding="utf-8")
        logger.info(f"Table written to {args.output}")


if __name__ == "__main__":
    main()

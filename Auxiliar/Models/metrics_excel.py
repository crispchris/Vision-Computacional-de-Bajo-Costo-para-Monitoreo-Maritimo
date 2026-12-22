#!/usr/bin/env python3
"""
Keep an Excel workbook with the per-fold metrics evaluated by compare_models.py
(by default Excel/Original/model_metrics.xlsx; compare_models.py --excel changes it).
Library module: compare_models.py reads and writes the workbook through it and
mlflow_tracking.py uses its weights_sha().

Sheet "Metrics": every (model ID, fold) pair is one row, measured on that
fold's own validation set. A pair that is not in the workbook yet is added as
a new row; a pair that is already there only has its metrics and its "Updated"
timestamp rewritten when they changed. Rows are kept sorted by group and run
number so the folds of a model stay together.

After the folds of each model come its avg and std rows, taken over its folds,
and after the last model of each group come the group avg and std, taken over
the model averages: the group std is the spread between runs, the same figure
compare_models.py prints. Every std is the sample std (n - 1). These summary
rows are recomputed on every save from the fold rows in the workbook, and a
thick border separates one model from the next. Both levels follow the rule
in cv_stats.py, shared with compare_models.py and the analysis notebooks.

Sheet "Holdout": the same folds (and final models, as fold 0 of their run ID)
measured on the common holdout set that compare_models.py builds (unless
--no-holdout), one row per (model ID, fold, holdout ID).
A different comparison can build a different holdout, so the ID (a hash of
its image list) is part of the key.

Sheet "Test": the folds (and --final models, as fold 0 of their run ID)
measured on the test set by compare_models.py --test, with the same layout as
Metrics: fold rows, then model and group avg/std. Only the latest test set is
kept: a row measured on another test set (its "Test set" ID differs, e.g. a
dsT source was added) is measured again and overwritten. A summary row whose
folds were measured on different test sets reads "mixed" in that column.
Final models (run IDs without a number) get no summary rows.

Every fold row also stores the SHA-256 (first 16 hex digits) of the weights it
was measured with (best.pt, or best_float.pt for an old QAT run; a final
model falls back to last.pt when it has neither), which is what lets
compare_models.py reuse a row instead of validating again while the weights are
unchanged.
"""

import functools
import hashlib
import logging
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from cv_stats import mean_sd

logger = logging.getLogger(__name__)

SHEET_NAME = "Metrics"
HOLDOUT_SHEET_NAME = "Holdout"
METRICS = [
    ('map50', 'mAP50'),
    ('map50-95', 'mAP50-95'),
    ('precision', 'Precision'),
    ('recall', 'Recall'),
]
HEADERS = ["Model ID", "Fold"] + [title for _, title in METRICS] + ["Updated", "Weights SHA"]
UPDATED_COL = HEADERS.index("Updated") + 1
WEIGHTS_COL = HEADERS.index("Weights SHA") + 1
HOLDOUT_HEADERS = (["Model ID", "Fold", "Holdout", "Images"]
                   + [title for _, title in METRICS] + ["Updated", "Weights SHA"])
TEST_SHEET_NAME = "Test"
# Columns between Fold and the metrics in the Test sheet: (header, row key).
TEST_EXTRA = [("Test set", 'test'), ("Images", 'images')]
TEST_HEADERS = (["Model ID", "Fold"] + [h for h, _ in TEST_EXTRA]
                + [title for _, title in METRICS] + ["Updated", "Weights SHA"])
MIXED = "mixed"
# Values are compared at this precision, so float noise from re-saving the
# workbook is not reported as a change.
DECIMALS = 6
DATE_FORMAT = "yyyy-mm-dd hh:mm:ss"
SHA_WIDTH = 16

THIN = Side(style="thin")
THICK = Side(style="thick")
HEADER_FONT = Font(bold=True)
HEADER_FILL = PatternFill("solid", start_color="D9D9D9")
MODEL_SUMMARY_FONT = Font(italic=True)
MODEL_SUMMARY_FILL = PatternFill("solid", start_color="F2F2F2")
GROUP_SUMMARY_FONT = Font(bold=True)
GROUP_SUMMARY_FILL = PatternFill("solid", start_color="DDEBF7")


@functools.lru_cache(maxsize=None)
def weights_sha(path):
    """First 16 hex digits of the SHA-256 of a weights file."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()[:SHA_WIDTH]


def _split_id(model_id):
    """(group, run number) of a run ID; (run ID, -1) when it has no number (finals)."""
    prefix, _, suffix = model_id.rpartition("_")
    if prefix and suffix.isdigit():
        return prefix, int(suffix)
    return model_id, -1


def _metric_values(values):
    """{metric key: float or None} from the metric cells of a row, in METRICS order."""
    return {
        key: (float(v) if v is not None else None)
        for (key, _), v in zip(METRICS, values)
    }


def _read_rows(ws):
    """Return {(model_id, fold): {metric: value, 'updated': datetime, 'weights': sha}}.

    Only fold rows are read: summary rows have 'avg'/'std' in the Fold column
    and are rebuilt on every save. Workbooks written before the Weights SHA
    column existed read it as None.
    """
    rows = {}
    for values in ws.iter_rows(min_row=2, max_col=WEIGHTS_COL, values_only=True):
        if not values or values[0] is None or not isinstance(values[1], (int, float)):
            continue
        model_id, fold = str(values[0]), int(values[1])
        row = _metric_values(values[2:2 + len(METRICS)])
        row['updated'] = values[UPDATED_COL - 1]
        row['weights'] = values[WEIGHTS_COL - 1]
        rows[(model_id, fold)] = row
    return rows


def _read_holdout_rows(ws):
    """Return {(model_id, fold, holdout_id): {metric: value, 'images', 'updated', 'weights'}}."""
    rows = {}
    for values in ws.iter_rows(min_row=2, max_col=len(HOLDOUT_HEADERS), values_only=True):
        if not values or values[0] is None or not isinstance(values[1], (int, float)):
            continue
        row = _metric_values(values[4:4 + len(METRICS)])
        row['images'] = values[3]
        row['updated'] = values[-2]
        row['weights'] = values[-1]
        rows[(str(values[0]), int(values[1]), str(values[2]))] = row
    return rows


def _read_test_rows(ws):
    """Return {(model_id, fold): {metric: value, 'test', 'images', 'updated', 'weights'}}.

    Like _read_rows, summary rows ('avg'/'std' in the Fold column) are skipped.
    """
    first = 2 + len(TEST_EXTRA)
    rows = {}
    for values in ws.iter_rows(min_row=2, max_col=len(TEST_HEADERS), values_only=True):
        if not values or values[0] is None or not isinstance(values[1], (int, float)):
            continue
        row = _metric_values(values[first:first + len(METRICS)])
        for offset, (_, key) in enumerate(TEST_EXTRA):
            row[key] = values[2 + offset]
        row['updated'] = values[-2]
        row['weights'] = values[-1]
        rows[(str(values[0]), int(values[1]))] = row
    return rows


def _changed(old, new):
    """Whether any metric differs (at DECIMALS precision) or is missing in `old`."""
    return any(
        old.get(key) is None or round(old[key], DECIMALS) != round(new[key], DECIMALS)
        for key, _ in METRICS
    )


def _summary(rows, extra=()):
    """avg and sample std of each metric over `rows` (fold rows or model avgs).

    Each `extra` key (e.g. the test set ID) keeps its value when every row
    shares it and reads MIXED otherwise.
    """
    avg, std = {}, {}
    for key, _ in METRICS:
        m, s = mean_sd(r[key] for r in rows)
        # nan -> None: what cannot be estimated is written as an empty cell
        avg[key] = m if m == m else None
        std[key] = s if s == s else None
    dates = [r['updated'] for r in rows if isinstance(r['updated'], datetime)]
    updated = max(dates) if dates else None
    avg['updated'] = std['updated'] = updated
    for key in extra:
        shared = {r.get(key) for r in rows}
        avg[key] = std[key] = shared.pop() if len(shared) == 1 else MIXED
    return avg, std


def _layout(rows, extra=()):
    """Ordered list of (model_id, fold_label, values, kind) to write.

    A run ID without a number (a --final model) gets its fold rows only: no
    model summary, and it does not count in its group's summary.
    """
    by_group = {}
    for model_id, fold in rows:
        group, _ = _split_id(model_id)
        by_group.setdefault(group, {}).setdefault(model_id, []).append(fold)

    lines = []
    for group in sorted(by_group):
        model_avgs = []
        models = sorted(by_group[group], key=_split_id)
        for model_id in models:
            fold_rows = []
            for fold in sorted(by_group[group][model_id]):
                values = rows[(model_id, fold)]
                lines.append((model_id, fold, values, 'fold'))
                fold_rows.append(values)
            if _split_id(model_id)[1] < 0:
                continue
            avg, std = _summary(fold_rows, extra)
            lines.append((model_id, 'avg', avg, 'model'))
            lines.append((model_id, 'std', std, 'model'))
            model_avgs.append(avg)
        if model_avgs:
            avg, std = _summary(model_avgs, extra)
            lines.append((f"{group} (group)", 'avg', avg, 'group'))
            lines.append((f"{group} (group)", 'std', std, 'group'))
    return lines


def _write_header(ws, headers):
    """Writes the styled header row and freezes it."""
    ws.append(headers)
    for col in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center")
        cell.border = Border(left=THIN, right=THIN, top=THIN, bottom=THICK)
    ws.freeze_panes = "A2"


def _set_widths(ws, widths):
    """Sets each column's width to its content width plus a margin."""
    for col, width in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = width + 4


def _write_sheet(ws, rows, headers=HEADERS, extra=()):
    """Write fold rows plus model/group summaries; `extra` are (header, key)
    columns between Fold and the metrics."""
    ws.delete_rows(1, ws.max_row)
    _write_header(ws, headers)
    extra_keys = [key for _, key in extra]
    first_metric_col = 3 + len(extra)
    updated_col = headers.index("Updated") + 1

    lines = _layout(rows, extra_keys)
    for idx, (label, fold, values, kind) in enumerate(lines):
        ws.append([label, fold] + [values.get(key) for key in extra_keys]
                  + [values[key] for key, _ in METRICS]
                  + [values['updated'], values.get('weights')])
        row = idx + 2
        # The last row of a model or a group (its std row, or the fold row
        # of a final model) carries the thick border that separates it from
        # what comes next.
        closes_block = idx + 1 == len(lines) or lines[idx + 1][0] != label
        for col in range(1, len(headers) + 1):
            cell = ws.cell(row=row, column=col)
            cell.border = Border(
                left=THIN, right=THIN, top=THIN,
                bottom=THICK if closes_block else THIN,
            )
            if kind == 'model':
                cell.font = MODEL_SUMMARY_FONT
                cell.fill = MODEL_SUMMARY_FILL
            elif kind == 'group':
                cell.font = GROUP_SUMMARY_FONT
                cell.fill = GROUP_SUMMARY_FILL
            if 2 <= col < first_metric_col:
                cell.alignment = Alignment(horizontal="center")
            elif col == updated_col:
                cell.number_format = DATE_FORMAT
            elif first_metric_col <= col < updated_col:
                cell.number_format = "0.0000"

    widths = [max([len(headers[0])] + [len(line[0]) for line in lines])]
    widths += [len(h) for h in headers[1:updated_col - 1]]
    for offset, key in enumerate(extra_keys):
        widths[2 + offset] = max([widths[2 + offset]]
                                 + [len(str(line[2].get(key) or "")) for line in lines])
    widths += [len("2026-01-01 00:00:00"), max(len(headers[-1]), SHA_WIDTH)]
    _set_widths(ws, widths)


def _write_holdout_sheet(ws, rows):
    """Rewrites the Holdout sheet: rows sorted by holdout, run and fold, no summaries."""
    ws.delete_rows(1, ws.max_row)
    _write_header(ws, HOLDOUT_HEADERS)

    keys = sorted(rows, key=lambda k: (k[2], _split_id(k[0]), k[1]))
    first_metric_col = HOLDOUT_HEADERS.index(METRICS[0][1]) + 1
    updated_col = HOLDOUT_HEADERS.index("Updated") + 1
    for idx, (model_id, fold, holdout_id) in enumerate(keys):
        values = rows[(model_id, fold, holdout_id)]
        ws.append([model_id, fold, holdout_id, values['images']]
                  + [values[key] for key, _ in METRICS]
                  + [values['updated'], values['weights']])
        # A thick border closes each model, like in the Metrics sheet.
        next_key = keys[idx + 1] if idx + 1 < len(keys) else None
        closes_block = next_key is None or next_key[0] != model_id or next_key[2] != holdout_id
        for col in range(1, len(HOLDOUT_HEADERS) + 1):
            cell = ws.cell(row=idx + 2, column=col)
            cell.border = Border(
                left=THIN, right=THIN, top=THIN,
                bottom=THICK if closes_block else THIN,
            )
            if col in (2, 4):
                cell.alignment = Alignment(horizontal="center")
            elif col == updated_col:
                cell.number_format = DATE_FORMAT
            elif first_metric_col <= col < updated_col:
                cell.number_format = "0.0000"

    widths = [max([len(HOLDOUT_HEADERS[0])] + [len(k[0]) for k in keys])]
    widths += [len(h) for h in HOLDOUT_HEADERS[1:updated_col - 1]]
    widths[2] = max(widths[2], max((len(k[2]) for k in keys), default=0))
    widths += [len("2026-01-01 00:00:00"), max(len(HOLDOUT_HEADERS[-1]), SHA_WIDTH)]
    _set_widths(ws, widths)


def _open(excel_path, sheet_name):
    """Return (workbook, sheet), creating whichever does not exist yet."""
    if excel_path.exists():
        wb = load_workbook(excel_path)
        if sheet_name in wb.sheetnames:
            return wb, wb[sheet_name]
        return wb, wb.create_sheet(sheet_name)
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name
    return wb, ws


def _save(wb, excel_path):
    """Saves the workbook; False (with an error logged) when Excel holds it open."""
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(excel_path)
    except PermissionError:
        logger.error(f"Could not write {excel_path}: close it in Excel and run again.")
        return False
    return True


def _load(excel_path, sheet_name, reader):
    """`reader` applied to a sheet opened read-only; {} without the workbook or sheet."""
    excel_path = Path(excel_path)
    if not excel_path.exists():
        return {}
    wb = load_workbook(excel_path, read_only=True)
    try:
        if sheet_name not in wb.sheetnames:
            return {}
        return reader(wb[sheet_name])
    finally:
        wb.close()


def load_metrics(excel_path):
    """The fold rows of the Metrics sheet, {} when there is no workbook yet."""
    return _load(excel_path, SHEET_NAME, _read_rows)


def load_holdout_metrics(excel_path):
    """The rows of the Holdout sheet, {} when there is no workbook yet."""
    return _load(excel_path, HOLDOUT_SHEET_NAME, _read_holdout_rows)


def load_test_metrics(excel_path):
    """The fold rows of the Test sheet, {} when there is no workbook yet."""
    return _load(excel_path, TEST_SHEET_NAME, _read_test_rows)


def save_metrics(all_results, excel_path, weights=None):
    """Insert or update the per-fold metrics of `all_results` in `excel_path`.

    `all_results` is the list of (model_id, fold_metrics) returned by
    compare_models.evaluate_models and `weights` maps (model_id, fold) to the
    SHA of the weights it measured. Returns (added, updated, unchanged) counts.
    """
    excel_path = Path(excel_path)
    weights = weights or {}
    wb, ws = _open(excel_path, SHEET_NAME)
    rows = _read_rows(ws)

    now = datetime.now().replace(microsecond=0)
    added = updated = unchanged = 0
    for model_id, fold_metrics in all_results:
        d = fold_metrics['ship']
        for fold in range(len(d['map50'])):
            new = {key: float(d[key][fold]) for key, _ in METRICS}
            new['weights'] = weights.get((model_id, fold))
            old = rows.get((model_id, fold))
            if old is None:
                added += 1
            elif _changed(old, new):
                updated += 1
            else:
                unchanged += 1
                # Same metrics: keep the timestamp, but record the SHA so the
                # next run can reuse the row (old workbooks have none).
                if new['weights']:
                    old['weights'] = new['weights']
                continue
            new['updated'] = now
            rows[(model_id, fold)] = new

    # The sheet is rewritten even when no fold changed, so the summary rows
    # and the layout always match the current fold rows.
    _write_sheet(ws, rows)
    if not _save(wb, excel_path):
        return added, updated, unchanged

    logger.info(
        f"Excel {excel_path}: {added} folds added, {updated} updated, "
        f"{unchanged} unchanged"
    )
    return added, updated, unchanged


def save_holdout_metrics(new_rows, excel_path):
    """Insert or replace holdout rows, {(model_id, fold, holdout_id): {metrics, 'images', 'weights'}}."""
    excel_path = Path(excel_path)
    wb, ws = _open(excel_path, HOLDOUT_SHEET_NAME)
    rows = _read_holdout_rows(ws)
    now = datetime.now().replace(microsecond=0)
    for key, values in new_rows.items():
        rows[key] = {**values, 'updated': now}
    _write_holdout_sheet(ws, rows)
    if _save(wb, excel_path):
        logger.info(f"Excel {excel_path}: {len(new_rows)} holdout folds saved")


def save_test_metrics(new_rows, excel_path):
    """Insert or replace Test sheet rows, {(model_id, fold): {metrics, 'test', 'images', 'weights'}}.

    A row that is already there is overwritten whatever test set it was
    measured on: the sheet keeps only the latest one.
    """
    excel_path = Path(excel_path)
    wb, ws = _open(excel_path, TEST_SHEET_NAME)
    rows = _read_test_rows(ws)
    now = datetime.now().replace(microsecond=0)
    for key, values in new_rows.items():
        rows[key] = {**values, 'updated': now}
    _write_sheet(ws, rows, TEST_HEADERS, TEST_EXTRA)
    if _save(wb, excel_path):
        logger.info(f"Excel {excel_path}: {len(new_rows)} test folds saved")

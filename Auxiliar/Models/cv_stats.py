#!/usr/bin/env python3
"""
The single aggregation rule for metrics measured under repeated cross-validation.

A group (NA_PT) is trained several times (NA_PT_1 ... NA_PT_5), each run with
its own seed and its own K-fold split. Every metric is computed on each fold's
own held-out set, and then:

    run value     mean over the folds of the run
    group value   mean over the run values, every run weighing the same
    group sd      sample standard deviation (ddof=1) of the run values
    fold spread   sqrt of the mean within-run variance (ddof=1) over the folds

The run is the unit of comparison: two groups are tested with Welch's t-test
over their run values, Holm-adjusted when more than one pair is tested. Runs
are never paired, since run k of one group shares neither seed nor folds with
run k of another.

With fewer than two values a standard deviation cannot be estimated, so it is
nan (printed "n/a", an empty cell in the workbook) and never 0.0, which would
claim there is no variation. Missing values (None or nan) are left out of
every mean.

compare_models.py, check_model.py, metrics_excel.py, final_table.py,
latex_table.py, mlflow_tracking.py (all in Auxiliar/Models/),
Auxiliar/Compressed/compress_model.py, eval_analysis.ipynb and
groups_comparison.ipynb all aggregate through this module.
"""

import math

import numpy as np

NAN = float("nan")


def clean(values):
    """`values` as a float array, without None or nan."""
    out = np.array([v for v in values if v is not None], dtype=float)
    return out[~np.isnan(out)]


def mean_sd(values):
    """(mean, sample sd) of `values`; nan where it cannot be estimated."""
    v = clean(values)
    if v.size == 0:
        return NAN, NAN
    if v.size == 1:
        return float(v[0]), NAN
    return float(v.mean()), float(v.std(ddof=1))


def run_value(fold_values):
    """The value of a run: mean over its folds."""
    return mean_sd(fold_values)[0]


def group_stats(folds_by_run):
    """
    {'mean', 'sd', 'n_runs', 'run_values', 'fold_spread'} of a group, from one
    list of fold values per run.
    """
    folds_by_run = [list(f) for f in folds_by_run]
    run_values = [run_value(f) for f in folds_by_run]
    m, s = mean_sd(run_values)
    return {"mean": m, "sd": s, "n_runs": int(clean(run_values).size),
            "run_values": run_values, "fold_spread": fold_spread(folds_by_run)}


def fold_spread(folds_by_run):
    """
    Pooled within-run sd over the folds: sqrt of the mean of the per-run
    variances. Averaging the sds instead would underestimate it.
    """
    variances = [float(v.var(ddof=1)) for v in map(clean, folds_by_run) if v.size > 1]
    return math.sqrt(float(np.mean(variances))) if variances else NAN


def welch(a, b):
    """(95% CI, p) of mean(a) - mean(b) with Welch's t-test, or (None, None)."""
    from scipy import stats

    a, b = clean(a), clean(b)
    if a.size < 2 or b.size < 2 or (np.ptp(a) == 0 and np.ptp(b) == 0):
        return None, None
    test = stats.ttest_ind(a, b, equal_var=False)
    return tuple(test.confidence_interval(0.95)), float(test.pvalue)


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, in the order given (None stays None)."""
    tested = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    adjusted = [None] * len(p_values)
    running = 0.0
    for rank, (p, i) in enumerate(tested):
        running = max(running, min(1.0, (len(tested) - rank) * p))
        adjusted[i] = running
    return adjusted


def fmt_num(value, digits=3, scale=1.0):
    """`value` with `digits` decimals, or 'n/a' when it is missing."""
    if value is None or value != value:
        return "n/a"
    return f"{scale * value:.{digits}f}"


def fmt_pm(mean, sd, digits=3, scale=1.0, sep=" ± "):
    """'mean ± sd', with 'n/a' for whichever part cannot be estimated."""
    return f"{fmt_num(mean, digits, scale)}{sep}{fmt_num(sd, digits, scale)}"

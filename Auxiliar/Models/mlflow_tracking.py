#!/usr/bin/env python3
"""
Mirror what compare_models.py measures into MLflow (--mlflow).

The Excel workbook (metrics_excel.py) stays the cache and the source of truth:
this module only copies every evaluation, reused or new, into an MLflow
tracking store so the groups can be browsed and charted in the MLflow UI.
Without --mlflow nothing here is used and mlflow does not need to be installed.

Library module, used only by compare_models.py.

Every invocation of compare_models.py is one parent run (named "compare
<groups>", "group <group>" or "finals <finals>"):

    compare A_PTF NA_PTF              parent: arguments, holdout image list,
    |                                 tests between groups, verdict, report.txt
    +-- NA_PTF [val]                  group: mean and sd of the run values
    |   +-- NA_PTF_1 [val]            run: one value per fold (step = fold),
    |   +-- NA_PTF_2 [val]            its mean and sd over the folds, and the
    |                                 SHA of the weights of every fold
    +-- NA_PTF [holdout]              the same, measured on the common holdout
    +-- A_PTF_final [holdout]         a --final model against its group

Every run carries the tag eval_set (val | holdout | test) and, on the holdout,
holdout_id (on the test set of compare_models.py --test, test_set_id). A
holdout depends on which groups were compared, so only runs with the same
holdout_id measured the same images: filter on it in the UI
(tags.holdout_id = '...') before setting runs side by side.

The default store is a SQLite file next to this script
(Auxiliar/Models/mlflow/mlflow.db, artifacts in Auxiliar/Models/mlflow/artifacts),
browsed from the repo root with:

    mlflow ui --backend-store-uri sqlite:///Auxiliar/Models/mlflow/mlflow.db

--mlflow URI logs to another store instead (e.g. http://host:5000), and
--mlflow-experiment picks the experiment (default "compare_models").
"""

import io
import logging
import sys
from pathlib import Path

from cv_stats import mean_sd
from metrics_excel import weights_sha

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_STORE_DIR = SCRIPT_DIR / "mlflow"
DEFAULT_TRACKING_URI = f"sqlite:///{(DEFAULT_STORE_DIR / 'mlflow.db').as_posix()}"
DEFAULT_EXPERIMENT = "compare_models"


class NoTracker:
    """Used without --mlflow: every call does nothing."""

    def __enter__(self):
        """Returns itself."""
        return self

    def __exit__(self, *exc):
        """Does nothing; exceptions propagate."""
        return False

    def log_holdout(self, holdout):
        """No-op."""
        pass

    def log_group(self, group, results, weights, holdout=None):
        """No-op."""
        pass

    def log_tests(self, tests, holdout=None):
        """No-op."""
        pass

    def log_verdict(self, ranked, rank_by, holdout=None):
        """No-op."""
        pass

    def log_final(self, final, values, rows, holdout):
        """No-op."""
        pass


class _Tee(io.TextIOBase):
    """Write to the console and keep a copy for report.txt."""

    def __init__(self, stream):
        """Wraps `stream` with an in-memory copy."""
        self.stream = stream
        self.copy = io.StringIO()

    def write(self, text):
        """Writes `text` to the stream and to the copy."""
        self.copy.write(text)
        return self.stream.write(text)

    def flush(self):
        """Flushes the wrapped stream."""
        self.stream.flush()


class MlflowTracker(NoTracker):
    """Used with --mlflow: logs one parent run per invocation, with nested group/run/final runs."""

    def __init__(self, tracking_uri, experiment, run_name, params):
        """Stores the settings; nothing is logged until the `with` block starts."""
        import mlflow
        self.mlflow = mlflow
        self.tracking_uri = tracking_uri
        self.experiment = experiment
        self.run_name = run_name
        self.params = params

    def __enter__(self):
        """Opens the store and experiment, starts the parent run and starts copying the console."""
        mlflow = self.mlflow
        if self.tracking_uri == DEFAULT_TRACKING_URI:
            DEFAULT_STORE_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(self.tracking_uri)
        if mlflow.get_experiment_by_name(self.experiment) is None:
            # The artifacts of the default store live next to its database
            # instead of under whatever directory the script was run from.
            location = ((DEFAULT_STORE_DIR / "artifacts").as_uri()
                        if self.tracking_uri == DEFAULT_TRACKING_URI else None)
            mlflow.create_experiment(self.experiment, artifact_location=location)
        mlflow.set_experiment(self.experiment)
        self.parent = mlflow.start_run(run_name=self.run_name)
        mlflow.log_params(self.params)

        # The printed report, including the log lines, ends up in report.txt.
        self.stdout = sys.stdout
        self.tee = _Tee(sys.stdout)
        sys.stdout = self.tee
        self.handlers = [h for h in logging.getLogger().handlers
                         if isinstance(h, logging.StreamHandler) and h.stream is self.stdout]
        for handler in self.handlers:
            handler.setStream(self.tee)
        logging.getLogger(__name__).info(
            f"MLflow: run {self.parent.info.run_id} in experiment '{self.experiment}' "
            f"at {self.tracking_uri}")
        return self

    def __exit__(self, exc_type, exc, tb):
        """Restores the console, logs report.txt and ends the parent run (FAILED on an exception)."""
        sys.stdout = self.stdout
        for handler in self.handlers:
            handler.setStream(self.stdout)
        self.mlflow.log_text(self.tee.copy.getvalue(), "report.txt")
        self.mlflow.end_run(status="FINISHED" if exc_type is None else "FAILED")
        return False

    def _child(self, name, tags):
        """A run nested under the active one (the parent, or a group run)."""
        return self.mlflow.start_run(run_name=name, nested=True, tags=tags)

    def _eval_tags(self, holdout):
        """Tags naming the evaluation set: val, holdout (+ holdout_id) or test (+ test_set_id)."""
        # The test set (compare_models.py --test) travels as a holdout
        # with kind 'test'; it is tagged apart so it never overwrites the
        # holdout the verdict was decided on.
        if holdout and holdout.get('kind') == 'test':
            return {'eval_set': 'test', 'test_set_id': holdout['id']}
        if holdout:
            return {'eval_set': 'holdout', 'holdout_id': holdout['id']}
        return {'eval_set': 'val'}

    def log_holdout(self, holdout):
        """Tags the parent run with the holdout (or test set) and logs its image list."""
        mlflow = self.mlflow
        name = 'test_set' if holdout.get('kind') == 'test' else 'holdout'
        mlflow.set_tags({f'{name}_id': holdout['id'],
                         f'{name}_description': holdout['description']})
        mlflow.log_metric(f'{name}_images', len(holdout['images']))
        mlflow.log_text("\n".join(holdout['images']) + "\n",
                        f"{name}_{holdout['id']}.txt")

    def log_group(self, group, results, weights, holdout=None):
        """`results` = [(model_id, fold_metrics)], `weights` = {model_id: [path per fold]}."""
        mlflow = self.mlflow
        tags = {**self._eval_tags(holdout), 'group': group}
        label = tags['eval_set']
        run_values = {}
        with self._child(f"{group} [{label}]", {**tags, 'level': 'group'}):
            for model_id, fold_metrics in results:
                d = fold_metrics['ship']
                n_folds = len(next(iter(d.values())))
                run_tags = {**tags, 'level': 'run', 'model_id': model_id}
                with self._child(f"{model_id} [{label}]", run_tags):
                    mlflow.log_param('n_folds', n_folds)
                    mlflow.set_tags({f'weights_fold_{i}': weights_sha(path)
                                     for i, path in enumerate(weights[model_id])})
                    for i in range(n_folds):
                        mlflow.log_metrics({key: float(d[key][i]) for key in d}, step=i)
                    for key in d:
                        mean, sd = mean_sd(d[key])
                        mlflow.log_metrics({f'{key}_mean': mean, f'{key}_sd': sd})
                        run_values.setdefault(key, []).append(mean)
            mlflow.log_param('n_runs', len(results))
            for key, values in run_values.items():
                mean, sd = mean_sd(values)
                mlflow.log_metrics({f'{key}_mean': mean, f'{key}_sd': sd})

    def log_tests(self, tests, holdout=None):
        """Welch tests between groups, one row per (metric, pair)."""
        if not tests:
            return
        label = self._eval_tags(holdout)['eval_set']
        table = {key: [row[key] for row in tests] for key in tests[0]}
        self.mlflow.log_table(table, f"group_tests_{label}.json")

    def log_verdict(self, ranked, rank_by, holdout=None):
        """Tags the best fold on the parent run and logs the full ranking as verdict.json."""
        if not ranked:
            return
        mlflow = self.mlflow
        best = ranked[0]
        mlflow.set_tags({'verdict_eval_set': self._eval_tags(holdout)['eval_set'],
                         'verdict_rank_by': rank_by,
                         'best_model': best['model_id'], 'best_fold': str(best['fold']),
                         'best_group': best['group']})
        mlflow.log_metrics({f'best_{key}': value for key, value in best['values'].items()})
        table = {
            'pos': list(range(1, len(ranked) + 1)),
            'group': [c['group'] for c in ranked],
            'model_id': [c['model_id'] for c in ranked],
            'fold': [c['fold'] for c in ranked],
            'wins': [c['wins'] for c in ranked],
            'mean_rank': [c['mean_rank'] for c in ranked],
            **{key: [c['values'][key] for c in ranked] for key in best['values']},
        }
        mlflow.log_table(table, "verdict.json")

    def log_final(self, final, values, rows, holdout):
        """A --final model on the holdout; `rows` are its deltas against its group's folds."""
        mlflow = self.mlflow
        info = final['info']
        tags = {**self._eval_tags(holdout), 'level': 'final', 'model_id': final['id'],
                'group': info['group'], 'weights': weights_sha(final['weights'])}
        with self._child(f"{final['id']} [{tags['eval_set']}]", tags):
            mlflow.log_params({'stop_epoch': info['stop_epoch'],
                               'data_from': info['data_from'],
                               'train_images': len(final['images'])})
            mlflow.log_metrics(values)
            for row in rows:
                mlflow.log_metrics({f"{row['metric']}_delta": row['delta'],
                                    f"{row['metric']}_rank": row['rank']})


def open_tracker(args, run_name, params):
    """MlflowTracker when --mlflow was given, NoTracker otherwise."""
    if args.mlflow is None:
        return NoTracker()
    return MlflowTracker(args.mlflow, args.mlflow_experiment, run_name, params)

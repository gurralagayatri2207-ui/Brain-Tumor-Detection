"""Rank runs using validation scores alone. Optionally record aggregate metrics in MLflow."""
import argparse
import json
from pathlib import Path


def compare(runs, track=False):
    results = []
    cohort = None
    for run in runs:
        meta = json.loads((run / 'run.json').read_text())
        if cohort is not None and cohort != meta['manifest_hash']:
            raise ValueError('Different manifests')
        cohort = meta['manifest_hash']
        m = json.loads((run / 'validation/metrics.json').read_text())
        metrics = dict(val_accuracy=m['accuracy'], val_macro_f1=m['macro']['f1-score'],
                       val_ece=m['ece'])
        if track:
            import mlflow
            with mlflow.start_run(run_name=run.name):
                mlflow.log_params({k:v for k,v in meta.items() if k not in ('root','run','manifest')})
                mlflow.log_param('checkpoint_sha256', m['checkpoint_sha256'])
                mlflow.log_metrics(metrics)
        results.append(dict(run=str(run), **metrics))
    return sorted(results, key=lambda x: -x['val_macro_f1'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--mlflow', action='store_true')
    args = parser.parse_args()
    print(json.dumps(compare(args.runs, args.mlflow), indent=2))

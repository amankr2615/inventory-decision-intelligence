"""Execute Module 03, validate fresh artifacts, and optionally track in MLflow."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
OUT = ROOT / 'outputs/reports'
FIG = ROOT / 'outputs/figures'
MODELS = ROOT / 'outputs/models/M03'
NOTEBOOK = ROOT / 'notebooks/03_demand_forecasting.ipynb'
EXECUTED = OUT / 'M03_executed.ipynb'
SUMMARY = OUT / 'M03_execution_summary.json'
REPORTS = ['data_summary', 'imputation', 'leakage_audit', 'tuning', 'quantile_crossing', 'leaderboard', 'gap_conditional', 'horizon_metrics', 'quantile_metrics', 'censoring_bias']
INPUTS = [DATA / 'inventory_observable.parquet', DATA / 'inventory_simulation_truth.parquet']
ARTIFACTS = [OUT / f'M03_{n}.csv' for n in REPORTS] + [FIG / f'M03_{n}.png' for n in ['leaderboard','gap_conditional','quantiles']] + [MODELS / f'{n}.txt' for n in ['raw','corrected','p10','p50','p90']] + [MODELS / 'features.json', DATA / 'M03_rolling_forecasts.parquet', DATA / 'M03_daily_forecasts.parquet', SUMMARY]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def execute(kernel):
    nb = nbformat.read(NOTEBOOK, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    try:
        NotebookClient(nb, timeout=3600, kernel_name=kernel, allow_errors=False,
                       resources={'metadata': {'path': str(ROOT)}}).execute()
    finally:
        nbformat.write(nb, EXECUTED)


def validate(start):
    for path in ARTIFACTS:
        require(path.is_file() and path.stat().st_size > 0, f'Missing/empty artifact: {path}')
        require(path.stat().st_mtime >= start - 1, f'Stale artifact: {path}')
    tables = {n: pd.read_csv(OUT / f'M03_{n}.csv') for n in REPORTS}
    require(all(not t.empty for t in tables.values()), 'Empty report')
    summary = json.loads(SUMMARY.read_text())
    require(summary['status'] == 'PASS', 'Notebook validation failed')
    require(summary['reports'] == 10 and summary['figures'] == 3, 'Unexpected artifact counts')
    for name, count, keys in [('rolling',672000,['sku_id','origin','horizon']), ('daily',352000,['sku_id','target_day'])]:
        frame = pd.read_parquet(DATA / f'M03_{name}_forecasts.parquet')
        require(len(frame) == count and not frame.duplicated(keys).any(), f'Invalid {name} forecast keys/count')
        q = frame[['p10','p50','p90']].to_numpy()
        require(np.isfinite(q).all() and (q >= 0).all() and (np.diff(q,axis=1) >= 0).all(), f'Invalid {name} quantiles')
        require((frame.target_day-frame.origin+1 == frame.horizon).all(), 'Invalid horizon alignment')
        require(((frame.split.eq('validation') & frame.target_day.between(510,619)) | (frame.split.eq('test') & frame.target_day.between(620,729))).all(), 'Invalid split')
        if name == 'daily':
            require((frame.residual_available_day == frame.target_day+1).all(), 'Invalid residual availability')
    return summary, tables


def track(summary, tables):
    import mlflow
    mlflow.set_tracking_uri('http://127.0.0.1:5001')
    mlflow.set_experiment('eizen_inventory_intelligence')
    with mlflow.start_run(run_name='M03_demand_forecasting') as run:
        mlflow.set_tags({'module':'03','stage':'demand_forecasting','evaluation':'M5-derived simulation proxy'})
        mlflow.log_params({'seed':42,'skus':1600,'days':730,'horizon':14,'stride':7,'threads':4,'features':30,'best_trial':summary['best_validation_trial'], **summary['sha256']})
        metrics = {'execution_seconds':summary['execution_seconds'],'reports':10,'figures':3,'test_forecasts':summary['test_forecasts'],'daily_forecasts':summary['daily_forecasts']}
        for name, table in tables.items():
            for i, row in table.iterrows():
                for col in table.select_dtypes(include='number').columns:
                    value = float(row[col])
                    if np.isfinite(value):
                        metrics[f'{name}.{i}.{col}'] = value
        mlflow.log_metrics(metrics)
        for path in ARTIFACTS:
            if path != SUMMARY:
                mlflow.log_artifact(str(path), artifact_path=str(path.parent.relative_to(ROOT)))
        mlflow.log_artifact(str(EXECUTED), artifact_path='notebooks')
        for path in [ROOT/'docs/MODULE_03.md', ROOT/'LIMITATIONS.md']:
            if path.is_file():
                mlflow.log_artifact(str(path), artifact_path='docs')
        summary.update(mlflow_run_id=run.info.run_id, mlflow_status='FINISHED', logged_metrics=len(metrics))
        SUMMARY.write_text(json.dumps(summary,indent=2))
        mlflow.log_artifact(str(SUMMARY), artifact_path='outputs/reports')
    return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mlflow', action='store_true')
    parser.add_argument('--kernel', default='python3')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for path in [NOTEBOOK, *INPUTS]:
        require(path.is_file(), f'Missing input: {path}')
    print('MODULE 03 — DEMAND FORECASTING', flush=True)
    print('Executing notebook using a fresh kernel...', flush=True)
    start = time.time()
    execute(args.kernel)
    summary, tables = validate(start)
    summary.update(runner_seconds=time.time()-start, mlflow_status='SKIPPED', sha256={p.name:digest(p) for p in [NOTEBOOK,*INPUTS]})
    SUMMARY.write_text(json.dumps(summary,indent=2))
    if args.mlflow:
        try:
            print('MLflow run ID:', track(summary,tables))
        except Exception as exc:
            summary.update(mlflow_status='FAILED', mlflow_error=str(exc))
            SUMMARY.write_text(json.dumps(summary,indent=2))
            raise
    print(json.dumps(summary,indent=2))
    print('MODULE 03 — FINAL VALIDATION: PASS')


if __name__ == '__main__':
    main()

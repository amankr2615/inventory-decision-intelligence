"""Scenario arithmetic, not a production benchmark."""
import argparse
import hashlib
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def estimate(stores=2000, skus=40000, horizons=14, rate=10000,
             workers=64, hourly=0.50, solve_seconds=60, solver_slots=100):
    # Rates and prices are explicit planning assumptions.
    if min(stores, skus, horizons, rate, workers, solver_slots) <= 0:
        raise ValueError('Positive scale and throughput required')
    rows = stores * skus
    predictions = rows * horizons
    worker_hours = predictions / rate / 3600
    solver_hours = stores * solve_seconds / 3600
    return dict(stores=stores, skus=skus, scoring_rows=rows,
                predictions=predictions, history_rows=rows * 730,
                prediction_gb=predictions * 64 / 1e9,
                inference_worker_hours=worker_hours,
                inference_minutes=worker_hours * 60 / workers,
                solver_minutes=math.ceil(stores / solver_slots) * solve_seconds / 60,
                compute_usd=hourly * (worker_hours + solver_hours))


def write_csv(path, rows):
    # Preserve explicit schemas and provenance in portable reports.
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def integrate(root):
    # Read completed upstream artifacts; never rerun training or optimization.
    from src.config_loader import load_config
    config = load_config(root / 'config.json')
    out = root / 'outputs/reports'
    sources = {'M00': root / 'config.json', 'M01': out / 'M01_final_summary.json',
               'M02': out / 'M02_Q10_selection.csv',
               **{f'M{i:02}': out / f'M{i:02}_execution_summary.json' for i in range(3, 7)}}
    audit, metrics = [], []
    for module, path in sources.items():
        # Fail explicitly on missing or unreadable inputs.
        raw = path.read_bytes()
        audit.append(dict(module=module, path=str(path.relative_to(root)),
                          sha256=hashlib.sha256(raw).hexdigest(), status='READ'))
        if module == 'M00':
            payload = config['parameters']
        elif path.suffix == '.csv':
            with path.open(newline='') as f:
                payload = {'selection_rows': list(csv.DictReader(f))}
        else:
            payload = json.loads(raw)
            if payload.get('status') not in (None, 'PASS'):
                raise ValueError(f'{module}: upstream status not PASS')
            if module == 'M01' and not all(payload.get('validation', {}).values()):
                raise ValueError('M01 validation failed')
        for key, value in payload.items():
            metrics.append(dict(module=module, metric=key, value=json.dumps(value),
                                evidence='configuration' if module == 'M00' else 'upstream reported',
                                source=str(path.relative_to(root))))
    return audit, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mlflow', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'outputs/reports'
    out.mkdir(parents=True, exist_ok=True)
    audit, metrics = integrate(ROOT)
    scenarios = [dict(scenario=name, **estimate(rate=rate, solve_seconds=seconds))
                 for name, rate, seconds in [('slow', 2500, 120), ('base', 10000, 60), ('fast', 20000, 30)]]
    base = scenarios[1]
    costs = [dict(component='inference', usd_day=base['inference_worker_hours']*.5, evidence='projection'),
             dict(component='solver', usd_day=2000/60*.5, evidence='projection'),
             dict(component='unallocated_budget', usd_day=500-base['compute_usd'], evidence='budget headroom, not estimated cost')]
    exploration = [dict(epsilon=e, optional_slots_per_store=60, counts_chain_day=2000*60*e,
                        incremental_direct_labour_usd=2000*60*e*2.15*18/60,
                        evidence='illustrative; optional capacity not established') for e in [.01,.05,.1]]
    reports = {'scale_scenarios': scenarios, 'upstream_metrics': metrics,
               'integration_audit': audit, 'cost_breakdown': costs, 'exploration_budget': exploration}
    for name, rows in reports.items():
        write_csv(out / f'M07_{name}.csv', rows)
    summary = dict(status='PASS', evidence='assumption-based projection', **base,
                   upstream_artifacts=len(audit), mlflow_status='SKIPPED')
    path = out / 'M07_execution_summary.json'
    if args.mlflow:
        import mlflow
        mlflow.set_tracking_uri('http://127.0.0.1:5001')
        mlflow.set_experiment('eizen_inventory_intelligence')
        with mlflow.start_run(run_name='M07_scale_system_design') as run:
            mlflow.set_tag('evidence', 'assumption-based projection')
            mlflow.log_params({'stores': 2000, 'skus': 40000, 'horizons': 14,
                               'rate': 10000, 'workers': 64, 'hourly_usd': .5})
            mlflow.log_metrics({f'projected_{k}': v for k,v in base.items() if isinstance(v,(int,float))})
            for name in reports:
                mlflow.log_artifact(str(out / f'M07_{name}.csv'))
            mlflow.log_artifact(str(ROOT / 'docs/MODULE_07.md'))
            summary.update(mlflow_status='FINISHED', run_id=run.info.run_id)
            path.write_text(json.dumps(summary, indent=2))
            mlflow.log_artifact(str(path))
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

"""Read-only dashboard integration and fast scenario calculations."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'outputs/reports'
DATA = ROOT / 'data/processed'
REQUIRED = [REPORTS / f for f in ['M01_final_summary.json','M02_Q10_selection.csv','M03_leaderboard.csv','M04_leaderboard.csv','M05_execution_summary.json','M06_count_plan.csv','M07_execution_summary.json']] + [ROOT/'config.json', DATA/'M05_planning_values.parquet']


def scenario(frame, hours, threshold, recovery, rate, base_recovery, setup=4):
    """Optional day-one portfolio; threshold is a score cutoff, not relabeling."""
    f = frame.loc[frame.target_day.eq(frame.target_day.min())].copy().reset_index(drop=True)
    f['net'] = (f.positive_benefit + f.negative_benefit) * recovery / base_recovery
    f.loc[f.discrepancy_state_stale.astype(bool), 'net'] = 0
    f['net'] -= f.count_minutes * rate / 60 + f.false_positive_cost
    f = f.loc[f.p_material.ge(threshold)].copy()
    loads = np.zeros(3); opened = set(); rows = []
    while len(f):
        extra = (~f.aisle_id.isin(opened)).astype(float) * setup
        duration = f.count_minutes + extra
        gain = f.net - extra * rate / 60
        w = int(loads.argmin())
        eligible = (duration <= hours*60/3-loads[w]+1e-9) & (gain > 0)
        if not eligible.any(): break
        i = (gain/duration).loc[eligible].idxmax()
        row = f.loc[i].to_dict(); row.update(associate=w+1,total_minutes=float(duration[i]),scenario_value=float(gain[i]))
        rows.append(row); loads[w] += duration[i]; opened.add(row['aisle_id']); f = f.drop(i)
    return pd.DataFrame(rows), float(loads.sum()), float(sum(r['scenario_value'] for r in rows))


def audit(mlflow_enabled=False):
    """Check real input availability; do not rerun training."""
    missing = [str(p.relative_to(ROOT)) for p in REQUIRED if not p.is_file()]
    if missing: raise FileNotFoundError(missing)
    from src.config_loader import load_parameters
    p = load_parameters()
    f = pd.read_parquet(DATA/'M05_planning_values.parquet')
    plan, minutes, value = scenario(f,4,.5,.7,18,p['count_recovery_effectiveness'])
    assert minutes <= 240+1e-8
    result = dict(status='PASS',required_artifacts=len(REQUIRED),scenario_counts=len(plan),scenario_minutes=minutes,scenario_value=value,mlflow_status='NOT_REQUESTED')
    if mlflow_enabled:
        import mlflow
        mlflow.set_tracking_uri('http://127.0.0.1:5001'); mlflow.set_experiment('eizen_inventory_intelligence')
        with mlflow.start_run(run_name='M08_application_integration') as run:
            mlflow.log_metrics({'scenario_counts':len(plan),'scenario_minutes':minutes,'scenario_value':value,'required_artifacts':len(REQUIRED)})
            mlflow.log_artifact(str(ROOT/'app.py')); mlflow.log_artifact(str(ROOT/'src/module08.py'))
            figure=ROOT/'outputs/figures/M07_production_architecture.png'
            if figure.exists(): mlflow.log_artifact(str(figure),artifact_path='upstream_architecture')
            result.update(mlflow_status='FINISHED',run_id=run.info.run_id)
    (REPORTS/'M08_execution_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--mlflow',action='store_true'); audit(parser.parse_args().mlflow)

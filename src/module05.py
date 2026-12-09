"""Economic valuation of inventory count candidates; no model retraining."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from src.config_loader import load_parameters
from src.module05_demand import align, FrozenDemand, KEYS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
OUT = ROOT / 'outputs/reports'


def value(frame, p):
    """Vectorized scenario value, with unconditional magnitude used once."""
    x = frame.copy()
    # Material conditional magnitude is approximated by allocating all signed
    # exposure to material events; nonmaterial exposure is not identifiable.
    pp, pn = x.p_positive, x.p_negative
    up = np.divide(x.expected_positive_units, pp, out=np.zeros(len(x)), where=pp > 1e-8)
    horizon = p['recoverable_disruption_duration']
    lost = np.minimum(x.expected_demand * horizon, up)
    x['positive_benefit'] = pp * p['positive_gap_lost_demand_probability'] * p['count_recovery_effectiveness'] * lost * x.sell_price * p['contribution_margin_fraction'] * (1-p['substitution_probability']*p['substitute_margin_recovery'])
    # Negative magnitude is already probability weighted; cap conditional excess.
    un = np.minimum(x.expected_negative_units, pn*p['excess_units_prevented'])
    cost = x.sell_price*p['acquisition_cost_fraction']
    x['negative_benefit'] = un*p['negative_gap_excess_order_probability']*p['count_recovery_effectiveness']*(cost*p['annual_carrying_rate']*p['excess_inventory_exposure']/365 + cost*p['spoilage_probability'] + x.sell_price*p['markdown_probability']*p['markdown_loss_fraction'])
    x['labour_cost'] = x.count_minutes*p['hourly_labour_cost']/60
    x['false_positive_cost'] = x.p_nonmaterial*p['unnecessary_count_penalty']
    x['expected_net_value'] = x.positive_benefit+x.negative_benefit-x.labour_cost-x.false_positive_cost
    x['value_density'] = x.expected_net_value/x.count_minutes
    return x


def greedy(frame, p, score='expected_net_value', marginal=False):
    """Select feasible optional counts; charge setup once per aisle."""
    remaining = frame.copy().reset_index(drop=True)
    selected, aisles, minutes = [], set(), 0.
    setup = p['aisle_setup_duration']
    while len(remaining):
        extra = (~remaining.aisle_id.isin(aisles)).astype(float)*setup
        duration = remaining.count_minutes+extra
        gain = remaining.expected_net_value-extra*p['hourly_labour_cost']/60
        rank = gain/duration if marginal else remaining[score]
        feasible = duration <= p['daily_labour_capacity']-minutes+1e-9
        if marginal:
            feasible &= gain > 0
        if not feasible.any():
            break
        i = rank[feasible].idxmax()
        selected.append(remaining.loc[i].to_dict())
        minutes += duration.loc[i]
        aisles.add(remaining.loc[i,'aisle_id'])
        remaining = remaining.drop(i)
    result = pd.DataFrame(selected, columns=frame.columns)
    return result, minutes, len(aisles)


def run(mlflow_enabled=False):
    """Generate retrospective and future economic coefficients and audits."""
    p = load_parameters()
    OUT.mkdir(parents=True, exist_ok=True)
    obs = pd.read_parquet(DATA/'inventory_observable.parquet')
    master = pd.read_parquet(DATA/'sku_master.parquet')[['sku_id','category','aisle_id','abc_class','count_minutes','demand_pattern']]
    hist = obs.sort_values(['sku_id','day_index']).copy()
    # Historical decision state is pre-count; planning compliance is post-count.
    hist['last_count'] = hist.day_index.where(hist.count_performed).groupby(hist.sku_id).ffill()
    hist['last_count_pre'] = hist.groupby('sku_id').last_count.shift(1)
    context = hist[['sku_id','day_index','sell_price','last_count','last_count_pre','count_performed']].rename(columns={'day_index':'origin_day'})
    forecasts = pd.read_parquet(DATA/'M03_rolling_forecasts.parquet', columns=['sku_id','origin','target_day','LightGBM_corrected'])
    engine = FrozenDemand(obs, ROOT/'outputs/models/M03')

    # Verify feature reproduction against saved forecasts before new inference.
    reference = forecasts.loc[forecasts.origin.eq(620) & forecasts.target_day.eq(620)].copy()
    reference['origin_day'] = reference.origin-1
    check = engine.predict(reference[KEYS]).merge(reference[KEYS+['LightGBM_corrected']],on=KEYS,validate='one_to_one')
    assert len(check)==1600
    assert np.allclose(check.expected_demand,check.LightGBM_corrected,rtol=1e-5,atol=1e-5), 'Frozen model parity failed'

    def integrate(name, planning=False):
        x = pd.read_parquet(DATA/name)
        if planning:
            x = x.loc[x.horizon<=7].copy()
        n = len(x)
        x = x.merge(master,on='sku_id',validate='many_to_one').merge(context,on=['sku_id','origin_day'],validate='many_to_one')
        assert len(x)==n
        x = align(x,forecasts)
        missing = x.expected_demand.isna()
        x['demand_source'] = np.where(missing,'M03_frozen_inference','M03_asof')
        if missing.any():
            new = engine.predict(x.loc[missing,KEYS])
            x = x.merge(new.rename(columns={'expected_demand':'new_demand'}),on=KEYS,how='left',validate='one_to_one')
            x['expected_demand'] = x.expected_demand.fillna(x.new_demand)
            x = x.drop(columns='new_demand')
            x.loc[missing,'forecast_cutoff'] = x.loc[missing,'origin_day']
        x['forecast_age'] = x.origin_day-x.forecast_cutoff
        x['future_covariate_scenario'] = planning
        assert len(x)==n and not x.duplicated(KEYS).any()
        assert np.isfinite(x.expected_demand).all() and x.expected_demand.ge(0).all()
        assert x.forecast_age.ge(0).all()
        if not planning:
            x['last_count'] = x.last_count_pre
        x['count_deadline'] = x.last_count.fillna(-1)+p['max_recount_interval']
        x['days_since_last_count'] = x.origin_day-x.last_count.fillna(-1)
        x['discrepancy_state_stale'] = planning & x.count_performed
        assert (x.target_day-x.origin_day==x.horizon).all()
        return value(x,p)
    test = integrate('M04_discrepancy_predictions.parquet')
    plan = integrate('M04_planning_predictions.parquet',planning=True)
    assert len(test)==266310
    assert (test.demand_source=='M03_asof').sum()==249845
    assert (test.demand_source=='M03_frozen_inference').sum()==16465
    assert (plan.demand_source=='M03_frozen_inference').all()
    audit = plan.loc[plan.horizon.eq(1)].copy()
    due = audit.loc[audit.count_deadline.le(730)]
    minimum_minutes = due.count_minutes.sum()+due.aisle_id.nunique()*p['aisle_setup_duration']
    pd.DataFrame([dict(due_day_730=len(due),required_minutes=minimum_minutes,capacity=p['daily_labour_capacity'],inherited_infeasible=minimum_minutes>p['daily_labour_capacity'],stale_discrepancy_skus=int(audit.discrepancy_state_stale.sum()))]).to_csv(OUT/'M05_compliance_audit.csv',index=False)
    plan['planning_day'] = plan.horizon
    # Scenario intervals are not calibrated predictive intervals.
    for label, factor in [('lower',.7),('upper',1.3)]:
        plan['value_'+label] = factor*(plan.positive_benefit+plan.negative_benefit)-plan.labour_cost-plan.false_positive_cost
    assert len(plan)==11200 and not plan.duplicated(['sku_id','planning_day']).any()
    for x in (test,plan):
        assert np.isfinite(x.expected_net_value).all()
        assert np.allclose(x.expected_net_value,x.positive_benefit+x.negative_benefit-x.labour_cost-x.false_positive_cost)
    test.to_parquet(DATA/'M05_economic_values.parquet',index=False)
    plan.to_parquet(DATA/'M05_planning_values.parquet',index=False)
    # Compare policies on identical retrospective conditional candidate sets.
    truth = pd.read_parquet(DATA/'inventory_simulation_truth.parquet',columns=['sku_id','day_index','pre_count_gap','material_gap']).rename(columns={'day_index':'target_day'})
    evaluation = test.query('horizon == 1').merge(truth,on=['sku_id','target_day'],validate='one_to_one')
    rng = np.random.default_rng(42)
    reports=[]
    for day,g in evaluation.groupby('target_day'):
        g=g.copy(); g['random']=rng.random(len(g)); g['abc']=g.abc_class.map({'A':3,'B':2,'C':1}); g['magnitude']=g.expected_positive_units+g.expected_negative_units
        for score in ['random','abc','p_material','magnitude','expected_net_value','value_density','aisle_aware']:
            s,m,a=greedy(g,p,score,marginal=score=='aisle_aware')
            reports.append(dict(day=int(day),policy=score,counts=len(s),minutes=m,precision=s.material_gap.mean() if len(s) else 0,expected_value=s.expected_net_value.sum()-a*p['aisle_setup_duration']*p['hourly_labour_cost']/60,discrepancy_exposure=(s.pre_count_gap.abs()*s.sell_price).sum()))
    pd.DataFrame(reports).to_csv(OUT/'M05_policy_comparison.csv',index=False)
    # Recompute values under parameter perturbations, retaining negative candidates.
    sensitivity=[]
    for key in ['count_recovery_effectiveness','substitution_probability','hourly_labour_cost','contribution_margin_fraction','recoverable_disruption_duration','annual_carrying_rate']:
        for factor in [.8,1.,1.2]:
            q=dict(p); q[key]=p[key]*factor
            if key in ['count_recovery_effectiveness','substitution_probability','contribution_margin_fraction']: q[key]=min(1,q[key])
            v=value(plan,q); sensitivity.append(dict(parameter=key,factor=factor,positive_candidates=int((v.expected_net_value>0).sum()),total_positive_value=v.expected_net_value.clip(lower=0).sum()))
    pd.DataFrame(sensitivity).to_csv(OUT/'M05_sensitivity.csv',index=False)
    plan.groupby(['category','demand_pattern'],observed=True).expected_net_value.agg(['mean','count']).to_csv(OUT/'M05_category_economics.csv')
    # Explicit counterexample: second same-aisle count avoids setup cost.
    setup_cost=p['aisle_setup_duration']*p['hourly_labour_cost']/60
    pd.DataFrame([{'component':'shared_setup','marginal_empty':-setup_cost,'marginal_aisle_open':0.,'submodular':False}]).to_csv(OUT/'M05_submodularity_audit.csv',index=False)
    summary={'status':'PASS','planning_rows':len(plan),'test_rows':len(test),'historical_asof_matches':int((test.demand_source=='M03_asof').sum()),'historical_new_inference':int((test.demand_source=='M03_frozen_inference').sum()),'future_demand':'M03_frozen_inference','forecast_parity':'PASS','stale_discrepancy_skus':int(audit.discrepancy_state_stale.sum()),'inherited_infeasible':bool(minimum_minutes>p['daily_labour_capacity']),'mlflow_status':'SKIPPED'}
    if mlflow_enabled:
        import mlflow
        mlflow.set_tracking_uri('http://127.0.0.1:5001'); mlflow.set_experiment('eizen_inventory_intelligence')
        with mlflow.start_run(run_name='M05_economic_valuation') as r:
            mlflow.log_params({'future_demand':summary['future_demand'],'seed':42}); mlflow.log_metrics({'planning_rows':len(plan),'test_rows':len(test)})
            for path in OUT.glob('M05_*.csv'): mlflow.log_artifact(str(path))
            summary.update(mlflow_status='FINISHED',run_id=r.info.run_id)
    (OUT/'M05_execution_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2)); return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--mlflow',action='store_true'); run(parser.parse_args().mlflow)

"""Inventory intelligence reviewer application; no training on startup."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve, average_precision_score
from src.module08 import scenario, ROOT, REPORTS, DATA

st.set_page_config(page_title='Inventory Intelligence',layout='wide')
st.title('Inventory Intelligence | Decision Support')
st.caption('M5-derived simulated store • 1,600 SKUs • 730 days • estimated, not realized, economics')

# Cache immutable experiment artifacts; missing files remain visible.
@st.cache_data
def read(path, stamp):
    p=Path(path)
    if p.suffix=='.csv': return pd.read_csv(p)
    if p.suffix=='.parquet': return pd.read_parquet(p)
    return p.read_text()

def load(p):
    if not p.exists(): st.warning(f'Missing artifact: {p.relative_to(ROOT)}'); return None
    return read(str(p),p.stat().st_mtime_ns)

def report(name):
    f=load(REPORTS/(name+'.csv'))
    if f is not None: st.dataframe(f,width="stretch",hide_index=True)
    return f

def doc(name):
    s=load(ROOT/name)
    if s is not None: st.markdown(s)

def figure(name):
    p=ROOT/'outputs/figures'/name
    if p.exists(): st.image(str(p), caption=f'Saved experiment figure: {p.stem.replace(chr(95), chr(32))}. Original axis labels and legends are embedded in the image.')
    else: st.caption(f'Figure unavailable: {name}')

config=json.loads((ROOT/'config.json').read_text())['parameters']
with st.sidebar:
    st.header('Evidence and limitations')
    st.warning('Simulation only. Strict initial 90-day compliance is infeasible. Production scale is projected.')
    with st.expander('Full limitations'): doc('LIMITATIONS.md')
    st.link_button('Local MLflow experiment','http://127.0.0.1:5001/#/experiments/1')
    for m in ['03','04','05','06','07','08']:
        p=REPORTS/f'M{m}_execution_summary.json'
        if p.exists():
            x=json.loads(p.read_text()); rid=x.get('run_id')
            if rid: st.markdown(f'[M{m} run](http://127.0.0.1:5001/#/experiments/1/runs/{rid})')

# Radio navigation avoids computing every tab on each interaction.
page=st.radio('Module', ['Problem','Data','Statistics','Forecasting','Gap prediction','Optimisation','What-if','Scale','Results'],horizontal=True)
if page=='Problem':
    st.header('The shelf is empty. The system disagrees.')
    st.markdown('**Gap:** book inventory − physical inventory. **Decision:** prioritize counts by expected incremental value subject to labour and compliance.')
    st.markdown('**Value tree:** recovered contribution + avoided excess inventory cost − count labour − false-positive cost − aisle setup. **KPIs:** compliance → economic value → operational precision → predictive calibration.')
    with st.expander('Problem formulation'): doc('PROBLEM.md')
    p=ROOT/'assumptions_register.csv'
    if not p.exists(): p=ROOT/'docs/assumptions_register.csv'
    a=load(p)
    if a is not None: st.dataframe(a)
elif page=='Data':
    st.header('Data and simulator')
    st.caption('SKU = stock keeping unit; day index = simulation day, not a calendar date. Inventory and sales quantities are measured in units. DSD = direct store delivery; POS = point of sale.')
    f=load(DATA/'inventory_observable.parquet')
    if f is not None: st.dataframe(f.head(100))
    report('M01_final_metrics'); report('M01_mechanism_summary')
    st.subheader('Mechanism scenario controls')
    theft=st.slider('Theft rate multiplier',0.,3.,1.,.1)
    scan=st.slider('Mis-scan rate multiplier',0.,3.,1.,.1)
    dsd=st.slider('DSD exposure share (illustrative)',0.,1.,.3,.05)
    rates=load(REPORTS/'M01_category_event_rates.csv')
    if rates is not None:
        rates=rates.copy(); rates['theft_rate']*=theft; rates['pos_rate']*=scan; rates['vendor_rate']*=dsd
        st.dataframe(rates); st.caption('Live rate-table scenario only; DSD share scales vendor exposure. Does not replay inventory or retrain models.')
    with st.expander('Data dictionary'): doc('data_dictionary.md')
elif page=='Statistics':
    st.header('Statistical foundations')
    st.caption('ADI = average inter-demand interval (days); CV² = squared coefficient of variation (dimensionless). MASE = mean absolute scaled error; RMSSE = root mean squared scaled error; IPW = inverse probability weighting; ARL = average run length (observations).')
    figure('03_demand_classification.png')
    files=sorted(REPORTS.glob('M02_Q*.csv'))
    if files:
        selected=st.selectbox('Statistical experiment',files,format_func=lambda p:p.stem)
        st.dataframe(load(selected))
    for name in ['M02_Q01_likelihood','M02_Q04_censoring','M02_Q10_selection']: report(name)
elif page=='Forecasting':
    st.header('Demand forecasting'); st.caption('MAE = mean absolute error; RMSE = root mean squared error (both in demand units/day). Bias = mean prediction minus observed target; negative indicates underprediction. Pinball loss evaluates quantile forecasts; lower is better.'); report('M03_leaderboard'); report('M03_censoring_bias'); report('M03_quantile_metrics')
    f=load(DATA/'M03_rolling_forecasts.parquet')
    if f is not None:
        f=f[f.split.eq('test')]; sku=st.selectbox('SKU (stock keeping unit)',sorted(f.sku_id.unique())); f=f[f.sku_id.eq(sku)]; origin=st.selectbox('Forecast origin (first target day)',sorted(f.origin.unique())); f=f[f.origin.eq(origin)].sort_values('target_day')
        if {'p10','p50','p90'}.issubset(f):
            # Quantile bounds and median share the same target-day axis.
            fig = go.Figure()
            for col, name, color, fill in [('p90','P90 — upper quantile','#2563eb',None),('p10','P10 — lower quantile','#60a5fa','tonexty'),('p50','P50 — median','#dc2626',None)]:
                fig.add_scatter(x=f.target_day, y=f[col], name=name, mode='lines+markers', line=dict(color=color), fill=fill, hovertemplate='Target day %{x}<br>Demand %{y:.2f} units/day')
            fig.update_layout(title='14-day probabilistic demand forecast', xaxis_title='Forecast target day (simulation index)', yaxis_title='Predicted demand (units/day)')
            st.plotly_chart(fig, width='stretch')
            st.caption('P10 = 10th percentile; P50 = 50th percentile (median); P90 = 90th percentile. These are predictive demand quantiles, not classification probabilities. The shaded P10–P90 band is a nominal 80% prediction interval, not a confidence interval for the mean.')
            metrics = load(REPORTS/'M03_quantile_metrics.csv')
            if metrics is not None and {'segment','coverage_80'}.issubset(metrics):
                overall = metrics.loc[metrics.segment.eq('all'),'coverage_80']
                if len(overall): st.caption(f'Overall retrospective interval coverage: {overall.iloc[0]:.2%} (nominal 80%).')
elif page=='Gap prediction':
    st.header('Discrepancy prediction')
    st.caption('G = book inventory − physical inventory (units). Material gap: |G| ≥ 3 units OR |G| × unit price ≥ $10. Positive class includes both material positive and negative gaps.')
    st.caption('PR-AUC = area under the precision–recall curve (average precision convention in the benchmark); ROC-AUC = area under the receiver operating characteristic curve. Brier score = mean squared probability error; log loss = negative log likelihood. IPW = inverse probability weighting.')
    leaderboard = load(REPORTS/'M04_leaderboard.csv')
    if leaderboard is not None:
        ranked = leaderboard.sort_values('PR_AUC', ascending=False)
        best = ranked.iloc[0]
        operational = ranked[ranked.model.eq('lightgbm_ipw_calibrated')]
        c = st.columns(2)
        c[0].metric(f'Best benchmark: {best.model}', f'{best.PR_AUC:.4f}', help='PR-AUC; higher is better')
        if len(operational): c[1].metric('Operational: calibrated IPW LightGBM', f'{operational.iloc[0].PR_AUC:.4f}')
        styled = ranked.style.highlight_max(subset=['PR_AUC','ROC_AUC'], color='#d1fae5').highlight_min(subset=['Brier','log_loss'], color='#d1fae5').format(precision=4)
        st.dataframe(styled, hide_index=True, width='stretch')
        st.caption('Green highlights best metric values. PR-AUC and ROC-AUC: higher is better; Brier and log loss: lower is better. Operational IPW model addresses selective count labels under the simulated propensity assumptions.')
        colors = ['#16a34a' if m == best.model else '#2563eb' if m == 'lightgbm_ipw_calibrated' else '#94a3b8' for m in ranked.model]
        fig = go.Figure(go.Bar(x=ranked.PR_AUC,y=ranked.model,orientation='h',marker_color=colors,hovertemplate='%{y}<br>PR-AUC %{x:.4f}'))
        fig.update_layout(title='Model comparison by PR-AUC',xaxis_title='PR-AUC',yaxis_title='Model',yaxis=dict(autorange='reversed'),xaxis=dict(range=[0,1]),height=max(400,28*len(ranked)))
        st.plotly_chart(fig,width='stretch')
        st.caption('Green = highest benchmark PR-AUC; blue = selected operational model; grey = other models. AP is average precision, not trapezoidal PR integration.')
    st.subheader('Performance by forecast horizon'); st.caption('Horizon h = target day − forecast origin day (days).'); report('M04_horizon_metrics'); st.subheader('Capacity-constrained evaluation'); st.caption('Precision = fraction of selected counts with a material gap; exposure is not realized profit.'); report('M04_capacity_metrics')
    pred=load(DATA/'M04_discrepancy_predictions.parquet'); truth=load(DATA/'inventory_simulation_truth.parquet')
    if pred is not None and truth is not None and truth.duplicated(['sku_id','day_index']).any():
        st.error('Cannot evaluate curves: duplicate SKU-day truth keys.')
    elif pred is not None and truth is not None:
        # Require complete, unique label matches and valid probabilities.
        f=pred.merge(truth[['sku_id','day_index','material_gap']],left_on=['sku_id','target_day'],right_on=['sku_id','day_index'],how='left',validate='many_to_one')
        if f.material_gap.isin([0,1]).all() and f.p_material.between(0,1).all() and f.material_gap.nunique()==2:
            y=f.material_gap.astype(int); p=f.p_material
            precision,recall,thresholds=precision_recall_curve(y,p)
            ap=average_precision_score(y,p); prevalence=y.mean()
            fig=go.Figure(go.Scatter(x=recall,y=precision,name='Operational model',customdata=np.r_[thresholds,np.nan],hovertemplate='Recall %{x:.3f}<br>Precision %{y:.3f}<br>Threshold %{customdata:.3f}'))
            fig.add_hline(y=prevalence,line_dash='dash',annotation_text=f'No-skill prevalence: {prevalence:.3f}')
            fig.update_layout(title=f'Precision–Recall — calibrated IPW LightGBM (AP={ap:.4f})',xaxis_title='Recall (TP / (TP + FN))',yaxis_title='Precision (TP / (TP + FP))',xaxis=dict(range=[0,1]),yaxis=dict(range=[0,1.02]))
            st.plotly_chart(fig,width='stretch')
            st.caption(f'TP = true positives; FP = false positives; FN = false negatives. Positive class: material discrepancy. Threshold = minimum predicted probability for a positive classification. Evaluated forecast rows: {len(f):,}. AP is average precision; repeated SKU-target pairs across forecast origins are retained.')
            f['bin']=pd.cut(p,np.linspace(0,1,11),include_lowest=True)
            cal=f.groupby('bin',observed=True).agg(predicted=('p_material','mean'),observed=('material_gap','mean'),n=('material_gap','size'))
            fig=go.Figure([go.Scatter(x=cal.predicted,y=cal.observed,name='Retrospective calibration',mode='lines+markers',customdata=cal.n,hovertemplate='Predicted %{x:.3f}<br>Observed %{y:.3f}<br>Rows %{customdata}'),go.Scatter(x=[0,1],y=[0,1],name='Perfect calibration',line=dict(dash='dash'))])
            fig.update_layout(title='Probability calibration — material discrepancy',xaxis_title='Mean predicted probability',yaxis_title='Observed positive fraction',xaxis=dict(range=[0,1]),yaxis=dict(range=[0,1],scaleanchor='x',scaleratio=1))
            st.plotly_chart(fig,width='stretch')
            st.caption('Ten equal-width probability bins; empty bins omitted. Both axes are fractions from 0 to 1; observed fraction = material-gap rows / all rows in each bin. Closer to the diagonal indicates better empirical calibration.')
        else: st.error('Cannot evaluate curves: missing/invalid labels, invalid probabilities or only one class.')
    st.info('TFT-lite attention and variable-selection weights were not exported; canonical TFT interpretation is unavailable.')
elif page=='Optimisation':
    st.header('Seven-day count plan'); st.caption('CP-SAT = constraint programming with satisfiability; MILP = mixed-integer linear programming. Labour is measured in associate-minutes, including aisle setup. Deadline and target day are simulation indices.'); st.warning('Recovery schedule, not strict on-time compliance. Only day one is committed.')
    f=load(REPORTS/'M06_count_plan.csv')
    if f is not None:
        day=st.selectbox('Planning day',sorted(f.target_day.unique())); a=st.multiselect('Associate',sorted(f.associate.unique()),default=sorted(f.associate.unique())); v=f[f.target_day.eq(day)&f.associate.isin(a)].sort_values(['associate','aisle_id','sku_id']); cols=[c for c in ['sku_id','aisle_id','associate','count_minutes','setup_minutes','total_minutes','p_material','expected_net_value','count_deadline','committed'] if c in v]; st.metric('Selected minutes',round(v.total_minutes.sum(),2)); st.dataframe(v[cols]); st.download_button('Download selected count plan',v.to_csv(index=False),'count_plan.csv'); st.subheader('Scheduled counts by aisle'); st.bar_chart(v.groupby('aisle_id').size(), x_label='Aisle identifier', y_label='Scheduled SKU counts (number)')
    report('M06_daily_summary'); report('M06_associate_workload'); report('M06_solver_comparison'); report('M06_sensitivity'); st.caption('Time-limited capacity sweep, not a certified Pareto frontier. Missed = unserved mandatory obligations (number); lateness = aggregate overdue obligation-days; solver gap = relative objective bound gap (fraction).')
elif page=='What-if':
    st.header('Live optional count portfolio')
    st.caption('Labour hours = total associate-hours/day across three associates. Recovery rate = fraction of modeled recoverable benefit; probability threshold = minimum p(material gap). Both are dimensionless fractions.')
    st.warning('Fast day-one optional heuristic; excludes mandatory compliance and category floors. Probability cutoff is not a new material-gap definition.')
    hours=st.slider('Daily labour hours',1.,8.,4.,.5); threshold=st.slider('Gap probability threshold',0.,1.,.5,.05); recovery=st.slider('Recovery rate',0.,1.,float(config['count_recovery_effectiveness']),.05); rate=st.slider('Hourly labour cost ($)',5.,40.,float(config['hourly_labour_cost']),1.)
    f=load(DATA/'M05_planning_values.parquet')
    if f is not None:
        args=(threshold,recovery,rate,config['count_recovery_effectiveness'],config['aisle_setup_duration']); plan,mins,val=scenario(f,hours,*args); c=st.columns(3); c[0].metric('Counts',len(plan)); c[1].metric('Minutes',round(mins,2)); c[2].metric('Estimated net value',f'${val:.2f}'); curve=pd.DataFrame([(h,scenario(f,h,*args)[2]) for h in [1,2,3,4,5,6,7,8]],columns=['hours','value']); st.subheader('Optional portfolio value versus labour capacity'); st.line_chart(curve.set_index('hours'), x_label='Daily labour capacity (associate-hours/day)', y_label='Expected net value ($/day)'); st.dataframe(plan); st.download_button('Download scenario',plan.to_csv(index=False),'scenario.csv')
elif page=='Scale':
    st.header('Implemented prototype — backend architecture')
    st.graphviz_chart('digraph {\n  rankdir=TB;\n  node [shape=box, style="rounded"];\n  {rank=same; m02; m04; m07;}\n  m02 [label="M00–M02\\nConfiguration, data, statistics"];\n  m04 [label="M03–M04\\nDemand and gap predictions"];\n  m07 [label="M05–M07\\nValuation, plans, scale projections"];\n  artifacts [label="Read-only artifact integration\\nParquet / CSV / JSON"];\n  backend [label="Module 08 backend\\nLive optional-count scenario engine"];\n  tracking [label="MLflow\\nExperiment tracking and audit"];\n  ui [label="Streamlit\\nNine reviewer sections"];\n  m02 -> artifacts; m04 -> artifacts; m07 -> artifacts;\n  artifacts -> backend; artifacts -> ui;\n  backend -> ui; backend -> tracking [label="CLI audit"];\n  tracking -> ui [style=dashed, label="Run links"];\n}')
    st.caption('Solid arrows: artifact and scenario flows. Dashed arrow: MLflow run links, not a live metrics API. No training on startup.')
    st.divider()
    st.header('2,000-store production design (proposed)'); st.caption('SKU = stock keeping unit; SLA = service-level agreement. Prediction rows include forecast horizons; worker-hours measure aggregate compute effort, while elapsed minutes measure wall-clock latency. USD costs are assumption-based compute projections, not measured bills.'); figure('M07_production_architecture.png'); report('M07_scale_scenarios'); report('M07_cost_breakdown'); report('M07_exploration_budget'); report('M07_integration_audit'); doc('docs/MODULE_07.md')
else:
    st.header('Decision outcomes')
    st.caption('All economic values are estimated in USD. Net value = expected recovered contribution + avoided inventory cost − labour − setup − false-positive cost. Value per labour hour = net value / (total associate-minutes / 60).')
    f=report('M06_policy_comparison')
    if f is not None:
        colors=['#2563eb' if x=='cp_sat' else '#94a3b8' for x in f.policy]
        fig=go.Figure(go.Bar(x=f.value_per_hour,y=f.policy,orientation='h',marker_color=colors,hovertemplate='%{y}<br>Expected net value $%{x:.2f}/hour'))
        fig.update_layout(title='Economic efficiency by count policy',xaxis_title='Expected net value ($/labour hour)',yaxis_title='Count prioritization policy')
        fig.add_vline(x=0,line_dash='dash')
        st.plotly_chart(fig,width='stretch')
        st.caption('Higher is better. Blue denotes selected CP-SAT, not the highest value per hour. Negative values reflect estimated recovery costs exceeding benefits.')
        st.subheader('Compliance and economic trade-off')
        cols=[c for c in ['policy','counts','minutes','net_value','value_per_hour','missed','lateness'] if c in f]
        st.dataframe(f[cols],hide_index=True,width='stretch')
        st.caption('Compare missed obligations and lateness before economic value. A policy that skips mandatory counts is not directly comparable on value alone.')
        v=f.set_index('policy').net_value
        if {'cp_sat','random'}.issubset(v.index):
            delta=float(v['cp_sat']-v['random'])
            st.metric('Seven-day estimated net value difference vs random',f'${delta:,.2f}')
            with st.expander('Illustrative business impact at scale'):
                st.metric('Mechanical annual chain difference',f'${delta/7*365*2000:,.0f}')
                st.write(f'Calculation: ${delta:,.2f} / 7 days × 365 days × 2,000 stores.')
                st.warning('Not realized ROI or a validated forecast. Assumes identical repeated daily differences across stores; ignores staffing, backlog evolution, scale costs and policy feedback.')
    st.subheader('Retrospective optional count policies'); st.caption('Module 05 optional-policy evaluation is distinct from the Module 06 seven-day compliance recovery schedule.'); report('M05_policy_comparison'); st.subheader('Economic parameter sensitivity'); st.caption('Factor = multiplier relative to the baseline parameter (1.0); positive candidates = number of candidate rows with positive expected value; total positive value = aggregate candidate value in USD before scheduling constraints, not achievable portfolio profit.'); report('M05_sensitivity')


# Additional notebook evidence only: existing navigation and logic are unchanged.
# Load saved images on demand; never execute notebooks or retrain models.
EVIDENCE = {
    'Problem': [('M00_F01*', 'Economic waterfall: benefit and cost components; USD.'), ('M00_F02*', 'Break-even curves: discrepancy probability versus expected net value (USD).'), ('M00_F03*', 'One-factor sensitivity: change in economic value (USD).')],
    'Data': [('01_product_distribution', 'Product distribution: category/department and SKU counts.'), ('02_historical_sales_trends', 'Historical sales: date versus units sold; moving average in units/day.'), ('M01_F*', 'Simulator evidence: inventory quantities in units, prevalence in percent or fractions, and time in days as indicated. pp = percentage points; ABC = inventory priority class.')],
    'Statistics': [('M02_Q06_power', 'Consecutive zero-sales days versus probability (0–1).'), ('M02_Q13_reliability', 'Predicted probability versus observed positive fraction (0–1).'), ('M02_Q15_ranking_reversal', 'Category calibration stress test: scenario/category versus expected economic value (USD).')],
    'Forecasting': [('M03_leaderboard', 'Model versus MAE (demand units/day); lower is better.'), ('M03_gap_conditional', 'Gap condition/model versus MAE (demand units/day).'), ('M03_quantiles', 'Simulation day versus predicted demand (units/day); P10/P50/P90 are predictive percentiles.')],
    'Optimisation': [('M06_policy_value', 'Policy versus estimated seven-day net value (USD).'), ('M06_robustness', 'Policy/scenario versus estimated net value (USD).'), ('M06_capacity_missed', 'Daily capacity (associate-minutes/day) versus unserved mandatory obligations (count).'), ('M06_capacity_lateness', 'Daily capacity (associate-minutes/day) versus aggregate lateness (obligation-days).'), ('M06_capacity_net_value', 'Daily capacity (associate-minutes/day) versus estimated seven-day net value (USD).'), ('M06_daily_workload', 'Planning day versus associate workload (minutes); dashed line is daily capacity.'), ('M06_backlog', 'Planning day versus remaining initial backlog (SKU count).')],
    'Scale': [('M07_scale_latency', 'Compute scenario versus projected elapsed minutes; not measured performance.')],
    'Results': [('M00_F04*', 'Pairwise economic sensitivity: parameter values on axes; colour represents expected value (USD).'), ('M00_F05*', 'Positive and negative discrepancy probabilities (fractions); colour represents expected value (USD).'), ('M00_F06*', 'Joint uncertainty: economic value (USD), probability/density or simulation sample size as indicated.'), ('M00_F07*', 'Illustrative analytical calibration and decision experiments, not trained-model benchmark results.'), ('M05_diminishing_returns', 'Number of repeated counts versus recoverable economic benefit (USD); illustrative fixed exposure.')],
}

if page in EVIDENCE:
    with st.expander('Additional notebook visualizations'):
        st.caption('Saved experimental evidence from the corresponding notebooks. Original figures are preserved; analytical examples are not operational benchmarks.')
        folder = ROOT / 'outputs' / 'figures'
        available = {}
        missing = []
        for pattern, explanation in EVIDENCE[page]:
            matches = sorted(folder.glob(pattern + '.png'))
            if not matches:
                missing.append(pattern)
            for path in matches:
                available[path.name] = (path, explanation)
        if available:
            selected = st.selectbox('Notebook figure', list(available), key='notebook_figure_' + page)
            path, explanation = available[selected]
            st.image(str(path), caption=path.stem.replace('_', ' '))
            st.caption(explanation)
            st.caption('Source: outputs/figures/' + path.name)
        if missing:
            st.caption('Saved figures not found: ' + ', '.join(missing))

# Module 04 notebook plots were displayed but not saved as PNGs.
# Reconstruct those diagnostics from existing report tables only.
if page == 'Gap prediction':
    with st.expander('Additional notebook visualizations'):
        st.caption('Module 04 diagnostics reconstructed from saved reports; no model fitting.')
        diagnostic = st.selectbox('Diagnostic', ['Neural validation loss', 'Horizon average precision', 'Horizon Brier score', 'Daily discrepancy exposure'])
        if diagnostic == 'Neural validation loss':
            frame = load(REPORTS / 'M04_neural_training.csv')
            if frame is not None and {'model', 'epoch', 'validation_loss'}.issubset(frame):
                fig = go.Figure()
                for model, group in frame.groupby('model'):
                    group = group.sort_values('epoch')
                    fig.add_scatter(x=group.epoch + 1, y=group.validation_loss, name=model, mode='lines+markers')
                fig.update_layout(title='Neural model validation loss', xaxis_title='Training epoch (1-based)', yaxis_title='Validation cross-entropy (dimensionless)')
                st.plotly_chart(fig, width='stretch')
                st.caption('Lower validation loss is preferred; curves may end at different epochs due to early stopping.')
        elif diagnostic.startswith('Horizon'):
            frame = load(REPORTS / 'M04_horizon_metrics.csv')
            metric = 'PR_AUC' if diagnostic == 'Horizon average precision' else 'Brier'
            if frame is not None and {'model', 'horizon', metric}.issubset(frame):
                fig = go.Figure()
                for model in ['lightgbm_ipw', 'lightgbm_ipw_calibrated', 'catboost', 'GRU']:
                    group = frame[frame.model.eq(model)].sort_values('horizon')
                    fig.add_scatter(x=group.horizon, y=group[metric], name=model, mode='lines+markers')
                fig.update_layout(title=diagnostic, xaxis_title='Forecast horizon (days)', yaxis_title='Average precision (0–1)' if metric == 'PR_AUC' else 'Brier score (0–1)')
                st.plotly_chart(fig, width='stretch')
                st.caption('Higher average precision is better; lower Brier score is better.')
        else:
            frame = load(REPORTS / 'M04_capacity_metrics.csv')
            if frame is not None and {'model', 'dollars_at_risk'}.issubset(frame):
                exposure = frame.groupby('model').dollars_at_risk.mean().sort_values()
                fig = go.Figure(go.Bar(x=exposure.values, y=exposure.index, orientation='h'))
                fig.update_layout(title='Mean daily discrepancy exposure', xaxis_title='Discrepancy exposure proxy (USD/day)', yaxis_title='Model / ranking policy')
                st.plotly_chart(fig, width='stretch')
                st.caption('Exposure is not recovered contribution or realized profit.')

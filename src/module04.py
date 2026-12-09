"""Chronological inventory discrepancy benchmark; run from project root."""
import os
# Set native thread limits before numerical imports.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler
from lightgbm import Booster, LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier

SEED = 42
H = 14
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
OUT = ROOT / 'outputs/reports'
MODELS = ROOT / 'outputs/models/M04'
FIG = ROOT / 'outputs/figures'


def direction(gap, price):
    material = (abs(gap) >= 3) | (abs(gap)*price >= 10)
    return np.where(material & (gap > 0), 1, np.where(material & (gap < 0), 2, 0))


def select_budget(scores, minutes, aisles, budget=240):
    """Common greedy evaluation policy, not the Module 06 optimizer."""
    used, selected, visited = 0., [], set()
    for j in np.argsort(-scores, kind='stable'):
        cost = minutes[j] + (0 if aisles[j] in visited else 4)
        if used + cost <= budget:
            selected.append(j)
            visited.add(aisles[j])
            used += cost
    return np.asarray(selected, dtype=int), used


def run(mlflow_enabled=False, reuse_legacy=False):
    started = time.time()
    for p in (OUT, MODELS, FIG):
        p.mkdir(parents=True, exist_ok=True)
    print("[01] Loading inventory data", flush=True)
    obs = pd.read_parquet(DATA/'inventory_observable.parquet').sort_values(['sku_id','day_index']).reset_index(drop=True)
    truth = pd.read_parquet(DATA/'inventory_simulation_truth.parquet', columns=['sku_id','day_index','pre_count_gap','count_propensity']).sort_values(['sku_id','day_index']).reset_index(drop=True)
    assert obs[['sku_id','day_index']].equals(truth[['sku_id','day_index']])
    assert not obs.duplicated(['sku_id','day_index']).any()
    n = obs.sku_id.nunique(); t = obs.day_index.nunique()
    assert (n,t)==(1600,730) and len(obs)==n*t
    def mat(col): return obs[col].to_numpy().reshape(n,t)
    sales = mat('pos_sales').astype('float32')
    # Prequential baseline: every forecast uses only earlier sales.
    hist = pd.DataFrame(sales.T)
    raw = hist.shift(1).rolling(28,min_periods=1).mean().fillna(0).to_numpy().T
    risk = (mat('book_inventory')>0)&(sales==0)
    corrected_sales = np.where(risk, np.maximum(raw,0), sales)
    corrected = pd.DataFrame(corrected_sales.T).shift(1).rolling(28,min_periods=1).mean().fillna(0).to_numpy().T
    # Same feature definition in all splits; M03 integration remains outstanding.
    features = ['book_inventory','receipt_book','sell_price','pos_sales_lag1','pos_sales_lag7','sales_mean_7','sales_mean_28','sales_std_28','zero_sales_ratio_28','last_observed_gap','days_since_previous_count','negative_on_hand','promotion_proxy','count_minutes']
    x = obs[features].astype('float32').fillna(0)
    x['count_history_missing'] = obs.last_observed_gap.isna().astype('float32')
    x['raw_expected'] = raw.ravel()
    x['corrected_expected'] = corrected.ravel()
    for name, forecast in [('raw',raw),('corrected',corrected)]:
        r = pd.DataFrame((sales-forecast).T).shift(1)
        x[name+'_residual7'] = r.rolling(7,min_periods=1).mean().fillna(0).to_numpy().T.ravel()
    streak = np.zeros((n,t),np.float32)
    for d in range(1,t): streak[:,d] = np.where(sales[:,d-1]==0,streak[:,d-1]+1,0)
    x['zero_streak'] = streak.ravel(); x['normalized_zero'] = (streak*np.maximum(raw,0)).ravel()
    x['days_supply'] = obs.book_inventory / np.maximum(raw.ravel(),.1)
    x = pd.concat([x,pd.get_dummies(obs[['category','abc_class']],dtype=np.float32)],axis=1).astype(np.float32)
    assert np.isfinite(x.to_numpy()).all()
    X = x.to_numpy(); names = list(x.columns)
    gap = truth.pre_count_gap.to_numpy().reshape(n,t)
    price = mat('sell_price'); count = mat('count_performed').astype(bool)
    prop = truth.count_propensity.to_numpy().reshape(n,t)
    observed = mat('observed_gap')
    # Use only observed future count outcomes and no intervening counts for fitting.
    cs = np.pad(np.cumsum(count,axis=1),((0,0),(1,0)))
    def rows(lo,hi,step=1,training=False):
        s,d,h = np.meshgrid(np.arange(n),np.arange(lo,hi-H,step),np.arange(1,H+1),indexing='ij')
        s,d,h = (a.ravel() for a in (s,d,h)); u=d+h
        keep = cs[s,u]==cs[s,d]
        if training: keep &= count[s,u] & (prop[s,u]>0) & np.isfinite(observed[s,u])
        s,d,h,u = (a[keep] for a in (s,d,h,u))
        g = observed[s,u] if training else gap[s,u]
        return s,d,h,u,direction(g,price[s,u]),g
    tr=rows(90,510,training=True); va=rows(510,620,training=True); te=rows(620,730,step=7)
    def design(r, cols=None):
        a=X[r[0]*t+r[1]]
        if cols is not None: a=a[:,cols]
        return np.column_stack([a,r[2].astype(np.float32)/H])
    a,b,c=map(design,(tr,va,te)); y=tr[4]; w=np.minimum(1/prop[tr[0],tr[3]],100); w/=w.mean()
    assert set(np.unique(y))=={0,1,2}
    print(f"[02] Designs ready: train={len(y):,}, validation={len(va[0]):,}, test={len(te[0]):,}", flush=True)
    predictions={}; valpred={}; metrics=[]; capacity=[]; segments=[]; horizons=[]
    def record(name,p):
        p=np.clip(p,1e-7,1); p/=p.sum(1,keepdims=True); predictions[name]=p
        z=te[4]!=0; score=1-p[:,0]
        metrics.append(dict(model=name,PR_AUC=average_precision_score(z,score),ROC_AUC=roc_auc_score(z,score),Brier=brier_score_loss(z,score),log_loss=log_loss(te[4],p,labels=[0,1,2])))
        for h in range(1,H+1):
            m=te[2]==h; horizons.append(dict(model=name,horizon=h,PR_AUC=average_precision_score(z[m],score[m]),Brier=brier_score_loss(z[m],score[m])))
        for day in np.unique(te[1]):
            idx=np.flatnonzero((te[1]==day)&(te[2]==1)); sku=te[0][idx]
            sel,used=select_budget(score[idx],mat('count_minutes')[sku,day],mat('aisle_id')[sku,day]); k=idx[sel]
            if len(k): capacity.append(dict(model=name,day=int(day),k=len(k),minutes=used,precision=z[k].mean(),random_prevalence=z[idx].mean(),dollars_at_risk=(abs(te[5][k])*price[te[0][k],te[3][k]]).sum()))
    # Heuristics are calibrated with observed validation labels only.
    for name,col in [('zero_streak','normalized_zero'),('high_activity','sales_mean_28'),('low_inventory','days_supply')]:
        j=names.index(col); sign=-1 if name=='low_inventory' else 1
        model=LogisticRegression(max_iter=200).fit(sign*b[:,[j]],va[4]); record(name,model.predict_proba(sign*c[:,[j]]))
    import joblib

    # Fingerprint actual training inputs, validation inputs and feature order.
    digest = hashlib.sha256()
    digest.update(json.dumps(names + ['horizon_scaled']).encode())
    for array in (a, y, w, b, va[4], tr[5], prop[va[0], va[3]]):
        arr = np.ascontiguousarray(array)
        digest.update(str((arr.shape, arr.dtype)).encode())
        digest.update(memoryview(arr).cast('B'))
    fingerprint = digest.hexdigest()
    manifest_path = MODELS / 'classical_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest and manifest.get('fingerprint') != fingerprint:
        raise RuntimeError('Training inputs changed. Archive M04 model directory before retraining.')
    artifacts = manifest.get('artifacts', {})
    recovered = []
    trained = []

    def file_hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def can_load(path):
        if not path.exists():
            return False
        if path.name in artifacts:
            if file_hash(path) != artifacts[path.name]:
                raise RuntimeError(f'Checkpoint hash mismatch: {path.name}')
            return True
        if reuse_legacy:
            print(f'[RECOVERY] Adopting unverified legacy checkpoint: {path.name}', flush=True)
            return True
        return False

    def register(path, loaded):
        artifacts[path.name] = file_hash(path)
        (recovered if loaded else trained).append(path.name)
        temporary = manifest_path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'fingerprint': fingerprint, 'artifacts': artifacts}, indent=2))
        temporary.replace(manifest_path)
        print(f'[{"REUSED" if loaded else "TRAINED"}] {path.name}', flush=True)

    def check_classifier(model, width):
        assert int(model.n_features_in_) == width, 'Feature count mismatch'
        assert np.array_equal(model.classes_, [0, 1, 2]), 'Class order mismatch'

    def dump_atomic(obj, path):
        temporary = path.with_suffix('.tmp')
        joblib.dump(obj, temporary)
        temporary.replace(path)

    print('[03] Classical classification and calibration', flush=True)
    path = MODELS / 'logistic.joblib'
    loaded = can_load(path)
    if loaded:
        scaler, lr = joblib.load(path)
    else:
        scaler = StandardScaler().fit(a)
        lr = LogisticRegression(max_iter=300).fit(scaler.transform(a), y, sample_weight=w)
        dump_atomic((scaler, lr), path)
    assert scaler.n_features_in_ == a.shape[1]
    check_classifier(lr, a.shape[1])
    record('logistic', lr.predict_proba(scaler.transform(c)))
    register(path, loaded)

    for name, weights in [('lightgbm_unweighted', None), ('lightgbm_ipw', w)]:
        path = MODELS / (name + '.joblib')
        loaded = can_load(path)
        if loaded:
            model, cal = joblib.load(path)
        else:
            model = LGBMClassifier(n_estimators=180, num_leaves=31, learning_rate=.05, n_jobs=1, verbosity=-1, random_state=SEED).fit(a, y, sample_weight=weights)
            pv = model.predict_proba(b, num_threads=1)
            vw = np.minimum(1 / prop[va[0], va[3]], 100)
            vw /= vw.mean()
            cal = LogisticRegression(max_iter=200).fit(np.log(np.clip(pv, 1e-7, 1)), va[4], sample_weight=vw)
            dump_atomic((model, cal), path)
        check_classifier(model, a.shape[1])
        check_classifier(cal, 3)
        pt = model.predict_proba(c, num_threads=1)
        record(name, pt)
        record(name + '_calibrated', cal.predict_proba(np.log(np.clip(pt, 1e-7, 1))))
        register(path, loaded)

    path = MODELS / 'catboost.cbm'
    loaded = can_load(path)
    if loaded:
        cb = CatBoostClassifier()
        cb.load_model(str(path))
    else:
        cb = CatBoostClassifier(iterations=150, depth=6, learning_rate=.08, thread_count=1, verbose=False, random_seed=SEED).fit(a, y, sample_weight=w)
        temporary = path.with_suffix('.tmp')
        cb.save_model(str(temporary), format='cbm')
        temporary.replace(path)
    assert len(cb.feature_names_) == a.shape[1]
    assert np.array_equal(cb.classes_, [0, 1, 2])
    record('catboost', cb.predict_proba(c, thread_count=1))
    register(path, loaded)

    print('[04] Signed gap and quantile models', flush=True)
    reg = {}
    for name, objective, alpha in [('mean','regression',.5),('p10','quantile',.1),('p50','quantile',.5),('p90','quantile',.9),('positive','regression',.5),('negative','regression',.5)]:
        path = MODELS / (name + '.txt')
        loaded = can_load(path)
        if loaded:
            booster = Booster(model_file=str(path))
        else:
            target = tr[5] if name not in ('positive','negative') else np.maximum(tr[5]*(1 if name=='positive' else -1),0)
            fitted = LGBMRegressor(objective=objective, alpha=alpha, n_estimators=120, n_jobs=1, verbosity=-1, random_state=SEED).fit(a, target, sample_weight=w)
            booster = fitted.booster_
            temporary = path.with_suffix('.tmp')
            booster.save_model(str(temporary))
            temporary.replace(path)
        assert booster.num_feature() == a.shape[1]
        reg[name] = booster
        register(path, loaded)

    # Persist classical results before entering the neural benchmark.
    pd.DataFrame(metrics).to_csv(OUT/'M04_classical_leaderboard.csv', index=False)
    print(f'[05] Classical stage complete: {len(recovered)} reused, {len(trained)} trained', flush=True)
    print('[06] Starting neural benchmark', flush=True)
    from src.module04_neural import neural_benchmark
    neural_benchmark(X.reshape(n,t,-1),tr,va,te,w,record,MODELS,OUT)
    print("[07] Final evaluation and exports", flush=True)
    leaderboard=pd.DataFrame(metrics).sort_values('PR_AUC',ascending=False); leaderboard.to_csv(OUT/'M04_leaderboard.csv',index=False)
    pd.DataFrame(capacity).to_csv(OUT/'M04_capacity_metrics.csv',index=False); pd.DataFrame(horizons).to_csv(OUT/'M04_horizon_metrics.csv',index=False)
    # Fixed operational model chosen in advance, not selected using test results.
    model,cal=joblib.load(MODELS/'lightgbm_ipw.joblib')
    def export(r,path):
        f=design(r); p=cal.predict_proba(np.log(np.clip(model.predict_proba(f, num_threads=1),1e-7,1)))
        out=pd.DataFrame({'sku_id':obs.sku_id.to_numpy()[r[0]*t+r[1]],'origin_day':r[1],'horizon':r[2],'target_day':r[1]+r[2],'p_nonmaterial':p[:,0],'p_positive':p[:,1],'p_negative':p[:,2]})
        out['p_material']=1-p[:,0]; out['expected_gap']=reg['mean'].predict(f, num_threads=1)
        out[['gap_p10','gap_p50','gap_p90']]=np.sort(np.column_stack([reg[k].predict(f, num_threads=1) for k in ('p10','p50','p90')]),axis=1)
        for k in ('positive','negative'): out['expected_'+k+'_units']=np.maximum(reg[k].predict(f, num_threads=1),0)
        assert np.isfinite(out.select_dtypes('number')).all().all(); out.to_parquet(path,index=False)
    export(te,DATA/'M04_discrepancy_predictions.parquet')
    s,h=np.meshgrid(np.arange(n),np.arange(1,H+1),indexing='ij'); s=s.ravel(); h=h.ravel(); d=np.full_like(s,t-1)
    export((s,d,h),DATA/'M04_planning_predictions.parquet')
    (MODELS/'features.json').write_text(json.dumps(names+['horizon_scaled'],indent=2))
    summary={'status':'PASS','train_rows':len(y),'test_rows':len(te[4]),'models':len(metrics),'seconds':time.time()-started,'mlflow_status':'SKIPPED','classical_reused':recovered,'classical_trained':trained,'training_fingerprint':fingerprint}
    if mlflow_enabled:
        print("[08] Logging MLflow artifacts", flush=True)
        import mlflow
        mlflow.set_tracking_uri('http://127.0.0.1:5001'); mlflow.set_experiment('eizen_inventory_intelligence')
        with mlflow.start_run(run_name='M04_discrepancy_prediction') as run:
            mlflow.log_params({'seed':SEED,'horizon':H,'skus':n,'days':t,'label_policy':'observed_untreated','feature_count':len(names)})
            for row in metrics:
                mlflow.log_metrics({row['model']+'_'+k:float(v) for k,v in row.items() if k!='model'})
            for path in OUT.glob('M04_*.csv'): mlflow.log_artifact(str(path),'reports')
            mlflow.log_artifacts(str(MODELS),'models')
            for path in (DATA/'M04_discrepancy_predictions.parquet',DATA/'M04_planning_predictions.parquet'): mlflow.log_artifact(str(path),'predictions')
            summary.update(mlflow_status='FINISHED',mlflow_run_id=run.info.run_id)
    (OUT/'M04_execution_summary.json').write_text(json.dumps(summary,indent=2)); print(leaderboard.to_string(index=False)); print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mlflow', action='store_true')
    parser.add_argument('--reuse-legacy', action='store_true', help='Trust existing local checkpoints from unchanged original run')
    args = parser.parse_args()
    run(args.mlflow, reuse_legacy=args.reuse_legacy)

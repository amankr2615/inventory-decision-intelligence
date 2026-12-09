"""Seven-day count scheduling with common integer CP-SAT/MILP formulation."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/reports'

class Problem:
    """Sparse binary model; assign each aisle's setup to one visiting worker."""
    def __init__(self, frame, capacity=240, setup=4, rate=18, strict=False):
        self.f = frame.reset_index(drop=True).copy()
        self.capacity, self.setup, self.rate = capacity, setup, rate
        self.keys = []; self.rows = []; self.lo = []; self.hi = []
        self.n = len(self.f); self.workers = range(3)
        self.days = sorted(self.f.target_day.unique())
        self.t = np.ceil(self.f.count_minutes.to_numpy()*100-1e-8).astype(int)
        self.s = int(np.ceil(setup*100)); self.cap = int(capacity*100//3)
        self.z = np.array([[self.var(('z',i,w)) for w in self.workers] for i in range(self.n)])
        self.y = {}; self.q = {}
        for (d,a), g in self.f.groupby(['target_day','aisle_id']):
            y = self.y[d,a] = self.var(('y',d,a))
            q = [self.var(('q',d,a,w)) for w in self.workers]; self.q[d,a] = q
            self.add({y:-1, **{j:1 for j in q}},0,0)
            for i in g.index:
                self.add({y:-1, **{j:1 for j in self.z[i]}},hi=0)
            self.add({y:1, **{j:-1 for j in self.z[g.index].ravel()}},hi=0)
            for w in self.workers:
                self.add({q[w]:1, **{j:-1 for j in self.z[g.index,w]}},hi=0)
        self.mandatory = self.f.count_deadline.le(max(self.days)).to_numpy()
        self.miss = {}; self.late = {}
        for sku,g in self.f.groupby('sku_id'):
            terms = {j:1 for j in self.z[g.index].ravel()}
            if self.mandatory[g.index[0]]:
                if strict:
                    self.add(terms,1,1)
                    for i in g.index[g.target_day.gt(g.count_deadline)]:
                        self.add({j:1 for j in self.z[i]},0,0)
                else:
                    m=self.var(('miss',sku)); self.miss[sku]=m; terms[m]=1
                    self.add(terms,1,1)
                    # Unserved obligations accrue lateness through the horizon plus one day.
                    self.late[m]=max(0,int(max(self.days)+1-g.count_deadline.iloc[0]))
                    for i in g.index:
                        for j in self.z[i]: self.late[j]=max(0,int(self.f.target_day[i]-self.f.count_deadline[i]))
            else: self.add(terms,hi=1)
        for d,g in self.f.groupby('target_day'):
            loads=[]
            for w in self.workers:
                load={self.z[i,w]:int(self.t[i]) for i in g.index}
                load.update({q[w]:self.s for (day,a),q in self.q.items() if day==d})
                self.add(load,hi=self.cap); loads.append(load)
            # Pairwise workload spread <= 20 minutes (assumed tolerance).
            for w in self.workers:
                for v in range(w):
                    self.add({**loads[w], **{j:-c for j,c in loads[v].items()}},-2000,2000)
            # At least one count per category per day; all workers assumed cross-trained.
            for _,cg in g.groupby('category'):
                self.add({j:1 for j in self.z[cg.index].ravel()},lo=1)
        self.size=len(self.keys)
    def var(self,key):
        self.keys.append(key); return len(self.keys)-1
    def add(self,terms,lo=-np.inf,hi=np.inf):
        self.rows.append(terms); self.lo.append(lo); self.hi.append(hi)
    def vector(self,terms):
        c=np.zeros(self.size,dtype=np.int64)
        for j,v in terms.items(): c[j]=v
        return c
    def economic(self,column):
        v=self.f[column].to_numpy().copy()
        # Stale states: no credit for uncertain recovery; retain count and false-positive costs.
        stale=self.f.discrepancy_state_stale.to_numpy(bool)
        v[stale]=-(self.f.labour_cost+self.f.false_positive_cost).to_numpy()[stale]
        c=self.vector({j:-int(round(v[i]*100)) for i in range(self.n) for j in self.z[i]})
        for j in self.y.values(): c[j]=round(self.setup*self.rate/60*100)
        return c
    def solve(self,c,solver,seconds,hint=None):
        start=time.perf_counter()
        if solver=='cp_sat':
            from ortools.sat.python import cp_model
            m=cp_model.CpModel(); x=[m.NewBoolVar(str(i)) for i in range(self.size)]
            for row,lo,hi in zip(self.rows,self.lo,self.hi):
                expr=sum(int(v)*x[j] for j,v in row.items())
                if np.isfinite(lo): m.Add(expr>=int(lo))
                if np.isfinite(hi): m.Add(expr<=int(hi))
            m.Minimize(sum(int(c[j])*x[j] for j in np.flatnonzero(c)))
            if hint is not None:
                for j,v in enumerate(hint): m.AddHint(x[j],int(v))
            s=cp_model.CpSolver(); s.parameters.max_time_in_seconds=seconds
            s.parameters.num_search_workers=4; s.parameters.random_seed=42
            status=s.Solve(m); ok=status in (cp_model.OPTIMAL,cp_model.FEASIBLE)
            sol=np.array([s.Value(v) for v in x]) if ok else None
            bound=s.BestObjectiveBound() if ok else None; label=s.StatusName(status)
        else:
            rr=[]; cc=[]; vv=[]
            for k,row in enumerate(self.rows):
                for j,v in row.items(): rr.append(k); cc.append(j); vv.append(v)
            A=coo_matrix((vv,(rr,cc)),shape=(len(self.rows),self.size)).tocsc()
            r=milp(c.astype(float),integrality=np.ones(self.size),bounds=Bounds(0,1),constraints=LinearConstraint(A,self.lo,self.hi),options={'time_limit':seconds,'mip_rel_gap':0.0})
            sol=np.rint(r.x).astype(int) if r.x is not None else None
            bound=getattr(r,'mip_dual_bound',None); label=str(r.message)
        if sol is not None: self.validate(sol)
        obj=int(c@sol) if sol is not None else None
        return sol,dict(status=label,objective=obj,bound=bound,seconds=time.perf_counter()-start,gap=abs(obj-bound)/max(1,abs(obj)) if obj is not None and bound is not None else None)
    def validate(self,sol):
        assert len(sol)==self.size and np.isin(sol,[0,1]).all()
        for row,lo,hi in zip(self.rows,self.lo,self.hi):
            v=sum(c*sol[j] for j,c in row.items()); assert lo-1e-6<=v<=hi+1e-6,(v,lo,hi)
    def plan(self,sol):
        i,w=np.where(sol[self.z]==1); f=self.f.iloc[i].copy(); f['associate']=w+1
        f['setup_minutes']=0.
        for (d,a),q in self.q.items():
            for w,j in enumerate(q):
                if sol[j]:
                    ix=f.index[(f.target_day==d)&(f.aisle_id==a)&(f.associate==w+1)][0]; f.loc[ix,'setup_minutes']=self.setup
        f['total_minutes']=f.count_minutes+f.setup_minutes
        f['committed']=f.target_day.eq(min(self.days)); return f

def greedy_plan(p, policy='aisle_aware'):
    """Construct a schedule by category coverage, deadline priority and policy rank.

    Setup is charged to the first worker visiting an aisle. Final feasibility is
    checked against the exact common model; infeasible heuristics are reported.
    """
    f=p.f; sol=np.zeros(p.size,dtype=int); used=set(); rng=np.random.default_rng(42)
    random=rng.random(len(f)); abc=f.abc_class.map({'A':3,'B':2,'C':1}).to_numpy() if 'abc_class' in f else np.ones(len(f))
    values=-p.economic('expected_net_value')[p.z[:,0]]/100
    for d,g in f.groupby('target_day'):
        loads=np.zeros(3,dtype=int); opened=set(); covered=set()
        while True:
            best=None; bestkey=None
            for i in g.index:
                sku=f.sku_id[i]; a=f.aisle_id[i]; cat=f.category[i]
                if sku in used: continue
                extra=0 if a in opened else p.s
                w=int(np.argmin(loads)); duration=p.t[i]+extra
                if loads[w]+duration>p.cap: continue
                mandatory=bool(p.mandatory[i]); coverage=cat not in covered
                gain=values[i]-extra/100*p.rate/60
                if policy=='aisle_aware' and not mandatory and not coverage and gain<=0: continue
                score={'random':random[i],'abc':abc[i],'probability':float(f.p_material[i]) if 'p_material' in f else 0.,'value':values[i],'aisle_aware':gain/max(1,duration)}[policy]
                key=(coverage,mandatory,-float(f.count_deadline[i]) if mandatory else 0.,score)
                if bestkey is None or key>bestkey: bestkey=key; best=(i,w,a,cat,duration)
            if best is None: break
            i,w,a,cat,duration=best; sol[p.z[i,w]]=1; loads[w]+=duration; used.add(f.sku_id[i]); covered.add(cat)
            if a not in opened: sol[p.y[d,a]]=1; sol[p.q[d,a][w]]=1; opened.add(a)
    for sku,j in p.miss.items(): sol[j]=int(sku not in used)
    p.validate(sol); return sol


def optimize(p,solver,seconds,column='expected_net_value',hint=None):
    """Lexicographic stages lock achieved incumbents, not presumed optima."""
    logs=[]; sol=hint
    for name,c in [('missed',p.vector({j:1 for j in p.miss.values()})),('lateness',p.vector(p.late)),('economic',p.economic(column))]:
        new,log=p.solve(c,solver,seconds,sol); log.update(stage=name,solver=solver)
        if new is None:
            if sol is None: raise RuntimeError(f'{solver} {name}: {log}')
            new=sol; log['status']+='; retained feasible incumbent'; log['objective']=int(c@sol); log['gap']=None
        sol=new; logs.append(log)
        p.add({j:int(c[j]) for j in np.flatnonzero(c)},hi=int(c@sol))
    return sol,logs

def metrics(p,sol,label):
    f=p.plan(sol); mins=f.total_minutes.sum(); net=-float(p.economic('expected_net_value')@sol)/100
    return dict(policy=label,counts=len(f),minutes=mins,net_value=net,value_per_hour=60*net/mins if mins else 0,missed=int(sum(sol[j] for j in p.miss.values())),lateness=int(p.vector(p.late)@sol),lower_value=-float(p.economic('value_lower')@sol)/100)

def run(seconds=20,mlflow_enabled=False):
    from src.config_loader import load_parameters
    params=load_parameters(); OUT.mkdir(parents=True,exist_ok=True)
    f=pd.read_parquet(ROOT/'data/processed/M05_planning_values.parquet').reset_index(drop=True)
    assert len(f)==11200 and f.sku_id.nunique()==1600 and not f.duplicated(['sku_id','target_day']).any()
    assert f.groupby('sku_id').size().eq(7).all() and np.isfinite(f[['expected_net_value','value_lower','count_minutes','count_deadline']]).all().all()
    kw=dict(setup=params['aisle_setup_duration'],rate=params['hourly_labour_cost'])
    due=f[(f.target_day==f.target_day.min())&(f.count_deadline<=f.target_day.min())]
    required=due.count_minutes.sum()+due.aisle_id.nunique()*kw['setup']
    pd.DataFrame([dict(due=len(due),required_minutes=required,capacity=240,strict_infeasible=required>240)]).to_csv(OUT/'M06_feasibility_audit.csv',index=False)
    # A lower-bound certificate proves strict infeasibility without a redundant solver call.
    assert required>240
    p=Problem(f,**kw)
    try: warm=greedy_plan(p)
    except AssertionError: warm=None
    sol,logs=optimize(p,'cp_sat',seconds,hint=warm)
    # Independent MILP stages use the same formulation; CP incumbent is a fallback, not a MILP result.
    q=Problem(f,**kw); ms,mlogs=optimize(q,'milp',seconds,hint=sol)
    pd.DataFrame(logs+mlogs).to_csv(OUT/'M06_solver_comparison.csv',index=False)
    rows=[metrics(p,sol,'cp_sat'),metrics(q,ms,'milp_or_fallback')]
    # Actual greedy baselines share capacity, category floors and deadline priority.
    for name in ['random','abc','probability','value','aisle_aware']:
        b=Problem(f,**kw)
        try: rows.append(dict(**metrics(b,greedy_plan(b,name),name),status='FEASIBLE'))
        except AssertionError: rows.append(dict(policy=name,status='INFEASIBLE_HEURISTIC'))
    pd.DataFrame(rows).to_csv(OUT/'M06_policy_comparison.csv',index=False)
    # Robust lower scenario under the same achieved compliance priorities.
    b=Problem(f,**kw)
    for c in [b.vector({j:1 for j in b.miss.values()}),b.vector(b.late)]: b.add({j:int(c[j]) for j in np.flatnonzero(c)},hi=int(c@sol))
    rs,rl=b.solve(b.economic('value_lower'),'cp_sat',seconds,sol)
    pd.DataFrame([metrics(p,sol,'nominal'),metrics(b,rs if rs is not None else sol,'lower_scenario')]).to_csv(OUT/'M06_robustness.csv',index=False)
    frontier=[]
    for cap in [180,240,300,360,480]:
        if cap==240: frontier.append(dict(capacity=cap,**metrics(p,sol,'cp_sat'))); continue
        a=Problem(f,capacity=cap,**kw)
        try:
            ss,ll=optimize(a,'cp_sat',seconds); frontier.append(dict(capacity=cap,**metrics(a,ss,'cp_sat'),status=ll[-1]['status']))
        except RuntimeError as e: frontier.append(dict(capacity=cap,status=str(e)))
    pd.DataFrame(frontier).to_csv(OUT/'M06_sensitivity.csv',index=False)
    plan=p.plan(sol); plan.to_csv(OUT/'M06_count_plan.csv',index=False)
    plan.groupby('target_day').agg(counts=('sku_id','size'),minutes=('total_minutes','sum'),aisles=('aisle_id','nunique')).to_csv(OUT/'M06_daily_summary.csv')
    plan.groupby(['target_day','associate']).total_minutes.sum().to_csv(OUT/'M06_associate_workload.csv')
    obligations=f[f.count_deadline<=f.target_day.max()].drop_duplicates('sku_id')[['sku_id','count_deadline']].merge(plan[['sku_id','target_day']],on='sku_id',how='left'); obligations['lateness']= (obligations.target_day.fillna(f.target_day.max()+1)-obligations.count_deadline).clip(lower=0); obligations.to_csv(OUT/'M06_compliance_recovery.csv',index=False)
    summary=dict(status='PASS',strict_infeasible=True,**metrics(p,sol,'cp_sat'),mlflow_status='SKIPPED')
    if mlflow_enabled:
        import mlflow
        mlflow.set_tracking_uri('http://127.0.0.1:5001'); mlflow.set_experiment('eizen_inventory_intelligence')
        with mlflow.start_run(run_name='M06_count_optimization') as r:
            mlflow.log_metrics({k:v for k,v in summary.items() if isinstance(v,(int,float))}); mlflow.log_param('stage_seconds',seconds)
            for path in OUT.glob('M06_*.csv'): mlflow.log_artifact(str(path))
            summary.update(mlflow_status='FINISHED',run_id=r.info.run_id)
    (OUT/'M06_execution_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--mlflow',action='store_true'); parser.add_argument('--seconds',type=int,default=20); args=parser.parse_args(); run(args.seconds,args.mlflow)

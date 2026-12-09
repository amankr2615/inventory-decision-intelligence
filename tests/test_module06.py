import numpy as np
import pandas as pd
from src.module06 import Problem, optimize

def fixture():
    return pd.DataFrame([dict(sku_id=str(i),target_day=d,aisle_id='A',category='C',count_minutes=2,count_deadline=10 if i==0 else 100,expected_net_value=3.,value_lower=1.,discrepancy_state_stale=False,labour_cost=.6,false_positive_cost=.1) for i in range(6) for d in [10,11]])

def test_milp_recovery():
    p=Problem(fixture()); s,logs=optimize(p,'milp',5); p.validate(s)
    f=p.plan(s); assert not f.sku_id.duplicated().any(); assert f.groupby('target_day').total_minutes.sum().le(240).all(); assert f.loc[f.sku_id=='0','target_day'].iloc[0]==10

def test_stale_value():
    f=fixture(); f.loc[0,'discrepancy_state_stale']=True; p=Problem(f); assert (p.economic('expected_net_value')[p.z[0]]==70).all()

def test_setup_once():
    p=Problem(fixture()); s,_=optimize(p,'milp',5); f=p.plan(s); assert np.allclose(f.groupby('target_day').setup_minutes.sum(),4)

def test_cp_sat():
    import pytest
    pytest.importorskip('ortools'); p=Problem(fixture()); s,_=optimize(p,'cp_sat',5); p.validate(s)

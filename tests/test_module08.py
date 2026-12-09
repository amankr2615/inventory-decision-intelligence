import pandas as pd
from src.module08 import scenario


def test_scenario():
    f=pd.DataFrame(dict(target_day=[730,730],sku_id=['a','b'],aisle_id=['A','A'],positive_benefit=[10.,10.],negative_benefit=[0.,0.],count_minutes=[2.,2.],false_positive_cost=[0.,0.],p_material=[.9,.9],discrepancy_state_stale=[False,False]))
    plan,mins,val=scenario(f,4,.5,.7,18,.7)
    assert len(plan)==2 and mins==8 and abs(val-17.6)<1e-8
    assert scenario(f,4,.95,.7,18,.7)[0].empty
    assert scenario(f,4,.5,0,18,.7)[0].empty

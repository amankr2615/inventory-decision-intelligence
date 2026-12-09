import numpy as np
from src.module04 import direction, select_budget

def test_materiality():
    assert direction(np.array([0,2,-3,1]),np.array([5,5,1,1])).tolist()==[0,1,2,0]

def test_budget():
    selected,used=select_budget(np.array([3,2,1]),np.array([2,2,2]),np.array([1,1,2]),8)
    assert selected.tolist()==[0,1] and used==8

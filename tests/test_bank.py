import numpy as np, torch
from utils.patchcore import kcenter_greedy

def test_kcenter():
    X = np.random.rand(100, 8)
    idx = kcenter_greedy(X, budget=10, seed=1)
    assert len(idx) == 10 and len(set(idx)) == 10

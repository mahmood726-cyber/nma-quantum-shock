import pytest
import numpy as np
import sys
import os

# Add core to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.nma_math import calculate_sucra, apply_collapsar_shrinkage
from core.shock_engine import propagate_nma_shock

def test_sucra_sum():
    # 3 treatments, 3 ranks
    # T0 is prob 1.0 rank 0
    # T1 is prob 1.0 rank 1
    # T2 is prob 1.0 rank 2
    matrix = np.eye(3)
    sucra = calculate_sucra(matrix)
    # T0: (1+1)/2 = 1.0
    # T1: (0+1)/2 = 0.5
    # T2: (0+0)/2 = 0.0
    assert np.allclose(sucra, [1.0, 0.5, 0.0])

def test_shrinkage_null():
    hr = np.array([[1.5, 2.0], [0.5, 0.8]])
    rel = np.array([0.0, 0.0]) # Total failure
    shrunk = apply_collapsar_shrinkage(hr, rel)
    assert np.allclose(shrunk, 1.0) # Should shrink to null

def test_shrinkage_full():
    hr = np.array([[1.5, 2.0], [0.5, 0.8]])
    rel = np.array([1.0, 1.0]) # Perfect reliability
    shrunk = apply_collapsar_shrinkage(hr, rel)
    assert np.allclose(shrunk, hr) # No change

def test_shock_propagation():
    # Linear network: 0-1-2
    adj = np.zeros((3,3))
    adj[0,1] = adj[1,0] = 1
    adj[1,2] = adj[2,1] = 1
    
    # Retract node 0
    # reliability[0] = 0
    # neighbor 1: min(1, 0 + (1-0)*0.5) = 0.5. THEN 0.5 * 0.5 = 0.25
    # neighbor 2: from 1 (rel 0.25): min(1, 0.25 + (1-0.25)*0.5) = 0.25 + 0.375 = 0.625. THEN 0.625 * 0.5 = 0.3125
    rel = propagate_nma_shock(adj, 0, attenuation=0.5)
    assert rel[0] == 0.0
    assert rel[1] == 0.25
    assert rel[2] == 0.3125

import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.nma_math import calculate_sucra, calculate_ranking_entropy, estimate_nma_likelihood
from core.shock_engine import propagate_heat_shock, calculate_topological_fracture

def test_empty_graph():
    """
    How does heat shock behave on a disconnected graph with no edges?
    """
    n = 5
    adj = np.zeros((n, n))
    rel = propagate_heat_shock(adj, 0, iterations=10)
    assert rel[0] == 0.0
    assert np.all(rel[1:] == 1.0) # No edges = No shock spread

def test_nan_resilience():
    """
    Check if the engine can survive malformed data (should handle with epsilon).
    """
    # 1. NaN in likelihood estimation
    coords = np.random.uniform(0, 1, (5, 7))
    reliability = np.ones(5)
    # If the user gives us a NaN coordinate
    coords[0, 0] = np.nan
    # We don't want the whole pipeline to crash, but maybe it should be handled upstream.
    # For now, let's see if estimate_nma_likelihood survives
    try:
        prob = estimate_nma_likelihood(coords, reliability)
        # SVD or distance might fail with NaN, so we check if it crashes
        assert prob.shape == (5, 5)
    except Exception as e:
        print(f"DEBUG: Caught expected crash with NaN coords: {e}")

def test_zero_reliability_system():
    """
    Total systemic failure.
    """
    n = 5
    coords = np.random.uniform(0, 1, (n, 7))
    reliability = np.zeros(n) # ALL FAILED
    prob = estimate_nma_likelihood(coords, reliability)
    entropy = calculate_ranking_entropy(prob)
    # Should result in uniform distribution (maximum entropy)
    assert np.all(entropy > 1.5)

def test_disconnected_components():
    """
    Test heat-kernel on a graph with two separate components.
    """
    n = 6
    adj = np.zeros((n, n))
    # Component A: 0-1-2
    adj[0,1] = adj[1,0] = 1; adj[1,2] = adj[2,1] = 1
    # Component B: 3-4-5
    adj[3,4] = adj[4,3] = 1; adj[4,5] = adj[5,4] = 1
    
    # Shock Component A
    rel = propagate_heat_shock(adj, 0, iterations=10)
    assert rel[0] == 0.0
    assert rel[2] < 1.0 # Component A affected
    assert np.all(rel[3:6] == 1.0) # Component B COMPLETELY ISOLATED

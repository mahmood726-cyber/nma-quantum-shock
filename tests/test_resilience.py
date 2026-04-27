import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.shock_engine import propagate_heat_shock, calculate_topological_fracture

def test_shock_on_star_graph():
    """
    Shocking the center of a star graph should affect all leaves.
    """
    n = 6
    adj = np.zeros((n, n))
    for i in range(1, n):
        adj[0, i] = adj[i, 0] = 1 # 0 is the center

    # Case 1: Shock the center (node 0)
    rel_center = propagate_heat_shock(adj, 0, iterations=10)
    assert rel_center[0] == 0.0
    assert np.all(rel_center[1:] < 1.0) # All leaves should be shocked

    # Case 2: Shock a leaf (node 1)
    rel_leaf = propagate_heat_shock(adj, 1, iterations=10)
    assert rel_leaf[1] == 0.0
    assert rel_leaf[0] < 1.0 # Center should be shocked
    # Distant leaves (2-5) should be less shocked than the center
    assert rel_leaf[2] > rel_leaf[0]

def test_shock_on_complete_graph():
    """
    Shocking any node in a complete graph should affect everyone equally.
    """
    n = 5
    adj = np.ones((n, n)) - np.eye(n)
    rel = propagate_heat_shock(adj, 0, iterations=5)
    
    assert rel[0] == 0.0
    assert np.allclose(rel[1], rel[2])
    assert np.allclose(rel[1], rel[4])

def test_fracture_sensitivity():
    """
    Fracture scores should identify clinical isolation.
    """
    n = 5
    # Linear chain: 0-1-2-3-4
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist[i, j] = abs(i - j)
            
    # If all nodes are reliable, the ends (0, 4) should have higher fracture/isolation than center (2).
    # Center 2: dist(2,0)=2, dist(2,1)=1, dist(2,3)=1, dist(2,4)=2. Sum = 6
    # End 0: dist(0,1)=1, dist(0,2)=2, dist(0,3)=3, dist(0,4)=4. Sum = 10
    rel_perfect = np.ones(n)
    fractures = calculate_topological_fracture(dist, rel_perfect)
    assert fractures[0] > fractures[2]
    assert fractures[4] > fractures[2]

    # If center (2) fails, isolation of neighbors (everyone else) increases.
    rel_failed = np.ones(n)
    rel_failed[2] = 0.0
    fractures_fail = calculate_topological_fracture(dist, rel_failed)
    # Check neighbors [0, 1, 3, 4]
    mask = [0, 1, 3, 4]
    assert np.all(fractures_fail[mask] > fractures[mask])

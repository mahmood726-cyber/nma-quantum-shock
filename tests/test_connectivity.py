import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.shock_engine import calculate_algebraic_connectivity

def test_connectivity_invariants():
    """
    Connected graphs have Fiedler > 0. Disconnected have Fiedler = 0.
    """
    # 1. Complete Graph (Highly connected)
    n = 5
    adj_complete = np.ones((n, n)) - np.eye(n)
    fiedler_complete = calculate_algebraic_connectivity(adj_complete)
    assert fiedler_complete > 1.0 # For complete graph it is exactly n
    
    # 2. Linear Chain (Connected)
    adj_chain = np.zeros((n, n))
    for i in range(n-1):
        adj_chain[i, i+1] = adj_chain[i+1, i] = 1
    fiedler_chain = calculate_algebraic_connectivity(adj_chain)
    assert fiedler_chain > 0.0
    
    # 3. Disconnected (Two islands)
    adj_disc = np.zeros((n, n))
    adj_disc[0,1] = adj_disc[1,0] = 1
    # Nodes 2,3,4 isolated
    fiedler_disc = calculate_algebraic_connectivity(adj_disc)
    assert np.allclose(fiedler_disc, 0.0, atol=1e-8)

def test_connectivity_drop():
    """
    Removing an edge should decrease robustness.
    """
    n = 4
    # Star graph
    adj = np.zeros((n, n))
    for i in range(1, n):
        adj[0, i] = adj[i, 0] = 1
        
    f1 = calculate_algebraic_connectivity(adj)
    
    # Remove one leaf edge
    adj[0, 3] = adj[3, 0] = 0
    f2 = calculate_algebraic_connectivity(adj)
    
    # f2 should be 0 because node 3 is now isolated
    assert np.allclose(f2, 0.0)
    assert f1 > f2

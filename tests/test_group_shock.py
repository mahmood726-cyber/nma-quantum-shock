import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.shock_engine import propagate_group_shock

def test_group_shock_systemic():
    """
    Shocking a group should affect the whole connected component.
    """
    n = 10
    # Linear chain
    adj = np.zeros((n, n))
    for i in range(n-1):
        adj[i, i+1] = adj[i+1, i] = 1
        
    # Shock nodes 0 and 1
    rel = propagate_group_shock(adj, [0, 1], iterations=10)
    
    assert rel[0] == 0.0
    assert rel[1] == 0.0
    # Node 2 (neighbor of 1) should be heavily shocked
    assert rel[2] < 0.5
    # Node 9 (distant) should be less shocked
    assert rel[9] > rel[2]

def test_group_shock_isolation():
    """
    Group shock should not cross disconnected components.
    """
    n = 6
    adj = np.zeros((n, n))
    # Island A: 0-1-2
    adj[0,1] = adj[1,0] = 1; adj[1,2] = adj[2,1] = 1
    # Island B: 3-4-5
    adj[3,4] = adj[4,3] = 1; adj[4,5] = adj[5,4] = 1
    
    # Shock Island A
    rel = propagate_group_shock(adj, [0, 1, 2], iterations=10)
    assert np.all(rel[0:3] == 0.0)
    assert np.all(rel[3:6] == 1.0) # Island B remains perfect

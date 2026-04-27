import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.shock_engine import find_network_lynchpin

def test_lynchpin_star():
    """
    In a star graph, the center (node 0) MUST be the lynchpin.
    """
    n = 10
    adj = np.zeros((n, n))
    for i in range(1, n):
        adj[0, i] = adj[i, 0] = 1
        
    idx, score, all_scores = find_network_lynchpin(adj)
    assert idx == 0
    # Center shock should affect (n-1) nodes, leaf shock should affect only center + itself
    assert all_scores[0] > all_scores[1]

def test_lynchpin_chain():
    """
    In a linear chain, the middle node should be more critical than the ends.
    """
    n = 7
    # 0-1-2-3-4-5-6
    adj = np.zeros((n, n))
    for i in range(n-1):
        adj[i, i+1] = adj[i+1, i] = 1
        
    idx, score, all_scores = find_network_lynchpin(adj)
    # 3 is exactly in the middle
    assert idx == 3
    assert all_scores[3] > all_scores[0]
    assert all_scores[3] > all_scores[6]

def test_lynchpin_performance():
    """
    Benchmarking LOO on 200 nodes (O(N^2) shock propagations).
    """
    n = 200
    adj = (np.random.uniform(0, 1, (n, n)) < 0.05).astype(int)
    import time
    start = time.time()
    idx, score, all_scores = find_network_lynchpin(adj)
    duration = time.time() - start
    print(f"  LOO Scan on 200 nodes: {duration:.4f}s")
    assert duration < 5.0 # Should be fast enough

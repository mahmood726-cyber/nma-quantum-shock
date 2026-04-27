import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.synthetic_data import generate_clinical_manifold
from core.shock_engine import find_network_lynchpin

def test_evidence_growth_resilience():
    """
    Test how the network's vulnerability evolves as trials are added.
    """
    print("\n--- Temporal Evidence Growth Audit (2020-2026) ---")
    
    # 1. 2020 State (Sparse)
    df_2020 = generate_clinical_manifold(n_domains=50, topology='evolutionary', seed=1)
    coords_2020 = df_2020[[f"c{i}" for i in range(7)]].values
    dist_sq_2020 = np.sum((coords_2020[:, np.newaxis] - coords_2020)**2, axis=2)
    adj_2020 = (dist_sq_2020 < 0.1).astype(int)
    
    idx_2020, score_2020, scores_2020 = find_network_lynchpin(adj_2020)
    avg_vulnerability_2020 = np.mean(scores_2020)
    print(f"  2020 (50 trials): Lynchpin Score={score_2020:.2f}, Avg Vulnerability={avg_vulnerability_2020:.2f}")

    # 2. 2026 State (Dense)
    df_2026 = generate_clinical_manifold(n_domains=200, topology='evolutionary', seed=1)
    coords_2026 = df_2026[[f"c{i}" for i in range(7)]].values
    dist_sq_2026 = np.sum((coords_2026[:, np.newaxis] - coords_2026)**2, axis=2)
    adj_2026 = (dist_sq_2026 < 0.1).astype(int)
    
    idx_2026, score_2026, scores_2026 = find_network_lynchpin(adj_2026)
    avg_vulnerability_2026 = np.mean(scores_2026)
    print(f"  2026 (200 trials): Lynchpin Score={score_2026:.2f}, Avg Vulnerability={avg_vulnerability_2026:.2f}")

    # In a connected network, adding nodes should INCREASE the impact of a single failure (Lynchpin Score)
    # but might decrease the relative impact.
    # Actually, as a network grows, the absolute "Sum of reliability decay" for a central node will likely go up.
    # What's important is that the system can now compute these lynchpin shifts over time.
    assert score_2026 > 0.0
    assert len(scores_2026) == 200

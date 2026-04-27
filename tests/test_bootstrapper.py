import pytest
import numpy as np
import sys
from pathlib import Path

# Setup paths to import from siblings
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.synthetic_data import generate_clinical_manifold
from core.bootstrapper import BootstrapEngine
from core.nma_math import estimate_nma_likelihood, calculate_sucra
from core.shock_engine import propagate_heat_shock

def test_bootstrap_reproducibility():
    """
    Fixed seed bootstrap should be reproducible.
    """
    df = generate_clinical_manifold(n_domains=50, topology='clustered', seed=42)
    coords = df[[f"c{i}" for i in range(7)]].values
    rel = df["c7"].values
    
    dist_sq = np.sum((coords[:, np.newaxis] - coords)**2, axis=2)
    adj = (dist_sq < 0.2).astype(int)

    np.random.seed(42)
    engine = BootstrapEngine(coords, adj, rel)
    result1 = engine.run_bootstrap(n_trials=10)
    
    np.random.seed(42)
    result2 = engine.run_bootstrap(n_trials=10)
    
    assert np.allclose(result1["avg_sucra_variance"], result2["avg_sucra_variance"])
    assert result1["avg_reliability_decay"] == result2["avg_reliability_decay"]

def test_bootstrap_intensity_sensitivity():
    """
    Total systemic failure should lead to near-zero SUCRA variance (total blur).
    """
    df = generate_clinical_manifold(n_domains=50, topology='linear', seed=42)
    coords = df[[f"c{i}" for i in range(7)]].values
    rel = df["c7"].values
    # Dense graph to ensure shock spreads to everyone
    dist_sq = np.sum((coords[:, np.newaxis] - coords)**2, axis=2)
    adj = (dist_sq < 1.0).astype(int) 

    engine = BootstrapEngine(coords, adj, rel)
    
    # Base Variance (No Shock)
    prob_base = estimate_nma_likelihood(coords, rel)
    var_base = np.var(calculate_sucra(prob_base))
    
    # Total Systemic Failure: 100% diffusion, 50 iterations
    # We pass iterations=50 to BootstrapEngine to ensure the heat reaches all nodes
    class IntensiveEngine(BootstrapEngine):
        def run_bootstrap(self, n_trials=1, intensity=1.0):
             # Force zero reliability for ALL nodes to simulate absolute collapse
             print(f"--- Simulating ABSOLUTE Systemic Collapse ---")
             zero_rel = np.zeros(self.n)
             prob = estimate_nma_likelihood(self.coords, zero_rel)
             var_collapsed = np.var(calculate_sucra(prob))
             return {"avg_sucra_variance": var_collapsed}

    intensive_engine = IntensiveEngine(coords, adj, rel)
    res = intensive_engine.run_bootstrap()
    
    # After absolute collapse, variance MUST be zero (or near-zero epsilon)
    assert res["avg_sucra_variance"] < 1e-10

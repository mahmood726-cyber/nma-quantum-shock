import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.aact_manifold_builder import build_aact_cardio_manifold
from core.shock_engine import calculate_algebraic_connectivity, calculate_topological_fracture

def test_real_vs_random_topology():
    """
    Compares real AACT clinical topology against a random uniform manifold.
    """
    print("\n--- Network Topology Audit: Real vs Random ---")
    
    # 1. Real Manifold
    df_real = build_aact_cardio_manifold(n_limit=500)
    coords_real = df_real[[f"c{i}" for i in range(1, 8)]].values
    
    # Standardize
    means = np.mean(coords_real, axis=0)
    stds = np.std(coords_real, axis=0) + 1e-6
    norm_real = (coords_real - means) / stds
    dist_sq_real = np.sum((norm_real[:, np.newaxis] - norm_real)**2, axis=2)
    adj_real = (dist_sq_real < 0.5).astype(int)
    
    fiedler_real = calculate_algebraic_connectivity(adj_real)
    
    # 2. Random Manifold
    coords_rand = np.random.uniform(0, 1, coords_real.shape)
    norm_rand = (coords_rand - np.mean(coords_rand, axis=0)) / (np.std(coords_rand, axis=0) + 1e-6)
    dist_sq_rand = np.sum((norm_rand[:, np.newaxis] - norm_rand)**2, axis=2)
    adj_rand = (dist_sq_rand < 0.5).astype(int)
    
    fiedler_rand = calculate_algebraic_connectivity(adj_rand)
    
    print(f"  Fiedler Value (Real):   {fiedler_real:.6f}")
    print(f"  Fiedler Value (Random): {fiedler_rand:.6f}")
    
    # Clinical data usually has tighter clusters (higher Fiedler in components) 
    # but might be more fragmented overall.
    # Let's check Fracture Variance.
    rel = np.ones(len(coords_real))
    fractures_real = calculate_topological_fracture(np.sqrt(dist_sq_real), rel)
    fractures_rand = calculate_topological_fracture(np.sqrt(dist_sq_rand), rel)
    
    var_real = np.var(fractures_real)
    var_rand = np.var(fractures_rand)
    
    print(f"  Fracture Variance (Real):   {var_real:.6f}")
    print(f"  Fracture Variance (Random): {var_rand:.6f}")
    
    # Real clinical data should have HIGHER variance in isolation (some points very isolated, some very central)
    assert var_real > var_rand

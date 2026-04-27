import time
import sys
import numpy as np
from pathlib import Path
import pandas as pd

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.synthetic_data import generate_clinical_manifold
from core.nma_math import estimate_nma_likelihood, calculate_sucra, project_7d_to_2d
from core.shock_engine import propagate_heat_shock

def run_massive_stress_test(n_domains=5000):
    print(f"--- MASSIVE DATA STRESS TEST: {n_domains} DOMAINS ---")
    
    # 1. Generation
    start = time.time()
    df = generate_clinical_manifold(n_domains=n_domains, topology='multi-component')
    coords = df[[f"c{i}" for i in range(7)]].values
    reliability = df["c7"].values
    print(f"  [DONE] Generation: {time.time() - start:.4f}s")
    
    # 2. Math Operations (Likelihood is O(N^2))
    start = time.time()
    # To avoid O(N^2) memory crash on 5000x5000 (200MB as float64, manageable)
    prob_matrix = estimate_nma_likelihood(coords, reliability)
    sucra = calculate_sucra(prob_matrix)
    print(f"  [DONE] Math Ops: {time.time() - start:.4f}s")
    
    # 3. PCA Projection
    start = time.time()
    coords_2d = project_7d_to_2d(coords)
    print(f"  [DONE] PCA Projection: {time.time() - start:.4f}s")
    
    # 4. Adjacency & Shock (Memory intensive O(N^2))
    start = time.time()
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    norm_coords = (coords - means) / stds
    # Memory optimization: compute dist_sq in chunks if needed, but 5000x5000 is 200MB
    dist_sq = np.sum((norm_coords[:, np.newaxis] - norm_coords)**2, axis=2)
    adj = (dist_sq < 0.5).astype(np.int8) # Use int8 to save memory
    shocked_rel = propagate_heat_shock(adj, 0, iterations=5, diffusion=0.1)
    print(f"  [DONE] Shock Propagation: {time.time() - start:.4f}s")

if __name__ == "__main__":
    run_massive_stress_test(5000)

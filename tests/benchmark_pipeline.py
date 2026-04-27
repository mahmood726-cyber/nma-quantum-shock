import time
import sys
import numpy as np
from pathlib import Path
import json

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.synthetic_data import generate_clinical_manifold
from core.nma_math import estimate_nma_likelihood, calculate_sucra, calculate_ranking_entropy, project_7d_to_2d
from core.shock_engine import propagate_heat_shock, calculate_topological_fracture

def run_benchmark(n_domains=100):
    print(f"--- Benchmarking NMA Quantum Shock with {n_domains} domains ---")
    
    # 1. Generate Synthetic Manifold
    start = time.time()
    df = generate_clinical_manifold(n_domains=n_domains, topology='clustered')
    coords = df[[f"c{i}" for i in range(7)]].values
    reliability = df["c7"].values
    gen_time = time.time() - start
    
    # 2. Math Operations
    start = time.time()
    prob_matrix = estimate_nma_likelihood(coords, reliability)
    sucra_base = calculate_sucra(prob_matrix)
    entropy_base = calculate_ranking_entropy(prob_matrix)
    math_time = time.time() - start
    
    # 3. PCA Projection
    start = time.time()
    coords_2d = project_7d_to_2d(coords)
    pca_time = time.time() - start
    
    # 4. Evidence Adjacency (n x n operations)
    start = time.time()
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    norm_coords = (coords - means) / stds
    dist_sq = np.sum((norm_coords[:, np.newaxis] - norm_coords)**2, axis=2)
    adj = (dist_sq < 1.0).astype(int)
    adj_time = time.time() - start
    
    # 5. Shock & Resilience
    start = time.time()
    shocked_reliability = propagate_heat_shock(adj, 0, iterations=10, diffusion=0.2)
    shocked_prob = estimate_nma_likelihood(coords, shocked_reliability)
    sucra_shocked = calculate_sucra(shocked_prob)
    entropy_shocked = calculate_ranking_entropy(shocked_prob)
    shock_time = time.time() - start
    
    # 6. Fracture Scores
    start = time.time()
    dist = np.sqrt(dist_sq)
    fractures = calculate_topological_fracture(dist, reliability)
    fracture_time = time.time() - start
    
    total_time = gen_time + math_time + pca_time + adj_time + shock_time + fracture_time
    
    print(f"  [PASS] Benchmark Results:")
    print(f"  - Total Time:    {total_time:.4f}s")
    print(f"  - Math Ops:      {math_time:.4f}s")
    print(f"  - Adjacency:     {adj_time:.4f}s")
    print(f"  - Heat Shock:    {shock_time:.4f}s")
    print(f"  - Fracture Sc:   {fracture_time:.4f}s")
    
    return {
        "n_domains": n_domains,
        "total_time": total_time,
        "math_time": math_time,
        "adj_time": adj_time,
        "shock_time": shock_time,
        "fracture_time": fracture_time
    }

if __name__ == "__main__":
    sizes = [100, 500, 1000]
    results = []
    for s in sizes:
        results.append(run_benchmark(s))
        
    out_path = Path("tests/benchmark_results.json")
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Benchmark complete. Results saved to {out_path}")

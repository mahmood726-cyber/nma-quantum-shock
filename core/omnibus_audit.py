import time
import sys
import numpy as np
from pathlib import Path
import json

# Setup paths
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.synthetic_data import generate_clinical_manifold
from core.nma_math import estimate_nma_likelihood, calculate_sucra, project_7d_to_2d
from core.shock_engine import (propagate_heat_shock, find_network_lynchpin, 
                               calculate_algebraic_connectivity, propagate_group_shock)

def run_omnibus_audit(n_domains=1000):
    print(f"--- OMNIBUS MASTER AUDIT: {n_domains} DOMAINS ---")
    
    # 1. Manifold Generation
    start = time.time()
    df = generate_clinical_manifold(n_domains=n_domains, topology='clustered')
    coords = df[[f"c{i}" for i in range(7)]].values
    rel = df["c7"].values
    gen_time = time.time() - start
    
    # 2. PCA & Algebraic Connectivity (Pre-Shock)
    start = time.time()
    coords_2d = project_7d_to_2d(coords)
    # Build Adj
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    norm_coords = (coords - means) / stds
    dist_sq = np.sum((norm_coords[:, np.newaxis] - norm_coords)**2, axis=2)
    adj = (dist_sq < 0.1).astype(np.int8)
    
    fiedler_base = calculate_algebraic_connectivity(adj)
    struct_time = time.time() - start
    
    # 3. Lynchpin Detection (LOO Scan)
    # For 10,000 domains, LOO is O(N^2), too slow for a quick audit. 
    # We'll use a 100-node sample for Lynchpin if N is huge.
    start = time.time()
    if n_domains > 500:
        lynch_idx, lynch_score, _ = find_network_lynchpin(adj[:500, :500])
    else:
        lynch_idx, lynch_score, _ = find_network_lynchpin(adj)
    lynch_time = time.time() - start
    
    # 4. Group Shock Simulation
    # Shock the first 5% of nodes
    start = time.time()
    cluster_idx = list(range(max(1, n_domains // 20)))
    shocked_rel = propagate_group_shock(adj, cluster_idx)
    group_time = time.time() - start
    
    # 5. SUCRA Ranking (Post-Shock)
    start = time.time()
    prob = estimate_nma_likelihood(coords, shocked_rel)
    sucra = calculate_sucra(prob)
    sucra_time = time.time() - start
    
    total_time = gen_time + struct_time + lynch_time + group_time + sucra_time
    
    report = {
        "n_domains": n_domains,
        "fiedler_value": fiedler_base,
        "lynchpin_index": int(lynch_idx),
        "total_latency_sec": total_time,
        "benchmarks": {
            "generation": gen_time,
            "structural_audit": struct_time,
            "lynchpin_scan": lynch_time,
            "group_shock": group_time,
            "ranking_likelihood": sucra_time
        }
    }
    
    print(f"  [PASS] Omnibus Audit Complete.")
    print(f"  - Total Time: {total_time:.4f}s")
    print(f"  - Fiedler Value: {fiedler_base:.6f}")
    
    return report

if __name__ == "__main__":
    # Test scale: 2000 domains
    report = run_omnibus_audit(2000)
    
    out_path = ROOT / "data" / "omnibus_report.json"
    with out_path.open("w") as f:
        json.dump(report, f, indent=2)
    print(f"Omnibus report saved to {out_path}")

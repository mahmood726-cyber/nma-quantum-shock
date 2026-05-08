import json
import datetime
import sys
from pathlib import Path
import numpy as np

# Setup paths
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.aact_manifold_builder import aact_snapshot_timestamp, build_aact_cardio_manifold
from core.nma_math import estimate_nma_likelihood, calculate_sucra, calculate_ranking_entropy, project_7d_to_2d
from core.shock_engine import propagate_group_shock, calculate_topological_fracture

def run_aact_audit():
    print("--- STARTING AACT REAL-WORLD QUANTUM AUDIT ---")
    
    # 1. Build Real Manifold
    df = build_aact_cardio_manifold(n_limit=1000)
    n = len(df)
    
    coords = df[[f"c{i}" for i in range(1, 8)]].values
    treatments = df["domain_name"].tolist()
    
    # 2. Build Adjacency (Enrollment/Phase/Time network)
    # Standardize first
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    norm_coords = (coords - means) / stds
    dist_sq = np.sum((norm_coords[:, np.newaxis] - norm_coords)**2, axis=2)
    adj = (dist_sq < 0.3).astype(int) 
    
    # 3. Primary Shocks: ALL Real Retractions
    retracted_indices = df.index[df['is_retracted']].tolist()
    print(f"  [AUDIT] Found {len(retracted_indices)} actual retractions in the AACT cardio set.")
    
    # 4. Base State
    base_rel = np.ones(n)
    prob_base = estimate_nma_likelihood(coords, base_rel)
    sucra_base = calculate_sucra(prob_base)
    
    # 5. Real-World Propagation
    shocked_rel = propagate_group_shock(adj, retracted_indices, iterations=10, diffusion=0.2)
    
    # 6. Outcome
    prob_shocked = estimate_nma_likelihood(coords, shocked_rel)
    sucra_shocked = calculate_sucra(prob_shocked)
    entropy_shocked = calculate_ranking_entropy(prob_shocked)
    
    # 7. Visualization Map
    coords_2d = project_7d_to_2d(coords)
    dist = np.sqrt(dist_sq)
    fractures = calculate_topological_fracture(dist, shocked_rel)
    
    # 8. Report
    output = {
        "audit": {
            "methodology": "AACT Large-Scale Real-World Audit",
            "timestamp": aact_snapshot_timestamp(),
            "n_domains": n,
            "n_real_retractions": len(retracted_indices),
            "gsp_integrity_report": [
                {"feature": "Data Source", "implementation": "Real (AACT)", "source": "studies.txt / retractions.txt"},
                {"feature": "Clinical Adjacency", "implementation": "Empirical (Enrollment/Phase/Time)", "source": "AACT Manifold"}
            ]
        },
        "results": []
    }
    
    for i in range(n):
        output["results"].append({
            "treatment": treatments[i],
            "x": float(coords_2d[i, 0]),
            "y": float(coords_2d[i, 1]),
            "resilience": float(shocked_rel[i]),
            "sucra_base": float(sucra_base[i]),
            "sucra_shocked": float(sucra_shocked[i]),
            "entropy": float(entropy_shocked[i]),
            "fracture": float(fractures[i]),
            "is_retracted": bool(df.iloc[i]['is_retracted'])
        })
        
    data_path = ROOT / "data" / "aact_shock_results.json"
    with data_path.open("w") as f:
        json.dump(output, f, indent=2)
        
    print(f"--- AACT Real-World Audit Complete. Data saved to {data_path} ---")
    return output

if __name__ == "__main__":
    run_aact_audit()

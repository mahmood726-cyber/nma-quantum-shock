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

def run_real_world_audit():
    print("--- STARTING REAL-WORLD QUANTUM SHOCK AUDIT ---")
    
    # 1. Load Real Data
    df = build_aact_cardio_manifold(n_limit=1000)
    n = len(df)
    
    coords = df[[f"c{i}" for i in range(1, 8)]].values
    treatments = df["domain_name"].tolist()
    
    # Base Reliability (from CSV or 1.0)
    base_rel = np.ones(n) 
    
    # 2. Build Adjacency from Real Manifold Distances
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    norm_coords = (coords - means) / stds
    dist_sq = np.sum((norm_coords[:, np.newaxis] - norm_coords)**2, axis=2)
    adj = (dist_sq < 0.5).astype(int) # Adjacency threshold
    
    # 3. Identify Real Shock Sources (Retracted trials)
    retracted_indices = df.index[df['is_retracted']].tolist()
    if not retracted_indices:
        raise ValueError(
            "No real-world retractions found in the audit payload; "
            "refusing to simulate a synthetic fallback shock source."
        )
    
    # 4. Base Rankings
    prob_base = estimate_nma_likelihood(coords, base_rel)
    sucra_base = calculate_sucra(prob_base)
    entropy_base = calculate_ranking_entropy(prob_base)
    
    # 5. Propagate Real-World Group Shock
    print(f"  Shocking {len(retracted_indices)} retracted trials: {retracted_indices}")
    shocked_rel = propagate_group_shock(adj, retracted_indices, iterations=10, diffusion=0.2)
    
    # 6. Post-Shock Rankings
    prob_shocked = estimate_nma_likelihood(coords, shocked_rel)
    sucra_shocked = calculate_sucra(prob_shocked)
    entropy_shocked = calculate_ranking_entropy(prob_shocked)
    
    # 7. Fracture & PCA
    coords_2d = project_7d_to_2d(coords)
    dist = np.sqrt(dist_sq)
    fractures = calculate_topological_fracture(dist, shocked_rel)
    
    # 8. Export Results
    output = {
        "audit": {
            "methodology": "NMA Real-World Resilience Audit (AACT-2026)",
            "timestamp": aact_snapshot_timestamp(),
            "target": "AACT Cardiology Manifold",
            "n_retractions_found": len(retracted_indices),
            "gsp_integrity_report": [
                {"feature": "Clinical Data", "implementation": "Real (AACT)", "source": "studies.txt / conditions.txt"},
                {"feature": "Retraction Status", "implementation": "Real (AACT)", "source": "retractions.txt"}
            ]
        },
        "results": []
    }
    
    for i in range(n):
        output["results"].append({
            "treatment": treatments[i],
            "x": float(coords_2d[i, 0]),
            "y": float(coords_2d[i, 1]),
            "reliability_base": float(base_rel[i]),
            "reliability_shocked": float(shocked_rel[i]),
            "sucra_base": float(sucra_base[i]),
            "sucra_shocked": float(sucra_shocked[i]),
            "entropy_base": float(entropy_base[i]),
            "entropy_shocked": float(entropy_shocked[i]),
            "fracture_score": float(fractures[i]),
            "is_retracted": bool(df.iloc[i]['is_retracted'])
        })
        
    data_path = ROOT / "data" / "real_shock_results.json"
    with data_path.open("w") as f:
        json.dump(output, f, indent=2)
        
    print(f"--- Real-World Audit Complete. Data saved to {data_path} ---")
    return output

if __name__ == "__main__":
    run_real_world_audit()

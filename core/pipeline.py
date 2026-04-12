import csv
import datetime
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.nma_math import simulate_nma_rankings, calculate_sucra
from core.shock_engine import propagate_nma_shock, calculate_topological_fracture

# Point to the 7D artifact generated in the tda-meta project
RAW_DATA_CSV = REPO_ROOT.parent / "tda-meta" / "data" / "raw_domains.csv"
DATA_PATH = REPO_ROOT / "data" / "shock_results.json"
JS_DATA_PATH = REPO_ROOT / "data" / "shock_results.js"

def run_audit():
    # 1. Ingest 7D Data
    domains = []
    if not RAW_DATA_CSV.exists():
        print(f"Error: 7D manifold not found at {RAW_DATA_CSV}. Run tda-meta pipeline first.")
        return

    with RAW_DATA_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Extract clinical/geo coords
            coord_keys = sorted([k for k in row.keys() if k.startswith('c') and k[1:].isdigit()])
            domains.append({
                "name": row["domain_name"],
                "coords": [float(row[k]) for k in coord_keys],
                "reliability": float(row.get("c7", 1.0))
            })

    n = len(domains)
    treatments = [d["name"] for d in domains]
    reliability = np.array([d["reliability"] for d in domains])
    
    # 2. Base Ranking State (Simulated NMA)
    prob_matrix = simulate_nma_rankings(n, noise=0.05)
    sucra_base = calculate_sucra(prob_matrix)
    
    # 3. Evidence Adjacency (Clinical Distance Network)
    coords = np.array([d["coords"] for d in domains])
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0)
    stds[stds == 0] = 1.0
    norm_coords = (coords - means) / stds
    
    dist_sq = np.sum((norm_coords[:, np.newaxis] - norm_coords)**2, axis=2)
    # Adjacency: Nodes are connected if clinical distance < 1.0
    adj = (dist_sq < 1.0).astype(int)
    
    # 4. Ranking Collapse & Shock
    shocked_prob = prob_matrix.copy()
    for i in range(n):
        # Entropy Increase: As reliability drops, the ranking distribution flattens
        noise_factor = (1.0 - reliability[i]) * 2.0
        row_probs = np.exp(-0.5 * ((np.arange(n) - i) / (0.1 + noise_factor))**2)
        shocked_prob[i] = row_probs / np.sum(row_probs)
            
    sucra_shocked = calculate_sucra(shocked_prob)
    
    # 5. Topological Fracture
    dist = np.sqrt(dist_sq)
    fractures = calculate_topological_fracture(dist, reliability)
    
    output = {
        "audit": {
            "methodology": "NMA Quantum Shock Auditor (v2026) - [7D-Clinical-Aware]",
            "timestamp": datetime.datetime.now().isoformat(),
            "target": "7D Clinical Manifold (AACT-2026)",
            "n_domains": n
        },
        "results": []
    }
    
    for i in range(n):
        output["results"].append({
            "treatment": treatments[i],
            "reliability": float(reliability[i]),
            "sucra_base": float(sucra_base[i]),
            "sucra_shocked": float(sucra_shocked[i]),
            "fracture_score": float(fractures[i]),
            "status": "RETRACTED" if reliability[i] == 0 else ("SHOCKED" if reliability[i] < 1.0 else "STABLE")
        })
        
    with DATA_PATH.open("w") as f:
        json.dump(output, f, indent=2)
        
    with JS_DATA_PATH.open("w") as f:
        f.write(f"window.__SHOCK_DATA__ = {json.dumps(output, indent=2)};\n")
        
    print(f"NMA Quantum Shock audit complete for {n} domains. Data saved to {DATA_PATH}")

if __name__ == "__main__":
    run_audit()

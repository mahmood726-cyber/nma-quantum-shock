import csv
import datetime
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.nma_math import estimate_nma_likelihood, calculate_sucra, calculate_ranking_entropy, project_7d_to_2d
from core.shock_engine import propagate_heat_shock, calculate_topological_fracture

# GSP Rule: Proof-of-Ingredient. Verify external data dependency.
RAW_DATA_CSV = REPO_ROOT.parent / "tda-meta" / "data" / "raw_domains.csv"
DATA_PATH = REPO_ROOT / "data" / "shock_results.json"
JS_DATA_PATH = REPO_ROOT / "data" / "shock_results.js"

def run_audit():
    # 1. Ingest 7D Data (Proof-of-Ingredient)
    if not RAW_DATA_CSV.exists():
        raise FileNotFoundError(f"CRITICAL: 7D manifold not found at {RAW_DATA_CSV}. Hand-off to Claude Code for data-bridge.")

    domains = []
    print(f"--- GSP Proof-of-Ingredient: Reading {RAW_DATA_CSV.name} ---")
    with RAW_DATA_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            # Extract clinical/geo coords
            coord_keys = sorted([k for k in row.keys() if k.startswith('c') and k[1:].isdigit()])
            domains.append({
                "name": row["domain_name"],
                "coords": [float(row[k]) for k in coord_keys],
                "reliability": float(row.get("c7", 1.0)),
                "locator": row.get("locator", "UNCERTIFIED"),
                "hash": row.get("source_hash", "0x0000")
            })

    n = len(domains)
    treatments = [d["name"] for d in domains]
    coords = np.array([d["coords"] for d in domains])
    reliability = np.array([d["reliability"] for d in domains])

    # 2. Base Ranking State & Entropy
    prob_matrix = estimate_nma_likelihood(coords, reliability)
    sucra_base = calculate_sucra(prob_matrix)
    entropy_base = calculate_ranking_entropy(prob_matrix)

    # 3. PCA Projection for Visualization
    coords_2d = project_7d_to_2d(coords)

    # 4. Evidence Adjacency (Clinical Distance Network)
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    norm_coords = (coords - means) / stds
    dist_sq = np.sum((norm_coords[:, np.newaxis] - norm_coords)**2, axis=2)
    adj = (dist_sq < 1.0).astype(int)

    # 5. Heat-Kernel Shock (Shock Treatment 0)
    # Target Treatment 0 for retraction
    shocked_reliability = propagate_heat_shock(adj, 0, iterations=10, diffusion=0.2)
    shocked_prob = estimate_nma_likelihood(coords, shocked_reliability)
    sucra_shocked = calculate_sucra(shocked_prob)
    entropy_shocked = calculate_ranking_entropy(shocked_prob)

    # 6. Topological Fracture
    dist = np.sqrt(dist_sq)
    fractures = calculate_topological_fracture(dist, reliability)

    # GSP Rule: Hardcode Disclosure
    gsp_integrity_report = [
        {"feature": "Treatment Manifold (7D)", "implementation": "Dynamic (PCA Projected)", "source": "tda-meta/data/raw_domains.csv"},      
        {"feature": "NMA Ranking Likelihood", "implementation": "Dynamic (Entropy Quantified)", "source": "nma_math.py"},       
        {"feature": "Shock Mechanism", "implementation": "Heat-Kernel Diffusion", "source": "shock_engine.py"}
    ]

    output = {
        "audit": {
            "methodology": "NMA Quantum Shock Auditor (v2026) - [7D-Clinical-Aware]",
            "timestamp": datetime.datetime.now().isoformat(),
            "target": "7D Clinical Manifold (AACT-2026)",
            "n_domains": n,
            "gsp_integrity_report": gsp_integrity_report
        },
        "results": []
    }

    for i in range(n):
        output["results"].append({
            "treatment": treatments[i],
            "x": float(coords_2d[i, 0]),
            "y": float(coords_2d[i, 1]),
            "reliability": float(reliability[i]),
            "shocked_reliability": float(shocked_reliability[i]),
            "sucra_base": float(sucra_base[i]),
            "sucra_shocked": float(sucra_shocked[i]),
            "entropy_base": float(entropy_base[i]),
            "entropy_shocked": float(entropy_shocked[i]),
            "fracture_score": float(fractures[i]),
            "status": "RETRACTED" if i == 0 else ("SHOCKED" if shocked_reliability[i] < 0.9 else "STABLE"),
            "truth_cert": {
                "locator": domains[i]["locator"],
                "hash": domains[i]["hash"]
            }
        })

    with DATA_PATH.open("w") as f:        json.dump(output, f, indent=2)

    with JS_DATA_PATH.open("w") as f:
        f.write(f"window.__SHOCK_DATA__ = {json.dumps(output, indent=2)};\n")

    print(f"NMA Quantum Shock audit complete for {n} domains. Data saved to {DATA_PATH}")

if __name__ == "__main__":
    run_audit()

import sys
import numpy as np
from pathlib import Path
import pandas as pd
import json

# Setup paths to import from sibling projects
ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = ROOT.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for project in ['evidence-collapsar', 'retraction-gravity', 'tda-meta']:
    proj_path = str(WORKSPACE_ROOT / project)
    if proj_path not in sys.path:
        sys.path.insert(0, proj_path)

# Imports from NMA Quantum Shock
from core.synthetic_data import generate_clinical_manifold
from core.nma_math import estimate_nma_likelihood, calculate_sucra, calculate_ranking_entropy
from core.shock_engine import propagate_heat_shock, find_network_lynchpin
from core.multi_persona import generate_multi_persona_report

# Imports from sibling projects
try:
    from core.math import quantum_superposition_state, collapse_evidence_wave, collapse_factor
except ImportError:
    # If path conflicts occur, we might need to load dynamically. But assuming sys.path works.
    pass

def run_grand_synthesis(n_domains=100):
    print(f"--- RUNNING GRAND SYNTHESIS: CONCORDANCE ENGINE ({n_domains} DOMAINS) ---")
    
    # 1. Generate Evolutionary Clinical Manifold
    df = generate_clinical_manifold(n_domains=n_domains, topology='evolutionary', seed=42)
    coords = df[[f"c{i}" for i in range(7)]].values
    
    # 2. Retraction Gravity: Integrity Scoring
    # Dynamically importing to avoid namespace collisions with 'core.math'
    import importlib.util
    spec_rg = importlib.util.spec_from_file_location("rg_math", str(WORKSPACE_ROOT / "retraction-gravity" / "core" / "math.py"))
    rg_math = importlib.util.module_from_spec(spec_rg)
    spec_rg.loader.exec_module(rg_math)
    
    integrity_scores = []
    for i in range(n_domains):
        # Simulate Benford and GRIM tests on synthetic trial sizes/means
        sim_mean = coords[i, 0] * 100
        sim_n = int(coords[i, 1] * 1000 + 50)
        benford_score = rg_math.benford_law_test([sim_mean, sim_n, coords[i, 2]*100])
        grim_score = rg_math.grim_test(sim_mean, sim_n)
        integrity_scores.append((benford_score + grim_score) / 2.0)
    
    integrity_scores = np.array(integrity_scores)
    df["integrity_score"] = integrity_scores
    print(f"  [1] Integrity Scored: Average={np.mean(integrity_scores):.2f}")
    
    # 3. Evidence Collapsar: Quantum Entropy
    spec_ec = importlib.util.spec_from_file_location("ec_math", str(WORKSPACE_ROOT / "evidence-collapsar" / "core" / "math.py"))
    ec_math = importlib.util.module_from_spec(spec_ec)
    spec_ec.loader.exec_module(ec_math)
    
    quantum_entropies = []
    for i in range(n_domains):
        effect_size = coords[i, 3] + 0.1 # Positive effect
        std_error = coords[i, 4] + 0.01
        bias_prob = 1.0 - integrity_scores[i]
        
        state = ec_math.quantum_superposition_state(effect_size, std_error, bias_prob)
        # Collapse with a single state to get base entropy
        _, entropy = ec_math.collapse_evidence_wave([state], [1.0])
        quantum_entropies.append(entropy)
        
    quantum_entropies = np.array(quantum_entropies)
    print(f"  [2] Quantum Entropy Calculated: Average={np.mean(quantum_entropies):.2f}")
    
    # 4. TDA-Meta: Persistent Homology & Voids
    spec_tda = importlib.util.spec_from_file_location("tda_math", str(WORKSPACE_ROOT / "tda-meta" / "core" / "math.py"))
    tda_math = importlib.util.module_from_spec(spec_tda)
    spec_tda.loader.exec_module(tda_math)
    
    dist_matrix = tda_math.calculate_distance_matrix(coords)
    # Inject reliability into TDA
    labels = df["domain_name"].tolist()
    gaps, _ = tda_math.simplified_persistent_homology(dist_matrix.copy(), labels, coords)
    
    anomalous_gaps = [g for g in gaps if g["is_anomalous"]]
    print(f"  [3] TDA Persistent Homology: Found {len(anomalous_gaps)} extreme topological voids.")
    
    # 5. NMA Quantum Shock: Lynchpin & Heat Diffusion
    # Build Adjacency
    adj = (dist_matrix < 0.5).astype(int)
    
    # Find Lynchpin
    lynchpin_idx, max_decay, all_decays = find_network_lynchpin(adj)
    print(f"  [4] NMA Shock: Lynchpin is {labels[lynchpin_idx]} (Decay={max_decay:.2f})")
    
    # Propagate Shock
    post_shock_reliability = propagate_heat_shock(adj, lynchpin_idx, iterations=10, diffusion=0.2)
    print(f"  [5] Shock Propagated: Network average reliability dropped to {np.mean(post_shock_reliability):.2f}")
    
    # 6. Global Synthesis: Final Collapsar SUCRA Shrinkage
    prob_matrix = estimate_nma_likelihood(coords, post_shock_reliability)
    sucra_base = calculate_sucra(prob_matrix)
    
    final_sucra = []
    for i in range(n_domains):
        # Shrink SUCRA based on Quantum Entropy and Post-Shock Reliability
        validity = post_shock_reliability[i]
        c_factor = ec_math.collapse_factor(validity, quantum_entropies[i])
        # SUCRA shrinks toward 0.5 (null ranking)
        shrunk_sucra = 0.5 + (sucra_base[i] - 0.5) * c_factor
        final_sucra.append(shrunk_sucra)
        
    print(f"  [6] Grand Synthesis Complete: Base SUCRA Var={np.var(sucra_base):.4f}, Shrunk SUCRA Var={np.var(final_sucra):.4f}")
    
    sucra_var_ratio = np.var(final_sucra) / (np.var(sucra_base) + 1e-12)

    intermediate_result = {
        "n_domains": n_domains,
        "max_decay": float(max_decay),
        "anomalous_voids": len(anomalous_gaps),
        "avg_quantum_entropy": float(np.mean(quantum_entropies)),
        "avg_post_shock_reliability": float(np.mean(post_shock_reliability)),
        "sucra_variance_ratio": float(sucra_var_ratio)
    }

    persona_report = generate_multi_persona_report(intermediate_result)
    print(f"  [7] Multi-Persona Audit: {len(persona_report)} reviews completed.")

    final_result = {
        **intermediate_result,
        "lynchpin": labels[lynchpin_idx],
        "multi_persona_audit": persona_report
    }
    
    return final_result

if __name__ == "__main__":
    result = run_grand_synthesis(200)
    
    out_path = ROOT / "data" / "grand_synthesis.json"
    with out_path.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"\nArtifact saved to {out_path}")
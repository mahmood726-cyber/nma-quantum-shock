import numpy as np
import sys
from pathlib import Path

# Setup paths to import from siblings
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.nma_math import estimate_nma_likelihood, calculate_sucra
from core.shock_engine import propagate_heat_shock

class BootstrapEngine:
    """
    Executes multiple Monte Carlo shock simulations to quantify portfolio-wide fragility.
    """
    def __init__(self, coords, adj, base_reliability):
        self.coords = coords
        self.adj = adj
        self.base_reliability = base_reliability
        self.n = len(coords)

    def run_bootstrap(self, n_trials=100, intensity=0.2):
        print(f"--- Running Bootstrap Resilience Audit ({n_trials} trials) ---")
        
        sucra_variance_history = []
        reliability_decay_history = []
        
        for i in range(n_trials):
            # 1. Select a random node to shock
            shock_target = np.random.randint(0, self.n)
            
            # 2. Propagate shock
            shocked_rel = propagate_heat_shock(self.adj, shock_target, iterations=10, diffusion=intensity)
            
            # 3. Calculate SUCRA rankings
            prob = estimate_nma_likelihood(self.coords, shocked_rel)
            sucra = calculate_sucra(prob)
            
            # 4. Measure SUCRA Variance (Lower variance = Higher Ranking Fragility/Blur)
            sucra_variance_history.append(np.var(sucra))
            # 5. Measure Systemic Decay
            reliability_decay_history.append(np.sum(1.0 - shocked_rel))
            
        avg_fragility = np.mean(sucra_variance_history)
        avg_decay = np.mean(reliability_decay_history)
        
        print(f"  [DONE] Bootstrap Portfolio Audit:")
        print(f"  - Avg SUCRA Variance: {avg_fragility:.4f}")
        print(f"  - Avg Systemic Decay: {avg_decay:.2f} nodes")
        
        return {
            "n_trials": n_trials,
            "avg_sucra_variance": float(avg_fragility),
            "avg_reliability_decay": float(avg_decay),
            "raw_variances": [float(v) for v in sucra_variance_history]
        }

if __name__ == "__main__":
    # Test on small manifold
    from core.synthetic_data import generate_clinical_manifold
    df = generate_clinical_manifold(n_domains=100, topology='clustered')
    coords = df[[f"c{i}" for i in range(7)]].values
    rel = df["c7"].values
    
    # Build Adj
    dist_sq = np.sum((coords[:, np.newaxis] - coords)**2, axis=2)
    adj = (dist_sq < 0.1).astype(int)
    
    engine = BootstrapEngine(coords, adj, rel)
    engine.run_bootstrap(n_trials=20)

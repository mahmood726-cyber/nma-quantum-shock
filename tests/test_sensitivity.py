import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.shock_engine import propagate_heat_shock

def measure_shock_radius(n=50, diffusion=0.2, iterations=10):
    """
    Measures the "Shock Radius" (nodes with > 10% decay) on a linear chain.
    """
    # 0-1-2-...-n
    adj = np.zeros((n, n))
    for i in range(n-1):
        adj[i, i+1] = adj[i+1, i] = 1

    # Shock end node 0
    rel = propagate_heat_shock(adj, 0, iterations=iterations, diffusion=diffusion)
    # Count how many nodes have reliability < 0.9 (Shocked)
    shocked_count = np.sum(rel < 0.9)
    return shocked_count

def test_sensitivity_sweep():
    print("--- Shock Sensitivity Analysis (Linear Chain, n=50) ---")
    
    # Sweep 1: Vary Diffusion
    print("\nVarying Diffusion (iterations=10):")
    for d in [0.05, 0.1, 0.2, 0.4]:
        radius = measure_shock_radius(diffusion=d)
        print(f"  Diffusion: {d:4.2f} -> Shock Radius: {radius:2d} nodes")
        
    # Sweep 2: Vary Iterations
    print("\nVarying Iterations (diffusion=0.2):")
    for i in [1, 5, 10, 20]:
        radius = measure_shock_radius(iterations=i)
        print(f"  Iterations: {i:2d} -> Shock Radius: {radius:2d} nodes")

if __name__ == "__main__":
    test_sensitivity_sweep()

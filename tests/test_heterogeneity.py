import pytest
import numpy as np
import sys
from pathlib import Path

# Setup paths to import from siblings
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.synthetic_data import generate_clinical_manifold
from core.nma_math import estimate_nma_likelihood, calculate_ranking_entropy

def test_heterogeneity_impact():
    """
    Test how internal heterogeneity (I^2) impacts baseline reliability.
    """
    df = generate_clinical_manifold(n_domains=100, topology='heterogeneous', seed=42)
    
    # 1. Check if reliability correlates with I^2 inversely
    # c7 was defined as 1.0 - (I^2 / 200)
    assert np.all(df["c7"] <= 1.0)
    assert np.all(df["c7"] >= 0.5) # Since I^2 is capped at 100
    
    # 2. Check if higher heterogeneity leads to higher baseline ranking entropy
    coords = df[[f"c{i}" for i in range(7)]].values
    reliability = df["c7"].values
    
    prob = estimate_nma_likelihood(coords, reliability)
    entropy = calculate_ranking_entropy(prob)
    
    # Compare high-I2 domains with low-I2 domains
    high_i2_mask = df["i_squared"] > 80
    low_i2_mask = df["i_squared"] < 20
    
    avg_entropy_high = np.mean(entropy[high_i2_mask.values])
    avg_entropy_low = np.mean(entropy[low_i2_mask.values])
    
    # High heterogeneity should induce more "blur" (higher entropy)
    assert avg_entropy_high > avg_entropy_low
    print(f"  Heterogeneity Audit: High I^2 Entropy={avg_entropy_high:.2f}, Low I^2 Entropy={avg_entropy_low:.2f}")

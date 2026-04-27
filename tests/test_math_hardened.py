import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.nma_math import calculate_sucra, calculate_ranking_entropy, project_7d_to_2d, estimate_nma_likelihood

def test_entropy_invariants():
    """
    Entropy must be 0 for a deterministic ranking and maximized for a uniform one.
    """
    n = 10
    # Case 1: Deterministic (Certainty = 1.0)
    prob_det = np.zeros((1, n))
    prob_det[0, 5] = 1.0
    entropy_det = calculate_ranking_entropy(prob_det)
    assert np.allclose(entropy_det, 0.0, atol=1e-8)

    # Case 2: Uniform (Maximum Uncertainty)
    prob_uni = np.ones((1, n)) / n
    entropy_uni = calculate_ranking_entropy(prob_uni)
    # Entropy for ONE treatment: sum of p*log(p) over n ranks
    # For uniform, it's n * (1/n * log(1/n)) = log(1/n). With - sign, log(n).
    max_entropy_single = np.log(n)
    assert np.allclose(entropy_uni, max_entropy_single)

    # Case 3: Mixed
    prob_mix = np.array([[0.5, 0.5, 0.0]])
    entropy_mix = calculate_ranking_entropy(prob_mix)
    # 0.5 * log(0.5) + 0.5 * log(0.5) = log(0.5) = -0.6931. With - sign, 0.6931
    assert entropy_mix[0] > 0.6

def test_pca_projection_invariants():
    """
    PCA should handle degenerate coordinates and maintain variance-ordering.
    """
    # 1. 10 domains with identical coordinates
    coords_ident = np.ones((10, 7)) * 0.5
    proj_ident = project_7d_to_2d(coords_ident)
    assert proj_ident.shape == (10, 2)
    assert np.allclose(proj_ident, 0.0) # No variance, all points at origin

    # 2. Large scale test
    coords_large = np.random.uniform(0, 1, (100, 7))
    proj_large = project_7d_to_2d(coords_large)
    assert proj_large.shape == (100, 2)
    # Check that projection captures some spread
    assert np.std(proj_large[:, 0]) > 0.1

def test_nma_likelihood_boundary():
    """
    Tests likelihood estimation for zero-reliability nodes.
    """
    n = 5
    coords = np.random.uniform(0, 1, (n, 7))
    reliability = np.ones(n)
    reliability[0] = 0.0 # Node 0 is total failure
    
    prob_matrix = estimate_nma_likelihood(coords, reliability)
    assert prob_matrix.shape == (n, n)
    assert np.allclose(np.sum(prob_matrix, axis=1), 1.0)

    # Node 0 (unreliable) should have its ranking probability shifted toward the lower ranks
    # Rank 0 is 'best', Rank 4 is 'worst'.
    # rank_center = (ideal_dist[i] / max) * (n-1) * (2 - reliability)
    # For reliability=0, rank_center is multiplied by 2, pushing it to higher rank indices.
    
    sucra = calculate_sucra(prob_matrix)
    assert sucra[0] <= 0.5 # Reliability=0 should generally lower SUCRA (toward uniform null)

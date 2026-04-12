import numpy as np

def calculate_sucra(prob_matrix):
    """
    Surface Under the Cumulative Ranking (SUCRA) scores.
    prob_matrix: (n_treatments, n_ranks) matrix where [i, j] is prob(Treatment i is rank j).
    """
    n_treatments = prob_matrix.shape[0]
    cum_probs = np.cumsum(prob_matrix[:, :-1], axis=1)
    sucra = np.sum(cum_probs, axis=1) / (n_treatments - 1)
    return sucra

def simulate_nma_rankings(n_treatments=5, noise=0.1):
    """
    Simulates a probability ranking matrix for treatments.
    """
    # Create base rankings (Treatment 0 is best, 4 is worst)
    base = np.zeros((n_treatments, n_treatments))
    for i in range(n_treatments):
        # Peak probability at rank i
        probs = np.exp(-0.5 * ((np.arange(n_treatments) - i) / (1.0 + noise))**2)
        base[i] = probs / np.sum(probs)
    
    return base

def apply_collapsar_shrinkage(hr_matrix, reliability_vector):
    """
    Shrinks Hazard Ratios toward the null (1.0) based on node reliability.
    """
    # log(HR_shrunk) = log(HR) * reliability
    log_hr = np.log(hr_matrix)
    shrunk_log_hr = log_hr * reliability_vector[:, np.newaxis]
    return np.exp(shrunk_log_hr)

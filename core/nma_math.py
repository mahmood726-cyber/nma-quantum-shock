import numpy as np
from scipy.spatial.distance import pdist, squareform

def calculate_sucra(prob_matrix):
    """
    Surface Under the Cumulative Ranking (SUCRA) scores.
    prob_matrix: (n_treatments, n_ranks) matrix where [i, j] is prob(Treatment i is rank j).
    """
    n_treatments = prob_matrix.shape[0]
    cum_probs = np.cumsum(prob_matrix[:, :-1], axis=1)
    sucra = np.sum(cum_probs, axis=1) / (n_treatments - 1)
    return sucra

def calculate_ranking_entropy(prob_matrix):
    """
    Shannon Entropy of the ranking distribution.
    High entropy = High rank uncertainty (evidence void).
    """
    # p * log(p) with handling for p=0
    safe_p = prob_matrix + 1e-12
    entropy = -np.sum(prob_matrix * np.log(safe_p), axis=1)
    return entropy

def project_7d_to_2d(coords):
    """
    PCA projection using SVD for 2D visualization of the 7D manifold.
    """
    # 1. Zero-center and scale
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    X = (coords - means) / stds

    # 2. SVD
    u, s, vh = np.linalg.svd(X, full_matrices=False)
    
    # 3. Project onto top 2 components
    W = vh[:2].T
    X_2d = X @ W
    return X_2d

def estimate_nma_likelihood(coords, reliability_vector, noise=0.05):
    """
    GSP Hardened: Replaces simulate_nma_rankings.
    Uses clinical distance in the 7D manifold to estimate ranking likelihood.
    """
    n = len(coords)
    # 1. Compute pairwise clinical distances (Mahalanobis-lite)
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    norm_coords = np.copy((coords - means) / stds)
    dist_matrix = squareform(pdist(norm_coords, metric='euclidean'))

    # 2. Convert distance to probability (Exponential Kernel)
    # Treatments closer to the 'Ideal' (C7=1.0) are ranked higher.
    ideal_point = np.max(norm_coords, axis=0)
    ideal_dist = np.sqrt(np.sum((norm_coords - ideal_point)**2, axis=1))
    
    prob_matrix = np.zeros((n, n))
    for i in range(n):
        # Peak probability at rank proportional to its distance from 'Ideal'
        # Shrank by reliability: as rel -> 1, center is distance-based.
        # As rel -> 0, center shrinks toward the NULL center (n-1)/2.0
        dist_based_center = (ideal_dist[i] / (np.max(ideal_dist) + 1e-6)) * (n - 1)
        null_center = (n - 1) / 2.0
        
        # Linear interpolation between distance-based and null center
        rank_center = null_center + (dist_based_center - null_center) * reliability_vector[i]
        
        # Scaling noise by reliability: as reliability drops, distribution flattens
        # If rel=1, width=1+noise. If rel=0, width=100 (near uniform).
        adaptive_noise = (1.0 + noise) / (0.01 + reliability_vector[i])
        
        probs = np.exp(-0.5 * ((np.arange(n) - rank_center) / adaptive_noise)**2)
        prob_sum = np.sum(probs); prob_matrix[i] = probs / (prob_sum if prob_sum > 0 else 1e-10)

    return prob_matrix

def apply_collapsar_shrinkage(hr_matrix, reliability_vector):
    """
    Shrinks Hazard Ratios toward the null (1.0) based on node reliability.
    """
    log_hr = np.log(hr_matrix)
    shrunk_log_hr = log_hr * reliability_vector[:, np.newaxis]
    return np.exp(shrunk_log_hr)




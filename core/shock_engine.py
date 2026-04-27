import numpy as np

def propagate_heat_shock(adj_matrix, retracted_node_idx, iterations=5, diffusion=0.3):
    """
    Heat-kernel diffusion of reliability failure.
    Uses discrete graph Laplacian diffusion.
    """
    n = adj_matrix.shape[0]
    # R is reliability (1.0 = healthy, 0.0 = collapsed)
    R = np.ones(n)
    R[retracted_node_idx] = 0.0

    # L = D - A
    degree = np.sum(adj_matrix, axis=1)
    L = np.diag(degree) - adj_matrix
    
    # R(t+1) = R(t) - diffusion * L * R(t)
    # But we want to clamp the retracted node to 0.0
    for _ in range(iterations):
        R = R - diffusion * (L @ R)
        R[retracted_node_idx] = 0.0 # Force collapse
        R = np.clip(R, 0.0, 1.0) # Keep within bounds

    return R

def propagate_nma_shock(adj_matrix, retracted_node_idx, attenuation=0.7):
    """
    Propagates a reliability shock through the NMA adjacency matrix.
    adj_matrix[i, j] = 1 if Treatment i has a trial vs Treatment j.
    """
    n = adj_matrix.shape[0]
    reliability = np.ones(n)
    reliability[retracted_node_idx] = 0.0
    
    # Simple Breadth-First shock propagation
    visited = {retracted_node_idx}
    queue = [(retracted_node_idx, 0)] # (idx, distance)
    
    while queue:
        curr, dist = queue.pop(0)
        curr_rel = reliability[curr]
        
        for neighbor in range(n):
            if adj_matrix[curr, neighbor] > 0 and neighbor not in visited:
                # Reliability decays with distance from shock source
                reliability[neighbor] = min(reliability[neighbor], curr_rel + (1.0 - curr_rel) * (1.0 - attenuation))
                # For a more aggressive shock:
                reliability[neighbor] *= attenuation
                
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
                
    return reliability

def calculate_topological_fracture(dist_matrix, reliability_vector):
    """
    Identifies fracture points in the evidence space where reliability drops
    induce extreme topological persistence (isolation).
    """
    n = len(reliability_vector)
    fracture_scores = np.zeros(n)
    
    for i in range(n):
        # Isolation = Sum of distances to all other points, weighted by their failure
        # If neighbors are unreliable, i becomes more isolated
        isolation = 0
        for j in range(n):
            if i == j: continue
            # Distance increases as neighbor reliability decreases
            effective_dist = dist_matrix[i, j] / (0.1 + reliability_vector[j])
            isolation += effective_dist
        
        fracture_scores[i] = isolation / n
        
    return fracture_scores

def find_network_lynchpin(adj_matrix, iterations=5, diffusion=0.2):
    """
    LOO (Leave-One-Out) Scan:
    Shocks every node one-by-one and identifies the one causing maximum
    systemic reliability decay (The Lynchpin).
    """
    n = adj_matrix.shape[0]
    lynchpin_scores = np.zeros(n)
    
    for i in range(n):
        # Calculate shock if node i fails
        rel = propagate_heat_shock(adj_matrix, i, iterations, diffusion)
        # Score = Sum of reliability decay across ALL other nodes
        lynchpin_scores[i] = np.sum(1.0 - rel)
        
    lynchpin_idx = np.argmax(lynchpin_scores)
    return lynchpin_idx, lynchpin_scores[lynchpin_idx], lynchpin_scores

def calculate_algebraic_connectivity(adj_matrix):
    """
    Returns the Fiedler Value (second smallest eigenvalue of the Laplacian).
    A measure of structural robustness: 0 = Disconnected, >0 = Connected.
    """
    n = adj_matrix.shape[0]
    if n < 2: return 0.0
    
    degree = np.sum(adj_matrix, axis=1)
    L = np.diag(degree) - adj_matrix
    
    # Get eigenvalues
    eigs = np.linalg.eigvalsh(L)
    # The smallest is always 0. The second smallest is the Fiedler value.
    # We use atol to handle precision issues.
    sorted_eigs = np.sort(eigs)
    return float(sorted_eigs[1])

def propagate_group_shock(adj_matrix, node_indices, iterations=10, diffusion=0.3):
    """
    Simulates the collapse of an entire clinical subdomain (multiple nodes).
    """
    n = adj_matrix.shape[0]
    R = np.ones(n)
    for idx in node_indices:
        R[idx] = 0.0
        
    degree = np.sum(adj_matrix, axis=1)
    L = np.diag(degree) - adj_matrix
    
    for _ in range(iterations):
        R = R - diffusion * (L @ R)
        for idx in node_indices:
            R[idx] = 0.0 # Force cluster collapse
        R = np.clip(R, 0.0, 1.0)
        
    return R

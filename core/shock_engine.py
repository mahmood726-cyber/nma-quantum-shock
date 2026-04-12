import numpy as np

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

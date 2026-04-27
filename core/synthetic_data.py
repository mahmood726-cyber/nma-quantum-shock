import numpy as np
import pandas as pd
from pathlib import Path

def generate_clinical_manifold(n_domains=500, n_dims=7, topology='clustered', seed=42):
    """
    Generates a synthetic 7D clinical manifold for large-scale stress-testing.
    topologies: 'clustered', 'linear', 'random', 'sparse'
    """
    np.random.seed(seed)
    
    if topology == 'clustered':
        # 5 clinical clusters (e.g., HF, CAD, Arrhythmia, Valve, HTN)
        n_clusters = 5
        centers = np.random.uniform(0.2, 0.8, (n_clusters, n_dims))
        cluster_assignment = np.random.randint(0, n_clusters, n_domains)
        coords = centers[cluster_assignment] + np.random.normal(0, 0.05, (n_domains, n_dims))
    elif topology == 'heterogeneous':
        # Domains with high internal variance (conflicting trials)
        coords = np.zeros((n_domains, n_dims))
        for i in range(n_domains):
            # C6 will represent the internal heterogeneity/variance
            coords[i, :6] = np.random.uniform(0.2, 0.8, 6)
            coords[i, 6] = np.random.uniform(0.1, 0.9) # High variance node
        
        df = pd.DataFrame(coords, columns=[f"c{i}" for i in range(n_dims)])
        df["domain_name"] = [f"Mixed-Evidence-{i}" for i in range(n_domains)]
        df["i_squared"] = np.random.uniform(0, 100, n_domains) # Simulated I^2 metric
        df["locator"] = [f"HET-{i}" for i in range(n_domains)]
        df["source_hash"] = [f"0x{np.random.randint(0, 0x7FFFFFFF):08x}" for _ in range(n_domains)]
        df["c7"] = 1.0 - (df["i_squared"] / 200.0) # Reliability drops as I^2 increases
        return df
    elif topology == 'evolutionary':
        # Trials added over time (2020-2026)
        coords = np.zeros((n_domains, n_dims))
        years = np.linspace(2020, 2026, n_domains)
        for i in range(n_domains):
            # Coordinates drift slightly as clinical standards evolve
            drift = (years[i] - 2020) / 6.0
            coords[i] = np.random.uniform(0.1 + drift*0.1, 0.5 + drift*0.1, n_dims)
        
        df = pd.DataFrame(coords, columns=[f"c{i}" for i in range(n_dims)])
        df["year"] = years.astype(int)
        df["domain_name"] = [f"Trial-{int(y)}-{i}" for i, y in enumerate(years)]
        df["locator"] = [f"LOC-{int(y)}-{i}" for i, y in enumerate(years)]
        df["source_hash"] = [f"0x{np.random.randint(0, 0x7FFFFFFF):08x}" for _ in range(n_domains)]
        df["c7"] = np.random.uniform(0.8, 1.0, n_domains)
        return df
    elif topology == 'multi-component':
        # Disconnected clinical islands
        coords = np.zeros((n_domains, n_dims))
        n_components = 3
        for c in range(n_components):
            idx = range(c * (n_domains // n_components), (c + 1) * (n_domains // n_components))
            center = np.random.uniform(0.1 + c*0.2, 0.3 + c*0.2, n_dims)
            coords[idx] = center + np.random.normal(0, 0.02, (len(idx), n_dims))
    elif topology == 'linear':
        # Treatment evolution chain
        t = np.linspace(0, 1, n_domains)
        coords = np.zeros((n_domains, n_dims))
        for i in range(n_dims):
            coords[:, i] = np.sin(t * np.pi * (i + 1) / 2) + np.random.normal(0, 0.02, n_domains)
    elif topology == 'sparse':
        # Many small isolated trials
        coords = np.random.uniform(0, 1, (n_domains, n_dims))
        # Zero out some connections by increasing variance
        coords += np.random.normal(0, 0.5, (n_domains, n_dims))
    else: # random
        coords = np.random.uniform(0, 1, (n_domains, n_dims))

    coords = np.clip(coords, 0.0, 1.0)
    
    data = []
    for i in range(n_domains):
        row = {
            "domain_name": f"Synthetic-{topology}-{i}",
            "locator": f"SYN-{seed}-{i}",
            "source_hash": f"0x{np.random.randint(0, 0x7FFFFFFF):08x}",
            "c7": float(np.random.uniform(0.7, 1.0)) # Base reliability
        }
        for d in range(n_dims):
            row[f"c{d}"] = coords[i, d]
        data.append(row)
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Create a massive benchmark dataset
    df = generate_clinical_manifold(n_domains=1000, topology='clustered')
    out_path = Path("data/synthetic_benchmark.csv")
    out_path.parent.mkdir(exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Generated 1000-domain synthetic manifold at {out_path}")

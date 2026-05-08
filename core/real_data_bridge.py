import csv
import os
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = ROOT.parent


def _dedupe_paths(paths):
    seen = set()
    unique = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _home_workspace_roots():
    candidates = [WORKSPACE_ROOT, Path.home()]
    home = Path.home()
    if home.anchor:
        try:
            relative_home = home.relative_to(home.anchor)
        except ValueError:
            relative_home = None
        if relative_home is not None:
            for drive in ("C:/", "D:/"):
                candidates.append(Path(drive) / relative_home)
            for mount in ("/mnt/c", "/mnt/d"):
                candidates.append(Path(mount) / relative_home)
    return _dedupe_paths(candidates)


def _workspace_file_candidates(*parts):
    return [root.joinpath(*parts) for root in _home_workspace_roots()]


def _resolve_existing_path(candidates, label):
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate
    checked = "\n - ".join(str(candidate) for candidate in candidates if candidate)
    raise FileNotFoundError(f"Missing required {label}. Checked:\n - {checked}")


def resolve_aact_dir():
    override = os.environ.get("AACT_DIR")
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.extend(root / "AACT" / "2026-04-12" for root in _home_workspace_roots())
    return _resolve_existing_path(candidates, "AACT directory")


def resolve_tda_meta_csv():
    override = os.environ.get("TDA_META_CSV")
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.extend(_workspace_file_candidates("tda-meta", "data", "raw_domains.csv"))
    return _resolve_existing_path(candidates, "TDA-Meta raw_domains.csv")

def load_real_retractions():
    """
    Ingests actual retracted NCT IDs from the AACT database.
    """
    retractions_path = resolve_aact_dir() / "retractions.txt"
    
    retracted_ncts = []
    # AACT files use pipe | as delimiter
    with retractions_path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            if 'nct_id' in row:
                retracted_ncts.append(row['nct_id'])
    
    print(f"--- Real-World Audit: Loaded {len(retracted_ncts)} retracted trials from AACT ---")
    return retracted_ncts

def load_real_cardiology_manifold():
    """
    Ingests the 186-domain cardiology manifold from TDA-Meta.
    """
    tda_meta_csv = resolve_tda_meta_csv()
    df = pd.read_csv(tda_meta_csv)
    print(f"--- Real-World Audit: Loaded {len(df)} cardiology domains from TDA-Meta ---")
    return df

def build_real_world_audit_payload():
    """
    Orchestrates the real-world data merge.
    Identifies which cardiology domains have actual retracted counterparts.
    """
    manifold_df = load_real_cardiology_manifold()
    retracted_ncts = load_real_retractions()
    
    # Extract NCT ID from the domain_name (Format: "NCT01845311 (Global/Undefined)")
    manifold_df['nct_id'] = manifold_df['domain_name'].str.extract(r'(NCT\d+)')
    
    # Match retractions
    manifold_df['is_retracted_real'] = manifold_df['nct_id'].isin(retracted_ncts)
    
    n_real_shocks = manifold_df['is_retracted_real'].sum()
    print(f"--- Match Complete: Found {n_real_shocks} actual retracted trials in our cardiology network ---")
    
    return manifold_df

if __name__ == "__main__":
    df = build_real_world_audit_payload()
    print(df[df['is_retracted_real']].head())

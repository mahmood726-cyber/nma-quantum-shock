import csv
import datetime
import os
import pandas as pd
import numpy as np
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


def aact_snapshot_timestamp(aact_dir=None):
    aact_dir = Path(aact_dir) if aact_dir is not None else resolve_aact_dir()
    source_files = [
        aact_dir / "conditions.txt",
        aact_dir / "sponsors.txt",
        aact_dir / "interventions.txt",
        aact_dir / "outcome_analyses.txt",
        aact_dir / "retractions.txt",
        aact_dir / "studies.txt",
    ]
    latest_mtime = max(path.stat().st_mtime for path in source_files)
    timestamp = datetime.datetime.fromtimestamp(latest_mtime, datetime.timezone.utc)
    return timestamp.replace(microsecond=0).isoformat().replace("+00:00", "Z")

def build_aact_cardio_manifold(n_limit=3000):
    aact_dir = resolve_aact_dir()
    print(f"--- BUILDING FULL REAL-WORLD MANIFOLD FROM AACT ({aact_dir}) ---")
    
    # 1. Filter conditions for Cardio
    cardio_ncts = set()
    with (aact_dir / "conditions.txt").open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            name = row.get('name', '').lower()
            if any(k in name for k in ["heart", "cardio", "vascular", "arrhythmia", "fibrillation", "myocardial", "stroke"]):
                cardio_ncts.add(row['nct_id'])
    
    # 2. Pre-load Sponsor Data
    sponsor_map = {}
    with (aact_dir / "sponsors.txt").open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            nct_id = row['nct_id']
            if nct_id in cardio_ncts:
                agency = row.get('agency_class', '').upper()
                sponsor_map[nct_id] = 1.0 if agency == "INDUSTRY" else 0.0

    # 3. Pre-load Intervention Data
    intervention_map = {}
    with (aact_dir / "interventions.txt").open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            nct_id = row['nct_id']
            if nct_id in cardio_ncts:
                itype = row.get('intervention_type', '').upper()
                score = 1.0 if itype == "DRUG" else (0.7 if itype == "DEVICE" else (0.4 if itype == "PROCEDURE" else 0.0))
                intervention_map[nct_id] = max(score, intervention_map.get(nct_id, 0.0))

    # 4. Pre-load Outcome Analysis (P-values)
    p_value_map = {}
    with (aact_dir / "outcome_analyses.txt").open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            nct_id = row['nct_id']
            if nct_id in cardio_ncts:
                try:
                    pv = float(row.get('p_value') or 1.0)
                    if nct_id not in p_value_map: p_value_map[nct_id] = []
                    p_value_map[nct_id].append(pv)
                except (TypeError, ValueError):
                    pass
    
    p_certainty_map = {nid: 1.0 - np.mean(pvs) for nid, pvs in p_value_map.items()}

    # 5. Get Study Metadata & Retractions
    studies = []
    retracted_ncts = set()
    with (aact_dir / "retractions.txt").open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            retracted_ncts.add(row.get('nct_id'))
            
    retracted_cardio_ncts = cardio_ncts.intersection(retracted_ncts)
    print(f"  [1] Identified {len(cardio_ncts)} cardio trials ({len(retracted_cardio_ncts)} retracted).")

    count = 0
    added_ncts = set()
    
    with (aact_dir / "studies.txt").open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            nct_id = row['nct_id']
            # Prioritize retractions, then fill up to n_limit with other cardio trials
            if nct_id in retracted_cardio_ncts or (nct_id in cardio_ncts and count < n_limit):
                if nct_id in added_ncts: continue
                
                try:
                    enroll = float(row.get('enrollment', 0) or 0)
                except (TypeError, ValueError):
                    enroll = 0
                
                phase_map = {"Phase 1": 1, "Phase 2": 2, "Phase 3": 3, "Phase 4": 4}
                phase_val = phase_map.get(row.get('phase'), 0)
                
                try:
                    start_year = int(row.get('start_date', '2020')[:4])
                except (TypeError, ValueError):
                    start_year = 2020
                
                studies.append({
                    "domain_name": f"{nct_id} ({row.get('overall_status')})",
                    "nct_id": nct_id,
                    "c1": np.log1p(enroll) / 10.0,
                    "c2": phase_val / 4.0,
                    "c3": (start_year - 1990) / 40.0,
                    "c4": sponsor_map.get(nct_id, 0.5), 
                    "c5": intervention_map.get(nct_id, 0.5), 
                    "c6": p_certainty_map.get(nct_id, 0.5), 
                    "c7": 0.0 if nct_id in retracted_ncts else 1.0,
                    "is_retracted": nct_id in retracted_ncts
                })
                added_ncts.add(nct_id)
                count += 1
                # If we hit limit but still have retractions to add, keep going
                if count >= n_limit and len(added_ncts.intersection(retracted_cardio_ncts)) == len(retracted_cardio_ncts):
                    break
                
    df = pd.DataFrame(studies)
    print(f"  [2] Built 7D manifold for {len(df)} real trials. Retractions: {df['is_retracted'].sum()}")
    return df

if __name__ == "__main__":
    df = build_aact_cardio_manifold(n_limit=1000)
    print(df[df['is_retracted']].head())

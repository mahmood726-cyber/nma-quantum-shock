import csv
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.nma_math import (
    calculate_ranking_entropy,
    calculate_sucra,
    estimate_nma_likelihood,
    project_7d_to_2d,
)
from core.shock_engine import calculate_topological_fracture, propagate_heat_shock

# GSP Rule: Proof-of-Ingredient. Verify external data dependency.
RAW_DATA_CSV = REPO_ROOT.parent / "tda-meta" / "data" / "raw_domains.csv"
DATA_PATH = REPO_ROOT / "data" / "shock_results.json"
JS_DATA_PATH = REPO_ROOT / "data" / "shock_results.js"
REQUIRED_COORD_KEYS = tuple(f"c{i}" for i in range(1, 8))
REQUIRED_COLUMNS = ("domain_name", *REQUIRED_COORD_KEYS, "locator", "source_hash")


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
    candidates = [REPO_ROOT.parent, Path.home()]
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


def _source_snapshot_timestamp(paths):
    latest_mtime = max(path.stat().st_mtime for path in paths)
    timestamp = datetime.datetime.fromtimestamp(latest_mtime, datetime.timezone.utc)
    return timestamp.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def resolve_raw_domains_csv():
    override = os.environ.get("TDA_RAW_DOMAINS")
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.extend([RAW_DATA_CSV, REPO_ROOT / "data" / "raw_domains.csv"])
    candidates.extend(_workspace_file_candidates("tda-meta", "data", "raw_domains.csv"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    checked = "\n - ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Missing required 7D manifold CSV. Checked:\n - {checked}")


def load_raw_domains(raw_data_csv=None):
    raw_data_csv = Path(raw_data_csv) if raw_data_csv is not None else resolve_raw_domains_csv()
    domains = []
    print(f"--- GSP Proof-of-Ingredient: Reading {raw_data_csv.name} ---")
    with raw_data_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
        if missing_columns:
            raise ValueError("Missing required raw domain columns: " + ", ".join(missing_columns))

        for row_index, row in enumerate(reader, start=2):
            locator = (row.get("locator") or "").strip()
            source_hash = (row.get("source_hash") or "").strip()
            if not locator or not source_hash:
                raise ValueError(
                    f"Row {row_index} in {raw_data_csv} is missing locator/source_hash provenance."
                )
            domains.append(
                {
                    "name": row["domain_name"],
                    "coords": [float(row[key]) for key in REQUIRED_COORD_KEYS],
                    "reliability": float(row["c7"]),
                    "locator": locator,
                    "hash": source_hash,
                }
            )

    if not domains:
        raise ValueError(f"No domains found in {raw_data_csv}.")
    return domains


def run_audit():
    # 1. Ingest 7D Data (Proof-of-Ingredient)
    raw_data_csv = resolve_raw_domains_csv()
    domains = load_raw_domains(raw_data_csv)

    n = len(domains)
    treatments = [domain["name"] for domain in domains]
    coords = np.array([domain["coords"] for domain in domains])
    reliability = np.array([domain["reliability"] for domain in domains])

    # 2. Base Ranking State & Entropy
    prob_matrix = estimate_nma_likelihood(coords, reliability)
    sucra_base = calculate_sucra(prob_matrix)
    entropy_base = calculate_ranking_entropy(prob_matrix)

    # 3. PCA Projection for Visualization
    coords_2d = project_7d_to_2d(coords)

    # 4. Evidence Adjacency (Clinical Distance Network)
    means = np.mean(coords, axis=0)
    stds = np.std(coords, axis=0) + 1e-6
    norm_coords = (coords - means) / stds
    dist_sq = np.sum((norm_coords[:, np.newaxis] - norm_coords) ** 2, axis=2)
    adj = (dist_sq < 1.0).astype(int)

    # 5. Heat-Kernel Shock (Shock Treatment 0)
    shocked_reliability = propagate_heat_shock(adj, 0, iterations=10, diffusion=0.2)
    shocked_prob = estimate_nma_likelihood(coords, shocked_reliability)
    sucra_shocked = calculate_sucra(shocked_prob)
    entropy_shocked = calculate_ranking_entropy(shocked_prob)

    # 6. Topological Fracture
    dist = np.sqrt(dist_sq)
    fractures = calculate_topological_fracture(dist, reliability)

    gsp_integrity_report = [
        {"feature": "Treatment Manifold (7D)", "implementation": "Dynamic (PCA Projected)", "source": "tda-meta/data/raw_domains.csv"},
        {"feature": "NMA Ranking Likelihood", "implementation": "Dynamic (Entropy Quantified)", "source": "nma_math.py"},
        {"feature": "Shock Mechanism", "implementation": "Heat-Kernel Diffusion", "source": "shock_engine.py"},
    ]

    output = {
        "audit": {
            "methodology": "NMA Quantum Shock Auditor (v2026) - [7D-Clinical-Aware]",
            "timestamp": _source_snapshot_timestamp([raw_data_csv]),
            "target": "7D Clinical Manifold (AACT-2026)",
            "n_domains": n,
            "gsp_integrity_report": gsp_integrity_report,
        },
        "results": [],
    }

    for index in range(n):
        output["results"].append(
            {
                "treatment": treatments[index],
                "x": float(coords_2d[index, 0]),
                "y": float(coords_2d[index, 1]),
                "reliability": float(reliability[index]),
                "shocked_reliability": float(shocked_reliability[index]),
                "sucra_base": float(sucra_base[index]),
                "sucra_shocked": float(sucra_shocked[index]),
                "entropy_base": float(entropy_base[index]),
                "entropy_shocked": float(entropy_shocked[index]),
                "fracture_score": float(fractures[index]),
                "status": "RETRACTED" if index == 0 else ("SHOCKED" if shocked_reliability[index] < 0.9 else "STABLE"),
                "truth_cert": {
                    "locator": domains[index]["locator"],
                    "hash": domains[index]["hash"],
                },
            }
        )

    with DATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    with JS_DATA_PATH.open("w", encoding="utf-8") as handle:
        handle.write(f"window.__SHOCK_DATA__ = {json.dumps(output, indent=2)};\n")

    print(f"NMA Quantum Shock audit complete for {n} domains. Data saved to {DATA_PATH}")
    return output


if __name__ == "__main__":
    run_audit()

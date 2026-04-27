import pytest
import numpy as np
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.aact_manifold_builder import build_aact_cardio_manifold

def test_aact_data_integrity():
    """
    Audits the built AACT manifold for data quality and scaling consistency.
    """
    df = build_aact_cardio_manifold(n_limit=500)
    
    # 1. No Missing Values in Coords
    coord_cols = [f"c{i}" for i in range(1, 8)]
    assert df[coord_cols].isnull().sum().sum() == 0, "AACT manifold contains NaN values"
    
    # 2. Scaling Bounds
    # c1: log-enrollment scaled by 10
    assert df["c1"].min() >= 0.0
    assert df["c1"].max() <= 2.0 # log1p(1e8)/10 is approx 1.84
    
    # c2: Phase scaled by 4
    assert df["c2"].min() >= 0.0
    assert df["c2"].max() <= 1.0
    
    # c3: Year scaled
    # (start_year - 1990) / 40.0. 
    # For 2026, it is (2026-1990)/40 = 36/40 = 0.9.
    assert df["c3"].max() <= 1.5 
    
    # 3. Retractions
    # We prioritized them, so there should be at least one if build succeeded
    assert df["is_retracted"].sum() > 0, "No retractions found in cardio manifold build"
    
    # 4. Sponsor/Intervention Coverage
    # Check if we successfully mapped some real values (not all 0.5 placeholders)
    # Industry sponsor should be 1.0 or 0.0
    unique_sponsors = df["c4"].unique()
    assert 1.0 in unique_sponsors or 0.0 in unique_sponsors
    
    # Interventions should have drug/device scores
    unique_interventions = df["c5"].unique()
    assert 1.0 in unique_interventions or 0.7 in unique_interventions or 0.4 in unique_interventions or 0.0 in unique_interventions

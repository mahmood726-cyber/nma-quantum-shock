import pandas as pd
import pytest

import core.real_world_audit as real_world_audit


def test_real_world_audit_fails_closed_without_retractions(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "domain_name": "NCT00000001 (COMPLETED)",
                "c1": 0.1,
                "c2": 0.2,
                "c3": 0.3,
                "c4": 0.4,
                "c5": 0.5,
                "c6": 0.6,
                "c7": 0.7,
                "is_retracted": False,
            }
        ]
    )

    monkeypatch.setattr(real_world_audit, "build_aact_cardio_manifold", lambda n_limit=1000: df)

    with pytest.raises(ValueError, match="No real-world retractions found"):
        real_world_audit.run_real_world_audit()

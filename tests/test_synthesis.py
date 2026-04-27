import pytest
import sys
from pathlib import Path

# Add core to path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.synthesis_engine import run_grand_synthesis

def test_grand_synthesis_execution():
    """
    Verifies that the Grand Synthesis engine can successfully orchestrate
    mathematical models from four independent projects without crashing.
    """
    try:
        # Run a small synthesis
        result = run_grand_synthesis(n_domains=20)
        
        assert result["n_domains"] == 20
        assert "lynchpin" in result
        assert result["avg_quantum_entropy"] >= 0.0
        assert result["avg_post_shock_reliability"] <= 1.0
        
    except ImportError as e:
        pytest.skip(f"Skipping synthesis test due to missing sibling project: {e}")
    except Exception as e:
        pytest.fail(f"Grand Synthesis failed: {e}")

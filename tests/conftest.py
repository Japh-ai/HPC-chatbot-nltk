import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent import HPCAgent  # noqa: E402

SAMPLES = ROOT / "app" / "samples"


@pytest.fixture(scope="session")
def agent():
    """Loading the models takes a few seconds, so all tests share one agent."""
    return HPCAgent(root=ROOT, seed=0)

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.road_network import load_config, load_graph  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def G(cfg):
    """Processed Bengaluru drive graph (built and cached by scripts/build_graph.py)."""
    path = ROOT / cfg["paths"]["processed_graph"]
    if not path.exists():
        pytest.skip("processed graph missing: run `python scripts/build_graph.py` first")
    return load_graph(cfg)

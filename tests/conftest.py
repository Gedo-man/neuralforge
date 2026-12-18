import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _seed_numpy():
    """Seed NumPy before every test so gradient checks see the same inputs each run."""
    np.random.seed(0)

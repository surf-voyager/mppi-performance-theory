"""Shared pytest fixtures + marker registration for the reduced-order tests.

Test conventions:
    - Fixture `rng`: seeded `np.random.Generator(np.random.PCG64(42))` so
      every test pulling random numbers is deterministic & reproducible.
    - Fixture `phi_auv`: shared `PhiAUV()` instance (avoid rebuilding the
      interp1d cache per test).
    - Marker `theory`: tests that assert directly against a theory bound
      (e.g. latency, tracking error).
    - Marker `slow`: tests > 10 s wall-time.
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Marker registration
# ---------------------------------------------------------------------------


def pytest_configure(config):  # noqa: D401
    """Register custom pytest markers (theory + slow)."""
    config.addinivalue_line(
        "markers",
        "theory: test asserts directly against a theory bound "
        "(accompanying paper).",
    )
    config.addinivalue_line(
        "markers",
        "slow: test wall-time > 10 s; skip in fast CI via `-m \"not slow\"`.",
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded `np.random.Generator` (PCG64, seed=42) for reproducibility.

    Every test that draws random numbers must consume this fixture rather
    than calling `np.random.*` globally.
    """
    return np.random.Generator(np.random.PCG64(42))


@pytest.fixture
def phi_auv():
    """Shared PhiAUV instance (avoid rebuilding interp1d caches per test).

    Phi_AUV loaders are expensive in CSV pipelines; we cache one instance
    for the whole pytest session.
    """
    from sim_python.models.phi_auv import PhiAUV

    return PhiAUV()

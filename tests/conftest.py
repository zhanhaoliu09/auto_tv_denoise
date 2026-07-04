"""Test fixtures and configuration for the auto_tv_denoise test suite."""

import numpy as np
import pytest


@pytest.fixture(scope="session")
def rng():
    """Seeded NumPy random number generator for reproducibility."""
    return np.random.default_rng(seed=42)


@pytest.fixture(scope="session")
def block_signal():
    """A synthetic block signal matching the paper's example.

    Returns:
        Tuple of (t, u0) where t is the time vector and u0 is the
        clean piecewise-constant signal.
    """
    n = 200
    t = np.arange(n, dtype=float)
    u0 = np.zeros(n)
    u0[5:20] = 1
    u0[20:35] = 0
    u0[35:50] = -1
    u0[50:100] = u0[:50]
    u0[100:150] = u0[:50]
    u0[150:200] = u0[:50]
    u0 = u0 * 2
    return t, u0


@pytest.fixture(scope="session")
def noisy_block_signal(block_signal):
    """Block signal with additive Gaussian noise (fixed seed).

    Returns:
        Tuple of (t, u0, um) with noisy measurements.
    """
    t, u0 = block_signal
    rng = np.random.default_rng(seed=42)
    um = u0 + rng.normal(0, 0.5, len(t))
    return t, u0, um


@pytest.fixture(scope="session")
def reference_dir():
    """Path to the reference data directory."""
    import os
    return os.path.join(os.path.dirname(__file__), "reference")


def load_reference(name, reference_dir):
    """Load a reference .npy file.

    Args:
        name: Base filename (without .npy extension).
        reference_dir: Path to the reference data directory.

    Returns:
        Loaded numpy array.
    """
    import os
    return np.load(os.path.join(reference_dir, f"{name}.npy"))

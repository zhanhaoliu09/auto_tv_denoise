"""Default constants and configuration for the auto_tv_denoise package.

All tunable defaults live here so they can be changed in one place
without searching through the implementation files.
"""

# ---------------------------------------------------------------------------
# Derivative approximation
# ---------------------------------------------------------------------------

DEFAULT_DERIVATIVE_SCALE: float = 0.5
"""Default scale parameter p for left/right derivative approximation."""

# ---------------------------------------------------------------------------
# Lambda selection
# ---------------------------------------------------------------------------

DEFAULT_LAMBDA_MIN: float = 0.0
"""Default infimum for lambda estimation."""

DEFAULT_SEMI_AUTO_OFFSET: float = 0.02
"""Default offset p for the semi-automatic lambda selection."""

DEFAULT_LAMBDA_GRID_SIZE: int = 1000
"""Default number of candidate lambda values for the SURE/optimal grid."""

# ---------------------------------------------------------------------------
# Noise estimation
# ---------------------------------------------------------------------------

MAD_TO_SIGMA_SCALE: float = 1.0 / 2.0 ** 0.5
"""Scale factor to convert MAD of first differences to Gaussian std dev."""

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

DEFAULT_FIGSIZE: tuple[int, int] = (10, 5)
"""Default figure size for signal and g(lambda) plots."""

DIAGNOSTIC_FIGSIZE: tuple[int, int] = (9, 4.5)
"""Figure size for the second-derivative diagnostic plot."""

DEFAULT_SCATTER_COLOR: str = "r"
DEFAULT_LINE_COLOR: str = "b"
DEFAULT_LINE_STYLE: str = "--"
DEFAULT_SCATTER_SIZE: float = 2.0

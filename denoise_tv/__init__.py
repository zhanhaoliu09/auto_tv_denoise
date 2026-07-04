"""1D Total Variation denoising with automatic lambda estimation.

Implements the DP-VT (Dynamic Programming / Viterbi-like) algorithm for
estimating the optimal lambda hyperparameter, as described in:

Liu et al. (2020). "Revisit 1D Total Variation restoration problem with
new real-time algorithms for signal and hyper-parameter estimations."
"""

from denoise_tv.api import DenoiseTV, DenoiseTVNaive

__all__ = ["DenoiseTV", "DenoiseTVNaive"]

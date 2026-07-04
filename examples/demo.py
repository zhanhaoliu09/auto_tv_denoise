#!/usr/bin/env python3
"""Demo script for 1D Total Variation denoising.

Demonstrates the DenoiseTVNaive API on a synthetic block signal
with auto, SURE, and AUT lambda selection methods.
"""

import numpy as np
import matplotlib.pyplot as plt

from denoise_tv import DenoiseTVNaive


def main():
    """Run the full demo."""
    n = 200
    t = np.arange(n, dtype=float)

    # Build a piecewise-constant signal
    u0 = np.zeros(n)
    u0[5:20] = 1
    u0[20:35] = 0
    u0[35:50] = -1
    u0[50:100] = u0[:50]
    u0[100:150] = u0[:50]
    u0[150:200] = u0[:50]
    u0 = u0 * 2

    # Add Gaussian noise
    rng = np.random.default_rng(seed=42)
    um = u0 + rng.normal(0, 0.5, n)

    # Denoise
    deno = DenoiseTVNaive(um, t)
    deno.denoise_auto()
    deno.compute_lambda_sure()
    deno.compute_lambda_aut()

    print(f"Lambda (auto):  {deno.lambda_selected:.4f}")
    print(f"Lambda (SURE):  {deno._l_sure:.4f}")
    print(f"Lambda (AUT):   {deno._l_aut:.4f}")

    # Plot
    deno.plot_denoised_signal(
        u0=u0,
        plot_sure=True,
        plot_aut=True,
        bool_show=True,
    )
    plt.show()


if __name__ == "__main__":
    main()

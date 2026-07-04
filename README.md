# auto-tv-denoise: Automatic 1D Total Variation Denoising

This repository contains the implementation of a 1D Total Variation (TV) denoising method with automatic hyper-parameter selection, as proposed in *[Revisit 1D Total Variation restoration problem with new real-time algorithms for signal and hyper-parameter estimations](https://hal.inria.fr/hal-03079211)*.

## Installation

Requires **Python 3.10+**.

```bash
# Clone and install with Poetry
git clone <repo-url>
cd auto_tv_denoise
poetry install

# Or with optional dev dependencies (testing)
poetry install --with dev
```

## Quick Start

```python
import numpy as np
from denoise_tv import DenoiseTVNaive

# Create a noisy piecewise-constant signal
n = 200
t = np.arange(n, dtype=float)
u0 = np.zeros(n)
u0[5:20] = 1
u0[20:35] = 0
u0[35:50] = -1
um = u0 + np.random.normal(0, 0.5, n)

# Denoise
deno = DenoiseTVNaive(um, t)
deno.denoise_auto()
u_restored, _ = deno.restoration
print(f"Selected lambda: {deno.lambda_selected:.2f}")
```

## API Reference

### DenoiseTVNaive

The main class for 1D TV denoising using the DP-VT algorithm.

```python
from denoise_tv import DenoiseTVNaive

deno = DenoiseTVNaive(y, t)  # y: sample vector, t: sampling time vector
```

#### Lambda Selection Methods

| Method | Description |
|--------|-------------|
| `denoise_auto(log=None, lambda_min=0.0)` | Automatic lambda via 4th derivative tracking |
| `denoise_semi_auto(log=None, offset=0.02, lambda_min=0.0)` | Semi-auto lambda with tunable offset |
| `denoise_manual(lam)` | Manual lambda value |
| `compute_lambda_sure(sigma=None)` | SURE-based lambda (Stein's Unbiased Risk Estimate) |
| `compute_lambda_aut(sigma=None)` | AUT method |

#### Properties

| Property | Returns |
|----------|---------|
| `noisy_signal` | `(y, t)` — the original noisy signal |
| `restoration` | `(u, t)` — the denoised signal |
| `lambda_selected` | `float` — the selected lambda |
| `optimal_restoration` | `(u, t)` — restoration at the optimal lambda |
| `lambda_optimal` | `float` — the optimal lambda (oracle) |

#### Other Methods

| Method | Description |
|--------|-------------|
| `compute_lambda_optimal(u0)` | Oracle lambda minimizing MSE to ground truth |
| `estimate_noise_std_mad()` | Estimate noise std dev via MAD |
| `plot_denoised_signal(u0=None, plot_sure=False, plot_aut=False)` | Plot noisy and denoised signals |
| `plot_g_lambda(plot_ours=False, plot_sure=False, plot_aut=False)` | Plot g(lambda) diagnostic |

### Examples

#### Automatic lambda
```python
deno.denoise_auto()
deno.denoise_auto(log=1)  # manual choice of log10(q)
```

#### Semi-automatic lambda
```python
deno.denoise_semi_auto(offset=0.02, log=1)
```

#### Manual lambda
```python
deno.denoise_manual(lam=10.0)
```

#### Optimal restoration (requires ground truth)
```python
u_op, l_op = deno.compute_lambda_optimal(u0=u0)
```

#### SURE and AUT (with known noise variance)
```python
u_sure, l_sure = deno.compute_lambda_sure(sigma=3.0)
u_aut, l_aut = deno.compute_lambda_aut(sigma=3.0)
```

#### Unknown noise variance (MAD estimation)
```python
u_sure, l_sure = deno.compute_lambda_sure()
u_aut, l_aut = deno.compute_lambda_aut()
```

#### Plotting
```python
deno.plot_denoised_signal(u0=u0, plot_sure=True, plot_aut=True)
deno.plot_g_lambda(plot_ours=True, plot_sure=True, plot_op=True)
```

See `examples/demo.py` for a complete example.

## Testing

```bash
# Run all tests
poetry run pytest tests/ -v

# With coverage
poetry run pytest tests/ -v --cov=denoise_tv
```

## Parameter Selection

- **q** (`log` parameter): Used to compute ∂²g(λ). Typically 0.5 ≤ q ≤ 1. An automatic choice is also available.
- **p** (`offset` parameter): Controls λ adjustment in the semi-automatic method. Larger p gives larger λ (less variation). Default: 0.02.

## Citation

```bibtex
@unpublished{liu:hal-03079211,
  TITLE = {{Revisit 1D Total Variation restoration problem with new
           real-time algorithms for signal and hyper-parameter estimations}},
  AUTHOR = {Liu, Zhanhao and Perrodin, Marion and Chambrion, Thomas
            and Stoica, Radu S.},
  URL = {https://hal.inria.fr/hal-03079211},
  NOTE = {working paper or preprint},
  YEAR = {2020},
  MONTH = Dec,
}
```

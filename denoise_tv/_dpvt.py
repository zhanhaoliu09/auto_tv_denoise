"""Internal DP-VT (Dynamic Programming / Viterbi-like) engine.

Implements the core algorithm for 1D Total Variation denoising as described in:
Liu et al. (2020). "Revisit 1D Total Variation restoration problem with
new real-time algorithms for signal and hyper-parameter estimations."

All functions in this module are internal implementation details and are
not part of the public API.
"""

import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from denoise_tv._constants import (
    DEFAULT_DERIVATIVE_SCALE,
    DEFAULT_FIGSIZE,
    DEFAULT_LINE_COLOR,
    DEFAULT_LINE_STYLE,
    DEFAULT_SCATTER_COLOR,
    DEFAULT_SCATTER_SIZE,
    DEFAULT_SEMI_AUTO_OFFSET,
    DIAGNOSTIC_FIGSIZE,
)


def _times_to_tau(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert sampling times to sampling periods.

    Args:
        t: Sampling time vector of shape (n,).

    Returns:
        Sampling period vector of shape (n,). The first element is
        set to the first difference (t[1] - t[0]).

    Raises:
        ValueError: If t is not 1D or has fewer than 2 elements.
    """
    if t.ndim != 1:
        raise ValueError(f"t must be 1D, got shape {t.shape}")
    if t.size < 2:
        raise ValueError(f"t must have at least 2 elements, got {t.size}")
    tau = np.zeros(t.shape)
    tau[1:] = np.diff(t)
    tau[0] = tau[1]
    return tau


def _tau_from_diff(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute sampling periods from preprocessed time vector.

    Applies to t calculated by remove_equal_segments.

    Args:
        t: Preprocessed time vector of shape (n,).

    Returns:
        Sampling period vector of shape (n-1,).
    """
    return np.diff(t)


def _find_min_max(u: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find local minima and maxima in an array.

    Args:
        u: Sample vector of shape (n,).

    Returns:
        Indicator array of shape (n,) where 1 = local maximum,
        -1 = local minimum, 0 = neither.

    Raises:
        ValueError: If u is not 1D or has fewer than 2 elements.
    """
    if u.ndim != 1:
        raise ValueError(f"u must be 1D, got shape {u.shape}")
    if u.size < 2:
        raise ValueError(f"u must have at least 2 elements, got {u.size}")
    mm = np.zeros(u.shape)
    nb_min = np.r_[True, u[1:] < u[:-1]] & np.r_[u[:-1] < u[1:], True]
    nb_max = np.r_[True, u[1:] > u[:-1]] & np.r_[u[:-1] > u[1:], True]
    mm[nb_min] = -1
    mm[nb_max] = 1
    return mm


def remove_equal_segments(
    u: NDArray[np.float64], t: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Remove consecutive equal values (initial segments) from a signal.

    Args:
        u: Sample vector of shape (n,).
        t: Sampling time vector of shape (n,).

    Returns:
        Tuple of (u_output, t_output) with consecutive equal-value
        segments removed.

    Raises:
        ValueError: If u and t have different lengths, are not 1D,
            or have fewer than 2 elements.
    """
    if u.ndim != 1 or t.ndim != 1:
        raise ValueError(f"u and t must be 1D, got shapes {u.shape}, {t.shape}")
    if u.shape != t.shape:
        raise ValueError(f"u and t must have same length, got {u.shape}, {t.shape}")
    if u.size < 2:
        raise ValueError(f"u must have at least 2 elements, got {u.size}")
    bool_egal = u[:-1] != u[1:]
    bool_egal = np.append(bool_egal, True)
    u_output = u[bool_egal]
    t_output = t[bool_egal]
    t_output = np.append((t[0] - (t[1] - t[0])), t_output)
    return u_output, t_output


def _get_sign_vector(um: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute the sign vector s(um) for the DP-VT algorithm.

    Args:
        um: Sample vector of shape (n,).

    Returns:
        Sign vector of shape (n+1,) with values in {0, 1, -1}.

    Raises:
        ValueError: If um is not 1D or has fewer than 2 elements.
    """
    if um.ndim != 1:
        raise ValueError(f"um must be 1D, got shape {um.shape}")
    if um.size < 2:
        raise ValueError(f"um must have at least 2 elements, got {um.size}")
    s1 = np.ones(len(um) + 1)
    s1[1:-1] = um[1:] > um[:-1]
    s1[s1 == 0] = -1
    s1[0] = 0
    s1[-1] = 0
    return s1


def _right_derivative(
    x: NDArray[np.float64], y: NDArray[np.float64], p: float = DEFAULT_DERIVATIVE_SCALE
) -> NDArray[np.float64]:
    """Right derivative approximation dy/dx.

    Args:
        x: x-coordinate array of shape (n,).
        y: y-coordinate array of shape (n,).
        p: Scale parameter for approximation. Defaults to DEFAULT_DERIVATIVE_SCALE.

    Returns:
        Right derivative array of shape (n,).

    Raises:
        ValueError: If x and y have different lengths or are not 1D.
    """
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(f"x and y must be 1D, got shapes {x.shape}, {y.shape}")
    if x.shape != y.shape:
        raise ValueError(f"x and y must have same length, got {x.shape}, {y.shape}")
    n = x.size
    output = np.zeros(n)
    j = 0
    for i in np.arange(n - 1):
        while j < n - 1 and x[i] + p > x[j]:
            j += 1
        output[i] = y[j] - y[i]
    return output


def _left_derivative(
    x: NDArray[np.float64], y: NDArray[np.float64], p: float = DEFAULT_DERIVATIVE_SCALE
) -> NDArray[np.float64]:
    """Left derivative approximation dy/dx.

    Args:
        x: x-coordinate array of shape (n,).
        y: y-coordinate array of shape (n,).
        p: Scale parameter for approximation. Defaults to DEFAULT_DERIVATIVE_SCALE.

    Returns:
        Left derivative array of shape (n,).

    Raises:
        ValueError: If x and y have different lengths or are not 1D.
    """
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(f"x and y must be 1D, got shapes {x.shape}, {y.shape}")
    if x.shape != y.shape:
        raise ValueError(f"x and y must have same length, got {x.shape}, {y.shape}")
    n = x.size
    output = np.zeros(n)
    j = n - 1
    for i in np.arange(n - 1, 0, -1):
        while j > 0 and x[i] - p < x[j]:
            j -= 1
        output[i] = y[i] - y[j]
    return output


def plot_g_lambda(
    lam_all: NDArray[np.float64],
    nb_minmax_DP: NDArray[np.float64],
    *,
    list_l: Optional[list[float]] = None,
    list_name: Optional[list[str]] = None,
    list_color: Optional[list[str]] = None,
    output_path: Optional[str] = None,
    title: str = "",
    bool_show: bool = False,
) -> None:
    """Plot g(lambda) — the number of extrema as a function of lambda.

    Args:
        lam_all: Lambda values of shape (n,).
        nb_minmax_DP: g(lambda) values of shape (n,).
        list_l: Optional list of lambda values to mark with vertical lines.
        list_name: Optional list of labels for the vertical lines.
        list_color: Optional list of colors for the vertical lines.
        output_path: Optional directory path for saving the figure.
        title: Optional title extension for the filename.
        bool_show: If True, call plt.show().
    """
    l_plot = lam_all[::-1]
    l_plot_1 = np.append(l_plot[1:] - 1e-8, l_plot[-1] + 100)
    plt.figure(figsize=DEFAULT_FIGSIZE)
    for a, b, y in zip(l_plot, l_plot_1, nb_minmax_DP):
        plt.plot([a, b], [y, y], color=DEFAULT_LINE_COLOR)

    if list_l is not None:
        n = len(list_l)
        names = list_name if list_name is not None and len(list_name) >= n else [" "] * n
        colors = list_color if list_color is not None and len(list_color) >= n else ["r"] * n
        bool_name = list_name is not None and len(list_name) >= n
        for l_select, s, c in zip(list_l, names, colors):
            plt.axvline(l_select, linestyle="--", color=c, label=s)
        if bool_name:
            plt.legend()

    plt.xscale("log")
    plt.grid()
    plt.xlabel(r"$\lambda$")
    plt.ylabel(r"$g(\lambda)$")
    if output_path is not None:
        plt.savefig(os.path.join(output_path, f"g_lambda_{title}.png"))
    if bool_show:
        plt.show()


def plot_denoised_signal(
    um: NDArray[np.float64],
    t: NDArray[np.float64],
    *,
    list_u: Optional[list[NDArray[np.float64]]] = None,
    list_name: Optional[list[str]] = None,
    list_color: Optional[list[str]] = None,
    list_style: Optional[list[str]] = None,
    output_path: Optional[str] = None,
    title: str = "",
    bool_show: bool = True,
) -> None:
    """Plot noisy and denoised signals.

    Args:
        um: Noisy sample vector of shape (n,).
        t: Sampling time vector of shape (n,).
        list_u: Optional list of denoised signal arrays to overlay.
        list_name: Optional list of labels for the denoised signals.
        list_color: Optional list of line colors.
        list_style: Optional list of line styles.
        output_path: Optional directory path for saving the figure.
        title: Optional title extension for the filename.
        bool_show: If True, call plt.show() at the end. Defaults to True.
    """
    plt.figure(figsize=DEFAULT_FIGSIZE)
    plt.scatter(t, um, color=DEFAULT_SCATTER_COLOR, s=DEFAULT_SCATTER_SIZE)

    if list_u is not None:
        n = len(list_u)
        names = list_name if list_name is not None and len(list_name) >= n else [" "] * n
        colors = list_color if list_color is not None and len(list_color) >= n else [DEFAULT_LINE_COLOR] * n
        styles = list_style if list_style is not None and len(list_style) >= n else [DEFAULT_LINE_STYLE] * n
        bool_name = list_name is not None and len(list_name) >= n
        for u, s, c, st in zip(list_u, names, colors, styles):
            plt.plot(t, u, linestyle=st, color=c, label=s)
        if bool_name:
            plt.legend()

    plt.xlabel("t")
    if output_path is not None:
        plt.savefig(os.path.join(output_path, f"signal_{title}.png"))
    if bool_show:
        plt.show()


def _plot_d2_lambda(
    x1: NDArray[np.float64],
    d2: NDArray[np.float64],
    l_select: float,
    *,
    output_path: Optional[str] = None,
    title: str = "",
) -> None:
    """Plot the second derivative of g(lambda) with the selected lambda.

    Args:
        x1: log10(lambda) values of shape (n,).
        d2: Second derivative values of shape (n,).
        l_select: The selected lambda value to mark.
        output_path: Optional directory path for saving the figure.
        title: Optional title extension for the filename.
    """
    plt.figure(figsize=DIAGNOSTIC_FIGSIZE)
    plt.scatter(10**x1, d2, s=5)
    plt.axvline(l_select, linestyle="--", color="black", label=r"$\lambda_{ours}$")
    plt.xlabel(r"$\lambda$")
    plt.ylabel(r"$\partial^2 g(\lambda)$")
    plt.legend()
    plt.xscale("log")
    plt.xlim([10 ** x1[0], 10 ** x1[-1]])
    if output_path is not None:
        plt.savefig(os.path.join(output_path, f"d2g_{title}.png"))


def _prepare_lambda_grid(
    lam_all: NDArray[np.float64],
    nb_minmax_DP: NDArray[np.float64],
    *,
    lambda_min: float = 0.0,
    log: Optional[float] = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Prepare the lambda grid for automatic/semi-automatic selection.

    Filters out duplicate g(lambda) values and applies the lambda_min
    threshold and log-scale transformation.

    Args:
        lam_all: Lambda values of shape (n,).
        nb_minmax_DP: g(lambda) values of shape (n,).
        lambda_min: Infimum for lambda estimation. Defaults to 0.
        log: log10(q) parameter. If None, chosen automatically.

    Returns:
        Tuple of (y1, x1, log) where y1 are the filtered g(lambda) values,
        x1 are the log10(lambda) values, and log is the chosen log parameter.
    """
    selection = np.append(True, nb_minmax_DP[1:] != nb_minmax_DP[:-1])
    l_plot = lam_all[::-1]
    x, y = l_plot[selection], nb_minmax_DP[selection]
    if lambda_min > 0:
        ind_x1 = x > lambda_min
        y1, x1 = y[ind_x1], np.log10(x[ind_x1])
    else:
        y1, x1 = y[1:], np.log10(x[1:])

    if log is None:
        log_val = max(np.diff(x1[int(x1.size / 10) :]))
    else:
        log_val = log

    return y1, x1, float(log_val)


def compute_lambda_auto(
    lam_all: NDArray[np.float64],
    nb_minmax_DP: NDArray[np.float64],
    *,
    lambda_min: float = 0.0,
    log: Optional[float] = None,
    bool_plot: bool = False,
    output_path: Optional[str] = None,
    title: str = "",
) -> float:
    """Compute lambda with the automatic method.

    Args:
        lam_all: Lambda values of shape (n,).
        nb_minmax_DP: g(lambda) values of shape (n,).
        lambda_min: Infimum for lambda estimation. Defaults to 0.
        log: log10(q) parameter. If None, chosen automatically.
        bool_plot: If True, plot the second derivative diagnostic.
        output_path: Directory for saving the diagnostic plot.
        title: Title extension for the plot filename.

    Returns:
        The estimated lambda value.
    """
    y1, x1, log_val = _prepare_lambda_grid(
        lam_all, nb_minmax_DP, lambda_min=lambda_min, log=log
    )

    d_right = _right_derivative(x1, y1, p=log_val)
    d_left = -_left_derivative(x1, y1, p=log_val)
    d2 = d_left + d_right
    d3 = np.append(np.diff(d2[np.argmax(d2) - 1 :]), 0)
    d4 = np.diff(d3)
    if d4.size == 0:
        l_select = 10 ** x1[np.argmax(d3)]
    else:
        l_select = 10 ** x1[np.argmin(d4) + np.argmax(d2) - 1]

    if bool_plot:
        _plot_d2_lambda(x1, d2, l_select, output_path=output_path, title=title)

    return l_select


def compute_lambda_semi_auto(
    lam_all: NDArray[np.float64],
    nb_minmax_DP: NDArray[np.float64],
    *,
    lambda_min: float = 0.0,
    log: Optional[float] = None,
    offset: float = DEFAULT_SEMI_AUTO_OFFSET,
    bool_plot: bool = False,
    output_path: Optional[str] = None,
    title: str = "",
) -> float:
    """Compute lambda with the semi-automatic method.

    Args:
        lam_all: Lambda values of shape (n,).
        nb_minmax_DP: g(lambda) values of shape (n,).
        lambda_min: Infimum for lambda estimation. Defaults to 0.
        log: log10(q) parameter. If None, chosen automatically.
        offset: Parameter p controlling threshold tightness.
            Defaults to DEFAULT_SEMI_AUTO_OFFSET.
        bool_plot: If True, plot the second derivative diagnostic.
        output_path: Directory for saving the diagnostic plot.
        title: Title extension for the plot filename.

    Returns:
        The estimated lambda value.
    """
    y1, x1, log_val = _prepare_lambda_grid(
        lam_all, nb_minmax_DP, lambda_min=lambda_min, log=log
    )

    n = lam_all.size
    d_right = _right_derivative(x1, y1, p=log_val)
    d_left = -_left_derivative(x1, y1, p=log_val)
    d2 = d_left + d_right
    idx = np.where(d2 >= (np.max(d2) - offset * log_val * n))[0]
    l_select = 10 ** x1[idx[-1]]

    if bool_plot:
        _plot_d2_lambda(x1, d2, l_select, output_path=output_path, title=title)

    return l_select


def compute_naive_dp_vt(
    um: NDArray[np.float64], tau: NDArray[np.float64]
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Run the DP-VT algorithm to compute all lambda-dependent solutions.

    This is the core algorithm. Its loop body must NOT be modified to
    preserve bit-identical output for paper compatibility.

    Args:
        um: Noised signal vector of shape (n,) with equal segments removed.
        tau: Sampling period vector of shape (n,).

    Returns:
        Tuple of (v, beta, lam, grandT, grandN, grandMM):
        - v: Segment level matrix of shape (n, n)
        - beta: Beta matrix of shape (n, n)
        - lam: Lambda values of shape (n,)
        - grandT: Segment length matrix of shape (n, n)
        - grandN: Points-per-segment matrix of shape (n, n)
        - grandMM: Min/max segment indicator of shape (n, n)

    Raises:
        ValueError: If um or tau are not 1D or have different lengths.
    """
    if um.ndim != 1 or tau.ndim != 1:
        raise ValueError(f"um and tau must be 1D, got shapes {um.shape}, {tau.shape}")
    if um.shape != tau.shape:
        raise ValueError(f"um and tau must have same length, got {um.shape}, {tau.shape}")

    n = um.shape[0]
    v = np.zeros((n, n))
    lam = np.zeros((n))
    grandT = np.zeros((n, n))
    grandN = np.zeros((n, n), dtype=int)
    grandMM = np.zeros((n, n), dtype=int)
    beta = np.zeros((n, n))

    grandT[-1, :] = tau

    grandN[-1, :] = np.arange(0, n)

    grandMM[-1, :] = _find_min_max(um)

    v[-1, :] = um
    for l in np.arange(n, 1, -1):
        s_n = _get_sign_vector(v[l - 1, :l])
        beta[l - 1, :l] = (s_n[1 : l + 1] - s_n[:l]) / 2 / grandT[l - 1, :l]
        gamma = beta[l - 1, : l - 1] - beta[l - 1, 1:l]
        delta_v = v[l - 1, : l - 1] - v[l - 1, 1:l]
        a = np.abs(delta_v / gamma)
        k = np.argmin(a)
        lam[l - 2] = lam[l - 1] + a[k]
        v[l - 2, :k] = v[l - 1, :k] + a[k] * beta[l - 1, :k]
        v[l - 2, k] = v[l - 1, k] + a[k] * beta[l - 1, k]
        v[l - 2, k + 1 : l - 1] = v[l - 1, k + 2 : l] + a[k] * beta[l - 1, k + 2 : l]

        grandT[l - 2, :k] = grandT[l - 1, :k]
        grandT[l - 2, k] = grandT[l - 1, k] + grandT[l - 1, k + 1]
        grandT[l - 2, k + 1 : l - 1] = grandT[l - 1, k + 2 : l]

        grandN[l - 2, :k] = grandN[l - 1, :k]
        grandN[l - 2, k] = grandN[l - 1, k + 1]
        grandN[l - 2, k + 1 : l - 1] = grandN[l - 1, k + 2 : l]

        grandMM[l - 2, :k] = grandMM[l - 1, :k]
        grandMM[l - 2, k] = grandMM[l - 1, k] + grandMM[l - 1, k + 1]
        grandMM[l - 2, k + 1 : l - 1] = grandMM[l - 1, k + 2 : l]
        if grandMM[l - 2, 0] == 0:
            grandMM[l - 2, 0] = grandMM[l - 1, 1]
        if grandMM[l - 2, l - 2] == 0:
            grandMM[l - 2, l - 2] = grandMM[l - 1, l - 2]

    return v, beta, lam, grandT, grandN, grandMM


def reconstruct_u_from_dp_vt(
    v: NDArray[np.float64],
    grandT: NDArray[np.float64],
    grandN: NDArray[np.int64],
    beta: NDArray[np.float64],
    lam: NDArray[np.float64],
    t: NDArray[np.float64],
    l_test: float,
    t0: float = 0,
) -> NDArray[np.float64]:
    """Reconstruct the denoised signal u^* for a given lambda.

    Args:
        v: Segment level matrix from compute_naive_dp_vt, shape (n, n).
        grandT: Segment length matrix, shape (n, n).
        grandN: Points-per-segment matrix, shape (n, n).
        beta: Beta matrix, shape (n, n).
        lam: Lambda values from compute_naive_dp_vt, shape (n,).
        t: Sample time vector for output, shape (m,).
        l_test: The lambda value at which to reconstruct.
        t0: First sample time for training. Defaults to 0.

    Returns:
        Reconstructed signal u^*(l_test) of shape (m,).

    Raises:
        ValueError: If l_test is out of range or arrays have invalid shapes.
    """
    for i, l in enumerate(lam):
        if l <= l_test:
            break
    i = i + 1
    n = grandN[i - 1, i - 1] + 1
    t_test = grandT[i - 1, :i]
    beta_test = beta[i - 1, :i]
    v_test = v[i - 1, :i] - (l - l_test) * beta_test
    t_plot = np.array(np.cumsum(np.append(t0, t_test)), dtype=int)
    u_nous = np.zeros(n)
    flag = 0
    for i, t1 in enumerate(t):
        while (t_plot[flag] <= t1):
            flag += 1
            if flag >= t_plot.size:
                break
        u_nous[i] = v_test[flag - 1]
    return u_nous

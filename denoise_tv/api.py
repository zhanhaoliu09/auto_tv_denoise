"""Public API for 1D Total Variation denoising.

Provides the DenoiseTV abstract base class and the DenoiseTVNaive
concrete implementation using the DP-VT algorithm.

Reference:
    Liu et al. (2020). "Revisit 1D Total Variation restoration problem with
    new real-time algorithms for signal and hyper-parameter estimations."
"""

import abc
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
from numpy.typing import NDArray

from denoise_tv._dpvt import (
    compute_lambda_auto,
    compute_lambda_semi_auto,
    compute_naive_dp_vt,
    plot_g_lambda,
    plot_denoised_signal as _plot_denoised_signal,
    reconstruct_u_from_dp_vt,
    remove_equal_segments,
    _tau_from_diff,
)
from denoise_tv._constants import (
    DEFAULT_LAMBDA_GRID_SIZE,
    DEFAULT_SEMI_AUTO_OFFSET,
    MAD_TO_SIGMA_SCALE,
)


class DenoiseTV(abc.ABC):
    """Abstract base class for 1D Total Variation denoising.

    Implements the common interface for lambda selection methods
    (auto, semi-auto, manual, SURE, AUT) and signal reconstruction.

    Subclasses must implement:
        - _preprocess(): Compute DP-VT matrices
        - _get_g_lambda(grandMM): Compute g(lambda) from grandMM
        - _get_u_dp_vt(l_select): Reconstruct u^* for a given lambda
    """

    def __init__(
        self,
        um: NDArray[np.float64],
        t: NDArray[np.float64],
    ) -> None:
        """Initialize the denoiser with noisy signal and time vector.

        Args:
            um: Noisy sample vector of shape (n,).
            t: Sampling time vector of shape (n,).

        Raises:
            ValueError: If um and t have different shapes or are not 1D.
        """
        if um.ndim != 1 or t.ndim != 1:
            raise ValueError(f"um and t must be 1D, got shapes {um.shape}, {t.shape}")
        if um.shape != t.shape:
            raise ValueError(
                f"um and t must have same length, got {um.shape}, {t.shape}"
            )

        self._um = um
        self._t = t
        self._n_sample = um.size

        self._um_diff, t_output = remove_equal_segments(um, t)
        self._tau = _tau_from_diff(t_output)

        # Result storage
        self._grandLambda: NDArray[np.float64] = np.array([])
        self._g_lambda: NDArray[np.float64] = np.array([])

        self._u_ours: NDArray[np.float64] = np.array([])
        self._l_select: float = 0.0

        self._u_op: NDArray[np.float64] = np.array([])
        self._l_op: float = 0.0

        self._u_sure: NDArray[np.float64] = np.array([])
        self._l_sure: float = 0.0

        self._u_aut: NDArray[np.float64] = np.array([])
        self._l_aut: float = 0.0

        self._method: int = 0
        self._log: float = 0.0
        self._p: float = DEFAULT_SEMI_AUTO_OFFSET
        self._is_updated: bool = False

    # ------------------------------------------------------------------
    # Abstract methods (subclass must implement)
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def _preprocess(self) -> None:
        """Precompute DP-VT matrices and g(lambda)."""
        ...

    @abc.abstractmethod
    def _get_g_lambda(self, grandMM: NDArray[np.int64]) -> None:
        """Compute g(lambda) from the min/max segment indicator.

        Args:
            grandMM: Min/max segment indicator matrix.
        """
        ...

    @abc.abstractmethod
    def _get_u_dp_vt(self, l_select: float) -> NDArray[np.float64]:
        """Reconstruct u^* for a given lambda.

        Args:
            l_select: Lambda value.

        Returns:
            Reconstructed signal of shape (n_sample,).
        """
        ...

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def noisy_signal(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the noisy signal and time vector."""
        return self._um, self._t

    @property
    def restoration(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the denoised signal and time vector."""
        if not self._is_updated:
            raise RuntimeError("Lambda has not been estimated yet. Call a denoise_* method first.")
        return self._u_ours, self._t

    @property
    def lambda_selected(self) -> float:
        """Return the selected lambda value."""
        return self._l_select

    @property
    def optimal_restoration(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the optimal restoration and time vector."""
        return self._u_op, self._t

    @property
    def lambda_optimal(self) -> float:
        """Return the optimal lambda value."""
        return self._l_op

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _get_method_name(self) -> str:
        """Get a human-readable description of the method used.

        Returns:
            String describing the lambda estimation method.
        """
        if self._method == 1:
            q = "auto" if self._log == 0 else f"= {10**self._log:.0f}"
            return f"auto method with q {q}"
        elif self._method == 2:
            q = "auto" if self._log == 0 else f"= {10**self._log:.0f}"
            return f"semi-auto method with q {q} and p = {self._p:.2f}"
        elif self._method == 3:
            return f"manual with lambda = {self._l_select:.2f}"
        return "not defined"

    def __repr__(self) -> str:
        return f"lambda = {self._l_select:.2f} estimated by {self._get_method_name()}"

    # ------------------------------------------------------------------
    # Denoising methods
    # ------------------------------------------------------------------

    def denoise_auto(
        self,
        *,
        lambda_min: float = 0.0,
        log: Optional[float] = None,
        bool_plot: bool = False,
        output_path: Optional[str] = None,
        title: str = "",
    ) -> None:
        """Denoise using the automatic lambda selection method.

        Args:
            lambda_min: Infimum for lambda estimation. Defaults to 0.
            log: log10(q) parameter. If None, chosen automatically.
            bool_plot: If True, plot the diagnostic second derivative.
            output_path: Directory for saving the diagnostic plot.
            title: Title extension for the plot filename.
        """
        self._l_select = compute_lambda_auto(
            self._grandLambda,
            self._g_lambda,
            lambda_min=lambda_min,
            log=log,
            bool_plot=bool_plot,
            output_path=output_path,
            title=title,
        )
        self._u_ours = self._get_u_dp_vt(self._l_select)
        self._method = 1
        self._log = log if log is not None else 0.0
        self._is_updated = True

    def denoise_semi_auto(
        self,
        *,
        lambda_min: float = 0.0,
        log: Optional[float] = None,
        offset: float = 0.02,
        bool_plot: bool = False,
        output_path: Optional[str] = None,
        title: str = "",
    ) -> None:
        """Denoise using the semi-automatic lambda selection method.

        Args:
            lambda_min: Infimum for lambda estimation. Defaults to 0.
            log: log10(q) parameter. If None, chosen automatically.
            offset: Parameter p controlling threshold tightness. Defaults to 0.02.
            bool_plot: If True, plot the diagnostic second derivative.
            output_path: Directory for saving the diagnostic plot.
            title: Title extension for the plot filename.
        """
        self._l_select = compute_lambda_semi_auto(
            self._grandLambda,
            self._g_lambda,
            lambda_min=lambda_min,
            log=log,
            offset=offset,
            bool_plot=bool_plot,
            output_path=output_path,
            title=title,
        )
        self._u_ours = self._get_u_dp_vt(self._l_select)
        self._method = 2
        self._p = offset
        self._log = log if log is not None else 0.0
        self._is_updated = True

    def denoise_manual(self, lam: float) -> None:
        """Denoise with a user-specified lambda.

        Args:
            lam: The lambda value to use.
        """
        self._l_select = lam
        self._u_ours = self._get_u_dp_vt(lam)
        self._method = 3
        self._is_updated = True

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_denoised_signal(
        self,
        *,
        u0: Optional[NDArray[np.float64]] = None,
        output_path: Optional[str] = None,
        title: str = "",
        plot_op: bool = False,
        plot_sure: bool = False,
        plot_aut: bool = False,
        bool_show: bool = False,
    ) -> None:
        """Plot noisy and denoised signals.

        Args:
            u0: Optional original (clean) signal vector.
            output_path: Directory for saving the figure.
            title: Title extension for the filename.
            plot_op: If True, also plot u(lambda_op).
            plot_sure: If True, also plot u(lambda_sure).
            plot_aut: If True, also plot u(lambda_aut).
            bool_show: If True, call plt.show().

        Raises:
            RuntimeError: If lambda has not been estimated yet.
        """
        plt.figure(figsize=(10, 5))
        plt.scatter(self._t, self._um, color="r", s=2, label="y")

        if not self._is_updated:
            raise RuntimeError("Lambda has not been estimated yet. Call a denoise_* method first.")

        plt.plot(self._t, self._u_ours, label=r"$u^*(\lambda_{ours})$", color="b")

        if u0 is not None:
            if u0.size != self._n_sample:
                raise ValueError(
                    f"u0 must have same size as um ({self._n_sample}), got {u0.size}"
                )
            plt.plot(self._t, u0, "--", label=r"$u_{net}$")
            if plot_op:
                if self._l_op == 0:
                    self.compute_lambda_optimal(u0)
                plt.plot(self._t, self._u_op, ":", label=r"$u_{op}$")

        if plot_sure:
            if self._u_sure.size != self._n_sample:
                self.compute_lambda_sure()
            plt.plot(self._t, self._u_sure, "-.", label=r"SURE", color="black")

        if plot_aut:
            if self._u_aut.size != self._n_sample:
                self.compute_lambda_aut()
            plt.plot(self._t, self._u_aut, ":", label=r"AUT", color="green")

        plt.legend()
        plt.xlabel("t")
        if output_path is not None:
            plt.savefig(f"{output_path}/u_{title}.png" if title else f"{output_path}/u.png")
        if bool_show:
            plt.show()

    def plot_g_lambda(
        self,
        *,
        plot_ours: bool = False,
        plot_op: bool = False,
        plot_sure: bool = False,
        plot_aut: bool = False,
        output_path: Optional[str] = None,
        title: str = "",
        bool_show: bool = False,
    ) -> None:
        """Plot g(lambda) — the number of extrema vs lambda.

        Args:
            plot_ours: If True, mark lambda_ours on the plot.
            plot_op: If True, mark lambda_op.
            plot_sure: If True, mark lambda_sure.
            plot_aut: If True, mark lambda_aut.
            output_path: Directory for saving the figure.
            title: Title extension for the filename.
            bool_show: If True, call plt.show().
        """
        list_l: list[float] = []
        list_name: list[str] = []
        list_color: list[str] = []

        if plot_ours:
            list_l.append(self._l_select)
            list_name.append(r"$\lambda_{ours}$")
            list_color.append("b")
        if plot_op:
            list_l.append(self._l_op)
            list_name.append(r"$\lambda_{op}$")
            list_color.append("orange")
        if plot_sure:
            list_l.append(self._l_sure)
            list_name.append(r"$\lambda_{sure}$")
            list_color.append("black")
        if plot_aut:
            list_l.append(self._l_aut)
            list_name.append(r"$\lambda_{aut}$")
            list_color.append("g")

        plot_g_lambda(
            self._grandLambda,
            self._g_lambda,
            list_l=list_l if list_l else None,
            list_name=list_name if list_name else None,
            list_color=list_color if list_color else None,
            output_path=output_path,
            title=title,
            bool_show=bool_show,
        )

    # ------------------------------------------------------------------
    # Optimal / SURE / AUT lambda computation
    # ------------------------------------------------------------------

    def compute_lambda_optimal(
        self,
        u0: NDArray[np.float64],
        *,
        list_test: Optional[NDArray[np.float64]] = None,
    ) -> tuple[NDArray[np.float64], float]:
        """Compute lambda_op — the oracle lambda minimizing MSE to u0.

        Args:
            u0: Original clean signal vector of shape (n_sample,).
            list_test: Candidate lambda values. If None, a log-spaced
                grid of 1000 values is used.

        Returns:
            Tuple of (u_op, l_op) — the optimal reconstruction and lambda.
        """
        if list_test is None:
            test_max = np.log10(self._grandLambda[0])
            list_test = np.logspace(test_max - 4, test_max, num=DEFAULT_LAMBDA_GRID_SIZE)

        e_min = np.inf
        l_op = 0.0
        u_op = self._um.copy()
        for l1 in list_test:
            u_lambda = self._get_u_dp_vt(l1)
            e_net = np.mean((u_lambda - u0) ** 2)
            if e_min >= e_net:
                e_min = e_net
                l_op = l1
                u_op = u_lambda
        self._u_op, self._l_op = u_op, l_op
        return u_op, l_op

    def estimate_noise_std_mad(self) -> float:
        """Estimate noise standard deviation via MAD.

        Returns:
            Estimated noise standard deviation.
        """
        return scipy.stats.median_abs_deviation(np.diff(self._um)) * MAD_TO_SIGMA_SCALE

    def compute_lambda_sure(
        self,
        *,
        list_test: Optional[NDArray[np.float64]] = None,
        sigma: Optional[float] = None,
    ) -> tuple[NDArray[np.float64], float]:
        """Compute lambda via SURE (Stein's Unbiased Risk Estimate).

        Args:
            list_test: Candidate lambda values. If None, a log-spaced
                grid of 1000 values is used.
            sigma: Noise standard deviation. If None, estimated by MAD.

        Returns:
            Tuple of (u_sure, l_sure).
        """
        if list_test is None:
            test_max = np.log10(self._grandLambda[0])
            list_test = np.logspace(test_max - 4, test_max, num=DEFAULT_LAMBDA_GRID_SIZE)
        if sigma is None:
            sigma = self.estimate_noise_std_mad()

        e_min = np.inf
        l_op = 0.0
        u_op = self._um.copy()
        for l1 in list_test:
            u_lambda = self._get_u_dp_vt(l1)
            n_segment = np.sum(np.diff(u_lambda) != 0) + 1
            e_net = np.sum((u_lambda - self._um) ** 2) + sigma**2 * (
                2 * n_segment - self._n_sample
            )
            if e_min >= e_net:
                e_min = e_net
                l_op = l1
                u_op = u_lambda
        self._u_sure, self._l_sure = u_op, l_op
        return u_op, l_op

    def compute_lambda_aut(
        self,
        *,
        sigma: Optional[float] = None,
    ) -> tuple[NDArray[np.float64], float]:
        """Compute lambda via the AUT method.

        Args:
            sigma: Noise standard deviation. If None, estimated by MAD.

        Returns:
            Tuple of (u_aut, l_aut).
        """
        if sigma is None:
            sigma = self.estimate_noise_std_mad()

        lam_n = sigma * np.sqrt(self._n_sample * np.log(np.log(self._n_sample)))
        u_lambda = self._get_u_dp_vt(lam_n)
        n_segment = np.sum(np.diff(u_lambda) != 0) + 1
        n_segment = (
            np.sum(
                np.abs(np.diff(u_lambda))
                > scipy.stats.norm.ppf(1 - 0.05 / 2 / (self._n_sample - 1))
                * sigma
                / np.sqrt(self._n_sample - 1)
                * np.sqrt(2)
            )
            + 1
        )
        nbar = max(self._n_sample / n_segment, 3)
        lam_aut = sigma * np.sqrt(nbar * np.log(np.log(nbar)))
        u_aut = self._get_u_dp_vt(lam_aut)
        self._u_aut, self._l_aut = u_aut, lam_aut
        return u_aut, lam_aut


class DenoiseTVNaive(DenoiseTV):
    """Concrete implementation using the naive DP-VT algorithm.

    Uses the full O(n^2) DP-VT algorithm to compute all
    lambda-dependent solutions, then selects lambda via the
    chosen method (auto, semi-auto, manual, SURE, or AUT).
    """

    def __init__(
        self,
        um: NDArray[np.float64],
        t: NDArray[np.float64],
    ) -> None:
        """Initialize with noisy signal and precompute DP-VT matrices.

        Args:
            um: Noisy sample vector of shape (n,).
            t: Sampling time vector of shape (n,).
        """
        super().__init__(um, t)
        self._preprocess()

    def _preprocess(self) -> None:
        """Precompute the DP-VT solution matrices and g(lambda)."""
        (
            self._v_naive,
            self._beta_naive,
            self._grandLambda,
            self._grandT_naive,
            self._grandN_naive,
            _grandMM_naive,
        ) = compute_naive_dp_vt(self._um_diff, self._tau)
        self._get_g_lambda(_grandMM_naive)

    def _get_g_lambda(self, grandMM: NDArray[np.int64]) -> None:
        """Compute g(lambda) as the number of extrema at each lambda level.

        Args:
            grandMM: Min/max segment indicator matrix.
        """
        self._g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]

    def _get_u_dp_vt(self, l_select: float) -> NDArray[np.float64]:
        """Reconstruct the denoised signal for a given lambda.

        Args:
            l_select: Lambda value.

        Returns:
            Reconstructed signal of shape (n_sample,).
        """
        return reconstruct_u_from_dp_vt(
            self._v_naive,
            self._grandT_naive,
            self._grandN_naive,
            self._beta_naive,
            self._grandLambda,
            self._t,
            l_select,
            t0=self._t[0],
        )

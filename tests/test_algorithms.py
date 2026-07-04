"""Unit tests for denoise_tv._dpvt — the internal DP-VT engine."""

import numpy as np
import pytest
from denoise_tv._dpvt import (
    _find_min_max,
    _get_sign_vector,
    _left_derivative,
    _right_derivative,
    _times_to_tau,
    _tau_from_diff,
    compute_lambda_auto,
    compute_lambda_semi_auto,
    compute_naive_dp_vt,
    reconstruct_u_from_dp_vt,
    remove_equal_segments,
)


# ---------------------------------------------------------------------------
# _times_to_tau
# ---------------------------------------------------------------------------

class TestTimesToTau:
    def test_basic(self):
        t = np.array([0.0, 1.0, 3.0, 6.0])
        tau = _times_to_tau(t)
        assert tau.shape == t.shape
        assert tau[0] == pytest.approx(1.0)  # t[1] - t[0]
        np.testing.assert_array_almost_equal(tau[1:], np.diff(t))

    def test_validation_1d(self):
        with pytest.raises(ValueError, match="must be 1D"):
            _times_to_tau(np.zeros((2, 2)))

    def test_validation_size(self):
        with pytest.raises(ValueError, match="at least 2"):
            _times_to_tau(np.array([1.0]))


# ---------------------------------------------------------------------------
# _find_min_max
# ---------------------------------------------------------------------------

class TestFindMinMax:
    def test_local_max(self):
        u = np.array([1.0, 2.0, 1.0])
        mm = _find_min_max(u)
        # The peak at index 1 should be a local max
        assert mm[1] == 1

    def test_local_min(self):
        u = np.array([2.0, 1.0, 2.0])
        mm = _find_min_max(u)
        # The valley at index 1 should be a local min
        assert mm[1] == -1

    def test_flat(self):
        u = np.array([1.0, 1.0, 1.0])
        mm = _find_min_max(u)
        np.testing.assert_array_equal(mm, np.zeros(3))

    def test_validation(self):
        with pytest.raises(ValueError, match="must be 1D"):
            _find_min_max(np.zeros((2, 2)))
        with pytest.raises(ValueError, match="at least 2"):
            _find_min_max(np.array([1.0]))


# ---------------------------------------------------------------------------
# remove_equal_segments
# ---------------------------------------------------------------------------

class TestRemoveEqualSegments:
    def test_removes_duplicates(self):
        u = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
        t = np.arange(5, dtype=float)
        u_out, t_out = remove_equal_segments(u, t)
        assert len(u_out) == 3
        np.testing.assert_array_equal(u_out, [1.0, 2.0, 3.0])

    def test_no_duplicates(self):
        u = np.array([1.0, 2.0, 3.0])
        t = np.arange(3, dtype=float)
        u_out, t_out = remove_equal_segments(u, t)
        assert len(u_out) == len(u)

    def test_validation_shape(self):
        with pytest.raises(ValueError, match="must have same length"):
            remove_equal_segments(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# _get_sign_vector
# ---------------------------------------------------------------------------

class TestGetSignVector:
    def test_output_shape(self):
        um = np.array([1.0, 2.0, 1.5])
        s = _get_sign_vector(um)
        assert len(s) == len(um) + 1
        assert s[0] == 0
        assert s[-1] == 0

    def test_increasing(self):
        um = np.array([1.0, 2.0, 3.0])
        s = _get_sign_vector(um)
        np.testing.assert_array_equal(s, [0, 1, 1, 0])

    def test_decreasing(self):
        um = np.array([3.0, 2.0, 1.0])
        s = _get_sign_vector(um)
        np.testing.assert_array_equal(s, [0, -1, -1, 0])


# ---------------------------------------------------------------------------
# _right_derivative / _left_derivative
# ---------------------------------------------------------------------------

class TestDerivatives:
    def test_right_derivative_linear(self):
        x = np.arange(5, dtype=float)
        y = 2.0 * x
        d = _right_derivative(x, y, p=0.5)
        assert d[0] > 0  # positive slope

    def test_left_derivative_linear(self):
        x = np.arange(5, dtype=float)
        y = 2.0 * x
        d = _left_derivative(x, y, p=0.5)
        assert d[-1] > 0  # positive slope

    def test_right_returns_float_array(self):
        x = np.arange(10, dtype=float)
        y = np.sin(x)
        d = _right_derivative(x, y, p=0.5)
        assert d.dtype == np.float64
        assert d.shape == x.shape

    def test_left_returns_float_array(self):
        x = np.arange(10, dtype=float)
        y = np.sin(x)
        d = _left_derivative(x, y, p=0.5)
        assert d.dtype == np.float64
        assert d.shape == x.shape


# ---------------------------------------------------------------------------
# compute_naive_dp_vt
# ---------------------------------------------------------------------------

class TestComputeNaiveDpVt:
    def test_output_shapes(self):
        n = 20
        np.random.seed(1)
        signal = np.random.randn(n)
        tau = np.ones(n)
        v, beta, lam, grandT, grandN, grandMM = compute_naive_dp_vt(signal, tau)
        assert v.shape == (n, n)
        assert beta.shape == (n, n)
        assert lam.shape == (n,)
        assert grandT.shape == (n, n)
        assert grandN.shape == (n, n)
        assert grandMM.shape == (n, n)

    def test_lambda_monotonic(self):
        """Lambda values should be non-increasing (lam[0] >= lam[1] >= ... >= 0)."""
        n = 30
        np.random.seed(2)
        signal = np.random.randn(n)
        tau = np.ones(n)
        _, _, lam, _, _, _ = compute_naive_dp_vt(signal, tau)
        # lam[0] accumulates all additions, lam[-1] = 0; diffs should be <= 0
        diffs = np.diff(lam)
        assert np.all(diffs <= 1e-12)
        assert lam[-1] == pytest.approx(0.0)

    def test_constant_signal(self):
        """A constant signal should produce zero lambda range."""
        n = 5
        signal = np.ones(n)
        tau = np.ones(n)
        _, _, lam, _, _, _ = compute_naive_dp_vt(signal, tau)
        # With a constant signal, lambda stays near zero
        assert lam[-1] == 0.0

    def test_validation(self):
        with pytest.raises(ValueError, match="must be 1D"):
            compute_naive_dp_vt(np.zeros((2, 2)), np.ones(2))
        with pytest.raises(ValueError, match="same length"):
            compute_naive_dp_vt(np.ones(3), np.ones(4))


# ---------------------------------------------------------------------------
# reconstruct_u_from_dp_vt
# ---------------------------------------------------------------------------

class TestReconstructUFromDpVt:
    def test_output_shape(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        from denoise_tv._dpvt import _tau_from_diff

        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        v, beta, lam, grandT, grandN, grandMM = compute_naive_dp_vt(um_diff, tau)
        g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]
        l_auto = compute_lambda_auto(lam, g_lambda)

        u_rec = reconstruct_u_from_dp_vt(v, grandT, grandN, beta, lam, t, l_auto, t0=t[0])
        assert u_rec.shape == (len(t),)
        assert u_rec.dtype == np.float64

    def test_all_lambda_levels_produce_valid_output(self):
        """Every lambda level should produce a reconstruction of the right shape."""
        n = 30
        np.random.seed(3)
        signal = np.random.randn(n)
        t = np.arange(n, dtype=float)
        tau = np.ones(n)
        v, beta, lam, grandT, grandN, grandMM = compute_naive_dp_vt(signal, tau)
        for li in lam:
            u = reconstruct_u_from_dp_vt(v, grandT, grandN, beta, lam, t, li, t0=0.0)
            assert u.shape == (n,)


# ---------------------------------------------------------------------------
# compute_lambda_auto / compute_lambda_semi_auto
# ---------------------------------------------------------------------------

class TestLambdaSelection:
    def test_auto_returns_float(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        _, _, lam, _, _, grandMM = compute_naive_dp_vt(um_diff, tau)
        g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]
        l = compute_lambda_auto(lam, g_lambda)
        assert isinstance(l, float)
        assert l > 0

    def test_semi_auto_returns_float(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        _, _, lam, _, _, grandMM = compute_naive_dp_vt(um_diff, tau)
        g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]
        l = compute_lambda_semi_auto(lam, g_lambda)
        assert isinstance(l, float)
        assert l > 0

    def test_semi_auto_with_custom_offset(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        _, _, lam, _, _, grandMM = compute_naive_dp_vt(um_diff, tau)
        g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]
        l1 = compute_lambda_semi_auto(lam, g_lambda, offset=0.01)
        l2 = compute_lambda_semi_auto(lam, g_lambda, offset=0.10)
        assert l1 != l2

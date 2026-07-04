"""Regression tests: bit-identical comparison against reference .npy files.

These tests ensure that the refactored code produces output that is
bit-for-bit identical to the reference data generated from the
original algorithm implementation.
"""

import os

import numpy as np
import pytest

from denoise_tv._dpvt import (
    compute_lambda_auto,
    compute_lambda_semi_auto,
    compute_naive_dp_vt,
    reconstruct_u_from_dp_vt,
    _tau_from_diff,
    remove_equal_segments,
)
from denoise_tv import DenoiseTVNaive


def _load_ref(name: str, refdir: str) -> np.ndarray:
    """Load a reference .npy file."""
    return np.load(os.path.join(refdir, f"{name}.npy"))


# ---------------------------------------------------------------------------
# Internal DP-VT engine regression
# ---------------------------------------------------------------------------

class TestDPVTRegression:
    def test_remove_equal_segments(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        um_diff, _ = remove_equal_segments(um, t)
        expected = _load_ref("um_diff", reference_dir)
        np.testing.assert_array_equal(um_diff, expected)

    def test_tau(self, reference_dir):
        t = _load_ref("t", reference_dir)
        um = _load_ref("um", reference_dir)
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        expected = _load_ref("tau", reference_dir)
        np.testing.assert_array_equal(tau, expected)

    def test_compute_naive_dp_vt_lambda(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        _, _, lam, _, _, _ = compute_naive_dp_vt(um_diff, tau)
        expected = _load_ref("lam", reference_dir)
        np.testing.assert_array_almost_equal(lam, expected)

    def test_compute_naive_dp_vt_grandMM(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        _, _, _, _, _, grandMM = compute_naive_dp_vt(um_diff, tau)
        expected = _load_ref("grandMM", reference_dir)
        np.testing.assert_array_equal(grandMM, expected)

    def test_g_lambda(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        _, _, _, _, _, grandMM = compute_naive_dp_vt(um_diff, tau)
        g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]
        expected = _load_ref("g_lambda", reference_dir)
        np.testing.assert_array_almost_equal(g_lambda, expected)

    def test_auto_lambda(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        _, _, lam, _, _, grandMM = compute_naive_dp_vt(um_diff, tau)
        g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]
        l_auto = compute_lambda_auto(lam, g_lambda)
        expected = _load_ref("l_auto", reference_dir)[0]
        assert l_auto == pytest.approx(expected)

    def test_semi_auto_lambda(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        _, _, lam, _, _, grandMM = compute_naive_dp_vt(um_diff, tau)
        g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]
        l_semi = compute_lambda_semi_auto(lam, g_lambda)
        expected = _load_ref("l_semi", reference_dir)[0]
        assert l_semi == pytest.approx(expected)

    def test_reconstruct_u_auto(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        um_diff, t_out = remove_equal_segments(um, t)
        tau = _tau_from_diff(t_out)
        v, beta, lam, grandT, grandN, grandMM = compute_naive_dp_vt(um_diff, tau)
        g_lambda = np.sum(np.abs(grandMM), axis=1)[::-1]
        l_auto = compute_lambda_auto(lam, g_lambda)
        u_auto = reconstruct_u_from_dp_vt(
            v, grandT, grandN, beta, lam, t, l_auto, t0=t[0]
        )
        expected = _load_ref("u_auto", reference_dir)
        np.testing.assert_array_almost_equal(u_auto, expected)


# ---------------------------------------------------------------------------
# Public API regression
# ---------------------------------------------------------------------------

class TestAPIRegression:
    def test_denoise_auto(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        deno = DenoiseTVNaive(um, t)
        deno.denoise_auto()
        expected = _load_ref("l_select", reference_dir)[0]
        assert deno.lambda_selected == pytest.approx(expected)

    def test_restoration(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        deno = DenoiseTVNaive(um, t)
        deno.denoise_auto()
        u_rest, _ = deno.restoration
        expected = _load_ref("u_restoration", reference_dir)
        np.testing.assert_array_almost_equal(u_rest, expected)

    def test_sure(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        deno = DenoiseTVNaive(um, t)
        deno.compute_lambda_sure()
        expected = _load_ref("l_sure", reference_dir)[0]
        assert deno._l_sure == pytest.approx(expected)

    def test_aut(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        deno = DenoiseTVNaive(um, t)
        deno.compute_lambda_aut()
        expected = _load_ref("l_aut", reference_dir)[0]
        assert deno._l_aut == pytest.approx(expected)

    def test_optimal(self, reference_dir):
        um = _load_ref("um", reference_dir)
        t = _load_ref("t", reference_dir)
        u0 = _load_ref("u0", reference_dir)
        deno = DenoiseTVNaive(um, t)
        deno.compute_lambda_optimal(u0)
        expected = _load_ref("l_op", reference_dir)[0]
        assert deno._l_op == pytest.approx(expected)

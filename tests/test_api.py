"""Unit tests for denoise_tv.api — DenoiseTV and DenoiseTVNaive."""

import numpy as np
import pytest
from denoise_tv import DenoiseTVNaive


class TestDenoiseTVNaive:
    def test_instantiation(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        assert deno._n_sample == len(um)
        assert deno.noisy_signal is not None

    def test_restoration_raises_before_denoise(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        with pytest.raises(RuntimeError, match="not been estimated"):
            _ = deno.restoration

    def test_denoise_auto(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        deno.denoise_auto()
        assert deno.lambda_selected > 0
        u_rest, t_rest = deno.restoration
        assert u_rest.shape == um.shape
        np.testing.assert_array_equal(t_rest, t)

    def test_denoise_semi_auto(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        deno.denoise_semi_auto(offset=0.03)
        assert deno.lambda_selected > 0

    def test_denoise_manual(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        deno.denoise_manual(lam=0.5)
        assert deno.lambda_selected == 0.5

    def test_compute_lambda_optimal(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        u_op, l_op = deno.compute_lambda_optimal(u0)
        assert u_op.shape == um.shape
        assert l_op > 0

    def test_compute_lambda_sure(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        u_sure, l_sure = deno.compute_lambda_sure()
        assert u_sure.shape == um.shape
        assert l_sure > 0

    def test_compute_lambda_aut(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        u_aut, l_aut = deno.compute_lambda_aut()
        assert u_aut.shape == um.shape
        assert l_aut > 0

    def test_estimate_noise_std_mad(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        sigma = deno.estimate_noise_std_mad()
        assert sigma > 0

    def test_denoise_auto_with_lambda_min(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        deno.denoise_auto(lambda_min=0.1)
        assert deno.lambda_selected >= 0.1

    def test_repr(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        deno.denoise_auto()
        r = repr(deno)
        assert "lambda" in r
        assert "auto" in r.lower()

    def test_validation_input_shapes(self):
        with pytest.raises(ValueError, match="must have same length"):
            DenoiseTVNaive(np.ones(5), np.ones(6))
        with pytest.raises(ValueError, match="must be 1D"):
            DenoiseTVNaive(np.ones((2, 3)), np.ones(6))

    def test_plot_denoised_signal_raises_before_denoise(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        with pytest.raises(RuntimeError, match="not been estimated"):
            deno.plot_denoised_signal()

    def test_plot_denoised_signal_with_u0_wrong_size(self, noisy_block_signal):
        t, u0, um = noisy_block_signal
        deno = DenoiseTVNaive(um, t)
        deno.denoise_auto()
        with pytest.raises(ValueError, match="same size"):
            deno.plot_denoised_signal(u0=np.array([1.0, 2.0]))

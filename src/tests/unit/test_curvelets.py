"""Unit tests for `ibldsp.curvelets` tiled UDCT denoising."""

import builtins

import numpy as np
import pytest
from ibldsp import curvelets as ibl_curvelets


def test_missing_optional_dependency_message(monkeypatch):
    """Verify helpful ImportError when optional curvelets/torch extras are unavailable."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "curvelets" or name.startswith("curvelets."):
            raise ImportError("No module named 'curvelets'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"ibl-neuropixel\[curvelets\]"):
        ibl_curvelets.curvelets_denoiser(np.zeros((32, 64), dtype=np.float32))


def _make_synthetic_ap(nc=64, ns=1024, n_spikes=20, noise_std=10.0, seed=0):
    """Create a synthetic multichannel AP snippet with localized biphasic spikes + white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(32, dtype=np.float32) - 10.0
    # Smooth biphasic spike template spanning ~8 channels x ~15 samples
    wav_t = -np.exp(-0.5 * (t / 2.2) ** 2) + 0.45 * np.exp(-0.5 * ((t - 5.5) / 3.8) ** 2)
    ch = np.arange(15, dtype=np.float32) - 7.0
    wav_x = np.exp(-0.5 * (ch / 2.2) ** 2)
    template = wav_x[:, None] * wav_t[None, :]

    clean = np.zeros((nc, ns), dtype=np.float32)
    coords = []
    for _ in range(n_spikes):
        c0 = int(rng.integers(2, nc - 17))
        t0 = int(rng.integers(20, ns - 52))
        amp = float(rng.uniform(80.0, 140.0))
        clean[c0 : c0 + 15, t0 : t0 + 32] += amp * template
        coords.append((c0 + 7, t0 + 10))
    noisy = clean + rng.normal(0.0, noise_std, size=(nc, ns)).astype(np.float32)
    return clean, noisy, coords


def test_passthrough_partition_of_unity():
    """With k=0 and min_neighbors=0, tiled UDCT + Hann synthesis is near-lossless."""
    pytest.importorskip("torch")
    pytest.importorskip("curvelets")

    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(70, 210)).astype(np.float32)
    out, frac = ibl_curvelets.curvelets_denoiser(x, k=0.0, min_neighbors=0, return_fraction=True)
    assert out.shape == x.shape
    assert out.dtype == np.float32
    assert frac == pytest.approx(1.0)
    np.testing.assert_allclose(out, x, atol=1e-4, rtol=1e-4)


def test_scale_invariance_and_batched_equivalence():
    """Denoising is linear in signal amplitude (V vs uV) and invariant to batch_size."""
    pytest.importorskip("torch")
    pytest.importorskip("curvelets")

    _, noisy, _ = _make_synthetic_ap(nc=64, ns=512, n_spikes=10, seed=1)
    den_uv, frac_uv = ibl_curvelets.curvelets_denoiser(noisy, return_fraction=True)
    den_v, frac_v = ibl_curvelets.curvelets_denoiser(noisy * 1e-6, return_fraction=True)
    den_batched = ibl_curvelets.curvelets_denoiser(noisy, batch_size=16)

    assert frac_uv == pytest.approx(frac_v, abs=1e-6)
    np.testing.assert_allclose(den_v * 1e6, den_uv, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(den_batched, den_uv, atol=1e-5, rtol=1e-5)


def test_denoising_suppresses_background_and_preserves_spikes():
    """Tiled curvelets crush Gaussian background while retaining multichannel synthetic spikes."""
    pytest.importorskip("torch")
    pytest.importorskip("curvelets")

    clean, noisy, coords = _make_synthetic_ap(nc=96, ns=2048, n_spikes=30, noise_std=10.0, seed=7)
    den, frac = ibl_curvelets.curvelets_denoiser(noisy, **ibl_curvelets.AP_KWARGS, return_fraction=True)

    assert den.shape == noisy.shape
    assert den.dtype == np.float32
    assert 0.0 < frac < 0.15

    # Background noise floor (MAD) drops dramatically
    mad_raw = float(np.median(np.abs(noisy)) / 0.6745)
    mad_den = float(np.median(np.abs(den)) / 0.6745)
    assert mad_den < 0.15 * mad_raw

    # Spike peaks remain well preserved and MSE against clean improves strongly
    amp_ratios = [abs(den[c, t]) / abs(clean[c, t]) for c, t in coords]
    assert np.median(amp_ratios) > 0.70
    err_raw = float(np.linalg.norm(noisy - clean))
    err_den = float(np.linalg.norm(den - clean))
    assert err_den < 0.35 * err_raw


def test_zero_and_small_array_edge_cases():
    """All-zero inputs and small arrays (< half a tile) are handled without NaNs."""
    pytest.importorskip("torch")
    pytest.importorskip("curvelets")

    z = np.zeros((32, 64), dtype=np.float32)
    out, frac = ibl_curvelets.curvelets_denoiser(z, return_fraction=True)
    assert frac == 0.0
    assert np.all(out == 0.0)

    rng = np.random.default_rng(3)
    small = rng.normal(0.0, 1.0, size=(12, 24)).astype(np.float32)
    out_small = ibl_curvelets.curvelets_denoiser(small, k=0.0, min_neighbors=0)
    assert out_small.shape == small.shape
    assert np.all(np.isfinite(out_small))
    np.testing.assert_allclose(out_small, small, atol=1e-4)


def test_input_validation():
    """Invalid array dimensions or tile sizes raise clear ValueErrors."""
    pytest.importorskip("torch")
    pytest.importorskip("curvelets")

    with pytest.raises(ValueError, match="2D array"):
        ibl_curvelets.curvelets_denoiser(np.zeros((64,), dtype=np.float32))
    with pytest.raises(ValueError, match="non-empty"):
        ibl_curvelets.curvelets_denoiser(np.zeros((0, 64), dtype=np.float32))
    with pytest.raises(ValueError, match="nswx"):
        ibl_curvelets.curvelets_denoiser(np.zeros((32, 64), dtype=np.float32), nswx=30, num_scales=3)
    with pytest.raises(ValueError, match="batch_size"):
        ibl_curvelets.curvelets_denoiser(np.zeros((32, 64), dtype=np.float32), batch_size=0)

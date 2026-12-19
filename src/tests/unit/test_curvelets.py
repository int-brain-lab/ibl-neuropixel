"""Unit tests for `ibldsp.curvelets` tiled UDCT denoising."""

import builtins

import numpy as np
import pytest

import neuropixel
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


def _analytic_field(h, z0=1500.0, x0=10.0, y0=30.0, ns=64):
    """Extracellular field (nc, ns) of a vertical line of point current sources: a somatic sink and
    dendritic return currents delayed with the distance to the soma, net current zero at each time."""
    t = np.arange(ns) - 20.0
    zs = z0 + 10.0 * np.arange(-40, 41)
    dist = np.abs(zs - z0)
    currents = (
        np.exp(-0.5 * ((t[None, :] - dist[:, None] / 25.0) / 2.0) ** 2)
        * np.exp(-dist / 150.0)[:, None]
    )
    currents[dist == 0] = -currents[dist > 0].sum(axis=0)
    r = np.sqrt(
        (h["x"][:, None] - np.mean(h["x"]) - x0) ** 2
        + y0**2
        + (h["y"][:, None] - zs[None, :]) ** 2
    )
    return (currents[None, :, :] / r[:, :, None]).sum(axis=1)


@pytest.fixture(scope="module")
def gudct():
    """Geometry invariant transforms of the NP1 and NP2 single-shank geometries, float64."""
    pytest.importorskip("torch")
    pytest.importorskip("curvelets")
    return {
        v: ibl_curvelets.GeometryInvariantUDCT(
            neuropixel.trace_header(version=v), dtype=np.float64
        )
        for v in (1, 2)
    }


def test_geometry_invariant_round_trip(gudct):
    """NP1 is exactly reversible on the 20 um grid, NP2 up to its band above 25 cycles/mm."""
    for v, tol in ((1, 1e-12), (2, 0.05)):
        data = _analytic_field(neuropixel.trace_header(version=v))
        rec = gudct[v].backward(gudct[v].forward(data), data.shape[1])
        assert rec.shape == data.shape
        assert np.linalg.norm(rec - data) / np.linalg.norm(data) < tol


def test_geometry_invariance_np1_np2(gudct):
    """The common band coefficients of C are the same on NP1 and NP2 at the same depths."""
    ns = 64
    tables = {v: gudct[v].wedge_table(ns) for v in (1, 2)}
    np.testing.assert_array_equal(tables[1]["common_band"], tables[2]["common_band"])
    np.testing.assert_allclose(tables[1]["kz_cpmm"], tables[2]["kz_cpmm"], atol=0.5)
    coefs = {
        v: gudct[v].forward(_analytic_field(neuropixel.trace_header(version=v))).numpy()
        for v in (1, 2)
    }
    num = den = 0
    for (_, r1), (_, r2) in zip(tables[1].iterrows(), tables[2].iterrows()):
        if not r1["common_band"]:
            continue
        np.testing.assert_allclose(
            r1["depth_um"][: r2["depth_um"].size], r2["depth_um"]
        )
        iz = (r2["depth_um"] > 600) & (r2["depth_um"] < 2300)
        a, b = coefs[1][0, r1["index"][: iz.size][iz]], coefs[2][0, r2["index"][iz]]
        num, den = num + np.sum(np.abs(a - b) ** 2), den + np.sum(np.abs(b) ** 2)
    assert np.sqrt(num / den) < 0.1


def test_geometry_invariant_edge_padding():
    """Mirror padding prevents a field at the top of the probe from wrapping onto the bottom coefficients."""
    pytest.importorskip("torch")
    pytest.importorskip("curvelets")
    h = neuropixel.trace_header(version=1)
    data = _analytic_field(h, z0=3750.0)
    leaks = []
    for pad_um in (0, 320):
        g = ibl_curvelets.GeometryInvariantUDCT(h, pad_um=pad_um, dtype=np.float64)
        coefs = g.forward(data).numpy()
        bottom = np.zeros(coefs.shape[1], dtype=bool)
        for _, r in g.wedge_table(data.shape[1]).iterrows():
            on_probe = (r["depth_um"] >= g.z_grid[0]) & (r["depth_um"] < 600)
            bottom[r["index"][on_probe].ravel()] = True
        leaks.append(np.sum(np.abs(coefs[:, bottom]) ** 2) / np.sum(np.abs(coefs) ** 2))
        np.testing.assert_allclose(
            g.backward(g.forward(data), data.shape[1]),
            data,
            atol=1e-10 * np.abs(data).max(),
        )
    # 18% of the energy wraps onto the bottom 600 um of the probe without padding, 0.2% with 320 um
    assert leaks[0] > 0.05 and leaks[1] < 0.01


def test_geometry_invariant_masks_and_validation(gudct):
    """Masks have the size of the coefficients; unsupported geometries and shapes raise ValueError."""
    ns = 64
    ncoefs = gudct[1].forward(np.zeros((384, ns))).shape[1]
    common, inside = gudct[1].common_band(ns), gudct[1].inside_probe(ns)
    assert common.shape == inside.shape == (ncoefs,)
    assert 0 < common.sum() < ncoefs and 0 < inside.sum() < ncoefs
    with pytest.raises(ValueError, match="2 sites"):
        ibl_curvelets.GeometryInvariantUDCT(neuropixel.trace_header(version="NPultra"))
    with pytest.raises(ValueError, match="multi-shank"):
        ibl_curvelets.GeometryInvariantUDCT(
            neuropixel.dense_layout(version=2.4, nshank=4)
        )
    with pytest.raises(ValueError, match="shape"):
        gudct[1].forward(np.zeros((383, ns)))

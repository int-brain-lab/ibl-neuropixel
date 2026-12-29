from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
import scipy

import ibldsp.utils as utils
import ibldsp.waveforms as waveforms
import ibldsp.waveform_extraction as waveform_extraction
from neurowaveforms.model import generate_waveform
from neuropixel import trace_header
from ibldsp.fourier import fshift

TEST_PATH = Path(__file__).parents[1].joinpath("fixtures")


def _dummy_spike(ns):
    ns = 100
    w = np.zeros(ns)
    w[0] = 1
    w = np.fft.fftshift(w)
    sos = scipy.signal.butter(3, 0.2, "low", output="sos")
    w = scipy.signal.sosfiltfilt(sos, w)
    return w


def make_array_peak_through_tip():
    arr = np.array(
        [
            [
                [1, 1, np.nan],
                [2, 2, np.nan],
                [3, 5, np.nan],
                [4, 4, np.nan],
                [4, -5, np.nan],
                [4, -6, np.nan],
                [4, 5, np.nan],
            ],
            [
                [-8, 7, 7],
                [-7, 7, 7],
                [7, 7, 7],
                [7, 7, 7],
                [4, 5, 4],
                [4, 5, 4],
                [4, 5, 4],
            ],
        ]
    )
    return arr


def make_array_peak_through_tip_v2():
    # Duplicating as above array throws error due to Nans when computing arr_pre
    arr = np.array(
        [
            [
                [1, 1, np.nan],
                [2, 2, np.nan],
                [3, 5, np.nan],
                [4, 4, np.nan],
                [4, -5, np.nan],
                [4, -6, np.nan],
                [4, 5, np.nan],
            ],
            [
                [1, 1, 0],
                [2, 2, 0],
                [3, 5, 0],
                [4, 4, 0],
                [4, -5, 0],
                [4, -8, 1],
                [4, 5, 0],
            ],
        ]
    )
    return arr


def test_peak_through_tip_2d():
    arr = make_array_peak_through_tip()
    df = waveforms.compute_spike_features(arr[0, :, :])
    np.testing.assert_equal(df.shape[0], 1)


def test_peak_through_tip_3d():
    arr = make_array_peak_through_tip_v2()
    df = waveforms.compute_spike_features(arr)
    arr_out = waveforms.get_array_peak(arr, df)

    np.testing.assert_equal(
        arr_out, np.array([[1, 2, 5, 4, -5, -6, 5], [1, 2, 5, 4, -5, -8, 5]])
    )

    np.testing.assert_equal(df.peak_trace_idx, np.array([1, 1]))
    # The 5-sample cosine taper shifts the detected peak on this short (7-sample) fixture
    np.testing.assert_equal(df.peak_time_idx, np.array([4, 4]))


def test_halfpeak_slopes():
    # Load fixtures
    folder_save = TEST_PATH.joinpath("waveform_sample")
    arr_in = np.load(folder_save.joinpath("test_arr_in.npy"))
    test_arr_peak = np.load(folder_save.joinpath("test_arr_peak.npy"))
    test_df = pd.read_csv(folder_save.joinpath("test_df.csv"))
    test_df = test_df.drop("Unnamed: 0", axis=1)  # Dropping the "Unnamed: 0" column
    df = waveforms.compute_spike_features(arr_in, fs=30000, recovery_duration_ms=0.16)
    # Array peak testing
    arr_peak = waveforms.get_array_peak(arr_in, df)
    np.testing.assert_equal(arr_peak, test_arr_peak)
    # Df testing
    pd.testing.assert_frame_equal(df.astype(float), test_df.astype(float))


def test_recovery_point_trough_at_boundary():
    """Regression: IndexError when trough_time_idx + idx_from_trough == ns (off-by-one in clipping)."""
    ns = 128
    idx_from_trough = 5  # default for fs=30000, recovery_duration_ms=0.16
    n_units = 3
    arr_peak = np.ones((n_units, ns), dtype=np.float32)
    df = pd.DataFrame(
        {
            "trough_time_idx": [ns - idx_from_trough]
            * n_units,  # idx_all == ns → out-of-bounds before fix
            "invert_sign_peak": [1] * n_units,
        }
    )
    result = waveforms.recovery_point(arr_peak, df, idx_from_trough=idx_from_trough)
    assert (result["recovery_time_idx"].to_numpy() < ns).all()


def test_compute_spike_features_peak_at_edge():
    """Regression: ValueError('All-NaN slice encountered') when peak falls at time index 0."""
    rng = np.random.default_rng(0)
    n_wav, n_time, n_trace = 3, 82, 10
    arr = rng.standard_normal((n_wav, n_time, n_trace)) * 0.1
    arr[0, 0, 5] = -100.0  # dominant peak on sample 0 → arr_pre all-NaN before fix
    df = waveforms.compute_spike_features(arr)
    assert df.shape[0] == n_wav


def test_dist_chanel_from_peak():
    # Distance test
    xyz_testd = np.stack(
        (
            np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]),
            np.array([[4, 0, 0], [2, 0, 0], [np.nan, np.nan, np.nan], [1, 0, 0]]),
        ),
        axis=2,
    )
    xyz_testd = np.swapaxes(xyz_testd, axis1=0, axis2=2)
    xyz_testd = np.swapaxes(xyz_testd, axis1=1, axis2=2)

    eu_dist = waveforms.dist_chanel_from_peak(xyz_testd, np.array([0, 1]))
    weights = np.zeros(eu_dist.shape)
    weights[0][1:3] = 1
    weights[1][2:4] = 1
    sp_spread = waveforms.spatial_spread_weighted(eu_dist, weights)

    np.testing.assert_almost_equal(eu_dist[0, :], np.array([0, 1, 1, np.sqrt(2)]))
    np.testing.assert_equal(eu_dist[1, :], np.array([2, 0, np.nan, 1]))
    np.testing.assert_equal(sp_spread, np.array([1, 0.5]))


def test_reshape_wav_one_channel():
    # Test reshape into 1 channel
    arr = make_array_peak_through_tip()
    arr_out = waveforms.reshape_wav_one_channel(arr)
    # Check against test
    arr_tested = np.array(
        [
            [[1.0], [2.0], [3.0], [4.0], [4.0], [4.0], [4.0]],
            [[1.0], [2.0], [5.0], [4.0], [-5.0], [-6.0], [5.0]],
            [[np.nan], [np.nan], [np.nan], [np.nan], [np.nan], [np.nan], [np.nan]],
            [[-8.0], [-7.0], [7.0], [7.0], [4.0], [4.0], [4.0]],
            [[7.0], [7.0], [7.0], [7.0], [5.0], [5.0], [5.0]],
            [[7.0], [7.0], [7.0], [7.0], [4.0], [4.0], [4.0]],
        ]
    )
    np.testing.assert_equal(arr_out, arr_tested)


def test_weights_all_channels():
    arr = make_array_peak_through_tip()
    weight = waveforms.weights_spk_ch(arr)
    weight_tested = np.array([[4.0, -6.0, 0.0], [-8.0, 7.0, 7.0]])

    np.testing.assert_equal(weight, weight_tested)


def test_compute_spatial_spread():
    """Regression test: compute_spatial_spread used to call
    dist_chanel_from_peak(channel_geometry, df) with the whole dataframe instead of
    df["peak_trace_idx"], and fed weights_spk_ch's *signed* peak values straight into
    spatial_spread_weighted's weighted mean, which could give a nonsensical (even
    negative) spread whenever the signed weights of a spike's channels nearly
    cancelled out -- weight_tested[0] below (4.0, -6.0, 0.0) is exactly such a case.
    """
    arr = make_array_peak_through_tip()
    df = waveforms.find_peak(arr)
    np.testing.assert_equal(df["peak_trace_idx"].to_numpy(), np.array([1, 0]))

    # simple linear channel layout, same for both spikes: channel i at (0, i, 0)
    xy_line = np.array([[0.0, i, 0.0] for i in range(arr.shape[2])])
    channel_geometry = np.tile(xy_line, (arr.shape[0], 1, 1))

    df = waveforms.compute_spatial_spread(arr, df, channel_geometry)

    # spike 0: peak on ch1, eu_dist=[1, 0, 1], |weights|=[4, 6, 0] -> (4+0+0)/10
    # spike 1: peak on ch0, eu_dist=[0, 1, 2], |weights|=[8, 7, 7] -> (0+7+14)/22
    np.testing.assert_almost_equal(df["spatial_spread"].to_numpy(), np.array([0.4, 21 / 22]))
    assert (df["spatial_spread"].to_numpy() >= 0).all()


def _make_spread_waves(version, y_cut=None, radius=150.0, decay_um=40.0):
    """One spike on the NP1 or NP2 layout, exponential decay around a mid-probe channel, on the
    channels within `radius`; those more than `y_cut` um below the peak channel are removed."""
    h = trace_header(version=version, nshank=1)
    xy = np.c_[h["x"], h["y"]]
    d = np.hypot(*(xy - xy[200]).T)
    keep = (d <= radius) & (xy[:, 1] - xy[200, 1] >= (-np.inf if y_cut is None else -y_cut))
    t = np.arange(121)
    wave = -np.exp(-(((t - 42) / 5.0) ** 2))[:, np.newaxis] * np.exp(-d[keep] / decay_um)
    return wave[np.newaxis], np.c_[xy[keep], np.zeros(keep.sum())][np.newaxis]


def _spread(arr, geometry, **kwargs):
    df = waveforms.find_peak(arr)
    return waveforms.compute_spatial_spread(arr, df, geometry, **kwargs)["spatial_spread"].to_numpy()


@pytest.mark.parametrize("version", [1, 2])
def test_spatial_spread_mirror_complete_neighbourhood(version):
    """Mirroring does nothing when the channels extend equally on both sides."""
    arr, geometry = _make_spread_waves(version)
    np.testing.assert_array_equal(_spread(arr, geometry, mirror=True), _spread(arr, geometry))


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("y_cut", [0, 45, 100])
def test_spatial_spread_mirror_shank_end(version, y_cut):
    """At a shank end, mirroring recovers the spread of the complete neighbourhood, at either end."""
    expected = _spread(*_make_spread_waves(version))
    arr, geometry = _make_spread_waves(version, y_cut=y_cut)
    assert _spread(arr, geometry)[0] < expected[0] - 0.5
    np.testing.assert_allclose(_spread(arr, geometry, mirror=True), expected)
    np.testing.assert_allclose(_spread(arr, geometry * [1, -1, 1], mirror=True), expected)


def test_spatial_spread_mirror_padding():
    """Channels padded with NaN coordinates and zero waveforms do not count, per spike."""
    full, cut = _make_spread_waves(1), _make_spread_waves(1, y_cut=45)
    n = full[0].shape[2]
    pad = n - cut[0].shape[2]
    arr = np.concatenate([full[0], np.pad(cut[0], ((0, 0), (0, 0), (0, pad)))])
    geometry = np.concatenate(
        [full[1], np.pad(cut[1], ((0, 0), (0, pad), (0, 0)), constant_values=np.nan)]
    )
    spread = _spread(arr, geometry, mirror=True)
    np.testing.assert_allclose(spread, _spread(*full)[0])


def _make_column_waves(version, x=30.0, slowness=0.0, drop=None, radius=200.0):
    """One spike of a source `x` um across and 25 um in front of the shank, on the NP1 or NP2 layout,
    delayed by `slowness` (s/m) along the shank; `drop`: index of a channel to remove."""
    h = trace_header(version=version, nshank=1)
    xy = np.c_[h["x"] - h["x"].min(), h["y"]]
    d = np.sqrt((xy[:, 0] - x) ** 2 + (xy[:, 1] - 2000) ** 2 + 25**2)
    keep = d <= radius
    if drop is not None:
        keep[np.flatnonzero(keep)[drop]] = False
    delay = slowness * (xy[keep, 1] - 2000) * 1e-6 * 30_000
    wave = -np.exp(-(((np.arange(121)[:, np.newaxis] - 60 - delay) / 5.0) ** 2)) / d[keep]
    return wave[np.newaxis], np.c_[xy[keep], np.zeros(keep.sum())][np.newaxis]


def test_single_column_same_spread_across_probes():
    """The single columns agree better than the layouts on the spread of the same spikes."""
    gap, gap_column = [], []
    for x in (0.0, 15.0, 30.0, 45.0):
        waves = [_make_column_waves(version, x=x) for version in (1, 2)]
        gap.append(np.diff([_spread(*w)[0] for w in waves])[0])
        gap_column.append(np.diff([_spread(*waveforms.single_column(*w))[0] for w in waves])[0])
    assert np.mean(np.abs(gap)) > 2
    assert np.mean(np.abs(gap_column)) < np.mean(np.abs(gap)) / 2


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("slowness", [-0.8, 0.8])
def test_single_column_slowness(version, slowness):
    """The projection keeps the propagation along the shank: same slowness as on the channels.
    The true value is not the reference, as the taper of compute_slowness biases both."""
    waves = _make_column_waves(version, slowness=slowness)
    expected, column = (
        waveforms.compute_slowness(arr, waveforms.find_peak(arr), geometry)["slowness_s_per_m"]
        for arr, geometry in (waves, waveforms.single_column(*waves))
    )
    assert np.sign(slowness) * expected[0] > 0.5
    np.testing.assert_allclose(column, expected, atol=0.02)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("drop", [None, 10])
def test_single_column_uniform(version, drop):
    """A uniform waveform is unchanged, on a regular grid, even with a channel missing."""
    arr, geometry = _make_column_waves(version, drop=drop)
    arr = np.tile(arr[:, :, :1], (1, 1, arr.shape[2]))
    arr_column, geometry_column = waveforms.single_column(arr, geometry)
    np.testing.assert_allclose(arr_column, np.tile(arr[:, :, :1], (1, 1, arr_column.shape[2])))
    np.testing.assert_allclose(np.diff(geometry_column[0, :, 1]), 20)
    np.testing.assert_allclose(geometry_column[0, :, 1] % 20, 0)
    np.testing.assert_array_equal(geometry_column[0, :, [0, 2]], 0)


def test_single_column_one_channel_per_row():
    """Shanks recorded on a single line of channels are supported."""
    arr, geometry = _make_column_waves(2)
    line = geometry[0, :, 0] == geometry[0, 0, 0]
    _, geometry_column = waveforms.single_column(arr[:, :, line], geometry[:, line])
    assert np.isfinite(geometry_column[0, :, 1]).sum() > 10


def test_single_column_padding():
    """Spikes are independent: NaN padding is ignored, a spike without two rows is left empty."""
    arr, geometry = _make_column_waves(1)
    expected, expected_geometry = waveforms.single_column(arr, geometry)
    pad = ((0, 0), (0, 0), (0, 3))
    arr = np.pad(arr, pad, constant_values=np.nan)
    geometry = np.pad(geometry, ((0, 0), (0, 3), (0, 0)), constant_values=np.nan)
    single = geometry.copy()
    single[:, 1:] = np.nan
    out, out_geometry = waveforms.single_column(np.r_[arr, arr], np.r_[geometry, single])
    np.testing.assert_allclose(out[0], expected[0])
    np.testing.assert_array_equal(out_geometry[0], expected_geometry[0])
    assert np.all(out[1] == 0) and np.all(np.isnan(out_geometry[1]))


def _make_synthetic_slowness_wave(slowness_true, fs=30_000.0, n_channels=5, dy_um=20.0):
    """Single-column, n_channels waveform, each channel a copy of a smooth template
    pulse sub-sample shifted (via fshift) by exactly `slowness_true * dy`, so
    compute_slowness's recovered value can be checked against a known answer."""
    ns = 91
    t0, sigma = 45.0, 4.0
    t = np.arange(ns)
    pulse = -np.exp(-(((t - t0) / sigma) ** 2))  # smooth negative bump

    peak_idx = n_channels // 2
    y_um = (np.arange(n_channels) - peak_idx) * dy_um
    arr = np.zeros((1, ns, n_channels))
    for c in range(n_channels):
        dy_m = y_um[c] * 1e-6
        shift_samples = slowness_true * dy_m * fs
        amplitude = np.exp(-abs(y_um[c]) / (dy_um * (n_channels + 2)))  # mild decay
        arr[0, :, c] = amplitude * fshift(pulse, shift_samples)

    channel_geometry = np.zeros((1, n_channels, 3))
    channel_geometry[0, :, 1] = y_um
    return arr, channel_geometry, peak_idx


def test_compute_slowness_recovers_known_value():
    for moving_window in (True, False):
        for slowness_true in (-0.4, 0.0, 0.3):
            arr, channel_geometry, peak_idx = _make_synthetic_slowness_wave(
                slowness_true
            )
            df = waveforms.find_peak(arr)
            assert df["peak_trace_idx"].iloc[0] == peak_idx

            df = waveforms.compute_slowness(
                arr, df, channel_geometry, moving_window=moving_window
            )
            # Sub-sample pick + a 5-channel fit (much less averaging than a real ~20-30
            # channel neighbourhood) leaves more estimation noise than the ~0.1-sample
            # RMSE measured on real data, hence the loose delta.
            np.testing.assert_allclose(
                df["slowness_s_per_m"].iloc[0], slowness_true, atol=0.1
            )


def test_compute_slowness_moving_window_reduces_bias():
    """At 6 s/m over 40 NP1 channels, the fixed window underestimates (~4.7 s/m), the
    moving window recovers it within 10%."""
    th = trace_header(version=1)
    ichan = np.arange(150, 190)
    wxy = np.c_[th["x"][ichan], th["y"][ichan], np.zeros(ichan.size)]
    for slowness_true in (-6.0, 6.0):
        # generate_waveform's `vertical_velocity_mps` is a slowness in s/m
        wav = generate_waveform(
            sxy=np.r_[wxy[20, :2], 0.0], wxy=wxy, vertical_velocity_mps=slowness_true
        )
        arr = np.zeros((1, 128, ichan.size))
        arr[0, 40:, :] = wav[:, : 128 - 40].T
        df = waveforms.find_peak(arr)
        s_moving, s_fixed = (
            waveforms.compute_slowness(
                arr, df.copy(), wxy[np.newaxis].copy(), moving_window=mw
            )["slowness_s_per_m"].iloc[0]
            for mw in (True, False)
        )
        np.testing.assert_allclose(s_moving, slowness_true, rtol=0.1)
        assert abs(s_fixed) < abs(s_moving) < abs(slowness_true) * 1.05


def test_compute_slowness_too_few_channels_is_nan():
    arr, channel_geometry, _ = _make_synthetic_slowness_wave(0.2, n_channels=5)
    df = waveforms.find_peak(arr)
    df = waveforms.compute_slowness(arr, df, channel_geometry, min_channels=6)
    assert np.isnan(df["slowness_s_per_m"].iloc[0])


def test_chained_xcorr_avoids_cycle_skip():
    """Regression for the artifact chained_xcorr_pick was written to fix: a waveform
    made of two lobes `shift` samples apart, with the dominant lobe switching smoothly
    across channels (no actual propagation delay -- true answer is 0 everywhere).
    Correlating far channels directly against a fixed reference (xcorr_pick) locks onto
    the wrong lobe past the halfway point -- a discontinuous `shift`-sample jump.
    Walking neighbour-to-neighbour (chained_xcorr_pick) never compares shapes that are
    too different to match unambiguously, so it stays correct throughout.
    """
    win = 91
    t = np.arange(win)
    shift = 15
    t0, sigma = 45.0, 4.0
    pulse_a = -np.exp(-(((t - t0) / sigma) ** 2))
    pulse_b = -np.exp(-(((t - (t0 + shift)) / sigma) ** 2))

    n_channels = 21
    frac_b = np.linspace(0, 1, n_channels)
    seg = np.stack([(1 - fb) * pulse_a + fb * pulse_b for fb in frac_b], axis=1)

    lag_direct, _ = waveforms.xcorr_pick(seg, 0)
    lag_chained, _ = waveforms.chained_xcorr_pick(seg, 0, np.arange(n_channels))

    assert np.max(np.abs(np.diff(lag_direct))) > shift / 2  # the cycle skip
    assert np.max(np.abs(np.diff(lag_chained))) < 1.0  # stays smooth
    np.testing.assert_allclose(lag_chained, 0.0, atol=0.1)  # and correct: no real delay


def test_generate_waveforms():
    wav = generate_waveform()
    assert wav.shape == (40, 121)


class TestWaveformExtractorArray(unittest.TestCase):
    # create sample array with 10 point wfs at different
    # channel locations
    trough_offset = 42
    ns = 1000
    nc = 384
    samples = np.arange(100, ns, 100)
    channels = np.arange(12, 384, 45)

    arr = np.zeros((ns, nc + 1), np.float32)
    for i in range(9):
        s, c = samples[i], channels[i]
        arr[s, c] = float(i + 1)
    arr[:, -1] = np.nan

    df = pd.DataFrame({"sample": samples, "peak_channel": channels})
    # generate channel neighbor matrix for NP1, default radius 200um
    geom_dict = trace_header(version=1)
    geom = np.c_[geom_dict["x"], geom_dict["y"]]
    channel_neighbors = utils.make_channel_index(geom, radius=200.0)
    # radius = 200um, 38 chans
    num_channels = 40
    arr = arr.T

    def test_extract_waveforms_array(self):
        wfs, _, _ = waveform_extraction.extract_wfs_array(
            self.arr, self.df, self.channel_neighbors
        )

        # first wf is a special case: it's at the top of the probe so the center
        # index is the actual channel index, and the rest of the wf has been padded
        # with NaNs
        assert wfs[0, self.channels[0], self.trough_offset] == 1.0
        assert np.all(
            np.isnan(wfs[0, self.num_channels // 2 + self.channels[0] + 1 :, :])
        )

        for i in range(1, 9):
            print(i)
            # center channel depends on odd/even of channel
            if self.channels[i] % 2 == 0:
                centered_channel_idx = 19
            else:
                centered_channel_idx = 20
            assert wfs[i, centered_channel_idx, self.trough_offset] == float(i + 1)

        # last wf is a special case analogous to the first wf, but at the bottom
        # of the probe
        if self.channels[-1] % 2 == 0:
            centered_channel_idx = 19
        else:
            centered_channel_idx = 20
        assert wfs[-1, centered_channel_idx, self.trough_offset] == 9.0

    def test_spike_window(self):
        # check that we have an error when the last spike window
        # extends past end of recording
        df = self.df.copy()
        df["sample"].iloc[-1] = 996
        with self.assertRaisesRegex(AssertionError, "extends"):
            _ = waveform_extraction.extract_wfs_array(
                self.arr, df, self.channel_neighbors
            )

    def test_nan_channel(self):
        # test that if user does not fill last column with NaNs
        # the user can set the flag and the result will be the same
        arr = self.arr.copy()[:, :-1]
        wfs = waveform_extraction.extract_wfs_array(
            self.arr, self.df, self.channel_neighbors
        )
        wfs_nan = waveform_extraction.extract_wfs_array(
            arr, self.df, self.channel_neighbors, add_nan_trace=True
        )
        np.testing.assert_equal(wfs, wfs_nan)

    def test_wave_shift_corrmax(self):
        sample_shifts = [4.43, -1.0]
        sig_lens = [100, 101]
        for sample_shift in sample_shifts:
            for sig_len in sig_lens:
                spike = _dummy_spike(sig_len)
                spike = -np.fft.irfft(
                    np.fft.rfft(np.real(spike)) * np.exp(1j * 45 / 180 * np.pi)
                )
                spike2 = fshift(spike, sample_shift)
                spike3, shift_computed = waveforms.wave_shift_corrmax(spike, spike2)

                np.testing.assert_equal(
                    sample_shift, np.around(shift_computed, decimals=2)
                )

    def test_wave_shift_phase(self):
        fs = 30000
        # Resynch in time spike2 onto spike
        sample_shift_original = 0.323
        spike = _dummy_spike(100)
        spike = -np.fft.irfft(
            np.fft.rfft(np.real(spike)) * np.exp(1j * 45 / 180 * np.pi)
        )
        spike = np.append(spike, np.zeros((1, 25)))
        spike2 = fshift(spike, sample_shift_original)
        # Resynch
        spike_resync, sample_shift_applied = waveforms.wave_shift_phase(
            spike, spike2, fs
        )
        np.testing.assert_equal(
            sample_shift_original, np.around(sample_shift_applied, decimals=3)
        )

    def test_wave_shift_waveform(self):
        sample_shift_original = 15.32
        # Create peak channel spike
        spike_peak = _dummy_spike(100)  # 100 time samples
        spike_peak = -np.fft.irfft(
            np.fft.rfft(np.real(spike_peak)) * np.exp(1j * 45 / 180 * np.pi)
        )
        # Create other channel spikes
        spike_oth = spike_peak * 0.3
        # Create shifted spike
        spike_peak2 = fshift(spike_peak, sample_shift_original)
        spike_oth2 = fshift(spike_oth, sample_shift_original)

        # Create matrix N=512 wavs: 511 spikes the same, 1 with shifted (one spike will have 2 channels)
        wav_normal = np.stack([spike_peak, spike_oth])  # size (trace, time) : (2, 100)
        wav_shifted = np.stack([spike_peak2, spike_oth2])

        n_wav = 511
        wav_rep = np.repeat(wav_normal[:, :, np.newaxis], n_wav, axis=2)
        wav_all = np.dstack(
            (wav_rep, wav_shifted)
        )  # size (trace, time, N spike) : (2, 100, 512)

        # Change axis to (N spike, trace, time) : (512, 2, 100)
        wav_cluster = np.swapaxes(wav_all, axis1=1, axis2=2)  # (2, 512, 100)
        wav_cluster = np.swapaxes(wav_cluster, axis1=1, axis2=0)
        # The last wav (-1) has the shift after all this swapping - checked visually by plotting below
        """
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 1)
        axs[0].imshow(-np.flipud(wav_cluster[0, :, :]), cmap="Grays")
        axs[1].imshow(-np.flipud(wav_cluster[-1, :, :]), cmap="Grays")
        """
        wav_out, shift_applied = waveforms.shift_waveform(wav_cluster)
        # Test last waveform shift applied is minus the original shift, and the rest 511 waveforms are 0
        np.testing.assert_equal(
            -sample_shift_original, np.around(shift_applied[-1], decimals=2)
        )
        np.testing.assert_equal(
            np.zeros(n_wav), np.abs(np.around(shift_applied[0:-1], decimals=2))
        )


class TestWaveformExtractorBin(unittest.TestCase):
    ns = 38502
    nc = 385
    n_clusters = 2
    ns_extract = 128
    max_wf = 25

    # 2 clusters
    spike_samples = np.repeat(
        np.arange(0, ns, 1600), 2
    )  # 50 spikes, but 2 of them are on 0 sample
    spike_channels = np.tile(np.array([100, 368]), 25)
    spike_clusters = np.tile(np.array([1, 2]), 25)

    def setUp(self):
        self.workdir = TEST_PATH
        self.tmpdir = Path(tempfile.gettempdir()) / "test_wfs"
        self.tmpdir.mkdir(exist_ok=True)
        self.bin_file = self.tmpdir.joinpath("wfs_test.bin")
        data = np.tile(np.arange(0, 385), (1, self.ns)).astype(np.float32)
        data.tofile(self.bin_file)

        h = trace_header()
        self.geom = np.c_[h["x"], h["y"]]
        self.chan_map = utils.make_channel_index(self.geom)

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _ground_truth_values(self):
        # here we have to hard-code 48 and 24 because the 2 first spikes are rejected since on sample 0
        nc_extract = self.chan_map.shape[1]
        gt_templates = (
            np.ones((self.n_clusters, nc_extract, self.ns_extract), np.float32) * np.nan
        )
        gt_waveforms = np.ones((48, nc_extract, self.ns_extract), np.float32) * np.nan

        c0_chans = self.chan_map[100].astype(np.float32)
        gt_templates[0, :, :] = np.tile(c0_chans, (self.ns_extract, 1)).T

        gt_waveforms[:24, :, :] = gt_templates[0]

        c1_chans = self.chan_map[368].astype(np.float32)
        c1_chans[c1_chans == 384] = np.nan
        gt_templates[1, :, :] = np.tile(c1_chans, (self.ns_extract, 1)).T
        gt_waveforms[24:, :, :] = gt_templates[1]

        return gt_templates, gt_waveforms

    def test_extract_waveforms_bin(self):
        output_files = waveform_extraction.extract_wfs_cbin(
            self.bin_file,
            self.tmpdir,
            self.spike_samples,
            self.spike_clusters,
            self.spike_channels,
            reader_kwargs={
                "ns": self.ns,
                "nc": self.nc,
                "nsync": 1,
                "dtype": "float32",
            },
            max_wf=self.max_wf,
            h=trace_header(),
            preprocess_steps=[],
        )
        assert len(output_files) == 4
        templates = np.load(self.tmpdir.joinpath("waveforms.templates.npy"))
        waveforms = np.load(self.tmpdir.joinpath("waveforms.traces.npy"))
        table = pd.read_parquet(self.tmpdir.joinpath("waveforms.table.pqt"))

        cluster_ids = table.cluster.unique()

        for i, u in enumerate(cluster_ids):
            inds = table[table.cluster == u].waveform_index.to_numpy()
            assert np.allclose(
                templates[i], np.nanmedian(waveforms[inds], axis=0), equal_nan=True
            )

        gt_templates, gt_waveforms = self._ground_truth_values()

        assert np.allclose(np.nan_to_num(gt_templates), np.nan_to_num(templates))
        assert np.allclose(np.nan_to_num(gt_waveforms), np.nan_to_num(waveforms))

        wfl = waveform_extraction.WaveformsLoader(self.tmpdir)

        wfs = wfl.load_waveforms(return_info=False)
        assert np.allclose(np.nan_to_num(waveforms), np.nan_to_num(wfs))

        labels = np.array([1, 2])
        indices = np.arange(10)

        # test the waveform loader
        wfs, info, channels = wfl.load_waveforms(labels=labels, indices=indices)

        # right waveforms
        assert np.allclose(
            np.nan_to_num(waveforms[:10, :]),
            np.nan_to_num(wfs[info["cluster"] == 1, :, :]),
        )
        assert np.allclose(
            np.nan_to_num(waveforms[25:35, :]),
            np.nan_to_num(wfs[info["cluster"] == 2, :, :]),
        )
        # right channels
        assert np.all(
            channels == self.chan_map[info.peak_channel.astype(int).to_numpy()]
        )


def test_wiggle():
    wav = generate_waveform()
    wav = wav / np.max(np.abs(wav)) * 120 * 1e-6
    fig, ax = plt.subplots(1, 2)
    waveforms.plot_wiggle(wav, scale=40 * 1e-6, ax=ax[0])
    waveforms.double_wiggle(wav, scale=40 * 1e-6, fs=30_000, ax=ax[1])
    plt.close("all")


def test_waveform_indices():
    wxy, inds = waveforms.get_waveforms_coordinates(
        trace_indices=np.array([22, 150, 370]), return_indices=True
    )
    np.testing.assert_array_equal(
        wxy.flatten()[::19],
        np.array(
            [
                59.0,
                140.0,
                59.0,
                320.0,
                11.0,
                1400.0,
                43.0,
                1580.0,
                27.0,
                3580.0,
                59.0,
                3760.0,
                np.nan,
            ]
        ),
    )


class TestWaveformShapeRemap(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "peak_time_idx": [42, 30],
                "trough_time_idx": [48, 40],
                "tip_time_idx": [37, 28],
                "recovery_time_idx": [53, 45],
                "peak_val": [-1.8e-4, -2e-4],
                "trough_val": [3.5e-5, 4e-5],
                "tip_val": [3e-5, 1e-5],
                "recovery_slope": [-0.04, -0.03],
            },
            index=[7, 9],
        )

    def test_shape_features_values(self):
        f = waveforms.waveform_shape_features(42, 48, 37, -1.8e-4, 3.5e-5)
        self.assertEqual(f["spike_width"], 6)
        self.assertEqual(f["predepolarisation_width"], 5)
        self.assertAlmostEqual(f["spike_amplitude"], 2.15e-4)
        self.assertAlmostEqual(f["peak_to_trough_ratio_log"], np.log(1.8e-4 / 3.5e-5))

    def test_remap_dataframe(self):
        out = waveforms.remap_waveform_shape_features(self.df, fs=30000)
        for c in waveforms.SHAPE_REMAP_DROPPED_COLUMNS:
            self.assertNotIn(c, out.columns)
        # untouched columns are kept, the input is not modified
        self.assertIn("recovery_slope", out.columns)
        self.assertIn("peak_val", self.df.columns)
        np.testing.assert_allclose(out["spike_width_secs"], [6 / 30000, 10 / 30000])
        np.testing.assert_allclose(
            out["predepolarisation_width_secs"], [5 / 30000, 2 / 30000]
        )
        self.assertTrue(out.index.equals(self.df.index))
        # same result as the legacy column set, i.e. the log ratio of compute_spike_features
        np.testing.assert_allclose(
            out["peak_to_trough_ratio_log"],
            waveforms.peak_to_trough_ratio(self.df.copy())["peak_to_trough_ratio_log"],
        )

import unittest
from pathlib import Path

import numpy as np
import scipy.fft
import scipy.signal

import spikeglx
from ibldsp.harmonise import (
    DC_HIGHPASS,
    NP1_AP_HIGHPASS,
    NP1_LF_LOWPASS,
    TARGET_AP,
    TARGET_LF,
    FirstOrder,
    ap_filters,
    harmonisation_response,
    harmonise,
    lf_filters,
)

FIXTURES = Path(__file__).parents[1].joinpath("fixtures")
FS_AP, FS_LF = 30_000.0, 2_500.0
NP1_AP = {"dc_highpass": DC_HIGHPASS, "ap_highpass": NP1_AP_HIGHPASS}
NP2_AP = {"dc_highpass": DC_HIGHPASS}


def white_noise(seed, shape):
    """Periodic white noise without a Nyquist component: a real spectrum can't hold a complex
    value there, which would break the exact comparisons."""
    spectrum = scipy.fft.rfft(np.random.default_rng(seed).normal(size=shape))
    spectrum[..., -1] = 0
    return scipy.fft.irfft(spectrum, n=shape[-1])


def periodic_hardware(s, fs, stages):
    """Apply analog stages exactly (circularly) to a periodic signal: the simulated probe."""
    f = scipy.fft.rfftfreq(s.shape[-1], 1 / fs)
    h = np.prod([st.response(f) for st in stages], axis=0) if stages else 1.0
    return scipy.fft.irfft(scipy.fft.rfft(s) * h, n=s.shape[-1])


def periodic_target(s, fs, stages):
    f = scipy.fft.rfftfreq(s.shape[-1], 1 / fs)
    return scipy.fft.irfft(
        scipy.fft.rfft(s) * np.prod([st.power(f) for st in stages], axis=0),
        n=s.shape[-1],
    )


class TestHarmonisationResponse(unittest.TestCase):
    f = np.r_[0, np.logspace(-2, 4, 200)]

    def test_mirror_and_double(self):
        # same corners: the mirror is conj(H), the missing stage is |H|^2
        g = harmonisation_response(self.f, NP1_AP, TARGET_AP)
        h = NP1_AP_HIGHPASS.response(self.f) * DC_HIGHPASS.response(self.f)
        np.testing.assert_allclose(g, np.conj(h), atol=1e-12)
        g = harmonisation_response(self.f, NP2_AP, TARGET_AP)
        np.testing.assert_allclose(
            g,
            NP1_AP_HIGHPASS.power(self.f) * np.conj(DC_HIGHPASS.response(self.f)),
            atol=1e-12,
        )

    def test_zero_phase_and_bounded(self):
        for present, target in [
            (NP1_AP, TARGET_AP),
            (NP2_AP, TARGET_AP),
            (lf_filters_np1(), TARGET_LF),
        ]:
            g = harmonisation_response(self.f, present, target)
            out = g * np.prod([s.response(self.f) for s in present.values()], axis=0)
            np.testing.assert_allclose(out.imag, 0, atol=1e-12)
            self.assertTrue(np.all(np.abs(g) <= 1 + 1e-12))
        # a corner that differs from the target (NP2 spec: 0.1-1 Hz) stays bounded
        g = harmonisation_response(
            self.f, {"dc_highpass": FirstOrder("highpass", 0.1)}, TARGET_AP
        )
        self.assertTrue(np.all(np.isfinite(g)) and np.abs(g).max() < 10)

    def test_errors(self):
        with self.assertRaises(ValueError):  # would need a deconvolution
            harmonisation_response(self.f, NP1_AP, {"dc_highpass": DC_HIGHPASS})
        with self.assertRaises(ValueError):
            harmonisation_response(
                self.f, {"dc_highpass": FirstOrder("lowpass", 1.0)}, TARGET_AP
            )
        with self.assertRaises(ValueError):
            FirstOrder("bandpass", 1.0)


def lf_filters_np1():
    return {"dc_highpass": DC_HIGHPASS, "lf_lowpass": NP1_LF_LOWPASS}


class TestHarmonise(unittest.TestCase):
    def test_periodic_exact(self):
        """NP1 mirrored, NP2 doubled and the target all agree to machine precision."""
        s = white_noise(0, (3, 2**16))
        expected = periodic_target(s, FS_AP, TARGET_AP.values())
        for present in (NP1_AP, NP2_AP):
            x = periodic_hardware(s, FS_AP, present.values())
            y = harmonise(x, FS_AP, present, TARGET_AP, n_pad=0)
            np.testing.assert_allclose(y, expected, atol=1e-10)
        # LF, and a NP2 sub-Hz corner that differs from the target
        expected = periodic_target(s, FS_LF, TARGET_LF.values())
        np2_lf = {"dc_highpass": FirstOrder("highpass", 0.2)}
        for present in (lf_filters_np1(), np2_lf):
            x = periodic_hardware(s, FS_LF, present.values())
            y = harmonise(x, FS_LF, present, TARGET_LF, n_pad=0)
            np.testing.assert_allclose(y, expected, atol=1e-10)

    def test_per_channel_chains(self):
        s = white_noise(1, (4, 2**14))
        chains = [NP1_AP, NP2_AP, NP1_AP, NP2_AP]
        x = np.stack(
            [periodic_hardware(s[i], FS_AP, c.values()) for i, c in enumerate(chains)]
        )
        y = harmonise(x, FS_AP, chains, TARGET_AP, n_pad=0)
        np.testing.assert_allclose(
            y, periodic_target(s, FS_AP, TARGET_AP.values()), atol=1e-10
        )

    def test_causal_hardware_spike(self):
        """Causal IIR filtering at 8x oversampling stands in for the analog front end: a spike
        through NP1 and through NP2 comes out with the same symmetric-phase shape."""
        up, ns = 8, 3 * 30_000
        t = np.arange(ns * up) / (FS_AP * up)
        rng = np.random.default_rng(2)
        s = rng.normal(scale=10e-6, size=t.size)
        for t0 in (0.8, 1.5, 2.2):  # biphasic spikes, ~1 ms
            s += -100e-6 * np.exp(-(((t - t0) / 150e-6) ** 2)) + 40e-6 * np.exp(
                -(((t - t0 - 400e-6) / 300e-6) ** 2)
            )

        def probe(stages):
            x = s.copy()
            for st in stages:
                x = scipy.signal.sosfilt(
                    scipy.signal.butter(
                        1, st.fc, st.btype, fs=FS_AP * up, output="sos"
                    ),
                    x,
                )
            return scipy.signal.decimate(
                x, up, ftype="fir", zero_phase=True
            )  # same on both probes

        np1, np2 = probe(NP1_AP.values()), probe(NP2_AP.values())
        y1 = harmonise(np1[np.newaxis], FS_AP, NP1_AP, TARGET_AP)[0]
        y2 = harmonise(np2[np.newaxis], FS_AP, NP2_AP, TARGET_AP)[0]
        inner = slice(
            int(0.5 * FS_AP), int(2.5 * FS_AP)
        )  # margins cropped, as for real reads
        rel = np.abs(y1[inner] - y2[inner]).max() / np.abs(y2[inner]).max()
        self.assertLess(rel, 0.01)
        # without harmonisation the raw NP1 and NP2 shapes differ by far more
        np1_hp = scipy.signal.sosfiltfilt(
            scipy.signal.butter(3, 300, "highpass", fs=FS_AP, output="sos"), np1
        )
        np2_hp = scipy.signal.sosfiltfilt(
            scipy.signal.butter(3, 300, "highpass", fs=FS_AP, output="sos"), np2
        )
        rel_raw = (
            np.abs(np1_hp[inner] - np2_hp[inner]).max() / np.abs(np2_hp[inner]).max()
        )
        self.assertGreater(rel_raw, 5 * rel)


class TestFiltersFromMeta(unittest.TestCase):
    def test_fixtures(self):
        for name, ap_on, lf in [
            ("sample3B_g0_t0.imec1.ap.meta", True, TARGET_LF),  # imro apFilt = 1
            (
                "sample3A_g0_t0.imec.ap.meta",
                True,
                TARGET_LF,
            ),  # no apFilt field: assumed on
            ("sampleNHPlong_prototype.ap.meta", None, TARGET_LF),
            ("sampleNP2.1_g0_t0.imec.ap.meta", False, {"dc_highpass": DC_HIGHPASS}),
            (
                "sampleNP2.4_4shanks_g0_t0.imec.ap.meta",
                False,
                {"dc_highpass": DC_HIGHPASS},
            ),
            ("sampleNP2QB.imec.ap.meta", False, {"dc_highpass": DC_HIGHPASS}),
        ]:
            with self.subTest(name):
                md = spikeglx.read_meta_data(FIXTURES.joinpath(name))
                chains = ap_filters(md)
                n = spikeglx._get_nchannels_from_meta(md) - len(
                    spikeglx._get_sync_trace_indices_from_meta(md)
                )
                self.assertEqual(len(chains), n)
                if ap_on is not None:
                    self.assertTrue(
                        all(c == (NP1_AP if ap_on else NP2_AP) for c in chains)
                    )
                self.assertEqual(lf_filters(md), lf)

    def test_per_channel_flag(self):
        md = spikeglx.read_meta_data(FIXTURES.joinpath("sample3B_g0_t0.imec1.ap.meta"))
        header, *entries = md["imroTbl"].split(")(")
        entries[1] = entries[1][:-1] + "0"  # AP high-pass off on channel 1
        md["imroTbl"] = ")(".join([header, *entries])
        chains = ap_filters(md)
        self.assertEqual(chains[1], NP2_AP)
        self.assertEqual(chains[0], NP1_AP)

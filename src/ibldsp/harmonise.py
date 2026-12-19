"""Remove the phase of the Neuropixels analog filters and give every probe the same response.

The probe front-ends hold first-order analog (RC) filters that differ between hardware: NP1
high-passes AP at ~300 Hz and low-passes LF at ~500 Hz, while NP2 records the full band with
only a sub-Hz high-pass. Causal filters shift the phase, which distorts waveform shapes
differently on each probe type.

For every filter stage of a target chain, :func:`harmonise` makes the recording's response
:math:`|H_t|^2`, which is zero-phase:

- a stage the probe has (response :math:`H_p`) is multiplied by :math:`|H_t|^2 / H_p`. When the
  probe corner equals the target one this is :math:`\\overline{H_t}`, the filter run backwards in
  time (the mirror filter);
- a stage the probe lacks is multiplied by :math:`|H_t|^2`, the filter run forwards and backwards.

The data is filtered in the frequency domain with the exact analog responses, so no bilinear
approximation is involved. For first-order stages :math:`|H_t|^2 / H_p` is bounded at every
frequency, so nothing is deconvolved. A probe stage absent from the target can't be removed
without deconvolution and raises.

The ~10 kHz low-pass of NP1 AP and of NP2 (in both specifications) is not modelled: its delay is ~16 us,
half a sample at 30 kHz, and its digital model is unreliable that close to Nyquist.

The corners below are the nominal values of the specifications; the actual corners should be
measured on recordings before use (NP2 specifies its sub-Hz high-pass anywhere in 0.1-1 Hz).
See docs/neuropixels_filters.md.

Examples
--------
>>> filters = ap_filters(sr.meta)  # NP1: dc + ap high-pass (per channel), NP2: dc high-pass
>>> x = harmonise(raw_ap_volts, fs=30_000, present=filters, target=TARGET_AP)
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.fft

import spikeglx


@dataclass(frozen=True)
class FirstOrder:
    """First-order analog (single-pole RC) filter stage.

    Parameters
    ----------
    btype : str
        ``"highpass"`` or ``"lowpass"``.
    fc : float
        Corner (-3 dB) frequency in Hz.
    """

    btype: str
    fc: float

    def __post_init__(self):
        if self.btype not in ("highpass", "lowpass"):
            raise ValueError(
                f"btype must be 'highpass' or 'lowpass', got {self.btype!r}"
            )
        if not self.fc > 0:
            raise ValueError(f"fc must be positive, got {self.fc}")

    def response(self, f: np.ndarray) -> np.ndarray:
        """Complex analog frequency response :math:`H(j 2 \\pi f)`.

        Parameters
        ----------
        f : np.ndarray
            Frequencies in Hz.

        Returns
        -------
        np.ndarray
            Complex response, same shape as ``f``.
        """
        jf = 1j * np.asarray(f, dtype=float)
        return (
            jf / (self.fc + jf)
            if self.btype == "highpass"
            else self.fc / (self.fc + jf)
        )

    def power(self, f: np.ndarray) -> np.ndarray:
        """Squared magnitude :math:`|H|^2`, the response of the filter run forwards and backwards."""
        f2 = np.asarray(f, dtype=float) ** 2
        return (
            f2 / (self.fc**2 + f2)
            if self.btype == "highpass"
            else self.fc**2 / (self.fc**2 + f2)
        )


# Stage names are the keys that pair a probe's stages with the target's.
# Nominal corners, to be replaced by measured ones (2026-10 "Neuropixels NP1 NP2 Filters").
DC_HIGHPASS = FirstOrder("highpass", 0.5)  # NP1 and NP2 (NP2 spec: 0.1-1 Hz)
NP1_AP_HIGHPASS = FirstOrder(
    "highpass", 300.0
)  # NP1 AP, switchable per channel (imroTbl apFilt)
NP1_LF_LOWPASS = FirstOrder("lowpass", 500.0)  # NP1 LF
# Targets are the NP1 chains: the models are trained on NP1, and every NP1 stage then only
# needs its mirror.
TARGET_AP = {"dc_highpass": DC_HIGHPASS, "ap_highpass": NP1_AP_HIGHPASS}
TARGET_LF = {"dc_highpass": DC_HIGHPASS, "lf_lowpass": NP1_LF_LOWPASS}


def harmonisation_response(
    f: np.ndarray, present: Mapping[str, FirstOrder], target: Mapping[str, FirstOrder]
) -> np.ndarray:
    """Frequency response that turns a ``present`` filter chain into the zero-phase target.

    Parameters
    ----------
    f : np.ndarray
        Frequencies in Hz.
    present : Mapping[str, FirstOrder]
        Filter stages of the recording, by stage name.
    target : Mapping[str, FirstOrder]
        Target stages, by stage name; the output response is the product of their ``power``.

    Returns
    -------
    np.ndarray
        Complex response to multiply the spectrum of the recording by.

    Raises
    ------
    ValueError
        If ``present`` has a stage that ``target`` lacks: removing it would need a deconvolution.
    """
    if missing := set(present) - set(target):
        raise ValueError(
            f"stages {sorted(missing)} of the recording are not in the target"
        )
    f = np.asarray(f, dtype=float)
    g = np.ones(f.shape, dtype=complex)
    for name, stage in target.items():
        if name not in present:
            g *= stage.power(f)
            continue
        p = present[name]
        if p.btype != stage.btype:
            raise ValueError(
                f"stage {name!r}: recording is {p.btype}, target is {stage.btype}"
            )
        # |H_t|^2 / H_p in closed form, finite at f = 0 for the high-pass
        if stage.btype == "highpass":  # 1 / H_p = 1 - j fc_p / f
            g *= (f**2 - 1j * f * p.fc) / (stage.fc**2 + f**2)
        else:  # 1 / H_p = 1 + j f / fc_p
            g *= stage.fc**2 * (1 + 1j * f / p.fc) / (stage.fc**2 + f**2)
    return g


def _pad_samples(fs: float, stages: Sequence[FirstOrder], n_tau: float = 5.0) -> int:
    """Samples of ``n_tau`` time constants of the slowest stage."""
    tau = max((1 / (2 * np.pi * s.fc) for s in stages), default=0.0)
    return int(np.ceil(n_tau * tau * fs))


def harmonise(
    x: np.ndarray,
    fs: float,
    present: Mapping[str, FirstOrder] | Sequence[Mapping[str, FirstOrder]],
    target: Mapping[str, FirstOrder],
    n_pad: int | None = None,
) -> np.ndarray:
    """Give a recording the zero-phase response of ``target``, whatever its analog filters.

    Parameters
    ----------
    x : np.ndarray
        Data, shape ``(n_channels, n_samples)``, in volts. Must be raw: before any filtering,
        destriping or re-referencing is fine since these filters are linear, time-invariant and
        identical across channels, but run it first to keep the edges clean.
    fs : float
        Sampling frequency in Hz.
    present : Mapping[str, FirstOrder] or sequence of them
        Filter stages of the recording. A sequence gives one mapping per channel (e.g. the NP1
        AP high-pass is switchable per channel), see :func:`ap_filters`.
    target : Mapping[str, FirstOrder]
        Target stages, e.g. :data:`TARGET_AP` or :data:`TARGET_LF`.
    n_pad : int, optional
        Samples of reflected data added at each end before filtering and removed after. Defaults
        to 5 time constants of the slowest stage, 1.6 s for a 0.5 Hz high-pass. The mirror
        filter runs backwards in time, so the last samples are only exact with real data after
        them: read a margin around the window of interest and crop it after this call.

    Returns
    -------
    np.ndarray
        Harmonised data, same shape as ``x``, float64.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if isinstance(present, Mapping):
        present = [present] * x.shape[0]
    if len(present) != x.shape[0]:
        raise ValueError(f"{len(present)} filter chains for {x.shape[0]} channels")
    if n_pad is None:
        n_pad = _pad_samples(fs, list(target.values()))
    n_pad = min(n_pad, x.shape[1] - 1)  # np.pad reflect limit
    xp = np.pad(x, ((0, 0), (n_pad, n_pad)), mode="reflect")
    ns = scipy.fft.next_fast_len(xp.shape[1], real=True)
    f = scipy.fft.rfftfreq(ns, 1 / fs)
    spectrum = scipy.fft.rfft(xp, n=ns, axis=-1)
    # channels sharing a filter chain share one response
    chains = {}
    for i, p in enumerate(present):
        chains.setdefault(tuple(sorted(p.items())), []).append(i)
    for chain, channels in chains.items():
        spectrum[channels] *= harmonisation_response(f, dict(chain), target)
    return scipy.fft.irfft(spectrum, n=ns, axis=-1)[:, n_pad : n_pad + x.shape[1]]


def np1_ap_filter_flags(md: Mapping) -> np.ndarray | None:
    """Per channel state of the NP1 AP high-pass, from the ``imroTbl`` of a meta file.

    Parameters
    ----------
    md : Mapping
        Meta data from :func:`spikeglx.read_meta_data`.

    Returns
    -------
    np.ndarray or None
        Boolean per imro channel entry, True where the AP high-pass is on. None when the table
        has no filter field (3A layout: ``chan bank refid apGain lfGain``).
    """
    entries = spikeglx._iter_imro_channel_entries(md["imroTbl"])
    if len(entries[0]) < 6:
        return None
    return np.array([int(e[5]) == 1 for e in entries])


def ap_filters(md: Mapping, ap_highpass_3a: bool = True) -> list[dict[str, FirstOrder]]:
    """Analog filter stages of each AP channel of a recording, from its meta data.

    Parameters
    ----------
    md : Mapping
        Meta data of the AP file, from :func:`spikeglx.read_meta_data`.
    ap_highpass_3a : bool
        AP high-pass state assumed for 3A tables, which don't record it.

    Returns
    -------
    list[dict[str, FirstOrder]]
        One chain per data channel (sync excluded), in file order.
    """
    n = spikeglx._get_nchannels_from_meta(md) - len(
        spikeglx._get_sync_trace_indices_from_meta(md)
    )
    major = spikeglx._get_neuropixel_major_version_from_meta(md)
    if major not in (1, "NHPlong"):  # NP2 family: full band, sub-Hz high-pass only
        return [{"dc_highpass": DC_HIGHPASS}] * n
    flags = np1_ap_filter_flags(md)
    flags = np.full(n, ap_highpass_3a) if flags is None else flags[:n]
    return [
        {"dc_highpass": DC_HIGHPASS, "ap_highpass": NP1_AP_HIGHPASS}
        if on
        else {"dc_highpass": DC_HIGHPASS}
        for on in flags
    ]


def lf_filters(md: Mapping) -> dict[str, FirstOrder]:
    """Analog filter stages of the LF band of a recording, from its meta data.

    NP2-family LF is derived from the AP band by a zero-phase digital low-pass
    (``neuropixel.NP2Converter``), so it only holds the sub-Hz analog high-pass.

    Parameters
    ----------
    md : Mapping
        Meta data of the LF file (NP1) or of the AP file (NP2-family derived LF).

    Returns
    -------
    dict[str, FirstOrder]
        Filter stages, the same for every channel.
    """
    major = spikeglx._get_neuropixel_major_version_from_meta(md)
    if major in (1, "NHPlong"):
        return {"dc_highpass": DC_HIGHPASS, "lf_lowpass": NP1_LF_LOWPASS}
    return {"dc_highpass": DC_HIGHPASS}

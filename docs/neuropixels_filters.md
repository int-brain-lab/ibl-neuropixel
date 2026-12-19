# Neuropixels NP1 / NP2 analog filters and zero-phase harmonisation

Notes from the IBL deck "2026-10 Neuropixels NP1 NP2 Filters" and the implementation in
`ibldsp.harmonise`.

## Specifications

From the manufacturer's specification sheets.

| | NP1 (3A, 3B, NHP long) | NP2 (2.1, 2.4, quad base) |
|---|---|---|
| Channels | 384, dual band (AP + LF) | 384, full band |
| Bandwidth | AP 0.3 - 10 kHz, LF 0.5 - 500 Hz | 0.5 Hz - 10 kHz |
| Sampling frequency | AP 30 kHz, LF 2.5 kHz | 30 kHz (LF derived offline) |
| Gain | 50 - 3000 (8 values) | 100 |
| Input voltage range | ±5 mVpp | 10 mVpp |
| ADC resolution | 10 bits | 12 bits |
| Input-referred noise | AP 5.9 µVrms, LF 9.2 µVrms | AP ~6.8 µVrms, LF ~5 µVrms |
| Crosstalk (1 kHz) | ≤ 0.13 % | 0.35 % single shank, 1.51 % multi-shank |
| Data rate | 163.8 Mb/s | 144 Mb/s |

## Analog filter chains

Every stage is a first-order (single-pole RC) filter, hence causal, with a phase shift that
reaches 45° at the corner and tends to 90° far on the stop-band side of it.

| Band | Stages |
|---|---|
| NP1 AP, high-pass on (default, `imroTbl` apFilt = 1) | HP < 0.5 Hz, HP ~300 Hz, LP ~10 kHz |
| NP1 AP, high-pass off (apFilt = 0) | HP < 0.5 Hz, LP ~10 kHz |
| NP1 LF | HP < 0.5 Hz, LP ~500 Hz |
| NP2 full band | HP 0.5 Hz design value (0.1 - 1 Hz allowed), LP ~10 kHz |

- The NP1 AP high-pass is switchable per channel: it is the last field of each `imroTbl` entry
  (`chan bank refid apGain lfGain apFilt`). 3A tables have no such field.
- NP2 has no LF band: `neuropixel.NP2Converter` derives it from the full band with a 4th-order
  Butterworth low-pass at 1 kHz applied forwards and backwards (zero phase), then keeps one
  sample in 12 (2.5 kHz). This digital filter has no phase, but its magnitude differs from the
  NP1 analog LF low-pass.

## NP1 AP / LF timing

The NP1 LF band lags the AP band by ~1 ms, with an additional phase shift of about -90°. A linear
fit of the phase of the AP - LF cross-spectrum over 300 - 1200 Hz gives a delay of -572 µs and an
intercept of 4.95 rad. The ephys-atlas feature extraction reads LF 3 samples (1.2 ms) late to
compensate (`ephysatlas.feature_calculators.spikeglx_like.LF_LATENCY_SAMPLES`). With the LF
low-pass phase removed (below), what remains should be a pure delay, to be measured.

## Measuring the corner frequencies

The phase of the cross-spectrum of two recordings of the same signal is the difference of the
phases of their filters. For two first-order high-passes this difference peaks between the two
corners, and fitting it recovers both: on a synthetic example with corners at 0.5 and 0.876 Hz,
the fit gives 0.500 and 0.875 Hz (max residual 0.011°). The same approach applies to the AP and LF
corners on the benchmark recordings. The corners used by `ibldsp.harmonise` are the nominal
values of the specifications until then.

## Zero-phase harmonisation (`ibldsp.harmonise`)

Goal: remove every causal filter from the data and give NP1 and NP2 the same response, so that
waveform shapes are comparable across hardware.

For a first-order stage with response $H$:

- running $H$ backwards in time (the mirror filter) on a recording that went through it forwards
  gives $H \cdot \overline{H} = |H|^2$, zero phase;
- running $H$ forwards and backwards on a recording that lacks it also gives $|H|^2$.

Both probes then end with the same zero-phase magnitude $|H|^2$, and nothing is deconvolved, so
noise is not amplified. The target chain is the NP1 one, the hardware the models are trained on.

| Stage | NP1 | NP2 | Action |
|---|---|---|---|
| AP high-pass, ~300 Hz | yes | no | mirror on NP1, forward-backward on NP2 |
| LF low-pass, ~500 Hz | yes | no (LF derived) | mirror on NP1, forward-backward on NP2 derived LF |
| High-pass, 0.5 Hz (NP2: 0.1 - 1 Hz) | yes | yes | mirror on both, with each probe's own corner |
| Low-pass, ~10 kHz | yes | yes | not modelled: ~16 µs delay, half a sample at 30 kHz |

Implementation notes:

- Filtering is done in the frequency domain with the exact analog responses. A stage the probe
  has is multiplied by $|H_t|^2 / H_p$, which is $\overline{H_t}$ when the probe corner $H_p$ equals
  the target corner $H_t$. This also handles a probe corner that differs from the target (NP2's
  0.1 - 1 Hz high-pass) and stays bounded for first-order stages.
- A probe stage absent from the target raises instead of being deconvolved.
- `ap_filters(meta)` and `lf_filters(meta)` read the stages of a recording from its meta data,
  including the per-channel NP1 AP high-pass flag; 3A tables are assumed to have it on.
- The mirror filter runs backwards in time and the 0.5 Hz stage has a 0.32 s time constant:
  read ~1.6 s of margin on each side of the window of interest and crop it after harmonising.
  Harmonise the raw data before destriping. The stages are linear, time-invariant and identical
  across channels, so the order is not critical, but this keeps the edges clean.

```python
from ibldsp.harmonise import harmonise, ap_filters, TARGET_AP

x = harmonise(raw_ap_volts, fs=sr.fs, present=ap_filters(sr.meta), target=TARGET_AP)
```

### Effect on a spike waveform

One synthetic biphasic spike, passed through a simulated NP1 front end (causal 300 Hz high-pass)
and a simulated NP2 front end (none), then through the 300 Hz zero-phase high-pass of
`ibldsp.voltage.destripe`:

| | Trough | Peak / trough | Trough to peak |
|---|---|---|---|
| NP1, current pipeline | -74.7 µV | 0.68 | 0.33 ms |
| NP2, current pipeline | -88.1 µV | 0.47 | 0.40 ms |
| NP1 and NP2, harmonised | -80.2 µV | 0.47 | 0.37 ms |

Without harmonisation the same spike looks different depending on the hardware. Within one
hardware the bias is shared by every probe. The numbers depend on the spike shape and on the
actual corner frequency: these use the 300 Hz nominal value.

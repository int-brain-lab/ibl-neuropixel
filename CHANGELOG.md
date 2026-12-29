# Changelog

## [Unreleased]

### added
- `ibldsp.waveforms.compute_spatial_spread`: opt-in `mirror=True` mirrors the missing side of the neighbourhood at the ends of a shank, where the spread is otherwise underestimated
- `ibldsp.waveforms.single_column`: projects multi-channel waveforms onto one 20 um column common to NP1 and NP2, so that multi-channel features (spatial spread, slowness) compare across probes

## [1.16.0] - 2026-12-26

### added
- `ibldsp.harmonise`: zero-phase harmonisation of the NP1 / NP2 analog filters, giving every probe the same response; `ap_filters` / `lf_filters` read the filter chains from the meta-data, see `docs/neuropixels_filters.md`
- `ibldsp.plots.show_channels_labels`: optional `destriped` data, shown next to the raw data

### fixed
- NHP long (NP1030) geometry follows the SpikeGLX ProbeTable: 87 um column pitch, 20 um row pitch, mirrored on the 125 um shank

## [1.15.1] - 2026-11-13

### added
- `ibldsp.sync.spikeglx_sync_qc`: checks from the meta-data and the imec sync edges whether probe and nidq edges can be paired one to one (sync present, same `fileTimeSecs`, same edge count, regular intervals, complete at both file ends) and logs a warning per failing criterion

### fixed
- `ibldsp.waveforms.compute_slowness`: opt-in `moving_window=True` makes the Hanning window follow the arrival, removing the bias towards zero slowness of the default fixed window
- `ibldsp.cadzow.cadzow_denoiser`: raises `ValueError` when every channel is in `bad_channels`, instead of hanging in the grid fill

## [1.15.0] - 2026-11-01

### added
- `ibldsp.waveforms.waveform_shape_features` and `remap_waveform_shape_features`: reparametrise the peak / trough / tip points into `spike_width_secs`, `predepolarisation_width_secs`, `spike_amplitude` and `peak_to_trough_ratio_log`, dropping the raw columns they supersede

### removed
- `ibldsp.utils.sync_timestamps`, deprecated alias of `ibldsp.sync.sync_timestamps`

## [1.14.0] - 2026-10-10

### fixed
- `ibldsp.cadzow.cadzow_denoiser`: opt-in `fill_grid` and `shrinkage` (Gavish-Donoho) remove the CSD seams at the window boundaries; `cadzow_denoiser_np1` / `cadzow_denoiser_np2` use them as LFP defaults
- `ibldsp.cadzow.cadzow_denoiser`: opt-in `bad_channels` estimates bad channels from the Cadzow fit instead of interpolating them, `cadzow_kwargs["bad_channels_as_missing"]` in `resample_denoise_lfp_cbin`

## [1.13.0] - 2026-09-18

### added
- `ibldsp.waveforms.compute_slowness`: signed slowness (inverse apparent velocity, s/m) of a multi-channel waveform along the probe axis, from a weighted 3D (`dx`, `dy`) linear fit of per-channel pick time vs distance from the peak channel, keeping only the axial (`dy`) term. Reports slowness rather than velocity since velocity blows up whenever the fit's slope is near zero. Picks come from the new `chained_xcorr_pick`, walking outward from the peak channel by axial distance and cross-correlating only adjacent channels (sub-sample lag via parabolic interpolation on `|corr|`, so a phase-inverted channel is still matched on shape) -- avoids a cycle-skip artifact a single fixed reference channel can hit once a waveform's shape has drifted enough across the neighbourhood. Also new: `hanning_window_segment`, `pairwise_xcorr_pick`/`xcorr_pick`, `weighted_lstsq_plane`.

### fixed
- `ibldsp.waveforms.compute_spatial_spread`: was calling `dist_chanel_from_peak(channel_geometry, df)` with the whole dataframe instead of `df["peak_trace_idx"]`, and fed `weights_spk_ch`'s signed peak values straight into `spatial_spread_weighted`'s weighted mean, which could return a nonsensical (even negative) spread whenever a spike's per-channel signed weights nearly cancelled out. Now passes the peak-trace index array and uses `abs(weights)`.

## [1.12.0] - 2026-07-24

### added
- `spikeglx.get_probe_model` and `spikeglx.get_referencing_scheme`: extract the probe part number and referencing scheme (external/tip/ground/on_shank) from SpikeGLX meta-data (`imDatPrb_pn` and `imroTbl`).
- `ibldsp.voltage.resample_denoise_lfp_cbin` gains `saturation_file` (raw-rate mask) and `mute_window_samples`: mutes rail-clipped samples with a cosine taper before the highpass/anti-alias FIR, so saturation can't ring into the passband.
- `ibldsp.voltage.saturation`'s derivative criterion is now opt-out via `v_per_sec=None`, for use at the LFP rate where normal dynamics exceed the AP-tuned default (`1e-8`) and mislabel ~23% of clean samples; AP callers are unaffected.
- Boundary apodization in `resample_denoise_lfp_cbin`: cosine-ramp the raw signal at the true recording start/end (~3 filter time-constants, scaling with the highpass corner) before filtering, so the zero-phase filter can't ring against the data-boundary step.
- Adaptive warmup padding: per-chunk `PAD_OUT` now scales with the highpass corner via `_warmup_pad_out` (~3/corner s, snapped to a 768 multiple); 2 Hz / no-highpass behaviour is unchanged.
- `ibldsp.voltage.interpolate_bad_channels` gains `groupby_y=True`: exact 1-D linear interpolation along y within a channel's own column (skipping other bad channels), as an alternative to the default 2-D kriging weights.

### fixed
- `ibldsp.cadzow._process_window`: add NaN/Inf guard and `gesdd`→`gesvd` fallback in `_safe_svd` to prevent `numpy.linalg.LinAlgError: SVD did not converge` on recordings with saturation artefacts or ill-conditioned channel windows.
- `ibldsp.cadzow.cadzow_denoiser` re-estimates every channel from its own rank-reduced spatial fit, including channels already fixed by `interpolate_bad_channels` upstream; this reintroduced a per-channel amplitude mismatch that `current_source_density`'s per-column second difference turned into spurious horizontal stripes. `_resample_lfp_chunk` now calls `interpolate_bad_channels(groupby_y=True)` again right after `cadzow_denoiser` for LFP-band processing to fix this.
- `ibldsp.voltage.interpolate_bad_channels`: the kriging path divided by zero before checking for it when all in-range neighbours were also flagged bad; now falls back to zero cleanly without a spurious `RuntimeWarning`.
- `ibldsp.voltage.saturation_samples_to_intervals` no longer asserts when a recording starts or ends already saturated; synthesizes an edge interval instead of raising.

## [1.11.3] - 2026-06-23

### fixed
- `ibldsp.voltage.kfilt`: corrected default values for `ntr_pad` (0→60), `ntr_tap` (None→0), and `lagc` (300→3000); also fixed the recursive multi-collection call that was not forwarding `ntr_pad` and `ntr_tap`.

## [1.11.2] - 2026-06-22 [YANKED]

### changed
- Migrated packaging from `setup.py` + `requirements.txt` to `pyproject.toml`
- `spikeinterface` is now an optional dependency; install with `pip install ibl-neuropixel[spikeinterface]`
- `spikeinterface` imports moved inside `spikeinterface_recording()` so the module loads without the optional dep installed
- `ibldsp.cadzow.cadzow_denoiser`: default `nswx` raised from 32 to 64 and default `ovx` raised from 16 to 32 (50% overlap). The previous defaults caused visible CSD stripes due to insufficient spatial-window overlap.

### fixed
- `ibldsp.voltage.kfilt`: default wavenumber cutoff `Wn` corrected from `0.1` to `0.01`.
- `ibldsp.voltage.destripe`: `k_kwargs` were not forwarded to `apply_spatial_filter` in the inside-brain path (multi-shank recordings), so custom spatial-filter parameters were silently ignored.

## [1.11.0] - 2026-06-16

### added
- `ibldsp.cadzow.cadzow_denoiser`: faster parallelised LFP denoiser with improved PPCA-based outlier channel suppression for cleaner results; supports `fmax=None` to process the full spectrum up to Nyquist.
- `spikeglx.Reader` supports reading from npy files.
- `ibldsp.voltage.resample_denoise_lfp_cbin`: resample and quantize LFP files in numpy files. Now uses out-of-core multiprocessing (non-overlapping chunks, `PAD_OUT=512` output-sample warmup, `n_jobs` parameter). New `cadzow_kwargs` parameter applies Cadzow spatial denoising to each decimated chunk.
- `ibldsp.voltage.detect_bad_channels_cbin`: new `return_features` parameter to optionally return per-channel feature dictionary alongside channel flags.
- `ibldsp.fourier.compute_psd_log`: util to compute the log power spectral density of a signal with logscale frequency binning.
- `spikeglx.spikeinterface_recording`: load a SpikeGLX AP recording from a `.cbin` or `.bin` file, returning a SpikeInterface `BaseRecording`
- `spikeinterface` added to dependencies
- `neuropixel.NP2Converter`: support for NP2QB probes with a single active shank (routed as NP2.1)

### fixed
- `ibldsp.voltage.resample_denoise_lfp_cbin`: switched from `multiprocessing` fork pool to `joblib` loky backend to avoid fork-safety crashes on macOS/Apple Silicon.
- `ibldsp.cadzow._process_window`: suppress floating-point warnings (divide/overflow/invalid) during SVD reconstruction.
- `ibldsp.waveforms.recovery_point`: off-by-one in boundary clipping (`>` → `>=`) caused `IndexError` when the trough sits exactly `idx_from_trough` samples from the end of the waveform.
- `ibldsp.waveforms.compute_spike_features`: apply a 5-sample cosine taper to the time axis before peak detection to prevent `ValueError: All-NaN slice encountered` when a waveform peak falls at sample 0.
- `spikeglx._get_neuropixel_version_from_meta`: add probe type `2003` as NP2.1 variant
- `neuropixel.NP2Converter._writemetadata`: sync channel count is now computed from channel indices rather than hard-coded to 1

## [1.10.0] - 2026-02-05

### added
- `ibldsp.sync`: synchronisation specific module
- `neuropixel.NP2Converter`: support splitting Quad Probes
- `spikeglx.Reader`: support for reading Quad Probes 
- `neuropixel.load_spike_glx_probe_table`: read in the table from the Harris lab and makes sure in the unit tests that the ADC banks are correct #73.

### fixed
- gain read from meta-data for NP2 commercial probes
- `ibldsp.voltage.agc`: the epsilon is applied sparingly, and not absolute anymore by default (the current value matches the previous absolute epsilon for an average recording in V)
- `ibldsp.voltage.destripe`:
  - Now the sample shift information is first checked in the geometry metdata, then it tries to pull the sample shift info based on the neuropixel version and the number of shanks, else it does not apply any sample shifitng but simply raises a warning.
- `ibldsp.voltage.destripe_lfp`: NP2 probe versions do not rephase channels for LFP band
- `ibldsp.voltage.saturation`: Given some recent experience with noise records, saturation seems to appear at 96% of the neuropixel voltage range.

## [1.9.3] - 2025-12-19

### fixed
- `ibldsp.cadzow.trajectory`: lru_cache throws error when using unhashable types, revert for now 

## [1.9.2] - 2025-12-17

### fixed
- `ibldsp.voltage.bad_channel_detection`: the adaptive threshold has too many false positives. Revert to the fixed threshold at -0.75
and leave the adaptive threshold as an option.

### modified
- `ibldsp.waveforms.double_wiggle`: add a title argument
- `ibldsp.cadzow`: cache the trajectory matrix computation

## [1.9.1] - 2025-11-07

### fixed
- `ibldsp.voltage`: the decompress destripe cbin function returns saturation intervals in parquet format instead of a large boolean array
- `spikeglx.Reader.decompress`: supports an explicit *.ch file argument, also will search for matching pattern with UUID in file name
- `ibldsp.utils`: parabolic max interpolation uses nanargmax instead of argmax

## [1.9.0] - 2025-09-23

### added
- `ibldsp.plots.voltageshow`: displays raw data snippets for LFP / AP / CSD with a matplotlib backend
- new methods and documentation for the `ibldsp.util.WindowGenerator`: 
  - `wg.slice` returns a straight slice to index the window
  - `wg.slices_valid` returns 3 slices to index the full window, the valid window, and the valid window relative to the full window
  - `wg.splice`: splicing add a fade-in / fade-out in the overlap so that reconstruction has unit amplitude
- `ibldsp.voltage.saturation_cbin`: stand-alone tool to compute the `_iblqc_ephysSaturation.samples.pqt` file giving saturation intervals from a bin or cbin file

### modified
- `ibldsp.voltage.csd`: computations in SI to provide current flux in A.m-3 

### fixed
- `ibldsp.plots.show_channels_labels`: noisy channels ambiguity resolved: offending channels are displayed with
their respective features
- `spikeglx.Reader`: the `ch_file` property was never labeled after having opened a bin file. 
- `ibldsp.voltage.decompress_destripe_cbin` saves the ephysTimeRmsAP.rms in the original channel order
- `ibldsp.voltage.kfilt` handles padding of channels when number of channels less than ntr_pd


## [1.8.1] - 2025-06-13

### fixed
- ibldsp.voltage.decompress_destripe_cbin: new option to provide a set of custom bad channel labels for the destriping 


## [1.8.0] - 2025-06-13

### changed
- ibldsp.voltage.destripe: `k_filter` argument: feeding None to the kfilter does not apply any spatial filter. It is also possible give a function to apply to the data.
- ibldsp.utils.make_channel_index: allow a dictionary as an input to compute neighbour distances 
- ibldsp.cadzow.trajectory: allows defining dtype of trajectory for time domain applications

### Added
- waveforms.get_waveforms_coordinates(): allows finding the indices of raw traces from waveform datasets

## [1.7.1] - 2025-05-22
### fixed
- remove the offset introduced to sync_timestamps that causes errors downstream due to in place assignment

## [1.7.0] - 2025-05-20

### changed
- spikeglx.decompress_to_scratch: supports a custom ch file with a different naming convention (for SDSC datasets)

### fixed
- neuropixel.NP2Converter: keeps the original NP2 AP band samples in int16 instead of doing a round-trip via float32
- ibldsp.voltage.destripe_lfp: accepts spurious arguments for back-compatibility

## [1.6.3] - 2025-01-15

### changed
- ibldsp.utils.sync_timestamps performance no longer impacted by timestamp offset


## [1.6.2] - 2025-01-06

### added
- scipy.signal.ricker has been removed and is now available at ibldsp.utils.ricker


## [1.6.1] - 2025-01-03

### fixed
- waveforms extractor returns a list of files for registration

### changed
- moved the repo contribution guide to automatic ruff formatting


## [1.6.0] - 2024-12-06

### added
- single derivative option for CSD for RIGOR metrics
- radon forward and inverse transforms
- support headerless binary files (open ephys)
-
### fixed
- cadzow iterations
- numpy 2.0 support
- destripe with channels=False

## [1.5.0] - 2024-10-24
- Automatic sorting per shank / row / col
- Minimum Python version is 3.10

## [1.4.0] - 2024-10-05
- Waveform extraction:
  - Optimization of the waveform extractor, outputs flattened waveforms
  - Refactoring of the waveform loader with back compatibility
- Bad channel detector:
  - The bad channel detector has a plot option to visualize the bad channels and thresholds
  - The default low-cut filters are set to 300Hz for AP band and 2 Hz for LF band

## 1.3.2 2024-09-18

- Hotfix for WaveformsLoader label ids

## [1.3.1] 2024-09-05

- Hotfix for running tests with PyPI install

## [1.3.0] 2024-09-05

- Add support for NPultra high-density probes
- NumPy and SciPy version floors

## 1.2.1 2024-08-20
- bugfix waveform extraction: fix logic when channel labels is not None

## 1.2.0 2024-08-01
- Adds `ibldsp.waveform_extraction.WaveformsLoader`, an interface for waveforms extracted by `extract_wfs_cbin`.

## 1.1.3 2024-07-11
- Add features and tests for `extract_wfs_cbin`, including various preprocessing options.

## 1.1.2 2024-07-03
-  bugfix waveform extraction: reverting refactoring of the function to maintain compatibility with current ibllib

## 1.1.1 2024-06-07
-  Add support for NP2.0 prototype probe with probetype 1030

## 1.0.1 2024-05-29: support for waveform extraction on non-standard electrode layouts
  - bugfix waveform extraction: the probe channel layout is inferred from the spikeglx metadata by default
  - bugfix waveform extraction: the channel neighbourhood fill value is the last channel index + 1 by default instead of 384
## 1.0.0 2024-04-22
- Functionalities to check and mitigate saturation in neuropixel recordings
  - `spikeglx.Reader` has a `range_volts` method to get the saturating voltage value for a given type of probe
  - `ibldsp.voltage.saturation()` is a function that returns a boolean array indicating which samples are saturated, and a mute function
  - `ibldsp.voltage.decompress_destripe_cbin` saves a `_iblqc_ephysSaturation.samples.npy` and applies the mute function post-destriping

## 0.10.3 2024-04-18
-  Patch fixing memory leaks for `waveform_extraction` module.
## 0.10.2 2024-04-10
-  Add `waveform_extraction` module to `ibldsp`. This includes the `extract_wfs_array` and `extract_wfs_cbin` methods.
-  Add code for performing subsample shifts of waveforms.
## 0.10.1 2024-03-19
-  ensure compatibility with spikeglx 202309 metadata coordinates
## 0.10.0 2024-03-14
-  add support for online spikeglx reader

## 0.9.2 2024-02-08
-   `neurodsp` is now `ibldsp`. Drop-in replacement of the package name is all that is required to update. The `neurodsp` name will disappear on 01-Sep-2024; until then both names will work.
## 0.9.0 2024-01-17
-   `neurodsp.utils.sync_timestamps`: uses FFT based correlation to speed up large arrays alignments
-   `waveforms`: new wiggle plot for multi-trace waveforms

## 0.8.1 2023-09-21
- revert to reading channel info from private methods in shank splitting NP2.4 code to get the original channel layout from shank metadata file
## 0.8.0 2023-09-01
- add compatibility with spikeglx metadata version 2023-04 to get probe geometry

## 0.7.0 2023-06-29
- Add function `spike_venn3` in new module `neurodsp.spiketrains`
- Update `iblutil` dependency to 1.7.0 to use `iblutil.numerical.bincount2D`

## 0.6.2 2023-06-19
- add option to specify meta-data file for spikeglx.Reader

## 0.6.1 2023-06-06
- Fix bug in ADC cycles sampling for Neuropixel 1.0 probes
-
## 0.6.0 2023-05-15
- Add waveforms utilities for spike features computations

## 0.5.3 2023-04-24
- Fix for cases where channel map keys are not present

## 0.5.2 2023-04-19
- Geometry now supports both snsShankMap and snsGeomMap fields
- Option to compute LFP without splitting shanks

## 0.5.1 2023-03-07
- Enforce iblutil dependency

## 0.5.0 2023-03-06
- KCSD option for LFP current source density
- Cadzow for NP1: expose spatial parameters for LFP

## 0.4.1 2022-11-29
- CAT GT command in meta file

## 0.4.0 2022-10-28
- current source density simple double diff with denoising from raw LFP
-
## 0.3.2 2022-10-27
- spikeglx geometry chops the ADC sample shift to the number of channels to accomodate legacy 3A probes with 276 channels
- agc: gain refers to the inverse of applied gains for agc - done to handle dead channels in destriping
-
## 0.3.1
- neurodsp.utils.rises / falls: detects rising and falling edges of oversampled analog signals
- neuropixel: add functions to reconstruct original files from split NP2.4 files

## minor changes
- support for returning number of shanks from metadata

## 0.2.2
- BUGFIX change getattr of `neuropixel` to allow for stared imports

## 0.2.1
- BUGFIX constant SYNC_PIN_OUT re-introduced in `ibl-neuropixel`

## 0.2.0
- destripe_decompress_cbin: add a parameter to output QC in a different location to accomodate pykilosort scratch dir
- support for NP2.4 and NP2.1 geometries on spikeGlx

## minor changes
-   deprecated SITES_COORDINATES that would default on Neuropixel 1.0 early generations (3A probes with 374 channels)
-   spikeglx compress: pass dtype to mtscomp
-

"""
Uniform Discrete Curvelet Transform (UDCT) tools for electrophysiology voltage arrays.

- ``curvelets_denoiser``: tiled UDCT denoiser, described below.
- ``GeometryInvariantUDCT``: invertible UDCT on a common physical grid, whose coefficients do not
  depend on the probe geometry (NP1, NP2), see its docstring.

Tiled Uniform Discrete Curvelet Transform (UDCT) denoising for electrophysiology voltage arrays.

Implements the overlapping tiled curvelet denoiser benchmarked for Neuropixels AP-band
background noise removal and compression:

1. Mirror-pad the ``(nc, ns)`` array by half a tile on each side and extract 50%-overlapping
   spatio-temporal tiles of shape ``(nswx, nswt)``.
2. Compute the forward 2D UDCT across all tiles.
3. Estimate the complex noise standard deviation of each curvelet coefficient across tiles via
   the Rayleigh median estimator ``median(|c|) / sqrt(ln 2)`` and hard-threshold at ``k`` sigma.
4. Optionally apply an 8-neighbor periodic coherence filter within each curvelet subband to
   suppress isolated false-positive coefficients.
5. Invert the thresholded coefficients and recombine tiles with separable periodic Hann
   synthesis windows (exact partition of unity at 50% overlap).

Optional dependencies
---------------------
Requires ``curvelets`` and ``torch``, installed via::

    pip install "ibl-neuropixel[curvelets]"

References
----------
- Nguyen & Chauris (2010), Uniform discrete curvelet transform, IEEE Trans. Signal Process. 58(7).
- curvelets library: https://github.com/cako/curvelets
"""

from __future__ import annotations

import numpy as np
import scipy.signal

#: Default parameters calibrated for 30 kHz Neuropixels AP-band snippets (channels x samples).
AP_KWARGS: dict = {
    "k": 3.0,
    "min_neighbors": 2,
    "nswx": 32,
    "nswt": 64,
    "num_scales": 3,
    "wedges_per_direction": 3,
}


def _import_curvelets():
    """Lazily import optional ``torch`` and ``curvelets.torch.UDCT`` dependencies."""
    try:
        import torch
        from curvelets.torch import UDCT
    except ImportError as exc:
        raise ImportError(
            "ibldsp.curvelets requires optional dependencies 'curvelets' and 'torch'. "
            'Install them with: pip install "ibl-neuropixel[curvelets]"'
        ) from exc
    return torch, UDCT


def coherence_mask(udct, keep, min_neighbors: int = 2):
    """Filter isolated curvelet coefficients using an 8-neighbor subband coherence check.

    A kept coefficient survives only if at least ``min_neighbors`` of its 8 immediate
    neighbors in the same directional subband (with periodic boundary conditions) are
    also kept. Supports both single-image ``(ncoefs,)`` and batched ``(ntiles, ncoefs)``
    boolean masks.

    Parameters
    ----------
    udct : curvelets.torch.UDCT
        UDCT transform instance defining the subband layout.
    keep : torch.Tensor
        Boolean mask of shape ``(ncoefs,)`` or ``(ntiles, ncoefs)``.
    min_neighbors : int, default=2
        Minimum number of kept 8-neighbors required for a coefficient to survive.
        Values ``<= 0`` return ``keep`` unchanged.

    Returns
    -------
    torch.Tensor
        Filtered boolean mask with the same shape as ``keep``.
    """
    if min_neighbors <= 0:
        return keep

    torch, _ = _import_curvelets()
    squeeze = keep.ndim == 1
    mask = keep[None, :] if squeeze else keep.clone()

    device = mask.device
    kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=device)
    kernel[0, 0, 1, 1] = 0.0

    # Map each subband grid position to its flat coefficient index once on CPU, then gather on device
    n_coefs = mask.shape[1]
    index = udct.struct(torch.arange(n_coefs, dtype=torch.float32).to(torch.complex64))
    for scale in index:
        for direction in scale:
            for band in direction:
                ib = band.real.round().long().to(device)
                flat_idx = ib.reshape(-1)
                kb = mask[:, flat_idx].float().reshape(-1, 1, *ib.shape)
                nb = torch.nn.functional.conv2d(
                    torch.nn.functional.pad(kb, (1, 1, 1, 1), mode="circular"),
                    kernel,
                )
                survived = (kb > 0) & (nb >= min_neighbors)
                mask[:, flat_idx] = survived.reshape(mask.shape[0], -1)

    return mask[0] if squeeze else mask


def curvelets_denoiser(
    data: np.ndarray,
    k: float = 3.0,
    min_neighbors: int = 2,
    nswx: int = 32,
    nswt: int = 64,
    num_scales: int = 3,
    wedges_per_direction: int = 3,
    device: str | None = None,
    batch_size: int | None = None,
    return_fraction: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Denoise a 2D voltage array using overlapping tiled 2D UDCT curvelets.

    Partitions ``data`` into 50%-overlapping spatio-temporal tiles of shape ``(nswx, nswt)``,
    estimates each curvelet coefficient's noise standard deviation across all tiles using the
    Rayleigh median estimator ``median(|c|) / sqrt(ln 2)``, hard-thresholds at ``k`` sigma,
    applies an optional 8-neighbor subband coherence constraint, and recombines tiles with
    separable periodic Hann windows (partition of unity).

    The transform is linear and scale-invariant: ``data`` may be provided in Volts or
    microvolts (or any consistent linear unit), and the output is returned in the same units.

    Parameters
    ----------
    data : ndarray of shape (nc, ns)
        2D voltage array (channels x time samples), e.g., destriped AP-band Neuropixels data.
    k : float, default=3.0
        Hard-threshold multiplier in units of each coefficient's estimated Rayleigh noise std.
        Set ``k=0`` and ``min_neighbors=0`` for near-lossless tight-frame pass-through.
    min_neighbors : int, default=2
        Minimum number of kept 8-neighbors in the same subband required to retain a
        coefficient (0 disables the coherence filter).
    nswx : int, default=32
        Tile height in channels. Must be even and divisible by ``2 ** (num_scales - 1)``.
    nswt : int, default=64
        Tile width in time samples. Must be even and divisible by ``2 ** (num_scales - 1)``.
    num_scales : int, default=3
        Number of UDCT dyadic scales.
    wedges_per_direction : int, default=3
        Number of angular wedges per direction at the coarsest directional scale.
    device : str or None, default=None
        PyTorch device (e.g., ``"cpu"``, ``"mps"``, ``"cuda"``). Defaults to ``"cpu"``.
    batch_size : int or None, default=None
        Optional tile batch size for forward/inverse UDCT to bound memory usage on long
        recordings. ``None`` processes all tiles in one batch.
    return_fraction : bool, default=False
        If True, return ``(denoised, kept_fraction)`` where ``kept_fraction`` is the fraction
        of curvelet coefficients retained after thresholding and coherence filtering.

    Returns
    -------
    denoised : ndarray of shape (nc, ns), float32
        Denoised voltage array in the same units as ``data``.
    kept_fraction : float, optional
        Returned only when ``return_fraction=True``.
    """
    torch, UDCT = _import_curvelets()

    x = np.asarray(data, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array (nc, ns), got shape {x.shape}")

    nc, ns = x.shape
    if nc == 0 or ns == 0:
        raise ValueError(f"Input array must be non-empty, got shape {x.shape}")

    mult = 2 ** (num_scales - 1)
    for name, val in (("nswx", nswx), ("nswt", nswt)):
        if val <= 0 or val % 2 != 0 or val % mult != 0:
            raise ValueError(
                f"{name}={val} must be positive, even, and divisible by 2**(num_scales - 1)={mult}"
            )
    if batch_size is not None and batch_size <= 0:
        raise ValueError(f"batch_size must be positive or None, got {batch_size}")

    # Fast path for all-zero input (avoids degenerate zero thresholds)
    if not np.any(x):
        out = np.zeros((nc, ns), dtype=np.float32)
        return (out, 0.0) if return_fraction else out

    hx, ht = nswx // 2, nswt // 2
    # Pad by at least half a tile on each side and up to a whole number of hops;
    # fall back to edge padding if the input is smaller than half a tile along an axis.
    pad_x_hi = hx + (-nc % hx)
    pad_t_hi = ht + (-ns % ht)
    pad_mode = "reflect" if (nc > max(hx, pad_x_hi) and ns > max(ht, pad_t_hi)) else "edge"
    padded = np.pad(x, ((hx, pad_x_hi), (ht, pad_t_hi)), mode=pad_mode).astype(np.float32, copy=False)

    tiles_view = np.lib.stride_tricks.sliding_window_view(padded, (nswx, nswt))[::hx, ::ht]
    nwx, nwt = tiles_view.shape[:2]
    tiles_np = np.ascontiguousarray(tiles_view.reshape(-1, nswx, nswt))
    n_tiles = tiles_np.shape[0]

    dev = torch.device("cpu" if device is None else device)
    udct = UDCT((nswx, nswt), num_scales=num_scales, wedges_per_direction=wedges_per_direction).to(dev)

    with torch.no_grad():
        if batch_size is None or batch_size >= n_tiles:
            coefs = udct.forward(torch.from_numpy(tiles_np).to(dev), structured=False)
        else:
            chunks = [
                udct.forward(torch.from_numpy(tiles_np[i : i + batch_size]).to(dev), structured=False)
                for i in range(0, n_tiles, batch_size)
            ]
            coefs = torch.cat(chunks, dim=0)

        mag = coefs.abs()
        if k > 0.0:
            # Rayleigh median factor: median(|Z|) = sigma * sqrt(ln 2) for circular complex Gaussian
            sigma_c = mag.median(dim=0).values / float(np.sqrt(np.log(2.0)))
            keep = mag > (k * sigma_c)
        else:
            keep = torch.ones_like(mag, dtype=torch.bool)

        if min_neighbors > 0:
            keep = coherence_mask(udct, keep, min_neighbors=min_neighbors)

        kept_fraction = float(keep.float().mean().item())
        c_thr = torch.where(keep, coefs, torch.zeros_like(coefs))

        if batch_size is None or batch_size >= n_tiles:
            den_t = udct.backward(c_thr).real
        else:
            den_chunks = [udct.backward(c_thr[i : i + batch_size]).real for i in range(0, n_tiles, batch_size)]
            den_t = torch.cat(den_chunks, dim=0)
        den = den_t.cpu().numpy().astype(np.float32, copy=False)

    # Overlap-add synthesis with separable periodic Hann windows (sums to 1 at 50% overlap)
    wx = scipy.signal.windows.hann(nswx, sym=False).astype(np.float32)
    wt = scipy.signal.windows.hann(nswt, sym=False).astype(np.float32)
    win = wx[:, None] * wt[None, :]

    out = np.zeros_like(padded, dtype=np.float32)
    for i, (ix, it) in enumerate(np.ndindex(nwx, nwt)):
        out[ix * hx : ix * hx + nswx, it * ht : it * ht + nswt] += den[i] * win

    result = out[hx : hx + nc, ht : ht + ns].copy()
    return (result, kept_fraction) if return_fraction else result


class GeometryInvariantUDCT:
    """Exactly invertible curvelet transform whose coefficients do not depend on the probe geometry.

    The vanilla UDCT tiles frequency in cycles per channel: the same extracellular field recorded on
    a Neuropixel 1.0 (20 um rows, 4 staggered columns) and on a Neuropixel 2.0 (15 um rows, 2 columns)
    lands in different wedges. This transform maps the channels of any probe made of rows of 2 sites
    onto a common grid in physical units (um, s) before the UDCT, so that a wedge covers the same
    band of temporal frequency (Hz) and depth wavenumber (cycles/mm), and a coefficient sits at the
    same depth (um from the tip), whatever the probe.

    Forward transform, all steps linear:

    1. Per row, invertible 2 x 2 lateral transform of its 2 sites into the row mean
       ``C = (s1 + s2) / 2`` and the lateral gradient ``G = (s1 - s2) / (x1 - x2)`` (units / um).
       NP1 and NP2 both have their 2 sites 32 um apart, so ``G`` has the same meaning on both.
    2. Band-limited (Kaiser-windowed sinc) resampling of ``C`` and ``G`` from the row depths onto a
       grid at ``dz_um`` anchored at multiples of ``dz_um`` from the tip. The probe ends are handled by
       mirroring the rows about the first and last rows in the interpolation kernel.
    3. Mirror padding of the grid by ``pad_um`` above and below the probe (and ``pad_samples`` in
       time), rounded up so that the UDCT shape reconstructs to machine precision. The UDCT is periodic:
       without padding, the top and the bottom of the probe would be adjacent and their coefficients
       would mix. Mirroring keeps the image continuous at the probe ends.
    4. UDCT of the ``C`` and ``G`` images, returned as a ``(2, ncoefs)`` complex tensor.

    The inverse crops the padding and applies the pseudo-inverse of the resampling. It is exact
    (machine precision) when the grid is at least as fine as the rows, e.g. NP1 on the default 20 um
    grid, where the resampling is the identity. When the rows are finer than the grid (NP2: 15 um rows
    on a 20 um grid), the round trip is the orthogonal projection onto the band below
    ``1 / (2 * dz_um)``: NP2 loses its 25 - 33 cycles/mm band (see Notes).

    Cross-probe models should read only the coefficients selected by ``common_band`` (wedges whose
    centre is below ``kz_common`` cycles/mm) and ``inside_probe`` (coefficients located between the
    first and last rows, outside the time padding). The other coefficients are needed only for the
    inverse. On NP1, the stagger moves the centre of the row mean by +/- 8 um from row to row,
    aliasing the lateral gradient around 25 cycles/mm: the wedges above 12.5 cycles/mm do not transfer
    between probes.

    Parameters
    ----------
    h : dict
        Channel geometry, e.g. ``neuropixel.trace_header(version=1)``, with ``x`` and ``y`` arrays
        (um), ``y`` being the depth from the tip. Every row (unique ``y``) must hold exactly 2 sites.
        Multi-shank probes are processed shank by shank: pass the geometry of a single shank.
    dz_um : float, default=20.0
        Pitch of the common depth grid (um). 20 um is the NP1 row pitch: NP1 is then reversible, with
        as many coefficients as the vanilla UDCT on the channels (plus the padding).
    pad_um : float, default=320.0
        Mirror padding of the depth grid above and below the probe (um). Fraction of the coefficient
        energy of a neuron at the top of an NP1 leaking into the bottom 600 um: 13% without padding,
        2e-2 at 160 um, 1.4e-3 at 320 um, 2.5e-4 at 640 um, for 1.0, 1.08, 1.17 and 1.33 times
        the number of coefficients of the vanilla UDCT.
    pad_samples : int, default=0
        Mirror padding in time on each side (samples), for continuous chunks.
    kz_common : float, default=12.5
        Depth wavenumber (cycles/mm) below which the wedges are shared by NP1 and NP2.
    fs : float, default=30000.0
        Sampling frequency (Hz), used for the wedge centre frequencies only.
    num_scales : int, default=4
        Number of UDCT dyadic scales.
    wedges_per_direction : int, default=3
        Number of angular wedges per direction at the coarsest directional scale.
    kernel_half_width : int, default=16
        Half-width of the Kaiser-windowed sinc kernel, in units of the coarsest of the row and grid pitches.
    device : str or None, default=None
        PyTorch device; defaults to ``"cpu"``.
    dtype : numpy dtype, default=np.float32
        ``np.float64`` for machine-precision round trips.

    Notes
    -----
    Validation on biophysical neurons (L5 and CA1 pyramidal, Purkinje, fast-spiking basket cell; exact
    line-source fields sampled on full NP1 and NP2 shanks, 80 random positions and orientations, 64
    samples, default parameters): NP1 round trip 2e-15; NP2 round trip median relative error 0.9%,
    5% at most for the neurons closest to the probe. In the common band (27 / 43 wedges), the NP1
    and NP2 coefficients of ``C`` agree to 3.6%, those of ``G`` to 17% (the lateral position of the
    row centre differs between the probes), against 42% for the vanilla UDCT on each probe's
    channels. Outside the common band, they differ by more than 100%.

    Examples
    --------
    >>> import neuropixel
    >>> gudct = GeometryInvariantUDCT(neuropixel.trace_header(version=1))
    >>> coefs = gudct.forward(data)  # data (384, ns) -> (2, ncoefs) complex tensor
    >>> features = coefs[:, gudct.common_band(ns) & gudct.inside_probe(ns)]
    >>> data_rec = gudct.backward(coefs, ns)
    """

    def __init__(
        self,
        h: dict,
        dz_um: float = 20.0,
        pad_um: float = 320.0,
        pad_samples: int = 0,
        kz_common: float = 12.5,
        fs: float = 30_000.0,
        num_scales: int = 4,
        wedges_per_direction: int = 3,
        kernel_half_width: int = 16,
        device: str | None = None,
        dtype=np.float32,
    ):
        x, z = np.asarray(h["x"], dtype=float), np.asarray(h["y"], dtype=float)
        if "shank" in h and np.unique(h["shank"]).size > 1:
            raise ValueError(
                "multi-shank geometry: instantiate one transform per shank"
            )
        self.z_rows, irow, counts = np.unique(
            z, return_inverse=True, return_counts=True
        )
        if np.any(counts != 2):
            raise ValueError(
                f"every row must hold exactly 2 sites, got {np.unique(counts)} sites per row"
            )
        if self.z_rows.size < 4:
            raise ValueError(f"at least 4 rows are needed, got {self.z_rows.size}")
        order = np.argsort(irow, kind="stable")
        self.i1, self.i2 = (
            order[0::2],
            order[1::2],
        )  # first and second channel of each row
        self.dx = x[self.i1] - x[self.i2]
        if np.any(self.dx == 0):
            raise ValueError(
                "the 2 sites of a row must have different lateral positions"
            )
        self.nc, self.dz, self.fs, self.kz_common = (
            x.size,
            float(dz_um),
            float(fs),
            float(kz_common),
        )
        self.num_scales, self.wedges_per_direction = num_scales, wedges_per_direction
        self.dtype = np.dtype(dtype)
        self.device = device or "cpu"

        # common depth grid, anchored at multiples of dz from the tip
        zmin, zmax = self.z_rows[0], self.z_rows[-1]
        self.z_grid = self.dz * np.arange(
            np.ceil(zmin / self.dz - 1e-9), np.floor(zmax / self.dz + 1e-9) + 1
        )
        pitch = float(np.median(np.diff(self.z_rows)))
        self.A = _resampling_matrix(
            self.z_rows, self.z_grid, pitch, self.dz, kernel_half_width
        )
        self.A_inv = np.linalg.pinv(self.A)

        # mirror padding, rounded up to the size multiple required by the UDCT
        self._mult = 2 ** (num_scales - 1)
        self.pad_z = _pad_widths(self.z_grid.size, round(pad_um / self.dz), self._mult)
        self.pad_samples = int(pad_samples)
        if max(self.pad_z) >= self.z_grid.size:
            raise ValueError(f"pad_um={pad_um} is larger than the probe span")
        self._udcts, self._tables = {}, {}

    def _pad_t(self, ns):
        return _pad_widths(ns, self.pad_samples, self._mult)

    def _udct(self, ns):
        """UDCT instance for `ns` samples, cached."""
        if ns not in self._udcts:
            torch, UDCT = _import_curvelets()
            shape = (self.z_grid.size + sum(self.pad_z), ns + sum(self._pad_t(ns)))
            tdtype = torch.float64 if self.dtype == np.float64 else torch.float32
            self._udcts[ns] = UDCT(
                shape,
                num_scales=self.num_scales,
                wedges_per_direction=self.wedges_per_direction,
                dtype=tdtype,
            ).to(self.device)
        return self._udcts[ns]

    def images(self, data: np.ndarray) -> np.ndarray:
        """Channels (nc, ns) -> ``C`` and ``G`` images (2, nz_grid, ns) on the common depth grid, unpadded."""
        data = np.asarray(data, dtype=self.dtype)
        if data.ndim != 2 or data.shape[0] != self.nc:
            raise ValueError(
                f"expected an array of shape ({self.nc}, ns), got {data.shape}"
            )
        c = (data[self.i1] + data[self.i2]) / 2
        g = (data[self.i1] - data[self.i2]) / self.dx[:, None]
        return np.stack([self.A @ c, self.A @ g]).astype(self.dtype, copy=False)

    def forward(self, data: np.ndarray):
        """Channels (nc, ns) -> curvelet coefficients of ``C`` and ``G``, complex tensor (2, ncoefs)."""
        torch, _ = _import_curvelets()
        ns = data.shape[-1]
        img = np.pad(
            self.images(data), ((0, 0), self.pad_z, self._pad_t(ns)), mode="reflect"
        )
        with torch.no_grad():
            return self._udct(ns).forward(
                torch.from_numpy(np.ascontiguousarray(img)).to(self.device),
                structured=False,
            )

    def backward(self, coefs, ns: int) -> np.ndarray:
        """Curvelet coefficients (2, ncoefs) -> channels (nc, ns)."""
        torch, _ = _import_curvelets()
        with torch.no_grad():
            img = self._udct(ns).backward(coefs).real.cpu().numpy()
        (z0, _), (t0, _) = self.pad_z, self._pad_t(ns)
        img = img[:, z0 : z0 + self.z_grid.size, t0 : t0 + ns]
        c, g = self.A_inv @ img[0], self.A_inv @ img[1]
        out = np.zeros((self.nc, ns), dtype=self.dtype)
        out[self.i1], out[self.i2] = (
            c + g * self.dx[:, None] / 2,
            c - g * self.dx[:, None] / 2,
        )
        return out

    def wedge_table(self, ns: int):
        """Wedges of the transform for `ns` samples: centre frequencies and flat coefficient indices.

        Returns
        -------
        pandas.DataFrame
            One row per wedge: ``scale``, ``direction``, ``wedge``, ``f_hz`` and ``kz_cpmm`` (power-weighted
            centre of the wedge in temporal frequency and depth wavenumber), ``common_band``, and
            ``index`` (flat coefficient indices, array of shape (nz_coefs, nt_coefs)) with
            ``depth_um`` / ``time_samples`` the position of the coefficient rows / columns.
        """
        if ns in self._tables:
            return self._tables[ns]
        import pandas as pd

        torch, _ = _import_curvelets()
        udct = self._udct(ns)
        nz, nt = udct.shape
        with torch.no_grad():
            zeros = udct.forward(
                torch.zeros(nz, nt, dtype=udct.dtype, device=self.device),
                structured=False,
            )
            index = udct.struct(
                torch.arange(zeros.numel(), device=self.device).to(zeros.dtype)
            )
        kz = np.abs(np.fft.fftfreq(nz, self.dz / 1000))[:, None]
        f = np.abs(np.fft.fftfreq(nt, 1 / self.fs))[None, :]
        z_start = self.z_grid[0] - self.pad_z[0] * self.dz
        rows = []
        for s, scale in enumerate(index):
            for d, direction in enumerate(scale):
                for w, band in enumerate(direction):
                    ib = band.real.round().long().cpu().numpy()
                    # centre frequency: power-weighted |f| and |kz| of a single atom of the wedge,
                    # whose spectrum magnitude is the wedge window (deterministic, shape independent)
                    c = torch.zeros_like(zeros, device="cpu")
                    c[ib[ib.shape[0] // 2, ib.shape[1] // 2]] = 1
                    with torch.no_grad():
                        p = (
                            np.abs(
                                np.fft.fft2(
                                    udct.backward(c.to(self.device)).real.cpu().numpy()
                                )
                            )
                            ** 2
                        )
                    rz, rt = nz / ib.shape[0], nt / ib.shape[1]
                    rows.append(
                        {
                            "scale": s,
                            "direction": d,
                            "wedge": w,
                            "f_hz": float((p * f).sum() / p.sum()),
                            "kz_cpmm": float((p * kz).sum() / p.sum()),
                            "index": ib,
                            "depth_um": z_start + np.arange(ib.shape[0]) * rz * self.dz,
                            "time_samples": np.arange(ib.shape[1]) * rt
                            - self._pad_t(ns)[0],
                        }
                    )
        table = pd.DataFrame(rows)
        table["common_band"] = table["kz_cpmm"] < self.kz_common
        table.attrs["ncoefs"] = zeros.numel()
        self._tables[ns] = table
        return table

    def common_band(self, ns: int) -> np.ndarray:
        """Boolean mask (ncoefs,) of the coefficients of the wedges below ``kz_common`` cycles/mm."""
        table = self.wedge_table(ns)
        mask = np.zeros(table.attrs["ncoefs"], dtype=bool)
        for ib in table.loc[table["common_band"], "index"]:
            mask[ib.ravel()] = True
        return mask

    def inside_probe(self, ns: int) -> np.ndarray:
        """Boolean mask (ncoefs,) of the coefficients located on the probe and outside the time padding."""
        table = self.wedge_table(ns)
        mask = np.zeros(table.attrs["ncoefs"], dtype=bool)
        zlo, zhi = self.z_grid[0], self.z_grid[-1]
        for _, r in table.iterrows():
            iz = (r["depth_um"] >= zlo) & (r["depth_um"] <= zhi)
            it = (r["time_samples"] >= 0) & (r["time_samples"] < ns)
            mask[r["index"][np.ix_(iz, it)].ravel()] = True
        return mask


def _pad_widths(n: int, pad: int, mult: int) -> tuple[int, int]:
    """Padding (before, after) of an axis of size `n` by at least `pad` on each side, to a multiple of `mult`."""
    return pad, pad + (-(n + 2 * pad)) % mult


def _resampling_matrix(z_rows, z_grid, pitch, dz, half_width=16):
    """Band-limited resampling matrix (n_grid, n_rows) from the row depths to the grid depths.

    Kaiser-windowed sinc with cutoff ``min(1 / (2 * pitch), 1 / (2 * dz))``: interpolation when the grid is
    finer than the rows, anti-aliased decimation otherwise, identity when both coincide. The rows are
    mirrored about the first and the last row (whole-sample symmetric extension), so that the kernel
    is not truncated at the probe ends.

    Parameters
    ----------
    z_rows : ndarray
        Depths of the rows (um), increasing.
    z_grid : ndarray
        Depths of the grid (um).
    pitch : float
        Row pitch (um).
    dz : float
        Grid pitch (um).
    half_width : int, default=16
        Half-width of the kernel in units of ``max(pitch, dz)``.

    Returns
    -------
    ndarray of shape (n_grid, n_rows)
    """
    fc = min(1 / (2 * pitch), 1 / (2 * dz))
    width = half_width * max(pitch, dz)
    zmin, zmax = z_rows[0], z_rows[-1]
    A = np.zeros((z_grid.size, z_rows.size))
    # images of the rows: the rows, their mirror about the first row and about the last row (excluding the row itself)
    for zr, keep in (
        (z_rows, slice(None)),
        (2 * zmin - z_rows, slice(1, None)),
        (2 * zmax - z_rows, slice(None, -1)),
    ):
        delta = z_grid[:, None] - zr[None, keep]
        kernel = 2 * fc * pitch * np.sinc(2 * fc * delta)
        u = np.clip(1 - (delta / width) ** 2, 0, None)
        kernel *= np.where(
            u > 0, np.i0(8.0 * np.sqrt(u)) / np.i0(8.0), 0
        )  # Kaiser window, beta=8
        A[:, keep] += kernel
    return A

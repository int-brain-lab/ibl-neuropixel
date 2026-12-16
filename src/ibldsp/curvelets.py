"""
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

"""Weighted sinusoidal fitting and per-pixel quality diagnostics."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class PhaseFit:
    """Fit outputs with the spatial shape of one interferogram."""

    phase: NDArray[np.float64]
    amplitude: NDArray[np.float64]
    offset: NDArray[np.float64]
    phase_std: NDArray[np.float64]
    residual_rmse: NDArray[np.float64]
    condition: NDArray[np.float64]
    observations: NDArray[np.intp]
    valid: NDArray[np.bool_]


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or array.dtype.itemsize > 8:
        raise ValueError(f"{name} must contain real numbers of at most 64 bits")
    return array


def _groups(available):
    """Yield pixel indices sharing the same usable exposures."""
    if available.all():
        yield np.arange(available.shape[1])
        return

    signatures = np.packbits(available.T, axis=1)
    _, group_ids = np.unique(signatures, axis=0, return_inverse=True)
    group_ids = group_ids.reshape(-1)
    order = np.argsort(group_ids, kind="stable")
    stops = np.cumsum(np.bincount(group_ids))
    start = 0
    for stop in stops:
        yield order[start:stop]
        start = stop


def fit_phase(
    frames: ArrayLike,
    steps: ArrayLike,
    *,
    valid: ArrayLike | None = None,
    standard_deviation: ArrayLike | None = None,
    min_amplitude: float = 0.0,
    rcond: float = 1e-10,
) -> PhaseFit:
    """Fit offset + amplitude * cos(steps + phase) along the first axis.

    Pass one calibrated phase step in radians per frame. Masked samples,
    nonfinite intensity values, and False entries in the optional boolean
    mask are excluded. Supply per-frame absolute intensity standard deviations
    for weighted fitting, or omit them to estimate the common noise from
    residuals. The phase standard error uses first-order covariance
    propagation and requires known noise or more than three usable frames.
    """
    data = _real_array(frames, "frames")
    angles = _real_array(steps, "steps").astype(np.float64)
    if (
        data.ndim == 0
        or data.size == 0
        or data.shape[0] < 3
        or np.ma.is_masked(steps)
        or angles.shape != (data.shape[0],)
        or not np.isfinite(angles).all()
    ):
        raise ValueError("steps must supply one finite angle for each of at least three frames")
    if not np.isfinite(min_amplitude) or min_amplitude < 0:
        raise ValueError("min_amplitude must be finite and nonnegative")
    if not np.isfinite(rcond) or not 0 < rcond < 1:
        raise ValueError("rcond must lie strictly between zero and one")

    if standard_deviation is None:
        sigma = None
    else:
        sigma = _real_array(standard_deviation, "standard_deviation").astype(np.float64)
        if (
            np.ma.is_masked(standard_deviation)
            or sigma.shape != angles.shape
            or not (np.isfinite(sigma) & (sigma > 0)).all()
        ):
            raise ValueError("standard_deviation must supply one positive finite value per frame")

    shape = data.shape[1:]
    intensities = data.reshape(data.shape[0], -1)
    available = np.isfinite(intensities)
    if np.ma.isMaskedArray(frames):
        available &= ~np.ma.getmaskarray(frames).reshape(intensities.shape)
    if valid is not None:
        mask = np.asarray(valid)
        if mask.dtype != np.bool_ or mask.shape != data.shape:
            raise ValueError("valid must be a boolean mask with the same shape as frames")
        available &= mask.reshape(intensities.shape)

    design = np.column_stack((np.ones_like(angles), np.cos(angles), np.sin(angles)))
    count = np.count_nonzero(available, axis=0)
    size = intensities.shape[1]
    phase, amplitude, offset, phase_std, residual_rmse = (np.full(size, np.nan) for _ in range(5))
    condition = np.full(size, np.inf)
    good = np.zeros(size, dtype=bool)

    for group in _groups(available):
        frames_used = np.flatnonzero(available[:, group[0]])
        n = frames_used.size
        if n < 3:
            continue
        basis = design[frames_used]
        if sigma is None:
            root_weights = np.ones(n)
        else:
            local_sigma = sigma[frames_used]
            sigma_scale = np.min(local_sigma)
            root_weights = sigma_scale / local_sigma

        u, singular, vh = np.linalg.svd(basis * root_weights[:, None], full_matrices=False)
        if singular[-1] <= rcond * singular[0]:
            continue
        cond = singular[0] / singular[-1]
        condition[group] = cond
        covariance_factor = vh.T / singular
        projector = covariance_factor @ u.T

        # Keep temporary data bounded while reusing one factorization per mask.
        for start in range(0, group.size, 65536):
            pixels = group[start:start + 65536]
            observed = intensities[np.ix_(frames_used, pixels)].astype(np.float64)
            scale = np.max(np.abs(observed), axis=0)
            scale[scale == 0] = 1
            normalized = observed / scale
            coeff = projector @ (normalized * root_weights[:, None])
            dc, cosine, sine = coeff
            modulation = np.hypot(cosine, sine)
            residual_norm = np.linalg.norm(normalized - basis @ coeff, axis=0)
            with np.errstate(over="ignore"):
                amplitude[pixels] = modulation * scale
                offset[pixels] = dc * scale
                residual_rmse[pixels] = residual_norm / np.sqrt(n) * scale

            # Reject phase from numerical residuals in a constant signal.
            stable = (
                (modulation > 8 * np.finfo(np.float64).eps * cond)
                & (amplitude[pixels] > min_amplitude)
                & np.isfinite(amplitude[pixels])
                & np.isfinite(offset[pixels])
                & np.isfinite(residual_rmse[pixels])
            )
            accepted = pixels[stable]
            good[accepted] = True
            phase[accepted] = np.arctan2(-sine[stable], cosine[stable])

            if accepted.size and (sigma is not None or n > 3):
                mod = modulation[stable]
                tangent = np.column_stack((np.zeros_like(mod), sine[stable] / mod,
                                           -cosine[stable] / mod))
                gain = np.linalg.norm(tangent @ covariance_factor, axis=1)
                with np.errstate(over="ignore"):
                    if sigma is None:
                        relative_noise = residual_norm[stable] / np.sqrt(n - 3) / mod
                    else:
                        relative_noise = sigma_scale / amplitude[accepted]
                    phase_std[accepted] = gain * relative_noise

    return PhaseFit(
        phase.reshape(shape),
        amplitude.reshape(shape),
        offset.reshape(shape),
        phase_std.reshape(shape),
        residual_rmse.reshape(shape),
        condition.reshape(shape),
        count.reshape(shape),
        good.reshape(shape),
    )

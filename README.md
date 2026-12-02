# Fringe Step Fit

Fringe Step Fit reconstructs wrapped phase from phase-stepped interferograms when the calibrated acquisition steps are uneven or pixels are saturated in some frames. It returns the fitted intensity offset and fringe amplitude, along with maps of usable exposures, condition numbers, residuals, and local phase uncertainty.

Each pixel follows `I(k) = offset + amplitude * cos(step(k) + phase)`. Fit the three linear coefficients by singular value decomposition (SVD). The fit uses one factorization per distinct mask of usable exposures and solves large pixel groups in batches. Supply absolute per-frame noise standard deviations for weighted least squares. With a common unknown standard deviation, the fit estimates it from residuals.

## Run a synthetic example

```sh
python -m pip install "git+https://github.com/go165/fringe-step-fit.git@v0.1.0"
fringe-step-fit demo fringe.npz
fringe-step-fit fit fringe.npz phase.npz
```

The demo archive contains seven uneven steps, a reproducible noisy 80 × 120 pixel stack, and the reference phase. Compare results using a wrapped angle difference.

```python
import numpy as np

with np.load("fringe.npz") as data, np.load("phase.npz") as result:
    delta = np.angle(np.exp(1j * (result["phase"] - data["reference_phase"])))
    valid = result["valid"]
    print("Usable pixels:", np.count_nonzero(valid))
    print("Wrapped phase RMS error (rad):", np.sqrt(np.mean(delta[valid] ** 2)))
```

## Use your own frames

```python
import numpy as np
from fringe_step_fit import fit_phase

frames = np.load("my_frames.npy", allow_pickle=False)
steps = np.loadtxt("calibrated_steps_radians.txt")
usable = (frames > 0) & (frames < 4095)  # Example for a 12-bit camera.
fit = fit_phase(frames, steps, valid=usable, min_amplitude=2.0)
phase_map = fit.phase
```

Supply a frame-first real array with at least three exposures and a matching vector of finite step angles in radians. The trailing axes describe the image or any set of pixels. A NumPy masked array, nonfinite samples, and false values in `valid` all exclude individual observations. Supply `standard_deviation` as one positive intensity standard deviation per frame. Your explicit `min_amplitude` threshold is in the input intensity units.

The CLI expects an NPZ archive with arrays named `frames` and `steps`, and optional `valid` and `standard_deviation` arrays. It writes a separate NPZ archive with the fields below and uses an atomic replacement for the output.

| Field | Meaning |
| --- | --- |
| `phase` | Wrapped phase in radians in the interval [−π, π]. |
| `amplitude`, `offset` | Modulation and DC level in the original intensity units. |
| `phase_std` | Local one-standard-deviation phase error in radians, propagated from the coefficient covariance. |
| `residual_rmse` | Root mean square residual in the original intensity units. |
| `condition` | SVD condition number of the weighted design. Infinity indicates fewer than three usable observations or a numerical rank below three. |
| `observations` | Count of usable frames for each pixel. |
| `valid` | Full-rank phase fit with amplitude above numerical and user thresholds. |

Unresolved phase and unavailable uncertainty are represented by NaN. Three full-rank observations determine the phase, and estimating noise from residuals requires more than three observations. The standard error assumes independent intensity errors, fixed calibrated steps, and adequate modulation for first-order error propagation. The fit returns wrapped phase; step calibration, pixel-dependent phase steps, correlated noise, and phase unwrapping are separate analysis steps.

## Verification

The test suite checks agreement with an independent normal-equation covariance calculation, Monte Carlo standard errors, mask grouping, insufficient or degenerate steps, wraparound, and the packaged CLI. For development, run `python -m pip install -e ".[test]"` and `python -m pytest`.

The [test matrix template](ci/github-actions.yml) defines Linux and Windows jobs. To enable them on a GitHub mirror, put the template in its Actions workflows directory.

The method is a practical implementation of calibrated phase-stepping least squares. See [generalized phase shifting](https://doi.org/10.1364/OE.23.013589) and [uncertainty in linear phase stepping](https://pubmed.ncbi.nlm.nih.gov/21721667/) for background.

Fringe Step Fit is MIT-licensed. OpenAI Codex assisted with the implementation, documentation, tests, and verification.

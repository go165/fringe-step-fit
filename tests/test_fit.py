import numpy as np
import pytest

from fringe_step_fit import fit_phase


STEPS = np.array([0.0, 0.37, 1.16, 2.4, 3.7, 4.1, 5.8])


def interferograms(phase, amplitude=20, offset=100, steps=STEPS):
    phase = np.asarray(phase)
    step_shape = (-1,) + (1,) * phase.ndim
    return offset + amplitude * np.cos(steps.reshape(step_shape) + phase)


def phase_error(phase, reference):
    return np.angle(np.exp(1j * (phase - reference)))


def test_uneven_calibrated_steps_recover_wrapped_phase():
    phase = np.array([[-3.2, -2.3], [0.3, 3.3]])
    amp = np.array([[4., 9.], [16., 25.]])

    fit = fit_phase(interferograms(phase, amplitude=amp), STEPS)

    np.testing.assert_allclose(phase_error(fit.phase, phase), 0, atol=1e-13)
    np.testing.assert_allclose(fit.amplitude, amp)
    np.testing.assert_allclose(fit.offset, 100)
    np.testing.assert_allclose(fit.residual_rmse, 0, atol=2e-12)
    assert fit.valid.all()
    assert (fit.observations == STEPS.size).all()
    assert ((fit.phase >= -np.pi) & (fit.phase <= np.pi)).all()
    assert (fit.condition >= 1).all()


def test_missing_masks_are_per_pixel_and_frame_order_is_irrelevant():
    phase = np.array([0.3, -1.1, 2.3, 2.4])
    y = interferograms(phase)
    y[[1, 4], 0] = np.nan
    y[[1, 4], 1] = np.inf
    y[1, 1] = 5000
    mask = np.ones_like(y, dtype=bool)
    mask[1, 1] = False
    mask[2:, 3] = False
    order = [4, 0, 6, 3, 2, 5, 1]

    fit = fit_phase(y[order], STEPS[order], valid=mask[order])

    np.testing.assert_array_equal(fit.observations, [5, 5, 7, 2])
    np.testing.assert_array_equal(fit.valid, [True, True, True, False])
    np.testing.assert_allclose(fit.phase[:3], phase[:3], atol=1e-13)
    assert np.isnan(fit.phase[3])
    assert np.isinf(fit.condition[3])


def test_weighted_fit_matches_a_matrix_and_covariance_oracle():
    y = interferograms(0.3) + [0.3, -0.1, 0.6, -0.2, 0, -0.2, 0.1]
    sigma = np.array([0.7, 0.3, 0.5, 0.4, 0.2, 0.8, 0.6])
    matrix = np.column_stack([np.ones_like(STEPS), np.cos(STEPS), np.sin(STEPS)])
    weighted_normal = matrix.T @ np.diag(1 / sigma**2) @ matrix
    beta = np.linalg.solve(weighted_normal, matrix.T @ (y / sigma**2))
    gradient = np.array([0, beta[2], -beta[1]]) / (beta[1]**2 + beta[2]**2)
    expected_error = np.sqrt(gradient @ np.linalg.solve(weighted_normal, gradient))

    fit = fit_phase(y, STEPS, standard_deviation=sigma)

    assert fit.valid.item()
    assert fit.offset == pytest.approx(beta[0])
    assert fit.phase == pytest.approx(np.arctan2(-beta[2], beta[1]))
    assert fit.amplitude == pytest.approx(np.hypot(beta[1], beta[2]))
    assert fit.phase_std == pytest.approx(expected_error)
    assert fit.residual_rmse == pytest.approx(np.sqrt(np.mean((y - matrix @ beta)**2)))


def test_default_uncertainty_estimates_noise_from_residual_degrees_of_freedom():
    y = interferograms(-0.2) + [1., 0., -1., 0.5, 0., 0.2, -0.5]
    fit = fit_phase(y, STEPS)
    sigma = fit.residual_rmse * np.sqrt(STEPS.size / (STEPS.size - 3))
    reference = fit_phase(y, STEPS, standard_deviation=np.full(STEPS.shape, sigma))

    assert fit.phase_std == pytest.approx(reference.phase_std)
    assert fit.phase_std > 0


def test_reported_uncertainty_matches_known_gaussian_noise():
    rng = np.random.default_rng(53)
    sigma = np.linspace(0.25, 0.75, STEPS.size)
    y = interferograms(0.8)[:, None] + rng.normal(size=(STEPS.size, 8192)) * sigma[:, None]

    fit = fit_phase(y, STEPS, standard_deviation=sigma)
    normalized_error = phase_error(fit.phase, 0.8) / fit.phase_std

    assert fit.valid.all()
    assert abs(np.mean(normalized_error)) < 0.04
    assert 0.96 < np.std(normalized_error) < 1.04


def test_three_observations_fit_phase_without_inventing_uncertainty():
    steps = STEPS[[1, 3, 5]]
    y = interferograms(0.8, steps=steps)

    unknown = fit_phase(y, steps)
    known = fit_phase(y, steps, standard_deviation=np.ones(3))

    assert unknown.phase == pytest.approx(0.8)
    assert unknown.valid.item()
    assert np.isnan(unknown.phase_std)
    assert known.phase_std > 0


def test_rank_deficiency_and_zero_modulation_are_invalid():
    fit = fit_phase(np.ones((STEPS.size, 2)), STEPS)
    rank_deficient = fit_phase(np.arange(4), np.array([0, 0, np.pi, np.pi]))

    assert not fit.valid.any()
    assert np.isnan(fit.phase).all()
    np.testing.assert_allclose(fit.offset, 1)
    assert not rank_deficient.valid.item()
    assert np.isnan(rank_deficient.offset)
    assert np.isinf(rank_deficient.condition)


def test_minimum_amplitude_is_a_phase_quality_gate():
    y = interferograms(0.7, amplitude=0.2)
    fit = fit_phase(y, STEPS, min_amplitude=0.3)

    assert fit.observations == STEPS.size
    assert not fit.valid.item()
    assert np.isnan(fit.phase_std)
    assert fit.amplitude == pytest.approx(0.2)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"standard_deviation": np.zeros(7)}, "standard_deviation"),
        ({"standard_deviation": np.ones(4)}, "standard_deviation"),
        ({"valid": np.ones(7)}, "valid"),
        ({"min_amplitude": -0.1}, "min_amplitude"),
        ({"rcond": 1}, "rcond"),
    ],
)
def test_invalid_inputs_are_explicit(kwargs, message):
    with pytest.raises(ValueError, match=message):
        fit_phase(interferograms(0), STEPS, **kwargs)


def test_masked_arrays_do_not_silently_use_their_hidden_values():
    data = np.ma.array(interferograms(0.3), mask=[0, 0, 1, 0, 1, 0, 0])
    data.data[data.mask] = 1000
    fit = fit_phase(data, STEPS)

    assert fit.observations == 5
    assert fit.phase == pytest.approx(0.3)


def test_mask_groups_and_batches_agree_across_large_sets_of_pixels():
    angles = np.linspace(-2.0, 4.0, 17, endpoint=False)
    phase = np.linspace(-3, 3, 67004)
    frames = interferograms(phase, steps=angles)
    frames[11, -8:] = np.nan

    fit = fit_phase(frames, angles)

    np.testing.assert_allclose(phase_error(fit.phase, phase), 0, atol=1e-13)
    np.testing.assert_array_equal(fit.observations[-9:], [17, *([16] * 8)])


def test_a_masked_calibration_value_requires_an_explicit_replacement():
    angles = np.ma.array(STEPS, mask=[0, 0, 0, 1, 0, 0, 0])
    with pytest.raises(ValueError, match="steps"):
        fit_phase(interferograms(0.3), angles)

    sigma = np.ma.array(np.ones_like(STEPS), mask=angles.mask)
    with pytest.raises(ValueError, match="standard_deviation"):
        fit_phase(interferograms(0.3), STEPS, standard_deviation=sigma)

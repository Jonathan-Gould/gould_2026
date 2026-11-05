import numpy as np
import pytest

from gould_2026.estimator import ArrayWithTime
from gould_2026.stim_regressor import StimAutoReg, StimRegressor


def test_stim_matching_uses_absolute_time_tolerance():
    model = StimRegressor(attempt_correction=False)
    model.dt = 0.01
    model.stim_delay = 0
    stim = ArrayWithTime([[1.0]], 10_000.0)
    model.last_seen_stims.append(stim)

    assert len(model.get_stim_to_correct_for(10_000.05)) == 0
    np.testing.assert_array_equal(model.get_stim_to_correct_for(10_000.0), [1.0])


def test_incomplete_correction_history_is_discarded_without_fitting():
    model = StimAutoReg(n_steps_to_consider=2)
    model.observe_new_correction(ArrayWithTime([1.0, 1.0], 0.0))
    model.observe_new_correction(ArrayWithTime([1.0, 1.0], 1.0))

    model.observe(
        ArrayWithTime([1.0, 1.0], 2.0),
        pred_callback=lambda: np.array([0.0, 0.0]),
        dt=1.0,
    )

    assert len(model.previous_corrections) == 1
    assert model.previous_corrections[0].t == 1.0
    np.testing.assert_array_equal(model.training_data[0], [[1.0, 1.0]])
    assert np.isnan(model.coeffs).all()


def test_stim_autoreg_rejects_observations_off_the_sample_grid():
    model = StimAutoReg(n_steps_to_consider=2)
    model.observe_new_correction(ArrayWithTime([1.0], 0.0))

    with pytest.raises(ValueError, match="not aligned"):
        model.observe(
            ArrayWithTime([1.0], 1.5),
            pred_callback=lambda: np.array([0.0]),
            dt=1.0,
        )

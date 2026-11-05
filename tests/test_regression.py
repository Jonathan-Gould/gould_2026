import numpy as np
import pytest

from gould_2026.estimator import ArrayWithTime
from gould_2026.regression import KernelRegressor


def test_preq_error_preserves_input_timestamps_when_output_is_untimed():
    regressor = KernelRegressor(maxlen=3, log_level=2)
    x = ArrayWithTime(np.array([1.0, 2.0]), 12.5)

    regressor.observe(x, np.array([3.0]))

    error = regressor.log["preq_errors"][0]
    assert isinstance(error, ArrayWithTime)
    assert error.t == 12.5


def test_observe_rejects_changed_number_of_input_features():
    regressor = KernelRegressor(maxlen=3)
    regressor.observe([np.array([1.0]), np.array([2.0])], np.array([3.0]))

    with pytest.raises(ValueError, match="expected 2 input features, got 1"):
        regressor.observe([np.array([4.0])], np.array([5.0]))


def test_observe_rejects_changed_input_feature_size():
    regressor = KernelRegressor(maxlen=3)
    regressor.observe([np.array([1.0, 2.0])], np.array([3.0]))

    with pytest.raises(ValueError, match="expected input feature size 2, got 1"):
        regressor.observe([np.array([4.0])], np.array([5.0]))


@pytest.mark.parametrize("maxlen", [0, 1, 2])
def test_kernel_regressor_rejects_maxlen_below_three(maxlen):
    with pytest.raises(ValueError, match="maxlen must be at least 3"):
        KernelRegressor(maxlen=maxlen)

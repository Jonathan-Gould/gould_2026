import numpy as np
import pytest

from gould_2026.dimension_reduction.prosvd import BaseProSVD, proSVD
from gould_2026.estimator import ArrayWithTime


@pytest.mark.parametrize("decay_alpha", [0.0, 0.5, 1])
def test_decay_factor_weights_old_data_without_attenuating_new_data(decay_alpha):
    model = BaseProSVD(k=1, decay_alpha=decay_alpha)
    model.initialize(np.ones((1, 2)))

    model.updateSVD(np.ones((1, 2)))

    np.testing.assert_allclose(model.get_cov_matrix(low_d=True), [[1.0]])


def test_initialization_preserves_single_channel_dimension():
    model = proSVD(k=1, init_size=2)

    model.pre_initialization_fit_for_X(np.ones((2, 1)))

    assert model.Q.shape == (1, 1)
    assert model.is_initialized


def test_distance_over_time_preserves_nan_snapshots():
    model = proSVD(k=1, log_level=2)
    model.log["Q"] = [ArrayWithTime([[np.nan]], 0.0)]

    distances = model.get_distance_from_subspace_over_time(np.ones((1, 1)))

    assert distances.shape == (1,)
    assert np.isnan(distances[0])

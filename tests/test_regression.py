import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gould_2026.estimator import ArrayWithTime
from gould_2026 import regression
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


@pytest.mark.parametrize(("maxlen", "n_observed"), [(40, 5), (40, 29), (40, 30), (40, 35), (40, 41), (3, 5)])
def test_masked_loo_matches_unpadded_loss_and_gradient(maxlen, n_observed):
    rng = np.random.default_rng(42)
    sample = rng.permutation(min(n_observed, maxlen))[:30]
    batch_size = min(30, maxlen)
    padded_sample = np.pad(sample, (0, batch_size - len(sample)))
    sample_valid = np.arange(batch_size) < len(sample)
    valid = jnp.arange(maxlen) < n_observed
    inputs = [jnp.where(valid[:, None], jnp.asarray(rng.normal(size=(maxlen, 2))), 0),
              jnp.where(valid[:, None], jnp.asarray(rng.normal(size=(maxlen, 1))), 0)]
    outputs = jnp.where(valid[:, None], jnp.asarray(rng.normal(size=(maxlen, 2))), 0)
    log_scales = jnp.array([-0.5, 0.3])

    def unpadded_loss(sample, scales, inputs, outputs, valid):
        errors = regression._batched_loo_squared_error(sample, scales, inputs, outputs, valid)
        return jnp.mean(errors)

    reference = jax.jit(jax.value_and_grad(unpadded_loss, argnums=1))
    expected_loss, expected_grad = reference(sample, log_scales, inputs, outputs, valid)
    loss, grad = regression._loo_mse_and_grad(
        padded_sample, sample_valid, log_scales, inputs, outputs, valid
    )
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-5, atol=1e-6)
    # Different batch shapes can select different float32 matrix-multiplication kernels.
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("maxlen", [3, 40])
def test_reweight_uses_fixed_shape_and_preserves_sampling(monkeypatch, maxlen):
    trace_count = 0
    samples = []

    def traced_loss(*args):
        nonlocal trace_count
        trace_count += 1
        return regression._loo_mse(*args)

    compiled = jax.jit(jax.value_and_grad(traced_loss, argnums=2))

    def capture(sample, sample_valid, *args):
        samples.append((sample.copy(), sample_valid.copy()))
        return compiled(sample, sample_valid, *args)

    monkeypatch.setattr(regression, "_loo_mse_and_grad", capture)
    regressor = KernelRegressor(length_scales=[0.1], maxlen=maxlen, rng=np.random.default_rng(17))
    expected_rng = np.random.default_rng(17)

    for i in range(35):
        regressor.observe([np.array([i / 10])], np.array([np.sin(i)]))
        if i >= 4:
            sample, sample_valid = samples[-1]
            expected = expected_rng.permutation(min(i + 1, maxlen))[:30]
            assert sample.shape == sample_valid.shape == (min(30, maxlen),)
            np.testing.assert_array_equal(sample[sample_valid], expected)
            np.testing.assert_array_equal(sample[~sample_valid], 0)
            assert np.isfinite(np.asarray(regressor.log_length_scales)).all()

    assert len(samples) == 31
    assert trace_count == 1

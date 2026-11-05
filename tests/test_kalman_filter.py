import numpy as np

from gould_2026.prediction.kalman_filter import KalmanFilter


def test_inference_step_uses_kalman_gain_for_covariance_update():
    state = np.zeros((1, 2))
    state_var = np.array([[2.0, 0.3], [0.3, 1.0]])
    transition = np.eye(2)
    observation = np.array([[1.0], [2.0]])
    process_noise = np.zeros((2, 2))
    observation_noise = np.array([[0.5]])

    _, updated_var = KalmanFilter.inference_step(
        state,
        state_var,
        A=transition,
        C=observation,
        W=process_noise,
        Q=observation_noise,
        X_mean=np.zeros(2),
        Y_mean=np.zeros(1),
        Y=np.zeros(1),
    )

    kalman_gain = (
        state_var
        @ observation
        @ np.linalg.pinv(observation.T @ state_var @ observation + observation_noise)
    )
    expected_var = (np.eye(2) - kalman_gain @ observation.T) @ state_var
    np.testing.assert_allclose(updated_var, expected_var)


def test_fit_normalizes_noise_covariances_by_sample_count():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(20, 2))
    Y = rng.normal(size=(20, 3))

    model = KalmanFilter(subtract_means=False)
    model.fit(X, Y)

    state_residuals = X[1:] - X[:-1] @ model.A
    observation_residuals = Y - X @ model.C
    expected_W = state_residuals.T @ state_residuals / len(state_residuals)
    expected_Q = observation_residuals.T @ observation_residuals / len(observation_residuals)

    np.testing.assert_allclose(model.W, expected_W)
    np.testing.assert_allclose(model.Q, expected_Q)


def test_fit_excludes_transitions_between_independent_sequences():
    rng = np.random.default_rng(7)
    sequences = [rng.normal(size=(8, 1, 2)), rng.normal(size=(9, 1, 2))]
    observations = [rng.normal(size=(8, 1, 3)), rng.normal(size=(9, 1, 3))]

    model = KalmanFilter(subtract_means=False)
    model.fit(sequences, observations)

    residuals = np.vstack(
        [
            sequence[1:, 0] - sequence[:-1, 0] @ model.A
            for sequence in sequences
        ]
    )
    expected_W = residuals.T @ residuals / len(residuals)

    np.testing.assert_allclose(model.W, expected_W)

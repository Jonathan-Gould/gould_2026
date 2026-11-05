import numpy as np
import pytest

from gould_2026.estimator import ArrayWithTime
from gould_2026.sim_stim import SimStimConfig, run_sim_stim

# bypass the on-disk cache wrapper
_run = run_sim_stim.__wrapped__


def _data():
    rng = np.random.default_rng(0)
    return ArrayWithTime(rng.normal(size=(100, 3)), t=np.arange(100) / 100)


def _config(**kwargs):
    return SimStimConfig(prosvd_k=2, initial_nostim_period=0.2, **kwargs)


def test_run_sim_stim_does_not_process_samples_after_exit_time():
    result = _run(_data(), np.random.default_rng(1), _config(exit_time=0.5))

    t = np.asarray(result.log['high_d_without_stim'].t)
    assert t.max() <= 0.5 + 1e-12
    assert np.isclose(t.max(), 0.5)


def test_run_sim_stim_smoke():
    result = _run(_data(), np.random.default_rng(1), _config(exit_time=0.8))

    assert result.log['high_d_with_stim'].shape[1] == 3
    assert len(result.log['latents']) > 0
    assert 'timing_log' in result.log


def test_run_sim_stim_rejects_nonzero_mid_run_delay_switch():
    with pytest.raises(NotImplementedError):
        _run(_data(), np.random.default_rng(1), _config(delay_switch_time=0.5, delay_switch_amount=2))

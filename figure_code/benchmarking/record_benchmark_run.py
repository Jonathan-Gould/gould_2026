from gould_2026.datasets import Odoherty21Dataset
from gould_2026.prediction.kalman_filter import StreamingKalmanFilter
import numpy as np
import functools

from gould_2026.sim_stim import run_sim_stim, SimStimConfig, OptimizationMethod, StimResponseModelType
from gould_2026.save_to_cache import save_to_cache

@save_to_cache('benchmarking_dataset_cache', '/mnt/data/gould_2026_cache')
def get_dataset():
    return Odoherty21Dataset().neural_data

if __name__ == '__main__':
    import argparse
    import pathlib

    parser = argparse.ArgumentParser()

    parser.add_argument("-o", "--output", type=pathlib.Path, required=True)
    parser.add_argument("--dimred_type", type=str, required=True, choices=['prosvd', 'sjpca'])
    args = parser.parse_args()



    rng = np.random.default_rng(0) # sfc64?
    neural_data = get_dataset()

    config = SimStimConfig(
        optimization_method=OptimizationMethod.LBFGS,
        u_to_s_model_type=StimResponseModelType.KERNEL_REGRESSED,
        last_dim_red=args.dimred_type,
        stim_reg_maxlen=200,
    )

    sim_result = run_sim_stim(
        neural_data,
        rng,
        config,
        _recalculate_cache_value=True,
    )
    print(f"{sim_result.log['timing_log'].init_time = }")
    print(f"{sim_result.log['timing_log'].loop_time = }")

    sim_result.timing_df.to_csv(args.output, index=False)

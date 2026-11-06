from gould_2026.datasets import Odoherty21Dataset
from gould_2026.prediction.kalman_filter import StreamingKalmanFilter
import numpy as np
import functools


import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")


from gould_2026.sim_stim import run_sim_stim, SimStimConfig, OptimizationMethod, StimResponseModelType, StimDirectionType
from gould_2026.save_to_cache import save_to_cache

@save_to_cache('benchmarking_dataset_cache', '/mnt/data/gould_2026_cache')
def get_dataset():
    return Odoherty21Dataset().neural_data

if __name__ == '__main__':
    import argparse
    import pathlib

    parser = argparse.ArgumentParser()

    parser.add_argument("-o", "--output", type=pathlib.Path, default='./benchmark.csv', required=False)
    parser.add_argument("--dimred_type", type=str, required=False, default='prosvd', choices=['prosvd', 'sjpca'])
    args = parser.parse_args()



    rng = np.random.default_rng(0) # sfc64?
    neural_data = get_dataset()

    config = SimStimConfig(
        optimization_method=OptimizationMethod.LBFGS,
        u_to_s_model_type=StimResponseModelType.KERNEL_REGRESSED,
        stim_direction_type = StimDirectionType.RANDOM,
        last_dim_red=args.dimred_type,
        stim_reg_maxlen=200,
        optimization_n_previous = 0,
        optimization_n_random = 1,
    )

    sim_result = run_sim_stim(
        neural_data,
        rng,
        config,
        _recalculate_cache_value=True,
    )
    print(f"{sim_result.log['timing_log'].init_time = }")
    print(f"{sim_result.log['timing_log'].loop_time = }")
    print(f"{jax.default_backend() = }")
    print(f"{jax.numpy.array([1.0], dtype=jax.numpy.float64).dtype = }")


    if args.output.exists():
        backup_path = args.output.with_name(
            f"{args.output.stem}.backup{args.output.suffix}"
        )
        backup_number = 1
        while backup_path.exists():
            backup_path = args.output.with_name(
                f"{args.output.stem}.backup.{backup_number}{args.output.suffix}"
            )
            backup_number += 1
        args.output.rename(backup_path)

    sim_result.timing_df.to_csv(args.output, index=False)

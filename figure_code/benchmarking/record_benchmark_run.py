import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import os
import pathlib
import shutil
import uuid
import warnings

from benchmark_environment_utils import git_metadata, read_metadata_file, runtime_metadata, package_versions, json_value, append_manifest, THREAD_ENV

import numpy as np
import jax

from gould_2026.datasets import Odoherty21Dataset
from gould_2026.sim_stim import run_sim_stim, SimStimConfig, OptimizationMethod, StimResponseModelType, StimDirectionType
from gould_2026.save_to_cache import save_to_cache



@save_to_cache('benchmarking_dataset_cache', '/mnt/data/gould_2026_cache')
def get_dataset():
    return Odoherty21Dataset().neural_data




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--output', type=pathlib.Path, default=pathlib.Path('./benchmark.csv'))
    parser.add_argument('--option-table-output', type=pathlib.Path, help='Manifest CSV (default: benchmark_runs.csv alongside the output)')
    parser.add_argument('--dimred_type', default='prosvd', choices=['prosvd', 'sjpca'])
    args = parser.parse_args()
    manifest_path = args.option_table_output or args.output.parent / 'benchmark_runs.csv'
    if manifest_path.resolve() == args.output.resolve():
        parser.error('The manifest and timing output must be different files')
    run_id = uuid.uuid4().hex
    timing_path = args.output.with_name(f'{args.output.stem}.{run_id}{args.output.suffix}')
    seed = 0
    config = SimStimConfig(
        optimization_method=OptimizationMethod.LBFGS,
        u_to_s_model_type=StimResponseModelType.KERNEL_REGRESSED,
        stim_direction_type=StimDirectionType.RANDOM,
        last_dim_red=args.dimred_type,
        stim_reg_maxlen=200,
        optimization_n_previous=0,
        optimization_n_random=1,
    )
    errors = []
    commit, dirty = git_metadata(errors)
    row = {
        'run_id': run_id,
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'failed', 'error': '', 'timing_file': '',
        'output_file': str(args.output.resolve()),
        'git_commit': commit, 'git_dirty': dirty,
        'boot_cmdline': read_metadata_file(pathlib.Path('/proc/cmdline'), errors),
        'runtime_state': json_value(runtime_metadata(errors)),
        'thread_environment': json_value({key: os.environ.get(key) for key in THREAD_ENV}),
        'benchmark_config': json_value(asdict(config)), 'random_seed': seed,
        'versions': json_value(package_versions(errors)),
        'jax_backend': '', 'jax_dtype': '', 'metadata_errors': '',
    }
    try:
        neural_data = get_dataset()
        sim_result = run_sim_stim(neural_data, np.random.default_rng(seed), config, _recalculate_cache_value=True)
        print(f"{sim_result.log['timing_log'].init_time = }")
        print(f"{sim_result.log['timing_log'].loop_time = }")
        row['jax_backend'] = jax.default_backend()
        row['jax_dtype'] = str(jax.numpy.array([1.0], dtype=jax.numpy.float64).dtype)
        print(f"jax backend = {row['jax_backend']}")
        print(f"jax dtype = {row['jax_dtype']}")
        sim_result.timing_df.to_csv(timing_path, index=False)
        row['timing_file'] = str(timing_path.resolve())
        shutil.copyfile(timing_path, args.output)
        row['status'] = 'success'
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        row['metadata_errors'] = json_value(errors)
        if errors:
            warnings.warn('Some benchmark metadata was unavailable; see metadata_errors in the manifest.')
        append_manifest(manifest_path, row)
        print(f'Benchmark manifest: {manifest_path}; run ID: {run_id}')


if __name__ == '__main__':
    main()

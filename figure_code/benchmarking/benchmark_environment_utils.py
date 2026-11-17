import subprocess
import json
import pathlib
import platform
import sys
import importlib.metadata
import os
from filelock import FileLock
from enum import Enum
import csv

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
CPU_SYSFS = pathlib.Path('/sys/devices/system/cpu')
THREAD_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'XLA_FLAGS',
              'JAX_NUM_THREADS', 'JAX_PLATFORMS', 'JAX_ENABLE_X64')
MANIFEST_FIELDS = ('run_id', 'timestamp_utc', 'status', 'error', 'timing_file',
                   'output_file', 'git_commit', 'git_dirty', 'boot_cmdline',
                   'runtime_state', 'thread_environment', 'benchmark_config',
                   'random_seed', 'versions', 'jax_backend', 'jax_dtype', 'metadata_errors',
                   'networking')



def json_default(value):
    if isinstance(value, Enum):
        return value.value
    if callable(value) and hasattr(value, '__module__') and hasattr(value, '__qualname__'):
        return f'{value.__module__}.{value.__qualname__}'
    raise TypeError(f'Cannot serialize {type(value).__name__} in benchmark metadata')


def json_value(value):
    return json.dumps(value, default=json_default, sort_keys=True)


def read_metadata_file(path, errors):
    try:
        return path.read_text().strip()
    except OSError as exc:
        errors.append(f'{path}: {exc}')
        return None


def git_metadata(errors):
    def git(*args):
        try:
            return subprocess.run(['git', '-C', str(PROJECT_ROOT), *args], check=True,
                                  capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"git {' '.join(args)}: {exc}")
            return None

    commit = git('rev-parse', 'HEAD')
    status = git('status', '--porcelain', '--untracked-files=normal')
    return commit, None if status is None else bool(status)


def systemd_state(unit, errors):
    try:
        result = subprocess.run(['systemctl', 'is-active', unit], capture_output=True,
                                text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f'systemctl {unit}: {exc}')
        return None
    state = result.stdout.strip()
    if state in {'active', 'inactive', 'failed', 'activating', 'deactivating', 'reloading'}:
        return state
    errors.append(f"systemctl {unit}: {result.stderr.strip() or state or 'no status'}")
    return None


def networking_state(errors):
    try:
        result = subprocess.run(['nmcli', 'networking'], check=True, capture_output=True,
                                text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f'nmcli networking: {exc}')
        return None
    state = result.stdout.strip()
    if state in {'enabled', 'disabled'}:
        return state
    errors.append(f'nmcli networking: unexpected status {state!r}')
    return None


def runtime_metadata(errors):
    state = {
        'hostname': platform.node(),
        'kernel': platform.release(),
        'cpu_model': None,
        'online_cpus': read_metadata_file(CPU_SYSFS / 'online', errors),
        'isolated_cpus': read_metadata_file(CPU_SYSFS / 'isolated', errors),
        'nohz_full_cpus': read_metadata_file(CPU_SYSFS / 'nohz_full', errors),
        'smt_active': read_metadata_file(CPU_SYSFS / 'smt/active', errors),
        'default_irq_affinity': read_metadata_file(pathlib.Path('/proc/irq/default_smp_affinity'), errors),
        'display_manager': systemd_state('display-manager.service', errors),
        'graphical_target': systemd_state('graphical.target', errors),
        'irqbalance': systemd_state('irqbalance.service', errors),
    }
    cpuinfo = read_metadata_file(pathlib.Path('/proc/cpuinfo'), errors)
    if cpuinfo is not None:
        state['cpu_model'] = next((line.split(':', 1)[1].strip() for line in cpuinfo.splitlines()
                                   if line.startswith('model name') and ':' in line), None)
    try:
        cpus = sorted(os.sched_getaffinity(0))
        state['affinity_cpus'] = cpus
    except (AttributeError, OSError) as exc:
        errors.append(f'CPU affinity: {exc}')
        cpus = []
        state['affinity_cpus'] = None
    try:
        state['nice'] = os.getpriority(os.PRIO_PROCESS, 0)
    except (AttributeError, OSError) as exc:
        errors.append(f'nice: {exc}')
        state['nice'] = None
    state['cpu_frequency_settings'] = {
        str(cpu): {
            'driver': read_metadata_file(CPU_SYSFS / f'cpu{cpu}/cpufreq/scaling_driver', errors),
            'governor': read_metadata_file(CPU_SYSFS / f'cpu{cpu}/cpufreq/scaling_governor', errors),
            'energy_performance_preference': read_metadata_file(
                CPU_SYSFS / f'cpu{cpu}/cpufreq/energy_performance_preference', errors),
        } for cpu in cpus
    }
    return state


def package_versions(errors):
    versions = {'python': sys.version, 'python_executable': sys.executable}
    for package in ('gould_2026', 'numpy', 'scipy', 'pandas', 'jax', 'jaxlib', 'jaxopt'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            versions[package] = None
            errors.append(f'package version {package}: {exc}')
    return versions


def append_manifest(path, row):
    with FileLock(str(path) + '.lock'):
        exists = path.exists() and path.stat().st_size > 0
        if exists:
            with path.open(newline='', encoding='utf-8') as file:
                header = next(csv.reader(file), None)
            if header != list(MANIFEST_FIELDS):
                raise ValueError(f'Manifest {path} has an incompatible CSV header')
        with path.open('a', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            if not exists:
                writer.writeheader()
            writer.writerow(row)

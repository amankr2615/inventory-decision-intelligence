"""Shared MLflow tracking utilities for the inventory assignment."""
from contextlib import contextmanager
from pathlib import Path
import math
import os
import platform
import sys
import time
import tracemalloc

import mlflow
from .config_loader import load_config, PROJECT_ROOT


@contextmanager
def tracked_run(run_name, module, seed=None, retrospective=False,
                tracking_uri=None, config_path=None):
    """Track a run and propagate errors so MLflow can mark failures.

    Memory measures Python allocations, not total process or GPU memory.
    Retrospective runs measure logging time, not original experiment time.
    """
    config = load_config(config_path)
    uri = tracking_uri or os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000')
    if mlflow.active_run() is not None:
        raise RuntimeError('Finish the active MLflow run first.')
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config['experiment']['experiment_name'])
    # Use the verified configuration and label historical imports explicitly.
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({'module': str(module),
                         'record_type': 'retrospective' if retrospective else 'live',
                         'config_hash': config['metadata']['config_hash'],
                         'python_version': platform.python_version(),
                         'mlflow_version': mlflow.__version__,
                         'platform': platform.platform(),
                         'inventory_data_type': config['metadata']['inventory_data_type']})
        if seed is not None:
            mlflow.log_param('random_seed', seed)
        mlflow.log_dict(config, 'configuration/config.json')
        register = PROJECT_ROOT / config['metadata']['source_of_truth']
        mlflow.log_artifact(str(register), 'configuration')
        # Avoid resetting a memory profiler owned by another caller.
        owns_profiler = not tracemalloc.is_tracing()
        if owns_profiler:
            tracemalloc.start()
        start = time.perf_counter()
        try:
            yield run
        finally:
            elapsed = time.perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1] if owns_profiler else None
            if owns_profiler:
                tracemalloc.stop()
            # Do not mask an original experiment exception with a logging error.
            if sys.exc_info()[0] is None:
                prefix = 'logging' if retrospective else 'run_body'
                mlflow.log_metric(prefix + '_seconds', elapsed)
                if peak is not None:
                    mlflow.log_metric(prefix + '_python_peak_mib', peak / 1024**2)


def log_parameters(parameters):
    """Log scalar parameters within an explicitly managed run."""
    if mlflow.active_run() is None:
        raise RuntimeError('No active tracked run.')
    mlflow.log_params(parameters)


def log_metrics(metrics, step=0):
    """Reject nonfinite metrics before sending them to the server."""
    if mlflow.active_run() is None:
        raise RuntimeError('No active tracked run.')
    values = {key: float(value) for key, value in metrics.items()}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError('Metrics must be finite.')
    mlflow.log_metrics(values, step=step)


def log_artifact(path, artifact_path=None):
    """Upload a file, resolving relative paths against the project root."""
    if mlflow.active_run() is None:
        raise RuntimeError('No active tracked run.')
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(path)
    mlflow.log_artifact(str(path), artifact_path)

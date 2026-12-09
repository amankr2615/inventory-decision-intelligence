"""Execute the Module 01 notebook from a fresh kernel.

Run from the project root: python -m src.module01
Optional MLflow logging: python -m src.module01 --track
"""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track', action='store_true', help='Log to the running MLflow server on port 5001.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    notebook = root / 'notebooks/01_data_exploration.ipynb'
    for path in [notebook, root / 'src/inventory_sim.py', root / 'src/config_loader.py', *[root / 'data' / name for name in ('sales_train_validation.csv', 'calendar.csv', 'sell_prices.csv')]]:
        if not path.is_file():
            raise FileNotFoundError(path)

    # Use the current virtual environment, not a possibly stale notebook kernel.
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    import pyarrow.parquet as pq

    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['NO_PROXY'] = os.environ['no_proxy'] = 'localhost,127.0.0.1'
    nb = nbformat.read(notebook, as_version=4)
    cells = []
    final_count = 0
    for cell in nb.cells:
        if cell.cell_type == 'code':
            source = cell.source
            # Skip superseded tracking and interactive connectivity checks.
            if 'Consolidated module results and experiment tracking' in source or 'Verify MLflow connectivity on port 5001' in source:
                continue
            if 'MLflow Tracking and Final Execution Summary' in source:
                final_count += 1
                source = source.replace('float(simulation_seconds)', 'float(final_runtime)').replace('{simulation_seconds:.4f}', '{final_runtime:.4f}')
                if not args.track:
                    marker = '    experiment = mlflow.set_experiment('
                    if marker not in source:
                        raise RuntimeError('Final tracking cell changed; review runner before executing.')
                    # The existing exception handler preserves local reports.
                    source = source.replace(marker, '    raise RuntimeError("MLflow intentionally skipped; use --track to enable")\n' + marker, 1)
                cell.source = source
            cell.outputs = []
            cell.execution_count = None
        cells.append(cell)
    if final_count != 1:
        raise RuntimeError('Expected exactly one final MLflow summary cell.')
    nb.cells = cells
    output = root / 'outputs/reports/M01_executed.ipynb'
    output.parent.mkdir(parents=True, exist_ok=True)
    # A fresh kernel executes the existing notebook without editing its source.
    km = KernelManager(kernel_name='python3')
    km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client = NotebookClient(nb, km=km, timeout=900, resources={'metadata': {'path': str(root)}}, allow_errors=False)
    print('Executing Module 01; this regenerates processed datasets and reports.', flush=True)
    try:
        client.execute(cwd=str(root))
    finally:
        nbformat.write(nb, output)
    # Check generated outputs, not merely notebook execution status.
    for name, rows, cols in [('inventory_simulation_truth',1168000,117), ('inventory_observable',1168000,36), ('sku_master',1600,22), ('inventory_evaluation_labels',1168000,33)]:
        metadata = pq.ParquetFile(root / 'data/processed' / (name + '.parquet')).metadata
        if (metadata.num_rows, metadata.num_columns) != (rows, cols):
            raise RuntimeError(f'Unexpected schema: {name}')
    summary = json.loads((output.parent / 'M01_final_summary.json').read_text())
    if not summary['validation'] or not all(summary['validation'].values()):
        raise RuntimeError('Final validation failed.')
    if args.track and summary['mlflow']['status'] != 'COMPLETED':
        raise RuntimeError('Requested MLflow tracking did not complete.')
    print('Module 01 dataset generation and validation: PASS')
    print('Executed notebook:', output)
    print('MLflow:', summary['mlflow']['status'] if args.track else 'intentionally skipped')


if __name__ == '__main__':
    main()

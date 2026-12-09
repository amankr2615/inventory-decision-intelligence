# The Shelf Is Empty. The System Disagrees.

**Aman Kumar | Eizen AI — Applied / Decision Science assessment**

A single-store inventory decision prototype that predicts material inventory discrepancies, estimates the economic value of counting and schedules a seven-day workforce plan. The data are M5-derived simulated inventory, not retailer inventory records.

## Reviewer quick start

Prerequisites: Python 3.11, project root as working directory, and the prepared reviewer artifacts extracted into their original paths. Create and activate a virtual environment first. With those prerequisites, the two application commands are:

```bash
python -m pip install -r requirements-app.txt
python -m streamlit run app.py
```

Open http://localhost:8501. This starts the artifact-backed demonstration without training. The two-minute startup target has not been independently verified on a clean machine. MLflow is optional for viewing the dashboard; run links require the original tracking data and service.

### Required reviewer artifacts

The raw M5 files and processed datasets are excluded from Git. Supply a separate private artifact archive containing `data/processed/`, `outputs/reports/`, `outputs/figures/`, and, for model reuse, `outputs/models/`. Extract at the repository root. Do not assume cloning alone provides these files. Include `config.json`, `docs/`, source and notebooks in the repository. The archive must be created from the candidate's actual local outputs; it is not supplied by this documentation package.

Check core integration with `python -m src.module08` after installing the full environment. This checks nine required artifacts, not every visualization. Inspect all nine application sections for missing files.

## Pipeline

| Module | Purpose |
|---|---|
| 00 | Formal problem, economics, assumptions and configuration |
| 01 | M5 selection, inventory simulation and observation contracts |
| 02 | Sixteen statistical questions and controlled experiments |
| 03 | Demand forecasting under censoring |
| 04 | Material-gap classification and signed magnitude prediction |
| 05 | Expected economic count value |
| 06 | CP-SAT/MILP and heuristic count scheduling |
| 07 | Production-scale design and scenario arithmetic |
| 08 | Artifact-backed interactive application |

M01 → M02/M03/M04 → M05 → M06 → M07/M08. M04 uses prequential demand proxies rather than actual cross-fitted M03 predictions; M05 integrates M03 forecasts. MLflow tracks experiments, not live production inventory.

## Reported local results

| Measure | Result |
|---|---:|
| SKU-days | 1,168,000 |
| Post-burn-in any/material gap prevalence | 64.24% / 45.71% |
| Best demand MAE improvement vs seasonal naive | 19.43% |
| Censoring correction absolute bias reduction / MAE increase | 47.38% / 1.61% |
| CatBoost / operational IPW LightGBM PR-AUC | 0.821394 / 0.816719 |
| Operational retrospective precision | 97.86% |
| Seven-day CP-SAT counts / labour | 411 / 1,632.13 min |
| Mandatory obligations served / late | 347 / 338 |
| CP-SAT estimated net value | −$331.06 |
| Estimated improvement vs random / ABC | $62.33 / $47.76 |
| Estimated improvement vs aisle-aware greedy | $0.51 |
| Production base processing projection | 49.17 min; $32.22 ideal compute/day |

These are reported local simulation results, not independently reproduced retail outcomes. Strict compliance is infeasible at the inherited starting state. Only the missed-obligation CP-SAT stage is proven optimal. Canonical TFT interpretation, complete counterfactual replay and sustained rolling compliance are outstanding. See `LIMITATIONS.md`.

## Full reproduction (separate from demo)

Use Python 3.11.9 (original platform: Apple Silicon macOS). Install OpenMP for LightGBM on macOS (`brew install libomp` if Homebrew is available). Install `requirements.txt` into a fresh environment only after validating the final dependency snapshot; the supplied Protobuf pin and OR-Tools combination require local confirmation. Register a notebook kernel if needed:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name eizen --display-name "Python (eizen)"
```

Obtain the M5 Forecasting Accuracy dataset from https://www.kaggle.com/competitions/m5-forecasting-accuracy/data and place `sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv` in `data/`. The configured source is CA_1, 1,600 selected SKUs, days d_1184–d_1913, seed 42. Preserve the configuration and its integrity checks.

Run the Module 00 notebook first to validate the configuration and economics. For tracked runs start MLflow in a separate terminal:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --serve-artifacts --artifacts-destination "$(pwd)/mlruns" --host 127.0.0.1 --port 5001
```

Then execute in order from the root:

```bash
python -m src.module01 --track
python -m src.module02 --mlflow
python -m src.module03 --mlflow --kernel eizen
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m src.module04 --mlflow
python -m src.module05 --mlflow
python -m src.module06 --mlflow --seconds 20
python -m src.module07 --mlflow
python -m src.module08 --mlflow
python -m pytest -q
```

Execute the corresponding analysis notebooks to generate supplemental figures and reports (especially M05–M07) before the final application audit. The historical M04 run reused legacy checkpoints with `--reuse-legacy`; do not use that option for a fresh reproduction without the original trusted artifacts. Solver time limits and hardware can change results. Full reproduction is not a two-minute operation. Local candidate validation reported 143 passing tests; rerun to verify the current checkout.

## Documentation and evidence

`PROBLEM.md` contains intended and implemented formulations; `data_dictionary.md` defines data contracts; `LIMITATIONS.md` records incomplete requirements; `AI_USAGE.md` discloses substantial AI assistance and requires final candidate confirmation. `docs/` contains derivations, literature, assumptions and module notes. Reports and saved notebook outputs are the primary experiment evidence. Do not interpret the annualized scenario as measured savings.


## Reviewer Quick Start

The source repository and generated artifacts
are packaged separately.

### Reviewer Artifact Bundle

- Archive: reviewer_artifacts.zip
- Files: 230
- Compressed size: 133.29 MiB
- Archive integrity: PASS

Extract the bundle into the repository root,
subject to applicable data-sharing permissions.

    unzip reviewer_artifacts.zip

### Lightweight Application Setup

    python3.11 -m venv .venv-review
    source .venv-review/bin/activate
    python -m pip install -r requirements-app.txt
    python -m pip check
    python -m src.module08
    python -m streamlit run app.py --server.address 127.0.0.1

Model retraining and MLflow are not required
when the generated artifacts are available.

### Reproducibility Verification

Validated on macOS, Apple Silicon, Python 3.11.9.

| Validation | Result |
|---|---|
| Automated tests | 143 passed |
| Dependency compatibility | PASS |
| Independent reviewer environment | PASS |
| Archive integrity | PASS |
| Clean local Git checkout | PASS |
| Module 08 integration | PASS |
| Required artifacts | 9/9 |
| Application sections | 9/9 |

The clean-checkout test reused the independently
validated reviewer environment.

Full training reproducibility on another machine
has not been independently verified.

### Data Availability

Raw M5 competition data is excluded from Git.

Official dataset:
https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

Generated artifacts are distributed separately,
subject to applicable data-sharing permissions.

Without the artifact bundle, reviewers must
regenerate outputs using the documented pipeline.

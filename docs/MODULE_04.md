# Module 04 — Discrepancy prediction

## Objective and methodology
Predict material discrepancy direction (nonmaterial, positive, negative) and signed gap magnitude for horizons 1–14. Gap is book minus physical inventory; materiality is absolute gap ≥3 units or absolute gap times selling price ≥$10. Features use observable inventory, count history, demand statistics and prequential rolling demand proxies. Training uses observed future count outcomes without intervening counts, with clipped simulator inverse propensity weights for weighted models. Retrospective test labels use simulator truth on eligible untreated windows.

Chronological partitions: burn-in days 0–89, training 90–509, validation 510–619, test 620–729. Targets remain within their respective partitions. Neural encoders use 28-day windows, 35 input features, bounded samples, AdamW and early stopping. LightGBM probability calibration uses observed validation counts. The operational calibrated IPW LightGBM was fixed before test evaluation.

## Local execution and recovery
Run from project root in a fresh terminal process:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -u -m src.module04 --mlflow
```

The successful recovery run additionally used `--reuse-legacy` to adopt ten existing classical artifacts lacking original fingerprints. Do not use this flag for unknown or changed inputs. The original notebook stalled in PyTorch/OpenMP random permutation; single-thread execution and NumPy sampling bypassed the observed blocking path. Exact root cause was not independently isolated. All seven neural architectures completed on Apple MPS. The final notebook is an artifact audit, not a second training invocation. No retraining is required for viewing results.

## Results

| Metric | Observed result |
|---|---:|
| Training / validation / test records | 163,553 / 37,160 / 266,310 |
| Classification benchmarks | 16 |
| Classical artifacts reused | 10 |
| Neural architectures completed | 7 |
| Neural / total runtime (seconds) | 173.70 / 193.29 |
| Unit tests | 2 passed |
| Planning rows | 22,400 |

| Model | PR-AUC | ROC-AUC | Brier | Log loss |
|---|---:|---:|---:|---:|
| CatBoost | 0.821394 | 0.791237 | 0.186296 | 0.794083 |
| LightGBM unweighted calibrated | 0.818467 | 0.787082 | 0.187402 | 0.799924 |
| GRU | 0.817804 | 0.786070 | 0.187917 | 0.799080 |
| LightGBM IPW calibrated | 0.816719 | 0.785053 | 0.188316 | 0.803678 |
| LightGBM IPW | 0.814696 | 0.784120 | 0.189628 | 0.806489 |
| High activity | 0.639621 | 0.619928 | 0.246214 | 1.027348 |

CatBoost leads reported classification metrics; GRU leads neural PR-AUC and retrospective exposure captured. Calibration improves the weighted LightGBM metrics, but IPW does not outperform the unweighted variant on this test set. These are descriptive comparisons, not significance tests.

## Capacity-aware evaluation
Greedy probability ranking uses 240 daily labour minutes and four minutes per visited aisle. Results are averages over eligible retrospective evaluation days.

| Model | Counts | Minutes | Precision | Exposure (USD) |
|---|---:|---:|---:|---:|
| GRU | 80.57 | 239.73 | 0.9654 | 2923.70 |
| CatBoost | 77.57 | 239.87 | 0.9687 | 2811.69 |
| LightGBM IPW calibrated | 73.07 | 239.69 | 0.9786 | 2658.63 |
| Patch attention | 73.79 | 239.78 | 0.9855 | 2537.33 |
| High activity | 94.21 | 239.67 | 0.6339 | 1309.30 |

Operational precision lift is 2.0142 relative to candidate prevalence. Exposure is absolute gap times selling price, not profit. Different models lead classification, precision and exposure objectives; economic optimization remains a separate task.

## Artifacts and validation
- `data/processed/M04_discrepancy_predictions.parquet`: 266,310 × 14.
- `data/processed/M04_planning_predictions.parquet`: 22,400 × 14; 1,600 SKUs × 14 horizons from day 729.
- `outputs/reports/M04_leaderboard.csv`, `M04_capacity_metrics.csv`, `M04_horizon_metrics.csv`, `M04_neural_training.csv`, `M04_execution_summary.json`.
- `outputs/models/M04/`: classical and neural checkpoints, feature schema, scaler and recovery manifest.
- `notebooks/04_discrepancy_prediction.ipynb`: local artifact audit reported PASS.

Prediction probability consistency, quantile ordering, duplicate keys, planning coverage and labour budget checks passed locally. MLflow status FINISHED; run ID `1447e19d88794e51a5faba046e4ed4d4`. Training fingerprint recorded after legacy adoption: `a37495b88c8d5a343d7039c6828387aa0ab5b7b899693c47b48f2bc28fb1f5ca`.

## Handoff
Use the preselected calibrated IPW LightGBM planning probabilities in Module 05. Positive/negative unit predictions are unconditional; avoid double-discounting by class probability. Align future horizons 1–7 with count timing; horizon zero is unavailable. Quantile coverage and signed magnitude accuracy are not established by export checks. See LIMITATIONS.md for outstanding requirements. Execution PASS is not full rubric compliance.

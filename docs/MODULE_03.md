# Module 03 — Demand Forecasting Under Censoring

## Objective
Estimate daily demand for horizons 1–14 from observable M5-derived inventory records. Compare statistical baselines and matched raw/censoring-aware LightGBM models. Simulator truth is reserved for retrospective evaluation.

## Experimental design
1,600 SKUs, 730 days; burn-in 0–89, train 90–509, validation 510–619, test 620–729. Start-of-day origins, seven-day stride plus final complete window per split. 59/15/15 origins; 1,321,600/336,000/336,000 forecast rows. Thirty numeric features, historical windows ending before origin. Future price/promotion availability assumed. Seed 42, four threads. Observable risk flags identify offered zero-sales days with nonpositive book inventory or a three-day zero streak and historical mean >=1; impute from preceding 28-day eligible sales.

## Results (saved notebook execution)
| Model | MAE | RMSE | Bias |
|---|---:|---:|---:|
| P50 | 1.172986 | 2.449535 | -0.452997 |
| LightGBM raw | 1.215698 | 2.432816 | -0.236652 |
| ETS | 1.219355 | 2.443382 | -0.203746 |
| LightGBM corrected | 1.235288 | 2.434977 | -0.124521 |
| TSB | 1.250546 | 2.556890 | -0.201867 |
| SBA | 1.364393 | 2.673364 | -0.152267 |
| Croston | 1.390504 | 2.694879 | -0.016532 |
| Seasonal Naive | 1.455872 | 3.029817 | -0.202777 |

Selected trial 2 (zero-based): 127 leaves, minimum child samples 250, L2 5, 499 iterations, validation Poisson deviance 1.553154. Corrected model matches capacity. Absolute bias falls 47.38%, while MAE increases 1.61%. Gap-period RMSE falls from 2.211159 to 2.170734; overall RMSE increases slightly. No profitability claim follows from these results. P10–P90 empirical coverage 81.9705%, gap 80.6635%, no-gap 84.3687%; width 3.133853 units. Pinball losses 0.171265/0.586493/0.402747. Test crossing before sorting 0.0357%.

## Deliverables and integration
Ten M03 CSV reports, three PNG figures, five LightGBM boosters and feature schema. Rolling forecasts: 672,000 validation/test rows; daily forecasts: 352,000 rows. Expected demand uses corrected mean; P50 is median, not mean. Residual is observed sales minus expected demand and is available only on target_day+1. Validation predictions are influenced by tuning; Module 04 requires cross-fitted training residuals. Overlapping forecast windows are not independent observations. See limitations.

## Reproduction
On macOS Apple Silicon install OpenMP with `brew install libomp`; Python dependency LightGBM 4.7.0 was verified locally. From project root with the existing venv and MLflow server on port 5001, run `python -m src.module03 --mlflow --kernel eizen`. Saved notebook runtime 620.15 seconds; clean runner and MLflow remain to be verified locally. The runner logs fresh artifacts and hashes; it does not regenerate Module 01.

# Module 02 — Statistical Foundations

## 1. Objective

Establish the statistical foundations for demand forecasting, inventory discrepancy prediction, uncertainty estimation and economically informed inventory-counting decisions.

The experiments investigate the effects of intermittent demand, censored sales, selective labels, probability miscalibration and hierarchical forecast inconsistency.

## 2. Dataset and Experimental Design

The experiments reuse the validated inventory simulation dataset generated in Module 01.

| Parameter | Configuration |
|---|---|
| Dataset | inventory_simulation_truth.parquet |
| Stores | 1 |
| SKUs | 1,600 |
| Categories | 10 |
| Historical days | 730 |
| Total observations | 1,168,000 |
| Burn-in period | Days 0–89 |
| Training period | Days 90–509 |
| Validation period | Days 510–619 |
| Test period | Days 620–729 |
| Random seed | 42 |
| Daily labour capacity | 240 minutes |
| Aisle setup time | 4 minutes |

Chronological partitions are used to reduce temporal leakage. Privileged simulator variables are restricted to controlled statistical diagnostics, oracle-assisted estimation and retrospective evaluation.

## 3. Statistical Experiments

| Question | Methodology |
|---|---|
| Q1 | Poisson, Negative Binomial, ZIP, hurdle and approximate Tweedie likelihood comparison |
| Q2 | MAPE limitations, MASE, RMSSE, revenue-weighted RMSSE and pinball loss |
| Q3 | Croston, SBA, TSB and pooled Poisson regression |
| Q4 | Censored Poisson maximum-likelihood estimation |
| Q5 | Zero-sales streak identification |
| Q6 | False-positive probability and statistical power |
| Q7 | Poisson CUSUM and Monte Carlo average run length |
| Q8 | Benjamini–Hochberg and top-k selection |
| Q9 | Discrete-time discrepancy hazard estimation |
| Q10 | Selective labels and inverse propensity weighting |
| Q11 | Count intervention and descriptive treatment analysis |
| Q12 | Store-level randomized experiment power sensitivity |
| Q13 | Propensity-weighted Platt calibration and decision quality |
| Q14 | Rolling block conformal prediction |
| Q15 | Category-dependent miscalibration and ranking regret |
| Q16 | Hierarchical reconciliation using diagonal MinT |

## 4. Principal Findings

### 4.1 Demand Distribution and Intermittency

Negative Binomial likelihood provides the strongest held-out likelihood across all ten categories in the recorded experiment.

TSB achieves lower mean absolute error than the evaluated Croston, SBA and pooled Poisson regression baselines.

These findings motivate overdispersed and intermittent-demand forecasting approaches in Module 03.

### 4.2 Selective Observation

The legacy counting policy produces a non-representative sample of inventory discrepancies.

Inverse propensity weighting substantially reduces prevalence estimation bias when the simulator's true selection probabilities are available.

This motivates selection-aware model training and evaluation in Module 04.

### 4.3 Calibration and Economic Decisions

Improved probability calibration does not necessarily improve economic decisions.

The calibration experiment demonstrates a small improvement in Brier score alongside a small reduction in the realized economic proxy.

Category-specific miscalibration can alter SKU prioritization and produce economic ranking regret.

### 4.4 Predictive Uncertainty

Rolling block conformal prediction achieves high empirical marginal coverage but fails to achieve simultaneous coverage across the entire daily SKU population.

Selective observation and temporal dependence prevent a general population-wide coverage guarantee.

### 4.5 Hierarchical Reconciliation

Diagonal MinT eliminates aggregate forecast incoherence by construction.

The recorded experiment produces a small deterioration in SKU-level MAE alongside a marginal improvement in discrepancy capture.

Coherence and predictive accuracy are therefore treated as distinct evaluation objectives.

## 5. Operational Implications

- Demand forecasts should account for overdispersion, intermittency and stockout censoring.
- Discrepancy models should account for selective historical count labels.
- Probability calibration should be evaluated alongside economic decision quality.
- Uncertainty estimates should distinguish marginal and simultaneous coverage.
- Hierarchical consistency should be evaluated separately from SKU-level accuracy.
- Final inventory-counting decisions must incorporate economic value and operational constraints.

## 6. Reproducibility

Notebook:

`notebooks/02_statistical_foundations.ipynb`

Execution:

`python -m src.module02`

Generated artifacts:

- Numerical reports: `outputs/reports/M02_*.csv`
- Diagnostic figures: `outputs/figures/M02_*.png`
- Executed notebook: `outputs/reports/M02_executed.ipynb`
- Execution summary: `outputs/reports/M02_execution_summary.json`

MLflow tracking is available through the optional tracking argument of the execution runner.

## 7. Scope and Limitations

The module provides controlled statistical experiments rather than production-ready forecasting, causal inference or optimization systems.

Full hierarchical WRMSSE, additional sequential detection methods, exact causal treatment effects and deployable population-wide conformal guarantees remain unresolved.

Detailed methodological limitations are documented in LIMITATIONS.md.

## 8. Conclusion

Module 02 establishes the statistical basis for subsequent forecasting, discrepancy prediction, economic prioritization and constrained scheduling modules.

The results emphasize that statistical accuracy, uncertainty reliability, economic value and operational feasibility must be evaluated jointly.
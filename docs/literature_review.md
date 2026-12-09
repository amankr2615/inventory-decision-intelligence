# Literature Review and Research-to-Implementation Framework

**Project:** Retail Inventory Decision Intelligence System\
**Assignment:** The Shelf Is Empty. The System Disagrees.\
**Author:** Aman Kumar\
**Module:** 00 — Problem Formulation\
**Status:** Research-informed implementation design

---

## 1. Research Objective

The objective of this project is to develop an economically informed inventory counting system that identifies inventory discrepancies, estimates their operational consequences, and generates feasible workforce schedules.

The proposed system integrates five research areas:

1. Inventory record inaccuracy and count prioritization.
2. Retail stockout economics and censored demand.
3. Probabilistic multi-horizon forecasting.
4. Computationally efficient temporal forecasting.
5. Decision-aware learning and mathematical optimization.

The literature informs the system design, experimental methodology, baseline selection, economic assumptions and evaluation metrics.

Published findings are treated as external evidence rather than results achieved by this project.

---

## 2. Research Evidence Classification

The following classification is used throughout the project.

| Code | Classification | Meaning |
|---|---|---|
| R | Requirement | Explicit assignment requirement |
| V | Verified evidence | Finding supported by published research or inspected data |
| S | Simulation assumption | Configurable modelling or engineering assumption |
| U | Unvalidated assumption | Parameter requiring empirical validation |

A simulation parameter informed by published research remains a simulation assumption when transferred to a different retail environment.

---

## 3. Inventory Record Inaccuracy and Count Prioritization

### 3.1 Reference

DeHoratius, N., Holzapfel, A., Kuhn, H., Mersereau, A. J., and Sternbeck, M. (2023).

Evaluating Count Prioritization Procedures for Improving Inventory Accuracy in Retail Stores.

Manufacturing & Service Operations Management, 25(1), 288–306.

DOI: https://doi.org/10.1287/msom.2022.1119

### 3.2 Research findings

The study compares heuristic and probabilistic inventory counting policies using physical inventory audit data.

Its findings indicate that high-activity heuristics are effective for detecting inventory discrepancies, whereas low recorded inventory can be particularly informative for identifying unknown stockouts.

The best evaluated policies detected more than twice as many discrepancies and more than eight times as many unknown stockouts as random selection, respectively.

The paper also references earlier empirical evidence reporting approximately 65% inventory record inaccuracy.

These findings motivate objective-specific counting policies rather than a universal SKU ranking.

### 3.3 Project adaptation

The simulator distinguishes:

- Book inventory.
- True physical inventory.
- Accessible inventory.
- Signed inventory discrepancy.
- Unknown out-of-stock condition.
- Material inventory discrepancy.

The initial simulator calibration target is 60–70% inventory record inaccuracy, with 65% as the central historical anchor.

The calibration target applies to any nonzero inventory discrepancy, not exclusively material discrepancies.

### 3.4 Baseline policies

| Policy | Ranking criterion |
|---|---|
| RANDOM | Random SKU selection |
| ABC | Historical sales or inventory value |
| DAYS | Time since last physical count |
| SALES | Historical sales activity |
| INVENTORY_DEC | Descending recorded inventory |
| INVENTORY_INC | Ascending recorded inventory |
| PAST_ERROR | Estimated historical error accumulation |
| FORECASTED_SALES | Expected sales during zero-sales periods |
| RELATIVE_DAYS | Zero-sales duration normalized by expected inter-sale interval |
| BAYESIAN | Posterior inventory discrepancy probability |
| ECONOMIC_GREEDY | Expected marginal economic value |
| OPTIMIZED | Economic value under operational constraints |

### 3.5 Experimental validation

The policies will be compared using:

- Precision at actual counting capacity.
- Discrepancy detection lift.
- Unknown stockout detection lift.
- Absolute inventory error discovered.
- Material discrepancy detection.
- Recovered contribution margin.
- Net economic value per labour hour.
- Compliance with mandatory counting deadlines.

Comparisons will distinguish equal-count budgets from equal-labour budgets.

### 3.6 Limitations

The original study concerns a particular retailer and existing inventory correction processes.

Its reported detection improvements cannot be assumed to transfer directly to the simulated store.

---

## 4. Retail Stockout Economics

### 4.1 Reference

Gruen, T. W., and Corsten, D. (2007).

A Comprehensive Guide to Retail Out-of-Stock Reduction in the Fast-Moving Consumer Goods Industry.

ISBN: 978-3-905613-04-9.

### 4.2 Research findings

The report examines stockout measurement, consumer responses, inventory accuracy, demand estimation and operational causes of product unavailability.

Historical benchmarks include:

| Metric | Published benchmark |
|---|---:|
| Industry stockout rate | 8.3% |
| Estimated retailer sales loss | Approximately 4% |
| Exact inventory record accuracy | 32–45% |
| Same-brand substitution | 19% |
| Different-brand substitution | 26% |
| Purchase at another store | 31% |
| Delayed purchase | 15% |
| No purchase | 9% |

The combined historical substitution probability is 45%.

These findings are historical FMCG benchmarks, not observations from the M5 dataset.

### 4.3 Inventory state representation

The project distinguishes store-level physical inventory from customer-accessible inventory.

An item can be physically present while unavailable on the shelf.

Consequently, inventory record accuracy and on-shelf availability are evaluated separately.

A physical count corrects inventory information but does not necessarily restore product availability.

Misplacement may require a locate-and-restock action, while a genuine physical stockout may require replenishment.

### 4.4 Censored demand

Observed sales are not necessarily equivalent to latent customer demand.

Actual fulfilled demand is limited by accessible inventory.

The simulator explicitly represents:

- Latent demand.
- Fulfilled demand.
- Lost demand.
- Recorded POS sales.
- Transaction recording errors.

The forecasting module will compare naive observed-sales forecasting against censor-aware demand estimation.

### 4.5 Economic parameter provenance

| Parameter | Current baseline | Evidence status |
|---|---:|---|
| Substitution probability | 0.30 | Existing simulation assumption |
| Literature substitution scenario | 0.45 | Historical research benchmark |
| Recovery effectiveness | 0.70 | Unvalidated assumption |
| Contribution margin | 0.25 | Unvalidated assumption |
| Substitute margin retention | 0.80 | Unvalidated assumption |
| Hourly labour cost | $18 | Simulation assumption with historical illustrative precedent |
| Basket abandonment | 0.05 | Unvalidated assumption |
| Customer churn | 0.005 | Unvalidated assumption |

The proposed substitution baseline revision from 0.30 to 0.45 requires synchronized updates to the assumptions register, mathematical derivations, configuration and problem formulation.

Until that revision is applied, the existing baseline remains 0.30.

### 4.6 Economic evaluation

The conservative economic objective includes:

- Recoverable contribution margin.
- Substitution adjustment.
- Excess inventory costs.
- Labour cost.
- Aisle setup cost.
- Applicable false-positive penalties.

Basket abandonment and long-term customer retention will be evaluated separately as uncertain extended scenarios.

Indirect economic benefits must not be counted twice.

### 4.7 Limitations

The historical consumer response probabilities may not represent contemporary customer behaviour.

M5 does not contain customer-level baskets, actual physical inventory, substitution transactions or intraday shelf observations.

Therefore, customer behaviour and economic recovery are simulated rather than directly measured.

---

## 5. Temporal Fusion Transformer

### 5.1 Reference

Lim, B., Arik, S. O., Loeff, N., and Pfister, T. (2021).

Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting.

International Journal of Forecasting, 37(4), 1748–1764.

https://arxiv.org/abs/1912.09363

### 5.2 Research contribution

The Temporal Fusion Transformer integrates heterogeneous temporal inputs, recurrent processing, gated residual networks, variable selection and interpretable temporal attention.

The architecture distinguishes static covariates, historical observations and known future inputs.

Its probabilistic output supports multi-horizon quantile forecasting.

### 5.3 Published retail benchmark

Selected Favorita grocery forecasting results:

| Model | P50 risk | P90 risk |
|---|---:|---:|
| DeepAR | 0.574 | 0.230 |
| ConvTrans | 0.429 | 0.192 |
| Seq2Seq | 0.411 | 0.157 |
| MQRNN | 0.379 | 0.152 |
| TFT | 0.354 | 0.147 |

These are published benchmark results, not Eizen experimental results.

### 5.4 Project architecture

Two TFT applications are proposed.

| Component | TFT-Demand | TFT-Risk |
|---|---|---|
| Module | 03 | 04 |
| Target | Latent demand estimate | Material discrepancy |
| Output | P10, P50, P90 | Three-class probabilities |
| Loss | Quantile loss | Masked cross-entropy |
| Business role | Demand exposure | Discrepancy prioritization |

The discrepancy classification head is a project-specific architectural adaptation.

### 5.5 Feature availability

| Feature group | Examples |
|---|---|
| Static | SKU, category, aisle, perishability |
| Historical | POS sales, book inventory, receipts, count outcomes |
| Known future | Calendar and genuinely scheduled promotions |
| Evaluation-only | True inventory, latent demand, hidden error events |

Evaluation-only variables must not enter the deployable feature pipeline.

Future prices and promotions may only be used when available at the prediction origin.

### 5.6 Initial experimental configuration

| Parameter | Initial value |
|---|---:|
| Encoder lookback | 56 days |
| Prediction horizon | 14 days |
| Hidden size | 32 |
| Attention heads | 4 |
| LSTM layers | 1 |
| Dropout | 0.10 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Maximum epochs | 50 |
| Early stopping patience | 5 |

These are proposed starting values and require validation.

### 5.7 Interpretability experiments

The project will evaluate:

- Category-specific variable selection weights.
- Temporal attention distributions.
- Attention patterns across forecast horizons.
- Regime-change sensitivity.
- Seen versus unseen SKU performance.
- Feature perturbation and architectural ablations.

Attention and variable selection weights will be interpreted as model diagnostics, not causal evidence.

### 5.8 Architectural ablations

| ID | Experiment |
|---|---|
| TFT-A00 | Full architecture |
| TFT-A01 | Replace gating |
| TFT-A02 | Remove static conditioning |
| TFT-A03 | Replace dynamic variable selection |
| TFT-A04 | Replace dynamic attention |
| TFT-A05 | Replace recurrent local processing |
| TFT-A06 | Remove count history |
| TFT-A07 | Remove price and promotion |
| TFT-A08 | Remove weather |
| TFT-A09 | Remove SKU identity |
| TFT-A10 | Naive versus censor-aware forecasting |
| TFT-A11 | Uncalibrated versus calibrated predictions |
| TFT-A12 | Historical lookback sensitivity |

### 5.9 Limitations

The original TFT is not an inventory discrepancy classifier.

Its predictive accuracy, calibration, computational cost and incremental economic value must be established experimentally.

---

## 6. Efficient Linear Time-Series Forecasting

### 6.1 Reference

Zeng, A., Chen, M., Zhang, L., and Xu, Q. (2023).

Are Transformers Effective for Time Series Forecasting?

Proceedings of the AAAI Conference on Artificial Intelligence.

https://arxiv.org/abs/2205.13504

Official implementation:

https://github.com/cure-lab/LTSF-Linear

### 6.2 Research contribution

The paper evaluates simple direct multi-step linear forecasting architectures against several Transformer-based forecasting models.

Three architectures are considered:

- Linear: direct temporal linear transformation.
- DLinear: moving-average decomposition followed by separate linear transformations.
- NLinear: last-observation normalization followed by linear forecasting.

### 6.3 Published benchmark

Selected Electricity dataset results at forecast horizon 96:

| Model | MSE |
|---|---:|
| DLinear | 0.140 |
| NLinear | 0.141 |
| FEDformer | 0.193 |
| Autoformer | 0.201 |
| Informer | 0.274 |
| Pyraformer | 0.386 |

The results motivate strong linear baselines but do not establish universal superiority over Transformers.

### 6.4 Computational efficiency

The original study reports inference latency of approximately 0.4 ms for DLinear and 26.8 ms for a conventional Transformer under its experimental configuration.

These measurements are hardware-specific and will not be presented as local deployment benchmarks.

For a shared linear model with lookback 56 and horizon 14:

| Model | Trainable parameters |
|---|---:|
| Linear | 798 |
| NLinear | 798 |
| DLinear | 1,596 |

These parameter counts are mathematical calculations for the proposed configuration, not measured training results.

### 6.5 Fair comparison methodology

Two evaluation tracks will be maintained.

**Track A: Controlled architectural comparison**

Models receive equivalent target-history information, chronological splits and forecast horizons.

**Track B: Operational comparison**

Models receive supported observable covariates, with differences in feature availability documented.

This distinguishes architectural benefits from additional information benefits.

### 6.6 Experimental configuration

| Parameter | Candidates |
|---|---|
| Lookback | 7, 14, 28, 56, 90 days |
| Forecast horizon | 1, 3, 7, 14 days |
| DLinear kernel | 3, 7, 15, 25 |
| Learning rate | 0.0001, 0.001, 0.01 |
| Batch size | 64, 128, 256 |
| Channel weights | Shared, individual |
| Random seeds | 42, 123, 2026 |

### 6.7 Ablation experiments

| ID | Experiment |
|---|---|
| LIN-A01 | Linear versus DLinear |
| LIN-A02 | Linear versus NLinear |
| LIN-A03 | Direct versus recursive forecasting |
| LIN-A04 | Historical lookback |
| LIN-A05 | Moving-average kernel |
| LIN-A06 | Recent versus distant history |
| LIN-A07 | Temporal shuffling |
| LIN-A08 | Half-window exchange |
| LIN-A09 | Shared versus individual weights |
| LIN-A10 | Training dataset size |
| LIN-A11 | Naive versus censored demand |
| LIN-A12 | Unseen SKU generalization |
| LIN-A13 | Regime-change robustness |
| LIN-A14 | Linear versus TFT |
| LIN-A15 | Linear versus foundation models |

### 6.8 Limitations

The original architectures primarily generate point forecasts.

Quantile prediction and additional covariate processing will be explicitly identified as project-specific extensions.

---

## 7. Decision-Aware Learning

### 7.1 Reference

Elmachtoub, A. N., and Grigas, P. (2022).

Smart “Predict, then Optimize”.

Management Science, 68(1), 9–26.

https://doi.org/10.1287/mnsc.2020.3922

### 7.2 Research contribution

The paper introduces decision-focused learning through Smart Predict-then-Optimize loss and its convex surrogate, SPO+.

The central motivation is that prediction errors should be evaluated according to their downstream optimization consequences.

### 7.3 Project adaptation

Predicted economic values will become objective coefficients in the workforce optimization problem.

Decision regret is defined as the difference between the economic value of the oracle solution and the economic value of the prediction-driven solution, evaluated using the same realized coefficients and feasible region.

The oracle is restricted to evaluation and controlled simulation-based training experiments.

### 7.4 Proposed training objectives

| Experiment | Training objective |
|---|---|
| SPO-01 | Mean squared error |
| SPO-02 | Mean absolute error |
| SPO-03 | SPO+ |
| SPO-04 | Normalized MSE and SPO+ hybrid |

The hybrid loss will be normalized to avoid directly combining quantities with incompatible units.

### 7.5 Experimental parameters

| Parameter | Candidates |
|---|---|
| Hybrid loss weight | 0, 0.25, 0.50, 0.75, 1 |
| Relative coefficient noise | 0%, 10%, 25%, 50% |
| Labour capacity | 120, 180, 240, 300 minutes |
| Training history | 90, 180, 365 days |
| Solver | CP-SAT, MILP |
| Solver precision | Exact and time-limited |

### 7.6 Evaluation

Decision-aware models will be compared using:

- Prediction MAE and RMSE.
- Absolute decision regret.
- Normalized decision regret.
- Net economic value.
- Labour utilization.
- Compliance.
- Solver runtime.
- Training overhead.

Normalization of regret requires a well-defined positive reference scale.

### 7.7 Limitations

SPO+ assumes an appropriate optimization structure and access to suitable realized objective coefficients during training.

Actual counterfactual inventory correction benefits are not available in M5.

Simulation-derived coefficients will therefore be used for controlled experiments.

Nonlinear interactions, changing feasible regions and approximate solver solutions require additional care.

Static decision regret does not establish long-term causal business impact.

---

## 8. Integrated Research Architecture

The proposed project follows the sequence:

Observable retail data\
→ Inventory state inference\
→ Demand and discrepancy forecasting\
→ Probability calibration\
→ Expected economic value\
→ Workforce optimization\
→ Physical count intervention\
→ Updated inventory state\
→ Policy evaluation

Each research reference supports a different component.

| Reference | System contribution | Module |
|---|---|---|
| DeHoratius et al. | Inventory inference and count prioritization | 01, 04, 05 |
| Gruen and Corsten | Stockout economics and demand censoring | 00, 01, 02, 03, 05 |
| Lim et al. | Probabilistic temporal modelling | 03, 04 |
| Zeng et al. | Linear baselines and efficiency | 03, 04, 07 |
| Elmachtoub and Grigas | Decision-aware learning | 04, 05, 06 |

The references collectively motivate a decision intelligence system rather than an isolated classification model.

---

## 9. Research Questions and Hypotheses

| ID | Research question | Validation |
|---|---|---|
| H01 | Does censor-aware forecasting improve latent demand estimation? | Rolling-origin forecast evaluation |
| H02 | Do probabilistic models improve discrepancy detection? | PR-AUC and precision at capacity |
| H03 | Does calibration improve count allocation? | Calibration and economic regret |
| H04 | Does TFT justify its additional complexity? | Accuracy, latency and economic comparison |
| H05 | Can linear models provide competitive operational value? | DLinear and NLinear benchmarks |
| H06 | Does economic ranking outperform ABC? | Matched-policy simulation |
| H07 | Does CP-SAT improve feasible scheduling over greedy selection? | Equal-capacity optimization benchmark |
| H08 | Does decision-aware learning reduce economic regret? | MSE versus SPO+ |
| H09 | Are predictions robust to inventory regime changes? | Pre/post change evaluation |
| H10 | Does the system generalize to unseen SKUs? | Group-based holdout |
| H11 | How sensitive is ROI to uncertain economic assumptions? | Sensitivity and scenario analysis |
| H12 | Can lightweight models support multi-store deployment? | Throughput and resource benchmarks |

These hypotheses are open research questions. No improvement is assumed before evaluation.

---

## 10. Model Benchmarking Framework

### 10.1 Demand forecasting

- Seasonal naive.
- ETS.
- Croston.
- SBA.
- TSB.
- LightGBM.
- Linear.
- DLinear.
- NLinear.
- LSTM.
- GRU.
- TCN.
- TFT.
- PatchTST.
- Chronos.
- TimesFM.

### 10.2 Inventory discrepancy detection

- Rule-based heuristics.
- Bayesian inventory inference.
- Logistic regression.
- LightGBM.
- CatBoost.
- LSTM.
- GRU.
- TCN.
- Adapted linear temporal models.
- TFT classification.
- PatchTST classification.

### 10.3 Decision and optimization methods

- Random selection.
- ABC prioritization.
- High-activity and low-activity heuristics.
- Economic greedy selection.
- Submodular greedy selection where applicable.
- CP-SAT workforce optimization.
- MILP benchmark.
- Decision-aware learning using SPO+.

Foundation models will initially be evaluated for demand forecasting. Their use for discrepancy detection requires an explicitly defined adaptation.

---

## 11. Evaluation Metrics

| Evaluation layer | Metrics |
|---|---|
| Demand forecasting | MAE, RMSE, MASE, RMSSE, WRMSSE |
| Probabilistic forecasting | Pinball loss, coverage, interval width |
| Classification | PR-AUC, ROC-AUC, precision, recall |
| Probability calibration | Brier score, ECE, reliability curves |
| Operational ranking | Precision at capacity, lift, dollars at risk |
| Inventory outcomes | Record accuracy, material discrepancy rate, OSA proxy |
| Economic outcomes | Net value, recovered margin, value per labour hour |
| Optimization | Feasibility, objective value, optimality gap |
| Workforce | Utilization, setup time, workload balance, compliance |
| System efficiency | Latency, throughput, memory, model size |
| Robustness | Category, regime and unseen-SKU performance |

Metrics with undefined denominators will be explicitly handled and reported.

---

## 12. Research Visualization Plan

| ID | Visualization | Module |
|---|---|---|
| V01 | Inventory state and problem formulation diagram | 00 |
| V02 | Economic sensitivity tornado plot | 00 |
| V03 | Break-even economic value surface | 00 |
| V04 | Prediction error versus decision regret | 00 |
| V05 | SKU sales Pareto curve | 01 |
| V06 | ADI and CV-squared demand segmentation | 01 |
| V07 | Inventory gap distribution by category | 01 |
| V08 | Error mechanism attribution | 01 |
| V09 | Censored demand examples | 01, 03 |
| V10 | Inventory regime-change time series | 01, 02 |
| V11 | Stockout survival curves | 02 |
| V12 | Change-point detection comparison | 02 |
| V13 | Forecast quantile intervals | 03 |
| V14 | Forecast model leaderboard | 03 |
| V15 | Historical lookback sensitivity | 03 |
| V16 | Temporal order ablation | 03 |
| V17 | Precision-recall curves | 04 |
| V18 | Probability reliability diagrams | 04 |
| V19 | Category-specific variable importance | 04 |
| V20 | TFT temporal attention heatmap | 04 |
| V21 | Architectural ablation comparison | 04 |
| V22 | Economic value decomposition | 05 |
| V23 | Policy value versus labour capacity | 05 |
| V24 | Decision regret comparison | 05, 06 |
| V25 | Seven-day workforce Gantt chart | 06 |
| V26 | Solver runtime and optimality gap | 06 |
| V27 | Associate workload distribution | 06 |
| V28 | Accuracy-latency Pareto frontier | 07 |
| V29 | Multi-store scaling architecture | 07 |
| V30 | Operational monitoring dashboard | 08 |

All empirical visualizations will be generated from saved experimental outputs.

Constructed examples must be labelled illustrative.

---

## 13. Reproducibility and Experiment Tracking

Experiments will be tracked using MLflow.

Each experiment should record:

- Experiment identifier.
- Git commit identifier.
- Dataset and simulator version.
- Configuration hash.
- Random seed.
- Model architecture.
- Feature availability.
- Chronological split.
- Training hyperparameters.
- Evaluation metrics.
- Hardware configuration.
- Training and inference duration.
- Model artifacts.
- Generated figures.
- Known limitations.

The data processing pipeline will evaluate pandas, NumPy and PyArrow alongside additional frameworks such as Polars and DuckDB where appropriate.

Framework comparisons will consider runtime, memory usage, correctness and implementation complexity.

The primary implementation must remain reproducible independently of optional acceleration frameworks.

---

## 14. Experimental Integrity

The following controls apply throughout the project.

1. Preserve chronological training, validation and test boundaries.
2. Fit preprocessing using training data only.
3. Exclude simulator ground truth from deployable model features.
4. Preserve pre-count labels separately from post-count inventory.
5. Treat unobserved discrepancy labels as missing, not negative.
6. Evaluate selective-label bias and propensity overlap.
7. Compare policies under matched exogenous simulation conditions.
8. Prevent test-set-driven hyperparameter selection.
9. Record all simulation and economic assumptions.
10. Distinguish published results, mathematical examples and measured project outcomes.
11. Report uncertainty and failure cases.
12. Avoid causal claims based solely on observational associations.
13. Preserve a separate oracle evaluation track.
14. Record failed experiments rather than selectively reporting favourable outcomes.

---

## 15. Research Limitations and Open Questions

The literature does not resolve several project-specific uncertainties.

| Limitation | Required treatment |
|---|---|
| No actual physical inventory in M5 | Configurable inventory simulator |
| Historical retail benchmarks | Sensitivity analysis |
| Unknown real intervention effectiveness | Recovery-rate scenarios |
| Selectively observed count labels | Missing-label treatment and propensity analysis |
| Customer substitution uncertainty | Alternative consumer response scenarios |
| Unknown category-specific error rates | Calibration and ablation |
| Single-store simulation | Explicit scale-out design |
| Potential foundation-model data overlap | Pretraining provenance and leakage assessment |
| Solver approximation | Report bounds and optimality gaps |
| Dynamic intervention effects | Counterfactual policy simulation |
| Hardware-dependent performance | Independent local benchmarking |

A randomized or carefully designed prospective retail field study would be required to establish real-world causal ROI.

---

## 16. Optimization Implementation Reference

Krupke, D.

The CP-SAT Primer.

https://github.com/d-krupke/cpsat-primer

A separate comprehensive review of this reference is deferred.

CP-SAT implementation, MILP benchmarking, constraint validation, infeasibility handling and solver performance evaluation remain within Module 06 scope.

---

## 17. Conclusion

The research supports an integrated approach combining inventory state inference, probabilistic forecasting, economic prioritization and constrained workforce optimization.

The proposed system will not select models solely on predictive accuracy.

Final model selection will consider economic recovery, calibration, operational feasibility, computational efficiency and robustness.

All proposed performance improvements remain hypotheses until demonstrated through reproducible experiments.

The project will explicitly distinguish simulation evidence from verified real-world retail outcomes.

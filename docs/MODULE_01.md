# Module 01 — Synthetic Inventory Data Generation

## 1. Objective

Construct a reproducible retail inventory simulation that captures the divergence between recorded inventory and actual physical inventory, while preserving realistic historical sales patterns.

The generated dataset provides the foundation for demand forecasting, inventory discrepancy prediction, economic valuation and constrained cycle-count scheduling in subsequent modules.

## 2. Dataset and Provenance

The M5 Forecasting dataset provides historical sales, selling prices and calendar information. Inventory states, discrepancy mechanisms and historical cycle counts are synthetically generated.

| Parameter | Value |
|---|---|
| Source dataset | M5 Forecasting |
| Source store | CA_1 |
| Simulated store | STORE_0001 |
| Unique SKUs | 1,600 |
| Product categories | 10 |
| Historical duration | 730 days |
| Total SKU-day observations | 1,168,000 |
| Burn-in period | 90 days |
| Post-burn-in observations | 1,024,000 |
| Random seed | 42 |
| Inventory data | Synthetic |
| Demand proxy | Historical M5 sales |

Historical sales are used as a proxy for underlying demand rather than treated as directly observed unconstrained demand.

### 2.1 Category Allocation

| Category | SKU count |
|---|---:|
| Fresh Produce | 120 |
| Dairy & Eggs | 90 |
| Meat & Seafood | 110 |
| Bakery | 70 |
| Frozen | 150 |
| Grocery | 400 |
| Beverages | 180 |
| Snacks | 160 |
| Household | 140 |
| Health & Beauty | 180 |
| **Total** | **1,600** |

The category mapping is synthetic. SKU selection preserves heterogeneous demand characteristics using stratified sampling based on the initial historical profiling window.

## 3. Exploratory Data Analysis

Demand characteristics are evaluated using:

- Average Demand Interval (ADI).
- Squared Coefficient of Variation (CV²).
- Mean daily sales.
- Zero-sales frequency.
- Historical sales variability.
- Category-level demand distributions.
- Selling-price availability.

Demand patterns are classified into smooth, erratic, intermittent and lumpy categories, with separate groups for insufficient and unavailable demand observations.

The initial 90-day window is used for SKU profiling and ABC classification to avoid selecting products based on future evaluation outcomes.

## 4. Inventory Simulation

### 4.1 Inventory State Representation

The simulator maintains three inventory states:

- **Book inventory (B):** Quantity recorded by the inventory system.
- **Physical inventory (T):** Actual quantity physically present.
- **Accessible inventory (A):** Physical inventory available for customer purchases.

Accessible inventory is calculated as:

    A = T − M

where M represents misplaced inventory.

The signed inventory discrepancy is defined as:

    G = B − T

A positive discrepancy indicates that the system overstates physical inventory. A negative discrepancy indicates that the system understates physical inventory.

A discrepancy is classified as material when either condition holds:

    |G| ≥ 3 units

    |G| × selling_price ≥ $10

Pre-count discrepancies are used as prediction targets to avoid measuring inventory accuracy after corrective interventions.

### 4.2 Inventory Discrepancy Mechanisms

Eight configurable mechanisms generate inventory discrepancies and availability disruptions.

| Mechanism | Effect | Implementation |
|---|---|---|
| POS mis-scanning | Positive or negative gap | Recorded sales differ from fulfilled sales |
| Theft and shrinkage | Positive gap | Physical stock decreases without a corresponding book adjustment |
| Receiving errors | Positive or negative gap | Physical receipts differ from recorded receipts |
| Damage and spoilage | Positive gap | Unrecorded physical inventory loss |
| Misplacement | Reduced accessibility | Stock remains physically present but unavailable |
| Unrecorded returns | Negative gap | Physical stock increases without a book adjustment |
| Transfer and e-commerce errors | Positive or negative gap | Incorrect system inventory adjustments |
| Off-system vendor deliveries | Negative gap | Physical receipts are not recorded |

Mechanism probabilities vary across product categories. Independent seeded random streams support reproducibility and matched-seed ablation experiments.

### 4.3 Daily Simulation Sequence

The simulator processes inventory sequentially across historical days while vectorizing operations across SKUs.

1. Initialize opening inventory states.
2. Process replenishment receipts.
3. Apply receiving discrepancies.
4. Simulate theft, damage and spoilage.
5. Process inventory misplacement and recovery.
6. Apply returns, transfers and vendor deliveries.
7. Fulfill demand subject to accessible inventory.
8. Record POS transactions.
9. Calculate pre-count inventory discrepancies.
10. Apply historical cycle-count interventions.
11. Generate replenishment orders.
12. Record closing inventory states.

The replenishment policy uses book inventory, outstanding orders, a two-day lead time and a trailing demand estimate.

The current baseline uses historical demand-proxy observations for this estimate. Replacing these observations with censored POS history remains a methodological improvement.

### 4.4 Demand Censoring

Fulfilled sales are constrained by accessible inventory:

    Q = min(D, A)

    Lost sales = D − Q

where D is the simulated demand proxy and Q is fulfilled sales.

Recorded POS sales may differ from fulfilled sales due to mis-scanning.

Consequently, zero recorded sales do not necessarily imply zero customer demand.

### 4.5 Historical Cycle Counts and Selective Labels

Historical cycle counts follow a probabilistic ABC-based policy.

| ABC class | Baseline daily count probability |
|---|---:|
| A | 1/21 |
| B | 1/45 |
| C | 1/90 |

Count probabilities increase for selected observable inventory conditions, including negative and zero book inventory.

When a count occurs, physical inventory is observed and book inventory is corrected.

Uncounted records retain missing observed discrepancy labels. They are not automatically classified as accurate.

The historical policy generates selective labels and is not explicitly constrained by daily associate capacity. Capacity constraints are addressed in the optimization module.

## 5. Non-Stationarity and Regime Shifts

Two deliberate regime changes are introduced to evaluate robustness under changing operational conditions.

| Regime | Start day | Change |
|---|---:|---|
| Health & Beauty shrinkage | 400 | Theft initiation probability increases by 2.5× |
| Receiving discrepancies | 550 | Receiving error probability increases by 2× |

Synthetic temperature variation also influences damage probabilities for perishable categories.

These changes provide controlled scenarios for subsequent change-point detection and temporal generalization analysis.

## 6. Calibration

The simulator is calibrated against a target inventory inaccuracy prevalence of 60–70%, with a nominal target of 65%.

Candidate error scales are evaluated using the initial calibration period after burn-in.

| Error scale | Any-gap prevalence |
|---:|---:|
| 0.5 | 47.25% |
| 1.0 | 62.18% |
| 1.5 | 70.64% |
| 2.0 | 75.58% |
| 3.0 | 81.86% |
| 4.0 | 85.57% |

The selected error scale is 1.0.

The complete simulation produces a post-burn-in discrepancy prevalence of 64.24%, satisfying the specified calibration range.

Calibration targets any nonzero discrepancy rather than only material discrepancies.

## 7. Temporal Data Splitting

Chronological partitions are used instead of random row-level splitting.

| Partition | Day indices | Observations |
|---|---|---:|
| Burn-in | 0–89 | 144,000 |
| Training | 90–509 | 672,000 |
| Validation | 510–619 | 176,000 |
| Testing | 620–729 | 176,000 |
| **Total** | | **1,168,000** |

Future prediction targets crossing partition boundaries are excluded.

Historical features are constructed using lagged observations and rolling statistics.

## 8. Feature Availability and Leakage Prevention

An explicit observable-feature whitelist separates deployable model inputs from synthetic evaluation truth.

Observable features include:

- Product category, aisle and ABC classification.
- Recorded book inventory.
- Selling price and price availability.
- Calendar and event indicators.
- Recorded receipts.
- Historical POS sales.
- Lagged and rolling sales statistics.
- Previous observed discrepancy.
- Time since the previous count.
- Negative inventory indicators.

Latent physical inventory, simulated lost sales, true discrepancy mechanisms and unobserved discrepancy outcomes are excluded from deployable model features.

Synthetic ground truth is retained separately for controlled evaluation.

Future discrepancy labels currently include factual outcomes and untreated-window approximations. Exact decision-specific counterfactual replay remains outstanding.

## 9. Experimental Results

The following results correspond to the verified baseline simulation, excluding the 90-day burn-in period.

### 9.1 Inventory Accuracy

| Metric | Result |
|---|---:|
| Any discrepancy prevalence | 64.24% |
| Material discrepancy prevalence | 45.71% |
| Record accuracy | 35.76% |
| Positive discrepancy prevalence | 40.57% |
| Negative discrepancy prevalence | 23.66% |
| Unknown stockout rate | 19.65% |

The difference between any-gap prevalence and material-gap prevalence motivates economically meaningful prioritization rather than treating every inventory discrepancy equally.

### 9.2 Demand Fulfillment

| Metric | Result |
|---|---:|
| Total demand proxy | 1,863,248 units |
| Fulfilled sales | 1,684,933 units |
| Lost sales | 178,315 units |
| Lost sales rate | 9.57% |

Demand conservation is verified:

    1,863,248 = 1,684,933 + 178,315

These quantities represent simulated outcomes and must not be interpreted as measured losses from an actual retailer.

### 9.3 Selective Label Availability

| Metric | Result |
|---|---:|
| Post-burn-in observations | 1,024,000 |
| Observed discrepancy labels | 22,893 |
| Historical count rate | 2.24% |
| Unobserved label proportion | 97.76% |

The limited availability of observed labels motivates explicit treatment of selection bias in subsequent prediction and evaluation modules.

## 10. Mechanism Ablation

Matched-seed ablation experiments are conducted on a stratified subset of 320 SKUs.

The complete simulator is compared with a no-error baseline and eight individual mechanism-removal scenarios.

| Scenario | Any-gap prevalence | Lost sales units |
|---|---:|---:|
| All mechanisms | 64.79% | 36,688 |
| No mechanisms | 0.00% | 6,888 |
| Without theft | 58.52% | 15,312 |
| Without damage | 58.42% | 29,942 |
| Without receiving errors | 64.07% | 35,297 |
| Without POS errors | 62.22% | 36,481 |
| Without misplacement | 64.79% | 35,984 |
| Without returns | 62.16% | 38,976 |
| Without transfer errors | 62.85% | 35,928 |
| Without vendor deliveries | 59.91% | 44,949 |

Key observations:

- Theft and damage are major contributors to simulated inventory inaccuracies.
- Misplacement primarily affects accessibility rather than the physical-versus-book inventory gap.
- Removing off-system vendor deliveries or returns can reduce discrepancies while increasing lost sales.
- Stockouts remain possible even without inventory discrepancies because replenishment is subject to lead times and inventory availability.

These findings demonstrate that inventory accuracy and on-shelf availability are related but distinct operational objectives.

Ablation results describe interventions within the synthetic simulator, not independently identified causal effects in real retail operations.

## 11. Validation and Testing

The simulator is evaluated using automated tests, inventory conservation checks and exported dataset validation.

| Validation component | Result |
|---|---|
| Project automated tests | 123/123 passed |
| Simulator notebook checks | 17/17 passed |
| Final dataset checks | 12/12 passed |
| Exported dataset verification | 4/4 passed |
| Calibration target | Passed |
| MLflow experiment verification | Passed |

Validation covers:

- Unique SKU-day observations.
- Complete SKU histories.
- Physical and book inventory conservation.
- Nonnegative physical inventory.
- Misplacement consistency.
- Accessible inventory consistency.
- Signed discrepancy consistency.
- Cycle-count correction.
- Selective label availability.
- Demand conservation.
- Temporal inventory continuity.
- Feature leakage prevention.
- Exported dataset dimensions.

Passing these checks establishes implementation consistency but does not establish that every modelling assumption accurately represents real retail operations.

## 12. Generated Datasets

The simulator exports four Parquet datasets into `data/processed/`.

| Dataset | Rows | Columns | Size (MB) |
|---|---:|---:|---:|
| inventory_simulation_truth.parquet | 1,168,000 | 117 | 22.86 |
| inventory_observable.parquet | 1,168,000 | 36 | 9.28 |
| sku_master.parquet | 1,600 | 22 | 0.08 |
| inventory_evaluation_labels.parquet | 1,168,000 | 33 | 2.85 |
| **Total storage** | | | **35.07** |

Dataset responsibilities:

- **Simulation truth:** Complete synthetic inventory states and event history.
- **Observable inventory:** Operational observations and deployable feature inputs.
- **SKU master:** Product metadata and counting characteristics.
- **Evaluation labels:** Current and future discrepancy outcomes for controlled evaluation.

The observable dataset must be used with the feature whitelist. Count outcomes and target columns must not be treated as unrestricted prediction inputs.

## 13. Experiment Tracking

MLflow records simulation parameters, numerical metrics, diagnostic figures and validation reports.

| Component | Value |
|---|---|
| Experiment | eizen_inventory_intelligence |
| Experiment ID | 1 |
| Run name | M01_inventory_simulation |
| Run ID | baece1624c7d49d3bd9ae37bd1cdf7d1 |
| Run status | FINISHED |
| Verified summary metrics | 27 |
| Verified figure files | 18 |
| Verified report files | 31 |
| Total verified artifact files | 49 |
| Tracking type | Retrospective |

The baseline run was successfully verified through the MLflow tracking API.

The reported baseline simulation runtime was approximately 0.656 seconds. The notebook runtime reference has subsequently been corrected to use the final calibrated simulation runtime, but the corrected value has not yet been recorded in a new experiment run.

## 14. Reproducibility

Primary implementation files:

- `src/inventory_sim.py`
- `notebooks/01_data_exploration.ipynb`
- `tests/test_simulator.py`
- `outputs/reports/M01_simulator_configuration.json`
- `outputs/reports/M01_final_summary.json`
- `outputs/reports/M01_mlflow_tracking.json`

Execute the Module 01 notebook sequentially using the configured project environment and the required M5 source files.

Run automated tests from the project root:

    python -m pytest tests/ -q

The simulator uses seeded random streams and configurable mechanism probabilities.

A standalone one-command Module 01 execution entry point remains to be completed.

## 15. Limitations

The current implementation has the following limitations:

1. Historical M5 sales are a proxy for unconstrained demand and may already contain real-world censoring.
2. Inventory states and discrepancy mechanisms are synthetic rather than directly observed retail inventory records.
3. Product category mapping and operational mechanism probabilities are modelling assumptions.
4. Replenishment currently uses historical demand-proxy observations rather than exclusively observable POS history.
5. Future untreated-window labels approximate no-additional-count outcomes; exact counterfactual replay has not been implemented.
6. Forced zero-out adjustments are disabled in the baseline simulator.
7. Historical cycle counts are probabilistic and do not explicitly enforce labour capacity.
8. Cycle counts assume perfect measurement of physical inventory.
9. Temperature is synthetically generated rather than obtained from historical weather records.
10. Promotional activity is approximated through observed price changes; advertisement and display effects are not explicitly simulated.
11. The simulation represents one store and does not establish generalization across multiple stores.

These limitations should be considered when interpreting forecasting accuracy, discrepancy prediction performance and downstream economic recommendations.

## 16. Conclusion

Module 01 establishes a reproducible synthetic inventory environment containing 1,168,000 SKU-day observations across 1,600 SKUs and 10 product categories.

The baseline achieves the required inventory inaccuracy calibration range, preserves inventory conservation, generates selective historical count labels and separates observable model inputs from synthetic evaluation truth.

The generated datasets support subsequent statistical analysis, demand forecasting, discrepancy prediction and constrained economic decision-making.

**Implementation status:** Baseline execution, dataset generation, validation and experiment tracking completed. Outstanding methodological and reproducibility limitations are explicitly documented.

**Next module:** Module 02 — Statistical and Mathematical Foundations.
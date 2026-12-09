# Data dictionary — Modules 01–08

## Dataset contract

All files reside in `data/processed/`. Daily tables use unique `(sku_id, day_index)` keys; join on both keys, never row position. The SKU master uses `sku_id`. Dates span the selected 730 M5 days; day indices are zero-based. Quantities are units, prices USD, durations minutes, probabilities fractions. Inventory is synthetic; original M5 sales, calendar and available prices are historical inputs.

| File | Rows | Columns | Role |
|---|---:|---:|---|
| inventory_simulation_truth.parquet | 1,168,000 | 117 | Privileged simulator truth and diagnostics |
| inventory_observable.parquet | 1,168,000 | 36 | Operational observations and selective labels |
| sku_master.parquet | 1,600 | 22 | Static SKU metadata and initial profiles |
| inventory_evaluation_labels.parquet | 1,168,000 | 33 | Offline current and future targets |

## Observable dataset (36 columns)

Only the 25 fields marked Feature below are in `outputs/reports/M01_feature_whitelist.json`. Decision time is after daily transactions and before the current count. IDs, partitions, outcomes and current POS are not in that whitelist.

| Field | Meaning | Role |
|---|---|---|
| sku_id | Synthetic SKU identifier | Key |
| item_id | Original M5 item identifier | Metadata |
| store_id | Synthetic store identifier | Metadata |
| date | Historical calendar date | Metadata |
| day_index | Day 0–729 | Key |
| split | burn_in/train/validation/test | Partition |
| pos_sales | Recorded current-day POS units | Observation, not whitelisted |
| count_performed | Current-day count indicator | Treatment |
| observed_count | Physical quantity measured at count | Outcome |
| observed_gap | Signed pre-count gap measured at count | Outcome |
| observed_target | Material discrepancy at count, 0/1 | Selective label |
| category | Synthetic retail category | Feature |
| aisle_id | Synthetic aisle identifier | Feature |
| abc_class | Initial sales-volume ABC rank | Feature |
| count_minutes | Synthetic count duration | Feature |
| sell_price | Weekly M5 price, filled if missing | Feature |
| price_missing | Original price absent | Feature |
| price_fallback | No prior price available; $5 fallback | Feature |
| item_offered | Proxy: original price present | Feature |
| weekday | Calendar weekday name | Feature |
| month | Calendar month | Feature |
| snap_CA | California SNAP calendar indicator | Feature |
| is_weekend | Saturday or Sunday | Feature |
| has_event | At least one M5 event present | Feature |
| promotion_proxy | Observed price falls more than 5% vs previous price | Feature |
| book_inventory | Pre-count recorded units | Feature |
| negative_on_hand | Pre-count book inventory below zero | Feature |
| receipt_book | Recorded receipt units today | Feature |
| pos_sales_lag1 | POS units one day earlier | Feature |
| pos_sales_lag7 | POS units seven days earlier | Feature |
| sales_mean_7 | Mean POS over prior seven days | Feature |
| sales_mean_28 | Mean POS over prior 28 days | Feature |
| sales_std_28 | Sample standard deviation of prior 28-day POS | Feature |
| zero_sales_ratio_28 | Fraction of prior 28 days with zero POS | Feature |
| last_observed_gap | Most recent strictly previous observed gap | Feature |
| days_since_previous_count | Previous count age; before first count uses initial sentinel convention | Feature |

Count outcomes are null on uncounted days. Lagged fields can be null early in history; rolling means use available prior days, standard deviation requires two. Previous observed gap is null before first count. Do not replace missing labels with zero.

## SKU master (22 columns)

| Field | Meaning |
|---|---|
| item_id, dept_id, cat_id | Original M5 item, department and broad category |
| store_id, source_store_id | Synthetic store and original CA_1 store |
| profile_days | Initial profiling window length (90) |
| nonzero_days, zero_days | Number of positive/zero sales days in profile |
| zero_sales_ratio | Zero days divided by profile days |
| total_sales | Initial-window sales units |
| mean_daily_sales | Initial-window mean daily units |
| nonzero_mean, nonzero_std | Mean and sample standard deviation of positive sales |
| adi | Average demand interval: profile days / nonzero days |
| cv_squared | Squared coefficient of variation of positive sales |
| demand_pattern | ADI/CV² class or insufficient/no observed demand |
| category | Synthetic retail category |
| synthetic_category | True for synthetic category assignment |
| sku_id | Unique synthetic identifier |
| aisle_id | Synthetic aisle |
| count_minutes | Synthetic count duration, 0.8–3.5 minutes |
| abc_class | A top 20%, B next 30%, C remaining 50% by initial sales rank |

ADI/CV² may be undefined or nonfinite for sparse profiles; preserve this distinction. Profiles use burn-in only.

## Evaluation labels (33 columns)

| Field or family | Count | Meaning |
|---|---:|---|
| sku_id, day_index, split | 3 | Join keys and chronological partition |
| target_current | 1 | True material pre-count gap: abs(gap) >= 3 OR abs(gap) × price >= $10 |
| target_direction | 1 | 0 nonmaterial, 1 positive material, 2 negative material |
| target_factual_h1 … target_factual_h14 | 14 | Material gap at day t+h under historical policy |
| target_untreated_h1 … target_untreated_h14 | 14 | Same factual target only when no count occurred during days t through t+h−1 |

Future labels are null beyond the history or across partition boundaries. Untreated labels are additionally null if intervening counts occurred. They are not exact counterfactual labels. Never use these columns as features.

## Simulation truth (117 columns)

The truth table contains the 34 input fields, 42 simulator output fields and 41 derived feature/label fields described below. Fields shared with the observable and evaluation tables retain the same meaning.

### Input panel (34 fields)

| Fields | Meaning |
|---|---|
| item_id, sku_id, store_id, source_store_id, category, cat_id, dept_id, aisle_id, abc_class, count_minutes, mean_daily_sales, demand_pattern | SKU master metadata |
| d, date, wm_yr_wk, weekday, wday, month, year | M5 day identifier, date, week and calendar fields |
| event_name_1, event_type_1, event_name_2, event_type_2, snap_CA | M5 event and SNAP calendar fields; absent events may be null |
| source_sales | Original historical daily sales units, privileged demand proxy |
| sell_price, price_missing, price_fallback, item_offered | Price and availability proxy fields |
| store_zero_sales_day | All source-store SKUs have zero sales; closure proxy |
| day_index, is_weekend, has_event, promotion_proxy | Derived calendar and price indicators |

### Simulator output fields

| Field(s) | Meaning |
|---|---|
| opening_book, opening_physical, opening_misplaced | Inventory states at start of day |
| receipt_book, receipt_physical | Recorded and actual replenishment receipts |
| order_units | Units ordered at end of day |
| demand_proxy | Raw historical sales used as demand proxy |
| latent_demand_proxy | Demand proxy after offered/closure mask |
| fulfilled_sales | Actual simulated units sold, limited by accessible stock |
| pos_sales | Recorded POS units |
| lost_sales | Latent demand proxy minus fulfilled sales |
| pos_error | POS sales minus fulfilled sales; signed |
| theft_units, damage_units | Physical units removed, nonnegative |
| receiving_error | Recorded receipt minus physical receipt; signed |
| misplacement_units, misplacement_recovered | Newly misplaced and recovered units |
| return_units, vendor_units | Unrecorded physical additions |
| transfer_error | Signed book-only adjustment |
| pre_count_book, pre_count_physical | Inventory immediately before count |
| pre_count_gap | Pre-count book minus physical |
| closing_book, closing_physical, closing_misplaced | End-of-day states after count |
| accessible_inventory | Physical minus misplaced stock at end of day |
| closing_gap | Closing book minus physical |
| count_adjustment | Signed book correction at count; zero if no count |
| days_since_count | Day index minus last count day; initial last count day = −1 |
| count_performed | Historical count indicator |
| material_gap | Pre-count material discrepancy flag |
| unknown_oos | Active SKU with positive pre-count book and zero accessible stock |
| negative_on_hand | Negative pre-count book flag |
| forced_zero_out | Always false in current baseline |
| theft_regime, receiving_regime | HBA theft shift and receiving shift flags |
| observed_count, observed_gap | Selectively observed physical count and signed gap |
| count_propensity | Simulator's true daily count probability; privileged evaluation information |
| synthetic_temperature | Synthetic daily temperature, Celsius |
| simulation_seed | Random seed used for simulation |

### Derived fields

All current/future targets from the evaluation table (excluding join keys and split), `observed_target`, `split`, `book_inventory`, `pos_sales_lag1`, `pos_sales_lag7`, `sales_mean_7`, `sales_mean_28`, `sales_std_28`, `zero_sales_ratio_28`, `last_observed_gap`, `days_since_previous_count`. These have the meanings defined above.

## Chronological partitions

| Split | Days | Rows |
|---|---|---:|
| burn_in | 0–89 | 144,000 |
| train | 90–509 | 672,000 |
| validation | 510–619 | 176,000 |
| test | 620–729 | 176,000 |

Fit preprocessing and models on training data only. Use validation for selection/calibration and test for final assessment. Do not treat simulator truth as deployable information. For demand forecasting, distinguish recorded POS, fulfilled sales and latent demand proxy explicitly.


## Downstream artifact contracts

Paths below are relative to `data/processed/` unless stated otherwise. These describe key fields, not exhaustive physical schemas. Inspect Parquet metadata for the exact current schema.

| Artifact | Grain / key | Role |
|---|---|---|
| M03_rolling_forecasts.parquet | sku_id, origin, target_day | Rolling demand forecasts; origin is first forecast target, information cutoff origin−1 |
| M03_daily_forecasts.parquet | SKU and forecast target | Daily forecast export |
| M04_discrepancy_predictions.parquet | sku_id, origin_day, horizon | Retrospective discrepancy predictions |
| M04_planning_predictions.parquet | sku_id, origin_day, horizon | Future discrepancy predictions from day 729 |
| M05_economic_values.parquet | sku_id, origin_day, horizon | Retrospective estimated count values |
| M05_planning_values.parquet | sku_id, planning_day | 11,200 seven-day candidate rows |
| outputs/reports/M06_count_plan.csv | sku_id, target_day | Assigned count schedule |
| outputs/reports/M07_scale_scenarios.csv | Scenario | Assumption-based production projections |
| outputs/reports/M08_execution_summary.json | Run | Application integration audit |

M04 fields: `target_day = origin_day + horizon`; `p_nonmaterial`, `p_positive`, `p_negative` are mutually exclusive probabilities; `p_material = p_positive + p_negative`. `expected_gap` is signed units; `gap_p10`, `gap_p50`, `gap_p90` are ordered signed quantiles. `expected_positive_units` and `expected_negative_units` are nonnegative unconditional magnitudes, including nonmaterial events.

M05 key fields: `expected_demand` (units/day), `positive_benefit`, `negative_benefit`, `labour_cost`, `false_positive_cost`, `expected_net_value` (USD), `count_minutes` (minutes), `count_deadline` (absolute day index), `discrepancy_state_stale` (flag), `planning_day` (relative 1–7), `target_day` (absolute day). Scenario lower/upper values are not calibrated intervals. Do not double-charge labour or interpret gross benefits as realized profit.

M06 plan fields include `associate`, `aisle_id`, `count_minutes`, `setup_minutes`, `total_minutes`, `target_day`, `committed`. The committed day is the first day of the plan; future days are provisional. Reported lateness is obligation-days, not count duration. M07 cost and latency are projections; M08 reads artifacts without retraining.

For M03/M04 joins, use explicit information cutoffs and SKU/target keys; their origin conventions differ by one day. Never join by row position or use future truth as a deployable feature.

# Module 07 — Scale: one store to two thousand

## 1. Capacity and service objectives

The assignment specifies 2,000 stores × 40,000 SKUs × 14 horizons = 1.12 billion horizon rows daily. The 730-day history contains 58.4 billion SKU-days. At an assumed 64 bytes per compact prediction row, daily output is 71.68 GB before compression; historical storage at an assumed 128 bytes per SKU-day is 7.475 TB. These are projections, not measurements. Each horizon row may contain multiple model outputs; throughput must be measured for the complete scoring bundle.

Proposed SLA: nightly plans published within 120 minutes of source cutoff; 30 minutes ingestion/features, 40 minutes inference, 10 minutes central allocation, 30 minutes store solving, 10 minutes publication. Intraday affected-aisle refresh target 15 minutes. Proposed infrastructure budget $500/day excluding retail labour, taxes and one-off migration. Illustrative CPU worker rate $0.50/hour, not a cloud quote. At 10,000 complete horizon rows/s/worker, 64 workers require 31.11 worker-hours and 29.17 elapsed minutes; 100 solver slots at 60 seconds/store require 20 minutes and 33.33 slot-hours. Combined ideal compute $32.22/day. Reserve $100 for ingestion/features, $100 storage/query, $100 training amortization, $100 orchestration/network/monitoring and $67.78 contingency. Actual billing includes idle time, retries and worker provisioning; validate by load testing. Slow scenario 2,500 rows/s exceeds the inference SLA; scale to at least 187 workers for 40 minutes or reduce computation. No GPU throughput has been measured.

## 2. Architecture

```mermaid
flowchart TD
 A[POS receipts counts ERP] --> B[Event bus and schema validation]
 B --> C[Immutable object storage]
 C --> D[Point-in-time feature tables]
 D --> E[Distributed batch inference]
 E --> F[Economic valuation]
 F --> G[Central labour allocation]
 G --> H[Parallel store optimizers]
 H --> I[Validated bay-sequenced handheld plans]
 I --> J[Count outcomes and overrides]
 J --> B
 J --> K[Monitoring and training registry]
 K --> E
```

Proposed implementation: Pub/Sub, object storage and partitioned Parquet, Spark/SQL batch processing, containerized CPU inference and optimization jobs, transactional plan database and model registry. Vendor choices are illustrative. Partition by event date and store bucket; avoid tiny files through compaction. Keep recent features online only where intraday refresh requires them. Use store/SKU/horizon keys, model version, feature snapshot and plan version. Publish atomically after validation.

## 3. Modelling at scale

Use a pooled global LightGBM baseline with store/category features and cluster-specific calibration. Per-store models fragment scarce labels; cluster models trade variance for local adaptation. Cluster using standardized format, region, demographics, demand mix and shrink profiles measured from historical data only; validate stability and held-out stores. Learned SKU/store embeddings can capture shared behaviour in neural models, but require unknown-ID fallbacks and regularization. New SKU uses category/price/pack attributes; new store uses format/region priors; remodel and planogram reset invalidate location features and trigger recalibration. Transfer from 200 rich stores to 1,800 sparse stores using shared representation, target-store calibration and stratified exploration; evaluate leave-store-out and temporal splits, not random rows. Covariate weighting cannot repair unobserved concept shift.

Nightly feature updates and inference; weekly calibration review and monthly full retraining as initial cadence, with drift-triggered challenger training. Expensive features include long sequence encoders, rolling joins and cross-SKU features. Incremental rolling aggregates reduce scans; cache encoder states only where model architecture and unchanged history permit exact reuse. Recompute on late data or version changes. TFT-lite is not a canonical TFT; no distillation experiment has been run. Proposed teacher/student comparison uses soft class probabilities plus observed labels, held-out store calibration, precision under labour budget and net value. Adopt student only if economic noninferiority and SLA are met. The accuracy cost is unknown, not a claimed measured percentage. Existing Module 04 calibrated IPW LightGBM is the initial champion, not a proven chain-wide winner.

## 4. Central allocation and store subproblems

Let H be available chain labour minutes, h_s allocated to store s, and V_s(h_s) the best attainable store value after compliance priorities. Master: maximize sum_s V_s(h_s), subject to sum_s h_s <= H and store-specific staffing bounds. Use a restricted column-generation master: each column k is a validated store schedule with labour h_sk, missed obligations m_sk, lateness l_sk and net value v_sk. Choose binary z_sk, sum_k z_sk=1 per store, sum_sk h_sk z_sk<=H. For daily budgets replace h with a day vector. Solve lexicographically: minimize missed, then lateness, then maximize value, preserving proven earlier optima or explicitly reporting incumbent bounds. For LP pricing, dual labour price lambda gives store objective v-lambda*h (plus appropriate dual terms for preserved compliance levels); generate improving columns with CP-SAT or greedy. LP reduced costs provide a bound only with exact pricing; restricted integer master is heuristic without branch-and-price. Central infeasibility is reported, not hidden by resetting deadlines.

Store solve SLA 60 seconds total, not per stage. Seed with validated greedy and prior plan hints; reserve time for validation and fallback. Cache only by complete input/config/model hash. On timeout use best validated incumbent, or greedy if none; if no compliant plan exists report missed and late obligations. Never publish stale plans as current. Module 06 demonstrated 411 counts, zero unserved horizon obligations, 338 late obligations, and a 62.99% economic gap. Aisle-aware greedy was only $0.51 worse in estimated net value, with slightly different lateness. This motivates fallback, not proof of equivalence. Production 40,000-SKU runtime is unknown. Candidate screening must retain all mandatory SKUs; test optional pruning against full problems. With 240 minutes and 2.15 minutes/count even ignoring setup, 40,000/90=444.44 counts/day needs at least 955.56 minutes/day on average; four hours cannot support full-store 90-day compliance under those assumptions. Central staffing or policy scope must change; do not extrapolate prototype staffing blindly.

## 5. Data correctness and serving

Contract: event ID, store/SKU ID, event time, ingestion time, source sequence, quantity/unit, event type and schema version. Validate units and referential integrity; quarantine malformed events, deduplicate by event ID and reconcile source totals. Feature joins require event time and availability time <= decision cutoff. Use watermarks, immutable raw data, versioned backfills and replay; historical corrections must not overwrite the original decision snapshot. At 2pm truck receipt, update affected SKUs and aisle state, rescore remaining horizons, reoptimize unstarted tasks only, preserve completed/in-progress tasks and remaining labour. Use optimistic concurrency and idempotent publication. If feeds are stale, mark degraded and use validated last-known plan only after checking current commitments and capacity; otherwise escalate.

## 6. Closed-loop learning and exploration

Policy-selected counts create selective labels and intervention effects. Log eligibility, assignment probability, model score, random seed, execution, pre-count gap, override and post-count outcome. Proposed 5% exploration of optional feasible count slots, stratified by category/risk; never displace mandatory obligations. Illustrative 60 counts/store/day with sufficient optional capacity gives 3 exploratory counts, 6,000/day chain-wide. At 2.15 minutes each and $18/hour direct labour is $3,870/day if incremental, excluding setup; if substituted, incremental labour may be zero but foregone expected value is not. At assumed $0.50 opportunity cost/count, $3,000/day. These are scenarios, not observed costs. If no optional capacity, use separately funded audits. For prevalence p=.5, 95% margin ±.02 requires 2,401 independent labels; clustering and nonresponse increase this via design effect. Estimate propensities under actual constrained sampling, use clipped IPW and doubly robust estimates only under overlap/exchangeability; track effective sample size and audit execution bias. Selected precision@k is operational monitoring, not population calibration. Maintain randomized audit cohort and separate causal count intervention experiment.

## 7. Monitoring, rollout and human operations

Proposed gates, to be negotiated: shadow 2 weeks (>=99% plans pass validation, >=99% feeds fresh, no hard capacity breaches); 20-store randomized/matched canary 4 weeks (no worsening of missed obligations, >=90% task completion, positive incremental net contribution with uncertainty reviewed); cluster rollout in waves (same gates by format/region); chain rollout with rollback to previous champion. Randomize at store level to limit spillover, stratify by size/shrink, estimate power from pilot variance and use cluster-level confidence intervals. Compare realized contribution net of labour, OSA, record accuracy and compliance separately. Champion/challenger uses frozen model versions and identical eligibility; no automatic promotion from PR-AUC alone.

Monitor feature missingness, freshness, distribution shift, prediction drift, calibration on audit labels, precision@k, realized recovery, solver status/gap, late obligations, task completion and overrides. Example alert triggers: missingness >5%, PSI >0.2 as screening, p95 plan publication >120 min; thresholds provisional. Alert fatigue: group alerts by aisle, cap optional work and track dismissal. Distrust: show reason and expected benefit, collect feedback. Gaming: timestamp scans, location/bay checks where permitted, independent recount sampling and anomaly detection; avoid treating anomalies as proof of misconduct. Overrides: record reason, identity and before/after plan, revalidate constraints. Handheld plan must be bay-sequenced: use aisle/bay adjacency and shortest-path or nearest-neighbour plus 2-opt route within assigned associate workload; travel time must be included in capacity. Prototype lacks real bay coordinates and route validation, so this is a proposed production component, not implemented capability.

## 8. Evidence and limitations

Module 07 is a design exercise. All production throughput, cost, SLA, staffing and rollout thresholds are assumptions. The companion script exports arithmetic scenarios and upstream artifact audit reports; it does not deploy infrastructure, benchmark distributed inference, implement column generation, train a distilled model or validate causal ROI. Existing single-store results are simulation-based. Before deployment, benchmark full scoring bundles, 40k-SKU optimization, route travel, data replay and randomized field outcomes.

## 9. Artifact integration

The upgraded runner reads seven upstream artifacts, verifies configuration integrity, records SHA-256 hashes and exports source-labelled metrics. This is a read-only artifact integration, not a full pipeline replay or semantic validation of every upstream result. Run with `--mlflow` to log projected metrics separately from upstream reported values. The architecture figure is generated by the notebook after the backend run; it is not automatically logged by the backend.


## 10. Local execution record

The candidate reported successful Python compilation, three arithmetic tests passing (0.01 s), and integrated backend status PASS with seven upstream artifacts. MLflow run `6c1170379f724e12a2a16f8b05520a99` finished in experiment `eizen_inventory_intelligence`. The executed notebook was reported as passing its validation.

| Base scenario metric | Value |
|---|---:|
| Daily scoring rows | 80,000,000 |
| Daily horizon rows | 1,120,000,000 |
| Historical SKU-days | 58,400,000,000 |
| Daily prediction storage (GB) | 71.68 |
| Inference worker-hours | 31.11 |
| Inference elapsed minutes | 29.17 |
| Solver elapsed minutes | 20.00 |
| Ideal compute USD/day | 32.22 |

All table values are calculated projections, not production measurements. The remaining 70.83 minutes of the nightly SLA and $467.78 of the daily budget are headroom, not verified resource consumption.

Reproduce with `python -m pytest tests/test_module07.py -v` and `python -u -m src.module07 --mlflow`; then run `notebooks/07_scale_system_design.ipynb`. Module 08 can consume the six M07 backend reports and notebook-generated architecture figure without retraining or rerunning upstream modules.

# Module 05 — Economic decision science

## Objective and execution
Convert discrepancy probabilities and directional magnitude forecasts into expected incremental count value. The executed notebook `notebooks/05_economic_decisions.ipynb` contains the analytical and applied experiments. Backend: `python -u -m src.module05 --mlflow`. Local run `0c075c1cdd0f42cca8cb61d8aba780c0` finished; notebook reports applied experiments PASS. The backend and notebook remain unchanged in this closure.

## Valuation
Let p+, p− and p0 denote material positive, material negative and nonmaterial probabilities; U+, U− are unconditional predicted directional magnitudes. Let D be expected daily demand, H persistence, P price, m margin fraction, r recovery, q+ and q− exposure probabilities, s substitution probability, eta substitute margin retention, c acquisition cost, a annual holding rate, E excess exposure days, b spoilage probability, j markdown probability, l markdown fraction, w hourly labour rate, t count minutes and f false-positive penalty.

- Positive benefit: `p+ q+ r min(D H, U+/p+) P m (1-s eta)`; zero when p+ is effectively zero.
- Negative benefit: `min(U−, p− excess_units_prevented) q− r (c a E/365 + c b + P j l)`.
- Net coefficient: `positive + negative − w t/60 − p0 f`.
- Set value subtracts `4 w/60` once per visited aisle/day. Do not subtract individual labour again in Module 06.

Magnitude allocation to material events is approximate. The cap prevents recovering more units than the estimated shortage or cumulative demand. Parameters are assumptions, not measured causal effects. Information value is separate from immediate recovery; no monetary information bonus is fitted.

## Temporal integration
M03 origin is first target day; M04 origin is last historical day. Use latest forecast cutoff no later than decision origin, matching SKU and target. Reused 249,845 historical rows (one-day-old forecasts), inferred 16,465 missing historical rows and 11,200 future rows with frozen LightGBM. Numerical parity passed on 1,600 reference rows. Future prices carried forward and unknown event/SNAP/promotion flags inactive. No retraining. Historical pre-count and planning post-count compliance histories differ; 36 planning SKU discrepancy states remain potentially stale.

## Experimental findings
14 retrospective days, conditional no-count cohort. Probability ranking: 97.86% precision, −$54.60/day estimated net value. Aisle-aware optional greedy: 76.10% precision, $15.39/day, 69.23 minutes/day. Static density with identical positive marginal stopping also achieved $15.39/day and 69.23 minutes/day. No incremental dynamic-ranking advantage demonstrated. Estimated value is not measured profit.

Slow persistent example: 0.5 units/day × 45 days = 22.5 recoverable units versus 20/day × 1 day = 20, both capped at 30. Fresh Produce scenario changes recovery 0.70 to 0.56 and persistence 7 to 3 days; mean candidate net value −$0.247396 to −$0.443665. Other categories retain baseline.

Repeated benefit F(n)=A[1−(1−r)^n], marginal A r(1−r)^n, assumes no new errors. Shared setup marginal cost changes from −$1.20 to zero when aisle is open, violating diminishing marginal returns for the full net objective. Restricted nonnegative monotone submodular benefit with cardinality 60: greedy and exact separable benchmark both 59.582614; general bound 1−1/e. Benchmark scores are illustrative because exposure is already recovery-weighted before applying recovery again. No guarantee for full constrained greedy.

Seven-day optional greedy sensitivity (±20%, daily capacity, shared setup, unique SKUs): recovery $11.73–42.68; margin $12.21–41.64; labour $15.42–37.93. These are the top three by range, not compliance-constrained results. Truth-conditioned policy proxy $15.188471/day versus oracle-information greedy $61.767539/day; signed gap $46.579068/day. Oracle is not exact optimum or causal counterfactual.

## Handoff
`data/processed/M05_planning_values.parquet`: 1,600 SKUs × 7 days = 11,200 rows; preserve negative coefficients for compliance. `M05_economic_values.parquet`: 266,310 retrospective rows. Day 730 has 316 due/overdue SKUs requiring 861.57 minutes against 240; strict inherited deadlines infeasible. Report strict infeasibility first, then explicit recovery schedule with lateness tracked. Do not claim original hard compliance. Resolve or flag stale discrepancy states before operational use.

Reports: `M05_execution_summary.json`, `M05_policy_comparison.csv`, `M05_sensitivity.csv`, `M05_category_economics.csv`, `M05_submodularity_audit.csv`, `M05_compliance_audit.csv`, `M05_parameter_provenance.csv`, `M05_category_scenarios.csv`, `M05_greedy_baseline.csv`, `M05_controlled_policies.csv`, `M05_portfolio_sensitivity.csv`, `M05_decision_regret.csv` under `outputs/reports/`. See limitations append for remaining caveats. Whittle index implementation omitted (bonus).

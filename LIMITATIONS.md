# Limitations and scope — Modules 00–08

## Modules 00–01 — Formulation and simulation
Data and simulation
- M5 sales are observed transactions, not uncensored demand. Treat simulated demand and lost sales as scenario quantities, not retailer measurements.
- Inventory truth, category mapping, aisle layout, count durations, mechanism probabilities and temperature are synthetic. Missing prices are forward-filled or assigned $5; missing prices and store-wide zero sales are proxies for availability and closure, not verified facts.
- Replenishment uses lagged M5 demand proxy rather than censored POS history. This gives the simulated ordering policy information unavailable in deployment and can distort stockout estimates.
- Forced zero-outs are disabled; negative book inventory is retained. Advertisement and display effects are not explicitly modelled; price reductions proxy promotions.
- Counts are perfect physical measurements, not guaranteed shelf recovery. Historical ABC count selection is probabilistic and does not enforce labour capacity or recount deadlines.
- Future factual targets reflect the historical counting policy. Untreated-window targets exclude counts from decision day through the day before the target; they are not exact decision-specific counterfactuals and remain subject to selection bias.
- Observed labels are available only for counted SKUs. Do not label uncounted records as accurate. Positivity and conditional exchangeability must be assessed before propensity-based correction; MNAR cannot be resolved by weighting alone.
- Calibration matches an assumed 60–70% any-gap prevalence, not independent real-store validation. Matched-seed ablations describe simulator interventions; state-dependent events can change across scenarios.
- One store, one baseline seed and synthetic regimes do not establish cross-store generalization. Selected illustrative SKU trajectories are not representative samples.
Economics and evaluation
- Economic coefficients are scenario assumptions; historical substitution evidence is not store-specific. Lead times, persistence, margin recovery and count effectiveness affect realized value.
- Monte Carlo distributions are assumed; synthetic decision regret is not trained-model performance. Avoid double counting recovered margin, substitution and inventory costs.
- Passing tests, conservation checks and coverage does not establish scientific validity. Use only the observable feature whitelist for deployable prediction; simulator truth is reserved for controlled evaluation.
- Module 00 retrospective tracking records do not establish original experiment runtime. Module 01 tracking is retrospective; the original recorded runtime referenced an earlier simulation. The notebook runtime reference was corrected but not yet rerun.
Reproducibility and remaining work
- Module 01 baseline exports and tracking were verified locally. The notebook-based command runner subsequently passed local execution. Historical pytest counts in the notebook are reported results, not fresh tests; run pytest separately.
- Exact counterfactual replay, POS-based replenishment and forced zero-outs remain outstanding. These are explicit scope compromises, not completed requirements.
- Modules 00–08 have been executed locally according to candidate-reported validation. Clean-checkout reproduction remains unverified.
## Module 02 — Statistical Foundations
| ID | Limitation | Implication |
| --- | --- | --- |
| M02-L01 | Demand likelihoods are fitted at pooled category level. Tweedie parameters are approximately estimated. | SKU-level heterogeneity is not fully represented. |
| M02-L02 | Revenue-weighted RMSSE is calculated at SKU level rather than across the complete M5 hierarchy. | Results are not equivalent to official hierarchical WRMSSE. |
| M02-L03 | Intermittent-demand methods use fixed smoothing parameters and historical recorded sales. | Model-specific tuning and explicit censoring correction are limited. |
| M02-L04 | Censored Poisson estimation uses privileged simulator availability. | Results demonstrate identification under known availability rather than a deployable estimator. |
| M02-L05 | Zero-sales streaks have multiple overlapping explanations. | Zero sales alone cannot identify inventory discrepancy or stockout status. |
| M02-L06 | Zero-streak power assumes independent homogeneous Poisson demand and a fixed testing window. | Repeated monitoring and demand dependence may change false-alarm rates. |
| M02-L07 | Sequential detection implements Poisson CUSUM. EWMA, BOCPD and SPRT are not implemented. | Sequential detection comparison remains incomplete. |
| M02-L08 | Benjamini–Hochberg is applied to illustrative low-sales p-values. | Nominal FDR does not directly guarantee material-discrepancy detection FDR. |
| M02-L09 | Discrete-time hazard estimation uses simulator-defined historical risk sets. | The risk-set construction is not fully observable in deployment. |
| M02-L10 | Inverse propensity weighting uses known simulator selection probabilities. | Real-world deployment requires propensity estimation and assessment of positivity and selection assumptions. |
| M02-L11 | Count intervention analysis is descriptive rather than causal. | Incremental future economic recovery cannot be identified from the reported comparison alone. |
| M02-L12 | Field-experiment power uses assumed between-store variability. | Sample-size estimates require empirical multi-store validation. |
| M02-L13 | Calibration experiments use an illustrative economic exposure proxy and known selection propensities. | Reported values are not realized profit or causal economic recovery. |
| M02-L14 | Rolling conformal calibration uses selectively observed daily residual blocks. | Exchangeability and population-wide simultaneous coverage are not guaranteed. |
| M02-L15 | Category-specific calibration distortions are synthetic. Top-k selection ignores labour feasibility. | Results measure ranking sensitivity rather than feasible scheduling performance. |
| M02-L16 | MinT uses diagonal covariance, simulator validation residuals and oracle selection probabilities. | Cross-series error dependence and deployable covariance estimation remain unresolved. |


Implementation Trade-offs
Module 02 prioritizes interpretable statistical experiments, chronological evaluation and reproducibility within the assessment time budget.

Advanced methods not implemented are explicitly documented rather than represented as completed capabilities.

The economic proxies and ranking diagnostics in this module are preliminary. Full economic valuation and constrained scheduling are addressed in Modules 05 and 06, respectively.
## Module 03 — Demand forecasting limitations
| ID | Limitation | Consequence / mitigation |
| --- | --- | --- |
| M03-L01 | M5 observed sales treated as latent demand proxy | Simulation-only evaluation; no verified unconstrained demand. |
| M03-L02 | Observable zero-sales risk heuristic | False flags and missed partial stockouts; imputation is not identified latent demand. |
| M03-L03 | Fixed ETS/Croston/SBA/TSB smoothing and initialization | Baselines are simplified, not individually optimized. |
| M03-L04 | Three LightGBM tuning trials | Bounded search; no global optimality claim. |
| M03-L05 | Future price, promotion and price-missing status assumed available | No publication timestamps; operational availability must be verified or lagged. |
| M03-L06 | Frozen models across rolling origins | Historical features update, parameters do not; no repeated refit comparison. |
| M03-L07 | Overlapping forecast windows | Metrics weight forecast instances, not unique SKU-days; dependence limits inference. |
| M03-L08 | Quantile sorting | Removes crossing, does not guarantee calibration or joint coverage. |
| M03-L09 | Validation used for tuning | Validation forecasts not independent; cross-fit training residuals for Module 04 and respect availability day. |
| M03-L10 | Correction reduces bias but increases overall MAE | M05/06 compare modeled decision values; causal economic benefit remains unverified. |
| M03-L11 | Feedback loop conceptual only | No closed-loop replenishment intervention experiment in Module 03. |
| M03-L12 | Gap conditioning uses retrospective truth | Diagnostic only, not a deployable feature; groups differ in demand composition. |
| M03-L13 | Negative POS clipped to zero | Transaction corrections not separately modeled. |


## Module 04 — Discrepancy prediction
| ID | Limitation | Implication |
| --- | --- | --- |
| M04-L01 | Prequential rolling demand proxies replace Module 03 cross-fitted forecasts. | Actual Module 03 forecasts are not integrated into the classifier. |
| M04-L02 | Clipped oracle simulator propensity weights. | Estimated propensity, positivity and exchangeability assessment remain necessary; weighting does not resolve MNAR or treatment effects. |
| M04-L03 | Untreated-window selection uses retrospective count outcomes. | Conditional benchmark, not exact no-count counterfactual or deployable policy backtest. |
| M04-L04 | DLinear, NLinear, TFT-lite and patch attention are classifier adaptations. | Canonical forecasting architectures, full TFT covariate networks and category-level explanations are not reproduced. |
| M04-L05 | Foundation model evaluation and fine-tuning omitted. | Advanced model tier remains outstanding. |
| M04-L06 | Probabilistic inventory state estimator omitted. | No explicit latent-state inference benchmark. |
| M04-L07 | Neural training capped at 40,000 training and 12,000 validation examples, eight epochs. | Unequal tuning effort and training budgets limit architecture comparisons. |
| M04-L08 | Dedicated ablation and unseen-SKU evaluation omitted. | Feature contributions and generalization to new products remain unverified. |
| M04-L09 | Greedy probability ranking on eligible retrospective candidates. | No economic optimization, 90-day compliance or closed-loop policy evaluation. |
| M04-L10 | Ten legacy classical checkpoints adopted without original fingerprints. | Current hashes establish integrity after adoption, not original training provenance. Neural reuse assumes unchanged inputs and configuration. |
| M04-L11 | Absolute gap times selling price is an exposure proxy. | Not realized savings, recovered margin or causal benefit. |
| M04-L12 | Planning horizons 1–14 from origin day 729; no horizon zero. | Align count timing explicitly with future planning days. |
| M04-L13 | Positive and negative unit expectations are unconditional and include nonmaterial gaps. | Do not multiply by material-class probabilities again; conditional material magnitudes cannot be recovered by simple division without additional assumptions. |
| M04-L14 | Quantile sorting and validation-count calibration. | Ordering does not establish coverage; population calibration and magnitude accuracy require separate evaluation. |
| M04-L15 | Local execution uses M5-derived simulated inventory. | No independent real-store validation; two unit tests cover materiality and budget selection only. |

## Module 05 — Economic valuation

| ID | Limitation |
|---|---|
| M05-L01 | Recovery, persistence, margins, substitution and exposure probabilities are assumptions; no causal intervention estimates. |
| M05-L02 | Unconditional signed magnitudes include nonmaterial gaps; allocation to material events is approximate. |
| M05-L03 | Historical as-of forecasts are one day old for reused rows; parity checks one reference origin only. Historical price/promotion availability is assumed. |
| M05-L04 | Future prices carried forward; unknown events, SNAP and promotions inactive. |
| M05-L05 | 36 post-count SKU discrepancy predictions potentially stale; no validated state update. |
| M05-L06 | Retrospective cohort conditions on observed no-count windows; no causal policy comparison or measured profit. |
| M05-L07 | Only Fresh Produce has differentiated recovery/persistence scenario; production coefficients use common assumptions. |
| M05-L08 | Diminishing returns assumes no recurrence; restricted cardinality benchmark uses recovery-weighted exposure again, so scores illustrative. Full aisle objective has no classical greedy guarantee. |
| M05-L09 | Controlled static and dynamic density policies tie on aggregate metrics; no isolated dynamic ranking improvement demonstrated. |
| M05-L10 | Optional portfolio sensitivity excludes compliance; scenario bounds are not calibrated intervals. |
| M05-L11 | Oracle-information greedy is not exact optimum; signed value gap is a proxy. |
| M05-L12 | 316 inherited due/overdue SKUs require 861.57 minutes versus 240; strict day-730 deadlines infeasible. |
| M05-L13 | Information value conceptual; Whittle index bonus omitted. |
| M05-L14 | M5-based simulation and economic assumptions limit external validity; expanded synthetic tests do not establish empirical validity. |

## Module 06 — Count optimization

| ID | Limitation |
|---|---|
| M06-L01 | Strict deadlines are infeasible at the inherited starting state; 338 of 347 mandatory obligations are late. Zero unserved obligations is recovery, not on-time compliance. |
| M06-L02 | CP-SAT proves zero missed obligations only; lateness and economic gaps are 2.12% and 62.99%. No global lexicographic optimum is established. |
| M06-L03 | MILP is time-limited, with 42 final missed obligations. Different compliance levels and CP-SAT hints prevent a controlled economic or runtime superiority claim. |
| M06-L04 | Equal associate skills, equal availability, 20-minute imbalance limit and daily category floors are modelling assumptions. |
| M06-L05 | Shared setup is charged once per aisle-day even when multiple workers visit; physical routing and worker-specific travel are not modelled. |
| M06-L06 | Time and value discretization approximate the original objective and constraints. |
| M06-L07 | Stale post-count states receive no recovery credit; no validated posterior update is implemented. |
| M06-L08 | Lower-value scenario is deterministic and assumption-based, not a calibrated uncertainty interval or stochastic optimization guarantee. |
| M06-L09 | Capacity sweep is time-limited and nonmonotonic; it is not a certified Pareto frontier. |
| M06-L10 | CP-SAT improves estimated net value by only $0.51 versus aisle-aware greedy; no substantial or statistically established advantage. |
| M06-L11 | Day-one commitment is exported; live count execution, feedback-driven rescheduling and long-run 90-day compliance are not demonstrated. |
| M06-L12 | Values are model-estimated, not realized profit or causal intervention effects. One simulated store and four unit tests do not establish production scalability or external validity. |

## Module 07 — Scale and system design

| ID | Limitation |
|---|---|
| M07-L01 | Production throughput, row sizes, worker rates and staffing are assumptions; no distributed load test or cloud billing measurement. |
| M07-L02 | $32.22/day is ideal inference and solver compute only; remaining $467.78 is budget allocation, not measured infrastructure cost. |
| M07-L03 | Base projected 49.17 minutes excludes ingestion, allocation, publication and retries; end-to-end SLA is unverified. |
| M07-L04 | Global models, transfer, distillation and central column generation are proposed, not implemented or benchmarked. |
| M07-L05 | Seven upstream artifacts are read and hashed; this does not replay or semantically validate all upstream experiments. Three tests cover arithmetic, not comprehensive integration. |
| M07-L06 | Exploration assumes 60 optional slots per store; 5% gives 6,000 counts/day. $3,870/day is direct labour equivalent if incremental, excluding setup; substitution instead incurs opportunity cost. |
| M07-L07 | Monitoring, rollout gates, propensity estimation and causal experiments require field validation. |
| M07-L08 | Bay routing, intraday refresh and feedback-driven execution are proposed only. |
| M07-L09 | Production labour lower bound of 955.56 minutes/day assumes 2.15 minutes/count and excludes travel/setup; actual staffing needs unknown. |
| M07-L10 | Architecture figure is generated by the notebook after backend tracking; not automatically logged to MLflow. |

## Cross-module scientific gaps

- Post-burn-in material-gap prevalence is 45.71%, substantially above the assignment's illustrative 3–8% range. Any-gap prevalence is 64.24%. Precision and PR-AUC depend on prevalence; lower-prevalence transfer is unverified.
- Canonical TFT variable selection, temporal interpretation and native quantile forecasting are not implemented. DeepAR, iTransformer, N-HiTS and foundation-model comparisons remain outstanding; compact neural adaptations are not equivalent to canonical architectures.
- Do-nothing policy replay, matched-seed policy trajectories and realized incremental business outcomes are not available. Annualized chain arithmetic is not validated ROI.
- At 40,000 SKUs/store, the 90-day rule requires about 955.56 count minutes/day before setup at 2.15 minutes/count. Four hours cannot meet this average requirement. Exploration slots are conditional on adequate staffing.

## Module 08 — Application

| ID | Limitation |
|---|---|
| M08-L01 | Data mechanism controls illustrate rate changes; they do not replay the simulator. |
| M08-L02 | The threshold control changes the predicted probability cutoff, not the materiality definition. |
| M08-L03 | What-if uses an optional day-one heuristic, not the seven-day CP-SAT recovery model; mandatory deadlines and category floors are excluded. |
| M08-L04 | Canonical TFT interpretation is unavailable; no fabricated attention or variable-selection weights are shown. |
| M08-L05 | Capacity sweep is not a certified Pareto frontier. |
| M08-L06 | Annualized comparison is mechanical extrapolation of estimated value, not realized savings. |
| M08-L07 | Application depends on generated artifacts. Startup and integration were reported successful locally; every tab and clean-machine startup have not been independently tested. |
| M08-L08 | MLflow links require the local tracking service and original run records; a clone does not automatically restore those records. |

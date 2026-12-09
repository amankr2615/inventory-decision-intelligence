# Module 06 — Count optimization

## Objective and inputs
Generate a seven-day count plan for 1,600 SKUs using 11,200 SKU-day economic estimates from `data/processed/M05_planning_values.parquet`. The planning days are 730–736. Required constraints are 240 usable minutes per day, three associates, four minutes of setup per visited aisle per day and a 90-day recount deadline. Only day one is committed.

## Formulation
Let z(i,d,w) be a binary count assignment, x(i,d) its sum over workers, y(a,d) an aisle activation, and q(a,d,w) a setup assignment. Each SKU is counted at most once in the horizon. Counts activate their aisle; exactly one visiting worker is assigned its setup. Worker load is the sum of count durations and assigned setup. The implementation assumes equal 80-minute worker capacity, cross-training, maximum pairwise daily load difference of 20 minutes and at least one count per category per day. Time is rounded upward to hundredths of a minute and values to cents.

The economic objective maximizes the sum of selected Module 05 net values less shared aisle setup labour (4 × $18/60 per aisle-day). Individual count labour is already deducted in Module 05. For stale post-count predictions, recovery credit is removed conservatively; this is not a claim that discrepancy probability is zero.

## Infeasibility and recovery
316 due/overdue SKUs require at least 861.57 minutes on day 730, versus 240 available (shortfall 621.57 minutes). Strict deadline compliance is infeasible. Recovery minimizes unserved mandatory obligations, then total positive lateness in SKU-days, then economic cost. Unserved obligations accrue lateness through day 737. Prior achieved objectives are preserved with upper bounds, permitting improvement in later stages. Time-limited stages do not establish global lexicographic optimality.

## Solver comparison
| Solver | Stage | Objective | Bound | Gap | Seconds |
|---|---|---:|---:|---:|---:|
| CP-SAT | Missed | 0 | 0 | 0% | 3.40 |
| CP-SAT | Lateness | 24658 | 24135 | 2.12% | 20.60 |
| CP-SAT | Economic cost (cents) | 33106 | 12252 | 62.99% | 20.81 |
| HiGHS MILP | Missed | 44 | 0 | 100% | 20.17 |
| HiGHS MILP | Lateness | 24642 | 24280 | 1.47% | 20.21 |
| HiGHS MILP | Economic cost (cents) | 18509 | 11069 | 40.20% | 20.18 |

CP-SAT proved zero missed obligations; subsequent stages returned feasible incumbents. MILP was time-limited at all stages and its final reported policy missed 42 obligations (improvement over 44 is allowed by upper-bound locks). Stage times total 44.81 and 60.56 seconds respectively, excluding other experiments and overhead. CP-SAT uses hints; SciPy MILP has no warm-start interface here. Economic comparisons across unequal compliance outcomes are not like-for-like.

## Policy comparison
| Policy | Counts | Minutes | Missed | Lateness | Net value (USD) |
|---|---:|---:|---:|---:|---:|
| CP-SAT | 411 | 1632.13 | 0 | 24658 | -331.06 |
| MILP or fallback | 314 | 958.37 | 42 | 24641 | -185.09 |
| Random | 391 | 1673.11 | 0 | 24657 | -393.39 |
| ABC | 424 | 1675.68 | 0 | 24644 | -378.82 |
| Probability | 401 | 1674.51 | 0 | 24665 | -382.51 |
| Value | 406 | 1674.85 | 0 | 24656 | -338.12 |
| Aisle-aware | 400 | 1608.46 | 0 | 24659 | -331.57 |

CP-SAT has $62.33 less estimated loss than random (15.84%), but only $0.51 less than aisle-aware greedy, using 23.67 more minutes. Lateness differs across policies; no significant superiority or causal savings are established. Negative values reflect estimated costs of recovery, not measured losses.

## Extensions
Conservative scenario optimization reduces gross benefits while retaining costs. At identical achieved missed-count and lateness levels, nominal/lower-scenario values change from -$331.06/-$381.92 to -$334.13/-$379.26; labour falls by 49.66 minutes. This is deterministic scenario analysis, not calibrated stochastic robustness.

| Daily capacity (min) | Missed | Lateness | Net value (USD) |
|---:|---:|---:|---:|
| 180 | 66 | 25032 | -221.77 |
| 240 | 0 | 24658 | -331.06 |
| 300 | 2 | 24690 | -263.92 |
| 360 | 4 | 24736 | -299.95 |
| 480 | 0 | 24351 | -349.87 |

Capacity sweep is an approximate multiobjective trade-off, not a certified Pareto frontier. Nonmonotonic missed counts reflect incumbent quality and possibly changing workload constraints; do not infer a causal capacity effect. Workload balancing is explicitly constrained; physical route optimization is not implemented.

## Selected operational schedule
| Day | Counts | Minutes | Initial backlog remaining |
|---:|---:|---:|---:|
| 730 | 58 | 238.79 | 258 |
| 731 | 59 | 239.16 | 199 |
| 732 | 59 | 238.58 | 140 |
| 733 | 58 | 239.35 | 82 |
| 734 | 53 | 238.28 | 29 |
| 735 | 50 | 238.79 | 0 |
| 736 | 74 | 199.18 | 0 |

411 counts use 1,632.13 of 1,680 minutes (97.15%). All 347 horizon obligations are scheduled, but 338 are late; 316 initial obligations clear by day six in the plan. Maximum associate workload is 80 minutes and maximum daily imbalance 13.60 minutes. Day one commits 58 counts; remaining days are provisional. Net value per labour hour is -$12.17.

## Reproducibility and handoff
From the project root with the configured environment:

```bash
python -m pytest tests/test_module06.py -v
python -u -m src.module06 --mlflow --seconds 20
```

The candidate reported four passing tests and backend PASS. MLflow run `8b6cce1b573b4fc99a7a1e25293e7e94` finished. The executed `notebooks/06_count_optimization.ipynb` reports independent schedule audit PASS, including uniqueness, input alignment, capacity, shared setup, category coverage, lateness, economic reconciliation and commitment. It consumes frozen artifacts rather than rerunning optimization.

Reports in `outputs/reports/` use prefix `M06_`: feasibility_audit, solver_comparison, policy_comparison, robustness, sensitivity, count_plan, daily_summary, associate_workload, compliance_recovery and day1_commitment (CSV); execution_summary and notebook_validation (JSON). Figures are in `outputs/figures/`.

Module 07 should use bounded parallel store-level solves and validated greedy incumbents as a proposed scaling strategy, not measured production throughput. Module 08 should consume the selected plan and distinguish recovery from strict compliance. See `LIMITATIONS.md` for unresolved issues.

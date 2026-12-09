# Module 00 — Problem Formulation

## Objective

Formulate inventory discrepancy detection and cycle-count scheduling as an economically driven prediction and optimization problem.

## Scope

- One retail store with 1,600 SKUs across 10 categories.
- 730 days of historical data.
- Prediction horizon of 1–14 days.
- Rolling seven-day count schedule.
- Daily labour capacity of 240 minutes.
- Four-minute setup cost per aisle.
- Mandatory SKU recount within 90 days.

## Approach

- Define signed inventory gaps and distinguish recorded, physical and accessible inventory.
- Establish a material discrepancy prediction target.
- Translate discrepancy probabilities into expected economic value.
- Separate prediction from constrained decision-making.
- Define model, decision and business evaluation metrics.
- Account for selective count labels and counterfactual outcomes.

## Illustrative Economic Results

| Component | Value (USD) |
|---|---:|
| Gross recovery | 5.8800 |
| Customer substitution | -2.1168 |
| Counting labour | -0.6000 |
| Aisle setup | -1.2000 |
| False-positive penalty | -0.0200 |
| Net expected value | **1.9432** |

These results are analytical illustrations under configured assumptions, not observed retailer profits.

## Validation

- Economic conservation check: PASS.
- Waterfall artifact verification: PASS.
- Waterfall visualization checks: PASS.
- Economic and configuration regression tests: 113 previously passed.

## Implementation References

- [Formal problem formulation](../PROBLEM.md)
- [Problem formulation notebook](../notebooks/00_problem_formulation.ipynb)
- [Economic value engine](../src/economic_value.py)
- [Configuration loader](../src/config_loader.py)
- [Assumptions register](assumptions_register.csv)
- [Mathematical derivations](mathematical_derivations.md)
- [Literature review](literature_review.md)
- [Economic waterfall](../outputs/figures/M00_F01_economic_waterfall.png)

## Limitations

Economic parameters are illustrative and require retailer-specific validation. Inventory discrepancies will be simulated using historical M5 sales as a demand proxy. The formulation does not establish empirical causal recovery or realized financial returns.

## Connection to Subsequent Modules

Module 01 implements the inventory simulator using the defined inventory states and assumptions.

Detailed economic sensitivity, uncertainty and decision-regret experiments are organized under Module 05.

## Status

Problem formulation and illustrative economic validation completed. Supporting documentation consistency will be reviewed during final integration.

# Module 00 — Mathematical Derivations

**Author:** Aman Kumar
**Purpose:** Mathematical justification and technical defence
**Status:** Theoretical formulation; empirical validation pending

---

## 1. Inventory Conservation Principle

Inventory is a stock variable. Receipts, purchases, theft,
damage and transfers are flow variables.

The fundamental conservation equation is:

$$
\text{Closing stock}
=
\text{Opening stock}
+
\text{Inflows}
-
\text{Outflows}
$$

For physical inventory:

$$
T^-_{i,t+1}
=
T_{i,t}+R^T_{i,t}-Q_{i,t}+E^T_{i,t}
$$

For recorded inventory:

$$
B^-_{i,t+1}
=
B_{i,t}+R^B_{i,t}-S_{i,t}+E^B_{i,t}
$$

Physical inventory cannot be negative.

Recorded inventory may become negative because of transaction
errors or incorrect inventory adjustments.

### Derivation of the Inventory Gap

By definition:

$$
G_{i,t}=B_{i,t}-T_{i,t}
$$

Subtracting the physical inventory equation from the recorded
inventory equation gives:

$$
\begin{aligned}
G^-_{i,t+1}
={}&B_{i,t}-T_{i,t}\\
&+R^B_{i,t}-R^T_{i,t}\\
&+Q_{i,t}-S_{i,t}\\
&+E^B_{i,t}-E^T_{i,t}
\end{aligned}
$$

Therefore:

$$
G^-_{i,t+1}
=
G_{i,t}
+(R^B-R^T)
+(Q-S)
+(E^B-E^T)
$$

This equation identifies three fundamental sources of
inventory record discrepancies:

1. Receipt-recording discrepancies.
2. Sales-recording discrepancies.
3. Other physical or recorded inventory changes.

### Numerical Example

Opening book inventory = 20 units.

Opening physical inventory = 20 units.

Physical receipts = 10 units.

Recorded receipts = 12 units.

Actual purchases = 5 units.

Recorded purchases = 4 units.

Unrecorded theft = 3 units.

Closing physical inventory:

$$
T^-=20+10-5-3=22
$$

Closing book inventory:

$$
B^-=20+12-4=28
$$

Closing gap:

$$
G^-=28-22=6
$$

Using the derived gap equation:

$$
G^-=0+(12-10)+(5-4)+(0-(-3))=6
$$

Both approaches produce the same result.

---

## 2. Mathematical Representation of Error Mechanisms

| Mechanism | Physical effect | Recorded effect | Gap effect |
|---|---|---|---|
| POS under-recording | Actual purchase removed | Fewer units deducted | Positive |
| POS over-recording | Actual purchase removed | More units deducted | Negative |
| Theft | Stock removed | No adjustment | Positive |
| Receiving error | Actual quantity received | Incorrect quantity recorded | Either |
| Unrecorded spoilage | Stock removed | No adjustment | Positive |
| Misplacement | Total stock unchanged | No adjustment | Zero direct effect |
| Returns processing error | Depends on return | Incorrect adjustment | Either |
| Transfer or e-commerce error | Depends on movement | Incorrect adjustment | Either |
| Unrecorded DSD receipt | Stock received | No receipt recorded | Negative |

POS under-recording and over-recording are two directions
of the same mechanism.

The simulator therefore contains eight mechanism families.

### Example: Theft

Suppose an unrecorded theft removes k units.

$$
E^T=-k,\qquad E^B=0
$$

The change in gap is:

$$
\Delta G=0-(-k)=k
$$

### Example: Unrecorded Delivery

Suppose a vendor delivers k units without a recorded receipt.

$$
R^T=k,\qquad R^B=0
$$

Therefore:

$$
\Delta G=0-k=-k
$$

### Example: Misplacement

Suppose k units become inaccessible.

$$
\Delta T=0,\qquad \Delta B=0,\qquad \Delta M=k
$$

Consequently:

$$
\Delta G=0
$$

But accessible inventory decreases by k units, provided
those units were previously accessible.

This demonstrates why inventory accuracy and shelf availability
must be evaluated separately.

---

## 3. Accessible Inventory and Censored Demand

Accessible inventory is:

$$
A_{i,t}=T_{i,t}-M_{i,t}
$$

Subject to:

$$
0\leq M_{i,t}\leq T_{i,t}
$$

Actual purchases are:

$$
Q_{i,t}=\min(D_{i,t},A_{i,t})
$$

Lost unit demand before substitution is:

$$
L_{i,t}=\max(0,D_{i,t}-A_{i,t})
$$

Therefore:

$$
D_{i,t}=Q_{i,t}+L_{i,t}
$$

Recorded sales are:

$$
S_{i,t}=Q_{i,t}+\epsilon^{POS}_{i,t}
$$

### Numerical Example

Suppose:

- Latent demand = 10 units.
- Accessible inventory = 4 units.
- Actual purchases = 4 units.
- Lost unit demand = 6 units.

Observed sales alone cannot reveal the six lost units.

### Censored Likelihood

Assume accessible inventory a is known and POS recording
is accurate.

For a discrete demand distribution with probability mass
function f and cumulative distribution function F:

$$
P(Q=q\mid A=a)
=
\begin{cases}
f(q), & 0\leq q<a\\
1-F(a-1), & q=a\\
0, & \text{otherwise}
\end{cases}
$$

When purchases are below available inventory, demand is observed.

When purchases equal available inventory, demand is
right-censored.

The likelihood contribution is then the probability that
demand is at least the available quantity.

In real retail data, accessible inventory may itself be
unknown. The above likelihood therefore cannot be applied
directly without estimating accessibility or introducing
additional assumptions.

Module 02 investigates this identification problem.

---

## 4. Why Zero Sales Do Not Prove a Stockout

Assume unconstrained daily demand follows a Poisson distribution:

$$
D_t\sim\operatorname{Poisson}(\lambda)
$$

The probability of zero demand on one day is:

$$
P(D_t=0)=e^{-\lambda}
$$

Under independent days with constant demand intensity,
the probability of k consecutive zero-demand days is:

$$
P(D_1=\cdots=D_k=0)=e^{-k\lambda}
$$

For three consecutive days and mean demand of 0.3 units/day:

$$
P=e^{-3(0.3)}=0.4066
$$

For mean demand of 3 units/day:

$$
P=e^{-3(3)}=0.0001234
$$

Three zero-sales days are therefore much more unusual
for a fast-moving SKU than for a slow-moving SKU.

This motivates demand-normalised zero-streak features.

The Poisson calculation is an illustrative null model.
Overdispersion, seasonality, promotions, autocorrelation
and transaction errors may invalidate its assumptions.

---

## 5. Count Intervention and State Correction

Let C indicate whether a count occurs.

$$
C_{i,t}\in\{0,1\}
$$

Book inventory after reconciliation is:

$$
B_{i,t}
=
(1-C_{i,t})B^-_{i,t}
+
C_{i,t}\widehat T_{i,t}
$$

Under perfect physical measurement:

$$
\widehat T_{i,t}=T^-_{i,t}
$$

Therefore:

$$
\begin{aligned}
G_{i,t}
&=B_{i,t}-T^-_{i,t}\\
&=(1-C_{i,t})(B^-_{i,t}-T^-_{i,t})\\
&=(1-C_{i,t})G^-_{i,t}
\end{aligned}
$$

If no count occurs:

$$
C=0\Rightarrow G=G^-
$$

If a perfect count occurs:

$$
C=1\Rightarrow G=0
$$

### Imperfect Physical Count

Suppose:

$$
\widehat T=T^-+\epsilon^{count}
$$

Then:

$$
G=(1-C)G^-+C\epsilon^{count}
$$

A count may therefore introduce a new inventory error
if its measurement is inaccurate.

### Data Leakage Implication

The model predicts the pre-count discrepancy.

The post-count gap is an intervention outcome.

Using post-count inventory adjustments to predict the
same pre-count discrepancy would introduce target leakage.

---

## 6. Material Discrepancy Threshold

The primary target is:

$$
Y=
\mathbf{1}
\left(
|G^-|\geq3
\lor
|G^-|P\geq10
\right)
$$

For a positive selling price P and integer-valued gap,
the equivalent minimum unit threshold is:

$$
g_{\min}(P)
=
\min\left(3,\left\lceil\frac{10}{P}\right\rceil\right)
$$

Therefore:

$$
Y=\mathbf{1}(|G^-|\geq g_{\min}(P))
$$

| Selling price | Minimum material gap |
|---:|---:|
| $1 | 3 units |
| $2 | 3 units |
| $4 | 3 units |
| $5 | 2 units |
| $8 | 2 units |
| $10 | 1 unit |
| $20 | 1 unit |

The threshold combines operational materiality and
retail-value exposure.

Retail-value exposure is not equivalent to profit loss.

The thresholds are proposed modelling choices and must
be tested through sensitivity analysis.

Missing or invalid selling prices require an explicit
data-quality policy rather than silent imputation.

---

## 7. Probabilistic Prediction

The counterfactual target is:

$$
p^{(0)}_{i,t,h}
=
P(Y^{(0)}_{i,t+h}=1\mid\mathcal F_t)
$$

The superscript zero represents no additional counting
intervention between decision time and prediction horizon.

Define positive and negative material-gap events:

$$
E^+=\{Y=1,G^->0\}
$$

$$
E^-=\{Y=1,G^-<0\}
$$

These events are mutually exclusive.

Their union equals the material discrepancy event.

Therefore:

$$
P(Y=1)=P(E^+)+P(E^-)
$$

A three-class probability model may represent:

1. No material discrepancy.
2. Material positive discrepancy.
3. Material negative discrepancy.

The predicted probabilities must sum to one.

### Expected Material Signed Gap

Let:

$$
\mu^+=E[G^-\mid E^+]
$$

$$
\mu^-=E[-G^-\mid E^-]
$$

Then:

$$
E[G^-Y]=p^+\mu^+-p^-\mu^-
$$

### Expected Material Absolute Gap

$$
E[|G^-|Y]=p^+\mu^++p^-\mu^-
$$

These equations describe the material component only.

The full expected gap must additionally account for
non-material discrepancies.

### Why Signed Regression Alone Is Insufficient

Suppose:

- Probability of a +10-unit gap = 0.5.
- Probability of a -10-unit gap = 0.5.

Then:

$$
E[G]=0.5(10)+0.5(-10)=0
$$

However:

$$
E[|G|]=0.5(10)+0.5(10)=10
$$

The expected signed gap is zero despite substantial
inventory uncertainty.

Direction and severity should therefore be preserved.

---

## 8. Classification Loss and Calibration

For a binary discrepancy target y and predicted probability p,
binary cross-entropy is:

$$
\mathcal L_{BCE}
=
-[y\log p+(1-y)\log(1-p)]
$$

For a three-class model, categorical cross-entropy is:

$$
\mathcal L_{CE}
=
-\sum_{c=1}^{3}y_c\log p_c
$$

Cross-entropy encourages accurate probability estimates.

However, finite training data, class weighting, model
misspecification and distribution shift may produce
miscalibrated predictions.

### Brier Score

$$
BS=\frac{1}{n}\sum_{j=1}^{n}(p_j-y_j)^2
$$

Lower values indicate better probabilistic performance.

### Calibration Definition

A calibrated classifier satisfies:

$$
P(Y=1\mid\widehat p=p)=p
$$

Among predictions near 0.8, approximately 80% should
correspond to actual positive outcomes.

Calibration is particularly important because predicted
probabilities enter the economic objective directly.

---

## 9. Economic Value Derivation

### 9.1 Positive-Gap Pathway

Define:

- p: Probability of a material positive gap.
- q: Conditional probability that the gap causes lost demand.
- r: Conditional probability that counting resolves the disruption.
- L: Conditional lost units per day.
- H: Recoverable duration in days.
- m: Contribution margin per unit.
- s: Substitution probability.
- eta: Fraction of margin recovered through substitution.

The simplified expected gross recovery is:

$$
V^+=pqrLHm(1-s\eta)
$$

### Dimensional Analysis

$$
[\text{probability}]^3
\times
\frac{\text{units}}{\text{day}}
\times
\text{days}
\times
\frac{\$}{\text{unit}}
=
\$
$$

The expression is dimensionally consistent.

It assumes that conditional quantities can be represented
by suitable point estimates.

If demand, duration, margin and recovery are dependent,
their joint conditional expectation should be estimated.

### 9.2 Negative-Gap Pathway

Let:

- N: Excess units prevented.
- C: Acquisition cost per unit.
- k: Annual carrying-cost rate.
- H: Exposure duration in days.
- pi_sp: Spoilage probability.
- pi_md: Markdown probability.
- delta: Markdown loss fraction.
- P: Selling price.

Carrying cost avoided:

$$
V^{carry}=NCk\frac{H}{365}
$$

Expected spoilage cost avoided:

$$
V^{sp}=N\pi^{sp}C
$$

Expected markdown loss avoided:

$$
V^{md}=N\pi^{md}\delta P
$$

The simplified total conditional value is:

$$
V^-=p^-q^-r^-
(V^{carry}+V^{sp}+V^{md})
$$

Each component is measured in dollars.

Spoilage and markdown are mutually exclusive terminal
outcomes in the initial model.

Exposure duration and inventory holding trajectories
require refinement during simulation.

### 9.3 Net Count Value

$$
V^{net}=V^{gross}-C^{count}-C^{setup}-C^{extra}
$$

The count labour cost is:

$$
C^{count}=\tau\frac{w}{60}
$$

where w is hourly labour cost and tau is counting time
in minutes.

Aisle setup cost is:

$$
C^{setup}=4\frac{w}{60}
$$

Setup cost is charged once per activated aisle per day,
not once per SKU.

---

## 10. Break-Even Analysis

For an isolated count, let total incremental cost be K.

The count is economically favourable when:

$$
pqrLHm(1-s\eta)>K
$$

Solving for the minimum positive-gap probability:

$$
p^*=
\frac{K}{qrLHm(1-s\eta)}
$$

This expression assumes K is independent of p.

If an additional unnecessary-count penalty f applies
with probability (1-p), and every non-positive-gap
outcome is assumed non-actionable:

$$
V^{net}
=
pqrLHm(1-s\eta)-K-(1-p)f
$$

Rearranging:

$$
V^{net}
=
p[qrLHm(1-s\eta)+f]-K-f
$$

The corrected break-even probability is:

$$
p^*
=
\frac{K+f}{qrLHm(1-s\eta)+f}
$$

### Numerical Example

Using:

- q = 0.50
- r = 0.70
- L = 1.5 units/day
- H = 7 days
- m = $2/unit
- s = 0.30
- eta = 0.80
- K = $1.80
- f = $0.10

The conditional recoverable contribution is:

$$
qrLHm(1-s\eta)=5.586
$$

Therefore:

$$
p^*=\frac{1.90}{5.686}\approx0.3342
$$

The break-even probability is approximately 33.42%.

This threshold is not a universal classification cutoff.

It depends on economic parameters, shared setup costs,
compliance requirements and other competing SKU opportunities.

A mandatory compliance count may be scheduled even when
its immediate expected net value is negative.

---

## 11. Economic Sensitivity Derivatives

Define:

$$
V=pqrLHm(1-s\eta)-K
$$

Holding other variables constant:

### Recovery Effectiveness

$$
\frac{\partial V}{\partial r}
=
pqLHm(1-s\eta)
$$

Higher recovery effectiveness increases expected value.

### Substitution Probability

$$
\frac{\partial V}{\partial s}
=
-pqrLHm\eta
$$

Higher substitution reduces the incremental margin
recoverable through the count.

### Hourly Labour Cost

If total labour duration is tau_total minutes:

$$
K=\frac{w\tau_{total}}{60}
$$

Then:

$$
\frac{\partial V}{\partial w}
=
-\frac{\tau_{total}}{60}
$$

These derivatives describe local sensitivity under
fixed assumptions.

Global sensitivity analysis must additionally consider
parameter ranges, interactions and changes in the
optimised schedule.

---

## 12. Optimisation Problem Structure

Without aisle setup, associate assignment or compliance
constraints, a simplified single-day problem is:

$$
\max_x\sum_i v_ix_i
$$

Subject to:

$$
\sum_i\tau_ix_i\leq H
$$

$$
x_i\in\{0,1\}
$$

This is the 0-1 knapsack problem.

The full inventory counting problem extends this structure
with:

- Multiple planning days.
- Multiple associates.
- Skill eligibility.
- Individual availability.
- Shared aisle activation costs.
- Mandatory compliance deadlines.
- Schedule stability.
- Workload balancing.

Consequently, ranking SKUs by predicted probability or
individual economic value does not generally produce
the globally optimal schedule.

### Shared Aisle Setup

For selected SKU set S, define:

$$
C^{setup}(S)
=
\sum_a c_a
\mathbf{1}(S\cap I_a\neq\varnothing)
$$

where I_a is the set of SKUs in aisle a.

The marginal setup cost of adding another SKU from an
already activated aisle is zero.

This creates economies of grouping.

Shared setup costs alone do not establish that the
complete net-value objective is submodular.

### Greedy Counterexample

Available labour = 12 minutes.

Count duration = 2 minutes per SKU.

Setup duration = 4 minutes per aisle.

| SKU | Aisle | Gross value |
|---|---|---:|
| A1 | A | $9 |
| A2 | A | $8 |
| A3 | A | $7 |
| A4 | A | $6 |
| B1 | B | $12 |

Individual-value greedy selects B1 and A1.

Total labour:

$$
2+2+4+4=12
$$

Total gross value:

$$
12+9=21
$$

Aisle-aware optimisation selects A1, A2, A3 and A4.

Total labour:

$$
4(2)+4=12
$$

Total gross value:

$$
9+8+7+6=30
$$

Relative improvement in this constructed example:

$$
\frac{30-21}{21}\times100=42.86\%
$$

This is a mathematical counterexample, not an empirical
performance claim.

---

## 13. Compliance and Capacity

For N active SKUs and maximum recount interval R:

$$
\text{Minimum long-run average counts/day}=\frac{N}{R}
$$

With 1,600 SKUs and a 90-day interval:

$$
\frac{1600}{90}=17.78
$$

At an illustrative average count duration of 2.15 minutes:

$$
17.78(2.15)=38.22\text{ minutes/day}
$$

Relative daily capacity consumption:

$$
\frac{38.22}{240}\times100=15.93\%
$$

This excludes aisle setup and skill constraints.

### Deadline Feasibility

For each future deadline k, a necessary aggregate
condition is:

$$
\sum_{i:r_i\leq k}\tau_i
\leq
\sum_{d=1}^{k}H_d
$$

This condition is not sufficient because it ignores
aisle setup, eligibility and indivisible assignments.

The scheduling solver must explicitly verify feasibility.

A rolling-horizon feasibility guard is required to
prevent repeated postponement of mandatory counts.

---

## 14. Selective Labels and Propensity Weighting

Let C indicate whether an inventory discrepancy label
is observed through a physical count.

Define the observation propensity:

$$
e(X)=P(C=1\mid X)
$$

Under conditional exchangeability and positivity:

$$
E\left[\frac{CY}{e(X)}\right]=E[Y]
$$

### Derivation

Using conditional expectation:

$$
E\left[\frac{CY}{e(X)}\mid X\right]
=
\frac{E[CY\mid X]}{e(X)}
$$

If C and Y are conditionally independent given X:

$$
E[CY\mid X]
=
E[C\mid X]E[Y\mid X]
$$

Since E[C|X] = e(X):

$$
E\left[\frac{CY}{e(X)}\mid X\right]
=
E[Y\mid X]
$$

Taking expectation over X gives the result.

### Limitations

- Zero observation propensity prevents identification.
- Small propensities produce high-variance weights.
- Unobserved confounding invalidates the independence assumption.
- Historical counts also change future inventory states.

Inverse propensity weighting alone does not identify
the causal effect of counting.

Sequential treatment effects require additional assumptions
and appropriate longitudinal methods.

---

## 15. Counterfactual Policy Evaluation

Define:

$$
\Delta V(\pi,\pi_0)
=
E[V^\pi-V^{\pi_0}]
$$

For M matched simulation replications:

$$
\widehat{\Delta V}
=
\frac{1}{M}
\sum_{j=1}^{M}
(V_j^\pi-V_j^{\pi_0})
$$

Let:

$$
Z_j=V_j^\pi-V_j^{\pi_0}
$$

The estimated standard error is:

$$
SE=\frac{s_Z}{\sqrt M}
$$

For independent matched replications, an approximate
95% confidence interval is:

$$
\overline Z
\pm
t_{M-1,0.975}\frac{s_Z}{\sqrt M}
$$

Common random numbers reduce variance when policy
outcomes are positively correlated:

$$
\operatorname{Var}(V^\pi-V^{\pi_0})
=
\operatorname{Var}(V^\pi)
+
\operatorname{Var}(V^{\pi_0})
-
2\operatorname{Cov}(V^\pi,V^{\pi_0})
$$

Each policy must evolve its own inventory and replenishment
state while sharing appropriately matched exogenous
random inputs.

The resulting confidence interval measures simulation
uncertainty under the specified simulator.

It does not measure uncertainty about real-world
retailer profitability.

---

## 16. Prediction Quality Versus Decision Quality

Let model A and model B generate different risk estimates.

Even if:

$$
PR\text{-}AUC_A>PR\text{-}AUC_B
$$

it does not necessarily follow that:

$$
V^{\pi_A}>V^{\pi_B}
$$

Economic outcomes additionally depend on:

- Gap direction and magnitude.
- Contribution margin.
- Demand intensity.
- Recoverability.
- Counting duration.
- Shared aisle setup.
- Compliance deadlines.

This motivates evaluating prediction models through
their downstream decisions.

For a fixed feasible set and known true expected
decision coefficients, decision regret can be defined as:

$$
R(\widehat v,v)
=
v^\top x^*(v)-v^\top x^*(\widehat v)
$$

where x*(v) is the optimal decision under true values
and x*(v_hat) is the decision under estimated values.

Costs and operational penalties must be incorporated
consistently into the decision coefficients or the
complete objective.

This formulation is inspired by predict-then-optimise
methodology. It is not a claim that SPO+ training
has already been implemented.

---

## 17. Mathematical Validation Checklist

The following properties will be tested in Python:

- Physical inventory remains non-negative.
- Accessible inventory never exceeds physical inventory.
- Gap equals book inventory minus physical inventory.
- Inventory conservation holds.
- Actual purchases never exceed accessible inventory.
- Lost demand remains non-negative.
- Perfect counts reconcile the inventory record.
- Imperfect counts preserve measurement-error effects.
- Misplacement does not directly alter the record gap.
- Predicted class probabilities sum to one.
- Economic quantities have consistent units.
- Shared aisle setup is charged once.
- All mandatory scheduling constraints are satisfied.
- Counterfactual comparisons use matched random inputs.

These are planned validation tests.

No test is considered passed until executed successfully.

---

## 18. References and Evidence Status

The derivations above follow the proposed mathematical
formulation and standard probability, inventory
conservation and optimisation principles.

Relevant research references include:

1. DeHoratius and Raman (2008).
2. DeHoratius et al. (2023).
3. Elmachtoub and Grigas (2022).
4. Gruen and Corsten (2007).

The numerical examples are constructed illustrations.

They are not reproduced experimental results from
the cited publications.

Literature-specific claims and parameter provenance
will be documented separately in literature_review.md.

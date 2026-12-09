# The Shelf Is Empty. The System Disagrees.
**Aman Kumar | Eizen AI | Module 00 — Problem formulation**

## 1. Business objective and scope
Inventory errors suppress necessary replenishment or trigger unnecessary orders. Rather than maximize the number of discrepancies found, prioritize counts that recover contribution margin and avoid costs, subject to store labour and compliance. The deliverable is a rolling seven-day count plan for 1,600 SKUs in ten categories, using 730 days of history (1,168,000 SKU-days). Three associates share 240 minutes/day; counts take 0.8–3.5 minutes, aisle setup takes four minutes per visited aisle/day, and every SKU must be counted within 90 days. Prediction horizons are 1–14 days. These are assignment requirements (R).

## 2. Inventory state and prediction
Let $i,a,w,d,t,h$ index SKU, aisle, associate, planning day, observation day and forecast horizon. $a(i)$ maps a SKU to its aisle. $\mathcal F_t$ is information available at decision time. Book stock $B$, physical stock $T$, misplaced stock $M$, accessible stock $A=T-M$ (with $0\le M\le T$), latent demand $D$, actual purchases $Q=\min(D,A)$ and POS sales $S=Q+\epsilon^{POS}$ distinguish physical reality from recorded transactions. The signed gap is $G=B-T$. Positive gaps are phantom inventory; negative gaps are ghost shortages. Unknown out-of-stock is $U=\mathbf1(B>0,A=0)$, which can occur even with zero record gap; known stockout has nonpositive book stock and no accessible stock.

With physical and recorded receipts $R^T,R^B$ and other signed changes $E^T,E^B$, the pre-count states obey $T'=T+R^T-Q+E^T$, $B'=B+R^B-S+E^B$, hence $G'=G+(R^B-R^T)+(Q-S)+(E^B-E^T)$. Physical withdrawals cannot exceed available stock. A count indicator $C$ reconciles book stock to measured physical stock: $B_{new}=(1-C)B'+C\widehat T$. Initially assume perfect measurement (S), not immediate shelf recovery.

For selling price $P$, define material discrepancy $Y=\mathbf1(|G'|\ge3\ \lor\ |G'|P\ge10)$ (S). Predict $p_{i,t,h}=\Pr(Y^{(0)}_{i,t+h}=1\mid\mathcal F_t)$, where (0) means no additional count before the target. Split into mutually exclusive material positive and negative probabilities $p^+,p^-$, with $p=p^++p^-$ and $p^0=1-p$. Estimate conditional gap magnitudes, demand quantiles and persistence as supporting outputs. Classification provides calibrated risk at count capacity; signed regression can cancel opposing errors, and dollar gap is not recoverable profit. Unknown stockout is a separate secondary target. Never use latent truth or post-count information as pre-count features.

## 3. Quantified value tree and economic objective
The primary objective is expected incremental contribution and avoided costs, not detection rate. Let $v_{id}=E[V^{(1)}-V^{(0)}\mid\mathcal F_t]$ denote gross incremental benefit over a common evaluation window, excluding counting costs. The conservative approximation is $v=V^++V^-$, with

$$V^+=p^+q^+r^+LHm(1-s\eta)$$

$$V^-=p^-q^-r^-N[C_a k H_e/365+\pi_{sp}C_a+\pi_{md}\delta P].$$

Here $q$ is conditional exposure, $r$ recovery effectiveness, $L$ daily lost units, $H$ recoverable duration after lead time, $m$ unit contribution, $s$ substitution probability, $\eta$ retained margin fraction, $N$ excess units prevented, $C_a$ acquisition cost, $k$ annual carrying rate, $H_e$ exposure days, and $\pi_{sp},\pi_{md},\delta$ spoilage/markdown probabilities and markdown loss fraction.

| Pathway / coefficient | Initial scenario | Classification |
|---|---|---|
| Price | M5 observed price | V |
| Lost demand exposure / excess order exposure | 50% / 40% | U |
| Count recovery | 70% | U |
| Lost units / recoverable duration / lead time | 1.5/day / 7 days / 2 days | U |
| Contribution / acquisition cost proxy | 25% / 75% of price | S |
| Substitution / retained margin | 45% / 80% | U |
| Basket abandonment / additional contribution | 5% / $4 | U |
| Churn / future contribution loss | 0.5% / $20 | U |
| Pick failure / wasted time | 10% / 2 min | U |
| Excess units / exposure | 5 / 30 days | U |
| Carrying rate / spoilage / markdown / markdown loss | 20% annual / 5% / 10% / 20% | U |
| Labour / additional nonactionable penalty | $18/hour / $0.10 | U / S |

The 45% substitution scenario is informed by historical retail literature, not measured for this store; 30% remains an alternative. Basket abandonment, churn and pick-failure benefits are quantified but excluded from the implemented conservative objective to avoid unsupported incremental attribution. Spoilage and markdown are mutually exclusive terminal outcomes (S). The multiplicative approximation and additive SKU benefits are simplifying assumptions. Persistence and recovery should ultimately vary by SKU. Full provenance and ranges are in `docs/assumptions_register.csv`.

Example: $p^+=0.8$, $q^+=0.5$, $r=0.7$, $L=1.5$, $H=7$, $m=2$ yield $5.88 gross. Substitution offsets $2.1168; two minutes of labour cost $0.60; four minutes of setup cost $1.20; nonactionable penalty is $0.02. Net expected value is **$1.9432**, or $3.1432 if the aisle setup is already covered. These are illustrative dollars, not observed ROI.

## 4. Decision formulation
Binary $x_{id}$ schedules a count, $y_{ad}$ activates an aisle, $z_{iwd}$ assigns an associate, and $u_{awd}$ assigns setup. Let $\tau_i$ be count minutes, $c_w$ labour dollars/minute, $H_{wd}$ associate availability, $e_{iw},b_{aw}$ eligibility, $r_i$ days until recount deadline, $f_{id}=0.10p^0_{id}$ expected additional disruption, and $\xi_j,\lambda_j$ soft deviations and dollar-equivalent penalties.

$$\max \sum_{id}(v_{id}-f_{id})x_{id}-\sum_{iwd}c_w\tau_i z_{iwd}-4\sum_{awd}c_wu_{awd}-\sum_j\lambda_j\xi_j.$$

Hard constraints (for applicable indices):

$$\sum_w z_{iwd}=x_{id},\quad x_{id}\le y_{a(i)d},\quad y_{ad}\le\sum_{i:a(i)=a}x_{id},\quad\sum_wu_{awd}=y_{ad}.$$
$$\sum_i\tau_i z_{iwd}+4\sum_a u_{awd}\le H_{wd},\quad \sum_{iw}\tau_i z_{iwd}+4\sum_{aw}u_{awd}\le240.$$
$$z_{iwd}\le e_{iw},\quad u_{awd}\le b_{aw},\quad\sum_{d=1}^7x_{id}\le1,\quad\sum_{d=1}^{r_i}x_{id}=1\ (1\le r_i\le7).$$

Flag overdue SKUs for immediate remediation; report infeasibility rather than silently violate compliance. Commit day one and replan the remaining horizon. Soft preferences are workload balance ($0.05/min deviation), schedule stability ($0.25/changed assignment) and category concentration ($0.10/excess count); these are illustrative (S), not measured costs. Detailed penalty definitions and solver implementation belong to Module 06. Shared setup is charged once per aisle/day, not once per SKU. Average compliance demand is 17.78 counts/day, about 38.22 minutes at 2.15 minutes/count before setup; this does not prove individual schedule feasibility.

## 5. Evaluation and counterfactual
| Level | Metrics |
|---|---|
| Model | PR-AUC, Brier/calibration, precision at actual capacity, demand forecast error |
| Decision | Net dollars per labour hour, hit rate, counts per material gap, feasibility and compliance |
| Business | Record accuracy, on-shelf availability, shrink and incremental sales |

Model metrics are diagnostic; economic value is primary. Compare do-nothing (unconstrained reference, not compliance-feasible), fixed ABC rotation and capacity-matched heuristic policies. Use matched exogenous random streams in simulation, allowing endogenous inventory trajectories to diverge. Estimate paired policy differences across seeds; do not claim real-store causal effects. Historical counts are selective and change future states; uncounted labels are missing, not negatives. Propensity weighting requires overlap and conditional exchangeability, which may fail. A randomized, capacity-matched store/aisle trial with independent audits is the proposed real-world validation. Report actual baseline differences only after evaluation.

## 6. Assumptions and limitations
R = assignment requirement; V = verifiable with available evidence; U = currently unverified; S = deliberately simplifying. The full register provides per-parameter classification, provenance and validation methods. M5 sales are a demand proxy, not unconstrained demand; category mapping and inventory errors are synthetic. The 65% inaccuracy target concerns any gap, not material gaps. Perfect counts, independent scenario inputs and fixed recovery duration may misrepresent real operations. Models can learn simulator artifacts; counting does not guarantee shelf recovery. Initial sensitivity priorities were recovery, substitution and labour; the executed M05 portfolio sensitivity ranks recovery, gross margin and labour highest. Historical shrink/OOS benchmarks are sanity checks, not proof of achievable savings. No retailer ROI or chain-scale performance is claimed.

References: Eizen AI assignment; DeHoratius & Raman (2008), *Inventory Record Inaccuracy: An Empirical Analysis*; Gruen & Corsten (2007), *A Comprehensive Guide to Retail Out-of-Stock Reduction*; Elmachtoub & Grigas (2022), *Smart Predict, then Optimize*; M5 competition data. Detailed literature and derivations are in `docs/`.

## 7. Final implementation reconciliation

The preceding formulation specifies the intended problem. The executed prototype makes the following explicit approximations:

- M04 estimates factual/untreated-window risk, not an identified no-count counterfactual. Signed unit expectations are unconditional; allocating them to material events in M05 is approximate.
- M05 caps lost demand exposure by predicted gap magnitude and uses scenario-based recovery and persistence. Basket abandonment, churn and pick failure remain excluded from the operational objective.
- M06 assumes three equally available, cross-trained associates, with a 20-minute workload spread bound and daily category coverage. Schedule-stability and concentration penalties above are not implemented as written. Setup is charged once per aisle-day and assigned to a visiting associate.
- The inherited historical policy creates 316 due/overdue SKUs requiring 861.57 minutes on day one versus 240 available. Strict compliance is infeasible; the implemented recovery objective lexicographically minimizes missed obligations, lateness and estimated net cost. Only the first CP-SAT stage is proven optimal. The plan serves 347 mandatory obligations, 338 late. Day one is committed; sustained rolling compliance is not demonstrated.
- Policy comparisons use estimated portfolio values on frozen predictions, not matched-seed policy replay. The do-nothing counterfactual and causal effects remain outstanding. The proposed evaluation in Section 5 is not an executed experiment.
- M07 is a production design and assumption-based projection. M08 optional what-if calculations are not a full compliance-constrained reoptimization.

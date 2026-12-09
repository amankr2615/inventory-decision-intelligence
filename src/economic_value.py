"""
Economic value engine for inventory count prioritization.

Module 00:
    Mathematical validation and illustrative economics.

Module 05:
    SKU-level expected economic value estimation.

Module 06:
    Objective coefficients for workforce optimization.
"""

from dataclasses import dataclass, asdict
import math


# ------------------------------------------------------------
# 1. Input validation utilities
# ------------------------------------------------------------

def validate_probability(name, value):
    """
    Ensure a probability lies between zero and one.
    """

    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(
            f"{name} must be between 0 and 1."
        )


def validate_nonnegative(name, value):
    """
    Ensure a quantity is finite and non-negative.
    """

    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{name} must be finite and non-negative."
        )


# ------------------------------------------------------------
# 2. Structured economic output
# ------------------------------------------------------------

@dataclass(frozen=True)
class EconomicResult:
    """
    Store individual economic components for transparency.
    """

    gross_recovery: float
    substitution_adjustment: float
    recovered_margin: float
    counting_labour_cost: float
    aisle_setup_cost: float
    false_positive_cost: float
    net_value_before_setup: float
    net_value: float

    def to_dict(self):
        """
        Convert the result into a dictionary for reporting.
        """
        return asdict(self)


# ------------------------------------------------------------
# 3. Positive discrepancy economic value
# ------------------------------------------------------------

def positive_discrepancy_value(
    discrepancy_probability,
    exposure_probability,
    recovery_effectiveness,
    daily_lost_units,
    recoverable_days,
    unit_margin,
    substitution_probability,
    substitute_margin_retention,
    hourly_labour_cost,
    count_minutes,
    setup_minutes=0.0,
    false_positive_penalty=0.0,
    nonactionable_probability=None
):
    """
    Estimate the economic value of correcting
    a positive inventory discrepancy.

    All monetary values are expressed in USD.

    The function assumes that lost demand and
    recoverable selling days are conditional exposure
    estimates rather than unconditional totals.
    """

    # Validate probability inputs.
    probabilities = {
        "discrepancy_probability":
            discrepancy_probability,

        "exposure_probability":
            exposure_probability,

        "recovery_effectiveness":
            recovery_effectiveness,

        "substitution_probability":
            substitution_probability,

        "substitute_margin_retention":
            substitute_margin_retention
    }

    for name, value in probabilities.items():
        validate_probability(name, value)

    # Validate monetary and operational quantities.
    quantities = {
        "daily_lost_units": daily_lost_units,
        "recoverable_days": recoverable_days,
        "unit_margin": unit_margin,
        "hourly_labour_cost": hourly_labour_cost,
        "count_minutes": count_minutes,
        "setup_minutes": setup_minutes,
        "false_positive_penalty": false_positive_penalty
    }

    for name, value in quantities.items():
        validate_nonnegative(name, value)

    # For the isolated positive-discrepancy example,
    # assume all other outcomes are non-actionable.
    #
    # The combined economic model must instead supply
    # the actual non-actionable class probability.
    if nonactionable_probability is None:
        nonactionable_probability = (
            1 - discrepancy_probability
        )

    validate_probability(
        "nonactionable_probability",
        nonactionable_probability
    )

    if (
        discrepancy_probability
        + nonactionable_probability
        > 1 + 1e-9
    ):
        raise ValueError(
            "Incompatible class probabilities."
        )

    # Expected gross contribution margin recovery.
    gross_recovery = (
        discrepancy_probability
        * exposure_probability
        * recovery_effectiveness
        * daily_lost_units
        * recoverable_days
        * unit_margin
    )

    # Some customer demand would already be recovered
    # through substitute products.
    substitution_adjustment = (
        gross_recovery
        * substitution_probability
        * substitute_margin_retention
    )

    # Incremental contribution margin.
    recovered_margin = (
        gross_recovery - substitution_adjustment
    )

    # Convert labour minutes into monetary cost.
    counting_labour_cost = (
        hourly_labour_cost * count_minutes / 60
    )

    aisle_setup_cost = (
        hourly_labour_cost * setup_minutes / 60
    )

    # Expected additional cost of a non-actionable count.
    false_positive_cost = (
        nonactionable_probability
        * false_positive_penalty
    )

    # SKU-level value before shared aisle setup.
    net_value_before_setup = (
        recovered_margin
        - counting_labour_cost
        - false_positive_cost
    )

    # Standalone value including supplied setup cost.
    net_value = (
        net_value_before_setup
        - aisle_setup_cost
    )

    return EconomicResult(
        gross_recovery=gross_recovery,
        substitution_adjustment=substitution_adjustment,
        recovered_margin=recovered_margin,
        counting_labour_cost=counting_labour_cost,
        aisle_setup_cost=aisle_setup_cost,
        false_positive_cost=false_positive_cost,
        net_value_before_setup=net_value_before_setup,
        net_value=net_value
    )

# ------------------------------------------------------------
# 4. Structured negative discrepancy output
# ------------------------------------------------------------

@dataclass(frozen=True)
class NegativeEconomicResult:
    """
    Economic components associated with correcting
    a negative inventory discrepancy.
    """

    holding_cost: float
    spoilage_cost: float
    markdown_cost: float
    conditional_excess_cost: float
    expected_avoidable_cost: float
    counting_labour_cost: float
    aisle_setup_cost: float
    false_positive_cost: float
    net_value_before_setup: float
    net_value: float

    def to_dict(self):
        """Convert the result into a reporting dictionary."""
        return asdict(self)


# ------------------------------------------------------------
# 5. Negative discrepancy economic value
# ------------------------------------------------------------

def negative_discrepancy_value(
    discrepancy_probability,
    exposure_probability,
    recovery_effectiveness,
    excess_units,
    unit_price,
    acquisition_cost_fraction,
    annual_holding_rate,
    exposure_days,
    spoilage_probability,
    markdown_probability,
    markdown_loss_fraction,
    hourly_labour_cost,
    count_minutes,
    setup_minutes=0.0,
    false_positive_penalty=0.0,
    nonactionable_probability=None
):
    """
    Estimate the economic benefit of correcting
    a negative inventory discrepancy.

    Excess units represent potentially avoidable
    additional replenishment, not necessarily the
    absolute inventory discrepancy.

    All monetary values are expressed in USD.
    """

    # Validate probability and fractional inputs.
    probabilities = {
        "discrepancy_probability":
            discrepancy_probability,

        "exposure_probability":
            exposure_probability,

        "recovery_effectiveness":
            recovery_effectiveness,

        "acquisition_cost_fraction":
            acquisition_cost_fraction,

        "spoilage_probability":
            spoilage_probability,

        "markdown_probability":
            markdown_probability,

        "markdown_loss_fraction":
            markdown_loss_fraction
    }

    for name, value in probabilities.items():
        validate_probability(name, value)

    # Spoilage and markdown are mutually exclusive
    # outcomes for an individual excess unit.
    if spoilage_probability + markdown_probability > 1:
        raise ValueError(
            "Spoilage and markdown probabilities "
            "cannot sum to more than one."
        )

    # Validate monetary and operational quantities.
    quantities = {
        "excess_units": excess_units,
        "unit_price": unit_price,
        "annual_holding_rate": annual_holding_rate,
        "exposure_days": exposure_days,
        "hourly_labour_cost": hourly_labour_cost,
        "count_minutes": count_minutes,
        "setup_minutes": setup_minutes,
        "false_positive_penalty": false_positive_penalty
    }

    for name, value in quantities.items():
        validate_nonnegative(name, value)

    # For an isolated negative discrepancy example,
    # assume remaining outcomes are non-actionable.
    if nonactionable_probability is None:
        nonactionable_probability = (
            1 - discrepancy_probability
        )

    validate_probability(
        "nonactionable_probability",
        nonactionable_probability
    )

    if (
        discrepancy_probability
        + nonactionable_probability
        > 1 + 1e-9
    ):
        raise ValueError(
            "Incompatible class probabilities."
        )

    # Estimate the acquisition cost per unit.
    unit_cost = (
        unit_price * acquisition_cost_fraction
    )

    # Cost of carrying unnecessary inventory.
    holding_cost = (
        excess_units
        * unit_cost
        * annual_holding_rate
        * exposure_days / 365
    )

    # Expected acquisition cost lost through spoilage.
    spoilage_cost = (
        excess_units
        * unit_cost
        * spoilage_probability
    )

    # Expected revenue reduction through markdowns.
    markdown_cost = (
        excess_units
        * unit_price
        * markdown_probability
        * markdown_loss_fraction
    )

    # Total conditional economic exposure.
    conditional_excess_cost = (
        holding_cost
        + spoilage_cost
        + markdown_cost
    )

    # Expected avoidable economic cost.
    expected_avoidable_cost = (
        discrepancy_probability
        * exposure_probability
        * recovery_effectiveness
        * conditional_excess_cost
    )

    # Convert operational time into labour costs.
    counting_labour_cost = (
        hourly_labour_cost * count_minutes / 60
    )

    aisle_setup_cost = (
        hourly_labour_cost * setup_minutes / 60
    )

    # Additional penalty for a non-actionable count.
    false_positive_cost = (
        nonactionable_probability
        * false_positive_penalty
    )

    # Calculate SKU-level economic value.
    net_value_before_setup = (
        expected_avoidable_cost
        - counting_labour_cost
        - false_positive_cost
    )

    net_value = (
        net_value_before_setup
        - aisle_setup_cost
    )

    return NegativeEconomicResult(
        holding_cost=holding_cost,
        spoilage_cost=spoilage_cost,
        markdown_cost=markdown_cost,
        conditional_excess_cost=conditional_excess_cost,
        expected_avoidable_cost=expected_avoidable_cost,
        counting_labour_cost=counting_labour_cost,
        aisle_setup_cost=aisle_setup_cost,
        false_positive_cost=false_positive_cost,
        net_value_before_setup=net_value_before_setup,
        net_value=net_value
    )

# ------------------------------------------------------------
# 6. Structured combined economic output
# ------------------------------------------------------------

@dataclass(frozen=True)
class CombinedEconomicResult:
    """
    Unified economic value across mutually exclusive
    inventory discrepancy classes.
    """

    positive_discrepancy_probability: float
    negative_discrepancy_probability: float
    nonactionable_probability: float

    positive_expected_benefit: float
    negative_expected_benefit: float
    total_expected_benefit: float

    counting_labour_cost: float
    aisle_setup_cost: float
    false_positive_cost: float

    net_value_before_setup: float
    net_value: float

    def to_dict(self):
        """Convert the result into a reporting dictionary."""
        return asdict(self)


# ------------------------------------------------------------
# 7. Combined economic objective
# ------------------------------------------------------------

def combined_economic_value(
    positive_probability,
    negative_probability,
    nonactionable_probability,
    positive_inputs,
    negative_inputs,
    hourly_labour_cost,
    count_minutes,
    setup_minutes=0.0,
    false_positive_penalty=0.0
):
    """
    Calculate the total expected economic value of
    physically counting a SKU.

    Positive and negative discrepancy benefits are
    probability-weighted independently.

    Operational costs are deducted exactly once.

    Parameters
    ----------
    positive_inputs : dict
        Conditional economic exposure parameters for
        positive discrepancies.

    negative_inputs : dict
        Conditional economic exposure parameters for
        negative discrepancies.

    Returns
    -------
    CombinedEconomicResult
        Transparent decomposition of expected benefits
        and operational costs.
    """

    # Validate all three class probabilities.
    probabilities = {
        "positive_probability": positive_probability,
        "negative_probability": negative_probability,
        "nonactionable_probability":
            nonactionable_probability
    }

    for name, value in probabilities.items():
        validate_probability(name, value)

    # The three classes must be mutually exclusive
    # and collectively exhaustive.
    probability_sum = (
        positive_probability
        + negative_probability
        + nonactionable_probability
    )

    if not math.isclose(
        probability_sum,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-9
    ):
        raise ValueError(
            "Class probabilities must sum to one."
        )

    # Validate operational costs.
    quantities = {
        "hourly_labour_cost": hourly_labour_cost,
        "count_minutes": count_minutes,
        "setup_minutes": setup_minutes,
        "false_positive_penalty": false_positive_penalty
    }

    for name, value in quantities.items():
        validate_nonnegative(name, value)

    # Prevent scenario dictionaries from overriding
    # centrally controlled probabilities and costs.
    reserved_keys = {
        "discrepancy_probability",
        "nonactionable_probability",
        "hourly_labour_cost",
        "count_minutes",
        "setup_minutes",
        "false_positive_penalty"
    }

    for name, inputs in [
        ("positive_inputs", positive_inputs),
        ("negative_inputs", negative_inputs)
    ]:

        conflicting_keys = reserved_keys.intersection(inputs)

        if conflicting_keys:
            raise ValueError(
                f"{name} contains reserved parameters: "
                f"{conflicting_keys}"
            )

    # Calculate the positive discrepancy benefit.
    # Operational costs are set to zero here because
    # they will be deducted at the combined level.
    positive_result = positive_discrepancy_value(
        **positive_inputs,
        discrepancy_probability=positive_probability,
        nonactionable_probability=nonactionable_probability,
        hourly_labour_cost=0.0,
        count_minutes=0.0,
        setup_minutes=0.0,
        false_positive_penalty=0.0
    )

    # Calculate the negative discrepancy benefit.
    negative_result = negative_discrepancy_value(
        **negative_inputs,
        discrepancy_probability=negative_probability,
        nonactionable_probability=nonactionable_probability,
        hourly_labour_cost=0.0,
        count_minutes=0.0,
        setup_minutes=0.0,
        false_positive_penalty=0.0
    )

    # Combine probability-weighted economic benefits.
    positive_benefit = positive_result.recovered_margin

    negative_benefit = (
        negative_result.expected_avoidable_cost
    )

    total_benefit = (
        positive_benefit + negative_benefit
    )

    # Deduct counting labour exactly once.
    counting_cost = (
        hourly_labour_cost * count_minutes / 60
    )

    # Deduct incremental aisle setup exactly once.
    setup_cost = (
        hourly_labour_cost * setup_minutes / 60
    )

    # Apply the additional non-actionable count penalty.
    false_positive_cost = (
        nonactionable_probability
        * false_positive_penalty
    )

    # Value available to the workforce optimizer.
    net_before_setup = (
        total_benefit
        - counting_cost
        - false_positive_cost
    )

    # Standalone economic value.
    net_value = (
        net_before_setup - setup_cost
    )

    return CombinedEconomicResult(
        positive_discrepancy_probability=
            positive_probability,

        negative_discrepancy_probability=
            negative_probability,

        nonactionable_probability=
            nonactionable_probability,

        positive_expected_benefit=
            positive_benefit,

        negative_expected_benefit=
            negative_benefit,

        total_expected_benefit=
            total_benefit,

        counting_labour_cost=counting_cost,

        aisle_setup_cost=setup_cost,

        false_positive_cost=false_positive_cost,

        net_value_before_setup=net_before_setup,

        net_value=net_value
    )

# ------------------------------------------------------------
# 8. Positive discrepancy break-even probability
# ------------------------------------------------------------

def positive_break_even_probability(
    exposure_probability,
    recovery_effectiveness,
    daily_lost_units,
    recoverable_days,
    unit_margin,
    substitution_probability,
    substitute_margin_retention,
    hourly_labour_cost,
    count_minutes,
    setup_minutes=0.0,
    false_positive_penalty=0.0
):
    """
    Calculate the minimum positive discrepancy
    probability required to break even.

    Assumption:
        All remaining probability corresponds to
        non-actionable inventory discrepancies.

    Returns
    -------
    float
        Break-even probability.

        A value greater than 1 indicates that
        break-even is economically unattainable.

        Infinity indicates no possible recovery
        when operational costs remain positive.
    """

    # Reuse the existing validated economic engine
    # instead of duplicating the benefit calculation.
    certain_result = positive_discrepancy_value(
        discrepancy_probability=1.0,
        nonactionable_probability=0.0,
        exposure_probability=exposure_probability,
        recovery_effectiveness=recovery_effectiveness,
        daily_lost_units=daily_lost_units,
        recoverable_days=recoverable_days,
        unit_margin=unit_margin,
        substitution_probability=substitution_probability,
        substitute_margin_retention=substitute_margin_retention,
        hourly_labour_cost=hourly_labour_cost,
        count_minutes=count_minutes,
        setup_minutes=setup_minutes,
        false_positive_penalty=false_positive_penalty
    )

    # Expected recovery when discrepancy is certain.
    maximum_benefit = certain_result.recovered_margin

    # Total deterministic operational cost.
    operational_cost = (
        certain_result.counting_labour_cost
        + certain_result.aisle_setup_cost
    )

    # Numerator of the analytical equation.
    numerator = (
        operational_cost + false_positive_penalty
    )

    # Denominator of the analytical equation.
    denominator = (
        maximum_benefit + false_positive_penalty
    )

    # Handle zero-benefit and zero-cost edge cases.
    if denominator == 0:

        if numerator == 0:
            return 0.0

        return math.inf

    # Do not clip the result to one.
    # Values above one indicate infeasible break-even.
    return numerator / denominator

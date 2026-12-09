"""
Module 00: Automated tests for the economic value engine.

Test categories:
1. Analytical correctness
2. Input validation
3. Boundary conditions
4. Mathematical properties
5. Shared aisle setup accounting
6. Combined probability consistency
7. Economic break-even thresholds
"""

import math

import pytest

from src.economic_value import (
    positive_discrepancy_value,
    negative_discrepancy_value,
    combined_economic_value,
    positive_break_even_probability
)


# ============================================================
# 1. REUSABLE TEST FIXTURES
# ============================================================

@pytest.fixture
def positive_inputs():
    """
    Return a fresh positive-discrepancy scenario
    for each test.

    Fixed values are intentional: these tests should
    remain valid even if the runtime config changes.
    """

    return {
        "discrepancy_probability": 0.80,
        "exposure_probability": 0.50,
        "recovery_effectiveness": 0.70,
        "daily_lost_units": 1.50,
        "recoverable_days": 7,
        "unit_margin": 2.00,
        "substitution_probability": 0.45,
        "substitute_margin_retention": 0.80,
        "hourly_labour_cost": 18.00,
        "count_minutes": 2,
        "setup_minutes": 4,
        "false_positive_penalty": 0.10
    }


@pytest.fixture
def negative_inputs():
    """
    Return the validated negative-discrepancy
    analytical scenario.
    """

    return {
        "discrepancy_probability": 0.80,
        "exposure_probability": 0.40,
        "recovery_effectiveness": 0.70,
        "excess_units": 5,
        "unit_price": 8.00,
        "acquisition_cost_fraction": 0.75,
        "annual_holding_rate": 0.20,
        "exposure_days": 30,
        "spoilage_probability": 0.05,
        "markdown_probability": 0.10,
        "markdown_loss_fraction": 0.20,
        "hourly_labour_cost": 18.00,
        "count_minutes": 2,
        "setup_minutes": 4,
        "false_positive_penalty": 0.10
    }


@pytest.fixture
def combined_inputs(
    positive_inputs,
    negative_inputs
):
    """
    Construct the combined multiclass scenario.

    Operational costs are removed from the two
    branches because they must be charged only once.
    """

    excluded_keys = {
        "discrepancy_probability",
        "hourly_labour_cost",
        "count_minutes",
        "setup_minutes",
        "false_positive_penalty"
    }

    return {
        "positive_probability": 0.60,
        "negative_probability": 0.25,
        "nonactionable_probability": 0.15,

        "positive_inputs": {
            key: value
            for key, value in positive_inputs.items()
            if key not in excluded_keys
        },

        "negative_inputs": {
            key: value
            for key, value in negative_inputs.items()
            if key not in excluded_keys
        },

        "hourly_labour_cost": 18.00,
        "count_minutes": 2,
        "setup_minutes": 4,
        "false_positive_penalty": 0.10
    }


# ============================================================
# 2. POSITIVE DISCREPANCY: ANALYTICAL CORRECTNESS
# ============================================================

def test_positive_gross_recovery(positive_inputs):

    result = positive_discrepancy_value(
        **positive_inputs
    )

    assert result.gross_recovery == pytest.approx(
        5.88
    )


def test_positive_substitution(positive_inputs):

    result = positive_discrepancy_value(
        **positive_inputs
    )

    assert result.substitution_adjustment == (
        pytest.approx(2.1168)
    )


def test_positive_recovered_margin(positive_inputs):

    result = positive_discrepancy_value(
        **positive_inputs
    )

    assert result.recovered_margin == (
        pytest.approx(3.7632)
    )


def test_positive_operational_costs(positive_inputs):

    result = positive_discrepancy_value(
        **positive_inputs
    )

    assert result.counting_labour_cost == (
        pytest.approx(0.60)
    )

    assert result.aisle_setup_cost == (
        pytest.approx(1.20)
    )

    assert result.false_positive_cost == (
        pytest.approx(0.02)
    )


def test_positive_net_value(positive_inputs):

    result = positive_discrepancy_value(
        **positive_inputs
    )

    assert result.net_value == pytest.approx(
        1.9432
    )


def test_positive_economic_conservation(
    positive_inputs
):
    """
    Verify that every economic component is
    accounted for exactly once.
    """

    result = positive_discrepancy_value(
        **positive_inputs
    )

    reconstructed_value = (
        result.gross_recovery
        - result.substitution_adjustment
        - result.counting_labour_cost
        - result.aisle_setup_cost
        - result.false_positive_cost
    )

    assert result.net_value == pytest.approx(
        reconstructed_value
    )


# ============================================================
# 3. POSITIVE DISCREPANCY: BOUNDARY CONDITIONS
# ============================================================

@pytest.mark.parametrize(
    "parameter",
    [
        "discrepancy_probability",
        "exposure_probability",
        "recovery_effectiveness",
        "daily_lost_units",
        "recoverable_days",
        "unit_margin"
    ]
)
def test_zero_benefit_conditions(
    positive_inputs,
    parameter
):
    """
    Setting any multiplicative benefit component
    to zero must eliminate gross recovery.
    """

    positive_inputs[parameter] = 0

    result = positive_discrepancy_value(
        **positive_inputs
    )

    assert result.gross_recovery == pytest.approx(0)

    assert result.net_value <= 0


def test_no_substitution(positive_inputs):

    positive_inputs["substitution_probability"] = 0

    result = positive_discrepancy_value(
        **positive_inputs
    )

    assert result.substitution_adjustment == 0

    assert result.recovered_margin == pytest.approx(
        result.gross_recovery
    )


def test_complete_margin_retention(positive_inputs):
    """
    If every customer substitutes and the retailer
    retains the full margin, incremental recovery
    from restoring the original product is zero.
    """

    positive_inputs["substitution_probability"] = 1

    positive_inputs["substitute_margin_retention"] = 1

    result = positive_discrepancy_value(
        **positive_inputs
    )

    assert result.recovered_margin == pytest.approx(0)


def test_shared_aisle_setup(positive_inputs):

    standalone = positive_discrepancy_value(
        **positive_inputs
    )

    positive_inputs["setup_minutes"] = 0

    shared = positive_discrepancy_value(
        **positive_inputs
    )

    assert shared.net_value == pytest.approx(
        standalone.net_value + 1.20
    )


# ============================================================
# 4. POSITIVE DISCREPANCY: INPUT VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "parameter",
    [
        "discrepancy_probability",
        "exposure_probability",
        "recovery_effectiveness",
        "substitution_probability",
        "substitute_margin_retention"
    ]
)
@pytest.mark.parametrize(
    "invalid_value",
    [-0.1, 1.1, float("nan"), float("inf")]
)
def test_invalid_positive_probabilities(
    positive_inputs,
    parameter,
    invalid_value
):
    """
    Probability inputs must be finite and
    restricted to the interval [0, 1].
    """

    positive_inputs[parameter] = invalid_value

    with pytest.raises(ValueError):

        positive_discrepancy_value(
            **positive_inputs
        )


@pytest.mark.parametrize(
    "parameter",
    [
        "daily_lost_units",
        "recoverable_days",
        "unit_margin",
        "hourly_labour_cost",
        "count_minutes",
        "setup_minutes",
        "false_positive_penalty"
    ]
)
def test_negative_operational_inputs(
    positive_inputs,
    parameter
):

    positive_inputs[parameter] = -1

    with pytest.raises(ValueError):

        positive_discrepancy_value(
            **positive_inputs
        )


def test_invalid_nonactionable_probability(
    positive_inputs
):
    """
    Positive and nonactionable probabilities
    cannot jointly exceed one.
    """

    positive_inputs["nonactionable_probability"] = 0.50

    with pytest.raises(ValueError):

        positive_discrepancy_value(
            **positive_inputs
        )


# ============================================================
# 5. ECONOMIC MONOTONICITY
# ============================================================

@pytest.mark.parametrize(
    "parameter,new_value",
    [
        ("discrepancy_probability", 0.90),
        ("exposure_probability", 0.70),
        ("recovery_effectiveness", 0.90),
        ("daily_lost_units", 2.00),
        ("unit_margin", 3.00)
    ]
)
def test_increasing_benefit_parameters(
    positive_inputs,
    parameter,
    new_value
):

    baseline = positive_discrepancy_value(
        **positive_inputs
    ).net_value

    positive_inputs[parameter] = new_value

    revised = positive_discrepancy_value(
        **positive_inputs
    ).net_value

    assert revised > baseline


@pytest.mark.parametrize(
    "parameter,new_value",
    [
        ("substitution_probability", 0.60),
        ("hourly_labour_cost", 30.00),
        ("count_minutes", 3),
        ("setup_minutes", 6),
        ("false_positive_penalty", 0.50)
    ]
)
def test_increasing_cost_parameters(
    positive_inputs,
    parameter,
    new_value
):

    baseline = positive_discrepancy_value(
        **positive_inputs
    ).net_value

    positive_inputs[parameter] = new_value

    revised = positive_discrepancy_value(
        **positive_inputs
    ).net_value

    assert revised < baseline


# ============================================================
# 6. NEGATIVE DISCREPANCY TESTS
# ============================================================

def test_negative_holding_cost(negative_inputs):

    result = negative_discrepancy_value(
        **negative_inputs
    )

    assert result.holding_cost == pytest.approx(
        0.4931506849315068
    )


def test_negative_spoilage_cost(negative_inputs):

    result = negative_discrepancy_value(
        **negative_inputs
    )

    assert result.spoilage_cost == pytest.approx(1.50)


def test_negative_markdown_cost(negative_inputs):

    result = negative_discrepancy_value(
        **negative_inputs
    )

    assert result.markdown_cost == pytest.approx(0.80)


def test_negative_expected_benefit(negative_inputs):

    result = negative_discrepancy_value(
        **negative_inputs
    )

    assert result.expected_avoidable_cost == (
        pytest.approx(0.6256657534246575)
    )


def test_negative_net_value(negative_inputs):

    result = negative_discrepancy_value(
        **negative_inputs
    )

    assert result.net_value == pytest.approx(
        -1.1943342465753425
    )


def test_negative_zero_excess_inventory(
    negative_inputs
):

    negative_inputs["excess_units"] = 0

    result = negative_discrepancy_value(
        **negative_inputs
    )

    assert result.expected_avoidable_cost == 0

    assert result.net_value < 0


def test_negative_invalid_joint_probabilities(
    negative_inputs
):
    """
    Spoilage and markdown are mutually exclusive
    outcomes under our current economic model.
    """

    negative_inputs["spoilage_probability"] = 0.70

    negative_inputs["markdown_probability"] = 0.50

    with pytest.raises(ValueError):

        negative_discrepancy_value(
            **negative_inputs
        )


def test_negative_shared_setup(negative_inputs):

    standalone = negative_discrepancy_value(
        **negative_inputs
    )

    negative_inputs["setup_minutes"] = 0

    shared = negative_discrepancy_value(
        **negative_inputs
    )

    assert shared.net_value == pytest.approx(
        standalone.net_value + 1.20
    )


# ============================================================
# 7. COMBINED ECONOMIC ENGINE
# ============================================================

def test_combined_positive_benefit(combined_inputs):

    result = combined_economic_value(
        **combined_inputs
    )

    assert result.positive_expected_benefit == (
        pytest.approx(2.8224)
    )


def test_combined_negative_benefit(combined_inputs):

    result = combined_economic_value(
        **combined_inputs
    )

    assert result.negative_expected_benefit == (
        pytest.approx(0.1955205479452055)
    )


def test_combined_net_value(combined_inputs):

    result = combined_economic_value(
        **combined_inputs
    )

    assert result.net_value == pytest.approx(
        1.2029205479452055
    )


def test_combined_shared_setup(combined_inputs):

    standalone = combined_economic_value(
        **combined_inputs
    )

    combined_inputs["setup_minutes"] = 0

    shared = combined_economic_value(
        **combined_inputs
    )

    assert shared.net_value == pytest.approx(
        standalone.net_value + 1.20
    )


@pytest.mark.parametrize(
    "p_positive,p_negative,p_nonmaterial,expected",
    [
        (1.0, 0.0, 0.0, 2.904),
        (0.0, 1.0, 0.0, -1.017917808219178),
        (0.0, 0.0, 1.0, -1.90)
    ]
)
def test_combined_probability_vertices(
    combined_inputs,
    p_positive,
    p_negative,
    p_nonmaterial,
    expected
):
    """
    Validate the three vertices of the
    probability simplex.
    """

    combined_inputs.update({
        "positive_probability": p_positive,
        "negative_probability": p_negative,
        "nonactionable_probability": p_nonmaterial
    })

    result = combined_economic_value(
        **combined_inputs
    )

    assert result.net_value == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "p_positive,p_negative,p_nonmaterial",
    [
        (0.80, 0.40, 0.10),
        (0.20, 0.20, 0.20),
        (-0.10, 0.60, 0.50),
        (1.10, 0.00, 0.00),
        (float("nan"), 0.50, 0.50)
    ]
)
def test_invalid_combined_probabilities(
    combined_inputs,
    p_positive,
    p_negative,
    p_nonmaterial
):

    combined_inputs.update({
        "positive_probability": p_positive,
        "negative_probability": p_negative,
        "nonactionable_probability": p_nonmaterial
    })

    with pytest.raises(ValueError):

        combined_economic_value(
            **combined_inputs
        )


def test_combined_cost_double_counting(
    combined_inputs
):
    """
    Branch-level operational costs must be rejected
    to prevent duplicate labour accounting.
    """

    combined_inputs["positive_inputs"][
        "count_minutes"
    ] = 2

    with pytest.raises(ValueError):

        combined_economic_value(
            **combined_inputs
        )


# ============================================================
# 8. BREAK-EVEN PROBABILITY TESTS
# ============================================================

def test_break_even_baseline(positive_inputs):

    positive_inputs.pop(
        "discrepancy_probability"
    )

    threshold = positive_break_even_probability(
        **positive_inputs
    )

    assert threshold == pytest.approx(
        1.90 / 4.804
    )


def test_break_even_zero_net_value(positive_inputs):

    positive_inputs.pop(
        "discrepancy_probability"
    )

    threshold = positive_break_even_probability(
        **positive_inputs
    )

    result = positive_discrepancy_value(
        **positive_inputs,
        discrepancy_probability=threshold
    )

    assert result.net_value == pytest.approx(
        0,
        abs=1e-9
    )


def test_break_even_shared_setup(positive_inputs):

    positive_inputs.pop(
        "discrepancy_probability"
    )

    standalone = positive_break_even_probability(
        **positive_inputs
    )

    positive_inputs["setup_minutes"] = 0

    shared = positive_break_even_probability(
        **positive_inputs
    )

    assert shared < standalone


def test_break_even_no_recovery(positive_inputs):

    positive_inputs.pop(
        "discrepancy_probability"
    )

    positive_inputs["recovery_effectiveness"] = 0

    threshold = positive_break_even_probability(
        **positive_inputs
    )

    # A threshold above one means no feasible
    # discrepancy probability can justify counting.
    assert threshold > 1


def test_break_even_zero_cost_and_benefit(
    positive_inputs
):

    positive_inputs.pop(
        "discrepancy_probability"
    )

    positive_inputs.update({
        "recovery_effectiveness": 0,
        "hourly_labour_cost": 0,
        "false_positive_penalty": 0
    })

    threshold = positive_break_even_probability(
        **positive_inputs
    )

    assert threshold == 0


def test_break_even_impossible_recovery(
    positive_inputs
):

    positive_inputs.pop(
        "discrepancy_probability"
    )

    positive_inputs.update({
        "recovery_effectiveness": 0,
        "false_positive_penalty": 0
    })

    threshold = positive_break_even_probability(
        **positive_inputs
    )
    assert math.isinf(threshold)


# ============================================================
# 9. ADDITIONAL COVERAGE TESTS
# ============================================================

def test_positive_result_to_dict(positive_inputs):
    """Verify positive economic results support reporting."""

    result = positive_discrepancy_value(**positive_inputs)
    report = result.to_dict()

    assert isinstance(report, dict)
    assert len(report) == 8
    assert report["net_value"] == pytest.approx(1.9432)


def test_negative_result_to_dict(negative_inputs):
    """Verify negative economic results support reporting."""

    result = negative_discrepancy_value(**negative_inputs)
    report = result.to_dict()

    assert isinstance(report, dict)
    assert len(report) == 10
    assert report["net_value"] == pytest.approx(
        -1.1943342465753425
    )


def test_negative_invalid_class_probabilities(negative_inputs):
    """Reject incompatible negative and nonactionable classes."""

    # Discrepancy probability is already 0.80.
    # Adding 0.50 produces an invalid total of 1.30.
    negative_inputs["nonactionable_probability"] = 0.50

    with pytest.raises(
        ValueError,
        match="Incompatible class probabilities"
    ):
        negative_discrepancy_value(**negative_inputs)


def test_combined_result_to_dict(combined_inputs):
    """Verify combined results support downstream reporting."""

    result = combined_economic_value(**combined_inputs)
    report = result.to_dict()

    assert isinstance(report, dict)
    assert len(report) == 11
    assert report["net_value"] == pytest.approx(
        1.2029205479452055
    )
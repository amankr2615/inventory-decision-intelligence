"""
Unit tests for the synthetic inventory simulator.

Small synthetic inputs allow rapid testing without
requiring the full M5 dataset.
"""

import numpy as np
import pandas as pd

from src.inventory_sim import simulate_inventory


def make_test_inputs():

    n, t = 4, 20

    master = pd.DataFrame({
        "sku_id": [f"SKU_{i:04d}" for i in range(n)],
        "category": ["Fresh Produce"] * n,
        "mean_daily_sales": [2.0] * n,
        "abc_class": ["A", "B", "C", "C"]
    })

    panel = pd.DataFrame({
        "sku_id": np.tile(master["sku_id"], t),
        "day_index": np.repeat(np.arange(t), n),
        "source_sales": np.full(n * t, 2),
        "sell_price": np.full(n * t, 5.0),
        "item_offered": True,
        "store_zero_sales_day": False
    })

    rates = pd.DataFrame({
        "pos_rate": [0.05],
        "theft_rate": [0.05],
        "receiving_rate": [0.05],
        "damage_rate": [0.05],
        "misplacement_rate": [0.05],
        "returns_rate": [0.05],
        "transfer_rate": [0.05],
        "vendor_rate": [0.05]
    }, index=["Fresh Produce"])

    settings = {
        "seed": 42,
        "n_days": t,
        "unit_threshold": 3,
        "value_threshold": 10,
        "replenishment_lead_time": 2,
        "reorder_cover_days": 4,
        "order_up_to_days": 10,
        "theft_burst_min": 3,
        "theft_burst_max": 8,
        "hba_shift_day": 10,
        "receiving_shift_day": 15,
        "hba_theft_multiplier": 2.5,
        "receiving_error_multiplier": 2.0,
        "misplacement_recovery_probability": 0.15,
        "abc_count_rates": {
            "A": 0.20,
            "B": 0.10,
            "C": 0.05
        }
    }

    return panel, master, rates, settings


def run_simulation(**kwargs):

    panel, master, rates, settings = make_test_inputs()

    return simulate_inventory(
        panel,
        master,
        rates,
        settings,
        **kwargs
    )


def test_panel_dimensions():

    result = run_simulation()

    assert len(result) == 80


def test_reproducibility():

    a = run_simulation(seed=42)
    b = run_simulation(seed=42)

    pd.testing.assert_frame_equal(a, b)


def test_nonnegative_physical_inventory():

    result = run_simulation()

    assert result["closing_physical"].ge(0).all()


def test_gap_definition():

    result = run_simulation()

    assert (
        result["pre_count_book"]
        - result["pre_count_physical"]
    ).eq(result["pre_count_gap"]).all()


def test_count_correction():

    result = run_simulation()

    counted = result["count_performed"]

    assert result.loc[counted, "closing_gap"].eq(0).all()


def test_selective_observation():

    result = run_simulation()

    assert result.loc[
        ~result["count_performed"],
        "observed_gap"
    ].isna().all()


def test_no_error_baseline():

    result = run_simulation(
        enabled_mechanisms=set()
    )

    assert result["pre_count_gap"].eq(0).all()


def test_physical_conservation():

    r = run_simulation()

    expected = (
        r["opening_physical"]
        + r["receipt_physical"]
        - r["theft_units"]
        - r["damage_units"]
        + r["return_units"]
        + r["vendor_units"]
        - r["fulfilled_sales"]
    )

    assert expected.eq(r["closing_physical"]).all()


def test_book_conservation():

    r = run_simulation()

    expected = (
        r["opening_book"]
        + r["receipt_book"]
        + r["transfer_error"]
        - r["pos_sales"]
        + r["count_adjustment"]
    )

    assert expected.eq(r["closing_book"]).all()


def test_misplaced_inventory():

    r = run_simulation()

    assert (
        r["closing_misplaced"]
        <= r["closing_physical"]
    ).all()
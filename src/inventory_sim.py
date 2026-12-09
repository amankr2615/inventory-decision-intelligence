"""
Synthetic retail inventory simulator.

Historical M5 sales are used as a demand proxy.
Inventory states and discrepancy events are synthetic.

Sign convention:
    gap = book inventory - physical inventory

Positive gap:
    The system overstates physical inventory.

Negative gap:
    The system understates physical inventory.
"""

import numpy as np
import pandas as pd


def simulate_inventory(
    source_panel,
    sku_master,
    rate_table,
    settings,
    error_scale=1.0,
    seed=None,
    enabled_mechanisms=None
):
    """
    Simulate daily inventory using vectorized SKU operations.

    The simulation proceeds sequentially over time to preserve
    inventory conservation and replenishment dependencies.
    """

    seed = settings["seed"] if seed is None else seed

    n = len(sku_master)
    t = settings["n_days"]

    master = sku_master.sort_values(
        "sku_id"
    ).reset_index(drop=True)

    panel = source_panel.sort_values(
        ["day_index", "sku_id"]
    ).reset_index(drop=True)

    assert len(panel) == n * t

    # Convert daily inputs to time-by-SKU arrays.
    demand = panel["source_sales"].to_numpy(
        dtype=np.int32
    ).reshape(t, n)

    prices = panel["sell_price"].to_numpy(
        dtype=np.float32
    ).reshape(t, n)

    offered = panel["item_offered"].to_numpy(
        dtype=bool
    ).reshape(t, n)

    closed = panel["store_zero_sales_day"].to_numpy(
        dtype=bool
    ).reshape(t, n)

    categories = master["category"].to_numpy()

    rates = rate_table.loc[categories]

    mechanisms = [
        "pos",
        "theft",
        "receiving",
        "damage",
        "misplacement",
        "returns",
        "transfer",
        "vendor"
    ]

    if enabled_mechanisms is None:
        enabled_mechanisms = set(mechanisms)

    # Independent random streams support matched-seed ablations.
    streams = np.random.SeedSequence(seed).spawn(10)

    event_rng = {
        name: np.random.default_rng(streams[i])
        for i, name in enumerate(mechanisms)
    }

    count_rng = np.random.default_rng(streams[8])
    weather_rng = np.random.default_rng(streams[9])

    # Initial stock is based on the initial historical profile.
    # The initial profiling window is treated as burn-in.
    average_sales = np.maximum(
        master["mean_daily_sales"].to_numpy(),
        0.1
    )

    initial_stock = np.maximum(
        np.ceil(
            average_sales * settings["order_up_to_days"]
        ).astype(np.int32),
        3
    )

    physical = initial_stock.copy()
    book = initial_stock.copy()
    misplaced = np.zeros(n, dtype=np.int32)

    last_count_day = np.full(
        n,
        -1,
        dtype=np.int32
    )

    # Store outstanding replenishment orders.
    lead = settings["replenishment_lead_time"]

    assert lead >= 1

    pipeline = np.zeros(
        (t + lead + 1, n),
        dtype=np.int32
    )

    # Track theft bursts across multiple days.
    theft_remaining = np.zeros(
        n,
        dtype=np.int16
    )

    # Historical count selection probabilities depend on ABC.
    count_probability = (
        master["abc_class"]
        .map(settings["abc_count_rates"])
        .to_numpy(dtype=float)
    )

    # Allocate output arrays once for memory efficiency.
    integer_fields = [
        "opening_book",
        "opening_physical",
        "opening_misplaced",
        "receipt_book",
        "receipt_physical",
        "order_units",
        "demand_proxy",
        "fulfilled_sales",
        "pos_sales",
        "lost_sales",
        "pos_error",
        "theft_units",
        "receiving_error",
        "damage_units",
        "misplacement_units",
        "misplacement_recovered",
        "return_units",
        "transfer_error",
        "vendor_units",
        "pre_count_book",
        "pre_count_physical",
        "pre_count_gap",
        "closing_book",
        "closing_physical",
        "closing_misplaced",
        "accessible_inventory",
        "closing_gap",
        "count_adjustment",
        "days_since_count",
        "latent_demand_proxy"
    ]

    records = {
        field: np.zeros((t, n), dtype=np.int32)
        for field in integer_fields
    }

    boolean_fields = [
        "count_performed",
        "material_gap",
        "unknown_oos",
        "negative_on_hand",
        "forced_zero_out",
        "theft_regime",
        "receiving_regime"
    ]

    records.update({
        field: np.zeros((t, n), dtype=bool)
        for field in boolean_fields
    })

    observed_count = np.full(
        (t, n),
        np.nan,
        dtype=np.float32
    )

    observed_gap = observed_count.copy()

    count_propensity = np.zeros(
        (t, n),
        dtype=np.float32
    )

    weather = np.zeros(t, dtype=np.float32)

    # Helper: category-specific event occurrence.
    def event(name, probability):

        # Draw even when disabled to preserve matched streams.
        u = event_rng[name].random(n)

        probability = np.clip(
            probability * error_scale,
            0,
            0.95
        )

        return (
            (u < probability)
            & (name in enabled_mechanisms)
        )

    # ========================================================
    # Sequential daily inventory simulation
    # ========================================================

    for day in range(t):

        records["opening_book"][day] = book
        records["opening_physical"][day] = physical
        records["opening_misplaced"][day] = misplaced

        # Synthetic weather variation, not historical weather.
        weather[day] = (
            20
            + 8 * np.sin(2 * np.pi * day / 365)
            + weather_rng.normal(0, 3)
        )

        active = offered[day] & (~closed[day])

        # ----------------------------------------------------
        # 1. Replenishment and receiving discrepancies
        # ----------------------------------------------------

        receipt_book = pipeline[day].copy()

        receiving_multiplier = (
            settings["receiving_error_multiplier"]
            if day >= settings["receiving_shift_day"]
            else 1.0
        )

        receiving_event = event(
            "receiving",
            rates["receiving_rate"].to_numpy()
            * receiving_multiplier
        ) & (receipt_book > 0)

        receiving_sign = event_rng[
            "receiving"
        ].choice([-1, 1], size=n)

        # Case-versus-each errors affect multiple units.
        receiving_size = event_rng[
            "receiving"
        ].choice([1, 2, 6, 12], size=n)

        receipt_physical = np.maximum(
            receipt_book
            + receiving_event
            * receiving_sign
            * receiving_size,
            0
        ).astype(np.int32)

        receiving_error = receipt_book - receipt_physical

        book += receipt_book
        physical += receipt_physical

        # ----------------------------------------------------
        # 2. Theft and shrinkage bursts
        # ----------------------------------------------------

        hba_shift = (
            (categories == "Health & Beauty")
            & (day >= settings["hba_shift_day"])
        )

        theft_multiplier = np.where(
            hba_shift,
            settings["hba_theft_multiplier"],
            1.0
        )

        theft_start = event(
            "theft",
            rates["theft_rate"].to_numpy()
            * theft_multiplier
        ) & active

        burst_length = event_rng["theft"].integers(
            settings["theft_burst_min"],
            settings["theft_burst_max"] + 1,
            size=n
        )

        theft_remaining = np.where(
            theft_start,
            burst_length,
            theft_remaining
        )

        theft_size = event_rng["theft"].integers(
            1, 4, size=n
        )

        theft = np.minimum(
            physical,
            theft_size
            * (theft_remaining > 0)
            * active
        ).astype(np.int32)

        physical -= theft

        theft_remaining = np.maximum(
            theft_remaining - 1,
            0
        )

        # ----------------------------------------------------
        # 3. Damage and spoilage
        # ----------------------------------------------------

        heat_multiplier = np.where(
            np.isin(
                categories,
                ["Fresh Produce", "Dairy & Eggs",
                 "Meat & Seafood", "Bakery"]
            ),
            1 + max(float(weather[day]) - 20, 0) / 20,
            1.0
        )

        damage_event = event(
            "damage",
            rates["damage_rate"].to_numpy()
            * heat_multiplier
        )

        damage_size = event_rng["damage"].integers(
            1, 4, size=n
        )

        damage = np.minimum(
            physical,
            damage_event * damage_size
        ).astype(np.int32)

        physical -= damage

        # Physical removals cannot leave more misplaced
        # inventory than the total remaining physical stock.
        misplaced = np.minimum(misplaced, physical)

        # ----------------------------------------------------
        # 4. Misplaced inventory and recovery
        # ----------------------------------------------------

        recovery_event = (
            event_rng["misplacement"].random(n)
            < settings["misplacement_recovery_probability"]
        )

        recovered = (
            misplaced * recovery_event
        ).astype(np.int32)

        misplaced -= recovered

        misplaced_event = event(
            "misplacement",
            rates["misplacement_rate"].to_numpy()
        ) & active

        misplaced_size = event_rng[
            "misplacement"
        ].integers(1, 4, size=n)

        newly_misplaced = np.minimum(
            physical - misplaced,
            misplaced_event * misplaced_size
        ).astype(np.int32)

        misplaced += newly_misplaced

        # ----------------------------------------------------
        # 5. Unrecorded customer returns
        # ----------------------------------------------------

        returns_event = event(
            "returns",
            rates["returns_rate"].to_numpy()
        ) & active

        return_units = (
            returns_event
            * event_rng["returns"].integers(1, 3, size=n)
        ).astype(np.int32)

        physical += return_units

        # ----------------------------------------------------
        # 6. Transfer and e-commerce errors
        # ----------------------------------------------------

        transfer_event = event(
            "transfer",
            rates["transfer_rate"].to_numpy()
        ) & active

        transfer_sign = event_rng[
            "transfer"
        ].choice([-1, 1], size=n)

        transfer_size = event_rng[
            "transfer"
        ].integers(1, 5, size=n)

        transfer_delta = (
            transfer_event
            * transfer_sign
            * transfer_size
        ).astype(np.int32)

        # Transfer error is represented as an incorrect
        # system adjustment, without matching physical movement.
        book += transfer_delta

        # ----------------------------------------------------
        # 7. Off-system vendor deliveries
        # ----------------------------------------------------

        vendor_event = event(
            "vendor",
            rates["vendor_rate"].to_numpy()
        ) & active

        vendor_units = (
            vendor_event
            * event_rng["vendor"].integers(1, 7, size=n)
        ).astype(np.int32)

        physical += vendor_units

        # ----------------------------------------------------
        # 8. Demand fulfillment and POS mis-scanning
        # ----------------------------------------------------

        accessible = np.maximum(
            physical - misplaced,
            0
        )

        latent_demand = np.where(
            active,
            demand[day],
            0
        ).astype(np.int32)

        fulfilled = np.minimum(
            latent_demand,
            accessible
        )

        lost_sales = latent_demand - fulfilled

        pos_event = event(
            "pos",
            rates["pos_rate"].to_numpy()
        ) & (fulfilled > 0)

        pos_sign = event_rng["pos"].choice(
            [-1, 1],
            size=n
        )

        pos_error = (
            pos_event * pos_sign
        ).astype(np.int32)

        pos_sales = np.maximum(
            fulfilled + pos_error,
            0
        ).astype(np.int32)

        # Physical stock decreases by actual fulfilled sales.
        physical -= fulfilled

        # System stock decreases by recorded POS sales.
        book -= pos_sales

        # ----------------------------------------------------
        # 9. Pre-count inventory state and target
        # ----------------------------------------------------

        pre_count_book = book.copy()
        pre_count_physical = physical.copy()

        gap = pre_count_book - pre_count_physical

        material = (
            (np.abs(gap) >= settings["unit_threshold"])
            | (
                np.abs(gap) * prices[day]
                >= settings["value_threshold"]
            )
        )

        accessible_before_count = physical - misplaced

        unknown_oos = (
            (book > 0)
            & (accessible_before_count == 0)
            & active
        )

        negative_on_hand = book < 0

        # ----------------------------------------------------
        # 10. Historical biased cycle-count policy
        # ----------------------------------------------------

        # Historical counts are selective rather than uniform.
        # Counts depend on ABC class and observed system flags.
        propensity = np.clip(
            count_probability
            + 0.08 * negative_on_hand
            + 0.03 * (book == 0),
            0,
            0.95
        )

        propensity = np.where(
            active,
            propensity,
            0
        )

        counted = (
            count_rng.random(n) < propensity
        )

        # Store only observed outcomes for counted SKUs.
        observed_count[day, counted] = physical[counted]
        observed_gap[day, counted] = gap[counted]

        count_adjustment = np.where(
            counted,
            physical - book,
            0
        ).astype(np.int32)

        book += count_adjustment

        last_count_day[counted] = day

        # Negative book stock is retained as an observed flag.
        # Forced zero-outs are explicitly disabled in this
        # initial simulator rather than silently clipping book.
        forced_zero_out = np.zeros(n, dtype=bool)

        # ----------------------------------------------------
        # 11. Replenishment decision using book inventory
        # ----------------------------------------------------

        # Use only earlier demand-proxy observations for
        # the replenishment estimate after the burn-in period.
        if day > 0:

            trailing_mean = demand[
                max(0, day - 28):day
            ].mean(axis=0)

        else:
            trailing_mean = average_sales

        trailing_mean = np.maximum(
            trailing_mean,
            0.1
        )

        outstanding = pipeline[
            day + 1:day + lead + 1
        ].sum(axis=0)

        inventory_position = book + outstanding

        reorder_point = np.maximum(
            np.ceil(
                trailing_mean
                * settings["reorder_cover_days"]
            ),
            2
        )

        order_up_to = np.maximum(
            np.ceil(
                trailing_mean
                * settings["order_up_to_days"]
            ),
            4
        )

        order = np.where(
            (inventory_position <= reorder_point)
            & active,
            np.maximum(
                order_up_to - inventory_position,
                0
            ),
            0
        ).astype(np.int32)

        pipeline[day + lead] += order

        # ----------------------------------------------------
        # 12. Save daily state and event records
        # ----------------------------------------------------

        daily_values = {
            "receipt_book": receipt_book,
            "receipt_physical": receipt_physical,
            "order_units": order,
            "demand_proxy": demand[day],
            "latent_demand_proxy": latent_demand,
            "fulfilled_sales": fulfilled,
            "pos_sales": pos_sales,
            "lost_sales": lost_sales,
            "pos_error": pos_sales - fulfilled,
            "theft_units": theft,
            "receiving_error": receiving_error,
            "damage_units": damage,
            "misplacement_units": newly_misplaced,
            "misplacement_recovered": recovered,
            "return_units": return_units,
            "transfer_error": transfer_delta,
            "vendor_units": vendor_units,
            "pre_count_book": pre_count_book,
            "pre_count_physical": pre_count_physical,
            "pre_count_gap": gap,
            "closing_book": book,
            "closing_physical": physical,
            "closing_misplaced": misplaced,
            "accessible_inventory": physical - misplaced,
            "closing_gap": book - physical,
            "count_adjustment": count_adjustment,
            "days_since_count": day - last_count_day,
            "count_performed": counted,
            "material_gap": material,
            "unknown_oos": unknown_oos,
            "negative_on_hand": negative_on_hand,
            "forced_zero_out": forced_zero_out,
            "theft_regime": hba_shift,
            "receiving_regime": np.full(
                n,
                day >= settings["receiving_shift_day"]
            )
        }

        for name, values in daily_values.items():
            records[name][day] = values

        count_propensity[day] = propensity

    # Convert simulation arrays into the final long panel.
    result = panel.copy()

    for name, values in records.items():
        result[name] = values.ravel()

    result["observed_count"] = observed_count.ravel()
    result["observed_gap"] = observed_gap.ravel()

    result["count_propensity"] = (
        count_propensity.ravel()
    )

    result["synthetic_temperature"] = np.repeat(
        weather,
        n
    )

    result["simulation_seed"] = seed

    return result
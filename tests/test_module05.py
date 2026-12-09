"""Synthetic numerical checks for frozen Module 05 valuation and alignment."""
import numpy as np
import pandas as pd
import pytest
from src.module05 import greedy, value
from src.module05_demand import align


@pytest.fixture
def p():
    return dict(recoverable_disruption_duration=7,
                positive_gap_lost_demand_probability=.5,
                negative_gap_excess_order_probability=.4,
                count_recovery_effectiveness=.7,
                contribution_margin_fraction=.25,
                substitution_probability=.45, substitute_margin_recovery=.8,
                excess_units_prevented=5, acquisition_cost_fraction=.75,
                annual_carrying_rate=.2, excess_inventory_exposure=30,
                spoilage_probability=.05, markdown_probability=.1,
                markdown_loss_fraction=.2, hourly_labour_cost=18,
                unnecessary_count_penalty=.1, aisle_setup_duration=4,
                daily_labour_capacity=8)


def candidate(**changes):
    row = dict(p_positive=.6, p_negative=.2, p_nonmaterial=.2,
               expected_positive_units=3., expected_negative_units=1.,
               expected_demand=2., sell_price=10., count_minutes=2.)
    row.update(changes)
    return pd.DataFrame([row])


def test_shared_setup(p):
    frame = pd.DataFrame(dict(aisle_id=['A','A','B'], count_minutes=[2.,2.,2.],
                              expected_net_value=[5.,5.,5.]))
    selected, minutes, aisles = greedy(frame,p,marginal=True)
    assert len(selected)==2 and minutes==8 and aisles==1


def test_economic_identity(p):
    x = value(candidate(),p).iloc[0]
    positive = .6*.5*.7*5*10*.25*(1-.45*.8)
    negative = 1*.4*.7*(7.5*.2*30/365+7.5*.05+10*.1*.2)
    assert x.positive_benefit == pytest.approx(positive)
    assert x.negative_benefit == pytest.approx(negative)
    assert x.expected_net_value == pytest.approx(positive+negative-.6-.02)


def test_zero_material_probability(p):
    x = value(candidate(p_positive=0.,p_negative=0.,p_nonmaterial=1.),p).iloc[0]
    assert np.isfinite(x.expected_net_value)
    assert x.expected_net_value == pytest.approx(-.7)


def test_zero_demand(p):
    assert value(candidate(expected_demand=0.),p).positive_benefit.iloc[0]==0


def test_demand_cap(p):
    x = value(candidate(expected_demand=.1),p).iloc[0]
    assert x.positive_benefit == pytest.approx(.6*.5*.7*.7*10*.25*.64)


def test_negative_cap(p):
    assert value(candidate(expected_negative_units=100.),p).negative_benefit.iloc[0] == pytest.approx(value(candidate(expected_negative_units=1.),p).negative_benefit.iloc[0])


def test_recovery_zero(p):
    x = value(candidate(),dict(p,count_recovery_effectiveness=0.)).iloc[0]
    assert x.expected_net_value == pytest.approx(-.62)


def test_substitution_reduces_value(p):
    assert value(candidate(),dict(p,substitution_probability=0.)).positive_benefit.iloc[0] > value(candidate(),p).positive_benefit.iloc[0]


def test_optional_stops_at_negative_marginal(p):
    frame = pd.DataFrame(dict(aisle_id=['A'],count_minutes=[2.],expected_net_value=[1.]))
    selected, minutes, aisles = greedy(frame,p,marginal=True)
    assert selected.empty and minutes==0 and aisles==0


def test_alignment_no_future_cutoff():
    frame = pd.DataFrame(dict(sku_id=['A','B'],origin_day=[10,10],target_day=[13,13]))
    forecasts = pd.DataFrame(dict(sku_id=['A','A','A','B'],origin=[9,11,12,12],target_day=[13]*4,LightGBM_corrected=[1.,2.,99.,99.]))
    x = align(frame,forecasts).set_index('sku_id')
    assert x.loc['A','expected_demand']==2.
    assert x.loc['A','forecast_cutoff']==10
    assert pd.isna(x.loc['B','expected_demand'])

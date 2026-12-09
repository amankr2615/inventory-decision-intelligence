"""Module 00.18: configuration integrity and economic integration tests."""
import csv
import json
from pathlib import Path

import pytest
from src.config_loader import (
    PROJECT_ROOT, calculate_config_hash, load_config, load_parameters,
    resolve_project_path,
)
from src.economic_value import (
    positive_discrepancy_value, negative_discrepancy_value,
    combined_economic_value, positive_break_even_probability,
)

GROUPS = ('metadata', 'paths', 'parameters', 'sensitivity', 'provenance', 'experiment')

@pytest.fixture
def config():
    # Reload for each test to isolate modifications.
    return load_config()

@pytest.fixture
def rows():
    with (PROJECT_ROOT / 'docs/assumptions_register.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_config(tmp_path, config):
    # Never alter the real project configuration during negative tests.
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config), encoding='utf-8')
    return path


def parse_value(value):
    # Preserve identifiers and booleans while converting numeric CSV values.
    if value == '':
        return None
    if value.upper() in ('TRUE', 'FALSE'):
        return value.upper() == 'TRUE'
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def test_default_configuration(config):
    assert set(GROUPS) <= set(config)
    assert config['metadata']['currency'] == 'USD'
    assert config['metadata']['inventory_data_type'] == 'synthetic'


def test_hash_integrity(config):
    stored = config['metadata'].pop('config_hash')
    assert len(stored) == 64
    assert calculate_config_hash(config) == stored


def test_hash_order_independence():
    assert calculate_config_hash({'a': 1, 'b': 2}) == calculate_config_hash({'b': 2, 'a': 1})


def test_tampered_configuration(config, tmp_path):
    config['parameters']['hourly_labour_cost'] += 1
    with pytest.raises(ValueError, match='integrity check failed'):
        load_config(write_config(tmp_path, config))


def test_missing_hash(config, tmp_path):
    config['metadata'].pop('config_hash')
    with pytest.raises(ValueError, match='hash is missing'):
        load_config(write_config(tmp_path, config))


def test_explicit_hash_bypass(config, tmp_path):
    config['parameters']['hourly_labour_cost'] = 30
    assert load_config(write_config(tmp_path, config), verify_hash=False) == config


@pytest.mark.parametrize('group', GROUPS)
def test_missing_group(config, tmp_path, group):
    del config[group]
    with pytest.raises(ValueError, match='Missing configuration groups'):
        load_config(write_config(tmp_path, config))


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / 'missing.json')


def test_malformed_json(tmp_path):
    path = tmp_path / 'broken.json'
    path.write_text('{broken', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        load_config(path)


def test_relative_path_independent_of_cwd(config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_config('config.json') == config
    assert load_parameters() == config['parameters']


def test_all_configured_paths(config):
    for key, value in config['paths'].items():
        assert resolve_project_path(key) == PROJECT_ROOT / value


def test_unknown_path():
    with pytest.raises(KeyError, match='Unknown configured path'):
        resolve_project_path('unknown_test_path')


def test_register_keys(config, rows):
    names = {r['parameter'] for r in rows}
    assert len(rows) == len(names) == 80
    assert len({r['parameter_id'] for r in rows}) == 80
    for group in ('parameters', 'sensitivity', 'provenance'):
        assert set(config[group]) == names


def test_register_values_and_metadata(config, rows):
    # Compare every baseline, bound and provenance field, not just row counts.
    for r in rows:
        name = r['parameter']
        expected = parse_value(r['baseline'])
        actual = config['parameters'][name]
        assert actual == expected, name
        assert isinstance(actual, bool) == isinstance(expected, bool), name
        assert config['sensitivity'][name] == {
            'lower_bound': parse_value(r['lower_bound']),
            'upper_bound': parse_value(r['upper_bound']),
            'priority': r['sensitivity_priority'], 'unit': r['unit'],
        }, name
        assert config['provenance'][name] == {
            'parameter_id': r['parameter_id'], 'module': r['module'],
            'classification': r['classification'], 'source': r['provenance'],
            'validation_method': r['validation_method'],
        }, name


def test_sensitivity_bounds(config):
    checked = 0
    for name, bounds in config['sensitivity'].items():
        lo, hi = bounds['lower_bound'], bounds['upper_bound']
        if lo is None and hi is None:
            continue
        assert lo <= config['parameters'][name] <= hi, name
        checked += 1
    assert checked == 58


def test_cross_parameter_constraints(config):
    p = config['parameters']
    assert p['panel_size'] == p['store_count'] * p['sku_count'] * p['history_length']
    assert p['source_end_day'] - p['source_start_day'] + 1 == p['history_length']
    assert p['contribution_margin_fraction'] + p['acquisition_cost_fraction'] == pytest.approx(1)
    assert p['spoilage_probability'] + p['markdown_probability'] <= 1
    assert 0 < p['forecast_quantile_low'] < p['forecast_quantile_median'] < p['forecast_quantile_high'] < 1
    assert p['count_duration_min'] <= p['illustrative_mean_count_duration'] <= p['count_duration_max']
    assert p['latent_truth_as_model_feature'] is False


def economic_inputs(p):
    # Price, count duration and class probabilities are illustrative scenario inputs.
    # All other values are mapped from the actual runtime configuration.
    price = 8.0
    positive = dict(exposure_probability=p['positive_gap_lost_demand_probability'],
        recovery_effectiveness=p['count_recovery_effectiveness'], daily_lost_units=p['conditional_lost_demand'],
        recoverable_days=p['recoverable_disruption_duration'], unit_margin=price*p['contribution_margin_fraction'],
        substitution_probability=p['substitution_probability'], substitute_margin_retention=p['substitute_margin_recovery'])
    negative = dict(exposure_probability=p['negative_gap_excess_order_probability'],
        recovery_effectiveness=p['count_recovery_effectiveness'], excess_units=p['excess_units_prevented'],
        unit_price=price, acquisition_cost_fraction=p['acquisition_cost_fraction'], annual_holding_rate=p['annual_carrying_rate'],
        exposure_days=p['excess_inventory_exposure'], spoilage_probability=p['spoilage_probability'],
        markdown_probability=p['markdown_probability'], markdown_loss_fraction=p['markdown_loss_fraction'])
    costs = dict(hourly_labour_cost=p['hourly_labour_cost'], count_minutes=2,
        setup_minutes=p['aisle_setup_duration'], false_positive_penalty=p['unnecessary_count_penalty'])
    return positive, negative, costs


def test_positive_integration(config):
    pos, _, costs = economic_inputs(config['parameters'])
    assert positive_discrepancy_value(.8, **pos, **costs).net_value == pytest.approx(1.9432)


def test_negative_integration(config):
    _, neg, costs = economic_inputs(config['parameters'])
    assert negative_discrepancy_value(.8, **neg, **costs).net_value == pytest.approx(-1.1943342465753425)


def test_combined_integration(config):
    pos, neg, costs = economic_inputs(config['parameters'])
    assert combined_economic_value(.6, .25, .15, pos, neg, **costs).net_value == pytest.approx(1.2029205479452055)


def test_break_even_integration(config):
    pos, _, costs = economic_inputs(config['parameters'])
    assert positive_break_even_probability(**pos, **costs) == pytest.approx(1.9/4.804)


@pytest.mark.parametrize('parameter,direction', [('count_recovery_effectiveness', 1), ('substitution_probability', -1), ('hourly_labour_cost', -1)])
def test_sensitivity_integration(config, parameter, direction):
    # Use registered endpoints in isolated in-memory scenarios.
    values = []
    for bound in ('lower_bound', 'upper_bound'):
        config['parameters'][parameter] = config['sensitivity'][parameter][bound]
        pos, _, costs = economic_inputs(config['parameters'])
        values.append(positive_discrepancy_value(.8, **pos, **costs).net_value)
    assert direction * (values[1] - values[0]) > 0


def test_reproducible_economic_output():
    def evaluate():
        pos, neg, costs = economic_inputs(load_parameters())
        return combined_economic_value(.6, .25, .15, pos, neg, **costs).to_dict()
    assert evaluate() == evaluate()

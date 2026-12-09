from src.module07 import estimate


def test_scale():
    # Verify the assignment's production arithmetic.
    result = estimate()
    assert result['scoring_rows'] == 80_000_000
    assert result['predictions'] == 1_120_000_000
    assert result['history_rows'] == 58_400_000_000


def test_throughput():
    # Higher throughput reduces projected inference time and cost.
    assert estimate(rate=20000)['inference_minutes'] < estimate()['inference_minutes']


def test_solver():
    assert estimate()['solver_minutes'] == 20

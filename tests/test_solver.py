import pytest

from gemma_streaming.core.solver import parse_budget, plan_residency

D = {"layers": {str(i): 100 for i in range(4)},
     "embed_bytes": 50, "head_bytes": 30, "other_bytes": 10, "vision_bytes": 10}
# fixed floor = 100 (+overhead 0 in tests); full resident = 500


def test_parse_budget():
    assert parse_budget("2G") == 2_000_000_000
    assert parse_budget("1.9GB") == 1_900_000_000
    assert parse_budget("123456") == 123456
    with pytest.raises(SystemExit):
        parse_budget("two gigs")


def test_everything_fits_streams_nothing():
    assert plan_residency(D, 500, overhead_bytes=0) == []


def test_evicts_trailing_layers_until_under_budget():
    assert plan_residency(D, 350, overhead_bytes=0) == [2, 3]


def test_budget_below_floor_refuses_with_floor_named():
    with pytest.raises(SystemExit) as e:
        plan_residency(D, 99, overhead_bytes=0)
    assert "100" in str(e.value)

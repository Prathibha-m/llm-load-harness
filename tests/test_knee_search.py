import math

import pytest

from load_test.runner import KneeSearch


def _drive(search, healthy_fn, limit=64):
    """Run the search against a synthetic health function; returns the probe
    sequence. `limit` guards against a non-terminating regression."""
    probes = []
    while (conc := search.next_probe()) is not None:
        assert len(probes) < limit, f"search did not terminate: {probes}"
        probes.append(conc)
        search.observe(conc, healthy_fn(conc))
    return probes


def test_doubles_while_healthy_and_stops_at_cap():
    search = KneeSearch(start=10, cap=100)

    probes = _drive(search, lambda c: True)

    assert probes == [10, 20, 40, 80, 100]
    assert search.lo == 100
    assert search.hi is None


def test_brackets_then_binary_searches_to_resolution():
    # True knee: healthy up to 130, unhealthy above.
    search = KneeSearch(start=10, cap=1024)

    probes = _drive(search, lambda c: c <= 130)

    assert probes[:5] == [10, 20, 40, 80, 160]  # bracketing phase
    assert search.lo <= 130 < search.hi         # bracket contains the knee
    assert search.hi - search.lo <= max(1, math.ceil(0.1 * search.hi))


def test_knee_below_start_searches_downward():
    search = KneeSearch(start=64, cap=1024)

    _drive(search, lambda c: c <= 3)

    assert (search.lo, search.hi) == (3, 4)


def test_unhealthy_at_concurrency_one():
    search = KneeSearch(start=1, cap=100)

    probes = _drive(search, lambda c: False)

    assert probes == [1]
    assert search.lo is None
    assert search.hi == 1


def test_start_equal_to_cap_probes_once():
    search = KneeSearch(start=50, cap=50)

    probes = _drive(search, lambda c: True)

    assert probes == [50]
    assert search.lo == 50


@pytest.mark.parametrize("start, cap", [(0, 10), (-1, 10), (10, 5)])
def test_rejects_invalid_bounds(start, cap):
    with pytest.raises(ValueError):
        KneeSearch(start=start, cap=cap)

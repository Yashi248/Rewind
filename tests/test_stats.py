import random

import pytest

from rewind.stats import BettingEProcess, diff_ci, ebh, ebh_levels


def _draw(rng, p_plus, p_minus):
    u = rng.random()
    return 1 if u < p_plus else (-1 if u < p_plus + p_minus else 0)


def test_eprocess_is_valid_under_the_null_even_with_continuous_monitoring():
    # Mean of D is exactly the null value 0.1; we watch every step (optional
    # stopping) and count how often wealth ever crosses 1/alpha.
    rng = random.Random(0)
    alpha, crossed, streams = 0.05, 0, 1500
    for _ in range(streams):
        ep = BettingEProcess(0.10)
        for _ in range(150):
            ep.update(_draw(rng, 0.35, 0.25))
            if ep.e >= 1 / alpha:
                crossed += 1
                break
    assert crossed / streams <= alpha + 0.015


def test_eprocess_has_power_against_a_real_effect():
    rng = random.Random(1)
    ep = BettingEProcess(0.10)
    for _ in range(30):
        ep.update(_draw(rng, 0.85, 0.02))
    assert ep.e > 1000


def test_eprocess_rejects_out_of_range_observations():
    with pytest.raises(ValueError):
        BettingEProcess(0.1).update(2.0)


def test_ebh_matches_hand_computation():
    e = {"a": 100.0, "b": 30.0, "c": 1.0}
    lv = ebh_levels(e)
    assert lv["a"] == pytest.approx(0.03)
    assert lv["b"] == pytest.approx(0.05)
    assert lv["c"] == 1.0
    assert ebh(e, 0.1) == {"a", "b"}
    assert ebh(e, 0.04) == {"a"}


def test_ebh_levels_are_monotone_in_e_value():
    e = {i: v for i, v in enumerate([500.0, 80.0, 79.0, 3.0, 0.2])}
    lv = ebh_levels(e)
    ordered = [lv[i] for i in range(5)]
    assert ordered == sorted(ordered)


def test_diff_ci_covers_zero_when_rates_are_equal():
    lo, hi = diff_ci(10, 20, 10, 20)
    assert lo < 0 < hi

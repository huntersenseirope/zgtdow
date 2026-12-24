# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from options_risk_monitor import book
from options_risk_monitor.config import ROOT, load_config
from options_risk_monitor.pricing import bsm_price
from options_risk_monitor.surface import implied_vol

SETTINGS = load_config()
Q = SETTINGS["dividend_yield"]
M = SETTINGS["multiplier"]
SPOT, VIX, RATE = 4000.0, 0.20, 0.04


def make_legs(rows):
    """Build absolute legs from (kind, moneyness, days, quantity) tuples."""
    frame = pd.DataFrame(rows, columns=["kind", "moneyness", "days", "quantity"])
    frame["structure"] = "test"
    frame["reason"] = "test"
    return book.strike(frame, SPOT)


def test_load_book_has_ten_legs_and_columns():
    loaded = book.load_book(ROOT / "book.yaml")
    assert len(loaded) == 10
    expected = ["structure", "kind", "moneyness", "days", "quantity", "reason"]
    assert list(loaded.columns) == expected


def test_strike_scales_moneyness_by_spot():
    legs = book.strike(book.load_book(ROOT / "book.yaml"), SPOT)
    assert legs["strike"].iloc[0] == pytest.approx(0.95 * SPOT)
    assert legs["expiry_days"].iloc[0] == 30


def test_single_long_call_is_100_times_bsm_price():
    legs = make_legs([("call", 1.0, 30, 1)])
    value = book.leg_values(legs, SPOT, VIX, RATE, 0, SETTINGS)
    vol = implied_vol(SPOT, SPOT, 30, VIX, SETTINGS["surface"])
    expected = 100 * bsm_price(SPOT, SPOT, 30 / 365, RATE, Q, vol, True)
    assert value.shape == (1, 1)
    assert value[0, 0] == pytest.approx(expected)


def test_book_value_is_sum_of_legs():
    legs = book.strike(book.load_book(ROOT / "book.yaml"), SPOT)
    values = book.leg_values(legs, SPOT, VIX, RATE, 0, SETTINGS)
    assert values.shape == (1, 10)
    single = [
        book.leg_values(legs.iloc[[i]], SPOT, VIX, RATE, 0, SETTINGS)[0, 0]
        for i in range(10)
    ]
    assert values.sum() == pytest.approx(sum(single))


def test_short_strangle_has_negative_vega_and_gamma():
    legs = make_legs([("put", 0.95, 30, -20), ("call", 1.05, 30, -20)])
    result = book.book_greeks(legs, SPOT, VIX, RATE, SETTINGS)
    assert result["vega"] < 0
    assert result["gamma"] < 0


def test_long_straddle_delta_near_zero():
    legs = make_legs([("call", 1.0, 30, 1), ("put", 1.0, 30, 1)])
    result = book.book_greeks(legs, SPOT, VIX, RATE, SETTINGS)
    call_only = book.book_greeks(legs.iloc[[0]], SPOT, VIX, RATE, SETTINGS)
    assert abs(result["delta"]) < 0.15 * call_only["delta"]


def test_net_greeks_match_finite_differences_with_vol_held_fixed():
    legs = book.strike(book.load_book(ROOT / "book.yaml"), SPOT)
    detail = book.leg_greeks(legs, SPOT, VIX, RATE, SETTINGS)
    result = book.book_greeks(legs, SPOT, VIX, RATE, SETTINGS)
    qm = (legs["quantity"] * M).to_numpy()
    strikes = legs["strike"].to_numpy()
    is_call = (legs["kind"] == "call").to_numpy()
    vol = detail["vol"].to_numpy()
    T = detail["T"].to_numpy()

    def total(s=SPOT, v=0.0, t=0.0):
        return (qm * bsm_price(s, strikes, T - t, RATE, Q, vol + v, is_call)).sum()

    h = 1.0
    delta = (total(SPOT + h) - total(SPOT - h)) / (2 * h)
    gamma = (total(SPOT + h) - 2 * total() + total(SPOT - h)) / h**2
    vega = (total(v=1e-4) - total(v=-1e-4)) / 2e-4
    theta = (total(t=1e-5) - total(t=-1e-5)) / 2e-5

    assert result["delta"] == pytest.approx(delta * SPOT * 0.01, rel=1e-4)
    assert result["gamma"] == pytest.approx(gamma * SPOT**2 * 0.0001, rel=1e-3)
    assert result["vega"] == pytest.approx(vega * 0.01, rel=1e-4)
    assert result["theta"] == pytest.approx(theta / 365, rel=1e-4)


def test_expired_leg_is_worth_intrinsic_value():
    legs = make_legs([("call", 1.0, 30, 1), ("put", 1.0, 30, 1)])
    values = book.leg_values(legs, 4100.0, VIX, RATE, 30, SETTINGS)
    assert values[0, 0] == pytest.approx(100 * 100.0)
    assert values[0, 1] == pytest.approx(0.0)
    assert np.isfinite(values).all()


def test_leg_values_broadcasts_over_scenarios():
    legs = book.strike(book.load_book(ROOT / "book.yaml"), SPOT)
    spots = np.array([3800.0, 4000.0, 4250.0])
    vixes = np.array([0.30, 0.20, 0.15])
    many = book.leg_values(legs, spots, vixes, RATE, 1, SETTINGS)
    assert many.shape == (3, 10)
    for i in range(3):
        one = book.leg_values(legs, spots[i], vixes[i], RATE, 1, SETTINGS)
        assert many[i] == pytest.approx(one[0])


def test_load_book_rejects_unknown_kind(tmp_path):
    path = tmp_path / "book.yaml"
    path.write_text(
        "legs:\n"
        "  - {structure: s, kind: cal, moneyness: 1.0, days: 30,"
        " quantity: 1, reason: r}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        book.load_book(path)


def test_real_book_after_31_days_has_short_legs_at_intrinsic():
    legs = book.strike(book.load_book(ROOT / "book.yaml"), SPOT)
    values = book.leg_values(legs, SPOT, VIX, RATE, 31, SETTINGS)
    short = (legs["days"] == 30).to_numpy()
    intrinsic = np.where(
        legs["kind"] == "call",
        np.maximum(SPOT - legs["strike"], 0.0),
        np.maximum(legs["strike"] - SPOT, 0.0),
    )
    size = (legs["quantity"] * M).to_numpy()
    np.testing.assert_allclose(values[0, short], (size * intrinsic)[short])
    assert np.isfinite(values).all()
    # The 91- and 182-day legs still have time value: not at intrinsic.
    assert (values[0, ~short] != (size * intrinsic)[~short]).all()

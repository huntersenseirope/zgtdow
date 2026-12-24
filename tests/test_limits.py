# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import copy

import numpy as np
import pandas as pd
import pytest

from options_risk_monitor import book, limits, risk
from options_risk_monitor.config import ROOT, load_config

SETTINGS = copy.deepcopy(load_config())
SETTINGS["risk"]["window"] = 30
BOOK = book.load_book(ROOT / "book.yaml")


def make_market(n=45, seed=3):
    rng = np.random.default_rng(seed)
    spot = 4000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    vix = 0.20 + np.cumsum(rng.normal(0, 0.004, n))
    return pd.DataFrame(
        {"spot": spot, "vix": vix, "rate": 0.04},
        index=pd.bdate_range("2020-01-01", periods=n),
    )


def make_backtest(market, window=30):
    """A tiny fake back-test: rows from day window+1, VaR equal to 1000 + day number."""
    dates = market.index[window + 1 :]
    return pd.DataFrame(
        {"var_hist": 1000.0 + np.arange(len(dates))}, index=pd.Index(dates, name="date")
    )


def test_status_boundaries():
    assert limits.status(0.79, 1.0) == "within"
    assert limits.status(0.80, 1.0) == "warning"
    assert limits.status(0.999, 1.0) == "warning"
    assert limits.status(1.00, 1.0) == "breach"


def test_status_uses_absolute_value():
    assert limits.status(-0.85, 1.0) == "warning"
    assert limits.status(-1.2, 1.0) == "breach"
    assert limits.utilisation(-15000, 20000) == pytest.approx(0.75)


def test_history_dates_each_var_by_the_close_it_was_computed_at():
    market = make_market()
    bt = make_backtest(market)
    hist = limits.history(market, BOOK, bt, SETTINGS)
    # The first back-test row (day 31) holds the VaR computed at the close of day 30.
    assert hist.index[0] == market.index[30]
    assert hist["var"].iloc[0] == 1000.0
    assert hist["var"].iloc[-2] == bt["var_hist"].iloc[-1]
    # Dates before the first VaR are dropped.
    assert len(hist) == len(bt) + 1
    assert market.index[29] not in hist.index


def test_history_last_var_is_todays_historical_var():
    market = make_market()
    hist = limits.history(market, BOOK, make_backtest(market), SETTINGS)
    row = market.iloc[-1]
    legs = book.strike(BOOK, row["spot"])
    win = risk.window(risk.changes(market), market.index[-1], 30)
    expected = risk.var_es(risk.historical(legs, row, win, SETTINGS))[0]
    assert hist["var"].iloc[-1] == pytest.approx(expected)


def test_history_greeks_match_book_greeks_at_that_close():
    market = make_market()
    hist = limits.history(market, BOOK, make_backtest(market), SETTINGS)
    day = market.index[35]
    row = market.loc[day]
    legs = book.strike(BOOK, row["spot"])
    expected = book.book_greeks(legs, row["spot"], row["vix"], row["rate"], SETTINGS)
    assert hist.loc[day, "vega"] == pytest.approx(expected["vega"])


def test_scale_to_last_keeps_last_row_and_scales_by_spot():
    market = make_market(n=4)
    market["spot"] = [2000.0, 4000.0, 1000.0, 4000.0]
    hist = pd.DataFrame(
        {"delta": 1.0, "gamma": 2.0, "vega": 3.0, "var": 4.0}, index=market.index
    )
    scaled = limits.scale_to_last(hist, market)
    assert (scaled.iloc[-1] == hist.iloc[-1]).all()
    assert (scaled.iloc[0] == 2 * hist.iloc[0]).all()  # spot is half the last
    assert (scaled.iloc[2] == 4 * hist.iloc[2]).all()


def test_daily_table_statuses_match_status():
    lims = {"warning_share": 0.8, "delta": 100, "gamma": 100, "vega": 100, "var": 100}
    scaled = pd.DataFrame(
        {
            "delta": [79.0, -80.0, 100.0],
            "gamma": [10.0, 99.9, -150.0],
            "vega": [0.0, 0.0, 0.0],
            "var": [50.0, 85.0, 120.0],
        },
        index=pd.bdate_range("2020-01-01", periods=3),
    )
    table = limits.daily_table(scaled, lims)
    assert list(table["delta_status"]) == ["within", "warning", "breach"]
    assert list(table["gamma_status"]) == ["within", "warning", "breach"]
    assert list(table["var_status"]) == ["within", "warning", "breach"]
    assert table["delta_utilisation"].iloc[1] == pytest.approx(0.8)
    assert table["var_value"].iloc[2] == 120.0


def test_history_rejects_a_back_test_date_without_a_previous_close():
    market = make_market()
    bt = make_backtest(market)
    # A back-test row dated on the first market day has no close before it.
    first = bt.copy()
    first.index = [market.index[0], *bt.index[1:]]
    with pytest.raises(ValueError, match="previous close"):
        limits.history(market, BOOK, first, SETTINGS)
    # A back-test date that is not a market date is rejected too.
    unknown = bt.copy()
    unknown.index = [pd.Timestamp("1999-01-01"), *bt.index[1:]]
    with pytest.raises(ValueError, match="previous close"):
        limits.history(market, BOOK, unknown, SETTINGS)


def test_summary_counts_days_and_rounds_shares_to_three_places():
    days = pd.bdate_range("2020-01-01", periods=3)
    table = pd.DataFrame(index=days)
    for measure in limits.MEASURES:
        table[f"{measure}_status"] = ["within", "warning", "breach"]
        table[f"{measure}_utilisation"] = [0.5, 0.85, 1.25]
    table["var_status"] = ["within", "within", "warning"]
    summary = limits.summary(table)
    assert list(summary.index) == limits.MEASURES
    delta = summary.loc["delta"]
    assert (delta["days"], delta["warning_days"], delta["breach_days"]) == (3, 1, 1)
    assert delta["warning_share"] == 0.333  # one day in three, rounded to 3 dp
    assert delta["worst_utilisation_pct"] == 125.0
    assert delta["worst_date"] == days[2].date()
    assert summary.loc["var", "breach_days"] == 0
    assert summary.loc["var", "warning_days"] == 1


def test_repriced_delta_equals_analytic_delta_without_skew():
    flat = copy.deepcopy(SETTINGS)
    flat["surface"]["skew"] = 0.0
    row = pd.Series({"spot": 4000.0, "vix": 0.2, "rate": 0.04})
    legs = book.strike(BOOK, row["spot"])
    analytic = book.book_greeks(legs, row["spot"], row["vix"], row["rate"], flat)
    # Both are dollars per 1% spot move, so they agree once vol cannot move
    # (up to the finite-difference error of the 0.001 bump).
    assert limits.repriced_delta(legs, row, flat) == pytest.approx(
        analytic["delta"], rel=1e-3
    )


def test_repriced_delta_adds_the_skew_times_the_analytic_vega():
    row = pd.Series({"spot": 4000.0, "vix": 0.2, "rate": 0.04})
    legs = book.strike(BOOK, row["spot"])
    analytic = book.book_greeks(legs, row["spot"], row["vix"], row["rate"], SETTINGS)
    # A 1% rise lifts every fixed strike's vol by skew x 0.01, i.e. skew vol points.
    extra = SETTINGS["surface"]["skew"] * analytic["vega"]
    assert limits.repriced_delta(legs, row, SETTINGS) == pytest.approx(
        analytic["delta"] + extra, rel=1e-3
    )

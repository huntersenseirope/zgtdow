# free signals: https://194-242-56-10.sslip.io/m/gh
import copy
import math

import numpy as np
import pandas as pd
import pytest

from options_risk_monitor import backtest
from options_risk_monitor.book import load_book
from options_risk_monitor.config import ROOT, load_config

SETTINGS = copy.deepcopy(load_config())
SETTINGS["risk"]["window"] = 30
BOOK = load_book(ROOT / "book.yaml")


def make_market(n=45, seed=3):
    rng = np.random.default_rng(seed)
    spot = 4000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    vix = 0.20 + np.cumsum(rng.normal(0, 0.004, n))
    return pd.DataFrame(
        {"spot": spot, "vix": vix, "rate": 0.04},
        index=pd.bdate_range("2020-01-01", periods=n),
    )


def test_kupiec_known_value():
    lr, pvalue = backtest.kupiec(10, 250, 0.01)
    assert lr == pytest.approx(12.96, abs=0.01)
    assert 0 < pvalue < 0.001


def test_kupiec_zero_exceptions_is_finite():
    lr, pvalue = backtest.kupiec(0, 250, 0.01)
    assert np.isfinite(lr) and np.isfinite(pvalue)
    # With no exceptions the LR is -2 * 250 * ln(0.99).
    assert lr == pytest.approx(-2 * 250 * math.log(0.99))


def test_kupiec_expected_count_gives_zero():
    lr, pvalue = backtest.kupiec(5, 500, 0.01)
    assert lr == pytest.approx(0, abs=1e-9)
    assert pvalue == pytest.approx(1)


def test_christoffersen_independent_pattern_is_zero():
    # Transitions: n00=4, n01=2, n10=2, n11=1, so both conditional rates are 1/3.
    exceptions = [0, 0, 1, 0, 0, 1, 1, 0, 0, 0]
    lr, pvalue = backtest.christoffersen(exceptions)
    assert lr == pytest.approx(0, abs=1e-9)
    assert pvalue == pytest.approx(1)


def test_christoffersen_clustered_pattern_matches_hand_calculation():
    # Transitions: n00=2, n01=2, n10=2, n11=3.
    exceptions = [0, 1, 1, 0, 0, 0, 1, 1, 1, 0]
    n00, n01, n10, n11 = 2, 2, 2, 3
    pi01, pi11, pi = 2 / 4, 3 / 5, 5 / 9
    ln = math.log
    restricted = (n00 + n10) * ln(1 - pi) + (n01 + n11) * ln(pi)
    free = n00 * ln(1 - pi01) + n01 * ln(pi01) + n10 * ln(1 - pi11) + n11 * ln(pi11)
    lr, _ = backtest.christoffersen(exceptions)
    assert lr == pytest.approx(-2 * (restricted - free))


def test_christoffersen_no_consecutive_or_no_exceptions_is_finite():
    for exceptions in ([0, 1, 0, 0, 1, 0, 0, 0], [0] * 20):
        lr, pvalue = backtest.christoffersen(exceptions)
        assert np.isfinite(lr) and np.isfinite(pvalue)
        assert lr >= -1e-9


@pytest.mark.parametrize(
    "n, zone", [(0, "green"), (4, "green"), (5, "yellow"), (9, "yellow"), (10, "red")]
)
def test_basel_zone_boundaries(n, zone):
    assert backtest.basel_zone(n) == zone


def test_zone_shares_sum_to_one():
    exceptions = np.zeros(300, dtype=bool)
    exceptions[100:107] = True  # seven in a row: yellow while they stay in the window
    shares = backtest.zone_shares(exceptions, 250)
    assert sum(shares.values()) == pytest.approx(1)
    assert shares["yellow"] > 0 and shares["red"] == 0


def test_run_starts_once_the_window_is_full_and_has_columns():
    market = make_market()
    out = backtest.run(market, BOOK, SETTINGS)
    assert out.index[0] == market.index[31]
    assert out.index[-1] == market.index[-1]
    for column in ("pnl", "var_hist", "var_normal", "var_t", "exception_hist"):
        assert column in out.columns
    assert np.isfinite(out[["pnl", "var_hist", "var_normal", "var_t"]]).all().all()
    np.testing.assert_array_equal(out["exception_hist"], out["pnl"] < -out["var_hist"])


def test_var_on_day_t_ignores_day_t_market_data():
    market = make_market()
    base = backtest.run(market, BOOK, SETTINGS)
    day = market.index[35]
    shocked = market.copy()
    shocked.loc[day, ["spot", "vix"]] = [market.loc[day, "spot"] * 0.8, 0.50]
    out = backtest.run(shocked, BOOK, SETTINGS)
    for column in ("var_hist", "var_normal", "var_t"):
        assert out.loc[day, column] == pytest.approx(base.loc[day, column])
    assert out.loc[day, "pnl"] != pytest.approx(base.loc[day, "pnl"])
    # The next day's VaR does use day t, which is now in its window.
    nxt = market.index[36]
    assert out.loc[nxt, "var_hist"] != pytest.approx(base.loc[nxt, "var_hist"])


def test_load_or_run_reuses_a_fresh_cache(tmp_path):
    market = make_market()
    cache = tmp_path / "bt.csv"
    first = backtest.load_or_run(market, BOOK, SETTINGS, cache)
    assert cache.exists()
    # A changed market with the same last date reads the saved file, so the
    # numbers do not change; refresh=True recomputes them.
    changed = market.copy()
    changed["vix"] = changed["vix"] + 0.05
    second = backtest.load_or_run(changed, BOOK, SETTINGS, cache)
    np.testing.assert_allclose(second["pnl"], first["pnl"])
    third = backtest.load_or_run(changed, BOOK, SETTINGS, cache, refresh=True)
    assert not np.allclose(third["pnl"], first["pnl"])


def test_load_or_run_recomputes_when_the_inputs_change(tmp_path):
    market = make_market()
    cache = tmp_path / "bt.csv"
    first = backtest.load_or_run(market, BOOK, SETTINGS, cache)
    # Same market, same last date, but a different VaR level: the saved file is
    # out of date, so it has to be recomputed without refresh=True.
    other = copy.deepcopy(SETTINGS)
    other["risk"]["var_level"] = 0.95
    second = backtest.load_or_run(market, BOOK, other, cache)
    assert not np.allclose(second["var_hist"], first["var_hist"])
    # A different book does the same.
    smaller = BOOK.copy()
    smaller["quantity"] = smaller["quantity"] * 2
    third = backtest.load_or_run(market, smaller, other, cache)
    assert not np.allclose(third["pnl"], second["pnl"])
    # Unchanged inputs read the file: it is the same object values again.
    again = backtest.load_or_run(market, smaller, other, cache)
    np.testing.assert_allclose(again["pnl"], third["pnl"])


def test_kupiec_without_observations_raises():
    with pytest.raises(ValueError, match="observation"):
        backtest.kupiec(0, 0, 0.01)


def test_christoffersen_needs_two_observations():
    for exceptions in ([], [1]):
        with pytest.raises(ValueError, match="two"):
            backtest.christoffersen(exceptions)


def test_scale_to_last_uses_the_last_close_not_the_previous_one():
    from options_risk_monitor import figures

    bt = pd.DataFrame({"spot_prev": [2000.0, 4000.0]})
    scale = figures.scale_to_last(bt, 4400.0)
    # A day struck at 4000 is scaled by 4400/4000, in $ thousands.
    np.testing.assert_allclose(scale, [2.2e-3, 1.1e-3])


def test_elapsed_days_counts_calendar_days_from_the_previous_close():
    market = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-10"])
    days = backtest.elapsed_days(market[1:], market)
    np.testing.assert_array_equal(days, [1, 3, 4])


def test_exceptions_by_counts_days_and_exceptions_per_group():
    bt = pd.DataFrame(
        {
            "exception_hist": [True, False, False, True],
            "exception_normal": [True, True, False, True],
            "exception_t": [False, False, False, True],
        }
    )
    out = backtest.exceptions_by(bt, ["a", "a", "b", "b"], 0.01)
    assert list(out.index) == ["a", "b"]
    assert list(out["days"]) == [2, 2]
    assert list(out["expected"]) == [0.02, 0.02]
    assert list(out["exceptions_hist"]) == [1, 1]
    assert list(out["exceptions_normal"]) == [2, 1]
    assert list(out["exceptions_t"]) == [0, 1]

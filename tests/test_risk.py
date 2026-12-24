import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from options_risk_monitor import book, risk
from options_risk_monitor.config import ROOT, load_config

SETTINGS = load_config()
ROW = pd.Series({"spot": 4000.0, "vix": 0.20, "rate": 0.04})
LEGS = book.strike(book.load_book(ROOT / "book.yaml"), ROW["spot"])


def make_window(n=300, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "dlog_spot": rng.normal(0, 0.01, n),
            "dvix": rng.normal(0, 0.01, n),
        },
        index=pd.bdate_range("2020-01-01", periods=n),
    )


def test_changes_are_log_and_absolute_differences():
    market = pd.DataFrame(
        {"spot": [100.0, 110.0, 99.0], "vix": [0.2, 0.25, 0.22], "rate": 0.04},
        index=pd.bdate_range("2020-01-01", periods=3),
    )
    out = risk.changes(market)
    assert len(out) == 2
    assert out.index[0] == market.index[1]
    np.testing.assert_allclose(out["dlog_spot"], np.log([1.1, 0.9]))
    np.testing.assert_allclose(out["dvix"], [0.05, -0.03])


def test_window_never_looks_past_end_date():
    data = make_window()
    end = data.index[200]
    win = risk.window(data, end, 100)
    assert len(win) == 100
    assert win.index.max() == end


def test_window_raises_when_too_short():
    data = make_window(50)
    with pytest.raises(ValueError):
        risk.window(data, data.index[-1], 100)
    with pytest.raises(ValueError):
        risk.window(data, data.index[10], 20)


def test_var_es_on_uniform_losses():
    pnl = -np.arange(1, 1001, dtype=float)
    var, es = risk.var_es(pnl)
    assert var == pytest.approx(990, abs=1)
    losses = -pnl
    cut = np.quantile(losses, 0.975, method="lower")
    assert es == pytest.approx(losses[losses >= cut].mean())


def test_normal_var_of_pure_delta_book():
    win = make_window()
    sens = {"theta": 0.0, "delta": 5000.0, "vega": 0.0, "gamma": 0.0}
    var, es = risk.parametric_normal(sens, win, 0.99, 0.975)
    sd = win["dlog_spot"].std()
    assert var == pytest.approx(norm.ppf(0.99) * 5000.0 * sd, rel=1e-10)
    assert es > var


def test_student_t_is_finite_and_above_zero():
    win = make_window()
    sens = {"theta": -50.0, "delta": 5000.0, "vega": 2000.0, "gamma": 0.0}
    var, es = risk.parametric_t(sens, win, 0.99, 0.975)
    assert np.isfinite(var) and np.isfinite(es)
    assert var > 0 and es > 0


def test_monte_carlo_is_reproducible():
    win = make_window()
    a = risk.monte_carlo(LEGS, ROW, win, SETTINGS, 200, seed=7)
    b = risk.monte_carlo(LEGS, ROW, win, SETTINGS, 200, seed=7)
    c = risk.monte_carlo(LEGS, ROW, win, SETTINGS, 200, seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_theta_agrees_with_the_analytic_book_theta():
    # Repricing one day later against the sum of the analytic leg thetas per day.
    # They differ a little because the surface's term structure moves with time
    # and one day is not infinitesimal, so 5% is the tolerance.
    theta = risk.sensitivities(LEGS, ROW, SETTINGS)["theta"]
    analytic = book.book_greeks(LEGS, ROW["spot"], ROW["vix"], ROW["rate"], SETTINGS)[
        "theta"
    ]
    assert analytic > 0 and theta > 0
    assert theta == pytest.approx(analytic, rel=0.05)


def test_revalue_floors_vix():
    low = pd.Series({"spot": 4000.0, "vix": 0.06, "rate": 0.04})
    floored = risk.revalue(LEGS, low, np.array([0.0]), np.array([-0.10]), SETTINGS)
    at_floor = risk.revalue(LEGS, low, np.array([0.0]), np.array([-0.01]), SETTINGS)
    assert np.isfinite(floored[0])
    assert floored[0] == pytest.approx(at_floor[0])


@pytest.fixture(scope="module")
def sens():
    return risk.sensitivities(LEGS, ROW, SETTINGS)


# VIX moves are 0.1 vol points: the book's vega is large and curved (volga is
# left out of delta-gamma), so at 0.5 points the error is about 5% of the P&L.
@pytest.mark.parametrize("x, v", [(0.005, 0), (-0.005, 0), (0, 0.001), (0, -0.001)])
def test_delta_gamma_close_for_small_moves(sens, x, v):
    full = risk.revalue(LEGS, ROW, np.array([x]), np.array([v]), SETTINGS)[0]
    approx = risk.delta_gamma(sens, np.array([x]), np.array([v]))[0]
    assert abs(approx - full) / abs(full) < 0.01


def test_delta_gamma_error_grows_for_large_moves(sens):
    def error(x):
        full = risk.revalue(LEGS, ROW, np.array([x]), np.array([0.0]), SETTINGS)[0]
        return abs(risk.delta_gamma(sens, np.array([x]), np.array([0.0]))[0] - full)

    assert error(-0.10) > error(-0.01)


def test_historical_passes_elapsed_days_to_the_revaluation():
    win = make_window(40)
    weekend = risk.historical(LEGS, ROW, win, SETTINGS, elapsed_days=3)
    expected = risk.revalue(
        LEGS,
        ROW,
        win["dlog_spot"].to_numpy(),
        win["dvix"].to_numpy(),
        SETTINGS,
        elapsed_days=3,
    )
    np.testing.assert_array_equal(weekend, expected)
    one_day = risk.historical(LEGS, ROW, win, SETTINGS)
    assert not np.allclose(weekend, one_day)

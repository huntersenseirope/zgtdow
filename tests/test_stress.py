# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest

from options_risk_monitor import book, risk, stress
from options_risk_monitor.config import ROOT, load_config

SETTINGS = load_config()
ROW = pd.Series({"spot": 4000.0, "vix": 0.20, "rate": 0.04})
LEGS = book.strike(book.load_book(ROOT / "book.yaml"), ROW["spot"])
MOVES = [-0.10, 0.0, 0.10]
SHOCKS = [-10, 0, 10]


def test_grid_shape_and_labels():
    out = stress.grid(LEGS, ROW, SETTINGS, MOVES, SHOCKS)
    assert out.shape == (3, 3)
    assert list(out.index) == SHOCKS
    assert list(out.columns) == [-10.0, 0.0, 10.0]


def test_grid_centre_is_one_day_of_decay():
    out = stress.grid(LEGS, ROW, SETTINGS, MOVES, SHOCKS)
    expected = risk.revalue(LEGS, ROW, 0.0, 0.0, SETTINGS)[0]
    assert out.loc[0, 0.0] == pytest.approx(expected)


def test_grid_uses_simple_spot_moves():
    out = stress.grid(LEGS, ROW, SETTINGS, MOVES, SHOCKS)
    expected = risk.revalue(LEGS, ROW, np.log(0.9), 0.1, SETTINGS)[0]
    assert out.loc[10, -10.0] == pytest.approx(expected)


def test_grid_floors_vix_and_stays_finite():
    low = pd.Series({"spot": 4000.0, "vix": 0.08, "rate": 0.04})
    out = stress.grid(LEGS, low, SETTINGS, MOVES, [-10, -3])
    assert np.isfinite(out.to_numpy()).all()
    # -10 points would take VIX below the 5-point floor and is held at it; -3
    # points lands exactly on the floor, so both rows give the same P&L.
    floor = SETTINGS["risk"]["vix_floor"]
    assert 0.08 - 0.10 < floor
    expected = risk.revalue(LEGS, low, np.log(0.9), floor - 0.08, SETTINGS)[0]
    assert out.loc[-10, -10.0] == pytest.approx(expected)
    assert out.loc[-3, -10.0] == pytest.approx(expected)


def make_market():
    dates = pd.bdate_range("2020-01-01", periods=10)
    return pd.DataFrame(
        {
            "spot": np.linspace(3000, 3300, 10),
            "vix": np.linspace(0.15, 0.25, 10),
            "rate": 0.04,
        },
        index=dates,
    )


def test_replay_uses_start_and_end_closes():
    market = make_market()
    windows = [
        {
            "name": "test",
            "start": str(market.index[2].date()),
            "end": str(market.index[6].date()),
        }
    ]
    out = stress.replay(LEGS, market, ROW, SETTINGS, windows)
    s0, s1 = market["spot"].iloc[2], market["spot"].iloc[6]
    v0, v1 = market["vix"].iloc[2], market["vix"].iloc[6]
    assert list(out.columns) == [
        "name",
        "start",
        "end",
        "spot_move_pct",
        "vix_change_pts",
        "pnl",
    ]
    assert out["spot_move_pct"].iloc[0] == pytest.approx(100 * (s1 / s0 - 1))
    assert out["vix_change_pts"].iloc[0] == pytest.approx(100 * (v1 - v0))
    expected = risk.revalue(LEGS, ROW, np.log(s1 / s0), v1 - v0, SETTINGS)[0]
    assert out["pnl"].iloc[0] == pytest.approx(expected)


def test_worst_by_position_is_at_most_every_grid_value():
    market = make_market()
    windows = [{"name": "w", "start": "2020-01-03", "end": "2020-01-10"}]
    replays = stress.replay(LEGS, market, ROW, SETTINGS, windows)
    worst = stress.worst_by_position(LEGS, ROW, SETTINGS, MOVES, SHOCKS, replays)
    assert set(worst.index) == set(LEGS["structure"])
    for name, group in LEGS.groupby("structure"):
        for shock in SHOCKS:
            for move in MOVES:
                value = risk.revalue(
                    group, ROW, np.log(1 + move), shock / 100, SETTINGS
                )[0]
                assert worst.loc[name, "worst_pnl"] <= value + 1e-6
    assert worst["scenario"].str.len().min() > 0


def test_replay_names_the_window_when_a_date_is_not_a_trading_day():
    market = make_market()
    saturday = "2020-01-04"
    good = str(market.index[5].date())
    for start, end in ((saturday, good), (good, saturday)):
        windows = [{"name": "Odd window", "start": start, "end": end}]
        with pytest.raises(ValueError, match="Odd window"):
            stress.replay(LEGS, market, ROW, SETTINGS, windows)

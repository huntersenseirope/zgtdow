# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pytest

from options_risk_monitor.config import load_config
from options_risk_monitor.surface import implied_vol

PARAMS = {"skew": 0.4, "long_run": 0.19, "floor": 0.05}


def test_atm_30_day_equals_vix():
    assert implied_vol(4000.0, 4000.0, 30, 0.22, PARAMS) == pytest.approx(0.22)


def test_short_maturity_uses_vix():
    assert implied_vol(4000.0, 4000.0, 7, 0.22, PARAMS) == pytest.approx(0.22)


def test_lower_strike_has_higher_vol():
    strikes = np.array([0.9, 1.0, 1.1]) * 4000.0
    vols = implied_vol(4000.0, strikes, 30, 0.2, PARAMS)
    assert vols[0] > vols[1] > vols[2]


def test_long_maturity_pulls_towards_long_run():
    short = implied_vol(4000.0, 4000.0, 30, 0.35, PARAMS)
    long = implied_vol(4000.0, 4000.0, 365, 0.35, PARAMS)
    assert 0.19 < long < short
    expected = 0.19 + (0.35 - 0.19) * np.sqrt(30 / 365)
    assert long == pytest.approx(expected)


def test_floor_holds():
    vol = implied_vol(4000.0, 8000.0, 30, 0.06, PARAMS)
    assert vol == pytest.approx(0.05)


def test_config_holds_surface_parameters():
    config = load_config()
    assert config["surface"] == PARAMS
    assert config["dividend_yield"] == 0.015

# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""A simple volatility surface built from the VIX, with a skew in log-moneyness."""

import numpy as np

# The VIX measures 30-day volatility, so shorter maturities use it unchanged.
VIX_HORIZON_DAYS = 30


def implied_vol(S, K, days, vix, params):
    """Implied vol (decimal) from the VIX, calendar days and skew, long_run, floor."""
    days = np.asarray(days, dtype=float)
    # Past 30 days the ATM level decays from the VIX towards a long-run level.
    pull = np.sqrt(VIX_HORIZON_DAYS / np.maximum(days, VIX_HORIZON_DAYS))
    atm = params["long_run"] + (vix - params["long_run"]) * pull
    # Lower strikes (negative log-moneyness) get a higher vol.
    vol = atm - params["skew"] * np.log(K / S)
    return np.maximum(params["floor"], vol)

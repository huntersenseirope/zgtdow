# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""A hypothetical options book: loading, valuation and Greeks."""

import numpy as np
import pandas as pd
import yaml

from options_risk_monitor.pricing import bsm_price, greeks
from options_risk_monitor.surface import implied_vol

DAYS_PER_YEAR = 365


def load_book(path):
    """Read the legs in book.yaml into a DataFrame."""
    with open(path, encoding="utf-8") as handle:
        legs = yaml.safe_load(handle)["legs"]
    columns = ["structure", "kind", "moneyness", "days", "quantity", "reason"]
    table = pd.DataFrame(legs)[columns]
    # A typo in kind would otherwise be priced silently as a put.
    if not table["kind"].isin(["call", "put"]).all():
        raise ValueError("Every leg kind must be 'call' or 'put'")
    return table


def strike(book, spot):
    """Turn moneyness into absolute strikes at the given spot."""
    legs = book.copy()
    legs["strike"] = legs["moneyness"] * spot
    legs["expiry_days"] = legs["days"]
    return legs


def _scenario_columns(legs, spot, vix, elapsed_days, settings):
    """Remaining days, vols and T with one row per scenario, one column per leg."""
    spot = np.atleast_1d(np.asarray(spot, dtype=float))[:, None]
    vix = np.atleast_1d(np.asarray(vix, dtype=float))[:, None]
    strikes = legs["strike"].to_numpy()[None, :]
    remaining = legs["expiry_days"].to_numpy()[None, :] - elapsed_days
    # The surface moves with spot (skew) and with VIX (level).
    vol = implied_vol(spot, strikes, remaining, vix, settings["surface"])
    return spot, strikes, remaining, vol, remaining / DAYS_PER_YEAR


def leg_values(legs, spot, vix, rate, elapsed_days, settings):
    """Dollar value of each leg, shape (scenarios, legs); expired legs are intrinsic."""
    spot, strikes, remaining, vol, T = _scenario_columns(
        legs, spot, vix, elapsed_days, settings
    )
    is_call = (legs["kind"] == "call").to_numpy()[None, :]
    q = settings["dividend_yield"]
    price = bsm_price(spot, strikes, T, rate, q, vol, is_call)
    intrinsic = np.where(
        is_call, np.maximum(spot - strikes, 0.0), np.maximum(strikes - spot, 0.0)
    )
    price = np.where(remaining <= 0, intrinsic, price)
    size = legs["quantity"].to_numpy()[None, :] * settings["multiplier"]
    return size * price


def leg_greeks(legs, spot, vix, rate, settings):
    """Position Greeks per leg (quantity x multiplier x Greek) at today's surface.

    Units are analytic: per 1.00 of spot, per 1.00 of vol, per year.
    """
    spot, strikes, remaining, vol, T = _scenario_columns(legs, spot, vix, 0, settings)
    is_call = (legs["kind"] == "call").to_numpy()[None, :]
    raw = greeks(spot, strikes, T, rate, settings["dividend_yield"], vol, is_call)
    size = legs["quantity"].to_numpy() * settings["multiplier"]
    table = pd.DataFrame({name: size * raw[name][0] for name in raw}, index=legs.index)
    table["vol"] = vol[0]
    table["T"] = T[0]
    return table


def book_greeks(legs, spot, vix, rate, settings):
    """Net dollar Greeks: delta, gamma per 1% spot; vega per vol pt; theta per day."""
    total = leg_greeks(legs, spot, vix, rate, settings).sum()
    return {
        "delta": total["delta"] * spot * 0.01,
        "gamma": total["gamma"] * spot**2 * 0.0001,
        "vega": total["vega"] * 0.01,
        "theta": total["theta"] / DAYS_PER_YEAR,
    }

# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Risk limits: utilisation, status and the daily history of the limited measures."""

import numpy as np
import pandas as pd

from options_risk_monitor import book, risk

MEASURES = ["delta", "gamma", "vega", "var"]


def utilisation(value, limit):
    """Share of the limit used, on the absolute value (the book can be short Greeks)."""
    return np.abs(value) / limit


def status(value, limit, warn=0.8):
    """'within' below the warning share, 'warning' up to the limit, then 'breach'."""
    used = utilisation(value, limit)
    if used >= 1:
        return "breach"
    if used >= warn:
        return "warning"
    return "within"


def repriced_delta(legs, row, settings):
    """Delta in dollars per 1% spot move by bump-and-reprice, so the skew moves vol.

    The limits use the analytic delta at fixed vol; this is the comparison figure.
    No time passes, so it differs from the analytic delta only through the skew.
    """
    sens = risk.sensitivities(legs, row, settings, elapsed_days=0)
    # Delta is per unit of log spot, and a 1% move is a change of about 0.01.
    return sens["delta"] * 0.01


def history(market, book_table, backtest, settings):
    """Greeks and 99% VaR of the book struck at each close, indexed by that close.

    The back-test row for day t holds the VaR computed at the close of t-1, so
    each VaR is dated by the close it was computed at. The last close has no
    next-day row, so its VaR is computed here from today's book.
    """
    dates = market.index
    cfg = settings["risk"]
    # Position of each back-test date in the market, minus one, is the close before.
    # A date that is missing (-1) or the first one (0) has no close before it.
    position = dates.get_indexer(backtest.index)
    if (position < 1).any():
        raise ValueError(
            "Every back-test date needs a market date and a previous close"
        )
    computed_at = dates[position - 1]
    var = pd.Series(backtest["var_hist"].to_numpy(), index=computed_at)

    last = market.iloc[-1]
    legs = book.strike(book_table, last["spot"])
    win = risk.window(risk.changes(market), dates[-1], cfg["window"])
    pnl = risk.historical(legs, last, win, settings)
    var[dates[-1]] = risk.var_es(pnl, cfg["var_level"], cfg["es_level"])[0]

    rows = []
    for date in var.index:
        row = market.loc[date]
        legs = book.strike(book_table, row["spot"])
        greeks = book.book_greeks(legs, row["spot"], row["vix"], row["rate"], settings)
        rows.append(
            {
                "delta": greeks["delta"],
                "gamma": greeks["gamma"],
                "vega": greeks["vega"],
                "var": var[date],
            }
        )
    out = pd.DataFrame(rows, index=var.index)
    out.index.name = "date"
    return out


def scale_to_last(hist, market):
    """Express every day in today's index level so old days meet today's limits.

    The book is re-struck at the same moneyness each day, so its dollar Greeks and
    VaR grow in proportion to the index. Scaling by S_last / S_d keeps the book the
    same size in today's dollars; without it the 1990s would look tiny.
    """
    factor = market["spot"].iloc[-1] / market["spot"].loc[hist.index]
    return hist.mul(factor, axis=0)


def daily_table(scaled, limits):
    """Value, utilisation and status of each measure on each day."""
    out = pd.DataFrame(index=scaled.index)
    for measure in MEASURES:
        used = utilisation(scaled[measure], limits[measure])
        out[f"{measure}_value"] = scaled[measure]
        out[f"{measure}_utilisation"] = used
        out[f"{measure}_status"] = [
            status(v, limits[measure], limits["warning_share"]) for v in scaled[measure]
        ]
    return out


def summary(table):
    """Days in warning and in breach per measure, and the worst utilisation."""
    rows = {}
    for measure in MEASURES:
        state = table[f"{measure}_status"]
        used = table[f"{measure}_utilisation"]
        rows[measure] = {
            "days": len(table),
            "warning_days": int((state == "warning").sum()),
            "warning_share": round(float((state == "warning").mean()), 3),
            "breach_days": int((state == "breach").sum()),
            "breach_share": round(float((state == "breach").mean()), 3),
            "worst_utilisation_pct": round(100 * used.max(), 1),
            "worst_date": used.idxmax().date(),
        }
    out = pd.DataFrame(rows).T
    out.index.name = "measure"
    return out

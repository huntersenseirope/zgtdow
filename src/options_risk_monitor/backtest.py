"""Back-test of the one-day VaR against realised P&L, with coverage tests."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from options_risk_monitor import book, risk

ZONE_WINDOW = 250  # trading days in the Basel traffic-light test
PROGRESS_EVERY = 1000
METHODS = ("hist", "normal", "t")


def run(market, book_table, settings):
    """Daily P&L and three VaR figures for a book re-struck at each previous close.

    On day t the book is struck at the close of t-1 and valued at t. The VaR
    uses only changes up to t-1, and both it and the P&L include the same
    number of calendar days of decay (known in advance from the calendar).
    """
    cfg = settings["risk"]
    n = cfg["window"]
    moves = risk.changes(market)
    dates = market.index
    rows = []
    for i in range(n + 1, len(dates)):
        today, prev = dates[i], dates[i - 1]
        row = market.loc[prev]
        legs = book.strike(book_table, row["spot"])
        elapsed = (today - prev).days
        win = risk.window(moves, prev, n)

        # Realised P&L: the actual change over day t, rate held at t-1.
        pnl = risk.historical(legs, row, moves.loc[[today]], settings, elapsed)[0]
        hist = risk.historical(legs, row, win, settings, elapsed)
        sens = risk.sensitivities(legs, row, settings, elapsed)
        levels = (cfg["var_level"], cfg["es_level"])
        rows.append(
            {
                "date": today,
                "spot_prev": row["spot"],
                "pnl": pnl,
                "var_hist": risk.var_es(hist, *levels)[0],
                "var_normal": risk.parametric_normal(sens, win, *levels)[0],
                "var_t": risk.parametric_t(sens, win, *levels)[0],
            }
        )
        if (len(rows)) % PROGRESS_EVERY == 0:
            print(f"back-test: {len(rows)} days done, up to {today.date()}")

    out = pd.DataFrame(rows).set_index("date")
    for method in METHODS:
        out[f"exception_{method}"] = out["pnl"] < -out[f"var_{method}"]
    return out


def kupiec(n_exc, n_obs, p):
    """Kupiec proportion-of-failures test: LR statistic and chi-square p-value."""
    if n_obs < 1:
        raise ValueError("The Kupiec test needs at least one observation")
    # xlogy(0, 0) is 0, so zero exceptions need no special case.
    rate = n_exc / n_obs
    null = xlogy(n_obs - n_exc, 1 - p) + xlogy(n_exc, p)
    free = xlogy(n_obs - n_exc, 1 - rate) + xlogy(n_exc, rate)
    lr = -2 * (null - free)
    return lr, chi2.sf(lr, 1)


def christoffersen(exceptions):
    """Christoffersen independence test: are exceptions clustered in time?"""
    hit = np.asarray(exceptions, dtype=int)
    if len(hit) < 2:
        raise ValueError("The Christoffersen test needs at least two observations")
    before, after = hit[:-1], hit[1:]
    n00 = np.sum((before == 0) & (after == 0))
    n01 = np.sum((before == 0) & (after == 1))
    n10 = np.sum((before == 1) & (after == 0))
    n11 = np.sum((before == 1) & (after == 1))
    # The max() only guards a zero denominator; the counts above it are then 0.
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    free = (
        xlogy(n00, 1 - pi01)
        + xlogy(n01, pi01)
        + xlogy(n10, 1 - pi11)
        + xlogy(n11, pi11)
    )
    lr = max(-2 * (null - free), 0.0)  # rounding can leave -1e-16
    return lr, chi2.sf(lr, 1)


def basel_zone(n_exc_250):
    """Basel traffic-light zone for the exceptions in 250 days."""
    if n_exc_250 <= 4:
        return "green"
    if n_exc_250 <= 9:
        return "yellow"
    return "red"


def zone_shares(exceptions, n=ZONE_WINDOW):
    """Share of rolling n-day windows in each Basel zone."""
    counts = pd.Series(np.asarray(exceptions, dtype=int)).rolling(n).sum().dropna()
    zones = counts.map(basel_zone)
    return {z: float((zones == z).mean()) for z in ("green", "yellow", "red")}


def elapsed_days(dates, market_dates):
    """Calendar days between each date and the market close before it."""
    position = market_dates.get_indexer(dates)
    return np.asarray((dates - market_dates[position - 1]).days)


def exceptions_by(bt, groups, p):
    """Days, expected exceptions and each method's exceptions within each group."""
    hits = bt[[f"exception_{m}" for m in METHODS]].astype(int)
    hits.columns = [f"exceptions_{m}" for m in METHODS]
    grouped = hits.groupby(np.asarray(groups))
    out = grouped.sum()
    out.insert(0, "days", grouped.size())
    out.insert(1, "expected", (out["days"] * p).round(2))
    return out


def input_fingerprint(book_table, settings):
    """Short hash of everything except the market data that changes the back-test."""
    inputs = {key: settings[key] for key in ("risk", "surface")}
    inputs["dividend_yield"] = settings["dividend_yield"]
    inputs["multiplier"] = settings["multiplier"]
    # The reasons are only text, so editing one does not need a new back-test.
    table = book_table.drop(columns="reason", errors="ignore").to_csv()
    text = json.dumps(inputs, sort_keys=True) + table
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_or_run(market, book_table, settings, cache, refresh=False):
    """Read the saved back-test unless it is missing, stale or a refresh is asked.

    The fingerprint of the inputs is saved beside the file, so changing the book
    or the settings recomputes it. Only the last date is checked for the market.
    """
    fingerprint = input_fingerprint(book_table, settings)
    stamp = cache.with_suffix(".hash")
    if cache.exists() and not refresh:
        saved = pd.read_csv(cache, index_col="date", parse_dates=["date"])
        current = stamp.exists() and stamp.read_text().strip() == fingerprint
        if current and saved.index[-1] == market.index[-1]:
            return saved
    out = run(market, book_table, settings)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache)
    stamp.write_text(fingerprint)
    return out

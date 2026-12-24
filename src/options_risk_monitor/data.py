# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Download, load and check the market data: S&P 500, VIX and the T-bill rate."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from options_risk_monitor import config

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
FILL_LIMIT = 5  # longest run of missing rate days that is carried forward
JUMP_LIMIT = 0.15  # one-day absolute log change in the index worth a look
VIX_LIMIT = 20  # one-day change in the VIX, in index points


def file_name(name):
    """File name for a series, without the caret Yahoo puts on index tickers."""
    return name.replace("^", "") + ".csv"


def fred_key():
    """Read FRED_API_KEY from the environment or the untracked .env file."""
    key = os.environ.get("FRED_API_KEY", "")
    env = config.ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "FRED_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise RuntimeError("Set FRED_API_KEY in .env (see .env.example).")
    return key


def download_yahoo(ticker, start, end, folder, refresh=False):
    """Save daily closes for one ticker, skipping it if already saved."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file_name(ticker)
    if path.exists() and not refresh:
        return
    # Yahoo treats the end date as exclusive.
    stop = pd.Timestamp(end) + pd.Timedelta(days=1)
    history = yf.Ticker(ticker).history(start=start, end=stop, auto_adjust=False)
    if history.empty:
        raise RuntimeError(f"No data was returned for {ticker}")
    closes = history["Close"].rename("close").dropna()
    closes.index = closes.index.strftime("%Y-%m-%d").rename("date")
    closes.to_csv(path)
    print(f"{ticker}: {len(closes)} days saved")


def download_fred(series_id, folder, refresh=False):
    """Save one FRED series, skipping it if already saved."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file_name(series_id)
    if path.exists() and not refresh:
        return
    params = {"series_id": series_id, "api_key": fred_key(), "file_type": "json"}
    # The request address holds the key, so no message below repeats it, and
    # "from None" stops the original error (which quotes it) being shown.
    try:
        response = requests.get(FRED_URL, params=params, timeout=120)
    except requests.RequestException as error:
        raise RuntimeError(
            f"FRED {series_id} request failed ({type(error).__name__})"
        ) from None
    if response.status_code != 200:
        try:
            reason = response.json().get("error_message", "")
        except ValueError:  # an error page that is not JSON
            reason = "no error message in the reply"
        raise RuntimeError(
            f"FRED {series_id} failed ({response.status_code}): {reason}"
        )
    table = pd.DataFrame(response.json()["observations"])[["date", "value"]]
    # FRED marks holidays with a full stop instead of a number.
    table = table[table["value"] != "."]
    table.to_csv(path, index=False)
    print(f"{series_id}: {len(table)} days saved")


def discount_to_continuous(d_percent, days=91):
    """Turn a bill discount yield in percent into a continuously compounded rate."""
    price = 1 - d_percent / 100 * days / 360
    return -np.log(price) / (days / 365)


def read_series(folder, name, column):
    """One saved series, as stored: duplicates and gaps are kept for the checks."""
    table = pd.read_csv(Path(folder) / file_name(name), parse_dates=["date"])
    return pd.to_numeric(table.set_index("date")[column])


def load_raw(folder):
    """The three saved series before any cleaning: rate in percent, VIX in points."""
    settings = config.load_config()
    raw = {
        "spot": read_series(folder, settings["tickers"]["spot"], "close"),
        "vix": read_series(folder, settings["tickers"]["vix"], "close"),
        "rate": read_series(folder, settings["fred_series"], "value"),
    }
    # FRED sends the series up to today; cutting at the sample end keeps reruns equal.
    end = pd.Timestamp(settings["sample"]["end"])
    return {name: series[series.index <= end] for name, series in raw.items()}


def load_market(folder):
    """Spot, VIX (decimal) and continuous rate on the dates spot and VIX share."""
    raw = load_raw(folder)
    spot = raw["spot"].sort_index()
    vix = raw["vix"].sort_index()
    spot = spot[~spot.index.duplicated()]
    vix = vix[~vix.index.duplicated()]
    # Holidays differ between the three sources, so only common dates are kept.
    dates = spot.dropna().index.intersection(vix.dropna().index)
    rate = raw["rate"].sort_index()
    rate = rate[~rate.index.duplicated()]
    # A missing rate is carried forward, since the last bill rate still stands.
    rate = rate.reindex(rate.index.union(dates)).ffill(limit=FILL_LIMIT)
    market = pd.DataFrame(
        {
            "spot": spot.reindex(dates),
            "vix": vix.reindex(dates) / 100,
            "rate": discount_to_continuous(rate.reindex(dates)),
        }
    )
    return market.dropna()


def series_lines(name, series, unit):
    """Report lines for one raw series."""
    return [
        f"{name} ({unit})",
        f"  range: {series.index.min().date()} to {series.index.max().date()}",
        f"  rows: {len(series)}",
        f"  missing values: {int(series.isna().sum())}",
        f"  duplicate dates: {int(series.index.duplicated().sum())}",
        f"  non-positive values: {int((series <= 0).sum())}",
    ]


def quality_report(raw, market):
    """Plain-text summary of gaps, duplicates and odd moves in the raw data."""
    lines = ["Data quality checks", ""]
    units = {"spot": "index level", "vix": "index points", "rate": "discount yield, %"}
    for name, series in raw.items():
        lines += series_lines(name, series, units[name]) + [""]

    spot = raw["spot"].sort_index().dropna()
    vix = raw["vix"].sort_index().dropna()
    repeated = sorted(
        {
            str(date.date())
            for series in raw.values()
            for date in series.index[series.index.duplicated()]
        }
    )
    lines.append("Duplicate dates: " + (", ".join(repeated) or "none"))

    # Duplicates are dropped here so that they do not show up as zero moves.
    spot = spot[~spot.index.duplicated()]
    vix = vix[~vix.index.duplicated()]
    moves = np.log(spot).diff().dropna()
    moves = moves[moves.abs() > JUMP_LIMIT]
    lines.append(f"Spot one-day log change above {JUMP_LIMIT}: {len(moves)}")
    lines += [f"  {date.date()}: {move:+.3f}" for date, move in moves.items()]
    jumps = vix.diff().dropna()
    jumps = jumps[jumps.abs() > VIX_LIMIT]
    lines.append(f"VIX one-day change above {VIX_LIMIT} points: {len(jumps)}")
    lines += [f"  {date.date()}: {jump:+.2f}" for date, jump in jumps.items()]
    lines += ["", f"Common dates: {len(market)}"]
    lines.append(
        f"Common range: {market.index.min().date()} to {market.index.max().date()}"
    )
    return "\n".join(lines) + "\n"

# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""One-day VaR and expected shortfall for the book, four ways, plus delta-gamma."""

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from options_risk_monitor.book import leg_values

BUMP = 1e-3  # size of the bumps used for the sensitivities
MIN_DF = 2.5  # the t variance needs df > 2, so stay clear of it


def changes(market):
    """Daily log change in spot and absolute change in VIX (decimal), by date t."""
    out = pd.DataFrame(
        {
            "dlog_spot": np.log(market["spot"]).diff(),
            "dvix": market["vix"].diff(),
        }
    )
    return out.iloc[1:]


def window(changes, end_date, n):
    """The last n rows of changes up to and including end_date."""
    rows = changes[changes.index <= end_date]
    if len(rows) < n:
        raise ValueError(f"Only {len(rows)} rows up to {end_date}, need {n}")
    return rows.iloc[-n:]


def revalue(legs, row, dlog_spot, dvix, settings, elapsed_days=1):
    """Full-revaluation book P&L per scenario, including elapsed_days of decay."""
    spot, vix, rate = row["spot"], row["vix"], row["rate"]
    base = leg_values(legs, spot, vix, rate, 0, settings).sum()
    new_spot = spot * np.exp(np.asarray(dlog_spot, dtype=float))
    new_vix = np.maximum(
        vix + np.asarray(dvix, dtype=float), settings["risk"]["vix_floor"]
    )
    after = leg_values(legs, new_spot, new_vix, rate, elapsed_days, settings).sum(
        axis=1
    )
    return after - base


def sensitivities(legs, row, settings, elapsed_days=1):
    """Theta, delta, gamma and vega of the book by bump-and-reprice.

    The analytic Greeks are not used because the skew is tied to moneyness:
    a spot move also moves each leg's vol, and only a reprice captures that.
    Delta and gamma are per unit of log spot move, vega per 1.00 of VIX.
    """

    def pnl(x, v):
        return revalue(legs, row, np.array([x]), np.array([v]), settings, elapsed_days)[
            0
        ]

    theta = pnl(0.0, 0.0)
    delta = (pnl(BUMP, 0.0) - pnl(-BUMP, 0.0)) / (2 * BUMP)
    gamma = (pnl(BUMP, 0.0) - 2 * theta + pnl(-BUMP, 0.0)) / BUMP**2
    vega = (pnl(0.0, BUMP) - pnl(0.0, -BUMP)) / (2 * BUMP)
    return {"theta": theta, "delta": delta, "gamma": gamma, "vega": vega}


def delta_gamma(sens, dlog_spot, dvix):
    """Second-order P&L in spot and first-order in VIX.

    The cross term (vanna) and the second-order VIX term (volga) are left out
    on purpose, to see how far a simple Greek approximation gets.
    """
    x = np.asarray(dlog_spot, dtype=float)
    v = np.asarray(dvix, dtype=float)
    return (
        sens["theta"]
        + sens["delta"] * x
        + 0.5 * sens["gamma"] * x**2
        + sens["vega"] * v
    )


def var_es(pnl, var_level=0.99, es_level=0.975):
    """VaR and ES as positive losses, from the empirical distribution of losses.

    The "lower" quantile always returns an observed loss, so the figure is a
    loss that actually occurred in the sample.
    """
    losses = -np.asarray(pnl, dtype=float)
    var = np.quantile(losses, var_level, method="lower")
    cut = np.quantile(losses, es_level, method="lower")
    return var, losses[losses >= cut].mean()


def historical(legs, row, win, settings, elapsed_days=1):
    """Full revaluation under each change in the window."""
    return revalue(
        legs,
        row,
        win["dlog_spot"].to_numpy(),
        win["dvix"].to_numpy(),
        settings,
        elapsed_days,
    )


def linear_pnl(sens, win):
    """Theta plus delta and vega applied to each change in the window."""
    return (
        sens["theta"]
        + sens["delta"] * win["dlog_spot"].to_numpy()
        + sens["vega"] * win["dvix"].to_numpy()
    )


def _linear_sd(sens, win):
    """Standard deviation of the delta-vega P&L, from the window covariance."""
    g = np.array([sens["delta"], sens["vega"]])
    cov = np.cov(win[["dlog_spot", "dvix"]].to_numpy(), rowvar=False)
    return np.sqrt(g @ cov @ g)


def parametric_normal(sens, win, var_level, es_level):
    """Normal VaR and ES of the linear P&L, with zero-mean changes."""
    sd = _linear_sd(sens, win)
    var = norm.ppf(var_level) * sd - sens["theta"]
    es = sd * norm.pdf(norm.ppf(es_level)) / (1 - es_level) - sens["theta"]
    return var, es


def parametric_t(sens, win, var_level, es_level):
    """Student-t VaR and ES of the linear P&L, with the same variance as the normal."""
    sd = _linear_sd(sens, win)
    df = t.fit(linear_pnl(sens, win) - sens["theta"], floc=0)[0]
    df = max(df, MIN_DF)
    # A t with df degrees of freedom has variance scale^2 df/(df-2).
    scale = sd * np.sqrt((df - 2) / df)
    var = scale * t.ppf(var_level, df) - sens["theta"]
    q = t.ppf(es_level, df)
    es = scale * t.pdf(q, df) / (1 - es_level) * (df + q**2) / (df - 1) - sens["theta"]
    return var, es


def simulate_changes(win, n_paths, seed):
    """Zero-mean bivariate normal draws with the window covariance."""
    cov = np.cov(win[["dlog_spot", "dvix"]].to_numpy(), rowvar=False)
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal([0.0, 0.0], cov, size=n_paths)
    return pd.DataFrame(draws, columns=["dlog_spot", "dvix"])


def monte_carlo(legs, row, win, settings, n_paths, seed):
    """Full revaluation under simulated normal changes."""
    draws = simulate_changes(win, n_paths, seed)
    return historical(legs, row, draws, settings)

# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Stress tests: a spot and VIX grid and replays of past episodes on today's book."""

import numpy as np
import pandas as pd

from options_risk_monitor import risk


def grid(legs, row, settings, spot_moves, vol_shocks):
    """Book P&L over spot moves (fractions) and VIX shocks (points), one day of decay.

    Rows are the VIX shocks and columns the spot moves in per cent.
    """
    moves = np.asarray(spot_moves, dtype=float)
    out = pd.DataFrame(
        index=pd.Index(list(vol_shocks), name="vix_shock_points"),
        columns=pd.Index(np.round(100 * moves, 6), name="spot_move_pct"),
        dtype=float,
    )
    for shock in vol_shocks:
        # One revaluation per row: every spot move at the same VIX shock.
        out.loc[shock] = risk.revalue(
            legs, row, np.log(1 + moves), shock / 100, settings
        )
    return out


def replay(legs, market, row, settings, windows):
    """Apply each window's start-to-end move in spot and VIX to today's book."""
    rows = []
    for window in windows:
        for key in ("start", "end"):
            if pd.Timestamp(window[key]) not in market.index:
                raise ValueError(
                    f"{window['name']}: {key} date {window[key]} is not a trading day"
                )
        start = market.loc[pd.Timestamp(window["start"])]
        end = market.loc[pd.Timestamp(window["end"])]
        dlog_spot = np.log(end["spot"] / start["spot"])
        dvix = end["vix"] - start["vix"]
        rows.append(
            {
                "name": window["name"],
                "start": window["start"],
                "end": window["end"],
                "spot_move_pct": 100 * (np.exp(dlog_spot) - 1),
                "vix_change_pts": 100 * dvix,
                "pnl": risk.revalue(legs, row, dlog_spot, dvix, settings)[0],
            }
        )
    return pd.DataFrame(rows)


def worst_by_position(legs, row, settings, spot_moves, vol_shocks, replays):
    """Worst P&L of each structure over every grid cell and every replay."""
    # Each scenario is (label, dlog_spot, dvix).
    scenarios = []
    for shock in vol_shocks:
        for move in spot_moves:
            label = f"spot {100 * move:+.0f}%, VIX {shock:+.0f} pts"
            scenarios.append((label, np.log(1 + move), shock / 100))
    for _, r in replays.iterrows():
        label = f"replay {r['name']}"
        scenarios.append(
            (label, np.log(1 + r["spot_move_pct"] / 100), r["vix_change_pts"] / 100)
        )
    labels = [s[0] for s in scenarios]
    dlog_spot = np.array([s[1] for s in scenarios])
    dvix = np.array([s[2] for s in scenarios])

    rows = {}
    for name, group in legs.groupby("structure", sort=False):
        pnl = risk.revalue(group, row, dlog_spot, dvix, settings)
        worst = pnl.argmin()
        rows[name] = {"worst_pnl": pnl[worst], "scenario": labels[worst]}
    out = pd.DataFrame(rows).T
    out["worst_pnl"] = out["worst_pnl"].astype(float)
    out.index.name = "structure"
    return out

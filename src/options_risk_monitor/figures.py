# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Figures for the report."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from options_risk_monitor import style

SHADE = "#E6E3DE"  # crisis windows on the back-test chart
SHADE_PAD_DAYS = 15  # trading days added either side of a window when shading


def delta_gamma_figure(move, full, approx, var_full, var_approx, var_level):
    """Scatter of full-revaluation and delta-gamma P&L against the spot move."""
    style.use_style()
    fig, ax = plt.subplots()
    x = 100 * np.asarray(move)
    # Rasterised so that the PDF stays small.
    ax.scatter(
        x,
        np.asarray(approx) / 1000,
        s=4,
        color=style.GREY,
        linewidths=0,
        rasterized=True,
    )
    ax.scatter(
        x,
        np.asarray(full) / 1000,
        s=4,
        color=style.BLUE,
        linewidths=0,
        rasterized=True,
    )

    level = style.percent(var_level)
    # VaR lines are drawn at the loss, so they sit below zero on a P&L axis.
    ax.axhline(-var_full / 1000, color=style.RED, linewidth=0.8)
    ax.axhline(-var_approx / 1000, color=style.GREY, linewidth=0.8, linestyle="--")
    # Labels sit at the empty right-hand side, either side of the two lines.
    right = ax.get_xlim()[1]
    ax.text(
        right,
        -var_full / 1000,
        f"{level} VaR, full ",
        color=style.RED,
        ha="right",
        va="bottom",
    )
    ax.text(
        right,
        -var_approx / 1000,
        f"{level} VaR, delta-gamma ",
        color=style.GREY,
        ha="right",
        va="top",
    )
    ax.text(
        0.98,
        0.50,
        "Full revaluation",
        color=style.BLUE,
        transform=ax.transAxes,
        ha="right",
    )
    ax.text(
        0.98, 0.43, "Delta-gamma", color=style.GREY, transform=ax.transAxes, ha="right"
    )
    ax.set_xlabel("Log spot move (%)")
    ax.set_ylabel("Book P&L ($ thousands)")
    ax.set_title("Full revaluation and delta-gamma P&L, one day")
    style.save_figure(fig, "delta_gamma")
    plt.close(fig)


def stress_grid_figure(grid):
    """Heatmap of book P&L over spot moves and VIX shocks, symmetric about zero."""
    style.use_style()
    fig, ax = plt.subplots()
    values = grid.to_numpy() / 1000
    # The same limit either side of zero, so a small gain is not drawn as strongly
    # as a large loss. The floor of 1 only guards a grid of zeros.
    limit = max(np.abs(values).max(), 1)
    norm = Normalize(vmin=-limit, vmax=limit)
    ax.imshow(values, cmap=style.DIVERGING, norm=norm, aspect="auto")
    ax.grid(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            # White text on the strongest colours, dark text elsewhere.
            strong = abs(norm(values[i, j]) - 0.5) > 0.35
            ax.text(
                j,
                i,
                f"{values[i, j]:,.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if strong else style.INK,
            )
    ax.set_xticks(range(grid.shape[1]), [f"{c:+.0f}" for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"{r:+d}" for r in grid.index])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Spot move (%)")
    ax.set_ylabel("VIX shock (points)")
    ax.set_title("Book P&L under spot and VIX shocks, one day ($ thousands)")
    style.save_figure(fig, "stress_grid")
    plt.close(fig)


def scale_to_last(bt, last_spot):
    """Factor that rescales each day's P&L to the index level on the last date."""
    return last_spot / bt["spot_prev"] / 1000  # also converts to $ thousands


def padded_span(dates, start, end, pad=SHADE_PAD_DAYS):
    """First and last date of a window widened by pad trading days each side."""
    first = dates.searchsorted(pd.Timestamp(start))
    last = dates.searchsorted(pd.Timestamp(end), side="right") - 1
    return dates[max(first - pad, 0)], dates[min(last + pad, len(dates) - 1)]


def backtest_figure(bt, windows, last_date, last_spot, var_level):
    """Daily P&L against the historical VaR, exceptions marked, crises shaded."""
    style.use_style()
    fig, ax = plt.subplots()
    # The book is re-struck at the same moneyness each day and Black-Scholes is
    # homogeneous in spot and strike, so P&L scales with the index level.
    scale = scale_to_last(bt, last_spot)
    pnl = bt["pnl"] * scale
    var = -bt["var_hist"] * scale
    # A window of a few days is thinner than a pixel on a 35-year axis, so each
    # one is shaded from 15 trading days before its start to 15 after its end.
    # Labels sit on a band above the plot, on two alternating levels so that
    # windows close in time do not overlap; any number of windows works.
    for i, window in enumerate(windows):
        first, last = padded_span(bt.index, window["start"], window["end"])
        ax.axvspan(first, last, color=SHADE, linewidth=0)
        middle = first + (last - first) / 2
        height = 1.02 + 0.06 * (i % 2)
        # A short stem ties each label to its band.
        ax.plot(
            [middle, middle],
            [1.0, height],
            color=style.GREY,
            linewidth=0.5,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
        ax.text(
            middle,
            height,
            window["name"],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=style.GREY,
        )
    ax.scatter(
        bt.index,
        pnl,
        s=2,
        color=style.GREY,
        linewidths=0,
        rasterized=True,
        label="Daily P&L",
    )
    level = style.percent(var_level)
    ax.plot(
        bt.index, var, color=style.BLUE, linewidth=0.8, label=f"{level} historical VaR"
    )
    hit = bt["exception_hist"]
    ax.scatter(
        bt.index[hit],
        pnl[hit],
        s=22,
        marker="v",
        color=style.RED,
        linewidths=0,
        label=f"Exception ({hit.sum()})",
        zorder=3,
    )
    ax.legend(loc="lower left", markerscale=1.5)
    last = last_date
    ax.set_xlabel("Date")
    ax.set_ylabel(
        f"P&L, $ thousands (scaled to the {last.day} {last:%b %Y} index level)"
    )
    ax.set_title(f"Daily P&L against one-day {level} historical VaR", pad=28)
    style.save_figure(fig, "var_backtest")
    plt.close(fig)


def limit_utilisation_figure(table, last_date, var_level):
    """Utilisation of each limit over time, four panels sharing the date axis."""
    style.use_style()
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 6.5))
    names = ["Net delta", "Gamma", "Vega", f"{style.percent(var_level)} VaR"]
    for ax, measure, name in zip(
        axes, ["delta", "gamma", "vega", "var"], names, strict=True
    ):
        used = 100 * table[f"{measure}_utilisation"]
        ax.axhline(80, color=style.GREY, linewidth=0.6)
        ax.axhline(100, color=style.RED, linewidth=0.6)
        ax.plot(table.index, used, color=style.BLUE, linewidth=0.6, rasterized=True)
        breach = table[f"{measure}_status"] == "breach"
        ax.scatter(
            table.index[breach],
            used[breach],
            s=8,
            marker="D",
            color=style.RED,
            linewidths=0,
            zorder=3,
            rasterized=True,
        )
        ax.set_ylim(bottom=0)
        ax.set_ylabel("% of limit")
        ax.set_title(name, fontsize=10)
    axes[0].text(
        1.0,
        80,
        " 80%",
        color=style.GREY,
        fontsize=8,
        va="center",
        transform=axes[0].get_yaxis_transform(),
    )
    axes[0].text(
        1.0,
        100,
        " 100%",
        color=style.RED,
        fontsize=8,
        va="center",
        transform=axes[0].get_yaxis_transform(),
    )
    axes[-1].set_xlim(table.index[0], table.index[-1])
    axes[-1].set_xlabel("Date")
    fig.suptitle(
        "Limit utilisation of the constant-structure book, scaled to the "
        f"{last_date.day} {last_date:%b %Y} index level",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight=600,
    )
    style.save_figure(fig, "limit_utilisation")
    plt.close(fig)

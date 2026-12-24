# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""One-page A4 morning report, drawn with matplotlib in the project style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from options_risk_monitor import style

PAGE_W, PAGE_H = 8.27, 11.69  # A4 in inches
LEFT, RIGHT = 0.75, PAGE_W - 0.75
MID = 4.35  # left edge of the right-hand column in the two-column section
ROW = 0.24  # row height of every table
MEASURE_LABELS = {
    "delta": "Net delta, $ per 1% spot move",
    "gamma": "Gamma, $ of delta per 1% move",
    "vega": "Vega, $ per vol point",
    "var": "{level} one-day VaR, $",
}
METHOD_LABELS = {
    "historical": "Historical",
    "normal": "Normal",
    "student_t": "Student-t",
    "monte_carlo": "Monte Carlo",
}
SOURCE = (
    "Sources: Yahoo Finance index and VIX closes; FRED series DTB3 (3-month Treasury "
    "bill). Produced by scripts/run_all.py."
)


def worst_results(points, replays, n=5):
    """The worst grid cell and every replay, ranked by P&L, n at most.

    Neighbouring grid cells lose almost the same, so only the worst cell is kept
    and the list shows scenarios that differ from each other.
    """
    shock, move = np.unravel_index(points.to_numpy().argmin(), points.shape)
    shock, move = points.index[shock], points.columns[move]
    rows = [
        (f"Spot {move:+.0f}%, VIX {shock:+.0f} pts (grid)", points.loc[shock, move])
    ]
    rows += [(f"Replay {r['name']}", r["pnl"]) for _, r in replays.iterrows()]
    table = pd.DataFrame(rows, columns=["scenario", "pnl"])
    return table.nsmallest(n, "pnl").reset_index(drop=True)


def money(x):
    """Whole dollars with a leading minus for losses."""
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.0f}"


def _rule(ax, y, x0=LEFT, x1=RIGHT, color=style.GREY, lw=0.5):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt")


def _header(ax, y, cells):
    """Column captions in grey over a thin rule; cells are (x, text, alignment)."""
    for x, text, align in cells:
        ax.text(x, y, text, fontsize=8.5, color=style.GREY, ha=align, va="baseline")


def measure_label(measure, level):
    """Row or panel caption for a limited measure; level is the VaR confidence."""
    return MEASURE_LABELS[measure].format(level=style.percent(level))


def _limits_table(ax, y, data):
    """Book value and the four limited measures, with status never by colour alone."""
    cols = {"value": 4.55, "limit": 5.55, "used": 6.45, "status": 6.62}
    _header(
        ax,
        y,
        [
            (LEFT, "Measure", "left"),
            (cols["value"], "Value", "right"),
            (cols["limit"], "Limit", "right"),
            (cols["used"], "Used", "right"),
            (cols["status"] + 0.17, "Status", "left"),
        ],
    )
    _rule(ax, y - 0.08)
    y -= ROW + 0.04
    ax.text(LEFT, y, "Book value, $", fontsize=9.5, va="baseline")
    ax.text(
        cols["value"],
        y,
        money(data["book_value"]),
        fontsize=9.5,
        ha="right",
        va="baseline",
    )
    for measure, row in data["limits"].iterrows():
        y -= ROW
        ax.text(
            LEFT,
            y,
            measure_label(measure, data["var_level"]),
            fontsize=9.5,
            va="baseline",
        )
        value = f"{row['value']:,.0f}"
        ax.text(cols["value"], y, value, fontsize=9.5, ha="right", va="baseline")
        ax.text(
            cols["limit"],
            y,
            f"{row['limit']:,.0f}",
            fontsize=9.5,
            ha="right",
            va="baseline",
        )
        ax.text(
            cols["used"],
            y,
            f"{row['utilisation_pct']:.0f}%",
            fontsize=9.5,
            ha="right",
            va="baseline",
        )
        state = row["status"]
        # Breach is red text and a diamond, warning is ink with a circle: the
        # marker shape carries the status without colour.
        colour = style.RED if state == "breach" else style.INK
        marker = {"breach": "D", "warning": "o"}.get(state)
        if marker:
            ax.plot(
                [cols["status"] + 0.05],
                [y + 0.035],
                marker=marker,
                markersize=4,
                color=colour,
                markeredgewidth=0,
            )
        ax.text(
            cols["status"] + 0.17,
            y,
            state.capitalize(),
            fontsize=9.5,
            color=colour,
            fontweight=600 if state == "breach" else 400,
            va="baseline",
        )
    return y


def _var_table(ax, y, data):
    var_today = data["var_today"]
    _header(
        ax,
        y,
        [
            (LEFT, "Method", "left"),
            (3.0, f"VaR {style.percent(data['var_level'])}", "right"),
            (3.85, f"ES {style.percent(data['es_level'])}", "right"),
        ],
    )
    _rule(ax, y - 0.08, LEFT, 3.95)
    y -= ROW + 0.04
    for method, row in var_today.iterrows():
        ax.text(LEFT, y, METHOD_LABELS.get(method, method), fontsize=9.5, va="baseline")
        ax.text(3.0, y, money(row["var_99"]), fontsize=9.5, ha="right", va="baseline")
        ax.text(3.85, y, money(row["es_975"]), fontsize=9.5, ha="right", va="baseline")
        y -= ROW
    return y


def _stress_table(ax, y, stress):
    _header(ax, y, [(MID, "Scenario", "left"), (RIGHT, "P&L", "right")])
    _rule(ax, y - 0.08, MID, RIGHT)
    y -= ROW + 0.04
    for _, row in stress.iterrows():
        ax.text(MID, y, row["scenario"], fontsize=9.5, va="baseline")
        ax.text(RIGHT, y, money(row["pnl"]), fontsize=9.5, ha="right", va="baseline")
        y -= ROW
    return y


def _position_table(ax, y, by_position):
    _header(
        ax,
        y,
        [
            (LEFT, "Structure", "left"),
            (3.0, "Worst P&L", "right"),
            (3.4, "Scenario", "left"),
        ],
    )
    _rule(ax, y - 0.08)
    y -= ROW + 0.04
    for structure, row in by_position.iterrows():
        ax.text(LEFT, y, structure.capitalize(), fontsize=9.5, va="baseline")
        ax.text(
            3.0, y, money(row["worst_pnl"]), fontsize=9.5, ha="right", va="baseline"
        )
        ax.text(
            3.4,
            y,
            row["scenario"][0].upper() + row["scenario"][1:],
            fontsize=9.5,
            va="baseline",
        )
        y -= ROW
    return y


def _utilisation_panels(fig, bottom, height, utilisation, var_level):
    """Four small panels, one per limit, utilisation over the last 250 days."""
    gap = 0.22
    width = (RIGHT - LEFT - 3 * gap) / 4
    last = utilisation.iloc[-250:]
    # One y range for all four panels so they read against the same lines.
    top = max(120, 100 * last.to_numpy().max() * 1.05)
    for i, measure in enumerate(["delta", "gamma", "vega", "var"]):
        x0 = LEFT + i * (width + gap)
        ax = fig.add_axes(
            [x0 / PAGE_W, bottom / PAGE_H, width / PAGE_W, height / PAGE_H]
        )
        used = 100 * last[measure]
        ax.axhline(80, color=style.GREY, lw=0.6)
        ax.axhline(100, color=style.RED, lw=0.6)
        ax.plot(last.index, used, color=style.BLUE, lw=1.0)
        breach = used >= 100
        ax.scatter(
            last.index[breach],
            used[breach],
            s=8,
            marker="D",
            color=style.RED,
            linewidths=0,
            zorder=3,
        )
        ax.set_ylim(0, top)
        ax.set_xlim(last.index[0], last.index[-1])
        ax.set_xticks([last.index[0], last.index[-1]])
        ax.set_xticklabels(
            [f"{d:%b %Y}" for d in (last.index[0], last.index[-1])], fontsize=7.5
        )
        # Keep the end labels inside the panel so neighbours do not collide.
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        ax.tick_params(axis="y", labelsize=7.5, length=2)
        ax.tick_params(axis="x", length=2)
        if i > 0:
            ax.set_yticklabels([])
        ax.set_title(
            measure_label(measure, var_level).split(",")[0],
            fontsize=9,
            loc="left",
            pad=4,
        )


def build(path, data):
    """Draw the page, save the PDF at path and a 200 dpi PNG beside it."""
    style.use_style()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    fig.set_layout_engine("none")  # axes are placed by hand
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(0, PAGE_H)
    ax.axis("off")

    date = pd.Timestamp(data["date"])
    ax.text(
        LEFT,
        10.95,
        "Options risk monitor: morning report",
        fontsize=19,
        fontweight=600,
        va="baseline",
    )
    ax.text(
        LEFT,
        10.62,
        f"As of {date.day} {date:%B %Y}   |   S&P 500 {data['spot']:,.2f}"
        f"   |   VIX {100 * data['vix']:.2f}"
        f"   |   3-month rate {100 * data['rate']:.2f}%",
        fontsize=10.5,
        va="baseline",
    )
    ax.text(
        LEFT,
        10.38,
        "The book is hypothetical; no real positions are held.",
        fontsize=9,
        color=style.GREY,
        va="baseline",
    )
    _rule(ax, 10.2, color=style.INK, lw=0.8)

    ax.text(LEFT, 9.85, "Book value and limits", fontsize=11, fontweight=600)
    y = _limits_table(ax, 9.58, data)

    top = y - 0.5
    ax.text(LEFT, top, "VaR and expected shortfall", fontsize=11, fontweight=600)
    ax.text(MID, top, "Worst stress scenarios", fontsize=11, fontweight=600)
    y_var = _var_table(ax, top - 0.27, data)
    y_stress = _stress_table(ax, top - 0.27, data["stress"])

    top = min(y_var, y_stress) - 0.3
    ax.text(LEFT, top, "Worst scenario per position", fontsize=11, fontweight=600)
    y = _position_table(ax, top - 0.27, data["by_position"])

    top = y - 0.3
    ax.text(
        LEFT,
        top,
        "Limit utilisation, last 250 trading days (% of limit)",
        fontsize=11,
        fontweight=600,
    )
    _utilisation_panels(
        fig, 1.35, top - 0.55 - 1.35, data["utilisation"], data["var_level"]
    )
    ax.text(
        LEFT,
        1.0,
        "Grey line: 80% warning. Red line: 100% limit; diamonds mark days in breach.",
        fontsize=8.5,
        color=style.GREY,
        va="baseline",
    )
    _rule(ax, 0.8)
    ax.text(LEFT, 0.6, SOURCE, fontsize=8, color=style.GREY, va="baseline")

    fig.savefig(
        path,
        metadata={
            "Author": style.AUTHOR,
            "Creator": style.AUTHOR,
            "Producer": None,
            "CreationDate": None,
        },
    )
    fig.savefig(
        path.with_suffix(".png"),
        dpi=200,
        metadata={"Author": style.AUTHOR, "Software": None},
        pil_kwargs={"compress_level": style.PNG_COMPRESSION},
    )
    plt.close(fig)

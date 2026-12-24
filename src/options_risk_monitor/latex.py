# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Report tables, number macros and the README results block, read from the CSVs."""

import re
from pathlib import Path

import pandas as pd

from options_risk_monitor.style import percent

START = "<!-- results:start -->"
END = "<!-- results:end -->"
CSV_NAMES = [
    "var_today",
    "book_today",
    "delta_gamma_error",
    "backtest_summary",
    "backtest_by_period",
    "backtest_by_gap",
    "backtest_by_year",
    "stress_grid",
    "stress_replay",
    "stress_worst",
    "limits_today",
    "limits_summary",
]
METHOD_NAMES = {
    "historical": "Historical",
    "hist": "Historical",
    "normal": "Normal",
    "student_t": "Student-t",
    "t": "Student-t",
    "monte_carlo": "Monte Carlo",
}
MEASURE_NAMES = {"delta": "Delta", "gamma": "Gamma", "vega": "Vega", "var": "VaR"}


def dollars(x):
    """Whole dollars with thousands separators."""
    return f"{x:,.0f}"


def tex_number(x, digits=0):
    """A number for LaTeX text, with a proper minus sign."""
    text = f"{x:,.{digits}f}"
    return text.replace("-", "$-$")


def money(x):
    """A dollar amount for LaTeX text, with the minus sign before the dollar."""
    sign = "$-$" if x < 0 else ""
    return f"{sign}\\${abs(x):,.0f}"


def pvalue(p):
    """A p-value to four places; anything smaller is shown as a bound."""
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def long_date(value):
    """A date as '30 November 2026'."""
    day = pd.Timestamp(value)
    return f"{day.day} {day:%B %Y}"


def short_date(value):
    """A date as '30 Nov 2026'."""
    day = pd.Timestamp(value)
    return f"{day.day} {day:%b %Y}"


def escape(text):
    """Escape the characters that LaTeX treats as commands."""
    for char in "&%$#_":
        text = text.replace(char, "\\" + char)
    return re.sub(r"(?<![\w$])-(?=\d)", "$-$", text)


def tabular(header, rows, align):
    """A booktabs tabular; cells must already be LaTeX text."""
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def markdown_table(header, rows, align):
    """A GitHub markdown table; align holds 'l' or 'r' per column."""
    rule = ["|:---" if a == "l" else "|---:" for a in align]
    lines = ["| " + " | ".join(header) + " |", "".join(rule) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def newcommands(values):
    """One \\newcommand per entry; LaTeX macro names may hold letters only."""
    lines = []
    for name, value in values.items():
        if not name.isalpha():
            raise ValueError(f"Macro name {name!r} must hold letters only")
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def replace_block(text, block):
    """Put block between the results markers, keeping everything else."""
    if START not in text or END not in text:
        raise ValueError("The README needs both results markers")
    head = text[: text.index(START) + len(START)]
    tail = text[text.index(END) :]
    return head + "\n" + block + tail


def load_tables(folder):
    """Read every CSV the write-up uses, indexed by its first column."""
    return {
        name: pd.read_csv(Path(folder) / f"{name}.csv", index_col=0)
        for name in CSV_NAMES
    }


def readme_block(tables, levels):
    """Two short markdown tables: today's VaR and ES, and the back-test."""
    var, es = (percent(level) for level in levels)
    today = tables["var_today"]
    first = today.iloc[0]
    rows = [
        [METHOD_NAMES[m], dollars(r["var_99"]), dollars(r["es_975"])]
        for m, r in today.iterrows()
    ]
    summary = tables["backtest_summary"]
    head = summary.iloc[0]
    tests = [
        [
            METHOD_NAMES[m],
            str(r["exceptions"]),
            f"{r['expected_exceptions']:.1f}",
            pvalue(r["kupiec_pvalue"]),
            pvalue(r["christoffersen_pvalue"]),
            r["zone_last_250"],
            f"{100 * r['share_red']:.1f}%",
        ]
        for m, r in summary.iterrows()
    ]
    return (
        f"One-day risk of the book as struck at the close of {long_date(first['date'])}"
        f" (S&P 500 {first['spot']:,.2f}, VIX {100 * first['vix']:.2f}):\n\n"
        + markdown_table(["Method", f"{var} VaR ($)", f"{es} ES ($)"], rows, "lrr")
        + f"\n\nBack-test of the one-day {var} VaR over {head['observations']:,}"
        f" trading days, {long_date(head['first_date'])} to"
        f" {long_date(head['last_date'])}:\n\n"
        + markdown_table(
            [
                "Method",
                "Exceptions",
                "Expected",
                "Kupiec p",
                "Christoffersen p",
                "Basel zone, last 250 days",
                "Red-zone 250-day windows",
            ],
            tests,
            "lrrrrlr",
        )
        + "\n"
    )


def book_table(book):
    """The legs of the book, one row each."""
    rows = [
        [
            leg.structure.capitalize(),
            leg.kind,
            f"{100 * leg.moneyness:.0f}",
            str(leg.days),
            tex_number(leg.quantity),
        ]
        for leg in book.itertuples()
    ]
    header = ["Structure", "Option", "Strike (\\% of spot)", "Days", "Contracts"]
    return tabular(header, rows, "llrrr")


def var_table(t, levels):
    var, es = (escape(percent(level)) for level in levels)
    rows = [
        [METHOD_NAMES[m], dollars(r["var_99"]), dollars(r["es_975"])]
        for m, r in t["var_today"].iterrows()
    ]
    return tabular(["Method", f"{var} VaR (\\$)", f"{es} ES (\\$)"], rows, "lrr")


def delta_gamma_table(t):
    rows = [
        [
            METHOD_NAMES[m],
            dollars(r["var_99_full"]),
            dollars(r["var_99_delta_gamma"]),
            tex_number(r["var_99_diff_pct"], 1),
            dollars(r["es_975_full"]),
            dollars(r["es_975_delta_gamma"]),
            tex_number(r["es_975_diff_pct"], 1),
            dollars(r["tail_mean_abs_error"]),
        ]
        for m, r in t["delta_gamma_error"].iterrows()
    ]
    header = [
        "Scenarios",
        "VaR, full",
        "VaR, $\\Delta\\Gamma$",
        "Gap (\\%)",
        "ES, full",
        "ES, $\\Delta\\Gamma$",
        "Gap (\\%)",
        "Tail error",
    ]
    return tabular(header, rows, "lrrrrrrr")


def backtest_table(t):
    rows = [
        [
            METHOD_NAMES[m],
            str(r["exceptions"]),
            f"{r['kupiec_lr']:.2f}",
            pvalue(r["kupiec_pvalue"]).replace("<", "$<$"),
            f"{r['christoffersen_lr']:.2f}",
            pvalue(r["christoffersen_pvalue"]).replace("<", "$<$"),
            r["zone_last_250"],
            f"{100 * r['share_red']:.1f}",
        ]
        for m, r in t["backtest_summary"].iterrows()
    ]
    header = [
        "Method",
        "Exceptions",
        "Kupiec LR",
        "$p$",
        "Christoffersen LR",
        "$p$",
        "Zone",
        "Red (\\%)",
    ]
    return tabular(header, rows, "lrrrrrlr")


def hist_rate(row):
    """Exception rate of the historical VaR in per cent, from a grouped row."""
    return f"{100 * row['exceptions_hist'] / row['days']:.2f}"


def exceptions_table(table, label):
    rows = [
        [
            escape(str(group)),
            f"{r['days']:,.0f}",
            f"{r['expected']:.1f}",
            f"{r['exceptions_hist']:.0f}",
            hist_rate(r),
            f"{r['exceptions_normal']:.0f}",
            f"{r['exceptions_t']:.0f}",
        ]
        for group, r in table.iterrows()
    ]
    header = [
        label,
        "Days",
        "Expected",
        "Historical",
        "Rate (\\%)",
        "Normal",
        "Student-t",
    ]
    return tabular(header, rows, "lrrrrrr")


def replay_table(t):
    rows = [
        [
            r["name"],
            short_date(r["start"]),
            short_date(r["end"]),
            tex_number(r["spot_move_pct"], 1),
            tex_number(r["vix_change_pts"], 1),
            tex_number(r["pnl"]),
        ]
        for _, r in t["stress_replay"].reset_index().iterrows()
    ]
    header = ["Window", "From", "To", "Spot (\\%)", "VIX (points)", "P\\&L (\\$)"]
    return tabular(header, rows, "lllrrr")


def worst_table(t):
    rows = [
        [s.capitalize(), tex_number(r["worst_pnl"]), escape(r["scenario"])]
        for s, r in t["stress_worst"].iterrows()
    ]
    return tabular(["Structure", "Worst P\\&L (\\$)", "Scenario"], rows, "lrl")


def limits_table(t):
    today, summary = t["limits_today"], t["limits_summary"]
    rows = [
        [
            MEASURE_NAMES[m],
            dollars(r["limit"]),
            tex_number(r["value"]),
            f"{r['utilisation_pct']:.1f}",
            r["status"],
            f"{100 * summary.loc[m, 'warning_share']:.1f}",
            f"{100 * summary.loc[m, 'breach_share']:.1f}",
            f"{summary.loc[m, 'worst_utilisation_pct']:.1f}",
        ]
        for m, r in today.iterrows()
    ]
    header = [
        "Measure",
        "Limit",
        "Today",
        "Used (\\%)",
        "Status",
        "Warning (\\%)",
        "Breach (\\%)",
        "Worst (\\%)",
    ]
    return tabular(header, rows, "lrrrlrrr")


def repriced_delta_used(book, lim_today):
    """Repriced delta as a percentage of the delta limit (set on analytic delta)."""
    used = 100 * abs(book["delta_repriced"]) / lim_today.loc["delta", "limit"]
    return f"{used:.1f}"


def macros(t):
    """Every number the report quotes in its text, as name to LaTeX text."""
    today = t["var_today"]
    book = t["book_today"]["value"]
    dg = t["delta_gamma_error"]
    bt = t["backtest_summary"]
    gaps = t["backtest_by_gap"]
    years = t["backtest_by_year"].sort_values("exceptions_hist", ascending=False)
    replays = t["stress_replay"].reset_index()
    worst_replay = replays.loc[replays["pnl"].idxmin()]
    grid = t["stress_grid"]
    worst_cell = grid.stack().idxmin()
    lim_today, lim_sum = t["limits_today"], t["limits_summary"]
    h = bt.loc["hist"]
    long_gap = gaps.iloc[-1]
    out = {
        "TodayDate": long_date(today["date"].iloc[0]),
        "TodaySpot": f"{today['spot'].iloc[0]:,.2f}",
        "TodayVIX": f"{100 * today['vix'].iloc[0]:.2f}",
        "TodayRate": f"{100 * today['rate'].iloc[0]:.2f}",
        "BookValue": money(book["book_value"]),
        "BookDelta": money(book["delta"]),
        "BookGamma": money(book["gamma"]),
        "BookVega": money(book["vega"]),
        "BookTheta": money(book["theta"]),
        "VIXSensitivity": money(book["vix_sensitivity"]),
        "RepricedDelta": money(book["delta_repriced"]),
        "RepricedDeltaUsed": repriced_delta_used(book, lim_today),
        "OneDayDecay": money(book["one_day_decay"]),
        "HistVaR": money(today.loc["historical", "var_99"]),
        "HistES": money(today.loc["historical", "es_975"]),
        "NormalVaR": money(today.loc["normal", "var_99"]),
        "TVaR": money(today.loc["student_t", "var_99"]),
        "MCVaR": money(today.loc["monte_carlo", "var_99"]),
        "DGHistVaR": money(dg.loc["historical", "var_99_delta_gamma"]),
        "DGHistGap": tex_number(dg.loc["historical", "var_99_diff_pct"], 1),
        "DGMCVaR": money(dg.loc["monte_carlo", "var_99_delta_gamma"]),
        "DGMCGap": tex_number(dg.loc["monte_carlo", "var_99_diff_pct"], 1),
        "DGHistTailError": money(dg.loc["historical", "tail_mean_abs_error"]),
        "DGMCTailError": money(dg.loc["monte_carlo", "tail_mean_abs_error"]),
        "BtDays": f"{h['observations']:,}",
        "BtStart": long_date(h["first_date"]),
        "BtEnd": long_date(h["last_date"]),
        "ExpectedExceptions": f"{h['expected_exceptions']:.1f}",
        "HistExceptions": str(h["exceptions"]),
        "HistRate": f"{100 * h['exception_rate']:.2f}",
        "KupiecLR": f"{h['kupiec_lr']:.2f}",
        "KupiecP": pvalue(h["kupiec_pvalue"]),
        "ChristoffersenLR": f"{h['christoffersen_lr']:.2f}",
        "ChristoffersenP": pvalue(h["christoffersen_pvalue"]),
        "HistZone": h["zone_last_250"],
        "HistShareRed": f"{100 * h['share_red']:.1f}",
        "HistShareYellow": f"{100 * h['share_yellow']:.1f}",
        "NegativeVaRDays": str(h["negative_var_days"]),
        "NormalExceptions": str(bt.loc["normal", "exceptions"]),
        "NormalRate": f"{100 * bt.loc['normal', 'exception_rate']:.2f}",
        "TExceptions": str(bt.loc["t", "exceptions"]),
        "TRate": f"{100 * bt.loc['t', 'exception_rate']:.2f}",
        "OneGapRate": hist_rate(gaps.iloc[0]),
        "LongGapDays": f"{long_gap['days']:.0f}",
        "LongGapExceptions": f"{long_gap['exceptions_hist']:.0f}",
        "LongGapRate": hist_rate(long_gap),
        "WorstYear": str(years.index[0]),
        "WorstYearExceptions": f"{years.iloc[0]['exceptions_hist']:.0f}",
        "SecondYear": str(years.index[1]),
        "SecondYearExceptions": f"{years.iloc[1]['exceptions_hist']:.0f}",
        "GridDecay": money(grid.loc[0, "0"]),
        "WorstCellLoss": money(-grid.loc[worst_cell]),
        "WorstCellSpot": tex_number(float(worst_cell[1])),
        "WorstCellVIX": tex_number(worst_cell[0]),
        "WorstReplay": worst_replay["name"],
        "WorstReplayLoss": money(-worst_replay["pnl"]),
        "WorstReplaySpot": tex_number(worst_replay["spot_move_pct"], 1),
        "WorstReplayVIX": f"{worst_replay['vix_change_pts']:.1f}",
        "StrangleWorstLoss": money(
            -t["stress_worst"].loc["short strangle", "worst_pnl"]
        ),
        "VaRLimit": money(lim_today.loc["var", "limit"]),
        "VaRStatus": lim_today.loc["var", "status"],
    }
    for m, name in MEASURE_NAMES.items():
        out[f"{name}Used"] = f"{lim_today.loc[m, 'utilisation_pct']:.1f}"
        out[f"{name}BreachShare"] = f"{100 * lim_sum.loc[m, 'breach_share']:.1f}"
        out[f"{name}WorstUsed"] = f"{lim_sum.loc[m, 'worst_utilisation_pct']:.1f}"
    return out


def write_all(tables_folder, reports_folder, readme, book, levels):
    """Write the LaTeX tables, numbers.tex and the README results block."""
    t = load_tables(tables_folder)
    tables_folder, reports_folder = Path(tables_folder), Path(reports_folder)
    tex = {
        "book": book_table(book),
        "var_today": var_table(t, levels),
        "delta_gamma": delta_gamma_table(t),
        "backtest_summary": backtest_table(t),
        "backtest_by_period": exceptions_table(t["backtest_by_period"], "Period"),
        "backtest_by_gap": exceptions_table(t["backtest_by_gap"], "Calendar days"),
        "stress_replay": replay_table(t),
        "stress_worst": worst_table(t),
        "limits": limits_table(t),
    }
    # Unix line endings on every system, so a rebuild does not change the files.
    for name, text in tex.items():
        (tables_folder / f"{name}.tex").write_text(text, "utf-8", newline="\n")
    (reports_folder / "numbers.tex").write_text(
        newcommands(macros(t)), "utf-8", newline="\n"
    )
    readme = Path(readme)
    text = readme.read_text(encoding="utf-8")
    block = readme_block(t, levels)
    readme.write_text(replace_block(text, block), "utf-8", newline="\n")

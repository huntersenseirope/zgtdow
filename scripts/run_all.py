# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Run the analysis and write every figure and table."""

import argparse
import time

import numpy as np
import pandas as pd

from options_risk_monitor import (
    backtest,
    book,
    config,
    data,
    figures,
    latex,
    limits,
    morning_report,
    risk,
    stress,
    style,
)

REPORTS = config.ROOT / "reports"


def todays_risk(market, settings):
    """Today's VaR table, delta-gamma table and the Monte Carlo figure inputs."""
    cfg = settings["risk"]
    row = market.iloc[-1]
    legs = book.strike(book.load_book(config.ROOT / "book.yaml"), row["spot"])
    win = risk.window(risk.changes(market), market.index[-1], cfg["window"])
    sens = risk.sensitivities(legs, row, settings)
    levels = (cfg["var_level"], cfg["es_level"])

    hist = risk.historical(legs, row, win, settings)
    draws = risk.simulate_changes(win, cfg["mc_paths"], cfg["seed"])
    mc = risk.historical(legs, row, draws, settings)
    results = {
        "historical": risk.var_es(hist, *levels),
        "normal": risk.parametric_normal(sens, win, *levels),
        "student_t": risk.parametric_t(sens, win, *levels),
        "monte_carlo": risk.var_es(mc, *levels),
    }
    var_today = pd.DataFrame(results, index=["var_99", "es_975"]).T.round(0).astype(int)
    var_today.index.name = "method"
    var_today["date"] = market.index[-1].date()
    var_today["spot"] = round(row["spot"], 2)
    var_today["vix"] = round(row["vix"], 4)
    var_today["rate"] = round(row["rate"], 4)

    scenarios = {"historical": (win, hist), "monte_carlo": (draws, mc)}
    errors = delta_gamma_table(sens, scenarios, levels)
    figure = (
        draws["dlog_spot"],
        mc,
        risk.delta_gamma(sens, draws["dlog_spot"], draws["dvix"]),
    )
    return var_today, errors, figure


def delta_gamma_table(sens, scenarios, levels):
    """VaR and ES from full revaluation and from delta-gamma, with the gap."""
    rows = []
    for name, (moves, full) in scenarios.items():
        approx = risk.delta_gamma(sens, moves["dlog_spot"], moves["dvix"])
        # Worst scenarios beyond the VaR level, chosen on losses with the same
        # "lower" quantile as risk.var_es: where the approximation matters.
        losses = -np.asarray(full)
        worst = losses >= np.quantile(losses, levels[0], method="lower")
        row = {"scenarios": name}
        for label, value_full, value_approx in zip(
            ("var_99", "es_975"),
            risk.var_es(full, *levels),
            risk.var_es(approx, *levels),
            strict=True,
        ):
            row[f"{label}_full"] = value_full
            row[f"{label}_delta_gamma"] = value_approx
            row[f"{label}_diff"] = value_approx - value_full
            row[f"{label}_diff_pct"] = 100 * (value_approx - value_full) / value_full
        row["tail_mean_abs_error"] = np.abs(approx[worst] - full[worst]).mean()
        rows.append(row)
    out = pd.DataFrame(rows).set_index("scenarios")
    # Whole dollars, so the README and report can quote the table as it stands.
    return out.round({c: 1 if c.endswith("_pct") else 0 for c in out.columns})


def book_today(market, settings):
    """Value, analytic Greeks and bumped sensitivities of the book at the last close."""
    row = market.iloc[-1]
    legs = book.strike(book.load_book(config.ROOT / "book.yaml"), row["spot"])
    greeks = book.book_greeks(legs, row["spot"], row["vix"], row["rate"], settings)
    sens = risk.sensitivities(legs, row, settings)
    value = book.leg_values(legs, row["spot"], row["vix"], row["rate"], 0, settings)
    rows = [
        ("book_value", value.sum(), "dollars"),
        ("delta", greeks["delta"], "dollars per 1% spot move"),
        ("gamma", greeks["gamma"], "dollars of delta per further 1% spot move"),
        ("vega", greeks["vega"], "dollars per vol point, analytic"),
        ("theta", greeks["theta"], "dollars per calendar day, analytic"),
        ("vix_sensitivity", sens["vega"] / 100, "dollars per VIX point, repriced"),
        (
            "delta_repriced",
            limits.repriced_delta(legs, row, settings),
            "dollars per 1% spot move, repriced",
        ),
        ("one_day_decay", sens["theta"], "dollars over one day with no market move"),
    ]
    out = pd.DataFrame(rows, columns=["measure", "value", "unit"]).set_index("measure")
    return out.round({"value": 0})


def stress_tables(market, settings):
    """Stress grid, historical replays and worst case by structure on today's book."""
    cfg = settings["stress"]
    row = market.iloc[-1]
    legs = book.strike(book.load_book(config.ROOT / "book.yaml"), row["spot"])
    points = stress.grid(legs, row, settings, cfg["grid_spot"], cfg["grid_vol_points"])
    replays = stress.replay(legs, market, row, settings, cfg["windows"])
    worst = stress.worst_by_position(
        legs, row, settings, cfg["grid_spot"], cfg["grid_vol_points"], replays
    )
    return points, replays, worst


def backtest_summary(bt, p):
    """One row per VaR method: exceptions, coverage tests and Basel zones."""
    rows = {}
    for method in backtest.METHODS:
        hit = bt[f"exception_{method}"].to_numpy()
        n_exc, n_obs = int(hit.sum()), len(hit)
        k_lr, k_p = backtest.kupiec(n_exc, n_obs, p)
        c_lr, c_p = backtest.christoffersen(hit)
        shares = backtest.zone_shares(hit)
        rows[method] = {
            "observations": n_obs,
            "first_date": bt.index[0].date(),
            "last_date": bt.index[-1].date(),
            "exceptions": n_exc,
            "expected_exceptions": round(n_obs * p, 1),
            "exception_rate": round(n_exc / n_obs, 4),
            "kupiec_lr": round(k_lr, 2),
            "kupiec_pvalue": round(k_p, 4),
            "christoffersen_lr": round(c_lr, 2),
            "christoffersen_pvalue": round(c_p, 4),
            "zone_last_250": backtest.basel_zone(int(hit[-250:].sum())),
            "share_green": round(shares["green"], 4),
            "share_yellow": round(shares["yellow"], 4),
            "share_red": round(shares["red"], 4),
            # A long gap adds decay to the VaR but only one day of market moves.
            "negative_var_days": int((bt[f"var_{method}"] < 0).sum()),
        }
    out = pd.DataFrame(rows).T
    out.index.name = "method"
    return out


def stress_and_backtest(market, settings, refresh):
    """Write the stress and back-test tables and figures."""
    tables = config.TABLES
    points, replays, worst = stress_tables(market, settings)
    # Whole-number labels (-20, not -20.0) for the saved table.
    saved = points.round(0).astype(int)
    saved.columns = pd.Index([f"{c:g}" for c in saved.columns], name=saved.columns.name)
    saved.index = pd.Index([f"{r:g}" for r in saved.index], name=saved.index.name)
    saved.to_csv(tables / "stress_grid.csv")
    replays.round({"spot_move_pct": 2, "vix_change_pts": 2, "pnl": 0}).to_csv(
        tables / "stress_replay.csv", index=False
    )
    worst.round({"worst_pnl": 0}).to_csv(tables / "stress_worst.csv")
    figures.stress_grid_figure(points)
    centre = points.loc[0, 0.0]
    corner = points.to_numpy().min()
    print(f"stress_grid.csv: one-day decay ${centre:,.0f}, worst cell ${corner:,.0f}")
    worst_replay = replays.loc[replays["pnl"].idxmin()]
    print(
        f"stress_replay.csv: worst replay {worst_replay['name']} "
        f"${worst_replay['pnl']:,.0f}"
    )
    first = worst["worst_pnl"].idxmin()
    print(f"stress_worst.csv: largest single-structure loss {first}")

    started = time.time()
    bt = backtest.load_or_run(
        market,
        book.load_book(config.ROOT / "book.yaml"),
        settings,
        config.ROOT / "data" / "processed" / "backtest.csv",
        refresh,
    )
    print(f"back-test ready in {time.time() - started:.0f} s ({len(bt)} days)")
    summary = backtest_summary(bt, 1 - settings["risk"]["var_level"])
    summary.to_csv(tables / "backtest_summary.csv")
    hit = bt[bt["exception_hist"]]
    exceptions = pd.DataFrame(
        {"pnl": hit["pnl"].round(0), "var_hist": hit["var_hist"].round(0)}
    )
    exceptions.to_csv(tables / "exceptions.csv")
    exception_groups(bt, market, 1 - settings["risk"]["var_level"])
    figures.backtest_figure(
        bt,
        settings["stress"]["windows"],
        market.index[-1],
        market["spot"].iloc[-1],
        settings["risk"]["var_level"],
    )
    h = summary.loc["hist"]
    print(
        f"backtest_summary.csv: historical {h['exceptions']} exceptions in "
        f"{h['observations']} days (expected {h['expected_exceptions']}), "
        f"Kupiec p = {h['kupiec_pvalue']}"
    )
    print(f"exceptions.csv: {len(exceptions)} historical exceptions")
    return bt, points, replays, worst


def exception_groups(bt, market, p):
    """Exceptions by decade, by calendar days since the previous close and by year."""
    tables = config.TABLES
    decade = [f"{10 * (y // 10)}s" for y in bt.index.year]
    backtest.exceptions_by(bt, decade, p).rename_axis("period").to_csv(
        tables / "backtest_by_period.csv"
    )
    gap = backtest.elapsed_days(bt.index, market.index)
    # Gaps of five and seven days happen only three times, so they join the fours.
    label = np.where(gap >= 4, "4 or more", gap.astype(str))
    backtest.exceptions_by(bt, label, p).rename_axis("calendar_days").to_csv(
        tables / "backtest_by_gap.csv"
    )
    backtest.exceptions_by(bt, bt.index.year, p).rename_axis("year").to_csv(
        tables / "backtest_by_year.csv"
    )


def limits_tables(market, settings, bt):
    """Write the limits tables and figure; return today's table and the daily table."""
    lims = settings["limits"]
    hist = limits.history(
        market, book.load_book(config.ROOT / "book.yaml"), bt, settings
    )
    scaled = limits.scale_to_last(hist, market)
    daily = limits.daily_table(scaled, lims)

    last = daily.iloc[-1]
    today = pd.DataFrame(
        {
            "value": [last[f"{m}_value"] for m in limits.MEASURES],
            "limit": [lims[m] for m in limits.MEASURES],
            "utilisation_pct": [
                100 * last[f"{m}_utilisation"] for m in limits.MEASURES
            ],
            "status": [last[f"{m}_status"] for m in limits.MEASURES],
        },
        index=pd.Index(limits.MEASURES, name="measure"),
    ).round({"value": 0, "utilisation_pct": 1})
    today.to_csv(config.TABLES / "limits_today.csv")

    recent = daily.tail(20).copy()
    for column in recent.columns:
        if column.endswith("_value"):
            recent[column] = recent[column].round(0)
        elif column.endswith("_utilisation"):
            recent[column] = recent[column].round(4)
    recent.to_csv(config.TABLES / "limits_daily.csv")

    summary = limits.summary(daily)
    summary.to_csv(config.TABLES / "limits_summary.csv")
    figures.limit_utilisation_figure(
        daily, market.index[-1], settings["risk"]["var_level"]
    )
    print(today.to_string())
    print(summary.to_string())
    return today, daily


def write_morning_report(
    market, settings, var_today, today, daily, points, replays, worst
):
    """Collect today's results and draw the one-page morning report."""
    row = market.iloc[-1]
    legs = book.strike(book.load_book(config.ROOT / "book.yaml"), row["spot"])
    value = book.leg_values(legs, row["spot"], row["vix"], row["rate"], 0, settings)
    utilisation = daily[[f"{m}_utilisation" for m in limits.MEASURES]]
    utilisation.columns = limits.MEASURES
    morning_report.build(
        REPORTS / "morning_report.pdf",
        {
            "date": market.index[-1],
            "var_level": settings["risk"]["var_level"],
            "es_level": settings["risk"]["es_level"],
            "spot": row["spot"],
            "vix": row["vix"],
            "rate": row["rate"],
            "book_value": value.sum(),
            "limits": today,
            "var_today": var_today,
            "stress": morning_report.worst_results(points, replays),
            "by_position": worst,
            "utilisation": utilisation,
        },
    )
    print("morning_report.pdf and morning_report.png written")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="redo the back-test")
    args = parser.parse_args()
    settings = config.load_config()
    market = data.load_market(config.RAW)
    report = data.quality_report(data.load_raw(config.RAW), market)
    (REPORTS / "data_checks.txt").write_text(report, encoding="utf-8")
    print(report)

    var_today, errors, (move, full, approx) = todays_risk(market, settings)
    (REPORTS / "tables").mkdir(exist_ok=True)
    var_today.to_csv(REPORTS / "tables" / "var_today.csv")
    errors.to_csv(REPORTS / "tables" / "delta_gamma_error.csv")
    book_today(market, settings).to_csv(REPORTS / "tables" / "book_today.csv")
    levels = (settings["risk"]["var_level"], settings["risk"]["es_level"])
    figures.delta_gamma_figure(
        move,
        full,
        approx,
        risk.var_es(full, *levels)[0],
        risk.var_es(approx, *levels)[0],
        levels[0],
    )
    hist = var_today.loc["historical"]
    print(
        f"var_today.csv: historical {style.percent(levels[0])} VaR "
        f"${hist['var_99']:,} on {hist['date']}"
    )
    mc = errors.loc["monte_carlo"]
    print(f"delta_gamma_error.csv: Monte Carlo VaR gap {mc['var_99_diff_pct']:+.1f}%")
    bt, points, replays, worst = stress_and_backtest(market, settings, args.refresh)
    today, daily = limits_tables(market, settings, bt)
    write_morning_report(
        market, settings, var_today, today, daily, points, replays, worst
    )
    latex.write_all(
        config.TABLES,
        REPORTS,
        config.ROOT / "README.md",
        book.load_book(config.ROOT / "book.yaml"),
        levels,
    )
    print("report tables, numbers.tex and the README results block written")


if __name__ == "__main__":
    main()

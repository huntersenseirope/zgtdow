# free signals: https://194-242-56-10.sslip.io/m/gh
import re

import numpy as np
import pandas as pd

from options_risk_monitor import morning_report, style


def made_up_data():
    days = pd.bdate_range("2025-01-01", periods=300)
    used = pd.DataFrame(
        {m: np.linspace(0.3, 1.1, 300) for m in ["delta", "gamma", "vega", "var"]},
        index=days,
    )
    limits = pd.DataFrame(
        {
            "value": [1000.0, -2000.0, 3000.0, 4000.0],
            "limit": [2000, 4000, 4000, 4000],
            "utilisation_pct": [50.0, 50.0, 75.0, 100.0],
            "status": ["within", "within", "within", "breach"],
        },
        index=["delta", "gamma", "vega", "var"],
    )
    var_today = pd.DataFrame(
        {"var_99": [10, 20], "es_975": [12, 22]}, index=["historical", "normal"]
    )
    grid = pd.DataFrame(
        [[-5.0, 1.0], [-9.0, 2.0]], index=[0, 10], columns=[-10.0, 10.0]
    )
    replays = pd.DataFrame({"name": ["Test"], "pnl": [-50.0]})
    return {
        "date": days[-1],
        "var_level": 0.95,
        "es_level": 0.9,
        "spot": 4000.0,
        "vix": 0.2,
        "rate": 0.04,
        "book_value": 123456.0,
        "limits": limits,
        "var_today": var_today,
        "stress": morning_report.worst_results(grid, replays),
        "by_position": pd.DataFrame(
            {"worst_pnl": [-1.0], "scenario": ["replay Test"]}, index=["straddle"]
        ),
        "utilisation": used,
    }


def test_worst_results_are_sorted_losses():
    grid = pd.DataFrame(
        [[-5.0, 1.0], [-9.0, 2.0]], index=[0, 10], columns=[-10.0, 10.0]
    )
    replays = pd.DataFrame({"name": ["Test"], "pnl": [-50.0]})
    worst = morning_report.worst_results(grid, replays, n=2)
    assert list(worst["scenario"]) == ["Replay Test", "Spot -10%, VIX +10 pts (grid)"]


def test_worst_results_keep_only_the_worst_grid_cell():
    grid = pd.DataFrame(
        [[-5.0, -8.0], [-9.0, -9.5]], index=[0, 10], columns=[-10.0, 10.0]
    )
    replays = pd.DataFrame({"name": ["A", "B"], "pnl": [-1.0, -20.0]})
    worst = morning_report.worst_results(grid, replays)
    assert list(worst["scenario"]) == [
        "Replay B",
        "Spot +10%, VIX +10 pts (grid)",
        "Replay A",
    ]


def test_labels_use_the_levels_in_the_data():
    assert style.percent(0.99) == "99%"
    assert style.percent(0.975) == "97.5%"
    label = morning_report.measure_label("var", 0.95)
    assert label.startswith("95% one-day VaR")


def test_build_writes_one_page_pdf_with_author_and_no_library_name(tmp_path):
    path = tmp_path / "morning_report.pdf"
    morning_report.build(path, made_up_data())
    raw = path.read_bytes()
    assert len(re.findall(rb"/Type\s*/Page(?![s\w])", raw)) == 1
    assert style.AUTHOR.encode() in raw
    assert b"matplotlib" not in raw.lower()
    assert path.with_suffix(".png").exists()

# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import pandas as pd
import pytest

from options_risk_monitor import latex


def test_dollars_and_tex_minus():
    assert latex.dollars(1437167.4) == "1,437,167"
    assert latex.tex_number(-1437167.4) == "$-$1,437,167"
    assert latex.tex_number(9318) == "9,318"


def test_pvalue_shows_tiny_values_as_a_bound():
    assert latex.pvalue(0.0004) == "0.0004"
    assert latex.pvalue(0.0) == "< 0.0001"


def test_escape_handles_latex_special_characters():
    assert latex.escape("spot -20%, VIX +30 pts") == r"spot $-$20\%, VIX +30 pts"
    assert latex.escape("P&L in $") == r"P\&L in \$"


def test_tabular_has_booktabs_rules_and_one_line_per_row():
    text = latex.tabular(["a", "b"], [["1", "2"], ["3", "4"]], "lr")
    lines = text.strip().splitlines()
    assert lines[0] == r"\begin{tabular}{lr}"
    assert lines[1] == r"\toprule"
    assert lines[2] == r"a & b \\"
    assert lines[3] == r"\midrule"
    assert lines[4:6] == [r"1 & 2 \\", r"3 & 4 \\"]
    assert lines[-2:] == [r"\bottomrule", r"\end{tabular}"]


def test_newcommands_writes_one_macro_per_line():
    text = latex.newcommands({"HistVaR": "207,220", "KupiecP": "0.0004"})
    assert text.splitlines() == [
        r"\newcommand{\HistVaR}{207,220}",
        r"\newcommand{\KupiecP}{0.0004}",
    ]


def test_newcommands_rejects_names_latex_cannot_use():
    with pytest.raises(ValueError):
        latex.newcommands({"Var99": "1"})


def test_replace_block_keeps_text_outside_the_markers():
    text = "intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n"
    out = latex.replace_block(text, "new line\n")
    assert (
        out == "intro\n<!-- results:start -->\nnew line\n<!-- results:end -->\noutro\n"
    )
    # Running it again gives the same text.
    assert latex.replace_block(out, "new line\n") == out


def test_replace_block_needs_both_markers():
    with pytest.raises(ValueError):
        latex.replace_block("no markers here", "x")


def test_markdown_table():
    text = latex.markdown_table(["Method", "VaR"], [["Historical", "1"]], "lr")
    assert text.splitlines() == [
        "| Method | VaR |",
        "|:---|---:|",
        "| Historical | 1 |",
    ]


def test_readme_block_reads_the_numbers_from_the_tables():
    var_today = pd.DataFrame(
        {
            "var_99": [207220, 85180],
            "es_975": [205360, 85646],
            "date": "2026-11-30",
            "spot": 7344.73,
            "vix": 0.2196,
        },
        index=pd.Index(["historical", "normal"], name="method"),
    )
    summary = pd.DataFrame(
        {
            "observations": [8795],
            "first_date": ["1991-12-24"],
            "last_date": ["2026-11-30"],
            "exceptions": [123],
            "expected_exceptions": [88.0],
            "kupiec_pvalue": [0.0004],
            "christoffersen_pvalue": [0.0001],
            "zone_last_250": ["green"],
            "share_red": [0.0543],
        },
        index=pd.Index(["hist"], name="method"),
    )
    tables = {"var_today": var_today, "backtest_summary": summary}
    block = latex.readme_block(tables, (0.99, 0.975))
    assert "30 November 2026" in block and "8,795 trading days" in block
    assert "| Historical | 207,220 | 205,360 |" in block
    assert "| Historical | 123 | 88.0 | 0.0004 | 0.0001 | green | 5.4% |" in block


def test_money_puts_the_minus_sign_before_the_dollar():
    assert latex.money(-13251.4) == r"$-$\$13,251"
    assert latex.money(743070) == r"\$743,070"


def test_repriced_delta_used_is_a_share_of_the_delta_limit():
    book = pd.Series({"delta_repriced": -13650.0})
    lim_today = pd.DataFrame({"limit": [15000]}, index=["delta"])
    assert latex.repriced_delta_used(book, lim_today) == "91.0"

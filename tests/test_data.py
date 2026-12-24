# free signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import pytest
import requests

from options_risk_monitor import data


def test_discount_to_continuous():
    result = data.discount_to_continuous(pd.Series([5.0]))
    expected = -np.log(1 - 0.05 * 91 / 360) / (91 / 365)
    assert abs(result.iloc[0] - expected) < 1e-12


def write_csv(folder, name, column, values):
    """Save a small synthetic series in the layout the downloads use."""
    table = pd.DataFrame({"date": list(values), column: list(values.values())})
    table.to_csv(folder / f"{name}.csv", index=False)


def test_load_market_aligns_and_fills(tmp_path):
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    spot = dict(zip(days, [100.0, 101.0, 102.0, 103.0, 104.0], strict=True))
    # VIX has no value on 4 January, so that spot date has to go.
    vix = {day: 15.0 for day in days if day != "2024-01-04"}
    # The rate misses 3 and 5 January and is carried forward from the day before.
    rate = {"2024-01-02": 5.0, "2024-01-04": 5.2, "2024-01-08": 5.4}
    write_csv(tmp_path, "GSPC", "close", spot)
    write_csv(tmp_path, "VIX", "close", vix)
    write_csv(tmp_path, "DTB3", "value", rate)

    market = data.load_market(tmp_path)

    assert list(market.columns) == ["spot", "vix", "rate"]
    assert pd.Timestamp("2024-01-04") not in market.index
    assert len(market) == 4
    assert not market.isna().any().any()
    assert (market["vix"] == 0.15).all()
    # 3 January carries the 2 January rate; 5 January carries the 4 January one.
    expected = data.discount_to_continuous(pd.Series([5.0, 5.0, 5.2, 5.4]))
    assert np.allclose(market["rate"].to_numpy(), expected.to_numpy())


def test_load_raw_drops_dates_after_the_sample_end(tmp_path):
    # FRED returns the series up to today, so later rows must not reach the checks.
    days = ["2026-11-27", "2026-11-30", "2026-12-01"]
    for name, column in [("GSPC", "close"), ("VIX", "close"), ("DTB3", "value")]:
        write_csv(tmp_path, name, column, dict.fromkeys(days, 5.0))

    raw = data.load_raw(tmp_path)

    for series in raw.values():
        assert series.index.max() == pd.Timestamp("2026-11-30")
        assert len(series) == 2


def test_quality_report_flags_duplicates_and_jumps():
    dates = pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-03", "2024-01-04", "2024-01-05"]
    )
    spot = pd.Series([100.0, 150.0, 150.0, 151.0, 152.0], index=dates)
    vix = pd.Series([15.0, 40.0, 41.0, 41.0, 41.0], index=dates)
    rate = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0], index=dates)
    market = pd.DataFrame(
        {"spot": [100.0, 150.0], "vix": [0.15, 0.40], "rate": [0.05, 0.05]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )

    report = data.quality_report({"spot": spot, "vix": vix, "rate": rate}, market)

    # Each count is checked inside the block of the series it belongs to.
    blocks = {part.split(" (")[0]: part for part in report.split("\n\n")[1:4]}
    assert "duplicate dates: 1" in blocks["spot"]
    assert "duplicate dates: 1" in blocks["vix"]
    assert "duplicate dates: 1" in blocks["rate"]
    assert "Duplicate dates: 2024-01-03" in report
    # Only the index jumps (100 to 150); only the VIX moves 25 points.
    spot_part = report.split("Spot one-day log change")[1].split("VIX one-day")[0]
    assert "above 0.15: 1" in spot_part
    assert "2024-01-03: +0.405" in spot_part
    vix_part = report.split("VIX one-day change")[1].split("Common dates")[0]
    assert "above 20 points: 1" in vix_part
    assert "2024-01-03: +25.00" in vix_part
    assert "Common dates: 2" in report


def test_load_market_leaves_out_rate_gaps_longer_than_the_fill_limit(tmp_path):
    days = pd.bdate_range("2024-01-02", periods=10)
    names = [str(day.date()) for day in days]
    flat = dict.fromkeys(names, 100.0)
    # The rate is quoted on the first day only: 5 days are filled, then a gap.
    write_csv(tmp_path, "GSPC", "close", flat)
    write_csv(tmp_path, "VIX", "close", dict.fromkeys(names, 15.0))
    write_csv(tmp_path, "DTB3", "value", {names[0]: 5.0})

    market = data.load_market(tmp_path)

    assert list(market.index) == list(days[: data.FILL_LIMIT + 1])
    assert days[data.FILL_LIMIT + 1] not in market.index


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


def test_download_fred_error_hides_the_key_and_the_address(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "fred_key", lambda: "SECRETKEY")

    def refuse(url, params, timeout):
        raise requests.ConnectionError(f"failed for {url}?api_key={params['api_key']}")

    monkeypatch.setattr(data.requests, "get", refuse)
    with pytest.raises(RuntimeError) as error:
        data.download_fred("DTB3", tmp_path, refresh=True)
    assert "SECRETKEY" not in str(error.value)
    assert "stlouisfed" not in str(error.value)
    assert "DTB3" in str(error.value)


def test_download_fred_keeps_the_status_code_when_the_body_is_not_json(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(data, "fred_key", lambda: "SECRETKEY")
    monkeypatch.setattr(
        data.requests, "get", lambda url, params, timeout: FakeResponse(503)
    )
    with pytest.raises(RuntimeError, match="503"):
        data.download_fred("DTB3", tmp_path, refresh=True)

# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pytest

from options_risk_monitor.pricing import bsm_price, greeks

S, K, T, R, Q, VOL = 100.0, 105.0, 0.75, 0.04, 0.015, 0.22


def bump(name, h, is_call):
    """Price with one input moved by h, others at the base values."""
    args = {"S": S, "K": K, "T": T, "r": R, "q": Q, "vol": VOL}
    args[name] += h
    return bsm_price(
        args["S"], args["K"], args["T"], args["r"], args["q"], args["vol"], is_call
    )


def test_put_call_parity_on_grid():
    s, k, t = np.meshgrid([80.0, 100.0, 125.0], [70.0, 100.0, 140.0], [0.1, 0.5, 2.0])
    call = bsm_price(s, k, t, 0.03, 0.015, 0.25, True)
    put = bsm_price(s, k, t, 0.03, 0.015, 0.25, False)
    forward_gap = s * np.exp(-0.015 * t) - k * np.exp(-0.03 * t)
    assert np.max(np.abs(call - put - forward_gap)) < 1e-10


def test_hull_example():
    call = bsm_price(42.0, 40.0, 0.5, 0.10, 0.0, 0.2, True)
    put = bsm_price(42.0, 40.0, 0.5, 0.10, 0.0, 0.2, False)
    assert call == pytest.approx(4.76, abs=0.005)
    assert put == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("is_call", [True, False])
def test_greeks_match_central_differences(is_call):
    g = greeks(S, K, T, R, Q, VOL, is_call)
    h = 1e-4
    numeric = {
        "delta": (bump("S", h, is_call) - bump("S", -h, is_call)) / (2 * h),
        "gamma": (
            bump("S", h, is_call) - 2 * bump("S", 0, is_call) + bump("S", -h, is_call)
        )
        / h**2,
        "vega": (bump("vol", h, is_call) - bump("vol", -h, is_call)) / (2 * h),
        "theta": -(bump("T", h, is_call) - bump("T", -h, is_call)) / (2 * h),
        "rho": (bump("r", h, is_call) - bump("r", -h, is_call)) / (2 * h),
    }
    for name, value in numeric.items():
        assert g[name] == pytest.approx(value, rel=1e-4, abs=1e-6), name


def test_deep_itm_and_otm_call_delta():
    t = 0.5
    itm = greeks(200.0, 50.0, t, 0.03, 0.015, 0.2, True)["delta"]
    otm = greeks(50.0, 200.0, t, 0.03, 0.015, 0.2, True)["delta"]
    assert itm == pytest.approx(np.exp(-0.015 * t), abs=1e-8)
    assert otm == pytest.approx(0.0, abs=1e-8)


def test_tiny_maturity_gives_intrinsic():
    t = 1e-8
    call = bsm_price(np.array([110.0, 90.0]), 100.0, t, 0.03, 0.015, 0.2, True)
    put = bsm_price(np.array([110.0, 90.0]), 100.0, t, 0.03, 0.015, 0.2, False)
    assert call == pytest.approx([10.0, 0.0], abs=1e-6)
    assert put == pytest.approx([0.0, 10.0], abs=1e-6)


def test_tiny_vol_gives_discounted_forward_intrinsic():
    s, k, t, r, q = np.array([110.0, 90.0]), 100.0, 1.0, 0.03, 0.015
    gap = s * np.exp(-q * t) - k * np.exp(-r * t)
    call = bsm_price(s, k, t, r, q, 1e-8, True)
    put = bsm_price(s, k, t, r, q, 1e-8, False)
    assert call == pytest.approx(np.maximum(gap, 0.0), abs=1e-6)
    assert put == pytest.approx(np.maximum(-gap, 0.0), abs=1e-6)


def test_price_respects_european_lower_bound():
    s, k, t = np.meshgrid([60.0, 100.0, 150.0], [50.0, 100.0, 160.0], [0.05, 1.0, 3.0])
    r, q = 0.03, 0.015
    gap = s * np.exp(-q * t) - k * np.exp(-r * t)
    call = bsm_price(s, k, t, r, q, 0.3, True)
    put = bsm_price(s, k, t, r, q, 0.3, False)
    assert np.all(call >= np.maximum(gap, 0.0) - 1e-12)
    assert np.all(put >= np.maximum(-gap, 0.0) - 1e-12)


@pytest.mark.parametrize("t, vol", [(0.0, 0.2), (0.5, 0.0), (0.0, 0.0)])
@pytest.mark.parametrize("is_call", [True, False])
def test_no_nan_at_zero_maturity_or_vol(t, vol, is_call):
    for strike in (90.0, 100.0, 110.0):
        price = bsm_price(100.0, strike, t, 0.03, 0.015, vol, is_call)
        values = [price, *greeks(100.0, strike, t, 0.03, 0.015, vol, is_call).values()]
        assert np.all(np.isfinite(values))


def test_is_call_array_broadcasts():
    is_call = np.array([True, False])
    price = bsm_price(100.0, 100.0, 0.5, 0.03, 0.015, 0.2, is_call)
    assert price.shape == (2,)
    assert price[0] == pytest.approx(
        bsm_price(100.0, 100.0, 0.5, 0.03, 0.015, 0.2, True)
    )
    assert price[1] == pytest.approx(
        bsm_price(100.0, 100.0, 0.5, 0.03, 0.015, 0.2, False)
    )

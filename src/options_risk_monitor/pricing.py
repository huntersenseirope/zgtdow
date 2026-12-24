# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Black-Scholes-Merton prices and Greeks for European options with a dividend yield."""

import numpy as np
from scipy.stats import norm

# Floor for T and vol so that expiry and zero volatility give limits, not NaN.
TINY = 1e-12


def _d1_d2(S, K, T, r, q, vol):
    """Return d1, d2 and the floored T and vol."""
    T = np.maximum(T, TINY)
    vol = np.maximum(vol, TINY)
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * vol**2) * T) / (vol * sqrt_t)
    return d1, d1 - vol * sqrt_t, T, vol


def bsm_price(S, K, T, r, q, vol, is_call):
    """Price of a European option; T in years, vol, r and q as decimals."""
    d1, d2, T, vol = _d1_d2(S, K, T, r, q, vol)
    forward_s = S * np.exp(-q * T)
    discounted_k = K * np.exp(-r * T)
    call = forward_s * norm.cdf(d1) - discounted_k * norm.cdf(d2)
    put = discounted_k * norm.cdf(-d2) - forward_s * norm.cdf(-d1)
    return np.where(is_call, call, put)


def greeks(S, K, T, r, q, vol, is_call):
    """Delta, gamma, vega, theta, rho; vega and rho per 1.00, theta per year."""
    d1, d2, T, vol = _d1_d2(S, K, T, r, q, vol)
    sqrt_t = np.sqrt(T)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    delta = np.where(is_call, disc_q * norm.cdf(d1), disc_q * (norm.cdf(d1) - 1.0))
    gamma = disc_q * pdf_d1 / (S * vol * sqrt_t)
    vega = S * disc_q * pdf_d1 * sqrt_t

    decay = -S * disc_q * pdf_d1 * vol / (2.0 * sqrt_t)
    theta_call = decay - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
    theta_put = decay + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)
    theta = np.where(is_call, theta_call, theta_put)

    rho_call = K * T * disc_r * norm.cdf(d2)
    rho_put = -K * T * disc_r * norm.cdf(-d2)
    rho = np.where(is_call, rho_call, rho_put)

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

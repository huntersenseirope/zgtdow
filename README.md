> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# Options risk monitor

A compact risk engine for a simulated book of S&P 500 index options. It calculates Greeks, value at risk (VaR), expected shortfall (ES), stress losses, and limit usage, and back-tests the VaR model over 1991–2026.

![Daily P&L of the book against its one-day 99% historical VaR, with exceptions marked](reports/figures/var_backtest.png)

<!-- results:start -->
One-day risk of the book as struck at the close of 30 November 2026 (S&P 500 7,344.73, VIX 21.96):

| Method | 99% VaR ($) | 97.5% ES ($) |
|:---|---:|---:|
| Historical | 207,220 | 205,360 |
| Normal | 85,180 | 85,646 |
| Student-t | 87,928 | 103,416 |
| Monte Carlo | 116,119 | 115,898 |

Back-test of the one-day 99% VaR over 8,795 trading days, 24 December 1991 to 30 November 2026:

| Method | Exceptions | Expected | Kupiec p | Christoffersen p | Basel zone, last 250 days | Red-zone 250-day windows |
|:---|---:|---:|---:|---:|:---|---:|
| Historical | 123 | 88.0 | 0.0004 | 0.0001 | green | 5.4% |
| Normal | 400 | 88.0 | < 0.0001 | < 0.0001 | yellow | 53.8% |
| Student-t | 335 | 88.0 | < 0.0001 | < 0.0001 | yellow | 45.5% |
<!-- results:end -->

Each time `make report` runs, the two tables above are regenerated from `reports/tables/`.

## Overview

This project measures the market risk of a hypothetical book of ten S&P 500 index options across five structures. It is a teaching-quality risk monitor that I built to learn how the daily risk numbers for an options book are produced and checked. It is not a pricing library, and nothing here is trading advice. No option quote is used. I treat the VIX as the at-the-money implied volatility and derive the rest of the surface from an assumed skew and term structure. The other key assumptions are a flat 1.5% dividend yield, European exercise, and no transaction costs. The back-test compares VaR with the model P&L of the same book, so it tests how VaR responds to market moves rather than whether the pricing model is correct.

For the book as struck at the close of 30 November 2026, the code computes the Greeks, one-day 99% VaR and 97.5% ES by four methods, a delta-gamma approximation, a stress grid with four historical replays, and usage of four risk limits. It then re-strikes the same book every day since December 1991 and counts how often the historical VaR was exceeded.

## Results

**Back-test.** Historical VaR is exceeded too often, and the exceptions cluster. Over 8,795 trading days it had 123 exceptions against 88.0 expected—a rate of 1.40% instead of 1%. The Kupiec test rejects correct coverage (p = 0.0004), and the Christoffersen test rejects independence (p = 0.0001). Most exceptions fall in the first weeks of a sell-off, while the 500-day window still contains mostly calm days: 2008 had 14 and 2007 had 12. In 2009 and 2010 there were none, because by then the window was full of crash days and VaR stayed high. The last 250 days are in the Basel green zone, but 5.4% of all rolling 250-day windows were in the red zone. Normal and Student-t VaR treat the book as linear in spot and VIX and perform much worse, with 400 and 335 exceptions.
**Today's VaR.** The historical VaR of $207,220 is more than twice the normal ($85,180) and Student-t ($87,928) figures. The step from the normal VaR to Monte Carlo ($116,119), which uses the same normal moves but revalues the book in full, is the nonlinearity of a short-gamma book, and the step from Monte Carlo to historical is the empirical tail, since the last 500 days contain a few very large moves that a covariance matrix smooths out. A 99% VaR from 500 scenarios rests on about five of them, so the historical figure is itself noisy.

**Delta-gamma.** A delta-gamma approximation overstates the tail loss of this book. On today's 500 historical scenarios it gives a 99% VaR of $228,849 against $207,220 from full revaluation, 10.4% too high; on 10,000 simulated normal scenarios the gap is 8.5%. In the scenarios at or beyond the VaR, the approximation misses the true P&L by $76,073 on average for the historical set and by $12,583 for the simulated set. The historical tail holds days with large VIX jumps, where the terms I left out (the effect of a VIX move on delta and the curvature in VIX) matter most. A second-order expansion in spot also cannot follow how the legs' deltas and vols change in a large move.

**Stress.** The book loses money in both directions because the short 30-day strangle dominates its gamma. A 20% fall with the VIX up 30 points costs $1,771,568 and a 20% rise with the VIX unchanged still costs $1,550,387. Replaying March 2020 (index down 29.53%, VIX up 68.31 points) costs $2,865,480, more than any grid cell. The main cause is the spot fall, which lies beyond the grid's -20%; the VIX rise adds comparatively little, as the grid already shows at a 20% fall, where the loss barely changes across VIX shocks. The short strangle alone loses $3,483,239 in that replay and the other structures recover part of it. With no market move, one day of time decay earns $9,318.

**Limits.** Today the VaR uses 82.9% of its $250,000 limit, which is a warning. Delta, gamma and vega are within their limits at 54.8%, 66.3% and 67.9%. I set the limits after seeing today's Greeks, so the history says more. Scaled to today's index level, the book would have breached its vega limit on 48.2% of days, its delta limit on 25.5% and its VaR limit on 10.2%; gamma never breached. Vega and delta breach mostly in calm, low-VIX years such as the mid-1990s, the years before 2008 and the late 2010s. At low volatility the short 30-day strangle carries little vega and delta, because strikes 5% away are then far out of the money in standard-deviation terms, so the long 91-day and 182-day legs dominate the net Greeks. The VaR breaches sit in the two years after the 2008 and 2020 crashes, when the window is full of crash days. These limits are tight for a book of this shape in calm markets.

## How to run

You need Python 3.12, [uv](https://docs.astral.sh/uv/), make and a LaTeX installation that provides `pdflatex`. The FRED download needs a free API key from the St. Louis Fed.

1. `uv sync` installs the pinned dependencies.
2. Copy `.env.example` to `.env` and put your key after `FRED_API_KEY=`.
3. `make data` downloads the S&P 500, the VIX and the Treasury bill rate into `data/raw/`.
4. `make test` runs the tests.
5. `make report` writes every table and figure, the morning report, the results block of this README and `reports/report.pdf`.

The first `make report` runs the full back-test, which took between 6 and 8 minutes on my laptop, and caches it in `data/processed/`. Later runs reuse the cache unless the book or the risk settings change; `uv run python scripts/run_all.py --refresh` forces a new back-test. The Monte Carlo seed is fixed at 20261202 in `config.yaml`. Git does not copy hooks with a clone; `uv run pre-commit install` sets up the ruff checks in `.pre-commit-config.yaml`.

## Method

**Pricing.** Options are priced with Black-Scholes-Merton for European calls and puts with a continuous dividend yield of 1.5%. Delta, gamma, vega, theta and rho are analytic. Time is calendar days divided by 365. The tests check put-call parity, each Greek against a central finite difference, the limits at very short maturity and very low volatility, and the European lower bound. The risk-free rate is the 3-month Treasury bill (DTB3), which FRED quotes as a discount yield d in per cent; I convert it with `P = 1 - d/100 * 91/360` and `r = -ln(P) / (91/365)`.

**Volatility surface.** The VIX (as a decimal) sets the at-the-money level, which decays towards a long-run level of 19% beyond 30 days, and a linear skew in log-moneyness lowers the vol of high strikes:

```
atm(days) = VIX                                     if days <= 30
atm(days) = 0.19 + (VIX - 0.19) * sqrt(30 / days)   if days > 30
vol(K)    = max(0.05, atm(days) - 0.4 * ln(K / S))
```

Because the skew is tied to moneyness, a fixed strike's vol moves with spot: it falls when spot falls unless the VIX rises, which in a sell-off it usually does. This surface is a modelling assumption, not a fit to market prices.

**Book.** `book.yaml` holds the legs. Strikes are fractions of spot and are reset to each day's close; one contract covers 100 units of the index.

| Structure | Legs (strike as % of spot, contracts) | Days | Reason |
|:---|:---|:---|:---|
| Short strangle | put 95 (-20), call 105 (-20) | 30 | Sells both tails to collect premium while the index stays range-bound. |
| Call spread | call 100 (+10), call 105 (-10) | 91 | Bullish view with the cost reduced by selling the 5% out-of-the-money call. |
| Put spread | put 95 (+15), put 90 (-15) | 91 | Defined-risk hedge against a fall, financed by selling the 10% out-of-the-money put. |
| Calendar | call 100 (-10), call 100 (+10) | 30, 182 | Earns the faster decay of the near call against the slower far call. |
| Straddle | call 100 (+5), put 100 (+5) | 182 | Long volatility: gains from a large move in either direction. |

On 30 November 2026 the book was worth $743,070, with a delta of $8,216 per 1% spot move, a gamma of -$13,251 (change in that delta per further 1%), an analytic vega of $13,585 per vol point and an analytic theta of $9,084 per day (`reports/tables/book_today.csv`).

**VaR and ES.** A scenario is a one-day change in log spot and an absolute change in the VIX, applied to today's levels: spot `S * exp(dlogS)`, VIX `max(VIX + dVIX, 5 points)`, with the rate held. Every scenario includes one day of decay. I use four methods. The historical method applies the last 500 daily changes to the book by full revaluation. The normal method treats the P&L as linear (theta + delta x spot change + VIX sensitivity x VIX change) and uses the covariance of the same 500 changes. The Student-t method keeps that linear P&L, fits the degrees of freedom to the window and matches the normal variance. The Monte Carlo method draws 10,000 normal changes with the window covariance and revalues the book in full for each.

VaR is the 99% quantile of losses and ES the mean loss at or beyond the 97.5% quantile. I use the "lower" quantile so that the VaR is a loss that occurred in the sample. With 500 scenarios the VaR is the sixth-largest loss and the ES the mean of the 14 largest, so the ES can come out below the VaR, as it does today for the historical method.

**Delta-gamma.** The sensitivities for the delta-gamma and parametric methods come from bumping and repricing the full model (log spot and VIX bumped by 0.001), not from the analytic Greeks. A spot move changes each leg's vol through the skew, and analytic Greeks at a fixed vol would miss that. The approximation is theta + delta x + 1/2 gamma x² + VIX sensitivity x v, where x is the log spot change and v the VIX change; I leave out the cross term and the second-order VIX term on purpose. The repriced VIX sensitivity is -$12,130 per VIX point although the analytic vega is +$13,585 per vol point. The short 30-day legs take the full VIX move, while the long legs' vols move by only `sqrt(30/days)` of it.

**Stress.** The grid revalues today's book under spot moves from -20% to +20% and VIX shocks from -10 to +30 points, in steps of 5. Four historical windows are replayed by applying their start-to-end change in spot and VIX at once: 30 September to 31 October 2008, 17 to 25 August 2015, 1 to 8 February 2018 and 19 February to 16 March 2020. A third table gives the worst result of each structure over all of these scenarios.

**Back-test.** I keep the structure of the book constant: on each day t the book is struck at the close of t-1 at the same moneyness and maturities, its VaR is computed from the 500 changes up to t-1, and it is revalued at the close of t. The VaR and the realised P&L include the same number of calendar days of decay, so the three days of theta over a weekend are not counted as a surprise. An exception is a loss larger than the VaR. The back-test starts on 24 December 1991, the first day with a full window.

**Coverage tests.** The Kupiec test compares the number of exceptions with the 1% rate through a likelihood ratio (chi-square, one degree of freedom). The Christoffersen test asks whether an exception is more likely the day after an exception. The Basel traffic light classifies the exceptions in the last 250 days (0 to 4 green, 5 to 9 yellow, 10 or more red); I also report the share of all rolling 250-day windows in each zone.

**Limits.** The limits are $15,000 of delta per 1% spot move, $20,000 of gamma, $20,000 of analytic vega per vol point and $250,000 of 99% historical VaR, checked on absolute values, with a warning at 80%. The Greek limits use the analytic Greeks at a fixed vol, as a desk's Greek limits usually would, although I argue above that these miss a first-order term in this model. Repriced under the model's own surface, the delta is $13,650 per 1% spot move, 91.0% of its limit against 54.8% for the analytic delta, and the VIX sensitivity (-$12,130 per VIX point) has the opposite sign to the analytic vega. For the history I compute the Greeks and VaR at each close and multiply them by the last index level over that day's level. The book is always struck at the same moneyness, and Black-Scholes values then scale with the index, so the scaling keeps the book the same size in today's dollars; without it the 1990s would look small only because the index was lower. `reports/morning_report.pdf` puts the day's numbers on one page.

## Assumptions and limitations

- The book is simulated. Its structures are reasonable, but no desk held it.
- The volatility surface is assumed, not market data. Real skews are steeper for short maturities and change shape in a crisis.
- There are no transaction costs, bid-ask spreads or margin.
- All options are European. This suits S&P 500 index options but not American-style options on ETFs.
- The dividend yield is constant at 1.5%.
- The VIX is a proxy for implied volatility. It measures 30-day variance across strikes and is usually above at-the-money implied volatility.
- The back-test uses model P&L, so it tests the VaR's treatment of market moves and not the pricing.
- The book's VIX sensitivity is negative although its Black-Scholes vega is positive, because of the assumed term structure. A different surface could reverse the sign.
- The Greek limits use analytic Greeks at a fixed vol, so they leave out how the skew moves delta and how the term structure turns the VIX exposure negative. A desk would also bucket vega by maturity instead of limiting one net figure.
- Over a holiday the VaR includes several days of decay but only one day of market moves, so it is understated after long gaps. On 3 days the historical VaR was negative, and after gaps of 4 or more calendar days the exception rate was 3.90% (9 exceptions in 231 days) against 1.31% after one-day gaps.
- The fixed 500-day window reacts late to a change of regime and then stays high for two years after a crash.
- The interest rate is held fixed in every scenario.

## Data sources

- S&P 500 (`^GSPC`) and VIX (`^VIX`) daily closes from Yahoo Finance through `yfinance`.
- 3-month Treasury bill secondary market rate (`DTB3`) from FRED.

The sample runs from 2 January 1990 to 30 November 2026, fixed in `config.yaml`. Raw data is not committed; `make data` downloads it. `reports/data_checks.txt` records the checks: 9,296 common dates with no missing values or duplicate dates, three one-day VIX rises above 20 points (5 February 2018, 12 and 16 March 2020) and 21 bill yields at or below zero, all from periods when bill rates were close to zero.

## Repository structure

| Path | Contents |
|---|---|
| `src/options_risk_monitor/` | Pricing, surface, book, risk measures, stress, back-test, limits, figures, report tables |
| `tests/` | Tests |
| `scripts/` | Download, run-all and report build scripts |
| `book.yaml`, `config.yaml` | The book and every parameter |
| `reports/tables/` | CSV results and the LaTeX tables made from them |
| `reports/figures/` | Figures (PNG for this page, PDF for the report) |
| `reports/report.tex`, `reports/report.pdf` | The report |
| `reports/morning_report.pdf` | One-page daily summary |
| `notebooks/` | Exploration only |
| `data/` | Downloaded data and the cached back-test, not tracked |

The figures use Source Sans 3, distributed under the SIL Open Font License (`reports/fonts/OFL.txt`).

## Author

Aaditya Kini

The code and write-up are released under the MIT licence (`LICENSE`). The bundled font keeps its own licence.


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh

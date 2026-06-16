# Independent Risk & Performance Review — GBP Multi-Asset Portfolio

A self-contained Jupyter notebook that runs a full second-line risk review of a GBP-denominated multi-asset fund, built to demonstrate institutional-style risk analysis, portfolio stress testing, and second-line risk challenge.

---

## What this is

The notebook constructs a real £100M multi-asset portfolio — UK equities, gilts, investment-grade corporate bonds, and gold — downloads live daily prices via yfinance, and then works through an end-to-end risk and performance review from the perspective of a "second line of defence" risk function. Every formula is implemented from scratch. No black-box risk libraries. The idea is that anyone reading the code should be able to follow the mathematics and challenge the assumptions directly.

The analysis runs in nine sections, moves from raw price data to an independent risk challenge memo, and ends with a set of concrete recommendations. The stress tests reach outside the calm 2023–2026 calibration window and apply the September 2022 UK gilt crisis and the COVID-19 crash to the current portfolio — because that's the point: the window that makes the portfolio look comfortable is not the window that tests it.

---

## Executive Summary

The portfolio holds roughly 35% UK equities (Shell, AstraZeneca, HSBC, Unilever, Rio Tinto), 30% UK gilts (IGLT ETF), 25% investment-grade corporate bonds (SLXX ETF), and 10% gold. Reviewing it against a FTSE 100 benchmark produces a negative Information Ratio of −0.34 and a −2.62% active return over the 2023–2026 window. That number looks damning until you notice the portfolio is 55% bonds benchmarked against an all-equity index — structurally, it will underperform in equity bull markets regardless of what the manager does. The first recommendation is simply to change the benchmark to something that reflects the actual mandate.

The more substantive finding is about rate risk. The 55% combined allocation to IGLT and SLXX is a concentrated duration bet. When the mini-budget hit in September 2022, the stress tests show the bond sleeve drove the portfolio loss while equities partially recovered. The asset the strategy frames as "defensive" protection produced the largest stress drawdown. This is not a problem the calm-window volatility number will tell you about — annualised vol is 6.85%, the maximum drawdown is −6.68%, and the 95% VaR is £0.63M on a £100M book. Then the COVID worst day turns out to be 14 standard deviations from the model's estimate of normal, with a normal-distribution recurrence interval longer than the age of the universe. The September 2022 gilt crisis produced an estimated −13.2% portfolio loss — 11x the 99% VaR — driven by the bond sleeve. The model didn't understate the risk. It declared it impossible.

The notebook closes with four concrete recommendations: fix the benchmark, impose a duration DV01 limit, mandate historical scenario overrides as hard floors in the limit framework, and maintain a qualitative fragility register for the structural risks that price-based models can't see.

---

## Sections

| # | Title | What it covers |
|---|---|---|
| 1–2 | Portfolio Construction & Data | yfinance download, GLD GBP conversion, data quality checks (missing dates, outlier detection, Jarque-Bera normality test) |
| 3 | Core Risk & Performance Metrics | Annualised return/vol, beta, tracking error, max drawdown, historical VaR, parametric VaR, CVaR, Sharpe, Sortino, Information Ratio, rolling correlation heatmaps |
| 4 | Independent Risk Challenge Memo | Return attribution, Euler risk attribution (component contributions), rolling average correlation, active risk challenge |
| 5 | Credit Risk Analysis | SLXX rating distribution, modified duration cross-validation vs IGLT OLS regression, spread P&L sensitivity |
| 6 | Stress Testing | September 2022 gilt/LDI crisis and COVID-19 crash — coherent crisis-window methodology, sleeve-level attribution, limit breach analysis |
| 7 | Model Limitations & Controls | Assumptions register, sigma-event analysis (VaR failure proof), second-line governance framework |
| 8 | Interactive Risk Simulator | ipywidgets sliders for sleeve weights and correlation stress; historical scenario overlay; live metrics update |
| 9 | Conclusion | Final findings summary and independent recommendation |

---

## How to run

```bash
pip install "yfinance>=1.4.1" pandas numpy scipy matplotlib seaborn ipywidgets nbformat jupyter
jupyter notebook risk_review.ipynb
```

Run all cells from top to bottom. The notebook downloads live market data from Yahoo Finance at execution time — Sections 1–7 complete without any interaction required. Section 8 needs an active Jupyter session (browser, not nbconvert export) for the sliders to work; the HTML export will show the baseline state.

**Data windows used:**
- Calm window (portfolio construction + risk metrics): 2023-01-01 → 2026-01-01
- Stress window (crisis scenarios): 2020-01-01 → 2022-12-31

---

## Technical notes

**yfinance version matters.** This notebook requires yfinance 1.4.1 or later. Earlier versions hit Yahoo Finance rate limits that caused all tickers to fail silently. If you see `YFRateLimitError`, run `pip install --upgrade yfinance` before retrying.

**All formulas are manual.** VaR, CVaR, beta, tracking error, Euler risk attribution, duration P&L — everything is implemented as explicit numpy/scipy operations with the formula shown in a comment. The goal is auditability, not brevity.

**Stress test coherence.** Rather than summing each asset's worst independent drawdown (which overstates portfolio loss by combining returns from non-overlapping dates), the stress tests anchor each scenario on the driving asset's peak-to-trough window and measure every sleeve over those exact same dates. The 2022 scenario is anchored on IGLT; the COVID scenario on the FTSE 100.

**Duration figures.** SLXX modified duration is taken from the iShares factsheet (7.52y, May 2025 data). The Section 5 OLS cross-validation produces an empirical estimate of 9.51y — the gap is documented, and the factsheet figure is used for all P&L calculations.

**Weight normalisation in the simulator.** The Section 8 simulator normalises raw slider values to sum to 100% before computing any metric. If you set all four sliders to 25%, the result is identical to 50/50/50/50 — the relative proportions are what matter.

---

## Selected Outputs

### Stress Losses vs Standard Risk Limits
![Stress Summary](stress_summary.png)

### Tail Risk Blindspot — The Distribution the Model Couldn't See
![Model Blindspot](model_blindspot.png)

### SLXX Duration Cross-Validation (OLS vs Factsheet)
![SLXX Duration](slxx_duration.png)

### Return and Risk Attribution by Security
![Attribution](attribution.png)

---

## What I Learned

This project sharpened one distinction I hadn't fully internalised before building it: the difference between modelled risk and realised stress risk is not just a matter of degree — it is a matter of kind.

The portfolio looks well-behaved in the 2023–2026 calm window. Annualised volatility of 6.85%, a maximum drawdown under 7%, VaR inside £1M per day. All of those numbers are calculated correctly. None of them tell you that the bond allocation — framed as the defensive sleeve — is the dominant driver of loss in a rate-shock scenario, or that the worst day of COVID-19 sits 14 standard deviations from the model's distribution. The model didn't underestimate that event. It declared it impossible.

The practical lesson is that second-line risk work is not about computing more precise VaR estimates. It is about maintaining visibility of the risks that statistical models structurally cannot see: duration concentration, correlation breakdown, and the kind of structural fragility in markets (like LDI leverage) that only shows up in the plumbing, not the price series. Building the stress tests and the sigma-event analysis from scratch — no libraries, every formula in a comment — made that concrete in a way that reading about it does not.

---

## File structure

```
.
├── risk_review.ipynb          # Main deliverable
├── README.md                  # This file
├── build_notebook_s1s2.py     # Builder: Sections 1–2
├── append_section3.py         # Builder: Section 3
├── append_section4.py         # Builder: Section 4
├── append_section5.py         # Builder: Section 5
├── append_section6.py         # Builder: Section 6
├── append_section7.py         # Builder: Section 7
├── append_section8.py         # Builder: Section 8
├── append_section9.py         # Builder: Section 9
└── *.png                      # Charts saved during execution
```

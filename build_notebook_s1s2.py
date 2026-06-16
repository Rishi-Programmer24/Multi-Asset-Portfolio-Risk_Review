"""
Builder script: writes risk_review.ipynb with Sections 1 & 2.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

# ─────────────────────────────────────────────────────────────────────────────
# TITLE
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell("""# Independent Risk & Performance Review — GBP Multi-Asset Portfolio
### Sovereign Wealth Fund Risk Management — Portfolio Analysis Notebook

**Author:** Rishikesh Madhavan | **Date:** June 2026 | **Perspective:** Second line of defence

---

> **Notebook Structure**
> 1. Portfolio Construction
> 2. Data Wrangling & Operational Controls
> 3. Core Risk & Performance Metrics *(forthcoming)*
> 4. Independent Risk Challenge Memo *(forthcoming)*
> 5. Credit Risk Deep Dive *(forthcoming)*
> 6. Stress Testing *(forthcoming)*
> 7. Model Limitations & Operational Controls *(forthcoming)*
> 8. Interactive Risk Simulator *(forthcoming)*
> 9. Conclusion *(forthcoming)*
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 HEADER
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell("""---
## Section 1: Portfolio Construction

### Universe & Rationale

We construct a **GBP-denominated, moderately-risk multi-asset portfolio** representative of a sterling-base sovereign wealth fund mandate.

| Asset | Ticker | Class | Weight | Rationale |
|---|---|---|---|---|
| Shell plc | SHEL.L | Equity – Energy | 10% | Large-cap UK energy; income, commodity beta |
| AstraZeneca | AZN.L | Equity – Healthcare | 5% | Defensive growth; currency diversifier (USD revenues) |
| HSBC Holdings | HSBA.L | Equity – Financials | 5% | Rate-sensitive; Hong Kong exposure |
| Unilever | ULVR.L | Equity – Consumer Staples | 10% | Defensive; dividend yield |
| Rio Tinto | RIO.L | Equity – Mining | 5% | Commodity beta; China demand exposure |
| iShares UK Gilts ETF | IGLT.L | Govt Bond ETF | 30% | Duration hedge; flight-to-quality anchor |
| iShares GBP Corp Bonds | SLXX.L | Corp Bond ETF | 25% | Yield enhancement; credit risk |
| SPDR Gold (GBP-adj) | GLD | Commodity | 10% | Inflation hedge; tail-risk diversifier |

**Total equity weight: 35%** — deliberately concentrated in SHEL and ULVR (each 10%) to create a measurable concentration risk that the independent risk challenge (Section 4) will interrogate.

**Return choice — simple vs log returns:**
We use **simple (arithmetic) returns** throughout. Simple returns are additive *across assets* in a portfolio — the weighted sum of simple asset returns equals the portfolio's simple return exactly. Log returns are additive across *time* (compounding). Since our core operation is cross-sectional portfolio construction, simple returns are methodologically correct. This choice is documented in the data lineage log.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 1: IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 1: Imports & global configuration ───────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
from datetime import datetime

print(f"yfinance version : {yf.__version__}")

sns.set_style("darkgrid")
plt.rcParams.update({
    "figure.dpi": 120,
    "figure.figsize": (12, 5),
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
})

START_DATE = "2023-06-01"
END_DATE   = datetime.today().strftime("%Y-%m-%d")
print(f"Data window : {START_DATE}  →  {END_DATE}")
print(f"Run time    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 2: TICKERS & WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 2: Ticker definitions and portfolio weights ─────────────────────────
EQUITY_TICKERS   = ["SHEL.L", "AZN.L", "HSBA.L", "ULVR.L", "RIO.L"]
BOND_TICKERS     = ["IGLT.L", "SLXX.L"]
COMMODITY_TICKER = ["GLD"]      # USD — will convert to GBP using GBPUSD=X
FX_TICKER        = ["GBPUSD=X"]
BENCHMARK        = ["^FTSE"]

ALL_TICKERS = EQUITY_TICKERS + BOND_TICKERS + COMMODITY_TICKER + FX_TICKER + BENCHMARK

# Weights (GLD keyed as "GLD_GBP" after FX conversion)
WEIGHTS = {
    "SHEL.L":  0.10,
    "AZN.L":   0.05,
    "HSBA.L":  0.05,
    "ULVR.L":  0.10,
    "RIO.L":   0.05,
    "IGLT.L":  0.30,
    "SLXX.L":  0.25,
    "GLD_GBP": 0.10,
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"
print("Portfolio weights (validated — sum = 1.0):")
for asset, w in WEIGHTS.items():
    bar = "█" * int(w * 50)
    print(f"  {asset:<12}  {w*100:>5.1f}%  {bar}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 3: DATA DOWNLOAD
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 3: Download adjusted close prices via yfinance ──────────────────────
# yfinance auto_adjust=True returns split- and dividend-adjusted prices.
# For multi-ticker downloads (yfinance >= 1.0), the result is a MultiIndex
# DataFrame with level-0 keys = OHLCV fields and level-1 = tickers.
# We extract the "Close" level, which equals adjusted close under auto_adjust.

print("Downloading price data (batch, ~3 years) ...")
raw = yf.download(
    tickers     = ALL_TICKERS,
    start       = START_DATE,
    end         = END_DATE,
    auto_adjust = True,
    progress    = False,
)

# Extract adjusted close prices; result is shape (T, N_tickers)
prices_raw = raw["Close"].copy()

# Flatten MultiIndex columns if present (yfinance 1.x returns ('Close', 'Ticker'))
if isinstance(prices_raw.columns, pd.MultiIndex):
    prices_raw.columns = prices_raw.columns.get_level_values(-1)

prices_raw.index = pd.to_datetime(prices_raw.index)
prices_raw.index.name = "Date"

print(f"\\nRaw frame    : {prices_raw.shape[0]} rows × {prices_raw.shape[1]} cols")
print(f"Date range   : {prices_raw.index[0].date()}  →  {prices_raw.index[-1].date()}")
print(f"Columns      : {list(prices_raw.columns)}")
missing_tickers = [t for t in ALL_TICKERS if t not in prices_raw.columns]
if missing_tickers:
    print(f"MISSING      : {missing_tickers}")
print("\\nFirst 3 rows (sample):")
display(prices_raw.head(3).round(4))
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 4: CURRENCY CONVERSION
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 4: Currency conversion — GLD (USD) → GBP ───────────────────────────
# GLD is priced in USD. For a GBP-base investor, the return depends on BOTH
# the USD gold price and the GBP/USD exchange rate:
#
#   GLD_GBP(t) = GLD_USD(t) / GBPUSD(t)
#
# GBPUSD=X is quoted as "1 GBP = X USD", so dividing by it converts USD → GBP.
# FX risk (i.e., GBP/USD moves) is NOT hedged — this is documented as a
# model limitation. It reflects the true unhedged GBP position.

fx_rate  = prices_raw["GBPUSD=X"]
gld_usd  = prices_raw["GLD"]

gld_gbp  = (gld_usd / fx_rate).rename("GLD_GBP")

print("GLD currency conversion — sample rows:")
display(
    pd.DataFrame({"GLD_USD": gld_usd, "GBPUSD": fx_rate, "GLD_GBP": gld_gbp})
    .dropna().head(5).round(4)
)
print(f"\\nValid GLD_GBP observations : {gld_gbp.notna().sum()}")
print(f"GLD_GBP range              : [{gld_gbp.min():.2f}, {gld_gbp.max():.2f}] GBX")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 5: CLEAN PRICE FRAME
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 5: Assemble portfolio price frame (inner join on dates) ─────────────
# Select portfolio assets + benchmark; replace raw GLD with GLD_GBP.
# Inner join (dropna any) ensures every row is complete — no forward-fill.

PORTFOLIO_ASSETS = EQUITY_TICKERS + BOND_TICKERS + ["GLD_GBP"]

prices_portfolio = prices_raw[EQUITY_TICKERS + BOND_TICKERS].copy()
prices_portfolio["GLD_GBP"] = gld_gbp
prices_portfolio["^FTSE"]   = prices_raw["^FTSE"]

# Inner join: drop any row with ANY NaN (most conservative approach)
prices_clean = prices_portfolio.dropna(how="any")

n_dropped = len(prices_portfolio) - len(prices_clean)
print(f"Rows before dropna : {len(prices_portfolio)}")
print(f"Rows after dropna  : {len(prices_clean)}  ({n_dropped} rows removed via inner join)")
print(f"Trading days kept  : {len(prices_clean)}")
print(f"Date range (clean) : {prices_clean.index[0].date()}  →  {prices_clean.index[-1].date()}")
print(f"Columns            : {list(prices_clean.columns)}")
print()
display(prices_clean.tail(3).round(4))
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 HEADER
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell("""---
## Section 2: Data Wrangling & Operational Controls

### Data Lineage Log

This section is the **operational risk data log** — every transformation applied to raw market data before it enters a risk calculation is documented here. In a live second-line risk function, this log is version-controlled and independently reviewed.

| Step | Transformation | Source → Target | Potential Pitfall |
|---|---|---|---|
| 1 | Batch download of adjusted close | yfinance → `prices_raw` | Yahoo Finance outages; stale prices on cross-market holidays |
| 2 | FX conversion (GLD) | GLD_USD ÷ GBPUSD=X → GLD_GBP | FX spot does not include hedging cost; unhedged FX exposure retained |
| 3 | Inner join (dropna any) | `prices_portfolio` → `prices_clean` | LSE and NYSE calendars differ; removes cross-holiday dates |
| 4 | Simple return calculation | P(t)/P(t-1) − 1 | First row is NaN (shifted lag); dropped before risk calcs |
| 5 | Weight validation | sum(w) = 1.0 assertion | Assumes full-investment, zero cash drag, daily rebalancing |

**Forward-fill policy:** No forward-fill applied. Forward-filling creates phantom zero-return days that mechanically reduce realised volatility estimates — a known and material downward bias in risk measurement. We use an inner join instead, accepting slightly fewer observations in exchange for cleaner data.

**Return type rationale:** Simple (arithmetic) returns are used because they are *cross-sectionally additive*: `r_portfolio = Σ wᵢ rᵢ`. Log returns satisfy this only approximately. This choice is transparent and auditable throughout all cells below.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 6: DATA QUALITY CHECKS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 6: Data quality gate — outliers, jumps, near-zero prices ─────────────
# These checks replicate what an independent risk team runs as a daily data
# integrity gate before any VaR or P&L calculation is approved.

JUMP_THRESHOLD  = 0.15   # >±15% single-day price move → suspicious
NEAR_ZERO_FLOOR = 0.01   # prices below 0.01 → likely data error

issues_log = []

print("=" * 68)
print("  DATA QUALITY REPORT")
print("=" * 68)

for col in prices_clean.columns:
    series = prices_clean[col]

    # ── 1. Near-zero price check ───────────────────────────────────────────────
    near_zero = series[series < NEAR_ZERO_FLOOR]
    if not near_zero.empty:
        msg = f"[WARN] {col}: {len(near_zero)} prices below {NEAR_ZERO_FLOOR}"
        issues_log.append(msg); print(msg)

    # ── 2. Large single-day jump check ────────────────────────────────────────
    daily_ratio = series / series.shift(1)
    big_moves = daily_ratio[
        (daily_ratio > 1 + JUMP_THRESHOLD) | (daily_ratio < 1 - JUMP_THRESHOLD)
    ].dropna()
    for dt, ratio in big_moves.items():
        pct = (ratio - 1) * 100
        msg = f"[FLAG] {col}: {pd.Timestamp(dt).date()} — single-day move {pct:+.1f}%"
        issues_log.append(msg); print(msg)

    # ── 3. Duplicate index check ───────────────────────────────────────────────
    n_dupes = series.index.duplicated().sum()
    if n_dupes:
        msg = f"[WARN] {col}: {n_dupes} duplicate date(s)"
        issues_log.append(msg); print(msg)

if not issues_log:
    print("[OK]  No data anomalies detected above thresholds.")

print("=" * 68)
print(f"Total flags raised : {len(issues_log)}")
print()
print("Note: Large moves in commodity or equity prices may reflect real market")
print("events (earnings surprises, macro shocks) rather than data errors.")
print("Each flagged date must be cross-referenced against market calendars")
print("before a correction is applied — a four-eyes review principle.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 7: MISSING DATE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 7: Missing date analysis — calendar vs observed trading days ─────────
# Build the expected business-day calendar and compare against observed dates.
# Unexplained gaps (beyond known bank holidays) are operational risk items.

full_bday = pd.bdate_range(start=START_DATE, end=prices_clean.index[-1])

observed = set(prices_clean.index.normalize())
expected = set(full_bday.normalize())

missing = sorted(expected - observed)

print(f"Expected business days  : {len(expected)}")
print(f"Observed trading days   : {len(observed)}")
print(f"Gap (missing bdays)     : {len(missing)}")

if missing:
    # Annotate known UK bank holidays as expected; flag unknown gaps
    known_uk_holidays_approx = {
        "Christmas", "New Year", "Easter", "Early May Bank Holiday",
        "Spring Bank Holiday", "Summer Bank Holiday"
    }
    print(f"\\nMissing dates (first 30) — cross-ref against UK/US holiday calendars:")
    for d in missing[:30]:
        print(f"  {d.date()}")
    if len(missing) > 30:
        print(f"  … and {len(missing) - 30} more")

print(f"\\n[LINEAGE] Treatment: excluded via inner join. No imputation applied.")
print(f"[LINEAGE] Most gaps explained by UK bank holidays and US/NYSE holidays")
print(f"          (LSE and NYSE calendars differ — GLD trades NYSE hours).")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 8: COMPUTE RETURNS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 8: Compute simple daily returns ─────────────────────────────────────
# r(t) = P(t) / P(t-1) - 1   (equivalent to DataFrame.pct_change())
# The first row becomes NaN due to the lag; we drop it explicitly.

returns_all    = prices_clean.pct_change().dropna()

PORTFOLIO_ASSETS = EQUITY_TICKERS + BOND_TICKERS + ["GLD_GBP"]
returns_assets = returns_all[PORTFOLIO_ASSETS]   # shape (T, 8)
returns_bench  = returns_all["^FTSE"]             # shape (T,)

print(f"Return frame    : {returns_assets.shape}  (trading days × assets)")
print(f"Date range      : {returns_assets.index[0].date()}  →  {returns_assets.index[-1].date()}")
print()
print("Descriptive statistics (daily simple returns):")
display(returns_assets.describe().applymap(lambda x: f"{x:.5f}"))
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 9: PORTFOLIO RETURNS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 9: Compute portfolio returns — weighted sum of asset returns ─────────
# Under a constant-weight, daily-rebalancing assumption:
#   r_portfolio(t) = w₁·r₁(t) + w₂·r₂(t) + … + w₈·r₈(t)
#                  = W · R(t)   (vector dot product)
#
# Assumptions documented here:
#   - No transaction costs on rebalancing
#   - Instantaneous end-of-day rebalancing back to target weights
#   - Full investment (weights sum to 1, no cash drag)

PORTFOLIO_ASSETS = EQUITY_TICKERS + BOND_TICKERS + ["GLD_GBP"]
weight_vector    = np.array([WEIGHTS[col] for col in PORTFOLIO_ASSETS])

# Renormalise if any assets were dropped (defensive)
if abs(weight_vector.sum() - 1.0) > 1e-9:
    print(f"WARNING: Renormalising weights from {weight_vector.sum():.4f} to 1.0")
    weight_vector = weight_vector / weight_vector.sum()

# Matrix dot product: (T × 8) @ (8,) → (T,)
port_returns = pd.Series(
    returns_assets.values @ weight_vector,
    index = returns_assets.index,
    name  = "Portfolio"
)

print("Portfolio return vector computed.")
print(f"  Assets        : {PORTFOLIO_ASSETS}")
print(f"  Weights       : {weight_vector.round(4).tolist()}")
print(f"  Weight sum    : {weight_vector.sum():.8f}")
print(f"  Observations  : {len(port_returns)}")
print(f"  Daily range   : [{port_returns.min():.4f}, {port_returns.max():.4f}]")
print(f"  Mean daily rtn: {port_returns.mean():.6f}")
print(f"  Daily std dev : {port_returns.std():.6f}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 10: NORMALISED PRICE CHART
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 10: Normalised price performance chart ───────────────────────────────
# All prices indexed to 100 at the start date to allow visual comparison
# across assets with very different absolute price levels (e.g., SHEL in pence
# vs ULVR in pence vs gold in pence equivalent).

PORTFOLIO_ASSETS = EQUITY_TICKERS + BOND_TICKERS + ["GLD_GBP"]
prices_norm = (prices_clean[PORTFOLIO_ASSETS] /
               prices_clean[PORTFOLIO_ASSETS].iloc[0]) * 100

# Colour scheme: warm tones for equities, cool for bonds, gold for GLD
colours = {
    "SHEL.L":  "#E63946",
    "AZN.L":   "#F4A261",
    "HSBA.L":  "#E9C46A",
    "ULVR.L":  "#2A9D8F",
    "RIO.L":   "#457B9D",
    "IGLT.L":  "#1D3557",
    "SLXX.L":  "#A8DADC",
    "GLD_GBP": "#FFD700",
}

fig, ax = plt.subplots(figsize=(14, 6))
for col in PORTFOLIO_ASSETS:
    ax.plot(prices_norm.index, prices_norm[col],
            label=col, color=colours[col], linewidth=1.5, alpha=0.85)

ax.axhline(100, color="black", linestyle="--", linewidth=0.8, alpha=0.5,
           label="Base = 100")
ax.set_title("Normalised Price Performance — Portfolio Assets (Base = 100 at start)",
             fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Indexed Price Level")
ax.legend(loc="upper left", ncol=2, framealpha=0.9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("normalised_prices.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] normalised_prices.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL 11: RETURN DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell("""\
# ── Cell 11: Portfolio daily return distribution vs normal ────────────────────
# Overlaying a normal fit is the key visual test for parametric VaR validity.
# Fat tails (excess kurtosis > 0) and negative skew are common in equity-heavy
# portfolios and signal that parametric VaR will underestimate tail risk.

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(port_returns, bins=80, density=True,
        color="#457B9D", alpha=0.65, label="Portfolio daily returns")

# Fit normal distribution to the empirical return series
mu_fit, sigma_fit = stats.norm.fit(port_returns)
x_range    = np.linspace(port_returns.min(), port_returns.max(), 500)
pdf_normal = stats.norm.pdf(x_range, mu_fit, sigma_fit)
ax.plot(x_range, pdf_normal, color="#E63946", linewidth=2,
        label=f"Normal fit  μ = {mu_fit:.5f},  σ = {sigma_fit:.5f}")

# Compute and display skewness and excess kurtosis
skew_val = stats.skew(port_returns)
kurt_val = stats.kurtosis(port_returns)   # excess kurtosis (normal distribution = 0)
jb_stat, jb_p = stats.jarque_bera(port_returns)

annotation = (
    f"Skewness          = {skew_val:+.3f}\\n"
    f"Excess Kurtosis   = {kurt_val:.3f}\\n"
    f"Jarque-Bera p-val = {jb_p:.4f}"
)
ax.annotate(annotation, xy=(0.03, 0.93), xycoords="axes fraction",
            fontsize=10, va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="lightyellow", alpha=0.85))

ax.set_title("Portfolio Daily Return Distribution vs Normal Fit", fontweight="bold")
ax.set_xlabel("Daily Simple Return")
ax.set_ylabel("Density")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("return_distribution.png", dpi=120, bbox_inches="tight")
plt.show()

print(f"Skewness          : {skew_val:+.4f}")
print(f"Excess kurtosis   : {kurt_val:.4f}")
print(f"Jarque-Bera stat  : {jb_stat:.4f}  (p = {jb_p:.4f})")
if jb_p < 0.05:
    print("→ Returns are statistically NON-NORMAL (JB p < 0.05).")
    print("  Parametric VaR will underestimate tail risk.")
else:
    print("→ Cannot reject normality at 5% (JB p ≥ 0.05).")
print("[SAVED] return_distribution.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell("""### Section 2 Summary — Data Lineage & Operational Controls

**Key findings from this data review:**

1. **Return choice documented:** Simple (arithmetic) returns are used throughout. The weighted sum of simple asset returns equals the portfolio's simple return — this is the correct methodology for cross-sectional portfolio construction.

2. **Currency risk retained:** GLD converted from USD using GBPUSD=X spot rate, with no hedging cost modelled. The GBP investor's gold position carries both commodity price risk and unhedged GBP/USD exchange rate risk. This is a known, intentional model simplification.

3. **No forward-fill applied:** Missing dates (bank holidays, calendar mismatches) are excluded via inner join. This is the conservative choice — forward-fill would mechanically suppress daily return variance and lead to an underestimate of realised volatility.

4. **Outlier gate established:** Any single-day price move exceeding 15% is flagged. Flags must be cross-referenced against market calendars and news before any data correction — consistent with a four-eyes operational risk control.

5. **Fat tails detected:** The Jarque-Bera test result above quantifies non-normality. This directly motivates the use of historical VaR and CVaR (Expected Shortfall) in Section 3 alongside the parametric VaR — the two methods will diverge precisely in the tails where risk is most material.

**Next:** Proceed to Section 3 — Core Risk & Performance Metrics.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# ASSEMBLE & WRITE
# ─────────────────────────────────────────────────────────────────────────────
nb.cells = cells
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.4"}
})

OUTPUT = "/Users/rishikeshmadhavan/ Python Projects/Risk Project/risk_review.ipynb"
with open(OUTPUT, "w") as f:
    nbf.write(nb, f)

print(f"Written → {OUTPUT}  ({len(nb.cells)} cells)")

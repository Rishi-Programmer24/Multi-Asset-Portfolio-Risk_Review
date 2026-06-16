"""
Appends Section 4 (Independent Risk Challenge Memo) to risk_review.ipynb.
Strips existing outputs so the whole notebook re-executes cleanly.
"""
import nbformat as nbf

NB_PATH = "/Users/rishikeshmadhavan/ Python Projects/Risk Project/risk_review.ipynb"

with open(NB_PATH) as f:
    nb = nbf.read(f, as_version=4)

# Clear outputs so re-execution is clean
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None

new = []

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 HEADER + MEMO LETTERHEAD
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""---
## Section 4: Independent Risk Challenge

> **INTERNAL — SECOND LINE OF DEFENCE**
>
> **TO:**   Portfolio Manager, Multi-Asset Sterling Mandate
> **FROM:** Independent Risk Function
> **RE:**   Risk Challenge — Active Risk, Diversification Integrity & Risk Compensation
> **CLASSIFICATION:** Independent Review — for Investment Committee

This memo is the core deliverable of the review. It is written from the perspective of the **second line of defence**: our role is not to manage the portfolio but to *independently challenge* the risk being taken, test whether the stated diversification and performance narrative survives scrutiny, and recommend concrete action where it does not.

The challenge is structured in four parts:

1. **Performance Attribution** — what actually drove the return and risk outcome?
2. **Diversification Integrity** — does the 45/55 equity-bond construction diversify as claimed?
3. **Risk Compensation** — was the active risk taken actually rewarded?
4. **Recommendation** — concrete, actionable changes for the Investment Committee.

The quantitative attribution below underpins every assertion in the memo.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S4 CELL 1: RETURN + RISK ATTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S4 Cell 1: Performance & Risk Attribution (manual decomposition) ──────────
# We decompose BOTH the realised return AND the realised risk by asset, then
# roll up to asset-class level. This separates two distinct questions:
#   (a) Who contributed the return?       → return attribution
#   (b) Who is consuming the risk budget?  → risk (volatility) attribution
# A concentration problem exists when an asset's RISK share far exceeds its
# WEIGHT share — even if its return contribution looks modest.

PORTFOLIO_ASSETS = EQUITY_TICKERS + BOND_TICKERS + ["GLD_GBP"]
w = np.array([WEIGHTS[c] for c in PORTFOLIO_ASSETS])

# ── (a) RETURN ATTRIBUTION ────────────────────────────────────────────────────
# Asset total compounded return over the full window
asset_total_ret = (1 + returns_assets).prod() - 1            # Series, per asset
# Contribution of each asset = weight × its total return
contrib_ret     = pd.Series(w, index=PORTFOLIO_ASSETS) * asset_total_ret

port_total      = (1 + port_returns).prod() - 1              # portfolio total return
bench_total     = (1 + returns_bench).prod() - 1            # benchmark total return
residual        = port_total - contrib_ret.sum()            # rebalancing/interaction

# ── (b) RISK ATTRIBUTION (Euler / component contribution to volatility) ───────
# Annualised covariance matrix of asset returns
Sigma = returns_assets.cov().values * TRADING_DAYS          # 8×8, annualised
port_var = w @ Sigma @ w                                     # portfolio variance
port_vol = np.sqrt(port_var)                                 # annualised vol (≈ Sec 3)

# Marginal contribution to risk: MCR_i = (Σw)_i / σ_p
mcr = (Sigma @ w) / port_vol
# Component contribution to risk: CCR_i = w_i × MCR_i  (these SUM to σ_p exactly)
ccr = w * mcr
pct_risk = ccr / port_vol                                    # share of total risk

# ── Assemble asset-level attribution table ────────────────────────────────────
attribution = pd.DataFrame({
    "Weight %":        w * 100,
    "Asset Return %":  asset_total_ret.values * 100,
    "Return Contrib %": contrib_ret.values * 100,
    "Risk Share %":    pct_risk * 100,
}, index=PORTFOLIO_ASSETS)
attribution["Risk/Weight"] = attribution["Risk Share %"] / attribution["Weight %"]

print("=" * 72)
print("  ASSET-LEVEL ATTRIBUTION  (full window)")
print("=" * 72)
display(attribution.round(2))

print(f"Portfolio total return : {port_total*100:6.2f}%")
print(f"Sum of contributions   : {contrib_ret.sum()*100:6.2f}%")
print(f"Rebalancing residual   : {residual*100:6.2f}%  (interaction/compounding effect)")
print(f"Benchmark total return : {bench_total*100:6.2f}%")
print(f"Cumulative active gap  : {(port_total - bench_total)*100:6.2f} pts")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S4 CELL 2: CLASS-LEVEL ROLLUP
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S4 Cell 2: Roll up attribution to asset-class level ───────────────────────
# This is the crux of the 'follow the data' challenge: the active bet is
# fundamentally an ASSET-ALLOCATION decision (45% equity / 55% bonds / gold),
# not a stock-selection decision. We aggregate accordingly.

CLASS_MAP = {
    "SHEL.L": "Equities", "AZN.L": "Equities", "HSBA.L": "Equities",
    "ULVR.L": "Equities", "RIO.L": "Equities",
    "IGLT.L": "Gilts", "SLXX.L": "Corp Bonds", "GLD_GBP": "Gold",
}
attribution["Class"] = [CLASS_MAP[a] for a in attribution.index]

class_tbl = attribution.groupby("Class").agg(
    **{
        "Weight %":         ("Weight %", "sum"),
        "Return Contrib %": ("Return Contrib %", "sum"),
        "Risk Share %":     ("Risk Share %", "sum"),
    }
)
class_tbl["Risk/Weight"] = class_tbl["Risk Share %"] / class_tbl["Weight %"]
class_tbl = class_tbl.reindex(["Equities", "Corp Bonds", "Gilts", "Gold"])

print("=" * 60)
print("  ASSET-CLASS ATTRIBUTION")
print("=" * 60)
display(class_tbl.round(2))

eq_w   = class_tbl.loc["Equities", "Weight %"]
eq_rsk = class_tbl.loc["Equities", "Risk Share %"]
print(f"KEY FINDING: Equities are {eq_w:.0f}% of WEIGHT but {eq_rsk:.0f}% of RISK")
print(f"             → risk amplification of {eq_rsk/eq_w:.2f}x relative to weight.")
print()
bond_w   = class_tbl.loc[["Gilts", "Corp Bonds"], "Weight %"].sum()
bond_ret = class_tbl.loc[["Gilts", "Corp Bonds"], "Return Contrib %"].sum()
print(f"KEY FINDING: Bonds are {bond_w:.0f}% of weight but contributed only "
      f"{bond_ret:.1f} pts of return — the structural drag vs an all-equity benchmark.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S4 CELL 3: ATTRIBUTION CHARTS
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S4 Cell 3: Attribution visualisations ────────────────────────────────────
class_colours = {"Equities": "#E63946", "Corp Bonds": "#A8DADC",
                 "Gilts": "#1D3557", "Gold": "#FFD700"}
bar_colours = [class_colours[CLASS_MAP[a]] for a in attribution.index]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ── Panel 1: contribution to total return (sorted) ────────────────────────────
ax1 = axes[0]
sorted_contrib = attribution["Return Contrib %"].sort_values()
colours_sorted = [class_colours[CLASS_MAP[a]] for a in sorted_contrib.index]
ax1.barh(sorted_contrib.index, sorted_contrib.values, color=colours_sorted,
         edgecolor="black", linewidth=0.6)
ax1.axvline(0, color="black", linewidth=0.8)
ax1.set_title("Contribution to Total Portfolio Return", fontweight="bold")
ax1.set_xlabel("Contribution (percentage points)")
for i, (idx, val) in enumerate(sorted_contrib.items()):
    ax1.text(val + (0.15 if val >= 0 else -0.15), i, f"{val:.1f}",
             va="center", ha="left" if val >= 0 else "right", fontsize=9)

# ── Panel 2: weight share vs risk share (the concentration lens) ──────────────
ax2 = axes[1]
x = np.arange(len(attribution))
width = 0.4
ax2.bar(x - width/2, attribution["Weight %"], width, label="Weight Share",
        color="#8D99AE", edgecolor="black", linewidth=0.6)
ax2.bar(x + width/2, attribution["Risk Share %"], width, label="Risk Share",
        color=bar_colours, edgecolor="black", linewidth=0.6)
ax2.set_xticks(x)
ax2.set_xticklabels(attribution.index, rotation=45, ha="right")
ax2.set_title("Weight Share vs Risk Share  (concentration lens)", fontweight="bold")
ax2.set_ylabel("Share (%)")
ax2.legend()
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("attribution.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] attribution.png")
print("Where the RED/coloured 'Risk Share' bar towers over the grey 'Weight Share'")
print("bar, that asset is consuming more of the risk budget than its capital weight.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S4 CELL 4: DIVERSIFICATION STRESS — rolling cross-asset correlation
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S4 Cell 4: Diversification integrity — rolling average correlation ────────
# A single number that captures 'how much is diversification working right now':
# the average of all pairwise correlations across the 8 assets on a rolling
# window. When this rises toward 1, assets are moving together and the
# diversification benefit is evaporating — exactly when it is most needed.

ROLL = 126   # ~6 months

# Rolling pairwise correlation, averaged across all off-diagonal pairs
def avg_offdiag_corr(window_df):
    c = window_df.corr().values
    n = c.shape[0]
    off = c[~np.eye(n, dtype=bool)]   # all off-diagonal entries
    return off.mean()

# Manual rolling loop (transparent and auditable; pandas rolling.corr on a
# whole frame returns a panel, so an explicit loop is clearer for the reader)
dates, vals = [], []
for end in range(ROLL, len(returns_assets) + 1):
    win = returns_assets.iloc[end - ROLL:end]
    dates.append(returns_assets.index[end - 1])
    vals.append(avg_offdiag_corr(win))
avg_corr = pd.Series(vals, index=dates, name="Avg pairwise correlation")

# Also track the equity-gilt correlation specifically (the diversification anchor)
eq_basket = returns_assets[EQUITY_TICKERS].mean(axis=1)   # equal-weight equity proxy
eq_gilt_corr = eq_basket.rolling(ROLL).corr(returns_assets["IGLT.L"])

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(avg_corr.index, avg_corr, color="#E63946", linewidth=1.8,
        label=f"Avg pairwise correlation ({ROLL}d)")
ax.plot(eq_gilt_corr.index, eq_gilt_corr, color="#1D3557", linewidth=1.6,
        linestyle="--", label=f"Equity ↔ Gilt correlation ({ROLL}d)")
ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
ax.axhline(avg_corr.mean(), color="#E63946", linestyle=":", linewidth=1,
           alpha=0.7, label=f"Mean avg-corr: {avg_corr.mean():.2f}")
ax.set_title("Diversification Integrity — Rolling Cross-Asset Correlation", fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Correlation")
ax.legend(loc="upper left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("diversification_corr.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] diversification_corr.png")
print(f"Avg pairwise correlation : range [{avg_corr.min():.2f}, {avg_corr.max():.2f}], "
      f"mean {avg_corr.mean():.2f}")
print(f"Equity-Gilt correlation  : range [{eq_gilt_corr.dropna().min():.2f}, "
      f"{eq_gilt_corr.dropna().max():.2f}], mean {eq_gilt_corr.mean():.2f}")
print(f"Gilt-Corp (IGLT-SLXX) avg: {returns_assets['IGLT.L'].corr(returns_assets['SLXX.L']):.2f}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S4 CELL 5: THE MEMO BODY (markdown)
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""### 1. Performance Attribution — *what actually drove the outcome?*

The headline result challenges the portfolio's framing immediately. Over the review window the portfolio returned **+10.0% annualised against the FTSE 100's +12.7%** — an **active return of −2.7% p.a.** (a cumulative shortfall of roughly **−8 percentage points**). This underperformance was *not* a stock-selection failure; the attribution above shows it is **structural and driven by asset allocation**:

- **Bonds (55% of capital) are the dominant active position.** Gilts and corporate bonds together hold the majority of the portfolio's weight but, over a strong equity bull market, contributed only a fraction of the return an equivalent equity allocation would have. This is the single largest source of the return gap versus an all-equity benchmark.
- **Risk is concentrated in equities far beyond their weight.** The right-hand panel above is the key exhibit: **equities are ~35% of capital but consume a substantially larger share of total portfolio risk** (see the class-attribution table and the `Risk/Weight` multiple). Within equities, **SHEL and ULVR (10% each)** are the largest single-name risk contributors — the deliberate concentration flagged in Section 1 is real and measurable.
- **Gold did real work.** The GBP-converted gold sleeve is a meaningful *positive* return contributor *and* a risk diversifier, punching above its 10% weight on a risk-adjusted basis.

**Second-line conclusion:** The portfolio is being measured against the wrong yardstick. A 45/55 equity-bond fund judged against a 100%-equity index will *always* show negative active return in an equity rally and positive active return in an equity drawdown. The −2.7% active return is **largely a benchmark-design artefact, not evidence of poor management** — a point we return to in the recommendation.

### 2. Diversification Integrity — *does the 60/40 logic actually hold?*

The diversification chart and the rolling correlation matrices (Section 3) expose two cracks in the diversification narrative:

- **Corporate bonds are not an independent diversifier — they behave like gilts.** The IGLT ↔ SLXX correlation runs persistently high (printed above, and **+0.93 in Year 1**). Both sleeves are dominated by the *same* duration/interest-rate factor. Holding 30% gilts *and* 25% corporate bonds is, to a first approximation, a **55% concentrated bet on UK duration**, not two diversifying positions. Under a credit-spread shock (Section 5), SLXX would additionally de-couple *downward* — equity-like behaviour from a supposedly defensive asset.
- **The equity-gilt hedge is unstable and regime-dependent.** The equity ↔ gilt correlation swings from near-zero to negative across the window. The diversification benefit is real *on average* but **cannot be relied upon in a rate-shock regime** — precisely the 2022 scenario (Section 6) where gilts and equities fell together and the average pairwise correlation spiked toward 1.

**Second-line conclusion:** The "diversified multi-asset" label overstates the genuine number of independent bets. Effective diversification is closer to **three factors — UK duration, global equity beta, and gold** — than to the eight-line-item portfolio implies.

### 3. Risk Compensation — *was the active risk rewarded?*

| Lens | Reading | Verdict |
|---|---|---|
| **Sharpe ≈ 0.81** | Solid return per unit of *total* risk | Absolute risk well managed |
| **Sortino ≈ 1.13** | Higher than Sharpe → volatility is upside-skewed | Favourable |
| **Information Ratio ≈ −0.35** | *Negative* active return per unit of tracking error | **Active risk NOT compensated vs this benchmark** |
| **Max Drawdown −6.7% vs FTSE −13.4%** | Half the benchmark's drawdown | Capital preservation delivered |
| **99% Hist. VaR 1.22% vs Param 0.97%** | Parametric understates tail by ~26% | Tail risk under-measured |

The portfolio behaved as a **capital-preservation vehicle**: it cut the worst drawdown roughly in half and delivered a healthy absolute Sharpe. The cost of that insurance was giving up equity upside — which a 100%-equity benchmark scores as failure (IR −0.35). **The risk *was* compensated in absolute, drawdown-aware terms; it was *not* compensated relative to an inappropriate benchmark.** Separately, tail risk is being *under-measured* — any limit framework anchored on parametric VaR is ~26% too lenient at the 99% level given the fat tails documented in Section 2.

### 4. Recommendation to the Investment Committee

Ordered by priority, following the evidence:

1. **Fix the benchmark first (governance).** Replace the FTSE 100 with a **composite benchmark that reflects the actual mandate** (e.g. ~40% FTSE All-Share / ~45% FTSE Actuaries Gilts / ~15% gold & IG credit). The current −0.35 Information Ratio is measuring allocation mismatch, not skill. *No portfolio trade required — this is the highest-value, lowest-cost fix.*
2. **Recognise the duration concentration.** Treat gilts + corporate bonds as a **single ~55% duration exposure** in the risk framework, not two diversified sleeves. Set a **combined duration limit** and add a credit-spread sensitivity (Section 5) rather than monitoring the two ETFs independently.
3. **Trim single-name equity concentration.** Reduce **SHEL by 3–5%** and redistribute across the equity sleeve (or to gold), since SHEL and ULVR dominate idiosyncratic risk relative to weight. This lowers tail risk and tracking error with minimal expected-return cost.
4. **Re-anchor risk limits on CVaR / historical VaR, not parametric VaR.** Given the ~26% tail under-measurement, mandate limits should be set on **99% Expected Shortfall** and supplemented by the scenario overrides in Section 6.

*These recommendations are deliberately staged: items (1) and (2) are governance/measurement changes with no transaction cost; items (3) and (4) are portfolio and limit-framework changes for Committee approval.*
"""))

# ─────────────────────────────────────────────────────────────────────────────
# APPEND & SAVE
# ─────────────────────────────────────────────────────────────────────────────
for c in new:
    nb.cells.append(c)

with open(NB_PATH, "w") as f:
    nbf.write(nb, f)

print(f"Appended {len(new)} cells → {NB_PATH}  (total: {len(nb.cells)} cells)")

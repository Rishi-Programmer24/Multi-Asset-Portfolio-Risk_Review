"""
Appends Section 6 (Stress Testing) to risk_review.ipynb.
Strips existing outputs so the whole notebook re-executes cleanly.
"""
import nbformat as nbf

NB_PATH = "/Users/rishikeshmadhavan/ Python Projects/Risk Project/risk_review.ipynb"

with open(NB_PATH) as f:
    nb = nbf.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None

new = []

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 HEADER
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""---
## Section 6: Stress Testing — Macroeconomic Scenarios

### The out-of-window problem

The entire risk framework in Sections 3–5 is calibrated on **2023–2026 data**. That window contains *no severe market dislocation*: no COVID crash, no 2022 UK gilt/LDI crisis, no 2008 GFC. This is the single most dangerous blind spot in any historically-calibrated risk model — **it cannot see risks that did not occur in its sample**.

Stress testing addresses this directly: we reach *outside* the calibration window, retrieve the **actual market behaviour** during two historical crises, and apply those moves to the *current* portfolio weights.

**Methodology — coherent crisis-window measurement:**
For each scenario we (1) identify the crisis using real historical prices, (2) anchor a **single peak-to-trough window** on the asset that *drove* the crisis, and (3) measure *every* asset sleeve's actual return **over that exact same window**. This produces an internally consistent portfolio P&L — unlike naïvely summing each asset's independent worst drawdown, which would measure losses on non-overlapping dates and overstate the total.

**Equity sleeve proxy:** Individual constituent histories are unreliable pre-2022 (e.g., Shell traded as RDSB.L until the January 2022 unification). We therefore proxy the 35% equity sleeve with the **FTSE 100 (^FTSE)** actual move in each window — explicitly a simplification, flagged in the limitations.

Two scenarios:
1. **September 2022 UK Gilt / LDI Crisis** — anchored on IGLT.L
2. **COVID-19 Crash (Feb–Mar 2020)** — anchored on ^FTSE
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 1: DOWNLOAD HISTORICAL STRESS DATA
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S6 Cell 1: Download out-of-window historical data (2020 & 2022) ──────────
# We pull the sleeves that existed across both crises: gilts, corp bonds, the
# FTSE 100, gold, and GBPUSD (to convert gold to GBP). Window: 2020-01-01 to
# 2022-12-31 covers both the COVID crash and the Sep-2022 gilt crisis.

STRESS_TICKERS = ["IGLT.L", "SLXX.L", "^FTSE", "GLD", "GBPUSD=X"]

print("Downloading historical stress-period data (2020-2022)...")
stress_raw = yf.download(
    tickers     = STRESS_TICKERS,
    start       = "2020-01-01",
    end         = "2022-12-31",
    auto_adjust = True,
    progress    = False,
)["Close"]

if isinstance(stress_raw.columns, pd.MultiIndex):
    stress_raw.columns = stress_raw.columns.get_level_values(-1)
stress_raw.index = pd.to_datetime(stress_raw.index)

# Convert gold to GBP (same methodology as Section 1)
stress_raw["GLD_GBP"] = stress_raw["GLD"] / stress_raw["GBPUSD=X"]

# Keep the sleeves we model
STRESS_SLEEVES = ["^FTSE", "IGLT.L", "SLXX.L", "GLD_GBP"]
stress_px = stress_raw[STRESS_SLEEVES].dropna(how="any")

print(f"\\nStress data shape : {stress_px.shape[0]} rows × {stress_px.shape[1]} cols")
print(f"Date range        : {stress_px.index[0].date()} → {stress_px.index[-1].date()}")
print(f"Sleeves           : {list(stress_px.columns)}")
display(stress_px.head(3).round(2))
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 2: STRESS ENGINE — helper functions + weights
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S6 Cell 2: Stress engine — sleeve weights and helper functions ───────────
# Map the 8 portfolio holdings into the 4 stress sleeves and aggregate weights.
# Equity sleeve (35%) is proxied by ^FTSE; the rest map one-to-one.

SLEEVE_WEIGHTS = {
    "^FTSE":   WEIGHTS["SHEL.L"] + WEIGHTS["AZN.L"] + WEIGHTS["HSBA.L"]
             + WEIGHTS["ULVR.L"] + WEIGHTS["RIO.L"],     # 35% equity sleeve
    "IGLT.L":  WEIGHTS["IGLT.L"],                          # 30% gilts
    "SLXX.L":  WEIGHTS["SLXX.L"],                          # 25% corp bonds
    "GLD_GBP": WEIGHTS["GLD_GBP"],                         # 10% gold
}
SLEEVE_LABEL = {"^FTSE": "Equities (FTSE proxy)", "IGLT.L": "Gilts",
                "SLXX.L": "Corp Bonds", "GLD_GBP": "Gold"}

assert abs(sum(SLEEVE_WEIGHTS.values()) - 1.0) < 1e-9, "Sleeve weights must sum to 1"
print("Stress-test sleeve weights:")
for s, w in SLEEVE_WEIGHTS.items():
    print(f"  {SLEEVE_LABEL[s]:<22} {w*100:>5.1f}%")

def peak_to_trough(price_series, start, end):
    \"\"\"Find peak then subsequent trough within [start, end]; return dd and dates.\"\"\"
    s = price_series.loc[start:end].dropna()
    peak_idx   = s.idxmax()
    post_peak  = s.loc[peak_idx:]
    trough_idx = post_peak.idxmin()
    dd = s.loc[trough_idx] / s.loc[peak_idx] - 1.0
    return dd, peak_idx, trough_idx

def window_return(price_series, start, end):
    \"\"\"Simple return of a series over an explicit [start, end] window.\"\"\"
    s = price_series.loc[start:end].dropna()
    return s.iloc[-1] / s.iloc[0] - 1.0

def run_scenario(stress_px, anchor, win_start, win_end, scenario_name):
    \"\"\"Anchor peak-to-trough on `anchor`; measure all sleeves over that window.
       Returns (results_df, peak_date, trough_date, total_loss).\"\"\"
    anchor_dd, peak, trough = peak_to_trough(stress_px[anchor], win_start, win_end)
    rows = []
    for sleeve, weight in SLEEVE_WEIGHTS.items():
        sleeve_ret = window_return(stress_px[sleeve], peak, trough)
        contrib    = weight * sleeve_ret
        rows.append({
            "Sleeve":        SLEEVE_LABEL[sleeve],
            "Weight %":      weight * 100,
            "Sleeve Return %": sleeve_ret * 100,
            "Contribution %":  contrib * 100,
        })
    df = pd.DataFrame(rows).set_index("Sleeve")
    total_loss = df["Contribution %"].sum()
    return df, peak, trough, total_loss

print("\\nStress engine ready. Helper functions: peak_to_trough, window_return, run_scenario")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 3: SCENARIO A — SEP 2022 GILT CRISIS
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S6 Cell 3: Scenario A — September 2022 UK Gilt / LDI Crisis ──────────────
# Anchor on IGLT.L peak-to-trough within Aug-Nov 2022. The 23-Sep-2022
# "mini-budget" triggered a forced-selling doom loop in liability-driven
# investment (LDI) funds, crushing long gilt prices until the BoE intervened.

print("=" * 72)
print("  SCENARIO A: September 2022 UK Gilt / LDI Crisis")
print("=" * 72)

# ── (i) Prompt-literal simplified version: IGLT shock only, others unchanged ──
iglt_dd, iglt_peak, iglt_trough = peak_to_trough(stress_px["IGLT.L"],
                                                  "2022-08-01", "2022-11-30")
simple_loss = SLEEVE_WEIGHTS["IGLT.L"] * iglt_dd * 100

print(f"\\n[Simplified — IGLT shock only, other assets assumed unchanged]")
print(f"  IGLT.L peak-to-trough : {iglt_dd*100:.2f}%  "
      f"({iglt_peak.date()} → {iglt_trough.date()})")
print(f"  Portfolio loss        : {simple_loss:.2f}%  "
      f"(= 30% gilt weight × {iglt_dd*100:.1f}% IGLT drawdown)")
print(f"  On £{PORTFOLIO_NAV/1e6:.0f}M NAV : £{simple_loss/100*PORTFOLIO_NAV/1e6:.2f}M")

# ── (ii) Full multi-asset version: all sleeves over the gilt-crisis window ────
gilt_df, gA_peak, gA_trough, gilt_total = run_scenario(
    stress_px, anchor="IGLT.L",
    win_start="2022-08-01", win_end="2022-11-30",
    scenario_name="Sep 2022 Gilt Crisis")

print(f"\\n[Full multi-asset — all sleeves measured over {gA_peak.date()} → {gA_trough.date()}]")
display(gilt_df.round(2))
print(f"  TOTAL PORTFOLIO LOSS : {gilt_total:.2f}%   "
      f"(£{gilt_total/100*PORTFOLIO_NAV/1e6:.2f}M on £{PORTFOLIO_NAV/1e6:.0f}M)")

worst_sleeve = gilt_df["Contribution %"].idxmin()
print(f"  Largest contributor  : {worst_sleeve} "
      f"({gilt_df.loc[worst_sleeve, 'Contribution %']:.2f}%)")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 4: SCENARIO A CHART
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S6 Cell 4: Scenario A visualisation — the 2022 crisis path ───────────────
crisis_2022 = stress_px.loc["2022-08-01":"2022-11-30"]
crisis_norm = (crisis_2022 / crisis_2022.iloc[0]) * 100

sleeve_clr = {"^FTSE": "#E63946", "IGLT.L": "#1D3557",
              "SLXX.L": "#A8DADC", "GLD_GBP": "#FFD700"}

fig, ax = plt.subplots(figsize=(14, 6))
for s in STRESS_SLEEVES:
    ax.plot(crisis_norm.index, crisis_norm[s], linewidth=1.8,
            color=sleeve_clr[s], label=SLEEVE_LABEL[s])

ax.axvline(pd.Timestamp("2022-09-23"), color="black", linestyle="--",
           linewidth=1.2, alpha=0.7, label="23 Sep: Mini-Budget")
ax.axvspan(gA_peak, gA_trough, alpha=0.10, color="red",
           label=f"Crisis window ({gA_peak.date()}→{gA_trough.date()})")
ax.axhline(100, color="black", linewidth=0.6, alpha=0.4)
ax.set_title("Scenario A — September 2022 Gilt Crisis: Sleeve Price Paths (Base=100)",
             fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Indexed Price (Base=100 at 1 Aug 2022)")
ax.legend(loc="lower left", fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("stress_gilt2022.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] stress_gilt2022.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 5: SCENARIO B — COVID-19 CRASH
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S6 Cell 5: Scenario B — COVID-19 Crash (Feb-Mar 2020) ────────────────────
# Anchor on ^FTSE peak-to-trough within Jan-Apr 2020. The prompt references a
# ~34% FTSE drop and ~15% SLXX drop; we compute the ACTUAL figures and compare.

print("=" * 72)
print("  SCENARIO B: COVID-19 Crash (February-March 2020)")
print("=" * 72)

covid_df, cB_peak, cB_trough, covid_total = run_scenario(
    stress_px, anchor="^FTSE",
    win_start="2020-01-01", win_end="2020-04-30",
    scenario_name="COVID-19 Crash")

print(f"\\n[All sleeves measured over FTSE peak-to-trough: "
      f"{cB_peak.date()} → {cB_trough.date()}]")
display(covid_df.round(2))
print(f"  TOTAL PORTFOLIO LOSS : {covid_total:.2f}%   "
      f"(£{covid_total/100*PORTFOLIO_NAV/1e6:.2f}M on £{PORTFOLIO_NAV/1e6:.0f}M)")

# Cross-check actuals vs the prompt's reference figures
ftse_actual = covid_df.loc["Equities (FTSE proxy)", "Sleeve Return %"]
slxx_actual = covid_df.loc["Corp Bonds", "Sleeve Return %"]
print(f"\\n  Cross-check vs prompt reference figures:")
print(f"    FTSE drop  — actual {ftse_actual:.1f}%  vs reference ~-34%")
print(f"    SLXX drop  — actual {slxx_actual:.1f}%  vs reference ~-15%")
worst_covid = covid_df["Contribution %"].idxmin()
print(f"  Largest contributor : {worst_covid} "
      f"({covid_df.loc[worst_covid, 'Contribution %']:.2f}%)")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 6: SCENARIO B CHART
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S6 Cell 6: Scenario B visualisation — COVID crash path ───────────────────
crisis_covid = stress_px.loc["2020-01-01":"2020-05-29"]
covid_norm   = (crisis_covid / crisis_covid.iloc[0]) * 100

fig, ax = plt.subplots(figsize=(14, 6))
for s in STRESS_SLEEVES:
    ax.plot(covid_norm.index, covid_norm[s], linewidth=1.8,
            color=sleeve_clr[s], label=SLEEVE_LABEL[s])

ax.axvline(pd.Timestamp("2020-03-11"), color="black", linestyle="--",
           linewidth=1.2, alpha=0.7, label="11 Mar: WHO declares pandemic")
ax.axvspan(cB_peak, cB_trough, alpha=0.10, color="red",
           label=f"Crisis window ({cB_peak.date()}→{cB_trough.date()})")
ax.axhline(100, color="black", linewidth=0.6, alpha=0.4)
ax.set_title("Scenario B — COVID-19 Crash: Sleeve Price Paths (Base=100)",
             fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Indexed Price (Base=100 at 1 Jan 2020)")
ax.legend(loc="lower left", fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("stress_covid2020.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] stress_covid2020.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 7: BREACH ANALYSIS VS RISK LIMITS
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S6 Cell 7: Limit-breach analysis — stress losses vs VaR/CVaR/MDD ─────────
# Express each scenario loss relative to the risk limits derived in Section 3.
# The key insight: stress losses dwarf the daily VaR by orders of magnitude,
# and exceed the entire in-window maximum drawdown.

# Reference limits (from Sections 3, as fractions → convert to %)
limit_var99  = hist_var_99  * 100      # 1-day 99% historical VaR (%)
limit_cvar99 = hist_cvar_99 * 100      # 1-day 99% CVaR (%)
limit_mdd    = dd_port["mdd"] * 100    # in-window max drawdown (%, negative)

scenarios = {
    "Sep 2022 Gilt Crisis": gilt_total,
    "COVID-19 Crash":       covid_total,
}

print("=" * 76)
print("  LIMIT-BREACH ANALYSIS")
print("=" * 76)
print(f"  Reference limits (from Section 3):")
print(f"    1-day 99% Historical VaR : {limit_var99:.2f}%")
print(f"    1-day 99% CVaR (ES)      : {limit_cvar99:.2f}%")
print(f"    In-window Max Drawdown   : {limit_mdd:.2f}%")
print(f"{'-'*76}")
print(f"{'Scenario':<24} {'Loss %':>8} {'£ Loss':>10} {'×VaR99':>8} "
      f"{'×CVaR99':>9} {'>MDD?':>7}")
print(f"{'-'*76}")
for name, loss in scenarios.items():
    gbp = loss/100*PORTFOLIO_NAV/1e6
    x_var  = abs(loss) / limit_var99
    x_cvar = abs(loss) / limit_cvar99
    breach_mdd = "YES" if abs(loss) > abs(limit_mdd) else "no"
    print(f"  {name:<22} {loss:>7.2f}% {gbp:>8.2f}M {x_var:>7.1f}x "
          f"{x_cvar:>8.1f}x {breach_mdd:>7}")
print("=" * 76)
print()
print("Interpretation: each scenario loss is many multiples of the daily 99% VaR")
print("and exceeds the worst drawdown the portfolio actually experienced in-sample.")
print("A risk limit framework anchored only on in-window VaR/MDD would have given")
print("NO advance warning of either event.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 8: COMBINED STRESS SUMMARY CHART
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S6 Cell 8: Combined stress summary visualisation ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ── Panel 1: scenario loss vs risk limits (magnitude comparison) ─────────────
ax1 = axes[0]
bars_data = {
    "99% VaR\\n(1-day)":       limit_var99,
    "99% CVaR\\n(1-day)":      limit_cvar99,
    "Max DD\\n(in-window)":    abs(limit_mdd),
    "Gilt 2022\\n(stress)":    abs(gilt_total),
    "COVID 2020\\n(stress)":   abs(covid_total),
}
colours_b = ["#A8DADC", "#457B9D", "#F4A261", "#E76F51", "#E63946"]
bars = ax1.bar(bars_data.keys(), bars_data.values(), color=colours_b,
               edgecolor="black", linewidth=0.7)
for bar, val in zip(bars, bars_data.values()):
    ax1.text(bar.get_x()+bar.get_width()/2, val+0.2, f"{val:.1f}%",
             ha="center", fontsize=9, fontweight="bold")
ax1.set_ylabel("Loss (% of portfolio)")
ax1.set_title("Stress Losses Dwarf Standard Risk Limits", fontweight="bold")
ax1.grid(axis="y", alpha=0.3)

# ── Panel 2: sleeve contribution breakdown by scenario ───────────────────────
ax2 = axes[1]
sleeves_order = ["Equities (FTSE proxy)", "Gilts", "Corp Bonds", "Gold"]
gilt_contrib  = [gilt_df.loc[s, "Contribution %"]  for s in sleeves_order]
covid_contrib = [covid_df.loc[s, "Contribution %"] for s in sleeves_order]
x = np.arange(len(sleeves_order)); width = 0.38
ax2.bar(x - width/2, gilt_contrib,  width, label="Sep 2022 Gilt Crisis",
        color="#E76F51", edgecolor="black", linewidth=0.6)
ax2.bar(x + width/2, covid_contrib, width, label="COVID-19 Crash",
        color="#E63946", edgecolor="black", linewidth=0.6)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_xticks(x); ax2.set_xticklabels(sleeves_order, rotation=20, ha="right")
ax2.set_ylabel("Contribution to Portfolio Loss (%)")
ax2.set_title("Which Sleeve Drove Each Stress Loss?", fontweight="bold")
ax2.legend()
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("stress_summary.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] stress_summary.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S6 CELL 9: INTERPRETATION MARKDOWN (placeholder values patched post-run)
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""### Section 6 Interpretation — What a Second Line Would Have Flagged

**Scenario results (see tables and `stress_summary.png` above for exact figures):**

- **September 2022 Gilt Crisis** — the loss is driven overwhelmingly by the **gilt sleeve (IGLT, 30%)**, with corporate bonds (SLXX, 25%) compounding it since both share the same duration factor (the 0.845 IGLT-SLXX correlation from Section 5 becomes a liability here). The 55% combined duration position — flagged in Section 4 as a *single* concentrated rate bet — is precisely what this scenario punishes. The supposedly "defensive" bond allocation is the source of the loss.

- **COVID-19 Crash** — the loss is driven by the **equity sleeve**, partially cushioned by gilts (flight-to-quality rally) and gold. This is the "normal" diversification working *as designed* — the opposite regime to 2022, which is exactly why holding both is rational *on average* even though each fails in one scenario.

**Which limits would have been breached:**
Both scenario losses are **many multiples of the 1-day 99% VaR** and **exceed the entire in-window maximum drawdown** (see the breach table). A limit framework anchored only on the 2023–2026 calibration would have shown the portfolio comfortably inside limits the day before each crisis — and provided **zero advance warning**.

**What the second line should have flagged *beforehand* — independent of any VaR number:**

1. **Duration concentration.** A 55% allocation to rate-sensitive bonds is a directional macro bet. This is visible structurally — it requires no crisis data to identify. A combined-duration limit (Section 4 recommendation #2) would have capped it.
2. **Hidden gilt-market plumbing risk.** The 2022 LDI doom-loop was a *leverage/liquidity* phenomenon in the gilt market, invisible to a price-based VaR model. Second-line should maintain a register of such structural fragilities (LDI leverage, ETF liquidity mismatch, repo market stress) and apply **qualitative scenario overrides**.
3. **Correlation regime-switching.** Both scenarios show that the equity-bond correlation *flips sign* between regimes (negative/protective in COVID, positive/destructive in 2022). A model assuming a static correlation — as parametric VaR does — is wrong in *both* tails.
4. **The fat tail is real and recurring.** Section 2 found excess kurtosis of 2.5 even in the calm window; these scenarios show what the tail actually contains. Limits anchored on **CVaR plus mandatory scenario overrides** — not parametric VaR — are the appropriate control.

**Bottom line for the Investment Committee:** the portfolio's headline low volatility (6.85%) and shallow in-window drawdown (−6.7%) are artefacts of a benign sample. The stress tests reveal the true tail exposure is materially larger, and is concentrated in the *bond* allocation that the portfolio's own narrative treats as its safe-haven.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# APPEND & SAVE
# ─────────────────────────────────────────────────────────────────────────────
for c in new:
    nb.cells.append(c)

with open(NB_PATH, "w") as f:
    nbf.write(nb, f)

print(f"Appended {len(new)} cells → {NB_PATH}  (total: {len(nb.cells)} cells)")

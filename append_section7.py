"""
Appends Section 7 (Model Limitations & Operational Controls) to risk_review.ipynb.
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
# SECTION 7 HEADER + ASSUMPTIONS
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""---
## Section 7: Model Limitations & Operational Controls

Every number in this notebook is the output of a model, and every model embeds assumptions that can fail. A credible second-line review is judged less by the metrics it produces than by the **honesty with which it states what those metrics cannot see**. This section catalogues the limitations, demonstrates quantitatively *why* the VaR framework failed to anticipate the Section 6 crises, and proposes the operational controls a real risk function would impose.

### 7.1 — Complete register of modelling assumptions

| # | Assumption | Where used | Direction of error | Materiality |
|---|---|---|---|---|
| 1 | **Returns are normally distributed** | Parametric VaR | Understates tail risk (returns have excess kurtosis 2.5) | **High** |
| 2 | **History represents the future** | Historical VaR, CVaR, all vol | Blind to any regime not in 2023–26 sample | **Critical** |
| 3 | **Constant daily-rebalanced weights** | Portfolio returns | Ignores drift, rebalancing cost & timing | Medium |
| 4 | **Zero transaction costs** | All return figures | Overstates achievable return | Low–Medium |
| 5 | **No liquidity adjustment** | VaR, stress P&L | Understates loss in a forced-sale (LDI 2022) | **High** |
| 6 | **Static correlations** | Beta, parametric VaR, diversification | Wrong in *both* tails (correlations flip sign) | **High** |
| 7 | **FX unhedged, no hedging cost** | GLD_GBP conversion | Mixes gold & GBPUSD risk | Medium |
| 8 | **FTSE proxy for equity sleeve** | Section 6 stress tests | Mis-states equity-sleeve crisis behaviour | Medium |
| 9 | **Factsheet credit/duration data is current** | Section 5 credit analysis | Stale between factsheet updates | Medium |
| 10 | **Single £100M NAV, fully invested** | All £ figures | Linear scaling; ignores cash buffer | Low |
| 11 | **252 trading-day annualisation** | All annualised figures | Convention; minor vs actual day count | Low |
| 12 | **No leverage / derivatives** | Whole framework | Real LDI funds were levered — the 2022 amplifier | **High** (for analogues) |

The three assumptions marked **Critical/High** that matter most — *history-represents-future*, *normality*, and *static correlations* — are precisely the ones the Section 6 stress tests falsified. The next cell quantifies that failure.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S7 CELL 1: QUANTITATIVE VaR-FAILURE DEMONSTRATION
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S7 Cell 1: Why the VaR model failed — the 'sigma event' analysis ─────────
# We reconstruct the CURRENT portfolio's daily returns through the 2022 and 2020
# crises (using the 4 stress sleeves and current weights), then express each
# crisis's worst single day in units of the CALM-WINDOW standard deviation —
# i.e., how many sigmas the model thought the move was. Under the normality
# assumption (Assumption #1), large-sigma events are assigned a probability so
# small they are effectively declared impossible.

from scipy.stats import norm

# Build a synthetic current-portfolio return series over the stress period
stress_rets = stress_px.pct_change().dropna()                  # 4 sleeves, daily
w_stress    = np.array([SLEEVE_WEIGHTS[c] for c in stress_px.columns])
synth_port  = pd.Series(stress_rets.values @ w_stress, index=stress_rets.index,
                        name="Synthetic Portfolio (stress period)")

# Calm-window calibration: the sigma the model was actually using (Section 3)
calm_sigma = port_returns.std(ddof=1)        # daily portfolio sigma, 2023-26
calm_mean  = port_returns.mean()

def sigma_event(daily_ret):
    \"\"\"Express a daily return as a z-score vs the calm-window distribution,
       and return the normal-model probability + implied recurrence interval.\"\"\"
    z = (daily_ret - calm_mean) / calm_sigma
    p = norm.cdf(z)                          # left-tail probability under normality
    # Expected recurrence: 1 / p trading days → years (252 dpy)
    years = (1.0 / p) / 252 if p > 0 else float("inf")
    return z, p, years

# Worst single day in each crisis window
windows = {
    "Sep 2022 Gilt Crisis": synth_port.loc["2022-08-01":"2022-11-30"],
    "COVID-19 Crash":       synth_port.loc["2020-01-17":"2020-04-30"],
}

print("=" * 74)
print("  VaR-FAILURE 'SIGMA EVENT' ANALYSIS")
print(f"  Model calibration (calm 2023-26):  daily sigma = {calm_sigma*100:.4f}%")
print("=" * 74)
print(f"{'Crisis':<24}{'Worst day':>10}{'z-score':>10}{'Normal P':>14}{'Recurs every':>16}")
print("-" * 74)
for name, series in windows.items():
    worst = series.min()
    z, p, years = sigma_event(worst)
    # Format recurrence compactly
    if years > 1e9:
        rec = f"{years/1e9:.1e} bn yr"
    elif years > 1e3:
        rec = f"{years:.1e} yr"
    else:
        rec = f"{years:.0f} yr"
    print(f"{name:<24}{worst*100:>9.2f}%{z:>10.1f}σ{p:>14.2e}{rec:>16}")
print("=" * 74)
print("The model assigned these days a probability indistinguishable from zero —")
print("yet BOTH occurred within a 3-year span of real history. The normality and")
print("history-represents-future assumptions did not merely understate the risk;")
print("they declared it impossible.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S7 CELL 2: VaR-FAILURE VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S7 Cell 2: Visualising the tail the model could not see ──────────────────
# Plot the calm-window portfolio return distribution with its fitted normal,
# then mark where the worst 2022 and 2020 daily moves actually fell. The gap
# between the bulk of the distribution and those markers is the model blind spot.

fig, ax = plt.subplots(figsize=(13, 6))

# Calm-window distribution + normal fit
ax.hist(port_returns, bins=70, density=True, color="#457B9D", alpha=0.55,
        label="Calm-window daily returns (2023-26)")
x = np.linspace(-0.10, 0.06, 600)
ax.plot(x, norm.pdf(x, calm_mean, calm_sigma), color="#1D3557", linewidth=2,
        label=f"Normal model (σ={calm_sigma*100:.2f}%/day)")

# Mark the parametric 99% VaR threshold (what the model called 'extreme')
var99_threshold = calm_mean + norm.ppf(0.01) * calm_sigma
ax.axvline(var99_threshold, color="#2A9D8F", linestyle="--", linewidth=1.5,
           label=f"Model 99% VaR ({-var99_threshold*100:.2f}%)")

# Mark actual crisis worst-days
crisis_marks = {
    "Sep 2022 worst day": (synth_port.loc['2022-08-01':'2022-11-30'].min(), "#E76F51"),
    "COVID 2020 worst day": (synth_port.loc['2020-01-17':'2020-04-30'].min(), "#E63946"),
}
for label, (val, clr) in crisis_marks.items():
    ax.axvline(val, color=clr, linewidth=2.2,
               label=f"{label} ({val*100:.2f}%)")
    ax.annotate("", xy=(val, 4), xytext=(var99_threshold, 4),
                arrowprops=dict(arrowstyle="<->", color=clr, alpha=0.6))

ax.set_xlim(-0.10, 0.055)
ax.set_title("The Tail the Model Could Not See — Calm-Window Distribution vs Crisis Reality",
             fontweight="bold")
ax.set_xlabel("Daily Portfolio Return")
ax.set_ylabel("Density")
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig("model_blindspot.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] model_blindspot.png")
print("Everything to the LEFT of the green dashed line is what the model called the")
print("worst 1% of days. The crisis markers sit far beyond it — off the model's map.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S7 CELL 3: WHY HISTORICAL AND PARAMETRIC VaR BOTH FAILED (markdown)
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""### 7.2 — Why historical *and* parametric VaR failed to predict September 2022

Both VaR methodologies failed, but for **distinct and instructive reasons**:

**Parametric VaR failed because of the normality assumption.** As the sigma-event analysis shows, the worst crisis days sit many standard deviations beyond the model's 99% VaR threshold — events the normal distribution assigns a probability indistinguishable from zero (a recurrence interval longer than the age of the universe). Gilt yields moved further in days than the calm-window distribution said was possible in any human timescale. Normality has no mechanism for fat tails; it is structurally blind to them.

**Historical VaR failed because of the sampling window.** Historical VaR is honest about the data it is given — but it is *only* given 2023–2026. That window contains no rate shock, no LDI unwind, no pandemic. Historical VaR cannot extrapolate beyond its sample; if the worst event in the sample is a −2.3% day, it will never forecast a −7% day, no matter how the percentile is computed. **The model was not wrong about the data — the data was wrong about the future.**

**The deeper cause — a regime change that no price-based model could see.** The September 2022 gilt crisis was not fundamentally a *market-risk* event; it was a **liquidity-and-leverage** event. LDI pension funds held levered gilt positions; the mini-budget triggered margin calls; meeting them required selling gilts; the selling pushed yields higher; higher yields triggered more margin calls. This **forced-seller doom loop** is invisible to any model built on historical price returns, because the feedback mechanism lives in the *plumbing* (leverage, collateral, fund structures), not in the price series. No amount of VaR sophistication recovers a risk whose driver is structurally absent from the input data.

**Conclusion:** VaR is necessary but radically insufficient. It must be paired with (a) **mandatory scenario overrides** that inject out-of-sample events by hand, and (b) a **qualitative fragility register** tracking leverage and liquidity risks that prices cannot reveal.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S7 CELL 4: SECOND-LINE CONTROLS FRAMEWORK (markdown)
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""### 7.3 — Recommended second-line operational controls

The limitations above are not arguments against using models — they are arguments for **governance around models**. A mature second-line function would impose the following controls, mapped to the specific weaknesses this review exposed:

| Control | What it is | Which limitation it addresses |
|---|---|---|
| **Independent Model Validation (IMV)** | A separate team re-derives and re-implements each model (VaR, duration, attribution) from specification, on independent data, before sign-off and annually thereafter | Assumptions #1, #6, #9 — catches mis-specified distributions and stale parameters |
| **Data integrity gate** | Automated daily checks: outlier/jump detection, stale-price flags, missing-date logs, source reconciliation (the Section 2 controls, run *before* any risk number is published) | Assumptions #2, #9 — the data lineage discipline |
| **Change log & version control** | Every code or parameter change is committed, dated, and attributed; risk numbers are reproducible from a tagged commit | All — reproducibility & auditability |
| **Four-eyes review** | No model change, limit override, or data correction reaches production without a second qualified reviewer's sign-off | Operational error, key-person risk |
| **Mandatory scenario overrides** | A standing library of hand-specified stress scenarios (2008, 2020, 2022, and hypothetical) whose losses *override* statistical limits when larger — exactly the Section 6 mechanism | Assumptions #2, #5 — the out-of-window blind spot |
| **Fragility / leverage register** | A maintained inventory of structural risks invisible to price models: counterparty leverage, ETF liquidity mismatch, LDI/collateral chains, concentration | Assumptions #5, #12 — the 2022 doom-loop class of risk |
| **Limit framework on CVaR + overrides** | Hard limits anchored on 99% Expected Shortfall (not parametric VaR), with scenario losses as a binding secondary constraint | Assumptions #1, #6 — tail under-measurement |
| **Independent challenge cadence** | A scheduled, documented second-line challenge of the first line's positioning (this memo) presented to the Investment Committee | Governance — ensures challenge actually happens |

### 7.4 — Residual model risk statement

After all controls, residual risk remains and must be **owned, not hidden**: the portfolio's true tail exposure is materially larger than any statistical measure computed on the available window; the bond allocation that the strategy treats as defensive is the dominant contributor to one of the two largest stress losses; and the most dangerous risks (forced-seller dynamics, leverage feedback) are by nature unmodellable from price data and can only be managed through judgement, scenario overrides, and the fragility register. **The role of the second line is to keep these residual risks visible to decision-makers at all times — which is the purpose of this notebook.**
"""))

# ─────────────────────────────────────────────────────────────────────────────
# APPEND & SAVE
# ─────────────────────────────────────────────────────────────────────────────
for c in new:
    nb.cells.append(c)

with open(NB_PATH, "w") as f:
    nbf.write(nb, f)

print(f"Appended {len(new)} cells → {NB_PATH}  (total: {len(nb.cells)} cells)")

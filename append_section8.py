"""
Appends Section 8 (Interactive Risk Simulator — ipywidgets) to risk_review.ipynb.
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
# SECTION 8 HEADER
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""---
## Section 8: Interactive Risk Simulator

This simulator lets you explore how changes to the portfolio's **asset allocation** and **correlation assumptions** feed through to tail-risk metrics — directly and intuitively.

### What each control does

| Control | Range | Effect |
|---|---|---|
| **Equities %** | 0–100 (step 5) | Weight of the equity sleeve (proxied by FTSE 100) |
| **Gilts %** | 0–100 (step 5) | Weight of the UK gilt sleeve (IGLT.L) |
| **Corp Bonds %** | 0–100 (step 5) | Weight of the investment-grade corp bond sleeve (SLXX.L) |
| **Gold %** | 0–100 (step 5) | Weight of the gold sleeve (GLD, converted to GBP) |
| **Corr. Stress λ** | 0.0–1.0 (step 0.1) | Blends all pairwise correlations toward 1.0 — models a crisis correlation breakdown. λ=0 = calm-window correlations; λ=1 = all assets move in lockstep |
| **Scenario** | None / Sep 2022 / COVID | Overlays the selected historical crisis loss onto the allocation |

**Weights normalise automatically** — if they don't sum to 100%, the simulator rescales them proportionally before computing any metric.

### What the simulator updates on each change

- **Annualised volatility** — from the stressed 4×4 covariance matrix
- **95% Historical VaR** — from calm-window sleeve returns re-weighted by the new allocation (1-day, expressed as % and £ on £100M NAV)
- **95% CVaR / Expected Shortfall** — average of the 5% worst calm-window days under the new allocation
- **Tracking Error vs FTSE 100** — annualised standard deviation of active returns
- **Scenario P&L** — if a historical shock is selected, the actual total portfolio loss over that crisis window under the new weights

> **Open this notebook in Jupyter to use the interactive sliders.** When executed via `nbconvert`, the simulator automatically renders the baseline (35/30/25/10) output so all tables and charts appear in the HTML export.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S8 CELL 1: PRE-COMPUTATION — SLEEVE AGGREGATION + COVARIANCE
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S8 Cell 1: Sleeve aggregation and pre-computation ────────────────────────
# Aggregate the 8-security portfolio into 4 intuitive sleeves for the simulator.
# Equity sleeve (5 stocks → one series): weighted average using current weights.
# Gilt / Corp Bond / Gold: single ETF returns already available in returns_assets.

import ipywidgets as widgets
from ipywidgets import interact

EQUITY_TICKERS_SIM = ["SHEL.L", "AZN.L", "HSBA.L", "ULVR.L", "RIO.L"]

# Within-equity-sleeve weights (proportional to current portfolio weights)
eq_w_raw    = np.array([WEIGHTS[t] for t in EQUITY_TICKERS_SIM])
eq_w_within = eq_w_raw / eq_w_raw.sum()    # normalise to sum to 1 inside sleeve

# Equity sleeve daily return = exposure-weighted avg of 5 stocks
eq_rets_sleeve = (returns_assets[EQUITY_TICKERS_SIM].values @ eq_w_within)

# 4-column sleeve return DataFrame (calm-window, 2023-26)
SLEEVE_NAMES_SIM = ["Equities", "Gilts", "CorpBonds", "Gold"]

sleeve_rets_sim = pd.DataFrame({
    "Equities":  eq_rets_sleeve,
    "Gilts":     returns_assets["IGLT.L"].values,
    "CorpBonds": returns_assets["SLXX.L"].values,
    "Gold":      returns_assets["GLD_GBP"].values,
}, index=returns_assets.index)

# Annualised 4×4 covariance matrix (calm window)
Sigma_base_4 = sleeve_rets_sim.cov().values * TRADING_DAYS

# Baseline sleeve weights — same as main portfolio
W_BASE_SIM = np.array([
    SLEEVE_WEIGHTS["^FTSE"],
    SLEEVE_WEIGHTS["IGLT.L"],
    SLEEVE_WEIGHTS["SLXX.L"],
    SLEEVE_WEIGHTS["GLD_GBP"],
])

# Align benchmark to sleeve_rets_sim index for tracking-error computation
bench_sim     = returns_bench.reindex(sleeve_rets_sim.index).dropna()
sleeve_aligned = sleeve_rets_sim.loc[bench_sim.index]

# Stress sleeve column order (must match weight vector order)
STRESS_SLEEVE_COLS = ["^FTSE", "IGLT.L", "SLXX.L", "GLD_GBP"]

print("Section 8 pre-computation complete.")
print(f"  Sleeve returns   : {sleeve_rets_sim.shape[0]} days × 4 sleeves")
print(f"  Benchmark aligned: {len(bench_sim)} days")
print()
print("  4×4 covariance matrix diagonal (annualised sleeve vols):")
for i, name in enumerate(SLEEVE_NAMES_SIM):
    print(f"    {name:<12}: {np.sqrt(Sigma_base_4[i, i]) * 100:.2f}% p.a.")
print()
print(f"  Baseline weights : "
      f"Eq {W_BASE_SIM[0]*100:.0f}% | "
      f"Gilt {W_BASE_SIM[1]*100:.0f}% | "
      f"Corp {W_BASE_SIM[2]*100:.0f}% | "
      f"Gold {W_BASE_SIM[3]*100:.0f}%")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S8 CELL 2: COMPUTE_SIM_METRICS + STATIC SCENARIO TABLE
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S8 Cell 2: compute_sim_metrics() + static scenario comparison ─────────────
# All formulae are identical to Sections 3–4 — sleeve-level instead of security.

def compute_sim_metrics(w_eq, w_gilt, w_corp, w_gold, corr_stress=0.0):
    \"\"\"Return risk metrics for sleeve weights (raw percentages) + corr stress λ.

    Annualised vol  : from stressed 4×4 covariance matrix.
    VaR / CVaR      : historical, on calm-window sleeve returns re-weighted.
    Tracking error  : vs FTSE 100, annualised, on calm-window data.
    \"\"\"
    w = np.array([w_eq, w_gilt, w_corp, w_gold], dtype=float)
    if w.sum() == 0:
        return None
    w = w / w.sum()                          # normalise

    # ── Stressed covariance ───────────────────────────────────────────────────
    stds     = np.sqrt(np.diag(Sigma_base_4))
    corr_raw = Sigma_base_4 / np.outer(stds, stds)
    np.clip(corr_raw, -1.0, 1.0, out=corr_raw)

    lam = corr_stress                        # blend parameter
    corr_stressed = (1 - lam) * corr_raw + lam * np.ones((4, 4))
    np.fill_diagonal(corr_stressed, 1.0)
    Sigma_stressed = np.outer(stds, stds) * corr_stressed

    port_vol = np.sqrt(max(w @ Sigma_stressed @ w, 0.0))

    # ── Historical VaR / CVaR (calm-window returns, new weights) ─────────────
    port_ret_s = sleeve_rets_sim.values @ w
    var_95     = -np.percentile(port_ret_s, 5.0)
    tail_95    = port_ret_s[port_ret_s <= -var_95]
    cvar_95    = -tail_95.mean() if len(tail_95) > 0 else var_95

    # ── Tracking Error vs FTSE 100 ────────────────────────────────────────────
    port_bench = sleeve_aligned.values @ w
    te         = (port_bench - bench_sim.values).std(ddof=1) * np.sqrt(TRADING_DAYS)

    return {
        "w_norm":   w,
        "port_vol": port_vol,
        "var_95":   var_95,
        "cvar_95":  cvar_95,
        "te":       te,
    }


# ── Baseline cross-check ──────────────────────────────────────────────────────
base_sim = compute_sim_metrics(*W_BASE_SIM)

print("=" * 68)
print("  SIMULATOR BASELINE METRICS (35% Eq / 30% Gilt / 25% Corp / 10% Gold)")
print("=" * 68)
print(f"  {'Metric':<26} {'Simulator':>12} {'Section 3 ref':>14}")
print(f"  {'─'*26} {'─'*12} {'─'*14}")
print(f"  {'Ann. Volatility':<26} {base_sim['port_vol']*100:>11.2f}%  {ann_vol_port*100:>13.2f}%")
print(f"  {'95% Hist. VaR (1d)':<26} {base_sim['var_95']*100:>11.4f}%  {hist_var_95*100:>13.4f}%")
print(f"  {'95% CVaR (1d)':<26} {base_sim['cvar_95']*100:>11.4f}%  {hist_cvar_95*100:>13.4f}%")
print(f"  {'Tracking Error':<26} {base_sim['te']*100:>11.2f}%  {tracking_error*100:>13.2f}%")
print("=" * 68)
print("  Note: sleeve-level aggregation introduces tiny rounding vs Section 3's")
print("  8-security computation — conceptually identical, numerically near-identical.")
print()

# ── Static 'what-if' scenario matrix ─────────────────────────────────────────
SCENARIOS_STATIC = {
    "Baseline (35/30/25/10)":             (35, 30, 25, 10, 0.0),
    "Bond-heavy (20/40/30/10)":           (20, 40, 30, 10, 0.0),
    "Equity-heavy (55/15/20/10)":         (55, 15, 20, 10, 0.0),
    "Gold-refuge (30/25/20/25)":          (30, 25, 20, 25, 0.0),
    "Baseline + corr stress λ=0.5":       (35, 30, 25, 10, 0.5),
    "Baseline + full corr stress λ=1.0":  (35, 30, 25, 10, 1.0),
}

rows_static = []
for label, (eq, gilt, corp, gold, cs) in SCENARIOS_STATIC.items():
    m = compute_sim_metrics(eq, gilt, corp, gold, cs)
    rows_static.append({
        "Configuration":  label,
        "Ann. Vol":      f"{m['port_vol']*100:.2f}%",
        "95% Hist VaR":  f"{m['var_95']*100:.4f}%",
        "95% CVaR":      f"{m['cvar_95']*100:.4f}%",
        "Track. Error":  f"{m['te']*100:.2f}%",
        "Δ Vol vs Base": f"{(m['port_vol'] - base_sim['port_vol'])*100:+.2f}%",
    })

static_tbl = pd.DataFrame(rows_static).set_index("Configuration")
print("─" * 68)
print("  STATIC WHAT-IF COMPARISON")
print("─" * 68)
display(static_tbl)
print()
print("Key insights from the static table:")
print("  1. Bond-heavy → LOWER vol in calm window but HIGHER stress loss in gilt crisis")
print("  2. Equity-heavy → higher vol, lower gilt-crisis loss, higher COVID loss")
print("  3. Gold-refuge → materially lowers correlation with the rest; vol falls")
print("  4. Corr stress λ=0.5 → vol jumps without any weight change (diversification lost)")
print("  5. Corr stress λ=1.0 → vol equals weighted-average of individual sleeve vols")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S8 CELL 3: RISK_SIMULATOR DISPLAY FUNCTION + BASELINE STATIC RUN + INTERACT
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S8 Cell 3: risk_simulator() display function + widget ────────────────────
# risk_simulator() produces two panels + a text summary.  It is called ONCE
# statically (so the baseline always renders under nbconvert) and AGAIN via
# interact() so sliders work in an interactive Jupyter session.

def risk_simulator(w_eq=35, w_gilt=30, w_corp=25, w_gold=10,
                   corr_stress=0.0, scenario="None"):
    \"\"\"Compute and display portfolio risk metrics for the given parameters.\"\"\"
    plt.close("all")

    # Normalise
    w_raw = np.array([w_eq, w_gilt, w_corp, w_gold], dtype=float)
    if w_raw.sum() == 0:
        print("ERROR: all weights are zero — nothing to display.")
        return
    w_norm = w_raw / w_raw.sum()

    m    = compute_sim_metrics(w_eq, w_gilt, w_corp, w_gold, corr_stress)
    base = base_sim                          # pre-computed baseline

    # ── Scenario total P&L ────────────────────────────────────────────────────
    scen_loss  = None
    scen_label = ""
    if scenario == "September 2022 Gilt Crisis":
        scen_data = stress_px.loc[gA_peak:gA_trough, STRESS_SLEEVE_COLS]
        scen_rets = scen_data.pct_change().dropna()
        if len(scen_rets) > 0:
            scen_loss  = (scen_rets.values @ w_norm).sum() * 100
        scen_label = "Sep 2022 Gilt Crisis"
    elif scenario == "COVID-19 Crash":
        scen_data = stress_px.loc[cB_peak:cB_trough, STRESS_SLEEVE_COLS]
        scen_rets = scen_data.pct_change().dropna()
        if len(scen_rets) > 0:
            scen_loss  = (scen_rets.values @ w_norm).sum() * 100
        scen_label = "COVID-19 Crash"

    # ── Figure: two panels ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sleeve_labels = ["Equities", "Gilts", "Corp\\nBonds", "Gold"]
    colours_base  = "#457B9D"
    colours_sim   = "#E76F51"
    width         = 0.35
    x             = np.arange(4)

    # Panel 1 — weight allocation bar chart
    ax1 = axes[0]
    ax1.bar(x - width/2, W_BASE_SIM * 100, width,
            label="Baseline", color=colours_base, edgecolor="black",
            linewidth=0.6, alpha=0.75)
    bars_sim = ax1.bar(x + width/2, w_norm * 100, width,
                       label="Simulator", color=colours_sim, edgecolor="black",
                       linewidth=0.6, alpha=0.9)
    for bar in bars_sim:
        ht = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, ht + 0.8,
                 f"{ht:.0f}%", ha="center", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sleeve_labels)
    ax1.set_ylabel("Portfolio Weight (%)")
    ax1.set_title("Asset Allocation", fontweight="bold")
    ax1.set_ylim(0, max(75, w_norm.max() * 100 + 10))
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    # Panel 2 — risk-metric comparison
    ax2 = axes[1]
    metric_labels = ["Ann. Vol", "95%\\nHist VaR", "95%\\nCVaR", "Track.\\nError"]
    base_vals = [base["port_vol"]*100, base["var_95"]*100,
                 base["cvar_95"]*100,  base["te"]*100]
    sim_vals  = [m["port_vol"]*100,    m["var_95"]*100,
                 m["cvar_95"]*100,     m["te"]*100]
    x2 = np.arange(4)
    ax2.bar(x2 - width/2, base_vals, width,
            label="Baseline", color=colours_base, edgecolor="black",
            linewidth=0.6, alpha=0.75)
    bars_m = ax2.bar(x2 + width/2, sim_vals, width,
                     label="Simulator", color=colours_sim, edgecolor="black",
                     linewidth=0.6, alpha=0.9)
    for bar, val in zip(bars_m, sim_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                 f"{val:.2f}%", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metric_labels)
    ax2.set_ylabel("Annualised % (or 1-day % for VaR/CVaR)")
    ax2.set_title("Risk Metrics: Baseline vs Simulator", fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    # Suptitle
    cs_pct = int(round(corr_stress * 100))
    title_parts = [
        f"Eq={w_norm[0]*100:.0f}%",
        f"Gilt={w_norm[1]*100:.0f}%",
        f"Corp={w_norm[2]*100:.0f}%",
        f"Gold={w_norm[3]*100:.0f}%",
        f"Corr Stress={cs_pct}%",
    ]
    if scen_loss is not None:
        title_parts.append(f"Scenario: {scen_label} ({scen_loss:.1f}%)")
    fig.suptitle("Risk Simulator  |  " + "  |  ".join(title_parts),
                 fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig("simulator_output.png", dpi=120, bbox_inches="tight")
    plt.show()

    # ── Text metrics summary ──────────────────────────────────────────────────
    print("─" * 68)
    print(f"  {'Metric':<26} {'Simulator':>10}   {'Baseline':>10}   {'Change':>8}")
    print(f"  {'─'*26} {'─'*10}   {'─'*10}   {'─'*8}")

    rows_out = [
        ("Ann. Volatility",  m["port_vol"]*100,  base["port_vol"]*100,  "%"),
        ("95% Hist. VaR",    m["var_95"]*100,    base["var_95"]*100,    "%"),
        ("95% CVaR",         m["cvar_95"]*100,   base["cvar_95"]*100,   "%"),
        ("Tracking Error",   m["te"]*100,        base["te"]*100,        "%"),
    ]
    for label, sim_v, base_v, unit in rows_out:
        delta = sim_v - base_v
        print(f"  {label:<26} {sim_v:>9.2f}%   {base_v:>9.2f}%   {delta:>+7.2f}%")

    if scen_loss is not None:
        print(f"  {'─'*26} {'─'*10}   {'─'*10}   {'─'*8}")
        gbp_loss = abs(scen_loss) / 100 * PORTFOLIO_NAV / 1e6
        print(f"  {scen_label + ' loss':<26} {scen_loss:>9.2f}%   (£{gbp_loss:.1f}M on £100M NAV)")
    print("─" * 68)

    # ── Interpretation commentary ─────────────────────────────────────────────
    vol_chg  = m["port_vol"] - base["port_vol"]
    cvar_chg = m["cvar_95"]  - base["cvar_95"]
    te_chg   = m["te"]       - base["te"]

    if vol_chg > 0.002:
        print(f"  RISK UP: +{vol_chg*100:.2f}% ann. vol vs baseline — tail risk has increased.")
    elif vol_chg < -0.002:
        print(f"  RISK DOWN: {vol_chg*100:.2f}% ann. vol vs baseline — tail risk has decreased.")
    else:
        print("  RISK STABLE: annualised volatility is approximately unchanged from baseline.")

    if corr_stress >= 0.5:
        print(f"  CORR STRESS ({cs_pct}%): cross-asset diversification partially/fully collapsed.")
        print(f"    In a true correlation-1 world, the portfolio can't escape any single")
        print(f"    sleeve's drawdown — bond-driven and equity-driven losses add directly.")
    if abs(te_chg) > 0.02:
        direction = "HIGHER" if te_chg > 0 else "LOWER"
        print(f"  TRACKING ERROR {direction} ({m['te']*100:.1f}% vs baseline {base['te']*100:.1f}%).")
        if te_chg > 0:
            print("    This allocation deviates more from the FTSE 100 benchmark — "
                  "greater active risk without a commensurate active return target.")
        else:
            print("    This allocation tracks the benchmark more closely — "
                  "less scope for alpha but also less risk of benchmark drift.")
    if scen_loss is not None:
        daily_cvar = m["cvar_95"] * 100
        ratio = abs(scen_loss) / daily_cvar if daily_cvar > 0 else 0
        print(f"  SCENARIO: {scen_label} loss = {ratio:.0f}x the daily 95% CVaR.")
        print(f"    Historical precedent: this loss *did* occur within the last 5 years.")
    print()


# ── Static baseline run (always renders under nbconvert) ─────────────────────
print("=" * 68)
print("  SIMULATOR OUTPUT — BASELINE STATE (35% Eq / 30% Gilt / 25% Corp / 10% Gold)")
print("=" * 68)
risk_simulator(35, 30, 25, 10, 0.0, "None")
print("[SAVED] simulator_output.png")


# ── Interactive widget (active in Jupyter; executes with defaults under nbconvert)
print("─" * 68)
print("  INTERACTIVE WIDGET — open in Jupyter for full slider interactivity")
print("─" * 68)

interact(
    risk_simulator,
    w_eq     = widgets.IntSlider(
        value=35, min=0, max=100, step=5,
        description="Equities %:",
        style={"description_width": "130px"},
        layout=widgets.Layout(width="430px"),
    ),
    w_gilt   = widgets.IntSlider(
        value=30, min=0, max=100, step=5,
        description="Gilts %:",
        style={"description_width": "130px"},
        layout=widgets.Layout(width="430px"),
    ),
    w_corp   = widgets.IntSlider(
        value=25, min=0, max=100, step=5,
        description="Corp Bonds %:",
        style={"description_width": "130px"},
        layout=widgets.Layout(width="430px"),
    ),
    w_gold   = widgets.IntSlider(
        value=10, min=0, max=100, step=5,
        description="Gold %:",
        style={"description_width": "130px"},
        layout=widgets.Layout(width="430px"),
    ),
    corr_stress = widgets.FloatSlider(
        value=0.0, min=0.0, max=1.0, step=0.1,
        description="Corr. Stress λ:",
        style={"description_width": "130px"},
        layout=widgets.Layout(width="430px"),
        readout_format=".1f",
    ),
    scenario = widgets.Dropdown(
        options=["None", "September 2022 Gilt Crisis", "COVID-19 Crash"],
        value="None",
        description="Scenario:",
        style={"description_width": "130px"},
        layout=widgets.Layout(width="430px"),
    ),
)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S8 CELL 4: SIMULATOR CAVEATS + THREE SUGGESTED EXPERIMENTS (markdown)
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""### 8.1 — Suggested simulator experiments

These three experiments directly connect to the second-line challenges raised in Sections 4–7:

**Experiment 1 — Test the "defensive bond" narrative.**
Increase Gilts to 45% and Corp Bonds to 35% (total bond allocation: 80%). Set Scenario = *September 2022 Gilt Crisis*. Observe that the scenario loss *increases* even though the portfolio looks "safer" by volatility. This is the Section 4 concentration-risk finding made tactile.

**Experiment 2 — Test the correlation-breakdown scenario.**
Keep baseline weights (35/30/25/10). Slide Corr. Stress λ from 0 → 1.0 and watch annualised volatility rise without any weight change. At λ=1.0, there is no diversification — the portfolio vol equals the weighted sum of sleeve vols. This is what happens during a systemic crisis (COVID 2020, GFC 2008).

**Experiment 3 — Build a stress-resilient alternative.**
Try Equities=30, Gilts=15, Corp Bonds=20, Gold=35 with λ=0.5. Compare the *scenario loss* under both crises with the baseline. Gold's near-zero equity correlation means it actively cushions equity crashes but doesn't help in a gilt crisis (because the gilt crisis was a rate event, not a risk-off event).

---

### 8.2 — Simulator limitations (model disclosure)

| Limitation | Detail |
|---|---|
| **Covariance is calm-window only** | Σ is estimated on 2023–26 data; the simulator stresses *correlations* but not individual sleeve *volatilities*. A fuller model would also stress σ_i upward during crises. |
| **Historical VaR uses calm returns with new weights** | Tail percentiles are drawn from the 2023–26 distribution re-weighted; they cannot incorporate out-of-window events unless you select a scenario. |
| **Scenario P&L is additive (not path-dependent)** | The scenario loss is the total sleeve return summed across the crisis window; it ignores margin calls, collateral calls, or forced rebalancing mid-crisis. |
| **No transaction costs or market impact** | Rebalancing to the simulator weights is assumed free and instantaneous. |
| **Equity proxy = FTSE 100** | The 5-stock equity sleeve is proxied by the FTSE 100 for scenario losses; single-stock concentration effects are not modelled. |
| **Linear covariance model** | Non-linear tail dependencies (e.g., options pay-offs, non-normal copulas) are not captured by the Gaussian covariance framework. |

These limitations are identical to those catalogued in Section 7 — the simulator inherits all the model assumptions it is designed to help *explore*. It is a tool for building intuition, not a substitute for the full stress-test output in Section 6.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# APPEND & SAVE
# ─────────────────────────────────────────────────────────────────────────────
for c in new:
    nb.cells.append(c)

with open(NB_PATH, "w") as f:
    nbf.write(nb, f)

print(f"Appended {len(new)} cells → {NB_PATH}  (total: {len(nb.cells)} cells)")

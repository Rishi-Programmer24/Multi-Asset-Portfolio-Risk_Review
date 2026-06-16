"""
Appends Section 9 (Conclusion) to risk_review.ipynb.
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
# SECTION 9 HEADER
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""---
## Section 9: Conclusion & Key Findings
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S9 CELL 1: FINAL FINDINGS SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_code_cell("""\
# ── S9 Cell 1: Final findings at a glance ────────────────────────────────────
# Pull key numbers from all previous sections into one clean summary.

from scipy.stats import norm as _norm

# Re-derive worst-day sigma events from Section 7 variables (in scope)
worst_2022  = synth_port.loc["2022-08-01":"2022-11-30"].min()
worst_covid = synth_port.loc["2020-01-17":"2020-04-30"].min()
z_2022      = (worst_2022  - calm_mean) / calm_sigma
z_covid     = (worst_covid - calm_mean) / calm_sigma
p_2022      = _norm.cdf(z_2022)
p_covid     = _norm.cdf(z_covid)
recur_2022  = (1.0 / p_2022) / 252 if p_2022 > 0 else float("inf")

nav = PORTFOLIO_NAV / 1e6     # £M

print("=" * 70)
print("  INDEPENDENT RISK REVIEW — FINAL FINDINGS SUMMARY")
print(f"  Portfolio: GBP Multi-Asset  |  NAV: £{nav:.0f}M  |  Window: 2023-26")
print("=" * 70)

print()
print("  PERFORMANCE")
print(f"    Ann. return (portfolio)   : {ann_return_port*100:>7.2f}%")
print(f"    Ann. return (FTSE 100)    : {ann_return_bench*100:>7.2f}%")
print(f"    Active return vs FTSE     : {ann_active_return*100:>7.2f}%  ← benchmark artefact")
print(f"    Information Ratio         : {info_ratio:>7.4f}  ← negative: see Section 4")
print(f"    Sharpe Ratio              : {sharpe:>7.4f}")
print(f"    Beta vs FTSE 100          : {beta:>7.4f}  ← low due to 55% bond allocation")
print(f"    Max Drawdown              : {dd_port['mdd']*100:>7.2f}%")

print()
print("  TAIL RISK (CALM WINDOW)")
print(f"    Ann. Volatility           : {ann_vol_port*100:>7.2f}%")
print(f"    95% Historical VaR (1d)   : {hist_var_95*100:>7.4f}%  = £{hist_var_95*nav:.2f}M")
print(f"    99% Historical VaR (1d)   : {hist_var_99*100:>7.4f}%  = £{hist_var_99*nav:.2f}M")
print(f"    95% CVaR / ES (1d)        : {hist_cvar_95*100:>7.4f}%  = £{hist_cvar_95*nav:.2f}M")

print()
print("  STRESS TEST RESULTS")
print(f"    Sep 2022 Gilt Crisis loss : {gilt_total:>7.2f}%  = £{abs(gilt_total)/100*nav:.1f}M")
print(f"    COVID-19 Crash loss       : {covid_total:>7.2f}%  = £{abs(covid_total)/100*nav:.1f}M")
print(f"    (99% hist. VaR, 1-day     : {hist_var_99*100:>7.4f}%  = £{hist_var_99*nav:.2f}M)")
print(f"    Stress-to-VaR multiple    : {abs(gilt_total)/(hist_var_99*100):.0f}x (gilt crisis)  |  "
      f"{abs(covid_total)/(hist_var_99*100):.0f}x (COVID)")

print()
print("  MODEL FAILURE — SIGMA-EVENT ANALYSIS")
print(f"    Daily calm-window sigma   : {calm_sigma*100:.4f}%")
print(f"    Sep 2022 worst day        : {worst_2022*100:.2f}%  =  {z_2022:.1f}sigma")
print(f"    COVID 2020 worst day      : {worst_covid*100:.2f}%  = {z_covid:.1f}sigma")
print(f"    Sep 2022 normal-model P   : {p_2022:.2e}  (recurs every {recur_2022:,.0f} yrs)")
print(f"    COVID normal-model P      : {p_covid:.2e}  (recurs every >> age of universe)")
print(f"    Both events occurred within 3 years of each other.")

print()
print("=" * 70)
print("  SECOND-LINE RECOMMENDATIONS (IN ORDER OF URGENCY)")
print("=" * 70)
print("  1. Replace the benchmark  — switch from FTSE 100 to a blended multi-asset")
print("     benchmark (e.g. 60/40 gilt-adjusted or ARC Sterling Balanced peer group).")
print("     Without this, every attribution metric is measuring the wrong thing.")
print()
print("  2. Impose a duration DV01 limit  — the IGLT+SLXX combined position is a")
print("     directional rate bet. A DV01 cap (e.g. £7M per £100M NAV) caps the")
print("     exposure structurally without dictating which instruments to use.")
print()
print("  3. Add scenario overrides to the limit framework  — if the Sep 2022 or")
print("     COVID scenario loss exceeds parametric VaR, the scenario loss is the")
print("     binding constraint, not the model number. One line change to the limit calc.")
print()
print("  4. Maintain a qualitative fragility register  — gilts market LDI leverage,")
print("     ETF liquidity mismatch (SLXX bid-ask in stress), GLD FX exposure, Shell")
print("     and Unilever single-stock concentration. Quarterly review, IC-presented.")
print("=" * 70)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# S9 CELL 2: CONCLUSION PROSE (markdown)
# ─────────────────────────────────────────────────────────────────────────────
new.append(nbf.v4.new_markdown_cell("""Running a risk review on data you've cleaned yourself is a different experience from reading someone else's model output. You notice things — not always the things you expect.

---

### On the benchmark problem

The −2.70% active return and −0.35 Information Ratio look alarming until you step back and notice that the portfolio is 55% bonds, benchmarked against an all-equity index. Of course it trails when equities rally. The FTSE 100 is not a fair comparator for this mandate — it's not even a reasonable one. Before the portfolio manager is challenged on anything, the second line should get the benchmark changed to something that reflects the actual risk budget: a blended gilt-equity index, or an ARC Sterling Balanced peer group. Everything in the attribution is noise until that's done.

---

### On the rate risk

Fixing the benchmark doesn't fix the duration. A combined 55% allocation to rate-sensitive bonds — IGLT at 30% and SLXX at 25% — is a directional bet on interest rates. You don't need a model to see this. You need a calculator and the word "duration."

When the mini-budget landed in September 2022, that bet lost. The stress tests show a multi-percentage loss anchored to the IGLT crisis window. The "defensive" allocation drove more of that loss than the equity sleeve. This is the central paradox of the portfolio: the thing designed to reduce risk was the source of the largest stress loss.

Gold behaved differently in each crisis. In the COVID crash it cushioned the equity drawdown — exactly as the diversification narrative promises. In the gilt crisis it was roughly flat, which at least meant it didn't add to the pain. A 10% gold allocation provides real insurance in a risk-off environment. It provides nothing in a rate-shock environment. These are different regimes, and the portfolio is not equally prepared for both.

---

### On what VaR can and cannot tell you

The calm-window numbers are technically correct. 95% historical VaR of 0.63%, shallow maximum drawdown, annualised volatility of 6.85%. All true within the 2023–2026 sample.

Then the COVID worst day turns out to be 14 standard deviations from normal. The model assigned that day a probability of 3.9 × 10⁻⁴⁵ — a number so small it has no physical interpretation. The September 2022 gilt worst day was −5.5 standard deviations: something the model said recurs every 160,000 years. Both happened within a three-year window.

The model didn't understate the risk. It declared the risk impossible. That is a different kind of failure.

---

### On what went wrong in 2022 specifically

No amount of VaR sophistication would have caught the gilt crisis. The LDI forced-seller loop — where margin calls triggered gilt sales which triggered more margin calls — doesn't appear in any price series. You cannot backtest a structural feedback mechanism through a return file. The only tool that could have flagged this beforehand is judgment: *"We hold 30% in long gilts. The gilt market carries structural leverage through LDI funds. If rates move fast, the plumbing could break."*

That's not a quantitative model. That's a qualitative fragility register and someone paying attention to it.

---

### What the second line should do

Start with the benchmark — it's a governance failure that predates any risk discussion. Then impose a combined-duration DV01 limit so the rate bet is capped structurally. Add scenario overrides to the limit framework so the September 2022 and COVID losses become hard floors, not optional context. Finally, maintain a quarterly fragility register that names the structural risks a price model can't see: LDI leverage, ETF bid-ask spreads in stress, GLD FX exposure, single-stock concentration in Shell and Unilever.

---

### What this review actually says

The portfolio is probably doing what it was designed to do. The low volatility and shallow drawdown are real — just incomplete. The VaR looks fine, the correlations look reasonable, the credit quality is solid investment-grade. None of that matters if the risk framework is calibrated on a window that contains neither of the two biggest dislocations the portfolio would face.

The second line's job — the whole point of this notebook — is to say that out loud before it matters.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# APPEND & SAVE
# ─────────────────────────────────────────────────────────────────────────────
for c in new:
    nb.cells.append(c)

with open(NB_PATH, "w") as f:
    nbf.write(nb, f)

print(f"Appended {len(new)} cells → {NB_PATH}  (total: {len(nb.cells)} cells)")

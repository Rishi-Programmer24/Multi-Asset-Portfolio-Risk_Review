"""
Appends Section 3 cells to risk_review.ipynb.
Loads the existing executed notebook, strips outputs from existing cells
(so we re-execute everything cleanly), appends new Section 3 cells, saves.
"""
import nbformat as nbf

NB_PATH = "/Users/rishikeshmadhavan/ Python Projects/Risk Project/risk_review.ipynb"

# Load existing notebook (already has Sections 1+2 with outputs)
with open(NB_PATH) as f:
    nb = nbf.read(f, as_version=4)

# Clear all existing cell outputs so re-execution starts from scratch
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None

new_cells = []

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 HEADER
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_markdown_cell("""---
## Section 3: Core Risk & Performance Metrics

All metrics are computed manually — no black-box risk libraries. Every formula is shown in comments alongside the code so a risk manager can audit the logic step by step.

**Annualisation convention:** 252 trading days per year throughout.

**Confidence levels:** VaR and CVaR computed at both 95% and 99% to illustrate the tail sensitivity.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-1: ANNUALISED RETURN & VOLATILITY
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 1: Annualised return and volatility ───────────────────────────────
# Annualised return  : (1 + μ_daily)^252 − 1   (compound daily mean return)
# Annualised vol     : σ_daily × √252           (scale by square root of time)
# These are the two most fundamental risk/return summary statistics.

TRADING_DAYS = 252    # convention; actual observed may differ slightly

# ── Portfolio ─────────────────────────────────────────────────────────────────
mu_daily_port   = port_returns.mean()
sig_daily_port  = port_returns.std(ddof=1)          # sample std dev

ann_return_port = (1 + mu_daily_port) ** TRADING_DAYS - 1
ann_vol_port    = sig_daily_port * np.sqrt(TRADING_DAYS)

# ── Benchmark (FTSE 100) ──────────────────────────────────────────────────────
mu_daily_bench  = returns_bench.mean()
sig_daily_bench = returns_bench.std(ddof=1)

ann_return_bench = (1 + mu_daily_bench) ** TRADING_DAYS - 1
ann_vol_bench    = sig_daily_bench * np.sqrt(TRADING_DAYS)

print("=" * 55)
print(f"{'Metric':<30} {'Portfolio':>10}  {'FTSE 100':>10}")
print("=" * 55)
print(f"{'Annualised Return':<30} {ann_return_port*100:>9.2f}%  {ann_return_bench*100:>9.2f}%")
print(f"{'Annualised Volatility':<30} {ann_vol_port*100:>9.2f}%  {ann_vol_bench*100:>9.2f}%")
print("=" * 55)
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Interpretation:** Annualised return measures the compound growth rate assuming the observed mean daily return is sustained for a full year. Annualised volatility (the annualised standard deviation of daily returns) is the core input to parametric VaR.

**Blind spot:** Volatility is symmetric — it penalises upside and downside equally. A portfolio that only goes up in large chunks but has small, frequent down days may show high volatility but is actually very different in character from one with large, rare crashes. This motivates the Sortino ratio (downside-only deviation) computed below.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-2: BETA & TRACKING ERROR
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 2: Beta and Tracking Error ───────────────────────────────────────
# Beta = Cov(r_portfolio, r_benchmark) / Var(r_benchmark)
#      = sensitivity of portfolio return to benchmark return
#
# Active Return (daily) = r_portfolio − r_benchmark
# Tracking Error = annualised std dev of active returns
#                = σ(active_daily) × √252

# ── Beta ──────────────────────────────────────────────────────────────────────
cov_matrix     = np.cov(port_returns, returns_bench, ddof=1)  # 2×2 matrix
cov_port_bench = cov_matrix[0, 1]        # off-diagonal = Cov(port, bench)
var_bench      = cov_matrix[1, 1]        # diagonal element = Var(bench)

beta = cov_port_bench / var_bench

# ── Tracking Error ────────────────────────────────────────────────────────────
active_returns  = port_returns - returns_bench          # daily active return
tracking_error  = active_returns.std(ddof=1) * np.sqrt(TRADING_DAYS)

# ── Active Return (annualised) ────────────────────────────────────────────────
ann_active_return = ann_return_port - ann_return_bench

print("=" * 55)
print(f"{'Metric':<30} {'Value':>15}")
print("=" * 55)
print(f"{'Beta (vs FTSE 100)':<30} {beta:>15.4f}")
print(f"{'Annualised Active Return':<30} {ann_active_return*100:>14.2f}%")
print(f"{'Tracking Error (ann.)':<30} {tracking_error*100:>14.2f}%")
print("=" * 55)
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Interpretation — Beta:** A beta below 1.0 means the portfolio amplifies benchmark moves less than one-for-one. This is expected given the large bond allocation (IGLT 30%, SLXX 25%) which dampens equity market sensitivity. A beta significantly different from 1.0 with low tracking error would be unusual and worth investigating.

**Interpretation — Tracking Error:** Tracking error quantifies how consistently the portfolio deviates from its benchmark. A mandate might impose a TE budget (e.g., "TE ≤ 3%"). If the computed TE is large, a second-line challenge should ask whether the excess return (Information ratio, computed below) justifies the active risk taken.

**Blind spot:** Beta assumes a *linear* relationship between portfolio and benchmark returns. During market stress, correlations spike and the relationship becomes non-linear — beta underestimates systematic exposure in a crisis. This is a well-known failure mode of CAPM-based hedging.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-3: MAX DRAWDOWN
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 3: Maximum Drawdown and Drawdown Duration ─────────────────────────
# Drawdown(t) = [P(t) - Peak(t)] / Peak(t)    where Peak(t) = max(P) up to t
#
# We compute this on the cumulative return series (growth of £1 invested).
# Maximum Drawdown (MDD) = the largest peak-to-trough decline over the window.
# Drawdown Duration      = length of time from peak to recovery (or to today
#                          if not yet recovered).

def compute_drawdown(return_series, name="Series"):
    \"\"\"Return dict with MDD, start date, trough date, recovery date, duration.\"\"\"
    # Build wealth index: cumulative product of (1 + r)
    wealth = (1 + return_series).cumprod()

    # Rolling maximum (the 'peak' at each point in time)
    peak = wealth.cummax()

    # Drawdown series: how far below peak at each date
    drawdown = (wealth - peak) / peak

    # Maximum drawdown value and its location (trough)
    mdd        = drawdown.min()
    trough_idx = drawdown.idxmin()

    # Peak just before the trough: last date where wealth == peak before trough
    peak_series  = wealth[:trough_idx]
    peak_idx     = peak_series.idxmax()

    # Recovery: first date after trough where wealth returns to the prior peak
    peak_value   = peak[trough_idx]
    post_trough  = wealth[trough_idx:]
    recovered    = post_trough[post_trough >= peak_value]
    recovery_idx = recovered.index[0] if not recovered.empty else None

    if recovery_idx:
        duration = (recovery_idx - peak_idx).days
    else:
        duration = (return_series.index[-1] - peak_idx).days
        recovery_idx = None   # still in drawdown or not yet recovered

    return {
        "name":          name,
        "mdd":           mdd,
        "peak_date":     peak_idx,
        "trough_date":   trough_idx,
        "recovery_date": recovery_idx,
        "duration_days": duration,
        "wealth":        wealth,
        "drawdown":      drawdown,
    }

dd_port  = compute_drawdown(port_returns,  name="Portfolio")
dd_bench = compute_drawdown(returns_bench, name="FTSE 100")

for dd in [dd_port, dd_bench]:
    print(f"{'─'*50}")
    print(f"  {dd['name']}")
    print(f"  Max Drawdown       : {dd['mdd']*100:.2f}%")
    print(f"  Peak Date          : {dd['peak_date'].date()}")
    print(f"  Trough Date        : {dd['trough_date'].date()}")
    if dd['recovery_date']:
        print(f"  Recovery Date      : {dd['recovery_date'].date()}")
    else:
        print(f"  Recovery Date      : NOT YET RECOVERED")
    print(f"  Duration           : {dd['duration_days']} days")
print(f"{'─'*50}")
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Interpretation:** Maximum drawdown is the worst peak-to-trough loss an investor would have experienced if they had bought at the worst possible moment and sold at the bottom. It is arguably more intuitive than VaR for communicating risk to non-technical stakeholders.

**Blind spot:** MDD is a backward-looking, path-dependent statistic — it tells you the worst loss *that did happen*, not the worst loss *that could happen*. The next drawdown may be deeper. MDD also says nothing about the *probability* of a given drawdown, which is what VaR and CVaR address. Furthermore, a short data window (3 years) may not have captured a truly severe market dislocation.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-4: DRAWDOWN CHART
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 4: Drawdown visualisation ────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("Wealth Index and Drawdown — Portfolio vs FTSE 100", fontweight="bold", y=1.01)

# ── Top panel: wealth index ───────────────────────────────────────────────────
ax1 = axes[0]
ax1.plot(dd_port["wealth"].index,  dd_port["wealth"],
         color="#457B9D", linewidth=1.5, label="Portfolio")
ax1.plot(dd_bench["wealth"].index, dd_bench["wealth"],
         color="#E63946", linewidth=1.5, label="FTSE 100", linestyle="--")
ax1.set_ylabel("Wealth Index (£1 invested)")
ax1.set_title("Cumulative Wealth", fontweight="bold")
ax1.legend()
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:.2f}"))

# ── Bottom panel: drawdown ────────────────────────────────────────────────────
ax2 = axes[1]
ax2.fill_between(dd_port["drawdown"].index,  dd_port["drawdown"]*100,  0,
                 color="#457B9D", alpha=0.4, label="Portfolio DD")
ax2.fill_between(dd_bench["drawdown"].index, dd_bench["drawdown"]*100, 0,
                 color="#E63946", alpha=0.3, label="FTSE 100 DD")
ax2.axhline(dd_port["mdd"]*100, color="#457B9D", linestyle=":", linewidth=1.2,
            label=f"Portfolio MDD: {dd_port['mdd']*100:.2f}%")
ax2.axhline(dd_bench["mdd"]*100, color="#E63946", linestyle=":", linewidth=1.2,
            label=f"FTSE 100 MDD: {dd_bench['mdd']*100:.2f}%")
ax2.set_ylabel("Drawdown (%)")
ax2.set_title("Drawdown from Peak", fontweight="bold")
ax2.set_xlabel("Date")
ax2.legend(loc="lower left")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("drawdown.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] drawdown.png")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-5: HISTORICAL VaR
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 5: Historical VaR — manual computation ────────────────────────────
# Historical VaR at confidence level α:
#   VaR_hist(α) = −np.percentile(return_series, (1−α)×100)
#
# Interpretation: with probability α, the 1-day loss will NOT exceed VaR_hist.
# Equivalently, there is a (1−α) chance of a loss at least this large.
#
# We use np.percentile directly on the empirical return distribution.
# No parametric assumptions → the fat tails observed in Section 2 are
# captured automatically.

CL_95 = 0.95
CL_99 = 0.99

# np.percentile(returns, 5)  gives the 5th percentile return
# VaR is quoted as a *positive* loss number (sign flip)
hist_var_95 = -np.percentile(port_returns, (1 - CL_95) * 100)
hist_var_99 = -np.percentile(port_returns, (1 - CL_99) * 100)

print("Historical VaR (1-day, empirical percentile)")
print("=" * 50)
print(f"  95% Historical VaR : {hist_var_95*100:>7.4f}%")
print(f"  99% Historical VaR : {hist_var_99*100:>7.4f}%")
print("=" * 50)
print(f"  Interpretation: on 5% of days, loss exceeds {hist_var_95*100:.4f}%")
print(f"  For a £100M portfolio:")
print(f"    95% VaR = £{hist_var_95*100e6/1e6:.2f}M")
print(f"    99% VaR = £{hist_var_99*100e6/1e6:.2f}M")
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Interpretation:** Historical VaR is the empirical loss that was exceeded on only 5% (or 1%) of observed trading days. It requires no assumption about the return distribution shape — it directly reads off the percentile from actual data.

**Blind spot:** Historical VaR is entirely backward-looking. It can only capture risks that *already occurred* in the sample window. The September 2022 gilt crisis, which is *outside* our 2023–2026 window, would not be reflected in this VaR estimate at all — this is a critical limitation explored in Section 6 (Stress Testing). Additionally, the 3-year window (745 observations) means the 99% VaR is estimated from approximately 7–8 data points, making it statistically noisy.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-6: PARAMETRIC VaR
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 6: Parametric VaR — explicit formula, no black-box ───────────────
# Assumes portfolio returns are normally distributed.
# Parametric VaR(α) = −(μ − z_α × σ)
#   where:
#     μ     = sample mean of daily returns
#     σ     = sample std dev of daily returns
#     z_α   = α-quantile of the standard normal  (e.g. −1.645 for 95%)
#
# We use scipy.stats.norm.ppf to get the z-score precisely.
# ppf(p) = Percent Point Function = inverse CDF = z-score for probability p.
# At 95% confidence: we want the 5th percentile → ppf(0.05) = −1.6449

from scipy.stats import norm

# Compute portfolio mean and std dev explicitly
mu_port    = port_returns.mean()      # daily mean return
sigma_port = port_returns.std(ddof=1) # daily std dev (sample, not population)

# Z-scores: ppf(1 - confidence) gives the LEFT tail quantile (a negative number)
z_95 = norm.ppf(1 - CL_95)  # = norm.ppf(0.05) ≈ −1.6449
z_99 = norm.ppf(1 - CL_99)  # = norm.ppf(0.01) ≈ −2.3263

# VaR = −(mean + z × std) where z is negative → loss is positive
param_var_95 = -(mu_port + z_95 * sigma_port)
param_var_99 = -(mu_port + z_99 * sigma_port)

print("Parametric VaR (1-day, normal distribution assumption)")
print("=" * 58)
print(f"  Daily μ (mean return)   : {mu_port:.6f}  ({mu_port*100:.4f}%)")
print(f"  Daily σ (std dev)       : {sigma_port:.6f}  ({sigma_port*100:.4f}%)")
print(f"  z-score at 95%          : {z_95:.4f}  (norm.ppf(0.05))")
print(f"  z-score at 99%          : {z_99:.4f}  (norm.ppf(0.01))")
print(f"{'─'*58}")
print(f"  95% Parametric VaR      : {param_var_95*100:>7.4f}%")
print(f"  99% Parametric VaR      : {param_var_99*100:>7.4f}%")
print("=" * 58)

# Comparison with historical VaR
print()
print("VaR Comparison (Historical vs Parametric):")
print(f"  95%  Historical  {hist_var_95*100:>7.4f}%   Parametric  {param_var_95*100:>7.4f}%"
      f"   Δ = {(hist_var_95 - param_var_95)*100:+.4f}%")
print(f"  99%  Historical  {hist_var_99*100:>7.4f}%   Parametric  {param_var_99*100:>7.4f}%"
      f"   Δ = {(hist_var_99 - param_var_99)*100:+.4f}%")
print()
print("A positive Δ means Historical VaR > Parametric VaR → fat tails cause")
print("parametric VaR to UNDERESTIMATE tail risk.")
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Interpretation:** Parametric VaR uses the normal distribution formula: at 95%, the VaR is 1.645 standard deviations below the mean. It is fast and analytically tractable, but its validity depends entirely on the normality assumption — which the Jarque-Bera test in Section 2 already rejected.

**Blind spot:** Parametric VaR is calibrated to the *centre* of the distribution (mean and standard deviation) and extrapolates to the tails assuming normality. When excess kurtosis is positive (fat tails, as observed here), the *actual* tail losses are more severe than the normal distribution predicts. The difference between historical and parametric VaR at 99% is the most direct empirical measure of this underestimation.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-7: CONDITIONAL VaR (CVaR / Expected Shortfall)
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 7: Conditional VaR (CVaR / Expected Shortfall) ───────────────────
# CVaR(α) = Expected loss GIVEN that the loss exceeds VaR(α)
#          = average of all returns that fall in the worst (1-α)% of the distribution
#
# Formula (historical):
#   CVaR(α) = −mean(r_t  for all t where r_t ≤ −VaR_hist(α))
#
# CVaR is a coherent risk measure (satisfies sub-additivity) whereas VaR is not.
# Regulators (Basel III, FRTB) have moved from VaR to Expected Shortfall precisely
# because CVaR captures the *severity* of losses in the tail, not just the threshold.

# ── Historical CVaR ───────────────────────────────────────────────────────────
# Identify tail returns: those worse than the VaR threshold
tail_95 = port_returns[port_returns <= -hist_var_95]
tail_99 = port_returns[port_returns <= -hist_var_99]

hist_cvar_95 = -tail_95.mean()   # average loss in the 5% tail (positive number)
hist_cvar_99 = -tail_99.mean()   # average loss in the 1% tail

print("Conditional VaR / Expected Shortfall (historical)")
print("=" * 58)
print(f"  95% CVaR (ES)  : {hist_cvar_95*100:>7.4f}%  "
      f"(avg of {len(tail_95):>3d} worst days)")
print(f"  99% CVaR (ES)  : {hist_cvar_99*100:>7.4f}%  "
      f"(avg of {len(tail_99):>3d} worst days)")
print("=" * 58)

# CVaR / VaR ratio: how much worse than VaR is the average tail loss?
ratio_95 = hist_cvar_95 / hist_var_95
ratio_99 = hist_cvar_99 / hist_var_99
print(f"  CVaR/VaR ratio at 95%: {ratio_95:.3f}x  "
      f"(average tail loss is {ratio_95:.1f}x the VaR)")
print(f"  CVaR/VaR ratio at 99%: {ratio_99:.3f}x")
print()
print(f"  For a £100M portfolio:")
print(f"    95% CVaR = £{hist_cvar_95*100e6/1e6:.2f}M")
print(f"    99% CVaR = £{hist_cvar_99*100e6/1e6:.2f}M")
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Interpretation:** CVaR (also called Expected Shortfall or ES) answers the question: *"On the days when VaR is breached, how bad is it on average?"* It is a strictly more informative risk measure than VaR because it quantifies the size of the tail, not just its threshold.

A CVaR/VaR ratio above 1.2 signals a relatively fat tail — the average loss on bad days is substantially larger than the VaR threshold. This is the direct consequence of the positive excess kurtosis documented in Section 2.

**Blind spot:** Historical CVaR at 99% is estimated from only ~7–8 data points (1% of 745 days), so it carries enormous estimation uncertainty. A 95% confidence interval around the 99% CVaR estimate would likely span several percentage points. In practice, second-line teams use longer data windows (10+ years), multiple model methodologies, and scenario-based overrides to combat this instability.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-8: SHARPE, SORTINO, INFORMATION RATIO
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 8: Sharpe Ratio, Sortino Ratio, Information Ratio ─────────────────
#
# Sharpe Ratio  = (Ann. Return − Risk-Free Rate) / Ann. Volatility
# Sortino Ratio = (Ann. Return − Risk-Free Rate) / Downside Deviation
#   Downside Deviation = ann. std dev of returns BELOW a target (usually 0 or Rf)
# Information Ratio = Ann. Active Return / Tracking Error
#
# Risk-free rate: we use the approximate UK 3-month T-bill rate.
# As of 2025-2026 the Bank of England base rate has come down; we use ~4.5% p.a.
# as a reasonable approximation. In a live system this would be sourced from SONIA.

RISK_FREE_RATE = 0.045    # 4.5% p.a. — approximate UK 3m T-bill / SONIA

# Daily risk-free rate
rf_daily = (1 + RISK_FREE_RATE) ** (1 / TRADING_DAYS) - 1

# ── Sharpe Ratio ──────────────────────────────────────────────────────────────
sharpe = (ann_return_port - RISK_FREE_RATE) / ann_vol_port

# ── Sortino Ratio ─────────────────────────────────────────────────────────────
# Downside deviation: std dev of returns that fall BELOW the risk-free daily rate
downside_returns = port_returns[port_returns < rf_daily]
downside_dev_ann = downside_returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
sortino = (ann_return_port - RISK_FREE_RATE) / downside_dev_ann

# ── Information Ratio ─────────────────────────────────────────────────────────
# Already computed ann_active_return and tracking_error above
info_ratio = ann_active_return / tracking_error

print("=" * 58)
print("  Risk-Adjusted Performance Metrics")
print("=" * 58)
print(f"  Risk-Free Rate (p.a.)     : {RISK_FREE_RATE*100:.1f}%  (approx. UK SONIA)")
print(f"{'─'*58}")
print(f"  Annualised Return         : {ann_return_port*100:>7.2f}%")
print(f"  Annualised Volatility     : {ann_vol_port*100:>7.2f}%")
print(f"  Annualised Active Return  : {ann_active_return*100:>7.2f}%")
print(f"  Tracking Error            : {tracking_error*100:>7.2f}%")
print(f"  Downside Deviation (ann.) : {downside_dev_ann*100:>7.2f}%")
print(f"{'─'*58}")
print(f"  Sharpe Ratio              : {sharpe:>7.4f}")
print(f"  Sortino Ratio             : {sortino:>7.4f}")
print(f"  Information Ratio         : {info_ratio:>7.4f}")
print("=" * 58)
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Sharpe Ratio — interpretation:** Measures return per unit of *total* volatility above the risk-free rate. A Sharpe above 1.0 is generally considered good; below 0.5 suggests poor risk compensation. Blind spot: penalises upside volatility equally with downside, and assumes the risk-free rate is the only alternative.

**Sortino Ratio — interpretation:** Like Sharpe but only penalises *downside* deviation (returns below the risk-free rate). A higher Sortino than Sharpe ratio indicates the portfolio's volatility is skewed to the upside — the volatility is "good". If Sortino < Sharpe, the opposite is true. Blind spot: fewer data points enter the downside deviation estimate, making it noisier.

**Information Ratio — interpretation:** Measures active return per unit of active risk (tracking error). An IR above 0.5 is considered strong in active management. A negative IR means the portfolio underperformed the benchmark per unit of active risk taken — a direct challenge to the portfolio manager.

**The critical second-line question:** Do these ratios hold up under stress? Sharpe and IR are computed on *in-sample* data and will deteriorate in regimes not captured by the 3-year window. This is the motivation for the stress tests in Section 6.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-9: CUMULATIVE RETURN CHART
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 9: Cumulative return chart — Portfolio vs FTSE 100 ─────────────────
# Cumulative return = (1 + r₁)(1 + r₂)…(1 + rₜ) − 1
# This shows the total compounded return an investor would have received.

cum_port  = (1 + port_returns).cumprod() - 1
cum_bench = (1 + returns_bench).cumprod() - 1

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(cum_port.index,  cum_port*100,  color="#457B9D", linewidth=2,
        label=f"Portfolio  (ann. rtn: {ann_return_port*100:.1f}%)")
ax.plot(cum_bench.index, cum_bench*100, color="#E63946", linewidth=2,
        linestyle="--", label=f"FTSE 100   (ann. rtn: {ann_return_bench*100:.1f}%)")
ax.fill_between(cum_port.index, cum_port*100, cum_bench*100,
                where=(cum_port >= cum_bench),
                alpha=0.15, color="#457B9D", label="Outperformance")
ax.fill_between(cum_port.index, cum_port*100, cum_bench*100,
                where=(cum_port < cum_bench),
                alpha=0.15, color="#E63946", label="Underperformance")

ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
ax.set_title("Cumulative Return — Portfolio vs FTSE 100", fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Return (%)")
ax.legend(loc="upper left")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}%"))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("cumulative_returns.png", dpi=120, bbox_inches="tight")
plt.show()
print(f"[SAVED] cumulative_returns.png")
print(f"Final portfolio cumulative return : {cum_port.iloc[-1]*100:.2f}%")
print(f"Final benchmark cumulative return : {cum_bench.iloc[-1]*100:.2f}%")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-10: ROLLING VOLATILITY
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 10: Rolling 60-day annualised volatility ─────────────────────────
# Rolling volatility reveals volatility *regimes* — periods of elevated risk
# that a single annualised number would obscure.
# Window: 60 trading days ≈ 3 calendar months.

ROLL_WINDOW = 60

roll_vol_port  = port_returns.rolling(ROLL_WINDOW).std(ddof=1) * np.sqrt(TRADING_DAYS) * 100
roll_vol_bench = returns_bench.rolling(ROLL_WINDOW).std(ddof=1) * np.sqrt(TRADING_DAYS) * 100

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(roll_vol_port.index,  roll_vol_port,  color="#457B9D", linewidth=1.5,
        label="Portfolio (60d rolling vol)")
ax.plot(roll_vol_bench.index, roll_vol_bench, color="#E63946", linewidth=1.5,
        linestyle="--", label="FTSE 100 (60d rolling vol)")

# Mark the overall mean volatility as a reference line
ax.axhline(ann_vol_port*100,  color="#457B9D", linestyle=":", linewidth=1,
           alpha=0.7, label=f"Portfolio mean vol: {ann_vol_port*100:.1f}%")
ax.axhline(ann_vol_bench*100, color="#E63946", linestyle=":", linewidth=1,
           alpha=0.7, label=f"FTSE mean vol: {ann_vol_bench*100:.1f}%")

ax.set_title("Rolling 60-Day Annualised Volatility — Portfolio vs FTSE 100",
             fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Annualised Volatility (%)")
ax.legend(loc="upper right")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}%"))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("rolling_volatility.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] rolling_volatility.png")
print(f"Portfolio vol range: [{roll_vol_port.dropna().min():.1f}%, {roll_vol_port.dropna().max():.1f}%]")
print(f"Benchmark vol range: [{roll_vol_bench.dropna().min():.1f}%, {roll_vol_bench.dropna().max():.1f}%]")
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Interpretation:** Rolling volatility shows that risk is *not constant* — the static annualised volatility computed above is an average over a range of volatility regimes. Periods where the rolling vol spikes above the mean are risk events that a static VaR model (calibrated to the whole period) would systematically underweight.

**Key observation to report in the risk challenge (Section 4):** If portfolio volatility rises sharply above benchmark volatility during a specific period, the concentration in SHEL or ULVR (the two 10% equity positions) is likely the cause. This will be examined in the performance attribution analysis.

**Blind spot:** A 60-day window lags sharp volatility spikes — it takes ~60 days before a single large shock fully rolls out of the window. EWMA (Exponentially Weighted Moving Average) volatility, used in RiskMetrics, reacts faster but introduces parameter sensitivity. These are model choices the second line must document and validate.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-11: ROLLING CORRELATION HEATMAPS
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 11: Rolling 252-day correlation matrix — three time snapshots ─────
# We compute pairwise correlations across three non-overlapping windows:
#   Window 1: first year of data
#   Window 2: middle year
#   Window 3: most recent year
# This reveals whether diversification benefits (low cross-asset correlations)
# have been stable or have shifted — a key second-line challenge to the
# portfolio manager's diversification narrative.

CORR_WINDOW = 252   # 1 year rolling window for each snapshot

# Use all portfolio assets for the correlation analysis
PORTFOLIO_ASSETS = EQUITY_TICKERS + BOND_TICKERS + ["GLD_GBP"]

# Split the return series into three roughly equal windows
n = len(returns_assets)
w = n // 3

windows = {
    f"Year 1\\n({returns_assets.index[0].strftime('%b %y')}–"
    f"{returns_assets.index[w-1].strftime('%b %y')})":
        returns_assets.iloc[:w],
    f"Year 2\\n({returns_assets.index[w].strftime('%b %y')}–"
    f"{returns_assets.index[2*w-1].strftime('%b %y')})":
        returns_assets.iloc[w:2*w],
    f"Year 3\\n({returns_assets.index[2*w].strftime('%b %y')}–"
    f"{returns_assets.index[-1].strftime('%b %y')})":
        returns_assets.iloc[2*w:],
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Pairwise Correlation Matrix — Three Annual Windows", fontweight="bold", y=1.02)

# Short display names for the heatmap axes
short_names = {
    "SHEL.L": "SHEL", "AZN.L": "AZN", "HSBA.L": "HSBA",
    "ULVR.L": "ULVR", "RIO.L": "RIO", "IGLT.L": "IGLT",
    "SLXX.L": "SLXX", "GLD_GBP": "GLD"
}

for ax, (label, window_returns) in zip(axes, windows.items()):
    corr = window_returns.rename(columns=short_names).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # upper triangle mask
    sns.heatmap(
        corr, ax=ax, mask=mask,
        cmap="RdYlGn", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 8},
        square=True, linewidths=0.5, cbar=ax is axes[-1]
    )
    ax.set_title(label, fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig("correlation_heatmaps.png", dpi=120, bbox_inches="tight")
plt.show()
print("[SAVED] correlation_heatmaps.png")

# Print a summary of equity-bond correlation (the diversification cornerstone)
for label, w_ret in windows.items():
    label_clean = label.replace("\\n", " ")
    iglt_slxx_corr = w_ret["IGLT.L"].corr(w_ret["SLXX.L"])
    shel_iglt_corr = w_ret["SHEL.L"].corr(w_ret["IGLT.L"])
    print(f"{label_clean}")
    print(f"  SHEL ↔ IGLT (equity-gilt)  : {shel_iglt_corr:+.3f}")
    print(f"  IGLT ↔ SLXX (gilt-corp)    : {iglt_slxx_corr:+.3f}")
    print()
"""))

new_cells.append(nbf.v4.new_markdown_cell("""\
**Interpretation:** The correlation matrices reveal whether the portfolio's diversification assumptions are stable across time. The key relationships to monitor:

- **Equity ↔ Gilt (SHEL/ULVR ↔ IGLT):** Gilts are the portfolio's primary diversifier against equity risk. In a normal rate environment, this correlation is negative. If it turns positive (as it did briefly in 2022 when both equities and bonds sold off simultaneously), the diversification benefit collapses.
- **Gilt ↔ Corporate Bond (IGLT ↔ SLXX):** These should be highly correlated (both are duration-sensitive) but will diverge during credit stress events when corporate spreads widen independently of rate moves.
- **Gold ↔ Equities:** Gold typically has near-zero or slightly negative correlation with equities, serving as a crisis hedge. If this correlation rises toward equity correlations, the gold allocation's diversification value is diminished.

**The critical second-line challenge (foreshadowing Section 4):** If correlations across all asset classes spike toward 1 during a single year (visible as all heatmap squares turning green), this is a "correlation breakdown" — a systemic risk event where diversification fails precisely when it is needed most.
"""))

# ─────────────────────────────────────────────────────────────────────────────
# CELL S3-12: COMPREHENSIVE RISK SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
new_cells.append(nbf.v4.new_code_cell("""\
# ── S3 Cell 12: Consolidated risk & performance summary table ─────────────────
import pandas as pd

summary = pd.DataFrame({
    "Metric": [
        "Annualised Return",
        "Annualised Volatility",
        "Beta (vs FTSE 100)",
        "Tracking Error",
        "Max Drawdown",
        "Drawdown Duration (days)",
        "95% Historical VaR (1d)",
        "99% Historical VaR (1d)",
        "95% Parametric VaR (1d)",
        "99% Parametric VaR (1d)",
        "95% CVaR / ES (1d)",
        "99% CVaR / ES (1d)",
        "Sharpe Ratio",
        "Sortino Ratio",
        "Information Ratio",
    ],
    "Portfolio": [
        f"{ann_return_port*100:.2f}%",
        f"{ann_vol_port*100:.2f}%",
        f"{beta:.4f}",
        f"{tracking_error*100:.2f}%",
        f"{dd_port['mdd']*100:.2f}%",
        f"{dd_port['duration_days']}",
        f"{hist_var_95*100:.4f}%",
        f"{hist_var_99*100:.4f}%",
        f"{param_var_95*100:.4f}%",
        f"{param_var_99*100:.4f}%",
        f"{hist_cvar_95*100:.4f}%",
        f"{hist_cvar_99*100:.4f}%",
        f"{sharpe:.4f}",
        f"{sortino:.4f}",
        f"{info_ratio:.4f}",
    ],
    "FTSE 100": [
        f"{ann_return_bench*100:.2f}%",
        f"{ann_vol_bench*100:.2f}%",
        "1.0000 (by definition)",
        "—",
        f"{dd_bench['mdd']*100:.2f}%",
        f"{dd_bench['duration_days']}",
        "—", "—", "—", "—", "—", "—", "—", "—", "—",
    ]
}).set_index("Metric")

print("=" * 65)
print("  SECTION 3 — CONSOLIDATED RISK & PERFORMANCE SUMMARY")
print("=" * 65)
display(summary)
print()
print("Note: All VaR/CVaR figures are 1-day, in terms of return (% of portfolio).")
print("To convert to £: multiply by portfolio NAV (e.g., £100M).")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# APPEND & SAVE
# ─────────────────────────────────────────────────────────────────────────────
for cell in new_cells:
    nb.cells.append(cell)

with open(NB_PATH, "w") as f:
    nbf.write(nb, f)

print(f"Appended {len(new_cells)} cells → {NB_PATH}  (total: {len(nb.cells)} cells)")

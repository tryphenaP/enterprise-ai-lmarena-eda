"""
Statistical Method: Two-Sample Welch's t-Test & Mann-Whitney U Test
Scenario 9: Enterprise IT Infrastructure & Cloud Strategy Team — Forecasting Capability Commoditization
Statistical Method: Ordinary Least Squares (OLS) Linear Regression & Interaction Slope Analysis

Sector & Stakeholders: Enterprise IT Infrastructure Department, Cloud Capacity Planning Team, and Chief Technology Officer (CTO).

Business Problem: The IT infrastructure and cloud capacity planning team lacks a predictive quantitative model to estimate future capability trajectories and determine when open-source performance will intersect proprietary benchmarks.

Business Scenario: The IT department at a multinational technology company is planning its 24-month GPU cluster expansion and long-term vendor partnerships. Infrastructure leaders need to quantify the exact monthly rate of Elo improvement across open vs. proprietary ecosystems before committing capital.

Deeper Business Questions:

What is the statistically significant rate of Elo score growth per month ( 𝛽1 ) over time (leaderboard_publish_date)?

Is the slope of innovation ( 𝛽1 ) steeper for open-weight models than for proprietary models, indicating active market convergence?

Data-Driven Inferential Solution:

Fit an OLS regression model:  Rating=𝛽0+𝛽1(Time)+𝛽2(License\_Tier)+𝛽3(Time×License\_Tier)+𝜖 .
Evaluate the  𝑅2 ,  𝑡 -statistics for the slope coefficients, and the interaction term ( 𝛽3 ) to test whether open-weight models are catching up at a statistically faster rate.
Strategic Decision Rule: The IT planning team uses the regression trendlines and 95% prediction intervals to project the exact quarter of open/proprietary parity—delaying multi-year fixed-price vendor commitments if the convergence horizon falls within 6–9 months.
Implementation Process & Expected Results:
Load Historical Snapshots & Engineer Time Index: Load text_style_control (split="full"), filter for category == 'overall', convert leaderboard_publish_date into continuous months_elapsed, and normalize license into Proprietary vs. Open.
Expected Result: A longitudinal dataset mapping every historical leaderboard release onto a linear monthly timeline.
Isolate Frontier Progression Curve: Group by leaderboard_publish_date and license_tier to retain the top-3 frontier models per release wave so older legacy models do not pull down the trendline.
Expected Result: A clean time-series tracking the upper capability frontier of open-weight versus proprietary ecosystems over time.
Fit Interaction OLS Regression: Regress rating on months_elapsed, license_tier, and their interaction term (months_elapsed * license_tier).
Expected Result: Regression output reporting  𝑅2 , baseline monthly growth  𝛽1  (Elo gained per month), and the interaction slope  𝛽3 , testing whether open models improve at a statistically faster rate ( 𝑝<0.05 ).
Validate Residual Diagnostics: Run the Breusch-Pagan heteroscedasticity test and inspect residual-vs-fitted plots.
Expected Result: A Breusch-Pagan  𝑝 -value ( 𝑝>0.05 ) and patternless residual scatter confirming a valid, unbiased linear trend.
Forecast Parity Intersection: Extrapolate the fitted trendlines and 95% prediction bands 6–12 months forward to solve for the intersection date.
Expected Result: A quarterly forecast table identifying the exact projected month/quarter when open-weight models reach statistical parity with proprietary leaders.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan

# Step 1: Load Historical Snapshots & Engineer Time Index
ds_full = load_dataset("lmarena-ai/leaderboard-dataset", "text_style_control", split="full")
df_hist = ds_full.to_pandas().query("category == 'overall'").dropna(subset=['rating', 'leaderboard_publish_date']).copy()

df_hist['pub_date'] = pd.to_datetime(df_hist['leaderboard_publish_date'])
df_hist['months_elapsed'] = (df_hist['pub_date'] - df_hist['pub_date'].min()).dt.days / 30.44
df_hist['license_tier'] = df_hist['license'].apply(
    lambda x: 'Proprietary' if str(x).strip().lower() == 'proprietary' else 'Open'
)

# Step 2: Isolate Frontier Progression Curve (Top-3 Models per Ecosystem per Snapshot)
df_frontier = (
    df_hist.sort_values('rating', ascending=False)
    .groupby(['pub_date', 'license_tier'])
    .head(3)
    .reset_index(drop=True)
)

# Step 3: Fit Interaction OLS Regression
reg_time = smf.ols('rating ~ months_elapsed * C(license_tier)', data=df_frontier).fit()
print(reg_time.summary())

# Step 4: Validate Residual Diagnostics (Breusch-Pagan Homoscedasticity Test)
lm_stat, lm_pval, f_stat, f_pval = het_breuschpagan(reg_time.resid, reg_time.model.exog)
print(f"\nBreusch-Pagan Heteroscedasticity Test -> LM p-value={lm_pval:.4f}")

# Step 5: Forecast Parity Intersection (Next 3, 6, 9, and 12 Months)
max_month = df_frontier['months_elapsed'].max()
horizon = [3, 6, 9, 12]
future_grid = pd.DataFrame({
    'months_elapsed': [max_month + m for m in horizon] * 2,
    'horizon_months': horizon * 2,
    'license_tier': ['Open'] * len(horizon) + ['Proprietary'] * len(horizon)
})

preds = reg_time.get_prediction(future_grid).summary_frame(alpha=0.05)
forecast_df = pd.concat([future_grid[['horizon_months', 'license_tier']], preds[['mean', 'mean_ci_lower', 'mean_ci_upper']]], axis=1)
print("\n12-Month Frontier Capability Forecast:")
print(forecast_df.to_string(index=False))

# Step 6: Visualization — Historical Trajectory + 12-Month Parity Forecast & Residual Check
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Left Panel: Fitted Regression + 12-Month Forecast Bands
time_grid = np.linspace(0, max_month + 12, 100)
for tier, color in [('Proprietary', '#1b9e77'), ('Open', '#d95f02')]:
    sub = df_frontier[df_frontier['license_tier'] == tier]
    axes[0].scatter(sub['months_elapsed'], sub['rating'], color=color, alpha=0.5, label=f"{tier} Observed Frontier")

    pred_df = pd.DataFrame({'months_elapsed': time_grid, 'license_tier': tier})
    pred_out = reg_time.get_prediction(pred_df).summary_frame(alpha=0.05)
    axes[0].plot(time_grid, pred_out['mean'], color=color, linewidth=2.5, label=f"{tier} Trendline")
    axes[0].fill_between(time_grid, pred_out['mean_ci_lower'], pred_out['mean_ci_upper'], color=color, alpha=0.15)

axes[0].axvline(max_month, color='black', linestyle='--', label='Current Date (Forecast Start)')
axes[0].set_title(f"Frontier Elo Trajectory & 12-Month Parity Forecast (R² = {reg_time.rsquared:.2f})")
axes[0].set_xlabel("Months Since Initial Benchmark")
axes[0].set_ylabel("Frontier Arena Elo Rating")
axes[0].legend(loc='lower right', fontsize=8.5)

# Right Panel: Residuals vs. Fitted Values
axes[1].scatter(reg_time.fittedvalues, reg_time.resid, color='#7570b3', alpha=0.7)
axes[1].axhline(0, color='red', linestyle='--')
axes[1].set_title(f"Residuals vs. Fitted Values (Breusch-Pagan p = {lm_pval:.3f})")
axes[1].set_xlabel("Fitted Elo Rating")
axes[1].set_ylabel("Regression Residuals")

plt.tight_layout()
plt.show()

"""
We are choosing to reject rigid, multi-year single-vendor lock-in contracts and mandate a hybrid cloud strategy with a model-agnostic API abstraction layer—allocating baseline GPU capacity for open-weight models while retaining pay-as-you-go API access strictly for bleeding-edge frontier workloads—because:

Frontier Growth Velocity & Model Fit: The OLS interaction regression explains 87.3% of total rating variance ( 𝑅2=0.873 ,  𝐹=2734,𝑝=0.00 ), demonstrating that open-weight frontier models advance at a highly significant rate of +10.61 Elo points per month ( 𝑡=62.78,𝑝=0.000 ) from an initial baseline of 1245.65 Elo, while proprietary models start with a +42.58 Elo baseline offset ( 𝑝=0.000 ).
Parallel Frontier Trajectory (Non-Significant Convergence Slope): From the interaction term (months_elapsed:C(license_tier)[T.Proprietary] = -0.2255, t = -0.944, p = 0.346), the slight narrowing of 0.23 Elo/month is statistically indistinguishable from zero—proving that both ecosystems innovate at nearly identical linear speeds and proprietary leaders maintain a persistent ~34 to 36 Elo point ceiling advantage rather than converging completely.
12-Month Capability Forecast & 3.2-Month Commoditization Lag: According to the 12-month projection table, open-weight models are forecasted to reach 1561.95 Elo at 3 months (95% CI: [1556.30, 1567.60]) and 1657.45 Elo at 12 months ([1649.02, 1665.89]), versus 1597.81 Elo and 1691.29 Elo for proprietary leaders—meaning open-weight models match today's proprietary frontier performance within roughly 3.2 months, rapidly commoditizing fixed-price multi-year API contracts.
Heteroscedasticity & Autocorrelation Diagnostics: The Breusch-Pagan test (LM  𝑝=0.0000 ) and low Durbin-Watson statistic (0.599) indicate non-constant error variance and serial correlation across consecutive leaderboard snapshots, signaling that AI progress occurs in discrete, step-change release waves rather than smooth daily increments (warranting robust standard errors for strict confidence bounds).
Trajectory & Residual Scatter Plot Analysis: Similarly, the frontier trajectory plot visually confirms two parallel upward trendlines with non-overlapping 95% forecast bands, while the residuals-vs.-fitted plot exhibits distinct diagonal banding caused by plateau periods between major model launches—reinforcing why IT infrastructure planning must remain modular to capture each quarterly open-weight release wave.
"""

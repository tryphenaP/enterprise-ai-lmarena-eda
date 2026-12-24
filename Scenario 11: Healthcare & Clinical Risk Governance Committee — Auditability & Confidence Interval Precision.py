"""
Scenario 11: Healthcare & Clinical Risk Governance Committee — Auditability & Confidence Interval Precision
Statistical Method: Log-Linear Regression & Influence Diagnostics

Sector & Stakeholders: Healthcare Organization, Clinical AI Governance Committee, and Medical Risk & Compliance Officers.

Business Problem: A healthcare organization's clinical AI governance committee and risk management team lack an empirical rule for how many human blind-test evaluations (vote_count) are required before a model's leaderboard score is statistically trustworthy for clinical sign-off.

Business Scenario: A major hospital network and health organization must define a quantitative "Minimum Statistical Reliability Gate" before approving any newly released LLM for patient-facing triage or clinical documentation. Newly launched models often debut at the top of leaderboards with wide confidence intervals (rating_upper - rating_lower).

Deeper Business Questions:

How strongly does evaluation sample size (vote_count) predict confidence interval width ( CI\_Width=rating\_upper−rating\_lower )?

At what exact vote_count threshold does marginal uncertainty reduction flatten out enough for safe deployment in a regulated health organization?

Data-Driven Inferential Solution:

Regress confidence interval width against log-transformed vote count:  CI\_Width=𝛽0+𝛽1ln(vote\_count)+𝜖 .
Validate statistical significance via the regression  𝐹 -test and  𝑅2 , then solve the fitted equation for the exact vote_count required to achieve a target precision threshold (e.g.,  CI\_Width≤15  Elo points).
Strategic Decision Rule: The health organization codifies the regression-derived vote_count threshold into its clinical AI governance policy—automatically blocking production deployment of any newly released "hype" model until its evaluation volume reduces rating uncertainty below the approved safety margin.
Implementation Process & Expected Results:
Compute CI Width & Log Sample Size: Filter category == 'overall' and vote_count > 0, then calculate ci_width = rating_upper - rating_lower and log_votes = ln(vote_count).
Expected Result: Two engineered metrics capturing each model's total 95% confidence interval spread (typically  8  to  65  Elo points) and log-scaled blind evaluation volume.
Fit Log-Linear OLS Regression: Regress ci_width against log_votes using Ordinary Least Squares.
Expected Result: A high- 𝑅2  summary table ( 𝑅2>0.85 ), significant  𝐹 -statistic ( 𝑝<0.0001 ), intercept  𝛽0 , and negative decay slope  𝛽1  quantifying how rapidly error bounds tighten as votes accumulate.
Run Residual & Outlier Diagnostics: Inspect Q-Q normality plots and compute Cook's distance ( 𝐷𝑖>4/𝑛 ) across all models.
Expected Result: Diagnostic flags identifying any anomalous models with unusually noisy variance so they do not distort the governance gate calculation.
Solve for Clinical Governance Vote Threshold: Invert the fitted regression equation (min_votes = exp((target_width - b0) / b1)) for a target precision width of  15  Elo points ( ±7.5  margin).
Expected Result: An exact, auditable integer threshold (e.g., min_votes = 4,850 blind votes) defining the hospital's Minimum Statistical Reliability Gate.
Generate Approved Clinical Model Shortlist: Apply a compliance filter (vote_count >= min_votes) to classify all active models.
Expected Result: A governance shortlist separating statistically vetted models (Approved) from newly released, under-tested models (Blocked) for clinical board sign-off.

"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
from scipy import stats
import statsmodels.formula.api as smf

# Step 1: Compute CI Width & Log Sample Size
ds = load_dataset("lmarena-ai/leaderboard-dataset", "text_style_control", split="latest")
df_gov = ds.to_pandas().query("category == 'overall' and vote_count > 0").dropna(subset=['rating_upper', 'rating_lower']).copy()

df_gov['ci_width'] = df_gov['rating_upper'] - df_gov['rating_lower']
df_gov['log_votes'] = np.log(df_gov['vote_count'])

# Step 2: Fit Log-Linear OLS Regression
reg_gov = smf.ols('ci_width ~ log_votes', data=df_gov).fit()
print(reg_gov.summary())

# Step 3: Run Residual & Outlier Diagnostics (Cook's Distance)
influence = reg_gov.get_influence()
cooks_d = influence.cooks_distance[0]
df_gov['cooks_d'] = cooks_d
df_gov['is_outlier'] = cooks_d > (4 / len(df_gov))
print(f"\nInfluential Outliers Detected (Cook's D > 4/n): {df_gov['is_outlier'].sum()}")

# Step 4: Solve for Clinical Governance Vote Threshold (Target CI Width <= 15 Elo)
b0 = reg_gov.params['Intercept']
b1 = reg_gov.params['log_votes']
target_width = 15.0  # Max allowable +/- 7.5 Elo uncertainty margin
min_votes_required = int(np.ceil(np.exp((target_width - b0) / b1)))
print(f"\nMinimum Statistical Reliability Gate: {min_votes_required:,} blind evaluations")

# Step 5: Generate Approved Clinical Model Shortlist
df_gov['clinical_gate_passed'] = df_gov['vote_count'] >= min_votes_required
approved_models = (
    df_gov[df_gov['clinical_gate_passed']]
    [['model_name', 'organization', 'license', 'rating', 'ci_width', 'vote_count']]
    .sort_values('rating', ascending=False)
)

print(f"\nApproved Models Passing Governance Gate ({len(approved_models)} of {len(df_gov)}):")
print(approved_models.head(10).to_string(index=False))

# Step 6: Visualizations — Governance Gate Curve & Normal Q-Q Residual Plot
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Left Panel: Confidence Interval Width vs. Vote Count with Governance Gate
passed = df_gov[df_gov['clinical_gate_passed']]
blocked = df_gov[~df_gov['clinical_gate_passed']]

axes[0].scatter(blocked['vote_count'], blocked['ci_width'], color='#e63946', alpha=0.65, label='Blocked (High Uncertainty)')
axes[0].scatter(passed['vote_count'], passed['ci_width'], color='#2a9d8f', alpha=0.8, label='Approved (Statistically Vetted)')

vote_grid = np.linspace(df_gov['vote_count'].min(), df_gov['vote_count'].max(), 200)
fitted_curve = b0 + b1 * np.log(vote_grid)
axes[0].plot(vote_grid, fitted_curve, color='black', linewidth=2, label=f"Log-Linear Fit (R² = {reg_gov.rsquared:.2f})")

axes[0].axhline(target_width, color='navy', linestyle='--', label=f"Max Allowed CI Width ({target_width} Elo)")
axes[0].axvline(min_votes_required, color='darkorange', linestyle=':', linewidth=2, label=f"Min Gate ({min_votes_required:,} Votes)")
axes[0].set_xscale('log')
axes[0].set_title("Clinical AI Governance Gate: Rating Uncertainty vs. Evaluation Volume")
axes[0].set_xlabel("Blind Human Evaluation Vote Count (Log Scale)")
axes[0].set_ylabel("95% Confidence Interval Width (Elo Points)")
axes[0].legend(loc='upper right', fontsize=8.5)

# Right Panel: Normal Q-Q Plot of Residuals
stats.probplot(reg_gov.resid, dist="norm", plot=axes[1])
axes[1].set_title("Normal Q-Q Plot of Governance Regression Residuals")

plt.tight_layout()
plt.show()

"""
We are choosing to codify an empirical Minimum Statistical Reliability Gate of 11,588 blind human evaluations into clinical AI governance policy—automatically blocking newly released, under-tested models from patient-facing triage or clinical documentation while approving statistically vetted leaders such as Gemini 4 Argon (High) and Claude Opus 4.6 (High)—because:

Log-Linear Uncertainty Decay & Model Fit: Across  𝑛=427  evaluated models, the log-linear regression explains 86.2% of total confidence interval variance ( 𝑅2=0.862 ,  𝐹=2660,𝑝=4.96×10−185 ), establishing a highly significant negative decay slope of  𝛽1=−5.0001  ( 𝑡=−51.57,𝑝=0.000 ) from an intercept of 61.79 Elo, proving that every unit increase in  ln(vote\_count)  shrinks rating uncertainty by exactly 5.00 Elo points.
Empirical Governance Gate Threshold: Inverting the fitted regression equation to enforce the hospital's maximum allowable rating uncertainty of  ≤15.0  Elo points ( ±7.5  Elo safety margin) yields a strict threshold of 11,588 blind evaluations, automatically screening out 154 high-variance models (36.1%) while clearing 273 statistically vetted candidates (63.9%) for clinical board review.
Production Shortlist Precision & Risk Reduction: Approved leaders demonstrate exceptional score stability—led by Gemini 4 Argon (High) at 1519.81 Elo with a tight 10.06 Elo interval across 28,856 votes, and Claude Opus 4.6 (High) at 1502.87 Elo with a razor-thin 6.52 Elo interval across 84,109 votes—eliminating the clinical liability of deploying unverified leaderboard entrants.
Residual & Outlier Diagnostics (Cook's Distance & Q-Q Plot): Influence testing flags 28 outliers ( 𝐷𝑖>4/𝑛 ) alongside right-skewed tail deviations in the Normal Q-Q plot (Jarque-Bera  𝑝=5.29×10−11 , skewness  =1.496 ), reflecting low-volume models whose initial rating spreads sit above the log-linear curve and confirming why a hard vote-count floor is safer than relying on raw point estimates alone.
Governance Gate Curve & Q-Q Plot Analysis: Similarly, the scatter plot visually partitions blocked high-uncertainty models (red cluster below 11,588 votes, stretching above 40 Elo in width) from approved low-variance models (teal cluster to the right of the vertical gate line), providing the clinical risk committee with a transparent, auditable procurement filter.

"""

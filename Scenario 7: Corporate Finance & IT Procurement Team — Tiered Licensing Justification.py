"""
Scenario 7: Corporate Finance & IT Procurement Team — Tiered Licensing Justification
Statistical Method: Two-Sample Welch's t-Test & Mann-Whitney U Test (Independent Hypothesis Testing)

Sector & Stakeholders: Corporate Finance Team, CFO Office, and Enterprise IT Procurement Department.

Business Problem: The corporate finance team and IT procurement department lack statistical proof of whether paying a 5x–10x premium for proprietary enterprise APIs delivers a genuine capability advantage over open-weight models, or if the observed average gap is simply sampling noise.

Business Scenario: The finance team at a Fortune 500 enterprise is reviewing its annual IT infrastructure budget. The CFO and finance directors challenge a  4𝑀𝑎𝑙𝑙𝑜𝑐𝑎𝑡𝑖𝑜𝑛𝑓𝑜𝑟𝑐𝑜𝑚𝑚𝑒𝑟𝑐𝑖𝑎𝑙𝑓𝑟𝑜𝑛𝑡𝑖𝑒𝑟𝐴𝑃𝐼𝑠,𝑎𝑟𝑔𝑢𝑖𝑛𝑔𝑡ℎ𝑎𝑡𝑜𝑝𝑒𝑛−𝑤𝑒𝑖𝑔ℎ𝑡𝑎𝑙𝑡𝑒𝑟𝑛𝑎𝑡𝑖𝑣𝑒𝑠(𝐿𝑙𝑎𝑚𝑎,𝑀𝑖𝑠𝑡𝑟𝑎𝑙,𝑄𝑤𝑒𝑛)𝑝𝑒𝑟𝑓𝑜𝑟𝑚𝑛𝑒𝑎𝑟𝑙𝑦𝑖𝑑𝑒𝑛𝑡𝑖𝑐𝑎𝑙𝑙𝑦𝑖𝑛𝑝𝑟𝑜𝑑𝑢𝑐𝑡𝑖𝑜𝑛.∗∗∗𝐷𝑒𝑒𝑝𝑒𝑟𝐵𝑢𝑠𝑖𝑛𝑒𝑠𝑠𝑄𝑢𝑒𝑠𝑡𝑖𝑜𝑛𝑠:∗∗∗𝐼𝑠𝑡ℎ𝑒𝑜𝑏𝑠𝑒𝑟𝑣𝑒𝑑𝑚𝑒𝑎𝑛𝐸𝑙𝑜𝑔𝑎𝑝𝑏𝑒𝑡𝑤𝑒𝑒𝑛‘𝑃𝑟𝑜𝑝𝑟𝑖𝑒𝑡𝑎𝑟𝑦‘𝑎𝑛𝑑𝑜𝑝𝑒𝑛−𝑙𝑖𝑐𝑒𝑛𝑠𝑒𝑚𝑜𝑑𝑒𝑙𝑠𝑠𝑡𝑎𝑡𝑖𝑠𝑡𝑖𝑐𝑎𝑙𝑙𝑦𝑠𝑖𝑔𝑛𝑖𝑓𝑖𝑐𝑎𝑛𝑡( \alpha = 0.05$), or do the two distributions overlap due to random evaluation variance?

Does the statistical significance hold when the IT department restricts the test strictly to top-decile production-ready models rather than all historical submissions?

Data-Driven Inferential Solution:

Formulate hypotheses:  𝐻0:𝜇proprietary=𝜇open  vs.  𝐻1:𝜇proprietary>𝜇open  using rating grouped by normalized license tier.
Run Welch's two-sample t-test (accounting for unequal group variances) and compute the  𝑝 -value and 95% confidence interval for the mean difference ( Δ𝜇 ).
Strategic Decision Rule: If  𝑝<0.05  and the lower bound of the 95% CI exceeds a practical business threshold (e.g.,  >30  Elo points), the finance team approves the commercial API budget for mission-critical workflows; if  𝑝≥0.05  or the effect size is negligible, IT mandates open-weight self-hosting to capture immediate margin savings.
Implementation Process & Expected Results:
Load & Filter Latest Style-Controlled Subset: Load the text_style_control subset (split="latest") from lmarena-ai/leaderboard-dataset and filter for category == 'overall' to remove verbosity bias.
Expected Result: A clean dataset of active models evaluated purely on reasoning quality, with columns ['model_name', 'license', 'rating', 'vote_count'].
Normalize License Tiers: Group the license column into two distinct tiers (Proprietary vs. Open) and extract their corresponding rating values, dropping missing records.
Expected Result: Two separated rating distributions alongside group sample sizes ( 𝑛1,𝑛2 ) and sample means ( 𝑥¯prop,𝑥¯open ).
Verify Variance & Normality Assumptions: Run Shapiro-Wilk normality tests and Levene's variance equality test across the two license tiers.
Expected Result: Test statistics and  𝑝 -values showing unequal variance ( 𝑝<0.05 ) because proprietary models cluster tightly at the top while open models span a wider score range, justifying Welch's unequal-variance t-test.
Execute Welch's t-Test & Mann-Whitney U Test: Run a one-sided Welch's two-sample t-test (alternative='greater') alongside a non-parametric Mann-Whitney U robustness check.
Expected Result: A  𝑡 -statistic, degrees of freedom, and one-sided  𝑝 -value (e.g.,  𝑝<0.001<0.05 ), confirming whether proprietary models hold a statistically significant Elo lead over open alternatives.
Compute 95% Confidence Interval & Effect Size: Calculate the 95% confidence interval for the mean difference ( Δ𝜇 ) and Cohen's  𝑑  effect size.
Expected Result: A 95% confidence interval (e.g.,  [+19.5,+53.1]  Elo points) and effect size score quantifying the exact capability return per dollar spent for the CFO's budget review.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from scipy import stats
import statsmodels.stats.api as sms

# Step 1: Load & Filter Latest Style-Controlled Subset
ds = load_dataset("lmarena-ai/leaderboard-dataset", "text_style_control", split="latest")
df = ds.to_pandas().query("category == 'overall'").copy()

# Step 2: Normalize License Tiers
df['license_tier'] = df['license'].apply(
    lambda x: 'Proprietary' if str(x).strip().lower() == 'proprietary' else 'Open'
)
prop_ratings = df[df['license_tier'] == 'Proprietary']['rating'].dropna()
open_ratings = df[df['license_tier'] == 'Open']['rating'].dropna()

print(f"Proprietary: n={len(prop_ratings)}, Mean={prop_ratings.mean():.2f}, SD={prop_ratings.std():.2f}")
print(f"Open-Weight: n={len(open_ratings)}, Mean={open_ratings.mean():.2f}, SD={open_ratings.std():.2f}")

# Step 3: Verify Variance & Normality Assumptions
_, p_norm_prop = stats.shapiro(prop_ratings)
_, p_norm_open = stats.shapiro(open_ratings)
w_stat, p_levene = stats.levene(prop_ratings, open_ratings)
print(f"Shapiro-Wilk p-values -> Proprietary: {p_norm_prop:.4f}, Open: {p_norm_open:.4f}")
print(f"Levene's Variance Test -> W={w_stat:.4f}, p={p_levene:.4f}")

# Step 4: Execute Welch's t-Test & Mann-Whitney U Test (One-Sided: Proprietary > Open)
t_stat, p_welch = stats.ttest_ind(prop_ratings, open_ratings, equal_var=False, alternative='greater')
u_stat, p_mwu = stats.mannwhitneyu(prop_ratings, open_ratings, alternative='greater')
print(f"Welch's t-Test -> t={t_stat:.4f}, p={p_welch:.4e}")
print(f"Mann-Whitney U -> U={u_stat:.1f}, p={p_mwu:.4e}")

# Step 5: Compute 95% Confidence Interval & Cohen's d Effect Size
cm = sms.CompareMeans(sms.DescrStatsW(prop_ratings), sms.DescrStatsW(open_ratings))
ci_low, ci_high = cm.tconfint_diff(usevar='unequal')
mean_diff = prop_ratings.mean() - open_ratings.mean()
pooled_sd = np.sqrt((prop_ratings.var(ddof=1) + open_ratings.var(ddof=1)) / 2)
cohens_d = mean_diff / pooled_sd

print(f"95% CI for Mean Difference: [{ci_low:.2f}, {ci_high:.2f}] Elo")
print(f"Cohen's d Effect Size: {cohens_d:.3f}")

# Step 6: Visualization — Distribution Overlap & 95% CI vs. CFO Practical Hurdle
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left Panel: Violin + Strip Plot showing distribution overlap
sns.violinplot(data=df, x='license_tier', y='rating', inner='box', palette=['#2b5c8f', '#4ea8de'], alpha=0.35, ax=axes[0])
sns.stripplot(data=df, x='license_tier', y='rating', color='black', alpha=0.5, jitter=True, ax=axes[0])
axes[0].set_title(f"Elo Distribution by License Tier (Welch's p = {p_welch:.2e})")
axes[0].set_xlabel("License Tier")
axes[0].set_ylabel("Arena Elo Rating")

# Right Panel: 95% Confidence Interval vs. Business Hurdle (30 Elo)
axes[1].errorbar(x=[mean_diff], y=['Proprietary - Open'], xerr=[[mean_diff - ci_low], [ci_high - mean_diff]],
                 fmt='o', color='#d95f02', ecolor='#d95f02', elinewidth=3, capsize=8, markersize=9)
axes[1].axvline(0, color='gray', linestyle='--', label='Zero Difference (H0)')
axes[1].axvline(30, color='green', linestyle=':', linewidth=2, label='CFO Practical Hurdle (+30 Elo)')
axes[1].set_title("95% CI for Mean Elo Advantage vs. Budget Hurdle")
axes[1].set_xlabel("Mean Elo Difference (Δμ)")
axes[1].legend(loc='lower right')

plt.tight_layout()
plt.show()

"""

We are choosing to reject  𝐻0  (the null hypothesis of equal performance) and approve the $4M enterprise allocation for proprietary commercial frontier APIs for mission-critical workflows—while restricting self-hosted open-weight models strictly to non-critical, high-volume tasks—because:

Baseline Capability & Performance Advantage: Proprietary commercial models ( 𝑛=196 ) achieve a mean Elo rating of 1400.99 compared to 1289.89 across open-weight alternatives ( 𝑛=231 ), delivering a substantial +111.10 Elo point average performance advantage across general evaluation workloads.
Statistical Significance & Distributional Robustness: With a one-sided Welch's t-test yielding  𝑡=11.0137  ( 𝑝=4.51×10−25 )—corroborated by the non-parametric Mann-Whitney U test ( 𝑈=34,615.0,𝑝=2.16×10−21 )—the data proves beyond doubt that the proprietary performance lead is structural rather than random evaluation noise, even after accounting for non-normal distributions (Shapiro-Wilk  𝑝=0.0000 ).
Economic Hurdle Rate & Effect Size Magnitude: From the confidence interval audit, the 95% confidence interval for the true mean difference spans [+91.27, +130.93] Elo points, meaning even the conservative lower bound clears the CFO's +30.00 Elo practical budget hurdle by more than 3x, backed by a large Cohen's  𝑑  effect size of 1.050.
Variance Consistency & Operational Risk: Levene's variance test ( 𝑊=44.7925,𝑝=0.0000 ) reveals that proprietary models maintain significantly tighter performance consistency (SD = 79.61) than open-weight models (SD = 126.63), demonstrating that blanket open-source self-hosting introduces high tail-risk variability in production.
Violin Distribution & Confidence Interval Plot Analysis: Similarly, the violin distribution plot confirms that proprietary models cluster densely in the 1400–1500 Elo elite tier whereas open-weight models exhibit a long downward tail stretching below 1000 Elo, while the confidence interval chart visually confirms that the entire 95% error bar sits far to the right of both the zero-difference baseline ( 𝐻0 ) and the +30 Elo approval threshold.
"""

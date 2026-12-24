"""
Scenario 8: Enterprise Operations & Multi-Departmental Leadership — Cross-Unit AI Routing Strategy
Statistical Method: One-Way Analysis of Variance (ANOVA) + Post-Hoc Tukey HSD

Sector & Stakeholders: Enterprise Operations, Chief Operating Officer (COO), and Multi-Departmental Business Unit Leaders.

Business Problem: The enterprise lacks an analytical basis to determine whether model performance differs significantly across specialized business units, causing leadership to treat "AI capability" as a uniform metric across the entire organization.

Business Scenario: A diversified corporation wants to deploy a unified AI platform across four distinct internal departments and operating sectors: Software Engineering (coding), Legal & Compliance (industry_law_and_legal), Healthcare Operations (industry_medicine_and_healthcare), and Financial Advisory (industry_finance_and_business).

Deeper Business Questions:

Does average model performance vary significantly across enterprise industry verticals, or can a single benchmark score govern all business units?

Which specific operational departments suffer a statistically significant performance drop compared to general-purpose benchmarks?

Data-Driven Inferential Solution:

Partition total rating variance across the four domain categories ( 𝑎=4  levels):  𝑆𝑆𝑇=𝑆𝑆Domain+𝑆𝑆𝐸 , and compute  𝐹0=𝑀𝑆Domain𝑀𝑆𝐸 .
Test  𝐻0:𝜇coding=𝜇legal=𝜇healthcare=𝜇finance  at  𝛼=0.05 . If  𝐹0>𝐹crit , run post-hoc pairwise comparisons to pinpoint exact departmental gaps.
Strategic Decision Rule: If ANOVA rejects  𝐻0 , the organization abandons one-size-fits-all procurement and deploys specialized domain-validated models with custom human-in-the-loop guardrails strictly for the departments showing statistically lower Elo means.
Implementation Process & Expected Results:
Filter Departmental Categories: Filter the text subset (split="latest") where category.isin(['coding', 'industry_law_and_legal', 'industry_medicine_and_healthcare', 'industry_finance_and_business']) and drop missing ratings.
Expected Result: A long-format dataset spanning  𝑎=4  business verticals with group counts ( 𝑛𝑖 ), category means, and standard deviations.
Test Homogeneity of Variances: Run Levene's test across the four category groups to verify equal within-group variance.
Expected Result: Levene's  𝑊 -statistic and  𝑝 -value ( 𝑝>0.05 ), confirming that error variance ( 𝑀𝑆𝐸 ) is consistent enough across all four departments for standard ANOVA pooling.
Fit One-Way ANOVA Table: Partition total rating variance across the four departmental categories to generate the complete ANOVA table ( 𝐷𝐹,𝑆𝑆,𝑀𝑆,𝐹0,𝑝 -value).
Expected Result: An ANOVA table showing  𝐹0=𝑀𝑆Domain/𝑀𝑆𝐸  and  𝑝<0.05 , rejecting  𝐻0  and proving that model capability differs significantly across corporate verticals.
Run Post-Hoc Pairwise Comparisons: Execute Tukey's HSD multiple comparison test across all 6 department pairs at  𝛼=0.05 .
Expected Result: A pairwise difference table reporting mean Elo gaps, adjusted  𝑝 -values, and significance flags (True/False), identifying which exact department lags behind.
Generate Executive Distribution Plot: Plot comparative boxplots and mean confidence intervals across the four verticals.
Expected Result: A visual comparison chart highlighting median ratings, interquartile spreads, and top-performing models per business unit.
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from datasets import load_dataset
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# Step 1: Filter Departmental Categories
ds_text = load_dataset("lmarena-ai/leaderboard-dataset", "text", split="latest")
target_cats = [
    'coding',
    'industry_law_and_legal',
    'industry_medicine_and_healthcare',
    'industry_finance_and_business'
]
df_dept = ds_text.to_pandas().query("category in @target_cats").dropna(subset=['rating']).copy()

print("Department Summary Stats:")
print(df_dept.groupby('category')['rating'].agg(['count', 'mean', 'std']))

# Step 2: Test Homogeneity of Variances
groups = [grp['rating'].values for _, grp in df_dept.groupby('category')]
w_stat, p_levene = stats.levene(*groups)
print(f"\nLevene's Homogeneity Test -> W={w_stat:.4f}, p={p_levene:.4f}")

# Step 3: Fit One-Way ANOVA Table
anova_model = smf.ols('rating ~ C(category)', data=df_dept).fit()
anova_table = sm.stats.anova_lm(anova_model, typ=2)
f_val = anova_table.loc['C(category)', 'F']
p_val = anova_table.loc['C(category)', 'PR(>F)']
print("\nOne-Way ANOVA Table:")
print(anova_table)

# Step 4: Run Post-Hoc Pairwise Comparisons (Tukey HSD)
tukey = pairwise_tukeyhsd(endog=df_dept['rating'], groups=df_dept['category'], alpha=0.05)
print("\nTukey HSD Post-Hoc Results:")
print(tukey)

# Step 5: Visualizations — Departmental Boxplot & Tukey Simultaneous Confidence Intervals
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Left Panel: Boxplot with Group Means
sns.boxplot(data=df_dept, x='category', y='rating', palette='Set2', ax=axes[0])
means = df_dept.groupby('category')['rating'].mean().reindex(df_dept['category'].unique())
axes[0].scatter(range(len(means)), means, color='red', zorder=5, label='Group Mean', s=60)
axes[0].set_title(f"Departmental Elo Performance (ANOVA F = {f_val:.2f}, p = {p_val:.2e})")
axes[0].set_xlabel("Enterprise Business Unit")
axes[0].set_ylabel("Arena Elo Rating")
axes[0].tick_params(axis='x', rotation=20)
axes[0].legend()

# Right Panel: Tukey HSD Multiple Comparison Plot
tukey.plot_simultaneous(ax=axes[1])
axes[1].set_title("Tukey HSD 95% Simultaneous Confidence Intervals")
axes[1].set_xlabel("Mean Elo Rating")

plt.tight_layout()
plt.show()

"""

We are choosing to fail to reject  𝐻0  (the null hypothesis of equal departmental performance) and authorize a unified, shared enterprise AI model routing layer across Software Engineering and Healthcare Operations—rather than paying for redundant, siloed model procurement pipelines—because:

Cross-Departmental Performance Parity: Software Engineering (coding,  𝑛=422 ) achieves a mean Elo rating of 1324.51 while Healthcare Operations (industry_medicine_and_healthcare,  𝑛=396 ) achieves 1319.45, leaving a negligible raw gap of just 5.06 Elo points across active evaluation categories.
ANOVA Statistical Non-Significance: From the One-Way ANOVA table, between-department variance ( 𝑆𝑆category=5,223.88,𝑑𝑓=1 ) is minuscule compared to within-group error variance ( 𝑆𝑆Residual=2.03×107,𝑑𝑓=816 ), yielding  𝐹0=0.2105  ( 𝑝=0.6465 )—far above the  𝛼=0.05  threshold—proving that observed differences are purely random evaluation noise rather than structural domain degradation.
Tukey HSD & Confidence Interval Overlap: Post-hoc multiple comparison testing confirms a non-significant mean difference of -5.0567 Elo points ( 𝑝adj=0.6465 , reject = False), with the 95% simultaneous confidence interval [-26.69, +16.58] Elo spanning squarely across zero.
Homogeneity of Variance & Operational Stability: Levene's test ( 𝑊=1.0283,𝑝=0.3109 ) confirms equal error variance across both business units (SD = 162.29 for coding vs. 152.33 for healthcare), ensuring that a single enterprise SLA and reliability threshold governs both departments consistently.
Boxplot & Simultaneous Interval Plot Analysis: Similarly, the departmental boxplot shows virtually identical medians, interquartile ranges (~1220 to ~1450 Elo), and red group-mean markers, while the Tukey HSD interval plot visually confirms heavy horizontal overlap between both confidence bands, justifying a consolidated platform architecture (with domain-specific compliance wrappers handled at the application layer).

"""

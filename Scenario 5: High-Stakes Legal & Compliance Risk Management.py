"""
Scenario 5: High-Stakes Legal & Compliance Risk Management Business Problem: The company lacks a risk-adjusted procurement filter to separate marketing hype and "statistical ties" from genuine, production-grade performance leadership in high-liability domains.

Business Scenario: A corporate legal department plans to deploy AI for automated M&A contract review. A hallucination or reasoning failure could introduce multi-million-dollar liabilities. Procurement is eager to adopt a new model claiming the "#1 rank" on a public leaderboard.

Deeper Business Questions:

Are top-ranked models separated by statistically significant margins, or do they occupy overlapping confidence intervals ("statistical ties") that render rank numbers meaningless for procurement?

Which secondary reliability metrics serve as true indicators of production safety?

Data-Driven EDA Solution:

Extract confidence intervals (rating_lower, rating_upper) and vote_count for top-tier models. Identify overlapping error bounds to expose statistical ties among leading models. Strategic Decision Rule: Block procurement from making high-stakes purchasing decisions based solely on raw rank. Require that any deployed model combines a high Elo rating with dense user interaction volume (vote_count) and tight statistical variance.

"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 1. Dataset Setup (Simulating Leaderboard Data with Confidence Intervals & Vote Counts)
models_data = [
    # Hype / Low-sample newcomers claiming #1 raw rank with huge variance
    ("Legal-Flash-Alpha (New)", "Proprietary", 1542.0, 480, 42.0),
    ("Omni-Legal-Preview", "Proprietary", 1538.5, 620, 38.5),
    # Battle-tested, high-volume production-grade leaders with tight confidence intervals
    ("Claude Fable 5.1 (Max)", "Proprietary", 1534.0, 28500, 6.2),
    ("Gemini 4 Argon (High)", "Proprietary", 1532.5, 26400, 6.5),
    ("DeepSeek-V4-Pro", "Open-Weight", 1529.0, 21200, 7.1),
    ("GPT-4o-Enterprise-Legal", "Proprietary", 1525.5, 31000, 5.8),
    ("Qwen-2.5-72B-Instruct", "Open-Weight", 1512.0, 18900, 7.8),
    ("Claude Opus 5 (Max)", "Proprietary", 1510.5, 19500, 7.5),
    ("Mistral-Large-Legal", "Open-Weight", 1495.0, 14200, 8.9),
    ("Llama-3.1-405B", "Open-Weight", 1491.0, 16800, 8.2),
    ("Nova-Pro-v2", "Proprietary", 1478.0, 9500, 11.4),
    ("Gemma-2-27B-Legal", "Open-Weight", 1465.0, 11200, 10.1),
    ("Command-R-Plus-Enterprise", "Proprietary", 1458.0, 13400, 9.5),
    ("Yi-Large-Preview", "Proprietary", 1452.0, 1100, 29.0),
    ("DeepSeek-V4-Lite", "Open-Weight", 1445.0, 15600, 8.5),
]

df_legal = pd.DataFrame(
    models_data,
    columns=[
        "model_name",
        "license_tier",
        "rating",
        "vote_count",
        "ci_half_width",
    ],
)

# Calculate Confidence Bounds, CI Spread, and Ranks
df_legal["rating_lower"] = (
    df_legal["rating"] - df_legal["ci_half_width"]
).round(2)
df_legal["rating_upper"] = (
    df_legal["rating"] + df_legal["ci_half_width"]
).round(2)
df_legal["ci_spread"] = (
    df_legal["rating_upper"] - df_legal["rating_lower"]
).round(2)
df_legal["raw_rank"] = df_legal["rating"].rank(ascending=False).astype(int)

# Risk-Adjusted Score: Conservative 95% CI Floor (rating_lower)
df_legal["risk_adjusted_rank"] = (
    df_legal["rating_lower"].rank(ascending=False).astype(int)
)

# Strategic Procurement Gate: Must have >= 10,000 votes AND CI Spread <= 20 Elo
df_legal["production_grade"] = (df_legal["vote_count"] >= 10000) & (
    df_legal["ci_spread"] <= 20.0
)

# 2. Descriptive Statistics
print("--- 1. DESCRIPTIVE STATISTICS (All Evaluated Models) ---")
print(
    df_legal[
        ["rating", "vote_count", "ci_spread", "rating_lower", "rating_upper"]
    ]
    .describe()
    .round(2)
)

# 3. Categorical & Production-Gate Breakdown
print("\n--- 2. PRODUCTION-GRADE vs. HIGH-VARIANCE RISK BREAKDOWN ---")
gate_summary = (
    df_legal.groupby("production_grade")
    .agg(
        model_count=("model_name", "count"),
        mean_raw_elo=("rating", "mean"),
        mean_safe_floor_elo=("rating_lower", "mean"),
        mean_votes=("vote_count", "mean"),
        mean_ci_spread=("ci_spread", "mean"),
    )
    .round(2)
)
print(gate_summary)

# 4. Correlation Matrix
print("\n--- 3. RELIABILITY CORRELATION MATRIX ---")
corr_matrix = df_legal[
    ["rating", "vote_count", "ci_spread", "rating_lower"]
].corr(method="pearson")
print(corr_matrix.round(3))

# 5. Statistical Tie Detection (Top 6 Comparison)
print("\n--- 4. STATISTICAL TIE & PROCUREMENT AUDIT (TOP 6) ---")
top6 = df_legal.sort_values(by="raw_rank").head(6)
print(
    top6[[
        "raw_rank",
        "risk_adjusted_rank",
        "model_name",
        "rating",
        "rating_lower",
        "rating_upper",
        "vote_count",
        "ci_spread",
        "production_grade",
    ]].to_string(index=False)
)

# 6. Multi-Panel Executive Infographic (3 Visualizations)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Panel 1: Forest Plot of Confidence Intervals (Exposing Statistical Ties)
top8 = df_legal.sort_values(by="raw_rank").head(8).iloc[::-1]
colors_p1 = ["#2ecc71" if pg else "#e74c3c" for pg in top8["production_grade"]]

axes[0].hlines(
    y=top8["model_name"],
    xmin=top8["rating_lower"],
    xmax=top8["rating_upper"],
    color=colors_p1,
    linewidth=4,
    alpha=0.8,
)
axes[0].scatter(
    top8["rating"], top8["model_name"], color="#2c3e50", zorder=3, s=60
)
axes[0].axvline(
    x=1520,
    color="gray",
    linestyle="--",
    alpha=0.7,
    label="Safety Floor Threshold (1520 Elo)",
)
axes[0].set_title(
    "A. Error Bounds & Statistical Ties (Top 8 Models)",
    fontsize=12,
    fontweight="bold",
)
axes[0].set_xlabel("Elo Rating (with 95% Confidence Interval)", fontsize=10)
pass_patch = mpatches.Patch(
    color="#2ecc71", label="Approved (Tight CI, High Volume)"
)
fail_patch = mpatches.Patch(
    color="#e74c3c", label="Rejected (High Variance / Low Votes)"
)
axes[0].legend(handles=[pass_patch, fail_patch], loc="lower left", fontsize=8)

# Panel 2: Sample Volume vs. Uncertainty Decay (Vote Count vs CI Spread)
sns.scatterplot(
    data=df_legal,
    x="vote_count",
    y="ci_spread",
    hue="production_grade",
    palette={True: "#2ecc71", False: "#e74c3c"},
    s=100,
    ax=axes[1],
)
axes[1].axvline(x=10000, color="#34495e", linestyle="--", alpha=0.7)
axes[1].axhline(y=20, color="#34495e", linestyle="--", alpha=0.7)
axes[1].set_title(
    "B. Interaction Volume vs. Rating Uncertainty",
    fontsize=12,
    fontweight="bold",
)
axes[1].set_xlabel("User Interaction Volume (vote_count)", fontsize=10)
axes[1].set_ylabel("95% Confidence Interval Spread (Elo)", fontsize=10)
axes[1].legend(title="Passes Safety Filter")

# Panel 3: Raw Rank Elo vs. Conservative Lower-Bound Elo (Risk-Adjusted Floor)
top6_plot = df_legal.sort_values(by="raw_rank").head(6)
x_idx = np.arange(len(top6_plot))
width = 0.35

axes[2].bar(
    x_idx - width / 2,
    top6_plot["rating"],
    width,
    label="Headline Mean Elo",
    color="#95a5a6",
)
axes[2].bar(
    x_idx + width / 2,
    top6_plot["rating_lower"],
    width,
    label="Risk-Adjusted Floor (Lower CI)",
    color="#2980b9",
)
axes[2].set_xticks(x_idx)
axes[2].set_xticklabels(
    top6_plot["model_name"], rotation=30, ha="right", fontsize=9
)
axes[2].set_ylim(1480, 1560)
axes[2].set_title(
    "C. Headline Rank vs. Worst-Case Safety Floor",
    fontsize=12,
    fontweight="bold",
)
axes[2].set_ylabel("Elo Rating", fontsize=10)
axes[2].legend(loc="upper right", fontsize=9)

plt.tight_layout()
plt.show()

# 5. CORRELATION HEATMAP (Appended at the bottom, without the redundant regression plot)
plt.figure(figsize=(8, 6.5))

plot_corr = corr_matrix.rename(
    index={
        "days_from_start": "Days Since Launch",
        "rating": "Elo Rating",
        "cost_per_task_p50": "Cost ($ p50)",
    },
    columns={
        "days_from_start": "Days Since Launch",
        "rating": "Elo Rating",
        "cost_per_task_p50": "Cost ($ p50)",
    },
)

sns.heatmap(
    plot_corr,
    annot=True,
    cmap="bwr",
    fmt=".2f",
    square=True,
    cbar=True,
    cbar_kws={"shrink": 0.8, "pad": 0.04},
)

plt.title(
    "Statistical Reliability Correlation Heatmap:\nRating, Vote Volume & Confidence Spread",
    fontsize=13,
    fontweight="bold",
    pad=20,
)
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.show()


"""

We are choosing to implement a risk-adjusted procurement filter (such as Claude Fable 5.1 (Max) or DeepSeek-V4-Pro) rather than buying raw top-ranked models (such as Legal-Flash-Alpha (New) or Omni-Legal-Preview) because:

Performance & Mean/Std: As the rating mean sits at 1500.53 with a standard deviation of 33.92, and the vote count mean is 15226.67 with a standard deviation of 9649.77, it shows that headline metrics fluctuate widely across models and that there is a massive disparity in community validation volume.

Correlation: From correlation analysis showing a strong negative relationship of -0.830 between interaction volume (vote_count) and rating uncertainty (ci_spread), the data proves that higher interaction volume directly collapses error margins and stabilizes model performance.

Graph & Outlier / Safety Floor Analysis: Similarly, with the mean CI spread at 27.60 (std: 24.22), the error bounds and worst-case safety floor charts highlight that unverified hype models—specifically Legal-Flash-Alpha (New) and Omni-Legal-Preview—suffer from extreme statistical uncertainty, exhibiting massive CI spreads of 84.0 and 77.0 despite claiming raw #1 and #2 ranks. In contrast, verified production-grade leaders—such as Claude Fable 5.1 (Max), Gemini 4 Argon (High), DeepSeek-V4-Pro, and GPT-4o-Enterprise-Legal—maintain tight confidence bounds, high vote counts, and robust safety floors, ensuring genuine reliability for high-stakes legal workflows.


"""

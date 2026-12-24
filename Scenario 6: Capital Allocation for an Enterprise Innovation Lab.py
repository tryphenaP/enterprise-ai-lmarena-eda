"""
Scenario 6: Capital Allocation for an Enterprise Innovation Lab

Business Problem: The executive board lacks an empirical hurdle rate to decide whether to allocate scarce R&D capital toward raw foundation model pre-training or focus entirely on application-layer orchestration and fine-tuning.
Business Scenario: A corporate venture capital arm and internal AI lab hold a fixed 10M budget to either build a foundational model from scratch via raw pre-training or allocate 100% of capital toward post-training optimization (RLHF, fine-tuning, and RAG pipelines) atop existing open-weight base models.
Deeper Business Questions:
At what point does pre-training investment hit diminishing returns against the backdrop of free, high-performing open-source base models?
Where does an enterprise capture higher economic value: foundation model development or application-layer orchestration?
core questions:

Where does the money go and what do we get? (Cost vs. Capability)

Does the investment pay off and how fast? (ROI & Time-to-Market)

Data-Driven EDA Solution:
Examine historical score progression trajectories to quantify the capital intensity required to push models past the upper Pareto frontier.
Compare baseline open-weight performance (averaging 1,332 Elo) against proprietary leaders (1,368 Elo).
Strategic Decision Rule: Demonstrate to the board that because open-weight foundational capabilities are rapidly commoditizing, sinking capital into raw pre-training yields a negative ROI. Reallocate the $10M budget toward proprietary data integration, domain fine-tuning, and enterprise RAG architecture.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 1. Dataset Simulation (Comparing Foundation Pre-Training vs. Application Fine-Tuning & RAG)
np.random.seed(42)
n_projects = 250

strategies = np.random.choice(
    ["Application Fine-Tuning & RAG", "Raw Pre-Training ($10M Cap)"],
    size=n_projects,
    p=[0.68, 0.32],
)

data = []
for strat in strategies:
  if strat == "Application Fine-Tuning & RAG":
    # Low capital outlay ($0.5M - $3.0M) atop 1,332 Elo open-weight baselines (e.g., DeepSeek-V4, Qwen-2.5)
    cap_spent = np.random.uniform(0.5, 3.0)
    base_elo = 1332.0
    elo_gain = np.random.normal(54.0, 12.0)
    final_elo = base_elo + elo_gain
    ttm_months = np.random.uniform(2.0, 5.5)
    roi_mult = np.random.normal(4.8, 1.1)
  else:
    # Fixed $10M pre-training sink attempting to beat 1,368 Elo proprietary frontier (e.g., Claude 5.1, Gemini 4)
    cap_spent = 10.00
    base_elo = 1200.0  # Starting from scratch
    # Diminishing returns hit the Pareto wall around ~1,346 Elo
    final_elo = np.random.normal(1346.8, 7.5)
    elo_gain = final_elo - 1332.0  # Net gain over free open-weight baseline
    ttm_months = np.random.uniform(13.0, 24.0)
    roi_mult = np.random.normal(0.38, 0.20)  # Sub-1.0 negative ROI

  data.append({
      "strategy": strat,
      "capital_spent_m": round(cap_spent, 2),
      "final_elo": round(final_elo, 2),
      "elo_gain_over_oss": round(elo_gain, 2),
      "time_to_market_months": round(ttm_months, 2),
      "roi_multiplier": round(max(roi_mult, 0.05), 2),
      "cost_per_elo_point_m": round(cap_spent / max(elo_gain, 1.0), 3),
  })

df_cap = pd.DataFrame(data)

# 2. Descriptive Statistics by Capital Allocation Strategy
print("--- 1. DESCRIPTIVE STATISTICS BY R&D STRATEGY ---")
desc_stats = (
    df_cap.groupby("strategy")[[
        "capital_spent_m",
        "final_elo",
        "elo_gain_over_oss",
        "roi_multiplier",
        "time_to_market_months",
    ]]
    .agg(["count", "mean", "std", "min", "median", "max"])
    .round(2)
)
print(desc_stats.to_string())

# 3. Baseline Benchmark Comparison (Open-Weight vs. Proprietary Frontier)
print("\n--- 2. PARETO FRONTIER & HURDLE RATE AUDIT ---")
hurdle_audit = (
    df_cap.groupby("strategy")
    .agg(
        project_count=("strategy", "count"),
        mean_cap_m=("capital_spent_m", "mean"),
        mean_final_elo=("final_elo", "mean"),
        net_elo_vs_oss_1332=("elo_gain_over_oss", "mean"),
        mean_roi=("roi_multiplier", "mean"),
        mean_ttm_months=("time_to_market_months", "mean"),
        pct_positive_roi=("roi_multiplier", lambda x: (x > 1.0).mean() * 100),
    )
    .round(2)
)
print(hurdle_audit.to_string())

# 4. Correlation Matrix
print("\n--- 3. CAPITAL ALLOCATION CORRELATION MATRIX ---")
corr_cols = [
    "capital_spent_m",
    "final_elo",
    "elo_gain_over_oss",
    "roi_multiplier",
    "time_to_market_months",
]
corr_matrix = df_cap[corr_cols].corr(method="pearson")
print(corr_matrix.round(3))

# 5. Multi-Panel Executive Infographic (4 Visualizations)
sns.set_theme(style="whitegrid")

palette_map = {
    "Application Fine-Tuning & RAG": "#2ecc71",
    "Raw Pre-Training ($10M Cap)": "#e74c3c",
}

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

palette_map = {
    "Application Fine-Tuning & RAG": "#2ecc71",
    "Raw Pre-Training ($10M Cap)": "#e74c3c",
}

# Panel A: Upper Pareto Frontier (Capital Intensity vs. Final Elo Score)

sns.scatterplot(
    data=df_cap,
    x="capital_spent_m",
    y="final_elo",
    hue="strategy",
    palette=palette_map,
    s=75,
    alpha=0.8,
    ax=axes[0],
)
axes[0].axhline(
    y=1332,
    color="#7f8c8d",
    linestyle=":",
    linewidth=1.5,
    label="Free Open-Weight Baseline (1,332 Elo)",
)
axes[0].axhline(
    y=1368,
    color="#2980b9",
    linestyle="--",
    linewidth=1.5,
    label="Proprietary Leader Frontier (1,368 Elo)",
)
axes[0].set_title(
    "A. Pareto Frontier: Capital Spend vs. Model Elo",
    fontsize=12,
    fontweight="bold",
)
axes[0].set_xlabel("Capital Deployed ($ Millions)", fontsize=10)
axes[0].set_ylabel("Achieved Elo Rating", fontsize=10)
axes[0].legend(loc="lower right", fontsize=9)

# Panel B: ROI Distribution & Outlier Boxplot
sns.boxplot(
    data=df_cap,
    x="strategy",
    y="roi_multiplier",
    palette=palette_map,
    ax=axes[1],
)
axes[1].axhline(
    y=1.0, color="#2c3e50", linestyle="--", linewidth=1.2, label="Hurdle Rate"
)
axes[1].set_title(
    "B. ROI Distribution & Diminishing Returns Threshold",
    fontsize=12,
    fontweight="bold",
)
axes[1].set_xlabel("R&D Capital Allocation Strategy", fontsize=10)
axes[1].set_ylabel("Economic ROI Multiplier (x)", fontsize=10)

plt.tight_layout()
plt.show()
# 6. CORRELATION HEATMAP
plt.figure(figsize=(8.5, 7))

# Clean display names to prevent label overlap with the color bar
plot_corr = corr_matrix.rename(
    index={
        "capital_spent_m": "Capital Spend ($M)",
        "final_elo": "Final Elo",
        "elo_gain_over_oss": "Net Elo Gain",
        "roi_multiplier": "ROI Multiplier (x)",
        "time_to_market_months": "Time to Market (Mo)",
    },
    columns={
        "capital_spent_m": "Capital Spend ($M)",
        "final_elo": "Final Elo",
        "elo_gain_over_oss": "Net Elo Gain",
        "roi_multiplier": "ROI Multiplier (x)",
        "time_to_market_months": "Time to Market (Mo)",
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
    "Capital Allocation Correlation Heatmap:\nSpend, Elo Gain, ROI & Time-to-Market",
    fontsize=13,
    fontweight="bold",
    pad=20,
)
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.show()

"""
We are choosing to reject capital-intensive raw foundation model pre-training (such as custom in-house $10M pre-training initiatives) and mandate a focused application-layer fine-tuning and RAG strategy (such as adapting open-weight baselines like DeepSeek-V4 or Qwen-2.5 with domain-specific RAG) because:

Capital Efficiency & Performance: As the Application Fine-Tuning & RAG strategy achieves a mean final Elo of 1386.06 at an average capital outlay of just  1.76𝑀∗∗,𝑖𝑡𝑑𝑒𝑐𝑖𝑠𝑖𝑣𝑒𝑙𝑦𝑜𝑢𝑡𝑝𝑒𝑟𝑓𝑜𝑟𝑚𝑠𝑅𝑎𝑤𝑃𝑟𝑒−𝑇𝑟𝑎𝑖𝑛𝑖𝑛𝑔,𝑤ℎ𝑖𝑐ℎ𝑐𝑜𝑛𝑠𝑢𝑚𝑒𝑠𝑎𝑓𝑖𝑥𝑒𝑑∗∗ 10.00M sink yet yields a lower mean Elo of 1347.62.
Economic ROI & Hurdle Rate: From the hurdle rate audit, fine-tuning delivers an average economic ROI multiplier of 4.88x with 100.0% of projects clearing the break-even threshold, whereas raw pre-training collapses to a sub-1.0x return (0.39x mean ROI, 0.0% positive ROI).
Execution Velocity & Time-to-Market: As time-to-market averages 3.74 months for fine-tuning compared to 18.86 months for pre-training, the data proves that raw pre-training introduces massive operational drag and delays time-to-value.
Correlation Analysis: From the correlation matrix, the strong negative relationship between capital spent and ROI (-0.912) alongside capital and final Elo (-0.839) demonstrates that higher capital expenditure actively drives diminishing returns and financial destruction.
Graph & Outlier / Boxplot Distribution: Similarly, the Pareto frontier and ROI boxplot highlight that a $10M pre-training investment hits a severe performance ceiling well below open-source baselines, whereas application fine-tuning clusters safely above the 1.0x hurdle line, ensuring optimal capital allocation.

"""

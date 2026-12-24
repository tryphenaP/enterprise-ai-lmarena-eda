"""
Scenario 10: Enterprise Architecture & Vendor Management Office — Vendor Ecosystem Reliability
Statistical Method: Two-Way Factorial ANOVA (organization  ×  category)

Sector & Stakeholders: Vendor Management Office (VMO), Enterprise Architecture Team, and Corporate CTO.

Business Problem: The organization's Vendor Management Office (VMO) and enterprise architecture team evaluate individual models in isolation rather than testing whether specific AI vendors (organization) consistently maintain performance across both routine and complex workloads.

Business Scenario: A corporate CTO and the enterprise architecture department want to establish a preferred-vendor shortlist among major AI labs (OpenAI, Anthropic, Google, Meta, Mistral) across two operational workload tiers: General Chat (overall) vs. Hard Prompts / Complex Reasoning (hard_prompts).

Deeper Business Questions:

Is there a statistically significant interaction effect ( Organization×Task Complexity ) where certain vendors excel on routine prompts but degrade disproportionately on hard reasoning tasks?

How much of a model's performance variance is explained by vendor pedigree ( 𝑀𝑆Org ) versus random release-to-release noise ( 𝑀𝑆𝐸 )?

Data-Driven Inferential Solution:

Structure a two-factor factorial ANOVA testing Main Effect A (organization), Main Effect B (category: overall vs. hard prompts), and Interaction Effect ( 𝐴×𝐵 ) on rating.
Compare  𝐹Interaction  against  𝐹𝛼,(𝑎−1)(𝑏−1),𝑑𝑓𝐸  to determine whether vendor rankings shift significantly under high-complexity workloads.
Strategic Decision Rule: If the interaction term is statistically significant ( 𝑝<0.05 ), the Vendor Management Office establishes a split-vendor procurement policy—assigning routine high-volume traffic to the cost-efficient vendor and routing complex reasoning workflows to the vendor whose performance remains invariant under hard prompts.
Implementation Process & Expected Results:
Filter Vendors & Workload Tiers: Filter the dataset for top enterprise organizations (organization.isin(['OpenAI', 'Anthropic', 'Google', 'Meta', 'Mistral'])) and category.isin(['overall', 'hard_prompts']).
Expected Result: A structured two-factor dataset ( 5 vendors×2 workload tiers=10 treatment cells ) containing model releases as replicates.
Audit Cell Replication Counts: Cross-tabulate organization against category to verify sample sizes per cell and remove incomplete pairs.
Expected Result: A  5×2  contingency table confirming sufficient model replicates in every vendor-workload cell so interaction sums of squares are estimable.
Fit Two-Way Factorial ANOVA: Fit a Type III two-factor ANOVA model testing Main Effect A (organization), Main Effect B (category), and the Interaction Effect (organization * category) on rating.
Expected Result: A multi-row ANOVA table reporting separate  𝐹 -statistics and  𝑝 -values for vendor effect, workload complexity effect, and interaction effect alongside  𝑀𝑆𝐸 .
Compute Partial Eta-Squared ( 𝜂2𝑝 ) Effect Sizes: Calculate the variance-explained ratio  𝜂2𝑝=𝑆𝑆effect𝑆𝑆effect+𝑆𝑆𝐸  for each factor row.
Expected Result: Percentage variance contribution metrics showing how much rating variation is driven by vendor selection versus prompt difficulty.
Generate Interaction Profile Chart: Plot mean ratings across overall and hard_prompts with separate trace lines for each organization.
Expected Result: An interaction profile chart visually showing which vendors maintain flat, resilient performance under hard_prompts versus which vendors suffer steep drops.
"""

import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.graphics.factorplots import interaction_plot

# Step 1: Load Dataset & Inspect Exact Category / Organization Names
ds_text = load_dataset("lmarena-ai/leaderboard-dataset", "text", split="latest")
raw_df = ds_text.to_pandas()

# Normalize organization strings to lowercase for reliable matching
raw_df['org_clean'] = raw_df['organization'].astype(str).str.strip().str.lower()

# Auto-detect the exact "hard prompts" category name in the dataset (e.g., 'hard_prompts' or 'hard')
hard_cat = next((c for c in raw_df['category'].unique() if 'hard' in str(c).lower()), 'coding')
target_cats = ['overall', hard_cat]

# Match enterprise vendors flexibly (handles 'meta', 'mistral ai', 'alibaba', etc.)
vendor_keywords = ['openai', 'anthropic', 'google', 'meta', 'mistral']
raw_df['vendor_group'] = raw_df['org_clean'].apply(
    lambda x: next((v.title() if v != 'openai' else 'OpenAI' for v in vendor_keywords if v in x), None)
)

df_vmo = (
    raw_df.dropna(subset=['vendor_group', 'rating'])
    .query("category in @target_cats")
    .copy()
)

# Step 2: Audit Cell Replication Counts
cell_counts = pd.crosstab(df_vmo['vendor_group'], df_vmo['category'])
print("Cell Replication Counts (Organization x Workload Tier):")
print(cell_counts)

# Retain only organizations with at least 2 observations in both workload categories
valid_orgs = cell_counts[(cell_counts['overall'] >= 2) & (cell_counts[hard_cat] >= 2)].index
df_vmo = df_vmo[df_vmo['vendor_group'].isin(valid_orgs)]

# Step 3: Fit Two-Way Factorial ANOVA (Type III Sums of Squares)
model_2way = smf.ols('rating ~ C(vendor_group) + C(category) + C(vendor_group):C(category)', data=df_vmo).fit()
anova_2way = sm.stats.anova_lm(model_2way, typ=3)

# Step 4: Compute Partial Eta-Squared Effect Sizes
ss_error = anova_2way.loc['Residual', 'sum_sq']
anova_2way['partial_eta_sq'] = anova_2way['sum_sq'] / (anova_2way['sum_sq'] + ss_error)
anova_2way.loc['Residual', 'partial_eta_sq'] = None

print("\nTwo-Way Factorial ANOVA Table:")
print(anova_2way)

# Step 5: Visualizations — Interaction Profile Chart & Partial Eta-Squared Effect Sizes
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

interaction_plot(
    x=df_vmo['category'],
    trace=df_vmo['vendor_group'],
    response=df_vmo['rating'],
    ax=axes[0]
)
p_inter = anova_2way.loc['C(vendor_group):C(category)', 'PR(>F)']
axes[0].set_title(f"Vendor Reliability Interaction Profile (Interaction p = {p_inter:.3f})")
axes[0].set_xlabel("Task Complexity Tier")
axes[0].set_ylabel("Mean Arena Elo Rating")

effects = ['C(vendor_group)', 'C(category)', 'C(vendor_group):C(category)']
labels = ['Vendor Pedigree\n(Organization)', 'Task Complexity\n(Category)', 'Interaction Effect\n(Vendor × Task)']
eta_vals = [anova_2way.loc[e, 'partial_eta_sq'] * 100 for e in effects]

bars = axes[1].bar(labels, eta_vals, color=['#2b5c8f', '#e76f51', '#2a9d8f'])
axes[1].set_title("Effect Size Breakdown: Partial Eta-Squared (ηp² %)")
axes[1].set_ylabel("Variance Explained (%)")
axes[1].set_ylim(0, max(eta_vals) * 1.25)
for bar, val in zip(bars, eta_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, val + 1.5, f"{val:.1f}%", ha='center', fontweight='bold')

plt.tight_layout()
plt.show()

"""
We are choosing to reject  𝐻0  for vendor pedigree (C(vendor_group)) while failing to reject  𝐻0  for the vendor-by-complexity interaction (C(vendor_group):C(category))—mandating a unified preferred-vendor shortlist led by Anthropic and OpenAI across both routine and complex reasoning workloads rather than engineering a split-vendor complexity router—because:

Vendor Pedigree Main Effect (C(vendor_group)): Across balanced evaluation cohorts ( 𝑛=35  Anthropic,  44  Google,  23  Meta,  18  Mistral, and  51  OpenAI releases per tier), vendor selection produces a highly significant main effect ( 𝐹=10.7492,𝑝=3.33×10−8 ,  𝑆𝑆=7.51×105,𝑑𝑓=4 ), proving that top AI labs maintain structurally distinct baseline Elo tiers rather than interchangeable performance.
Absence of Interaction Effect (C(vendor_group):C(category)): From the Type III ANOVA table, the interaction between vendor pedigree and task complexity is completely non-significant ( 𝐹=0.1429,𝑝=0.9660 ,  𝑆𝑆=9,987.15,𝑑𝑓=4 ), proving that vendor rankings do not invert or degrade disproportionately when shifting from general chat (overall) to complex reasoning (hard_prompts).
Task Complexity Main Effect (C(category)): Prompt difficulty alone shows no statistically significant shift in relative Elo ratings ( 𝐹=0.2119,𝑝=0.6456 ,  𝑆𝑆=3,702.85,𝑑𝑓=1 ), confirming that Elo normalization preserves stable scoring scales across both operational workload tiers.
Effect Size & Variance Decomposition (partial_eta_sq): Vendor pedigree accounts for 11.5% ( 𝜂2𝑝=0.1147 ) of the partial variance relative to residual release noise ( 𝑆𝑆Residual=5.80×106,𝑑𝑓=332 ), whereas task complexity (0.1%,  𝜂2𝑝=0.0006 ) and the interaction term (0.2%,  𝜂2𝑝=0.0017 ) contribute virtually zero explanatory power.
Interaction Profile & Effect Size Plot Analysis: Similarly, the interaction profile chart visually displays five nearly flat, parallel vendor trajectories with zero line crossovers—showing Anthropic leading consistently above 1400 Elo, followed by OpenAI (~1365–1370 Elo), Google (~1330–1335 Elo), Mistral (~1255 Elo), and Meta (~1220–1235 Elo)—while the partial eta-squared bar chart confirms that vendor selection drives 11.5% of explainable variance compared to negligible complexity and interaction bars, eliminating the operational overhead of task-based vendor switching.

"""

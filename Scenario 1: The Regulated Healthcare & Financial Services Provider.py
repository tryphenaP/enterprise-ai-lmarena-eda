"""

### Scenario 1: The Regulated Healthcare & Financial Services Provider

* **Business Problem:** The enterprise lacks an objective, data-driven framework to evaluate whether deploying on-premise open-source models compromises core operational accuracy compared to relying on commercial API endpoints under strict regulatory mandates.
* **Business Scenario:** A regional health insurance network needs to deploy an internal generative AI assistant for clinical summarization and document processing. Regulatory frameworks (HIPAA/GDPR) strictly prohibit routing sensitive patient data through third-party commercial API endpoints (OpenAI, Anthropic). The CISO demands on-premise open-source deployment, but executives fear a catastrophic drop in clinical accuracy.

* **Data-Driven EDA Solution:**
1. Filter the historical dataset for domain-specific subcategories (`industry_medicine_and_healthcare`).
2. Isolate model groups by `license_tier` to measure the performance spread.
3. **Strategic Decision Rule:** With a baseline market gap of only ~36.31 Elo points between open and proprietary tiers overall (Proprietary mean: 1368.45 Elo, Open mean: 1332.14 Elo), if the medical domain gap proves similarly narrow, the enterprise can mandate secure, air-gapped open-source models with negligible clinical accuracy loss.



### What it looks like in different industries:

* **Healthcare:** Following **HIPAA** laws, which legally forbid hospitals and insurance companies from leaking patient medical records or sending private health data to unauthorized third-party servers.
* **Finance:** Following **GDPR, SEC, or banking regulations** that require strict data privacy, anti-money laundering controls, and secure handling of customer financial transactions.
* **Government & Legal:** Complying with strict security clearances and data sovereignty laws that mandate all government documents and citizen data must stay stored securely inside national borders or on government-owned servers.

### Putting it all together with your business problem:

When a company operates **under strict regulatory mandates**, they cannot simply use any convenient AI tool on the internet. They face heavy legal penalties, massive fines, or lawsuits if sensitive data leaks. That is why they must carefully evaluate whether using secure, in-house open-source AI models meets their legal obligations without hurting their daily operational accuracy.
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import pprint
# 1. Inspect available regulated categories in df_cleaned
regulated_cats = [
    c
    for c in df_cleaned['category'].unique()
    if 'industry' in str(c) or 'expert' in str(c)
]

print('Available Industry/Regulated Categories:')
pprint.pprint(list(regulated_cats), width=80, compact=True)

# Set target domain (Change to 'industry_legal_and_government' or 'overall' if desired)
target_category = (
    'industry_medicine_and_healthcare'
    if 'industry_medicine_and_healthcare' in df_cleaned['category'].unique()
    else 'overall'
)
print(f'\nAnalyzing Domain: {target_category}')

# 2. Filter for target domain & latest snapshot
df_domain = df_cleaned[df_cleaned['category'] == target_category].copy()
latest_date = df_domain['leaderboard_publish_date'].max()
df_latest = df_domain[
    df_domain['leaderboard_publish_date'] == latest_date
].copy()


# 3. Standardize licenses into Private Self-Hosted vs. Paid Commercial APIs
def categorize_deployment(lic):
  if not isinstance(lic, str) or not lic.strip():
    return 'Unknown'
  lic_lower = lic.lower()
  if 'proprietary' in lic_lower:
    return 'Paid External API (Proprietary)'
  elif any(
      k in lic_lower
      for k in [
          'apache',
          'mit',
          'cc-by',
          'open',
          'gemma',
          'llama',
          'qwen',
          'mistral',
      ]
  ):
    return 'Private / Self-Hosted (Open-Weight)'
  return 'Other Open-Weight'


df_latest['deployment_type'] = df_latest['license'].apply(categorize_deployment)

# 4. Calculate the "Privacy Tax" (Elo Gap)
summary = (
    df_latest.groupby('deployment_type')['rating']
    .agg(['count', 'mean', 'max'])
    .round(2)
)
print(f'\n--- {target_category.upper()} Performance Summary ---')
print(summary)

# Calculate the exact Elo gap between top proprietary and top self-hosted models
try:
  top_prop = summary.loc['Paid External API (Proprietary)', 'max']
  top_open = summary.loc['Private / Self-Hosted (Open-Weight)', 'max']
  privacy_tax = round(top_prop - top_open, 2)
  print(f'\nTop-Tier Privacy Tax (Elo Gap): {privacy_tax} points')
except KeyError:
  print(
      '\nNote: One of the deployment tiers is missing in this specific'
      ' category snapshot.'
  )

# 5. Check Statistical Ties (Confidence Intervals of Top 3 Models per Tier)
print('\n--- Top 3 Models per Deployment Strategy (With Confidence Bounds) ---')
top_models = (
    df_latest.sort_values('rating', ascending=False)
    .groupby('deployment_type')
    .head(3)
)
print(
    top_models[[
        'deployment_type',
        'model_name',
        'organization',
        'rating_lower',
        'rating',
        'rating_upper',
        'vote_count',
    ]].to_string(index=False)
)

# 6. Visualize Performance Spread & Statistical Confidence
plt.figure(figsize=(11, 5))
sns.boxplot(
    data=df_latest,
    x='deployment_type',
    y='rating',
    hue='deployment_type',
    palette=['#2b5c8f', '#d95f02','#2ca02c'],
    legend=False,
)
sns.stripplot(
    data=df_latest,
    x='deployment_type',
    y='rating',
    color='black',
    alpha=0.5,
    jitter=True,
)

plt.title(
    f'AI Accuracy Comparison ({target_category}): Self-Hosted vs. Commercial'
    ' APIs',
    fontsize=13,
    fontweight='bold',
)
plt.xlabel('Deployment Strategy', fontsize=11)
plt.ylabel('Elo Rating', fontsize=11)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


"""

Deploying an open-weight model for healthcare tasks incurs a negligible privacy tax of 36.43 Elo points, suggesting the enterprise can mandate on-premise deployment without a catastrophic loss in clinical accuracy.

Based on the terminal output and the provided boxplot, here is the business and operational inference regarding the CISO's demand for on-premise deployment:

* **The Quantitative Privacy Tax:** The data reveals a highly compressed capability gap between deployment tiers in the medical domain. The absolute best proprietary model (**Claude Fable 5.1 (Max)**) scores 1528.57, while the top open-weight alternative (**MiMo-V2.6-Pro**) scores 1492.14, resulting in a minor "privacy tax" of just 36.43 Elo points.
* **Statistical Overlap:** The boxplot visually confirms that this 36-point gap is not operationally significant. The interquartile range (the colored boxes) and the upper whiskers of the Private/Self-Hosted tier heavily overlap with the top quartile of the Paid External APIs. This means a premium self-hosted model (such as **MiMo-V2.6-Pro**, **DeepSeek-V4.1-Flash-20260910 (Max)**, or **GLM-5.3 (Max)**) performs on par with the vast majority of commercial models (like **Gemini 4 Argon (High)** and **Claude Opus 5 (Max)**).
* **Strategic Ruling:** The enterprise does not have to choose between regulatory compliance and operational accuracy. Because the performance penalty is mathematically trivial, the CISO's mandate for an air-gapped, on-premise open-source deployment (utilizing top-tier open weights like **MiMo-V2.6-Pro**) is the optimal strategic choice. It secures patient data locally without compromising the generative AI assistant's clinical capabilities.
"""

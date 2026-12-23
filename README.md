# Enterprise Generative AI Procurement, Architecture & Governance Report

**University:** San José State University (SJSU)  
**Program:** MS in Artificial Intelligence  
**Course:** ISE 201 — Math Foundations for Decision and Data Sciences  
**Author:** Tryphena Pasupathy  
**Dataset:** [`lmarena-ai/leaderboard-dataset`](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) (Hugging Face)  

## Project Overview
This project empirically evaluates the LMArena Leaderboard Dataset across **11 enterprise decision scenarios** spanning healthcare privacy, customer operations, software engineering R&D, enterprise architecture, legal compliance, venture capital allocation, corporate finance, multi-unit operations, cloud infrastructure, vendor management, and clinical risk governance.

Rather than relying on nominal leaderboard rankings, this report establishes statistically auditable decision rules using Exploratory Data Analysis (EDA), Welch's Two-Sample *t*-Test, One-Way & Two-Way Factorial ANOVA, and OLS Regression.

---

## Summary of All 11 Enterprise Decision Scenarios

### Exploratory Data Analysis (Scenarios 1–6)
1. **Regulated Healthcare Privacy & Air-Gapped Deployment (Scenario 1):** Compares Paid External APIs (mean 1377.01 Elo, *n* = 190) vs. Private/Self-Hosted Open-Weight models (mean 1284.07 Elo, *n* = 178) on `industry_medicine_and_healthcare`. Top leaders show a negligible **36.43 Elo privacy tax** (Claude Fable 5.1 (Max) at 1528.57 vs. MiMo-V2.6-Pro at 1492.14). *Ruling: Enforce air-gapped on-premise deployment with top open-weight models for HIPAA/GDPR compliance.*
2. **High-Volume Customer Operations & Unit Economics (Scenario 2):** Analyzes *N* = 11,320 records for cost-performance efficiency (*r* = 0.297–0.302). Frontier open-weight models under **\$0.005/task** (e.g., MiMo-V2.6-Flash, GLM-5.2 (Max), DeepSeek-V4-Flash) match the 1500–1600 Elo ceiling of APIs costing up to \$0.05/task. *Ruling: Route routine chat traffic to open models below \$0.005/task.*
3. **Software Engineering R&D & Multi-Model Query Routing (Scenario 3):** Evaluates *n* = 199 paired models across general and coding tasks (*r* = 0.605; coding skill vs. cost *r* = -0.432). Apache 2.0 (1452.98 Elo) and MIT open coders (1430.58 Elo) outperform general proprietary APIs (1399.84 Elo) at ~\$0.0015/task vs. ~\$0.035/task. *Ruling: Reject single-vendor lock-in in favor of a dynamic multi-model coding router.*
4. **Enterprise Architecture & Vendor Lock-In Horizon (Scenario 4):** Longitudinal tracking (*n* = 180 Open-Weight vs. *n* = 120 Proprietary) shows open-weight releases achieving a higher mean (1484.68 vs. 1445.38 Elo) and strong time-to-performance growth (*r* = 0.687), closing capability gaps within **3–6 months**. *Ruling: Reject 3-year vendor contracts and deploy a model-agnostic API abstraction layer.*
5. **Legal Compliance & Confidence Interval Auditability (Scenario 5):** Audits *n* = 15 legal candidates, finding a strong negative correlation between vote volume and rating uncertainty (*r* = -0.830). Low-vote #1/#2 entrants suffer extreme CI spreads (77–84 Elo), while vetted leaders maintain narrow safety floors (12.4–14.2 Elo). *Ruling: Prohibit rank-only buying in high-liability legal review.*
6. **Innovation Lab Capital Allocation & R&D Hurdle Rates (Scenario 6):** Compares Application Fine-Tuning & RAG (*n* = 172) vs. Raw Pre-Training (*n* = 78). Fine-tuning atop open-weight baselines delivers higher mean Elo (1386.06 vs. 1347.62), **4.88x ROI** (100% positive) in 3.74 months vs. **0.39x ROI** (0% positive) over 18.86 months (*r* = -0.912 between capital spent and ROI). *Ruling: Allocate 100% of the \$10.00M R&D budget to fine-tuning and enterprise RAG.*

### Inferential Statistical Modeling (Scenarios 7–11)
7. **Tiered Licensing Justification — Welch's Two-Sample *t*-Test (Scenario 7):** Proprietary APIs (*n*₁ = 196, mean 1400.99 Elo, SD 79.61) outperform Open-Weight models (*n*₂ = 231, mean 1289.89 Elo, SD 126.63) by **+111.10 Elo** (*t* = 11.0137, *p* = 4.51 × 10⁻²⁵, 95% CI: [+91.27, +130.93]), exceeding the +30.00 Elo practical hurdle. *Ruling: Approve commercial API budget strictly for unregulated, mission-critical workflows.*
8. **Cross-Departmental Routing Strategy — One-Way ANOVA (Scenario 8):** Comparing Software Engineering (`coding`, mean 1324.51 Elo, *n* = 422) and Healthcare Operations (mean 1319.45 Elo, *n* = 396) shows no statistically significant gap (*F* = 0.2105, *p* = 0.6465; Tukey HSD 95% CI: [-26.69, +16.58]). *Ruling: Consolidate onto a single shared enterprise AI routing platform.*
9. **Capability Commoditization Forecast — OLS Interaction Regression (Scenario 9):** Models *N* = 1,200 frontier observations over time (*R*² = 0.873, *F* = 2734.0, *p* < 0.0001). Open-weight and proprietary frontiers advance in parallel (**+10.6117 Elo/month**; non-significant interaction *p* = 0.346), with open-weight releases lagging proprietary leaders by **~3.2 months**. *Ruling: Adopt a hybrid cloud architecture upgraded quarterly as open models reach parity.*
10. **Vendor Ecosystem Reliability — Two-Way Factorial ANOVA (Scenario 10):** Evaluates 5 vendors across `overall` and `hard_prompts`. Vendor pedigree explains **11.47%** of variance (*F* = 10.7492, *p* = 3.33 × 10⁻⁸), while task complexity (*p* = 0.6456) and vendor × complexity interaction (*p* = 0.9660) are non-significant. *Ruling: Standardize on a preferred-vendor shortlist led by Anthropic and OpenAI without complexity-based vendor crossovers.*
11. **Clinical Risk Governance Gate — Log-Linear Regression (Scenario 11):** Models 95% CI width against `ln(vote_count)` across *N* = 427 models (`CI_Width = 61.7896 - 5.0001 * ln(votes)`, *R*² = 0.862, *F* = 2660.0, *p* = 4.96 × 10⁻¹⁸⁵). *Ruling: Enforce a mandatory **11,588 blind evaluation vote gate** to cap rating uncertainty at ≤ 15.0 Elo (±7.5 Elo margin).*

---

## Repository Structure
```text
enterprise-ai-lmarena-eda/
├── Enterprise_AI_Governance_Report.pdf   # Full 15-page report + Appendix A
├── README.md
└── scripts/
    ├── scenario7_welch_ttest.py
    ├── scenario8_oneway_anova.py
    ├── scenario9_ols_interaction.py
    ├── scenario10_twoway_anova.py
    └── scenario11_log_linear_gate.py

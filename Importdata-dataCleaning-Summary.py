!pip install datasets pandas -q
!pip install huggingface_hub datasets -q
import pandas as pd
import numpy as np
from datasets import load_dataset, disable_progress_bar
import pandas as pd
import warnings
import logging
from datasets.utils.logging import set_verbosity_error


# 1. Suppress standard Python warnings
warnings.filterwarnings('ignore')

# 2. Suppress Hugging Face Hub unauthenticated network warnings
logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)

# 3. Suppress general Hugging Face datasets info logs
set_verbosity_error()

# 4. Disable download and processing progress bars
disable_progress_bar()

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
pd.set_option("display.max_colwidth", None)

# ==============================================================================
# STEP 2: IMPORT & INSPECT DATA
# ==============================================================================
print("=" * 60)
print("STEP 2: IMPORT & INSPECT DATA")
print("=" * 60)

# Load the latest snapshot from Hugging Face
dataset = load_dataset("lmarena-ai/leaderboard-dataset", "text", split="latest")
df = dataset.to_pandas()

print(f"No. of rows: {len(df)}")
print("Dataset Shape (No. of rows, columns):", df.shape)
display(df.head(5))

print("\n--- Dataset Structure & Data Types (.info) ---")
df.info()

print("\n--- Initial Missing Values ---")
print(df.isnull().sum())


# ==============================================================================
# STEP 3: CLEAN DATA (Missing Values, Standardization, Types & Deduplication)
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 3: CLEAN DATA")
print("=" * 60)

# 1. Drop rows where critical identifier or target columns are missing
critical_cols = ["model_name", "rating"]
df_cleaned = df.dropna(subset=critical_cols).copy()

# 2. Handle missing values in numerical columns
if "observation_count" in df_cleaned.columns:
    df_cleaned["observation_count"] = (
        df_cleaned["observation_count"].fillna(0).astype(int)
    )

# 3. Standardize Text/Categorical Columns (trim whitespace)
categorical_cols = ["model_name", "organization", "license"]
for col in categorical_cols:
    if col in df_cleaned.columns:
        df_cleaned[col] = df_cleaned[col].astype(str).str.strip()

# 4. Standardize inconsistent categorical labels (merging license variations)
if "license" in df_cleaned.columns:
    df_cleaned["license"] = df_cleaned["license"].replace(
        {"apache-2.0": "Apache 2.0", "mit": "MIT"}
    )

# 5. Verify and correct numeric data types across all quantitative columns
numeric_cols = [
    "rating",
    "rating_lower",
    "rating_upper",
    "variance",
    "vote_count",
    "observation_count",
    "cost_per_task_p50",
]
for col in numeric_cols:
    if col in df_cleaned.columns:
        df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors="coerce")

if "cost_per_task_p50" in df_cleaned.columns:
    df_cleaned["cost_per_task_p50"] = df_cleaned["cost_per_task_p50"].fillna(
        df_cleaned["cost_per_task_p50"].median()
    )

# 6. Remove duplicate entries
df_cleaned = df_cleaned.drop_duplicates()

print(f"No. of rows after cleaning: {len(df_cleaned)}")
print("Cleaned Dataset Shape:", df_cleaned.shape)


# ==============================================================================
# STEP 4: SUMMARIZE DATA (Descriptive Statistics)
# ==============================================================================
print("\n" + "=" * 60)
print("STEP 4: SUMMARIZE DATA (.describe)")
print("=" * 60)

print("\n--- Numerical Summary Statistics ---")
display(df_cleaned.describe().round(2))

print("\n--- Categorical Summary Statistics ---")
display(df_cleaned.describe(include=["object", "string"]))

"""
src/preprocess.py  --  Step 1: Data Preprocessing
====================================================

WHAT IS PREPROCESSING?
-----------------------
Raw data from the real world is never clean or in the format a machine learning
model can understand. We need to:
  1. Remove columns that are not useful for prediction
  2. Convert text categories (like "Wheat", "India") into numbers
  3. Split data into training set and test set
  4. Scale numeric numbers so all features are on the same scale

WHY DOES THIS MATTER?
---------------------
  - ML models work with numbers only -- strings must be encoded
  - A feature with range 0-10,000 would overpower one with range 0-1 without scaling
  - We split data so we can test the model on data it has never seen before
    (like a practice exam vs the real exam -- they must be different!)

TARGET VARIABLE:
    Economic_Impact_Million_USD  -- the value we are trying to predict

Run this file:
    python -m src.preprocess
"""

# ── Standard library ───────────────────────────────────────────────────────────
import os       # For working with file paths and folders
import json     # For saving data in JSON format (human-readable text)
import pickle   # For saving Python objects (like our encoders) to disk

# ── Third-party libraries ──────────────────────────────────────────────────────
import pandas as pd    # The main library for loading and working with tabular data
import numpy as np     # Numerical computing library (arrays, math operations)

# sklearn = scikit-learn, the most popular ML library in Python
from sklearn.preprocessing import LabelEncoder, StandardScaler
# LabelEncoder  : converts text categories to integers   ("Wheat" -> 3)
# StandardScaler: scales numbers to mean=0, std=1        (prevents bias)

from sklearn.model_selection import train_test_split
# Splits dataset into training set (model learns from this)
# and test set (we use this to evaluate model, model never saw it)

# ── File paths ─────────────────────────────────────────────────────────────────
# os.path.join is cross-platform -- works on Windows, Mac, Linux
RAW_DATA   = os.path.join("data", "raw", "dataset.csv")   # Where our raw CSV lives
PROC_DIR   = os.path.join("data", "processed")            # Where we save processed files
MODELS_DIR = "models"                                       # Where we save model artifacts

# ── Column configuration ───────────────────────────────────────────────────────
# TARGET: The column we want to predict
TARGET = "Economic_Impact_Million_USD"

# DROP_COLS: Columns we remove before training
# Year is removed because the model should generalise to future years,
# not memorise patterns from specific years
DROP_COLS = ["Year"]

# CAT_COLS: Categorical columns (text) that need to be encoded as integers
# These columns hold text values like "Wheat", "India", "South Asia"
CAT_COLS = ["Crop_Type", "Country", "Region", "Adaptation_Strategies"]


# ==============================================================================
def load_data(path: str = RAW_DATA) -> pd.DataFrame:
    """
    Load the raw CSV file into a pandas DataFrame.

    A DataFrame is like a spreadsheet in Python -- rows and columns.
    pd.read_csv() reads a .csv file and returns a DataFrame.
    """
    # pd.read_csv reads the file and creates a table (DataFrame)
    df = pd.read_csv(path)

    # .shape returns (number_of_rows, number_of_columns)
    print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Show the range of our target variable so we know what we're predicting
    print(f"Target '{TARGET}' -- range: {df[TARGET].min():.1f} to {df[TARGET].max():.1f}")

    return df


# ==============================================================================
def preprocess(df: pd.DataFrame):
    """
    Full preprocessing pipeline.

    Takes the raw DataFrame, transforms it into model-ready data,
    and saves everything to disk so the training step can load it.

    Returns:
        X_train_sc, X_test_sc  : Feature matrices (scaled)
        y_train, y_test        : Target vectors
    """

    # ── STEP 1: Drop unused columns ────────────────────────────────────────────
    # We only drop columns that ARE in the dataframe (safety check with 'if c in df.columns')
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    print(f"Dropped columns: {DROP_COLS}")

    # ── STEP 2: Encode categorical (text) columns ──────────────────────────────
    # Machine learning models need numbers, not text.
    # LabelEncoder assigns a unique integer to each unique text value.
    #
    # Example:
    #   "Barley"    -> 0
    #   "Coffee"    -> 1
    #   "Cotton"    -> 2
    #   "Corn"      -> 3
    #   ... and so on
    #
    # We SAVE the encoder objects because at prediction time we need to use
    # the EXACT SAME mapping. If we create a new encoder later, "Wheat"
    # might get a different number and the model would give wrong results.

    encoders: dict = {}                   # Empty dictionary to store encoder objects

    for col in CAT_COLS:                  # Loop through each categorical column
        le = LabelEncoder()               # Create a new encoder for this column
        df[col] = le.fit_transform(       # fit = learn the mapping, transform = apply it
            df[col].astype(str)           # .astype(str) ensures no NaN issues
        )
        encoders[col] = le               # Save this encoder in our dictionary
        print(f"  Encoded '{col}': {len(le.classes_)} unique categories")

    # ── STEP 3: Separate features and target ───────────────────────────────────
    # X = features (inputs to the model) -- everything EXCEPT the target
    # y = target  (what we want to predict) -- just the Economic_Impact column
    #
    # Convention: X is uppercase (matrix/table), y is lowercase (vector/list)

    X = df.drop(columns=[TARGET])   # All columns except target
    y = df[TARGET]                  # Just the target column

    print(f"\nFeatures ({len(X.columns)}): {list(X.columns)}")
    print(f"Target mean: {y.mean():.1f}  |  std: {y.std():.1f}")

    # ── STEP 4: Train / Test split ─────────────────────────────────────────────
    # We split data into two groups:
    #   - Training set (80%): The model LEARNS patterns from this
    #   - Test set     (20%): We use this to measure how well the model learned
    #
    # WHY? Imagine studying for an exam with the exact questions -- you'd score
    # 100% but not actually learned anything. The test set is the real exam.
    #
    # random_state=42 means the split is reproducible (same result every time).
    # test_size=0.2 means 20% goes to test, 80% goes to training.

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,       # 20% of data used for testing
        random_state=42      # Fixed random seed for reproducibility
    )
    print(f"Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")

    # ── STEP 5: Scale numeric features ────────────────────────────────────────
    # StandardScaler transforms each numeric column to have:
    #   - mean  = 0
    #   - std   = 1
    #
    # WHY? Without scaling, a feature like "Precipitation (0-3000mm)" would
    # completely overshadow "Soil_Health_Index (0-1)" in linear models.
    # Scaling puts all features on equal footing.
    #
    # IMPORTANT RULES:
    #   1. Scale ONLY numeric columns, NOT the categorical (integer-encoded) ones.
    #      Scaling encoded categories would destroy the integer mapping and break
    #      inverse_transform (we couldn't decode "2.3" back to a crop name).
    #   2. Fit the scaler ONLY on training data, then apply to test data.
    #      Fitting on test data would be "data leakage" -- the model would have
    #      seen test set statistics during training, which is cheating.

    # Get only the numeric columns (exclude the categoricals)
    num_cols = [c for c in X_train.columns if c not in CAT_COLS]

    scaler = StandardScaler()            # Create the scaler object

    X_train_sc = X_train.copy()          # Make copies so originals are not modified
    X_test_sc  = X_test.copy()

    # fit_transform on train: LEARN the mean/std from training data, then apply
    X_train_sc[num_cols] = scaler.fit_transform(X_train[num_cols])

    # transform on test: apply the SAME mean/std (learned from train) to test
    # We do NOT call fit_transform on test -- that would be data leakage
    X_test_sc[num_cols]  = scaler.transform(X_test[num_cols])

    print(f"Scaled {len(num_cols)} numeric columns: {num_cols}")

    # ── STEP 6: Save processed data ────────────────────────────────────────────
    # Save the four processed files so train.py can load them directly.
    # index=False means don't write the row numbers (0, 1, 2...) as a column.

    os.makedirs(PROC_DIR, exist_ok=True)   # Create folder if it doesn't exist
    X_train_sc.to_csv(os.path.join(PROC_DIR, "X_train.csv"), index=False)
    X_test_sc.to_csv(os.path.join(PROC_DIR,  "X_test.csv"),  index=False)
    y_train.to_csv(os.path.join(PROC_DIR,   "y_train.csv"),  index=False)
    y_test.to_csv(os.path.join(PROC_DIR,    "y_test.csv"),   index=False)
    print(f"\nSaved processed data to {PROC_DIR}/")

    # ── STEP 7: Save inference artifacts ──────────────────────────────────────
    # These files are needed by the Streamlit app at prediction time.
    # pickle.dump serialises Python objects to binary files.

    os.makedirs(MODELS_DIR, exist_ok=True)

    # encoders.pkl -- so the app can convert "Wheat" -> 3 at inference
    with open(os.path.join(MODELS_DIR, "encoders.pkl"), "wb") as f:
        pickle.dump(encoders, f)

    # scaler.pkl -- so the app can scale new inputs the same way as training
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # feature_cols.json -- the exact list and order of features the model expects
    with open(os.path.join(MODELS_DIR, "feature_cols.json"), "w") as f:
        json.dump(list(X_train.columns), f, indent=2)

    # encoder_meta.json -- the text options for each dropdown in the UI
    # e.g. {"Crop_Type": ["Barley", "Coffee", "Cotton", ...]}
    encoder_meta = {col: list(le.classes_) for col, le in encoders.items()}
    with open(os.path.join(MODELS_DIR, "encoder_meta.json"), "w") as f:
        json.dump(encoder_meta, f, indent=2)

    # dataset_stats.json -- summary statistics for chat responses in the app
    stats = {
        "target_name"  : TARGET,
        "target_mean"  : round(float(y.mean()), 2),
        "target_std"   : round(float(y.std()),  2),
        "target_min"   : round(float(y.min()),  2),
        "target_max"   : round(float(y.max()),  2),
        "yield_mean"   : round(float(df["Crop_Yield_MT_per_HA"].mean()), 3),
        "yield_std"    : round(float(df["Crop_Yield_MT_per_HA"].std()),  3),
        "n_samples"    : len(df),
        "n_features"   : len(X.columns),
    }
    with open(os.path.join(MODELS_DIR, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved model artifacts to {MODELS_DIR}/")
    print("\nPreprocessing complete. Next: python -m src.train")

    return X_train_sc, X_test_sc, y_train, y_test


# ==============================================================================
# This block only runs when you execute THIS file directly:
#     python -m src.preprocess
# It does NOT run when another file imports from this one (e.g. train.py).
if __name__ == "__main__":
    df = load_data()
    preprocess(df)

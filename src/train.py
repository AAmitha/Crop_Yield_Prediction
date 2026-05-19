"""
src/train.py  --  Step 2: Model Training
==========================================

WHAT IS MODEL TRAINING?
------------------------
Training is the process where an algorithm "learns" the relationship between
input features (temperature, crop type, irrigation...) and the target
(economic impact in million USD).

The algorithm looks at thousands of examples and adjusts its internal
parameters (like adjusting a formula) to minimise prediction error.

WHAT MODELS DO WE USE?
-----------------------
We compare three algorithms and pick the best one:

  1. Ridge Regression
     - A linear model: it draws a straight line through the data
     - Fast, simple, interpretable
     - Good baseline to beat

  2. Random Forest
     - Builds many decision trees (like a flowchart of yes/no questions)
     - Each tree gives a prediction; the forest averages them
     - Handles non-linear relationships well

  3. LightGBM (Light Gradient Boosting Machine)
     - Builds trees one by one, each fixing the mistakes of the previous
     - State-of-the-art for tabular data (rows/columns like a spreadsheet)
     - Usually the best performer

WHAT IS CROSS-VALIDATION?
--------------------------
Instead of training once and testing once (which depends on luck of the split),
we train 5 times on different splits and average the score.

  Split 1: [VAL] [TRN] [TRN] [TRN] [TRN]
  Split 2: [TRN] [VAL] [TRN] [TRN] [TRN]
  Split 3: [TRN] [TRN] [VAL] [TRN] [TRN]
  ...

This gives a more reliable estimate of how well the model will perform on
unseen data.

WHAT IS HYPERPARAMETER TUNING?
--------------------------------
Hyperparameters are settings we choose BEFORE training (not learned from data).
Examples: how many trees in a forest, how deep each tree can grow.

We try many combinations and pick the one that gives the best CV score.

METRIC: R-squared (R2)
  R2 = 1.0 -- perfect predictions
  R2 = 0.0 -- model is no better than always predicting the average
  R2 < 0.0 -- model is worse than always predicting the average (very bad)
  Target: R2 >= 0.50

Run this file:
    python -m src.train
"""

# ── Standard library ───────────────────────────────────────────────────────────
import os
import sys
import pickle
import multiprocessing   # Needed for Windows compatibility with parallel jobs

# ── Third-party libraries ──────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import mlflow             # Experiment tracking: logs metrics, params, models
import mlflow.sklearn

# ── ML models ─────────────────────────────────────────────────────────────────
from sklearn.linear_model    import Ridge
from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics         import r2_score, mean_squared_error, mean_absolute_error
from lightgbm                import LGBMRegressor

# ── Local imports ──────────────────────────────────────────────────────────────
# Add the project root to Python's search path so we can import src.preprocess
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.preprocess import load_data, preprocess   # Reuse preprocessing if needed

# ── Paths and constants ───────────────────────────────────────────────────────
PROC_DIR     = os.path.join("data", "processed")
MODELS_DIR   = "models"
RANDOM_STATE = 42     # Fixed random seed -- ensures results are reproducible
R2_TARGET    = 0.50   # Minimum acceptable R2 score


# ==============================================================================
def load_processed():
    """
    Load the preprocessed train/test data from disk.
    If preprocessing hasn't been run yet, run it automatically.
    """
    path = os.path.join(PROC_DIR, "X_train.csv")

    if not os.path.exists(path):
        print("Processed data not found -- running preprocessing first...")
        df = load_data()
        preprocess(df)

    # pd.read_csv loads a CSV file back into a DataFrame
    X_train = pd.read_csv(os.path.join(PROC_DIR, "X_train.csv"))
    X_test  = pd.read_csv(os.path.join(PROC_DIR, "X_test.csv"))

    # .squeeze() converts a single-column DataFrame into a plain Series (1D)
    y_train = pd.read_csv(os.path.join(PROC_DIR, "y_train.csv")).squeeze()
    y_test  = pd.read_csv(os.path.join(PROC_DIR, "y_test.csv")).squeeze()

    print(f"X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ==============================================================================
def compare_models(X_train, y_train) -> str:
    """
    Compare 3 regression models using 5-fold cross-validation.

    Cross-validation steps:
      1. Divide training data into 5 equal parts ("folds")
      2. For each fold: train on 4 parts, evaluate on 1 part
      3. Average the 5 scores -- this is the CV score
      4. Pick the model with the highest average CV R2

    Returns the name of the best model.
    """
    # KFold: K-Fold cross-validation object
    # n_splits=5 means we split into 5 folds
    # shuffle=True randomises the data before splitting
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Define the three models to compare
    # n_jobs=2 means use 2 CPU cores in parallel to speed things up
    models = {
        "Ridge"        : Ridge(),
        "RandomForest" : RandomForestRegressor(
                             n_estimators=100,       # 100 decision trees in the forest
                             n_jobs=2,
                             random_state=RANDOM_STATE),
        "LightGBM"     : LGBMRegressor(
                             n_estimators=100,       # 100 boosting rounds
                             n_jobs=2,
                             random_state=RANDOM_STATE,
                             verbosity=-1),          # -1 = silent (no training logs)
    }

    results = {}

    # mlflow.start_run() starts an experiment run -- logs everything inside it
    with mlflow.start_run(run_name="model_comparison"):
        for name, model in models.items():
            # cross_val_score trains and evaluates the model 5 times (cv=cv)
            # scoring="r2" means use R-squared as the metric
            scores = cross_val_score(
                model, X_train, y_train,
                cv=cv, scoring="r2", n_jobs=2
            )
            results[name] = {"mean": scores.mean(), "std": scores.std()}

            # Log the result to MLflow
            mlflow.log_metric(f"{name}_r2_mean", scores.mean())

            # scores.mean() = average R2 across 5 folds
            # scores.std()  = how much the R2 varied -- lower is more stable
            print(f"  {name:<15}  R2: {scores.mean():.4f} +/- {scores.std():.4f}")

    # Pick the model with the highest mean R2
    best = max(results, key=lambda k: results[k]["mean"])
    print(f"\nWinner: {best}  (R2 = {results[best]['mean']:.4f})")
    return best


# ==============================================================================
def tune_lightgbm(X_train, y_train) -> tuple:
    """
    Find the best LightGBM hyperparameters using RandomizedSearchCV.

    We define a space of possible values for each hyperparameter,
    then randomly try 10 combinations. Each combination is evaluated
    with 3-fold CV. The best combination is returned.

    HYPERPARAMETERS EXPLAINED:
      learning_rate     : How big each correction step is. Smaller = more
                          careful learning. Range: 0.05 to 0.15.
      num_leaves        : Maximum number of leaves in one tree. More leaves =
                          more complex patterns captured.
      max_depth         : Maximum depth of each tree. Controls overfitting.
      n_estimators      : Number of boosting rounds (trees to build).
      min_child_samples : Minimum samples required to create a leaf. Higher =
                          simpler tree, less overfitting.
    """
    param_dist = {
        "learning_rate"     : [0.05, 0.1, 0.15],
        "num_leaves"        : [20, 31, 50],
        "max_depth"         : [4, 6, 8],
        "n_estimators"      : [100, 200],
        "min_child_samples" : [10, 20, 30],
    }

    # Base model with fixed settings that we don't tune
    base = LGBMRegressor(random_state=RANDOM_STATE, verbosity=-1, n_jobs=2)

    # 3-fold CV for tuning (faster than 5-fold; 10 combos x 3 folds = 30 fits)
    cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # RandomizedSearchCV samples n_iter random combinations from param_dist
    # (vs GridSearchCV which tries ALL combinations -- much slower)
    search = RandomizedSearchCV(
        base, param_dist,
        n_iter=10,                    # Try 10 random combinations
        cv=cv,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=2,
        verbose=1                     # Show progress
    )

    print("Tuning LightGBM (10 combinations x 3 folds = 30 fits)...")
    search.fit(X_train, y_train)      # Run the search

    print(f"Best params : {search.best_params_}")
    print(f"Best CV R2  : {search.best_score_:.4f}")

    return search.best_params_, search.best_score_


# ==============================================================================
def train_final(X_train, y_train, best_params: dict) -> LGBMRegressor:
    """
    Train the final model using the best hyperparameters found during tuning.

    This time we train on the FULL training set (not just 4/5 of it),
    which gives the model more data to learn from.

    The trained model is saved to models/yield_model.pkl using pickle,
    which serialises the Python object so it can be loaded later.
    """
    # **best_params unpacks the dictionary as keyword arguments
    # e.g. LGBMRegressor(learning_rate=0.1, num_leaves=31, ...)
    model = LGBMRegressor(
        **best_params,
        random_state=RANDOM_STATE,
        verbosity=-1,
        n_jobs=2
    )

    # .fit() is where the actual training happens
    # The model adjusts its internal tree structure to minimise prediction error
    model.fit(X_train, y_train)

    # Save the trained model to disk with pickle
    path = os.path.join(MODELS_DIR, "yield_model.pkl")
    with open(path, "wb") as f:      # "wb" = write binary
        pickle.dump(model, f)
    print(f"Model saved to {path}")

    return model


# ==============================================================================
def main():
    """
    Main training pipeline:
      [1] Load processed data
      [2] Compare 3 models with cross-validation
      [3] Tune LightGBM hyperparameters
      [4] Train final model on full training set
      [5] Evaluate on held-out test set
      [6] Log everything to MLflow
    """
    # MLflow setup -- tracks experiments locally in ./mlruns folder
    # No server needed. View results with: mlflow ui
    mlflow.set_tracking_uri("./mlruns")
    mlflow.set_experiment("crop_yield_prediction")

    print("=" * 55)
    print("  Crop Yield Prediction -- Model Training")
    print("=" * 55)

    # ── [1] Load data ──────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = load_processed()

    # ── [2] Model comparison ───────────────────────────────────────────────────
    print("\n[1/3] Model Comparison -- 5-fold Cross-Validation")
    print("-" * 50)
    best_name = compare_models(X_train, y_train)

    # ── [3] Hyperparameter tuning ──────────────────────────────────────────────
    print("\n[2/3] Hyperparameter Tuning -- LightGBM")
    print("-" * 50)
    with mlflow.start_run(run_name="tuning_LightGBM"):
        best_params, best_cv_r2 = tune_lightgbm(X_train, y_train)
        mlflow.log_params(best_params)
        mlflow.log_metric("cv_r2", best_cv_r2)

    # ── [4] Final model ────────────────────────────────────────────────────────
    print("\n[3/3] Final Model Training")
    print("-" * 50)
    final_model = train_final(X_train, y_train, best_params)

    # ── [5] Test set evaluation ────────────────────────────────────────────────
    # Predict on the held-out test set (data the model has never seen)
    y_pred = final_model.predict(X_test)

    r2   = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae  = float(mean_absolute_error(y_test, y_pred))

    # ── [6] Log to MLflow ──────────────────────────────────────────────────────
    with mlflow.start_run(run_name="final_model"):
        mlflow.log_params(best_params)
        mlflow.log_metrics({"test_r2": r2, "test_rmse": rmse, "test_mae": mae})
        mlflow.sklearn.log_model(final_model, artifact_path="crop_yield_model")

    # ── Results summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"  Test R2   : {r2:.4f}  (target >= {R2_TARGET})")
    print(f"  Test RMSE : {rmse:.2f} Million USD")
    print(f"  Test MAE  : {mae:.2f} Million USD")

    status = "GO -- model meets target" if r2 >= R2_TARGET else "NO-GO -- below target"
    print(f"  Decision  : {status}")
    print("=" * 55)
    print("\nNext: python -m src.evaluate")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # freeze_support() is required on Windows when using multiprocessing
    multiprocessing.freeze_support()
    main()

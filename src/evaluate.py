"""
src/evaluate.py  --  Step 3: Model Evaluation
===============================================

WHAT IS EVALUATION?
--------------------
After training, we need to objectively measure how well our model works.
We do this by making predictions on the TEST SET (data the model never saw)
and comparing predictions to actual values.

METRICS WE USE:
---------------
  R2  (R-Squared)
    - Measures what % of variance in the target is explained by the model
    - R2 = 1.0: perfect; R2 = 0.5: explains 50% of variance; R2 = 0.0: useless
    - Our target: R2 >= 0.50

  RMSE  (Root Mean Squared Error)
    - Average prediction error in the same unit as the target (Million USD)
    - Penalises large errors more than small ones
    - Lower is better

  MAE  (Mean Absolute Error)
    - Average absolute difference between actual and predicted
    - More intuitive than RMSE: "on average, off by X million USD"
    - Lower is better

  MAPE  (Mean Absolute Percentage Error)
    - Average % error: "on average, predictions are X% off"
    - Useful for explaining to non-technical stakeholders
    - Lower is better

PLOTS GENERATED:
  1. Actual vs Predicted scatter plot -- dots on/near the diagonal = good
  2. Residuals plot -- residual = actual - predicted; should be centred at 0
  3. Feature importance chart -- which inputs matter most to the model

Run this file:
    python -m src.evaluate
"""

# ── Standard library ───────────────────────────────────────────────────────────
import os
import sys
import json
import pickle

# ── Third-party libraries ──────────────────────────────────────────────────────
import numpy as np
import pandas as pd

# matplotlib: the primary Python plotting library
# "Agg" backend means we save plots to files, not display them on screen
# (required for servers and headless environments)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns      # High-level plotting library built on matplotlib

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

PROC_DIR   = os.path.join("data", "processed")
MODELS_DIR = "models"
FIG_DIR    = os.path.join("reports", "figures")
R2_TARGET  = 0.50


# ==============================================================================
def load_all():
    """
    Load the trained model and test data from disk.

    Returns:
        model        : trained LightGBM model
        encoders     : dict of LabelEncoder objects for decoding predictions
        feature_cols : list of feature names (in correct order)
        X_test       : test features (scaled)
        y_test       : actual test targets
    """
    # pickle.load reads a binary file and reconstructs the Python object
    with open(os.path.join(MODELS_DIR, "yield_model.pkl"), "rb") as f:
        model = pickle.load(f)

    with open(os.path.join(MODELS_DIR, "encoders.pkl"), "rb") as f:
        encoders = pickle.load(f)

    # json.load reads a JSON file into a Python dictionary/list
    with open(os.path.join(MODELS_DIR, "feature_cols.json")) as f:
        feature_cols = json.load(f)

    X_test = pd.read_csv(os.path.join(PROC_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROC_DIR, "y_test.csv")).squeeze()

    return model, encoders, feature_cols, X_test, y_test


# ==============================================================================
def print_metrics(y_test, y_pred) -> dict:
    """
    Calculate and display all regression metrics.

    Parameters:
        y_test : actual values (ground truth from held-out test set)
        y_pred : model's predictions on the same test set

    Returns a dictionary of metric values for saving to the report.
    """
    # R2 score: sklearn calculates this for us
    r2   = r2_score(y_test, y_pred)

    # RMSE = sqrt(average of squared errors)
    # We square errors first so negative and positive errors don't cancel out
    # Then take sqrt to bring back to original units (Million USD)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    # MAE = average of absolute(actual - predicted)
    mae  = float(mean_absolute_error(y_test, y_pred))

    # MAPE = average of |actual - predicted| / actual * 100
    # We exclude rows where actual == 0 to avoid division by zero
    mask = y_test != 0
    mape = float(np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100)

    status = "TARGET MET" if r2 >= R2_TARGET else "BELOW TARGET"

    print("\n-- Regression Metrics ----------------------------------------")
    print(f"  R2   : {r2:.4f}  [{status}  (target >= {R2_TARGET})]")
    print(f"  RMSE : {rmse:.2f} Million USD")
    print(f"  MAE  : {mae:.2f} Million USD")
    print(f"  MAPE : {mape:.2f}%")
    print("--------------------------------------------------------------")

    return {"r2": r2, "rmse": rmse, "mae": mae, "mape": mape}


# ==============================================================================
def plot_actual_vs_pred(y_test, y_pred):
    """
    Scatter plot of actual vs predicted values.

    HOW TO READ THIS PLOT:
      - X-axis: actual values  (ground truth)
      - Y-axis: predicted values  (model output)
      - The red dashed line = perfect prediction (actual == predicted)
      - Points CLOSE to the line = accurate predictions
      - Points FAR from the line = large errors
      - If points are scattered randomly around the line, the model is unbiased
    """
    os.makedirs(FIG_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))

    # alpha=0.25 makes points semi-transparent so overlapping points are visible
    # s=8 is the point size
    ax.scatter(y_test, y_pred, alpha=0.25, s=8, color="steelblue")

    # Draw the perfect-prediction line
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")

    ax.set_xlabel("Actual Economic Impact (Million USD)")
    ax.set_ylabel("Predicted Economic Impact (Million USD)")
    ax.set_title(f"Actual vs Predicted  (R2 = {r2_score(y_test, y_pred):.4f})")
    ax.legend()

    path = os.path.join(FIG_DIR, "actual_vs_predicted.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Plot saved: {path}")


# ==============================================================================
def plot_residuals(y_test, y_pred):
    """
    Two-panel residuals plot.

    WHAT IS A RESIDUAL?
      residual = actual - predicted
      If actual = 500M and predicted = 480M, residual = +20M (we underpredicted)
      If actual = 500M and predicted = 530M, residual = -30M (we overpredicted)

    WHAT GOOD RESIDUALS LOOK LIKE:
      - Scatter plot: residuals randomly scattered around 0 (no pattern)
      - Histogram: roughly bell-shaped, centred at 0
      - If you see a pattern (e.g., residuals increase with predicted value),
        the model is missing something (heteroscedasticity)
    """
    residuals = np.array(y_test) - y_pred

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Left panel: residuals vs predicted
    ax1.scatter(y_pred, residuals, alpha=0.25, s=8, color="coral")
    ax1.axhline(0, color="black", lw=1)   # Horizontal line at 0 (ideal)
    ax1.set_xlabel("Predicted (Million USD)")
    ax1.set_ylabel("Residual (Actual - Predicted)")
    ax1.set_title("Residuals vs Predicted  (should be randomly scattered around 0)")

    # Right panel: distribution of residuals
    ax2.hist(residuals, bins=50, color="steelblue", edgecolor="white")
    ax2.axvline(0, color="red", lw=1)    # Vertical line at 0 (ideal centre)
    ax2.set_xlabel("Residual (Million USD)")
    ax2.set_title(f"Residual Distribution  (mean = {residuals.mean():.2f}, ideal = 0)")

    path = os.path.join(FIG_DIR, "residuals.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Plot saved: {path}")


# ==============================================================================
def plot_importance(model, feature_cols):
    """
    Horizontal bar chart of feature importances from LightGBM.

    WHAT IS FEATURE IMPORTANCE?
      After training, tree-based models can tell us which features they used
      the most when making decisions. A feature used at the top of many trees
      (splitting a large number of samples) gets a high importance score.

      This helps us understand:
        - Which inputs actually matter for predicting economic impact
        - Whether the model is using sensible features (sanity check)
        - Which features could be removed without losing much accuracy
    """
    # Not all model types have feature importances (e.g. Ridge doesn't)
    if not hasattr(model, "feature_importances_"):
        print("  (Feature importance not available for this model type)")
        return

    # Create a Series with feature names as index, importance scores as values
    # sort_values() orders from least to most important (bottom to top in barh)
    imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", ax=ax, color="steelblue", edgecolor="white")
    ax.set_title("Feature Importance -- which inputs matter most to the model?")
    ax.set_xlabel("Importance Score (higher = more influential)")

    path = os.path.join(FIG_DIR, "feature_importance.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Plot saved: {path}")


# ==============================================================================
def per_crop_analysis(X_test, y_test, y_pred, encoders):
    """
    Break down model performance by crop type.

    This shows whether the model performs consistently across all crops
    or if it works well for some crops but poorly for others.

    A good model should have similar R2 and MAE across all crop types.
    Large differences suggest the model has learned biases.
    """
    le = encoders["Crop_Type"]   # The LabelEncoder used for Crop_Type

    df = X_test.copy()
    df["actual"]    = np.array(y_test)
    df["predicted"] = y_pred

    # Crop_Type column contains integers (encoded).
    # We round and clip to ensure valid range before decoding.
    # (Floating point operations could produce e.g. 9.999999 instead of 10)
    n_classes = len(le.classes_)
    df["Crop_Type"] = df["Crop_Type"].round().astype(int).clip(0, n_classes - 1)

    rows = []
    for code in sorted(df["Crop_Type"].unique()):
        mask = df["Crop_Type"] == code
        yt   = df.loc[mask, "actual"]      # Actual values for this crop
        yp   = df.loc[mask, "predicted"]   # Predictions for this crop

        rows.append({
            "Crop"          : le.inverse_transform([int(code)])[0],  # Decode int -> crop name
            "N"             : int(mask.sum()),
            "R2"            : round(r2_score(yt, yp), 4),
            "MAE (M USD)"   : round(float(mean_absolute_error(yt, yp)), 2),
            "Avg Actual"    : round(float(yt.mean()), 1),
            "Avg Predicted" : round(float(yp.mean()), 1),
        })

    result = pd.DataFrame(rows).sort_values("R2", ascending=False)

    print("\n-- Per-Crop Performance Breakdown ----------------------------")
    print(result.to_string(index=False))
    print("--------------------------------------------------------------")

    return result


# ==============================================================================
def save_report(metrics: dict, per_crop_df: pd.DataFrame):
    """
    Save a plain-text evaluation report summarising all results.

    This is useful for:
      - Sharing results with non-technical stakeholders
      - Keeping a record of model performance
      - Comparing different model versions
    """
    os.makedirs("reports", exist_ok=True)

    lines = [
        "Crop Yield Prediction -- Model Evaluation Report",
        "=" * 50,
        f"R2   : {metrics['r2']:.4f}  (target >= {R2_TARGET})",
        f"RMSE : {metrics['rmse']:.2f} Million USD",
        f"MAE  : {metrics['mae']:.2f} Million USD",
        f"MAPE : {metrics['mape']:.2f}%",
        "",
        f"Decision: {'GO -- model meets R2 target' if metrics['r2'] >= R2_TARGET else 'NO-GO -- R2 below target'}",
        "",
        "Per-Crop Breakdown:",
        per_crop_df.to_string(index=False),
        "",
        "Plots saved to reports/figures/:",
        "  actual_vs_predicted.png",
        "  residuals.png",
        "  feature_importance.png",
    ]

    path = os.path.join("reports", "evaluation_report.txt")
    # encoding="utf-8" ensures the file is saved correctly on all platforms
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nReport saved: {path}")


# ==============================================================================
def main():
    """
    Main evaluation pipeline:
      [1] Load model and test data
      [2] Generate predictions
      [3] Calculate metrics
      [4] Break down performance by crop
      [5] Generate plots
      [6] Save evaluation report
      [7] Print GO / NO-GO decision
    """
    print("=" * 55)
    print("  Crop Yield Prediction -- Model Evaluation")
    print("=" * 55)

    model, encoders, feature_cols, X_test, y_test = load_all()

    # Generate predictions on the test set
    y_pred = model.predict(X_test)

    # Calculate metrics
    metrics = print_metrics(y_test, y_pred)

    # Per-crop breakdown
    per_crop_df = per_crop_analysis(X_test, y_test, y_pred, encoders)

    # Generate and save plots
    print("\nGenerating plots...")
    plot_actual_vs_pred(y_test, y_pred)
    plot_residuals(y_test, y_pred)
    plot_importance(model, feature_cols)

    # Save report
    save_report(metrics, per_crop_df)

    # Final GO / NO-GO decision
    print("\n-- GO / NO-GO Decision ----------------------------------------")
    if metrics["r2"] >= R2_TARGET:
        print(f"  GO -- R2 = {metrics['r2']:.4f} >= {R2_TARGET}  -- model is ready")
    else:
        print(f"  NO-GO -- R2 = {metrics['r2']:.4f} < {R2_TARGET}  -- model needs improvement")
    print("--------------------------------------------------------------")
    print("\nDone. Launch the app:  streamlit run app.py")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()

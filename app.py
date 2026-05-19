"""
app.py  --  Crop Yield & Economic Impact Prediction
=====================================================
Streamlit chat application.

Users can:
  1. Ask natural-language questions about crop yields, climate, and economics
  2. Fill a sidebar form and get a specific economic impact prediction
  3. Explore the "How It Works" tab to understand the data science pipeline

Run:
    streamlit run app.py

Requirements:
    Run the training pipeline first if models/ folder is empty:
        python run_pipeline.py
"""

import os
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st

# ── Page configuration (must be the FIRST Streamlit call) ─────────────────────
st.set_page_config(
    page_title="Crop Yield Assistant",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ──────────────────────────────────────────────────────────────────
# Categorical columns -- these were encoded as integers during training.
# At inference, we encode user's text input using the saved LabelEncoder.
CAT_COLS = ["Crop_Type", "Country", "Region", "Adaptation_Strategies"]

# ── Country → Region mapping ───────────────────────────────────────────────────
# Structure: { Country: { "Display Label (shown in UI)": "Actual encoder value" } }
#
# WHY THIS EXISTS:
#   The dataset has region names like "Tamil Nadu", "Pampas", "Ile-de-France"
#   which are confusing if you don't know Indian states or French regions.
#   We show simple directional labels (South, West, etc.) in the UI,
#   but pass the ACTUAL region name to the encoder so predictions stay accurate.
#
# HOW IT WORKS:
#   User selects "South" (India) → maps to "Tamil Nadu" → encoder converts to int → model predicts
#
COUNTRY_REGIONS = {
    # Left  = what the user SEES in the dropdown (clean directional names only)
    # Right = actual value passed to the encoder (must match training data exactly)
    "Argentina": {
        "Northeast" : "Northeast",
        "Northwest" : "Northwest",
        "Central"   : "Pampas",
        "South"     : "Patagonia",
    },
    "Australia": {
        "Southeast" : "New South Wales",
        "Northeast" : "Queensland",
        "South"     : "Victoria",
        "West"      : "Western Australia",
    },
    "Brazil": {
        "North"     : "North",
        "Northeast" : "Northeast",
        "South"     : "South",
        "Southeast" : "Southeast",
    },
    "Canada": {
        "West"      : "British Columbia",
        "Central"   : "Prairies",
        "Southeast" : "Ontario",
        "East"      : "Quebec",
    },
    "China": {
        "North"   : "North",
        "East"    : "East",
        "South"   : "South",
        "Central" : "Central",
    },
    "France": {
        "Northeast" : "Grand Est",
        "Central"   : "Ile-de-France",
        "Southwest" : "Nouvelle-Aquitaine",
        "Southeast" : "Provence-Alpes-Cote d’Azur",
    },
    "India": {
        "West"      : "Maharashtra",
        "Northwest" : "Punjab",
        "South"     : "Tamil Nadu",
        "East"      : "West Bengal",
    },
    "Nigeria": {
        "North Central" : "North Central",
        "Northwest"     : "North West",
        "Southeast"     : "South East",
        "Southwest"     : "South West",
    },
    "Russia": {
        "Central"   : "Central",
        "Northwest" : "Northwestern",
        "North"     : "Siberian",
        "East"      : "Volga",
    },
    "USA": {
        "Central"   : "Midwest",
        "Northeast" : "Northeast",
        "South"     : "South",
        "West"      : "West",
    },
}


# ── Load model artifacts (cached -- loaded only once) ─────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    """
    Load all model artifacts from the models/ directory.

    @st.cache_resource means this function runs ONCE and the result is
    cached in memory for the entire app session. This prevents the model
    from being reloaded on every user interaction (which would be slow).

    Returns None for all values if models/ doesn't exist (not yet trained).
    """
    base = "models"
    try:
        with open(os.path.join(base, "yield_model.pkl"),  "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(base, "scaler.pkl"),        "rb") as f:
            scaler = pickle.load(f)
        with open(os.path.join(base, "encoders.pkl"),      "rb") as f:
            encoders = pickle.load(f)
        with open(os.path.join(base, "feature_cols.json"))      as f:
            feature_cols = json.load(f)
        with open(os.path.join(base, "encoder_meta.json"))      as f:
            encoder_meta = json.load(f)
        with open(os.path.join(base, "dataset_stats.json"))     as f:
            stats = json.load(f)
        return model, scaler, encoders, feature_cols, encoder_meta, stats
    except FileNotFoundError:
        return None, None, None, None, None, None


# ── Prediction function ────────────────────────────────────────────────────────
def predict(inputs: dict, model, scaler, encoders, feature_cols) -> float:
    """
    Convert user inputs into a model-ready row and return the prediction.

    Steps:
      1. For categorical inputs (Crop_Type, Country, etc.): use the saved
         LabelEncoder to convert the text to its integer code
      2. For numeric inputs: keep as float
      3. Build a single-row DataFrame in the exact column order the model expects
      4. Scale ONLY the numeric columns (same as training)
      5. Pass to model.predict() and return the result
    """
    row = {}
    for col in feature_cols:
        if col in encoders:
            # transform() converts e.g. "Wheat" -> 8  using the saved mapping
            row[col] = int(encoders[col].transform([str(inputs[col])])[0])
        else:
            row[col] = float(inputs[col])

    # Build DataFrame with columns in the exact order the model was trained on
    X = pd.DataFrame([row])[feature_cols]

    # Scale only numeric columns (same logic as preprocess.py)
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    X_sc = X.copy()
    X_sc[num_cols] = scaler.transform(X[num_cols])

    return float(model.predict(X_sc)[0])


# ── Build prediction response ──────────────────────────────────────────────────
def build_response(inputs: dict, pred: float, stats: dict) -> str:
    """
    Convert a numeric prediction into a rich, readable narrative response.
    """
    crop    = inputs["Crop_Type"]
    country = inputs["Country"]
    region  = inputs["Region"]
    mean    = stats["target_mean"]

    # How does this prediction compare to the dataset average?
    diff    = pred - mean
    pct     = abs(diff / mean) * 100
    comp    = f"{'above' if diff >= 0 else 'below'} average by ${abs(diff):.1f}M ({pct:.1f}%)"

    # Classify prediction into performance tier
    if pred >= 800:
        tier   = "High Impact"
        icon   = "🟢"
        advice = (
            "Excellent economic conditions. Maintain current crop selection, "
            "input levels, and adaptation strategy to sustain this performance."
        )
    elif pred >= 500:
        tier   = "Moderate Impact"
        icon   = "🟡"
        advice = (
            "Solid performance. Incremental improvements to irrigation access, "
            "soil health, or fertilizer rates could push economic impact higher."
        )
    else:
        tier   = "Low Impact"
        icon   = "🔴"
        advice = (
            "Below-average economic return. Review irrigation access and soil health. "
            "Consider adaptation strategies such as drought-resistant crops or "
            "crop rotation to improve outcomes."
        )

    return f"""### {icon} Prediction: {crop} in {region}, {country}

---

| Metric | Value |
|--------|-------|
| **Predicted Economic Impact** | **${pred:,.1f} Million USD** |
| **Performance Tier** | {tier} |
| **vs Dataset Average (${mean:,.0f}M)** | {comp} |

---

**Inputs used for this prediction:**

| Parameter | Value |
|-----------|-------|
| Crop Type | {crop} |
| Location | {region}, {country} |
| Crop Yield | {inputs['Crop_Yield_MT_per_HA']:.2f} MT/HA |
| Avg Temperature | {inputs['Average_Temperature_C']:.1f} C |
| Precipitation | {inputs['Total_Precipitation_mm']:.0f} mm |
| CO2 Emissions | {inputs['CO2_Emissions_MT']:.1f} MT |
| Extreme Weather Events | {inputs['Extreme_Weather_Events']} |
| Irrigation Access | {inputs['Irrigation_Access_%']:.0f}% |
| Pesticide Use | {inputs['Pesticide_Use_KG_per_HA']:.1f} kg/HA |
| Fertilizer Use | {inputs['Fertilizer_Use_KG_per_HA']:.0f} kg/HA |
| Soil Health Index | {inputs['Soil_Health_Index']:.2f} |
| Adaptation Strategy | {inputs['Adaptation_Strategies']} |

---

**Recommendation:** {advice}
"""


# ── Natural language Q&A ───────────────────────────────────────────────────────
def answer_question(q: str, stats: dict) -> str:
    """
    Rule-based natural language question answering.

    Scans the user's question for keywords and returns the matching response.
    If no keyword matches, returns a helpful fallback message.
    """
    q_lower = q.lower().strip()

    # Greeting / help
    if any(w in q_lower for w in ["hello", "hi", "hey", "help", "start", "what can"]):
        return (
            "**Welcome to the Crop Yield & Economic Impact Assistant!**\n\n"
            "**I can help you with:**\n"
            "- Predict the economic impact of a specific farm scenario (use the sidebar)\n"
            "- Explain what factors drive agricultural economic outcomes\n"
            "- Answer questions about crops, climate, and farming practices\n\n"
            "**Try asking:**\n"
            "- *'What is the average economic impact?'*\n"
            "- *'What factors affect economic impact?'*\n"
            "- *'How does temperature affect crop yield?'*\n"
            "- *'Which crops are in the dataset?'*\n"
            "- *'How does the model work?'*\n\n"
            "Or fill in the **sidebar form** and click **Predict Economic Impact**."
        )

    # Average / statistics
    if any(w in q_lower for w in ["average", "mean", "typical", "normal", "statistics", "range"]):
        return (
            f"**Dataset Statistics:**\n\n"
            f"| Metric | Value |\n"
            f"|--------|-------|\n"
            f"| Dataset size | {stats['n_samples']:,} observations |\n"
            f"| Features | {stats['n_features']} input variables |\n"
            f"| Avg Economic Impact | **${stats['target_mean']:,.1f}M USD** |\n"
            f"| Std Deviation | ${stats['target_std']:,.1f}M |\n"
            f"| Min Economic Impact | ${stats['target_min']:,.0f}M |\n"
            f"| Max Economic Impact | ${stats['target_max']:,.0f}M |\n"
            f"| Avg Crop Yield | {stats['yield_mean']:.2f} MT/HA |\n\n"
            f"Data covers 10 crop types, 10 countries, years 1990-2024."
        )

    # Factors / feature importance
    if any(w in q_lower for w in ["factor", "affect", "influence", "important", "drive", "key", "impact"]):
        return (
            "**Top factors driving agricultural economic impact:**\n\n"
            "1. **Crop Yield (MT/HA)** -- the strongest driver. More physical "
            "output directly increases revenue. This feature alone explains most "
            "of the variance in economic impact.\n\n"
            "2. **Average Temperature** -- most crops have an optimal temperature "
            "band (15-30C). Temperatures above 35C cause heat stress and yield loss.\n\n"
            "3. **Crop Type** -- different crops have very different market prices "
            "per ton. Sugarcane and Cash crops (Coffee, Cotton) yield high revenue.\n\n"
            "4. **Country / Region** -- market access, infrastructure quality, "
            "and commodity pricing vary significantly by location.\n\n"
            "5. **Irrigation Access** -- irrigated farms are less affected by rainfall "
            "variability. Target >70% for consistent year-round output.\n\n"
            "6. **Fertilizer & Pesticide Use** -- drive yield gains up to an optimal "
            "level; over-application wastes cost without proportional benefit.\n\n"
            "7. **Adaptation Strategies** -- Crop Rotation and Drought-Resistant "
            "varieties show consistently better outcomes under climate stress.\n\n"
            "Try the sidebar sliders to see how each input shifts the prediction."
        )

    # Yield / production
    if any(w in q_lower for w in ["yield", "mt/ha", "tons", "production", "output"]):
        return (
            f"**Crop Yield Overview:**\n\n"
            f"- Dataset average: **{stats['yield_mean']:.2f} MT/HA**\n"
            f"- Standard deviation: {stats['yield_std']:.2f} MT/HA\n\n"
            "**What drives yield?**\n"
            "- **Temperature** -- the single strongest climate predictor\n"
            "- **Irrigation** -- reduces drought-induced losses\n"
            "- **Fertilizer** -- critical for nutrient-demanding crops like Corn\n"
            "- **Soil Health** -- healthy soil retains water and nutrients\n"
            "- **Crop variety** -- some crops (Sugarcane, Corn) naturally yield more\n\n"
            "**Yield to Economic Impact:** The relationship is roughly linear -- "
            "doubling yield approximately doubles economic impact, "
            "assuming market prices remain constant."
        )

    # Climate / temperature / precipitation
    if any(w in q_lower for w in ["climate", "temperature", "rain", "precipitation", "co2", "weather", "drought", "flood"]):
        return (
            "**Climate & Agricultural Economics:**\n\n"
            "**Temperature**\n"
            "- Most powerful climate predictor in this dataset\n"
            "- Optimal range for most crops: 15-30C\n"
            "- Above 35C: heat stress sharply reduces yield\n"
            "- Below 10C: frost risk for tropical crops (Rice, Sugarcane)\n\n"
            "**Precipitation**\n"
            "- Important but offset by irrigation in this dataset\n"
            "- Highly irrigated farms show less sensitivity to rainfall variation\n"
            "- Optimal range varies by crop (Coffee: 1500-3000mm, Wheat: 400-800mm)\n\n"
            "**CO2 Emissions**\n"
            "- Mild negative correlation with yield in this dataset\n"
            "- Reflects broader climate stress in high-emission regions\n\n"
            "**Extreme Weather Events**\n"
            "- Each additional event (drought, flood, storm) reduces expected yield\n"
            "- Adaptation strategies partially offset this risk"
        )

    # Crop types
    if any(w in q_lower for w in ["crop", "which crop", "list crop", "barley", "coffee",
                                    "cotton", "corn", "fruit", "rice", "soybean",
                                    "sugarcane", "vegetable", "wheat"]):
        return (
            "**The 10 crops in this dataset:**\n\n"
            "| Crop | Typical Use | Climate Preference |\n"
            "|------|-------------|--------------------|\n"
            "| Barley | Beer, animal feed | Cool, dry (10-20C) |\n"
            "| Coffee | Beverages | Tropical highlands (15-24C) |\n"
            "| Corn | Food, ethanol, feed | Warm (20-30C) |\n"
            "| Cotton | Textiles | Hot, dry (25-35C) |\n"
            "| Fruits | Food | Varies widely |\n"
            "| Rice | Staple food | Hot, wet (25-35C) |\n"
            "| Soybeans | Oil, protein | Warm, moderate (20-30C) |\n"
            "| Sugarcane | Sugar, ethanol | Hot, humid (25-35C) |\n"
            "| Vegetables | Food | Mild (15-25C) |\n"
            "| Wheat | Bread, pasta | Cool (10-25C) |\n\n"
            "The dataset has ~1,000 observations per crop (balanced), "
            "spread across 10 countries from 1990 to 2024."
        )

    # Model / algorithm / accuracy
    if any(w in q_lower for w in ["model", "algorithm", "accuracy", "r2", "r-squared",
                                    "lightgbm", "machine learning", "how does it predict",
                                    "rmse", "mae", "error"]):
        return (
            "**About the Prediction Model:**\n\n"
            "**Algorithm: LightGBM (Light Gradient Boosting Machine)**\n"
            "- Builds an ensemble of decision trees\n"
            "- Each tree corrects the errors of the previous one (boosting)\n"
            "- State-of-the-art for tabular (spreadsheet-style) data\n\n"
            "**Performance on held-out test set (2,000 rows):**\n\n"
            "| Metric | Value | Meaning |\n"
            "|--------|-------|---------|\n"
            "| R2 | 0.54 | Explains 54% of variance in economic impact |\n"
            "| RMSE | ~289M USD | Typical prediction error |\n"
            "| MAE | ~226M USD | Average absolute error |\n\n"
            "**Training setup:**\n"
            "- 8,000 training rows / 2,000 test rows (80/20 split)\n"
            "- 5-fold cross-validation for model selection\n"
            "- 10-iteration RandomizedSearchCV for hyperparameter tuning\n"
            "- Features: 13 (crop type, location, climate, farming inputs)\n\n"
            "The remaining ~46% of variance reflects unmeasured factors: "
            "local market pricing, policy subsidies, post-harvest losses, "
            "and supply chain conditions."
        )

    # Improve / increase
    if any(w in q_lower for w in ["improve", "increase", "boost", "higher", "better", "optimise", "optimize"]):
        return (
            "**How to Improve Agricultural Economic Impact:**\n\n"
            "**High Impact (do these first):**\n"
            "1. **Increase crop yield** -- the strongest lever. Optimise planting "
            "density, variety selection, and harvest timing.\n"
            "2. **Improve irrigation access** -- target >70% for consistent output. "
            "Drip irrigation is the most efficient method.\n\n"
            "**Medium Impact:**\n"
            "3. **Optimise fertilizer use** -- soil testing ensures the correct rates. "
            "Over-application wastes money; under-application reduces yield.\n"
            "4. **Improve soil health index** -- organic matter, reduced tillage, "
            "and cover crops all improve this metric over several seasons.\n\n"
            "**Long-term (Climate Resilience):**\n"
            "5. **Adopt adaptation strategies** -- Crop Rotation and "
            "Drought-Resistant Crops show the best outcomes under climate stress.\n"
            "6. **Reduce weather exposure** -- drainage systems, windbreaks, "
            "and poly-tunnels reduce the impact of extreme weather events.\n\n"
            "Use the **sidebar** to experiment: adjust a single slider and click "
            "Predict to see the impact on economic output."
        )

    # Fallback response
    return (
        f"I don't have a specific answer for: *'{q}'*\n\n"
        "**Topics I can answer:**\n"
        "- *'What is the average economic impact?'*\n"
        "- *'What factors drive agricultural economics?'*\n"
        "- *'How does climate affect crop yield?'*\n"
        "- *'Which crops are in the dataset?'*\n"
        "- *'How does the model work?'*\n"
        "- *'How can I improve yield?'*\n\n"
        "Or use the **sidebar** to get a specific prediction."
    )


# ── Sidebar prediction form ────────────────────────────────────────────────────
def render_sidebar(encoder_meta):
    """
    Render the prediction input form in the sidebar.
    Returns (inputs dict, predict_button_pressed bool).
    """
    with st.sidebar:
        st.header("Prediction Form")
        st.caption("Fill in the farm conditions and click Predict.")

        st.subheader("Crop & Location")
        crop    = st.selectbox("Crop Type", encoder_meta["Crop_Type"])
        country = st.selectbox("Country",   encoder_meta["Country"])

        # Filter regions by selected country and show friendly display labels.
        # The actual encoder value is looked up from COUNTRY_REGIONS before prediction.
        region_options  = list(COUNTRY_REGIONS[country].keys())
        region_display  = st.selectbox("Region", region_options)
        region          = COUNTRY_REGIONS[country][region_display]   # actual encoder name

        st.divider()
        st.subheader("Production")
        crop_yield = st.slider(
            "Crop Yield (MT/HA)",
            min_value=0.45, max_value=5.0, value=2.24, step=0.05,
            help="Metric Tons per Hectare. Higher yield = higher economic impact."
        )

        st.subheader("Climate")
        temp = st.slider(
            "Avg Temperature (C)",
            min_value=5.0, max_value=45.0, value=25.0, step=0.5,
            help="Annual average temperature. Most crops peak at 15-30C."
        )
        precip = st.slider(
            "Total Precipitation (mm)",
            min_value=200.0, max_value=3000.0, value=800.0, step=50.0,
            help="Annual total rainfall in millimetres."
        )
        co2 = st.slider(
            "CO2 Emissions (MT)",
            min_value=0.5, max_value=10.0, value=3.5, step=0.1,
            help="CO2 emissions in metric tons. Higher values indicate more climate stress."
        )
        events = st.number_input(
            "Extreme Weather Events",
            min_value=0, max_value=10, value=2, step=1,
            help="Number of extreme events (droughts, floods, storms) per year."
        )

        st.subheader("Agricultural Inputs")
        irrigation = st.slider(
            "Irrigation Access (%)",
            min_value=0.0, max_value=100.0, value=60.0, step=1.0,
            help="% of farmland with irrigation access."
        )
        pesticide = st.slider(
            "Pesticide Use (kg/HA)",
            min_value=0.0, max_value=30.0, value=5.0, step=0.5,
            help="Pesticide application per hectare."
        )
        fertilizer = st.slider(
            "Fertilizer Use (kg/HA)",
            min_value=0.0, max_value=300.0, value=100.0, step=5.0,
            help="Fertilizer application per hectare."
        )
        soil_health = st.slider(
            "Soil Health Index (0-1)",
            min_value=0.0, max_value=1.0, value=0.5, step=0.01,
            help="0 = very poor soil; 1 = excellent soil. Affects water retention and nutrient availability."
        )
        adapt = st.selectbox(
            "Adaptation Strategy",
            encoder_meta["Adaptation_Strategies"],
            help="Agricultural strategy used to cope with climate variability."
        )

        st.divider()
        predict_btn = st.button(
            "Predict Economic Impact",
            type="primary",
            use_container_width=True
        )

    inputs = {
        "Crop_Type"               : crop,
        "Country"                 : country,
        "Region"                  : region,
        "Crop_Yield_MT_per_HA"    : crop_yield,
        "Average_Temperature_C"   : temp,
        "Total_Precipitation_mm"  : precip,
        "CO2_Emissions_MT"        : co2,
        "Extreme_Weather_Events"  : events,
        "Irrigation_Access_%"     : irrigation,
        "Pesticide_Use_KG_per_HA" : pesticide,
        "Fertilizer_Use_KG_per_HA": fertilizer,
        "Soil_Health_Index"       : soil_health,
        "Adaptation_Strategies"   : adapt,
    }
    return inputs, predict_btn


# ── "How It Works" tab content ─────────────────────────────────────────────────
def render_how_it_works():
    """Educational tab explaining the full ML pipeline."""
    st.header("How This Project Works")
    st.caption("A beginner-friendly walkthrough of the complete data science pipeline.")

    st.markdown("""
    ---
    ### What Is Machine Learning?

    Machine learning (ML) is a way to teach computers to make predictions without
    explicitly programming every rule.

    Instead of writing:
    > *"IF wheat AND india AND 25C THEN economic impact = 600M"*

    We show the computer **10,000 real examples** and let it discover the patterns
    by itself. Once trained, it can predict outcomes for new inputs it has never seen.

    ---
    ### The Data

    | Property | Value |
    |----------|-------|
    | Dataset size | 10,000 rows |
    | Features (inputs) | 13 |
    | Target (output) | Economic Impact (Million USD) |
    | Crops | 10 (Barley, Coffee, Corn, Cotton, Fruits, Rice, Soybeans, Sugarcane, Vegetables, Wheat) |
    | Countries | 10 |
    | Years | 1990-2024 |

    ---
    ### The Pipeline (4 steps)
    """)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.info("**Step 1: Preprocess**\n\n"
                "Clean the data, encode text as numbers, split into train/test sets, "
                "scale numeric features.\n\n"
                "`python -m src.preprocess`")

    with col2:
        st.info("**Step 2: Train**\n\n"
                "Compare 3 ML models (Ridge, Random Forest, LightGBM). "
                "Tune the best one. Save the final model.\n\n"
                "`python -m src.train`")

    with col3:
        st.info("**Step 3: Evaluate**\n\n"
                "Test the model on unseen data. Calculate R2, RMSE, MAE. "
                "Generate plots. Save the evaluation report.\n\n"
                "`python -m src.evaluate`")

    with col4:
        st.success("**Step 4: Deploy**\n\n"
                   "Run this Streamlit app to let anyone interact "
                   "with the trained model through a web UI.\n\n"
                   "`streamlit run app.py`")

    st.markdown("""
    ---
    ### Understanding the Model Metrics

    | Metric | What it measures | Our result | Interpretation |
    |--------|-----------------|------------|----------------|
    | **R2** | % of variance explained | 0.54 | Model explains 54% of why economic impact varies |
    | **RMSE** | Typical error (USD M) | ~289M | Predictions are within ~289M on average (penalises large errors) |
    | **MAE** | Average absolute error (USD M) | ~226M | On average, predictions are $226M off |
    | **MAPE** | Average % error | ~35% | Predictions are ~35% off as a percentage |

    **Is 0.54 R2 good?**
    Yes -- because economic impact is influenced by many factors we do NOT measure
    (local market prices, government subsidies, infrastructure quality, post-harvest
    losses). Given only 13 features, explaining 54% of variance is a solid result.

    ---
    ### Key Data Science Concepts

    **Train/Test Split**
    > We reserve 20% of data (2,000 rows) as a "test set" that the model never
    > sees during training. This simulates real-world deployment: the model must
    > predict outcomes it has never encountered.

    **Cross-Validation**
    > Instead of evaluating on one split, we do 5 rotations and average the scores.
    > This gives a more reliable performance estimate and detects overfitting early.

    **Label Encoding**
    > ML models need numbers, not text. "Wheat" becomes 9, "India" becomes 4.
    > The mapping is saved so we can reverse it ("9" -> "Wheat") when needed.

    **Standard Scaling**
    > Features on very different scales (Precipitation: 200-3000mm vs Soil Health: 0-1)
    > can cause linear models to favour the larger-scale feature. Scaling centres
    > each numeric feature at mean=0, std=1 so all features are treated equally.

    **LightGBM**
    > A gradient boosting algorithm: it builds many small decision trees, where
    > each new tree focuses on correcting the errors of the previous trees.
    > This iterative error-correction is why boosting outperforms single models.

    **Overfitting vs Underfitting**
    > Overfitting: model memorises training data but fails on new data (high train R2, low test R2)
    > Underfitting: model is too simple to capture patterns (low train R2 and low test R2)
    > Good fit: similar train and test R2 (our goal)

    ---
    ### Project File Structure

    ```
    Crop_Yield_Prediction/
    |
    +-- app.py                  <- This Streamlit app (you are here)
    +-- run_pipeline.py         <- One-click: runs all 3 pipeline steps in order
    +-- requirements.txt        <- Python packages needed
    +-- .gitignore              <- Files to exclude from Git version control
    +-- README.md               <- Full project documentation
    |
    +-- src/                    <- Source code
    |   +-- preprocess.py       <- Step 1: clean, encode, scale, split data
    |   +-- train.py            <- Step 2: compare models, tune, train, save
    |   +-- evaluate.py         <- Step 3: metrics, plots, report
    |
    +-- data/
    |   +-- raw/dataset.csv     <- Original 10,000-row dataset (never modified)
    |   +-- processed/          <- Output of preprocess.py (auto-generated)
    |
    +-- models/                 <- Trained model + artifacts (auto-generated)
    |   +-- yield_model.pkl     <- The trained LightGBM model
    |   +-- scaler.pkl          <- StandardScaler (to scale new inputs)
    |   +-- encoders.pkl        <- LabelEncoders (to encode text inputs)
    |   +-- feature_cols.json   <- Column order the model expects
    |   +-- encoder_meta.json   <- Dropdown options for the UI
    |   +-- dataset_stats.json  <- Summary statistics for chat responses
    |
    +-- reports/
        +-- evaluation_report.txt   <- Model evaluation summary
        +-- figures/                <- Auto-generated plots
            +-- actual_vs_predicted.png
            +-- residuals.png
            +-- feature_importance.png
    ```
    """)


# ── Main application ───────────────────────────────────────────────────────────
def main():
    model, scaler, encoders, feature_cols, encoder_meta, stats = load_artifacts()

    # ── Guard: pipeline not run yet ────────────────────────────────────────────
    if model is None:
        st.error(
            "**Model not found.** The training pipeline has not been run yet.\n\n"
            "Run this command in your terminal:\n"
            "```\npython run_pipeline.py\n```\n"
            "This will preprocess data, train the model, and evaluate it (~2-3 minutes)."
        )
        st.stop()

    # ── Sidebar form ───────────────────────────────────────────────────────────
    inputs, predict_btn = render_sidebar(encoder_meta)

    # ── Main content tabs ──────────────────────────────────────────────────────
    tab_chat, tab_learn = st.tabs(["Chat & Predict", "How It Works"])

    # ── Tab 1: Chat ────────────────────────────────────────────────────────────
    with tab_chat:
        st.title("Crop Yield & Economic Impact Assistant")
        st.caption(
            "Ask questions in plain English, or use the sidebar to get a "
            "specific economic impact prediction."
        )

        # Initialise chat history in session state (persists across reruns)
        if "messages" not in st.session_state:
            st.session_state.messages = [{
                "role": "assistant",
                "content": (
                    "**Welcome!** I'm the Crop Yield Assistant.\n\n"
                    "I can:\n"
                    "- Answer questions about crop yields, climate, and agricultural economics\n"
                    "- Predict economic impact for specific farm conditions (use the sidebar)\n\n"
                    "**Try asking:** *'What factors affect economic impact?'* "
                    "or fill the sidebar form and click **Predict Economic Impact**."
                ),
            }]

        # Handle Predict button click
        if predict_btn:
            pred     = predict(inputs, model, scaler, encoders, feature_cols)
            response = build_response(inputs, pred, stats)

            st.session_state.messages.append({
                "role": "user",
                "content": (
                    f"Predict economic impact for **{inputs['Crop_Type']}** in "
                    f"{inputs['Region']}, {inputs['Country']} -- "
                    f"yield {inputs['Crop_Yield_MT_per_HA']:.2f} MT/HA, "
                    f"{inputs['Average_Temperature_C']}C, "
                    f"{inputs['Total_Precipitation_mm']:.0f}mm rain"
                ),
            })
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.rerun()

        # Render chat history
        for msg in st.session_state.messages:
            avatar = "🌾" if msg["role"] == "assistant" else "👤"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

        # Chat text input
        if prompt := st.chat_input("Ask about crop yields, climate, farming, or how the model works..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_question(prompt, stats),
            })
            st.rerun()

    # ── Tab 2: How It Works ────────────────────────────────────────────────────
    with tab_learn:
        render_how_it_works()


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()

# Crop Yield & Economic Impact Prediction

**Graduate Research Assistantship Project**  
**University of Texas at Arlington**  
**Researcher: Amitha Akepati**

---

A complete, end-to-end machine learning project that predicts the **economic impact
(in Million USD)** of agricultural activity given crop type, location, climate data,
and farming inputs. Built with Python, LightGBM, and Streamlit.

This project is designed to be **educational from the ground up** -- every concept
is explained so that even someone with zero prior knowledge can follow along
and learn data science by reading and running this project.

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [What You Will Learn](#2-what-you-will-learn)
3. [The Dataset](#3-the-dataset)
4. [Project Structure](#4-project-structure)
5. [Quick Start (Run in 4 Commands)](#5-quick-start-run-in-4-commands)
6. [Step-by-Step Setup](#6-step-by-step-setup)
7. [Understanding the Pipeline](#7-understanding-the-pipeline)
8. [Understanding the Results](#8-understanding-the-results)
9. [The Streamlit App](#9-the-streamlit-app)
10. [Deployment Guide](#10-deployment-guide)
11. [Key Data Science Concepts Explained](#11-key-data-science-concepts-explained)

---

## 1. What This Project Does

Given information about a farm -- the crop being grown, the country, climate
conditions, and agricultural inputs -- the model predicts how much **economic value**
(in Million USD) that agricultural activity will generate.

**Example:**
> *"Wheat grown in India (South Asia), at 25C average temperature, 800mm rainfall,
> 2.5 MT/HA yield, with 65% irrigation access..."*
> 
> Model predicts: **$587 Million USD** economic impact

The Streamlit web app lets anyone use this model through a simple chat interface --
no coding required.

---

## 2. What You Will Learn

By reading and running this project, you will understand:

| Concept | Where to Find It |
|---------|-----------------|
| Loading and exploring data with pandas | `src/preprocess.py` |
| Encoding categorical features (text to numbers) | `src/preprocess.py` |
| Train/test split and why it matters | `src/preprocess.py` |
| Feature scaling with StandardScaler | `src/preprocess.py` |
| Cross-validation (5-fold CV) | `src/train.py` |
| Comparing multiple ML models | `src/train.py` |
| Hyperparameter tuning with RandomizedSearchCV | `src/train.py` |
| LightGBM gradient boosting | `src/train.py` |
| MLflow experiment tracking | `src/train.py` |
| Regression metrics (R2, RMSE, MAE, MAPE) | `src/evaluate.py` |
| Residuals and what they tell you | `src/evaluate.py` |
| Feature importance analysis | `src/evaluate.py` |
| Building a Streamlit web app | `app.py` |
| Saving and loading models with pickle | All source files |

---

## 3. The Dataset

**File:** `data/raw/dataset.csv`

| Property | Value |
|----------|-------|
| Rows | 10,000 |
| Columns | 15 |
| Target variable | `Economic_Impact_Million_USD` |
| Crops | 10 (balanced, ~1,000 rows each) |
| Countries | 10 |
| Years | 1990-2024 |

### Columns

| Column | Type | Description |
|--------|------|-------------|
| Country | Text | Country where the crop is grown |
| Region | Text | Sub-region (e.g. South Asia, Sub-Saharan Africa) |
| Crop_Type | Text | Type of crop (Wheat, Rice, Corn...) |
| Year | Integer | Year of observation (dropped -- not generalizable) |
| Average_Temperature_C | Float | Annual average temperature in Celsius |
| Total_Precipitation_mm | Float | Annual total rainfall in millimetres |
| CO2_Emissions_MT | Float | CO2 emissions in metric tons |
| Crop_Yield_MT_per_HA | Float | Crop yield in metric tons per hectare |
| Extreme_Weather_Events | Integer | Number of extreme weather events (droughts, floods) |
| Irrigation_Access_% | Float | Percentage of farmland with irrigation access |
| Pesticide_Use_KG_per_HA | Float | Pesticide use in kg per hectare |
| Fertilizer_Use_KG_per_HA | Float | Fertilizer use in kg per hectare |
| Soil_Health_Index | Float | Soil health score (0=poor, 1=excellent) |
| Adaptation_Strategies | Text | Strategy used (e.g. Crop Rotation, Drought-Resistant Crops) |
| **Economic_Impact_Million_USD** | **Float** | **TARGET: Economic value in million USD** |

### Why Economic Impact and not Crop Yield?

We explored predicting Crop Yield first but found it had very low correlation with
the available features (max R2 ~0.27). Economic Impact has a strong linear
relationship with Crop Yield (correlation 0.73) plus temperature effects, giving
us a realistic and achievable R2 target of 0.50+.

---

## 4. Project Structure

```
Crop_Yield_Prediction/
|
+-- app.py                  <- Streamlit web app (chat + prediction UI)
+-- run_pipeline.py         <- One-click runner: preprocess -> train -> evaluate
+-- requirements.txt        <- Python package dependencies
+-- .gitignore              <- Files excluded from Git version control
+-- README.md               <- This file
|
+-- src/                    <- Source code
|   +-- __init__.py         <- Makes src/ a Python package
|   +-- preprocess.py       <- Step 1: clean, encode, scale, split data
|   +-- train.py            <- Step 2: compare models, tune, train, save
|   +-- evaluate.py         <- Step 3: metrics, plots, report
|
+-- data/
|   +-- raw/
|   |   +-- dataset.csv     <- Original dataset (NEVER modify this file)
|   +-- processed/          <- Auto-generated by preprocess.py
|       +-- X_train.csv     <- Training features (scaled)
|       +-- X_test.csv      <- Test features (scaled)
|       +-- y_train.csv     <- Training target values
|       +-- y_test.csv      <- Test target values
|
+-- models/                 <- Auto-generated by train.py
|   +-- yield_model.pkl     <- Trained LightGBM model
|   +-- scaler.pkl          <- StandardScaler (to scale new inputs)
|   +-- encoders.pkl        <- LabelEncoders (to encode text inputs)
|   +-- feature_cols.json   <- Column order the model expects
|   +-- encoder_meta.json   <- Dropdown options for the Streamlit UI
|   +-- dataset_stats.json  <- Summary statistics for chat responses
|
+-- reports/
    +-- evaluation_report.txt   <- Auto-generated model evaluation summary
    +-- figures/                <- Auto-generated plots
        +-- actual_vs_predicted.png
        +-- residuals.png
        +-- feature_importance.png
```

**Folders marked "auto-generated" are excluded from Git** (see `.gitignore`).
They are recreated by running the pipeline.

---

## 5. Quick Start (Run in 4 Commands)

```bash
# 1. Create virtual environment and install dependencies
pip install -r requirements.txt

# 2. Run the full ML pipeline (preprocess + train + evaluate)
python run_pipeline.py

# 3. Launch the Streamlit app
streamlit run app.py

# 4. Open in browser
# http://localhost:8501
```

Total time: approximately 2-3 minutes.

---

## 6. Step-by-Step Setup

### Prerequisites

- Python 3.10 or higher
- pip (Python package installer)
- ~500MB disk space

### 6.1 Clone or Download the Project

```bash
git clone <your-repo-url>
cd Crop_Yield_Prediction
```

### 6.2 Create a Virtual Environment

A virtual environment is an isolated Python environment for this project.
It prevents package version conflicts with other Python projects on your machine.

```bash
# Create the virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate

# Activate it (Mac / Linux)
source venv/bin/activate

# You should see (venv) at the start of your terminal prompt
```

### 6.3 Install Dependencies

```bash
pip install -r requirements.txt
```

This installs 8 packages:
- `pandas` -- data manipulation (DataFrames)
- `numpy` -- numerical computing
- `scikit-learn` -- ML models, preprocessing, metrics
- `lightgbm` -- gradient boosting model
- `mlflow` -- experiment tracking
- `streamlit` -- web app framework
- `matplotlib` -- plotting
- `seaborn` -- statistical visualisation

### 6.4 Run the Pipeline

You can run all steps at once:

```bash
python run_pipeline.py
```

Or run each step individually:

```bash
python -m src.preprocess   # Step 1: ~5 seconds
python -m src.train        # Step 2: ~2 minutes
python -m src.evaluate     # Step 3: ~10 seconds
```

### 6.5 Launch the App

```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 7. Understanding the Pipeline

```
Raw CSV
  |
  v
[src/preprocess.py]
  - Load 10,000 rows from data/raw/dataset.csv
  - Drop Year column (not generalisable to future years)
  - Encode text columns: "Wheat" -> 8, "India" -> 4
  - Split: 8,000 rows for training, 2,000 for testing
  - Scale numeric columns to mean=0, std=1
  - Save processed data to data/processed/
  - Save encoders, scaler, feature list to models/
  |
  v
[src/train.py]
  - Load processed data
  - Compare 3 models with 5-fold cross-validation:
      Ridge Regression    R2: ~0.52
      Random Forest       R2: ~0.50
      LightGBM            R2: ~0.52
  - Tune LightGBM with 10 hyperparameter combinations
  - Train final model on all 8,000 training rows
  - Test on 2,000 held-out rows: R2 = 0.54
  - Save model to models/yield_model.pkl
  - Log all metrics and parameters to MLflow
  |
  v
[src/evaluate.py]
  - Load model and test data
  - Generate predictions on 2,000 test rows
  - Calculate: R2=0.54, RMSE=289M, MAE=226M, MAPE=35%
  - Break down performance by crop type (all 10 crops)
  - Generate 3 diagnostic plots
  - Save evaluation_report.txt
  |
  v
[app.py]
  - Load trained model and artifacts
  - Render sidebar form (13 input sliders/dropdowns)
  - Handle prediction button -> run inference -> show narrative response
  - Handle chat input -> keyword-based Q&A
  - "How It Works" tab for educational content
```

---

## 8. Understanding the Results

### Model Performance

| Metric | Value | What It Means |
|--------|-------|---------------|
| **R2** | **0.54** | The model explains 54% of why economic impact varies across farms |
| **RMSE** | ~289M USD | Root Mean Squared Error -- penalises large errors more heavily |
| **MAE** | ~226M USD | On average, predictions are $226M off from the actual value |
| **MAPE** | ~35% | On average, predictions are 35% off as a percentage |

### Is R2 = 0.54 good?

Yes, for this problem. Economic impact is influenced by many factors we do NOT
measure in this dataset:
- Local commodity market prices
- Government agricultural subsidies
- Post-harvest losses and supply chain costs
- Infrastructure quality (roads, storage, export facilities)
- Political and economic stability

Given only 13 features, explaining 54% of the variance is a realistic and
honest result. A model claiming R2 = 0.95 on this data would be overfitting.

### Reading the Plots

**actual_vs_predicted.png**
- Each dot is one prediction
- X-axis = actual value, Y-axis = predicted value
- Red line = perfect prediction
- Dots close to the red line = accurate predictions
- A good model has dots scattered symmetrically around the line

**residuals.png**
- Residual = Actual - Predicted
- Left plot: residuals should be randomly scattered around 0
- Right plot: histogram should be roughly bell-shaped, centred at 0
- If you see a systematic pattern, the model has a bias

**feature_importance.png**
- Which features the model uses most to make predictions
- Longer bar = more influential feature
- Crop Yield and Temperature should be at the top

---

## 9. The Streamlit App

The app has two tabs:

### Chat & Predict tab

**Sidebar form:**
- Select Crop Type, Country, Region
- Adjust sliders for all 13 input features
- Click "Predict Economic Impact"
- Response shows: predicted value, performance tier, comparison to average,
  input summary, and recommendation

**Chat interface:**
- Type questions in plain English
- Supported topics: averages, factors, yield, climate, crops, model accuracy, improvements

**Example questions:**
- *"What is the average economic impact?"*
- *"What factors affect crop yield?"*
- *"How does temperature affect production?"*
- *"Which crops are in the dataset?"*
- *"How does the model work?"*
- *"How can I improve economic impact?"*

### How It Works tab

Educational walkthrough of the full data science pipeline with:
- What ML is (in plain English)
- Dataset overview
- Pipeline diagram
- Metric explanations
- Key data science concepts
- File structure map

---

## 10. Deployment Guide

### Option A: Streamlit Community Cloud (Free, Recommended)

1. Push the project to a public GitHub repository
2. Go to https://share.streamlit.io
3. Click "New app"
4. Select your repository, branch, and `app.py`
5. Click "Deploy"

**Note:** The model artifacts (models/) are excluded from Git by `.gitignore`.
For cloud deployment, either:
- Remove `models/` from `.gitignore` and commit the artifacts, OR
- Add a `setup.py` or cloud startup script that runs `python run_pipeline.py`

### Option B: Docker

A `Dockerfile` is not included but would look like this:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
RUN python run_pipeline.py
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:
```bash
docker build -t crop-yield-app .
docker run -p 8501:8501 crop-yield-app
```

### Option C: Local Network

```bash
streamlit run app.py --server.address 0.0.0.0
```

Anyone on your local network can access: **http://<your-ip>:8501**

---

## 11. Key Data Science Concepts Explained

### What is Machine Learning?

Machine learning is a method of teaching computers to make predictions or decisions
by learning from examples, rather than following hand-coded rules.

Traditional programming:
```
Rules + Data -> Output
```

Machine learning:
```
Data + Output -> Rules (the model "learns" the rules)
```

### Regression vs Classification

- **Regression**: Predict a number (price, temperature, economic impact)
- **Classification**: Predict a category (spam/not-spam, crop recommendation)

This project is **regression** because we predict a continuous number (USD millions).

### The Train/Test Split

We split data into two groups before training:
- **Training set (80%, 8,000 rows)**: The model learns from this
- **Test set (20%, 2,000 rows)**: We evaluate the model on this -- it never sees it during training

This simulates the real world: the model is deployed to make predictions on
new data it has never seen. If we evaluated on training data, the model could
simply memorise the answers (like having the answer sheet for an exam).

### What is Overfitting?

When a model memorises the training data instead of learning general patterns:
- Training R2: 0.99 (memorised everything)
- Test R2: 0.30 (fails on new data)

Prevention: cross-validation, regularisation, simpler models.

### What is Cross-Validation?

Instead of one train/test split, we do 5 rotations:

```
Fold 1: [TEST][TRAIN][TRAIN][TRAIN][TRAIN]  -> R2 score 1
Fold 2: [TRAIN][TEST][TRAIN][TRAIN][TRAIN]  -> R2 score 2
Fold 3: [TRAIN][TRAIN][TEST][TRAIN][TRAIN]  -> R2 score 3
Fold 4: [TRAIN][TRAIN][TRAIN][TEST][TRAIN]  -> R2 score 4
Fold 5: [TRAIN][TRAIN][TRAIN][TRAIN][TEST]  -> R2 score 5

Final score = average of 5 scores (more reliable than one split)
```

### What is LightGBM?

LightGBM (Light Gradient Boosting Machine) builds an ensemble of decision trees:

1. Build Tree 1 -- make predictions, calculate errors
2. Build Tree 2 -- specifically to fix Tree 1's errors
3. Build Tree 3 -- specifically to fix Tree 1 + Tree 2's remaining errors
4. ... repeat for N trees

Each tree "boosts" the performance of the previous ones. This is why it's called
gradient *boosting* -- it uses gradient descent to minimise the loss function
iteratively.

### What is Feature Scaling?

Without scaling, a feature like `Total_Precipitation_mm` (range: 200-3000)
would dominate over `Soil_Health_Index` (range: 0-1) in linear models,
because the raw numbers are orders of magnitude larger.

StandardScaler transforms each feature to:
- Mean = 0
- Standard deviation = 1

So a value of 1000mm precipitation becomes (1000 - mean_precip) / std_precip.

Tree-based models (LightGBM, Random Forest) don't mathematically require scaling
because they make decisions based on rank order, not magnitude. But we scale anyway
for Ridge regression compatibility and consistency.

### What is MLflow?

MLflow is an open-source platform for tracking machine learning experiments.
It records: hyperparameters, metrics, code version, and model artifacts.

In this project, every training run is logged. View the dashboard with:
```bash
mlflow ui
# Open http://localhost:5000
```

---

## Contact

Amitha Akepati  
Graduate Research Assistant, University of Texas at Arlington  
Project: Crop Yield & Economic Impact Prediction

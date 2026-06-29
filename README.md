# Used Car Price Prediction ML Project

An end-to-end Machine Learning pipeline and web application for predicting used car prices based on vehicle specifications. This project leverages the CarDekho dataset to evaluate multiple regression frameworks and deploys the best performing model via a beautiful, responsive Flask web dashboard.

## Project Structure

```text
Car-Price-Prediction-ML/
│
├── dataset/
│   └── car_data.csv                    # Raw dataset containing used car listings
│
├── notebooks/
│   └── Car_Price_Prediction_EDA.ipynb  # Jupyter Notebook for EDA and model exploration
│
├── src/
│   ├── data_cleaning.py                # Deduplication and verification script
│   ├── preprocessing.py                # Preprocessing pipeline (OneHotEncoding + StandardScaler)
│   ├── feature_engineering.py          # Custom transformer calculating car age and mileage rate
│   ├── model_training.py               # Evaluates regressors and pickles the best model
│   ├── model_evaluation.py             # Generates diagnostic and correlation plots
│   └── prediction.py                   # Single inference interface function
│
├── models/
│   └── car_price_model.pkl             # Serialized best model pipeline
│
├── outputs/                            # Exported diagnostic plots
│   ├── heatmap.png
│   ├── price_distribution.png
│   ├── feature_importance.png
│   ├── regression_plot.png
│   └── prediction_results.png
│
├── templates/
│   └── index.html                      # Glassmorphic user dashboard
│
├── static/
│   ├── style.css                       # Sleek dark mode styling
│   └── app.js                          # AJAX prediction and DOM animation script
│
├── app.py                              # Flask Web Server
├── requirements.txt                    # Project package dependencies
├── README.md                           # Documentation and guides
└── report.docx                         # Professional Microsoft Word report
```

## Model Highlights

- **Algorithms Evaluated:** Linear Regression, Ridge Regression, Random Forest Regressor, Gradient Boosting Regressor.
- **Selected Model:** **Ridge Regression**
- **Metrics Obtained:**
  - **$R^2$ Score:** 75.29%
  - **Mean Absolute Error (MAE):** 1.49 Lakhs (approx. ₹1,49,000)
  - **Root Mean Squared Error (RMSE):** 2.52 Lakhs

---

## Setup and Running Locally

### 1. Install Dependencies

Ensure Python 3.8+ is installed on your system. Run:

```bash
pip install -r requirements.txt
```

### 2. Run the Machine Learning Pipeline (Optional)

To train the models and generate the diagnostic visualizations in the `outputs/` directory, execute:

```bash
# Train models
python -m src.model_training

# Generate evaluation charts
python -m src.model_evaluation
```

### 3. Run the Web Server

Start the Flask application local server:

```bash
python app.py
```

Open your browser and navigate to `http://127.0.0.1:5000/`.

---

## Technical Details

1. **Feature Engineering:** We map the manufacturing calendar year to `Car_Age = 2026 - Year` to capture age-based depreciation directly, along with `Kms_per_Year`.
2. **Preprocessing Pipeline:** Numeric features are standard scaled, and categorical features are one-hot encoded using Scikit-Learn `ColumnTransformer` integrated directly with the predictor inside a single saved `Pipeline` object for zero-leakage predictions.

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# Import our custom modules
from src.data_cleaning import load_data, clean_data
from src.preprocessing import get_pipeline

def train_and_select_model(data_path):
    # 1. Load and clean
    df = load_data(data_path)
    df_clean = clean_data(df)
    
    # 2. Split X and y
    X = df_clean.drop(columns=['Selling_Price'])
    y = df_clean['Selling_Price']
    
    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # Define models to evaluate
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42)
    }
    
    best_r2 = -float('inf')
    best_model_name = None
    best_pipeline = None
    results = {}
    
    for name, model in models.items():
        # Create full pipeline for this model
        pipeline = get_pipeline(model)
        
        # Fit pipeline
        pipeline.fit(X_train, y_train)
        
        # Predict on test
        y_pred = pipeline.predict(X_test)
        
        # Evaluate
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        results[name] = {'R2': r2, 'MAE': mae, 'RMSE': rmse}
        print(f"\n{name} Results:")
        print(f"  R2 Score:  {r2:.4f}")
        print(f"  MAE:       {mae:.4f}")
        print(f"  RMSE:      {rmse:.4f}")
        
        # Track the best model
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_pipeline = pipeline
            
    print(f"\nBest Model: {best_model_name} with R2 = {best_r2:.4f}")
    
    # Perform Hyperparameter Tuning for the Best Model (Random Forest or Gradient Boosting)
    # If the best model is Random Forest, let's tune it to squeeze more performance
    if best_model_name in ['Random Forest', 'Gradient Boosting']:
        print(f"\n--- Tuning Hyperparameters for {best_model_name} ---")
        
        # Define grid based on which was best
        if best_model_name == 'Random Forest':
            param_grid = {
                'model__n_estimators': [50, 100, 200],
                'model__max_depth': [None, 5, 10, 15],
                'model__min_samples_split': [2, 5, 10]
            }
        else: # Gradient Boosting
            param_grid = {
                'model__n_estimators': [50, 100, 200],
                'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
                'model__max_depth': [3, 4, 5]
            }
            
        # Get raw model pipeline
        raw_pipeline = get_pipeline(models[best_model_name])
        
        grid_search = GridSearchCV(raw_pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        tuned_pipeline = grid_search.best_estimator_
        y_pred_tuned = tuned_pipeline.predict(X_test)
        
        tuned_r2 = r2_score(y_test, y_pred_tuned)
        tuned_mae = mean_absolute_error(y_test, y_pred_tuned)
        tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
        
        print(f"Tuned {best_model_name} Results:")
        print(f"  R2 Score:  {tuned_r2:.4f} (Original: {best_r2:.4f})")
        print(f"  MAE:       {tuned_mae:.4f}")
        print(f"  RMSE:      {tuned_rmse:.4f}")
        print(f"  Best params: {grid_search.best_params_}")
        
        if tuned_r2 >= best_r2:
            best_r2 = tuned_r2
            best_pipeline = tuned_pipeline
            
    # Save the best pipeline
    os.makedirs("models", exist_ok=True)
    model_save_path = "models/car_price_model.pkl"
    joblib.dump(best_pipeline, model_save_path)
    print(f"\nSaved best pipeline to {model_save_path}")
    
    # Save the split dataset for evaluation purposes
    os.makedirs("scratch", exist_ok=True)
    joblib.dump((X_train, X_test, y_train, y_test), "scratch/split_data.pkl")
    
    return best_pipeline, results

if __name__ == "__main__":
    train_and_select_model("dataset/car_data.csv")

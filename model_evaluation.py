import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'DejaVu Sans']
plt.rcParams['figure.figsize'] = (10, 6)

def generate_plots(model_path, split_data_path, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load pipeline and data
    pipeline = joblib.load(model_path)
    X_train, X_test, y_train, y_test = joblib.load(split_data_path)
    
    # Predict
    y_pred = pipeline.predict(X_test)
    
    # Compute metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print("\n--- Model Evaluation ---")
    print(f"R2 Score:  {r2:.4f}")
    print(f"MAE:       {mae:.4f}")
    print(f"RMSE:      {rmse:.4f}")
    
    # --- PLOT 1: Heatmap (Correlation Matrix) ---
    # We need to run feature engineering first to get engineered features for correlation
    fe = pipeline.named_steps['feature_engineering']
    X_train_engineered = fe.transform(X_train)
    # Join target variable to calculate correlation
    train_full = X_train_engineered.copy()
    train_full['Selling_Price'] = y_train
    
    # Select only numeric features for correlation
    numeric_cols = train_full.select_dtypes(include=[np.number]).columns
    corr_matrix = train_full[numeric_cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, cbar_kws={'label': 'Correlation Coefficient'})
    plt.title("Correlation Matrix of Numeric Features", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "heatmap.png"), dpi=300)
    plt.close()
    print("Saved heatmap.png")
    
    # --- PLOT 2: Price Distribution ---
    plt.figure(figsize=(10, 6))
    sns.histplot(y_train, kde=True, color="#4A90E2", bins=20, label='Train Selling Price', alpha=0.6)
    sns.histplot(y_test, kde=True, color="#F5A623", bins=20, label='Test Selling Price', alpha=0.6)
    plt.title("Distribution of Car Selling Prices", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Selling Price (in Lakhs)", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "price_distribution.png"), dpi=300)
    plt.close()
    print("Saved price_distribution.png")
    
    # --- PLOT 3: Feature Importance ---
    # Retrieve feature names from ColumnTransformer
    preprocessor = pipeline.named_steps['preprocessor']
    model = pipeline.named_steps['model']
    
    # Try to extract feature importances
    if hasattr(model, 'feature_importances_'):
        # Get feature names from column transformer
        try:
            feature_names = preprocessor.get_feature_names_out()
            # Clean up prefixes like 'num__' and 'cat__'
            feature_names = [f.split('__')[-1] for f in feature_names]
        except Exception:
            feature_names = [f"Feature_{i}" for i in range(len(model.feature_importances_))]
            
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Select top features
        top_importances = importances[indices]
        top_names = [feature_names[i] for i in indices]
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_importances, y=top_names, palette="viridis", hue=top_names, legend=False)
        plt.title("Feature Importance Analysis", fontsize=14, fontweight='bold', pad=15)
        plt.xlabel("Relative Importance Score", fontsize=12)
        plt.ylabel("Features", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=300)
        plt.close()
        print("Saved feature_importance.png")
    elif hasattr(model, 'coef_'):
        # Linear Model Coefficients
        try:
            feature_names = preprocessor.get_feature_names_out()
            feature_names = [f.split('__')[-1] for f in feature_names]
        except Exception:
            feature_names = [f"Feature_{i}" for i in range(len(model.coef_))]
            
        coefs = np.abs(model.coef_)
        indices = np.argsort(coefs)[::-1]
        top_coefs = coefs[indices]
        top_names = [feature_names[i] for i in indices]
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_coefs, y=top_names, palette="viridis", hue=top_names, legend=False)
        plt.title("Feature Coefficients (Magnitude)", fontsize=14, fontweight='bold', pad=15)
        plt.xlabel("Absolute Coefficient Value", fontsize=12)
        plt.ylabel("Features", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=300)
        plt.close()
        print("Saved feature_importance.png (Coefficients)")
    else:
        # Placeholder feature importance if none exists
        plt.figure(figsize=(10, 6))
        plt.text(0.5, 0.5, "Feature Importance Not Available For This Model Type", 
                 ha='center', va='center', fontsize=12, style='italic')
        plt.title("Feature Importance Analysis", fontsize=14, fontweight='bold', pad=15)
        plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=300)
        plt.close()
        print("Saved empty feature_importance.png")
        
    # --- PLOT 4: Regression Plot (Actual vs Predicted) ---
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color="#4A90E2", edgecolor='w', s=80)
    # 45 degree reference line
    max_val = max(max(y_test), max(y_pred))
    min_val = min(min(y_test), min(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], color='#D0021B', linestyle='--', linewidth=2, label='Perfect Fit')
    plt.title(f"Actual vs. Predicted Selling Price (R² = {r2:.3f})", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Actual Selling Price (in Lakhs)", fontsize=12)
    plt.ylabel("Predicted Selling Price (in Lakhs)", fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "regression_plot.png"), dpi=300)
    plt.close()
    print("Saved regression_plot.png")
    
    # --- PLOT 5: Prediction Results (Sample Comparison) ---
    # Take a sample of 25 actual vs predicted values
    df_compare = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}).reset_index(drop=True).head(25)
    
    plt.figure(figsize=(12, 6))
    x = np.arange(len(df_compare))
    width = 0.35
    
    plt.bar(x - width/2, df_compare['Actual'], width, label='Actual Price', color='#4A90E2')
    plt.bar(x + width/2, df_compare['Predicted'], width, label='Predicted Price', color='#7ED321')
    
    plt.title("Actual vs. Predicted Selling Price (First 25 Test Records)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Sample Index", fontsize=12)
    plt.ylabel("Selling Price (in Lakhs)", fontsize=12)
    plt.xticks(x)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "prediction_results.png"), dpi=300)
    plt.close()
    print("Saved prediction_results.png")
    
    # Save evaluation summary text file
    with open(os.path.join(output_dir, "evaluation_summary.txt"), "w") as f:
        f.write("=== Model Performance Metrics ===\n")
        f.write(f"R2 Score:              {r2:.6f}\n")
        f.write(f"Mean Absolute Error:   {mae:.6f} Lakhs\n")
        f.write(f"Root Mean Sq Error:    {rmse:.6f} Lakhs\n")
        f.write("\n=================================\n")
    print("Saved evaluation_summary.txt")

if __name__ == "__main__":
    generate_plots("models/car_price_model.pkl", "scratch/split_data.pkl")

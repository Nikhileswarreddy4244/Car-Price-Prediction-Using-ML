import joblib
import pandas as pd
import numpy as np

def load_prediction_model(model_path="models/car_price_model.pkl"):
    """
    Load the serialized model pipeline.
    """
    try:
        pipeline = joblib.load(model_path)
        print("Model loaded successfully.")
        return pipeline
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        return None

def predict_price(model, input_dict):
    """
    Predict the selling price for a single vehicle input.
    input_dict keys:
        - Year: int (e.g. 2015)
        - Present_Price: float (in Lakhs, e.g. 5.59)
        - Kms_Driven: int (e.g. 40000)
        - Fuel_Type: str ('Petrol', 'Diesel', 'CNG')
        - Seller_Type: str ('Dealer', 'Individual')
        - Transmission: str ('Manual', 'Automatic')
        - Owner: int (0, 1, 2, 3)
    """
    # Convert input dict to DataFrame (with columns matching training dataset)
    input_df = pd.DataFrame([input_dict])
    
    # Ensure columns match expected input order/names
    required_cols = ['Year', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']
    for col in required_cols:
        if col not in input_df.columns:
            raise ValueError(f"Missing required input column: {col}")
            
    # Perform prediction
    try:
        prediction = model.predict(input_df)[0]
        # Selling price cannot be negative, set lower bound to 0
        return max(0.0, float(prediction))
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None

if __name__ == "__main__":
    # Test prediction
    model = load_prediction_model("models/car_price_model.pkl")
    if model:
        test_car = {
            'Year': 2015,
            'Present_Price': 8.5,
            'Kms_Driven': 30000,
            'Fuel_Type': 'Petrol',
            'Seller_Type': 'Dealer',
            'Transmission': 'Manual',
            'Owner': 0
        }
        pred_val = predict_price(model, test_car)
        print(f"Test Car inputs: {test_car}")
        print(f"Predicted Selling Price: {pred_val:.2f} Lakhs")

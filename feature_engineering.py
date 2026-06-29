from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import datetime

class CarFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, reference_year=2026):
        self.reference_year = reference_year

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        
        # Calculate Car_Age based on the reference year
        if 'Year' in X_copy.columns:
            X_copy['Car_Age'] = self.reference_year - X_copy['Year']
            # Avoid age being <= 0
            X_copy['Car_Age'] = X_copy['Car_Age'].apply(lambda x: max(x, 1))
            X_copy = X_copy.drop(columns=['Year'])
            
        # Calculate Kms_Driven per year
        if 'Kms_Driven' in X_copy.columns and 'Car_Age' in X_copy.columns:
            X_copy['Kms_per_Year'] = X_copy['Kms_Driven'] / X_copy['Car_Age']
            
        # Drop Car_Name as it is unique and contains high cardinality
        if 'Car_Name' in X_copy.columns:
            X_copy = X_copy.drop(columns=['Car_Name'])
            
        return X_copy

def engineer_features(df, reference_year=2026):
    """
    Function to apply feature engineering out-of-pipeline for EDA or testing.
    """
    fe = CarFeatureEngineer(reference_year=reference_year)
    return fe.transform(df)

if __name__ == "__main__":
    import pandas as pd
    from data_cleaning import load_data, clean_data
    
    df = load_data("dataset/car_data.csv")
    df_clean = clean_data(df)
    df_engineered = engineer_features(df_clean)
    print(df_engineered.head())

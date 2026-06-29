from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from src.feature_engineering import CarFeatureEngineer

def get_preprocessor():
    """
    Returns a ColumnTransformer that handles scaling for numerical columns 
    and one-hot encoding for categorical columns.
    Note: This preprocessor assumes that feature engineering has already run,
    meaning 'Year' -> 'Car_Age' and 'Car_Name' is dropped.
    """
    numerical_cols = ['Present_Price', 'Kms_Driven', 'Owner', 'Car_Age', 'Kms_per_Year']
    categorical_cols = ['Fuel_Type', 'Seller_Type', 'Transmission']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
        ],
        remainder='drop' # Drop any other columns
    )
    
    return preprocessor

def get_pipeline(model):
    """
    Combines the custom Feature Engineer, the Preprocessor ColumnTransformer,
    and a given regressor model into a single scikit-learn Pipeline.
    """
    pipeline = Pipeline(steps=[
        ('feature_engineering', CarFeatureEngineer(reference_year=2026)),
        ('preprocessor', get_preprocessor()),
        ('model', model)
    ])
    return pipeline

if __name__ == "__main__":
    from src.data_cleaning import load_data, clean_data
    from sklearn.linear_model import LinearRegression
    
    df = load_data("dataset/car_data.csv")
    df_clean = clean_data(df)
    
    X = df_clean.drop(columns=['Selling_Price'])
    y = df_clean['Selling_Price']
    
    pipeline = get_pipeline(LinearRegression())
    pipeline.fit(X, y)
    print("Pipeline fitted successfully!")
    preds = pipeline.predict(X.head())
    print("Sample Predictions:", preds)

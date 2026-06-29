import pandas as pd
import numpy as np

def load_data(file_path):
    """
    Load raw data from CSV file.
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def clean_data(df):
    """
    Perform data cleaning operations:
    1. Strip whitespaces from column names and string columns.
    2. Drop duplicate rows.
    3. Check and drop any missing/null values.
    """
    if df is None:
        return None
        
    df_cleaned = df.copy()
    
    # Clean column names
    df_cleaned.columns = df_cleaned.columns.str.strip()
    
    # Strip string fields
    for col in df_cleaned.select_dtypes(include=['object']).columns:
        df_cleaned[col] = df_cleaned[col].str.strip()
        
    # Drop duplicates
    initial_shape = df_cleaned.shape
    df_cleaned = df_cleaned.drop_duplicates()
    final_shape = df_cleaned.shape
    print(f"Dropped {initial_shape[0] - final_shape[0]} duplicate rows.")
    
    # Check for missing values
    missing_count = df_cleaned.isnull().sum().sum()
    if missing_count > 0:
        print(f"Found {missing_count} missing values. Dropping null values...")
        df_cleaned = df_cleaned.dropna()
    else:
        print("No missing values found.")
        
    return df_cleaned

if __name__ == "__main__":
    # Test execution
    df = load_data("dataset/car_data.csv")
    df_clean = clean_data(df)
    print(df_clean.head())

import os
import pandas as pd
import numpy as np

def clean_and_preprocess(input_path, output_path):
    """
    Cleans raw retail sales data: handles missing values, removes outliers/anomalies,
    standardizes columns, and performs feature engineering.
    """
    print("\n" + "="*50)
    print("STEP 1: Starting Data Cleaning and Preprocessing")
    print("="*50)
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Raw data file not found at: {input_path}")
        
    df = pd.read_csv(input_path)
    print(f"Original dataset shape: {df.shape}")
    
    # Check for missing values before cleaning
    print("\n--- Missing Values Before Cleaning ---")
    print(df.isnull().sum())
    
    # 1. Clean Date column
    print("\nCleaning Date column...")
    # Using format='mixed' or letting pandas infer handles mixed formats (e.g., YYYY-MM-DD and DD/MM/YYYY)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    
    # Drop rows where Date is missing (critical for sales trend analysis)
    initial_rows = len(df)
    df = df.dropna(subset=['Date'])
    dropped_dates = initial_rows - len(df)
    print(f"Dropped {dropped_dates} rows due to missing Date values.")
    
    # 2. Clean Gender column
    print("Cleaning Gender column...")
    df['Gender'] = df['Gender'].fillna('Other')
    df['Gender'] = df['Gender'].replace('Unknown', 'Other')
    
    # 3. Clean Price and Quantity
    print("Cleaning Quantity and Price_Per_Unit columns...")
    # Fill missing quantities with median
    median_quantity = df['Quantity'].median()
    df['Quantity'] = df['Quantity'].fillna(median_quantity)
    
    # Filter out invalid records (Price or Quantity <= 0)
    # These represent errors in data entry
    before_filter = len(df)
    df = df[(df['Quantity'] > 0) & (df['Price_Per_Unit'] > 0)]
    dropped_invalid = before_filter - len(df)
    print(f"Dropped {dropped_invalid} rows with invalid Price_Per_Unit or Quantity (<= 0).")
    
    # Ensure Quantity is integer type
    df['Quantity'] = df['Quantity'].astype(int)
    
    # 4. Correct Total_Amount column
    print("Recalculating Total_Amount...")
    # Recalculate to correct any incorrect multiplications and fill missing values
    df['Total_Amount'] = round(df['Quantity'] * df['Price_Per_Unit'], 2)
    
    # 5. Feature Engineering
    print("Performing Feature Engineering...")
    # Extract date parts
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Month_Name'] = df['Date'].dt.strftime('%b') # Jan, Feb, etc.
    df['Day'] = df['Date'].dt.day
    df['Day_of_Week'] = df['Date'].dt.dayofweek # Monday=0, Sunday=6
    df['Day_Name'] = df['Date'].dt.strftime('%A')
    
    # Age binning
    age_bins = [0, 25, 35, 45, 55, 65, 100]
    age_labels = ['Under 25', '25-34', '35-44', '45-54', '55-64', '65 and Over']
    df['Age_Group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels)
    
    # 6. Summary of Cleaning
    print(f"\nCleaned dataset shape: {df.shape}")
    print("\n--- Missing Values After Cleaning ---")
    print(df.isnull().sum())
    
    # Save processed file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nPreprocessed dataset saved successfully at: {output_path}")
    print("="*50 + "\n")

if __name__ == "__main__":
    input_file = os.path.join("data", "raw", "retail_sales_raw.csv")
    output_file = os.path.join("data", "processed", "retail_sales_cleaned.csv")
    clean_and_preprocess(input_file, output_file)

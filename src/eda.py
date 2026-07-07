import os
import pandas as pd

def run_eda(input_path):
    """
    Performs Exploratory Data Analysis (EDA) on the cleaned dataset.
    Prints summary statistics, value counts, and aggregations.
    """
    print("\n" + "="*50)
    print("STEP 2: Starting Exploratory Data Analysis (EDA)")
    print("="*50)
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Cleaned data file not found at: {input_path}")
        
    df = pd.read_csv(input_path)
    
    # 1. High-level Metrics
    total_revenue = df['Total_Amount'].sum()
    total_transactions = len(df)
    total_qty_sold = df['Quantity'].sum()
    avg_txn_value = df['Total_Amount'].mean()
    
    print("\n--- Key Business Performance Metrics ---")
    print(f"Total Transactions      : {total_transactions:,}")
    print(f"Total Units Sold        : {total_qty_sold:,}")
    print(f"Total Revenue Generated : ${total_revenue:,.2f}")
    print(f"Average Transaction Value: ${avg_txn_value:,.2f}")
    
    # 2. Statistical Summary
    print("\n--- Descriptive Statistics for Numeric Columns ---")
    desc_stats = df[['Age', 'Quantity', 'Price_Per_Unit', 'Total_Amount']].describe()
    print(desc_stats.to_string())
    
    # 3. Category-wise Performance
    print("\n--- Sales Performance by Product Category ---")
    category_summary = df.groupby('Product_Category').agg(
        Total_Revenue=('Total_Amount', 'sum'),
        Average_Price=('Price_Per_Unit', 'mean'),
        Units_Sold=('Quantity', 'sum'),
        Transaction_Count=('Transaction_ID', 'count')
    ).reset_index()
    # Sort by Total Revenue descending
    category_summary = category_summary.sort_values(by='Total_Revenue', ascending=False)
    print(category_summary.to_string(index=False))
    
    # 4. Demographic Analysis (Gender & Age Group)
    print("\n--- Sales Performance by Gender ---")
    gender_summary = df.groupby('Gender').agg(
        Total_Revenue=('Total_Amount', 'sum'),
        Units_Sold=('Quantity', 'sum'),
        Transaction_Count=('Transaction_ID', 'count')
    ).reset_index()
    print(gender_summary.to_string(index=False))
    
    print("\n--- Sales Performance by Age Group ---")
    age_summary = df.groupby('Age_Group', observed=False).agg(
        Total_Revenue=('Total_Amount', 'sum'),
        Units_Sold=('Quantity', 'sum'),
        Transaction_Count=('Transaction_ID', 'count')
    ).reset_index()
    print(age_summary.to_string(index=False))
    
    # 5. Store Location Analysis
    print("\n--- Sales Performance by Store Location ---")
    location_summary = df.groupby('Store_Location').agg(
        Total_Revenue=('Total_Amount', 'sum'),
        Units_Sold=('Quantity', 'sum'),
        Transaction_Count=('Transaction_ID', 'count')
    ).reset_index().sort_values(by='Total_Revenue', ascending=False)
    print(location_summary.to_string(index=False))
    
    print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    cleaned_file = os.path.join("data", "processed", "retail_sales_cleaned.csv")
    run_eda(cleaned_file)

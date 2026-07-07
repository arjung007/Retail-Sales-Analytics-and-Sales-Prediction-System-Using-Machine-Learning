import os
import pandas as pd
import numpy as np

def generate_raw_data(output_path, num_records=1000, seed=42):
    """
    Generates a synthetic retail store sales dataset with intentional noise,
    missing values, and anomalies to simulate a real-world messy dataset.
    """
    np.random.seed(seed)
    
    # 1. Generate core columns
    transaction_ids = [f"TXN_{10000 + i}" for i in range(num_records)]
    customer_ids = [f"CUST_{np.random.randint(1000, 2000)}" for _ in range(num_records)]
    
    # Dates spanning 18 months from Jan 2024 to June 2025
    start_date = pd.to_datetime("2024-01-01")
    date_offsets = np.random.randint(0, 540, size=num_records)
    dates = start_date + pd.to_timedelta(date_offsets, unit="D")
    
    # Format dates as strings, with some in different formats to demonstrate parsing
    date_strings = []
    for d in dates:
        r = np.random.rand()
        if r < 0.05:
            # 5% of dates in DD/MM/YYYY format
            date_strings.append(d.strftime("%d/%m/%Y"))
        elif r < 0.08:
            # 3% of dates missing (empty string)
            date_strings.append("")
        else:
            # 92% standard format YYYY-MM-DD
            date_strings.append(d.strftime("%Y-%m-%d"))

    # Demographics
    genders = np.random.choice(["Male", "Female", "Unknown"], size=num_records, p=[0.47, 0.48, 0.05])
    ages = np.random.randint(15, 80, size=num_records)
    
    # Product categories and pricing parameters
    categories = np.random.choice(
        ["Electronics", "Clothing", "Beauty", "Home & Kitchen"], 
        size=num_records, 
        p=[0.25, 0.35, 0.20, 0.20]
    )
    
    # Quantity with some missing (represented as NaN) and some anomalies (like 0 or negative)
    quantities = []
    for _ in range(num_records):
        r = np.random.rand()
        if r < 0.04:
            quantities.append(np.nan)  # Missing value
        elif r < 0.06:
            quantities.append(-1)      # Outlier/anomaly
        elif r < 0.07:
            quantities.append(0)       # Invalid transaction quantity
        else:
            quantities.append(np.random.randint(1, 6))
            
    # Price per unit based on category
    base_prices = {"Electronics": 300.0, "Clothing": 45.0, "Beauty": 25.0, "Home & Kitchen": 85.0}
    prices = []
    for cat in categories:
        bp = base_prices[cat]
        # Add random variation to price
        price = bp + np.random.uniform(-0.1 * bp, 0.2 * bp)
        # Introduce occasional price anomaly (e.g. negative price)
        if np.random.rand() < 0.02:
            price = -price
        prices.append(round(price, 2))
        
    # Total amount (some will be intentionally wrong or NaN to recalculate during preprocessing)
    total_amounts = []
    for q, p in zip(quantities, prices):
        if pd.isna(q) or q <= 0 or p <= 0:
            total_amounts.append(np.nan)
        else:
            # 95% of the time, correct calculation
            if np.random.rand() < 0.95:
                total_amounts.append(round(q * p, 2))
            else:
                # 5% of the time, incorrect calculation (for cleaning practice)
                total_amounts.append(round(q * p * 1.5, 2))

    store_locations = np.random.choice(
        ["Downtown", "Suburb", "Uptown", "Mall Area"], 
        size=num_records, 
        p=[0.4, 0.3, 0.2, 0.1]
    )

    # 2. Build DataFrame
    df = pd.DataFrame({
        "Transaction_ID": transaction_ids,
        "Date": date_strings,
        "Customer_ID": customer_ids,
        "Gender": genders,
        "Age": ages,
        "Product_Category": categories,
        "Quantity": quantities,
        "Price_Per_Unit": prices,
        "Total_Amount": total_amounts,
        "Store_Location": store_locations
    })
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Raw synthetic dataset generated successfully at: {output_path}")
    print(f"Dataset size: {df.shape[0]} rows, {df.shape[1]} columns")

if __name__ == "__main__":
    output_file = os.path.join("data", "raw", "retail_sales_raw.csv")
    generate_raw_data(output_file)

import os
import sys

# Add the project root to python path to resolve imports correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_generation import generate_raw_data
from src.data_preprocessing import clean_and_preprocess
from src.eda import run_eda
from src.visualization import generate_plots
from src.prediction import run_prediction

def main():
    print("=" * 60)
    print("  RETAIL STORE SALES ANALYSIS AND PREDICTION PIPELINE")
    print("=" * 60)
    
    # Define file paths
    raw_data_path = os.path.join("data", "raw", "retail_sales_raw.csv")
    cleaned_data_path = os.path.join("data", "processed", "retail_sales_cleaned.csv")
    figures_dir = os.path.join("outputs", "figures")
    models_dir = os.path.join("outputs", "models")
    
    # Ensure raw data exists or generate it
    if not os.path.exists(raw_data_path):
        print("\nRaw data file not found. Generating synthetic raw data...")
        generate_raw_data(raw_data_path)
    else:
        print(f"\nRaw data file already exists at: {raw_data_path}")
        
    # Step 1: Data Preprocessing
    clean_and_preprocess(raw_data_path, cleaned_data_path)
    
    # Step 2: Exploratory Data Analysis (EDA)
    run_eda(cleaned_data_path)
    
    # Step 3: Sales Trend & EDA Visualizations
    generate_plots(cleaned_data_path, figures_dir)
    
    # Step 4: Sales Prediction using Linear Regression
    run_prediction(cleaned_data_path, figures_dir, models_dir)
    
    print("=" * 60)
    print("  PIPELINE COMPLETED SUCCESSFULLY!")
    print("  Check 'outputs/' directory for generated charts and models.")
    print("=" * 60)

if __name__ == "__main__":
    main()

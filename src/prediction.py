import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def run_prediction(input_path, figures_dir, models_dir):
    """
    Aggregates retail transactions into daily sales, builds time-based features,
    trains a Linear Regression model to predict daily sales, and evaluates performance.
    """
    print("\n" + "="*50)
    print("STEP 4: Sales Prediction using Linear Regression")
    print("="*50)
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Cleaned data file not found at: {input_path}")
        
    df = pd.read_csv(input_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # 1. Aggregate data to daily sales
    print("Aggregating sales data to Daily level...")
    daily_df = df.groupby('Date').agg(
        Daily_Sales=('Total_Amount', 'sum'),
        Transaction_Count=('Transaction_ID', 'count'),
        Total_Quantity=('Quantity', 'sum')
    ).reset_index()
    
    # Sort chronologically
    daily_df = daily_df.sort_values(by='Date').reset_index(drop=True)
    print(f"Daily sales records: {len(daily_df)} days")
    
    # 2. Feature Engineering for Time Series Regression
    print("Creating features for regression...")
    daily_df['Month'] = daily_df['Date'].dt.month
    daily_df['Day_of_Month'] = daily_df['Date'].dt.day
    daily_df['Day_of_Week'] = daily_df['Date'].dt.dayofweek # Monday=0, Sunday=6
    daily_df['Is_Weekend'] = daily_df['Day_of_Week'].apply(lambda x: 1 if x >= 5 else 0)
    
    # One-hot encode Day_of_Week and Month to treat them as categorical features
    # This prevents the model from assuming Sunday (6) is 6 times "greater" than Monday (0)
    day_dummies = pd.get_dummies(daily_df['Day_of_Week'], prefix='DayOfWk', dtype=int)
    month_dummies = pd.get_dummies(daily_df['Month'], prefix='Month', dtype=int)
    
    # Combine features
    X = pd.concat([
        daily_df[['Day_of_Month', 'Is_Weekend']],
        day_dummies,
        month_dummies
    ], axis=1)
    
    y = daily_df['Daily_Sales']
    
    # Ensure all column names in X are strings
    X.columns = X.columns.astype(str)
    
    # 3. Train-Test Split (Chronological split is best for time series/sales prediction)
    # We will use the first 80% of dates for training and the last 20% for testing
    split_idx = int(len(daily_df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test = daily_df['Date'].iloc[split_idx:]
    
    print(f"Training set size: {X_train.shape[0]} days")
    print(f"Testing set size: {X_test.shape[0]} days")
    
    # 4. Train Linear Regression Model
    print("Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 5. Model Evaluation
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- Model Evaluation Metrics (Testing Set) ---")
    print(f"Mean Absolute Error (MAE)  : ${mae:,.2f}")
    print(f"Mean Squared Error (MSE)    : {mse:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"R-squared (R2) Score        : {r2:.4f}")
    
    # 6. Result Interpretation
    print("\n--- Result Interpretation (Model Coefficients) ---")
    print(f"Model Intercept (Base Daily Sales): ${model.intercept_:,.2f}")
    
    coefficients = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    })
    # Sort coefficients to see which features impact daily sales the most
    coefficients = coefficients.sort_values(by='Coefficient', ascending=False)
    print(coefficients.to_string(index=False))
    
    # Identify key insights
    print("\nInsight from coefficients:")
    weekend_coef = coefficients[coefficients['Feature'] == 'Is_Weekend']['Coefficient'].values[0]
    if weekend_coef > 0:
        print(f"- Sales on weekends are predicted to be ${weekend_coef:,.2f} HIGHER than weekdays.")
    else:
        print(f"- Sales on weekends are predicted to be ${abs(weekend_coef):,.2f} LOWER than weekdays.")
        
    # 7. Visualization of Predictions
    print("\nPlotting Actual vs. Predicted daily sales...")
    os.makedirs(figures_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 6))
    plt.plot(dates_test, y_test, label='Actual Daily Sales', color='#2b5c8f', marker='o', alpha=0.8)
    plt.plot(dates_test, y_pred, label='Predicted Daily Sales', color='#e056fd', linestyle='--', marker='x', alpha=0.9)
    plt.title('Daily Store Sales Prediction: Actual vs. Predicted (Test Period)', pad=15, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Sales Revenue ($)')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'prediction_results.png'), dpi=300)
    plt.close()
    
    # 8. Save Trained Model
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'linear_regression_model.pkl')
    joblib.dump(model, model_path)
    # Save features list as well for reference
    joblib.dump(X.columns.tolist(), os.path.join(models_dir, 'model_features.pkl'))
    print(f"Trained model saved successfully at: {model_path}")
    print("="*50 + "\n")

if __name__ == "__main__":
    cleaned_file = os.path.join("data", "processed", "retail_sales_cleaned.csv")
    figures_dir = os.path.join("outputs", "figures")
    models_dir = os.path.join("outputs", "models")
    run_prediction(cleaned_file, figures_dir, models_dir)

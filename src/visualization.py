import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def generate_plots(input_path, output_dir):
    """
    Reads the cleaned dataset and generates key data visualizations,
    saving them as high-quality PNG images.
    """
    print("\n" + "="*50)
    print("STEP 3: Generating Sales Trend & EDA Visualizations")
    print("="*50)
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Cleaned data file not found at: {input_path}")
        
    df = pd.read_csv(input_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Set styling parameters for premium visualization
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    
    # 1. Monthly Sales Trend (Line Plot)
    print("Plotting: Monthly Sales Trend...")
    # Group by Year-Month
    monthly_sales = df.groupby(df['Date'].dt.to_period('M'))['Total_Amount'].sum().reset_index()
    monthly_sales['Date'] = monthly_sales['Date'].dt.to_timestamp()
    
    plt.figure()
    sns.lineplot(data=monthly_sales, x='Date', y='Total_Amount', marker='o', color='#2b5c8f', linewidth=2.5)
    plt.title('Monthly Sales Revenue Trend (2024 - 2025)', pad=15, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Total Sales Revenue ($)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sales_trend.png'), dpi=300)
    plt.close()
    
    # 2. Sales by Product Category (Bar Plot)
    print("Plotting: Sales by Product Category...")
    category_sales = df.groupby('Product_Category')['Total_Amount'].sum().reset_index().sort_values(by='Total_Amount', ascending=False)
    
    plt.figure()
    sns.barplot(data=category_sales, x='Product_Category', y='Total_Amount', palette='viridis')
    plt.title('Total Revenue by Product Category', pad=15, fontweight='bold')
    plt.xlabel('Product Category')
    plt.ylabel('Total Sales Revenue ($)')
    
    # Add values on top of bars
    for index, row in category_sales.iterrows():
        plt.text(index, row['Total_Amount'] + (row['Total_Amount'] * 0.01), 
                 f"${row['Total_Amount']:,.0f}", color='black', ha="center", fontsize=10)
                 
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'category_sales.png'), dpi=300)
    plt.close()
    
    # 3. Customer Demographics (Gender & Age Group Bar Plot)
    print("Plotting: Sales by Age Group and Gender...")
    # Pivot table to aggregate revenue by Age Group & Gender
    age_gender_sales = df.groupby(['Age_Group', 'Gender'], observed=False)['Total_Amount'].sum().reset_index()
    
    plt.figure()
    sns.barplot(data=age_gender_sales, x='Age_Group', y='Total_Amount', hue='Gender', palette='muted')
    plt.title('Sales Distribution by Age Group and Gender', pad=15, fontweight='bold')
    plt.xlabel('Age Group')
    plt.ylabel('Total Sales Revenue ($)')
    plt.legend(title='Gender')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'customer_demographics.png'), dpi=300)
    plt.close()
    
    # 4. Correlation Heatmap (Heatmap)
    print("Plotting: Correlation Matrix Heatmap...")
    numeric_cols = df[['Age', 'Quantity', 'Price_Per_Unit', 'Total_Amount']]
    corr_matrix = numeric_cols.corr()
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, vmin=-1, vmax=1)
    plt.title('Correlation Matrix Heatmap of Numeric Features', pad=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=300)
    plt.close()
    
    # 5. Sales by Store Location (Pie Chart)
    print("Plotting: Sales by Store Location (Pie Chart)...")
    location_sales = df.groupby('Store_Location')['Total_Amount'].sum().reset_index()
    
    plt.figure(figsize=(7, 7))
    plt.pie(location_sales['Total_Amount'], labels=location_sales['Store_Location'], 
            autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
    plt.title('Revenue Contribution by Store Location', pad=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'location_pie_chart.png'), dpi=300)
    plt.close()
    
    print(f"All visualizations saved successfully in: {output_dir}")
    print("="*50 + "\n")

if __name__ == "__main__":
    cleaned_file = os.path.join("data", "processed", "retail_sales_cleaned.csv")
    figures_dir = os.path.join("outputs", "figures")
    generate_plots(cleaned_file, figures_dir)

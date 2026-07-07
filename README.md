# Retail Store Sales Analysis and Prediction using Data Science Techniques

An interactive web-based data science project designed for MCA students, demonstrating data cleaning, exploratory analysis (EDA), visualization, and predictive modeling using Python, Streamlit, and Scikit-Learn.

---

## Features

1. **Interactive Web UI**: Built with Streamlit for a premium user experience.
2. **Custom CSV Upload**: Upload any custom transactional sales CSV dataset.
3. **Automated Preprocessing**: Cleans datasets in real-time, corrects date formats, removes outliers, imputes missing records, and downloads the cleaned CSV.
4. **Rich Visualizations**: Interactive Plotly charts showing monthly line trends, location pies, demographic breakdowns, and feature correlation heatmaps.
5. **Dynamic Machine Learning**: Fits a Linear Regression model live on the uploaded data, displaying metrics (MAE, RMSE, $R^2$) and actual vs. predicted sales lines.
6. **Result Interpretation**: Automatically extracts and explains regression coefficients to identify key sales drivers.

---

## Directory Structure

```
retail_sales_analysis/
├── data/
│   ├── raw/
│   │   └── retail_sales_raw.csv            # Automatically generated raw data (with noise/missing values)
│   └── processed/
│       └── retail_sales_cleaned.csv        # Cleaned and processed dataset
├── src/
│   ├── __init__.py                     # Marks directory as a Python package
│   ├── data_generation.py                  # Script to generate raw synthetic dataset
│   ├── data_preprocessing.py               # Data cleaning and feature engineering
│   ├── eda.py                              # Summary statistics and grouping analysis
│   ├── visualization.py                    # Generates and saves static charts
│   └── prediction.py                       # Trains, evaluates, and interprets Linear Regression
├── outputs/
│   ├── figures/                            # Directory for saved plots (.png format)
│   └── models/                             # Trained ML model and features (.pkl format)
├── app.py                                  # Core Streamlit Web Application (Frontend)
├── main.py                                 # Core CLI orchestrator to run the pipeline in console
├── retail_sales_analysis.ipynb              # Interactive Jupyter Notebook for Anaconda users
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation (this file)
└── project_report_template.md              # University-ready project report template
```

---

## Installation and Setup

1. **Open PowerShell or Terminal** and navigate to your project folder:
   ```bash
   cd retail_sales_analysis
   ```

2. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Project

### Option A: Launch the Web Application (Recommended Frontend)
Run the following command to launch the interactive browser dashboard:
```bash
streamlit run app.py
```
This will automatically open your web browser to `http://localhost:8501`. 
* **Uploader**: Drag and drop any custom retail CSV file.
* **Sample Data**: Check "Use Sample Dataset" to run instantly with the generated mock dataset.

### Option B: Run the Jupyter Notebook (Interactive Code)
If you prefer running inside Anaconda/Jupyter Notebook:
1. Open Anaconda Navigator and launch Jupyter Notebook.
2. Open `retail_sales_analysis.ipynb` and execute cells sequentially.

### Option C: Run in the Console (CLI Orchestrator)
Execute the console pipeline:
```bash
python main.py
```

---

## How to Write the Project Report
Use the provided template in `project_report_template.md`. You can copy the code explanations, screenshots of the Streamlit web app, interactive tables, and model coefficient metrics directly into the report pages.

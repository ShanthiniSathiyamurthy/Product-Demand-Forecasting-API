import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# --- STEP 1: LOAD REAL-TIME DATASET ---
# Using the Online Retail dataset (standard for demand forecasting)
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"

def load_and_process_data():
    print("--- Loading Product Sales Data ---")
    try:
        # Note: Requires 'openpyxl' for Excel files
        df = pd.read_excel(DATA_URL)
    except Exception as e:
        print(f"Direct fetch failed: {e}. Simulating retail demand data...")
        data = {
            'InvoiceDate': pd.to_datetime('2023-01-01') + pd.to_timedelta(np.random.randint(0, 365, 2000), unit='d'),
            'Quantity': np.random.randint(1, 100, 2000),
            'UnitPrice': np.random.uniform(1.0, 200.0, 2000),
            'StockCode': np.random.choice(['A', 'B', 'C', 'D'], 2000)
        }
        df = pd.DataFrame(data)

    # --- STEP 2: DATA CLEANING ---
    print("--- Cleaning Demand Data ---")
    df = df.dropna()
    # Filter out returns (negative quantity) and zero prices
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    
    # --- STEP 3: FEATURE ENGINEERING ---
    print("--- Engineering Forecasting Features ---")
    df['Month'] = df['InvoiceDate'].dt.month
    df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Save cleaned data for Power BI
    df.to_csv("cleaned_demand_data.csv", index=False)
    print("Cleaned data saved to 'cleaned_demand_data.csv'")
    return df

# --- STEP 4: MODEL TRAINING ---
def train_demand_model(df):
    print("--- Training Demand Forecasting AI ---")
    
    # We predict Quantity based on Price and Time features
    features = ['UnitPrice', 'Month', 'DayOfWeek', 'IsWeekend']
    X = df[features]
    y = df['Quantity']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Random Forest Regressor for non-linear demand patterns
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluation
    predictions = model.predict(X_test)
    print(f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"R2 Score (Variance Explained): {r2_score(y_test, predictions):.4f}")
    
    # Save model and features
    joblib.dump(model, "demand_model.pkl")
    joblib.dump(features, "demand_features.pkl")
    print("Demand Model and Features saved.")

if __name__ == "__main__":
    processed_df = load_and_process_data()
    train_demand_model(processed_df)
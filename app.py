from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load Model
try:
    model = joblib.load("demand_model.pkl")
    features = joblib.load("demand_features.pkl")
except:
    print("Error: Model files not found. Run demand_pipeline.py first.")

@app.route('/')
def home():
    return {
        "status": "online",
        "project": "Product Demand Forecasting API",
        "endpoints": {"predict": "/predict (POST)"}
    }

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Expecting: UnitPrice, Month, DayOfWeek, IsWeekend
        input_df = pd.DataFrame([data])
        
        # Align with training features
        input_ready = input_df.reindex(columns=features, fill_value=0)
        
        # Predict
        prediction = model.predict(input_ready)[0]

        return jsonify({
            "predicted_quantity": int(np.round(prediction)),
            "confidence_status": "high" if prediction > 10 else "stable",
            "status": "success"
        })
    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
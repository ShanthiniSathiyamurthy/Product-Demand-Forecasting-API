import pandas as pd
import joblib
import os
import time
from flask import Flask, render_template_string
import subprocess

app = Flask(__name__)

# Paths
MODEL_PATH = "demand_model.pkl"
DATA_PATH = "cleaned_demand_data.csv"
PIPELINE_SCRIPT = "demand_pipeline.py"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Demand AI Monitor</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #fcfdfd; padding: 50px; font-family: 'Segoe UI', sans-serif; }
        .card { border-radius: 20px; border: none; box-shadow: 0 10px 30px rgba(0,0,0,0.05); }
        .header { background: #2c3e50; color: white; padding: 30px; border-radius: 20px 20px 0 0; }
    </style>
</head>
<body>
    <div class="container">
        <div class="row justify-content-center">
            <div class="col-md-9">
                <div class="card">
                    <div class="header text-center">
                        <h2>📦 Product Demand Forecast Monitor</h2>
                    </div>
                    <div class="card-body p-5">
                        <div class="row text-center mb-4">
                            <div class="col-4">
                                <h6>Total Sales Logs</h6>
                                <h3>{{ row_count }}</h3>
                            </div>
                            <div class="col-4">
                                <h6>AI Accuracy</h6>
                                <h3 class="text-success">Active</h3>
                            </div>
                            <div class="col-4">
                                <h6>Last Model Update</h6>
                                <p style="font-size: 0.8rem;">{{ last_trained }}</p>
                            </div>
                        </div>
                        <div class="text-center mt-4">
                            <a href="/retrain" class="btn btn-dark btn-lg px-5">Refresh Inventory & Retrain AI</a>
                        </div>
                        {% if message %}
                        <div class="alert alert-info mt-4">{{ message }}</div>
                        {% endif %}
                    </div>
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""

def get_stats():
    stats = {
        "last_trained": time.ctime(os.path.getmtime(MODEL_PATH)) if os.path.exists(MODEL_PATH) else "Never",
        "row_count": 0,
        "message": None
    }
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        stats["row_count"] = len(df)
    return stats

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, **get_stats())

@app.route('/retrain')
def retrain():
    try:
        process = subprocess.run(["python", PIPELINE_SCRIPT], capture_output=True, text=True)
        msg = "Success: Demand forecasting model updated with latest sales data!" if process.returncode == 0 else f"Error: {process.stderr}"
    except Exception as e:
        msg = f"Exception: {str(e)}"
    
    stats = get_stats()
    stats["message"] = msg
    return render_template_string(HTML_TEMPLATE, **stats)

if __name__ == "__main__":
    app.run(port=5001, debug=True)
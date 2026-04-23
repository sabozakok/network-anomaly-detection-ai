import json
import os
import pickle
import sys

from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
ART_DIR = os.path.join(BASE_DIR, "artifacts")
MODEL_FILE = os.path.join(ART_DIR, "network_anomaly_model.pkl")
COLS_FILE = os.path.join(ART_DIR, "model_columns.json")
METRICS_FILE = os.path.join(ART_DIR, "metrics.json")

app = Flask(__name__)

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError("Model file not found. Run models/train_model.py first.")

with open(MODEL_FILE, "rb") as f:
    model = pickle.load(f)

with open(COLS_FILE, "r", encoding="utf-8") as f:
    model_columns = json.load(f)["columns"]

metrics = {}
if os.path.exists(METRICS_FILE):
    with open(METRICS_FILE, "r", encoding="utf-8") as f:
        metrics = json.load(f)

DEFAULT_SAMPLE = {
    "duration": 12.5,
    "src_bytes": 25000,
    "dst_bytes": 1800,
    "wrong_fragment": 0,
    "urgent": 0,
    "hot": 2,
    "num_failed_logins": 0,
    "logged_in": 1,
    "count": 40,
    "srv_count": 35,
    "serror_rate": 0.05,
    "srv_serror_rate": 0.07,
    "same_srv_rate": 0.82,
    "diff_srv_rate": 0.12,
    "dst_host_count": 130,
    "dst_host_srv_count": 95,
    "dst_host_same_srv_rate": 0.74,
    "dst_host_diff_srv_rate": 0.16,
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF"
}

def normalize_payload(payload):
    clean = {}
    for col in model_columns:
        val = payload.get(col, DEFAULT_SAMPLE.get(col))
        if col in ["protocol_type", "service", "flag"]:
            clean[col] = str(val)
        else:
            clean[col] = float(val)
    return clean

@app.route("/")
def home():
    return render_template("index.html", sample=DEFAULT_SAMPLE, metrics=metrics)

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

@app.route("/metrics")
def show_metrics():
    return jsonify(metrics)

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    row = normalize_payload(payload)
    import pandas as pd
    df = pd.DataFrame([row])
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])

    risk_level = "Low"
    if probability >= 0.75:
        risk_level = "High"
    elif probability >= 0.4:
        risk_level = "Medium"

    return jsonify({
        "prediction": prediction,
        "label": "Anomaly" if prediction == 1 else "Normal",
        "anomaly_probability": round(probability, 4),
        "risk_level": risk_level,
        "input": row
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)

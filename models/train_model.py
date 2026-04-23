import json
import os
import pickle
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "network_traffic.csv")
ART_DIR = os.path.join(BASE_DIR, "artifacts")
MODEL_FILE = os.path.join(ART_DIR, "network_anomaly_model.pkl")
COLS_FILE = os.path.join(ART_DIR, "model_columns.json")
METRICS_FILE = os.path.join(ART_DIR, "metrics.json")

os.makedirs(ART_DIR, exist_ok=True)

if not os.path.exists(DATA_FILE):
    print("Dataset not found. Run data/generate_network_data.py first.")
    sys.exit(1)

df = pd.read_csv(DATA_FILE)

target = "label"
X = df.drop(columns=[target])
y = df[target]

categorical_cols = ["protocol_type", "service", "flag"]
numeric_cols = [c for c in X.columns if c not in categorical_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numeric_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols),
    ]
)

model = RandomForestClassifier(
    n_estimators=240,
    max_depth=12,
    min_samples_split=8,
    min_samples_leaf=3,
    random_state=42,
    class_weight="balanced_subsample",
    n_jobs=-1,
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)

pred = pipeline.predict(X_test)
proba = pipeline.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
    "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    "classification_report": classification_report(y_test, pred, output_dict=True)
}

with open(MODEL_FILE, "wb") as f:
    pickle.dump(pipeline, f)

with open(COLS_FILE, "w", encoding="utf-8") as f:
    json.dump({"columns": list(X.columns)}, f, indent=2)

with open(METRICS_FILE, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("Training complete.")
print(json.dumps({
    "accuracy": metrics["accuracy"],
    "roc_auc": metrics["roc_auc"]
}, indent=2))
print(f"Model saved to: {MODEL_FILE}")

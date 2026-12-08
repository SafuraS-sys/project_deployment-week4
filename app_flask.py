import os
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "artifacts/titanic_rf_pipeline.joblib"))
model = joblib.load(MODEL_PATH)
SEX_MAP = {'female': 0, 'male': 1, 'f': 0, 'm': 1}


def normalize_sex(val):
    if val is None:
        return 1
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return int(val)
    key = str(val).strip().lower()
    if key in SEX_MAP:
        return SEX_MAP[key]
    try:
        num_val = int(float(key))
        return num_val
    except ValueError:
        return 1


def prepare_passenger_df(payload: dict) -> pd.DataFrame:
    row = dict(payload)
    sibsp = int(row.get("SibSp", 0))
    parch = int(row.get("Parch", 0))
    row["Pclass"] = int(row.get("Pclass", 3))
    row["SibSp"] = sibsp
    row["Parch"] = parch
    row["FamilySize"] = sibsp + parch + 1
    row["IsAlone"] = int(row["FamilySize"] == 1)
    row["Sex"] = normalize_sex(row.get("Sex"))
    return pd.DataFrame([row])


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_path": str(MODEL_PATH)}), 200


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    try:
        df_input = prepare_passenger_df(data)
        pred = int(model.predict(df_input)[0])
        prob_survived = float(model.predict_proba(df_input)[0][1])
        return jsonify(
            {
                "survived_prediction": pred,
                "survival_label": "Survived" if pred == 1 else "Did Not Survive",
                "survival_probability": round(prob_survived, 4),
            }
        ), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

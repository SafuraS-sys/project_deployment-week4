import os
from pathlib import Path
from typing import Optional, Union
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Titanic Survival Prediction API", version="1.0.0")

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "artifacts/titanic_rf_pipeline.joblib"))
model = joblib.load(MODEL_PATH)
SEX_MAP = {'female': 0, 'male': 1, 'f': 0, 'm': 1}


def normalize_sex(val: Optional[Union[str, int, float]]):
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


class PassengerInput(BaseModel):
    Pclass: int = Field(..., ge=1, le=3)
    Sex: Union[str, int, float]
    Age: Optional[float] = Field(default=None, ge=0, le=120)
    SibSp: int = Field(default=0, ge=0)
    Parch: int = Field(default=0, ge=0)
    Fare: Optional[float] = Field(default=None, ge=0)
    FamilySize: Optional[int] = Field(default=None, ge=1)
    IsAlone: Optional[int] = Field(default=None, ge=0, le=1)


def prepare_passenger_df(payload: PassengerInput) -> pd.DataFrame:
    row = payload.model_dump()
    fam_size = row["FamilySize"] if row.get("FamilySize") is not None else (row["SibSp"] + row["Parch"] + 1)
    is_alone = row["IsAlone"] if row.get("IsAlone") is not None else int(fam_size == 1)
    row["FamilySize"] = int(fam_size)
    row["IsAlone"] = int(is_alone)
    row["Sex"] = normalize_sex(row.get("Sex"))
    return pd.DataFrame([row])


@app.get("/health")
def health():
    return {"status": "ok", "model_path": str(MODEL_PATH)}


@app.post("/predict")
def predict(passenger: PassengerInput):
    try:
        df_input = prepare_passenger_df(passenger)
        pred = int(model.predict(df_input)[0])
        prob_survived = float(model.predict_proba(df_input)[0][1])
        return {
            "survived_prediction": pred,
            "survival_label": "Survived" if pred == 1 else "Did Not Survive",
            "survival_probability": round(prob_survived, 4),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

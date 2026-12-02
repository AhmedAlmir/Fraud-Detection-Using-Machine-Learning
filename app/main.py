"""
Fraud Detection API
===================
Run from the project root:   uvicorn app.main:app --reload
Swagger UI:                  http://127.0.0.1:8000/docs
"""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.features import add_features

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the pipeline and threshold ONCE at startup."""
    model_path = MODEL_DIR / "best_model.joblib"
    thr_path = MODEL_DIR / "threshold.json"
    if not model_path.exists() or not thr_path.exists():
        raise RuntimeError(f"Missing model files in {MODEL_DIR} "
                           "(need best_model.joblib and threshold.json)")
    state["pipeline"] = joblib.load(model_path)
    meta = json.loads(thr_path.read_text(encoding="utf-8"))
    state["threshold"] = float(meta["threshold"])
    state["model_name"] = meta.get("model", "unknown")
    yield
    state.clear()


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)

# Open CORS is fine for a demo / student project. Restrict allow_origins in production.
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class Transaction(BaseModel):
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(..., ge=0)
    oldbalanceOrg: float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    oldbalanceDest: float = Field(..., ge=0)
    newbalanceDest: float = Field(..., ge=0)

    model_config = ConfigDict(json_schema_extra={"example": {
        "type": "TRANSFER", "amount": 181.0,
        "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0}})


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model: str


def score(transactions: list[Transaction]) -> list[Prediction]:
    df = add_features(pd.DataFrame([t.model_dump() for t in transactions]))
    probs = state["pipeline"].predict_proba(df)[:, 1]
    return [Prediction(fraud_probability=round(float(p), 6),
                       is_fraud=bool(p >= state["threshold"]),
                       threshold=state["threshold"],
                       model=state["model_name"])
            for p in probs]


@app.get("/health")
def health():
    return {"status": "ok", "model": state.get("model_name"),
            "threshold": state.get("threshold")}


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction):
    try:
        return score([transaction])[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(request: BatchRequest):
    try:
        return score(request.transactions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

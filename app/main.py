"""FastAPI service for the Zomato order-intelligence platform.

Models are loaded ONCE at start-up from models/. Both saved pipelines start with src.features.build_features
(FunctionTransformer with the training-set restaurant counts inside), so serving uses exactly the training code path.
Run:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.support import SupportAssistant
from mlops.monitoring import METRICS, log_prediction
from src.features import CAT_COLS, NUM_COLS, REQUIRED_INPUT

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
STATE = {}


def _version(path, name):
    return f"{name}-{hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]}"


def load_models():
    STATE["eta"] = joblib.load(MODELS / "eta_pipeline.joblib")
    STATE["cancel"] = joblib.load(MODELS / "cancel_pipeline.joblib")
    info = json.load(open(MODELS / "cancel_threshold.json"))
    STATE["threshold"] = float(info["threshold"])
    STATE["eta_version"] = _version(MODELS / "eta_pipeline.joblib", "eta")
    STATE["cancel_version"] = _version(MODELS / "cancel_pipeline.joblib", "cancel")
    STATE["eta_model_type"] = type(STATE["eta"].steps[-1][1]).__name__
    STATE["cancel_model_type"] = type(STATE["cancel"].steps[-1][1]).__name__
    try:                                           # typical ETA error (CV RMSE of the chosen model) for the confidence score
        log = pd.read_csv(ROOT / "experiments" / "experiment_log.csv")
        STATE["eta_rmse"] = float(log.loc[log.run_id == "FINAL", "cv_rmse_mean"].iloc[0])
    except Exception:
        STATE["eta_rmse"] = None
    STATE["assistant"] = SupportAssistant()


@asynccontextmanager
async def lifespan(app):
    load_models()
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


class OrderIn(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(description="order time, YYYY-MM-DD HH:MM")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def _ts(cls, v):
        datetime.strptime(v, "%Y-%m-%d %H:%M")          # raises ValueError -> HTTP 422
        return v


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _frame(order):
    return pd.DataFrame([order.model_dump()])[REQUIRED_INPUT]


def _timed(endpoint, version, fn):
    t0 = time.perf_counter()
    try:
        result, prediction, confidence, flagged = fn()
    except Exception as e:
        METRICS.error()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__} while predicting")
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record(endpoint, ms, flagged)
    log_prediction(version, endpoint, prediction, confidence, ms)
    return result


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API: ETA, cancellation risk and support assistant."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": STATE["eta_model_type"], "version": STATE["eta_version"],
                               "file": "models/eta_pipeline.joblib"},
                       "cancel_risk": {"name": STATE["cancel_model_type"], "version": STATE["cancel_version"],
                                       "file": "models/cancel_pipeline.joblib", "threshold": STATE["threshold"]},
                       "support": {"ready": STATE["assistant"].ready, "retriever": STATE["assistant"].method,
                                   "similarity_threshold": STATE["assistant"].threshold}},
            "request_fields": REQUIRED_INPUT, "engineered_numeric_features": NUM_COLS,
            "engineered_categorical_features": CAT_COLS}


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta")
def predict_eta(order: OrderIn):
    def run():
        eta = float(STATE["eta"].predict(_frame(order))[0])
        rmse = STATE["eta_rmse"]
        conf = max(0.0, 1.0 - rmse / eta) if rmse and eta > 0 else None     # relative-precision score, not a probability
        return {"eta_minutes": eta, "model_version": STATE["eta_version"]}, round(eta, 2), conf, None
    return _timed("/predict/eta", STATE["eta_version"], run)


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderIn):
    def run():
        p = float(STATE["cancel"].predict_proba(_frame(order))[0, 1])
        flag = int(p >= STATE["threshold"])
        res = {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"],
               "model_version": STATE["cancel_version"]}
        return res, {"flag": flag, "probability": round(p, 4)}, (p if flag else 1 - p), flag
    return _timed("/predict/cancel-risk", STATE["cancel_version"], run)


@app.post("/support/ask")
def support_ask(body: AskIn):
    def run():
        res = STATE["assistant"].ask(body.question)
        sim = res["guardrails"].get("similarity")
        conf = sim if isinstance(sim, (int, float)) else None
        return res, {"refused": res["refused"], "sources": res["sources"]}, conf, None   # never log the question
    return _timed("/support/ask", "support-assistant-1", run)

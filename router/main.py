import hashlib
import json
import logging
import os
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from metrics.db import init_db, insert_request, update_label

mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_NAME = "delivery_time_model"
FEATURES = ["distance_km", "prep_time_min", "traffic_level", "is_rain", "items", "hour"]

# Which alias is "v2" for this rollout. Change to "bad-candidate" to test the bad model.
CANDIDATE_ALIAS = os.getenv("CANDIDATE_ALIAS", "candidate")

CONFIG_PATH = Path("rollout_config.json")
DEFAULT_CONFIG = {"mode": "shadow", "v2_percent": 0}   # safe default: nobody sees v2

app = FastAPI(title="Safe Model Rollout Router")
logger = logging.getLogger("router")
dropped_writes = 0
init_db()
v1 = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
v2 = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CANDIDATE_ALIAS}")


class PredictRequest(BaseModel):
    user_id: str
    distance_km: float
    prep_time_min: float
    traffic_level: int
    is_rain: int
    items: int
    hour: int
    actual: float | None = None     # true label, if known (for later accuracy checks)


class ConfigUpdate(BaseModel):
    mode: str            # "shadow", "canary" or "off"
    v2_percent: int      # 0 to 100


def read_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text())
    except Exception:
        return DEFAULT_CONFIG        # config problem must never break serving


def bucket(user_id: str) -> int:
    """Same user always lands in the same bucket 0-99."""
    return int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 100


@app.post("/predict")
def predict(req: PredictRequest):
    global dropped_writes
    cfg = read_config()
    x = pd.DataFrame([req.model_dump()])[FEATURES]
    b = bucket(req.user_id)
    use_v2 = cfg["mode"] == "canary" and b < cfg["v2_percent"]

    t0 = time.perf_counter()
    p1 = float(v1.predict(x)[0])
    lat1 = (time.perf_counter() - t0) * 1000

    p2, lat2 = None, None
    if use_v2 or cfg["mode"] == "shadow":
        try:
            t0 = time.perf_counter()
            p2 = float(v2.predict(x)[0])
            lat2 = (time.perf_counter() - t0) * 1000
        except Exception:
            logger.exception("v2 prediction failed")
            use_v2 = False            # fall back to v1 for this user

    served = "v2" if use_v2 else "v1"
    answer = p2 if use_v2 else p1

    try:
        rid = insert_request({
            "ts": time.time(), "user_id": req.user_id, "mode": cfg["mode"],
            "bucket": b, "served": served,
            "pred_v1": p1, "pred_v2": p2, "lat_v1_ms": lat1, "lat_v2_ms": lat2,
            "disagreement": abs(p1 - p2) if p2 is not None else None,
            "actual": req.actual,
            "distance_km": req.distance_km,
            "traffic_level": req.traffic_level,
            "is_rain": req.is_rain,
        })
    except Exception:
        logger.exception("metrics write failed")
        dropped_writes += 1
        rid = None

    return {"prediction_min": round(answer, 1), "served_by": served, "request_id": rid}


@app.get("/config")
def get_config():
    return read_config()


@app.get("/health")
def health():
    return {"dropped_writes": dropped_writes, "config": read_config()}


@app.post("/config")
def set_config(update: ConfigUpdate):
    cfg = {"mode": update.mode, "v2_percent": max(0, min(100, update.v2_percent))}
    CONFIG_PATH.write_text(json.dumps(cfg))
    return cfg


class LabelUpdate(BaseModel):
    request_id: int
    actual: float


@app.post("/label")
def add_label(body: LabelUpdate):
    update_label(body.request_id, body.actual)
    return {"ok": True}


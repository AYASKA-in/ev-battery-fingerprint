"""Minimal HTTP service for fleet capacity estimation (FastAPI).
Run:  SOH_BUNDLE=<bundle_dir> SOH_THRESHOLD_AH=38.25 uvicorn app:app --port 8000
POST /vehicles/{vehicle_id}/snippets   body: {"mileage_km": float, "snippet": [[8 floats] x 128]}  (channels: mean cell V, current, SOC,
       max cell V, min cell V, max temp, min temp, time s) -> estimate, reference, extrapolating estimate, rule state, 5,000 km fused value, flag
GET  /vehicles/{vehicle_id}            -> latest state
State is kept in memory per vehicle (O(300 x 8) floats); persist it externally for multi-instance deployments."""
import os, numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from soh_model import Bundle, FleetEstimator

bundle = Bundle.load(os.environ.get("SOH_BUNDLE", "bundle"))
thr = os.environ.get("SOH_THRESHOLD_AH")
fleet = FleetEstimator(bundle, threshold_ah=float(thr) if thr else None)
latest = {}
app = FastAPI(title="Fleet battery capacity estimation", version="0.1")

class Snippet(BaseModel):
    mileage_km: float = Field(ge=0)
    snippet: list[list[float]]

@app.post("/vehicles/{vehicle_id}/snippets")
def ingest(vehicle_id: str, s: Snippet):
    x = np.asarray(s.snippet, dtype=np.float32)
    if x.shape != (128, 8): raise HTTPException(422, f"snippet must be 128 x 8, got {x.shape}")
    last = latest.get(vehicle_id)
    if last and s.mileage_km < last["mileage"]: raise HTTPException(409, "snippets must arrive in mileage order")
    out, _ = fleet.ingest(vehicle_id, x, s.mileage_km); latest[vehicle_id] = out
    return out

@app.get("/vehicles/{vehicle_id}")
def state(vehicle_id: str):
    if vehicle_id not in latest: raise HTTPException(404, "unknown vehicle")
    return latest[vehicle_id]

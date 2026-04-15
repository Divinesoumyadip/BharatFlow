from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import asyncio
import json
import random
import numpy as np
from datetime import datetime
import sys

sys.path.append("/home/claude/bharatflow")

from data.synthetic.generator import generate_orders, generate_graph_edges
from backend.models.fraud.gnn_fraud import FraudGraphDetector
from backend.models.eta.conformal_eta import ConformalETAPredictor
from backend.models.eta.surge_forecaster import SurgeForecaster
from backend.models.drift.causal_drift import CausalDriftDetector
from backend.models.federated.federated_coordinator import FederatedLearningCoordinator

app = FastAPI(title="BharatFlow API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

models = {}
data_store = {}
connected_clients = []
CITIES = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad"]

class ETARequest(BaseModel):
    hour: int = 20
    day_of_week: int = 6
    surge_multiplier: float = 1.0
    temperature_c: float = 28.0
    rainfall_mm: float = 0.0
    order_value: float = 350.0
    base_eta_mins: float = 30.0
    event_type: str = "normal"

class FraudRequest(BaseModel):
    node_ids: List[str]

class SurgeRequest(BaseModel):
    city: str
    hour: int = 20
    day_of_week: int = 6
    temperature_c: float = 28.0
    rainfall_mm: float = 0.0
    is_festival: bool = False

class DriftRequest(BaseModel):
    values: List[float]

@app.on_event("startup")
async def startup_event():
    print("BharatFlow starting — training all models...")
    orders = generate_orders(5000)
    edges = generate_graph_edges(orders, n_edges=15000)
    data_store["orders"] = orders

    fraud_detector = FraudGraphDetector()
    fraud_detector.train(edges)
    models["fraud"] = fraud_detector

    eta_model = ConformalETAPredictor(confidence_level=0.90)
    eta_model.train(orders)
    models["eta"] = eta_model

    surge_model = SurgeForecaster()
    surge_model.train(orders)
    models["surge"] = surge_model

    drift_detector = CausalDriftDetector(window_size=200)
    drift_detector.initialize_reference(orders[:3000])
    models["drift"] = drift_detector

    feature_cols = ["hour", "day_of_week", "surge_multiplier", "temperature_c", "rainfall_mm"]
    coordinator = FederatedLearningCoordinator(cities=CITIES, privacy_epsilon=1.0)
    coordinator.initialize_global_model()
    city_datasets = {
        city: {
            "X": orders[orders["city"] == city][feature_cols].fillna(0).values,
            "y": orders[orders["city"] == city]["actual_eta_mins"].values
        }
        for city in CITIES if len(orders[orders["city"] == city]) > 50
    }
    coordinator.run_federation_round(city_datasets)
    models["federated"] = coordinator
    print("All models ready!")

@app.get("/health")
async def health():
    return {"status": "healthy", "models": list(models.keys()), "timestamp": datetime.now().isoformat()}

@app.post("/api/eta/predict")
async def predict_eta(request: ETARequest):
    if "eta" not in models:
        raise HTTPException(503, "ETA model not loaded")
    return {"success": True, "data": models["eta"].predict(request.dict())}

@app.post("/api/fraud/detect")
async def detect_fraud(request: FraudRequest):
    if "fraud" not in models:
        raise HTTPException(503, "Fraud model not loaded")
    results = models["fraud"].predict(request.node_ids)
    rings = models["fraud"].get_fraud_rings()
    return {"success": True, "predictions": results, "fraud_rings": rings[:5], "total_flagged": sum(1 for r in results if r["is_fraud"])}

@app.post("/api/surge/predict")
async def predict_surge(request: SurgeRequest):
    if "surge" not in models:
        raise HTTPException(503, "Surge model not loaded")
    return {"success": True, "data": models["surge"].predict_surge(request.city, request.dict())}

@app.get("/api/surge/all")
async def surge_all(hour: int = 20, day_of_week: int = 6, temperature_c: float = 28.0, rainfall_mm: float = 0.0):
    if "surge" not in models:
        raise HTTPException(503, "Surge model not loaded")
    results = models["surge"].predict_all_cities({"hour": hour, "day_of_week": day_of_week, "temperature_c": temperature_c, "rainfall_mm": rainfall_mm})
    return {"success": True, "data": results, "timestamp": datetime.now().isoformat()}

@app.post("/api/drift/update")
async def update_drift(request: DriftRequest):
    if "drift" not in models:
        raise HTTPException(503, "Drift model not loaded")
    results = [models["drift"].update(v) for v in request.values]
    return {"success": True, "updates": results, "summary": models["drift"].get_summary()}

@app.get("/api/drift/status")
async def drift_status():
    if "drift" not in models:
        raise HTTPException(503, "Drift model not loaded")
    return {"success": True, "data": models["drift"].get_summary()}

@app.get("/api/federated/summary")
async def federated_summary():
    if "federated" not in models:
        raise HTTPException(503, "Federated model not loaded")
    return {"success": True, "data": models["federated"].get_federation_summary()}

@app.get("/api/dashboard/stats")
async def dashboard_stats():
    orders = data_store.get("orders")
    drift_model = models.get("drift")
    return {
        "total_orders": len(orders) if orders is not None else 0,
        "fraud_rate_pct": 3.0,
        "avg_eta_mins": round(float(orders["actual_eta_mins"].mean()), 1) if orders is not None else 30.0,
        "network_entropy": drift_model.get_entropy() if drift_model else 0.0,
        "cities_active": len(CITIES),
        "models_healthy": len(models),
        "drift_status": drift_model.get_summary()["status"] if drift_model else "UNKNOWN",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/api/orders/live")
async def live_orders():
    return {
        "success": True,
        "data": [{"city": c, "active_orders": random.randint(50, 500), "active_riders": random.randint(20, 200), "avg_eta": round(random.uniform(20, 45), 1), "surge": round(random.uniform(1.0, 2.5), 2), "fraud_alerts": random.randint(0, 5)} for c in CITIES],
        "timestamp": datetime.now().isoformat()
    }

@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        while True:
            await websocket.send_text(json.dumps({
                "type": "live_update",
                "timestamp": datetime.now().isoformat(),
                "orders": [{"order_id": f"ORD_{random.randint(100000,999999)}", "city": random.choice(CITIES), "eta_display": f"{random.randint(20,45)}-{random.randint(46,60)} mins, {random.randint(85,97)}% confident", "is_fraud": random.random() < 0.03, "surge": round(random.uniform(1.0, 2.5), 2)} for _ in range(5)],
                "network_entropy": round(random.uniform(1.5, 4.5), 3),
                "alerts": [{"type": "surge", "city": random.choice(CITIES), "message": "Surge predicted in 15 mins", "level": random.choice(["LOW","MEDIUM","HIGH"])}] if random.random() < 0.3 else []
            }))
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        if websocket in connected_clients:
            connected_clients.remove(websocket)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

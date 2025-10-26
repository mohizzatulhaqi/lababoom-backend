from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware import Middleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import json
import os

# Path model 
MODEL_PATH = "model/lababoom_best_model.joblib"
FEATURE_PATH = "model/feature_columns.json"

# Load model & fitur 
model = joblib.load(MODEL_PATH)
with open(FEATURE_PATH) as f:
    feature_cols = json.load(f)["feature_columns"]

ROUND_UNIT = 1000  # pembulatan ke ribuan

# FastAPI app 
app = FastAPI(
    title="Revenue Prediction API",
    description="API prediksi omzet bulanan + insight otomatis",
    version="3.1"
)

# Konfigurasi CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Struktur input user 
class InputData(BaseModel):
    total_revenue: float
    promo_days: int
    event_days: int
    active_days: int
    rainy_days: int
    sunny_days: int

# Fungsi insight otomatis
def generate_insight(total_revenue, pred_next_revenue, promo_days, event_days, rainy_days, active_days):
    base = float(total_revenue) if total_revenue > 0 else 1.0
    pct = ((pred_next_revenue - total_revenue) / base) * 100.0
    direction = "naik" if pct > 0 else "turun"
    abs_change = abs(pct)

    reasons, suggestions = [], []
    if pct <= 0:
        suggestions.append("pertimbangkan menambah promo atau event")
    elif promo_days <= 2:
        suggestions.append("jika Anda menambahkan promo")

    if rainy_days and active_days:
        rainy_prop = float(rainy_days) / max(float(active_days), 1.0)
        if rainy_prop >= 0.3:
            reasons.append(f"karena cuaca hujan cukup sering ({rainy_days} hari)")

    reason_str = " " + " dan ".join(reasons) if reasons else " berdasarkan riwayat penjualan sebelumnya"
    suggestion_str = " " + " dan ".join(suggestions) if suggestions else ""
    return f"Omzet akan {direction} {abs_change:.1f}%{reason_str}{suggestion_str}."

# Endpoint utama
@app.post("/predict")
def predict(data: InputData):
    # Ubah input user ke dataframe (sementara)
    df = pd.DataFrame([data.dict()])

    # Tambahkan kolom kosong yang sesuai model
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    # Urutkan kolom sesuai model
    X = df[feature_cols].values

    # Prediksi
    pred = model.predict(X)[0]
    pred_rounded = (np.round(pred / ROUND_UNIT) * ROUND_UNIT).clip(min=0).astype(float)

    # Insight
    insight_text = generate_insight(
        total_revenue=data.total_revenue,
        pred_next_revenue=pred_rounded,
        promo_days=data.promo_days,
        event_days=data.event_days,
        rainy_days=data.rainy_days,
        active_days=data.active_days
    )

    return {
        "prediksi_revenue": f"Rp {pred_rounded:,.0f}".replace(",", "."),
        "insight": insight_text
    }

@app.get("/")
def home():
    return {"status": "ok", "message": "Revenue Prediction API aktif dengan insight otomatis"}

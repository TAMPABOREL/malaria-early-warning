
from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel
from backend.climate_fetcher import get_douala_climate
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.responses import StreamingResponse
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.lib import colors
import io
from datetime import datetime
from backend.email_alert import send_high_risk_alert
from dotenv import load_dotenv
load_dotenv()

import os


app = FastAPI(title="Epi-Sense API")

app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/dashboard", response_class=FileResponse)
def dashboard():
    return FileResponse("frontend/index.html")

# Load the trained model and helper files
model    = joblib.load("model/epi_sense_model.pkl")
le       = joblib.load("model/label_encoder.pkl")
features = joblib.load("model/features.pkl")

DOUALA_QUARTERS = {
    "Bonaberi":   {"lat": 4.0680, "lon": 9.6790, "risk_factor": 1.65, "note": "Low elevation, near water, poor drainage"},
    "Makepe":     {"lat": 4.0780, "lon": 9.7560, "risk_factor": 1.45, "note": "Repeatedly flood-affected"},
    "Bepanda":    {"lat": 4.0620, "lon": 9.7360, "risk_factor": 1.35, "note": "Low-lying, dense, poor drainage"},
    "Akwa":       {"lat": 4.0490, "lon": 9.7020, "risk_factor": 1.00, "note": "Commercial centre, better infrastructure"},
    "Deido":      {"lat": 4.0600, "lon": 9.7100, "risk_factor": 0.70, "note": "Older settlement, better drainage"},
    "Bonapriso":  {"lat": 4.0300, "lon": 9.7000, "risk_factor": 0.55, "note": "Higher, well-drained, planned area"},
}

def predict_for_quarter(base_climate: dict, risk_factor: float) -> dict:
    """
    Runs the real model on a quarter's climate, adjusted by its
    documented flood-based risk factor. Flood-prone quarters retain
    more standing water (higher effective rainfall and humidity),
    which drives mosquito breeding. The adjustment is stronger so
    that quarters separate realistically even in extreme weather.
    """
    adjusted = dict(base_climate)

    # How far this quarter departs from the city average
    # (risk_factor 1.0 = average; >1 = wetter/worse; <1 = drier/better)
    delta = risk_factor - 1.0

    # Rainfall: flood-prone quarters accumulate much more standing water.
    # We add a fixed flood offset on top of the multiplication so that
    # even in dry weeks the difference between quarters remains visible.
    flood_offset = delta * 45.0   # mm of extra/less standing water
    adjusted["rainfall_mm"]     = max(base_climate["rainfall_mm"] * risk_factor + flood_offset, 0)
    adjusted["rainfall_lag_2w"] = max(base_climate["rainfall_lag_2w"] * risk_factor + flood_offset, 0)
    adjusted["rainfall_lag_4w"] = max(base_climate["rainfall_lag_4w"] * risk_factor + flood_offset, 0)
    adjusted["rainfall_4w_avg"] = max(base_climate["rainfall_4w_avg"] * risk_factor + flood_offset, 0)

    # Humidity rises in flood-prone areas but is capped at 100%
    adjusted["humidity"]        = min(max(base_climate["humidity"] + delta * 12.0, 0), 100)
    adjusted["humidity_lag_2w"] = min(max(base_climate["humidity_lag_2w"] + delta * 12.0, 0), 100)
    adjusted["humidity_4w_avg"] = min(max(base_climate["humidity_4w_avg"] + delta * 12.0, 0), 100)

    input_df = pd.DataFrame([adjusted])[features]
    pred     = model.predict(input_df)[0]
    label    = le.inverse_transform([pred])[0]
    probs    = model.predict_proba(input_df)[0]

    prob_dict = {lbl: round(float(p), 3) for lbl, p in zip(le.classes_, probs)}
    return {"risk_level": label, "probabilities": prob_dict}

# Define the structure of the input data
class ClimateInput(BaseModel):
    rainfall_mm: float
    temp_max: float
    temp_min: float
    humidity: float
    month: int
    season: int
    rainfall_lag_2w: float
    rainfall_lag_4w: float
    temp_lag_2w: float
    humidity_lag_2w: float
    rainfall_4w_avg: float
    temp_4w_avg: float
    humidity_4w_avg: float


@app.get("/")
def read_root():
    return {"message": "Epi-Sense API is running!"}


@app.post("/predict")
def predict_risk(data: ClimateInput):
    # Convert input into a DataFrame with correct column order
    input_df = pd.DataFrame([data.dict()])
    input_df = input_df[features]

    # Make prediction
    prediction_encoded = model.predict(input_df)[0]
    prediction_label   = le.inverse_transform([prediction_encoded])[0]
    probabilities      = model.predict_proba(input_df)[0]

    return {
        "risk_level": prediction_label,
        "probabilities": {
            label: round(float(prob), 3)
            for label, prob in zip(le.classes_, probabilities)
        }
    }

@app.get("/predict/auto")
def predict_auto():
    # Automatically fetch this week's climate data for Douala
    climate_data = get_douala_climate()

    # Build input DataFrame
    input_df = pd.DataFrame([climate_data])
    input_df = input_df[features]

    # Make prediction
    prediction_encoded = model.predict(input_df)[0]
    prediction_label   = le.inverse_transform([prediction_encoded])[0]
    probabilities      = model.predict_proba(input_df)[0]

    return {
        "week":        "current",
        "location":    "Douala, Cameroon",
        "risk_level":  prediction_label,
        "probabilities": {
            label: round(float(prob), 3)
            for label, prob in zip(le.classes_, probabilities)
        },
        "climate_data_used": climate_data
    }

# ── Endpoint — per-quarter prediction for Douala ──────
@app.get("/predict/quarters")
def predict_quarters():
    # Fetch the city-wide climate once, then adjust per quarter
    base_climate = get_douala_climate()

    results = []
    for name, info in DOUALA_QUARTERS.items():
        pred = predict_for_quarter(base_climate, info["risk_factor"])
        results.append({
            "quarter":       name,
            "latitude":      info["lat"],
            "longitude":     info["lon"],
            "risk_level":    pred["risk_level"],
            "probabilities": pred["probabilities"],
            "local_factor":  info["risk_factor"],
            "note":          info["note"],
        })

    return {
        "city": "Douala, Cameroon",
        "based_on_climate": base_climate,
        "quarters": results,
    }

# ── Endpoint — per-quarter prediction from MANUAL data ─
@app.post("/predict/quarters/manual")
def predict_quarters_manual(data: ClimateInput):
    base_climate = data.dict()

    results = []
    for name, info in DOUALA_QUARTERS.items():
        pred = predict_for_quarter(base_climate, info["risk_factor"])
        results.append({
            "quarter":       name,
            "latitude":      info["lat"],
            "longitude":     info["lon"],
            "risk_level":    pred["risk_level"],
            "probabilities": pred["probabilities"],
            "local_factor":  info["risk_factor"],
            "note":          info["note"],
        })

    return {
        "city": "Douala, Cameroon",
        "based_on_climate": base_climate,
        "quarters": results,
    }

# ── Endpoint — explain a single prediction (XAI) ──────
@app.post("/predict/explain")
def predict_explain(data: ClimateInput):
    input_dict = data.dict()
    input_df = pd.DataFrame([input_dict])[features]

    # Make the prediction
    prediction_encoded = model.predict(input_df)[0]
    prediction_label   = le.inverse_transform([prediction_encoded])[0]
    probabilities      = model.predict_proba(input_df)[0]
    prob_dict = {lbl: round(float(p), 3) for lbl, p in zip(le.classes_, probabilities)}

    # Get the model's overall feature importances
    importances = model.feature_importances_

    # Friendly names for each feature
    friendly = {
        "rainfall_mm": "Rainfall this week",
        "temp_max": "Maximum temperature",
        "temp_min": "Minimum temperature",
        "humidity": "Humidity",
        "month": "Month of year",
        "season": "Season",
        "rainfall_lag_2w": "Rainfall 2 weeks ago",
        "rainfall_lag_4w": "Rainfall 4 weeks ago",
        "temp_lag_2w": "Temperature 2 weeks ago",
        "humidity_lag_2w": "Humidity 2 weeks ago",
        "rainfall_4w_avg": "Avg rainfall (4 weeks)",
        "temp_4w_avg": "Avg temperature (4 weeks)",
        "humidity_4w_avg": "Avg humidity (4 weeks)",
    }

    # Build the explanation: each feature's importance and its value
    explanation = []
    total = float(sum(importances))
    for feat, imp in zip(features, importances):
        explanation.append({
            "feature": friendly.get(feat, feat),
            "importance_percent": round(float(imp) / total * 100, 1),
            "value": round(float(input_dict[feat]), 1),
        })

    # Sort so the most important feature comes first
    explanation.sort(key=lambda x: x["importance_percent"], reverse=True)

    return {
        "risk_level": prediction_label,
        "probabilities": prob_dict,
        "explanation": explanation[:6],  # top 6 drivers
    }

# ── Endpoint — generate a PDF risk bulletin ───────────
@app.post("/report/pdf")
def generate_pdf(data: ClimateInput):
    input_dict = data.dict()
    input_df = pd.DataFrame([input_dict])[features]

    prediction_encoded = model.predict(input_df)[0]
    risk = le.inverse_transform([prediction_encoded])[0]
    probabilities = model.predict_proba(input_df)[0]
    prob_dict = {lbl: float(p) for lbl, p in zip(le.classes_, probabilities)}
    confidence = max(prob_dict.values()) * 100

    actions = {
        "High":   "Deploy health workers immediately. Distribute bed nets. Spray insecticide in breeding areas. Alert district health officers.",
        "Medium": "Monitor the situation closely this week. Put prevention teams on standby. Check mosquito breeding sites.",
        "Low":    "No immediate action required. Continue routine weekly surveillance.",
    }
    risk_colors = {"High": colors.HexColor("#C0392B"),
                   "Medium": colors.HexColor("#B9770E"),
                   "Low": colors.HexColor("#1E8449")}

    # Build the PDF in memory
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    # Header
    c.setFillColor(colors.HexColor("#1F3864"))
    c.rect(0, height - 3*cm, width, 3*cm, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(2*cm, height - 1.9*cm, "Epi-Sense Risk Bulletin")
    c.setFont("Helvetica", 11)
    c.drawString(2*cm, height - 2.5*cm, "Malaria Early Warning System - Douala, Cameroon")

    # Date
    c.setFillColor(colors.black)
    c.setFont("Helvetica", 10)
    c.drawString(2*cm, height - 4*cm, "Generated: " + datetime.now().strftime("%A, %d %B %Y at %H:%M"))

    # Risk level box
    c.setFillColor(risk_colors[risk])
    c.rect(2*cm, height - 7*cm, width - 4*cm, 2*cm, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 24)
    c.drawCentredString(width/2, height - 6.2*cm, risk.upper() + " RISK")
    c.setFont("Helvetica", 12)
    c.drawCentredString(width/2, height - 6.7*cm, "Model confidence: " + str(round(confidence, 1)) + "%")

    # Probabilities
    y = height - 8.5*cm
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(2*cm, y, "Risk Probabilities")
    y -= 0.8*cm
    c.setFont("Helvetica", 11)
    for lbl in ["High", "Medium", "Low"]:
        c.drawString(2.5*cm, y, lbl + ":  " + str(round(prob_dict.get(lbl, 0)*100, 1)) + "%")
        y -= 0.6*cm

    # Recommended action
    y -= 0.4*cm
    c.setFont("Helvetica-Bold", 13)
    c.drawString(2*cm, y, "Recommended Action")
    y -= 0.7*cm
    c.setFont("Helvetica", 11)
    # wrap the action text
    action_text = actions[risk]
    words = action_text.split()
    line = ""
    for word in words:
        if len(line + word) > 75:
            c.drawString(2.5*cm, y, line)
            y -= 0.55*cm
            line = ""
        line += word + " "
    if line:
        c.drawString(2.5*cm, y, line)

    # Footer
    c.setFont("Helvetica-Oblique", 9)
    c.setFillColor(colors.grey)
    c.drawCentredString(width/2, 1.5*cm, "Generated by Epi-Sense - IUC Douala Final Year Project 2025-2026")

    c.showPage()
    c.save()
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=epi_sense_bulletin.pdf"}
    )

# ── Endpoint — predict and send email alert if HIGH ───
@app.post("/predict/alert")
def predict_with_alert(data: ClimateInput):
    input_dict = data.dict()
    input_df = pd.DataFrame([input_dict])[features]

    # Make the prediction (same as always)
    prediction_encoded = model.predict(input_df)[0]
    risk = le.inverse_transform([prediction_encoded])[0]
    probabilities = model.predict_proba(input_df)[0]
    prob_dict = {lbl: round(float(p), 3) for lbl, p in zip(le.classes_, probabilities)}
    confidence = max(prob_dict.values()) * 100

    # Only send an alert if the risk is HIGH
    alert_result = None
    if risk == "High":
        alert_result = send_high_risk_alert(risk, confidence, input_dict)

    return {
        "risk_level": risk,
        "probabilities": prob_dict,
        "alert": alert_result
    }
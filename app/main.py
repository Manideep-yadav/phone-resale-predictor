"""
FastAPI backend for the smartphone resale price predictor.

Run from project root: uvicorn app.main:app --reload --port 8000
Then open http://localhost:8000
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "model.pkl"

app = FastAPI(title="Smartphone Resale Price Predictor")
app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "app" / "templates")

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
NUMERIC_FEATURES = bundle["numeric_features"]
CATEGORICAL_FEATURES = bundle["categorical_features"]


class PhoneInput(BaseModel):
    brand: str = Field(..., examples=["Apple"])
    tier: str = Field(..., examples=["Flagship"])
    condition: str = Field(..., examples=["Good"])
    ram_gb: int = Field(..., ge=2, le=32, examples=[8])
    storage_gb: int = Field(..., ge=16, le=1024, examples=[128])
    battery_mah: int = Field(..., ge=1000, le=8000, examples=[4500])
    screen_size: float = Field(..., ge=4.0, le=8.0, examples=[6.5])
    has_5g: int = Field(..., ge=0, le=1, examples=[1])
    months_since_release: int = Field(..., ge=0, le=120, examples=[18])
    original_price: int = Field(..., ge=1000, le=300000, examples=[60000])
    warranty_months_left: int = Field(..., ge=0, le=36, examples=[6])


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "best_model_name": bundle["best_model_name"]},
    )


@app.post("/predict")
def predict(payload: PhoneInput):
    row = pd.DataFrame([payload.model_dump()])
    row = row[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    prediction = pipeline.predict(row)[0]
    return {"predicted_resale_price": round(float(prediction), 2)}


@app.get("/model-info")
def model_info():
    return {
        "best_model": bundle["best_model_name"],
        "metrics": bundle["metrics"],
    }

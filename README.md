# 📱 Smartphone Resale Price Predictor

Predicts the resale value of a second-hand smartphone (like a Cashify/OLX
quote) based on specs, age, and condition — end-to-end, from model training
to a live web app.

## Problem

Resale platforms need to quote a fair price for a used phone the moment a
seller enters its details. This project trains a regression model on
brand, specs, age, and condition to predict that price, then serves it
through a FastAPI backend with a simple web form.

## Dataset

`data/generate_dataset.py` generates 6,000 synthetic listings with realistic
depreciation patterns (steep first-year drop, brand premium, condition
multiplier). The column schema matches what you'd get from a real scraped
OLX/Cashify dataset or a Kaggle used-phone dataset, so swapping in real data
later just means replacing `data/phone_resale_data.csv`.

**Features:** brand, tier (budget/mid-range/flagship), RAM, storage, battery
capacity, screen size, 5G support, months since release, original price,
condition, warranty months remaining.

**Target:** resale_price

## Model comparison

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Baseline: Linear Regression | 0.856 | 5,744 | 3,341 |
| Random Forest (tuned) | 0.977 | 2,304 | 1,094 |
| **XGBoost (tuned)** | **0.987** | **1,730** | **905** |

XGBoost was selected as the final model — it captures the non-linear
depreciation curve and brand/condition interactions far better than the
linear baseline, roughly halving the error of Random Forest.

## Project structure

```
phone-resale-predictor/
├── data/
│   ├── generate_dataset.py       # synthetic data generator
│   └── phone_resale_data.csv
├── model/
│   ├── train.py                  # trains + compares 3 models, saves best
│   ├── model.pkl                 # saved pipeline (preprocessing + model)
│   └── model_comparison.csv
├── app/
│   ├── main.py                   # FastAPI backend
│   ├── templates/index.html      # frontend form
│   └── static/style.css
├── requirements.txt
└── README.md
```

## Running it locally

```bash
pip install -r requirements.txt

# 1. Generate data (or replace with a real dataset with the same columns)
python3 data/generate_dataset.py

# 2. Train and compare models
python3 model/train.py

# 3. Run the app
uvicorn app.main:app --reload --port 8000
```

Then open `http://localhost:8000` — fill in the form and get an instant
resale price estimate.

## API

`POST /predict`

```json
{
  "brand": "Apple",
  "tier": "Flagship",
  "condition": "Good",
  "ram_gb": 8,
  "storage_gb": 128,
  "battery_mah": 4500,
  "screen_size": 6.5,
  "has_5g": 1,
  "months_since_release": 18,
  "original_price": 80000,
  "warranty_months_left": 6
}
```

Returns: `{"predicted_resale_price": 46192.84}`

## Next steps / possible extensions

- Swap in a real scraped OLX/Cashify dataset
- Add image-based condition grading (CV model classifying scratches/dents)
- Deploy to Render/Railway for a live demo link
- Add SHAP feature-importance plots to explain individual predictions

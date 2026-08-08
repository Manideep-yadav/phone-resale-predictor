"""
Trains and compares models for smartphone resale price prediction.

Run from project root: python3 model/train.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

DATA_PATH = "data/phone_resale_data.csv"
MODEL_PATH = "model/model.pkl"

NUMERIC_FEATURES = [
    "ram_gb",
    "storage_gb",
    "battery_mah",
    "screen_size",
    "has_5g",
    "months_since_release",
    "original_price",
    "warranty_months_left",
]
CATEGORICAL_FEATURES = ["brand", "tier", "condition"]
TARGET = "resale_price"


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"\n{name}")
    print(f"  R2   : {r2:.4f}")
    print(f"  RMSE : {rmse:,.0f}")
    print(f"  MAE  : {mae:,.0f}")
    return {"model": name, "r2": r2, "rmse": rmse, "mae": mae}


def main():
    X_train, X_test, y_train, y_test = load_data()
    preprocessor = build_preprocessor()

    results = []

    # 1. Baseline: Linear Regression
    baseline = Pipeline([("prep", preprocessor), ("reg", LinearRegression())])
    baseline.fit(X_train, y_train)
    results.append(evaluate("Baseline: Linear Regression", baseline, X_test, y_test))

    # 2. Random Forest (with light tuning)
    rf_pipeline = Pipeline([("prep", preprocessor), ("reg", RandomForestRegressor(random_state=42))])
    rf_grid = {
        "reg__n_estimators": [100, 200],
        "reg__max_depth": [10, 20, None],
    }
    rf_search = GridSearchCV(rf_pipeline, rf_grid, cv=3, scoring="r2", n_jobs=-1)
    rf_search.fit(X_train, y_train)
    results.append(evaluate("Random Forest (tuned)", rf_search.best_estimator_, X_test, y_test))
    print(f"  Best params: {rf_search.best_params_}")

    # 3. XGBoost
    xgb_pipeline = Pipeline(
        [("prep", preprocessor), ("reg", XGBRegressor(random_state=42, verbosity=0))]
    )
    xgb_grid = {
        "reg__n_estimators": [100, 200],
        "reg__max_depth": [4, 6],
        "reg__learning_rate": [0.05, 0.1],
    }
    xgb_search = GridSearchCV(xgb_pipeline, xgb_grid, cv=3, scoring="r2", n_jobs=-1)
    xgb_search.fit(X_train, y_train)
    results.append(evaluate("XGBoost (tuned)", xgb_search.best_estimator_, X_test, y_test))
    print(f"  Best params: {xgb_search.best_params_}")

    # Pick best model by R2
    best = max(results, key=lambda r: r["r2"])
    print(f"\n>>> Best model: {best['model']} (R2={best['r2']:.4f})")

    best_pipeline = {
        "Baseline: Linear Regression": baseline,
        "Random Forest (tuned)": rf_search.best_estimator_,
        "XGBoost (tuned)": xgb_search.best_estimator_,
    }[best["model"]]

    joblib.dump(
        {
            "pipeline": best_pipeline,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "metrics": results,
            "best_model_name": best["model"],
        },
        MODEL_PATH,
    )
    print(f"Saved best model -> {MODEL_PATH}")

    # Save comparison table for README
    comparison_df = pd.DataFrame(results)
    comparison_df.to_csv("model/model_comparison.csv", index=False)
    print("\nComparison table:")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()

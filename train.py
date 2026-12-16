import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBRegressor

from features import CarFeatures
from pricing import MODEL_PATH, ROOT, save_model

DATA_PATH = ROOT / "data" / "used_cars.csv"
METRICS_PATH = MODEL_PATH.with_name("metrics.json")
# A handful of multi-million-dollar listings would dominate every error score.
MAX_PRICE = 300_000


def read_data():
    cars = pd.read_csv(DATA_PATH)
    prices = cars.pop("price").str.replace(r"[$,]", "", regex=True).astype(float)
    in_scope = prices <= MAX_PRICE
    return cars[in_scope], prices[in_scope]


def split_data(cars, prices):
    return train_test_split(cars, prices, test_size=0.2, random_state=42)


def make_model(regressor):
    encode = ColumnTransformer([
        ("one_hot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         ["fuel_type", "transmission_clean", "brand_segment", "ext_col_clean", "int_col_clean"]),
        ("target", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=42)),
         ["brand", "model"]),
        ("scale", StandardScaler(), ["age", "milage", "horsepower", "engine_liters"]),
    ], remainder="passthrough")
    return make_pipeline(CarFeatures(), encode, regressor)


def train_models():
    X_train, X_test, y_train, y_test = split_data(*read_data())
    regressors = {
        "linear_regression": LinearRegression(),
        "random_forest": TransformedTargetRegressor(
            regressor=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "xgboost": XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    }
    scores = {}
    best = None
    for name, regressor in regressors.items():
        pipeline = make_model(regressor).fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        score = scores[name] = {
            "r2": r2_score(y_test, predicted),
            "mae": mean_absolute_error(y_test, predicted),
            "rmse": root_mean_squared_error(y_test, predicted),
        }
        print(f"{name:18} R² {score['r2']:.4f}  MAE ${score['mae']:,.2f}  RMSE ${score['rmse']:,.2f}")
        if best is None or score["mae"] < best["mae"]:
            best = {
                "pipeline": pipeline,
                "name": name,
                "mae": score["mae"],
                "choices": pipeline.named_steps["carfeatures"].choices_,
            }

    summary = {
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "random_state": 42,
        "max_price": MAX_PRICE,
        "selected_model": best["name"],
        "selection_metric": "mae",
        "models": scores,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_model(best)
    print(f"Saved {best['name']} to {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1_000_000:.2f} MB)")
    return best


if __name__ == "__main__":
    train_models()

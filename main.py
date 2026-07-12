import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# Suppress warnings
warnings.filterwarnings("ignore")

# Ensure price_prediction is in the Python path
app_dir = Path(__file__).resolve().parent
if str(app_dir) not in sys.path:
    sys.path.insert(0, str(app_dir))

from car_to_bepredicted import CarToBePredicted, car_to_predict  # type: ignore # noqa
from models.linear_regression import get_pipeline as get_lr_pipeline  # type: ignore # noqa
from models.random_forest import get_pipeline as get_rf_pipeline  # type: ignore # noqa
from models.xgboost import get_pipeline as get_xgb_pipeline  # type: ignore # noqa
from utils import get_app_root  # type: ignore # noqa

FEATURE_COLUMNS = [
    "brand",
    "model",
    "age",
    "milage",
    "fuel_type",
    "transmission_clean",
    "horsepower",
    "engine_liters",
    "clean_title",
    "brand_segment",
    "accident",
    "ext_col_clean",
    "int_col_clean",
]

def get_df() -> pd.DataFrame:
    """Loads the raw used cars dataset.

    Returns:
        A pandas DataFrame containing the raw data.
    """
    app_root = get_app_root()
    csv_path = app_root / "data" / "used_cars.csv"
    return pd.read_csv(csv_path)


def save_model(
    model_pipeline: Pipeline, filename: str = "car_price_model.joblib"
) -> None:
    """Saves the trained model pipeline to the models folder.

    Args:
        model_pipeline: The fitted Scikit-Learn Pipeline.
        filename: Target filename for the joblib file.
    """
    app_root = get_app_root()
    model_path = app_root / "models" / filename
    joblib.dump(model_pipeline, model_path)


def get_transformer() -> ColumnTransformer:
    """Constructs the preprocessor ColumnTransformer for the features.

    Returns:
        The ColumnTransformer object.
    """
    ohe = OneHotEncoder(
        drop="first", sparse_output=False, handle_unknown="ignore"
    )
    te = TargetEncoder(
        categories="auto",
        target_type="continuous",
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
    )

    transformer = ColumnTransformer(
        transformers=[
            (
                "one_hot",
                ohe,
                [
                    "fuel_type",
                    "transmission_clean",
                    "brand_segment",
                    "ext_col_clean",
                    "int_col_clean",
                ],
            ),
            ("target_enc", te, ["brand", "model"]),
            (
                "scaler",
                StandardScaler(),
                ["age", "milage", "horsepower", "engine_liters"],
            ),
        ],
        remainder="passthrough",
    )

    return transformer


def get_model_pipeline(
    model_name: str, transformer: ColumnTransformer
) -> tuple[Pipeline, str, str]:
    """Selects and constructs a model pipeline by name.

    Args:
        model_name: One of linear_regression, random_forest, or xgboost.
        transformer: The preprocessor ColumnTransformer.

    Returns:
        Tuple of (pipeline, display_name, model_key for filenames).
    """
    match model_name.lower():
        case "1" | "linear_regression" | "lr":
            return get_lr_pipeline(transformer), "Linear Regression", "linear_regression"
        case "2" | "random_forest" | "rf":
            return get_rf_pipeline(transformer), "Random Forest", "random_forest"
        case "3" | "xgboost" | "xgb":
            return get_xgb_pipeline(transformer), "XGBoost", "xgboost"
        case _:
            raise ValueError(
                f"Unknown model: {model_name}. Enter 1, 2, or 3."
            )


def prompt_model_choice() -> str:
    """Prompts the user to select a model via numeric input."""
    print("\nSelect a model:")
    print("  1 - Linear Regression")
    print("  2 - Random Forest")
    print("  3 - XGBoost")

    while True:
        choice = input("Enter your choice (1/2/3): ").strip()
        match choice:
            case "1" | "2" | "3":
                return choice
            case _:
                print("Invalid choice. Please enter 1, 2, or 3.")


def simplify_transmission(trans: Any) -> str:
    trans_str = str(trans).lower()
    if "manual" in trans_str or "m/t" in trans_str:
        return "Manual"
    if "cvt" in trans_str:
        return "CVT"
    return "Automatic"


def simplify_colour(colour: Any) -> str:
    colour_str = str(colour).lower()
    if "white" in colour_str:
        return "white"
    if "black" in colour_str:
        return "black"
    if "silver" in colour_str:
        return "silver"
    if "gray" in colour_str or "grey" in colour_str:
        return "gray"
    if "blue" in colour_str or "blu" in colour_str:
        return "blue"
    if "red" in colour_str:
        return "red"
    if "brown" in colour_str:
        return "brown"
    if "green" in colour_str:
        return "green"
    if "yellow" in colour_str:
        return "yellow"
    if "metallic" in colour_str:
        return "metallic"
    return colour_str


def parse_mileage(milage: Any) -> float:
    return float(
        str(milage).replace(" mi.", "").replace(",", "")
    )


def parse_accident(accident: Any) -> int:
    mapping = {
        "No accidents": 0,
        "At least 1 accident or damage reported": 1,
    }
    return int(mapping.get(str(accident), 0))


def parse_clean_title(clean_title: Any) -> int:
    return 1 if str(clean_title).strip() == "Yes" else 0


def parse_fuel_type(fuel_type: Any) -> str:
    fuel = str(fuel_type) if pd.notna(fuel_type) else "Electric"
    fuel = fuel.replace("\u2013", "Gasoline")
    if fuel == "not supported":
        return "Gasoline"
    return fuel


def extract_engine_features(
    engine: Any, horsepower_median: float, engine_liters_median: float
) -> tuple[float, float]:
    engine_str = str(engine)
    hp_match = pd.Series([engine_str]).str.extract(r"(\d+\.?\d*)\s*HP")
    liters_match = pd.Series([engine_str]).str.extract(
        r"(\d+\.?\d*)\s*(?:L|Liter)"
    )
    horsepower = float(hp_match.iloc[0, 0]) if pd.notna(hp_match.iloc[0, 0]) else horsepower_median
    engine_liters = (
        float(liters_match.iloc[0, 0])
        if pd.notna(liters_match.iloc[0, 0])
        else engine_liters_median
    )
    return horsepower, engine_liters


def build_cleaning_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Builds lookup tables and medians from a cleaned training dataframe."""
    brand_segment_lookup = {
        (brand, model): segment
        for (brand, model), segment in df.groupby(["brand", "model"])[
            "brand_segment"
        ]
        .first()
        .items()
    }

    top_ext_colors = set(
        df[~df["int_col"].isin(["other"])]["ext_col"]
        .value_counts()
        .index[:12]
    )
    top_int_colors = set(
        df[~df["int_col"].isin(["other"])]["int_col"]
        .value_counts()
        .index[:12]
    )

    return {
        "brand_segment_lookup": brand_segment_lookup,
        "top_ext_colors": top_ext_colors,
        "top_int_colors": top_int_colors,
        "horsepower_median": float(df["horsepower"].median()),
        "engine_liters_median": float(df["engine_liters"].median()),
    }


def clean_car_for_prediction(
    raw_car: dict[str, Any], stats: dict[str, Any]
) -> pd.DataFrame:
    """Cleans a single raw car dict into a 1-row feature DataFrame."""
    current_year = datetime.now().year
    brand = raw_car["brand"]
    model = raw_car["model"]

    ext_col = simplify_colour(
        str(raw_car.get("ext_col", "other")).lower().strip().replace("\u2013", "other")
    )
    int_col = simplify_colour(
        str(raw_car.get("int_col", "other")).lower().strip().replace("\u2013", "other")
    )

    horsepower, engine_liters = extract_engine_features(
        raw_car.get("engine", ""),
        stats["horsepower_median"],
        stats["engine_liters_median"],
    )

    brand_segment = stats["brand_segment_lookup"].get(
        (brand, model), "Mid-Range"
    )

    row = {
        "brand": brand,
        "model": model,
        "age": current_year - int(raw_car["model_year"]),
        "milage": parse_mileage(raw_car["milage"]),
        "fuel_type": parse_fuel_type(raw_car.get("fuel_type")),
        "transmission_clean": simplify_transmission(raw_car.get("transmission", "")),
        "horsepower": horsepower,
        "engine_liters": engine_liters,
        "clean_title": parse_clean_title(raw_car.get("clean_title")),
        "brand_segment": brand_segment,
        "accident": parse_accident(raw_car.get("accident")),
        "ext_col_clean": ext_col if ext_col in stats["top_ext_colors"] else "other",
        "int_col_clean": int_col if int_col in stats["top_int_colors"] else "other",
    }

    return pd.DataFrame([row])[FEATURE_COLUMNS]


def predict_car_price(
    model_pipeline: Pipeline, raw_car: dict[str, Any], stats: dict[str, Any]
) -> float:
    """Predicts price for a single raw car dict."""
    features = clean_car_for_prediction(raw_car, stats)
    return float(model_pipeline.predict(features)[0])


def data_cleaning_and_formatting(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans and formats the raw used cars DataFrame.

    Args:
        df: The raw input DataFrame.

    Returns:
        The cleaned and feature-engineered DataFrame.
    """
    df_copy = df.copy()
    current_year = datetime.now().year

    df_copy["milage"] = (
        df_copy["milage"]
        .str.replace(" mi.", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )
    df_copy["price"] = (
        df_copy["price"]
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )
    df_copy = df_copy.dropna(subset=["price"])
    df_copy["age"] = current_year - df_copy["model_year"]

    brand_price_df = (
        df_copy.groupby(["brand", "model"])["price"]
        .agg(count="count", average_price="mean")
        .sort_values(by="count", ascending=False)
        .reset_index()
    )

    q33 = brand_price_df["average_price"].quantile(0.33)
    q66 = brand_price_df["average_price"].quantile(0.66)

    def categorize_brand(price: float) -> str:
        if price <= q33:
            return "Budget"
        if price <= q66:
            return "Mid-Range"
        return "Luxury"

    brand_price_df["brand_segment"] = brand_price_df["average_price"].apply(
        categorize_brand
    )
    df_copy = df_copy.merge(
        brand_price_df[["brand", "model", "brand_segment"]],
        on=["brand", "model"],
        how="left",
    )

    df_copy["accident"] = df_copy["accident"].map(
        {
            "No accidents": 0,
            "At least 1 accident or damage reported": 1,
        }
    )
    df_copy["accident"] = df_copy["accident"].fillna(0).astype(int)

    df_copy["fuel_type"] = df_copy["fuel_type"].fillna("Electric")
    df_copy["fuel_type"] = df_copy["fuel_type"].replace(
        "not supported", "Gasoline"
    )
    df_copy["fuel_type"] = df_copy["fuel_type"].replace("\u2013", "Gasoline")

    df_copy["clean_title"] = (
        df_copy["clean_title"].map({"Yes": 1}).fillna(0).astype(int)
    )

    df_copy["transmission_clean"] = df_copy["transmission"].apply(
        simplify_transmission
    )

    df_copy["horsepower"] = (
        df_copy["engine"].str.extract(r"(\d+\.?\d*)\s*HP").astype(float)
    )
    df_copy["engine_liters"] = (
        df_copy["engine"].str.extract(r"(\d+\.?\d*)\s*(?:L|Liter)").astype(float)
    )

    df_copy["horsepower"] = df_copy["horsepower"].fillna(
        df_copy["horsepower"].median()
    )
    df_copy["engine_liters"] = df_copy["engine_liters"].fillna(
        df_copy["engine_liters"].median()
    )

    df_copy["ext_col"] = df_copy["ext_col"].str.lower().str.strip()
    df_copy["int_col"] = df_copy["int_col"].str.lower().str.strip()

    df_copy["ext_col"] = df_copy["ext_col"].replace("\u2013", "other")
    df_copy["int_col"] = df_copy["int_col"].replace("\u2013", "other")

    df_copy["ext_col"] = df_copy["ext_col"].apply(simplify_colour)
    df_copy["int_col"] = df_copy["int_col"].apply(simplify_colour)

    top_ext_colors = (
        df_copy[~df_copy["int_col"].isin(["other"])]["ext_col"]
        .value_counts()
        .index[:12]
    )
    top_int_col = (
        df_copy[~df_copy["int_col"].isin(["other"])]["int_col"]
        .value_counts()
        .index[:12]
    )

    df_copy["ext_col_clean"] = df_copy["ext_col"].apply(
        lambda x: x if x in top_ext_colors else "other"
    )
    df_copy["int_col_clean"] = df_copy["int_col"].apply(
        lambda x: x if x in top_int_col else "other"
    )

    return df_copy


def main(car: CarToBePredicted) -> None:
    """Executes the complete price prediction modeling pipeline."""
    raw_df = get_df()
    df = data_cleaning_and_formatting(raw_df)

    df = df[df["price"] <= 300000]

    cleaning_stats = build_cleaning_stats(df)

    X = df[FEATURE_COLUMNS]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_choice = prompt_model_choice()
    transformer = get_transformer()
    model_pipeline, model_display_name, model_key = get_model_pipeline(
        model_choice, transformer
    )
    model_pipeline.fit(X_train, y_train)

    y_pred = model_pipeline.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    print(f"\n--- {model_display_name} Performance ---")
    print(f"R2 Score: {r2:.4f}")
    print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")

    predicted_price = predict_car_price(
        model_pipeline, car.to_dict(), cleaning_stats
    )
    print("\n--- Car Price Prediction ---")
    print(f"{car.brand} {car.model} ({car.model_year})")
    print(f"Predicted Price: ${predicted_price:,.2f}")

    comparison_df = pd.DataFrame(
        {"Actual Price": y_test.values, "Predicted Price": y_pred}
    )
    comparison_df["Error Amount"] = (
        comparison_df["Predicted Price"] - comparison_df["Actual Price"]
    )

    print("\nSample Predictions Comparison:")
    print(comparison_df.head(10).round(2))

    save_model(model_pipeline, filename=f"{model_key}_model.joblib")


if __name__ == "__main__":
    main(car_to_predict)

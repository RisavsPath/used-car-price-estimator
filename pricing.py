import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd

from features import ACCIDENT_REPORTED

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "car_price_model.joblib"


def save_model(artifact):
    with NamedTemporaryFile(dir=MODEL_PATH.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        joblib.dump(artifact, temporary, compress=3)
        temporary.replace(MODEL_PATH)
    finally:
        temporary.unlink(missing_ok=True)


def load_model():
    return joblib.load(MODEL_PATH)


def number(value, label, optional=False):
    value = str(value).strip().replace(",", "")
    if optional and not value:
        return None
    try:
        result = float(value)
    except ValueError:
        result = math.nan
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Enter a non-negative number for {label}.")
    return result


def raw_car(choices, *, brand, model, year, mileage, fuel, transmission,
            exterior="other", interior="other", horsepower="", engine_liters="",
            accident=False, clean_title=False):
    brand, model = brand.strip(), model.strip()
    if not brand or not model:
        raise ValueError("Enter both a brand and a model.")
    earliest, latest = choices["year_range"]
    try:
        model_year = int(str(year).strip())
    except ValueError:
        raise ValueError("Enter a whole number for the model year.") from None
    if not earliest <= model_year <= latest:
        raise ValueError(f"Enter a model year between {earliest} and {latest}.")

    def choice(field, value, label):
        options = choices[field]
        for option in options:
            if option.casefold() == value.strip().casefold():
                return option
        raise ValueError(f"Choose {label} from {', '.join(options)}.")

    miles = number(mileage, "mileage")
    hp = number(horsepower, "horsepower", optional=True)
    litres = number(engine_liters, "engine litres", optional=True)
    engine = " ".join(f"{value:f}{unit}" for value, unit in [(hp, "HP"), (litres, "L")]
                      if value is not None)
    return {
        "brand": brand,
        "model": model,
        "model_year": model_year,
        "milage": miles,
        "fuel_type": choice("fuel_type", fuel, "a fuel type"),
        "transmission": choice("transmission", transmission, "a transmission"),
        "ext_col": exterior,
        "int_col": interior,
        "engine": engine,
        "accident": ACCIDENT_REPORTED if accident else "None reported",
        "clean_title": "Yes" if clean_title else "No",
    }


def predict_price(artifact, **inputs):
    car = raw_car(artifact["choices"], **inputs)
    return float(artifact["pipeline"].predict(pd.DataFrame([car]))[0])

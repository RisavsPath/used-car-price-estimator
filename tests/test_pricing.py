import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from features import CarFeatures
from pricing import predict_price, raw_car
from train import make_model, read_data, split_data


CAR = {
    "brand": "Toyota", "model": "Camry LE", "year": "2020", "mileage": "45,000",
    "fuel": "Gasoline", "transmission": "Automatic", "exterior": "Silver",
    "interior": "Black", "horsepower": "203", "engine_liters": "2.5", "clean_title": True,
}


@pytest.fixture(scope="module")
def data():
    return read_data()


@pytest.fixture(scope="module")
def artifact(data):
    X_train, _, y_train, _ = split_data(*data)
    pipeline = make_model(LinearRegression()).fit(X_train, y_train)
    return {"pipeline": pipeline, "choices": pipeline.named_steps["carfeatures"].choices_}


def test_held_out_prices_do_not_change_features(data, artifact):
    cars, prices = data
    train, test, _, _ = split_data(cars, prices)
    changed = prices.copy()
    changed.loc[test.index] *= 100
    changed_train, changed_test, changed_y, _ = split_data(cars, changed)
    original_features = artifact["pipeline"][:-1]
    changed_features = make_model(LinearRegression())[:-1].fit(changed_train, changed_y)
    for original_rows, changed_rows in [(train, changed_train), (test, changed_test)]:
        pd.testing.assert_index_equal(original_rows.index, changed_rows.index)
        assert original_features.transform(original_rows) == pytest.approx(
            changed_features.transform(changed_rows)
        )


def test_training_segments_exclude_the_rows_own_prices(data):
    cars, prices = data
    unique = ~cars.duplicated(["brand", "model"], keep=False)
    rows = cars.loc[unique].head(20)
    cleaner = CarFeatures()
    training = cleaner.fit_transform(rows, prices.loc[rows.index])
    assert training["brand_segment"].eq("Mid-Range").all()
    assert cleaner.transform(rows)["brand_segment"].ne("Mid-Range").any()


def test_single_prediction_matches_batch(artifact):
    first = raw_car(artifact["choices"], **CAR)
    second = raw_car(artifact["choices"], **(CAR | {"mileage": "22,000", "exterior": "Pearl White"}))
    expected = artifact["pipeline"].predict(pd.DataFrame([first, second]))[0]
    assert predict_price(artifact, **CAR) == pytest.approx(expected)


def test_unseen_brand_uses_mid_range_segment(artifact):
    inputs = CAR | {"brand": "Unseen Brand", "model": "Unseen Model"}
    row = raw_car(artifact["choices"], **inputs)
    cleaner = artifact["pipeline"].named_steps["carfeatures"]
    assert cleaner.transform(pd.DataFrame([row]))["brand_segment"].iat[0] == "Mid-Range"
    assert predict_price(artifact, **inputs) > 0


@pytest.mark.parametrize(("inputs", "message"), [
    ({"brand": " "}, "brand and a model"),
    ({"year": "2020.5"}, "whole number"),
    ({"year": "2099"}, "model year between"),
    ({"mileage": "-1"}, "non-negative number for mileage"),
    ({"horsepower": "NaN"}, "non-negative number for horsepower"),
    ({"engine_liters": "invalid"}, "non-negative number for engine litres"),
    ({"fuel": "invalid"}, "Choose a fuel type"),
])
def test_bad_input_is_rejected(artifact, inputs, message):
    with pytest.raises(ValueError, match=message):
        predict_price(artifact, **(CAR | inputs))

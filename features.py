from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted

ENGINE_FIELDS = {"horsepower": r"(\d+\.?\d*)\s*HP", "engine_liters": r"(\d+\.?\d*)\s*L"}
COLOUR_FIELDS = {"ext_col": "ext_col_clean", "int_col": "int_col_clean"}
SEGMENT_DEFAULT = "Mid-Range"
ACCIDENT_REPORTED = "At least 1 accident or damage reported"


def simplify_colour(value):
    for colour, aliases in (
        ("white", ("white",)), ("black", ("black",)), ("silver", ("silver",)),
        ("gray", ("gray", "grey")), ("blue", ("blu",)), ("red", ("red",)),
        ("brown", ("brown",)), ("green", ("green",)), ("yellow", ("yellow",)),
        ("metallic", ("metallic",)),
    ):
        if any(alias in value for alias in aliases):
            return colour
    return value


def clean_fields(cars):
    transmission = cars["transmission"].str.lower()
    fields = cars[["brand", "model"]].copy()
    fields["model_year"] = pd.to_numeric(cars["model_year"])
    fields["milage"] = pd.to_numeric(
        cars["milage"].astype(str).str.replace(r"[,]| mi\.$", "", regex=True)
    )
    fields["fuel_type"] = cars["fuel_type"].replace(
        {"–": "Unknown", "not supported": "Unknown"}
    ).fillna("Unknown")
    fields["transmission_clean"] = "Automatic"
    fields.loc[transmission.str.contains("cvt", na=False), "transmission_clean"] = "CVT"
    fields.loc[transmission.str.contains("manual|m/t", na=False), "transmission_clean"] = "Manual"
    for name, pattern in ENGINE_FIELDS.items():
        fields[name] = cars["engine"].str.extract(pattern, expand=False).astype(float)
    for name in COLOUR_FIELDS:
        fields[name] = (
            cars[name].fillna("other").str.strip().str.lower()
            .replace("–", "other").map(simplify_colour)
        )
    fields["accident"] = cars["accident"].eq(ACCIDENT_REPORTED).fillna(False).astype(int)
    fields["clean_title"] = cars["clean_title"].eq("Yes").fillna(False).astype(int)
    return fields


def learn_segments(fields, prices):
    averages = fields[["brand", "model"]].assign(price=list(prices)).groupby(
        ["brand", "model"]
    )["price"].mean()
    low, high = averages.quantile([0.33, 0.66])
    segments = pd.Series(SEGMENT_DEFAULT, index=averages.index)
    segments.loc[averages <= low] = "Budget"
    segments.loc[averages > high] = "Luxury"
    return segments


def lookup_segments(fields, segments):
    keys = pd.MultiIndex.from_frame(fields[["brand", "model"]])
    return segments.reindex(keys, fill_value=SEGMENT_DEFAULT).to_numpy()


class CarFeatures(TransformerMixin, BaseEstimator):
    def _fit_fields(self, fields, y):
        self.reference_year_ = datetime.now().year
        self.engine_medians_ = fields[list(ENGINE_FIELDS)].median().fillna(0)
        with_interior = fields.loc[fields["int_col"] != "other"]
        self.top_colours_ = {
            name: with_interior[name].value_counts().head(12).index.tolist()
            for name in COLOUR_FIELDS
        }
        self.segments_ = learn_segments(fields, y)
        self.choices_ = {
            "brand_models": {
                brand: sorted(group["model"].unique())
                for brand, group in fields.groupby("brand")
            },
            "fuel_type": sorted(fields["fuel_type"].unique()),
            "transmission": sorted(fields["transmission_clean"].unique()),
            **{name: sorted(set(colours) | {"other"})
               for name, colours in self.top_colours_.items()},
            "year_range": (int(fields["model_year"].min()), int(fields["model_year"].max())),
        }

    def _transform_fields(self, fields, segments):
        fields["age"] = self.reference_year_ - fields.pop("model_year")
        fields[list(ENGINE_FIELDS)] = fields[list(ENGINE_FIELDS)].fillna(self.engine_medians_)
        for name, cleaned in COLOUR_FIELDS.items():
            colours = fields.pop(name)
            fields[cleaned] = colours.where(colours.isin(self.top_colours_[name]), "other")
        fields["brand_segment"] = segments
        return fields

    def fit(self, X, y):
        self._fit_fields(clean_fields(X), y)
        return self

    def transform(self, X):
        check_is_fitted(self, "segments_")
        fields = clean_fields(X)
        return self._transform_fields(fields, lookup_segments(fields, self.segments_))

    def fit_transform(self, X, y=None):
        fields = clean_fields(X)
        prices = np.asarray(y)
        self._fit_fields(fields, prices)
        # Each training row gets a segment learned without the prices in its fold.
        segments = pd.Series(SEGMENT_DEFAULT, index=X.index)
        for train, fold in KFold(5, shuffle=True, random_state=42).split(fields):
            learned = learn_segments(fields.iloc[train], prices[train])
            segments.iloc[fold] = lookup_segments(fields.iloc[fold], learned)
        return self._transform_fields(fields, segments.to_numpy())

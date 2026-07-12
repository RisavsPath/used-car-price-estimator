from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb


def get_pipeline(transformer: ColumnTransformer) -> Pipeline:
    """Constructs a Scikit-Learn Pipeline combining a ColumnTransformer preprocessor

    and an XGBoost Regressor.

    Args:
        transformer: The preprocessor ColumnTransformer.

    Returns:
        The constructed Scikit-Learn Pipeline.
    """
    return Pipeline(
        steps=[
            ("preprocessor", transformer),
            (
                "regressor",
                xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            ),
        ]
    )

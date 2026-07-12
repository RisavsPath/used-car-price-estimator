import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


def get_pipeline(transformer: ColumnTransformer) -> Pipeline:
    """Constructs a Scikit-Learn Pipeline combining a ColumnTransformer preprocessor
    and a Random Forest Regressor wrapped with a log-transform on the target.

    Args:
        transformer: The preprocessor ColumnTransformer.

    Returns:
        The constructed Scikit-Learn Pipeline.
    """
    rf_regressor = RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )

    log_regressor = TransformedTargetRegressor(
        regressor=rf_regressor,
        func=np.log1p,
        inverse_func=np.expm1
    )

    return Pipeline(
        steps=[
            ("preprocessor", transformer),
            ("regressor", log_regressor),
        ]
    )

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression


def get_pipeline(transformer: ColumnTransformer) -> Pipeline:
    """Constructs a Scikit-Learn Pipeline combining a ColumnTransformer preprocessor

    and a Linear Regression model.

    Args:
        transformer: The preprocessor ColumnTransformer.

    Returns:
        The constructed Scikit-Learn Pipeline.
    """
    return Pipeline(
        steps=[
            ("preprocessor", transformer),
            ("regressor", LinearRegression()),
        ]
    )

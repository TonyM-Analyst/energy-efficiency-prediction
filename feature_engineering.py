import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


def add_engineered_features(
    features: pd.DataFrame
) -> pd.DataFrame:
    """
    Create additional features from architectural
    characteristics without modifying the input data.
    """

    engineered = features.copy()

    engineered["roof_ratio"] = (
        engineered["roof_area"]
        / engineered["surface_area"]
    )

    engineered["glazing_height_interaction"] = (
        engineered["glazing_area"]
        * engineered["overall_height"]
    )

    engineered["compactness_squared"] = (
        engineered["relative_compactness"] ** 2
    )

    return engineered

def create_feature_model(
    use_engineered_features: bool = False
) -> Pipeline:
    """
    Create a regression pipeline with categorical
    encoding and optional derived features.
    """

    numerical_features = [
        "relative_compactness",
        "surface_area",
        "wall_area",
        "roof_area",
        "overall_height",
        "glazing_area"
    ]

    categorical_features = [
        "orientation",
        "glazing_distribution"
    ]

    if use_engineered_features:
        numerical_features.extend([
            "roof_ratio",
            "glazing_height_interaction",
            "compactness_squared"
        ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                "passthrough",
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                ),
                categorical_features
            )
        ]
    )

    steps = []

    if use_engineered_features:
        numerical_features.remove("wall_area")
        steps.append((
            "feature_engineering",
            FunctionTransformer(
                add_engineered_features
            )
        ))

    steps.extend([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression())
    ])

    return Pipeline(steps)
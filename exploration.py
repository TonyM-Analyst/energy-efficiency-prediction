import pandas as pd


def explore_dataset(
    features: pd.DataFrame, 
    target: pd.Series
) -> None:
    """
    Explore the training dataset to identify
    potential feature engineering opportunities.
    """
    
    geometry_difference = (
    features["surface_area"]
    - features["wall_area"]
    - 2 * features["roof_area"]
    )

    print("\nMaximum geometry difference:")
    print(geometry_difference.abs().max())

    print("\nFeature data types:")
    print(features.dtypes)

    print("\nUnique values per feature:")
    print(features.nunique())

    print("\nDuplicate feature observations:")
    print(features.duplicated().sum())

    continuous_features = features.drop(
        columns=["orientation", "glazing_distribution"]
    )

    analysis_data = pd.concat(
        [continuous_features, target],
        axis=1
    )

    correlations = analysis_data.corr()

    print("\nCorrelation with heating load:")
    print(
        correlations["heating_load"]
        .drop("heating_load")
        .sort_values(ascending=False)
    )
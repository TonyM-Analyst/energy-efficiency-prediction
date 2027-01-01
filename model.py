import pandas as pd
from sklearn.linear_model import LinearRegression

def train_model(
    features: pd.DataFrame, 
    target: pd.Series
) -> LinearRegression:
    """
    Train a linear regression model on the provided features and target.

    Args:
        features (pd.DataFrame): The input features for training.
        target (pd.Series): The target variable for training.

    Returns:
        LinearRegression: The trained linear regression model.
    """
    model = LinearRegression()
    model.fit(features, target)
    return model
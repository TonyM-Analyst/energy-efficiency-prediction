import pandas as pd
from sklearn.model_selection import KFold, cross_validate


def evaluate_model(
    model,
    features: pd.DataFrame,
    target: pd.Series
) -> None:
    """
    Evaluate a regression model using five-fold
    cross-validation.
    """

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_validate(
        model,
        features,
        target,
        cv=cv,
        scoring={
            "r2": "r2",
            "mse": "neg_mean_squared_error",
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error"
        }
    )

    print("\nCross-Validation Results:")
    print(f"Mean R-squared: {scores['test_r2'].mean():.4f}")
    print(f"Mean MSE: {-scores['test_mse'].mean():.4f}")
    print(f"Mean RMSE: {-scores['test_rmse'].mean():.4f}")
    print(f"Mean MAE: {-scores['test_mae'].mean():.4f}")
    print(f"RMSE Std Dev: {scores['test_rmse'].std():.4f}")
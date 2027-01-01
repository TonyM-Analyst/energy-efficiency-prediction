from pathlib import Path

from sklearn.model_selection import train_test_split

from data_loader import load_dataset
from evaluation import evaluate_model
from exploration import explore_dataset
from feature_engineering import create_feature_model
from model import train_model


def main():
    file_path = (
        Path(__file__).resolve().parent
        / "data"
        / "ENB2012_data.xlsx"
    )

    dataset = load_dataset(file_path)
    print(dataset.columns.tolist())

    X = dataset.drop(
        columns=["heating_load", "cooling_load"]
    )

    y = dataset["heating_load"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("Energy Efficiency Dataset:")
    print(f"Total observations: {len(dataset)}")
    print(f"Training observations: {len(X_train)}")
    print(f"Testing observations: {len(X_test)}")
    print(f"Number of features: {X.shape[1]}")

    explore_dataset(X_train, y_train)
    
    print("\n--- Baseline Linear Regression Model ---")
    
    baseline_model = train_model(X_train, y_train)
    
    print("Baseline model trained successfully.")

    print("\n--- Evaluating Baseline Model ---")
    evaluate_model(baseline_model, X_train, y_train)

    print("\n--- Encoded Linear Regression Model ---")

    encoded_model = create_feature_model(
        use_engineered_features=False
    )

    evaluate_model(
        encoded_model,
        X_train,
        y_train
    )

    print("\n--- Engineered Linear Regression Model ---")

    engineered_model = create_feature_model(
        use_engineered_features=True
    )

    evaluate_model(
        engineered_model,
        X_train,
        y_train
    )

if __name__ == "__main__":
    main()
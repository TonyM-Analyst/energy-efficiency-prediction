import pandas as pd
from pathlib import Path

def load_dataset(file_path: Path) -> pd.DataFrame:
    """
    Load a dataset from a CSV file into a pandas DataFrame.

    Args:
        file_path (Path): The path to the CSV file.

    Returns:
        pd.DataFrame: The loaded dataset as a pandas DataFrame.
    """
    dataset = pd.read_excel(file_path, engine ='openpyxl')

    dataset = dataset.rename(columns={
        "X1": "relative_compactness",
        "X2": "surface_area",
        "X3": "wall_area",
        "X4": "roof_area",
        "X5": "overall_height",
        "X6": "orientation",
        "X7": "glazing_area",
        "X8": "glazing_distribution",
        "Y1": "heating_load",
        "Y2": "cooling_load"
    })
    return dataset

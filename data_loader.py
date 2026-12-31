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
    return pd.read_excel(file_path, engine ='openpyxl')
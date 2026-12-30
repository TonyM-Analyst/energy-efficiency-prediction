from pathlib import Path
from data_loader import load_dataset

def main():
    file_path = (
        Path(__file__).resolve().parent / "data" / "ENB2012_data.xlsx"
    )
    dataset = load_dataset(file_path)
    print("Energy Efficiency Dataset:")
    print("\nDataset dimensions:")
    print(dataset.shape)
    print("\nFirst five observations:")
        
    print(dataset.head())
        
    print("\nColumn names:")
    print(dataset.columns.tolist())
    
    print("\nMissing values in each column:")
    print(dataset.isna().sum())
    
    print("\nSummary statistics:")
    print(dataset.describe())
    
if __name__ == "__main__":
    main()

import pandas as pd
from pathlib import Path

# Locate the dataset
DATA_PATH = Path("data/engine_data.csv")

# Expected dataset columns
EXPECTED_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition"
]

def validate_dataset():

    print("Starting dataset validation...")

    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset not found!")

    df = pd.read_csv(DATA_PATH)

    missing_columns = [
        col for col in EXPECTED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("\nDataset validation successful!")
    print("Dataset shape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nDataset information:")
    df.info()

    print("\nStatistical summary:")
    print(df.describe())

    print("\nMissing values:")
    print(df.isnull().sum())


if __name__ == "__main__":
    validate_dataset()

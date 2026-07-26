"""Utilities for loading and cleaning the AEGIS-SQL dataset."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "clean_sql_dataset.csv"
REQUIRED_COLUMNS = ("Query", "Label")


def load_sql_dataset(csv_path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load and clean the SQL injection dataset.

    The loader validates the expected schema, removes unusable rows, normalizes
    query values to strings, and drops exact duplicate rows.

    Args:
        csv_path: Path to the CSV dataset.

    Returns:
        A cleaned pandas DataFrame with ``Query`` and ``Label`` available.

    Raises:
        FileNotFoundError: If the dataset CSV does not exist.
        ValueError: If one or more required columns are missing.
    """
    dataset_path = Path(csv_path)
    dataframe = pd.read_csv(dataset_path)

    missing_columns = set(REQUIRED_COLUMNS) - set(dataframe.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    cleaned = dataframe.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    cleaned["Query"] = cleaned["Query"].astype(str)
    cleaned = cleaned[cleaned["Query"].str.strip() != ""]
    cleaned = cleaned.drop_duplicates()

    return cleaned


def _count_removed_rows(original: pd.DataFrame, cleaned: pd.DataFrame) -> int:
    """Return how many rows were removed during cleaning."""
    return len(original) - len(cleaned)


def main() -> None:
    """Run a quick project-root verification of the dataset loader."""
    original = pd.read_csv(DEFAULT_DATASET_PATH)
    cleaned = load_sql_dataset(DEFAULT_DATASET_PATH)
    removed_rows = _count_removed_rows(original, cleaned)

    print(f"Final shape: {cleaned.shape}")
    print("Label counts:")
    print(cleaned["Label"].value_counts(dropna=False))
    print(f"Removed rows: {removed_rows}")


if __name__ == "__main__":
    main()

"""Utilities for creating train, validation, and test splits."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src.data_loader import DEFAULT_DATASET_PATH, load_sql_dataset
except ModuleNotFoundError:
    from data_loader import DEFAULT_DATASET_PATH, load_sql_dataset


RANDOM_STATE = 42
TRAIN_SIZE = 0.70
VALIDATION_SIZE_FROM_REMAINDER = 0.50


def split_sql_dataset(
    csv_path: Path = DEFAULT_DATASET_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, clean, and split the SQL dataset into train, validation, and test sets.

    The final proportions are 70% training, 15% validation, and 15% testing.
    Splits are stratified by ``Label`` to preserve class balance.

    Args:
        csv_path: Path to the source CSV dataset.

    Returns:
        Three DataFrames: ``train_df``, ``validation_df``, and ``test_df``.
    """
    train_df, validation_df, test_df = _split_cleaned_dataset(load_sql_dataset(csv_path))

    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _split_cleaned_dataset(
    cleaned_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a cleaned dataset while preserving original indexes."""
    train_df, remainder_df = train_test_split(
        cleaned_df,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=cleaned_df["Label"],
    )
    validation_df, test_df = train_test_split(
        remainder_df,
        test_size=VALIDATION_SIZE_FROM_REMAINDER,
        random_state=RANDOM_STATE,
        stratify=remainder_df["Label"],
    )

    return train_df, validation_df, test_df


def _print_split_summary(name: str, dataframe: pd.DataFrame) -> None:
    """Print shape, label counts, and label percentages for one split."""
    print(f"{name} shape: {dataframe.shape}")
    print(f"{name} label counts and percentages:")

    label_counts = dataframe["Label"].value_counts().sort_index()
    label_percentages = dataframe["Label"].value_counts(normalize=True).sort_index() * 100
    summary = pd.DataFrame(
        {
            "count": label_counts,
            "percentage": label_percentages.round(2),
        }
    )
    print(summary)
    print()


def _indexes_do_not_overlap(*dataframes: pd.DataFrame) -> bool:
    """Return whether indexes are unique across all provided DataFrames."""
    index_sets = [set(dataframe.index) for dataframe in dataframes]

    for current_position, current_indexes in enumerate(index_sets):
        remaining_sets = index_sets[current_position + 1 :]
        if any(current_indexes.intersection(other_indexes) for other_indexes in remaining_sets):
            return False

    return True


def main() -> None:
    """Run a quick project-root verification of the dataset splitter."""
    cleaned_df = load_sql_dataset(DEFAULT_DATASET_PATH)
    original_train_df, original_validation_df, original_test_df = _split_cleaned_dataset(cleaned_df)
    train_df, validation_df, test_df = (
        original_train_df.reset_index(drop=True),
        original_validation_df.reset_index(drop=True),
        original_test_df.reset_index(drop=True),
    )

    _print_split_summary("Training", train_df)
    _print_split_summary("Validation", validation_df)
    _print_split_summary("Testing", test_df)

    split_total = len(train_df) + len(validation_df) + len(test_df)
    print(f"Total rows equal cleaned dataset size: {split_total == len(cleaned_df)}")
    print(
        "No original row indexes overlap: "
        f"{_indexes_do_not_overlap(original_train_df, original_validation_df, original_test_df)}"
    )


if __name__ == "__main__":
    main()

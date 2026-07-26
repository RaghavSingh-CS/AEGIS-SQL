"""Train and validate the first AEGIS-SQL baseline model."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC

try:
    from src.data_splitter import split_sql_dataset
except ModuleNotFoundError:
    from data_splitter import split_sql_dataset


MALICIOUS_LABEL = 1
RANDOM_STATE = 42

TFIDF_CONFIG = {
    "analyzer": "char",
    "ngram_range": (3, 5),
    "lowercase": True,
    "min_df": 2,
    "max_df": 1.0,
    "sublinear_tf": True,
    "norm": "l2",
    "max_features": None,
    "dtype": np.float32,
}

LINEAR_SVC_CONFIG = {
    "C": 1.0,
    "penalty": "l2",
    "loss": "squared_hinge",
    "class_weight": None,
    "dual": "auto",
    "tol": 1e-4,
    "max_iter": 5000,
    "random_state": RANDOM_STATE,
}


def train_and_validate_baseline() -> None:
    """Train the baseline model and print validation metrics."""
    print("Loading and splitting dataset...")
    train_df, validation_df, _test_df = split_sql_dataset()

    x_train, y_train = _separate_features_and_labels(train_df)
    x_validation, y_validation = _separate_features_and_labels(validation_df)

    vectorizer = TfidfVectorizer(**TFIDF_CONFIG)

    print("Fitting TF-IDF vectorizer and transforming validation data...")
    vectorization_start = perf_counter()
    x_train_matrix = vectorizer.fit_transform(x_train)
    x_validation_matrix = vectorizer.transform(x_validation)
    vectorization_time = perf_counter() - vectorization_start

    model = LinearSVC(**LINEAR_SVC_CONFIG)

    print("Training LinearSVC...")
    training_start = perf_counter()
    model.fit(x_train_matrix, y_train)
    model_training_time = perf_counter() - training_start

    print("Generating validation predictions...")
    prediction_start = perf_counter()
    validation_predictions = model.predict(x_validation_matrix)
    prediction_time = perf_counter() - prediction_start

    print("Validation complete.\n")

    _print_baseline_report(
        train_df=train_df,
        validation_df=validation_df,
        vectorizer=vectorizer,
        x_train_matrix=x_train_matrix,
        x_validation_matrix=x_validation_matrix,
        y_validation=y_validation,
        validation_predictions=validation_predictions,
        vectorization_time=vectorization_time,
        model_training_time=model_training_time,
        prediction_time=prediction_time,
        model=model,
    )


def _separate_features_and_labels(dataframe: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return query text and labels from a dataset split."""
    return dataframe["Query"], dataframe["Label"]


def _false_positive_rate(false_positives: int, true_negatives: int) -> float:
    """Calculate the false-positive rate."""
    denominator = false_positives + true_negatives
    if denominator == 0:
        return 0.0

    return false_positives / denominator


def _false_negative_rate(false_negatives: int, true_positives: int) -> float:
    """Calculate the false-negative rate."""
    denominator = false_negatives + true_positives
    if denominator == 0:
        return 0.0

    return false_negatives / denominator


def _print_baseline_report(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    x_train_matrix: spmatrix,
    x_validation_matrix: spmatrix,
    y_validation: pd.Series,
    validation_predictions: np.ndarray,
    vectorization_time: float,
    model_training_time: float,
    prediction_time: float,
    model: LinearSVC,
) -> None:
    """Print model, matrix, and validation performance details."""
    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        validation_predictions,
        labels=[0, MALICIOUS_LABEL],
    ).ravel()

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(validation_df)}")
    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Training matrix shape: {x_train_matrix.shape}")
    print(f"Validation matrix shape: {x_validation_matrix.shape}")
    print(f"Training matrix nonzero entries: {x_train_matrix.nnz}")
    print(f"Validation matrix nonzero entries: {x_validation_matrix.nnz}")
    print(f"Vectorization time: {vectorization_time:.4f} seconds")
    print(f"Model training time: {model_training_time:.4f} seconds")
    print(f"Prediction time: {prediction_time:.4f} seconds")
    print(f"Accuracy: {accuracy_score(y_validation, validation_predictions):.4f}")
    print(
        "Precision for malicious label 1: "
        f"{precision_score(y_validation, validation_predictions, pos_label=MALICIOUS_LABEL, zero_division=0):.4f}"
    )
    print(
        "Recall for malicious label 1: "
        f"{recall_score(y_validation, validation_predictions, pos_label=MALICIOUS_LABEL, zero_division=0):.4f}"
    )
    print(
        "F1 score for malicious label 1: "
        f"{f1_score(y_validation, validation_predictions, pos_label=MALICIOUS_LABEL, zero_division=0):.4f}"
    )
    print("Confusion matrix:")
    print(confusion_matrix(y_validation, validation_predictions, labels=[0, MALICIOUS_LABEL]))
    print(f"True negatives: {tn}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"True positives: {tp}")
    print(f"False-positive rate: {_false_positive_rate(fp, tn):.4f}")
    print(f"False-negative rate: {_false_negative_rate(fn, tp):.4f}")
    print(f"LinearSVC iteration count: {model.n_iter_}")


def main() -> None:
    """Run baseline training and validation reporting."""
    train_and_validate_baseline()


if __name__ == "__main__":
    main()

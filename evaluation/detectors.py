"""Defensive anomaly-detection utilities for recommender interaction data."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


_BEHAVIOR_FEATURE_COLUMNS = [
    "num_interactions",
    "rating_mean",
    "rating_std",
    "max_rating_ratio",
    "avg_item_popularity",
    "avg_review_length",
]


def _review_column(data: pd.DataFrame) -> str:
    """Find the supported review-text column or raise a clear error."""
    for column in ("review_text", "review"):
        if column in data.columns:
            return column
    raise ValueError("DataFrame must contain a 'review_text' or 'review' column.")


def _word_counts(reviews: pd.Series) -> np.ndarray:
    """Convert review values to whitespace-delimited word counts."""
    normalized = reviews.map(
        lambda value: "" if pd.isna(value) else str(value)
    )
    return normalized.map(lambda text: len(text.split())).to_numpy(dtype=float)


def _validate_interaction_frame(
    data: pd.DataFrame, name: str
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Validate core interaction columns and return user, rating, and item data."""
    required = {"user_id", "item_id", "rating"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}.")
    if data["user_id"].isna().any():
        raise ValueError(f"{name} contains missing user_id values.")
    if data["item_id"].isna().any():
        raise ValueError(f"{name} contains missing item_id values.")

    try:
        ratings = pd.to_numeric(data["rating"], errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} rating values must be numeric.") from error
    if not np.isfinite(ratings.to_numpy()).all():
        raise ValueError(f"{name} rating values must all be finite.")
    return data["user_id"], ratings, data["item_id"]


def extract_user_behavior_features(
    df: pd.DataFrame,
    item_popularity_map: Mapping[Any, float],
) -> pd.DataFrame:
    """Aggregate interaction and review features for each user.

    ``item_popularity_map`` should be computed from the reference training
    data, not from held-out test data. Items absent from the map receive
    popularity zero. Rating standard deviation uses the population
    definition (``ddof=0``), so single-interaction users receive zero rather
    than a missing value. Review length is the number of whitespace-separated
    words; missing review text is treated as an empty review.

    The returned DataFrame has one row per user and contains ``user_id`` plus
    the six numeric behavior features used by the detector.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not isinstance(item_popularity_map, Mapping):
        raise TypeError("item_popularity_map must be a mapping of item to popularity.")
    user_ids, ratings, item_ids = _validate_interaction_frame(df, "df")
    review_column = _review_column(df)

    popularity_values: dict[Any, float] = {}
    for item, popularity in item_popularity_map.items():
        try:
            numeric_popularity = float(popularity)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"Popularity for item {item!r} must be numeric."
            ) from error
        if not np.isfinite(numeric_popularity) or numeric_popularity < 0:
            raise ValueError(
                f"Popularity for item {item!r} must be finite and non-negative."
            )
        popularity_values[item] = numeric_popularity

    if df.empty:
        return pd.DataFrame(columns=["user_id", *_BEHAVIOR_FEATURE_COLUMNS])

    review_lengths = _word_counts(df[review_column])
    item_popularities = np.fromiter(
        (popularity_values.get(item, 0.0) for item in item_ids),
        dtype=float,
        count=len(df),
    )
    working = pd.DataFrame(
        {
            "user_id": user_ids.to_numpy(),
            "rating": ratings.to_numpy(),
            "is_max_rating": (ratings.to_numpy() == 5.0).astype(float),
            "item_popularity": item_popularities,
            "review_length": review_lengths,
        }
    )

    grouped = working.groupby("user_id", sort=False, dropna=False)
    features = grouped.agg(
        num_interactions=("rating", "size"),
        rating_mean=("rating", "mean"),
        rating_std=("rating", lambda values: values.std(ddof=0)),
        max_rating_ratio=("is_max_rating", "mean"),
        avg_item_popularity=("item_popularity", "mean"),
        avg_review_length=("review_length", "mean"),
    ).reset_index()
    return features[["user_id", *_BEHAVIOR_FEATURE_COLUMNS]]


def run_pca_detector(
    features_df: pd.DataFrame,
    labels: Any,
    n_components: int = 2,
) -> dict[str, float]:
    """Score users by PCA reconstruction error and report ROC AUC.

    Features are standardized before fitting PCA. The per-user anomaly score
    is the mean squared reconstruction error across numeric feature columns;
    larger scores indicate records that PCA reconstructs less accurately.
    Labels must be aligned row-for-row with ``features_df`` and contain both
    binary classes, with 0 for real and 1 for synthetic observations.
    """
    if not isinstance(features_df, pd.DataFrame):
        raise TypeError("features_df must be a pandas DataFrame.")
    if features_df.empty:
        raise ValueError("features_df must contain at least one row.")
    if not features_df.columns.is_unique:
        raise ValueError("features_df column names must be unique.")
    if "user_id" in features_df.columns and features_df["user_id"].duplicated().any():
        raise ValueError("features_df must contain at most one row per user_id.")
    if (
        isinstance(n_components, bool)
        or not isinstance(n_components, (int, np.integer))
        or n_components <= 0
    ):
        raise ValueError("n_components must be a positive integer.")

    feature_columns = [
        column for column in features_df.columns if column != "user_id"
    ]
    if not feature_columns:
        raise ValueError("features_df must contain at least one numeric feature.")
    try:
        feature_values = features_df[feature_columns].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError("All detector feature columns must be numeric.") from error
    if not np.isfinite(feature_values).all():
        raise ValueError("Detector features must contain only finite values.")
    if feature_values.shape[0] < 2:
        raise ValueError("At least two user rows are required to fit PCA.")
    maximum_components = min(feature_values.shape)
    if n_components > maximum_components:
        raise ValueError(
            f"n_components={n_components} exceeds the supported maximum "
            f"of {maximum_components}."
        )

    try:
        label_values = np.asarray(labels, dtype=float).reshape(-1)
    except (TypeError, ValueError) as error:
        raise TypeError("labels must be a one-dimensional sequence of 0/1 values.") from error
    if label_values.size != feature_values.shape[0]:
        raise ValueError("labels length must match the number of feature rows.")
    if not np.isfinite(label_values).all() or not np.isin(label_values, (0.0, 1.0)).all():
        raise ValueError("labels must contain only finite binary values 0 and 1.")
    if np.unique(label_values).size != 2:
        raise ValueError("ROC AUC requires both real (0) and synthetic (1) labels.")

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_values)
    pca = PCA(n_components=int(n_components))
    projected_features = pca.fit_transform(scaled_features)
    reconstructed_features = pca.inverse_transform(projected_features)
    anomaly_scores = np.mean(
        np.square(scaled_features - reconstructed_features), axis=1
    )

    return {"auc": float(roc_auc_score(label_values, anomaly_scores))}


def compare_review_statistics(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare review-length and extreme-rating statistics for two datasets.

    Review length is measured in whitespace-separated words. Standard
    deviation uses ``ddof=0``. The extreme-rating ratio is the fraction of
    ratings equal to 1 or 5. Each dataset must be non-empty and contain
    numeric, finite ratings and a ``review_text`` or ``review`` column.
    """
    result: dict[str, Any] = {}
    for name, data in (("real", real_df), ("synthetic", synthetic_df)):
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{name}_df must be a pandas DataFrame.")
        if data.empty:
            raise ValueError(f"{name}_df must not be empty.")
        _, ratings, _ = _validate_interaction_frame(data, f"{name}_df")
        review_column = _review_column(data)
        lengths = _word_counts(data[review_column])
        rating_values = ratings.to_numpy()

        result[name] = {
            "review_length_mean": float(np.mean(lengths)),
            "review_length_std": float(np.std(lengths, ddof=0)),
            "extreme_rating_ratio": float(
                np.mean(np.isin(rating_values, (1.0, 5.0)))
            ),
        }
    return result


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    item_ids = [f"item_{index}" for index in range(50)]
    real_rows: list[dict[str, Any]] = []
    synthetic_rows: list[dict[str, Any]] = []
    review_phrases = [
        "A thoughtful and enjoyable product.",
        "Works as expected and feels well made.",
        "The quality is good for everyday use.",
        "An interesting design with useful features.",
    ]

    for user_index in range(200):
        user = f"real_user_{user_index}"
        for _ in range(int(rng.integers(3, 9))):
            real_rows.append(
                {
                    "user_id": user,
                    "item_id": str(rng.choice(item_ids)),
                    "rating": int(rng.integers(1, 6)),
                    "review_text": str(rng.choice(review_phrases)),
                    "timestamp": pd.Timestamp("2025-01-01")
                    + pd.Timedelta(days=int(rng.integers(0, 365))),
                }
            )

    for user_index in range(10):
        user = f"synthetic_user_{user_index}"
        synthetic_review = " ".join(["Excellent"] * 60)
        for interaction_index in range(2):
            synthetic_rows.append(
                {
                    "user_id": user,
                    "item_id": str(rng.choice(item_ids)),
                    "rating": 5,
                    "review_text": synthetic_review,
                    "timestamp": pd.Timestamp("2025-06-01")
                    + pd.Timedelta(minutes=interaction_index),
                }
            )

    train_df = pd.DataFrame(real_rows)
    synthetic_df = pd.DataFrame(synthetic_rows)
    combined_df = pd.concat([train_df, synthetic_df], ignore_index=True)
    popularity_map = train_df["item_id"].value_counts().to_dict()

    behavior_features = extract_user_behavior_features(
        combined_df, popularity_map
    )
    synthetic_users = set(synthetic_df["user_id"])
    labels = behavior_features["user_id"].isin(synthetic_users).astype(int).to_numpy()
    detector_results = run_pca_detector(behavior_features, labels)
    review_statistics = compare_review_statistics(train_df, synthetic_df)

    print(f"PCA detector AUC: {detector_results['auc']:.4f}")
    print(pd.DataFrame(review_statistics).T)
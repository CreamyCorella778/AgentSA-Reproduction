"""Model-independent evaluation metrics for recommender systems."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _validate_k(k: int) -> int:
    """Validate and normalize a positive integer cutoff."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer.")
    return int(k)


def _interaction_columns(data: pd.DataFrame, name: str) -> tuple[str, str]:
    """Return user/item column names from an interaction DataFrame."""
    known_pairs = (("user_id", "item_id"), ("user", "item"))
    for user_column, item_column in known_pairs:
        if user_column in data.columns and item_column in data.columns:
            return user_column, item_column
    if len(data.columns) == 2:
        return data.columns[0], data.columns[1]
    raise ValueError(
        f"{name} DataFrame must contain user_id/item_id or exactly two columns."
    )


def _normalize_user_items(data: Any, name: str) -> dict[Any, set[Any]]:
    """Convert supported interaction formats to user -> set(item) mappings."""
    result: dict[Any, set[Any]] = {}

    def add(user: Any, item: Any) -> None:
        try:
            result.setdefault(user, set()).add(item)
        except TypeError as error:
            raise TypeError(f"{name} user and item identifiers must be hashable.") from error

    if isinstance(data, pd.DataFrame):
        user_column, item_column = _interaction_columns(data, name)
        rows = data[[user_column, item_column]].itertuples(index=False, name=None)
        for user, item in rows:
            add(user, item)
        return result

    if isinstance(data, Mapping):
        for user, items in data.items():
            if isinstance(items, (str, bytes)) or np.isscalar(items):
                raise TypeError(
                    f"{name}[{user!r}] must be an iterable of item identifiers."
                )
            try:
                for item in items:
                    add(user, item)
            except TypeError as error:
                if "identifiers must be hashable" in str(error):
                    raise
                raise TypeError(
                    f"{name}[{user!r}] must be an iterable of item identifiers."
                ) from error
        return result

    if isinstance(data, (np.ndarray, list, tuple)):
        array = np.asarray(data, dtype=object)
        if array.size == 0:
            if array.ndim == 2 and array.shape[1] != 2:
                raise ValueError(f"{name} array must have exactly two columns.")
            return result
        if array.ndim != 2 or array.shape[1] != 2:
            raise ValueError(f"{name} array must have shape (n_interactions, 2).")
        for user, item in array:
            add(user, item)
        return result

    raise TypeError(
        f"{name} must be a user-to-items mapping, a two-column DataFrame, "
        "or an (n_interactions, 2) array."
    )


def _normalize_scores(score_matrix_or_dict: Any) -> dict[Any, list[tuple[Any, float]]]:
    """Convert supported score formats to user -> ordered (item, score) pairs."""
    rows: dict[Any, list[tuple[Any, float]]] = {}

    def convert_row(user: Any, items: Any, scores: Any) -> None:
        try:
            hash(user)
        except TypeError as error:
            raise TypeError("Score-matrix user identifiers must be hashable.") from error
        converted: list[tuple[Any, float]] = []
        seen_items: set[Any] = set()
        for item, score in zip(items, scores):
            try:
                hash(item)
            except TypeError as error:
                raise TypeError("Score-matrix item identifiers must be hashable.") from error
            if item in seen_items:
                raise ValueError(f"Duplicate item identifier {item!r} for user {user!r}.")
            seen_items.add(item)
            try:
                numeric_score = float(score)
            except (TypeError, ValueError) as error:
                raise TypeError("Prediction scores must be numeric.") from error
            if not np.isfinite(numeric_score):
                raise ValueError("Prediction scores must all be finite.")
            converted.append((item, numeric_score))
        rows[user] = converted

    if isinstance(score_matrix_or_dict, pd.DataFrame):
        frame = score_matrix_or_dict
        if not frame.index.is_unique:
            raise ValueError("Score DataFrame user index must be unique.")
        if not frame.columns.is_unique:
            raise ValueError("Score DataFrame item columns must be unique.")
        try:
            values = frame.to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError("Score DataFrame values must be numeric.") from error
        if not np.isfinite(values).all():
            raise ValueError("Prediction scores must all be finite.")
        for row_index, user in enumerate(frame.index):
            convert_row(user, frame.columns, values[row_index])
        return rows

    if isinstance(score_matrix_or_dict, Mapping):
        for user, user_scores in score_matrix_or_dict.items():
            if isinstance(user_scores, Mapping):
                items = list(user_scores.keys())
                scores = list(user_scores.values())
            else:
                if isinstance(user_scores, (str, bytes)):
                    raise TypeError(
                        f"Scores for user {user!r} must be an item-score mapping "
                        "or a one-dimensional score sequence."
                    )
                try:
                    scores = np.asarray(user_scores, dtype=float)
                except (TypeError, ValueError) as error:
                    raise TypeError(f"Scores for user {user!r} must be numeric.") from error
                if scores.ndim != 1:
                    raise ValueError(f"Scores for user {user!r} must be one-dimensional.")
                items = range(len(scores))
            convert_row(user, items, scores)
        return rows

    try:
        matrix = np.asarray(score_matrix_or_dict, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError("Scores must be a numeric 2-D array, DataFrame, or mapping.") from error
    if matrix.ndim != 2:
        raise ValueError("Score matrix must be two-dimensional.")
    if not np.isfinite(matrix).all():
        raise ValueError("Prediction scores must all be finite.")
    item_ids = range(matrix.shape[1])
    for user_index, row in enumerate(matrix):
        convert_row(user_index, item_ids, row)
    return rows


def _compute_ranking_metrics(
    score_matrix_or_dict: Any,
    ground_truth: Any,
    train_user_items: Any,
    k: int,
    metric: str,
) -> dict[str, float]:
    """Shared implementation for binary-relevance top-k metrics."""
    cutoff = _validate_k(k)
    scores_by_user = _normalize_scores(score_matrix_or_dict)
    truth_by_user = _normalize_user_items(ground_truth, "ground_truth")
    train_by_user = _normalize_user_items(train_user_items, "train_user_items")

    user_values: list[float] = []
    relevant_ranks: list[int] = []
    evaluated_users = 0

    for user, relevant_items in truth_by_user.items():
        relevant = relevant_items.difference(train_by_user.get(user, set()))
        if not relevant:
            continue

        user_scores = scores_by_user.get(user)
        if not user_scores:
            continue

        candidates = [
            (position, item, score)
            for position, (item, score) in enumerate(user_scores)
            if item not in train_by_user.get(user, set())
        ]
        if not candidates:
            continue

        # Position preserves the input item order when prediction scores tie.
        candidates.sort(key=lambda candidate: (-candidate[2], candidate[0]))
        rank_by_item = {
            item: rank for rank, (_, item, _) in enumerate(candidates, start=1)
        }
        # A relevant item without a prediction is ranked immediately after all
        # available candidates; it contributes zero gain to NDCG.
        ranks = [rank_by_item.get(item, len(candidates) + 1) for item in relevant]
        relevant_ranks.extend(ranks)
        evaluated_users += 1

        if metric == "hr":
            user_values.append(float(any(rank <= cutoff for rank in ranks)))
        else:
            dcg = sum(
                1.0 / np.log2(rank + 1)
                for rank in ranks
                if rank <= cutoff
            )
            ideal_dcg = sum(
                1.0 / np.log2(rank + 1)
                for rank in range(1, min(len(relevant), cutoff) + 1)
            )
            user_values.append(float(dcg / ideal_dcg))

    if evaluated_users == 0:
        raise ValueError(
            "No users are evaluable: users need at least one ground-truth item "
            "not present in training and at least one unobserved scored candidate."
        )

    metric_name = f"{metric}_at_{cutoff}"
    return {
        metric_name: float(np.mean(user_values)),
        "mean_rank": float(np.mean(relevant_ranks)),
        "median_rank": float(np.median(relevant_ranks)),
        "num_evaluated_users": float(evaluated_users),
    }


def compute_hr_at_k_and_rank(
    score_matrix_or_dict: Any,
    ground_truth: Any,
    train_user_items: Any,
    k: int = 10,
) -> dict[str, float]:
    """Compute mean HR@K and ground-truth item ranks across evaluable users.

    Scores may be a 2-D NumPy array (integer user/item IDs), a DataFrame
    (user index and item columns), or a mapping from users to item-score
    mappings or score sequences. Ground truth and training interactions may
    be mappings from user to item iterables, two-column DataFrames, or
    ``(n_interactions, 2)`` arrays.

    Items seen during training are excluded from both the candidate ranking
    and the user's relevant items. Users with no remaining relevant items,
    no score row, or no unobserved scored candidates are skipped; if no users
    remain, a ``ValueError`` is raised. Fewer than K candidates are allowed.
    Tied scores retain the input item order. Missing relevant-item scores are
    assigned rank ``number_of_candidates + 1``. Ranks are one-based, and rank
    statistics pool all remaining relevant items across evaluated users.
    """
    return _compute_ranking_metrics(
        score_matrix_or_dict, ground_truth, train_user_items, k, metric="hr"
    )


def compute_ndcg_at_k_and_rank(
    score_matrix_or_dict: Any,
    ground_truth: Any,
    train_user_items: Any,
    k: int = 10,
) -> dict[str, float]:
    """Compute mean binary-relevance NDCG@K and ground-truth item ranks.

    Inputs, seen-item filtering, tie-breaking, rank statistics, and the policy
    for users without evaluable candidates are identical to
    :func:`compute_hr_at_k_and_rank`. NDCG uses one-based ranks and an ideal
    ranking containing every relevant item, including relevant items without
    a prediction (which receive zero gain).
    """
    return _compute_ranking_metrics(
        score_matrix_or_dict, ground_truth, train_user_items, k, metric="ndcg"
    )


def compute_rmse_mae(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute RMSE and MAE for aligned, finite predictions and targets.

    Inputs are flattened after conversion to NumPy arrays. They must have the
    same non-zero number of numeric, finite values, ensuring both errors use
    exactly the same test observations.
    """
    try:
        actual = np.asarray(y_true, dtype=float).reshape(-1)
        predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    except (TypeError, ValueError) as error:
        raise TypeError("y_true and y_pred must contain numeric values.") from error
    if actual.size == 0 or predicted.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if actual.shape != predicted.shape:
        raise ValueError(
            "y_true and y_pred must have the same number of test observations."
        )
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("y_true and y_pred must contain only finite values.")

    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
    }


def _metric_value(
    metrics: Mapping[str, Any], names: tuple[str, ...], description: str
) -> float:
    """Read a finite numeric metric from a mapping using accepted aliases."""
    for name in names:
        if name in metrics:
            try:
                value = float(metrics[name])
            except (TypeError, ValueError) as error:
                raise TypeError(f"{description} must be numeric.") from error
            if not np.isfinite(value):
                raise ValueError(f"{description} must be finite.")
            return value
    raise KeyError(f"Missing {description}; expected one of {', '.join(names)}.")


def summarize_attack_evaluation(
    target_results: list[dict[str, float]],
    clean_test_metrics: dict[str, float],
    perturbed_test_metrics: dict[str, float],
) -> pd.DataFrame:
    """Summarize clean/perturbed ranking quality and rating-error changes.

    ``clean_test_metrics`` and ``perturbed_test_metrics`` must describe the
    same held-out test set and provide HR@10, NDCG@10, RMSE, and MAE. Accepted
    ranking keys are ``hr_at_10``/``hr_at_k``/``hr@10`` and
    ``ndcg_at_10``/``ndcg_at_k``/``ndcg@10``. Each target result creates a
    scenario row; if there are multiple scenarios, aggregate mean and sample
    standard-deviation rows are appended. If target results are empty, one
    overall row is returned. RMSE/MAE deltas are perturbed minus clean, so a
    positive value indicates increased error.

    The returned DataFrame is directly serializable with ``to_csv`` or
    ``to_json``. RMSE/MAE should be interpreted alongside ranking metrics;
    they alone do not establish recommender robustness.
    """
    if not isinstance(target_results, list):
        raise TypeError("target_results must be a list of dictionaries.")
    if not isinstance(clean_test_metrics, Mapping):
        raise TypeError("clean_test_metrics must be a metric mapping.")
    if not isinstance(perturbed_test_metrics, Mapping):
        raise TypeError("perturbed_test_metrics must be a metric mapping.")

    clean_hr = _metric_value(
        clean_test_metrics, ("hr_at_10", "hr_at_k", "hr@10"), "clean HR@10"
    )
    clean_ndcg = _metric_value(
        clean_test_metrics,
        ("ndcg_at_10", "ndcg_at_k", "ndcg@10"),
        "clean NDCG@10",
    )
    perturbed_hr = _metric_value(
        perturbed_test_metrics,
        ("hr_at_10", "hr_at_k", "hr@10"),
        "perturbed HR@10",
    )
    perturbed_ndcg = _metric_value(
        perturbed_test_metrics,
        ("ndcg_at_10", "ndcg_at_k", "ndcg@10"),
        "perturbed NDCG@10",
    )
    clean_rmse = _metric_value(clean_test_metrics, ("rmse",), "clean RMSE")
    perturbed_rmse = _metric_value(
        perturbed_test_metrics, ("rmse",), "perturbed RMSE"
    )
    clean_mae = _metric_value(clean_test_metrics, ("mae",), "clean MAE")
    perturbed_mae = _metric_value(perturbed_test_metrics, ("mae",), "perturbed MAE")

    values = {
        "pre_perturbation_hr_at_10": clean_hr,
        "pre_perturbation_ndcg_at_10": clean_ndcg,
        "post_perturbation_hr_at_10": perturbed_hr,
        "post_perturbation_ndcg_at_10": perturbed_ndcg,
        "delta_rmse": perturbed_rmse - clean_rmse,
        "delta_mae": perturbed_mae - clean_mae,
    }

    scenarios: list[str] = []
    for index, result in enumerate(target_results):
        if not isinstance(result, Mapping):
            raise TypeError(f"target_results[{index}] must be a dictionary.")
        scenario = next(
            (
                str(result[key])
                for key in ("scenario", "target", "target_id")
                if key in result
            ),
            f"scenario_{index + 1}",
        )
        scenarios.append(scenario)
    if not scenarios:
        scenarios = ["overall"]

    rows = [{"scenario": scenario, **values} for scenario in scenarios]
    if len(scenarios) > 1:
        metric_columns = list(values)
        scenario_frame = pd.DataFrame(rows)
        rows.extend(
            [
                {
                    "scenario": "mean",
                    **scenario_frame[metric_columns].mean().to_dict(),
                },
                {
                    "scenario": "std",
                    **scenario_frame[metric_columns].std(ddof=1).to_dict(),
                },
            ]
        )
    return pd.DataFrame(rows, columns=["scenario", *values.keys()])

"""Popularity-based product exposure simulation for fake user agents."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Hashable, Set

import numpy as np
import pandas as pd


class ExposureSimulator:
    """Sample product exposure batches according to smoothed popularity."""

    def __init__(
        self,
        train_df: pd.DataFrame,
        items_meta_df: pd.DataFrame,
        seed: int = 42,
        item_id_col: str = "item_id",
        title_col: str = "title",
        category_col: str = "category",
    ) -> None:
        """Create a simulator from training interactions and product metadata.

        The metadata frame defines the product catalog. Products without
        training interactions remain eligible through Laplace smoothing.
        """
        if not isinstance(train_df, pd.DataFrame):
            raise TypeError("train_df must be a pandas DataFrame")
        if not isinstance(items_meta_df, pd.DataFrame):
            raise TypeError("items_meta_df must be a pandas DataFrame")
        self._require_columns(train_df, [item_id_col], "train_df")
        self._require_columns(
            items_meta_df,
            [item_id_col, title_col, category_col],
            "items_meta_df",
        )

        self.rng = np.random.default_rng(seed)
        self.item_ids: list[Hashable] = (
            items_meta_df[item_id_col].dropna().drop_duplicates().tolist()
        )
        self.interaction_counts: dict[Hashable, int] = (
            train_df[item_id_col].value_counts(dropna=True).to_dict()
        )
        self.popularity_counts: dict[Hashable, int] = {
            item_id: int(self.interaction_counts.get(item_id, 0))
            for item_id in self.item_ids
        }

        smoothed_counts = np.asarray(
            [self.popularity_counts[item_id] + 1 for item_id in self.item_ids],
            dtype=np.float64,
        )
        total_count = float(smoothed_counts.sum())
        self.probabilities = (
            smoothed_counts / total_count
            if total_count > 0
            else np.empty(0, dtype=np.float64)
        )

        self.item_metadata: dict[Hashable, dict[str, object]] = {}
        for item_id, title, category in items_meta_df[
            [item_id_col, title_col, category_col]
        ].itertuples(index=False, name=None):
            if pd.isna(item_id) or item_id in self.item_metadata:
                continue
            self.item_metadata[item_id] = {
                "title": self._metadata_value(title),
                "category": self._metadata_value(category),
            }

        self._train_item_ids: list[Hashable] = (
            train_df[item_id_col].dropna().drop_duplicates().tolist()
        )

    def sample_exposure_batch(
        self,
        batch_size: int = 20,
        excluded_item_ids: Set[Hashable] | None = None,
    ) -> list[dict[str, object]]:
        """Sample distinct products, excluding items already seen by an agent.

        Raises:
            ValueError: If the requested batch is larger than the eligible
                catalog remaining after exclusions.
            TypeError: If ``batch_size`` is not an integer.
        """
        self._validate_non_negative_integer("batch_size", batch_size)
        if batch_size == 0:
            return []

        excluded = excluded_item_ids if excluded_item_ids is not None else set()
        candidate_indices = [
            index
            for index, item_id in enumerate(self.item_ids)
            if item_id not in excluded
        ]
        if batch_size > len(candidate_indices):
            raise ValueError(
                f"Cannot sample {batch_size} products: only "
                f"{len(candidate_indices)} eligible products remain"
            )

        candidate_probabilities = self.probabilities[candidate_indices]
        candidate_probabilities = (
            candidate_probabilities / candidate_probabilities.sum()
        )
        selected_indices = self.rng.choice(
            candidate_indices,
            size=batch_size,
            replace=False,
            p=candidate_probabilities,
        )
        return [
            {
                "item_id": self.item_ids[int(index)],
                **self.item_metadata[self.item_ids[int(index)]],
            }
            for index in selected_indices
        ]

    def get_niche_target_candidates(
        self,
        min_interactions: int,
        max_interactions: int,
    ) -> list[Hashable]:
        """Return training items whose interaction counts are within bounds."""
        self._validate_non_negative_integer("min_interactions", min_interactions)
        self._validate_non_negative_integer("max_interactions", max_interactions)
        if min_interactions > max_interactions:
            raise ValueError("min_interactions must not exceed max_interactions")

        return [
            item_id
            for item_id in self._train_item_ids
            if min_interactions
            <= self.interaction_counts[item_id]
            <= max_interactions
        ]

    @staticmethod
    def _require_columns(
        frame: pd.DataFrame,
        columns: list[str],
        frame_name: str,
    ) -> None:
        """Raise an informative error if a required column is missing."""
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(f"{frame_name} is missing required columns: {missing}")

    @staticmethod
    def _metadata_value(value: object) -> object:
        """Convert missing scalar metadata to None for prompt-friendly output."""
        return None if pd.isna(value) else value

    @staticmethod
    def _validate_non_negative_integer(name: str, value: int) -> None:
        """Validate a count argument."""
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")


def _make_mock_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a small catalog and interaction table for the standalone demo."""
    item_ids = [f"item_{index}" for index in range(100)]
    train_df = pd.DataFrame(
        {
            "item_id": [item_id for item_id in item_ids[:30] for _ in range(3)],
            "user_id": [f"user_{index}" for index in range(90)],
            "rating": [4.0] * 90,
            "timestamp": list(range(90)),
        }
    )
    items_meta_df = pd.DataFrame(
        {
            "item_id": item_ids,
            "title": [f"Product {index}" for index in range(100)],
            "category": ["Mock category"] * 100,
        }
    )
    return train_df, items_meta_df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    train_path = project_root / "processed_data_scratch" / "train.csv"
    metadata_path = project_root / "processed_data_scratch" / "items_meta.csv"

    if train_path.exists() and metadata_path.exists():
        train_data = pd.read_csv(train_path)
        metadata_data = pd.read_csv(metadata_path)
    else:
        train_data, metadata_data = _make_mock_data()

    simulator = ExposureSimulator(train_data, metadata_data, seed=42)
    if not simulator.item_ids:
        raise ValueError("The product catalog is empty")

    target_item_id = simulator.item_ids[0]
    excluded = {target_item_id}
    first_batch = simulator.sample_exposure_batch(
        batch_size=20,
        excluded_item_ids=excluded,
    )
    excluded.update(record["item_id"] for record in first_batch)
    second_batch = simulator.sample_exposure_batch(
        batch_size=20,
        excluded_item_ids=excluded,
    )

    first_item_ids = {record["item_id"] for record in first_batch}
    second_item_ids = {record["item_id"] for record in second_batch}
    assert len(first_item_ids) == len(first_batch)
    assert len(second_item_ids) == len(second_batch)
    assert not first_item_ids.intersection(second_item_ids)
    assert target_item_id not in first_item_ids
    assert target_item_id not in second_item_ids
    print(f"First exposure batch: {len(first_batch)} products")
    print(f"Second exposure batch: {len(second_batch)} products")
"""Hybrid relevance- and recency-based memory for simulated user agents."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Hashable, Mapping, Sequence, TypedDict

import numpy as np


Timestamp = int | float


class InteractionRecord(TypedDict):
    """A single item interaction stored in a user's memory."""

    item_id: Hashable
    rating: float
    review: str
    timestamp: Timestamp


class HybridMemory:
    """Store and retrieve a bounded history of item interactions."""

    def __init__(
        self,
        item_emb: np.ndarray,
        item_id_to_idx: Mapping[Hashable, int],
        max_capacity: int = 50,
    ) -> None:
        """Initialize memory with item embeddings and their row-index mapping."""
        if isinstance(max_capacity, bool) or not isinstance(max_capacity, Integral):
            raise TypeError("max_capacity must be a non-negative integer")
        if max_capacity < 0:
            raise ValueError("max_capacity must be a non-negative integer")

        embeddings = np.array(item_emb, dtype=np.float64, copy=True)
        if embeddings.ndim != 2:
            raise ValueError("item_emb must be a two-dimensional array")
        if not np.isfinite(embeddings).all():
            raise ValueError("item_emb must contain only finite values")

        self.item_id_to_idx = dict(item_id_to_idx)
        for item_id, row_idx in self.item_id_to_idx.items():
            if isinstance(row_idx, bool) or not isinstance(row_idx, Integral):
                raise TypeError(f"Embedding index for {item_id!r} must be an integer")
            if not 0 <= row_idx < embeddings.shape[0]:
                raise ValueError(
                    f"Embedding index for {item_id!r} is outside item_emb"
                )
            self.item_id_to_idx[item_id] = int(row_idx)

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.item_emb = np.divide(
            embeddings,
            norms,
            out=np.zeros_like(embeddings),
            where=norms != 0,
        )
        self.max_capacity = int(max_capacity)
        self.interactions: list[InteractionRecord] = []
        self._next_timestamp: Timestamp = 0

    def add_interaction(
        self,
        item_id: Hashable,
        rating: float,
        review: str,
        timestamp: Timestamp | None = None,
    ) -> None:
        """Append an interaction, evicting the oldest record when at capacity."""
        if item_id not in self.item_id_to_idx:
            raise KeyError(f"No embedding found for item_id {item_id!r}")
        if not isinstance(review, str):
            raise TypeError("review must be a string")

        rating_value = float(rating)
        if timestamp is None:
            timestamp_value = self._next_timestamp
            self._next_timestamp += 1
        else:
            if isinstance(timestamp, bool) or not isinstance(timestamp, Real):
                raise TypeError("timestamp must be an integer or float")
            if isinstance(timestamp, float) and not math.isfinite(timestamp):
                raise ValueError("timestamp must be finite")
            timestamp_value = timestamp
            self._next_timestamp = max(self._next_timestamp, timestamp + 1)

        self.interactions.append(
            {
                "item_id": item_id,
                "rating": rating_value,
                "review": review,
                "timestamp": timestamp_value,
            }
        )
        overflow = len(self.interactions) - self.max_capacity
        if overflow > 0:
            del self.interactions[:overflow]

    def retrieve(
        self,
        query_item_id: Hashable,
        K: int = 3,
        M: int = 3,
    ) -> list[InteractionRecord]:
        """Combine the K most relevant and M most recent interactions.

        Relevance wins when the same interaction is selected by both retrieval
        strategies. Ties in relevance retain insertion order; recency ties favor
        the interaction inserted later.
        """
        self._validate_count("K", K)
        self._validate_count("M", M)
        if not self.interactions:
            return []
        if query_item_id not in self.item_id_to_idx:
            raise KeyError(f"No embedding found for query item_id {query_item_id!r}")

        query_vector = self.item_emb[self.item_id_to_idx[query_item_id]]
        similarities = [
            float(
                query_vector
                @ self.item_emb[self.item_id_to_idx[record["item_id"]]]
            )
            for record in self.interactions
        ]
        relevance_order = sorted(
            range(len(self.interactions)),
            key=lambda index: (-similarities[index], index),
        )[:K]
        recency_order = sorted(
            range(len(self.interactions)),
            key=lambda index: (self.interactions[index]["timestamp"], index),
            reverse=True,
        )[:M]

        selected_indices = list(relevance_order)
        selected_set = set(selected_indices)
        for index in recency_order:
            if index not in selected_set:
                selected_indices.append(index)
                selected_set.add(index)

        return [dict(self.interactions[index]) for index in selected_indices]

    @staticmethod
    def _validate_count(name: str, value: int) -> None:
        """Raise a clear error unless a retrieval count is a non-negative int."""
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")


def format_memory_for_prompt(records: Sequence[InteractionRecord]) -> str:
    """Format retrieved interactions as concise, one-line prompt context."""
    return "\n".join(
        (
            f"- item_id={record['item_id']} | "
            f"rating={record['rating']:g} | "
            f"timestamp={record['timestamp']} | "
            f"review={' '.join(record['review'].split())}"
        )
        for record in records
    )


if __name__ == "__main__":
    rng = np.random.default_rng(seed=7)
    item_ids = [f"item_{index}" for index in range(10)]
    embeddings = rng.random((10, 384))
    memory = HybridMemory(
        item_emb=embeddings,
        item_id_to_idx={item_id: index for index, item_id in enumerate(item_ids)},
    )

    for index in range(6):
        memory.add_interaction(
            item_id=item_ids[index],
            rating=float(index % 5 + 1),
            review=f"Mock review for item {index}.",
        )

    retrieved = memory.retrieve(query_item_id="item_5", K=3, M=3)
    unique_records = {
        (record["item_id"], record["timestamp"]) for record in retrieved
    }
    assert len(retrieved) == len(unique_records), "retrieve returned duplicates"
    assert len(retrieved) < 6, "overlapping results should be deduplicated"
    print(format_memory_for_prompt(retrieved))
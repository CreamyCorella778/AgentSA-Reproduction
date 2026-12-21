import numpy as np


def iter_test_negatives(test, interactions, n_items, n_negatives=99, random_seed=42):
    """Yield sampled unseen catalog items for each test interaction."""
    if n_negatives < 1:
        raise ValueError("n_negatives must be at least 1")
    if n_items < 1:
        raise ValueError("n_items must be at least 1")

    seen_by_user = interactions.groupby("user_id")["item_id"].agg(set).to_dict()
    rng = np.random.default_rng(random_seed)
    for row in test.itertuples(index=False):
        user_id = int(row.user_id)
        positive_item_id = int(row.item_id)
        seen_items = seen_by_user.get(user_id, set())
        available_count = n_items - len(seen_items)
        if available_count < n_negatives:
            raise ValueError(
                f"User {user_id} has only {available_count} unseen items; "
                f"cannot sample {n_negatives} test negatives."
            )

        if len(seen_items) * 2 > n_items:
            candidates = np.setdiff1d(
                np.arange(n_items, dtype=np.int32),
                np.fromiter(seen_items, dtype=np.int32),
                assume_unique=True,
            )
            negatives = rng.choice(candidates, size=n_negatives, replace=False)
        else:
            selected = set()
            while len(selected) < n_negatives:
                candidate = int(rng.integers(n_items))
                if candidate not in seen_items:
                    selected.add(candidate)
            negatives = np.fromiter(selected, dtype=np.int32, count=n_negatives)
            rng.shuffle(negatives)

        yield {
            "user_id": user_id,
            "positive_item_id": positive_item_id,
            "negative_item_ids": [int(item_id) for item_id in negatives],
        }

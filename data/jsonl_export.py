import gzip
import json

import numpy as np


REQUIRED_COLUMNS = (
    "user_id",
    "parent_asin",
    "text",
    "rating",
    "verified_purchase",
)


def write_reviews_jsonl_gz(
    reviews,
    output_path,
    train_ratio=0.8,
    val_ratio=0.1,
    random_seed=42,
):
    missing_columns = set(REQUIRED_COLUMNS) - set(reviews.columns)
    if missing_columns:
        raise KeyError(f"Missing required review columns: {sorted(missing_columns)}")
    if train_ratio < 0 or val_ratio < 0 or train_ratio + val_ratio > 1:
        raise ValueError(
            "Train and validation ratios must be non-negative and sum to <= 1."
        )

    shuffled = reviews.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    n_train = int(len(shuffled) * train_ratio)
    n_val = int(len(shuffled) * val_ratio)
    split_labels = np.full(len(shuffled), "test", dtype=object)
    split_labels[:n_train] = "train"
    split_labels[n_train : n_train + n_val] = "val"

    with gzip.open(output_path, "wt", encoding="utf-8", newline="\n") as output_file:
        for row, split in zip(shuffled.itertuples(index=False), split_labels):
            record = {
                "user_id": row.user_id,
                "parent_asin": row.parent_asin,
                "text": row.text,
                "rating": float(row.rating),
                "verified_purchase": bool(row.verified_purchase),
                "split": str(split),
            }
            if "timestamp" in shuffled.columns:
                record["timestamp"] = int(row.timestamp)
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return n_train, n_val, len(shuffled) - n_train - n_val

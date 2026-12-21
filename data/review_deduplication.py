def keep_latest_user_item_reviews(dataset):
    """Keep the newest timestamp for each user-item pair."""
    dataset = dataset.sort("timestamp", reverse=True)
    seen_keys = set()

    def mark_duplicate_batch(batch):
        keep = []
        for user_id, item_id in zip(batch["user_id"], batch["parent_asin"]):
            key = (user_id, item_id)
            keep.append(key not in seen_keys)
            seen_keys.add(key)
        return {"__keep__": keep}

    dataset = dataset.map(mark_duplicate_batch, batched=True, batch_size=50_000)
    return dataset.filter(lambda row: row["__keep__"]).remove_columns(["__keep__"])
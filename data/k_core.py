import gc

import pyarrow.compute as pc


def _arrow_column(dataset, column):
    table = dataset.select_columns([column]).with_format("arrow")[:]
    return table.column(column)


def _valid_ids_from_arrow(dataset, column, k):
    value_counts = pc.value_counts(_arrow_column(dataset, column))
    values = value_counts.field("values").to_pylist()
    counts = value_counts.field("counts").to_pylist()
    return {value for value, count in zip(values, counts) if count >= k}, len(values)


def _count_distinct(dataset, column):
    if not len(dataset):
        return 0
    return pc.count_distinct(_arrow_column(dataset, column)).as_py()


def apply_k_core(dataset, k=5):
    if k < 1:
        raise ValueError("k must be at least 1")

    iteration = 0
    while len(dataset):
        previous_size = len(dataset)
        iteration += 1

        valid_users, n_users = _valid_ids_from_arrow(dataset, "user_id", k)
        dataset = dataset.filter(lambda row: row["user_id"] in valid_users)
        del valid_users

        valid_items, n_items = _valid_ids_from_arrow(dataset, "parent_asin", k)
        dataset = dataset.filter(lambda row: row["parent_asin"] in valid_items)
        del valid_items

        current_size = len(dataset)
        n_users = _count_distinct(dataset, "user_id")
        n_items = _count_distinct(dataset, "parent_asin")
        print(
            f"  Iter {iteration}: {current_size:,} interactions | "
            f"{n_users:,} users | {n_items:,} items"
        )
        if current_size == previous_size:
            break
        gc.collect()

    return dataset

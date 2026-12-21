import os
import gc
import csv
import json
import numpy as np
import pandas as pd
from datasets import load_dataset
from k_core import apply_k_core
from negative_sampling import iter_test_negatives
from review_deduplication import keep_latest_user_item_reviews
from text_preprocessing import preprocess_review

# ============ CẤU HÌNH ============
CATEGORY = "Books"
YEAR = 2022
YEAR_START_MS = 1640995200000  # 2022-01-01 00:00:00 UTC
YEAR_END_MS = 1672531200000  # 2023-01-01 00:00:00 UTC
MIN_INTERACTIONS = 3
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.8, 0.1, 0.1
RANDOM_SEED = 42
N_TEST_NEGATIVES = 99
OUTPUT_DIR = "processed_data_scratch"
os.makedirs(OUTPUT_DIR, exist_ok=True)

KEEP_COLS = [
    "user_id",
    "parent_asin",
    "rating",
    "timestamp",
    "verified_purchase",
    "text",
]

# ============ BƯỚC 1: TẢI VÀ LỌC CỘT NGAY ============
print("[1/7] Tải reviews gốc và lọc cột...")
review_ds = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",  # sửa typo: McAuley
    f"raw_review_{CATEGORY}",
    split="full",
    trust_remote_code=True,
)
# Chỉ giữ 5 cột — loại ngay text, images, title... giảm cache và RAM
review_ds = review_ds.select_columns(KEEP_COLS)
print(f"  -> {len(review_ds):,} reviews, cột: {review_ds.column_names}")

# ============ BƯỚC 2: LỌC NĂM, PURCHASE ĐÃ XÁC MINH, GIÁ TRỊ BAN ĐẦU ============
print(f"\n[2/7] Lọc review năm {YEAR}, purchase đã xác minh và dữ liệu hợp lệ")
print("-" * 60)

before = len(review_ds)
review_ds = review_ds.filter(
    lambda x: (
        x["timestamp"] is not None
        and YEAR_START_MS <= x["timestamp"] < YEAR_END_MS
        and x["verified_purchase"] is True
        and x["rating"] is not None
        and x["text"] is not None
        and bool(str(x["text"]).strip())
    )
)
print(f"  -> Loại {before - len(review_ds):,} bản ghi, còn {len(review_ds):,}")
gc.collect()

# ============ BƯỚC 3: LÀM SẠCH VĂN BẢN VÀ CHỈ GIỮ TIẾNG ANH ============
print("\n[3/7] Làm sạch review, loại URL/HTML/stopwords và ngôn ngữ không phải Anh")
print("-" * 60)


def preprocess_batch(batch):
    cleaned = [preprocess_review(text) for text in batch["text"]]
    return {
        "text": [text or "" for text in cleaned],
        "__keep__": [bool(text) for text in cleaned],
    }


review_ds = review_ds.map(preprocess_batch, batched=True, batch_size=1_000)
before = len(review_ds)
review_ds = review_ds.filter(lambda x: x["__keep__"]).remove_columns(["__keep__"])
print(f"  -> Loại {before - len(review_ds):,} review rỗng/không phải tiếng Anh")
gc.collect()

# ============ BƯỚC 4: KHỬ TRÙNG LẶP (trên tập đã lọc) ============
print("\n[4/7] Khử trùng lặp (giữ timestamp mới nhất mỗi cặp user-item)")
print("-" * 60)

before = len(review_ds)
review_ds = keep_latest_user_item_reviews(review_ds)
gc.collect()

print(f"  -> Loại {before - len(review_ds):,} trùng lặp, còn {len(review_ds):,}")

# ============ BƯỚC 5: 5-CORE FILTERING (dùng PyArrow value_counts) ============
print(f"\n[5/7] 5-core filtering (k={MIN_INTERACTIONS})")
print("-" * 60)

review_ds = apply_k_core(review_ds, k=MIN_INTERACTIONS)

# ============ BƯỚC 6: CHUYỂN SANG PANDAS (đã nhỏ) VÀ ĐÁNH LẠI ID ============
print("\n[6/7] Chuyển pandas, đánh lại ID, tạo items_meta.csv")
print("-" * 60)

review_df = review_ds.to_pandas()
del review_ds
gc.collect()
print(
    f"  -> pandas: {len(review_df):,} dòng, ~{review_df.memory_usage(deep=True).sum()/1e9:.2f} GB"
)

user2idx = {u: i for i, u in enumerate(sorted(review_df["user_id"].unique()))}
item2idx = {a: i for i, a in enumerate(sorted(review_df["parent_asin"].unique()))}
review_df["user_id_int"] = review_df["user_id"].map(user2idx).astype(np.int32)
review_df["item_id_int"] = review_df["parent_asin"].map(item2idx).astype(np.int32)
print(f"  -> {len(user2idx):,} users, {len(item2idx):,} items")

# --- Metadata: chỉ nạp title/category cho item còn lại ---
needed_asins = set(review_df["parent_asin"].unique())
print(f"  -> Cần metadata cho {len(needed_asins):,} items (thay vì toàn bộ meta)")

meta_ds = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",
    f"raw_meta_{CATEGORY}",
    split="full",
    trust_remote_code=True,
)
meta_ds = meta_ds.select_columns(["parent_asin", "title", "categories"])

title_map, category_map = {}, {}
for item in meta_ds:
    asin = item["parent_asin"]
    if asin is None or asin not in needed_asins:
        continue  # bỏ qua ngay — giảm map từ vài GB xuống vài chục MB
    title_map[asin] = item.get("title") or ""
    cats = item.get("categories") or []
    category_map[asin] = (
        cats[0]
        if isinstance(cats, list) and cats
        else (cats if isinstance(cats, str) else "")
    )
del meta_ds, needed_asins
gc.collect()

items_meta = (
    pd.DataFrame(
        {
            "item_id": [item2idx[a] for a in item2idx],
            "parent_asin": list(item2idx.keys()),
            "title": [title_map.get(a, "") for a in item2idx],
            "category": [category_map.get(a, "") for a in item2idx],
        }
    )
    .sort_values("item_id")
    .reset_index(drop=True)
)
items_meta.to_csv(os.path.join(OUTPUT_DIR, "items_meta.csv"), index=False)
del title_map, category_map
gc.collect()

# ============ BƯỚC 7: INTERACTIONS + CHIA TẬP ============
print("\n[7/7] Lưu interactions, chia train/val/test 8:1:1")
print("-" * 60)

interactions = pd.DataFrame(
    {
        "user_id": review_df["user_id_int"].astype(np.int32),
        "item_id": review_df["item_id_int"].astype(np.int32),
        "rating": review_df["rating"].astype(np.float32),
        "timestamp": review_df["timestamp"].astype(np.int64),
        "verified_purchase": review_df["verified_purchase"].astype(bool),
        "review_text": review_df["text"].astype(str),
    }
)
del review_df, user2idx, item2idx
gc.collect()

interactions.to_csv(os.path.join(OUTPUT_DIR, "interactions.csv"), index=False)

# Ghi đè thay vì tạo biến mới
interactions = interactions.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(
    drop=True
)
n = len(interactions)
n_train = int(n * TRAIN_RATIO)
n_val = int(n * VAL_RATIO)

interactions.iloc[:n_train].to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
interactions.iloc[n_train : n_train + n_val].to_csv(
    os.path.join(OUTPUT_DIR, "val.csv"), index=False
)
test = interactions.iloc[n_train + n_val :]
test.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)

print(f"\n[8/8] Lấy {N_TEST_NEGATIVES} test negatives cho mỗi test interaction")
test_negatives_path = os.path.join(OUTPUT_DIR, "test_negatives.csv")
with open(test_negatives_path, "w", newline="", encoding="utf-8") as negatives_file:
    writer = csv.DictWriter(
        negatives_file,
        fieldnames=["user_id", "positive_item_id", "negative_item_ids"],
    )
    writer.writeheader()
    n_test_negatives = 0
    for row in iter_test_negatives(
        test=test,
        interactions=interactions,
        n_items=interactions["item_id"].nunique(),
        n_negatives=N_TEST_NEGATIVES,
        random_seed=RANDOM_SEED,
    ):
        row["negative_item_ids"] = json.dumps(row["negative_item_ids"])
        writer.writerow(row)
        n_test_negatives += 1

print(f"  -> Train {n_train:,} | Val {n_val:,} | Test {n-n_train-n_val:,}")
print(f"  -> Test negatives: {n_test_negatives:,} dòng")
print("\nHOÀN TẤT.")

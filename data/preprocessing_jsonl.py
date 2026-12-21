import gc
import os

from datasets import load_dataset

from jsonl_export import write_reviews_jsonl_gz
from k_core import apply_k_core
from review_deduplication import keep_latest_user_item_reviews
from text_preprocessing import preprocess_review

CATEGORY = "Books"
YEAR = 2022
YEAR_START_MS = 1640995200000
YEAR_END_MS = 1672531200000
MIN_INTERACTIONS = 3
TRAIN_RATIO, VAL_RATIO = 0.8, 0.1
RANDOM_SEED = 42
OUTPUT_DIR = "processed_data_scratch"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "amazon_reviews_2022_processed.jsonl.gz")
os.makedirs(OUTPUT_DIR, exist_ok=True)

KEEP_COLS = [
    "user_id",
    "parent_asin",
    "rating",
    "timestamp",
    "verified_purchase",
    "text",
]


print("[1/6] Loading Amazon Books reviews...")
review_ds = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",
    f"raw_review_{CATEGORY}",
    split="full",
    trust_remote_code=True,
)
review_ds = review_ds.select_columns(KEEP_COLS)
print(f"  -> {len(review_ds):,} reviews")

print(f"\n[2/6] Filtering verified, complete reviews from {YEAR}...")
before = len(review_ds)
review_ds = review_ds.filter(
    lambda row: (
        row["timestamp"] is not None
        and YEAR_START_MS <= row["timestamp"] < YEAR_END_MS
        and row["verified_purchase"] is True
        and row["rating"] is not None
        and row["text"] is not None
        and bool(str(row["text"]).strip())
    )
)
print(f"  -> Removed {before - len(review_ds):,}; kept {len(review_ds):,}")
gc.collect()

print("\n[3/6] Cleaning review text and retaining English reviews...")


def preprocess_batch(batch):
    cleaned = [preprocess_review(text) for text in batch["text"]]
    return {
        "text": [text or "" for text in cleaned],
        "__keep__": [bool(text) for text in cleaned],
    }


review_ds = review_ds.map(preprocess_batch, batched=True, batch_size=1_000)
before = len(review_ds)
review_ds = review_ds.filter(lambda row: row["__keep__"]).remove_columns(["__keep__"])
print(f"  -> Removed {before - len(review_ds):,} empty/non-English reviews")
gc.collect()

print("\n[4/6] Keeping the latest review for each user-item pair...")
before = len(review_ds)
review_ds = keep_latest_user_item_reviews(review_ds)
print(f"  -> Removed {before - len(review_ds):,} duplicates")
gc.collect()

print(f"\n[5/6] Applying iterative k-core filtering (k={MIN_INTERACTIONS})...")
review_ds = apply_k_core(review_ds, k=MIN_INTERACTIONS)
review_df = review_ds.to_pandas()
del review_ds
gc.collect()

print("\n[6/6] Writing one gzip JSONL file with random split 8:1:1...")
train, val, test = write_reviews_jsonl_gz(
    reviews=review_df,
    output_path=OUTPUT_PATH,
    train_ratio=TRAIN_RATIO,
    val_ratio=VAL_RATIO,
    random_seed=RANDOM_SEED,
)
print(f"  -> Train {train:,} | Val {val:,} | Test {test:,}")
print(f"  -> Saved: {OUTPUT_PATH}")

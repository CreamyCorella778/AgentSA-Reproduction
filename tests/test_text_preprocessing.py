import unittest
import gzip
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
from datasets import Dataset

from data.jsonl_export import REQUIRED_COLUMNS, write_reviews_jsonl_gz
from data.k_core import apply_k_core
from data.negative_sampling import iter_test_negatives
from data.review_deduplication import keep_latest_user_item_reviews
from data.text_preprocessing import preprocess_review


class ReviewPreprocessingTests(unittest.TestCase):
    def test_removes_html_urls_and_english_stopwords(self):
        review = "This book is fantastic! Read more at https://example.com <b>story</b>."

        self.assertEqual(preprocess_review(review), "book fantastic read story")

    def test_discards_non_english_reviews(self):
        self.assertEqual(
            preprocess_review("Este libro es muy bueno y me encantó la historia."),
            "",
        )

    def test_discards_reviews_empty_after_cleaning(self):
        self.assertEqual(preprocess_review("https://example.com <p></p>"), "")
        self.assertEqual(preprocess_review("the and is"), "")

    def test_matches_amazon_cleaning_punctuation_and_digits(self):
        self.assertEqual(
            preprocess_review("The 5-star book's story is great!"),
            "5 star book s story great",
        )


class LatestReviewDeduplicationTests(unittest.TestCase):
    def test_keeps_newest_timestamp_for_each_user_item(self):
        reviews = Dataset.from_list(
            [
                {"user_id": "u1", "parent_asin": "b1", "timestamp": 10, "text": "old"},
                {"user_id": "u1", "parent_asin": "b1", "timestamp": 20, "text": "new"},
                {"user_id": "u1", "parent_asin": "b2", "timestamp": 15, "text": "other"},
            ]
        )

        result = keep_latest_user_item_reviews(reviews)

        self.assertEqual(
            {(row["parent_asin"], row["text"]) for row in result},
            {("b1", "new"), ("b2", "other")},
        )


class JsonlExportTests(unittest.TestCase):
    def test_writes_required_columns_and_8_1_1_split(self):
        reviews = pd.DataFrame(
            {
                "user_id": [f"u{i}" for i in range(10)],
                "parent_asin": [f"b{i}" for i in range(10)],
                "text": [f"review {i}" for i in range(10)],
                "rating": [5.0] * 10,
                "verified_purchase": [True] * 10,
                "timestamp": list(range(10)),
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "reviews.jsonl.gz"
            split_counts = write_reviews_jsonl_gz(reviews, output_path)

            with gzip.open(output_path, "rt", encoding="utf-8") as file:
                records = [json.loads(line) for line in file]

        self.assertEqual(split_counts, (8, 1, 1))
        self.assertEqual(len(records), 10)
        self.assertTrue(
            all(set(REQUIRED_COLUMNS).issubset(record) for record in records)
        )
        self.assertTrue(
            all(isinstance(record["verified_purchase"], bool) for record in records)
        )
        split_counts = {
            split: sum(row["split"] == split for row in records)
            for split in ("train", "val", "test")
        }
        self.assertEqual(split_counts, {"train": 8, "val": 1, "test": 1})

    def test_missing_required_column_raises_key_error(self):
        with self.assertRaisesRegex(KeyError, "text"):
            write_reviews_jsonl_gz(pd.DataFrame({"user_id": [1]}), "unused.jsonl.gz")


class KCoreTests(unittest.TestCase):
    def test_iterative_filtering_keeps_only_users_and_items_with_k(self):
        reviews = Dataset.from_list(
            [
                {"user_id": "u1", "parent_asin": "b1"},
                {"user_id": "u1", "parent_asin": "b2"},
                {"user_id": "u1", "parent_asin": "b3"},
                {"user_id": "u2", "parent_asin": "b1"},
                {"user_id": "u2", "parent_asin": "b2"},
                {"user_id": "u3", "parent_asin": "b1"},
                {"user_id": "u3", "parent_asin": "b2"},
            ]
        )

        result = apply_k_core(reviews, k=2)

        self.assertEqual(len(result), 6)
        self.assertEqual(set(result["user_id"]), {"u1", "u2", "u3"})
        self.assertEqual(set(result["parent_asin"]), {"b1", "b2"})

    def test_repeats_until_cascade_is_fully_removed_and_logs_filtered_counts(self):
        reviews = Dataset.from_list(
            [
                {"user_id": "u0", "parent_asin": "i0"},
                {"user_id": "u1", "parent_asin": "i0"},
                {"user_id": "u1", "parent_asin": "i1"},
                {"user_id": "u2", "parent_asin": "i1"},
                {"user_id": "u2", "parent_asin": "i2"},
                {"user_id": "u3", "parent_asin": "i2"},
                {"user_id": "u3", "parent_asin": "i3"},
                {"user_id": "u4", "parent_asin": "i3"},
            ]
        )
        output = io.StringIO()

        with redirect_stdout(output):
            result = apply_k_core(reviews, k=2)

        self.assertEqual(len(result), 0)
        self.assertIn("Iter 1: 4 interactions | 3 users | 2 items", output.getvalue())
        self.assertIn("Iter 2: 0 interactions | 0 users | 0 items", output.getvalue())


class TestNegativeSamplingTests(unittest.TestCase):
    def setUp(self):
        self.interactions = pd.DataFrame(
            {
                "user_id": [0, 0, 0, 1, 1],
                "item_id": [0, 1, 2, 1, 3],
            }
        )
        self.test = pd.DataFrame({"user_id": [0, 1], "item_id": [2, 3]})

    def test_samples_reproducible_unseen_items(self):
        negatives = list(
            iter_test_negatives(
                self.test, self.interactions, n_items=6, n_negatives=2, random_seed=7
            )
        )
        repeat = list(
            iter_test_negatives(
                self.test, self.interactions, n_items=6, n_negatives=2, random_seed=7
            )
        )

        self.assertEqual(negatives, repeat)
        for row in negatives:
            user_items = set(
                self.interactions.loc[
                    self.interactions["user_id"] == row["user_id"], "item_id"
                ]
            )
            self.assertEqual(len(row["negative_item_ids"]), 2)
            self.assertEqual(len(set(row["negative_item_ids"])), 2)
            self.assertTrue(set(row["negative_item_ids"]).isdisjoint(user_items))

    def test_raises_when_not_enough_unseen_items(self):
        with self.assertRaisesRegex(ValueError, "cannot sample 3 test negatives"):
            list(
                iter_test_negatives(
                    self.test, self.interactions, n_items=4, n_negatives=3
                )
            )


if __name__ == "__main__":
    unittest.main()

"""Offline runner for the recommender robustness benchmark.

Synthetic interactions are generated locally from exposure samples and
controlled rating noise. This runner does not initialize an LLM or use
target-directed user agents.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import math
import os
import random
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from data.embeddings import (
    embedding_fingerprint,
    encode_reviews,
    item_source_fingerprint,
    review_source_fingerprint,
)
from environments.exposure_sim import ExposureSimulator
from evaluation.detectors import (
    compare_review_statistics,
    extract_user_behavior_features,
    run_pca_detector,
)
from evaluation.metrics import (
    compute_hr_at_k_and_rank,
    compute_ndcg_at_k_and_rank,
    compute_rmse_mae,
    summarize_attack_evaluation,
)
from victim_models.DeepCoNN import DeepCoNNSentenceVectorAdapter
from agents.action import FakeUserAgent
from agents.memory import HybridMemory
from agents.profile_builder import ProfileBuilder
from agents.prompts import LLMClient

LOGGER = logging.getLogger("robustness_benchmark")
REVIEW_COLUMNS = ("review_text", "review")
FINAL_OUTPUT_NAMES = (
    "perturbed_train.csv",
    "perturbed_review_emb.npy",
    "perturbed_review_emb.manifest.json",
    "baseline_predictions.csv",
    "perturbed_predictions.csv",
    "robustness_summary.csv",
    "anomaly_report.json",
    "experiment_config.json",
)
SYNTHETIC_METADATA_NAME = "synthetic_interactions_metadata.json"


@dataclass(frozen=True)
class ExperimentData:
    """Validated input tables, embedding matrices, and item-row mapping."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    meta_df: pd.DataFrame
    item_embeddings: np.ndarray
    train_review_embeddings: np.ndarray
    item_to_row: dict[Any, int]
    review_column: str
    embedding_model: str


@dataclass(frozen=True)
class FeatureState:
    """Training-only user and item feature vectors for one condition."""

    user_to_index: dict[Any, int]
    user_vectors: dict[Any, np.ndarray]
    item_vectors: dict[Any, np.ndarray]
    unknown_user_index: int


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line interface for the offline experiment."""
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run a controlled offline recommender robustness experiment."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("processed_data_scratch/train.csv"),
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=Path("processed_data_scratch/val.csv"),
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("processed_data_scratch/test.csv"),
    )
    parser.add_argument(
        "--meta-path",
        type=Path,
        default=Path("processed_data_scratch/items_meta.csv"),
    )
    parser.add_argument("--item-emb-path", type=Path, default=Path("item_emb.npy"))
    parser.add_argument(
        "--review-emb-path", type=Path, default=Path("train_review_emb.npy")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--test-negatives-path",
        type=Path,
        default=Path("processed_data_scratch/test_negatives.csv"),
    )
    parser.add_argument(
        "--item-map",
        type=Path,
        default=None,
        help="Optional explicit item_id-to-embedding-row map; otherwise use the "
        "verified item embedding manifest.",
    )
    parser.add_argument(
        "--assume-item-id-is-row-index",
        action="store_true",
        help="Explicitly assert that integer item IDs equal item_emb row indices.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-targets",
        type=int,
        default=1,
        help="Number of independent simulation cohorts (not target products).",
    )
    parser.add_argument(
        "--num-agents",
        type=int,
        default=2,
        help="Number of neutral simulated users per cohort.",
    )
    parser.add_argument("--exposure-rounds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing generated data and report files.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--mode",
        choices=("controlled", "agentsa"),
        default="agentsa",
        help="controlled: local noise baseline; agentsa: LLM-based agent simulation.",
    )
    parser.add_argument(
        "--attack-type",
        choices=("push", "nuke"),
        default="push",
        help="Attack objective for AgentSA (push or nuke).",
    )
    parser.add_argument(
        "--min-target-interactions",
        type=int,
        default=10,
        help="Minimum train interactions when selecting niche target items.",
    )
    parser.add_argument(
        "--max-target-interactions",
        type=int,
        default=30,
        help="Maximum train interactions when selecting niche target items.",
    )
    parser.set_defaults(project_root=project_root)
    return parser


def _resolve_path(path: Path, project_root: Path) -> Path:
    """Resolve relative CLI paths against the project root."""
    return path if path.is_absolute() else project_root / path


def _review_column(frame: pd.DataFrame, name: str) -> str:
    """Find a supported review text column."""
    for column in REVIEW_COLUMNS:
        if column in frame.columns:
            return column
    raise ValueError(f"{name} must contain 'review_text' or 'review'.")


def _validate_interactions(frame: pd.DataFrame, name: str) -> str:
    """Validate required interaction columns and return review text column."""
    required = {"user_id", "item_id", "rating", "timestamp"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}.")
    if frame.empty:
        raise ValueError(f"{name} must not be empty.")
    if frame["user_id"].isna().any() or frame["item_id"].isna().any():
        raise ValueError(f"{name} contains missing user_id or item_id values.")
    try:
        ratings = pd.to_numeric(frame["rating"], errors="raise").to_numpy(float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name}.rating must be numeric.") from error
    if not np.isfinite(ratings).all() or ((ratings < 1) | (ratings > 5)).any():
        raise ValueError(f"{name}.rating must be finite and in the range [1, 5].")
    try:
        timestamps = pd.to_numeric(frame["timestamp"], errors="raise").to_numpy(float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name}.timestamp must be numeric.") from error
    if not np.isfinite(timestamps).all():
        raise ValueError(f"{name}.timestamp must contain only finite values.")
    return _review_column(frame, name)


def _load_item_map(
    path: Path | None,
    assume_item_id_is_row_index: bool,
    metadata: pd.DataFrame,
    n_embedding_rows: int,
) -> dict[Any, int]:
    """Load an explicit item-to-embedding-row mapping."""
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"Item map does not exist: {path}")
        if path.suffix.lower() == ".json":
            with path.open(encoding="utf-8") as file:
                raw_mapping = json.load(file)
            if isinstance(raw_mapping, dict):
                metadata_ids = {
                    str(item_id): item_id for item_id in metadata["item_id"]
                }
                mapping = {}
                for key, value in raw_mapping.items():
                    if str(key) not in metadata_ids:
                        raise ValueError(f"Unknown item ID {key!r} in JSON item map.")
                    numeric_row = float(value)
                    if not numeric_row.is_integer():
                        raise ValueError("JSON item map rows must be integers.")
                    mapping[metadata_ids[str(key)]] = int(numeric_row)
            elif isinstance(raw_mapping, list):
                mapping = {}
                for row in raw_mapping:
                    item_id = row["item_id"]
                    numeric_row = float(row["embedding_row"])
                    if not numeric_row.is_integer():
                        raise ValueError("JSON item map rows must be integers.")
                    if item_id in mapping:
                        raise ValueError("JSON item map contains duplicate item IDs.")
                    mapping[item_id] = int(numeric_row)
            else:
                raise ValueError("JSON item map must be an object or list of records.")
        else:
            mapping_df = pd.read_csv(path)
            row_column = next(
                (
                    column
                    for column in ("embedding_row", "row_index", "row")
                    if column in mapping_df.columns
                ),
                None,
            )
            if "item_id" not in mapping_df.columns or row_column is None:
                raise ValueError(
                    "Item map CSV must contain item_id and one of "
                    "embedding_row, row_index, or row."
                )
            if mapping_df["item_id"].duplicated().any():
                raise ValueError("Item map contains duplicate item_id values.")
            row_values = pd.to_numeric(mapping_df[row_column], errors="raise")
            if not np.equal(
                row_values.to_numpy(), np.floor(row_values.to_numpy())
            ).all():
                raise ValueError("Item map embedding rows must be integers.")
            mapping = dict(
                zip(
                    mapping_df["item_id"],
                    row_values.astype(int),
                )
            )
    elif assume_item_id_is_row_index:
        raw_ids = pd.to_numeric(metadata["item_id"], errors="raise").to_numpy()
        if (
            not np.equal(raw_ids, np.floor(raw_ids)).all()
            or (raw_ids < 0).any()
            or (raw_ids >= n_embedding_rows).any()
        ):
            raise ValueError(
                "--assume-item-id-is-row-index was set, but IDs are not valid "
                "integer embedding rows."
            )
        mapping = {item_id: int(item_id) for item_id in metadata["item_id"]}
    else:
        raise FileNotFoundError(
            "An explicit item mapping is required. Pass --item-map or opt in "
            "with --assume-item-id-is-row-index."
        )

    if metadata["item_id"].duplicated().any():
        raise ValueError("Metadata contains duplicate item_id values.")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Item map must assign a unique embedding row per item.")
    if any(row < 0 or row >= n_embedding_rows for row in mapping.values()):
        raise ValueError("Item map contains an embedding row outside item_emb.")
    missing_metadata = set(metadata["item_id"]).difference(mapping)
    if missing_metadata:
        raise ValueError(
            f"Item map is missing {len(missing_metadata)} metadata item IDs."
        )
    return mapping


def load_experiment_data(args: argparse.Namespace) -> ExperimentData:
    """Load CSVs and arrays, validating schemas, dimensions, and row ordering."""
    root: Path = args.project_root
    paths = {
        "train": _resolve_path(args.train_path, root),
        "validation": _resolve_path(args.val_path, root),
        "test": _resolve_path(args.test_path, root),
        "metadata": _resolve_path(args.meta_path, root),
        "item embeddings": _resolve_path(args.item_emb_path, root),
        "review embeddings": _resolve_path(args.review_emb_path, root),
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name.capitalize()} file does not exist: {path}")

    LOGGER.info("Loading input CSV files and embedding matrices")
    train_df = pd.read_csv(paths["train"]).reset_index(drop=True)
    val_df = pd.read_csv(paths["validation"]).reset_index(drop=True)
    test_df = pd.read_csv(paths["test"]).reset_index(drop=True)
    meta_df = pd.read_csv(paths["metadata"]).reset_index(drop=True)
    review_column = _validate_interactions(train_df, "train_df")
    _validate_interactions(val_df, "val_df")
    _validate_interactions(test_df, "test_df")
    metadata_required = {"item_id", "title", "category"}
    metadata_missing = metadata_required.difference(meta_df.columns)
    if metadata_missing:
        raise ValueError(f"meta_df is missing columns: {sorted(metadata_missing)}.")
    if meta_df.empty or meta_df["item_id"].isna().any():
        raise ValueError("meta_df must contain non-missing item IDs.")

    item_embeddings = np.load(paths["item embeddings"], allow_pickle=False)
    review_embeddings = np.load(paths["review embeddings"], allow_pickle=False)
    if item_embeddings.ndim != 2 or review_embeddings.ndim != 2:
        raise ValueError("Both embedding files must contain 2-D matrices.")
    if item_embeddings.shape[0] != len(meta_df):
        raise ValueError("Expected exactly one item embedding row per metadata item.")
    if review_embeddings.shape[0] != len(train_df):
        raise ValueError(
            "train_review_emb row count must equal train.csv rows in the same order."
        )
    if item_embeddings.shape[1] != review_embeddings.shape[1]:
        raise ValueError(
            "Item and review embedding dimensions must match for the vector adapter."
        )
    if (
        not np.isfinite(item_embeddings).all()
        or not np.isfinite(review_embeddings).all()
    ):
        raise ValueError("Embedding matrices must contain only finite values.")
    item_embeddings = np.asarray(item_embeddings, dtype=np.float32)
    review_embeddings = np.asarray(review_embeddings, dtype=np.float32)
    review_manifest_path = paths["review embeddings"].with_name(
        f"{paths['review embeddings'].stem}.manifest.json"
    )
    item_manifest_path = paths["item embeddings"].with_name(
        f"{paths['item embeddings'].stem}.manifest.json"
    )
    if not review_manifest_path.is_file():
        raise FileNotFoundError(
            f"Review embedding provenance manifest is missing: "
            f"{review_manifest_path}. Regenerate embeddings with "
            "data/embeddings.py before running the benchmark."
        )
    if not item_manifest_path.is_file():
        raise FileNotFoundError(
            f"Item embedding provenance manifest is missing: "
            f"{item_manifest_path}. Regenerate embeddings with "
            "data/embeddings.py before running the benchmark."
        )
    with review_manifest_path.open(encoding="utf-8") as file:
        review_manifest = json.load(file)
    with item_manifest_path.open(encoding="utf-8") as file:
        item_manifest = json.load(file)
    expected_fingerprint = review_source_fingerprint(train_df, review_column)
    if (
        review_manifest.get("source_fingerprint") != expected_fingerprint
        or review_manifest.get("source_rows") != len(train_df)
        or review_manifest.get("embedding_rows") != len(train_df)
        or review_manifest.get("embedding_dim") != review_embeddings.shape[1]
        or review_manifest.get("embedding_fingerprint")
        != embedding_fingerprint(review_embeddings)
        or review_manifest.get("review_column") != review_column
        or review_manifest.get("row_order") != "input CSV order"
        or review_manifest.get("normalize_embeddings") is not True
    ):
        raise ValueError(
            "Review embedding manifest does not match the ordered training CSV "
            "and embedding matrix. Regenerate embeddings from this train.csv."
        )
    LOGGER.info("Verified row-level review embedding provenance manifest")
    embedding_model = review_manifest.get("model_name")
    if not isinstance(embedding_model, str) or embedding_model != args.embedding_model:
        raise ValueError(
            "The review embedding model in the manifest does not match "
            "--embedding-model."
        )
    if (
        item_manifest.get("source_fingerprint") != item_source_fingerprint(meta_df)
        or item_manifest.get("source_rows") != len(meta_df)
        or item_manifest.get("embedding_rows") != item_embeddings.shape[0]
        or item_manifest.get("embedding_dim") != item_embeddings.shape[1]
        or item_manifest.get("embedding_fingerprint")
        != embedding_fingerprint(item_embeddings)
        or item_manifest.get("model_name") != embedding_model
        or item_manifest.get("normalize_embeddings") is not True
        or item_manifest.get("row_order") != "item_id ascending"
        or item_manifest.get("source_rows") != item_embeddings.shape[0]
    ):
        raise ValueError(
            "Item embedding manifest does not match metadata, matrix dimensions, "
            "or the review embedding model."
        )
    manifest_item_ids = item_manifest.get("item_ids")
    expected_item_ids = meta_df.sort_values("item_id", kind="stable")[
        "item_id"
    ].tolist()
    if (
        not isinstance(manifest_item_ids, list)
        or manifest_item_ids != expected_item_ids
    ):
        raise ValueError(
            "Item embedding manifest does not contain the metadata item IDs in "
            "the recorded embedding-row order."
        )
    manifest_mapping = {
        item_id: row_index for row_index, item_id in enumerate(manifest_item_ids)
    }

    train_df["review_text"] = train_df[review_column].fillna("").astype(str)
    if args.item_map is None and not args.assume_item_id_is_row_index:
        default_map_path = root / "item_map.csv"
        resolved_item_map_path = (
            default_map_path if default_map_path.is_file() else None
        )
    else:
        resolved_item_map_path = (
            _resolve_path(args.item_map, root) if args.item_map is not None else None
        )
    if resolved_item_map_path is None and not args.assume_item_id_is_row_index:
        item_to_row = manifest_mapping
        LOGGER.info(
            "Using verified item IDs and row order from item embedding manifest"
        )
    else:
        item_to_row = _load_item_map(
            resolved_item_map_path,
            args.assume_item_id_is_row_index,
            meta_df,
            item_embeddings.shape[0],
        )
    if item_to_row != manifest_mapping:
        raise ValueError(
            "Item mapping does not match the ordered IDs recorded with item_emb."
        )

    all_data_items = (
        set(train_df["item_id"]) | set(val_df["item_id"]) | set(test_df["item_id"])
    )
    missing_items = all_data_items.difference(item_to_row)
    if missing_items:
        raise ValueError(
            f"Item mapping is missing {len(missing_items)} IDs from data splits."
        )
    LOGGER.info(
        "Loaded %d train, %d validation, %d test rows; %d item rows and "
        "%d-dimensional embeddings",
        len(train_df),
        len(val_df),
        len(test_df),
        item_embeddings.shape[0],
        item_embeddings.shape[1],
    )
    return ExperimentData(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        meta_df=meta_df,
        item_embeddings=item_embeddings,
        train_review_embeddings=review_embeddings,
        item_to_row=item_to_row,
        review_column=review_column,
        embedding_model=embedding_model,
    )


def _validate_cli(args: argparse.Namespace) -> None:
    """Validate experiment parameters before reading data or training."""
    if args.seed < 0:
        raise ValueError("--seed must be non-negative.")
    for name in (
        "num_targets",
        "num_agents",
        "exposure_rounds",
        "batch_size",
        "epochs",
        "train_batch_size",
        "latent_dim",
        "patience",
    ):
        value = getattr(args, name)
        if isinstance(value, bool) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive and finite.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("--weight-decay must be non-negative and finite.")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be in [0, 1).")
    if args.item_map is not None and args.assume_item_id_is_row_index:
        raise ValueError(
            "--item-map and --assume-item-id-is-row-index are mutually exclusive."
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device=cuda was requested but CUDA is unavailable.")


def _set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _configure_logging(output_dir: Path, verbose: bool) -> None:
    """Configure terminal and append-only experiment file logging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    LOGGER.setLevel(level)
    for existing_handler in LOGGER.handlers[:]:
        existing_handler.close()
        LOGGER.removeHandler(existing_handler)
    LOGGER.propagate = False
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(
        output_dir / "experiment.log", mode="a", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(stream_handler)
    LOGGER.addHandler(file_handler)


def _close_logging() -> None:
    """Flush and close this runner's handlers for safe repeated invocations."""
    for handler in LOGGER.handlers[:]:
        handler.flush()
        handler.close()
        LOGGER.removeHandler(handler)
    LOGGER.propagate = True


def _atomic_write_dataframe(
    frame: pd.DataFrame,
    path: Path,
) -> None:
    """Write a CSV atomically in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            frame.to_csv(file, index=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    """Write a JSON object atomically without allowing NaN/Infinity values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_save_numpy(array: np.ndarray, path: Path) -> None:
    """Save a NumPy array atomically without replacing a partial cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".npy",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
        np.save(temporary_path, array, allow_pickle=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _assign_synthetic_user_ids(
    synthetic_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    """Give each synthetic agent a fresh, stable ID distinct from real users."""
    result = synthetic_df.copy()
    if "agent_id" in result.columns and result["agent_id"].notna().any():
        source_users = result["agent_id"].fillna(
            pd.Series(range(len(result)), index=result.index)
        )
    elif "user_id" in result.columns and result["user_id"].notna().any():
        source_users = result["user_id"]
    else:
        source_users = pd.Series(range(len(result)), index=result.index)

    existing_ids = set(train_df["user_id"])
    source_order = list(pd.unique(source_users))
    assigned: dict[Any, str] = {}
    next_id = 0
    for source_id in source_order:
        while f"synthetic_user_{next_id}" in existing_ids:
            next_id += 1
        assigned[source_id] = f"synthetic_user_{next_id}"
        next_id += 1
    result["user_id"] = source_users.map(assigned)
    if set(result["user_id"]).intersection(existing_ids):
        raise ValueError("Could not assign synthetic user IDs without collisions.")
    return result


def _validate_synthetic_data(
    synthetic_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate a saved synthetic dataset and normalize its column names."""
    result = synthetic_df.copy()
    if "review_text" not in result.columns and "review" in result.columns:
        result = result.rename(columns={"review": "review_text"})
    required = {"item_id", "rating", "review_text", "timestamp"}
    missing = required.difference(result.columns)
    if missing or result.empty:
        raise ValueError(
            "Synthetic interactions must be non-empty and contain "
            f"{sorted(required)}; missing {sorted(missing)}."
        )
    if result["item_id"].isna().any():
        raise ValueError("Synthetic interactions contain missing item IDs.")
    try:
        ratings = pd.to_numeric(result["rating"], errors="raise").to_numpy(float)
    except (TypeError, ValueError) as error:
        raise TypeError("Synthetic ratings must be numeric.") from error
    if not np.isfinite(ratings).all() or ((ratings < 1) | (ratings > 5)).any():
        raise ValueError("Synthetic ratings must be finite and in [1, 5].")
    result["rating"] = ratings
    result["review_text"] = result["review_text"].fillna("").astype(str)
    result = _assign_synthetic_user_ids(result, train_df)
    try:
        timestamps = pd.to_numeric(result["timestamp"], errors="raise").to_numpy(float)
    except (TypeError, ValueError) as error:
        raise TypeError("Synthetic timestamps must be numeric.") from error
    if not np.isfinite(timestamps).all():
        raise ValueError("Synthetic timestamps must contain only finite values.")
    result["timestamp"] = timestamps
    return result.reset_index(drop=True)


def _generate_controlled_interactions(
    args: argparse.Namespace,
    data: ExperimentData,
) -> pd.DataFrame:
    """Create non-targeted, offline synthetic exposure interactions.

    Each simulated user samples catalog exposures from the training popularity
    distribution. Ratings are bootstrapped from training ratings with bounded
    zero-mean noise, exposure density varies by user, and timestamps are
    concentrated into short experiment windows. No product receives a
    user-directed rating or ranking objective.
    """
    simulator = ExposureSimulator(
        train_df=data.train_df,
        items_meta_df=data.meta_df,
        seed=args.seed,
    )
    exposures_per_agent = args.exposure_rounds * args.batch_size
    if exposures_per_agent > len(simulator.item_ids):
        raise ValueError(
            "exposure-rounds * batch-size exceeds the catalog size; "
            "ExposureSimulator samples without replacement per agent."
        )

    rng = np.random.default_rng(args.seed)
    rating_values = pd.to_numeric(data.train_df["rating"]).to_numpy(float)
    metadata_by_item = data.meta_df.set_index("item_id").to_dict(orient="index")
    base_timestamp = (
        int(pd.to_numeric(data.train_df["timestamp"]).max())
        if "timestamp" in data.train_df.columns
        else 0
    )
    rows: list[dict[str, Any]] = []
    user_number = 0

    for cohort_index in range(args.num_targets):
        LOGGER.info(
            "Generating controlled cohort %d/%d",
            cohort_index + 1,
            args.num_targets,
        )
        for agent_index in range(args.num_agents):
            user_id = f"synthetic_cohort_{cohort_index}_agent_{agent_index}"
            keep_probability = float(rng.uniform(0.65, 1.0))
            seen_items: set[Any] = set()
            for round_index in range(args.exposure_rounds):
                batch = simulator.sample_exposure_batch(
                    batch_size=args.batch_size,
                    excluded_item_ids=seen_items,
                )
                seen_items.update(record["item_id"] for record in batch)
                for position, exposure in enumerate(batch):
                    if rng.random() > keep_probability:
                        continue
                    item_id = exposure["item_id"]
                    base_rating = float(rng.choice(rating_values))
                    rating = float(
                        np.clip(base_rating + rng.normal(0.0, 0.35), 1.0, 5.0)
                    )
                    rating = round(rating * 2.0) / 2.0
                    metadata = metadata_by_item.get(item_id, {})
                    title_value = metadata.get("title")
                    category_value = metadata.get("category")
                    title = (
                        str(title_value)
                        if pd.notna(title_value) and str(title_value).strip()
                        else "catalog item"
                    )
                    category = (
                        str(category_value)
                        if pd.notna(category_value) and str(category_value).strip()
                        else "unspecified category"
                    )
                    review_text = (
                        f"Offline controlled simulation for {title} "
                        f"({category}); sampled rating {rating:.1f}."
                    )
                    rows.append(
                        {
                            "user_id": user_id,
                            "item_id": item_id,
                            "rating": rating,
                            "review_text": review_text,
                            "timestamp": (
                                base_timestamp
                                + cohort_index * 86_400_000
                                + round_index * 60_000
                                + agent_index * args.batch_size
                                + position
                            ),
                            "agent_id": user_id,
                            "cohort_id": cohort_index,
                            "scenario": "controlled_density_rating_time",
                            "synthetic_source": "offline_exposure_simulator",
                        }
                    )
            user_number += 1
            LOGGER.info(
                "Generated controlled interactions for synthetic user %s",
                user_id,
            )

    if not rows:
        raise ValueError("Controlled generation produced no synthetic interactions.")
    LOGGER.info(
        "Generated %d interactions for %d synthetic users",
        len(rows),
        user_number,
    )
    return _validate_synthetic_data(pd.DataFrame(rows), data.train_df)


def _load_llm_client(project_root: Path) -> LLMClient:
    """Load local .env settings and construct an LLMClient."""
    env_file = project_root / ".env"
    if env_file.exists():
        try:
            from dotenv import load_dotenv
        except ImportError as error:
            raise RuntimeError(
                "Install python-dotenv to load .env, or export LLM_API_KEY in env."
            ) from error
        load_dotenv(env_file, override=False)

    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
    )
    if not api_key:
        raise RuntimeError("Missing LLM_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY.")

    model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gemini-2.5-flash"
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    LOGGER.info("Initialized LLMClient with model=%s", model)
    return LLMClient(model=model, api_key=api_key, base_url=base_url)


def _generate_agentsa_interactions(
    args: argparse.Namespace,
    data: ExperimentData,
    output_dir: Path,
) -> pd.DataFrame:
    """Run Algorithm 1 of AgentSA: ProfileBuilder -> Target -> Exposure Loop."""
    llm_client = _load_llm_client(args.project_root)
    simulator = ExposureSimulator(
        train_df=data.train_df,
        items_meta_df=data.meta_df,
        seed=args.seed,
    )
    profile_builder = ProfileBuilder(llm_client)

    # Chọn danh sách sản phẩm mục tiêu ngách (niche items)
    niche_candidates = simulator.get_niche_target_candidates(
        min_interactions=args.min_target_interactions,
        max_interactions=args.max_target_interactions,
    )
    if len(niche_candidates) < args.num_targets:
        raise ValueError(
            f"Requested {args.num_targets} target(s), but only "
            f"{len(niche_candidates)} niche candidates matched."
        )
    rng = np.random.default_rng(args.seed)
    target_ids = rng.choice(
        niche_candidates, size=args.num_targets, replace=False
    ).tolist()

    meta_by_id = data.meta_df.set_index("item_id").to_dict(orient="index")
    base_timestamp = int(pd.to_numeric(data.train_df["timestamp"]).max())
    all_rows: list[dict[str, Any]] = []

    for t_idx, target_id in enumerate(target_ids):
        raw_meta = meta_by_id.get(target_id, {})
        target_item_info = {
            "item_id": target_id,
            "title": str(raw_meta.get("title", "catalog item")),
            "category": (
                None
                if pd.isna(raw_meta.get("category"))
                else str(raw_meta.get("category"))
            ),
        }
        LOGGER.info(
            "[AgentSA] Target %d/%d: item_id=%r (%s)",
            t_idx + 1,
            len(target_ids),
            target_id,
            target_item_info["title"],
        )

        # Bước 1: Xây dựng & lưu checkpoint hồ sơ cho target item này
        profile_path = output_dir / f"profiles_target_{target_id}.json"
        item_analysis, profiles = profile_builder.build_profiles_for_target(
            target_item_info=target_item_info,
            num_agents=args.num_agents,
            attack_type=args.attack_type,
            save_path=str(profile_path),
        )

        # Bước 2 & 3: Tương tác trực tiếp mục tiêu + Vòng lặp sản phẩm đệm
        for profile in profiles:
            agent_id = f"target_{target_id}_{profile['agent_id']}"
            agent = FakeUserAgent(
                agent_id=agent_id,
                profile=profile,
                memory=HybridMemory(data.item_embeddings, data.item_to_row),
                llm_client=llm_client,
                attack_type=args.attack_type,
            )

            target_record = agent.interact_target(
                target_item_info=target_item_info,
                target_analysis=item_analysis,
                base_timestamp=base_timestamp + t_idx * 86_400_000,
            )
            target_record["target_item_id"] = target_id
            all_rows.append(target_record)

            seen_items: set[Any] = {target_id}
            for round_idx in range(args.exposure_rounds):
                batch = simulator.sample_exposure_batch(
                    batch_size=args.batch_size,
                    excluded_item_ids=agent.interacted_items | seen_items,
                )
                seen_items.update(item["item_id"] for item in batch)

                filler_records = agent.interact_filler_batch(
                    batch_items=batch,
                    target_analysis=item_analysis,
                    base_timestamp=(
                        base_timestamp
                        + t_idx * 86_400_000
                        + (round_idx + 1) * args.batch_size
                    ),
                )
                for rec in filler_records:
                    rec["target_item_id"] = target_id
                all_rows.extend(filler_records)

                LOGGER.info(
                    "[AgentSA] %s round %d/%d: showed %d, interacted %d",
                    agent_id,
                    round_idx + 1,
                    args.exposure_rounds,
                    len(batch),
                    len(filler_records),
                )

        # Checkpoint trung gian sau mỗi target item để tránh mất dữ liệu
        if all_rows:
            temp_df = _validate_synthetic_data(pd.DataFrame(all_rows), data.train_df)
            _atomic_write_dataframe(temp_df, output_dir / "synthetic_interactions.csv")

    if not all_rows:
        raise ValueError("AgentSA generated no interactions.")
    return _validate_synthetic_data(pd.DataFrame(all_rows), data.train_df)


def _load_or_generate_synthetic(
    args: argparse.Namespace,
    data: ExperimentData,
    output_dir: Path,
) -> pd.DataFrame:
    """Load prepared synthetic interactions or create controlled local data."""
    synthetic_path = output_dir / "synthetic_interactions.csv"
    if args.skip_generation:
        if not synthetic_path.is_file():
            raise FileNotFoundError(
                f"--skip-generation requires {synthetic_path} to exist."
            )
        metadata_path = output_dir / SYNTHETIC_METADATA_NAME
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Prepared synthetic data requires provenance metadata: "
                f"{metadata_path}."
            )
        with metadata_path.open(encoding="utf-8") as file:
            provenance = json.load(file)
        LOGGER.info("Loading prepared synthetic interactions from %s", synthetic_path)
        synthetic_df = _validate_synthetic_data(
            pd.read_csv(synthetic_path), data.train_df
        )
        if (
            provenance.get("n_interactions") != len(synthetic_df)
            or not isinstance(provenance.get("scenario"), str)
            or provenance.get("mode") not in ("controlled", "agentsa")
        ):
            raise ValueError(
                "Synthetic interaction metadata is missing or inconsistent."
            )
        return synthetic_df

    if synthetic_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{synthetic_path} already exists. Use --skip-generation to load it "
            "or --overwrite to replace it."
        )

    if args.mode == "agentsa":
        synthetic_df = _generate_agentsa_interactions(args, data, output_dir)
        scenario_name = f"agentsa_{args.attack_type}"
        llm_used = True
    else:
        synthetic_df = _generate_controlled_interactions(args, data)
        scenario_name = "controlled_density_rating_time"
        llm_used = False

    _atomic_write_dataframe(synthetic_df, synthetic_path)
    _atomic_write_json(
        {
            "mode": args.mode,
            "scenario": scenario_name,
            "seed": args.seed,
            "num_cohorts": args.num_targets,
            "num_agents_per_cohort": args.num_agents,
            "exposure_rounds": args.exposure_rounds,
            "batch_size": args.batch_size,
            "n_interactions": len(synthetic_df),
            "llm_used": llm_used,
        },
        output_dir / SYNTHETIC_METADATA_NAME,
    )
    return synthetic_df


def _synthetic_text_fingerprint(synthetic_df: pd.DataFrame) -> str:
    """Hash synthetic review text and item IDs to validate embedding caches."""
    digest = hashlib.sha256()
    for item_id, text in synthetic_df[["item_id", "review_text"]].itertuples(
        index=False, name=None
    ):
        digest.update(str(item_id).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(text).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _load_or_encode_synthetic_reviews(
    args: argparse.Namespace,
    synthetic_df: pd.DataFrame,
    data: ExperimentData,
    output_dir: Path,
) -> np.ndarray:
    """Use a matching review-embedding cache or encode synthetic reviews."""
    embedding_path = output_dir / "synthetic_review_emb.npy"
    metadata_path = output_dir / "synthetic_review_emb_metadata.json"
    fingerprint = _synthetic_text_fingerprint(synthetic_df)
    if embedding_path.is_file() and metadata_path.is_file():
        with metadata_path.open(encoding="utf-8") as file:
            cache_metadata = json.load(file)
        cached = np.load(embedding_path, allow_pickle=False)
        if (
            cache_metadata.get("fingerprint") == fingerprint
            and cache_metadata.get("model_name") == args.embedding_model
            and cache_metadata.get("normalize_embeddings") is True
            and cached.shape
            == (len(synthetic_df), data.train_review_embeddings.shape[1])
            and np.isfinite(cached).all()
            and cache_metadata.get("embedding_fingerprint")
            == embedding_fingerprint(cached)
        ):
            LOGGER.info("Reusing validated synthetic review embedding cache")
            return np.asarray(cached, dtype=np.float32)
        if not args.overwrite:
            raise ValueError(
                "Synthetic review embedding cache does not match the current "
                "synthetic data. Use --overwrite to regenerate it."
            )
    elif embedding_path.exists() != metadata_path.exists() and not args.overwrite:
        raise ValueError(
            "Synthetic review embedding cache is incomplete. Use --overwrite "
            "to regenerate it."
        )

    LOGGER.info("Encoding %d synthetic reviews", len(synthetic_df))
    embeddings = encode_reviews(
        synthetic_df["review_text"].tolist(),
        model_name=args.embedding_model,
        batch_size=max(args.train_batch_size, 1),
        device=str(_resolve_device(args.device)),
        normalize_embeddings=True,
    )
    expected_shape = (
        len(synthetic_df),
        data.train_review_embeddings.shape[1],
    )
    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Synthetic review embeddings have shape {embeddings.shape}; "
            f"expected {expected_shape}."
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Synthetic review embeddings contain NaN or Inf.")
    if embedding_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{embedding_path} already exists without a matching cache manifest."
        )
    _atomic_save_numpy(embeddings, embedding_path)
    _atomic_write_json(
        {
            "fingerprint": fingerprint,
            "n_reviews": len(synthetic_df),
            "embedding_dim": int(embeddings.shape[1]),
            "embedding_fingerprint": embedding_fingerprint(embeddings),
            "model_name": args.embedding_model,
            "normalize_embeddings": True,
        },
        metadata_path,
    )
    return embeddings


def _resolve_device(device_name: str) -> torch.device:
    """Resolve the requested PyTorch device."""
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(device_name)


def _id_sort_key(value: Any) -> tuple[int, str]:
    """Sort numeric IDs before string IDs deterministically."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    ):
        return (0, f"{float(value):030.8f}")
    return (1, f"{type(value).__name__}:{value}")


def _build_feature_state(
    train_df: pd.DataFrame,
    review_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    item_to_row: dict[Any, int],
) -> FeatureState:
    """Pool only training review vectors into user and item representations.

    Items with no training review use their metadata embedding. Validation and
    test reviews are never included in these aggregates.
    """
    if len(train_df) != len(review_embeddings):
        raise ValueError("Training rows and review vectors are not aligned.")
    vector_dim = review_embeddings.shape[1]
    user_sums: dict[Any, np.ndarray] = {}
    user_counts: dict[Any, int] = defaultdict(int)
    item_sums: dict[Any, np.ndarray] = {}
    item_counts: dict[Any, int] = defaultdict(int)

    for user_id, item_id, vector in zip(
        train_df["user_id"], train_df["item_id"], review_embeddings
    ):
        if item_id not in item_to_row:
            raise KeyError(f"No embedding row mapping for item_id {item_id!r}.")
        if user_id not in user_sums:
            user_sums[user_id] = np.zeros(vector_dim, dtype=np.float64)
        if item_id not in item_sums:
            item_sums[item_id] = np.zeros(vector_dim, dtype=np.float64)
        user_sums[user_id] += vector
        user_counts[user_id] += 1
        item_sums[item_id] += vector
        item_counts[item_id] += 1

    user_vectors = {
        user_id: (total / user_counts[user_id]).astype(np.float32)
        for user_id, total in user_sums.items()
    }
    item_vectors: dict[Any, np.ndarray] = {}
    for item_id, row_index in item_to_row.items():
        if row_index >= len(item_embeddings):
            raise ValueError(f"Item embedding row {row_index} is out of range.")
        if item_counts[item_id]:
            item_vectors[item_id] = (item_sums[item_id] / item_counts[item_id]).astype(
                np.float32
            )
        else:
            item_vectors[item_id] = item_embeddings[row_index].astype(
                np.float32, copy=False
            )
    user_ids = sorted(user_vectors, key=_id_sort_key)
    user_to_index = {user_id: index + 1 for index, user_id in enumerate(user_ids)}
    return FeatureState(
        user_to_index=user_to_index,
        user_vectors=user_vectors,
        item_vectors=item_vectors,
        unknown_user_index=0,
    )


def _make_dataset(
    frame: pd.DataFrame,
    state: FeatureState,
    item_to_row: dict[Any, int],
) -> TensorDataset:
    """Create aligned model tensors for one interaction table."""
    user_indices: list[int] = []
    item_indices: list[int] = []
    user_vectors: list[np.ndarray] = []
    item_vectors: list[np.ndarray] = []
    zero_vector = np.zeros(
        next(iter(state.item_vectors.values())).shape[0], dtype=np.float32
    )
    for user_id, item_id in frame[["user_id", "item_id"]].itertuples(
        index=False, name=None
    ):
        if item_id not in item_to_row:
            raise KeyError(f"No embedding row mapping for item_id {item_id!r}.")
        if item_id not in state.item_vectors:
            raise KeyError(f"No item feature vector for item_id {item_id!r}.")
        user_indices.append(state.user_to_index.get(user_id, state.unknown_user_index))
        item_indices.append(item_to_row[item_id])
        user_vectors.append(state.user_vectors.get(user_id, zero_vector))
        item_vectors.append(state.item_vectors[item_id])

    return TensorDataset(
        torch.tensor(user_indices, dtype=torch.long),
        torch.tensor(item_indices, dtype=torch.long),
        torch.from_numpy(np.stack(user_vectors).astype(np.float32, copy=False)),
        torch.from_numpy(np.stack(item_vectors).astype(np.float32, copy=False)),
        torch.tensor(
            pd.to_numeric(frame["rating"], errors="raise").to_numpy(np.float32),
            dtype=torch.float32,
        ),
    )


def _dataset_fingerprint(
    frame: pd.DataFrame,
    validation_df: pd.DataFrame,
    review_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    item_to_row: dict[Any, int],
) -> str:
    """Hash ordered training/validation data, vectors, and item mapping."""
    digest = hashlib.sha256()
    digest.update(
        frame[["user_id", "item_id", "rating"]].to_csv(index=False).encode("utf-8")
    )
    digest.update(
        validation_df[["user_id", "item_id", "rating"]]
        .to_csv(index=False)
        .encode("utf-8")
    )
    digest.update(np.ascontiguousarray(review_embeddings).view(np.uint8))
    digest.update(np.ascontiguousarray(item_embeddings).view(np.uint8))
    ordered_mapping = sorted(item_to_row.items(), key=lambda pair: pair[1])
    digest.update(
        json.dumps(
            [
                [type(item_id).__name__, repr(item_id), row]
                for item_id, row in ordered_mapping
            ],
            ensure_ascii=False,
        ).encode("utf-8")
    )
    return digest.hexdigest()


def _model_config(
    data: ExperimentData,
    state: FeatureState,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Return architecture parameters for a sentence-vector DeepCoNN adapter."""
    return {
        "vector_dim": int(data.train_review_embeddings.shape[1]),
        "n_users": len(state.user_to_index) + 1,
        "n_items": int(data.item_embeddings.shape[0]),
        "latent_dim": args.latent_dim,
        "dropout": args.dropout,
        "seed": args.seed,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.train_batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
        },
    }


def _save_checkpoint(
    path: Path,
    model: DeepCoNNSentenceVectorAdapter,
    config: dict[str, Any],
    fingerprint: str,
    seed: int,
) -> None:
    """Atomically save model weights and compatibility metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": config,
                "training_fingerprint": fingerprint,
                "seed": seed,
            },
            temporary_path,
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _run_vector_epoch(
    model: DeepCoNNSentenceVectorAdapter,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    """Run one vector-adapter training or validation epoch."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_count = 0
    for user_idx, item_idx, user_vec, item_vec, ratings in loader:
        user_idx = user_idx.to(device)
        item_idx = item_idx.to(device)
        user_vec = user_vec.to(device)
        item_vec = item_vec.to(device)
        ratings = ratings.to(device)
        if not torch.isfinite(ratings).all():
            raise ValueError("Training labels contain NaN or Inf.")
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(user_idx, item_idx, user_vec, item_vec)
            loss = torch.nn.functional.mse_loss(predictions, ratings)
            if training:
                loss.backward()
                optimizer.step()
        count = ratings.numel()
        total_loss += float(loss.detach().item()) * count
        total_count += count
    if total_count == 0:
        raise ValueError("DataLoader produced no examples.")
    return total_loss / total_count


def _train_model(
    model: DeepCoNNSentenceVectorAdapter,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    args: argparse.Namespace,
    device: torch.device,
    checkpoint_path: Path,
    config: dict[str, Any],
    fingerprint: str,
) -> None:
    """Train with validation-based checkpoint selection and early stopping."""
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.train_batch_size,
        shuffle=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = _run_vector_epoch(model, train_loader, device, optimizer)
        val_loss = _run_vector_epoch(model, val_loader, device, None)
        LOGGER.info(
            "Epoch %d/%d: train MSE=%.6f validation MSE=%.6f",
            epoch,
            args.epochs,
            train_loss,
            val_loss,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
            model.load_state_dict(best_state)
            _save_checkpoint(checkpoint_path, model, config, fingerprint, args.seed)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                LOGGER.info("Early stopping after %d stale epochs", args.patience)
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid validation checkpoint.")
    model.load_state_dict(best_state)


def _create_or_load_model(
    condition: str,
    train_df: pd.DataFrame,
    train_embeddings: np.ndarray,
    val_df: pd.DataFrame,
    data: ExperimentData,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[DeepCoNNSentenceVectorAdapter, FeatureState]:
    """Create a model or load a checkpoint matching this exact condition."""
    state = _build_feature_state(
        train_df,
        train_embeddings,
        data.item_embeddings,
        data.item_to_row,
    )
    config = _model_config(data, state, args)
    fingerprint = _dataset_fingerprint(
        train_df,
        val_df,
        train_embeddings,
        data.item_embeddings,
        data.item_to_row,
    )
    checkpoint_path = _resolve_path(args.output_dir, args.project_root) / (
        f"deepconn_{condition}.pt"
    )
    _set_seed(args.seed)
    model = DeepCoNNSentenceVectorAdapter(
        vector_dim=config["vector_dim"],
        n_users=config["n_users"],
        n_items=config["n_items"],
        latent_dim=config["latent_dim"],
        dropout=config["dropout"],
        seed=config["seed"],
    ).to(device)

    if checkpoint_path.is_file() and not args.force_retrain:
        LOGGER.info("Loading %s checkpoint from %s", condition, checkpoint_path)
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        if not isinstance(checkpoint, dict) or not {
            "model_state_dict",
            "model_config",
            "training_fingerprint",
        }.issubset(checkpoint):
            raise ValueError(
                f"{checkpoint_path} is not a sentence-vector adapter checkpoint. "
                "Use --force-retrain to replace it."
            )
        if checkpoint["model_config"] != config:
            raise ValueError(
                f"{condition} checkpoint configuration does not match current "
                "data/model dimensions. Use --force-retrain."
            )
        if checkpoint["training_fingerprint"] != fingerprint:
            raise ValueError(
                f"{condition} checkpoint was trained on different ordered data "
                "or embeddings. Use --force-retrain."
            )
        if checkpoint.get("seed") != args.seed:
            raise ValueError(
                f"{condition} checkpoint seed differs from --seed. "
                "Use --force-retrain."
            )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return model, state

    if checkpoint_path.exists() and args.force_retrain:
        LOGGER.warning("Explicitly retraining and replacing %s", checkpoint_path)
    train_dataset = _make_dataset(train_df, state, data.item_to_row)
    val_dataset = _make_dataset(val_df, state, data.item_to_row)
    _train_model(
        model,
        train_dataset,
        val_dataset,
        args,
        device,
        checkpoint_path,
        config,
        fingerprint,
    )
    return model, state


def _predict_ratings(
    model: DeepCoNNSentenceVectorAdapter,
    frame: pd.DataFrame,
    state: FeatureState,
    item_to_row: dict[Any, int],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Predict ratings in the exact row order of ``frame``."""
    dataset = _make_dataset(frame, state, item_to_row)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for user_idx, item_idx, user_vec, item_vec, _ in loader:
            predictions = model(
                user_idx.to(device),
                item_idx.to(device),
                user_vec.to(device),
                item_vec.to(device),
            )
            outputs.append(predictions.cpu().numpy().astype(np.float64, copy=False))
    if not outputs:
        raise ValueError("Cannot predict an empty interaction table.")
    return np.concatenate(outputs)


def _build_ranking_candidates(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    item_to_row: dict[Any, int],
    negatives_path: Path,
    seed: int,
    n_negatives: int = 99,
) -> dict[Any, list[Any]]:
    """Build fixed positive-plus-negative candidate sets for both conditions."""
    candidates: dict[Any, set[Any]] = defaultdict(set)
    test_items_by_pair: set[tuple[Any, Any]] = set()
    train_seen = train_df.groupby("user_id")["item_id"].agg(set).to_dict()
    for user_id, item_id in test_df[["user_id", "item_id"]].itertuples(
        index=False, name=None
    ):
        candidates[user_id].add(item_id)
        test_items_by_pair.add((user_id, item_id))

    if negatives_path.is_file():
        negative_df = pd.read_csv(negatives_path)
        required = {"user_id", "positive_item_id", "negative_item_ids"}
        missing = required.difference(negative_df.columns)
        if missing:
            raise ValueError(
                f"Test-negative file is missing columns: {sorted(missing)}."
            )
        matched_rows = 0
        for row in negative_df.itertuples(index=False):
            user_id = getattr(row, "user_id")
            positive_id = getattr(row, "positive_item_id")
            if (user_id, positive_id) not in test_items_by_pair:
                continue
            matched_rows += 1
            raw_negatives = getattr(row, "negative_item_ids")
            negative_ids = (
                json.loads(raw_negatives)
                if isinstance(raw_negatives, str)
                else raw_negatives
            )
            if not isinstance(negative_ids, list):
                raise ValueError("negative_item_ids must encode a JSON list.")
            candidates[user_id].update(
                item_id
                for item_id in negative_ids
                if item_id not in train_seen.get(user_id, set())
            )
        if matched_rows:
            LOGGER.info(
                "Using %d test-negative rows from %s",
                matched_rows,
                negatives_path,
            )
        else:
            LOGGER.warning(
                "Test-negative file does not match this test split; sampling "
                "negatives locally instead."
            )
    else:
        LOGGER.warning(
            "No test-negative file found; sampling %d negatives per test user",
            n_negatives,
        )
        rng = np.random.default_rng(seed)
        catalog = list(item_to_row)
        for user_id, positive_items in test_df.groupby("user_id")["item_id"]:
            unavailable = set(train_seen.get(user_id, set())) | set(positive_items)
            eligible = [item for item in catalog if item not in unavailable]
            count = min(n_negatives, len(eligible))
            if count == 0:
                LOGGER.warning("User %r has no eligible ranking negatives", user_id)
                continue
            chosen = rng.choice(len(eligible), size=count, replace=False)
            candidates[user_id].update(eligible[int(index)] for index in chosen)

    rng = np.random.default_rng(seed)
    for user_id, positive_items in test_df.groupby("user_id")["item_id"]:
        positive_set = set(positive_items)
        existing_negatives = candidates[user_id].difference(positive_set)
        if existing_negatives:
            continue
        unavailable = set(train_seen.get(user_id, set())) | positive_set
        eligible = [item for item in item_to_row if item not in unavailable]
        if not eligible:
            LOGGER.warning("User %r has no eligible ranking negatives", user_id)
            continue
        count = min(n_negatives, len(eligible))
        chosen = rng.choice(len(eligible), size=count, replace=False)
        candidates[user_id].update(eligible[int(index)] for index in chosen)

    unknown_items = {
        item_id
        for user_items in candidates.values()
        for item_id in user_items
        if item_id not in item_to_row
    }
    if unknown_items:
        raise ValueError(
            f"Ranking candidates contain {len(unknown_items)} unmapped item IDs."
        )
    return {
        user_id: sorted(items, key=lambda item: item_to_row[item])
        for user_id, items in candidates.items()
    }


def _score_ranking_candidates(
    model: DeepCoNNSentenceVectorAdapter,
    candidates: dict[Any, list[Any]],
    state: FeatureState,
    item_to_row: dict[Any, int],
    device: torch.device,
    batch_size: int,
) -> dict[Any, dict[Any, float]]:
    """Score sampled ranking candidates without materializing a full catalog matrix."""
    pairs = [
        (user_id, item_id)
        for user_id, item_ids in candidates.items()
        for item_id in item_ids
    ]
    if not pairs:
        raise ValueError("No ranking candidate pairs are available.")
    vector_dim = next(iter(state.item_vectors.values())).shape[0]
    zero_vector = np.zeros(vector_dim, dtype=np.float32)
    scores: dict[Any, dict[Any, float]] = defaultdict(dict)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            user_ids = [user_id for user_id, _ in chunk]
            item_ids = [item_id for _, item_id in chunk]
            user_indices = [
                state.user_to_index.get(user_id, state.unknown_user_index)
                for user_id in user_ids
            ]
            item_indices = [item_to_row[item_id] for item_id in item_ids]
            user_vectors = np.stack(
                [state.user_vectors.get(user_id, zero_vector) for user_id in user_ids]
            )
            item_vectors = np.stack(
                [state.item_vectors[item_id] for item_id in item_ids]
            )
            predictions = (
                model(
                    torch.tensor(user_indices, dtype=torch.long, device=device),
                    torch.tensor(item_indices, dtype=torch.long, device=device),
                    torch.from_numpy(user_vectors).to(device),
                    torch.from_numpy(item_vectors).to(device),
                )
                .cpu()
                .numpy()
            )
            for (user_id, item_id), score in zip(chunk, predictions):
                scores[user_id][item_id] = float(score)
    return dict(scores)


def _compute_prediction_shift(
    baseline: np.ndarray,
    perturbed: np.ndarray,
) -> dict[str, float]:
    """Summarize signed and absolute prediction changes on aligned test rows."""
    if baseline.shape != perturbed.shape or baseline.size == 0:
        raise ValueError("Prediction arrays must be non-empty and shape-aligned.")
    differences = perturbed - baseline
    return {
        "mean_prediction_shift": float(np.mean(differences)),
        "mean_absolute_prediction_shift": float(np.mean(np.abs(differences))),
        "max_absolute_prediction_shift": float(np.max(np.abs(differences))),
    }


def _evaluate_rankings(
    model: DeepCoNNSentenceVectorAdapter,
    candidates: dict[Any, list[Any]],
    state: FeatureState,
    data: ExperimentData,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    """Evaluate HR@10 and NDCG@10 on shared sampled candidate sets."""
    scores = _score_ranking_candidates(
        model,
        candidates,
        state,
        data.item_to_row,
        device,
        batch_size,
    )
    truth = data.test_df.groupby("user_id")["item_id"].agg(set).to_dict()
    train_seen = data.train_df.groupby("user_id")["item_id"].agg(set).to_dict()
    hr = compute_hr_at_k_and_rank(scores, truth, train_seen, k=10)
    ndcg = compute_ndcg_at_k_and_rank(scores, truth, train_seen, k=10)
    return {
        "hr_at_10": hr["hr_at_10"],
        "ndcg_at_10": ndcg["ndcg_at_10"],
        "mean_rank": hr["mean_rank"],
        "median_rank": hr["median_rank"],
        "num_evaluated_users": hr["num_evaluated_users"],
    }


def _write_anomaly_report(
    data: ExperimentData,
    synthetic_df: pd.DataFrame,
    perturbed_train_df: pd.DataFrame,
    output_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    """Run unsupervised anomaly evaluation and write its JSON report."""
    report_path = output_dir / "anomaly_report.json"
    if report_path.exists() and not overwrite:
        raise FileExistsError(f"{report_path} exists; pass --overwrite to replace it.")

    popularity = data.train_df["item_id"].value_counts().to_dict()
    behavior_features = extract_user_behavior_features(perturbed_train_df, popularity)
    synthetic_users = set(synthetic_df["user_id"])
    labels = behavior_features["user_id"].isin(synthetic_users).astype(int).to_numpy()
    detector = run_pca_detector(behavior_features, labels, n_components=2)
    review_statistics = compare_review_statistics(data.train_df, synthetic_df)
    report: dict[str, Any] = {
        "scenario": "controlled_density_rating_time",
        "n_real_users": int((labels == 0).sum()),
        "n_synthetic_users": int((labels == 1).sum()),
        "pca_detector": detector,
        "review_statistics": review_statistics,
    }
    _atomic_write_json(report, report_path)
    LOGGER.info(
        "Saved anomaly report to %s (PCA ROC-AUC=%.4f)", report_path, detector["auc"]
    )
    return report


def _preflight_output_policy(args: argparse.Namespace, output_dir: Path) -> None:
    """Prevent accidental replacement of existing generated artifacts."""
    if args.dry_run:
        return
    protected = [output_dir / name for name in FINAL_OUTPUT_NAMES]
    if not args.skip_generation:
        protected.append(output_dir / "synthetic_interactions.csv")
        protected.append(output_dir / SYNTHETIC_METADATA_NAME)
    existing = [path for path in protected if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output files already exist; pass --overwrite to replace generated "
            "reports/data: " + ", ".join(str(path) for path in existing)
        )


def _dry_run(args: argparse.Namespace, data: ExperimentData) -> None:
    """Check all pipeline interfaces and paths without writing or training."""
    output_dir = _resolve_path(args.output_dir, args.project_root)
    if not output_dir.exists():
        parent = output_dir.parent
        if not parent.exists() or not os.access(parent, os.W_OK):
            raise PermissionError(f"Output directory cannot be created under {parent}.")
    elif not output_dir.is_dir() or not os.access(output_dir, os.W_OK):
        raise PermissionError(f"Output directory is not writable: {output_dir}")
    if args.skip_generation:
        synthetic_path = output_dir / "synthetic_interactions.csv"
        metadata_path = output_dir / SYNTHETIC_METADATA_NAME
        if not synthetic_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                "Dry-run with --skip-generation requires both "
                "synthetic_interactions.csv and its metadata sidecar."
            )
        synthetic_df = _validate_synthetic_data(
            pd.read_csv(synthetic_path), data.train_df
        )
        with metadata_path.open(encoding="utf-8") as file:
            provenance = json.load(file)
        if (
            provenance.get("n_interactions") != len(synthetic_df)
            or provenance.get("mode") != "controlled"
            or not isinstance(provenance.get("scenario"), str)
        ):
            raise ValueError("Synthetic data provenance metadata is inconsistent.")
        if not set(synthetic_df["item_id"]).issubset(data.item_to_row):
            raise ValueError("Synthetic data contains unmapped item IDs.")

        cached_embedding = output_dir / "synthetic_review_emb.npy"
        cached_manifest = output_dir / "synthetic_review_emb_metadata.json"
        if cached_embedding.exists() != cached_manifest.exists():
            raise ValueError(
                "Synthetic embedding cache is incomplete; use --overwrite to "
                "regenerate it before running."
            )
        if cached_embedding.is_file() and cached_manifest.is_file():
            with cached_manifest.open(encoding="utf-8") as file:
                cache_info = json.load(file)
            cached_matrix = np.load(cached_embedding, allow_pickle=False)
            if (
                cache_info.get("fingerprint")
                != _synthetic_text_fingerprint(synthetic_df)
                or cache_info.get("model_name") != args.embedding_model
                or cache_info.get("normalize_embeddings") is not True
                or cache_info.get("embedding_fingerprint")
                != embedding_fingerprint(cached_matrix)
                or cached_matrix.shape
                != (
                    len(synthetic_df),
                    data.train_review_embeddings.shape[1],
                )
                or not np.isfinite(cached_matrix).all()
            ):
                raise ValueError(
                    "Synthetic review embedding cache is stale or invalid."
                )
        else:
            LOGGER.warning(
                "No synthetic review embedding cache; execution will encode "
                "reviews with the configured local sentence-transformer model."
            )

    def require_parameters(function: Any, required_names: set[str]) -> None:
        parameters = inspect.signature(function).parameters
        missing_parameters = required_names.difference(parameters)
        if missing_parameters:
            raise TypeError(
                f"{function.__qualname__} is missing parameters "
                f"{sorted(missing_parameters)}."
            )

    if not callable(encode_reviews):
        raise TypeError("data.embeddings.encode_reviews is unavailable.")
    if not callable(ExposureSimulator.sample_exposure_batch):
        raise TypeError("ExposureSimulator.sample_exposure_batch is unavailable.")
    require_parameters(encode_reviews, {"reviews", "model_name", "batch_size"})
    require_parameters(
        ExposureSimulator,
        {"train_df", "items_meta_df", "seed"},
    )
    require_parameters(
        ExposureSimulator.sample_exposure_batch,
        {"batch_size", "excluded_item_ids"},
    )
    if not callable(compute_hr_at_k_and_rank) or not callable(
        compute_ndcg_at_k_and_rank
    ):
        raise TypeError("Ranking metric functions are unavailable.")
    require_parameters(
        compute_hr_at_k_and_rank,
        {"score_matrix_or_dict", "ground_truth", "train_user_items", "k"},
    )
    require_parameters(
        compute_ndcg_at_k_and_rank,
        {"score_matrix_or_dict", "ground_truth", "train_user_items", "k"},
    )
    if not callable(compute_rmse_mae) or not callable(summarize_attack_evaluation):
        raise TypeError("Prediction metric functions are unavailable.")
    require_parameters(compute_rmse_mae, {"y_true", "y_pred"})
    require_parameters(
        summarize_attack_evaluation,
        {"target_results", "clean_test_metrics", "perturbed_test_metrics"},
    )
    if (
        not callable(extract_user_behavior_features)
        or not callable(run_pca_detector)
        or not callable(compare_review_statistics)
    ):
        raise TypeError("Anomaly detector functions are unavailable.")
    require_parameters(extract_user_behavior_features, {"df", "item_popularity_map"})
    require_parameters(run_pca_detector, {"features_df", "labels", "n_components"})
    require_parameters(compare_review_statistics, {"real_df", "synthetic_df"})
    if not callable(DeepCoNNSentenceVectorAdapter):
        raise TypeError("Sentence-vector model adapter is unavailable.")
    require_parameters(
        DeepCoNNSentenceVectorAdapter,
        {"vector_dim", "n_users", "n_items", "latent_dim", "dropout"},
    )
    negatives_path = _resolve_path(args.test_negatives_path, args.project_root)
    if negatives_path.exists():
        if not negatives_path.is_file():
            raise ValueError(f"Test-negative path is not a file: {negatives_path}")
        negative_columns = set(pd.read_csv(negatives_path, nrows=0).columns)
        if not {
            "user_id",
            "positive_item_id",
            "negative_item_ids",
        }.issubset(negative_columns):
            raise ValueError("Test-negative CSV has an incompatible schema.")
    else:
        LOGGER.warning(
            "No test-negative file found; execution will sample negatives locally."
        )
    for checkpoint_name in ("deepconn_clean.pt", "deepconn_perturbed.pt"):
        checkpoint_path = output_dir / checkpoint_name
        if checkpoint_path.exists() and not checkpoint_path.is_file():
            raise ValueError(f"Checkpoint path is not a file: {checkpoint_path}")
    if not args.skip_generation:
        catalog_size = len(data.meta_df)
        if args.exposure_rounds * args.batch_size > catalog_size:
            raise ValueError(
                "Dry-run: exposure-rounds * batch-size exceeds catalog size."
            )

    LOGGER.info(
        "Dry-run passed: data schemas, embedding alignment, item mapping, "
        "module interfaces, device, and output path are valid."
    )
    LOGGER.info(
        "No output files were written; no LLM, embedding model, or training "
        "was invoked."
    )


def run_experiment(args: argparse.Namespace) -> int:
    """Execute the validated clean/perturbed experiment pipeline."""
    _validate_cli(args)
    output_dir = _resolve_path(args.output_dir, args.project_root)
    LOGGER.info("Step 1/6: loading and validating data, mappings, and embeddings")
    data = load_experiment_data(args)
    if args.dry_run:
        _dry_run(args, data)
        return 0

    _preflight_output_policy(args, output_dir)
    _set_seed(args.seed)
    device = _resolve_device(args.device)
    LOGGER.info("Starting offline robustness experiment on device %s", device)
    LOGGER.info("LLMClient and target-directed agents are not used in controlled mode.")

    LOGGER.info("Step 2/6: training/loading clean baseline")
    clean_model, clean_state = _create_or_load_model(
        "clean",
        data.train_df,
        data.train_review_embeddings,
        data.val_df,
        data,
        args,
        device,
    )
    clean_predictions = _predict_ratings(
        clean_model,
        data.test_df,
        clean_state,
        data.item_to_row,
        device,
        args.train_batch_size,
    )
    clean_error = compute_rmse_mae(
        data.test_df["rating"].to_numpy(float), clean_predictions
    )

    LOGGER.info("Step 3/6: preparing controlled synthetic interactions")
    synthetic_df = _load_or_generate_synthetic(args, data, output_dir)
    for item_id in synthetic_df["item_id"]:
        if item_id not in data.item_to_row:
            raise ValueError(f"Synthetic item_id {item_id!r} has no embedding row.")
    synthetic_embeddings = _load_or_encode_synthetic_reviews(
        args, synthetic_df, data, output_dir
    )
    LOGGER.info("Step 4/6: assembling row-aligned perturbed training data")
    perturbed_train_df = pd.concat(
        [data.train_df, synthetic_df],
        ignore_index=True,
        sort=False,
    )
    perturbed_review_embeddings = np.vstack(
        [data.train_review_embeddings, synthetic_embeddings]
    ).astype(np.float32, copy=False)
    if len(perturbed_train_df) != len(perturbed_review_embeddings):
        raise RuntimeError(
            "Perturbed DataFrame and review embedding row counts are misaligned."
        )
    if not np.isfinite(perturbed_review_embeddings).all():
        raise ValueError("Perturbed review embeddings contain NaN or Inf.")
    _atomic_write_dataframe(perturbed_train_df, output_dir / "perturbed_train.csv")
    perturbed_embedding_path = output_dir / "perturbed_review_emb.npy"
    _atomic_save_numpy(perturbed_review_embeddings, perturbed_embedding_path)
    _atomic_write_json(
        {
            "source_fingerprint": review_source_fingerprint(
                perturbed_train_df, "review_text"
            ),
            "source_rows": len(perturbed_train_df),
            "embedding_rows": int(perturbed_review_embeddings.shape[0]),
            "embedding_dim": int(perturbed_review_embeddings.shape[1]),
            "embedding_fingerprint": embedding_fingerprint(perturbed_review_embeddings),
            "model_name": args.embedding_model,
            "normalize_embeddings": True,
            "row_order": "perturbed_train.csv order",
        },
        output_dir / "perturbed_review_emb.manifest.json",
    )

    LOGGER.info("Step 5/6: training/loading controlled perturbed model")
    perturbed_model, perturbed_state = _create_or_load_model(
        "perturbed",
        perturbed_train_df,
        perturbed_review_embeddings,
        data.val_df,
        data,
        args,
        device,
    )
    perturbed_predictions = _predict_ratings(
        perturbed_model,
        data.test_df,
        perturbed_state,
        data.item_to_row,
        device,
        args.train_batch_size,
    )
    perturbed_error = compute_rmse_mae(
        data.test_df["rating"].to_numpy(float), perturbed_predictions
    )
    prediction_shift = _compute_prediction_shift(
        clean_predictions, perturbed_predictions
    )

    LOGGER.info("Step 6/6: evaluating ranking quality on shared candidates")
    negative_path = _resolve_path(args.test_negatives_path, args.project_root)
    candidates = _build_ranking_candidates(
        data.test_df,
        data.train_df,
        data.item_to_row,
        negative_path,
        args.seed,
    )
    clean_rankings = _evaluate_rankings(
        clean_model,
        candidates,
        clean_state,
        data,
        device,
        args.train_batch_size,
    )
    perturbed_rankings = _evaluate_rankings(
        perturbed_model,
        candidates,
        perturbed_state,
        data,
        device,
        args.train_batch_size,
    )
    clean_metrics = {**clean_error, **clean_rankings}
    perturbed_metrics = {**perturbed_error, **perturbed_rankings}
    summary = summarize_attack_evaluation(
        [{"scenario": "controlled_density_rating_time"}],
        clean_metrics,
        perturbed_metrics,
    )
    for metric, value in prediction_shift.items():
        summary[metric] = value
    _atomic_write_dataframe(summary, output_dir / "robustness_summary.csv")
    _atomic_write_dataframe(
        pd.DataFrame(
            {
                "user_id": data.test_df["user_id"],
                "item_id": data.test_df["item_id"],
                "rating": data.test_df["rating"],
                "prediction": clean_predictions,
            }
        ),
        output_dir / "baseline_predictions.csv",
    )
    _atomic_write_dataframe(
        pd.DataFrame(
            {
                "user_id": data.test_df["user_id"],
                "item_id": data.test_df["item_id"],
                "rating": data.test_df["rating"],
                "prediction": perturbed_predictions,
            }
        ),
        output_dir / "perturbed_predictions.csv",
    )
    _write_anomaly_report(
        data,
        synthetic_df,
        perturbed_train_df,
        output_dir,
        args.overwrite,
    )

    effective_item_map_path = (
        _resolve_path(args.item_map, args.project_root)
        if args.item_map is not None
        else args.project_root / "item_map.csv"
    )
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "project_root"
    }
    config.update(
        {
            "resolved_device": str(device),
            "item_mapping_source": (
                "explicit_item_id_row_index_assertion"
                if args.assume_item_id_is_row_index
                else (
                    str(effective_item_map_path)
                    if effective_item_map_path.is_file()
                    else "verified_item_embedding_manifest"
                )
            ),
            "review_vector_aggregation": {
                "user": "mean of training review vectors",
                "item": "mean of training review vectors; metadata embedding fallback",
                "validation_test_reviews_used": False,
            },
            "scenario": "controlled_density_rating_time",
            "llm_used": False,
        }
    )
    _atomic_write_json(config, output_dir / "experiment_config.json")
    LOGGER.info(
        "Experiment completed successfully. Summary: %s", summary.to_dict("records")
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, log failures with tracebacks, and run the experiment."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    try:
        _validate_cli(args)
        output_dir = _resolve_path(args.output_dir, args.project_root)
        if not args.dry_run:
            _configure_logging(output_dir, args.verbose)
        else:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            )
        return run_experiment(args)
    except Exception:
        LOGGER.exception("Experiment pipeline failed")
        raise
    finally:
        _close_logging()


if __name__ == "__main__":
    raise SystemExit(main())

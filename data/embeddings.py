"""Generate item and review sentence embeddings.

Importing this module defines reusable encoding helpers only. To generate the
project's embedding files from CSV inputs, run ``python data/embeddings.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 256


def _to_text(value: Any) -> str:
    """Convert a possibly missing scalar to text."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def build_item_text(row: Mapping[str, Any] | pd.Series) -> str:
    """Combine item title and category into text suitable for encoding."""
    parts = [
        _to_text(row.get(column, ""))
        for column in ("title", "category")
    ]
    text = " ".join(part for part in parts if part)
    return text if text else "unknown item"


def _load_sentence_transformer(model_name: str, device: str | None) -> Any:
    """Load SentenceTransformer lazily so importing this module has no side effects."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Embedding generation requires sentence-transformers. "
            "Install it with 'pip install sentence-transformers'."
        ) from error
    return SentenceTransformer(model_name, device=device)


def _encode_texts(
    texts: Sequence[str],
    model: Any,
    batch_size: int,
    device: str | None,
    normalize_embeddings: bool,
) -> np.ndarray:
    """Run a model's batch encoder and validate its matrix output."""
    encoded = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        device=device,
    )
    embeddings = np.asarray(encoded, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
        raise ValueError(
            "The embedding model must return a 2-D array with one row per text."
        )
    if embeddings.shape[1] == 0:
        raise ValueError("The embedding model returned zero-dimensional vectors.")
    if not np.isfinite(embeddings).all():
        raise ValueError("The embedding model returned non-finite values.")
    return embeddings


def encode_reviews(
    reviews: Sequence[Any],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str | None = None,
    normalize_embeddings: bool = True,
    model: Any | None = None,
) -> np.ndarray:
    """Encode review texts into a 2-D sentence-embedding array.

    The result has one row per input review and the same vector dimension as
    the configured SentenceTransformer model (384 for the default model).
    Missing reviews are encoded as empty strings. Supply ``model`` to reuse
    an already-loaded encoder; otherwise the model is loaded lazily.

    This returns sentence vectors, not DeepCoNN token-ID sequences.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be a positive integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")
    if not isinstance(normalize_embeddings, bool):
        raise TypeError("normalize_embeddings must be a boolean.")
    texts = [_to_text(review) for review in reviews]
    if not texts:
        raise ValueError("reviews must contain at least one review.")

    encoder = model or _load_sentence_transformer(model_name, device)
    return _encode_texts(
        texts,
        encoder,
        batch_size,
        device,
        normalize_embeddings,
    )


def _resolve_review_column(train_df: pd.DataFrame) -> str:
    """Find a review-text column in a training DataFrame."""
    for column in ("review_text", "review", "text"):
        if column in train_df.columns:
            return column
    candidates = [
        str(column)
        for column in train_df.columns
        if "text" in str(column).lower() or "review" in str(column).lower()
    ]
    if candidates:
        return candidates[0]
    raise ValueError(
        "Training data must contain a review_text, review, or text column."
    )


def review_source_fingerprint(
    train_df: pd.DataFrame,
    review_column: str | None = None,
) -> str:
    """Hash ordered interaction identity and review-text values for provenance."""
    required = {"user_id", "item_id", "rating"}
    missing = required.difference(train_df.columns)
    if missing:
        raise ValueError(
            f"Training data is missing fingerprint columns: {sorted(missing)}."
        )
    column = review_column or _resolve_review_column(train_df)
    if column not in train_df.columns:
        raise ValueError(f"Review column {column!r} is not present in the data.")
    ordered_columns = [
        name
        for name in ("user_id", "item_id", "rating", "timestamp")
        if name in train_df.columns
    ]
    ordered_columns.append(column)
    digest = hashlib.sha256()
    digest.update("\0".join(ordered_columns).encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(
        train_df[ordered_columns],
        index=False,
        categorize=True,
    ).to_numpy(dtype=np.uint64)
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def item_source_fingerprint(items_df: pd.DataFrame) -> str:
    """Hash item metadata in the item-embedding generation order."""
    required = {"item_id", "title", "category"}
    missing = required.difference(items_df.columns)
    if missing:
        raise ValueError(f"Item metadata is missing columns: {sorted(missing)}.")
    if items_df["item_id"].isna().any() or items_df["item_id"].duplicated().any():
        raise ValueError("Item metadata item IDs must be unique and non-missing.")
    ordered = items_df.sort_values("item_id", kind="stable")[
        ["item_id", "title", "category"]
    ]
    digest = hashlib.sha256()
    digest.update(b"item_id\0title\0category")
    row_hashes = pd.util.hash_pandas_object(
        ordered,
        index=False,
        categorize=True,
    ).to_numpy(dtype=np.uint64)
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def embedding_fingerprint(embeddings: np.ndarray) -> str:
    """Hash an embedding matrix including its dtype and shape."""
    matrix = np.ascontiguousarray(embeddings)
    digest = hashlib.sha256()
    digest.update(matrix.dtype.str.encode("ascii"))
    digest.update(json.dumps(matrix.shape).encode("ascii"))
    digest.update(matrix.view(np.uint8))
    return digest.hexdigest()


def generate_embedding_files(
    items_meta_path: str | Path,
    train_path: str | Path,
    output_dir: str | Path,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Encode item metadata and training reviews, then save aligned artifacts.

    Existing arrays, mappings, or manifests are preserved unless ``overwrite``
    is explicitly enabled.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be a positive integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean.")

    items_path = Path(items_meta_path)
    reviews_path = Path(train_path)
    destination = Path(output_dir)
    for path in (items_path, reviews_path):
        if not path.is_file():
            raise FileNotFoundError(f"Input CSV does not exist: {path}")

    items_df = pd.read_csv(items_path)
    train_df = pd.read_csv(reviews_path)
    required_item_columns = {"item_id", "title", "category"}
    missing_columns = required_item_columns.difference(items_df.columns)
    if missing_columns:
        raise ValueError(
            f"Item metadata is missing columns: {sorted(missing_columns)}."
        )
    if items_df.empty:
        raise ValueError("Item metadata CSV must not be empty.")
    if items_df["item_id"].isna().any():
        raise ValueError("Item metadata contains missing item_id values.")
    if items_df["item_id"].duplicated().any():
        raise ValueError("Item metadata contains duplicate item_id values.")

    items_df = items_df.sort_values("item_id", kind="stable").reset_index(drop=True)
    item_texts = [build_item_text(row) for _, row in items_df.iterrows()]
    review_column = _resolve_review_column(train_df)
    if train_df.empty:
        raise ValueError("Training CSV must not be empty.")
    review_texts = train_df[review_column].tolist()
    item_output = destination / "item_emb.npy"
    review_output = destination / "train_review_emb.npy"
    item_map_output = destination / "item_map.csv"
    review_manifest_output = destination / "train_review_emb.manifest.json"
    item_manifest_output = destination / "item_emb.manifest.json"
    existing_outputs = [
        path
        for path in (
            item_output,
            review_output,
            item_map_output,
            review_manifest_output,
            item_manifest_output,
        )
        if path.exists()
    ]
    if existing_outputs and not overwrite:
        raise FileExistsError(
            "Embedding outputs already exist; pass overwrite=True or "
            "--overwrite to replace them: "
            + ", ".join(str(path) for path in existing_outputs)
        )
    destination.mkdir(parents=True, exist_ok=True)
    encoder = _load_sentence_transformer(model_name, device)

    LOGGER.info("Encoding %d item metadata records", len(item_texts))
    item_embeddings = _encode_texts(
        item_texts, encoder, batch_size, device, normalize_embeddings=True
    )
    LOGGER.info("Encoding %d training reviews", len(review_texts))
    review_embeddings = encode_reviews(
        review_texts,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
        normalize_embeddings=True,
        model=encoder,
    )
    if item_embeddings.shape[1] != review_embeddings.shape[1]:
        raise ValueError("Item and review embedding dimensions do not match.")

    np.save(item_output, item_embeddings)
    np.save(review_output, review_embeddings)
    pd.DataFrame(
        {
            "item_id": items_df["item_id"],
            "embedding_row": np.arange(len(items_df), dtype=np.int64),
        }
    ).to_csv(item_map_output, index=False)
    _write_json(
        {
            "source_fingerprint": review_source_fingerprint(
                train_df, review_column
            ),
            "source_rows": len(train_df),
            "review_column": review_column,
            "embedding_rows": int(review_embeddings.shape[0]),
            "embedding_dim": int(review_embeddings.shape[1]),
            "embedding_fingerprint": embedding_fingerprint(review_embeddings),
            "model_name": model_name,
            "normalize_embeddings": True,
            "row_order": "input CSV order",
        },
        review_manifest_output,
    )
    _write_json(
        {
            "source_fingerprint": item_source_fingerprint(items_df),
            "source_rows": len(items_df),
            "embedding_rows": int(item_embeddings.shape[0]),
            "embedding_dim": int(item_embeddings.shape[1]),
            "embedding_fingerprint": embedding_fingerprint(item_embeddings),
            "model_name": model_name,
            "normalize_embeddings": True,
            "row_order": "item_id ascending",
            "item_ids": items_df["item_id"].tolist(),
        },
        item_manifest_output,
    )
    LOGGER.info(
        "Saved item embeddings %s, review embeddings %s, item map %s, "
        "and embedding manifests %s and %s",
        item_output,
        review_output,
        item_map_output,
        item_manifest_output,
        review_manifest_output,
    )
    return item_output, review_output


def _write_json(payload: dict[str, Any], path: Path) -> None:
    """Write a small UTF-8 JSON metadata file."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for embedding generation."""
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Generate item and review sentence embeddings."
    )
    parser.add_argument(
        "--items-meta-path",
        type=Path,
        default=project_root / "processed_data_scratch" / "items_meta.csv",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=project_root / "processed_data_scratch" / "train.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root,
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing embedding arrays, item map, and manifests.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run embedding generation from command-line arguments."""
    args = build_argument_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    generate_embedding_files(
        items_meta_path=args.items_meta_path,
        train_path=args.train_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""DeepCoNN: 2 nhánh CNN song song + FM."""

import logging
import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn as nn

LOGGER = logging.getLogger(__name__)


class DeepCoNNModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_users: int,
        n_items: int,
        embed_dim: int = 100,
        out_channels: int = 64,
        kernel_size: int = 3,
        latent_dim: int = 32,
        dropout: float = 0.3,
        pretrained_emb: torch.Tensor = None,
    ):
        super().__init__()
        if pretrained_emb is not None:
            if pretrained_emb.shape != (vocab_size, embed_dim):
                raise ValueError(
                    "pretrained_emb must have shape "
                    f"({vocab_size}, {embed_dim}), got {tuple(pretrained_emb.shape)}."
                )
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_emb.float(), freeze=False, padding_idx=0
            )
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.01)

        self.user_id_emb = nn.Embedding(n_users, latent_dim)
        self.item_id_emb = nn.Embedding(n_items, latent_dim)
        self.user_conv = nn.Conv1d(embed_dim, out_channels, kernel_size)
        self.item_conv = nn.Conv1d(embed_dim, out_channels, kernel_size)
        self.user_fc = nn.Linear(out_channels, latent_dim)
        self.item_fc = nn.Linear(out_channels, latent_dim)
        self.dropout = nn.Dropout(dropout)

        self.fm_linear = nn.Linear(2 * latent_dim, 1)

    def _branch(self, x_ids, conv, fc):
        emb = self.embedding(x_ids).transpose(1, 2)
        h = torch.relu(conv(emb))
        h = torch.max(h, dim=2).values
        h = self.dropout(h)
        return torch.relu(fc(h))

    def forward(self, user_idx, item_idx, user_reviews, item_reviews):
        u = self._branch(user_reviews, self.user_conv, self.user_fc)
        i = self._branch(item_reviews, self.item_conv, self.item_fc)
        u = u + self.user_id_emb(user_idx)
        i = i + self.item_id_emb(item_idx)
        return self._combine(u, i)

    def score_candidates(self, user_idx, item_indices, user_reviews, item_reviews):
        """Score candidate items, reusing each user's text and ID representations."""
        batch_size, candidate_count, max_len = item_reviews.shape
        u = self._branch(user_reviews, self.user_conv, self.user_fc)
        u = u + self.user_id_emb(user_idx)
        flat_items = item_reviews.reshape(batch_size * candidate_count, max_len)
        i = self._branch(flat_items, self.item_conv, self.item_fc)
        i = i.reshape(batch_size, candidate_count, -1)
        i = i + self.item_id_emb(item_indices)
        u = u.unsqueeze(1).expand_as(i)
        return self._combine(u, i)

    def _combine(self, u, i):
        linear_out = self.fm_linear(torch.cat([u, i], dim=-1)).squeeze(-1)
        return linear_out + torch.sum(u * i, dim=-1)


class DeepCoNNSentenceVectorAdapter(nn.Module):
    """Two-branch DeepCoNN-style scorer for precomputed sentence vectors.

    Unlike :class:`DeepCoNNModel`, this adapter replaces token embedding and
    convolution layers with vector projections. It is intended for review
    sentence embeddings that have already been pooled per user and item.
    """

    def __init__(
        self,
        vector_dim: int,
        n_users: int,
        n_items: int,
        latent_dim: int = 32,
        dropout: float = 0.3,
        seed: int = 42,
        global_bias: float = 4.0,
    ) -> None:
        super().__init__()
        if vector_dim <= 0 or n_users <= 0 or n_items <= 0 or latent_dim <= 0:
            raise ValueError(
                "vector_dim, n_users, n_items, and latent_dim must be positive."
            )
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1).")

        self.vector_dim = vector_dim
        self.user_projection = nn.Sequential(
            nn.Linear(vector_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
        )
        self.item_projection = nn.Sequential(
            nn.Linear(vector_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
        )
        self.fm_linear = nn.Linear(2 * latent_dim, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 101)
            self.user_id_emb = nn.Embedding(n_users, latent_dim)
            nn.init.normal_(self.user_id_emb.weight, mean=0.0, std=0.05)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 102)
            self.item_id_emb = nn.Embedding(n_items, latent_dim)
            nn.init.normal_(self.item_id_emb.weight, mean=0.0, std=0.05)
        self.global_bias = nn.Parameter(torch.tensor(4.0))

    def forward(
        self,
        user_idx: torch.Tensor,
        item_idx: torch.Tensor,
        user_vectors: torch.Tensor,
        item_vectors: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ratings from IDs and aligned user/item sentence vectors."""
        if user_vectors.ndim != 2 or item_vectors.ndim != 2:
            raise ValueError("user_vectors and item_vectors must be 2-D tensors.")
        if user_vectors.shape != item_vectors.shape:
            raise ValueError("User and item vector batch shapes must match.")
        if user_vectors.shape[1] != self.vector_dim:
            raise ValueError(
                f"Expected vectors with dimension {self.vector_dim}, "
                f"got {user_vectors.shape[1]}."
            )
        user_latent = self.user_projection(user_vectors)
        item_latent = self.item_projection(item_vectors)
        user_latent = user_latent + self.user_id_emb(user_idx)
        item_latent = item_latent + self.item_id_emb(item_idx)
        return self._combine(user_latent, item_latent) + self.global_bias

    def score_candidates(
        self,
        user_idx: torch.Tensor,
        item_indices: torch.Tensor,
        user_vectors: torch.Tensor,
        item_vectors: torch.Tensor,
    ) -> torch.Tensor:
        """Score a per-user matrix of candidate item vectors."""
        if user_idx.ndim != 1 or item_indices.ndim != 2:
            raise ValueError("user_idx must be 1-D and item_indices must be 2-D.")
        if user_vectors.ndim != 2 or item_vectors.ndim != 3:
            raise ValueError("user_vectors must be 2-D and item_vectors must be 3-D.")
        batch_size, candidate_count = item_indices.shape
        if (
            user_idx.shape[0] != batch_size
            or user_vectors.shape != (batch_size, self.vector_dim)
            or item_vectors.shape != (batch_size, candidate_count, self.vector_dim)
        ):
            raise ValueError("Candidate IDs and vector tensor shapes are inconsistent.")

        user_latent = self.user_projection(user_vectors)
        flat_item_vectors = item_vectors.reshape(
            batch_size * candidate_count, self.vector_dim
        )
        item_latent = self.item_projection(flat_item_vectors).reshape(
            batch_size, candidate_count, -1
        )
        user_latent = user_latent + self.user_id_emb(user_idx)
        item_latent = item_latent + self.item_id_emb(item_indices)
        user_latent = user_latent.unsqueeze(1).expand_as(item_latent)
        return self._combine(user_latent, item_latent)

    def _combine(
        self, user_latent: torch.Tensor, item_latent: torch.Tensor
    ) -> torch.Tensor:
        """Combine two latent vectors with a factorization-machine head."""
        linear = self.fm_linear(torch.cat([user_latent, item_latent], dim=-1)).squeeze(
            -1
        )
        return linear + torch.sum(user_latent * item_latent, dim=-1)


def _validate_positive_integer(name: str, value: int) -> None:
    """Validate a positive integer training parameter."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _validate_batch(
    batch: object,
    model: DeepCoNNModel,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate and move one five-tensor DeepCoNN training batch."""
    if not isinstance(batch, (tuple, list)) or len(batch) != 5:
        raise TypeError(
            "Each batch must contain (user_idx, item_idx, user_reviews, "
            "item_reviews, ratings)."
        )
    if not all(isinstance(value, torch.Tensor) for value in batch):
        raise TypeError("All batch values must be torch.Tensor instances.")

    user_idx, item_idx, user_reviews, item_reviews, ratings = batch
    integer_dtypes = {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    for name, value in (
        ("user_idx", user_idx),
        ("item_idx", item_idx),
        ("user_reviews", user_reviews),
        ("item_reviews", item_reviews),
    ):
        if value.dtype not in integer_dtypes:
            raise TypeError(f"{name} must contain integer indices.")
    if user_idx.ndim != 1 or item_idx.ndim != 1:
        raise ValueError("user_idx and item_idx must have shape (batch_size,).")
    if user_reviews.ndim != 2 or item_reviews.ndim != 2:
        raise ValueError(
            "user_reviews and item_reviews must contain token IDs with "
            "shape (batch_size, sequence_length)."
        )
    batch_size = user_idx.shape[0]
    if (
        batch_size == 0
        or item_idx.shape[0] != batch_size
        or user_reviews.shape[0] != batch_size
        or item_reviews.shape[0] != batch_size
    ):
        raise ValueError("All batch inputs must have the same non-zero batch size.")
    minimum_length = model.user_conv.kernel_size[0]
    if user_reviews.shape[1] < minimum_length or item_reviews.shape[1] < minimum_length:
        raise ValueError(
            "Review token sequences must be at least the convolution kernel size."
        )
    if ratings.numel() != batch_size:
        raise ValueError("ratings must contain exactly one value per batch row.")

    user_idx = user_idx.to(device=device, dtype=torch.long)
    item_idx = item_idx.to(device=device, dtype=torch.long)
    user_reviews = user_reviews.to(device=device, dtype=torch.long)
    item_reviews = item_reviews.to(device=device, dtype=torch.long)
    ratings = ratings.to(device=device, dtype=torch.float32).reshape(-1)
    if not torch.isfinite(ratings).all():
        raise ValueError("ratings must contain only finite values.")
    return user_idx, item_idx, user_reviews, item_reviews, ratings


def _run_epoch(
    model: DeepCoNNModel,
    batches: Iterable[tuple[torch.Tensor, ...]],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    """Run one training or validation epoch and return mean squared error."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0

    for batch in batches:
        user_idx, item_idx, user_reviews, item_reviews, ratings = _validate_batch(
            batch, model, device
        )
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(user_idx, item_idx, user_reviews, item_reviews)
            if predictions.numel() != ratings.numel():
                raise ValueError("The model must return one prediction per rating.")
            loss = nn.functional.mse_loss(predictions.reshape(-1), ratings)
            if training:
                loss.backward()
                optimizer.step()

        count = ratings.numel()
        total_loss += float(loss.detach().item()) * count
        total_examples += count

    if total_examples == 0:
        raise ValueError("A training or validation loader produced no batches.")
    return total_loss / total_examples


def _save_checkpoint_atomically(
    model: DeepCoNNModel,
    checkpoint_path: str | Path,
) -> None:
    """Save model weights atomically to the requested checkpoint path."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(model.state_dict(), temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def train_deepconn(
    model: DeepCoNNModel,
    train_loader: Iterable[tuple[torch.Tensor, ...]],
    val_loader: Iterable[tuple[torch.Tensor, ...]] | None = None,
    *,
    epochs: int = 10,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    device: str | torch.device | None = None,
    patience: int | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, list[float]]:
    """Train DeepCoNN using explicit five-tensor rating batches.

    Each loader batch must be ``(user_idx, item_idx, user_reviews,
    item_reviews, ratings)``. Review inputs are integer token-ID matrices of
    shape ``(batch_size, sequence_length)``; they are not precomputed
    sentence-embedding vectors. The returned history contains per-epoch MSE
    losses. If validation data is provided, the best validation checkpoint is
    retained and optional early stopping is applied. Without validation data,
    the final epoch's weights are saved when ``checkpoint_path`` is supplied.
    """
    if not isinstance(model, DeepCoNNModel):
        raise TypeError("model must be a DeepCoNNModel instance.")
    _validate_positive_integer("epochs", epochs)
    if not isinstance(learning_rate, (int, float)) or isinstance(learning_rate, bool):
        raise TypeError("learning_rate must be a positive finite number.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a positive finite number.")
    if not isinstance(weight_decay, (int, float)) or isinstance(weight_decay, bool):
        raise TypeError("weight_decay must be a finite non-negative number.")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be a finite non-negative number.")
    if patience is not None:
        _validate_positive_integer("patience", patience)
        if val_loader is None:
            raise ValueError("patience requires a validation loader.")

    resolved_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(resolved_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    history: dict[str, list[float]] = {"train_loss": []}
    if val_loader is not None:
        history["val_loss"] = []

    best_val_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(model, train_loader, resolved_device, optimizer)
        history["train_loss"].append(train_loss)
        message = "Epoch %d/%d - train MSE: %.6f"
        values: tuple[object, ...] = (epoch, epochs, train_loss)

        if val_loader is not None:
            val_loss = _run_epoch(model, val_loader, resolved_device, None)
            history["val_loss"].append(val_loss)
            message += " - validation MSE: %.6f"
            values += (val_loss,)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {
                    name: tensor.detach().clone()
                    for name, tensor in model.state_dict().items()
                }
                epochs_without_improvement = 0
                if checkpoint_path is not None:
                    _save_checkpoint_atomically(model, checkpoint_path)
            else:
                epochs_without_improvement += 1

        LOGGER.info(message, *values)
        if patience is not None and epochs_without_improvement >= patience:
            LOGGER.info("Early stopping after %d epochs without improvement.", patience)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    elif checkpoint_path is not None:
        _save_checkpoint_atomically(model, checkpoint_path)

    return history

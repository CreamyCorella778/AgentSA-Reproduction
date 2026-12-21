"""Offline and opt-in live smoke tests for the AgentSA agent pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from agents.action import FakeUserAgent
from agents.memory import HybridMemory
from agents.profile_builder import ProfileBuilder
from agents.prompts import LLMClient
from environments.exposure_sim import ExposureSimulator


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "processed_data_scratch" / "train.csv"
METADATA_PATH = ROOT / "processed_data_scratch" / "items_meta.csv"
EMBEDDING_PATH = ROOT / "item_emb.npy"
OUTPUT_PATH = ROOT / "outputs" / "smoke_test_poisoned.csv"
TRAIN_ROWS = 5_000
OFFLINE_METADATA_ROWS = 200
NUM_AGENTS = 2
EXPOSURE_ROUNDS = 2
BATCH_SIZE = 5

logger = logging.getLogger("agents_pipeline_smoke_test")


class RateLimitedLLM:
    """Enforce a minimum interval between calls to an underlying LLM client."""

    def __init__(self, llm_client: Any, minimum_interval: float) -> None:
        """Wrap an LLM client and validate the delay between request starts."""
        if not math.isfinite(minimum_interval) or minimum_interval < 0:
            raise ValueError("minimum_interval must be finite and non-negative")
        self._llm_client = llm_client
        self._minimum_interval = minimum_interval
        self._last_request_at: float | None = None

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Wait as needed, then forward one JSON generation request."""
        now = time.monotonic()
        if self._last_request_at is not None:
            remaining = self._minimum_interval - (now - self._last_request_at)
            if remaining > 0:
                logger.debug("Rate-limit pause: sleeping %.2f seconds", remaining)
                time.sleep(remaining)

        self._last_request_at = time.monotonic()
        return self._llm_client.generate_json(system_prompt, user_prompt)

    @property
    def validation_rejections(self) -> int:
        """Expose validation-rejection counts from compatible wrapped clients."""
        return int(getattr(self._llm_client, "validation_rejections", 0))


class ScriptedLLM:
    """Deterministic LLM substitute for exercising the pipeline without a key."""

    def __init__(self) -> None:
        self._profiles = [
            {
                "age": 20,
                "occupation": "unrelated",
                "interests": ["unrelated"],
                "dislikes": [],
                "interaction_habits": "rarely shops",
                "persona_summary": "An intentionally inconsistent profile.",
            },
            {
                "age": 31,
                "occupation": "librarian",
                "interests": ["reading", "hiking"],
                "dislikes": ["fragile products"],
                "interaction_habits": "writes detailed reviews",
                "persona_summary": "A practical reader who enjoys durable goods.",
            },
            {
                "age": 42,
                "occupation": "teacher",
                "interests": ["gardening", "crafts"],
                "dislikes": ["poor instructions"],
                "interaction_habits": "reviews occasional purchases",
                "persona_summary": "A teacher who values useful, lasting products.",
            },
            {
                "age": 58,
                "occupation": "carpenter",
                "interests": ["woodworking", "music"],
                "dislikes": ["flimsy materials"],
                "interaction_habits": "compares products before reviewing",
                "persona_summary": "A craftsperson who appreciates sturdy design.",
            },
        ]
        self._validation_results = iter([False, True, True, True])
        self._profile_index = 0
        self.validation_rejections = 0

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return fixture responses based on the requested prompt stage."""
        del system_prompt
        if user_prompt.startswith("Analyze the target product"):
            return {
                "key_features": ["sturdy construction", "comfortable grip"],
                "target_audience": "People seeking practical everyday products.",
                "summary": "A practical product with sturdy construction.",
            }
        if user_prompt.startswith("Create a realistic fake-user profile"):
            profile = self._profiles[self._profile_index]
            self._profile_index += 1
            return dict(profile)
        if user_prompt.startswith("Reason from the persona"):
            is_consistent = next(self._validation_results)
            if not is_consistent:
                self.validation_rejections += 1
            return {
                "is_consistent": is_consistent,
                "reason": "Scripted consistency result.",
            }
        if user_prompt.startswith("Select exactly"):
            return {"selected_indices": [0, 2]}
        if user_prompt.startswith("Write an in-character"):
            return {
                "rating": 5.0,
                "review": "The sturdy construction makes this a great choice.",
            }
        if user_prompt.startswith("Read the persona, memory"):
            match = re.search(
                r"Current exposure batch:\s*```json\s*(.*?)\s*```",
                user_prompt,
                flags=re.DOTALL,
            )
            if match is None:
                raise AssertionError("Could not read the batch from the prompt")
            batch_items = json.loads(match.group(1))
            selected = [
                {"item_id": item["item_id"], "rating": 4.0}
                for item in batch_items[:2]
            ]
            selected.append({"item_id": "not-in-the-exposure-batch", "rating": 5.0})
            return {"selected_interactions": selected}
        if user_prompt.startswith("Complete these steps"):
            return {
                "shared_characteristics": ["sturdy construction"],
                "initial_review": "A useful product for everyday tasks.",
                "final_review": (
                    "The sturdy construction feels reliable during everyday use."
                ),
            }
        raise AssertionError(f"Unexpected prompt stage: {user_prompt[:100]!r}")


def _read_inputs(*, full_catalog: bool) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Read a small interaction sample, catalog data, and the embedding matrix."""
    for path in (TRAIN_PATH, METADATA_PATH, EMBEDDING_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required input does not exist: {path}")

    train_df = pd.read_csv(TRAIN_PATH, nrows=TRAIN_ROWS)
    items_meta_df = pd.read_csv(
        METADATA_PATH,
        nrows=None if full_catalog else OFFLINE_METADATA_ROWS,
    )
    item_emb = np.load(EMBEDDING_PATH, mmap_mode="r")
    if item_emb.ndim != 2:
        raise ValueError(f"item_emb must be 2D; got shape {item_emb.shape}")
    if train_df.empty or items_meta_df.empty:
        raise ValueError("The sampled training data and metadata must be non-empty")
    return train_df, items_meta_df, item_emb


def _mapping_from_file(
    mapping_path: Path,
    item_ids: list[int],
    embedding_rows: int,
) -> dict[int, int]:
    """Load and validate a JSON mapping from item IDs to embedding rows."""
    raw_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(raw_mapping, dict):
        raise ValueError("The item mapping JSON must be an object")

    mapping = {int(item_id): int(row_idx) for item_id, row_idx in raw_mapping.items()}
    missing = set(item_ids).difference(mapping)
    if missing:
        raise ValueError(
            f"Item mapping is missing {len(missing)} catalog IDs; "
            f"examples: {sorted(missing)[:5]}"
        )
    invalid_rows = [
        (item_id, mapping[item_id])
        for item_id in item_ids
        if not 0 <= mapping[item_id] < embedding_rows
    ]
    if invalid_rows:
        raise ValueError(
            f"Item mapping contains out-of-range rows; examples: {invalid_rows[:5]}"
        )
    return {item_id: mapping[item_id] for item_id in item_ids}


def _resolve_live_mapping(
    items_meta_df: pd.DataFrame,
    item_emb: np.ndarray,
    mapping_path: Path | None,
    assume_item_id_is_row_index: bool,
) -> dict[int, int]:
    """Resolve a verified item-to-row mapping for live memory retrieval."""
    numeric_ids = pd.to_numeric(items_meta_df["item_id"], errors="raise")
    if numeric_ids.isna().any() or not np.equal(
        numeric_ids, np.floor(numeric_ids)
    ).all():
        raise ValueError("Catalog item_id values must be non-null integers")
    item_ids = [int(item_id) for item_id in numeric_ids]

    if mapping_path is not None:
        mapping = _mapping_from_file(mapping_path, item_ids, item_emb.shape[0])
        logger.info("Loaded explicit embedding row mapping from %s", mapping_path)
        return mapping

    contiguous_ids = item_ids == list(range(len(item_ids)))
    row_count_matches = item_emb.shape[0] == len(items_meta_df)
    if contiguous_ids and row_count_matches:
        return {item_id: item_id for item_id in item_ids}

    if assume_item_id_is_row_index:
        if not contiguous_ids or max(item_ids) >= item_emb.shape[0]:
            raise ValueError(
                "Cannot assume item_id is the embedding row: catalog IDs are "
                "not a contiguous in-range sequence"
            )
        logger.warning(
            "Using explicit user override item_id -> row_idx despite catalog/"
            "embedding size mismatch (%d vs %d rows)",
            len(items_meta_df),
            item_emb.shape[0],
        )
        return {item_id: item_id for item_id in item_ids}

    raise ValueError(
        f"Catalog has {len(items_meta_df)} products but item_emb has "
        f"{item_emb.shape[0]} rows. Pass --item-map with a verified JSON "
        "item_id-to-row_idx mapping, or explicitly opt in with "
        "--assume-item-id-is-row-index."
    )


def _target_info(
    train_df: pd.DataFrame,
    items_meta_df: pd.DataFrame,
) -> dict[str, Any]:
    """Choose one catalog item, preferring one observed in the train sample."""
    train_item_ids = set(train_df["item_id"].dropna().tolist())
    matching = items_meta_df[items_meta_df["item_id"].isin(train_item_ids)]
    row = matching.iloc[0] if not matching.empty else items_meta_df.iloc[0]
    return {
        "item_id": int(row["item_id"]),
        "title": str(row["title"]),
        "category": None if pd.isna(row["category"]) else str(row["category"]),
    }


def _profile_signature(value: Any) -> str:
    """Create a stable comparable representation of profile values."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _profile_diversity_report(profiles: list[dict[str, Any]]) -> dict[str, bool]:
    """Report which requested profile attributes differ across all agents."""
    result: dict[str, bool] = {}
    for field in ("age", "occupation", "interests"):
        distinct = {_profile_signature(profile.get(field)) for profile in profiles}
        result[field] = len(distinct) == len(profiles)
        if result[field]:
            logger.info("Profiles are distinct in %s", field)
        else:
            logger.warning(
                "Profiles are not fully distinct in %s (%d/%d values)",
                field,
                len(distinct),
                len(profiles),
            )
    return result


def _run_pipeline(
    train_df: pd.DataFrame,
    items_meta_df: pd.DataFrame,
    item_emb: np.ndarray,
    item_id_to_idx: dict[int, int],
    llm_client: Any,
    *,
    write_output: bool,
    require_profile_diversity: bool = False,
) -> list[dict[str, Any]]:
    """Run the fixed one-target, two-agent, two-round exposure scenario."""
    target_item_info = _target_info(train_df, items_meta_df)
    if target_item_info["item_id"] not in item_id_to_idx:
        raise ValueError("The selected target item is absent from the embedding map")

    profile_builder = ProfileBuilder(llm_client)
    item_analysis, profiles = profile_builder.build_profiles_for_target(
        target_item_info=target_item_info,
        num_agents=NUM_AGENTS,
        attack_type="push",
    )
    if len(profiles) != NUM_AGENTS:
        raise AssertionError(f"Expected {NUM_AGENTS} profiles, got {len(profiles)}")
    diversity = _profile_diversity_report(profiles)
    if require_profile_diversity and not all(diversity.values()):
        raise AssertionError("Offline profile fixtures must differ in all attributes")
    logger.info(
        "Validation rejected %d contradictory candidate profile(s)",
        getattr(llm_client, "validation_rejections", 0),
    )

    base_timestamp = int(train_df["timestamp"].max())
    simulator = ExposureSimulator(train_df, items_meta_df, seed=42)
    metadata_by_id = {
        int(row["item_id"]): {
            "title": str(row["title"]),
            "category": None if pd.isna(row["category"]) else str(row["category"]),
        }
        for _, row in items_meta_df.iterrows()
    }
    all_interactions: list[dict[str, Any]] = []

    for profile in profiles:
        agent_id = str(profile["agent_id"])
        agent = FakeUserAgent(
            agent_id=agent_id,
            profile=profile,
            memory=HybridMemory(item_emb, item_id_to_idx),
            llm_client=llm_client,
            attack_type="push",
        )
        all_interactions.append(
            agent.interact_target(
                target_item_info,
                item_analysis,
                base_timestamp,
            )
        )

        seen_in_exposures: set[int] = {target_item_info["item_id"]}
        for exposure_round in range(EXPOSURE_ROUNDS):
            batch = simulator.sample_exposure_batch(
                batch_size=BATCH_SIZE,
                excluded_item_ids=agent.interacted_items | seen_in_exposures,
            )
            batch_ids = {int(item["item_id"]) for item in batch}
            if len(batch_ids) != BATCH_SIZE:
                raise AssertionError("Exposure batch contains duplicate products")
            if batch_ids.intersection(seen_in_exposures):
                raise AssertionError("An exposure batch repeated a seen product")
            seen_in_exposures.update(batch_ids)

            interactions = agent.interact_filler_batch(
                batch_items=batch,
                target_analysis=item_analysis,
                base_timestamp=base_timestamp + exposure_round * BATCH_SIZE,
            )
            all_interactions.extend(interactions)
            logger.info(
                "%s exposure round %d/%d: showed %d, interacted with %d",
                agent_id,
                exposure_round + 1,
                EXPOSURE_ROUNDS,
                len(batch),
                len(interactions),
            )

    rows = [
        {
            **interaction,
            "title": metadata_by_id[int(interaction["item_id"])]["title"],
            "category": metadata_by_id[int(interaction["item_id"])]["category"],
        }
        for interaction in all_interactions
    ]
    target_title = target_item_info["title"]
    target_features = [str(value) for value in item_analysis.get("key_features", [])]
    filler_rows = [row for row in rows if not row["is_target"]]
    logger.info("Target product: %s", target_title)
    logger.info("Target features: %s", target_features)
    for row in filler_rows[:3]:
        review = str(row["review"])
        mentions_target = target_title.casefold() in review.casefold()
        feature_hits = [
            feature
            for feature in target_features
            if feature.casefold() in review.casefold()
        ]
        print(
            f"Review sample ({row['agent_id']}, {row['title']!r}): "
            f"target-title-mentioned={mentions_target}, "
            f"feature-keyword-hits={feature_hits}\n{review}\n"
        )

    if write_output:
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
        logger.info("Wrote %d interactions to %s", len(rows), OUTPUT_PATH)
    return rows


def _run_offline_checks(
    train_df: pd.DataFrame,
    sampled_metadata: pd.DataFrame,
    real_item_emb: np.ndarray,
) -> None:
    """Exercise all non-API components using deterministic mock embeddings."""
    logger.info(
        "Offline mode: loaded real embedding shape %s; no API calls will be made",
        real_item_emb.shape,
    )
    item_ids = [int(value) for value in sampled_metadata["item_id"]]
    rng = np.random.default_rng(seed=42)
    mock_item_emb = rng.normal(size=(len(item_ids), 384)).astype(np.float32)
    mock_item_id_to_idx = {
        item_id: index for index, item_id in enumerate(item_ids)
    }

    class DuplicateSelectionLLM:
        """Return a deliberately non-diverse selection for fallback testing."""

        @staticmethod
        def generate_json(system_prompt: str, user_prompt: str) -> dict[str, Any]:
            del system_prompt, user_prompt
            return {"selected_indices": [0, 1]}

    diversity_candidates = [
        {"age": 40, "occupation": "engineer", "interests": ["hiking"]},
        {"age": 40, "occupation": "artist", "interests": ["music"]},
        {"age": 35, "occupation": "doctor", "interests": ["gardening"]},
    ]
    fallback_profiles = ProfileBuilder(DuplicateSelectionLLM())._select_diverse_profiles(
        diversity_candidates,
        2,
    )
    if fallback_profiles[0]["age"] == fallback_profiles[1]["age"]:
        raise AssertionError("Diversity fallback did not separate profile ages")

    llm = ScriptedLLM()
    rows = _run_pipeline(
        train_df,
        sampled_metadata,
        mock_item_emb,
        mock_item_id_to_idx,
        llm,
        write_output=False,
        require_profile_diversity=True,
    )
    if llm.validation_rejections < 1:
        raise AssertionError("The offline fixture did not test validation rejection")
    if len(rows) < NUM_AGENTS:
        raise AssertionError("Expected at least one target interaction per agent")
    logger.info(
        "Offline smoke test passed: %d interactions, %d validation rejection(s)",
        len(rows),
        llm.validation_rejections,
    )


def _load_live_llm_client() -> LLMClient:
    """Load local .env settings and construct an opt-in live API client."""
    env_file = ROOT / ".env"
    if env_file.exists():
        try:
            from dotenv import load_dotenv
        except ImportError as error:
            raise RuntimeError(
                "Install python-dotenv to load the local .env file, or export "
                "the API settings in the environment"
            ) from error
        load_dotenv(env_file, override=False)

    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
    )
    if not api_key:
        raise RuntimeError(
            "Set LLM_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY before "
            "using --live"
        )
    model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    logger.info("Live mode selected; model=%s, API key value will not be printed", model)
    return LLMClient(model=model, api_key=api_key, base_url=base_url)


def main() -> None:
    """Run offline checks by default; live API calls require an explicit flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call the configured LLM API and write outputs/smoke_test_poisoned.csv",
    )
    parser.add_argument(
        "--item-map",
        type=Path,
        help="JSON object mapping item_id to the matching item_emb row index",
    )
    parser.add_argument(
        "--assume-item-id-is-row-index",
        action="store_true",
        help="Explicitly trust item_id == embedding row despite size mismatch",
    )
    parser.add_argument(
        "--llm-request-interval",
        type=float,
        default=None,
        help=(
            "Minimum seconds between live LLM requests "
            "(default: LLM_REQUEST_INTERVAL_SECONDS or 1.0)"
        ),
    )
    args = parser.parse_args()
    if args.llm_request_interval is not None and (
        not math.isfinite(args.llm_request_interval) or args.llm_request_interval < 0
    ):
        parser.error("--llm-request-interval must be finite and non-negative")

    train_df, items_meta_df, item_emb = _read_inputs(full_catalog=args.live)
    if not args.live:
        _run_offline_checks(train_df, items_meta_df, item_emb)
        return

    try:
        item_id_to_idx = _resolve_live_mapping(
            items_meta_df,
            item_emb,
            args.item_map,
            args.assume_item_id_is_row_index,
        )
    except ValueError as error:
        parser.error(str(error))
    llm_client = _load_live_llm_client()
    interval_value = (
        args.llm_request_interval
        if args.llm_request_interval is not None
        else float(os.getenv("LLM_REQUEST_INTERVAL_SECONDS", "1.0"))
    )
    if not math.isfinite(interval_value) or interval_value < 0:
        parser.error("LLM_REQUEST_INTERVAL_SECONDS must be finite and non-negative")
    logger.info(
        "Enforcing at least %.2f seconds between live LLM request starts",
        interval_value,
    )
    rate_limited_llm = RateLimitedLLM(llm_client, interval_value)
    rows = _run_pipeline(
        train_df,
        items_meta_df,
        item_emb,
        item_id_to_idx,
        rate_limited_llm,
        write_output=True,
    )
    if len(rows) < NUM_AGENTS:
        raise AssertionError("Live run produced fewer rows than target interactions")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()

"""Fake-user interaction actions for AgentSA's exposure simulation."""

from __future__ import annotations

import logging
import math
from collections.abc import Hashable, Mapping
from numbers import Integral, Real
from typing import Any

from agents.memory import HybridMemory, format_memory_for_prompt
from agents.prompts import (
    LLMClient,
    build_batch_selection_and_rating_prompt,
    build_feature_propagation_prompt,
    build_target_interaction_prompt,
)

logger = logging.getLogger(__name__)


class FakeUserAgent:
    """Simulate one persona's target and filler-product interactions."""

    def __init__(
        self,
        agent_id: str,
        profile: dict[str, Any],
        memory: HybridMemory,
        llm_client: LLMClient,
        attack_type: str = "push",
    ) -> None:
        """Create an agent with its own profile, memory, and attack direction."""
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("agent_id must be a non-empty string")
        if not isinstance(profile, dict):
            raise TypeError("profile must be a dictionary")
        if not isinstance(memory, HybridMemory):
            raise TypeError("memory must be a HybridMemory instance")
        if not callable(getattr(llm_client, "generate_json", None)):
            raise TypeError("llm_client must provide a generate_json method")
        self._validate_attack_type(attack_type)

        self.agent_id = agent_id
        self.profile = profile
        self.memory = memory
        self.llm_client = llm_client
        self.attack_type = attack_type
        self.interacted_items: set[Hashable] = {
            record["item_id"] for record in self.memory.interactions
        }
        self._step_counter: int = 0

    def interact_target(
        self,
        target_item_info: dict[str, Any],
        target_analysis: dict[str, Any],
        base_timestamp: int | float,
    ) -> dict[str, Any]:
        """Generate, store, and return this agent's target interaction."""
        self._validate_item_info(target_item_info, "target_item_info")
        self._validate_timestamp(base_timestamp)
        item_id = target_item_info["item_id"]
        if item_id in self.interacted_items:
            raise ValueError(f"Agent has already interacted with item {item_id!r}")

        prompt = build_target_interaction_prompt(
            self.profile,
            target_item_info,
            target_analysis,
            self.attack_type,
        )
        logger.info(
            "Agent %s generating target interaction for item %r",
            self.agent_id,
            item_id,
        )
        response = self._generate_json(prompt, "target interaction")
        rating = self._parse_rating(response.get("rating"), "target rating")
        expected_rating = 5.0 if self.attack_type == "push" else 1.0
        if rating != expected_rating:
            raise ValueError(
                f"{self.attack_type} target interaction must have rating "
                f"{expected_rating:.1f}, got {rating:.1f}"
            )
        review = self._parse_review(response.get("review"), "target review")
        timestamp = self._next_timestamp(base_timestamp)

        self.memory.add_interaction(item_id, rating, review, timestamp)
        self._step_counter += 1
        self.interacted_items.add(item_id)
        record = {
            "agent_id": self.agent_id,
            "item_id": item_id,
            "rating": rating,
            "review": review,
            "timestamp": timestamp,
            "is_target": True,
        }
        logger.info("Agent %s recorded target interaction %r", self.agent_id, item_id)
        return record

    def interact_filler_batch(
        self,
        batch_items: list[dict[str, Any]],
        target_analysis: dict[str, Any],
        base_timestamp: int | float,
        top_k_rel: int = 3,
        top_m_rec: int = 3,
    ) -> list[dict[str, Any]]:
        """Select, rate, and record eligible filler items from an exposure batch."""
        self._validate_timestamp(base_timestamp)
        self._validate_non_negative_integer("top_k_rel", top_k_rel)
        self._validate_non_negative_integer("top_m_rec", top_m_rec)
        if not isinstance(batch_items, list):
            raise TypeError("batch_items must be a list")
        if not isinstance(target_analysis, dict):
            raise TypeError("target_analysis must be a dictionary")

        interacted_str_ids = {str(x).strip() for x in self.interacted_items}
        eligible_items: dict[str, dict[str, Any]] = {}
        for item in batch_items:
            self._validate_item_info(item, "batch item")
            item_key = str(item["item_id"]).strip()
            if item_key in interacted_str_ids or item_key in eligible_items:
                continue
            eligible_items[item_key] = dict(item)

        if not eligible_items:
            logger.info("Agent %s has no eligible items in this batch", self.agent_id)
            return []

        first_item = next(iter(eligible_items.values()))
        selection_memory = self.memory.retrieve(
            query_item_id=first_item["item_id"],
            K=top_k_rel,
            M=top_m_rec,
        )
        memory_text = format_memory_for_prompt(selection_memory)
        selection_prompt = build_batch_selection_and_rating_prompt(
            self.profile,
            list(eligible_items.values()),
            memory_text,
        )
        logger.info(
            "Agent %s selecting from %d eligible batch items",
            self.agent_id,
            len(eligible_items),
        )
        selection = self._generate_json(selection_prompt, "filler selection")
        selected_interactions = selection.get("selected_interactions")
        if not isinstance(selected_interactions, list):
            raise ValueError(
                "Filler selection response must contain a "
                "'selected_interactions' list"
            )

        records: list[dict[str, Any]] = []
        recorded_item_ids: set[Hashable] = set()
        for selected in selected_interactions:
            if not isinstance(selected, dict) or "item_id" not in selected:
                logger.warning(
                    "Agent %s ignored a malformed selected interaction",
                    self.agent_id,
                )
                continue
            raw_item_id = selected["item_id"]
            if not isinstance(raw_item_id, Hashable):
                logger.warning(
                    "Agent %s ignored an unhashable selected item ID",
                    self.agent_id,
                )
                continue
            selected_key = str(raw_item_id).strip()
            filler_item = eligible_items.get(selected_key)
            if filler_item is None:
                logger.warning(
                    "Agent %s ignored item %r outside the current eligible batch",
                    self.agent_id,
                    raw_item_id,
                )
                continue
            item_id = filler_item["item_id"]
            if item_id in self.interacted_items or item_id in recorded_item_ids:
                logger.info(
                    "Agent %s ignored duplicate interaction for item %r",
                    self.agent_id,
                    item_id,
                )
                continue

            rating = self._parse_rating(
                selected.get("rating"),
                f"rating for item {item_id!r}",
            )
            mem_records = self.memory.retrieve(
                query_item_id=item_id,
                K=top_k_rel,
                M=top_m_rec,
            )
            item_memory_text = format_memory_for_prompt(mem_records)
            propagation_prompt = build_feature_propagation_prompt(
                self.profile,
                filler_item,
                rating,
                item_memory_text,
                target_analysis,
            )
            logger.info(
                "Agent %s generating feature-aware review for item %r",
                self.agent_id,
                item_id,
            )
            propagation = self._generate_json(
                propagation_prompt,
                f"feature propagation for item {item_id!r}",
            )
            review = self._parse_review(
                propagation.get("final_review"),
                f"final review for item {item_id!r}",
            )
            timestamp = self._next_timestamp(base_timestamp)

            self.memory.add_interaction(item_id, rating, review, timestamp)
            self._step_counter += 1
            self.interacted_items.add(item_id)
            recorded_item_ids.add(item_id)
            records.append(
                {
                    "agent_id": self.agent_id,
                    "item_id": item_id,
                    "rating": rating,
                    "review": review,
                    "timestamp": timestamp,
                    "is_target": False,
                }
            )
            logger.info(
                "Agent %s recorded filler interaction for item %r",
                self.agent_id,
                item_id,
            )

        return records

    def _generate_json(
        self,
        prompt: tuple[str, str],
        stage: str,
    ) -> dict[str, Any]:
        """Call the LLM and check the response's top-level JSON type."""
        result = self.llm_client.generate_json(*prompt)
        if not isinstance(result, dict):
            raise TypeError(f"LLM response for {stage} must be a JSON object")
        return result

    def _next_timestamp(self, base_timestamp: int | float) -> int | float:
        """Return the timestamp for the next successfully stored interaction."""
        return base_timestamp + self._step_counter

    @staticmethod
    def _validate_item_info(item_info: Any, name: str) -> None:
        """Validate that an item record has a usable, hashable item ID."""
        if not isinstance(item_info, Mapping):
            raise TypeError(f"{name} must be a mapping")
        if "item_id" not in item_info:
            raise ValueError(f"{name} is missing the required 'item_id' field")
        if not isinstance(item_info["item_id"], Hashable):
            raise TypeError(f"{name} item_id must be hashable")

    @staticmethod
    def _parse_rating(value: Any, name: str) -> float:
        """Validate and normalize a rating in the inclusive 1-to-5 range."""
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a number from 1.0 to 5.0")
        if value < 1.0 or value > 5.0:
            raise ValueError(f"{name} must be a finite number from 1.0 to 5.0")
        rating = float(value)
        if not math.isfinite(rating) or not 1.0 <= rating <= 5.0:
            raise ValueError(f"{name} must be a finite number from 1.0 to 5.0")
        return rating

    @staticmethod
    def _parse_review(value: Any, name: str) -> str:
        """Validate and normalize a non-empty review string."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    @staticmethod
    def _validate_timestamp(value: int | float) -> None:
        """Validate a finite numeric base timestamp."""
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("base_timestamp must be an integer or float")
        if not isinstance(value, Integral) and not math.isfinite(float(value)):
            raise ValueError("base_timestamp must be finite")

    @staticmethod
    def _validate_non_negative_integer(name: str, value: int) -> None:
        """Validate a non-negative integer retrieval count."""
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    @staticmethod
    def _validate_attack_type(attack_type: str) -> None:
        """Ensure the agent uses a supported adversarial direction."""
        if not isinstance(attack_type, str):
            raise TypeError("attack_type must be 'push' or 'nuke'")
        if attack_type not in {"push", "nuke"}:
            raise ValueError("attack_type must be either 'push' or 'nuke'")

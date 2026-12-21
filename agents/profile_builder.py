"""Target-aware fake-user profile construction for AgentSA."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from typing import Any

from agents.prompts import (
    LLMClient,
    build_item_analysis_prompt,
    build_profile_diversity_prompt,
    build_profile_inference_prompt,
    build_profile_validation_prompt,
)


logger = logging.getLogger(__name__)


class ProfileBuilder:
    """Construct validated, diverse fake-user profiles for a target product."""

    def __init__(
        self,
        llm_client: LLMClient,
        oversample_ratio: float = 1.5,
        max_inference_attempts: int = 3,
    ) -> None:
        """Initialize the profile builder and validate generation settings.

        ``max_inference_attempts`` is the maximum number of inference and
        validation attempts for each candidate profile.
        """
        if not isinstance(oversample_ratio, Real) or isinstance(
            oversample_ratio, bool
        ):
            raise TypeError("oversample_ratio must be a finite number >= 1")
        if not math.isfinite(oversample_ratio) or oversample_ratio < 1:
            raise ValueError("oversample_ratio must be a finite number >= 1")
        self._validate_non_negative_integer(
            "max_inference_attempts",
            max_inference_attempts,
        )
        if max_inference_attempts == 0:
            raise ValueError("max_inference_attempts must be at least 1")
        if not callable(getattr(llm_client, "generate_json", None)):
            raise TypeError("llm_client must provide a generate_json method")

        self.llm_client = llm_client
        self.oversample_ratio = float(oversample_ratio)
        self.max_inference_attempts = int(max_inference_attempts)

    def build_profiles_for_target(
        self,
        target_item_info: dict[str, Any],
        num_agents: int,
        attack_type: str = "push",
        save_path: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Analyze a target, construct validated profiles, and diversify them.

        Invalid selected indices from the diversity response are discarded;
        any shortfall is filled deterministically from the remaining candidates.
        If validation yields fewer candidates than requested, existing valid
        personas are copied to fill the output. A request with no valid persona
        raises ``RuntimeError`` rather than creating an unvalidated profile.
        """
        self._validate_non_negative_integer("num_agents", num_agents)
        if not isinstance(attack_type, str):
            raise TypeError("attack_type must be 'push' or 'nuke'")
        if attack_type not in {"push", "nuke"}:
            raise ValueError("attack_type must be either 'push' or 'nuke'")
        if not isinstance(target_item_info, Mapping):
            raise TypeError("target_item_info must be a mapping")
        required_fields = {"item_id", "title", "category"}
        missing_fields = required_fields.difference(target_item_info)
        if missing_fields:
            raise ValueError(
                "target_item_info is missing required fields: "
                f"{sorted(missing_fields)}"
            )

        target_count = math.ceil(num_agents * self.oversample_ratio)
        logger.info(
            "Starting profile construction for target %r: %d agents, "
            "%d candidate profiles, attack_type=%s",
            target_item_info["item_id"],
            num_agents,
            target_count,
            attack_type,
        )

        analysis_prompt = build_item_analysis_prompt(dict(target_item_info))
        item_analysis = self._generate_json(analysis_prompt, "target analysis")
        logger.info("Target item analysis completed")

        candidate_profiles: list[dict[str, Any]] = []
        for candidate_number in range(1, target_count + 1):
            for attempt_number in range(1, self.max_inference_attempts + 1):
                logger.info(
                    "Generating candidate %d/%d (attempt %d/%d)",
                    candidate_number,
                    target_count,
                    attempt_number,
                    self.max_inference_attempts,
                )
                inference_prompt = build_profile_inference_prompt(
                    dict(target_item_info),
                    item_analysis,
                    attack_type,
                )
                profile = self._generate_json(
                    inference_prompt,
                    f"profile inference {candidate_number}",
                )
                validation_prompt = build_profile_validation_prompt(
                    profile,
                    dict(target_item_info),
                    attack_type,
                )
                validation = self._generate_json(
                    validation_prompt,
                    f"profile validation {candidate_number}",
                )
                is_consistent = validation.get("is_consistent")
                if not isinstance(is_consistent, bool):
                    raise ValueError(
                        "Profile validation response must contain a boolean "
                        "'is_consistent' field"
                    )
                if is_consistent:
                    candidate_profiles.append(profile)
                    logger.info(
                        "Candidate %d validated (%d/%d accepted)",
                        candidate_number,
                        len(candidate_profiles),
                        target_count,
                    )
                    break

                logger.warning(
                    "Candidate %d rejected on attempt %d/%d",
                    candidate_number,
                    attempt_number,
                    self.max_inference_attempts,
                )
            else:
                logger.warning(
                    "Skipping candidate %d after %d rejected attempts",
                    candidate_number,
                    self.max_inference_attempts,
                )

        if num_agents and not candidate_profiles:
            raise RuntimeError(
                "No candidate profile passed validation; cannot build profiles"
            )

        selected_profiles = self._select_diverse_profiles(
            candidate_profiles,
            num_agents,
        )
        profiles = [
            {**profile, "agent_id": f"fake_user_{index}"}
            for index, profile in enumerate(selected_profiles)
        ]
        logger.info(
            "Profile construction completed: %d/%d profiles returned",
            len(profiles),
            num_agents,
        )

        if save_path is not None:
            checkpoint = {
                "target_item_info": dict(target_item_info),
                "attack_type": attack_type,
                "item_analysis": item_analysis,
                "profiles": profiles,
            }
            self._save_checkpoint(save_path, checkpoint)

        return item_analysis, profiles

    def _select_diverse_profiles(
        self,
        candidate_profiles: list[dict[str, Any]],
        num_agents: int,
    ) -> list[dict[str, Any]]:
        """Select exactly the requested count from validated candidates."""
        if num_agents == 0:
            return []
        if len(candidate_profiles) < num_agents:
            logger.warning(
                "Only %d valid candidates for %d agents; repeating validated "
                "profiles to meet the requested count",
                len(candidate_profiles),
                num_agents,
            )
            return [
                dict(candidate_profiles[index % len(candidate_profiles)])
                for index in range(num_agents)
            ]
        if len(candidate_profiles) == num_agents:
            return [dict(profile) for profile in candidate_profiles]

        diversity_prompt = build_profile_diversity_prompt(
            candidate_profiles,
            num_agents,
        )
        response = self._generate_json(diversity_prompt, "profile diversity")
        raw_indices = response.get("selected_indices")
        selected_indices: list[int] = []
        if isinstance(raw_indices, list):
            for index in raw_indices:
                if (
                    isinstance(index, Integral)
                    and not isinstance(index, bool)
                    and 0 <= index < len(candidate_profiles)
                    and index not in selected_indices
                ):
                    selected_indices.append(int(index))
                if len(selected_indices) == num_agents:
                    break
        else:
            logger.warning(
                "Diversity response has no selected_indices list; "
                "using deterministic fallback"
            )

        if len(selected_indices) < num_agents:
            logger.warning(
                "Diversity response selected %d/%d valid profiles; "
                "filling the remainder in candidate order",
                len(selected_indices),
                num_agents,
            )
            for index in range(len(candidate_profiles)):
                if index not in selected_indices:
                    selected_indices.append(index)
                if len(selected_indices) == num_agents:
                    break

        diverse_indices = self._choose_diverse_indices(
            candidate_profiles,
            selected_indices,
        )
        if diverse_indices != selected_indices:
            logger.info(
                "Adjusted LLM-selected profiles to improve demographic and "
                "interest diversity"
            )
        return [dict(candidate_profiles[index]) for index in diverse_indices]

    @staticmethod
    def _choose_diverse_indices(
        candidate_profiles: list[dict[str, Any]],
        preferred_indices: list[int],
    ) -> list[int]:
        """Greedily maximize distinct profile attributes with stable tie breaks."""
        fields = ("age", "occupation", "interests", "interaction_habits")
        candidate_values: list[dict[str, set[str]]] = []
        value_frequencies: dict[str, dict[str, int]] = {
            field: {} for field in fields
        }

        for profile in candidate_profiles:
            values_by_field: dict[str, set[str]] = {}
            for field in fields:
                value = profile.get(field)
                if value is None:
                    values: set[str] = set()
                elif field == "interests" and isinstance(value, (list, tuple, set)):
                    values = {
                        json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
                        for item in value
                        if item is not None
                    }
                else:
                    values = {
                        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
                    }
                values_by_field[field] = values
                for normalized_value in values:
                    frequencies = value_frequencies[field]
                    frequencies[normalized_value] = (
                        frequencies.get(normalized_value, 0) + 1
                    )
            candidate_values.append(values_by_field)

        preference_order = preferred_indices + [
            index
            for index in range(len(candidate_profiles))
            if index not in preferred_indices
        ]
        preference_rank = {
            index: rank for rank, index in enumerate(preference_order)
        }

        def rarity_score(index: int) -> float:
            return sum(
                sum(
                    1.0 / value_frequencies[field][value]
                    for value in candidate_values[index][field]
                )
                / len(candidate_values[index][field])
                for field in fields
                if candidate_values[index][field]
            )

        first_index = max(
            range(len(candidate_profiles)),
            key=lambda index: (rarity_score(index), -preference_rank[index]),
        )
        selected = [first_index]
        remaining = set(range(len(candidate_profiles))) - {first_index}

        while len(selected) < len(preferred_indices):
            selected_values = {
                field: set().union(
                    *(candidate_values[index][field] for index in selected)
                )
                for field in fields
            }

            def novelty_score(index: int) -> float:
                score = 0.0
                for field in fields:
                    values = candidate_values[index][field]
                    if not values:
                        continue
                    new_values = values - selected_values[field]
                    if field == "interests":
                        score += len(new_values) / len(values)
                    else:
                        score += float(bool(new_values))
                return score

            next_index = max(
                remaining,
                key=lambda index: (
                    novelty_score(index),
                    rarity_score(index),
                    -preference_rank[index],
                ),
            )
            selected.append(next_index)
            remaining.remove(next_index)

        return selected

    def _generate_json(
        self,
        prompt: tuple[str, str],
        stage: str,
    ) -> dict[str, Any]:
        """Call the LLM and ensure each workflow stage returns a JSON object."""
        result = self.llm_client.generate_json(*prompt)
        if not isinstance(result, dict):
            raise TypeError(f"LLM response for {stage} must be a JSON object")
        return result

    @staticmethod
    def _save_checkpoint(
        save_path: str,
        checkpoint: dict[str, Any],
    ) -> None:
        """Atomically save analysis and profiles as a UTF-8 JSON checkpoint."""
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(checkpoint, ensure_ascii=False, indent=2)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(serialized)
            os.replace(temporary_path, path)
        except OSError:
            logger.exception("Could not save profile checkpoint to %s", path)
            raise
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning(
                        "Could not remove temporary checkpoint file %s",
                        temporary_path,
                        exc_info=True,
                    )

        logger.info("Saved profile checkpoint to %s", path)

    @staticmethod
    def _validate_non_negative_integer(name: str, value: int) -> None:
        """Validate a non-negative integer configuration value."""
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
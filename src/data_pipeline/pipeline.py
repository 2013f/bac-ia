"""Core orchestration for validated, cleaned and deduplicated local records."""

from collections.abc import Mapping
from collections.abc import Callable
from typing import Any

from .cleaning import prepare_record
from .config import DataPipelineConfig
from .deduplication import deduplicate_exact
from .splitting import split_records


def prepare_and_split(
    records: list[dict[str, Any]],
    source_registry: Mapping[str, Mapping[str, Any]],
    license_registry: Mapping[str, Mapping[str, Any]],
    *,
    seed: int | None = None,
    train_fraction: float | None = None,
    config: DataPipelineConfig | None = None,
    arabic_register_classifier: Callable[[str], tuple[str, float]] | None = None,
    near_duplicate_grouper: Callable[[list[dict[str, Any]]], list[str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    effective_seed = config.seed if seed is None and config else (2026 if seed is None else seed)
    effective_train_fraction = (
        config.train_fraction if train_fraction is None and config else (0.95 if train_fraction is None else train_fraction)
    )
    confidence = config.minimum_language_confidence if config else 0.65
    register_confidence = config.minimum_arabic_register_confidence if config else 0.8
    prepared = [
        prepare_record(
            record,
            source_registry,
            license_registry,
            minimum_language_confidence=confidence,
            minimum_arabic_register_confidence=register_confidence,
            arabic_register_classifier=arabic_register_classifier,
        )
        for record in records
    ]
    unique = deduplicate_exact(prepared)
    if near_duplicate_grouper is not None:
        from .deduplication import apply_near_duplicate_groups

        unique = apply_near_duplicate_groups(unique, near_duplicate_grouper)
    eligible: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    uncertain_policy = config.uncertain_arabic_policy if config else "review"
    for record in unique:
        language = record["detected_language"]
        if language == "ar" and record["arabic_register_status"] == "dialect":
            excluded.append(record)
        elif language == "ar" and record["arabic_register_status"] == "uncertain":
            if uncertain_policy == "review":
                review.append(record)
            else:
                excluded.append(record)
        elif record["mixed_language_review_required"]:
            review.append(record)
        elif record["language_review_required"]:
            review.append(record)
        elif language == "ar":
            if record["arabic_register_eligible"]:
                eligible.append(record)
            else:
                review.append(record)
        elif language in {"en", "fr"}:
            eligible.append(record)
        else:
            review.append(record)
    if len(eligible) >= 2:
        splits = split_records(eligible, seed=effective_seed, train_fraction=effective_train_fraction)
    elif eligible:
        raise ValueError("at least two eligible split groups are required for train/validation")
    else:
        splits = {"train": [], "validation": []}
    splits["review"] = review
    splits["excluded"] = excluded
    return splits

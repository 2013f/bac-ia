"""Token-count distribution reports using a caller-provided local counter."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math
import random
from typing import Any


@dataclass(frozen=True)
class TokenCounter:
    """Explicit adapter for a local tokenizer/counter and its artifact identity."""

    token_counter_id: str
    count: Callable[[str], int]

    def __post_init__(self) -> None:
        if not self.token_counter_id.strip():
            raise ValueError("token_counter_id must be nonempty")

    def __call__(self, text: str) -> int:
        return self.count(text)


def token_distribution(
    records: Iterable[dict[str, Any]],
    token_count: Callable[[str], int],
    languages: tuple[str, ...] = ("ar", "en", "fr"),
    target_ratios: dict[str, float] | None = None,
) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        language = record.get("detected_language", record.get("language"))
        if language not in languages:
            continue
        text = record.get("cleaned_text", record.get("text"))
        if not isinstance(text, str):
            raise ValueError("token distribution requires a text field")
        count = token_count(text)
        if not isinstance(count, int) or count < 0:
            raise ValueError("token_count callback must return a nonnegative integer")
        counts[language] += count
    total = sum(counts.values())
    language_results = {
        language: {
            "tokens": counts[language],
            "ratio": counts[language] / total if total else 0.0,
        }
        for language in languages
    }
    if target_ratios is not None:
        for language in languages:
            target = target_ratios.get(language, 0.0)
            language_results[language]["target_ratio"] = target
            language_results[language]["deviation"] = language_results[language]["ratio"] - target
    return {
        "total_tokens": total,
        "languages": language_results,
        "absolute_deviation_sum": (
            sum(abs(language_results[language]["deviation"]) for language in languages)
            if target_ratios is not None
            else None
        ),
    }


def balance_by_token_ratio(
    records: list[dict[str, Any]],
    token_count: Callable[[str], int],
    target_ratios: dict[str, float],
    seed: int = 2026,
    oversize_policy: str = "exclude",
) -> dict[str, Any]:
    """Deterministically select whole records toward target token proportions.

    The smallest available language pool limits the common token budget. Whole
    records may cause small ratio deviations; call token_distribution on the
    result and record the observed ratios in the dataset manifest.
    """
    if not target_ratios or any(
        not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
        for value in target_ratios.values()
    ):
        raise ValueError("target ratios must be a nonempty mapping of nonnegative numbers")
    if abs(sum(target_ratios.values()) - 1.0) > 1e-9:
        raise ValueError("target ratios must sum to 1")
    if oversize_policy not in {"exclude", "error"}:
        raise ValueError("oversize_policy must be 'exclude' or 'error'")
    by_language: dict[str, list[tuple[dict[str, Any], int]]] = {language: [] for language in target_ratios}
    for record in records:
        language = record.get("detected_language", record.get("language"))
        if language not in by_language:
            continue
        text = record.get("cleaned_text", record.get("text"))
        if not isinstance(text, str):
            raise ValueError("token balancing requires a text field")
        count = token_count(text)
        if not isinstance(count, int) or count < 0:
            raise ValueError("token_count callback must return a nonnegative integer")
        by_language[language].append((record, count))
    positive_languages = [language for language, ratio in target_ratios.items() if ratio > 0]
    if not positive_languages:
        raise ValueError("at least one target ratio must be positive")
    totals = {language: sum(count for _, count in by_language[language]) for language in positive_languages}
    missing_languages = [language for language in positive_languages if totals[language] == 0]
    if missing_languages:
        return {
            "status": "missing_language_data",
            "records": [],
            "missing_languages": missing_languages,
            "available_tokens": totals,
            "target_ratios": dict(target_ratios),
            "token_distribution": token_distribution([], token_count, tuple(target_ratios), target_ratios),
            "oversized_record_counts": {language: 0 for language in target_ratios},
            "limiting_languages": [],
            "common_token_budget": 0.0,
        }
    common_budget = min(totals[language] / target_ratios[language] for language in positive_languages)
    capacities = {language: totals[language] / target_ratios[language] for language in positive_languages}
    limiting_languages = [
        language for language, capacity in capacities.items() if math.isclose(capacity, common_budget, rel_tol=1e-12)
    ]
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    oversized_counts = {language: 0 for language in target_ratios}
    budgets = {language: common_budget * target_ratios[language] for language in positive_languages}
    for language in positive_languages:
        candidates = list(by_language[language])
        oversized = [(record, count) for record, count in candidates if count > budgets[language]]
        oversized_counts[language] = len(oversized)
        if oversized and oversize_policy == "error":
            raise ValueError(f"{len(oversized)} {language} record(s) exceed the token budget")
        candidates = [(record, count) for record, count in candidates if count <= budgets[language]]
        rng.shuffle(candidates)
        budget = budgets[language]
        used = 0
        for record, count in candidates:
            if count == 0 or used + count > budget:
                continue
            selected.append(record)
            used += count
    distribution = token_distribution(selected, token_count, tuple(target_ratios), target_ratios)
    status = "balanced" if distribution["absolute_deviation_sum"] <= 1e-9 else "approximate"
    if any(oversized_counts.values()):
        status = "approximate_with_oversized_records_excluded"
    return {
        "status": status,
        "records": selected,
        "target_ratios": dict(target_ratios),
        "available_tokens": totals,
        "common_token_budget": common_budget,
        "limiting_languages": limiting_languages,
        "token_budgets": budgets,
        "oversize_policy": oversize_policy,
        "oversized_record_counts": oversized_counts,
        "token_distribution": distribution,
        "missing_languages": [],
    }

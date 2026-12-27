"""Validated loader for the versioned data-pipeline JSON configuration."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataPipelineConfig:
    languages: tuple[str, ...]
    target_token_ratios: dict[str, float]
    train_fraction: float
    validation_fraction: float
    seed: int
    minimum_language_confidence: float
    minimum_arabic_register_confidence: float
    uncertain_arabic_policy: str
    oversize_policy: str

    def __post_init__(self) -> None:
        if set(self.languages) != {"ar", "en", "fr"}:
            raise ValueError("languages must include exactly ar, en, and fr")
        if set(self.target_token_ratios) != set(self.languages):
            raise ValueError("target_token_ratios must define each configured language")
        if any(
            not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio < 0
            for ratio in self.target_token_ratios.values()
        ):
            raise ValueError("target token ratios must be nonnegative")
        if abs(sum(self.target_token_ratios.values()) - 1.0) > 1e-9:
            raise ValueError("target token ratios must sum to 1")
        if not 0.0 < self.train_fraction < 1.0 or not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("train and validation fractions must both be between 0 and 1")
        if abs(self.train_fraction + self.validation_fraction - 1.0) > 1e-9:
            raise ValueError("train and validation fractions must sum to 1")
        if not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not 0.0 <= self.minimum_language_confidence <= 1.0:
            raise ValueError("minimum_language_confidence must be in [0, 1]")
        if not 0.0 <= self.minimum_arabic_register_confidence <= 1.0:
            raise ValueError("minimum_arabic_register_confidence must be in [0, 1]")
        if self.uncertain_arabic_policy not in {"review", "exclude"}:
            raise ValueError("uncertain_arabic_policy must be review or exclude")
        if self.oversize_policy not in {"exclude", "error"}:
            raise ValueError("oversize_policy must be exclude or error")

    @classmethod
    def from_json(cls, path: str | Path) -> "DataPipelineConfig":
        with Path(path).open("r", encoding="utf-8") as source:
            values: dict[str, Any] = json.load(source)
        values["languages"] = tuple(values["languages"])
        return cls(
            languages=values["languages"],
            target_token_ratios=values["target_token_ratios"],
            train_fraction=values["train_fraction"],
            validation_fraction=values["validation_fraction"],
            seed=values["seed"],
            minimum_language_confidence=values["minimum_language_confidence"],
            minimum_arabic_register_confidence=values["minimum_arabic_register_confidence"],
            uncertain_arabic_policy=values["uncertain_arabic_policy"],
            oversize_policy=values["oversize_policy"],
        )

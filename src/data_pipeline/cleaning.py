"""Conservative text cleaning that preserves source text and Arabic marks."""

import unicodedata
from collections.abc import Callable
from typing import Any, Mapping

from .language import classify_arabic_register, detect_language, detect_mixed_languages
from .records import validate_record


def clean_text(text: str) -> str:
    """Remove unsafe control characters and trim lines without spelling folds."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_chars: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if char == "\n":
            cleaned_chars.append(char)
        elif category == "Cc":
            if char == "\t":
                cleaned_chars.append(" ")
        else:
            cleaned_chars.append(char)
    lines = [line.strip() for line in "".join(cleaned_chars).split("\n")]
    return "\n".join(line for line in lines if line)


def prepare_record(
    record: Mapping[str, Any],
    source_registry: Mapping[str, Mapping[str, Any]],
    license_registry: Mapping[str, Mapping[str, Any]],
    minimum_language_confidence: float = 0.65,
    minimum_arabic_register_confidence: float = 0.8,
    arabic_register_classifier: Callable[[str], tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """Validate provenance and add cleaned text plus cautious language labels."""
    if not 0.0 <= minimum_language_confidence <= 1.0:
        raise ValueError("minimum_language_confidence must be in [0, 1]")
    if not 0.0 <= minimum_arabic_register_confidence <= 1.0:
        raise ValueError("minimum_arabic_register_confidence must be in [0, 1]")
    validate_record(record, source_registry, license_registry)
    original_text = record["text"]
    cleaned_text = clean_text(original_text)
    if not cleaned_text:
        raise ValueError("record text is empty after cleaning")
    language, confidence = detect_language(cleaned_text)
    mixed_languages = detect_mixed_languages(cleaned_text)
    result = dict(record)
    result.pop("text")
    result["original_text"] = original_text
    result["cleaned_text"] = cleaned_text
    result["detected_language"] = language
    result["language_confidence"] = confidence
    result["language_review_required"] = language == "und" or confidence < minimum_language_confidence
    result["mixed_languages"] = list(mixed_languages)
    result["mixed_language_review_required"] = len(mixed_languages) > 1
    if language == "ar":
        status, register_confidence = classify_arabic_register(cleaned_text, arabic_register_classifier)
        result["arabic_register_status"] = status
        result["arabic_register_confidence"] = register_confidence
        result["arabic_register_eligible"] = (
            status == "fusha" and register_confidence >= minimum_arabic_register_confidence
        )
    else:
        result["arabic_register_status"] = "not_applicable"
        result["arabic_register_confidence"] = 0.0
        result["arabic_register_eligible"] = True
    return result

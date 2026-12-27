"""Source registry and record provenance validation."""

import json
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse


SOURCE_REQUIRED_FIELDS = (
    "source_id",
    "source_name",
    "source_url",
    "dataset_version",
    "language",
    "license_id",
    "license_url",
    "attribution_requirements",
    "retrieval_date",
)
RECORD_REQUIRED_FIELDS = (
    "text",
    "source_id",
    "source_record_id",
    "license_id",
    "license_url",
    "attribution_requirements",
)
SUPPORTED_LANGUAGES = {"ar", "en", "fr"}
LICENSE_REQUIRED_FIELDS = ("license_id", "license_url", "approval_status", "review_reference", "reviewed_by", "review_date")


def _nonempty(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return bool(value) and all(isinstance(item, str) and item.strip() for item in value)
    return False


def validate_license(license_id: str, license_url: str, license_registry: Mapping[str, Mapping[str, Any]]) -> None:
    entry = license_registry.get(license_id)
    if entry is None:
        raise ValueError(f"unknown license_id: {license_id}")
    missing = [field for field in LICENSE_REQUIRED_FIELDS if field not in entry or not isinstance(entry[field], str) or not entry[field].strip()]
    if missing:
        raise ValueError("license registry entry missing fields: " + ", ".join(missing))
    if entry["approval_status"] != "approved":
        raise ValueError(f"license_id is not approved in the registry: {license_id}")
    if entry["license_id"] != license_id or entry["license_url"] != license_url:
        raise ValueError(f"license metadata does not match approved registry entry: {license_id}")
    if entry["review_date"]:
        try:
            from datetime import date

            date.fromisoformat(entry["review_date"])
        except ValueError as exc:
            raise ValueError(f"license review_date is invalid for {license_id}") from exc
    parsed = urlparse(entry["license_url"])
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"license registry URL is not an absolute HTTP(S) URL: {license_id}")


def load_license_registry(path: str | Path) -> dict[str, dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as source_file:
        payload = json.load(source_file)
    if not isinstance(payload, dict) or not isinstance(payload.get("licenses"), list):
        raise ValueError("license registry must contain a 'licenses' array")
    registry: dict[str, dict[str, Any]] = {}
    for entry in payload["licenses"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("license_id"), str):
            raise ValueError("each license registry entry must have a string license_id")
        license_id = entry["license_id"]
        if not license_id.strip() or license_id in registry:
            raise ValueError(f"empty or duplicate license_id: {license_id!r}")
        registry[license_id] = entry
    return registry


def validate_source(
    source: Mapping[str, Any],
    license_registry: Mapping[str, Mapping[str, Any]],
) -> None:
    missing = [
        field
        for field in SOURCE_REQUIRED_FIELDS
        if field not in source
        or not (
            _nonempty(source[field])
            if field == "attribution_requirements"
            else isinstance(source[field], str) and bool(source[field].strip())
        )
    ]
    if missing:
        raise ValueError("source metadata missing or empty fields: " + ", ".join(missing))
    if source["language"] not in SUPPORTED_LANGUAGES:
        raise ValueError("source language must be one of ar, en, fr")
    if source.get("license_scope", "source") not in {"source", "record"}:
        raise ValueError("license_scope must be 'source' or 'record'")
    for field in ("source_url", "license_url"):
        parsed = urlparse(source[field])
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"source field {field} must be an absolute HTTP(S) URL")
    if source.get("license_scope", "source") == "source":
        validate_license(source["license_id"], source["license_url"], license_registry)
    retrieval_date = source["retrieval_date"]
    if not isinstance(retrieval_date, str) or len(retrieval_date) != 10:
        raise ValueError("retrieval_date must use YYYY-MM-DD")
    try:
        from datetime import date

        date.fromisoformat(retrieval_date)
    except ValueError as exc:
        raise ValueError("retrieval_date must be a valid YYYY-MM-DD date") from exc


def load_source_registry(
    path: str | Path,
    license_registry: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as source_file:
        payload = json.load(source_file)
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise ValueError("source registry must contain a 'sources' array")
    registry: dict[str, dict[str, Any]] = {}
    for source in payload["sources"]:
        if not isinstance(source, dict):
            raise ValueError("each source registry entry must be an object")
        validate_source(source, license_registry)
        source_id = source["source_id"]
        if source_id in registry:
            raise ValueError(f"duplicate source_id in registry: {source_id}")
        registry[source_id] = source
    return registry


def validate_record(
    record: Mapping[str, Any],
    source_registry: Mapping[str, Mapping[str, Any]],
    license_registry: Mapping[str, Mapping[str, Any]],
) -> None:
    missing = [field for field in RECORD_REQUIRED_FIELDS if field != "text" and field not in record]
    if "text" not in record and "original_text" not in record:
        missing.append("text")
    if missing:
        raise ValueError("record missing required fields: " + ", ".join(missing))
    text = record.get("text", record.get("original_text"))
    if not isinstance(text, str) or not text.strip():
        raise ValueError("record text must be a nonempty string")
    try:
        text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError("record text must contain valid Unicode scalar values") from exc
    if record.get("language") is not None and (
        not isinstance(record["language"], str) or record["language"] not in SUPPORTED_LANGUAGES
    ):
        raise ValueError("record language must be one of ar, en, fr")
    for field in ("source_id", "source_record_id", "license_id", "license_url"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError(f"record field {field} must not be empty")
    if not _nonempty(record["attribution_requirements"]):
        raise ValueError("record field attribution_requirements must not be empty")
    source_id = record["source_id"]
    if source_id not in source_registry:
        raise ValueError(f"record refers to unregistered source_id: {source_id}")
    source = source_registry[source_id]
    validate_license(record["license_id"], record["license_url"], license_registry)
    if source.get("license_scope", "source") == "source":
        if record["license_id"] != source["license_id"] or record["license_url"] != source["license_url"]:
            raise ValueError(f"record license metadata does not match registered source {source_id}")
        if record["attribution_requirements"] != source["attribution_requirements"]:
            raise ValueError(f"record attribution_requirements do not match registered source {source_id}")

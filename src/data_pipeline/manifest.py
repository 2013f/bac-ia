"""Reproducible dataset manifest creation and artifact verification."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from .io import sha256_file
from .records import validate_record, validate_source
from .tokens import token_distribution


REQUIRED_CONFIG_SETTINGS = (
    "seed",
    "train_fraction",
    "validation_fraction",
    "target_token_ratios",
    "minimum_language_confidence",
    "minimum_arabic_register_confidence",
    "oversize_policy",
)


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def create_manifest(
    manifest_path: str | Path,
    *,
    input_files: list[str | Path],
    output_files: Mapping[str, str | Path],
    splits: Mapping[str, list[dict[str, Any]]],
    source_registry: Mapping[str, Mapping[str, Any]],
    license_registry: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    token_count: Callable[[str], int],
    token_counter_id: str,
    effective_settings: Mapping[str, Any],
    pipeline_version: str = "bac-ia-data-pipeline-v1",
) -> dict[str, Any]:
    if not isinstance(token_counter_id, str) or not token_counter_id.strip():
        raise ValueError("token_counter_id must identify the counter implementation/version")
    counter_object_id = getattr(token_count, "token_counter_id", None)
    if counter_object_id != token_counter_id:
        raise ValueError("token_counter_id does not match the supplied TokenCounter object")
    if not isinstance(pipeline_version, str) or not pipeline_version.strip():
        raise ValueError("pipeline_version must be nonempty")
    missing_config = [key for key in REQUIRED_CONFIG_SETTINGS if key not in config or config[key] is None]
    if missing_config:
        raise ValueError("config missing required settings: " + ", ".join(missing_config))
    required_effective = (*REQUIRED_CONFIG_SETTINGS, "token_counter_id")
    missing_effective = [
        key for key in required_effective if key not in effective_settings or effective_settings[key] is None
    ]
    if missing_effective:
        raise ValueError("effective_settings missing required settings: " + ", ".join(missing_effective))
    mismatches = [
        key
        for key, actual in effective_settings.items()
        if key != "token_counter_id" and (key not in config or actual != config[key])
    ]
    if mismatches:
        raise ValueError("effective settings differ from config: " + ", ".join(mismatches))
    if effective_settings["token_counter_id"] != token_counter_id:
        raise ValueError("effective token_counter_id does not match manifest token_counter_id")
    manifest_file = Path(manifest_path)
    manifest_parent = manifest_file.resolve().parent
    source_ids = sorted(
        {
            provenance.get("source_id", record.get("source_id"))
            for split_records in splits.values()
            for record in split_records
            for provenance in record.get("provenance_records", [record])
            if provenance.get("source_id", record.get("source_id"))
        }
    )
    missing_sources = [source_id for source_id in source_ids if source_id not in source_registry]
    if missing_sources:
        raise ValueError("manifest references unregistered source(s): " + ", ".join(missing_sources))
    for source_id in source_ids:
        validate_source(source_registry[source_id], license_registry)
    license_ids: set[str] = set()
    for split_records in splits.values():
        for record in split_records:
            provenance_records = record.get("provenance_records", [record])
            if not isinstance(provenance_records, list) or not provenance_records:
                raise ValueError("each manifest record must retain nonempty provenance_records")
            for provenance in provenance_records:
                validate_record(provenance, source_registry, license_registry)
                license_ids.add(provenance["license_id"])

    def artifact_record(path: str | Path) -> dict[str, str]:
        resolved = Path(path).resolve()
        return {
            "path": Path(os.path.relpath(resolved, manifest_parent)).as_posix(),
            "sha256": sha256_file(resolved),
        }

    payload = {
        "manifest_schema_version": 1,
        "pipeline_config": dict(config),
        "pipeline_config_sha256": _canonical_hash(dict(config)),
        "effective_settings": dict(effective_settings),
        "effective_settings_sha256": _canonical_hash(dict(effective_settings)),
        "python_version": __import__("platform").python_version(),
        "pipeline_version": pipeline_version,
        "token_counter_id": token_counter_id,
        "sources": [dict(source_registry[source_id]) for source_id in source_ids],
        "licenses": [dict(license_registry[license_id]) for license_id in sorted(license_ids)],
        "inputs": [artifact_record(path) for path in input_files],
        "outputs": {
            name: artifact_record(path)
            for name, path in sorted(output_files.items())
        },
        "splits": {
            split_name: {
                "records": len(records),
                "token_distribution": token_distribution(
                    records,
                    token_count,
                    target_ratios=effective_settings.get("target_token_ratios"),
                ),
            }
            for split_name, records in sorted(splits.items())
        },
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with manifest_file.open("w", encoding="utf-8", newline="") as destination:
        destination.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return payload


def verify_manifest(manifest_path: str | Path) -> list[str]:
    """Return descriptions of missing or hash-mismatched manifest artifacts."""
    manifest_file = Path(manifest_path)
    manifest_parent = manifest_file.resolve().parent
    with manifest_file.open("r", encoding="utf-8") as source:
        manifest = json.load(source)
    errors: list[str] = []
    artifacts = list(manifest.get("inputs", [])) + list(manifest.get("outputs", {}).values())
    for artifact in artifacts:
        path = (manifest_parent / artifact["path"]).resolve()
        if not path.is_file():
            errors.append(f"missing artifact: {path}")
        elif sha256_file(path) != artifact.get("sha256"):
            errors.append(f"SHA-256 mismatch: {path}")
    if _canonical_hash(manifest.get("pipeline_config")) != manifest.get("pipeline_config_sha256"):
        errors.append("pipeline config SHA-256 mismatch")
    if _canonical_hash(manifest.get("effective_settings")) != manifest.get("effective_settings_sha256"):
        errors.append("effective settings SHA-256 mismatch")
    return errors

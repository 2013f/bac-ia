"""Exact deduplication with a pluggable near-duplicate grouping interface."""

import hashlib
import unicodedata
from copy import deepcopy
from collections.abc import Callable, Iterable
from typing import Any


def _dedup_key(text: str) -> str:
    # NFC and whitespace folding are used only for matching; stored text is untouched.
    return " ".join(unicodedata.normalize("NFC", text).split())


def _record_group_ids(record: dict[str, Any]) -> set[str]:
    raw_ids = record.get("split_group_ids", [])
    if not isinstance(raw_ids, (list, tuple, set)) or any(not isinstance(value, str) or not value for value in raw_ids):
        raise ValueError("split_group_ids must contain nonempty strings")
    group_ids = set(raw_ids)
    single = record.get("parallel_group_id")
    if single is not None:
        if not isinstance(single, str) or not single:
            raise ValueError("parallel_group_id must be a nonempty string")
        group_ids.add(single)
    multiple = record.get("parallel_group_ids", [])
    if not isinstance(multiple, (list, tuple, set)) or any(not isinstance(value, str) or not value for value in multiple):
        raise ValueError("parallel_group_ids must contain nonempty strings")
    group_ids.update(multiple)
    return group_ids


def deduplicate_exact(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        text = record.get("cleaned_text", record.get("text", ""))
        if not isinstance(text, str) or not text.strip():
            raise ValueError("deduplication requires nonempty text")
        key = _dedup_key(text)
        group_id = hashlib.sha256(key.encode("utf-8")).hexdigest()
        language = record.get("detected_language", record.get("language", "und"))
        unique_key = (language, key)
        split_ids = _record_group_ids(record) | {group_id}
        if unique_key not in unique:
            kept = dict(record)
            kept["duplicate_group_id"] = group_id
            kept["split_group_ids"] = sorted(split_ids)
            kept["duplicate_count"] = 1
            kept["provenance_records"] = [deepcopy(record)]
            unique[unique_key] = kept
            continue

        kept = unique[unique_key]
        kept["duplicate_count"] += 1
        kept["provenance_records"].append(deepcopy(record))
        kept["split_group_ids"] = sorted(set(kept["split_group_ids"]) | split_ids)
    return list(unique.values())


def apply_near_duplicate_groups(
    records: list[dict[str, Any]],
    grouper: Callable[[list[dict[str, Any]]], Iterable[str]] | None = None,
) -> list[dict[str, Any]]:
    """Extension point for future near-duplicate grouping; no algorithm by default."""
    if grouper is None:
        return [dict(record) for record in records]
    group_ids = list(grouper(records))
    if len(group_ids) != len(records) or any(not isinstance(group_id, str) or not group_id for group_id in group_ids):
        raise ValueError("near-duplicate grouper must return one nonempty string ID per record")
    output = []
    for record, group_id in zip(records, group_ids):
        updated = dict(record)
        updated["split_group_ids"] = sorted(set(updated.get("split_group_ids", [])) | {group_id})
        output.append(updated)
    return output

"""Deterministic group-level train/validation splitting."""

import random
from collections import defaultdict
from typing import Any


def _group_ids(record: dict[str, Any]) -> set[str]:
    raw_ids = record.get("split_group_ids", [])
    if not isinstance(raw_ids, (list, tuple, set)) or any(not isinstance(value, str) or not value for value in raw_ids):
        raise ValueError("split_group_ids must contain nonempty strings")
    ids = set(raw_ids)
    for field in ("duplicate_group_id", "parallel_group_id"):
        value = record.get(field)
        if value is not None:
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field} must be a nonempty string")
            ids.add(value)
    raw_parallel_ids = record.get("parallel_group_ids", [])
    if not isinstance(raw_parallel_ids, (list, tuple, set)) or any(
        not isinstance(value, str) or not value for value in raw_parallel_ids
    ):
        raise ValueError("parallel_group_ids must contain nonempty strings")
    ids.update(raw_parallel_ids)
    if not ids:
        raise ValueError("each record must have a duplicate or split group ID before splitting")
    return ids


def split_records(
    records: list[dict[str, Any]],
    seed: int = 2026,
    train_fraction: float = 0.95,
) -> dict[str, list[dict[str, Any]]]:
    """Split connected duplicate/parallel groups deterministically."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if len(records) < 2:
        raise ValueError("at least two records are required for a nonempty split")

    parent: dict[str, str] = {}

    def find(group_id: str) -> str:
        parent.setdefault(group_id, group_id)
        while parent[group_id] != group_id:
            parent[group_id] = parent[parent[group_id]]
            group_id = parent[group_id]
        return group_id

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    record_groups = [_group_ids(record) for record in records]
    for group_ids in record_groups:
        ordered = sorted(group_ids)
        for group_id in ordered:
            find(group_id)
        for group_id in ordered[1:]:
            union(ordered[0], group_id)

    components: dict[str, list[int]] = defaultdict(list)
    for index, group_ids in enumerate(record_groups):
        components[find(sorted(group_ids)[0])].append(index)
    component_ids = sorted(components)
    if len(component_ids) < 2:
        raise ValueError("all records belong to one duplicate/parallel group; cannot make both splits")
    rng = random.Random(seed)
    rng.shuffle(component_ids)
    validation_count = max(1, round(len(component_ids) * (1.0 - train_fraction)))
    validation_count = min(validation_count, len(component_ids) - 1)
    validation_components = set(component_ids[:validation_count])

    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for component_id, indices in components.items():
        destination = validation if component_id in validation_components else train
        destination.extend(records[index] for index in indices)
    return {"train": train, "validation": validation}

"""Quality checks for synthetic BAC IA data-pipeline records."""

import pytest

from src.data_pipeline.cleaning import clean_text
from src.data_pipeline.deduplication import apply_near_duplicate_groups
from src.data_pipeline.splitting import split_records


def test_near_duplicate_extension_can_join_records_into_one_split_group():
    records = [
        {"id": "near-a", "split_group_ids": ["exact-a"]},
        {"id": "near-b", "split_group_ids": ["exact-b"]},
        {"id": "other", "split_group_ids": ["exact-c"]},
    ]
    grouped = apply_near_duplicate_groups(records, lambda _: ["near-1", "near-1", "near-2"])
    split = split_records(grouped, seed=7, train_fraction=0.5)
    placement = {row["id"]: name for name, rows in split.items() for row in rows}
    assert placement["near-a"] == placement["near-b"]


def test_cleaning_removes_nul_without_changing_arabic_marks():
    assert clean_text("مُحَمَّد\x00") == "مُحَمَّد"


def test_near_duplicate_grouper_must_return_one_id_per_row():
    with pytest.raises(ValueError, match="one nonempty string ID"):
        apply_near_duplicate_groups([{"id": 1}], lambda _: [])


def test_split_rejects_a_single_component_to_avoid_empty_validation():
    with pytest.raises(ValueError, match="one duplicate/parallel group"):
        split_records([{"split_group_ids": ["only"]}, {"split_group_ids": ["only"]}])


def test_split_requires_linkage_ids_instead_of_guessing_translation_links():
    with pytest.raises(ValueError, match="must have a duplicate or split group ID"):
        split_records([{"id": "translation-a"}, {"id": "translation-b"}])


def test_multiple_parallel_and_split_group_ids_form_transitive_component():
    rows = [
        {"id": "a", "parallel_group_ids": ["pair-1", "pair-2"]},
        {"id": "b", "split_group_ids": ["pair-1"]},
        {"id": "c", "parallel_group_id": "pair-2"},
        {"id": "independent", "split_group_ids": ["other"]},
    ]
    splits = split_records(rows, seed=17, train_fraction=0.5)
    placement = {row["id"]: name for name, records in splits.items() for row in records}
    assert placement["a"] == placement["b"] == placement["c"]
    assert placement["a"] != placement["independent"]

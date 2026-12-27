import hashlib
import pytest

from src.data_pipeline.cleaning import clean_text, prepare_record
from src.data_pipeline.config import DataPipelineConfig
from src.data_pipeline.deduplication import deduplicate_exact
from src.data_pipeline.io import read_jsonl, sha256_file, write_jsonl
from src.data_pipeline.language import classify_arabic_register, detect_language, detect_mixed_languages
from src.data_pipeline.manifest import create_manifest, verify_manifest
from src.data_pipeline.pipeline import prepare_and_split
from src.data_pipeline.records import load_license_registry, validate_record, validate_source
from src.data_pipeline.splitting import split_records
from src.data_pipeline.tokens import TokenCounter, balance_by_token_ratio, token_distribution


def source_entry(**overrides):
    source = {
        "source_id": "synthetic-test",
        "source_name": "Synthetic test fixture",
        "source_url": "https://example.invalid/synthetic",
        "dataset_version": "fixture-v1",
        "language": "ar",
        "license_id": "SYNTHETIC-TEST-ONLY",
        "license_url": "https://example.invalid/synthetic-license",
        "attribution_requirements": "TEST-ONLY synthetic fixture; no third-party content.",
        "retrieval_date": "2026-01-01",
    }
    source.update(overrides)
    return source


def license_entry(**overrides):
    entry = {
        "license_id": "SYNTHETIC-TEST-ONLY",
        "license_url": "https://example.invalid/synthetic-license",
        "approval_status": "approved",
        "review_reference": "TEST-ONLY: synthetic fixture contains no third-party text",
        "reviewed_by": "test-suite",
        "review_date": "2026-01-01",
    }
    entry.update(overrides)
    return entry


def license_registry(*entries):
    return {entry["license_id"]: entry for entry in (entries or (license_entry(),))}


def record(text="السَّلَامُ عَلَيْكُمْ", **overrides):
    row = {
        "text": text,
        "source_id": "synthetic-test",
        "source_record_id": "row-1",
        "license_id": "SYNTHETIC-TEST-ONLY",
        "license_url": "https://example.invalid/synthetic-license",
        "attribution_requirements": "TEST-ONLY synthetic fixture; no third-party content.",
    }
    row.update(overrides)
    return row


def test_jsonl_reads_and_writes_utf8_multilingual(tmp_path):
    path = tmp_path / "synthetic.jsonl"
    rows = [{"text": "العَرَبِيَّة"}, {"text": "English"}, {"text": "Français"}]
    write_jsonl(path, rows)
    assert list(read_jsonl(path)) == rows


def test_cleaning_preserves_diacritics_and_letter_variants():
    text = "  السَّلَامُ ى ي ة ه\x00 "
    cleaned = clean_text(text)
    assert cleaned == "السَّلَامُ ى ي ة ه"
    assert "السَّلَامُ" in cleaned
    assert "ى ي ة ه" in cleaned


def test_source_and_record_require_complete_license_metadata():
    source = source_entry()
    licenses = license_registry()
    validate_source(source, licenses)
    with pytest.raises(ValueError, match="license_id"):
        validate_source(source_entry(license_id=""), licenses)
    with pytest.raises(ValueError, match="license_id"):
        validate_record(record(license_id=""), {"synthetic-test": source}, licenses)
    with pytest.raises(ValueError, match=r"absolute HTTP\(S\) URL"):
        validate_source(source_entry(license_url="license-without-url"), licenses)


def test_record_scoped_licenses_can_differ_without_assuming_one_source_license():
    source = source_entry(license_scope="record")
    record_license = license_entry(
        license_id="SYNTHETIC-RECORD-ONLY",
        license_url="https://example.invalid/record-license",
    )
    row = record(
        license_id="SYNTHETIC-RECORD-ONLY",
        license_url="https://example.invalid/record-license",
        attribution_requirements="TEST-ONLY author X",
    )
    validate_record(row, {"synthetic-test": source}, license_registry(record_license))


def test_unknown_or_unreviewed_license_is_rejected():
    source = source_entry(license_scope="record")
    row = record(
        license_id="UNKNOWN-ID",
        license_url="https://example.invalid/unknown",
    )
    with pytest.raises(ValueError, match="unknown license_id"):
        validate_record(row, {"synthetic-test": source}, license_registry())
    unreviewed = license_entry(approval_status="pending")
    with pytest.raises(ValueError, match="not approved"):
        validate_record(row | {"license_id": unreviewed["license_id"], "license_url": unreviewed["license_url"]},
                        {"synthetic-test": source}, license_registry(unreviewed))


def test_checked_in_license_registry_is_empty_and_does_not_approve_real_licenses():
    assert load_license_registry("data/sources/license_registry.json") == {}


def test_record_rejects_empty_text_and_missing_metadata():
    registry = {"synthetic-test": source_entry()}
    licenses = license_registry()
    with pytest.raises(ValueError, match="nonempty"):
        validate_record(record(text=" \n "), registry, licenses)
    incomplete = record()
    incomplete.pop("source_record_id")
    with pytest.raises(ValueError, match="source_record_id"):
        validate_record(incomplete, registry, licenses)


def test_language_hints_return_confidence_and_arabic_register_is_uncertain():
    assert detect_language("السَّلَامُ عَلَيْكُمْ")[0] == "ar"
    assert detect_language("Hello, thanks for this")[0] == "en"
    assert detect_language("Bonjour, merci beaucoup")[0] == "fr"
    assert detect_language("A café")[0] == "und"
    assert detect_mixed_languages("Hello, bonjour, ça va?") == ("en", "fr")
    assert classify_arabic_register("السَّلَامُ") == ("uncertain", 0.0)
    assert classify_arabic_register("test", lambda _: ("fusha", 0.8)) == ("fusha", 0.8)


def test_mixed_language_heuristics_cover_requested_cases_conservatively():
    assert detect_mixed_languages("السلام عليكم world") == ("ar", "en")
    assert detect_mixed_languages("The chien") == ("en", "fr")
    assert detect_mixed_languages("hi bonjour") == ("en", "fr")
    assert detect_mixed_languages("Hello, bonjour, ça va?") == ("en", "fr")
    assert detect_mixed_languages("مرحبا بالعالم") == ("ar",)
    assert detect_mixed_languages("Hello world") == ("en",)
    assert detect_mixed_languages("Bonjour tout le monde") == ("fr",)


def test_single_cue_short_text_has_low_confidence_and_is_reviewed():
    assert detect_language("the") == ("en", 0.5)
    assert detect_language("bonjour") == ("fr", 0.5)
    source_registry = {"synthetic-test": source_entry()}
    rows = [
        record("the", source_record_id="ambiguous-short"),
        record("Hello world", source_record_id="clear-en-one"),
        record("Thanks, you are welcome", source_record_id="clear-en-two"),
    ]
    result = prepare_and_split(rows, source_registry, license_registry(), train_fraction=0.5)
    assert [row["source_record_id"] for row in result["review"]] == ["ambiguous-short"]
    assert all(row["source_record_id"] != "ambiguous-short" for row in result["train"] + result["validation"])


def test_mixed_language_cases_are_routed_to_review_not_splits():
    source_registry = {"synthetic-test": source_entry()}
    rows = [
        record("السلام عليكم world", source_record_id="ar-en"),
        record("The chien", source_record_id="en-fr-a"),
        record("hi bonjour", source_record_id="en-fr-b"),
        record("Hello, bonjour, ça va?", source_record_id="en-fr-c"),
        record("مرحبا بالعالم", source_record_id="clear-ar-a"),
        record("السَّلَامُ عَلَيْكُمْ", source_record_id="clear-ar-b"),
        record("Hello world", source_record_id="clear-en-a"),
        record("Thanks, you are welcome", source_record_id="clear-en-b"),
        record("Bonjour tout le monde", source_record_id="clear-fr-a"),
        record("Merci beaucoup, bonjour", source_record_id="clear-fr-b"),
    ]
    result = prepare_and_split(
        rows,
        source_registry,
        license_registry(),
        train_fraction=0.5,
        arabic_register_classifier=lambda _: ("fusha", 0.99),
    )
    reviewed = {row["source_record_id"] for row in result["review"]}
    split_ids = {row["source_record_id"] for row in result["train"] + result["validation"]}
    assert reviewed == {"ar-en", "en-fr-a", "en-fr-b", "en-fr-c"}
    assert not reviewed & split_ids


def test_prepare_record_keeps_original_separate_from_clean_text():
    source_registry = {"synthetic-test": source_entry()}
    prepared = prepare_record(record("  السَّلَامُ  عَلَيْكُمْ  "), source_registry, license_registry())
    assert prepared["original_text"] == "  السَّلَامُ  عَلَيْكُمْ  "
    assert prepared["cleaned_text"] == "السَّلَامُ  عَلَيْكُمْ"
    assert prepared["arabic_register_status"] == "uncertain"


def test_exact_deduplication_preserves_provenance():
    first = record("same text", source_record_id="one", author_name="Synthetic Author One", attribution_url="https://example.invalid/author/one")
    second = record("same   text", source_record_id="two", author_name="Synthetic Author Two", attribution_url="https://example.invalid/author/two")
    unique = deduplicate_exact([first, second])
    assert len(unique) == 1
    assert unique[0]["duplicate_count"] == 2
    provenance = unique[0]["provenance_records"]
    assert {row["source_record_id"] for row in provenance} == {"one", "two"}
    assert {row["author_name"] for row in provenance} == {"Synthetic Author One", "Synthetic Author Two"}
    assert all("attribution_url" in row for row in provenance)
    assert provenance[0]["text"] == "same text"
    assert provenance[1]["text"] == "same   text"


def test_exact_same_text_in_different_languages_keeps_language_rows_grouped():
    rows = [
        {**record("Paris"), "detected_language": "en", "source_record_id": "english"},
        {**record("Paris"), "detected_language": "fr", "source_record_id": "french"},
    ]
    unique = deduplicate_exact(rows)
    assert len(unique) == 2
    assert unique[0]["duplicate_group_id"] == unique[1]["duplicate_group_id"]


def test_split_keeps_duplicate_groups_together_and_is_seed_deterministic():
    rows = [
        {"id": "a", "split_group_ids": ["dupe-a"]},
        {"id": "b", "split_group_ids": ["dupe-a"]},
        *[{"id": f"row-{i}", "split_group_ids": [f"group-{i}"]} for i in range(2, 22)],
    ]
    first = split_records(rows, seed=84, train_fraction=0.95)
    second = split_records(rows, seed=84, train_fraction=0.95)
    assert first == second
    placement = {row["id"]: name for name, split in first.items() for row in split}
    assert placement["a"] == placement["b"]
    assert set(placement.values()) == {"train", "validation"}


def test_sha256_matches_standard_digest(tmp_path):
    path = tmp_path / "payload.bin"
    path.write_bytes(b"BAC IA synthetic bytes")
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_token_distribution_counts_tokens_by_language():
    rows = [
        {"detected_language": "ar", "cleaned_text": "مرحبا هنا"},
        {"detected_language": "en", "cleaned_text": "hello"},
        {"detected_language": "fr", "cleaned_text": "bonjour merci"},
    ]
    distribution = token_distribution(rows, lambda text: len(text.split()))
    assert distribution["total_tokens"] == 5
    assert distribution["languages"]["ar"]["tokens"] == 2
    assert distribution["languages"]["fr"]["ratio"] == 0.4


def test_token_balancing_is_deterministic_and_approaches_target_ratios():
    rows = [
        *[{"detected_language": "ar", "cleaned_text": "word"} for _ in range(40)],
        *[{"detected_language": "en", "cleaned_text": "word"} for _ in range(30)],
        *[{"detected_language": "fr", "cleaned_text": "word"} for _ in range(30)],
    ]
    ratios = {"ar": 0.4, "en": 0.3, "fr": 0.3}
    first = balance_by_token_ratio(rows, lambda text: len(text.split()), ratios, seed=23)
    second = balance_by_token_ratio(rows, lambda text: len(text.split()), ratios, seed=23)
    assert first == second
    assert first["status"] == "balanced"
    observed = first["token_distribution"]
    assert observed["languages"]["ar"]["ratio"] == pytest.approx(0.4)
    assert observed["languages"]["en"]["ratio"] == pytest.approx(0.3)
    assert observed["languages"]["fr"]["ratio"] == pytest.approx(0.3)


def test_token_balance_excludes_oversized_records_without_silent_overrun():
    rows = [
        {"language": "ar", "text": "x" * 1000},
        *[{"language": "ar", "text": "x" * 10} for _ in range(20)],
        *[{"language": "en", "text": "x" * 10} for _ in range(20)],
        *[{"language": "fr", "text": "x" * 10} for _ in range(20)],
    ]
    result = balance_by_token_ratio(rows, len, {"ar": 0.4, "en": 0.3, "fr": 0.3}, seed=3)
    assert result["oversized_record_counts"]["ar"] == 1
    assert all(record["text"] != "x" * 1000 for record in result["records"])
    assert result["status"] == "approximate_with_oversized_records_excluded"
    assert result["token_distribution"]["absolute_deviation_sum"] >= 0


def test_token_balance_reports_missing_language_data():
    result = balance_by_token_ratio(
        [{"language": "ar", "text": "x"}, {"language": "en", "text": "y"}],
        len,
        {"ar": 0.4, "en": 0.3, "fr": 0.3},
    )
    assert result["status"] == "missing_language_data"
    assert result["missing_languages"] == ["fr"]


def test_token_balance_can_fail_explicitly_on_oversized_record():
    rows = [
        {"language": "ar", "text": "x" * 1000},
        {"language": "en", "text": "x"},
        {"language": "fr", "text": "x"},
    ]
    with pytest.raises(ValueError, match="exceed the token budget"):
        balance_by_token_ratio(rows, len, {"ar": 0.4, "en": 0.3, "fr": 0.3}, oversize_policy="error")


def test_manifest_records_hashes_and_verifies_files(tmp_path, monkeypatch):
    source = source_entry()
    licenses = license_registry()
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "train.jsonl"
    write_jsonl(input_path, [record()])
    processed = {
        **record(),
        "detected_language": "ar",
        "cleaned_text": "مرحبا",
    }
    write_jsonl(output_path, [processed])
    manifest_path = tmp_path / "manifests" / "dataset.json"
    counter = TokenCounter("synthetic-whitespace-counter-v1", lambda text: len(text.split()))
    manifest = create_manifest(
        manifest_path,
        input_files=[input_path],
        output_files={"train": output_path},
        splits={"train": [processed]},
        source_registry={"synthetic-test": source},
        license_registry=licenses,
        config={
            "seed": 2026,
            "train_fraction": 0.95,
            "validation_fraction": 0.05,
            "target_token_ratios": {"ar": 0.4, "en": 0.3, "fr": 0.3},
            "minimum_language_confidence": 0.65,
            "minimum_arabic_register_confidence": 0.8,
            "oversize_policy": "exclude",
        },
        token_count=counter,
        token_counter_id="synthetic-whitespace-counter-v1",
        effective_settings={
            "seed": 2026,
            "train_fraction": 0.95,
            "validation_fraction": 0.05,
            "target_token_ratios": {"ar": 0.4, "en": 0.3, "fr": 0.3},
            "minimum_language_confidence": 0.65,
            "minimum_arabic_register_confidence": 0.8,
            "oversize_policy": "exclude",
            "token_counter_id": "synthetic-whitespace-counter-v1",
        },
    )
    assert manifest["inputs"][0]["sha256"] == sha256_file(input_path)
    assert manifest["sources"][0]["source_id"] == "synthetic-test"
    assert manifest["python_version"]
    assert manifest["pipeline_version"] == "bac-ia-data-pipeline-v1"
    assert manifest["token_counter_id"] == "synthetic-whitespace-counter-v1"
    monkeypatch.chdir(tmp_path.parent)
    assert verify_manifest(manifest_path) == []
    output_path.write_text("changed", encoding="utf-8")
    assert any("SHA-256 mismatch" in error for error in verify_manifest(manifest_path))


def test_pipeline_keeps_uncertain_arabic_explicit():
    source_registry = {"synthetic-test": source_entry()}
    licenses = license_registry()
    rows = [record("السَّلَامُ عَلَيْكُمْ", source_record_id="one"), record("مرحبا بكم", source_record_id="two")]
    result = prepare_and_split(rows, source_registry, licenses, seed=4, train_fraction=0.5)
    assert result["train"] == []
    assert result["validation"] == []
    assert len(result["review"]) == 2
    assert all(row["arabic_register_status"] == "uncertain" for row in result["review"])


def test_pipeline_only_splits_arabic_records_classified_as_fusha():
    registry = {"synthetic-test": source_entry()}
    licenses = license_registry()
    rows = [
        record("السَّلَامُ عَلَيْكُمْ", source_record_id="one"),
        record("مَرْحَبًا بِكُمْ", source_record_id="two"),
    ]
    result = prepare_and_split(
        rows,
        registry,
        licenses,
        train_fraction=0.5,
        arabic_register_classifier=lambda _: ("fusha", 0.95),
    )
    assert len(result["train"]) == 1
    assert len(result["validation"]) == 1
    assert result["review"] == []


def test_pipeline_routes_low_confidence_fusha_to_review():
    registry = {"synthetic-test": source_entry()}
    rows = [record("السَّلَامُ عَلَيْكُمْ", source_record_id="one"), record("مَرْحَبًا بِكُمْ", source_record_id="two")]
    result = prepare_and_split(
        rows,
        registry,
        license_registry(),
        train_fraction=0.5,
        arabic_register_classifier=lambda _: ("fusha", 0.79),
    )
    assert result["train"] == []
    assert result["validation"] == []
    assert len(result["review"]) == 2


def test_pipeline_routes_mixed_english_french_text_to_review():
    registry = {"synthetic-test": source_entry()}
    rows = [
        record("Hello, bonjour, ça va?", source_record_id="mixed"),
        record("Hello thanks this is English", source_record_id="en-1"),
        record("Thanks, you are welcome", source_record_id="en-2"),
    ]
    result = prepare_and_split(rows, registry, license_registry(), train_fraction=0.5)
    assert [row["source_record_id"] for row in result["review"]] == ["mixed"]
    assert all(row["source_record_id"] != "mixed" for row in result["train"] + result["validation"])


def test_pipeline_always_excludes_records_marked_as_dialect():
    registry = {"synthetic-test": source_entry()}
    rows = [
        record("مرحبا", source_record_id="dialect"),
        record("السَّلَامُ عَلَيْكُمْ", source_record_id="fusha-1"),
        record("مَرْحَبًا بِكُمْ", source_record_id="fusha-2"),
    ]
    result = prepare_and_split(
        rows,
        registry,
        license_registry(),
        train_fraction=0.5,
        arabic_register_classifier=lambda text: ("dialect" if text == "مرحبا" else "fusha", 0.99),
    )
    assert [row["source_record_id"] for row in result["excluded"]] == ["dialect"]


def test_manifest_rejects_effective_settings_that_differ_from_config(tmp_path):
    source = source_entry()
    output = tmp_path / "output.jsonl"
    write_jsonl(output, [])
    config = {
        "seed": 10,
        "train_fraction": 0.95,
        "validation_fraction": 0.05,
        "target_token_ratios": {"ar": 0.4, "en": 0.3, "fr": 0.3},
        "minimum_language_confidence": 0.65,
        "minimum_arabic_register_confidence": 0.8,
        "oversize_policy": "exclude",
    }
    with pytest.raises(ValueError, match="effective settings differ"):
        create_manifest(
            tmp_path / "manifest.json",
            input_files=[],
            output_files={"train": output},
            splits={"train": []},
            source_registry={"synthetic-test": source},
            license_registry=license_registry(),
            config=config,
            token_count=TokenCounter("test-counter-v1", lambda text: len(text.split())),
            token_counter_id="test-counter-v1",
            effective_settings={
                "seed": 11,
                "train_fraction": 0.95,
                "validation_fraction": 0.05,
                "target_token_ratios": {"ar": 0.4, "en": 0.3, "fr": 0.3},
                "minimum_language_confidence": 0.65,
                "minimum_arabic_register_confidence": 0.8,
                "oversize_policy": "exclude",
                "token_counter_id": "test-counter-v1",
            },
        )


def test_manifest_rejects_token_ratios_that_differ_from_config(tmp_path):
    output = tmp_path / "output.jsonl"
    write_jsonl(output, [])
    config = {
        "seed": 10,
        "train_fraction": 0.95,
        "validation_fraction": 0.05,
        "target_token_ratios": {"ar": 0.4, "en": 0.3, "fr": 0.3},
        "minimum_language_confidence": 0.65,
        "minimum_arabic_register_confidence": 0.8,
        "oversize_policy": "exclude",
    }
    with pytest.raises(ValueError, match="target_token_ratios"):
        create_manifest(
            tmp_path / "manifest.json",
            input_files=[],
            output_files={"train": output},
            splits={},
            source_registry={},
            license_registry={},
            config=config,
            token_count=TokenCounter("test-counter-v1", len),
            token_counter_id="test-counter-v1",
            effective_settings={
                **config,
                "target_token_ratios": {"ar": 0.3, "en": 0.35, "fr": 0.35},
                "token_counter_id": "test-counter-v1",
            },
        )


def test_manifest_rejects_counter_identity_mismatch(tmp_path):
    output = tmp_path / "output.jsonl"
    write_jsonl(output, [])
    with pytest.raises(ValueError, match="does not match the supplied TokenCounter"):
        create_manifest(
            tmp_path / "manifest.json",
            input_files=[],
            output_files={"train": output},
            splits={"train": []},
            source_registry={},
            license_registry={},
            config={},
            token_count=TokenCounter("actual-counter-v1", len),
            token_counter_id="different-counter-v1",
            effective_settings={"token_counter_id": "different-counter-v1"},
        )


def test_manifest_rejects_incomplete_config_and_effective_settings(tmp_path):
    output = tmp_path / "output.jsonl"
    write_jsonl(output, [])
    counter = TokenCounter("test-counter-v1", len)
    complete_config = {
        "seed": 10,
        "train_fraction": 0.95,
        "validation_fraction": 0.05,
        "target_token_ratios": {"ar": 0.4, "en": 0.3, "fr": 0.3},
        "minimum_language_confidence": 0.65,
        "minimum_arabic_register_confidence": 0.8,
        "oversize_policy": "exclude",
    }
    effective = {**complete_config, "token_counter_id": "test-counter-v1"}
    arguments = dict(
        input_files=[],
        output_files={"train": output},
        splits={},
        source_registry={},
        license_registry={},
        token_count=counter,
        token_counter_id="test-counter-v1",
    )
    with pytest.raises(ValueError, match="config missing required settings"):
        create_manifest(
            tmp_path / "missing-config.json",
            **arguments,
            config={},
            effective_settings=effective,
        )
    with pytest.raises(ValueError, match="effective_settings missing required settings"):
        create_manifest(
            tmp_path / "missing-effective.json",
            **arguments,
            config=complete_config,
            effective_settings={"token_counter_id": "test-counter-v1"},
        )
    with pytest.raises(ValueError, match="effective token_counter_id"):
        create_manifest(
            tmp_path / "different-counter.json",
            **arguments,
            config=complete_config,
            effective_settings={**effective, "token_counter_id": "other-counter-v1"},
        )


def test_manifest_accepts_complete_matching_config(tmp_path):
    output = tmp_path / "output.jsonl"
    write_jsonl(output, [])
    config = {
        "seed": 10,
        "train_fraction": 0.95,
        "validation_fraction": 0.05,
        "target_token_ratios": {"ar": 0.4, "en": 0.3, "fr": 0.3},
        "minimum_language_confidence": 0.65,
        "minimum_arabic_register_confidence": 0.8,
        "oversize_policy": "exclude",
    }
    counter = TokenCounter("test-counter-v1", len)
    manifest = create_manifest(
        tmp_path / "matching.json",
        input_files=[],
        output_files={"train": output},
        splits={},
        source_registry={},
        license_registry={},
        config=config,
        token_count=counter,
        token_counter_id="test-counter-v1",
        effective_settings={**config, "token_counter_id": "test-counter-v1"},
    )
    assert manifest["pipeline_config"] == config


def test_manifest_rejects_effective_setting_absent_from_config(tmp_path):
    output = tmp_path / "output.jsonl"
    write_jsonl(output, [])
    config = {
        "seed": 10,
        "train_fraction": 0.95,
        "validation_fraction": 0.05,
        "target_token_ratios": {"ar": 0.4, "en": 0.3, "fr": 0.3},
        "minimum_language_confidence": 0.65,
        "minimum_arabic_register_confidence": 0.8,
        "oversize_policy": "exclude",
    }
    with pytest.raises(ValueError, match="effective settings differ from config"):
        create_manifest(
            tmp_path / "manifest.json",
            input_files=[],
            output_files={"train": output},
            splits={},
            source_registry={},
            license_registry={},
            config=config,
            token_count=TokenCounter("test-counter-v1", len),
            token_counter_id="test-counter-v1",
            effective_settings={
                **config,
                "unconfigured_setting": "different",
                "token_counter_id": "test-counter-v1",
            },
        )


def test_pipeline_config_loads_and_validates_approved_ratios():
    config = DataPipelineConfig.from_json("configs/data_pipeline.json")
    assert config.target_token_ratios == {"ar": 0.4, "en": 0.3, "fr": 0.3}
    assert config.train_fraction == 0.95
    with pytest.raises(ValueError, match="sum to 1"):
        DataPipelineConfig(
            languages=("ar", "en", "fr"),
            target_token_ratios={"ar": 0.4, "en": 0.4, "fr": 0.4},
            train_fraction=0.95,
            validation_fraction=0.05,
            seed=2026,
            minimum_language_confidence=0.65,
            minimum_arabic_register_confidence=0.8,
            uncertain_arabic_policy="review",
            oversize_policy="exclude",
        )

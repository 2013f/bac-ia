"""Local, provenance-aware data preparation utilities for BAC IA."""

from .cleaning import clean_text, prepare_record
from .config import DataPipelineConfig
from .deduplication import deduplicate_exact
from .io import read_jsonl, sha256_file, write_jsonl
from .language import classify_arabic_register, detect_language, detect_mixed_languages
from .manifest import create_manifest, verify_manifest
from .records import load_license_registry, load_source_registry, validate_license, validate_record, validate_source
from .splitting import split_records
from .tokens import TokenCounter, balance_by_token_ratio, token_distribution

__all__ = [
    "clean_text",
    "DataPipelineConfig",
    "prepare_record",
    "deduplicate_exact",
    "read_jsonl",
    "sha256_file",
    "write_jsonl",
    "classify_arabic_register",
    "detect_language",
    "detect_mixed_languages",
    "create_manifest",
    "verify_manifest",
    "load_source_registry",
    "load_license_registry",
    "validate_license",
    "validate_record",
    "validate_source",
    "split_records",
    "token_distribution",
    "balance_by_token_ratio",
    "TokenCounter",
]

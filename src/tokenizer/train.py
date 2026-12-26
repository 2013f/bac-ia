"""Train and record a SentencePiece Unigram tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .config import TokenizerConfig


def train_tokenizer(
    input_files: list[str | Path],
    model_prefix: str | Path,
    config: TokenizerConfig,
) -> Path:
    """Train locally from UTF-8 text files and save a reproducibility manifest."""
    if not input_files:
        raise ValueError("at least one local training text file is required")
    paths = [Path(path).resolve() for path in input_files]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("training input file(s) not found: " + ", ".join(missing))

    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("sentencepiece is required in the training environment") from exc

    def file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    prefix = Path(model_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    input_records: list[dict[str, str]] = []
    with TemporaryDirectory(prefix="bac-ia-tokenizer-") as temporary_dir:
        snapshot_paths: list[Path] = []
        for index, path in enumerate(paths):
            snapshot = Path(temporary_dir) / f"corpus-{index}.txt"
            shutil.copyfile(path, snapshot)
            snapshot_paths.append(snapshot)
            input_records.append({"path": str(path), "sha256": file_sha256(snapshot)})

        trainer_args = config.to_dict()
        normalizer = spm.SentencePieceNormalizer(
            rule_name=config.normalization_rule_name,
            add_dummy_prefix=config.add_dummy_prefix,
            remove_extra_whitespaces=config.remove_extra_whitespaces,
            escape_whitespaces=config.escape_whitespaces,
        )
        for key in (
            "normalization_rule_name",
            "add_dummy_prefix",
            "remove_extra_whitespaces",
            "escape_whitespaces",
        ):
            trainer_args.pop(key)
        trainer_args.update(
            input=[str(path) for path in snapshot_paths],
            model_prefix=str(prefix),
            model_type=config.model_type,
            user_defined_symbols=list(config.user_defined_symbols),
            normalizer=normalizer,
        )
        spm.SentencePieceTrainer.train(**trainer_args)

    manifest = {
        "tokenizer_config": config.to_dict(),
        "sentencepiece_version": getattr(spm, "__version__", "unknown"),
        "input_files": input_records,
    }
    manifest_path = prefix.with_suffix(".training.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return prefix.with_suffix(".model")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="Local UTF-8 corpus file; repeat per file")
    parser.add_argument("--model-prefix", required=True, help="Output prefix for .model and .vocab files")
    parser.add_argument("--config", default="configs/tokenizer.json", help="Tokenizer JSON configuration")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = TokenizerConfig.from_json(config_path)
    model_path = train_tokenizer(args.input, args.model_prefix, config)
    manifest_path = Path(args.model_prefix).with_suffix(".training.json")
    shutil.copyfile(config_path, Path(args.model_prefix).with_suffix(".config.json"))
    print(f"Tokenizer model: {model_path}")
    print(f"Training manifest: {manifest_path}")


if __name__ == "__main__":
    main()

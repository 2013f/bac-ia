"""Training configuration for the BAC IA SentencePiece tokenizer."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TokenizerConfig:
    model_type: str = "unigram"
    vocab_size: int = 24_000
    character_coverage: float = 1.0
    byte_fallback: bool = True
    normalization_rule_name: str = "identity"
    add_dummy_prefix: bool = False
    remove_extra_whitespaces: bool = False
    escape_whitespaces: bool = True
    unk_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    pad_id: int = 3
    unk_piece: str = "<unk>"
    bos_piece: str = "<s>"
    eos_piece: str = "</s>"
    pad_piece: str = "<pad>"
    user_defined_symbols: tuple[str, ...] = ("<|user|>", "<|assistant|>", "<|system|>")
    hard_vocab_limit: bool = True
    input_sentence_size: int = 0
    shuffle_input_sentence: bool = False
    num_threads: int = 1
    seed_sentencepiece_size: int = 1_000_000

    def __post_init__(self) -> None:
        if self.model_type != "unigram":
            raise ValueError("BAC IA tokenizer model_type must be 'unigram'")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if not 0.0 < self.character_coverage <= 1.0:
            raise ValueError("character_coverage must be in (0, 1]")
        if self.byte_fallback and self.vocab_size < 260 + len(self.user_defined_symbols):
            raise ValueError("vocab_size is too small for byte fallback and special tokens")
        if len(set(self.user_defined_symbols)) != len(self.user_defined_symbols):
            raise ValueError("user_defined_symbols must be unique")
        if self.num_threads < 1:
            raise ValueError("num_threads must be positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "TokenizerConfig":
        with Path(path).open(encoding="utf-8") as file:
            values: dict[str, Any] = json.load(file)
        if "user_defined_symbols" in values:
            values["user_defined_symbols"] = tuple(values["user_defined_symbols"])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["user_defined_symbols"] = list(self.user_defined_symbols)
        return values

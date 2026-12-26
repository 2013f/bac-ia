"""Configuration and parameter counting for the BAC IA decoder Transformer."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 24_000
    block_size: int = 1_024
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.1
    bias: bool = True

    def __post_init__(self) -> None:
        for name in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        with Path(path).open(encoding="utf-8") as file:
            return cls(**json.load(file))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def parameter_count(self) -> int:
        """Return exact trainable parameter count for the matching model.

        Token embeddings and the language-model head are untied. Each block has
        fused QKV, attention projection, a 4x GELU MLP, and two LayerNorms.
        """
        c = self
        embeddings = c.vocab_size * c.n_embd + c.block_size * c.n_embd
        lm_head = c.vocab_size * c.n_embd + (c.vocab_size if c.bias else 0)
        qkv = c.n_embd * (3 * c.n_embd) + (3 * c.n_embd if c.bias else 0)
        attention_projection = c.n_embd**2 + (c.n_embd if c.bias else 0)
        hidden = 4 * c.n_embd
        mlp = c.n_embd * hidden + hidden * c.n_embd
        if c.bias:
            mlp += hidden + c.n_embd
        layer_norms = 2 * 2 * c.n_embd  # weight and bias, twice per block
        final_norm = 2 * c.n_embd
        block = qkv + attention_projection + mlp + layer_norms
        return embeddings + lm_head + c.n_layer * block + final_norm


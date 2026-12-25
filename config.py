"""Configuration for the 100K-parameter tiny GPT showcase."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
RUNS_DIR = ROOT / "runs"


@dataclass(frozen=True)
class ModelConfig:
    name: str = "100k"
    vocab_size: int = 48       # 37 used tokens + 11 reserved padding slots
    max_seq_len: int = 16      # context length in tokens
    d_model: int = 64          # width of every token vector
    n_layers: int = 3          # number of transformer blocks
    n_heads: int = 4           # attention heads per block (head dim = 64 / 4 = 16)
    mlp_hidden: int = 112      # hidden width inside each block's MLP
    param_budget: int = 100_000


CONFIG_100K = ModelConfig()


def expected_param_count(cfg: ModelConfig) -> int:
    """Closed-form parameter count, checked against the real model at build time."""
    V, T, D, L, M = (
        cfg.vocab_size,
        cfg.max_seq_len,
        cfg.d_model,
        cfg.n_layers,
        cfg.mlp_hidden,
    )
    embeddings = V * D + T * D + 2 * D          # token + position embeddings + final LayerNorm
    per_block = 4 * D * D + 2 * D * M + M + 9 * D  # attention + MLP + 2 LayerNorms + biases
    return embeddings + L * per_block

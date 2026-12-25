"""A tiny GPT-style transformer: 3 blocks, 64-wide, 4 heads, ~98K parameters.

Architecture (pre-LN, GPT-2 style):
    ids -> token embedding + position embedding
        -> [ x = x + CausalSelfAttention(LayerNorm(x))
             x = x + MLP(LayerNorm(x)) ] x 3
        -> LayerNorm -> tied output head -> logits over the 48-token vocab
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig, expected_param_count
from tokenizer import PAD_ID


class CausalSelfAttention(nn.Module):
    """Each position looks at itself and earlier positions, never the future."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model)
        # Lower-triangular boolean mask: True = allowed to attend.
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        # (B, T, D) -> (B, heads, T, head_dim)
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.q_proj(x))
        k = split_heads(self.k_proj(x))
        v = split_heads(self.v_proj(x))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)
        allowed = self.causal_mask[:T, :T]                              # (T, T)
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = F.softmax(scores, dim=-1)                             # each row sums to 1, values 0..1
        y = weights @ v                                                 # (B, H, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.mlp_hidden)
        self.fc2 = nn.Linear(cfg.mlp_hidden, cfg.d_model)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: the output head reuses the token embedding matrix.
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        self._check_budget()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _check_budget(self) -> None:
        n = self.num_parameters()
        expected = expected_param_count(self.cfg)
        assert n == expected, f"param count mismatch: model={n}, formula={expected}"
        assert n <= self.cfg.param_budget, f"{n} params exceeds budget {self.cfg.param_budget}"

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) token ids in [0, vocab_size) -> logits: (B, T, vocab_size)."""
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {T} > max_seq_len {self.cfg.max_seq_len}")
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]  # (B, T, D)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 10,
        temperature: float = 0.0,
        top_k: int | None = None,
        allowed_ids: list[int] | None = None,
        stop_id: int | None = None,
    ) -> list[int]:
        """Autoregressive sampling: predict a token, append it, repeat.

        temperature == 0 -> greedy argmax.
        temperature > 0  -> sample from softmax(logits / temperature), optionally top-k.
        """
        self.eval()
        idx = torch.tensor([prompt_ids], dtype=torch.long)
        out: list[int] = []
        for _ in range(max_new_tokens):
            window = idx[:, -self.cfg.max_seq_len:]
            logits = self(window)[:, -1, :].squeeze(0)  # (vocab_size,)
            if allowed_ids is not None:
                mask = torch.full_like(logits, float("-inf"))
                mask[allowed_ids] = 0.0
                logits = logits + mask
            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                if top_k is not None:
                    kth = torch.topk(probs, top_k).values[-1]
                    probs = torch.where(probs >= kth, probs, torch.zeros_like(probs))
                    probs = probs / probs.sum()
                next_id = torch.multinomial(probs, num_samples=1)
            token = int(next_id.item())
            out.append(token)
            idx = torch.cat([idx, next_id.view(1, 1)], dim=1)
            if stop_id is not None and token == stop_id:
                break
        return out


def build_model(cfg: ModelConfig) -> TinyGPT:
    return TinyGPT(cfg)


def parameter_breakdown(model: TinyGPT) -> list[tuple[str, int]]:
    """(module name, number of parameters) for the notable pieces."""
    items: list[tuple[str, int]] = []

    def size(name: str) -> int:
        return sum(p.numel() for p in getattr(model, name).parameters())

    items.append(("token embedding (tied with output head)", model.tok_emb.weight.numel()))
    items.append(("position embedding", model.pos_emb.weight.numel()))
    items.append(("final LayerNorm", size("ln_f")))
    block = model.blocks[0]
    items.append(("  per block: attention (Q,K,V,O)", sum(p.numel() for p in block.attn.parameters())))
    items.append(("  per block: MLP", sum(p.numel() for p in block.mlp.parameters())))
    items.append(("  per block: 2 LayerNorms", sum(p.numel() for p in block.ln1.parameters()) + sum(p.numel() for p in block.ln2.parameters())))
    items.append((f"total ({model.cfg.n_layers} blocks)", model.num_parameters()))
    return items


if __name__ == "__main__":
    from config import CONFIG_100K

    model = build_model(CONFIG_100K)
    print(f"total parameters: {model.num_parameters():,}   budget: {CONFIG_100K.param_budget:,}")
    for name, count in parameter_breakdown(model):
        print(f"  {name:<44} {count:>7,}")
    print()
    for name, p in model.named_parameters():
        print(f"  {name:<26} {str(tuple(p.shape)):<16} {p.numel():>7,}")
    print()
    idx = torch.tensor([[PAD_ID, 2, 17, 3] + [PAD_ID] * 12])
    print(f"forward test: input {tuple(idx.shape)} -> logits {tuple(model(idx).shape)}")

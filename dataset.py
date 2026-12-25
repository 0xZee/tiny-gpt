"""Turn (prompt, reply) pairs into next-token training tensors.

For each dialogue we build:
    full   = [<user>] + prompt_ids + [<assistant>] + reply_ids + [<end>]
    x[i]   = full[i]              (what the model reads)
    y[i]   = full[i + 1]          (the next token it must predict)
    mask[i]= 1 only when y[i] is a reply token, else 0

Loss is computed only on mask == 1 positions, so all model capacity goes into
answering rather than predicting the user's own words.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from config import ModelConfig
from tokenizer import (
    ASSISTANT_ID,
    END_ID,
    PAD_ID,
    USER_ID,
    WordTokenizer,
)

IGNORE_INDEX = -100  # PyTorch's cross_entropy "do not score this position" value


@dataclass
class Example:
    prompt: str
    reply: str
    prompt_ids: list[int]   # <user> ... <assistant>  (given to the model)
    reply_ids: list[int]    # reply tokens + <end>     (what the model must produce)
    x: list[int]
    y: list[int]
    mask: list[int]

    @property
    def num_reply_targets(self) -> int:
        return sum(self.mask)


def encode_example(tokenizer: WordTokenizer, prompt: str, reply: str, max_seq_len: int) -> Example:
    prompt_ids = [USER_ID] + tokenizer.encode(prompt) + [ASSISTANT_ID]
    reply_ids = tokenizer.encode(reply) + [END_ID]
    full = prompt_ids + reply_ids
    if len(full) > max_seq_len:
        raise ValueError(f"dialogue length {len(full)} exceeds max_seq_len={max_seq_len}: {prompt!r}")

    pad = max_seq_len - (len(full) - 1)
    x = full[:-1] + [PAD_ID] * pad
    y = [IGNORE_INDEX] * max_seq_len
    mask = [0] * max_seq_len
    for i in range(len(full) - 1):
        if i + 1 >= len(prompt_ids):  # the target token is in the reply
            y[i] = full[i + 1]
            mask[i] = 1

    return Example(prompt, reply, prompt_ids, reply_ids, x, y, mask)


def build_dataset(
    tokenizer: WordTokenizer,
    pairs: Sequence[tuple[str, str]],
    cfg: ModelConfig,
) -> tuple[list[Example], torch.Tensor, torch.Tensor, torch.Tensor]:
    examples = [encode_example(tokenizer, prompt, reply, cfg.max_seq_len) for prompt, reply in pairs]
    X = torch.tensor([e.x for e in examples], dtype=torch.long)
    Y = torch.tensor([e.y for e in examples], dtype=torch.long)   # IGNORE_INDEX where not scored
    M = torch.tensor([e.mask for e in examples], dtype=torch.long)
    return examples, X, Y, M


def show_example(tokenizer: WordTokenizer, example: Example) -> str:
    """Human-readable table of one training example (used in logs/report)."""
    def row(name: str, values: list, fmt) -> str:
        cells = " ".join(fmt(v) for v in values)
        return f"{name:<6} {cells}"

    cols = [f"{i:>2}" for i in range(len(example.x))]
    header = f"{'pos':<6} " + " ".join(cols)

    def tok(i: int, pad: str = "<pad>") -> str:
        return pad if i < 0 else tokenizer.itos[i]

    x_row = row("x", example.x, lambda i: tok(i))
    y_row = row("y", example.y, lambda i: tok(i, pad="  -"))
    m_row = row("mask", example.mask, lambda v: f"{v:>2}")
    return "\n".join([f'prompt: {example.prompt!r}  reply: {example.reply!r}', header, x_row, y_row, m_row])


if __name__ == "__main__":
    from config import CONFIG_100K
    from corpus import TRAIN_DIALOGUES

    texts = [text for pair in TRAIN_DIALOGUES for text in pair]
    tokenizer = WordTokenizer.build(texts, CONFIG_100K.vocab_size)
    examples, X, Y, M = build_dataset(tokenizer, TRAIN_DIALOGUES, CONFIG_100K)

    print(f"examples: {len(examples)}   X shape: {tuple(X.shape)}   scored reply targets: {int((Y != IGNORE_INDEX).sum())}")
    print()
    for e in (examples[0], examples[4], examples[9]):
        print(show_example(tokenizer, e))
        print()
    lengths = [len(e.x) for e in examples]
    full_lens = [len(e.prompt_ids) + len(e.reply_ids) for e in examples]
    print(f"full dialogue token lengths: min={min(full_lens)}, max={max(full_lens)}, max_seq_len={CONFIG_100K.max_seq_len}")

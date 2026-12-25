"""Word-level tokenizer built from our corpus, plus a tiny BPE demo.

Real LLMs use subword tokenizers (BPE) with 50k-150k tokens. A 100K-parameter
model cannot afford an embedding table that big, so we use whole words and a
fixed vocabulary of 48 slots (37 used + 11 reserved).
"""
from __future__ import annotations

import json
import re
from collections import Counter

SPECIALS = ["<pad>", "<unk>", "<user>", "<assistant>", "<end>"]
PAD_ID, UNK_ID, USER_ID, ASSISTANT_ID, END_ID = range(5)
PUNCTUATION = {"!", "?", ".", ","}

_PUNCT_RE = re.compile(r"([!?.,])")


def normalize(text: str) -> str:
    """Lowercase, make apostrophes word boundaries, pad punctuation with spaces."""
    text = text.lower()
    text = text.replace("'", " ").replace("\u2019", " ")
    text = _PUNCT_RE.sub(r" \1 ", text)
    return " ".join(text.split())


def split_words(text: str) -> list[str]:
    return normalize(text).split()


class WordTokenizer:
    """Deterministic index <-> token mapping; the model only ever sees ids."""

    def __init__(self, itos: list[str]):
        if list(itos[: len(SPECIALS)]) != SPECIALS:
            raise ValueError("tokenizer must start with the special tokens")
        self.itos: list[str] = list(itos)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        self.vocab_size = len(self.itos)

    @classmethod
    def build(cls, texts: list[str], vocab_size: int = 48) -> "WordTokenizer":
        """Collect every word/punctuation token in `texts` and sort alphabetically."""
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(split_words(text))
        words = sorted(counts)  # alphabetical keeps ids deterministic
        used = SPECIALS + words
        if len(used) > vocab_size:
            raise ValueError(f"corpus needs {len(used)} tokens but vocab_size={vocab_size}")
        reserved = [f"<reserved_{i}>" for i in range(vocab_size - len(used))]
        return cls(used + reserved)

    @property
    def used_vocab_size(self) -> int:
        n = 0
        for i, tok in enumerate(self.itos):
            if tok.startswith("<reserved_"):
                break
            n = i + 1
        return n

    @property
    def used_tokens(self) -> list[str]:
        return self.itos[: self.used_vocab_size]

    def encode(self, text: str) -> list[int]:
        """Text -> ids. Unknown words become <unk>."""
        return [self.stoi.get(word, UNK_ID) for word in split_words(text)]

    def decode_ids(self, ids: list[int]) -> str:
        """Ids -> raw token string (special tokens kept visible)."""
        return " ".join(self.itos[i] for i in ids)

    def detokenize(self, ids: list[int]) -> str:
        """Ids -> human-readable reply, stopping at <end> and hiding control tokens."""
        text = ""
        for i in ids:
            tok = self.itos[i]
            if tok == "<end>":
                break
            if tok in ("<pad>", "<user>", "<assistant>"):
                continue
            if tok in PUNCTUATION:
                text += tok
            else:
                text += (" " if text else "") + tok
        return text

    def generation_ids(self) -> list[int]:
        """Ids the model is allowed to produce: words, punctuation and <end>."""
        return [
            i
            for i, tok in enumerate(self.used_tokens)
            if i not in (PAD_ID, UNK_ID, USER_ID, ASSISTANT_ID)
        ]

    def to_dict(self) -> dict:
        return {"vocab_size": self.vocab_size, "itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict) -> "WordTokenizer":
        tokenizer = cls(data["itos"])
        if tokenizer.vocab_size != data["vocab_size"]:
            raise ValueError("corrupt tokenizer file")
        return tokenizer

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path) -> "WordTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# Optional learning aid: what a real BPE tokenizer does.
# ---------------------------------------------------------------------------
def bpe_demo(texts: list[str], num_merges: int = 8) -> list[str]:
    """Learn a few byte-pair merges on whitespace words and print each merge.

    BPE starts from characters and repeatedly glues the most frequent adjacent
    pair into a new token. GPT-style tokenizers are this idea trained on huge
    text, with a vocabulary of tens of thousands of pieces.
    """
    word_counts = Counter(w for text in texts for w in text.lower().split())
    vocab = {w: list(w) + ["</w>"] for w in word_counts}

    merges: list[str] = []
    print(f"{'step':>4}  {'pair':<12} {'new piece':<12} {'count':>5}")
    for step in range(1, num_merges + 1):
        pairs: Counter[tuple[str, str]] = Counter()
        for word, symbols in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += word_counts[word]
        if not pairs:
            break
        (a, b), count = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        merged = a + b
        merges.append(merged)
        for word, symbols in vocab.items():
            out: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            vocab[word] = out
        print(f"{step:>4}  {a + '+' + b:<12} {merged:<12} {count:>5}")
    return merges


if __name__ == "__main__":
    from corpus import TRAIN_DIALOGUES

    texts = [text for pair in TRAIN_DIALOGUES for text in pair]
    tokenizer = WordTokenizer.build(texts)

    print(f"Used tokens ({tokenizer.used_vocab_size}):")
    for i, tok in enumerate(tokenizer.used_tokens):
        print(f"  {i:>2}  {tok}")
    print(f"Reserved padding slots: {tokenizer.vocab_size - tokenizer.used_vocab_size}")
    print()

    for prompt, reply in TRAIN_DIALOGUES[:2]:
        ids = tokenizer.encode(prompt)
        print(f"encode({prompt!r}) = {ids}  ->  {tokenizer.decode_ids(ids)}")
    print(f"encode('hey stranger') = {tokenizer.encode('hey stranger')}  (stranger -> <unk>)")
    print()

    print("Toy BPE merges learned on the same corpus:")
    bpe_demo(texts, num_merges=8)

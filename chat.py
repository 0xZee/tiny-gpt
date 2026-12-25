"""Load the trained 100K model, generate replies, and evaluate it.

Usage:
    python chat.py                      # full demo: train-set table, probabilities, samples, held-out probes
    python chat.py --prompt "hi"        # ask one question (greedy)
    python chat.py --prompt "hi" --temperature 0.8 --top-k 5 --seed 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from config import CHECKPOINT_DIR, CONFIG_100K, ModelConfig
from corpus import HELD_OUT_PROBES, TRAIN_DIALOGUES
from model import TinyGPT, build_model
from tokenizer import (
    ASSISTANT_ID,
    END_ID,
    USER_ID,
    WordTokenizer,
)

DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "tinygpt_100k.pt"


def load_checkpoint(path: str | Path = DEFAULT_CHECKPOINT) -> tuple[TinyGPT, WordTokenizer, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    tokenizer = WordTokenizer.from_dict(ckpt["vocab"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, tokenizer, ckpt


def prompt_to_ids(tokenizer: WordTokenizer, prompt: str) -> list[int]:
    return [USER_ID] + tokenizer.encode(prompt) + [ASSISTANT_ID]


def make_reply_ids(tokenizer: WordTokenizer, reply: str) -> list[int]:
    return tokenizer.encode(reply) + [END_ID]


def answer(
    model: TinyGPT,
    tokenizer: WordTokenizer,
    prompt: str,
    temperature: float = 0.0,
    top_k: int | None = None,
    max_new_tokens: int = 12,
    seed: int | None = None,
) -> dict:
    """Generate a reply and compare it with the canonical reply if one is known."""
    if seed is not None:
        torch.manual_seed(seed)
    generated = model.generate(
        prompt_to_ids(tokenizer, prompt),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        allowed_ids=tokenizer.generation_ids(),
        stop_id=END_ID,
    )
    return {
        "prompt": prompt,
        "generated_ids": generated,
        "reply": tokenizer.detokenize(generated),
        "ended": bool(generated and generated[-1] == END_ID),
    }


def evaluate_pairs(
    model: TinyGPT,
    tokenizer: WordTokenizer,
    pairs: list[tuple[str, str]],
    verbose: bool = True,
) -> list[dict]:
    """Greedy-decode every prompt and check exact match against the gold reply."""
    results: list[dict] = []
    for prompt, gold_reply in pairs:
        out = answer(model, tokenizer, prompt)
        gold_ids = make_reply_ids(tokenizer, gold_reply)
        out["gold_reply"] = gold_reply
        out["exact_match"] = out["generated_ids"] == gold_ids
        results.append(out)
    if verbose:
        for i, r in enumerate(results, 1):
            mark = "OK  " if r["exact_match"] else "MISS"
            print(f"{i:>2}. {mark}  user: {r['prompt']!r:<24} model: {r['reply']!r:<24} gold: {r['gold_reply']!r}")
        n_ok = sum(r["exact_match"] for r in results)
        print(f"\nexact match: {n_ok}/{len(results)}")
    return results


@torch.no_grad()
def next_token_distribution(model: TinyGPT, tokenizer: WordTokenizer, prompt: str, top_n: int = 8):
    """Softmax probabilities the model assigns to the very next token after `prompt`."""
    model.eval()
    ids = prompt_to_ids(tokenizer, prompt)
    logits = model(torch.tensor([ids], dtype=torch.long))[0, -1, :]
    valid = tokenizer.generation_ids()
    probs = torch.zeros_like(logits)
    probs[valid] = F.softmax(logits[valid], dim=-1)
    top = torch.topk(probs, top_n)
    return [(tokenizer.itos[i], float(p)) for i, p in zip(top.indices.tolist(), top.values)]


def run_demo(model: TinyGPT, tokenizer: WordTokenizer, ckpt: dict | None = None) -> None:
    line = "=" * 78
    print(line)
    print("TRAINED DIALOGUES (greedy decoding)")
    print(line)
    results = evaluate_pairs(model, tokenizer, TRAIN_DIALOGUES)
    print()

    print(line)
    print("NEXT-TOKEN PROBABILITIES AFTER <assistant> (they are between 0 and 1 and sum to 1)")
    print(line)
    for prompt, _ in [TRAIN_DIALOGUES[0], TRAIN_DIALOGUES[4], TRAIN_DIALOGUES[9]]:
        dist = next_token_distribution(model, tokenizer, prompt)
        shown = "   ".join(f"{tok!r}: {p:.3f}" for tok, p in dist[:5])
        print(f"  {prompt!r:<20} -> {shown}")
    print()

    print(line)
    print("TEMPERATURE SAMPLING (temperature=0.8, top_k=5, 3 samples each)")
    print(line)
    for prompt in ["hi", "how are you?", "who are you?"]:
        samples = [
            answer(model, tokenizer, prompt, temperature=0.8, top_k=5, seed=s)["reply"]
            for s in (1, 2, 3)
        ]
        print(f"  {prompt!r:<18} -> {samples}")
    print()

    print(line)
    print("HELD-OUT PROBES (never trained; greedy decoding)")
    print(line)
    for prompt, why in HELD_OUT_PROBES:
        out = answer(model, tokenizer, prompt)
        print(f"  {prompt!r:<24} -> {out['reply']!r:<22} (ended={out['ended']})   [{why}]")
    print()

    if ckpt is not None:
        print(line)
        print("CHECKPOINT")
        print(line)
        print(f"  parameters: {sum(p.numel() for p in model.parameters()):,}   trained steps: {ckpt['step']:,}   "
              f"final loss: {ckpt['final_loss']:.4f}   train time: {ckpt['elapsed_sec']:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Talk to the tiny 100K GPT")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--prompt", default=None, help="ask a single prompt and exit")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    model, tokenizer, ckpt = load_checkpoint(args.checkpoint)

    if args.prompt is not None:
        out = answer(
            model,
            tokenizer,
            args.prompt,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        print(f"user:  {args.prompt}")
        print(f"model: {out['reply']}")
        # Show if this exact prompt is one of the taught dialogues.
        taught = dict(TRAIN_DIALOGUES).get(args.prompt)
        if taught is not None:
            print(f"gold:  {taught}  ({'exact match' if out['reply'] == taught else 'MISS'})")
        return

    run_demo(model, tokenizer, ckpt)


if __name__ == "__main__":
    main()

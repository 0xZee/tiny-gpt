"""Train the 100K-parameter TinyGPT on 12 dialogues.

    python train.py                 # train with defaults, save checkpoints/tinygpt_100k.pt
    python train.py --steps 5000

What happens each step:
  1. forward pass: model(X) -> logits (N, T, 48)
  2. cross-entropy loss on reply-token positions only (all other positions are -100)
  3. backpropagation: loss.backward() fills every parameter's .grad
  4. AdamW nudges every parameter in the direction that lowers the loss
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from chat import evaluate_pairs
from config import CHECKPOINT_DIR, CONFIG_100K, RUNS_DIR, ModelConfig, expected_param_count
from corpus import TRAIN_DIALOGUES
from dataset import IGNORE_INDEX, build_dataset, show_example
from model import TinyGPT, build_model, parameter_breakdown
from tokenizer import WordTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def summarize(values: torch.Tensor) -> dict:
    v = values.detach().float().flatten()
    return {
        "count": int(v.numel()),
        "min": float(v.min()),
        "max": float(v.max()),
        "mean": float(v.mean()),
        "std": float(v.std(unbiased=False)),
        "in_0_1": float(((v >= 0) & (v <= 1)).float().mean()),
        "negative": float((v < 0).float().mean()),
        "above_1": float((v > 1).float().mean()),
    }


def weight_stats(model: TinyGPT) -> dict[str, dict]:
    groups: dict[str, list[torch.Tensor]] = {}

    def group_of(name: str) -> str:
        if name.startswith(("tok_emb", "lm_head")):
            return "token embedding (tied)"
        if name.startswith("pos_emb"):
            return "position embedding"
        if ".attn." in name:
            return "attention (Q,K,V,O)"
        if ".mlp." in name:
            return "MLP"
        if "ln" in name:
            return "LayerNorm scales/biases"
        return "other"

    for name, p in model.named_parameters():
        groups.setdefault(group_of(name), []).append(p)

    stats = {"ALL PARAMETERS": summarize(torch.cat([p.detach().float().flatten() for p in model.parameters()]))}
    for group, params in groups.items():
        stats[group] = summarize(torch.cat([p.detach().float().flatten() for p in params]))
    return stats


def print_weight_stats(stats: dict[str, dict], title: str) -> None:
    print(f"\n{title}")
    header = f"  {'group':<30} {'count':>7} {'min':>8} {'max':>8} {'mean':>8} {'std':>8} {'in [0,1]':>9} {'<0':>7} {'>1':>7}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for group, s in stats.items():
        print(
            f"  {group:<30} {s['count']:>7,} {s['min']:>8.3f} {s['max']:>8.3f} {s['mean']:>8.3f} "
            f"{s['std']:>8.3f} {s['in_0_1']:>8.1%} {s['negative']:>6.1%} {s['above_1']:>6.1%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the tiny 100K GPT from scratch")
    parser.add_argument("--steps", type=int, default=4000, help="maximum optimizer steps")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--target-loss", type=float, default=0.02)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--out", default=str(CHECKPOINT_DIR / "tinygpt_100k.pt"))
    args = parser.parse_args()

    cfg = CONFIG_100K
    set_seed(args.seed)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ data
    texts = [text for pair in TRAIN_DIALOGUES for text in pair]
    tokenizer = WordTokenizer.build(texts, cfg.vocab_size)
    examples, X, Y, M = build_dataset(tokenizer, TRAIN_DIALOGUES, cfg)
    n_targets = int((Y != IGNORE_INDEX).sum())

    print("=" * 78)
    print("DATA + TOKENIZER")
    print("=" * 78)
    print(f"dialogues: {len(examples)}   vocab slots: {cfg.vocab_size} (used {tokenizer.used_vocab_size})   "
          f"context: {cfg.max_seq_len}")
    print(f"X shape: {tuple(X.shape)}   Y shape: {tuple(Y.shape)}   reply targets scored per step: {n_targets}")
    print("\nWorked example (position-by-position):")
    print(show_example(tokenizer, examples[4]))
    print()

    # ----------------------------------------------------------------- model
    set_seed(args.seed)
    model = build_model(cfg)
    assert model.num_parameters() == expected_param_count(cfg) <= cfg.param_budget
    print("=" * 78)
    print("MODEL")
    print("=" * 78)
    print(f"config: L={cfg.n_layers}, D={cfg.d_model}, heads={cfg.n_heads}, mlp={cfg.mlp_hidden}, "
          f"V={cfg.vocab_size}, T={cfg.max_seq_len}")
    for name, count in parameter_breakdown(model):
        print(f"  {name:<44} {count:>7,}")

    initial_stats = weight_stats(model)
    print_weight_stats(initial_stats, "PARAMETER VALUES BEFORE TRAINING")

    # -------------------------------------------------------------- training
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def compute_loss() -> torch.Tensor:
        logits = model(X)  # (N, T, V)
        return F.cross_entropy(logits.reshape(-1, cfg.vocab_size), Y.reshape(-1), ignore_index=IGNORE_INDEX)

    model.train()
    with torch.no_grad():
        initial_loss = float(compute_loss())
    print("\n" + "=" * 78)
    print("TRAINING")
    print("=" * 78)
    print(f"optimizer: AdamW(lr={args.lr}, weight_decay={args.weight_decay})   seed: {args.seed}")
    print(f"step 0 (before any update): loss = {initial_loss:.4f}   "
          f"(uniform guess over {cfg.vocab_size} tokens would be ln({cfg.vocab_size}) = {torch.log(torch.tensor(float(cfg.vocab_size))):.4f})")

    losses: list[float] = []
    eval_points: list[dict] = []
    start = time.perf_counter()
    step = 0
    stopped_early = False
    last_eval_exact = 0

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss()
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()

        loss_value = float(loss.item())
        losses.append(loss_value)
        elapsed = time.perf_counter() - start

        if step <= 5 or step % 100 == 0:
            print(f"step {step:>5}   loss {loss_value:.4f}   grad_norm {grad_norm:.3f}   elapsed {elapsed:6.1f}s")

        if step % args.eval_every == 0 or step == args.steps:
            evals = evaluate_pairs(model, tokenizer, TRAIN_DIALOGUES, verbose=False)
            last_eval_exact = sum(r["exact_match"] for r in evals)
            eval_points.append({"step": step, "loss": loss_value, "exact_match": last_eval_exact, "elapsed_sec": elapsed})
            print(f"step {step:>5}   [eval] greedy exact match on {len(evals)} dialogues: {last_eval_exact}/{len(evals)}")
            model.train()
            if not args.no_early_stop and last_eval_exact == len(evals) and loss_value < args.target_loss:
                stopped_early = True
                print(f"early stop at step {step}: all {len(evals)}/{len(evals)} replies exact-match and loss {loss_value:.4f} < {args.target_loss}")
                break

    elapsed = time.perf_counter() - start
    final_loss = losses[-1] if losses else initial_loss

    # ---------------------------------------------------------------- saving
    final_stats = weight_stats(model)
    print_weight_stats(final_stats, "PARAMETER VALUES AFTER TRAINING")

    final_eval = evaluate_pairs(model, tokenizer, TRAIN_DIALOGUES, verbose=False)
    final_exact = sum(r["exact_match"] for r in final_eval)

    print("\n" + "=" * 78)
    print("RESULT")
    print("=" * 78)
    print(f"steps run: {step}   stopped early: {stopped_early}   final loss: {final_loss:.5f}")
    print(f"wall time: {elapsed:.1f}s   per step: {1000 * elapsed / max(step, 1):.2f} ms")
    print(f"greedy exact match on training dialogues: {final_exact}/{len(final_eval)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out_path.with_name("vocab.json"))
    torch.save(
        {
            "config": asdict(cfg),
            "vocab": tokenizer.to_dict(),
            "state_dict": model.state_dict(),
            "step": step,
            "final_loss": final_loss,
            "elapsed_sec": elapsed,
            "seed": args.seed,
            "lr": args.lr,
            "stopped_early": stopped_early,
            "train_dialogues": TRAIN_DIALOGUES,
        },
        out_path,
    )
    print(f"saved checkpoint: {out_path}")

    history = {
        "config": asdict(cfg),
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "steps_requested": args.steps,
        "steps_run": step,
        "stopped_early": stopped_early,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "elapsed_sec": elapsed,
        "ms_per_step": 1000 * elapsed / max(step, 1),
        "eval_every": args.eval_every,
        "initial_weight_stats": initial_stats,
        "final_weight_stats": final_stats,
        "eval_points": eval_points,
        "losses": losses,
    }
    history_path = RUNS_DIR / "train_history_100k.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=1)
    print(f"saved history:    {history_path}")


if __name__ == "__main__":
    main()

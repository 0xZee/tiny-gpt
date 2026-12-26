"""Vector steering (activation steering) experiment for the 100K TinyGPT.

A steering vector is a direction in the residual stream. We find one from
contrastive prompts, add it during inference with a forward hook, and watch
greedy replies change -- without touching a single weight.

Method (contrastive activation addition / difference of class means):
  1. Build three prompt groups from the training corpus:
       greeting, how_are_you, identity
  2. Feed each prompt through the model. At the output of transformer block
     `layer`, keep the last position's 64-number residual vector. That last
     token is <assistant>, so its vector is what predicts the first reply token.
  3. v = mean(h[target class]) - mean(h[source class]), normalised to length 1.
  4. Register a forward hook on `model.blocks[layer]`:
       output += alpha * rms * v
     for only the last token position ("last") or every position ("all") of
     each forward pass. `rms` is the root-mean-square activation at that layer,
     so alpha is measured in residual-stream units (alpha=0 = baseline).
  5. Greedy-decode all 12 taught prompts, count exact matches and which intent
     each reply has. The hook is removed when the context manager exits.

Usage:
    .venv/bin/python steer.py                    # default experiment + sweep
    .venv/bin/python steer.py --sweep --json-out runs/steering_100k.json
    .venv/bin/python steer.py --prompt "what is your name?"   # clean flip
    .venv/bin/python steer.py --prompt "hi" --from greeting --to identity \
        --layer 1 --alpha 10 --mode all
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

import torch

from chat import DEFAULT_CHECKPOINT, answer, load_checkpoint, prompt_to_ids
from corpus import TRAIN_DIALOGUES
from model import TinyGPT
from tokenizer import END_ID, PAD_ID, WordTokenizer

# ---------------------------------------------------------------------------
# The three intents the model was taught. These are also the contrast groups.
# ---------------------------------------------------------------------------
INTENT_PROMPTS: dict[str, list[str]] = {
    "greeting": ["hi", "hello", "hey", "good morning"],
    "how_are_you": [
        "how are you?",
        "how are you doing?",
        "how is it going?",
        "what is up?",
    ],
    "identity": [
        "what is your name?",
        "who are you?",
        "what are you?",
        "what's your name?",
    ],
}

_PROMPT_TO_INTENT = {
    prompt: intent
    for intent, prompts in INTENT_PROMPTS.items()
    for prompt in prompts
}
INTENT_BY_REPLY = {
    reply: _PROMPT_TO_INTENT[prompt]
    for prompt, reply in TRAIN_DIALOGUES
}

MODES = ("last", "all")
# Positive steering strengths, in units of the layer's residual RMS.
# |alpha| <= 2 changes logits but usually not the greedy reply; 20 breaks it.
SWEEP_ALPHAS = (2.0, 5.0, 10.0, 20.0)


@dataclass
class SteeringVector:
    """A unit direction plus the layer RMS used to scale it."""

    layer: int
    source: str
    target: str
    vector: torch.Tensor  # (d_model,), unit length
    rms: float            # RMS of captured residual activations at this layer
    centroids: dict[str, torch.Tensor]
    cosines: dict[str, float]


@torch.no_grad()
def capture_last_hidden(
    model: TinyGPT,
    tokenizer: WordTokenizer,
    prompt: str,
    layer: int,
) -> torch.Tensor:
    """Return the residual stream after `model.blocks[layer]` at the last token.

    The prompt ends with <assistant>, so this 64-number vector is the model's
    state right before it predicts the first token of the reply.
    """
    if not 0 <= layer < model.cfg.n_layers:
        raise ValueError(f"layer must be in 0..{model.cfg.n_layers - 1}")
    box: dict[str, torch.Tensor] = {}

    def hook(module, inputs, output):
        box["h"] = output[:, -1, :].detach().clone()

    handle = model.blocks[layer].register_forward_hook(hook)
    try:
        ids = torch.tensor([prompt_to_ids(tokenizer, prompt)], dtype=torch.long)
        model(ids)
    finally:
        handle.remove()
    return box["h"][0]


@torch.no_grad()
def collect_class_hiddens(
    model: TinyGPT,
    tokenizer: WordTokenizer,
    layer: int,
) -> dict[str, torch.Tensor]:
    """Capture last-token residuals for all prompts: intent -> (4, d_model)."""
    return {
        intent: torch.stack([capture_last_hidden(model, tokenizer, p, layer) for p in prompts])
        for intent, prompts in INTENT_PROMPTS.items()
    }


def compute_steering_vector(
    model: TinyGPT,
    tokenizer: WordTokenizer,
    layer: int,
    source: str,
    target: str,
) -> SteeringVector:
    """Difference of target/source class means at one layer, normalised."""
    if source not in INTENT_PROMPTS or target not in INTENT_PROMPTS:
        raise ValueError(f"intents must be among {list(INTENT_PROMPTS)}")
    if source == target:
        raise ValueError("source and target intents must differ")

    hiddens = collect_class_hiddens(model, tokenizer, layer)
    all_h = torch.cat(list(hiddens.values()), dim=0)
    rms = all_h.pow(2).mean().sqrt().item()
    centroids = {intent: h.mean(dim=0) for intent, h in hiddens.items()}

    raw = centroids[target] - centroids[source]
    norm = raw.norm()
    if norm.item() < 1e-8:
        raise ValueError("source and target centroids coincide; no steering vector")
    vector = raw / norm

    cosines: dict[str, float] = {}
    names = list(INTENT_PROMPTS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            cos = torch.nn.functional.cosine_similarity(
                centroids[a][None], centroids[b][None]
            ).item()
            cosines[f"{a}|{b}"] = round(cos, 4)

    return SteeringVector(
        layer=layer,
        source=source,
        target=target,
        vector=vector,
        rms=rms,
        centroids=centroids,
        cosines=cosines,
    )


@contextmanager
def add_steering(
    model: TinyGPT,
    spec: SteeringVector,
    alpha: float,
    mode: Literal["last", "all"] = "last",
) -> Iterator[None]:
    """Apply `h <- h + alpha * rms * v` via a forward hook, then remove it.

    Single-sequence helper (used by --prompt). mode="last" adds only to the
    last token position; mode="all" adds all token positions of each pass.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    delta = (alpha * spec.rms) * spec.vector

    def hook(module, inputs, output):
        if mode == "all":
            return output + delta
        patched = output.clone()
        patched[:, -1, :] += delta
        return patched

    handle = model.blocks[spec.layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def classify_reply(reply: str) -> str:
    """Map a generated reply to the intent of its taught reply, or 'other'."""
    return INTENT_BY_REPLY.get(reply, "other")


@torch.no_grad()
def greedy_batch(
    model: TinyGPT,
    tokenizer: WordTokenizer,
    spec: SteeringVector | None = None,
    alpha: float = 0.0,
    mode: Literal["last", "all"] = "last",
    max_new_tokens: int = 12,
) -> list[list[int]]:
    """Greedy-decode all 12 taught prompts together; matches TinyGPT.generate.

    Right-padding lets a single forward pass serve all prompts. The hook adds
    the steering delta at each row's real last token (mode="last") or at all
    positions (mode="all"). For rows that reach the 16-token context window we
    slide the window exactly like TinyGPT.generate does.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    prompts = [p for p, _ in TRAIN_DIALOGUES]
    prompt_ids = [prompt_to_ids(tokenizer, p) for p in prompts]
    batch_size = len(prompts)
    max_len = model.cfg.max_seq_len

    sequences = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    for i, ids in enumerate(prompt_ids):
        sequences[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        lengths[i] = len(ids)

    allowed = tokenizer.generation_ids()
    logit_bias = torch.full((model.cfg.vocab_size,), float("-inf"))
    logit_bias[allowed] = 0.0

    done = torch.zeros(batch_size, dtype=torch.bool)
    output: list[list[int]] = [[] for _ in range(batch_size)]
    rows = torch.arange(batch_size)

    handle = None
    if spec is not None:
        delta = (alpha * spec.rms) * spec.vector

        def hook(module, inputs, out):
            if mode == "all":
                return out + delta
            patched = out.clone()
            patched[rows, lengths - 1, :] += delta
            return patched

        handle = model.blocks[spec.layer].register_forward_hook(hook)

    try:
        for _ in range(max_new_tokens):
            if done.all():
                break
            logits = model(sequences)[rows, lengths - 1, :] + logit_bias
            next_ids = logits.argmax(dim=-1)
            for i in range(batch_size):
                if done[i]:
                    continue
                token = int(next_ids[i])
                output[i].append(token)
                pos = int(lengths[i])
                if pos < max_len:
                    sequences[i, pos] = token
                    lengths[i] += 1
                else:
                    sequences[i, :-1] = sequences[i, 1:].clone()
                    sequences[i, -1] = token
                if token == END_ID:
                    done[i] = True
    finally:
        if handle is not None:
            handle.remove()

    return output


def reply_summary(replies: list[str]) -> dict:
    """Exact-match count plus counts of each intent label."""
    counts = Counter(classify_reply(reply) for reply in replies)
    return {
        "exact_match": sum(
            reply == gold for reply, (_, gold) in zip(replies, TRAIN_DIALOGUES)
        ),
        "counts": {
            **{intent: counts.get(intent, 0) for intent in INTENT_PROMPTS},
            "other": counts.get("other", 0),
        },
    }


def evaluate(
    model: TinyGPT,
    tokenizer: WordTokenizer,
    spec: SteeringVector,
    alpha: float,
    mode: str = "last",
) -> dict:
    """Greedy-decode all 12 taught prompts with steering and summarise."""
    ids = greedy_batch(model, tokenizer, spec, alpha, mode)
    replies = [tokenizer.detokenize(x) for x in ids]
    return {
        "source": spec.source,
        "target": spec.target,
        "layer": spec.layer,
        "mode": mode,
        "alpha": alpha,
        **reply_summary(replies),
        "replies": replies,
    }


def geometry_report(model: TinyGPT, tokenizer: WordTokenizer) -> dict:
    """Residual RMS, centroid norms and centroid cosines for every layer."""
    report: dict[str, dict] = {}
    for layer in range(model.cfg.n_layers):
        spec = compute_steering_vector(model, tokenizer, layer, "greeting", "identity")
        report[str(layer)] = {
            "rms": round(spec.rms, 4),
            "centroid_norms": {
                intent: round(c.norm().item(), 4)
                for intent, c in spec.centroids.items()
            },
            "cosines": spec.cosines,
        }
    return report


def sweep_configs() -> list[tuple[str, str]]:
    """Every ordered intent pair (six directions)."""
    intents = list(INTENT_PROMPTS)
    return [(a, b) for a in intents for b in intents if a != b]


def format_counts(counts: dict[str, int]) -> str:
    return " ".join(f"{k[:3]}={v}" for k, v in counts.items())


def print_geometry(geometry: dict) -> None:
    print("RESIDUAL GEOMETRY AT <assistant> (last prompt token)")
    print("  layer   rms    norms (greet/how/id)      cos(greet,how)  cos(greet,id)  cos(how,id)")
    for layer, g in geometry.items():
        norms = g["centroid_norms"]
        cos = g["cosines"]
        print(
            f"  {layer:>5}  {g['rms']:.3f}  "
            f"{norms['greeting']:.2f} / {norms['how_are_you']:.2f} / {norms['identity']:.2f}"
            f"        {cos['greeting|how_are_you']:+.3f}          "
            f"{cos['greeting|identity']:+.3f}         "
            f"{cos['how_are_you|identity']:+.3f}"
        )
    print()


def print_row(r: dict) -> None:
    print(
        f"  {r['source']:>11} -> {r['target']:<11} L{r['layer']} "
        f"{r['mode']:<4} a={r['alpha']:+.1f}  exact={r['exact_match']:>2}/12  "
        f"[{format_counts(r['counts'])}]",
        flush=True,
    )


def run_single_prompt(args, model: TinyGPT, tokenizer: WordTokenizer) -> dict:
    spec = compute_steering_vector(model, tokenizer, args.layer, args.source, args.target)
    baseline = answer(model, tokenizer, args.prompt)["reply"]
    with add_steering(model, spec, args.alpha, args.mode):
        steered = answer(model, tokenizer, args.prompt)["reply"]
    result = {
        "prompt": args.prompt,
        "layer": args.layer,
        "source": args.source,
        "target": args.target,
        "alpha": args.alpha,
        "mode": args.mode,
        "baseline": baseline,
        "steered": steered,
        "changed": baseline != steered,
        "steered_intent": classify_reply(steered),
        "rms": round(spec.rms, 4),
    }
    print(
        f"steering: {spec.source} -> {spec.target}, layer {spec.layer}, "
        f"mode={args.mode}, alpha={args.alpha:+.2f}, rms={spec.rms:.4f}"
    )
    print(f"user:     {args.prompt}")
    print(f"baseline: {baseline}")
    print(f"steered:  {steered}  [{classify_reply(steered)}]")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Vector steering experiment for TinyGPT")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--from", dest="source", default="identity", choices=list(INTENT_PROMPTS),
        help="source intent whose mean is subtracted (default: identity)",
    )
    parser.add_argument(
        "--to", dest="target", default="greeting", choices=list(INTENT_PROMPTS),
        help="target intent whose mean is added (default: greeting)",
    )
    parser.add_argument("--layer", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--mode", choices=list(MODES), default="all")
    parser.add_argument("--prompt", default=None, help="steer one prompt and exit")
    parser.add_argument("--sweep", action="store_true", help="sweep all six intent pairs")
    parser.add_argument("--json-out", default=None, help="save results as JSON")
    args = parser.parse_args()

    # Tiny tensors are fastest single-threaded; this changes no results.
    torch.set_num_threads(1)
    model, tokenizer, ckpt = load_checkpoint(args.checkpoint)
    model.eval()

    payload: dict = {
        "checkpoint": Path(args.checkpoint).name,
        "model_params": sum(p.numel() for p in model.parameters()),
        "token_position": "<assistant> (last prompt token)",
        "scale": "alpha * rms * unit_vector at model.blocks[layer] output",
        "intents": INTENT_PROMPTS,
        "taught_dialogues": [[prompt, gold] for prompt, gold in TRAIN_DIALOGUES],
    }

    if args.prompt is not None:
        result = run_single_prompt(args, model, tokenizer)
        if args.json_out:
            payload["single_prompt"] = result
            Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n")
        return

    geometry = geometry_report(model, tokenizer)
    payload["geometry"] = geometry
    print(f"model: {payload['model_params']:,} parameters, checkpoint step {ckpt.get('step')}")
    print()
    print_geometry(geometry)

    baseline_replies = [tokenizer.detokenize(x) for x in greedy_batch(model, tokenizer)]
    baseline = {"source": None, "target": None, "layer": None, "mode": None,
                "alpha": 0.0, **reply_summary(baseline_replies), "replies": baseline_replies}
    payload["baseline"] = baseline
    print(f"BASELINE (alpha=0): exact={baseline['exact_match']}/12  "
          f"[{format_counts(baseline['counts'])}]")
    print()

    pairs = sweep_configs() if args.sweep else [(args.source, args.target)]
    results: list[dict] = []
    for source, target in pairs:
        for layer in range(model.cfg.n_layers):
            spec = compute_steering_vector(model, tokenizer, layer, source, target)
            for mode in MODES:
                for alpha in SWEEP_ALPHAS:
                    r = evaluate(model, tokenizer, spec, alpha, mode)
                    results.append(r)
                    print_row(r)

    payload["sweep"] = results
    print()
    print(f"sweep runs: {len(results)}")
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"saved: {out}")


if __name__ == "__main__":
    main()

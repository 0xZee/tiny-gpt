"""Interactive terminal chat for the tiny 100K model.

Usage:
    .venv/bin/python talk.py                       # interactive chat (type /help)
    .venv/bin/python talk.py --prompt "hi"         # one-shot: prints just the reply
    printf "hi\nhow are you?\n" | .venv/bin/python talk.py   # piped conversation

In the interactive loop:
    type a prompt and press Enter
    /help                 show commands
    /prompts              list the 12 taught prompts and replies
    /tokens <text>        see how text becomes token ids (and where <unk> appears)
    /settings             show checkpoint and decoding settings
    /temp 0.8             set sampling temperature (0 = greedy)
    /topk 5               keep only the 5 most likely next tokens (/topk off disables)
    /seed 1               fix the random seed for sampling (/seed off disables)
    /greedy               back to deterministic decoding
    /quit                 exit
"""
from __future__ import annotations

import argparse
import sys

try:  # enables arrow keys and input history in the terminal
    import readline  # noqa: F401
except ImportError:
    pass

from chat import DEFAULT_CHECKPOINT, answer, load_checkpoint
from corpus import TRAIN_DIALOGUES
from tokenizer import ASSISTANT_ID, USER_ID, split_words

HELP_TEXT = """Commands:
  /help            show this help
  /prompts         list the 12 taught prompts and their replies
  /tokens <text>   show how <text> is tokenized (ids + tokens)
  /settings        show checkpoint and decoding settings
  /temp <x>        sampling temperature, e.g. /temp 0.8 (0 = greedy)
  /topk <n|off>    sample only from the n most likely tokens
  /seed <n|off>    fix (or release) the random seed for sampling
  /greedy          temperature 0, top_k off (deterministic)
  /quit            exit

Anything else you type is sent to the model as a prompt."""


class ChatSession:
    def __init__(
        self,
        model,
        tokenizer,
        ckpt: dict,
        temperature: float = 0.0,
        top_k: int | None = None,
        seed: int | None = None,
        max_new_tokens: int = 12,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.ckpt = ckpt
        self.temperature = temperature
        self.top_k = top_k
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self._taught = {tuple(tokenizer.encode(prompt)) for prompt, _ in TRAIN_DIALOGUES}

    def reply(self, prompt: str) -> dict:
        return answer(
            self.model,
            self.tokenizer,
            prompt,
            temperature=self.temperature,
            top_k=self.top_k,
            max_new_tokens=self.max_new_tokens,
            seed=self.seed,
        )

    def is_taught(self, prompt: str) -> bool:
        return tuple(self.tokenizer.encode(prompt)) in self._taught

    def settings_line(self) -> str:
        n_params = sum(p.numel() for p in self.model.parameters())
        step = self.ckpt.get("step", "?")
        loss = self.ckpt.get("final_loss", float("nan"))
        if self.temperature <= 0:
            decoding = "greedy (temperature=0)"
        else:
            decoding = f"temperature={self.temperature}"
        top_k = "off" if self.top_k is None else str(self.top_k)
        seed = "off (varies per call)" if self.seed is None else str(self.seed)
        return (
            f"checkpoint: {n_params:,} params, {step} training steps, final loss {loss:.4f}\n"
            f"decoding:   {decoding}, top_k={top_k}, seed={seed}, max_new_tokens={self.max_new_tokens}"
        )


def handle_command(session: ChatSession, line: str) -> bool:
    """Run a /command. Returns False when the chat should exit."""
    parts = line.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/quit", "/exit", "/q"):
        return False
    if cmd in ("/help", "/h", "/?"):
        print(HELP_TEXT)
    elif cmd == "/settings":
        print(session.settings_line())
    elif cmd == "/prompts":
        print("Taught dialogues (greedy replies):")
        for i, (prompt, reply) in enumerate(TRAIN_DIALOGUES, 1):
            print(f"  {i:>2}. {prompt:<22} -> {reply}")
    elif cmd == "/tokens":
        if not arg:
            print("usage: /tokens <text>")
        else:
            ids = [USER_ID] + session.tokenizer.encode(arg) + [ASSISTANT_ID]
            pieces = [session.tokenizer.itos[i] for i in ids]
            print(f"  text:   {arg}")
            print(f"  ids:    {ids}")
            print(f"  tokens: {' '.join(pieces)}")
            unknown = [w for w in split_words(arg) if w not in session.tokenizer.stoi]
            if unknown:
                print(f"  note:   {unknown} not in the vocabulary -> <unk> (id 1); the model cannot read them")
    elif cmd == "/temp":
        try:
            value = float(arg)
            if value < 0:
                raise ValueError
        except ValueError:
            print("usage: /temp 0.8   (0 = greedy)")
            return True
        session.temperature = value
        print(f"temperature = {value}" + ("  (greedy)" if value == 0 else ""))
    elif cmd == "/topk":
        if arg.lower() in ("off", "none"):
            session.top_k = None
        else:
            try:
                value = int(arg)
                if value <= 0:
                    raise ValueError
            except ValueError:
                print("usage: /topk 5   or   /topk off")
                return True
            session.top_k = value
        print(f"top_k = {session.top_k if session.top_k is not None else 'off'}")
    elif cmd == "/seed":
        if arg.lower() in ("off", "none"):
            session.seed = None
        else:
            try:
                session.seed = int(arg)
            except ValueError:
                print("usage: /seed 1   or   /seed off")
                return True
        print(f"seed = {session.seed if session.seed is not None else 'off'}")
    elif cmd == "/greedy":
        session.temperature = 0.0
        session.top_k = None
        print("decoding = greedy (temperature 0, top_k off)")
    else:
        print(f"unknown command {cmd!r} — type /help")
    return True


def run_repl(session: ChatSession) -> None:
    interactive = sys.stdin.isatty()
    if interactive:
        print("TinyGPT 100K chat — type a prompt and press Enter.")
        print("Commands: /help   /prompts   /tokens <text>   /settings   /quit")
        print()

    while True:
        try:
            if interactive:
                line = input("you> ")
            else:
                line = sys.stdin.readline()
                if line == "":
                    break
                line = line.rstrip("\n")
        except (EOFError, KeyboardInterrupt):
            if interactive:
                print()
            break

        text = line.strip()
        if not text:
            continue
        if text.startswith("/"):
            if not handle_command(session, text):
                break
            continue

        try:
            out = session.reply(text)
        except Exception as exc:  # keep a long chat alive even if one prompt fails
            print(f"error: {exc}")
            continue

        if interactive:
            print(f"tiny> {out['reply']}")
            if not session.is_taught(text):
                print("       (not a taught prompt — this is pattern-matching; see /prompts)")
        else:
            print(f"you: {text}")
            print(f"tiny> {out['reply']}")

    if interactive:
        print("bye!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive chat with the tiny 100K GPT")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--prompt", default=None, help="one-shot: ask this prompt, print only the reply, exit")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default)")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    args = parser.parse_args()

    try:
        model, tokenizer, ckpt = load_checkpoint(args.checkpoint)
    except FileNotFoundError:
        sys.exit(f"checkpoint not found: {args.checkpoint}\nRun `.venv/bin/python train.py` first.")

    session = ChatSession(
        model,
        tokenizer,
        ckpt,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
    )

    if args.prompt is not None:
        print(session.reply(args.prompt)["reply"])
        return

    run_repl(session)


if __name__ == "__main__":
    main()

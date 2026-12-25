"""Hand-written micro-corpus for the showcase.

Only three intents are taught:
  1. greeting        (hi / hello / hey / good morning)
  2. how-are-you     (how are you? / how is it going? / what is up?)
  3. name & identity (what is your name? / who are you? / what are you?)

Twelve prompt -> reply pairs. Each becomes a full dialogue:
    <user> PROMPT <assistant> REPLY <end>

The corpus is intentionally tiny: the point is to watch the whole LLM pipeline
learn a handful of patterns and then probe where it breaks.
"""

TRAIN_DIALOGUES: list[tuple[str, str]] = [
    # --- greetings ---------------------------------------------------------
    ("hi", "hello!"),
    ("hello", "hi there!"),
    ("hey", "good morning!"),
    ("good morning", "hello!"),
    # --- how are you -------------------------------------------------------
    ("how are you?", "i am fine, thanks!"),
    ("how are you doing?", "i am doing well!"),
    ("how is it going?", "i am good, thanks!"),
    ("what is up?", "i am fine, thanks!"),
    # --- name & identity ---------------------------------------------------
    ("what is your name?", "my name is tiny."),
    ("who are you?", "i am a tiny llm."),
    ("what are you?", "i am tiny."),
    ("what's your name?", "my name is tiny."),
]

# Not used for training. These probe memorization vs. generalization.
# (prompt, why it is interesting)
HELD_OUT_PROBES: list[tuple[str, str]] = [
    ("hey there", "unseen combination of words the model already knows"),
    ("hello there", "unseen combination of words the model already knows"),
    ("how are you today?", "'today' is not in the vocabulary -> <unk>"),
]

# Building and training a 100K-parameter LLM from scratch — full report

**Date:** 2026-12-25  
**Project:** `~/tiny-gpt`  
**Goal:** understand the complete process of making an LLM by building the smallest honest version: tokenizer → dataset → transformer → training → generation → evaluation. The model must answer 2–3 greetings/intents. Only the **100K-parameter** configuration was built (the earlier 2K/50K ideas were dropped).

**One-paragraph result.** We built a 98,448-parameter GPT-style transformer in PyTorch (CPU only), a word-level tokenizer with a 48-slot vocabulary, and a corpus of 12 dialogues covering greetings, "how are you", and name/identity questions. Training with AdamW on the full 12-example batch reduced cross-entropy loss from **3.9208 to 0.0049 in 100 optimizer steps**, taking **11.4 s of training time / 12.6 s wall clock including final evaluation** on a 4-core ARM CPU. The trained model greedily answers all **12/12 taught dialogues exactly** and handles the three intended intents. It is a memorizer, not a reasoner: held-out combinations of the same words are answered with taught replies chosen by pattern similarity, and the report shows where that breaks.

---

## Contents

1. [Goal and scope](#1-goal-and-scope)
2. [Environment and setup](#2-environment-and-setup)
3. [Step 1 — Tokenizer](#3-step-1--tokenizer)
4. [Step 2 — Turning dialogues into training data](#4-step-2--turning-dialogues-into-training-data)
5. [Step 3 — The model](#5-step-3--the-model)
6. [What are parameters, and are they between 0 and 1?](#6-what-are-parameters-and-are-they-between-0-and-1)
7. [Step 4 — Training](#7-step-4--training)
8. [Step 5 — Generation and results](#8-step-5--generation-and-results)
9. [Limits, lessons and next experiments](#9-limits-lessons-and-next-experiments)
10. [Files, logs and how to reproduce](#10-files-logs-and-how-to-reproduce)

---

## 1. Goal and scope

We wanted to see every piece of an LLM pipeline, not use a library that hides it:

| Piece | Our choice |
|---|---|
| Tokenizer | Own word-level tokenizer built from the corpus, 48 slots (37 used) |
| Data | 12 hand-written prompt → reply dialogues in a chat format |
| Model | GPT-style causal transformer, 3 blocks, 64-wide, 4 heads, MLP 112 |
| Objective | Next-token prediction, scored only on reply tokens |
| Optimizer | AdamW, full batch, 100 steps (early stop) |
| Generation | Greedy argmax and temperature / top-k sampling, stop at `<end>` |
| Showcase | 3 intents: greeting, how-are-you, name/identity |

**Deliberately out of scope:** reasoning, facts, multi-turn chat, long context, subword tokenization. We want the *process* to be transparent and small enough to read in one sitting.

The only model preset in `config.py` is `CONFIG_100K`: **98,448 parameters** (budget 100,000).

---

## 2. Environment and setup

Created a local virtual environment and installed CPU-only PyTorch into it:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# requirements.txt contains:
#   --extra-index-url https://download.pytorch.org/whl/cpu
#   torch==2.16.0+cpu
#   numpy==2.5.5
```

Measured environment:

| Item | Value |
|---|---|
| Python | 3.13.5 |
| PyTorch | 2.16.0+cpu (no CUDA needed) |
| NumPy | 2.5.5 |
| CPU | 4-core ARM Cortex-A72, `torch.get_num_threads() == 4` |
| `.venv` size | ~900 MB |
| Checkpoint size | ~404 KB (`checkpoints/tinygpt_100k.pt`; weights are ~394 KB of float32) |

Everything runs on CPU. No data download is needed; the corpus is hand-written in `corpus.py`.

---

## 3. Step 1 — Tokenizer

The model only understands integers, so text must become token ids. The tokenizer lives in `tokenizer.py`.

### 3.1 Normalization rules

`normalize()` does three simple things:

1. lowercase everything;
2. turn apostrophes into word breaks (`what's` → `what s`);
3. put spaces around `! ? . ,` so punctuation becomes its own token.

Examples:

```text
"what's your name?"  ->  ["what", "s", "your", "name", "?"]
"good morning!"      ->  ["good", "morning", "!"]
```

### 3.2 Vocabulary

Fixed vocabulary size is **48 slots**:

- ids 0–4 are special tokens: `<pad>` (0), `<unk>` (1), `<user>` (2), `<assistant>` (3), `<end>` (4)
- ids 5–8 are punctuation: `!` `,` `.` `?`
- ids 9–36 are the 28 words used in the corpus, sorted alphabetically
- ids 37–47 are 11 reserved `<reserved_i>` padding slots

All 37 used tokens (from the actual `python tokenizer.py` run):

```text
 0 <pad>     1 <unk>    2 <user>   3 <assistant>  4 <end>
 5 !         6 ,        7 .        8 ?
 9 a        10 am      11 are     12 doing       13 fine
14 going    15 good    16 hello   17 hey         18 hi
19 how      20 i       21 is      22 it          23 llm
24 morning  25 my      26 name    27 s           28 thanks
29 there    30 tiny    31 up      32 well        33 what
34 who      35 you     36 your
```

Why 48 instead of 37? The unused slots cost only `11 × 64 = 704` parameters (token embedding is tied with the output head), and real models also round vocabulary sizes to tidy multiples.

Encoding examples from the actual run:

```text
<user> hi <assistant>        ->  [2, 18, 3]
hello ! <end>                ->  [16, 5, 4]
encode('hey stranger')       ->  [17, 1]        # 'stranger' -> <unk>
encode('how are you today?') ->  [19, 11, 35, 1, 8]   # 'today' -> <unk>
```

`decode_ids()` shows special tokens; `detokenize()` turns ids back into readable text such as `i am fine, thanks!` and stops at `<end>`.

### 3.3 Why not BPE, and what BPE does

Real GPT models use BPE (byte-pair encoding) or similar subword tokenizers with ~50,000–150,000 tokens. A 50,000-token vocabulary with our 64-wide embeddings would need `50,000 × 64 = 3,200,000` parameters in the embedding table alone — 32× our whole budget. So we use whole words. The cost is that any new word becomes `<unk>`; the model cannot read it.

To still understand what BPE does, `tokenizer.py` contains a 30-line `bpe_demo()` that learns 8 merges on the same corpus, starting from characters:

```text
step  pair         new piece    count
   1  i+n          in              11
   2  a+m          am              10
   3  i+</w>       i</w>            8
   4  ?+</w>       ?</w>            8
   5  !+</w>       !</w>            8
   6  h+a          ha               7
   7  y+o          yo               6
   8  yo+u         you              6
```

BPE repeatedly glues the most frequent adjacent pair into a new token; frequent words become single pieces and rare words are split into pieces. Real tokenizers do exactly this on huge text. It gives better coverage of unseen words and shorter sequences, at the price of a much bigger vocabulary. Our 100K budget cannot afford it.

The tokenizer is saved inside the checkpoint (and as `checkpoints/vocab.json`) so inference always uses the exact same id mapping as training. A mismatch between tokenizer and model is a classic real-world bug.

---

## 4. Step 2 — Turning dialogues into training data

### 4.1 The corpus (`corpus.py`)

Twelve prompt → reply pairs across three intents:

| Intent | Prompts | Replies |
|---|---|---|
| Greeting | `hi`, `hello`, `hey`, `good morning` | `hello!`, `hi there!`, `good morning!`, `hello!` |
| How are you | `how are you?`, `how are you doing?`, `how is it going?`, `what is up?` | `i am fine, thanks!`, `i am doing well!`, `i am good, thanks!`, `i am fine, thanks!` |
| Name / identity | `what is your name?`, `who are you?`, `what are you?`, `what's your name?` | `my name is tiny.`, `i am a tiny llm.`, `i am tiny.`, `my name is tiny.` |

Each pair is assembled into a chat-formatted dialogue with special tokens:

```text
<user> PROMPT <assistant> REPLY <end>
```

Example: `<user> hi <assistant> hello ! <end>`

### 4.2 Next-token inputs and targets (`dataset.py`)

A language model is trained to predict the next token at every position. We shift the full dialogue by one:

- `x[i]` = token at position `i` (what the model reads)
- `y[i]` = token at position `i+1` (what it must predict)
- `mask[i]` = 1 only when `y[i]` belongs to the reply (from the first reply token through `<end>`)

Worked example for `<user> hi <assistant> hello ! <end>`:

| pos | x (input to model) | y (target) | mask | meaning |
|---:|---|---|---:|---|
| 0 | `<user>` | `hi` | 0 | prompt token: not scored |
| 1 | `hi` | `<assistant>` | 0 | prompt token: not scored |
| 2 | `<assistant>` | `hello` | 1 | predict first reply token |
| 3 | `hello` | `!` | 1 | predict punctuation |
| 4 | `!` | `<end>` | 1 | learn when to stop |
| 5–15 | `<pad>` | ignored (`-100`) | 0 | padding |

Positions where `mask == 0` get target `-100` and are ignored by `torch.nn.functional.cross_entropy(..., ignore_index=-100)`.

A longer example, `prompt: 'how are you?'  reply: 'i am fine, thanks!'`, from `python dataset.py`:

```text
pos     0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
x      <user> how are you ? <assistant> i am fine , thanks ! <pad> ...
y        -   -   -   -   - i am fine , thanks ! <end>   - ...
mask    0  0  0  0  0  1  1  1  1  1  1  1  0  0  0  0
```

Dataset statistics:

| Item | Value |
|---|---|
| Dialogues | 12 |
| Tensor shapes | `X: (12, 16)`, `Y: (12, 16)` |
| Full dialogue token lengths | 6 to 14 (fits `max_seq_len = 16`) |
| Reply target tokens scored per step | **65** (out of 192 input positions) |
| Padding token | `<pad>` id 0 |
| Ignored target value | -100 |

### 4.3 Why score only the reply?

We want the model to spend its small capacity on producing answers, not on reproducing the user's question. In the real world this resembles the *instruction-tuning / SFT* stage (pretrain on all text, then train on prompt → response pairs, often masking the prompt). Our whole run is one tiny supervised next-token task on the 12 dialogues. The loss and architecture are the same as pretraining; only the data scale and masking differ.

---

## 5. Step 3 — The model

`model.py` defines `TinyGPT`. It is a standard decoder-only transformer (`GPT`-style) with pre-LayerNorm blocks and a tied output head.

### 5.1 Data flow and tensor shapes

```text
x: token ids                         (B, 16)
  -> token embedding lookup           (B, 16, 64)
  -> + position embedding             (B, 16, 64)
  -> Block 1 (attention + MLP)        (B, 16, 64)
  -> Block 2                          (B, 16, 64)
  -> Block 3                          (B, 16, 64)
  -> final LayerNorm                  (B, 16, 64)
  -> tied output head: h @ Eᵀ         (B, 16, 48)   logits
  -> softmax over last dim            (B, 16, 48)   probabilities in [0, 1]
```

For a single "hi" prompt the sequence is `[<user>, hi, <assistant>]` → shape `(1, 3, 64)` before the head; for training the batch is `(12, 16)`. A forward pass test in `model.py` confirmed `(1, 16)` input → `(1, 16, 48)` logits.

### 5.2 Embeddings

- **Token embedding** `E` has shape `48 × 64`. Token id 18 (`hi`) simply picks row 18: a learned 64-number vector. Initially random `N(0, 0.02)`.
- **Position embedding** `P` has shape `16 × 64`, one learned vector per position 0–15, added to the token vector. Without it, attention would see "hi hello" and "hello hi" as the same bag of tokens. Real modern LLMs often use rotary position encodings (RoPE); learned absolute positions are the simplest thing that works for a 16-token context.

### 5.3 Causal self-attention

For each token, three linear projections produce three 64-dim vectors:

- **Query (Q)**: "what am I looking for?"
- **Key (K)**: "what do I offer to later tokens?"
- **Value (V)**: "what information do I pass along if selected?"

Then:

1. Split each into 4 heads of 16 dimensions, so the model can look for 4 different kinds of relationships in parallel.
2. Score every position against every earlier position: `scores = Q · Kᵀ / sqrt(16)`. Shape `(B, 4, 16, 16)`.
3. **Causal mask:** positions above the diagonal are set to `-inf`, so token `t` cannot see tokens after `t`. This is essential: at generation time the future does not exist yet.
4. Softmax over the last dimension turns each row of scores into **attention weights between 0 and 1 that sum to 1**.
5. Output = weights × V, concatenate the 4 heads back to 64 dims, and apply a final output projection `O`.

`x = x + Attention(LayerNorm(x))`: the `+` is a residual connection, letting gradients and original information flow around the block.

### 5.4 MLP and LayerNorm

- **MLP** (per position, no mixing across tokens): `64 → 112 → GELU → 64`. Another residual: `x = x + MLP(LayerNorm(x))`.
- **LayerNorm** standardizes each token's 64-number vector to zero mean and unit variance, then applies a learned scale (initialized 1) and shift (initialized 0). It keeps activations well-scaled during training. Each LayerNorm has `64 + 64 = 128` parameters.
- Three identical blocks are stacked; each is a chance to move information between positions and transform it.

### 5.5 Output head, weight tying, softmax

After the final LayerNorm, hidden vector `h` (64 numbers) is multiplied by the transpose of the token embedding matrix `E`: 48 dot products → 48 logits. Softmax converts logits to probabilities over the next token.

**Weight tying:** the output head uses the same `48 × 64` matrix as the input embedding (`lm_head.weight = tok_emb.weight`). This saves a separate 3,072-parameter output matrix and pushes tokens with similar roles toward similar input/output vectors. GPT-2 and many later models tie weights the same way.

### 5.6 Configuration and exact parameter count

`config.py` defines a single preset:

| Hyperparameter | Value |
|---|---|
| `vocab_size` (V) | 48 |
| `max_seq_len` (T) | 16 |
| `d_model` (D) | 64 |
| `n_layers` (L) | 3 |
| `n_heads` | 4 (head dim = 16) |
| `mlp_hidden` (M) | 112 |
| Budget | 100,000 |

Closed-form count:

```text
P = V·D + T·D + 2D + L · (4D² + 2DM + M + 9D)
    token   pos   final    per block: attention + MLP + LN/bias terms
```

Actual breakdown verified by `model.py` (which asserts the formula equals the real count and is ≤ 100,000):

| Piece | Shape / formula | Parameters |
|---|---|---:|
| Token embedding (tied with output head) | 48 × 64 | 3,072 |
| Position embedding | 16 × 64 | 1,024 |
| LayerNorms per block (2) | 2 × (64 + 64) | 256 |
| Attention per block (Q, K, V, O projections, each 64×64 + bias) | 4 × (4,096 + 64) | 16,640 |
| MLP per block | (64×112 + 112) + (112×64 + 64) = 7,280 + 7,232 | 14,512 |
| **One block total** | 256 + 16,640 + 14,512 | **31,408** |
| 3 blocks | 3 × 31,408 | 94,224 |
| Final LayerNorm | 64 + 64 | 128 |
| **Total** | 3,072 + 1,024 + 94,224 + 128 | **98,448** |

**98,448 parameters** = 1,552 under the 100,000 budget. In float32: `98,448 × 4 = 393,792` bytes (~394 KB). The optimizer temporarily holds gradients and Adam states, roughly 4× that during training.

### 5.7 Initialization

Before training, every parameter is set deliberately (`_init_weights` in `model.py`):

- all Linear weights and both embeddings: normal distribution, mean 0, std **0.02**;
- linear biases: 0;
- LayerNorm scales: 1; LayerNorm shifts: 0.

With small random weights, the initial logits are near zero, so the model's first guess is close to uniform over the 48 slots. Uniform guessing would give cross-entropy `ln(48) = 3.8712`; the measured initial loss was **3.9208**.

---

## 6. What are parameters, and are they between 0 and 1?

**No — parameters are not restricted to 0–1.** They are ordinary signed real numbers and can be negative or greater than 1.

A *parameter* is a number stored inside the model and updated by training: entries of the embedding tables, attention weight matrices, MLP matrices, biases, and LayerNorm scales/shifts. There are 98,448 of them. Only the two things below are 0–1 values, and both are **computed at runtime** and thrown away afterwards:

1. **attention weights** after softmax over keys (each row sums to 1);
2. **next-token probabilities** after softmax over the 48 vocabulary logits (sum to 1).

The raw logits before softmax, and all parameters, are unbounded real numbers.

### 6.1 Measured parameter values before and after training

From the actual `train.py` run (fractions are of each group's parameters):

**Before training (initialization):**

| Group | Count | Min | Max | Mean | Std | In [0, 1] | < 0 | > 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL PARAMETERS | 98,448 | -0.088 | 1.000 | 0.005 | 0.070 | 51.1% | 48.9% | 0.0% |
| token embedding (tied) | 3,072 | -0.070 | 0.068 | 0.000 | 0.020 | 50.9% | 49.1% | 0.0% |
| position embedding | 1,024 | -0.070 | 0.067 | 0.000 | 0.020 | 51.4% | 48.6% | 0.0% |
| LayerNorm scales/biases | 896 | 0.000 | 1.000 | 0.500 | 0.500 | 100.0% | 0.0% | 0.0% |
| attention (Q, K, V, O) | 49,920 | -0.088 | 0.097 | 0.000 | 0.020 | 50.8% | 49.2% | 0.0% |
| MLP | 43,536 | -0.076 | 0.085 | -0.000 | 0.020 | 50.5% | 49.5% | 0.0% |

**After 100 training steps:**

| Group | Count | Min | Max | Mean | Std | In [0, 1] | < 0 | > 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL PARAMETERS | 98,448 | -0.212 | 1.181 | 0.005 | 0.078 | 49.8% | 50.0% | 0.3% |
| token embedding (tied) | 3,072 | -0.212 | 0.226 | -0.001 | 0.097 | 49.8% | 50.2% | 0.0% |
| position embedding | 1,024 | -0.097 | 0.102 | 0.001 | 0.027 | 51.3% | 48.7% | 0.0% |
| LayerNorm scales/biases | 896 | -0.174 | 1.181 | 0.513 | 0.515 | 46.7% | 24.1% | 29.2% |
| attention (Q, K, V, O) | 49,920 | -0.135 | 0.157 | 0.000 | 0.032 | 49.7% | 50.3% | 0.0% |
| MLP | 43,536 | -0.137 | 0.145 | -0.000 | 0.033 | 49.8% | 50.2% | 0.0% |

What to read from this:

- After training, the overall range is **-0.212 to 1.181** — both negative values and values above 1 exist. Percentages add to ~100% after rounding.
- About half of all parameters are negative. The roughly 50% figure for "in [0, 1]" is just where the symmetric distribution around 0 happens to fall; it is **not** a constraint. Longer training would keep spreading values.
- LayerNorm makes the clearest case: weights start at exactly 1 and biases at 0, but after training some LayerNorm scales grew to **1.181** (29.2% of LayerNorm values are now above 1) while some biases became negative (down to **-0.174**).
- Attention and MLP weights grew from std 0.020 to 0.032 / 0.033; embeddings from 0.020 to 0.097. AdamW's weight decay gently shrinks weights, but nothing clamps their range.
- If you want a value forced into [0, 1], you would have to apply a sigmoid or similar at runtime; we do not do that to parameters.

### 6.2 What *is* between 0 and 1: softmax outputs

A token-by-token greedy generation for prompt `hi` (this is the model actually answering). At each step we show the top 3 probabilities over the 33 allowed next tokens (all used tokens except `<pad>`, `<unk>`, `<user>`, `<assistant>`):

| Step | Input so far (after `<assistant>`) | Top 3 next tokens (probability) | Sum of all allowed probabilities |
|---:|---|---|---:|
| 0 | *(nothing yet)* | `hello` 0.9948, `!` 0.0007, `my` 0.0007 | 1.000000 |
| 1 | `hello` | `!` 0.9967, `<end>` 0.0008, `thanks` 0.0005 | 1.000000 |
| 2 | `hello !` | `<end>` 0.9970, `!` 0.0012, `tiny` 0.0003 | 1.000000 |

Result: `hello!` followed by `<end>`. These probabilities are **activations produced by softmax** from the logits; they are not stored parameters. The same is true of attention weights, which are also softmax outputs in the 0–1 range.

| Concept | Range | When does it exist? | Example |
|---|---|---|---|
| Parameters (weights, biases, embeddings, LayerNorm scales) | Unbounded reals, negative allowed; learned | Stored in checkpoint | embedding entry `-0.212`, LayerNorm scale `1.181` |
| Logits | Unbounded reals | Computed per forward pass | raw score for each of 48 tokens |
| Softmax outputs (attention weights, token probabilities) | 0 to 1, sum to 1 | Computed per forward pass, then discarded | `hello` 0.9948 at step 0 |

---

## 7. Step 4 — Training

### 7.1 Loss

For every scored reply token position, the model outputs a probability distribution over 48 tokens. Cross-entropy loss for one position is

```text
loss = -log(probability assigned to the correct next token)
```

and the reported loss is the average over the **65 reply targets** in the batch.

- If the correct token has probability 1.0 → loss 0 (no surprise).
- If the model spreads probability uniformly over 48 tokens → loss `ln(48) = 3.87`.
- Prompt-token targets have `y = -100` and are skipped.

Backpropagation (`loss.backward()`) computes, for every one of the 98,448 parameters, a gradient saying how changing it would change the loss. AdamW then moves each parameter a small step in the downhill direction.

### 7.2 Training setup

| Setting | Value |
|---|---|
| Batch | All 12 examples at once (full batch), `X: (12, 16)`, 65 scored targets |
| Optimizer | AdamW, learning rate `3e-3`, weight decay `0.01` |
| Gradient clipping | global L2 norm clipped to 1.0 |
| Seed | 1337 (Python + PyTorch) for reproducibility |
| Max steps | 4,000 (never reached) |
| Evaluation | every 100 steps: greedy exact match on the 12 training dialogues |
| Early stop | all 12 replies exact-match **and** loss < 0.02 |
| Initial loss | 3.9208 (uniform guess would be 3.8712) |
| Steps actually run | **100** |
| Final loss | **0.0049** |
| Training time | **11.4 s** for 100 optimizer steps; **12.6 s** wall clock including the final evaluation |
| Per step | ~0.114 s (4-core ARM Cortex-A72, PyTorch CPU, 4 threads) |

No shuffle is needed for full-batch training, and there is no dropout. The plan estimated "minutes"; reality was **~13 seconds** on this machine. Training is cheap because there are only 65 scored tokens per step and 98K parameters.

### 7.3 Loss curve

Loss recorded at selected steps (the loss recorded at step `s` is computed *before* that step's update, so step 1 equals the initial loss):

| Step | Loss | Step | Loss | Step | Loss |
|---:|---:|---:|---:|---:|---:|
| 0 | 3.9208 | 20 | 0.8206 | 60 | 0.0118 |
| 1 | 3.9208 | 25 | 0.4556 | 70 | 0.0083 |
| 2 | 3.4600 | 30 | 0.2268 | 80 | 0.0066 |
| 3 | 3.2676 | 40 | 0.0570 | 90 | 0.0056 |
| 4 | 3.3255 | 50 | 0.0213 | 100 | 0.0049 |
| 5 | 2.8785 | 50 | 0.0213 | 90 | 0.0056 |
| 8 | 2.4059 | 60 | 0.0118 | 100 | 0.0049 |
| 10 | 2.1087 | 70 | 0.0083 | | |
| 15 | 1.3859 | 80 | 0.0066 | | |

ASCII plot of all 100 recorded losses (step 0–100, every step plotted):

```text
loss
4.0 | **
3.6 |  *
3.3 |   **
2.9 |    **
2.5 |     **
2.2 |       *
1.8 |        **
1.5 |          *
1.1 |           ***
0.7 |              **
0.4 |                ******
0.0 |                     ************************************************
    +----------------------------------------------------------------
     0     10    20    30    40    50    60    70    80    90    100
```

The model drops from confusion (≈3.9) to near-certainty (≈0.005) within 100 full-batch steps. Tiny losses are expected: 98,448 parameters easily memorize 65 target tokens. This is deliberate overfitting — the goal is a working showcase, not generalization.

Actual end of the training log:

```text
step   100   loss 0.0049   grad_norm 0.012   elapsed   11.4s
step   100   [eval] greedy exact match on 12 dialogues: 12/12
early stop at step 100: all 12/12 replies exact-match and loss 0.0049 < 0.02
...
steps run: 100   stopped early: True   final loss: 0.00487
wall time: 12.6s   per step: 125.88 ms     # includes evaluation; training-only ≈114 ms/step
greedy exact match on training dialogues: 12/12
saved checkpoint: ~/tiny-gpt/checkpoints/tinygpt_100k.pt
saved history:    ~/tiny-gpt/runs/train_history_100k.json
```

---

## 8. Step 5 — Generation and results

### 8.1 How generation works

Given a prompt such as `how are you?`, we build `<user> how are you ? <assistant>` and run the model to get probabilities for the next token at the last position. We choose one token, append it, and repeat until `<end>` or a 12-token limit. During generation, ids the model should never emit (`<pad>`, `<unk>`, `<user>`, `<assistant>`, reserved slots) are masked to `-inf`; choosing is over the 33 allowed tokens.

- **Greedy (`temperature=0`)**: always take the highest-probability token. Deterministic.
- **Sampling (`temperature>0`)**: divide logits by temperature before softmax. Higher temperature flattens the distribution; optional `top_k` keeps only the k most likely tokens. This is how one model can give varied answers.

### 8.2 Greedy answers on the 12 taught dialogues

From `runs/eval_100k.log` (and reproducible with `python chat.py`):

| # | User prompt | Model reply | Gold reply | Match |
|---:|---|---|---|:---:|
| 1 | `hi` | `hello!` | `hello!` | OK |
| 2 | `hello` | `hi there!` | `hi there!` | OK |
| 3 | `hey` | `good morning!` | `good morning!` | OK |
| 4 | `good morning` | `hello!` | `hello!` | OK |
| 5 | `how are you?` | `i am fine, thanks!` | `i am fine, thanks!` | OK |
| 6 | `how are you doing?` | `i am doing well!` | `i am doing well!` | OK |
| 7 | `how is it going?` | `i am good, thanks!` | `i am good, thanks!` | OK |
| 8 | `what is up?` | `i am fine, thanks!` | `i am fine, thanks!` | OK |
| 9 | `what is your name?` | `my name is tiny.` | `my name is tiny.` | OK |
| 10 | `who are you?` | `i am a tiny llm.` | `i am a tiny llm.` | OK |
| 11 | `what are you?` | `i am tiny.` | `i am tiny.` | OK |
| 12 | `what's your name?` | `my name is tiny.` | `my name is tiny.` | OK |

**Exact match: 12/12.** Every generated reply ended with `<end>`. The tokenizer split `what's` into `what` + `s`, so prompt 12 is really the sequence `what s your name ?`; the model still matched it because it saw those tokens.

### 8.3 Next-token probabilities after `<assistant>`

Greedy's first-token distribution for three prompts (actual output of `chat.py`; only allowed tokens, probabilities between 0 and 1):

| Prompt | Top probabilities for the first reply token |
|---|---|
| `hi` | `hello`: 0.995, `!`: 0.001, `my`: 0.001, `there`: 0.001, `good`: 0.000 |
| `how are you?` | `i`: 0.997, `am`: 0.001, `!`: 0.000, `good`: 0.000, `.`: 0.000 |
| `who are you?` | `i`: 0.997, `am`: 0.001, `my`: 0.001, `.`: 0.000, `good`: 0.000 |

The distribution is extremely peaked: after training, the model is ~99.5–99.7% sure of the first reply token for taught prompts.

### 8.4 Temperature sampling

Sampling with `temperature=0.8`, `top_k=5`, seeds 1, 2, 3 produced the same answer every time for these prompts:

```text
'hi'            -> ['hello!', 'hello!', 'hello!']
'how are you?'  -> ['i am fine, thanks!', 'i am fine, thanks!', 'i am fine, thanks!']
'who are you?'  -> ['i am a tiny llm.', 'i am a tiny llm.', 'i am a tiny llm.']
```

That is expected: the correct token has probability > 0.99, so even flattened by temperature 0.8 it dominates. Sampling only shows variety when the model is uncertain. Pushing temperature to 3.0 (no top-k, seeds 1–5, prompt `hi`) eventually flattens the distribution enough to leave the taught path:

```text
seed 1: hello well! my a up
seed 2: tiny your are!
seed 3: well tiny!
seed 4: fine you hello morning! well who are am hello!!
seed 5: hello tiny.
```

These are mostly grammatical nonsense stitched from learned tokens — a clear illustration that high temperature increases diversity by making the model less reliable, and that with so few parameters the model has no robust backup patterns.

### 8.5 Held-out probes — does it generalize?

These prompts were never trained; all were encoded with the same tokenizer and greedy-decoded. Result from `runs/eval_100k.log`:

| Held-out prompt | Encoded tokens | Model reply | Ended with `<end>`? | Note |
|---|---|---|:---:|---|
| `hey there` | `hey`, `there` | `good morning!` | yes | both words are known: `hey` appears in training; `there` appears in the taught reply `hi there!`. The model followed the taught reply for `hey` and ignored `there`. |
| `hello there` | `hello`, `there` | `hello!` | yes | `hello` was taught to answer `hi there!`, yet this unseen combination returns `hello!` (the reply taught for `hi` and `good morning`). It picks some taught greeting reply, not a composed one. |
| `how are you today?` | `how`, `are`, `you`, `<unk>`, `?` | `i am doing well!` | yes | `today` is unknown (`<unk>` — the model has no idea what it means). The output is a plausible reply, but it is the reply taught for `how are you doing?`, not proof of understanding. |

Interpretation, honestly:

- The model does **not** understand "there" or "today"; it has no compositional semantics at this scale and data size.
- It looks like it generalizes on `how are you today?` only because the answer is a taught reply for a similar known pattern. The model's output on `hello there` differs from what it was taught for `hello`, confirming answers are chosen by surface pattern similarity, not meaning.
- These prompts were never trained, so exact-match scoring does not directly apply; "correctness" here is subjective. Treat the outputs as qualitative evidence of brittle pattern matching, not generalization or comprehension — the model simply selects a taught reply that best fits the surface form of the prompt.
- Every probe still produced a well-formed reply ending in `<end>`. The `<unk>` token did not crash or derail it.

---

## 9. Limits, lessons and next experiments

### 9.1 What this tiny model can and cannot do

**Can do (showcase achieved):**

- answer all 12 taught prompts across 3 intents, exactly, with correct punctuation and stopping;
- respond sensibly to all three target areas: greeting, how-are-you, name/identity;
- run end-to-end from raw text to generated text with our own tokenizer, data code, transformer, loss, optimizer and sampler;
- train from scratch in seconds on CPU.

**Cannot do:**

- understand or reason about anything;
- handle words not in the 48-slot vocabulary (they become `<unk>`);
- reliably handle paraphrases, new word combinations, typos, capitalization, multi-turn context, or topics outside the 12 dialogues;
- learn grammar or world knowledge — it reproduces 12 memorized sequences, and little else.

### 9.2 What is the same as a real LLM, and what differs

The **mechanism** is real: tokenize text → integer ids; embed tokens + positions; stack causal self-attention + MLP blocks with residual connections and LayerNorm; predict next-token logits with a tied output head; train with cross-entropy and AdamW; generate autoregressively, stopping at an end token; use chat-format special tokens and mask the prompt in the loss. GPT-style assistants do the same loop.

| Aspect | This showcase | GPT-3-class model (approx.) |
|---|---|---|
| Parameters | 98,448 (~394 KB fp32) | 175,000,000,000 (~700 GB fp16) — about **1.8 million times** more |
| Depth / width | 3 layers, d_model 64 | 96 layers, d_model 12,288 |
| Heads | 4 | 96 |
| Vocabulary | 48 whole-word slots | 50,257 subword pieces (BPE) |
| Context length | 16 tokens | 2,048 tokens |
| Training data | 12 dialogues, ~200 tokens, 65 scored reply targets | hundreds of billions of tokens |
| Position encoding | learned absolute embeddings | learned (GPT-3); modern models often RoPE |
| Training compute | ~13 seconds, 4-core ARM CPU | thousands of GPU-years |
| Training objective | next-token cross-entropy, reply-only mask | next-token cross-entropy on all pretraining text, then instruction tuning |
| Behavior | memorizes 12 replies | broad language abilities (with its own failure modes) |

So the architecture and training recipe are the same family; the difference is **scale**: data, parameters and compute, by millions.

### 9.3 Why the answer to "train in minutes?" is yes — and where time would actually go

The whole training took **11.4 s** of optimizer steps (12.6 s including final evaluation). The toy corpus and 98K model are tiny. If we scaled data or parameters, time would grow roughly with `parameters × tokens`; e.g., a 10× bigger model and 100× more data would be far more than minutes on this CPU. The showcase's value is seeing the process, not achieving capability.

### 9.4 Possible next experiments

1. **Remove one dialogue from training** and test it: see whether the model guesses a related taught reply or fails.
2. **Add new intents** (e.g., `goodbye`, `thanks`) and more phrasings; more data with the same 100K model makes generalization even less likely; see how much data helps.
3. **Retrain without early stopping** to watch the loss go lower and weights spread further; inspect weight statistics again.
4. **Try the toy BPE tokenizer** for the corpus and compare vocabulary size, sequence lengths and parameter cost.
5. **Scale the same code** (change `d_model`, `n_layers`, vocabulary, data) while watching the parameter count formula; compare where the budget goes.
6. **Inspect attention weights** on a prompt to see which earlier tokens a reply attends to.
7. **Try more temperatures/top-k** and a repetition penalty to see how sampling changes answers.

---

## 10. Files, logs and how to reproduce

### 10.1 Project files

| File | Role |
|---|---|
| `config.py` | Single 100K preset; expected-parameter formula; paths |
| `corpus.py` | 12 training dialogues, 3 held-out probes |
| `tokenizer.py` | `WordTokenizer` (normalize, build, encode/decode, detokenize, save/load) + `bpe_demo()` |
| `dataset.py` | Builds shifted `x`, masked `y`, reply mask; worked-example table |
| `model.py` | `TinyGPT`, `CausalSelfAttention`, `MLP`, `Block`, init, generation, parameter breakdown |
| `train.py` | Training loop, evaluation schedule, weight statistics, saves checkpoint/history |
| `talk.py` | Interactive terminal chat (`/help`, `/prompts`, `/tokens`, `/temp`, ...), plus one-shot `--prompt` mode for scripts or asking the agent to run a prompt |
| `chat.py` | Demo/evaluation: exact-match table, probabilities, sampling, held-out probes; single-prompt CLI |
| `README.md` | Quick start, chat instructions, and Mermaid diagrams of the pipeline, model, attention, data, training and generation |
| `README.md` | Short quick-start and result summary |
| `report.md` | This report |
| `requirements.txt` | CPU PyTorch and NumPy pins |

### 10.2 Artifacts

| Artifact | Contents |
|---|---|
| `checkpoints/tinygpt_100k.pt` | Model config, tokenizer dict, trained `state_dict`, step=100, final loss, elapsed time, seed, lr, training dialogues |
| `checkpoints/vocab.json` | Tokenizer mapping (also embedded in checkpoint) |
| `runs/train_100k.log` | Full stdout of training: data, model breakdown, weight stats before/after, steps, result |
| `runs/train_history_100k.json` | Per-step losses (100), eval points, timing, initial/final weight stats, hyperparameters |
| `runs/eval_100k.log` | Full stdout of `chat.py` demo: all 12 replies, probabilities, samples, probes |

### 10.3 Reproduce from scratch

Run from `~/tiny-gpt`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# optional: inspect each stage separately
.venv/bin/python tokenizer.py        # vocab, encoding examples, BPE demo
.venv/bin/python dataset.py          # shapes, worked examples, lengths
.venv/bin/python model.py            # param breakdown, forward shape test

# train the model (overwrites checkpoint + history)
.venv/bin/python train.py

# evaluate and chat
.venv/bin/python chat.py
.venv/bin/python chat.py --prompt "how are you?"
.venv/bin/python chat.py --prompt "hi" --temperature 0.8 --top-k 5 --seed 1

# interactive chat REPL / one-shot for scripts or the agent
.venv/bin/python talk.py
.venv/bin/python talk.py --prompt "how are you?"
printf "hi\nwhat is your name?\n" | .venv/bin/python talk.py
```

Training used seed 1337 and is deterministic on CPU for this PyTorch version/hardware; small numerical differences may appear on other CPUs or PyTorch builds. The recorded logs correspond to the run in this report: **98,448 parameters, 100 steps, loss 3.9208 → 0.0049, 12.6 s wall time, 12/12 exact match**.

### 10.4 Final scorecard

| Metric | Result |
|---|---|
| Parameters | 98,448 / 100,000 budget |
| Vocabulary | 48 slots (37 used, 11 reserved) |
| Context | 16 tokens; longest training dialogue 14 tokens |
| Training examples | 12 dialogues, 65 scored reply tokens per step |
| Steps | 100 (earliest evaluation point; early stop triggered) |
| Loss | 3.9208 → 0.0049 |
| Optimizer | AdamW, lr 3e-3, weight decay 0.01, grad clip 1.0 |
| Training time | 11.4 s steps + 1.2 s final eval ≈ 12.6 s wall |
| Taught-dialogue exact match (greedy) | 12 / 12 |
| Held-out probes | 3 / 3 produced replies; none are proof of generalization |
| Parameter range | -0.212 to 1.181 (not bounded to 0–1) |
| Probabilities | 0–1 softmax outputs, sum to 1 per position |
| Model size | ~394 KB of float32 weights |

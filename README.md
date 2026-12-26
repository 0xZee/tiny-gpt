# 🧠 Tiny GPT — a 100K-parameter LLM trained from scratch

A learning project: a complete LLM pipeline (tokenizer → dataset → tiny GPT → training → generation) built with plain Python and PyTorch CPU. It learns 12 short dialogues covering 3 intents (greetings, how-are-you, name/identity) using a **98,448-parameter** model — and it works.

**Read the full walkthrough and measured results in [`report.md`](report.md).** This README is the visual map; the report is the detailed lesson.

## 🚀 `Quick start`

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python tokenizer.py                 # vocabulary, encoding examples, toy BPE demo
.venv/bin/python dataset.py                   # inspect (x, y, reply mask) tensors
.venv/bin/python model.py                     # parameter breakdown + forward shape test
.venv/bin/python train.py                     # train (~13 s on CPU), saves checkpoints/tinygpt_100k.pt
.venv/bin/python talk.py                      # interactive chat with the trained model
.venv/bin/python chat.py                      # full demo: 12/12 table, probabilities, samples, probes
.venv/bin/python chat.py --prompt "hi"        # ask one prompt (greedy)
.venv/bin/python chat.py --prompt "hi" --temperature 0.8 --top-k 5 --seed 1
```

Setting up on a fresh Linux machine, or want Hugging Face / Ollama instructions? Jump to [How it works](#how-it-works) or [How to use](#how-to-use).

## 💬 `Chat with the model`

### ⌨️ `Interactive: talk.py`

```bash
.venv/bin/python talk.py
```

```text
you> how are you?
tiny> i am fine, thanks!
you> /tokens how are you today?
  text:   how are you today?
  ids:    [2, 19, 11, 35, 1, 8, 3]
  tokens: <user> how are you <unk> ? <assistant>
  note:   ['today'] not in the vocabulary -> <unk> (id 1); the model cannot read them
you> /quit
bye!
```

Useful commands inside the chat:

| Command | What it does |
|---|---|
| `/help` | List all commands |
| `/prompts` | Show the 12 taught prompts and their canonical replies |
| `/tokens <text>` | Show token ids and pieces; flags words that become `<unk>` |
| `/settings` | Show checkpoint info and current decoding settings |
| `/temp 0.8` | Set sampling temperature (`0` = greedy) |
| `/topk 5` | Sample only from the 5 most likely next tokens (`/topk off` disables) |
| `/seed 1` | Fix the random seed for sampling (`/seed off` releases it) |
| `/greedy` | Back to deterministic decoding |
| `/quit` | Exit |

The script reminds you when a prompt is not one of the taught dialogues: anything else is pattern-matching.

### ⚡ `One-shot: for scripts, or ask the assistant to run it on your behalf`

```bash
.venv/bin/python talk.py --prompt "who are you?"
# i am a tiny llm.
```

Because one-shot mode prints only the reply, you can simply tell the coding assistant **"ask the tiny model: how are you?"** and it will run `.venv/bin/python talk.py --prompt "how are you?"` and relay the answer. Piped conversations work too:

```bash
printf "hi\nwhat is your name?\n" | .venv/bin/python talk.py
```

`chat.py` is still the full evaluation/demo (12-reply table, next-token probabilities, sampling, held-out probes). `talk.py` is the day-to-day chat REPL.

<a id="how-it-works"></a>

## 🧩 `How it works — diagrams`

### 🗺️ `1. The whole pipeline`

```mermaid
flowchart LR
    A["corpus.py<br/>12 dialogues"] --> B["tokenizer.py<br/>words and symbols → token ids"]
    B --> C["dataset.py<br/>x, y and reply mask<br/>(12, 16) tensors"]
    C --> D["model.py — TinyGPT<br/>98,448 parameters"]
    D --> E["cross-entropy loss<br/>65 reply tokens per step"]
    E --> F["backpropagation + AdamW<br/>update every parameter"]
    F -->|repeat until early stop| D
    D --> G["checkpoints/tinygpt_100k.pt"]
    G --> H["talk.py / chat.py<br/>prompt in → reply out"]
```

Text becomes ids, ids become tensors, the model predicts the next token, loss measures surprise, and the optimizer nudges weights. Generation uses the trained weights to pick tokens one at a time.

### 🏗️ `2. Model architecture (98,448 parameters)`

```mermaid
flowchart TB
    X["Input token ids<br/>(batch, 16)"] --> TE["Token embedding<br/>48 × 64 · 3,072 params"]
    PE["Position embedding<br/>16 × 64 · 1,024 params"] --> ADD(("+"))
    TE --> ADD

    subgraph BLK["Transformer block (× 3) · 31,408 params each"]
        direction TB
        LN1["LayerNorm · 128 params"] --> ATT["Causal multi-head attention<br/>Q, K, V, O · 4 heads × 16 dims<br/>16,640 params"]
        ATT --> R1(("+"))
        R1 --> LN2["LayerNorm · 128 params"]
        LN2 --> MLP["MLP: 64 → 112 → GELU → 64<br/>14,512 params"]
        MLP --> R2(("+"))
    end

    ADD --> LN1
    ADD --> R1
    R1 --> R2
    R2 --> LNF["Final LayerNorm · 128 params"]
    LNF --> HEAD["Output head<br/>hidden × token-embeddingᵀ<br/>no new weights"]
    TE -.->|tied weights| HEAD
    HEAD --> LOGITS["Logits<br/>(batch, 16, 48)"]
    LOGITS --> SOFT["Softmax → next-token probabilities<br/>0 to 1, sum to 1"]

    classDef emb fill:#e0f2fe,stroke:#0284c7,color:#082f49
    classDef blk fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef out fill:#dcfce7,stroke:#16a34a,color:#052e16
    class TE,PE emb
    class ATT,MLP,LN1,LN2,R1,R2 blk
    class HEAD,LOGITS,SOFT,LNF out
```

- Every token id picks one row of the **token embedding** table (its vector). A learned **position embedding** is added so word order is known.
- Each block mixes information **across tokens** (attention) and then transforms it **per token** (MLP). The `+` circles are **residual connections**: the input is added back to the sublayer output, which makes training stable.
- **Weight tying:** the output head reuses the 48 × 64 token-embedding matrix (`hidden × embeddingᵀ`), so there is no separate output matrix to pay for.
- One token embedding table serves both as the "dictionary of meanings" at the input and as the set of candidate directions at the output.

### 🔍 `3. Inside attention — how tokens talk to each other`

```mermaid
flowchart LR
    X["Token vector x<br/>64 numbers"] --> Q["Q = xWq<br/>what am I looking for?"]
    X --> K["K = xWk<br/>what do I offer?"]
    X --> V["V = xWv<br/>what do I pass on?"]
    Q --> S["scores = QKᵀ / 4<br/>4 heads in parallel"]
    K --> S
    S --> M["causal mask<br/>future positions → -∞"]
    M --> A["softmax → attention weights<br/>0 to 1, each row sums to 1"]
    A --> O["weights × V<br/>a blend of earlier tokens"]
    V --> O
    O --> P["output projection Wo<br/>→ add to residual"]
```

The **causal mask** is what makes it a language model: position `t` may attend only to positions `0..t`, never to future tokens it is supposed to predict. Multi-head attention just runs this four times in parallel with 16-number subspaces and concatenates the results.

### 🗂️ `4. How training data is built`

```mermaid
flowchart LR
    A["Dialogue<br/>&lt;user&gt; hi &lt;assistant&gt; hello ! &lt;end&gt;"] --> B["Token ids<br/>[2, 18, 3, 16, 5, 4]"]
    B --> C["x = tokens 0..n-2<br/>padded to 16"]
    B --> D["y = tokens 1..n-1<br/>-100 on prompt and padding"]
    D --> E["mask = 1 only on reply targets<br/>hello, ! and end"]
```

Worked example for the shortest dialogue:

| pos | x (input) | y (target) | scored? |
|---:|---|---|:---:|
| 0 | `<user>` | `hi` | no |
| 1 | `hi` | `<assistant>` | no |
| 2 | `<assistant>` | `hello` | yes |
| 3 | `hello` | `!` | yes |
| 4 | `!` | `<end>` | yes |
| 5–15 | `<pad>` | ignored | no |

Across all 12 dialogues there are **65 scored reply targets** per full batch; the other targets are `-100` and ignored by cross-entropy.

### 🔁 `5. One training step`

```mermaid
sequenceDiagram
    autonumber
    participant X as Batch x (12 × 16)
    participant M as TinyGPT
    participant L as Loss
    participant O as AdamW
    loop Each optimizer step (up to 100)
        X->>M: forward pass → logits (12, 16, 48)
        M->>L: cross-entropy on 65 reply tokens
        L->>M: backward pass → gradients for 98,448 parameters
        M->>O: gradients
        O->>M: nudge weights (lr 0.003) to lower the loss
    end
    Note over X,O: early stop at step 100: loss 0.0049 and 12/12 exact match
```

### ✨ `6. How a prompt becomes a reply (generation loop)`

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant C as talk.py / chat.py
    participant T as Tokenizer
    participant M as TinyGPT
    U->>C: how are you?
    C->>T: wrap in user/assistant markers, tokenize
    T->>C: ids [2, 19, 11, 35, 8, 3]
    loop Until the end token or 12 new tokens
        C->>M: forward(ids)
        M->>C: logits (48 numbers for the next position)
        C->>C: softmax → pick one token (greedy or sample)
        C->>C: append chosen token to ids
    end
    C->>T: detokenize reply tokens
    T->>U: i am fine, thanks!
```

Greedy decoding always takes the highest-probability token. Temperature sampling divides logits by `temperature` before softmax and samples, which is why high temperature gives more varied — and less reliable — answers.

### 🧮 `7. Where the 98,448 parameters live`

```mermaid
pie showData
    title Parameter count by component
    "Attention (Q, K, V, O)" : 49920
    "MLP" : 43536
    "Token embedding (tied)" : 3072
    "Position embedding" : 1024
    "LayerNorm" : 896
```

```text
P = V·D + T·D + 2D + L·(4D² + 2DM + M + 9D)
  = 48·64 + 16·64 + 2·64 + 3·(4·64² + 2·64·112 + 112 + 9·64)
  = 98,448 parameters   (budget 100,000)
```

Most parameters are in attention and the MLP. The 11 reserved vocabulary slots cost only 704 parameters because the embedding is tied.

### 📐 `Shape cheat-sheet`

| Stage | Shape for the training batch | Meaning |
|---|---|---|
| Token ids `x` | `(12, 16)` | 12 dialogues, 16 positions (padded) |
| Token + position embeddings | `(12, 16, 64)` | one 64-number vector per token |
| Attention scores (per block) | `(12, 4, 16, 16)` | batch × 4 heads × 16 queries × 16 keys |
| Attention weights | `(12, 4, 16, 16)` | softmax rows sum to 1, all values 0–1 |
| Block output | `(12, 16, 64)` | same shape in and out → residuals work |
| Logits | `(12, 16, 48)` | one score per vocabulary slot |
| Probabilities | `(12, 16, 48)` | softmax over vocabulary, 0–1 |
| Loss | scalar | mean over the 65 scored reply targets |

### 📖 `Mini glossary`

| Term | Plain meaning |
|---|---|
| Token | A piece of text with an integer id (here: a word or punctuation mark) |
| Embedding | A learned vector of numbers representing a token |
| Position embedding | A learned vector added to each token so the model knows where it is |
| Attention | Mechanism where each token looks at earlier tokens and blends their information |
| Causal mask | Hides future positions so the model cannot cheat during next-token prediction |
| Residual connection | Adds a sublayer's input back to its output to help gradients flow |
| LayerNorm | Normalizes each token's vector, then applies learned scale and shift |
| Logits | Raw, unbounded scores before softmax |
| Softmax | Turns logits into probabilities in 0–1 that sum to 1 |
| Cross-entropy loss | `-log(probability of the correct next token)`; lower is better |
| Parameter | A learned number stored in the model (unbounded, can be negative) |
| Weight tying | Using the same matrix as input embedding and output head |

<a id="how-to-use"></a>

## 🛠️ `How to use`

"Running an LLM locally" can mean four different things. Only **A** runs *our* 98K model; **B2** and **C** run real, much larger open models so you can compare.

| Goal | What actually runs | Section |
|---|---|---|
| Run the tiny model built here, natively / offline on Linux | TinyGPT — 98,448 params | **A** |
| Share this tiny model, or download it, through Hugging Face Hub | TinyGPT checkpoint (~404 KB) | **B1** |
| Chat with a real open LLM using Hugging Face Transformers | e.g. SmolLM2-135M-Instruct, Qwen2.5-0.5B-Instruct | **B2** |
| Chat with a real open LLM with one command or an HTTP API | e.g. Qwen2.5-0.5B via Ollama | **C** |

> **Why can't our TinyGPT run with Transformers or Ollama?** It is a custom PyTorch `nn.Module` with a custom 48-token word-level tokenizer. `transformers` and Ollama/llama.cpp expect a supported architecture and tokenizer format (safetensors + HF tokenizer, or GGUF). So `AutoModelForCausalLM.from_pretrained("YOUR_USERNAME/tiny-gpt-100k")` and `ollama run` cannot load our checkpoint. Use **A** (or **B1** for sharing it via Hugging Face Hub) for our model, and **B2** / **C** to run real models.

### 🐧 `A. Native: run this 100K model on a Linux computer from scratch`

No Hugging Face, no Ollama, no Docker, no GPU — just Python, a venv and CPU PyTorch.

**0. Prerequisites (Debian/Ubuntu example):**

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
python3 --version        # Python 3.11+ (built and tested on 3.13.5)
```

You need ~2 GB free disk (the venv is ~900 MB; the checkpoint is 404 KB) and about 1 GB RAM.

**1. Get the project onto the Linux machine — pick one:**

```bash
# (a) from a git repository, once you publish this project
git clone https://github.com/0xZee/tiny-gpt.git tiny-gpt
cd tiny-gpt

# (b) copy the folder from the machine that built it
#     on the source machine, from the project root:
tar --exclude=.venv --exclude=__pycache__ --exclude=.git -czf /tmp/tiny-gpt.tar.gz .
#     transfer /tmp/tiny-gpt.tar.gz (scp, USB stick, ...), then on the Linux machine:
mkdir -p ~/tiny-gpt
tar -xzf tiny-gpt.tar.gz -C ~/tiny-gpt
cd ~/tiny-gpt
```

Do not copy `.venv/` — virtual environments are tied to the machine that made them; create a fresh one below. The trained model ships in `checkpoints/tinygpt_100k.pt` (~404 KB), so the native path needs no model download. If you put the checkpoint elsewhere, pass `--checkpoint <path>`. If you only downloaded the HF snapshot, use **B1**.

**2. Create the environment and install dependencies:**

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

This fetches CPU-only PyTorch 2.16.0 and NumPy 2.5.5 (internet needed once; the CPU wheel index is already inside `requirements.txt`).

**3. Run it:**

```bash
.venv/bin/python talk.py --prompt "hi"     # -> hello!
.venv/bin/python talk.py                   # interactive chat; type /help for commands

# optional: retrain the weights from scratch on this machine (seed 1337, ~13 s on a 4-core ARM CPU)
.venv/bin/python train.py
.venv/bin/python chat.py                   # full demo: 12/12 table, probabilities, samples, probes
```

After step 2 no internet or third-party service is needed. `train.py` overwrites `checkpoints/tinygpt_100k.pt` with a freshly trained model (same seed → same result on CPU).

**4. Optional: install offline.** On a connected machine with the same OS/CPU/Python version:

```bash
pip download -r requirements.txt -d wheels/
```

Copy the project plus `wheels/` to the offline machine, then:

```bash
python3 -m venv .venv
.venv/bin/pip install --no-index --find-links wheels -r requirements.txt
```

**5. Direct/native download of just the model file.** Once the checkpoint is hosted (see **B1**), plain `curl` also works:

```bash
curl -L -o checkpoints/tinygpt_100k.pt \
  https://huggingface.co/YOUR_USERNAME/tiny-gpt-100k/resolve/main/checkpoints/tinygpt_100k.pt
.venv/bin/python talk.py --prompt "hi"
```

The checkpoint contains its own config and tokenizer; only this repo's Python files are needed to run it. It is still our custom checkpoint, not a Transformers model.

### 🤗 `B. Hugging Face`

Two separate workflows: **B1** stores/downloads *our* tiny model on the Hub; **B2** runs a *real* open model with the Hugging Face `transformers` library.

#### ☁️ `B1. Share or download our TinyGPT through the Hugging Face Hub`

> `YOUR_USERNAME/tiny-gpt-100k` is a placeholder — replace it with your own Hugging Face username/repo. Nothing is uploaded automatically, and the repo does not exist yet.

On the machine that has the trained checkpoint:

```bash
# optional dependency, only needed for uploading/downloading via the Hub
.venv/bin/pip install huggingface_hub

# log in with a token that has write access: https://huggingface.co/settings/tokens
.venv/bin/hf auth login
# (alternative: export HF_TOKEN=hf_... and skip the login)
```

Older `huggingface_hub` releases expose the same commands as `huggingface-cli` instead of `hf`.

Stage a clean copy (this avoids uploading `.venv/`, `runs/` or caches), create the repo and upload:

```bash
mkdir -p /tmp/tiny-gpt-upload
cp -r config.py corpus.py tokenizer.py dataset.py model.py train.py chat.py talk.py \
      requirements.txt README.md report.md checkpoints /tmp/tiny-gpt-upload/

.venv/bin/hf repos create YOUR_USERNAME/tiny-gpt-100k --type model --public
.venv/bin/hf upload YOUR_USERNAME/tiny-gpt-100k /tmp/tiny-gpt-upload .
```

The checkpoint is self-contained (weights + tokenizer + config), so `checkpoints/tinygpt_100k.pt` alone is enough to load the model with this repo's code; the other files make the Hub repo runnable on its own.

On any Linux machine, download the snapshot and run it:

```bash
mkdir -p ~/tiny-gpt-from-hf && cd ~/tiny-gpt-from-hf
python3 -m venv .venv
.venv/bin/pip install huggingface_hub
.venv/bin/hf download YOUR_USERNAME/tiny-gpt-100k --local-dir .
.venv/bin/pip install -r requirements.txt
.venv/bin/python talk.py --prompt "how are you?"
```

- Older versions use `.venv/bin/huggingface-cli download ...` instead of `.venv/bin/hf download ...`.
- Only the checkpoint is needed if you already have the code: `.venv/bin/python talk.py --checkpoint path/to/tinygpt_100k.pt --prompt "hi"`.
- After downloading, the folder works offline like **A**.
- This repo is a plain file upload, not a Transformers model repo — there is no `config.json` / `model.safetensors` that `from_pretrained` could load.

#### 🤖 `B2. Run a real open model with Hugging Face Transformers`

Our TinyGPT is not a `transformers` model, so this uses a real open model instead. A separate venv keeps the tiny project's environment clean. First run downloads a few hundred MB (SmolLM2-135M) up to ~1 GB (Qwen2.5-0.5B); CPU is fine for these small models.

```bash
python3 -m venv .venv-hf
.venv-hf/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-hf/bin/pip install transformers accelerate
```

Save this as `hf_chat.py`:

```python
"""Chat with a real open LLM on CPU using Hugging Face Transformers."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"   # small, CPU-friendly (~135M params)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)

messages = [{"role": "user", "content": "Hello! Who are you?"}]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
)
output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
reply_ids = output[0][inputs["input_ids"].shape[1]:]
print(tokenizer.decode(reply_ids, skip_special_tokens=True))
```

Run it:

```bash
.venv-hf/bin/python hf_chat.py
```

- The first run downloads the weights into `~/.cache/huggingface/hub`.
- Want a stronger model? Set `MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"` (bigger download, more RAM).
- On Transformers older than 4.56, use `torch_dtype=torch.float32` instead of `dtype=torch.float32`.
- Download once, then run offline:

```bash
.venv-hf/bin/hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
# set MODEL_ID = "models/smollm2-135m" in hf_chat.py, then:
HF_HUB_OFFLINE=1 .venv-hf/bin/python hf_chat.py
```

(Older `huggingface_hub` versions use `.venv-hf/bin/huggingface-cli download ...`.) These are third-party models with their own licenses and behavior — read their model cards. Keep downloaded weights outside this project's tracked files.

### 🦙 `C. Ollama`

Ollama installs a local server that downloads and runs GGUF models (llama.cpp under the hood). It runs real open models, not our custom TinyGPT.

**Install on Linux:**

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

The installer normally starts the `ollama` service. If a command says it cannot connect, run `ollama serve` in a second terminal (or `sudo systemctl start ollama`). The API listens on `http://localhost:11434`.

**Download and chat:**

```bash
ollama pull qwen2.5:0.5b        # ~0.5B params, small and CPU-friendly
ollama run qwen2.5:0.5b         # interactive chat; /bye to exit
ollama run qwen2.5:0.5b "Explain tokenization in one sentence."

# a stronger, slightly heavier option
ollama pull llama3.2:1b
ollama run llama3.2:1b
```

Model tags in the Ollama library change over time; run `ollama list` to see what you have locally. These small models use roughly 0.4–1.3 GB of disk.

**Call it from the HTTP API:**

```bash
curl -s http://localhost:11434/api/generate -d '{
  "model": "qwen2.5:0.5b",
  "prompt": "Hello! Who are you?",
  "stream": false
}'
```

Or from Python with only the standard library:

```python
import json
import urllib.request

payload = {"model": "qwen2.5:0.5b", "prompt": "Hello! Who are you?", "stream": False}
req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.load(urllib.request.urlopen(req))["response"])
```

**Import your own GGUF (optional):**

```bash
# a .gguf file from a real model, e.g. downloaded from a GGUF repo on Hugging Face into models/
cat > Modelfile <<'EOF'
FROM ./models/my-model.gguf
PARAMETER temperature 0.7
EOF
ollama create my-model -f Modelfile
ollama run my-model
```

Some GGUF repos on Hugging Face can be pulled directly with `ollama run hf.co/<user>/<repo>`. A GGUF file is a converted *real* model; our 98K `tinygpt_100k.pt` is not GGUF and cannot be imported this way. Converting our toy would require porting both its custom architecture and its 48-token word tokenizer into llama.cpp — not worth it for the showcase.

**Which one am I running?**

| | This repo (native) | Hugging Face Transformers | Ollama |
|---|---|---|---|
| Model | our TinyGPT, 98,448 params | real open model, e.g. 135M–0.5B | real open model, e.g. 0.5B–1B |
| Weights | PyTorch `state_dict` `.pt` | safetensors | GGUF |
| Tokenizer | our 48-slot word-level tokenizer | model's HF tokenizer | bundled in GGUF |
| Chat with | `.venv/bin/python talk.py` | `.venv-hf/bin/python hf_chat.py` | `ollama run qwen2.5:0.5b` |
| Needs | Python + PyTorch CPU | Python + Transformers | Ollama service |

Same core loop in all three (tokenize → predict next token → repeat); they differ in scale, tokenizer, weights format and packaging.

## 📊 `Result at a glance`

| | |
|---|---|
| Parameters | 98,448 (budget 100,000) |
| Size | ~394 KB float32 |
| Vocabulary / context | 48 slots (37 used) / 16 tokens |
| Layers | 3 blocks, d_model 64, 4 heads, MLP 112 |
| Training data | 12 prompt→reply dialogues, 65 scored reply tokens |
| Training | 100 steps, AdamW, full batch, 12.6 s wall clock (4-core ARM CPU) |
| Loss | 3.9208 → 0.0049 |
| Taught dialogues | 12/12 exact match (greedy) |

## 📁 `Files`

| File | What it is |
|---|---|
| `config.py` | The single 100K model configuration and budget helpers |
| `corpus.py` | 12 training dialogues + 3 held-out probes |
| `tokenizer.py` | Word-level tokenizer (48 slots) + toy BPE demonstration |
| `dataset.py` | Builds shifted `(x, y)` tensors and the reply-only loss mask |
| `model.py` | `TinyGPT`: embeddings, causal attention, MLP, tied output head, generation |
| `train.py` | Training loop, weight statistics, checkpoint + history saving |
| `talk.py` | Interactive chat REPL (`/help`, `/prompts`, `/tokens`, `/temp`, ...) and one-shot `--prompt` |
| `chat.py` | Evaluation demo and single-prompt chat |
| `report.md` | Full explanation of every step, with measured results |
| `checkpoints/tinygpt_100k.pt` | Trained weights + tokenizer + config |
| `runs/` | Training log, evaluation log, full per-step loss history |

## 🎯 `Honest scope`

This is a 100K-parameter model trained on 12 sentences. It **memorizes** the taught dialogues; it does not reason or reliably generalize. Held-out probes in `report.md` show it picking taught replies for unseen word combinations. That limitation is part of the lesson — the pipeline is the same as a real GPT's, only ~1.8 million times smaller than GPT-3's 175B parameters.

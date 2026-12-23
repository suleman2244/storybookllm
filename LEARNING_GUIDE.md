# StoryLLM Learning Guide

Use this guide alongside the source code to truly understand every piece of a modern LLM.

---

## 1. Tokenization (`src/storyllm/tokenizer.py`)

Neural networks only operate on numbers, not raw text. **Byte-Pair Encoding (BPE)** starts with 256 individual UTF-8 bytes and repeatedly merges the most frequent adjacent pair into a new token ID until reaching `vocab_size`.

- Read `SimpleBPE` (~70 lines of pure Python) to see the exact algorithm with zero magic.
- Notice why `StoryTokenizer` uses **byte-level BPE**: every possible UTF-8 string (including punctuation, emojis, or unseen words) can be represented with zero `<UNK>` failures.
- **Try it:** open the **Tokenizer Lab** tab in the web UI and compare how common words (`"Once upon a time"`) pack into 1 token while rare words split into subwords.

---

## 2. Embeddings & Weight Tying (`src/storyllm/model.py`)

- `tok_emb` maps each integer token ID to a dense vector of size `d_model` (e.g. 256).
- `lm_head` maps the final hidden vector back to `vocab_size` scores (logits).
- With `tie_weights=True`, both layers share the exact same matrix — cutting parameter count sharply in small models and often improving generalization.

---

## 3. RMSNorm & Pre-Norm Residuals

Original GPT-2 used **LayerNorm** (subtract mean, divide by std, multiply, add bias). Modern LLMs (Llama, Qwen, Mistral, Gemma) use **RMSNorm**:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \odot \gamma$$

Applying RMSNorm *before* Attention and FFN (**pre-norm**) keeps gradients flowing cleanly down the residual stream `x = x + sublayer(norm(x))`.

---

## 4. Rotary Positional Embeddings — RoPE

Instead of adding a fixed positional vector to embeddings, **RoPE** rotates pairs of dimensions in Query (`Q`) and Key (`K`) vectors by an angle proportional to the token's index $m$.

Because dot products of rotated vectors depend only on the **angle difference** $(m - n)$, attention naturally encodes *relative distance* between tokens — and generalizes much more smoothly.

---

## 5. Causal Multi-Head Self-Attention

For each head, we compute:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$

where $M$ is an upper-triangular mask filled with $-\infty$. That guarantees token $t$ can **only attend to tokens $\le t$** (never peeking into the future during training).

- **Try it:** open the **Attention Inspector** tab in the web UI. Notice how some heads focus strictly on the previous token, others track character names, and others anchor on punctuation or `<BOS>` ("attention sinks").

---

## 6. SwiGLU Feed-Forward Network

Attention mixes information *across tokens*. The FFN processes each token *individually* and stores much of the model's factual/linguistic knowledge. **SwiGLU** replaces a plain 2-layer GELU MLP with a gated 3-projection block:

$$\text{SwiGLU}(x) = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x\big)$$

With hidden width $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$, it matches parameter budgets while training more expressively.

---

## 7. Training Loop Essentials (`src/storyllm/train.py`)

- **Cross-Entropy Loss:** compares predicted next-token distribution against the actual shifted token `targets = x[1:]`. Random guessing over vocab $V$ starts near $\ln(V)$ (e.g. $\ln(4096) \approx 8.32$).
- **Perplexity (`PPL`):** $\exp(\text{val\_loss})$. Roughly the average number of equally likely choices the model is confused between per token. Lower is better!
- **AdamW weight decay:** only applied to 2D matrices (`Linear`, `Embedding`), never to 1D norm scales.
- **Warmup + Cosine LR:** warms up linearly from 0 so early random gradients don't destabilize weights, then decays smoothly along a cosine curve.
- **Gradient Accumulation & Clipping:** simulates larger effective batch sizes on limited memory and prevents exploding gradients.

---

## 8. Sampling (`src/storyllm/generate.py`)

- **Greedy (`temperature = 0`):** always picks the highest-probability token — repetitive but deterministic.
- **Temperature:** divides logits before softmax. `< 1.0` sharpens (safer), `> 1.0` flattens (more creative/chaotic).
- **Top-k:** keeps only the `k` most probable tokens.
- **Top-p (nucleus):** keeps the smallest set of tokens whose cumulative probability crosses `p`.

---

## 9. Phase 2: LoRA Fine-Tuning (`phase2_mlx_lora/`)

Pretraining teaches language structure from scratch (expensive at scale). **LoRA (Low-Rank Adaptation)** freezes a pretrained model's massive weights $W$ and trains tiny rank-$r$ adapter matrices $A$ and $B$:

$$W' = W + \frac{\alpha}{r} B A$$

That lets you adapt a 500M–7B instruction model on your **Apple M4 16 GB** in minutes while training `< 1%` of its parameters — and swap styles/domains effortlessly.

---

## Portfolio Talking Points (for Interviews & GitHub)

- *Why build from scratch AND fine-tune with LoRA?* Shows both first-principles mastery (attention math, BPE, RoPE, optimization) and practical modern deployment (quantized MLX LoRA on Apple Silicon).
- *What metrics did you track?* Cross-entropy loss, validation perplexity, tokens/sec throughput, gradient norm, and qualitative prompt benchmarks across checkpoints.
- *What would you scale next?* Multi-epoch full TinyStories (2.1 GB), KV-caching for faster autoregressive decoding, Flash Attention / `torch.compile`, and automated LLM-as-a-judge story grading.

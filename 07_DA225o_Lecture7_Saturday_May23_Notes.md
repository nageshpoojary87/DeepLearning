# DA225o Deep Learning — Lecture 7: Full Transformer Architecture, Training & Inference
## Saturday, May 23, 2026 | Prof. Deepak Subramani, IISc

---

## Table of Contents
1. [Recap: Self-Attention & Computational Complexity](#1-recap-self-attention--computational-complexity)
2. [Inference Engineering (Overview)](#2-inference-engineering-overview)
3. [End-to-End Transformer Architecture Walkthrough](#3-end-to-end-transformer-architecture-walkthrough)
4. [Layer Normalization & Skip Connections](#4-layer-normalization--skip-connections)
5. [Activation Functions in GPT](#5-activation-functions-in-gpt)
6. [Language Model Head & Decoding](#6-language-model-head--decoding)
7. [Temperature, Top-K, and Top-P Sampling](#7-temperature-top-k-and-top-p-sampling)
8. [Pre-Training](#8-pre-training)
9. [Post-Training: Supervised Fine-Tuning (SFT)](#9-post-training-supervised-fine-tuning-sft)
10. [Inference-Time Compute Scaling](#10-inference-time-compute-scaling)
11. [Post-Training: RLHF / RLVR / RLAIF](#11-post-training-rlhf--rlvr--rlaif)
12. [Context Engineering vs. Fine-Tuning](#12-context-engineering-vs-fine-tuning)
13. [Vision-Language-Action (VLA) Models](#13-vision-language-action-vla-models)
14. [Key Questions from Class](#14-key-questions-from-class)
15. [Lecture Rating](#15-lecture-rating)

---

## 1. Recap: Self-Attention & Computational Complexity

### Quick Poll Recap (True/False)

| Statement | Answer |
|-----------|--------|
| Self-attention scores modify word embeddings to be more context-aware | **True** — the core purpose of self-attention |
| Attention scores can only be calculated for one document with itself | **False** — attention can operate between any two sequences (cross-attention exists) |
| Attention mechanism tells a model to pay more importance to certain parts of the input sequence | **True** |
| For a sequence with $n$ tokens, $n^2$ self-attention scores are needed | **True** — computational complexity is $O(n^2)$ |

### Key Insight: Why $n^2$ Matters
- Every token attends to every other token → quadratic scaling
- Making inference faster requires **managing** these $n^2$ attention scores
- This drives the entire field of **Inference Engineering** — KV caching, prefilling, efficient decoding

---

## 2. Inference Engineering (Overview)

A rapidly emerging engineering discipline focused on making LLM inference efficient at scale:

| Technique | Purpose |
|-----------|---------|
| **KV Caching** | Store previously computed Key and Value matrices; avoid recomputation on each new token |
| **Pre-filling** | Batch-process the entire input prompt in parallel before autoregressive decoding begins |
| **Decoding Steps** | Optimize the sequential token-by-token generation phase |

- Industry has practiced these for 1–2 years; academic codification is recent
- Reference: *Inference Engineering* book (shared on Teams)
- Not covered in depth in this course, but critical for production deployments

---

## 3. End-to-End Transformer Architecture Walkthrough

> **Learning Objective:** *"Be able to draw the full transformer architecture from memory — even if someone wakes you from deep sleep at 3 AM."*

### Full Pipeline

```mermaid
graph TD
    A["Input Text"] --> B["1. Tokenization<br/>(Text → Token IDs)"]
    B --> C["2. Token Embedding<br/>(Lookup in Embedding Matrix)"]
    C --> D["3. + Positional Encoding<br/>(Learned or Sinusoidal)"]
    D --> E["Input: SeqLen × D_model"]
    
    E --> F["4. Layer Norm (Pre)"]
    F --> G["5. Masked Multi-Head<br/>Self-Attention"]
    G --> H["6. + Skip Connection"]
    H --> I["7. Layer Norm (Post)"]
    I --> J["8. Feed-Forward Network<br/>(Dense + Activation)"]
    J --> K["9. + Skip Connection"]
    
    K --> L{"Repeat for<br/>N Blocks?"}
    L -->|Yes| F
    L -->|No| M["10. Final Layer Norm"]
    M --> N["11. LM Head<br/>(Linear: D_model → Vocab)"]
    N --> O["12. Softmax with Temperature"]
    O --> P["13. Top-K / Top-P Filtering"]
    P --> Q["14. Sample → Next Token"]
```

### Key Dimensions (GPT-2)

| Component | Dimension | Notes |
|-----------|-----------|-------|
| Vocabulary size | 50,257 | BPE tokenizer |
| Token embedding dim ($D_{\text{model}}$) | 768 | = 64 × 12 heads |
| Positional encoding dim | 768 | Same as $D_{\text{model}}$ |
| Per-head dimension ($d_k$) | 64 | $768 \div 12$ |
| Number of attention heads | 12 | Per block |
| FFN hidden dimension | 3,072 | $4 \times D_{\text{model}}$ |
| Number of transformer blocks | 12 | Stacked sequentially |
| Max sequence length | 512 | Context window |
| Total parameters | ~117M | |

### Positional Encoding
- **Original GPT paper (2017):** Sinusoidal positional encoding (fixed, not learned)
- **Modern practice:** Positional encoding is **learned** as an embedding layer — just like token embeddings
- A direct embedding matrix of shape $(\text{MaxSeqLen} \times D_{\text{model}})$ is sufficient

$$\text{Input}_i = \text{TokenEmbedding}(x_i) + \text{PositionalEncoding}(i)$$

<!-- [DIAGRAM PLACEHOLDER: Professor drew the complete transformer block diagram on the board — showing the flow from input tokens at the bottom through embeddings, multi-head attention with skip connections and layer norms, FFN blocks, and finally the LM head at the top producing a probability distribution over the vocabulary.] -->

---

## 4. Layer Normalization & Skip Connections

### Skip Connections (Residual Connections)

**Without skip connection:**
$$\text{out} = f(\text{in})$$

**With skip connection:**
$$\text{out} = \text{in} + f(\text{in})$$

The layer effectively learns the **residual** $f(\text{in}) = \text{out} - \text{in}$ — the *difference* from identity.

**Two Critical Impacts:**

| Impact | Explanation |
|--------|-------------|
| **Forward pass** | Representation becomes more **dense** — layer learns what to *add* to the identity, not learn from scratch |
| **Backward pass** | Gradient flows **uninterrupted** through the skip path → solves **vanishing gradient problem** in deep networks |

```mermaid
graph LR
    IN["Input x"] --> LAYER["Layer f(x)"]
    LAYER --> ADD["⊕ Add"]
    IN --> ADD
    ADD --> OUT["Output: x + f(x)"]
```

### Layer Normalization

**Purpose:** Normalize activations to prevent them from going to zero or infinity.
- Activation functions like ReLU are **not upper-bounded** — values can explode
- Layer norm ensures each activation vector is well-behaved

### Layer Norm vs. Batch Norm

| Aspect | Layer Normalization | Batch Normalization |
|--------|-------------------|-------------------|
| **Normalization axis** | Across features/embedding dim (per token) | Across batch axis |
| **Input tensor** | $B \times T \times D_{\text{model}}$ → normalize over $D_{\text{model}}$ (axis = -1) | $B \times H \times W \times C$ → normalize over $B$ (axis = 0) |
| **Used in** | Transformers (modern standard) | CNNs (ResNet, VGG, etc.) |
| **Depends on batch size?** | **No** — operates per-sample | **Yes** — statistics computed across batch |

**Layer Norm formula:**
$$\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta$$

where $\mu$ and $\sigma^2$ are computed across the embedding dimension, and $\gamma$, $\beta$ are learnable scale and shift parameters.

### Where Layer Norm Is Applied in Transformers

Two configurations exist:
- **Pre-norm:** Apply layer norm **before** attention and before FFN (modern, more stable training)
- **Post-norm:** Apply layer norm **after** attention and after FFN (original Vaswani paper)

Both are **architectural components**, not training procedures.

> **Anecdote (Rumor):** Layer normalization may have been discovered accidentally by an intern on Vaswani's team who set `axis=-1` instead of `axis=1` in the normalization code. When the supervisor returned from coffee, the model was training successfully. The theoretical explanation came *after* the empirical discovery.

<!-- [DIAGRAM PLACEHOLDER: Professor drew the layer norm and skip connection placement within a transformer block — showing two sub-blocks each with norm → operation → skip connection.] -->

---

## 5. Activation Functions in GPT

### Evolution of Activations

| Activation | Formula | Used In | Era |
|------------|---------|---------|-----|
| **ReLU** | $\max(0, x)$ | Early transformers | ~2020 |
| **GELU** | $x \cdot \Phi(x)$ where $\Phi$ is Gaussian CDF | GPT-2, GPT-3, BART | 2019–2022 |
| **SiLU** | $x \cdot \sigma(x)$ | Sarvam models | 2021+ |
| **SwiGLU** | Swish gate × linear branch (element-wise) | Llama, Mistral, Gemma | 2023+ |

```mermaid
graph LR
    A["ReLU<br/>(Simple, sparse)"] --> B["GELU<br/>(Smooth ReLU)"]
    B --> C["SiLU/Swish<br/>(Self-gated)"]
    C --> D["SwiGLU<br/>(Gated + Swish)"]
    style D fill:#f9f,stroke:#333,stroke-width:2px
```

### GELU (Gaussian Error Linear Unit)
$$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

- Smoothly approximates ReLU — doesn't have the hard zero cutoff
- Non-zero gradient for negative inputs (unlike ReLU)

### SwiGLU (Swish-Gated Linear Unit)
$$\text{SwiGLU}(x) = \text{Swish}(xW_1) \otimes (xW_2)$$
where $\text{Swish}(x) = x \cdot \sigma(x)$ and $\otimes$ is element-wise multiplication.

- Requires **3 weight matrices** (vs. 2 for GELU/ReLU FFN)
- Current state-of-the-art for open-weight models

### Practical Advice
> *"For learning, use ReLU or GELU. When a new activation comes along, only that component needs changing — the rest of the architecture stays the same."*

---

## 6. Language Model Head & Decoding

### What Happens After N Transformer Blocks

After $N$ stacked transformer blocks, extract the **last token's hidden state** — a $D_{\text{model}}$-dimensional vector that, due to causal attention, contains contextual information from the **entire** input sequence.

### Decoding Pipeline

```mermaid
graph TD
    A["Last Token Hidden State<br/>(D_model = 768)"] --> B["Linear Projection<br/>(Un-embedding Matrix)<br/>768 → 50,257"]
    B --> C["Raw Logits<br/>(unbounded: -∞ to +∞)"]
    C --> D["÷ Temperature T"]
    D --> E["Top-K or Top-P Filter"]
    E --> F["Softmax<br/>→ Probability Distribution"]
    F --> G["Sample → Next Token"]
    G --> H["Append to Sequence<br/>& Repeat"]
```

### The Un-Embedding Matrix (LM Head)
- **Linear projection:** $D_{\text{model}} \rightarrow V_{\text{vocab}}$
  - GPT-2: $768 \rightarrow 50{,}257$
- This is a **learned weight matrix** (also called de-tokenizer matrix)
- Produces **raw logits** — unbounded values from $-\infty$ to $+\infty$

### Weight Tying
Some architectures (including GPT-2) **tie** the embedding matrix and un-embedding matrix — they share the same weights (transposed). This reduces parameter count and improves generalization.

---

## 7. Temperature, Top-K, and Top-P Sampling

### Temperature Scaling

$$P(i) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

| Temperature $T$ | Effect | Use Case |
|-----------------|--------|----------|
| $T = 1$ | Calibrated softmax (default) | Balanced generation |
| $T < 1$ (e.g., 0.3) | **Sharper** distribution — more deterministic, less diverse | Factual Q&A, code |
| $T > 1$ (e.g., 1.5) | **Flatter** distribution — closer to uniform, more random | Creative writing, brainstorming |
| $T \to 0$ | Becomes **argmax** (greedy decoding) | — |
| $T \to \infty$ | Becomes **uniform** distribution | — |

> **Historical note:** The concept comes from **Platt scaling** (~50–60 years ago), used in signal processing / radar calibration during WWII to calibrate posterior probability distributions. It long predates deep learning.

Temperature is an **algorithmic hyperparameter** — can be adjusted at inference time without retraining.

### Top-K Filtering
1. Sort vocabulary tokens by logit value (descending)
2. Keep only the top $K$ entries (e.g., $K = 5$)
3. Set all other logits to $-\infty$
4. Re-apply softmax on the $K$ remaining tokens
5. Sample from this truncated distribution

**Advantage:** Very fast — just need to find top $K$ entries, not sort all 50,257.

### Top-P (Nucleus) Sampling
1. Sort tokens by probability (descending)
2. Include tokens until cumulative probability reaches $P$ (e.g., $P = 0.85$)
3. Dynamic vocabulary size per step — adapts to distribution shape
4. Re-normalize and sample

**Advantage over Top-K:** Adapts to confidence — when the model is very certain, fewer tokens are included; when uncertain, more tokens are considered.

### Full Decoding Pipeline

$$\text{Logits} \xrightarrow{\div T} \text{Scaled Logits} \xrightarrow{\text{Top-K/P}} \text{Filtered} \xrightarrow{\text{Softmax}} P(\text{vocab}) \xrightarrow{\text{Sample}} \text{Next Token}$$

### Why Not Always Use Top-1 (Greedy)?
- Top-K = 1 produces the **same deterministic** output every time
- Diversity is essential for **Best-of-N sampling** and other inference-time scaling techniques
- Top-K/Top-P sampling is used at **inference time**, not during training

### Interactive Tool
- **Polo Club Transformer Visualization** — interactive GPT-2 visualization where you can adjust temperature, Top-K, Top-P and observe prediction changes in real-time

---

## 8. Pre-Training

### Definition
> **Pre-training** = Learning weights and biases of the generative transformer via **next token prediction** on a large text corpus.

### Key Properties

| Property | Detail |
|----------|--------|
| **Task** | Self-supervised (no human labels needed) |
| **Objective** | Given tokens $x_1, \ldots, x_t$, predict $x_{t+1}$ |
| **Loss function** | Cross-entropy between predicted and actual next token |
| **Initialization** | Xavier/Glorot normal (default in PyTorch) |
| **Output** | Base model checkpoint |

### GPT-2 Pre-Training Configuration

| Parameter | Value |
|-----------|-------|
| Transformer blocks | 12 |
| Total parameters | 117 million |
| Sequence length | 512 |
| $D_{\text{model}}$ | 768 |
| FFN hidden dim | 3,072 |
| Training data | BookCorpus (7,000+ unique books) |

### Pre-Training Data Mix (GPT-3 Example)

| Data Source | Tokens | Notes |
|-------------|--------|-------|
| Common Crawl (filtered) | 410B | Largest component (~60%) |
| WebText2 | — | Reddit outbound links |
| Books Corpus 1 & 2 | — | Fiction and non-fiction |
| Wikipedia | — | Encyclopedic knowledge |

- **Deciding the data mix** is the biggest discussion in pre-training teams — they spend months on it
- After 2020, **no frontier lab reveals their data mix** (not even DeepSeek or Qwen)
- The data mix is the **competitive moat** of frontier labs

### Curriculum Learning in Pre-Training
- **Early epochs:** Predict 1 token at a time
- **Later epochs:** Generate multiple tokens (2, 3, 100, 1000) and optimize a joint loss
- Progressively increase difficulty — mimics how humans learn

### Skills Needed for Pre-Training Engineering

> *"Knowing transformer architecture is NOT sufficient for pre-training."*

- **HPC (High Performance Computing):** CUDA, multi-GPU orchestration, InfiniBand/Mellanox connectors, SLURM
- **Distributed training:** Models don't fit in one GPU — need 10s to 100s of GPUs
- **Frontier labs pay massive salaries** ($500M+ packages at some companies) — for HPC skills, not transformer knowledge

### Data Procurement
- Likely a **3rd-party data provider** handles legal/copyright issues and indemnifies frontier companies
- Speculation: The same provider may serve multiple frontier labs (evidenced by identical responses on esoteric queries across models)
- Copyright infringement lawsuits are ongoing (e.g., against Anthropic)
- This is one reason India pushes for **sovereign AI models** — can't verify what's in pre-training data

---

## 9. Post-Training: Supervised Fine-Tuning (SFT)

### Definition
> **Post-training** = Starting from the pre-trained base model checkpoint, further update weights and biases for **specific tasks**.

### Pre-Training vs. Post-Training

| Aspect | Pre-Training | Post-Training (SFT) |
|--------|-------------|---------------------|
| Task | Generic next token prediction | Specific tasks (translation, summarization, code gen) |
| Data | Large unsupervised corpus | Curated task-specific datasets |
| Labels | Self-supervised | Human-generated |
| Output | Base model checkpoint | Fine-tuned model (e.g., Llama 3 CodeGen) |

### SFT Data Format Examples

**Translation:**
```
[Source: English] "I am a student" → [Target: French] "Je suis étudiant"
```

**Summarization:**
```
[Article text...] → [Summary text...]
```
Wikipedia articles with introductions serve as natural summarization training data.

**Code Generation:**
```
[English specification] → [Working Python code]
```
Data from public GitHub + potentially paid human-generated solutions.

### How SFT Works Mechanistically
When the model encounters an instruction keyword (e.g., "summarize"), the $D_{\text{model}}$ representation enters a **subspace** where that task is possible. The loss is computed over all generated tokens and used to update weights via backpropagation.

### Types of Fine-Tuning

| Type | What's Updated | Cost | When to Use |
|------|---------------|------|-------------|
| **Full fine-tuning** | ALL weights and biases | High (full model in memory) | Maximum quality, sufficient compute |
| **LoRA** (Low-Rank Adaptation) | Small rank-decomposed matrices added to attention layers | Low (~1-10% of params) | Limited compute, quick adaptation |
| **QLoRA** | LoRA + quantized base model | Very low | Consumer GPUs |

### Multi-Task Post-Training
- A single pre-trained checkpoint can be used for **multiple** post-training tasks
- The exact recipe (order, data mixing, curriculum) is a **secret sauce** of each company

---

## 10. Inference-Time Compute Scaling

### The Central Question
> Should we spend compute during **training time** (bake knowledge into weights) or during **inference time** (think harder per query)?

### Train-Time Scaling (Chinchilla Law)
- More parameters + more tokens → better performance
- **Fixed cost at inference** — no per-query adaptability
- Scaling law: performance scales as $\sim n^{0.4}$ to $n^{0.5}$ with parameters/data

### Four Methods of Inference-Time Scaling

#### Method 1: Chain-of-Thought / Extended Thinking

The model generates **reasoning tokens** (scratchpad/thinking tokens) before the final answer. These tokens are hidden from the user.

```mermaid
graph LR
    P["Prompt"] --> T["Thinking Tokens<br/>(hidden from user)"]
    T --> A["Final Answer<br/>(shown to user)"]
```

**Example:**
```
Q: Roger has 5 tennis balls. He buys 2 more cans of 3. How many total?

WITHOUT CoT: "The answer is 11."

WITH CoT: "Roger started with 5 balls. 2 cans × 3 = 6 balls. 5 + 6 = 11.
The answer is 11."
```

| Good For | Wasteful For |
|----------|-------------|
| Math, coding, multi-step logic, planning | Simple lookups, factual Q&A, short generation |

> **Business note:** *"Companies charge per token — lazy users who leave thinking ON for simple queries pay more. Intelligent users spend less."*

#### Method 2: Best-of-N Sampling

1. Generate **N diverse responses** (requires Top-K > 1 or Top-P < 1 + temperature for diversity)
2. Score each response with a **reward model**
3. Return the highest-scored response

**Trade-off:** Linear compute cost ($N\times$), but quality gain is **logarithmic** ($\sim \log N$).

The score can also come from a **deterministic verifier** (e.g., execute generated code and check correctness).

#### Method 3: Tree Search / Beam Search

Combine reasoning traces with search:
- **Beam search:** Keep top-$K$ partial paths at each step, prune bad branches
- **Monte Carlo Tree Search (MCTS):** At each step, simulate rollouts from a node, pick branch with best rollout score
  - Used in AlphaCode, R* (NaT)
  - Rumored to be used by OpenAI (per François Chollet's speculation)

```mermaid
graph TD
    R["Root: Prompt"] --> A["Path A"]
    R --> B["Path B"]
    R --> C["Path C"]
    A --> A1["A.1"] 
    A --> A2["A.2"]
    B --> B1["B.1"]
    B --> B2["B.2"]
    C --> C1["C.1"]
    A1 --> BEST["✓ Best Path<br/>(highest reward)"]
    style BEST fill:#9f9,stroke:#333
```

#### Method 4: Process Reward Model (PRM)

- Score **each reasoning step** (not just the final answer)
- Dense signal throughout the chain of thought
- Catches errors early, guides search at every step
- **Expensive** to train, domain-specific

### Reward Models: ORM vs. PRM

| Type | Scores | Signal | Training Cost | Use Case |
|------|--------|--------|---------------|----------|
| **ORM** (Outcome) | Final answer only | Binary (yes/no) | Easy | Best-of-N selection |
| **PRM** (Process) | Each reasoning step | Dense, step-by-step | Expensive, domain-specific | Tree search guidance |

### Frontier Lab Approaches (Speculative)

| Lab | Approach | Strengths |
|-----|----------|-----------|
| **OpenAI** (O-series) | CoT + PRM + Tree Search (possibly MCTS) | Math, code, complex reasoning |
| **Anthropic** (Claude) | Extended thinking with token budget | Analysis, writing, code |
| **DeepSeek** (R1) | Pure RL (GRPO) + verified rewards, no PRM | Math, reasoning; open-weight |
| **Google** (Gemini) | Thinking tokens + flash attention | Speed-optimized, pricing |

### Latency Concepts
- **TTFT (Time to First Token):** Includes all reasoning/thinking computation
- **Time to Final Answer:** Total generation time
- These are the two levers for user experience optimization

---

## 11. Post-Training: RLHF / RLVR / RLAIF

### Why RL Instead of SFT?
- SFT requires **expensive supervision data** — human experts must write full correct outputs
  - Example: The Vani Project for Indic languages requires boots on the ground in 600 districts, 5–10 language experts per language at ₹50K–1L/month, years of effort
- RL only needs **binary human feedback** (good / not good) — much cheaper to collect at scale

### RLHF Pipeline (Reinforcement Learning with Human Feedback)

```mermaid
graph TD
    S1["Step 1: Collect demonstration data<br/>(small SFT dataset)"] --> S2["Step 2: Generate outputs from LLM<br/>for various prompts"]
    S2 --> S3["Step 3: Human labelers rate outputs<br/>(good / not good)"]
    S3 --> S4["Step 4: Train a REWARD MODEL<br/>on human ratings"]
    S4 --> S5["Step 5: Reward model<br/>REPLACES the human"]
    S5 --> S6["Step 6: Use RL algorithm<br/>(PPO or GRPO) to update<br/>LLM weights based on<br/>reward model scores"]
```

### 5 Key RL Concepts in LLM Context

| RL Concept | LLM Equivalent |
|------------|---------------|
| **Agent** | The language model |
| **Environment** | The prompt + conversation context |
| **State** | Current token sequence / context |
| **Action** | Generated text (next token / response) |
| **Reward** | Score from reward model (proxy for human preference) |

### RL Policy

$$\pi(\text{action} \mid \text{state}) = \text{LLM}(\text{generated text} \mid \text{prompt})$$

The objective is to maximize expected reward:

$$\max_\theta \mathbb{E}_{x \sim \pi_\theta} \left[ R(x) \right]$$

### RL Algorithms Used

| Algorithm | Used By | Key Idea |
|-----------|---------|----------|
| **PPO** (Proximal Policy Optimization) | OpenAI | Clip policy updates to stay close to old policy |
| **GRPO** (Grouped Reward Policy Optimization) | DeepSeek | Group-level relative rewards, no critic model needed |

### SFT vs. RLHF Comparison

| Aspect | SFT | RLHF |
|--------|-----|------|
| **Loss signal** | Cross-entropy with ground truth | Reward model score |
| **Data needed** | Full correct outputs (expensive) | Binary feedback (cheaper) |
| **Who provides signal** | Human-generated answers | Reward model (trained on preferences) |
| **Weights updated** | Yes | Yes |
| **Scalability** | Limited by expert availability | Scales with binary annotations |

### Variants

| Variant | Full Name | Key Difference |
|---------|-----------|---------------|
| **RLHF** | RL with Human Feedback | Reward model trained on human preferences |
| **RLVR** | RL with Verifiable Rewards | No reward model — use deterministic verification (e.g., code execution, math proof checkers) |
| **RLAIF** | RL with AI Feedback | Use another AI model as the judge instead of humans |

---

## 12. Context Engineering vs. Fine-Tuning

### Context Engineering (No Weight Updates)

| Term | Status | Description |
|------|--------|-------------|
| **Prompt engineering** | Dying (for reasoning models) | Craft clever prompts to elicit behavior |
| **Context engineering** | Modern standard | Provide rich context + structured instructions + examples |

- Model checkpoint is **fixed** — only change what goes into the input
- Sufficient for **99.99%** of tasks for most users

### When Is Post-Training Actually Needed?

| Need Post-Training | Don't Need Post-Training |
|-------------------|------------------------|
| Very niche domains not covered by frontier models | Most software engineering tasks |
| Defense applications (need data provenance) | General business applications |
| Sovereign AI models (data sovereignty requirements) | Process engineering |
| Specialized robotics / embodied AI | Application layer development |

> *"Frontier models are enough to develop the application layer through context engineering for most users."*

---

## 13. Vision-Language-Action (VLA) Models

For domains beyond text (analog circuits, CNC machining, autonomous driving):

### Pipeline
1. **Collect egocentric data** — video from the operator's viewpoint + action labels
2. **Post-train** a vision-language model (e.g., Qwen 2.5 VL) on this data
3. The **action layer** is analogous to **tool calling** in text models

### Self-Driving Example

```mermaid
graph LR
    V["Driver's Visual Field<br/>(Camera Feed)"] --> VLM["Vision-Language<br/>Model"]
    A["Actions: Accelerator,<br/>Brake, Steering"] --> VLM
    VLM --> VLA["VLA Model<br/>(Predicts Actions<br/>from Visual Input)"]
```

- Collect driver's visual field + accelerator/brake/steering actions
- Train model to predict actions from visual input
- Extends the language model paradigm to **physical world interaction**

---

## 14. Key Questions from Class

| # | Question | Answer |
|---|----------|--------|
| 1 | Is attention always $O(n^2)$? | Yes for standard attention. Research on linear attention exists but is not mainstream yet. |
| 2 | What's the difference between layer norm and batch norm? | Layer norm normalizes across features (per token); batch norm normalizes across the batch dimension. |
| 3 | Why pre-norm instead of post-norm? | Pre-norm leads to more stable training in deep networks. The original paper used post-norm. |
| 4 | Why does the last token contain all information? | Causal attention — last token has attended to every preceding token through the stacked blocks. |
| 5 | What is the difference between GELU and SwiGLU? | SwiGLU adds a gating mechanism with 3 weight matrices; GELU is a smooth approximation of ReLU with 2. |
| 6 | Why not always use greedy (Top-1) decoding? | Deterministic output, no diversity — needed for Best-of-N and other inference scaling methods. |
| 7 | Is temperature a training or inference hyperparameter? | **Inference** — can be changed without retraining. |
| 8 | When should I fine-tune vs. use context engineering? | Context engineering for 99.99% of tasks. Fine-tune only for niche domains, defense, or sovereign AI. |
| 9 | What's the difference between RLHF and RLVR? | RLHF uses a learned reward model; RLVR uses deterministic verification (e.g., code execution). |
| 10 | What does the reward model look like? | Typically a smaller model (e.g., BERT-like classifier) that outputs a scalar reward score. |

---

## 15. Lecture Rating

| Criterion | Score (out of 10) | Comments |
|-----------|:-----------------:|---------|
| **Teaching Clarity** | 9/10 | Masterful walkthrough of the full transformer architecture. Each component was motivated before being introduced. The "draw it from memory at 3 AM" framing set clear expectations. |
| **Explanation Quality** | 9.5/10 | Temperature explanation via Platt scaling history was excellent. The SFT vs. RLHF comparison made the tradeoffs crystal clear. VLA models provided a compelling vision beyond text. |
| **Flow of Topics** | 8.5/10 | Ambitious scope — covered architecture, training, post-training, inference scaling, and RL in one session. The breadth was impressive but some transitions felt rushed. |
| **Depth of Coverage** | 9/10 | Inference-time compute scaling (4 methods) and RLHF pipeline were covered with unusual depth for an introductory course. The reward model ORM vs. PRM distinction was a strong addition. |
| **Student Engagement** | 8.5/10 | Good Q&A flow. The poll at the beginning was effective for gauging understanding. Industry anecdotes (data procurement, frontier lab approaches) kept attention high. |
| **Practical Relevance** | 9.5/10 | Industry-aware teaching — discussing data moats, HPC skills, salary packages, and the context engineering vs. fine-tuning decision gives students real-world orientation. |
| **Overall** | **9.0/10** | An exceptionally comprehensive lecture that took students from architecture details to the full training pipeline to cutting-edge inference techniques. The scope was ambitious — covering what many courses spread across 3–4 lectures — but the professor's clarity kept it cohesive. The GPT-2 assignment ties everything together practically. |

---

## Key Takeaways

1. **Full transformer pipeline:** Tokens → Embedding + Positional Encoding → N × (Masked Multi-Head Attention + Skip + LayerNorm + FFN + Skip + LayerNorm) → LM Head → Softmax → Sampling → Next Token
2. **Layer normalization** normalizes across the embedding dimension (not batch); **skip connections** solve vanishing gradients
3. **Activation evolution:** ReLU → GELU → SwiGLU (modern state-of-the-art)
4. **Decoding:** Logits → Temperature → Top-K/Top-P → Softmax → Sample
5. **Pre-training** is self-supervised next-token prediction; data mix is the competitive moat
6. **Post-training:** SFT (expensive, labeled data) vs. RLHF (cheaper, binary feedback)
7. **Inference-time scaling:** Chain-of-Thought, Best-of-N, Tree Search, Process Reward Models
8. **Context engineering** is sufficient for 99.99% of use cases — fine-tuning is rarely needed

---

### GPT-2 Assignment (GitHub Classroom)
- **Architecture:** 12 blocks, 117M parameters, 512 sequence length, 768 $D_{\text{model}}$, 3072 FFN hidden
- **Tasks:** Calculate parameter count, implement each component, visualize intermediate layers, fine-tune on a dataset of choice
- **Exercise:** Derive how 117M parameters arise from the 12-block architecture
- **Reflection:** Upload a hand-drawn transformer architecture diagram

---

*Notes generated from lecture transcript. Internal knowledge used to supplement mathematical formulations, historical context, and technical details.*

# DA225o Deep Learning — Lecture 6: The Transformer Architecture (GPT)
## Thursday, May 21, 2026 | Prof. Deepak Subramani, IISc

---

## Table of Contents
1. [Pre-Lecture Q&A](#1-pre-lecture-qa)
2. [What Is a Language Model?](#2-what-is-a-language-model)
3. [GPT as a Block Diagram](#3-gpt-as-a-block-diagram)
4. [Self-Attention: Intuition and Motivation](#4-self-attention-intuition-and-motivation)
5. [Level-Zero Self-Attention (Simplified)](#5-level-zero-self-attention-simplified)
6. [Query-Key-Value (QKV) Attention](#6-query-key-value-qkv-attention)
7. [The Full Attention Formula](#7-the-full-attention-formula)
8. [Causal (Masked) Self-Attention](#8-causal-masked-self-attention)
9. [Multi-Head Attention](#9-multi-head-attention)
10. [Positional Encoding](#10-positional-encoding)
11. [One Transformer Decoder Block: Full Pipeline](#11-one-transformer-decoder-block-full-pipeline)
12. [Key Questions from Class](#12-key-questions-from-class)
13. [Lecture Rating](#13-lecture-rating)

---

## 1. Pre-Lecture Q&A

**Q: Does the input layer also update weights?**
A: **No.** The input layer is a **pass-through layer** — it simply takes the data and passes it forward. There are **no weights** associated with the input layer.

**Q: Is the number of neurons in each layer a hyperparameter?**
A: **Yes** — it is a **model hyperparameter**. Distinguished from **algorithmic hyperparameters** (learning rate, optimizer choice like Adam/RMSProp/SGD).

---

## 2. What Is a Language Model?

### Definition
> A **language model** is any model that can **predict the probability of the next token** in a sequence of text that has been converted to embeddings.

### Key Characteristics
- Tokenized inputs → embedding space via **embedding matrix** → fed to model
- If the model can predict next token probability and generate it → it is a language model
- Behind the scenes: captures the **latent space of language** (statistical structure)

### Large Language Models (LLMs)
- Language models with **billions of parameters** trained on **trillions of tokens**
- Parameters (weights & biases) always live in **dense layers**
- When large enough → exhibit **emergent abilities** (perform tasks never explicitly trained for)
- A fully-trained LLM is essentially a "sophisticated lookup table" — a complex search in high-dimensional space
- The transformer architecture makes this search **tractable**

---

## 3. GPT as a Block Diagram

### Example: Input = "the train left the"

<!-- [DIAGRAM PLACEHOLDER: Professor showed a block diagram of GPT — input tokens at the bottom, going through transformer blocks, outputting a probability distribution over the vocabulary at the top. The word "station" had the highest probability bar.] -->

```mermaid
graph TD
    A["Input: 'the train left the'"] --> B["Token Embeddings"]
    B --> C["Transformer Block 1"]
    C --> D["Transformer Block 2"]
    D --> E["..."]
    E --> F["Transformer Block N"]
    F --> G["Probability Distribution<br/>over Vocabulary"]
    G --> H["Next Token: 'station'<br/>(highest probability)"]
```

### Autoregressive Generation
1. Input: "the train left the" → Predict: "station"
2. Input: "the train left the station" → Predict next word
3. Repeat until done

### The Classification Connection
- The output layer produces a **probability distribution over the entire vocabulary** (e.g., 20,000-50,000 tokens)
- This is a **multi-class classification problem** — pick the correct next token
- Same principle as MNIST classification, but with ~200,000 classes instead of 10

---

## 4. Self-Attention: Intuition and Motivation

### Context Determines Meaning

**Example:** "She is eating a green apple"
- "eating" ↔ "apple" → **high attention** (strong semantic relationship)
- "green" ↔ "apple" → **high attention** (modifier relationship)
- "eating" ↔ "green" → **low attention** (weak direct relationship)

**Example of ambiguity:** The word "station" could mean:
- Train station, pizza station, police station, space station
- **Only context** (surrounding words) can disambiguate

> *"When humans speak face-to-face, non-verbal cues assign meaning. In written text, the same words can mean differently because tone and delivery are absent. Self-attention is the mechanism that resolves this ambiguity."*

### What Self-Attention Does
**Goal:** Convert **context-agnostic** token embeddings into **context-aware** vector representations.

- Each token starts with ONE fixed embedding from the vocabulary (e.g., "station" always gets the same vector regardless of context)
- Self-attention **modulates** each token's embedding by having it attend to all other tokens

---

## 5. Level-Zero Self-Attention (Simplified)

### Example: "The train left the station on time" (7 tokens)

**Step 1:** Each word has a vector representation in embedding space.

**Step 2:** Calculate **relevancy scores** using **dot products** between every pair:
- station · the, station · train, station · left, station · station, station · on, station · time
- Produces 7 scores per word

**Step 3:** Repeat for every word → $7 \times 7$ **attention score matrix**

**Step 4:** For each word, use its column of scores as weights

**Step 5:** Weighted sum of all token vectors → **context-aware representation**

$$\text{output}_i = \sum_j \text{score}(x_i, x_j) \cdot x_j$$

### Critical Properties
- Output has the **same dimensionality** as the input embedding (it's a weighted **vector** sum, not scalar)
- For $n$ tokens: $n^2$ attention scores needed → computational complexity is $O(n^2)$

### The Problem: No Learnability!
In this simplified version, there are **no learnable parameters** — just dot products and sums. The whole premise of deep learning requires parameters to learn.

→ This motivates the **Query-Key-Value mechanism**.

---

## 6. Query-Key-Value (QKV) Attention

### Origin: Search Engine Inspiration

The QKV mechanism was inspired by **search engines** (fitting, since the "Attention is All You Need" paper came from Google, 2017):

| Component | Search Engine | Self-Attention |
|-----------|--------------|----------------|
| **Values (V)** | Items in database (images, pages) | Token representations (actual content) |
| **Keys (K)** | Tags/labels of items | Projections used for matching |
| **Query (Q)** | User search query | What each token is "looking for" |

> A search engine computes Query · Key to find matches, then retrieves Values. Vaswani et al. adapted this: compute a **weighted average** of Q·K × V.

### The QKV Mechanism

**Step 1:** Transform each input embedding using **three separate dense layers**:

$$Q_i = W_Q \cdot X_i \qquad K_i = W_K \cdot X_i \qquad V_i = W_V \cdot X_i$$

- $W_Q$, $W_K$, $W_V$ are **learnable weight matrices** (dense layer parameters)
- The SAME $W_Q$ operates on ALL tokens; same for $W_K$ and $W_V$
- **This is where learnability lives** in the attention mechanism

> **Key insight:** In the level-zero (simplified) version, $W_Q = W_K = W_V = I$ (identity matrix). In the real version, they are **learned**.

**Step 2:** Calculate attention scores:

$$\text{score}_{ij} = Q_i \cdot K_j$$

**Step 3:** Scale by $\sqrt{d}$ for numerical stability:

$$\text{scaled\_score}_{ij} = \frac{Q_i \cdot K_j}{\sqrt{d}}$$

> In the original paper: $d = 64$, so $\sqrt{d} = 8$. This is a **heuristic** — another value would also work.

**Step 4:** Apply **softmax** to normalize to probabilities:

$$\alpha_{ij} = \text{softmax}\left(\frac{Q_i \cdot K_j}{\sqrt{d}}\right) = \frac{e^{\text{scaled\_score}_{ij}}}{\sum_k e^{\text{scaled\_score}_{ik}}}$$

**Step 5:** Weighted sum of value vectors:

$$Z_i = \sum_{j=1}^{T} \alpha_{ij} \cdot V_j$$

<!-- [DIAGRAM PLACEHOLDER: Professor drew the QKV mechanism — input X going through three parallel dense layers (W_Q, W_K, W_V) to produce Q, K, V matrices. Then Q·K^T → scale → softmax → multiply by V → output Z] -->

```mermaid
graph LR
    X["Input X"] --> WQ["W_Q (Dense)"]
    X --> WK["W_K (Dense)"]
    X --> WV["W_V (Dense)"]
    WQ --> Q["Q (Queries)"]
    WK --> K["K (Keys)"]
    WV --> V["V (Values)"]
    Q --> DOT["Q · K^T"]
    K --> DOT
    DOT --> SCALE["÷ √d"]
    SCALE --> SOFT["Softmax"]
    SOFT --> MUL["× V"]
    V --> MUL
    MUL --> Z["Z (Context-Aware<br/>Representations)"]
```

---

## 7. The Full Attention Formula

### Matrix Form (The Famous Equation)

$$\boxed{\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V}$$

### Learnable Parameters in One Attention Block
- $W_Q$ (query projection matrix)
- $W_K$ (key projection matrix)
- $W_V$ (value projection matrix)
- Plus biases for each

### Dimensions
For sequence length $T$ and embedding dimension $d$:
- $Q, K, V$: each $T \times d$
- $QK^T$: $T \times T$ (the attention score matrix)
- Output: $T \times d$ (same shape as input)

---

## 8. Causal (Masked) Self-Attention

### The Problem
When computing $Q_i \cdot K_j$ for all $j$ from 1 to $T$, the model uses tokens **to the right** of position $i$ — this is **information leakage from the future**. During generation, future tokens don't exist yet.

### The Solution: Attention Mask
Set the upper-right triangle of $QK^T$ to $-\infty$ before softmax:

$$\text{Masked}(QK^T)_{ij} = \begin{cases} Q_i \cdot K_j & \text{if } j \leq i \\ -\infty & \text{if } j > i \end{cases}$$

After softmax, $e^{-\infty} = 0$, so future tokens contribute **nothing**.

The result is a **lower triangular** attention matrix.

### Example: "A robot must obey orders"
When processing "robot" (position 2):
- ✅ Attends to: "A" (pos 1), "robot" (pos 2)
- ❌ Masked out: "must" (pos 3), "obey" (pos 4), "orders" (pos 5)

### Modified Formula

$$Z_i = \sum_{j=1}^{\mathbf{i}} \text{softmax}\left(\frac{Q_i \cdot K_j}{\sqrt{d}}\right) V_j$$

Note: summation limit is $i$ (current position), not $T$ (full sequence).

### Terminology
- **Masked self-attention** = **Causal attention**
  - ⚠️ **CAUSAL**, not "casual" — the professor noted students in previous years wrote "casual attention" in exams!
- With masking → **Decoder block** (GPT uses this)
- Without masking → **Encoder block** (BERT uses this)

```mermaid
graph LR
    subgraph "Attention Mask (5 tokens)"
        direction TB
        M["
        1  0  0  0  0
        1  1  0  0  0
        1  1  1  0  0
        1  1  1  1  0
        1  1  1  1  1
        "]
    end
    style M text-align:left
```

> *"1 = attend, 0 = masked (-∞ before softmax). Each row is a token; it can only attend to tokens at its position or earlier."*

---

## 9. Multi-Head Attention

### Analogy
> The professor referenced **Fluffy** (the three-headed dog from Harry Potter) — each head can look in a different direction simultaneously.

### Mechanism
Instead of one attention head on the full embedding dimension:

1. **Split** embedding dimension across $h$ heads
2. Each head operates **independently** on its subspace
3. **Concatenate** outputs back to full dimension

### Example: GPT-2
- $D_{\text{model}} = 768$, $h = 12$ heads
- Each head: $768 \div 12 = 64$ dimensions
  - Head 1: dimensions 1–64
  - Head 2: dimensions 65–128
  - ...
  - Head 12: dimensions 705–768

### Per Head
Each head $h$ has its own:
- $W_Q^{(h)}$: $64 \times 64$
- $W_K^{(h)}$: $64 \times 64$
- $W_V^{(h)}$: $64 \times 64$

Standard Q·K·V attention happens independently within each head.

### After All Heads
1. **Concatenate** 12 outputs (each 64-dim) → back to 768-dim
2. Pass through additional **dense layers**

### Total Learnable Parameters
$$\text{Params} = h \times (3 \times d_{\text{head}}^2) + \text{dense layer params after concat}$$

For GPT-2: $12 \times (3 \times 64^2) = 12 \times 12{,}288 = 147{,}456$ (just for QKV) + output projection

### Benefits of Multi-Head Attention
1. **Specialization**: Different heads learn different linguistic aspects (grammar, noun-verb agreement, semantic relationships)
2. **Parallelism**: Heads compute independently — GPU-friendly
3. **Efficiency**: Factoring into subspaces (inspired by **depthwise separable convolutions** in CNNs)

> *"Deep learning is highly empirical: 'If it works, it works.' We hypothesize that heads specialize, but cannot formally prove it."*

<!-- [DIAGRAM PLACEHOLDER: Professor drew multi-head attention — input embedding split across heads, each head doing QKV independently, outputs concatenated, then passed through a dense layer] -->

```mermaid
graph TD
    X["Input: SeqLen × 768"] --> S["Split across 12 heads"]
    S --> H1["Head 1<br/>64-dim QKV"]
    S --> H2["Head 2<br/>64-dim QKV"]
    S --> H3["..."]
    S --> H12["Head 12<br/>64-dim QKV"]
    H1 --> C["Concatenate<br/>→ 768-dim"]
    H2 --> C
    H3 --> C
    H12 --> C
    C --> D["Dense Layer<br/>(Output Projection)"]
    D --> O["Output: SeqLen × 768"]
```

---

## 10. Positional Encoding

### The Problem
The attention mechanism has **no inherent notion of word order**. "The dog chased the cat" and "The cat chased the dog" would produce identical attention scores without positional information.

### The Solution
Add **positional encoding** to word embeddings before feeding into the transformer:

$$\text{Input}_i = \text{WordEmbedding}_i + \text{PositionalEncoding}_i$$

### Properties
- Positional encoding has the **same dimension** as the word embedding ($D_{\text{model}}$)
- Can be **learned** through a dense layer (modern practice) or use **sine/cosine functions** (original paper)
- Result: "embedding with the time signal" — encodes both semantic meaning AND position

---

## 11. One Transformer Decoder Block: Full Pipeline

### Step-by-Step

```mermaid
graph TD
    A["1. Input Tokens<br/>'thinking machines'"] --> B["2. Tokenization<br/>→ Vocabulary Indices"]
    B --> C["3. Embedding Matrix<br/>→ D-dim vectors"]
    C --> D["4. + Positional Encoding"]
    D --> E["5. Multi-Head<br/>Masked Attention"]
    E --> F["6. Concatenate Heads"]
    F --> G["7. Dense Layers<br/>(Feed-Forward Network)"]
    G --> H["8. Output<br/>Context-Aware Representations"]
    H --> I["Repeat for N blocks"]
```

### Key Dimensions (GPT-2)

| Component | Dimension |
|-----------|-----------|
| Token embedding | 768 |
| Positional encoding | 768 |
| Input to attention | SeqLen × 768 |
| Per-head QKV | SeqLen × 64 |
| Number of heads | 12 |
| Output of attention | SeqLen × 768 |
| FFN hidden dimension | 3,072 |
| Number of blocks | 12 |

### Why the Last Token Matters
Since causal attention is used, the **last token's representation** contains a summary of all preceding information. This last token is passed to the **language model head** to predict the next token.

### What Was Left for Saturday's Lecture (May 23)
1. **Skip connections** (residual connections) — for gradient flow
2. **Layer normalization** — for training stability
3. **Activation functions** in dense layers
4. **Language model head / decoding** — sampling strategies

---

## 12. Key Questions from Class

| # | Question | Answer |
|---|----------|--------|
| 1 | Does the input layer update weights? | No — pass-through, no weights |
| 2 | Is #neurons per layer a hyperparameter? | Yes — a model hyperparameter |
| 3 | Why pairwise dot products in attention? | Full context — maximum information from every token pair |
| 4 | Does self-attention dynamically modify embeddings? | Yes — based on neighboring tokens in context |
| 5 | Why self-attention if embeddings already have meaning? | Embeddings are context-agnostic; self-attention makes them context-aware |
| 6 | After weighted sum, is the result a scalar? | **No** — same dimensionality as embedding (vector summation) |
| 7 | Why multiply by V after computing attention weights? | V is actual content; Q·K gives relevance scores; multiplying by V produces context-aware representation |
| 8 | What's missing from the simplified attention? | Learnable parameters — solved by QKV dense layers |
| 9 | In the level-zero case, what are $W_Q$, $W_K$, $W_V$? | Identity matrices |
| 10 | How does gradient flow with many attention heads? | Skip connections (covered in next lecture) |

---

## 13. Lecture Rating

| Criterion | Score (out of 10) | Comments |
|-----------|:-----------------:|---------|
| **Teaching Clarity** | 9.5/10 | Exceptionally clear build-up from intuition → simplified attention → QKV → masking → multi-head. The progression was pedagogically excellent. |
| **Explanation Quality** | 9/10 | The search engine analogy for QKV was brilliant. Multiple examples (eating green apple, train station ambiguity) made abstract concepts concrete. |
| **Flow of Topics** | 9.5/10 | Perfect logical flow — each concept naturally motivated the next. Level-zero attention's lack of learnability naturally led to QKV. The causal masking motivation was clear. |
| **Student Engagement** | 8.5/10 | Active Q&A throughout. Professor addressed chat questions in real-time. Good correction of misconceptions (scalar vs. vector output, context-agnostic vs. aware). |
| **Mathematical Rigor** | 9/10 | All formulas derived step by step. Dimensions tracked at every stage. The $\sqrt{d}$ scaling was honestly explained as a heuristic. |
| **Overall** | **9.1/10** | One of the best single-lecture explanations of self-attention and the transformer mechanism. The layered approach (simple → full) is ideal for building understanding. The lecture goal ("be able to draw this from memory even if woken from deep sleep") was achievable given the clarity. |

---

## Key Takeaways
1. A **language model** predicts the next token — every step is a classification problem
2. **Self-attention** converts context-agnostic embeddings into context-aware representations
3. **QKV mechanism** introduces learnable parameters via three projection matrices
4. **Scaling by $\sqrt{d}$** is a numerical stability heuristic
5. **Causal masking** prevents attending to future tokens (lower triangular mask)
6. **Multi-head attention** splits the embedding space across heads for specialization and parallelism
7. **Positional encoding** adds sequence order information to embeddings

---

*Notes generated from lecture transcript. Internal knowledge used to supplement mathematical formulations.*

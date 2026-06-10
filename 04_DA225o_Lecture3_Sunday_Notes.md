# DA 225o Deep Learning (Summer 2026) — Lecture 3 Notes (Sunday Session)

**Course:** DA 225o Deep Learning  
**Session:** Sunday Session (Lecture 3)  
**Institution:** Indian Institute of Science (IISc), Bangalore  
**Department:** Computational and Data Sciences (CDS)  
**Instructor:** Prof. Deepak Subramani  
**Lecture Duration:** ~3 hours 20 minutes (with 15-min break)  

---

## Table of Contents

1. [Introduction & Today's Roadmap](#1-introduction--todays-roadmap)
2. [Book Recommendations for Deep Learning & AI](#2-book-recommendations-for-deep-learning--ai)
3. [Computer Vision Tasks — Classical View](#3-computer-vision-tasks--classical-view)
4. [Vision Language Models (VLMs) — The Unified View](#4-vision-language-models-vlms--the-unified-view)
5. [NLP Tasks — Easy to Hard Spectrum](#5-nlp-tasks--easy-to-hard-spectrum)
6. [From Task-Specific Models to Foundation Models](#6-from-task-specific-models-to-foundation-models)
7. [Tokenization — Unified Input Representation](#7-tokenization--unified-input-representation)
8. [Token Fertility & Language Representation Bias](#8-token-fertility--language-representation-bias)
9. [Why Subword Tokenization?](#9-why-subword-tokenization)
10. [Byte Pair Encoding (BPE) — Algorithm & Walkthrough](#10-byte-pair-encoding-bpe--algorithm--walkthrough)
11. [BPE at Scale — GPT Vocabulary Sizes](#11-bpe-at-scale--gpt-vocabulary-sizes)
12. [Advantages of BPE & Vocabulary Building as Art](#12-advantages-of-bpe--vocabulary-building-as-art)
13. [One-Hot Encoding & Word Embeddings](#13-one-hot-encoding--word-embeddings)
14. [Image Tokenization — Patchification](#14-image-tokenization--patchification)
15. [Audio Tokenization — Log Mel Spectrogram](#15-audio-tokenization--log-mel-spectrogram)
16. [Multimodal Embedding — Common Representation Space](#16-multimodal-embedding--common-representation-space)
17. [Neural Networks — Layers, Neurons & Activation Functions](#17-neural-networks--layers-neurons--activation-functions)
18. [Decision Boundaries & TensorFlow Playground](#18-decision-boundaries--tensorflow-playground)
19. [Q&A Highlights](#19-qa-highlights)
20. [Key Takeaways & Lecture Rating](#20-key-takeaways--lecture-rating)

---

## 1. Introduction & Today's Roadmap

Prof. Subramani outlined the lecture's goal:
- Today's focus: **Deep learning aspects behind LLMs**
- The transformer model has multiple components — will take **6–10 hours** to understand each one
- Prof. has developed a **unified, condensed view** of deep learning for AI over 2 years of teaching
- Roadmap: Computer Vision → NLP Tasks → Tokenization → Embeddings → Neural Networks

> **Key Quote:** *"We are going to look at the deep learning aspects that are behind LLMs."*

---

## 2. Book Recommendations for Deep Learning & AI

Prof. recommended several books for different levels of depth:

### Must-Buy Books (Top 3 Recommendations)

| # | Book | Author(s) | Focus |
|---|------|-----------|-------|
| 1 | *Build a Large Language Model from Scratch* | Sebastian Raschka | Build every transformer component in PyTorch |
| 2 | *AI Engineering* | Chip Huyen | AI ops, ML ops, deployment at scale |
| 3 | *Generative AI System Design Interview* | Aminian & Shank | Interview prep, case studies, system design |

### Additional References

| Book | Author(s) | Notes |
|------|-----------|-------|
| *Hands-on ML with Scikit-Learn, Keras, TensorFlow* | Aurélien Géron | Comprehensive but takes 3–4 years; PyTorch variant available |
| *Practical NLP* | — | No math, application-level, easiest of 3 NLP books |
| *NLP with Transformers (Hugging Face)* | — | Mid-ground, practical with HuggingFace library |
| *Transformers for NLP* | Denis Rothman | Deep technical, covers PyTorch & TensorFlow |
| *OpenAI Cookbook* | OpenAI | Practical Gen AI recipes |

> **Prof's Advice:** *"If you buy 3 books, buy Sebastian's, Chip's, and Aminian's."*

---

## 3. Computer Vision Tasks — Classical View

### Task Hierarchy: Simple → Complex

```
┌──────────────────────────────────────────────────────────────────────┐
│              COMPUTER VISION TASK HIERARCHY                          │
│                                                                      │
│  IMAGE CLASSIFICATION                                                │
│  ├── Single-label multi-class: 1 of N categories (e.g., 1 of 1000) │
│  └── Multi-label: Binary per class (bike? yes/no, person? yes/no)   │
│                                                                      │
│  OBJECT DETECTION                                                    │
│  ├── Output: Bounding boxes (center_x, center_y, width, height)     │
│  ├── Max N objects × 4 numbers per object                           │
│  └── Intermediate complexity between classification & segmentation   │
│                                                                      │
│  IMAGE SEGMENTATION                                                  │
│  ├── Pixel-level classification (every pixel → class label)          │
│  ├── 1MP image = 1 million classifications                          │
│  ├── Semantic: All persons = same label                              │
│  ├── Instance: Each person = different label                         │
│  └── Panoptic: Combines semantic + instance                         │
│                                                                      │
│  CAPTION GENERATION                                                  │
│  ├── Option A: 2 classifications (subject + activity)               │
│  └── Option B: Vision Language Model (image → text directly)        │
└──────────────────────────────────────────────────────────────────────┘
```

### Segmentation Use Case
- **Self-driving cars:** Scene understanding requires pixel-level classification
- **Cost:** Extremely expensive — a 1-megapixel image requires 1 million individual classifications

---

## 4. Vision Language Models (VLMs) — The Unified View

### The Paradigm Shift

| Aspect | Classical CV | VLM Approach |
|--------|-------------|--------------|
| Architecture | Task-specific model per task | One model for all CV tasks |
| Input | Image only | Image + Text question |
| Output | Task-specific (class, box, mask) | Natural language answer |
| Maintenance | Multiple specialized models | Single foundation model |

### Key Insight: All CV Tasks → Visual Question Answering

```
┌───────────────────────────────────────────────────────────┐
│          VLM COLLAPSES ALL CV TASKS INTO VQA              │
│                                                           │
│  Classification → "What is in this image?"                │
│  Detection      → "Where are the objects?"                │
│  Segmentation   → "Which pixels belong to the person?"    │
│  Captioning     → "Describe this image."                  │
└───────────────────────────────────────────────────────────┘
```

### VLM Clarifications
- **Claude:** A language model that accepts image input but produces **only text output** → it is a VLM
- **Gemini:** Truly multimodal — can produce text, audio, AND image output
- **Edge deployment:** Lightweight VLMs exist; iPhones can run full VLMs; low-end SoCs may not
- VLM inference is **slower than CNN today**, but going forward will be competitive
- **Trade-off:** One model for all tasks vs. maintaining multiple specialized models

> **Key Quote:** *"The model is not trying to understand anything. It is simply doing input-output matching — a pattern recognition neural network."*

---

## 5. NLP Tasks — Easy to Hard Spectrum

### Difficulty Scale

```
┌─────────────────────────────────────────────────────────────────────┐
│                  NLP TASK DIFFICULTY SPECTRUM                        │
│                                                                     │
│  EASY (Rule-Based)                                                  │
│  ├── Spell checking (dictionary matching)                           │
│  └── Keyword-based information retrieval (Google Search, PageRank)  │
│                                                                     │
│  EASY (Classical ML)                                                │
│  ├── Topic modeling                                                 │
│  └── Text classification / Intent detection                        │
│      (e.g., credit card support vs returns vs sales)               │
│                                                                     │
│  MEDIUM                                                             │
│  ├── Information extraction                                         │
│  ├── Closed-domain conversational agents (e.g., Chipotle bot)      │
│  └── Text summarization                                             │
│                                                                     │
│  HARD                                                               │
│  ├── Question answering                                             │
│  ├── Machine translation                                           │
│  └── Open-domain conversational agents (ChatGPT, Claude)           │
└─────────────────────────────────────────────────────────────────────┘
```

> **Key Insight:** *"ALL tasks can be formulated as question answering. If we solve question answering correctly, we have solved all problems correctly."*

---

## 6. From Task-Specific Models to Foundation Models

### The Evolution

```mermaid
graph LR
    A["Old Paradigm"] --> B["Collect task-specific data"]
    B --> C["Train specialized architecture"]
    C --> D["Deploy"]
    D --> E["Monitor for drift"]
    E --> F["Retrain"]
    
    G["New Paradigm"] --> H["One Transformer-based<br/>Foundation Model"]
    H --> I["Handles ALL tasks<br/>via conversation / VQA"]
```

| Aspect | Old Paradigm | New Paradigm |
|--------|-------------|--------------|
| Models | One per task | One for all tasks |
| Architecture | Task-specific design | Transformer-based foundation model |
| Data | Task-specific collection | Internet-scale pre-training |
| Input handling | Modality-specific pipeline | Unified tokenization |
| Maintenance | Retrain per task | Fine-tune or prompt |

### The Unifying Need
- Multiple input modalities (text, image, audio) must be represented in a **common format**
- This leads to the concept of **TOKENIZATION**

---

## 7. Tokenization — Unified Input Representation

### What is a Token?
> **Token** = smallest unit of input modality that the model can process

### Tokenization by Modality

| Modality | Token Type | Vocabulary Needed? | Details |
|----------|-----------|-------------------|---------|
| **Text** | Subwords | Yes (BPE vocabulary) | Not characters, not full words — subword units |
| **Image** | Patches | No (already RGB numbers) | 16×16 patches typical; sliding window patchification |
| **Audio** | Time-window vectors | No (physics-based) | Log Mel spectrogram features |

### Text Tokenization: Why Subwords?

```
┌─────────────────────────────────────────────────────────────────┐
│  CHARACTER-LEVEL          SUBWORD-LEVEL          WORD-LEVEL     │
│  t-o-k-e-n-i-z-a-t-i-o-n    token + ization      tokenization │
│                                                                 │
│  Too granular ✗           Just right ✓           Too coarse ✗   │
│  No semantic info         Preserves meaning      OOV problems   │
│  Very long sequences      Balanced length        Fixed vocab    │
└─────────────────────────────────────────────────────────────────┘
```

### Image Tokenization: Raw Pixels vs Patches

```
┌─────────────────────────────┐
│  Original Image             │
│  ┌───┬───┬───┐              │
│  │ 1 │ 2 │ 3 │  ← Patches  │
│  ├───┼───┼───┤    arranged  │
│  │ 4 │ 5 │ 6 │    as a      │
│  ├───┼───┼───┤    sequence  │
│  │ 7 │ 8 │ 9 │              │
│  └───┴───┴───┘              │
│  → [P1, P2, P3, ... P9]    │
│  Each patch = one token     │
└─────────────────────────────┘
```

- Patches can be raw RGB values (flattened) or processed (convolution, Fourier transform, wavelet)
- No vocabulary needed for images — RGB values are already numerical

---

## 8. Token Fertility & Language Representation Bias

### What is Token Fertility?
> **Token Fertility** = number of tokens generated for the same-length input in different languages

| Language | Token Fertility | Representation |
|----------|----------------|----------------|
| English | Lower (fewer tokens) | Well-represented in vocabulary |
| Hindi | Higher (more tokens) | Underrepresented in vocabulary |

### Implications
- GPT vocabulary = **200K tokens** covering ~180 languages
- English is **overrepresented**; Hindi and other Indic languages are **underrepresented**
- Hindi text costs **more tokens** → more expensive to process
- Creates scope for **Indic language models** (Saravam, Bharat GPT, Kannada GPT)

> **Fun Fact:** GPT deep research mode sometimes **reasons in Chinese internally** because certain concepts require fewer tokens in Chinese.

### Interview Question
> **Q:** You send 80 input tokens, get 150 output tokens, but usage shows 5,000 tokens. Why?  
> **A:** Intermediate reasoning tokens between the assistant and the language model (agentic loop interaction) — those tokens are consumed but never shown to you.

---

## 9. Why Subword Tokenization?

### Human Analogy
- Humans read new words via **subword recognition**
- "tokenization" → "token" + "ization" (both familiar subwords)

### Prof's Daughter Anecdote
> *"If I tell her I have a 'presentation', she will say 'Oh, why don't you have an absentation?' — She replaced 'present' (from present/absent at school) with 'absent' + 'ation'. That's subword processing in the human brain."*

### Why BPE Won
- Between 1980 and ~2019, many tokenization schemes were developed
- **Byte Pair Encoding** was chosen as the de facto scheme for modern AI systems
- More information content in subwords than any other form

---

## 10. Byte Pair Encoding (BPE) — Algorithm & Walkthrough

### BPE Algorithm Steps

```mermaid
flowchart TD
    A["Start: UTF-8 characters<br/>(256 base tokens)"] --> B["Take vocabulary-building corpus"]
    B --> C["Count all bigram pairs<br/>in the corpus"]
    C --> D["Find most frequent pair"]
    D --> E["Create merge rule:<br/>char1 + char2 → merged"]
    E --> F["Add merged token<br/>to vocabulary"]
    F --> G{Reached desired<br/>vocab size?}
    G -->|No| C
    G -->|Yes| H["Vocabulary complete!<br/>Merge rules learned"]
    H --> I["ENCODING NEW TEXT:<br/>Split into chars →<br/>apply merge rules in order"]
```

### Detailed Walkthrough Example

**Corpus:** "low" ×5, "lower" ×2, "newest" ×6

**Initial vocabulary:** {E, L, N, O, R, S, T, W, .} (9 characters)

| Step | Most Common Pair | Merge Rule | New Vocab Entry |
|------|-----------------|------------|-----------------|
| 1 | W + E (8 times) | W, E → WE | WE |
| 2 | L + O (7 times) | L, O → LO | LO |
| 3 | N + E (6 times) | N, E → NE | NE |
| 4 | NE + WE (6 times) | NE, WE → NEWE | NEWE |
| 5 | NEWE + S (6 times) | NEWE, S → NEWES | NEWES |
| 6 | NEWES + T (6 times) | NEWES, T → NEWEST | NEWEST |

**Final vocabulary:** 9 original + 6 new = **15 tokens**

### Encoding New Text: "low newest"

```
Step 0: L O W   N E W E S T        (character split)
Step 1: L O W   N E WE S T          (apply W+E → WE)
Step 2: LO W    N E WE S T          (apply L+O → LO)
Step 3: LO W    NE WE S T           (apply N+E → NE)
Step 4: LO W    NEWE S T            (apply NE+WE → NEWE)
Step 5: LO W    NEWES T             (apply NEWE+S → NEWES)
Step 6: LO W    NEWEST              (apply NEWES+T → NEWEST)

Result: [LO] [W] [NEWEST]  → 3 tokens
```

### Key Design Choices

| Parameter | Description | GPT-2 | GPT-4 |
|-----------|-------------|-------|-------|
| Base characters | UTF-8 encoding | 256 | 256 |
| Merge rules | Number of learned rules | 50,000 | ~200,000 |
| Total vocab size | Base + merges | 50,256 | ~200,000 |
| Merge strategy | Always pairs (bigrams) | ✓ | ✓ |
| Tie-breaking | First encountered pair | Heuristic | Heuristic |

### Complexity

| Phase | Complexity | Frequency |
|-------|-----------|-----------|
| Vocabulary building | O(N²) per merge step | One-time |
| Inference (encoding) | O(vocab_size) — apply rules in order | Every input |

> **Key Quote:** *"BPE always merges pairs (bigrams), never trigrams — that's why it's called byte PAIR encoding."*

---

## 11. BPE at Scale — GPT Vocabulary Sizes

### Tiktokenizer Demo

Prof. demonstrated the **tiktokenizer** tool showing how text gets tokenized:

**Example:** "I love Data Science" with O200K base vocabulary:

| Token | Vocabulary Index |
|-------|-----------------|
| "I" | 40 |
| " love" | 3,047 |
| " Data" | 1,238 |
| " Science" | 11,226 |

- Space is included as part of the token (leading space convention)
- Index 11,226 means it was learned as the (11,226 - 256)th merge rule

### Name Tokenization Bias
- **"Andrew"** → single token (present in vocabulary)
- **"Deepak"** → split into subwords (NOT in vocabulary as single entry)
- Western names are overrepresented; Indian names underrepresented
- Reflects geographic bias in training corpus

### GPT = Generative Pre-Trained Transformer
- GPT is **not a trademark** — it describes the architecture
- Claude, Gemini, Grok — all are generative pre-trained transformer models
- All use BPE for tokenization

### Transformer Architecture Legacy
> *"The Transformer paper will get the 'Test of Time' award in 2027 (10 years). Silicon vendors (NVIDIA, Intel, AMD, TSMC) have baked attention operations into hardware — it's now very hard to replace transformers."*

---

## 12. Advantages of BPE & Vocabulary Building as Art

### Why BPE Works

1. **No OOV (Out-of-Vocabulary) problem:** Individual characters are always in vocabulary → every sentence can be tokenized
2. **Efficient tokenization:** Merge rules applied in order guarantee consistent, deterministic results
3. **Balances common words, subwords, prefixes, suffixes** when trained on representative corpus

### Vocabulary Building Challenges

| Challenge | Description |
|-----------|-------------|
| Unintuitive splits | Poor corpus mix can create nonsensical subword tokens |
| Proper nouns | Reddit usernames leaked into GPT-2 vocabulary (Andrej Karpathy's minBPE tutorial) |
| Human editing | Merge rules are not fully automated — human edits happen |
| Special tokens | `<|im_start|>`, `<|im_sep|>` etc. added manually to vocabulary |
| Vocabulary expansion | Adding 50K tokens to pre-trained 100K model — retrain from scratch? Research open question |

> **Key Quote:** *"This vocabulary building exercise is actually an art."*

---

## 13. One-Hot Encoding & Word Embeddings

### From Token Index to Vector Representation

```mermaid
flowchart LR
    A["Input Text"] --> B["Tokenizer<br/>(BPE)"]
    B --> C["Token Indices<br/>(integers)"]
    C --> D["One-Hot Encoding<br/>(vocab_size × 1)"]
    D --> E["Embedding Matrix W<br/>(emb_dim × vocab_size)"]
    E --> F["Embedding Vector<br/>(emb_dim × 1)"]
```

### One-Hot Encoding

| Property | Description |
|----------|-------------|
| Dimension | Vocabulary size (e.g., 200,000 × 1) |
| Values | All zeros except position = vocabulary index → 1 |
| Limitation | Treats all words as **orthogonal** (independent) |
| Dot product | Between any 2 one-hot vectors = **0** (wrong assumption!) |

### The Problem with Orthogonality

**Example: closet, cupboard, toilet**

| Context | closet ↔ cupboard | closet ↔ toilet |
|---------|-------------------|-----------------|
| American English | Same meaning (close vectors) | Different (orthogonal) |
| Indian English | Different (orthogonal) | Similar meaning (close) |

> **Key Insight:** Word vectors must have **mathematical distances that reflect semantic distances** — one-hot encoding fails at this.

### Embedding Layer

```
┌─────────────────────────────────────────────────────────────┐
│  EMBEDDING TRANSFORMATION                                    │
│                                                              │
│  Input:  200K × 4  (one-hot encoded, 4 tokens)              │
│  Weight: 256 × 200K (embedding matrix — LEARNED)             │
│  Output: 256 × 4   (embedding vectors, 4 tokens)            │
│                                                              │
│  E = W × I                                                   │
│                                                              │
│  W is learned end-to-end with the final task                 │
└─────────────────────────────────────────────────────────────┘
```

### Desired Embedding Properties (Post-Facto)

```
┌─────────────────────────────────────────────────────────┐
│  king ─────── queen                                      │
│    │            │         Same distance = gender          │
│  man ─────── woman                                       │
│                                                          │
│  walking ──── walked                                     │
│    │            │         Same distance = tense           │
│  swimming ── swam                                        │
│                                                          │
│  India ────── Delhi                                      │
│    │            │         Same distance = capital         │
│  France ──── Paris                                       │
└─────────────────────────────────────────────────────────┘
```

### Deep Learning Philosophy on Embeddings

> *"We do NOT design the architecture to ensure similar words come close. We train end-to-end, and it so happens that after training, they appear close together. This is a post-facto explanation, not a design constraint."*

### Key Terminology

| Term | Definition |
|------|-----------|
| **Hyperparameter** | Design choice made by modeler (vocab size, embedding dimension) |
| **Parameter** | Weights and biases LEARNED during training |
| **Embedding dimension** | Size of the learned vector representation (e.g., 256, 512, 768) |

---

## 14. Image Tokenization — Patchification

### "An Image is Worth 16×16 Words" (ViT Paper)

```
┌──────────────────────────────────────────────────────────────┐
│  PATCHIFICATION PROCESS                                       │
│                                                               │
│  ┌───┬───┬───┐                                                │
│  │ 1 │ 2 │ 3 │   Split image into                             │
│  ├───┼───┼───┤   fixed-size patches                           │
│  │ 4 │ 5 │ 6 │   (e.g., 16×16 pixels each)                   │
│  ├───┼───┼───┤                                                │
│  │ 7 │ 8 │ 9 │   → Flatten each patch                        │
│  └───┴───┴───┘   → Arrange as sequence: [P1, P2, ..., P9]    │
│                                                               │
│  No vocabulary needed — RGB values are already numerical!     │
└──────────────────────────────────────────────────────────────┘
```

### Image vs Text Tokenization

| Aspect | Text | Image |
|--------|------|-------|
| Vocabulary needed? | Yes (BPE) | No (RGB values exist) |
| Categorical → Numerical? | Yes (one-hot encoding) | No (already numbers) |
| Token creation | Subword splitting | Patch extraction + flatten |
| Embedding layer | vocab_size → emb_dim | patch_size → emb_dim |

### Additional Processing Options
- Raw patches (flatten RGB directly)
- Convolution layers on patches
- Fourier transform / wavelet decomposition on patches
- Sliding window position is a hyperparameter (or learned)

### Open Questions (Deferred)
1. **Positional embedding:** How does the model know patch spatial location?
2. **Extra learnable class embedding:** [CLS] token for representation learning
3. **Different image sizes:** Typically resize to training size; in theory, flexible patchification possible

### 3D / Video Extensions
- **CT scans:** 3D spatial patches (cuboid patches)
- **Videos:** 2D space + 1D time patches (space-time patches)
- **3D movies:** 4D patches possible

---

## 15. Audio Tokenization — Log Mel Spectrogram

### Audio Processing Pipeline

```mermaid
flowchart LR
    A["Raw Audio<br/>(amplitude vs time)"] --> B["Split into<br/>time windows"]
    B --> C["FFT per window<br/>(Fourier Transform)"]
    C --> D["Map to Mel scale<br/>(log frequency)"]
    D --> E["Log Mel Spectrogram<br/>(80-dim vector per window)"]
    E --> F["Sequence of<br/>acoustic feature vectors"]
```

### The Smoothie Analogy
> *"Audio is like a smoothie. You drink it and it's one signal. But a foodie can taste the ingredients — Fourier transform is like reverse-engineering the smoothie to find what frequencies went in."*

### Why Mel Scale?
- Human ears differentiate **low frequencies** better than high frequencies
- Can distinguish 10 Hz vs 20 Hz, but NOT 7,000 Hz vs 8,000 Hz
- **Mel scale** = logarithmic frequency discretization
  - More frequency bins at low frequencies
  - Fewer bins at high frequencies
- Matches human auditory perception

### Audio Tokenization Details

| Property | Value |
|----------|-------|
| Recording frequency | 16 kHz (16,000 amplitude values/second) |
| Mel bins | 80 dimensions (typical) |
| Each time window → | 80-dimensional feature vector |
| Analogy to image | Audio channels (mono/stereo/5.1) ≈ RGB channels |

### Physics-Based vs Learned Tokenization
- Audio tokenization is **physics-based** (Fourier + Mel scale)
- Unlike text (BPE is learned from data) or image (raw patches)
- Whisper model (OpenAI) uses log Mel spectrogram as input

---

## 16. Multimodal Embedding — Common Representation Space

### The Big Hypothesis

> *"We hypothesize that a common embedding representation space exists for text, image, audio — everything together. This is our big hypothesis. How do we prove it? Through empirical means — our GPT/Claude model works well, so the hypothesis is true. The proof is in the pudding."*

### Multimodal Embedding Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│            MULTIMODAL EMBEDDING TO COMMON SPACE                   │
│                                                                   │
│  TEXT ──→ BPE ──→ One-Hot ──→ [W_text: emb×vocab] ──→ emb_dim   │
│                                                                   │
│  IMAGE ──→ Patchify ──→ Flatten ──→ [W_img: emb×patch] ──→ emb_dim│
│                                                                   │
│  AUDIO ──→ Mel Spec ──→ ──────→ [W_audio: emb×80] ──→ emb_dim   │
│                                                                   │
│  ALL → SAME embedding dimension (e.g., 256)                       │
│  ALL learned end-to-end with the final task                       │
└──────────────────────────────────────────────────────────────────┘
```

### Key Points
- Different **embedding layers** (weight matrices) per modality
- All must output **same embedding dimension**
- Learned **together** with the main task (sentence completion, QA, etc.)
- **Pre-trained embeddings** available (e.g., CLIP — Contrastive Language-Image Pre-training)
- **Representation learning:** Learning this common space is a core research challenge

### What the Transformer Wants

```
INPUT → Sequence of embedding-dimensional token vectors
         (regardless of whether source is text, image, or audio)
```

### Static vs Dynamic Embeddings (Teaser)
- Static embedding: same word always gets same vector (problem!)
- Dynamic embedding: word representation changes based on context
- **How?** → Through the **attention mechanism** (next lecture)

> **3 Open Questions for Next Lecture:**
> 1. How do embeddings adapt based on context? → **Attention mechanism**
> 2. What is positional embedding? → **Position encoding**
> 3. What is the extra learnable class embedding? → **[CLS] token / representation learning**

---

## 17. Neural Networks — Layers, Neurons & Activation Functions

### Abstraction Hierarchy

```mermaid
graph TD
    A["Neural Network<br/>(Deep stack of layers)"] --> B["Layer 1"]
    A --> C["Layer 2"]
    A --> D["Layer N"]
    B --> E["Neuron 1"]
    B --> F["Neuron 2"]
    B --> G["Neuron K"]
    E --> H["Linear Combination<br/>z = W·x + b"]
    H --> I["Activation Function<br/>a = σ(z)"]
```

### The Neuron (a.k.a. Perceptron)

| Component | Description |
|-----------|-------------|
| **Inputs** | x₁, x₂, ..., xₙ (from previous layer or raw data) |
| **Weights** | w₁, w₂, ..., wₙ (parameters — learned during training) |
| **Bias** | b (parameter — learned during training) |
| **Linear combination** | z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b |
| **Activation function** | a = σ(z) — nonlinear transformation |

> **Old notation:** y = mx + c (linear regression from school)  
> **Modern notation:** out = W · in + bias

### Activation Functions

| Function | Formula | Use Case |
|----------|---------|----------|
| **Linear** | a = z | Identity (no nonlinearity) |
| **Sigmoid** | a = 1/(1+e⁻ᶻ) | Binary classification (logistic regression) |
| **ReLU** | a = max(0, z) | Most common in modern networks |
| **Softmax** | aᵢ = eᶻⁱ / Σeᶻʲ | Multi-class classification (discussed later) |

### What Does a Neuron Do Geometrically?
- **Weights (W):** Perform **rotation** of the coordinate system
- **Bias (b):** Performs **translation**
- Combined: Transforms data from (x₁, x₂) space to (z₁, z₂) space
- Activation function then applies nonlinear warping

### Three Important Layer Types

| Layer Type | Status in Course |
|-----------|-----------------|
| **Dense (Fully Connected)** | Will study ✓ |
| **Convolutional** | Skipping — post-2020 architectures don't need it |
| **Masked Multi-Head Attention** | Will study next month ✓ |

### Why Skip Convolutions?
- Tesla FSD architecture uses **only attention** (no convolutions) — vision transformers
- ANRF (India's research foundation) explicitly excludes pre-2020 layer architectures from funding
- **Elon Musk vs Yann LeCun** Twitter debate: modern self-driving uses attention, not convolution

### Terminology Map

| Name | Same As |
|------|---------|
| Neuron | Perceptron |
| MLP (Multi-Layer Perceptron) | Deep Neural Network |
| ANN (Artificial Neural Network) | DNN |
| Parameters | Weights + Biases of all neurons |
| Training | Estimating optimal parameters |

> **Prof's Philosophy:** *"Potato in, gold out — that is the ultimate philosophy of developing machine learning neural network models."*

---

## 18. Decision Boundaries & TensorFlow Playground

### What Training Learns
- Training discovers **weights and biases** that produce the correct **decision boundary**
- Decision boundary = the separator between classes in data space

### TensorFlow Playground Experiments (playground.tensorflow.org)

Prof. demonstrated live experiments with circular decision boundary data (blue vs orange/red classes):

| Configuration | Neurons | Layers | Can Learn? |
|--------------|---------|--------|------------|
| 4 + 2 | 4, 2 | 2 hidden | ✓ Yes (hexagon boundary) |
| 4 | 4 | 1 hidden | ✓ Yes |
| 3 | 3 | 1 hidden | ✓ Yes |
| 2 | 2 | 1 hidden | ✗ No |
| 2 + 2 | 2, 2 | 2 hidden | ✗ No |
| 2 + 1 | 2, 1 | 2 hidden | ✗ No |
| 1 (with x₁², x₂² inputs) | 1 | 1 hidden | ✓ Yes (with quadratic features!) |

### Homework Assignment
- Go to **playground.tensorflow.org**
- Experiment with:
  - Number of hidden layers
  - Number of neurons per layer
  - Different activation functions (ReLU, sigmoid, linear)
  - Different input features (x₁, x₂ vs x₁², x₂²)
- Understand how decision boundaries change with architecture
- Build intuition for **what combinations of layers/neurons can learn what boundaries**

---

## 19. Q&A Highlights

| # | Student | Question | Answer |
|---|---------|----------|--------|
| 1 | — | If 2 objects overlap heavily, how does the model decide bounding boxes? | Property of training data — model learns from how humans annotated overlapping objects |
| 2 | — | How does model know one person ends and another begins? | Semantic segmentation gives same label to all persons; **instance segmentation** distinguishes them |
| 3 | — | Can Claude analyze images? | Claude is a VLM — accepts image input, produces **only text** output. Gemini is truly multimodal |
| 4 | Student (Amartya) | Are VLMs deployable on edge devices like CNNs? | Depends on device — iPhone can run full VLM; low SoC may not. Trade-off between edge and 6G network inference |
| 5 | — | Words vs subwords as tokens — which is better? | Subwords — more information content; humans also process language in subword units |
| 6 | — | Is there a reason to apply merge rules in order? | "What else do you want to do?" — it's a heuristic; applying in learned order is the best approach |
| 7 | — (Sourav) | Every merge step is O(N²)? | During vocabulary development yes (one-time). During inference, just apply rules in order — O(vocab_size) |
| 8 | Student (Amartya) | How do we ensure similar tokens get close embeddings? | We DON'T ensure — deep learning avoids handcrafted feature engineering. It's learned end-to-end and explained post-facto |
| 9 | Student (Kapil) | Does token indexation remain unique? | Unique within a given vocabulary/BPE scheme; different vocabulary → different indices |
| 10 | Student (Siddaraju) | In image, no fixed vocabulary — how does embedding work? | No one-hot needed — RGB values are already numerical. Only text needs categorical→numerical conversion |
| 11 | Student (Mayank) | What about context window in tokenization? | Not yet discussed — relates to attention mechanism (next lecture) |
| 12 | — | Is BPE scheme same for all languages? | Starts with UTF-8, so all languages covered. But representation quality depends on training corpus composition |
| 13 | — | Would an alternative to Unicode help Indic languages? | Possibly, but Prof. is not an expert in Unicode |
| 14 | — | How does tokenization work for voxels? | 3D patches (cuboid) for CT scans; space-time patches for video |

---

## 20. Key Takeaways & Lecture Rating

### Top 10 Takeaways

1. **VLMs collapse all CV tasks** into Visual Question Answering
2. **All NLP tasks reduce to question answering** — solve QA, solve everything
3. **Foundation models** replace task-specific models with one universal model
4. **Tokenization** is the unified representation layer for all input modalities
5. **BPE** builds vocabulary by iteratively merging most frequent character pairs
6. **Token fertility** reveals language representation bias in multilingual models
7. **One-hot encoding → Embedding matrix** converts tokens to dense semantic vectors
8. **Embedding properties** (similar words = close vectors) are **learned, not designed**
9. **Audio uses physics-based tokenization** (Fourier transform → Mel spectrogram)
10. **Neural networks** = stacked layers of neurons with linear combination + activation

### Concepts Introduced but Deferred

| Concept | Deferred To |
|---------|-------------|
| Attention mechanism (dynamic embeddings) | Next Saturday |
| Positional embedding | Next Saturday |
| Learnable class embedding [CLS] | Future session |
| Context window | Future session |
| Backpropagation / training process | Future session |
| Softmax activation | Future session |

### Lecture Rating

| Criterion | Score | Notes |
|-----------|-------|-------|
| Content Depth | 9/10 | Covered tokenization end-to-end across 3 modalities |
| Clarity of Explanation | 9/10 | BPE walkthrough was exceptionally clear; smoothie analogy for FFT |
| Practical Relevance | 8/10 | Tiktokenizer demo, interview question, playground.tensorflow.org |
| Student Engagement | 8/10 | Multiple Q&A exchanges, live demos |
| Pace | 7/10 | Prof. acknowledged going slower than planned; digressions |
| Analogies & Anecdotes | 9/10 | Daughter's "absentation", smoothie/Fourier, Rajinikanth/perceptron |
| **Overall** | **8.3/10** | Comprehensive session covering the full tokenization-to-neural-network pipeline |

---

### Next Session Preview
- **Thursday:** TA session on multi-agent debate (standalone research topic)
- **Next Saturday:** Dense layer deep dive + Masked Multi-Head Attention mechanism
- **Homework:** Experiment with playground.tensorflow.org — vary neurons, layers, activations, and input features

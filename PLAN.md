# PLAN.md — DA 225o Interactive Quiz Pages

## Goal

Generate one interactive HTML quiz page per lecture (10 lectures total) from the lecture notes in this folder. Each page must have ≥ 20 MCQ questions styled like `DA225o_Week01_02_interactive_v1.html`.

---

## Status

| # | File | Lecture | Status |
|---|------|---------|--------|
| 1 | `quiz_L01_WhatIsAI.html` | L1 — What is AI?, GenAI, Agentic AI, SDD | ✅ Done |
| 2 | `quiz_L02Thu_PredvsGen.html` | L2 Thu — Predictive vs Generative, LLM, Foundation Models, Workflow | ✅ Done |
| 3 | `quiz_L02Sat_SDD.html` | L2 Sat — Vibe Coding, SDD Framework, Tool Calling, CLAUDE.md | ✅ Done |
| 4 | `quiz_L03_Tokenization.html` | L3 — CV Tasks, VLMs, NLP, BPE Tokenization, Embeddings, Neural Nets | ✅ Done |
| 5 | `quiz_L05_Training.html` | L5 — Parameters, Loss, SGD, Learning ≠ Optimization, Dev/Test | ✅ Done |
| 6 | `quiz_L06_Transformer.html` | L6 — Self-Attention, QKV, Causal Masking, Multi-Head Attention | ✅ Done |
| 7 | `quiz_L07_FullTransformer.html` | L7 — Full Pipeline, LayerNorm, Sampling, Pre-Training, RLHF | ✅ Done |
| 8 | `quiz_L08_RLHF_RAG.html` | L8 — SFT, RLHF, Reward Models, RAG, Hybrid Retrieval, HyDE | ✅ Done |
| 9 | `quiz_L09_AgenticPatterns.html` | L9 — Spectrum of Agency, 5 Workflow Patterns, Tool Calling | ✅ Done |
| 10 | `quiz_L10_MCP_A2A.html` | L10 — MCP, A2A, Agent Loop, LangGraph, Production Patterns | ✅ Done |

---

## HTML File Structure (per lecture)

Each file is self-contained (~500 lines). No build step needed — open directly in browser.

```
HTML file
├── <head>  CSS (dark theme, Google Fonts — same for all files, accent color varies)
├── <nav>   Sticky top bar — links to sections + quiz anchors
├── #hero   Lecture title, subtitle, question count
├── #s1     Key concept summary section 1  (cards + key-facts)
├── #quiz1  Quiz 1 — 5 questions
├── #s2     Key concept summary section 2
├── #quiz2  Quiz 2 — 5 questions
├── #s3     Key concept summary section 3
├── #quiz3  Quiz 3 — 5 questions
├── #s4     Key concept summary section 4
├── #quiz4  Quiz 4 — 5 questions
└── <script> Self-contained quiz engine (QUIZZES array + engine functions)
```

**Total per file: 20 MCQs** (4 quizzes × 5 questions)

---

## Quiz Engine (JavaScript)

The engine is copied from the existing HTML and uses:

```js
var QUIZZES = [null, // 1-indexed
  { title: '...', qs: [
    { q: 'Question text',
      opts: ['A', 'B', 'C', 'D'],
      ans: 0,           // 0-based correct index
      exp: '✅ ...' }   // shown after answering
  ]}
];
```

Features: instant feedback, correct/wrong highlighting, score bar, result panel with emoji tier, retry button.

---

## Question Topics Per Pending Lecture

### L2 Saturday — SDD Framework (`quiz_L02Sat_SDD.html`)
- Quiz 1: Vibe Coding pitfalls, SDD philosophy, SPEC.md as single source of truth
- Quiz 2: The SDD workflow loop (Spec → Plan → Implement → Verify → Iterate)
- Quiz 3: Agentic AI definition, the agentic loop (Gather → Act → Verify), tool calling mechanics
- Quiz 4: CLAUDE.md hierarchy (global/project/subdir), token management, bug taxonomy (spec/impl/upstream)

### L3 Sunday — Tokenization (`quiz_L03_Tokenization.html`)
- Quiz 1: Computer Vision task hierarchy (classification → detection → segmentation), VLMs collapsing all CV to VQA
- Quiz 2: NLP task spectrum (easy → hard), why all tasks reduce to Question Answering
- Quiz 3: BPE algorithm steps, token fertility, one-hot vs word embeddings, OOV problem
- Quiz 4: Image patchification, audio log-mel spectrogram, multimodal common embedding space, neuron anatomy

### L5 — Neural Network Training (`quiz_L05_Training.html`)
- Quiz 1: Two jobs of a neuron, parameter counting in dense layers, hyperparameter vs parameter distinction
- Quiz 2: Loss functions (cross-entropy for classification, MSE for regression), softmax activation
- Quiz 3: Batch/Iteration/Epoch definitions, weight reset misconception, gradient descent (Nandi Hills analogy)
- Quiz 4: SGD escaping local minima (changing mountain), Learning ≠ Optimization, test set sanctity

### L6 — Transformer Architecture (`quiz_L06_Transformer.html`)
- Quiz 1: Language model definition, why next-token prediction = classification, context-agnostic vs context-aware embeddings
- Quiz 2: Level-zero self-attention (dot products, O(n²) complexity), why it lacks learnability
- Quiz 3: QKV mechanism (search engine analogy, learnable W_Q/W_K/W_V), full attention formula
- Quiz 4: Causal masking (future token leakage → lower-triangular mask), multi-head attention (splitting embedding dim), positional encoding

### L7 — Full Transformer + Training (`quiz_L07_FullTransformer.html`)
- Quiz 1: Full pipeline end-to-end (tokenize → embed → pos enc → N×(MMHA+skip+LN+FFN+skip) → LM head → sample)
- Quiz 2: Skip connections (residual; solves vanishing gradient), LayerNorm vs BatchNorm (axis of normalization)
- Quiz 3: Activation evolution (ReLU → GELU → SwiGLU), temperature scaling (T<1 → sharper, T>1 → flatter), Top-K vs Top-P sampling
- Quiz 4: Pre-training (self-supervised, data mix is competitive moat), SFT vs RLHF cost tradeoff, inference-time scaling methods (CoT, Best-of-N, Tree Search, PRM)

### L8 — RLHF & RAG (`quiz_L08_RLHF_RAG.html`)
- Quiz 1: SFT cost problem, preference data collection (comparison vs absolute rating), reward model role
- Quiz 2: RL concepts mapped to LLMs (agent=LLM, action=response, reward=score), PPO/GRPO, RLHF vs RLVR vs RLAIF
- Quiz 3: RAG architecture (retriever: index + query), sparse BM25 vs dense embedding retrieval, the "hot dog" problem
- Quiz 4: Naive RAG failure modes, hybrid RAG (BM25 + dense + RRF + reranking), HyDE technique, query rewriting

### L9 — Agentic Patterns (`quiz_L09_AgenticPatterns.html`)
- Quiz 1: Spectrum of agency (3 levels), trade-offs (predictability/cost/flexibility), augmented LLM capabilities
- Quiz 2: Tool calling mechanics (LLM decides, harness executes), 7 components of an LLM call
- Quiz 3: Prompt Chaining, Routing, Parallelization patterns (when to use each, key differences)
- Quiz 4: Orchestrator-Worker vs Routing, Evaluator-Optimizer pattern, aggregator vs synthesizer distinction

### L10 — MCP & A2A (`quiz_L10_MCP_A2A.html`)
- Quiz 1: Interoperability problem (N×M → N+M), MCP as USB-C analogy, 3 MCP primitives (Tools/Resources/Prompts)
- Quiz 2: MCP architecture (Host/Client/Server), transport layers (stdio vs HTTP streaming), runtime tool discovery
- Quiz 3: A2A protocol (Google → Linux Foundation), A2A vs MCP comparison, agent loop (3 stop reasons)
- Quiz 4: LangGraph core concepts (shared state, nodes, edges), production patterns (memory/dynamic tools/fan-out), SDD anti-patterns

---

## Accent Colors Per File

| Lecture | Primary Accent |
|---------|---------------|
| L1 | `#7c6af7` (purple) |
| L2 Thu | `#4ecdc4` (teal) |
| L2 Sat | `#f7c948` (yellow) |
| L3 | `#f06b6b` (red) |
| L5 | `#6bd490` (green) |
| L6 | `#7c6af7` (purple) |
| L7 | `#4ecdc4` (teal) |
| L8 | `#f7c948` (yellow) |
| L9 | `#f06b6b` (red) |
| L10 | `#6bd490` (green) |

---

## Acceptance Criteria

- [ ] All 10 HTML files exist in `G:\Claude\examAnswer\`
- [ ] Each file opens in browser without errors
- [ ] Each file has exactly 4 quizzes with 5 questions each (20 total)
- [ ] Correct answer shows green highlight + explanation text
- [ ] Wrong answer shows red + reveals correct answer
- [ ] Score bar tracks progress (X / 5)
- [ ] Result panel shows after all 5 questions with emoji tier
- [ ] Retry resets quiz to initial state
- [ ] All questions derived from actual lecture note content
- [ ] No question repeated across files

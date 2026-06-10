# PLAN.md — DA 225o Interactive Quiz Pages (Comprehensive Rewrite)

## Goal

Rewrite all 7 pending quiz HTML files to match the L01/L02Sat quality standard:
- **Rich tutorial sections**: 5–7 `tbox` blocks per section with specific named examples from lecture notes
- **All lecture concepts covered** — no fixed question limit; cover what matters
- **Named analogies and quotes** from Prof. Subramani preserved
- **Specific data points** (exact token counts, parameter calculations, algorithm details)
- Questions are scenario-based and narrative, not just definitional

## Quality Standard (quiz_L01_WhatIsAI.html — the reference)

Each section should contain:
- 3–5 `tbox` blocks with detailed explanations
- At least one `compare-table` with real data
- At least one `misconception`/`correction` pair  
- Named analogies and specific examples from the actual lecture
- `step-list` or `example-row` elements where appropriate

## Files to Rewrite

---

### 1. `quiz_L03_Tokenization.html` — Lecture 3 (Sunday)

**Missing from current tutorial:**
- BPE walkthrough: "low"×5/"lower"×2/"newest"×6 corpus with exact merge steps table
- Tiktokenizer demo: "I love Data Science" → indices 40, 3047, 1238, 11226
- Prof's daughter "absentation" anecdote (subword processing in human brain)
- Closet/cupboard/toilet example for Indian vs American English semantic distances
- King-queen-man-woman embedding geometry (post-facto, not designed)
- One-hot encoding: properties table (200,000×1, all zeros except index=1, dot product=0)
- Embedding matrix dimensions: 256×200K operated on 200K×4 = 256×4 output
- "Deep learning avoids handcrafted feature engineering" philosophy
- TF Playground: exact experiment table (4+2, 4, 3, 2, 2+2, 2+1, 1 with x²)
- 5000 token interview question
- Book recommendations (Sebastian Raschka, Chip Huyen, Aminian)
- GPT = not a trademark (Claude/Gemini/Grok all GPT architectures)
- Why convolutions skipped: Tesla FSD, ANRF, Musk vs LeCun
- "Potato in, gold out" philosophy
- Token fertility interview Q: 80 input + 150 output = shown 5000 consumed → reasoning tokens

**Section structure:**
- S1: CV Tasks + VLMs (hierarchy + VQA paradigm shift)
- S2: NLP Spectrum + Foundation Model Evolution (task spectrum + all tasks = QA)
- S3: Tokenization Framework + BPE Concepts (why subwords, no OOV)
- S4: BPE Walkthrough + Embeddings (daughter anecdote, merge steps, closet/cupboard)
- S5: Image Tokenization + Audio Tokenization (patchification, Fourier smoothie analogy)
- S6: Neural Networks + Decision Boundaries (neuron 2 jobs, TF playground experiments)

**Target: 35–40 questions, ~650 lines**

---

### 2. `quiz_L05_Training.html` — Lecture 5 (Saturday May 16)

**Missing from current tutorial:**
- Why classification matters: LLM next-token prediction IS multi-class classification (200K classes not 10)
- Crumpled paper ball analogy: layers unfold complex manifold to linearly separable space
- MNIST parameter counting: 784→100→50→20→10 exact table (0, 78500, 5050, 1020, 210 = 84780 total)
- What "GPT has 70B parameters" actually means
- Cross-entropy formula with one-hot ground truth y_ik and softmax p_ik
- MSE vs cross-entropy: when to use which (table)
- Batch/iteration/epoch with CONCRETE example: 1000 points, batch=10 → 100 iterations = 1 epoch
- Epoch misconception: weights are NOT reset between epochs
- Iteration misconception: ALL parameters updated every iteration (not just some)
- Nandi Hills analogy: alien invasion, pitch dark, need to reach valley to press teleportation button
- SGD "changing mountain" analogy: every iteration different loss surface
- Learning ≠ Optimization: most important conceptual lesson; textbook memorization analogy
- Training vs validation curves: sweet spot = stop here
- Test set leakage: "POC failures happen, AI divisions shut down, people lose jobs"
- K-fold cross-validation
- Why hyperparameters can't be optimized simultaneously ("mathematically impossible, ill-posed problem")
- Data is largely the same: identical answers across models from same 3rd-party providers
- Ola Krutrim example
- Perceive→Plan→Execute→Evaluate agentic loop

**Section structure:**
- S1: Classification & Representation Learning (crumpled paper, MNIST, feature engineering)
- S2: Parameter Counting & Loss Functions (MNIST table, cross-entropy vs MSE, softmax)
- S3: Training Loop: Batches, Epochs & Misconceptions (1000/10=100, weight reset misconception)
- S4: Gradient Descent — The Nandi Hills Story (alien invasion analogy, SGD changing mountain)
- S5: Learning ≠ Optimization (textbook analogy, training/val curves, test set sanctity)
- S6: Hyperparameters & Frontier Models (tuning art not science, Ola Krutrim, agentic AI)

**Target: 35–40 questions, ~700 lines**

---

### 3. `quiz_L06_Transformer.html` — Lecture 6 (Thursday May 21)

**Missing from current tutorial:**
- "The train left the ___" → "station" GPT prediction example
- Context ambiguity: "station" = train/pizza/police/space station
- "Eating green apple" context example (eating↔apple=high, eating↔green=low)
- Level-zero attention: 7-token "The train left the station on time" walkthrough
- n² attention scores complexity explanation
- Level-zero: no learnable parameters → this motivates QKV
- QKV: "Attention is All You Need" came from Google → search engine analogy is fitting
- Level-zero: WQ=WK=WV=Identity matrices
- √d = √64 = 8 heuristic: another value would also work
- Fluffy three-headed dog (Harry Potter) analogy for multi-head attention
- GPT-2: 768÷12=64 per head exact breakdown; head 1=dims 1-64, head 12=dims 705-768
- "Casual" vs CAUSAL (students wrote "casual attention" in exams!)
- "A robot must obey orders" masking example
- Lower-triangular attention matrix visualization
- Input layer has NO weights (pass-through)
- Language model = "sophisticated lookup table in high-dimensional space"
- Emergent abilities from scale

**Section structure:**
- S1: Language Models & GPT Overview (definition, next-token=classification, emergent abilities)
- S2: Self-Attention Intuition (station disambiguation, eating/green/apple, context-agnostic→aware)
- S3: Level-Zero Attention (7-token walkthrough, n², no learnability → motivates QKV)
- S4: QKV Mechanism (search engine analogy, WQ/WK/WV as dense layers, full formula)
- S5: Causal Masking (future leakage, -∞ trick, lower triangular, CAUSAL not casual, robot example)
- S6: Multi-Head Attention & Positional Encoding (Fluffy analogy, 768÷12=64, specialization)

**Target: 35–40 questions, ~680 lines**

---

### 4. `quiz_L07_FullTransformer.html` — Lecture 7 (Saturday May 23)

**Missing from current tutorial:**
- "Draw from memory even if woken at 3 AM" objective framing
- Full pipeline enumerated: 14 steps (tokenize→embed→pos enc→N×(LayerNorm→MMHA→skip→LayerNorm→FFN→skip)→LM head→temp→TopK/P→sample)
- GPT-2 dimensions table: vocab=50257, D_model=768, d_k=64, heads=12, FFN=3072, blocks=12
- out = in + f(in): residual formula and WHY (forward: denser, backward: gradient flows uninterrupted)
- Layer norm axis=-1 accident/intern anecdote
- Pre-norm vs post-norm table
- Layer norm vs batch norm: normalization axis, what it depends on, which model uses which
- ReLU→GELU→SiLU→SwiGLU evolution table with specific models
- SwiGLU: 3 weight matrices vs 2 for GELU/ReLU; current SOTA
- Weight tying (embedding and un-embedding share weights in GPT-2)
- Temperature from Platt scaling (WWII radar calibration, 50-60 years ago)
- Top-P adapts to confidence: very certain → few tokens; uncertain → more tokens
- Pre-training data mix: Common Crawl 410B ~60%, WebText2, Books, Wikipedia
- Data mix is competitive moat: no frontier lab reveals it after 2020
- Curriculum learning: 1 token → multiple tokens → 100→1000
- HPC skills needed (CUDA, InfiniBand, SLURM) — "transformer knowledge is NOT sufficient"
- RLHF 6-step pipeline
- PPO vs GRPO: DeepSeek uses GRPO, no critic model needed
- VLA models: egocentric video + action labels → post-train

**Section structure:**
- S1: Full Architecture Pipeline (14-step walkthrough, GPT-2 dimensions table)
- S2: Skip Connections & Layer Normalization (out=in+f(in), intern accident, pre/post norm, LN vs BN)
- S3: Activation Evolution & Decoding Pipeline (ReLU→SwiGLU table, weight tying, logit→sample)
- S4: Temperature & Sampling (Platt scaling history, T<1 sharper, T>1 flatter, Top-K vs Top-P adaptive)
- S5: Pre-Training & SFT (self-supervised, data mix moat, curriculum, HPC skills, SFT cost)
- S6: Inference-Time Scaling & RLHF (CoT, Best-of-N log gain, Tree Search, PRM, 6-step RLHF)

**Target: 35–40 questions, ~750 lines**

---

### 5. `quiz_L08_RLHF_RAG.html` — Lecture 8 (Thursday May 28)

**Missing from current tutorial:**
- SFT cost: expert translator 5 pairs/hour = ₹4000/day = ₹100/pair → 100K pairs = ₹1 crore
- Netflix rating analogy: 1-5 stars (pre-2018) → thumbs up/down (2018) → 3 levels now
- Reward model = BERT-like classifier (predictive AI inside generative AI system)
- Verifiable rewards: math (known answer), code execution, physics — no reward model needed
- RL framework: policy = LLM weights and biases; environment = reward model
- Why cross-entropy can't work with preference data (one reward for entire sequence)
- The passbook analogy for context engineering
- Two context patterns: RAG (retrieve) vs Agents (perceive-plan-act-verify)
- RAG: why not put full database in context? 30T tokens → 30T² attention = impossible
- Why not fine-tune on database? $500M, 3 weeks per query
- IR is 100-year-old science (first system 1920; BM25 since 1980-1997)
- "Hot dog problem" exact example
- TF-IDF vs BM25: BM25 adjusts IDF for document length; powers Elasticsearch
- MMR: pick K from N that are both similar to query AND diverse from each other
- Government office multi-hop analogy
- JEE Mains percentile-based RRF analogy
- HyDE: hypothetical answers are in the same semantic space as documents
- "Weaviate + Cohere Rerank = production standard"
- Naive RAG for leave applications was overkill (Elasticsearch was enough)
- Federated learning is a systems concern, not core ML

**Section structure:**
- S1: SFT Cost & Preference Collection (₹100/pair, Netflix rating → comparison, reward model)
- S2: RL Framework for LLMs (agent=LLM, policy=weights, verifiable rewards, PPO/GRPO)
- S3: Context Engineering Patterns (passbook analogy, RAG vs agents, full-DB impossibility)
- S4: Retrieval Fundamentals: Sparse vs Dense (100-year IR, BM25, hot dog problem, vector DB)
- S5: ANN Algorithms & Vector Databases (HNSW/LSH/PQ/IVF/Annoy, MMR, production stack)
- S6: Hybrid RAG & Advanced Retrieval (RRF JEE analogy, two-stage reranking, HyDE, multi-hop)

**Target: 35–40 questions, ~700 lines**

---

### 6. `quiz_L09_AgenticPatterns.html` — Lecture 9 (Saturday May 31)

**Missing from current tutorial:**
- Russell & Norvig: "AI is the study of intelligent agents" — we're returning to this definition
- AC thermostat = agent but deterministic; modern AI agent = LLM performs DYNAMIC reasoning
- Spectrum trade-off table: Low autonomy (high predictability, low cost) vs high autonomy
- "70-80% of work done by just 3 patterns: chaining, routing, parallelization"
- Why specialist agents: system prompt is a sunk cost — pack all contexts → too bloated
- Tool calling: "generation pauses" until tool returns; parallel calls reduce latency
- 7 components of LLM call (system prompt, user prompt, assistant turns, tool descriptions, tool results, retrieved context, CoT prefix)
- CoT prefix = priming analogy: groundwater motor priming
- Prompt chaining gates: 4 types (ethical, legal, hallucination, schema validation)
- Routing: only ONE branch per query; credit card fraud example
- Parallelization: ALL branches; compare with routing
- Orchestrator-Worker: handler list can be DYNAMIC (not fixed at build time); plan can change
- Aggregator = YouTube compilations; Synthesizer = this lecture (connects patterns)
- Evaluator-optimizer: evaluator prompt matters as much as generator prompt; actionable feedback
- Level 3: plan→act→observe→replan dynamically; tools include sub-agents
- "Claude Managed Agents released while I was in medical emergency" — pace of field
- 26% had not tried SDD (poll result from class)

**Section structure:**
- S1: Spectrum of Agency & 3 Levels (thermostat vs AI agent, trade-off table, "start simple")
- S2: Level 1 Augmented LLM & Tool Calling (3 capabilities, generation pauses, parallel calls)
- S3: 7 Components of an LLM Call (system prompt sunk cost, priming analogy, specialist agents)
- S4: Patterns 1-3: Chaining, Routing, Parallelization (gates, credit card example, routing vs parallel)
- S5: Patterns 4-5: Orchestrator-Worker & Evaluator-Optimizer (aggregator vs synthesizer, actionable feedback)
- S6: Level 3 Autonomous Agents (plan-act-observe-replan, frameworks, Lego blocks metaphor)

**Target: 35–40 questions, ~700 lines**

---

### 7. `quiz_L10_MCP_A2A.html` — Lecture 10 (Thursday June 4)

**Missing from current tutorial:**
- N×M problem: 2×4=8 without standard; 2+4=6 with standard; 10×100=1000 vs 110
- USB-C analogy with full explanation
- Three MCP primitives: Tools (functions to call), Resources (data to read), Prompts (reusable templates from tool provider)
- Prompts primitive: "tool developer knows what prompts work with their tools"
- MCP architecture: Host=application, Client=inside host speaks MCP, Server=external process
- One client can connect to MULTIPLE servers
- STDIO vs HTTP Streaming: STDIO for local development, HTTP for production
- Runtime tool discovery: session.list_tools() vs hard-coded at build time
- MCP invocation flow: 12-step sequence diagram (user→host→client→server→LLM→tool)
- A2A: created by Google → handed to Linux Foundation; 3 layers (canonical, operations, binding)
- "Build with any ADK, equip with MCP, talk via A2A"
- Three agent components: tool definitions + tool implementations + agent loop
- Agent loop: while True → call LLM → if tool_use: run tool, append → if end_turn: exit
- Three stop reasons: end_turn, tool_use, max_tokens
- Stateless: entire conversation history sent with EVERY LLM call
- Drink name bug: 3 solutions (canonical match, fuzzy match, prompt engineering)
- @mcp.tool: 3 things it does (registers, auto-generates schema from type hints, auto-generates description from docstring)
- LangGraph: shared state (every node gets full state, returns partial update, LangGraph merges)
- Fan-out: inventory + nutrition agents run simultaneously → merge → billing
- Prompt engineering → Context engineering → Harness engineering evolution
- Vibe coding → spec (anti-pattern review from student's GitHub)
- "Prompt engineering as a field does not exist anymore"
- Dynamic tool broadcasting: expose only relevant tools for current problem

**Section structure:**
- S1: Interoperability Problem & MCP Overview (N×M vs N+M, USB-C, 3 primitives, Prompts detail)
- S2: MCP Architecture & Invocation Flow (Host/Client/Server, STDIO vs HTTP, 12-step sequence)
- S3: A2A Protocol (Google → Linux Foundation, 3 layers, MCP vs A2A comparison)
- S4: Agent Loop & Tool Calling (3 components, while loop, 3 stop reasons, stateless design)
- S5: MCP Implementation (@mcp.tool 3 things, drink name bug 3 solutions, MCP Inspector)
- S6: LangGraph & Production Patterns (shared state, fan-out, prompt→context→harness engineering)

**Target: 35–40 questions, ~750 lines**

---

## Execution Order

1. `quiz_L03_Tokenization.html` ← start here
2. `quiz_L05_Training.html`
3. `quiz_L06_Transformer.html`
4. `quiz_L07_FullTransformer.html`
5. `quiz_L08_RLHF_RAG.html`
6. `quiz_L09_AgenticPatterns.html`
7. `quiz_L10_MCP_A2A.html`

## Acceptance Criteria

- Each file: tutorial sections have ≥ 3 `tbox` blocks with specific named examples from lecture
- All analogies from lecture notes present (Nandi Hills, alien invasion, crumpled paper ball, smoothie, Fluffy, etc.)
- All key quotes from Prof. Subramani captured
- Specific data points included (BPE merge step counts, MNIST parameter table, GPT-2 dimensions, ₹100/pair SFT cost)
- Questions are scenario-based, not just definitional
- All questions have 3-4 sentence explanations
- JavaScript loops correct for question count
- Files open in browser without errors
